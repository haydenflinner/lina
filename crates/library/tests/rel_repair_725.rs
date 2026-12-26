//! End-to-end integration regressions for repair-725 (Blocker #5 SQLite invalidation & scoping):
//! - Forward-defined free functions and `impl` methods mutating SQLite (straight-line and in loops)
//! - Diverging `let ... else` branch DDL isolation
//! - `Sqlite::query`, `query_one`, and `scalar` DDL tracking
//! - Preserved positives and real static negatives

#![cfg(all(feature = "dataframe", feature = "sqlite"))]

fn run_checks(src: &str) {
    let mut vm = vm::Vm::compile(src, library::std).unwrap_or_else(|e| {
        panic!("expected program to compile:\n{src}\nerror: {e:?}");
    });
    let results = vm.run_tests();
    assert!(
        !results.is_empty() && results.iter().all(|r| r.passed()),
        "checks failed: {results:?}"
    );
}

fn assert_compile_fail(src: &str, needle: &str) {
    match vm::Vm::compile(src, library::std) {
        Ok(_) => panic!("expected compile failure containing `{needle}` for:\n{src}"),
        Err(err) => {
            let rendered = format!("{err:?}");
            assert!(
                rendered.contains(needle),
                "expected error containing `{needle}`, got:\n{rendered}"
            );
        }
    }
}

#[test]
fn repair_725_sql_runtime_and_dynamic_fallback_e2e() {
    run_checks(include_str!(
        "fixtures/rel_repair_725/rel_repair_725_runtime.lina"
    ));
}

#[test]
fn repair_725_sql_preserves_real_static_negatives_e2e() {
    // Static negative preserved after read-only `db.query("SELECT ...", null)`.
    assert_compile_fail(
        r#"
use std::polars::*;
use std::rel::*;
use std::Sqlite;

let db = Sqlite::memory()!;
db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
let _ = db.query("SELECT * FROM sales", null)!;
let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
"#,
        "requires an `int` column",
    );

    // Static negative preserved after `db.query("CREATE TABLE ...", null)`.
    assert_compile_fail(
        r#"
use std::polars::*;
use std::rel::*;
use std::Sqlite;

let db = Sqlite::memory()!;
let _ = db.query("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);", null)!;
let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
"#,
        "requires an `int` column",
    );

    // Static negative preserved on fallthrough path after diverging `let ... else`.
    assert_compile_fail(
        r#"
use std::polars::*;
use std::rel::*;
use std::Sqlite;

fn bad_fallthrough(opt: int?) -> int! {
    let db = Sqlite::memory()?;
    db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
    let v? = opt else {
        db.exec_batch("DROP TABLE sales;")?;
        return 0;
    };
    let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", v) };
    let _ = query rel { s group label = region { aggregate { total = sum(region) } } }?;
    v
}
"#,
        "requires an `int` column",
    );

    // Static negative preserved when forward fn only mutates its own fresh local DB.
    assert_compile_fail(
        r#"
use std::polars::*;
use std::rel::*;
use std::Sqlite;

let db = Sqlite::memory()!;
db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
touch_local()!;
let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;

fn touch_local() -> ()! {
    let tmp = Sqlite::memory()?;
    tmp.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")?;
}
"#,
        "requires an `int` column",
    );
}
