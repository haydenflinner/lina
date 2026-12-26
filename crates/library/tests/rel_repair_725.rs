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

    // Static negative preserved across noop named/forward/closure `absolve` handlers.
    assert_compile_fail(
        r#"
use std::polars::*;
use std::rel::*;
use std::Sqlite;

let db = Sqlite::memory()!;
db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
fn maybe_fail() -> int! { raise "boom"; 0 }
fn noop_named(_e: any) -> int { 0 }
let noop_cl = |_e: any| -> int { 0 };
let _ = maybe_fail() absolve noop_named;
let _ = maybe_fail() absolve noop_cl;
let _ = maybe_fail() absolve noop_forward;
let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
fn noop_forward(_e: any) -> int { 0 }
"#,
        "requires an `int` column",
    );

    // Static negative preserved on fallthrough path after diverging `catch` branch.
    assert_compile_fail(
        r#"
use std::polars::*;
use std::rel::*;
use std::Sqlite;

fn maybe_fail() -> int! { raise "boom"; 0 }
fn check_catch_fallthrough() -> int! {
    let db = Sqlite::memory()?;
    db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
    let _ = maybe_fail() catch {
        db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region INTEGER, amount TEXT);")?;
        return 0;
    };
    let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
    let _ = query rel { s group label = region { aggregate { total = sum(region) } } }?;
    1
}
"#,
        "requires an `int` column",
    );
}

#[test]
fn repair_725_non_inline_absolve_and_diverging_catch_closure_e2e() {
    run_checks(
        r#"
use std::polars::*;
use std::rel::*;
use std::Sqlite;

fn maybe_fail() -> int! { raise "boom"; 0 }

// v01: named fn absolve handler
let db1 = Sqlite::memory()!;
db1.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
fn fix_db1(_e: any) -> int {
    db1.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER); INSERT INTO sales VALUES (1,'East',42);")!;
    0
}
let _ = maybe_fail() absolve fix_db1;
let s1 = Scoped { source = Relation::Database(db1, "sales"), scope = Predicate::IntEq("owner", 1) };
let r1 = query rel { s1 group label = region { aggregate { total = sum(amount) } } }!;
check r1.pull("total")! == [42]

// v02: stored closure var absolve handler
let db2 = Sqlite::memory()!;
db2.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
let fix_cl2 = |_e: any| -> int {
    db2.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER); INSERT INTO sales VALUES (1,'East',43);")!;
    0
};
let _ = maybe_fail() absolve fix_cl2;
let s2 = Scoped { source = Relation::Database(db2, "sales"), scope = Predicate::IntEq("owner", 1) };
let r2 = query rel { s2 group label = region { aggregate { total = sum(amount) } } }!;
check r2.pull("total")! == [43]

// v03: forward-defined fn absolve handler
let db3 = Sqlite::memory()!;
db3.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
let _ = maybe_fail() absolve fix_db3_later;
let s3 = Scoped { source = Relation::Database(db3, "sales"), scope = Predicate::IntEq("owner", 1) };
let r3 = query rel { s3 group label = region { aggregate { total = sum(amount) } } }!;
check r3.pull("total")! == [44]
fn fix_db3_later(_e: any) -> int {
    db3.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER); INSERT INTO sales VALUES (1,'East',44);")!;
    0
}

// v07: closure with diverging catch mutating outer db
let db7 = Sqlite::memory()!;
db7.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
let run_cl7 = || -> int {
    let _ = maybe_fail() catch {
        db7.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER); INSERT INTO sales VALUES (1,'East',92);")!;
        return 0;
    };
    1
};
let _ = run_cl7();
let s7 = Scoped { source = Relation::Database(db7, "sales"), scope = Predicate::IntEq("owner", 1) };
let r7 = query rel { s7 group label = region { aggregate { total = sum(amount) } } }!;
check r7.pull("total")! == [92]

// v18: stale schema twin — named fn absolve renames amount -> price; fails cleanly at runtime
let db18 = Sqlite::memory()!;
db18.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER); INSERT INTO sales VALUES (1,'East',10);")!;
fn break_db18(_e: any) -> int {
    db18.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")!;
    0
}
let _ = maybe_fail() absolve break_db18;
let s18 = Scoped { source = Relation::Database(db18, "sales"), scope = Predicate::IntEq("owner", 1) };
let msg18 = "";
let _ = (query rel { s18 group label = region { aggregate { total = sum(amount) } } }) absolve |e| { msg18 = f"{e}"; r1 };
check msg18.contains("no such column")

// v19: runtime control — named fn absolve creates table
let db19 = Sqlite::memory()!;
fn create_db19(_e: any) -> int {
    db19.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER); INSERT INTO sales VALUES (1,'East',42);")!;
    0
}
let _ = maybe_fail() absolve create_db19;
let s19 = Scoped { source = Relation::Database(db19, "sales"), scope = Predicate::IntEq("owner", 1) };
let r19 = query rel { s19 group label = region { aggregate { total = sum(amount) } } }!;
check r19.pull("total")! == [42]
"#,
    );
}
