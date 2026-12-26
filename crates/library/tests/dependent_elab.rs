//! End-to-end integration tests for the three runnable dependent elaboration examples:
//! 1. `examples/dependent/shapes.lina` — symbolic shapes for `matmul`, `cat`, `t`, `reshape`
//! 2. `examples/dependent/zero_copy_view.lina` — unannotated struct views on both layouts
//! 3. `examples/dependent/relational_schema.lina` — shared `query rel` parity on Polars & SQLite
//!
//! Includes positive runtime parity checks, borrowing telemetry assertions, dynamic/malformed
//! boundary rejections, and compile-fail tests confirming invalid shapes, layouts, schemas,
//! view accessors, and query columns are rejected statically.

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

#[cfg(feature = "tensor")]
#[test]
fn example_1_symbolic_shapes_runs_and_checks_compile_fail() {
    run_checks(include_str!("../../../examples/dependent/shapes.lina"));

    // Incompatible concrete matmul shapes fail at compile time.
    assert_compile_fail(
        "use std::tensor::*;
         let a = zeros([2, 3])!;
         let b = zeros([5, 4])!;
         a.matmul(b)!",
        "incompatible shapes in `matmul`",
    );

    // Unguarded distinct symbolic dimensions fail at compile time.
    assert_compile_fail(
        "use std::tensor::*;
         fn bad(m: int, k: int, p: int, n: int) -> Tensor! {
             let a = zeros([m, k])?;
             let b = zeros([p, n])?;
             a.matmul(b)?
         }",
        "cannot prove equal dimensions in `matmul`",
    );

    // Incompatible `cat` extent fails at compile time.
    assert_compile_fail(
        "use std::tensor::*;
         let a = zeros([2, 3])!;
         let b = zeros([2, 5])!;
         cat([a, b], 0)!",
        "incompatible shapes in `cat`",
    );
}

#[test]
fn example_2_zero_copy_view_runs_and_checks_compile_fail() {
    run_checks(include_str!("../../../examples/dependent/zero_copy_view.lina"));

    // Unannotated struct field mismatch caught at compile time.
    assert_compile_fail(
        "use std::zc;
         struct BadTick { seq: int, price: float, count: int, sym: str }
         let s = zc::schema(\"Tick\", 1, [(\"seq\", \"int\", false), (\"price\", \"float\", false), (\"qty\", \"int\", false), (\"sym\", \"str\", false)])!;
         zc::encode_rows(s, \"capnp_rel\", [BadTick { seq = 1, price = 1.0, count = 2, sym = \"A\" }], true)!",
        "expects `qty`",
    );

    // Invalid static layout caught at compile time.
    assert_compile_fail(
        "use std::zc;
         struct Tick { seq: int }
         let s = zc::schema(\"Tick\", 1, [(\"seq\", \"int\", false)])!;
         zc::encode_rows(s, \"bad_layout\", [Tick { seq = 1 }], true)!",
        "unknown zero-copy layout",
    );

    // Layout mismatch between encode and open caught at compile time.
    assert_compile_fail(
        "use std::zc;
         struct Tick { seq: int }
         let s = zc::schema(\"Tick\", 1, [(\"seq\", \"int\", false)])!;
         let b = zc::encode_rows(s, \"capnp_rel\", [Tick { seq = 1 }], true)!;
         zc::open_bytes(b, s, \"arrow_col\")!",
        "layout mismatch",
    );

    // Malformed static schema JSON caught at compile time.
    assert_compile_fail(
        "use std::zc;
         zc::schema_json(\"{broken\")!",
        "schema JSON",
    );

    // Wrong field accessor type caught at compile time.
    assert_compile_fail(
        "use std::zc;
         struct Tick { seq: int, sym: str }
         let s = zc::schema(\"Tick\", 1, [(\"seq\", \"int\", false), (\"sym\", \"str\", false)])!;
         let b = zc::encode_rows(s, \"arrow_col\", [Tick { seq = 1, sym = \"AAPL\" }], true)!;
         let v = zc::open_bytes(b, s, \"arrow_col\")!;
         v.sum_int(\"sym\")!",
        "expects field type `int`",
    );
}

#[cfg(all(feature = "dataframe", feature = "sqlite"))]
#[test]
fn example_3_relational_schema_runs_and_checks_compile_fail() {
    run_checks(include_str!("../../../examples/dependent/relational_schema.lina"));

    // Typo'd output column on `query rel` caught statically via inferred `FrameSchema`.
    assert_compile_fail(
        "use std::polars::*;
         use std::rel::*;
         let sales = table { owner region amount
             1 \"East\" 10
         };
         let s = Scoped { source = Relation::Frame(sales), scope = Predicate::IntEq(\"owner\", 1) };
         let rows = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
         rows.pull(\"totla\")!",
        "totla",
    );

    // Missing source column caught against static DataFrame schema.
    assert_compile_fail(
        "use std::polars::*;
         use std::rel::*;
         let sales = table { owner region amount
             1 \"East\" 10
         };
         let s = Scoped { source = Relation::Frame(sales), scope = Predicate::IntEq(\"owner\", 1) };
         query rel { s group label = region { aggregate { total = sum(missing_col) } } }!",
        "missing_col",
    );

    // Wrong aggregate column type caught against static SQLite CREATE TABLE schema.
    assert_compile_fail(
        "use std::polars::*;
         use std::rel::*;
         use std::Sqlite;
         let db = Sqlite::memory()!;
         db.exec_batch(\"CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);\")!;
         let s = Scoped { source = Relation::Database(db, \"sales\"), scope = Predicate::IntEq(\"owner\", 1) };
         query rel { s group label = region { aggregate { total = sum(region) } } }!",
        "requires an `int` column",
    );

    // Unknown sort column caught statically.
    assert_compile_fail(
        "use std::polars::*;
         use std::rel::*;
         let sales = table { owner region amount
             1 \"East\" 10
         };
         let s = Scoped { source = Relation::Frame(sales), scope = Predicate::IntEq(\"owner\", 1) };
         query rel { s group label = region { aggregate { total = sum(amount) } } sort bogus }!",
        "unknown sort column",
    );
}
