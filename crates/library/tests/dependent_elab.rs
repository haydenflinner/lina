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

    // Transitive `where` and guarded chains (forward, reverse, nested) compile and execute.
    run_checks(
        r#"
        use std::tensor::*;

        fn where_chain(m: int, a: int, b: int, c: int, d: int, n: int) -> Tensor!
            where a == b, b == c, c == d
        {
            let x = zeros([m, a])?;
            let w = zeros([d, n])?;
            x.matmul(w)?
        }

        fn reverse_guarded(m: int, a: int, b: int, c: int, d: int, n: int) -> Tensor! {
            if c == d && b == c && a == b {
                let x = zeros([m, d])?;
                let w = zeros([a, n])?;
                x.matmul(w)?
            } else {
                raise "mismatch"
            }
        }

        fn nested_guarded(m: int, a: int, b: int, c: int, n: int) -> Tensor! {
            if a == b {
                if b == c {
                    return zeros([m, a])?.matmul(zeros([c, n])?)?
                }
                zeros([m, a])?.matmul(zeros([b, n])?)?
            } else {
                raise "mismatch"
            }
        }

        // Mutable invalidation stays honest dynamic and still executes validly at runtime.
        fn mutated_stays_dynamic(flag: bool, m: int, k: int, p: int, q: int, n: int) -> Tensor!
            where k == p, p == q
        {
            let x = k;
            if flag {
                x = p;
            }
            zeros([m, x])?.matmul(zeros([q, n])?)?
        }

        let r1 = where_chain(2, 3, 3, 3, 3, 4)!;
        check r1.shape() == [2, 4]
        let r2 = reverse_guarded(2, 3, 3, 3, 3, 5)!;
        check r2.shape() == [2, 5]
        let r3 = nested_guarded(2, 3, 3, 3, 6)!;
        check r3.shape() == [2, 6]
        let r4 = mutated_stays_dynamic(true, 2, 3, 3, 3, 4)!;
        check r4.shape() == [2, 4]
        "#,
    );

    // Nested guard assumption must roll back on scope exit and must not leak to `else`.
    assert_compile_fail(
        "use std::tensor::*;
         fn leak(m: int, a: int, b: int, c: int, n: int) -> Tensor! {
             if a == b && b == c {
                 zeros([m, a])?.matmul(zeros([c, n])?)?
             } else {
                 zeros([m, a])?.matmul(zeros([c, n])?)?
             }
         }",
        "cannot prove equal dimensions in `matmul`",
    );

    assert_compile_fail(
        "use std::tensor::*;
         fn leak_nested_exit(m: int, a: int, b: int, c: int, n: int) -> Tensor! {
             if a == b {
                 if b == c {
                     let _ = zeros([m, a])?.matmul(zeros([c, n])?)?;
                 }
                 zeros([m, a])?.matmul(zeros([c, n])?)?
             } else {
                 raise \"mismatch\"
             }
         }",
        "cannot prove equal dimensions in `matmul`",
    );

    // Shadowing inside a function must not inherit outer transitive `where` facts.
    assert_compile_fail(
        "use std::tensor::*;
         fn shadowed(m: int, k: int, p: int, q: int, n: int) -> Tensor!
             where k == p, p == q
         {
             let a = zeros([m, k])?;
             let k = n;
             let b = zeros([k, n])?;
             a.matmul(b)?
         }",
        "cannot prove equal dimensions in `matmul`",
    );

    // Contradictory guard (direct & transitive) must not be promoted into a static proof.
    assert_compile_fail(
        "use std::tensor::*;
         fn bad_contra() -> Tensor! {
             if 2 == 3 {
                 zeros([2, 2])?.matmul(zeros([3, 2])?)?
             } else {
                 zeros([2, 2])?
             }
         }",
        "incompatible shapes in `matmul`",
    );

    assert_compile_fail(
        "use std::tensor::*;
         fn bad_contra_trans(m: int, a: int, b: int, n: int) -> Tensor!
             where a == 2, a == b, b == 3
         {
             zeros([m, a])?.matmul(zeros([3, n])?)?
         }",
        "incompatible shapes in `matmul`",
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
