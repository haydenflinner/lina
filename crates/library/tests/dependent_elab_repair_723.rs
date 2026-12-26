//! End-to-end integration regressions for #723 dependent elaboration repairs:
//! - Blocker #1: dynamic `Tensor` vs scalar broadcast in both operand orders
//! - Blocker #4: `absolve` and `catch` / `try ... catch` handler shape, value, and SQLite joins.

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
fn repair_723_broadcast_dynamic_tensor_and_scalar_both_orders() {
    run_checks(include_str!(
        "fixtures/depend_repair_723/01_broadcast_dyn_tensor_both_orders_valid.lina"
    ));
    assert_compile_fail(
        include_str!("fixtures/depend_repair_723/02_broadcast_scalar_bad_matmul_fail.lina"),
        "incompatible shapes",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_723/03_broadcast_scalar_lhs_bad_matmul_fail.lina"),
        "incompatible shapes",
    );
}

#[cfg(feature = "tensor")]
#[test]
fn repair_723_absolve_and_catch_handler_joins() {
    run_checks(include_str!(
        "fixtures/depend_repair_723/04_absolve_catch_handler_join_valid.lina"
    ));
    assert_compile_fail(
        include_str!("fixtures/depend_repair_723/05_absolve_same_shape_bad_matmul_fail.lina"),
        "incompatible shapes",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_723/06_catch_same_shape_bad_matmul_fail.lina"),
        "incompatible shapes",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_723/07_catch_diverging_handler_bad_matmul_fail.lina"),
        "incompatible shapes",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_723/08_absolve_handler_internal_bad_matmul_fail.lina"),
        "incompatible shapes",
    );
}

#[cfg(all(feature = "dataframe", feature = "sqlite"))]
#[test]
fn repair_723_absolve_and_catch_sqlite_handler_joins() {
    run_checks(include_str!(
        "fixtures/depend_repair_723/09_absolve_catch_sqlite_join_valid.lina"
    ));
}
