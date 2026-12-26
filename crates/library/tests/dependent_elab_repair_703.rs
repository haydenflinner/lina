//! End-to-end integration regressions for #703 dependent elaboration repairs.
//!
//! Uses unique `.lina` fixtures under `fixtures/depend_repair_703/` so tests stay isolated
//! from #695 (rollback/DSU) and #702 (SQL/relational) changes.

use std::time::Instant;

fn compile_ok(src: &str) {
    let _ = vm::Vm::compile(src, library::std).unwrap_or_else(|e| {
        panic!("expected program to compile cleanly:\nerror: {e:?}");
    });
}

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
fn repair_703_no_exponential_blowup_non_dependent_and_mul_chain() {
    let t0 = Instant::now();
    run_checks(include_str!(
        "fixtures/depend_repair_703/01_exp_blowup_non_dependent.lina"
    ));
    let elapsed_add = t0.elapsed();
    assert!(
        elapsed_add.as_millis() < 2000,
        "non-dependent doubling chain regressed: {elapsed_add:?}"
    );

    let t1 = Instant::now();
    run_checks(include_str!(
        "fixtures/depend_repair_703/03_exp_blowup_mul_chain.lina"
    ));
    let elapsed_mul = t1.elapsed();
    assert!(
        elapsed_mul.as_millis() < 2000,
        "mul squaring chain regressed: {elapsed_mul:?}"
    );
}

#[cfg(feature = "tensor")]
#[test]
fn repair_703_no_exponential_blowup_tensor_and_depth_70() {
    let t0 = Instant::now();
    run_checks(include_str!(
        "fixtures/depend_repair_703/02_exp_blowup_tensor.lina"
    ));
    let elapsed_18 = t0.elapsed();
    assert!(
        elapsed_18.as_millis() < 2000,
        "tensor N=18 doubling chain regressed: {elapsed_18:?}"
    );

    let t1 = Instant::now();
    run_checks(include_str!(
        "fixtures/depend_repair_703/02b_exp_blowup_tensor_deep.lina"
    ));
    let elapsed_30 = t1.elapsed();
    assert!(
        elapsed_30.as_millis() < 2000,
        "tensor N=30 doubling chain regressed: {elapsed_30:?}"
    );

    run_checks(include_str!(
        "fixtures/depend_repair_703/04_depth_70_sum_where.lina"
    ));
}

#[cfg(feature = "tensor")]
#[test]
fn repair_703_loop_outer_mutations_and_assign_lhs() {
    run_checks(include_str!(
        "fixtures/depend_repair_703/05_loop_mut_valid.lina"
    ));
    run_checks(include_str!(
        "fixtures/depend_repair_703/06_outer_fn_mut_valid.lina"
    ));
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/07_assign_lhs_bad_matmul.lina"),
        "incompatible shapes",
    );
}

#[cfg(feature = "tensor")]
#[test]
fn repair_703_callee_where_user_zeros_slice_dsu_and_cram_kit_cat() {
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/08_callee_where_tensor_fail.lina"),
        "shape contract violated",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/09_callee_where_unguarded_sym_fail.lina"),
        "cannot prove `where` shape contract",
    );
    run_checks(include_str!(
        "fixtures/depend_repair_703/10_user_zeros_not_hijacked.lina"
    ));
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/11_slice_where_oob_fail.lina"),
        "exceeds axis 0 length `2`",
    );
    run_checks(include_str!(
        "fixtures/depend_repair_703/12_dsu_affine_broadcast_valid.lina"
    ));
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/13_where_neg_dim_fail.lina"),
        "negative dimension `-1`",
    );
    run_checks(include_str!(
        "fixtures/depend_repair_703/20_dynamic_preserved_valid.lina"
    ));
    run_checks(include_str!(
        "fixtures/depend_repair_703/21_cat_stack_dynamic_list_valid.lina"
    ));
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/22_cat_empty_literal_fail.lina"),
        "requires at least one tensor",
    );
    // Real 3,200-line Memex `cram-kit.lina` control containing `std::tensor::cat(fparts, 0)!`
    // and `std::tensor::cat(parts, 0)!` on `[Tensor]` parameters.
    compile_ok(include_str!(
        "fixtures/depend_repair_703/cram_kit_control.lina"
    ));
}

#[test]
fn repair_703_zc_imports_schema_compat_generic_structs_and_json() {
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/14_zc_wildcard_import_fail.lina"),
        "expects `sym`",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/15_zc_named_import_fail.lina"),
        "expects field type `int`",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/16_zc_open_schema_mismatch_fail.lina"),
        "zero-copy schema mismatch",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_703/17_zc_evolved_incompatible_prefix_fail.lina"),
        "zero-copy schema evolution mismatch",
    );
    run_checks(include_str!(
        "fixtures/depend_repair_703/18_zc_generic_struct_valid.lina"
    ));
    run_checks(include_str!(
        "fixtures/depend_repair_703/19_zc_json_float_unicode_valid.lina"
    ));
}
