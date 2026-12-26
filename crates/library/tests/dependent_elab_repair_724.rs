//! End-to-end integration regressions for #724 dependent elaboration repairs:
//! - Blocker #2: `inout` parameter mutations (`&k`, `&t`, loop prepass, transitive global `inout`)
//! - Blocker #3: closure captures mutated after definition (direct assignment, `inout`, and loops)
//! - Preservation of real static compile-time rejections for unmutated bindings.

#[cfg(feature = "tensor")]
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

#[cfg(feature = "tensor")]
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
fn repair_724_inout_valid_and_runtime_checked() {
    run_checks(include_str!(
        "fixtures/depend_repair_724/01_inout_valid_and_runtime_checked_724.lina"
    ));
}

#[cfg(feature = "tensor")]
#[test]
fn repair_724_closure_mutated_captures_valid_and_runtime_checked() {
    run_checks(include_str!(
        "fixtures/depend_repair_724/02_closure_mutated_capture_724.lina"
    ));
}

#[cfg(feature = "tensor")]
#[test]
fn repair_724_preserves_real_static_negatives() {
    assert_compile_fail(
        include_str!("fixtures/depend_repair_724/03_unmutated_closure_static_fail_724.lina"),
        "incompatible shapes",
    );
    assert_compile_fail(
        include_str!("fixtures/depend_repair_724/04_unrelated_inout_static_fail_724.lina"),
        "incompatible shapes",
    );
    assert_compile_fail(
        include_str!(
            "fixtures/depend_repair_724/05_unmutated_global_across_local_inout_fail_724.lina"
        ),
        "incompatible shapes",
    );
}
