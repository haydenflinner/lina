//! Integration tests for native bulk `f64` array operations on `[float]`
//! (`add_scaled`, `scale`, `scaled`, `add_elem`, `sub_elem`, `mul_elem`,
//! `div_elem`, `add_scalar`, `clamp_elem`, `diff`, `abs_sum`, `abs_diff_sum`).

#[test]
fn the_float_array_bulk_checks_pass() {
    let source = include_str!("../float_array_bulk.lina");
    let mut vm = vm::Vm::compile(source, library::std)
        .unwrap_or_else(|e| panic!("tests/float_array_bulk.lina did not compile: {e:?}"));
    let results = vm.run_tests();
    assert!(results.len() >= 35, "only {} checks ran", results.len());
    let failed: Vec<_> = results.iter().filter(|r| !r.passed()).collect();
    assert!(failed.is_empty(), "{failed:?}");
}

test_run!(
    add_scaled_separate_rounding_and_chunk_tails,
    r#"
    use std::bits;
    let eps = float::EPSILON;
    let a = 1.0 + eps;
    let acc = -(1.0 + 2.0 * eps);

    // Lengths covering 0, 1, 2, 3, 4 (exact SIMD block), 5, 7, 8, 9, 13.
    let all_exact = true;
    for n in [0, 1, 2, 3, 4, 5, 7, 8, 9, 13] {
        let dst = array::new_filled(acc, n);
        let src = array::new_filled(a, n);
        dst.add_scaled(a, src);
        for i in 0..n {
            if bits::f64_to_bits(dst[i]) != bits::f64_to_bits(0.0) {
                all_exact = false;
            }
        }
    }
    "#,
    "all_exact" => "true",
);

test_run!(
    float_array_compacted_f32_and_demoted_stores,
    r#"
    // Compacted F32 column widens cleanly on write and reads cleanly as f64.
    let c1 = __compact_column([1.0, 2.0, 3.0, 4.0, 5.0], 32);
    let c2 = __compact_column([0.5, 1.0, 1.5, 2.0, 2.5], 32);
    let sum_c = c1.add_elem(c2);
    let dst_c = __compact_column([10.0, 20.0, 30.0, 40.0, 50.0], 32);
    dst_c.add_scaled(2.0, c2);
    dst_c.scale(0.5);

    // Scale preserves COW isolation when called on a view slice.
    let base = [2.0, 4.0, 6.0, 8.0];
    let view = base[1..4];
    view.scale(0.5);
    "#,
    "sum_c" => "[1.5, 3.0, 4.5, 6.0, 7.5]",
    "dst_c" => "[5.5, 11.0, 16.5, 22.0, 27.5]",
    "base" => "[2.0, 4.0, 6.0, 8.0]",
    "view" => "[2.0, 3.0, 4.0]",
);

test_run!(
    float_array_ieee754_special_values,
    r#"
    let z = [1.0, -1.0, 0.0].div_elem([0.0, 0.0, 0.0]);
    let s = [float::INF, float::NEG_INF, 2.0].scaled(0.5);
    let cl = [float::NEG_INF, -1.0, 2.0, float::INF].clamp_elem(0.0, 1.0);
    "#,
    "z[0].is_infinite() && z[0] > 0.0" => "true",
    "z[1].is_infinite() && z[1] < 0.0" => "true",
    "z[2].is_nan()" => "true",
    "s[0].is_infinite() && s[1].is_infinite() && s[2] == 1.0" => "true",
    "cl" => "[0.0, 0.0, 1.0, 1.0]",
);

test_run!(
    float_array_preserves_existing_list_plus_minus_semantics,
    r#"
    // `+` and `-` remain Z-set list concatenation / removal, unaffected by add_elem / sub_elem.
    let cat = [1.0, 2.0] + [3.0, 4.0];
    let rem = [1.0, 2.0, 3.0] - [2.0];
    let el_add = [1.0, 2.0].add_elem([3.0, 4.0]);
    let el_sub = [1.0, 2.0].sub_elem([3.0, 4.0]);
    "#,
    "cat" => "[1.0, 2.0, 3.0, 4.0]",
    "rem" => "[1.0, 3.0]",
    "el_add" => "[4.0, 6.0]",
    "el_sub" => "[-2.0, -2.0]",
);

// Length mismatch leaves destination unchanged on `add_scaled`.
#[test]
fn add_scaled_length_mismatch_does_not_mutate_receiver() {
    let src = r#"
        let out = [1.0, 2.0, 3.0];
        out.add_scaled(2.0, [4.0, 5.0]);
    "#;
    let mut vm = vm::Vm::compile(src, library::std).expect("compiles");
    let err = vm.run().expect_err("length mismatch must fail");
    let msg = format!("{err:?}");
    assert!(msg.contains("3 and 2"), "unexpected error: {msg}");
    let out = vm.resolve_name("out").expect("out binding survives fault");
    assert_eq!(format!("{out}"), "[1.0, 2.0, 3.0]");
}

test_fail!(
    float_array_length_mismatch_errors,
    "let a = [1.0, 2.0]; a.add_scaled(1.0, [3.0]);",
    "let a = [1.0, 2.0]; a.add_scaled(1.0, []);",
    "let e: [float] = []; e.add_scaled(1.0, [1.0]);",
    "let _ = [1.0, 2.0].add_elem([3.0]);",
    "let _ = [1.0, 2.0].sub_elem([3.0, 4.0, 5.0]);",
    "let _ = [1.0].mul_elem([]);",
    "let _ = [].div_elem([1.0]);",
    "let _ = [1.0, 2.0].abs_diff_sum([1.0]);",
);

test_fail!(
    float_array_clamp_invalid_bounds_errors,
    "let _ = [1.0, 2.0].clamp_elem(2.0, 1.0);",
    "let e: [float] = []; let _ = e.clamp_elem(2.0, 1.0);",
    "let _ = [1.0].clamp_elem(float::NAN, 1.0);",
    "let _ = [1.0].clamp_elem(0.0, float::NAN);",
    "let e: [float] = []; let _ = e.clamp_elem(float::NAN, 1.0);",
);

test_fail!(
    float_array_const_and_iteration_mutation_guards,
    "const xs = [1.0, 2.0]; xs.add_scaled(2.0, [3.0, 4.0]);",
    "const xs: [float] = []; xs.add_scaled(2.0, []);",
    "const xs = [1.0, 2.0]; xs.scale(2.0);",
    "const xs: [float] = []; xs.scale(2.0);",
    "let xs = [1.0, 2.0]; let ys = [3.0, 4.0]; for x in xs { xs.add_scaled(1.0, ys); }",
    "let xs = [1.0, 2.0]; for x in xs { xs.scale(2.0); }",
);

test_fail!(
    float_array_type_rejections,
    "let xs = [1, 2]; xs.add_scaled(1.0, [3, 4]);",
    "let xs = [1.0, 2.0]; let ys = [3, 4]; xs.add_scaled(1.0, ys);",
    "let xs = [1, 2]; xs.scale(2.0);",
    "let _ = [1, 2].scaled(2.0);",
    "let _ = [1, 2].add_elem([3, 4]);",
    "let _ = [1, 2].diff();",
    "let _ = [1, 2].abs_sum();",
    r#"let _ = ["a", "b"].abs_diff_sum(["c", "d"]);"#,
);
