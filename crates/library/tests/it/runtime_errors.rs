// integer overflow
// r[verify lina.int.checked]
test_fail!(
    overflow_faults,
    "let x = 9223372036854775807 + 1; print(x);",
    "let big = 9223372036854775807;
     let x = big + 1;
     print(x);",
    "let a = -9223372036854775807;
     let b = a - 2;
     print(b);",
    "let a = 9223372036854775807;
     let b = a * 2;
     print(b);",
    "let a = -9223372036854775807;
     let b = (a - 1) * -1;
     print(b);",
    "const X = int::MAX + 1; print(X);",
    "const X = int::MIN - 1; print(X);",
    "const X = -int::MIN; print(X);",
    "const X = +int::MIN; print(X);",
    "const X = int::MIN ~/ -1; print(X);",
    "const X = int::MIN mod -1; print(X);",
    "const X = 2 ^ 63; print(X);",
    "const X = (-2) ^ 64; print(X);",
    "const X = 2 ^ int::MAX; print(X);",
    "print(-int::MIN);",
    "print(+int::MIN);",
    "print(int::MIN.abs());",
    "let m = -9223372036854775807 - 1; print(m.abs());",
    "print(int::MIN ~/ -1);",
    "print(int::MIN mod -1);",
    "print(int::MIN rem -1);",
    "const X = int::MIN rem -1; print(X);",
    "print(2 ^ 63);",
    "print((-2) ^ 64);",
    "print(2 ^ int::MAX);",
    "print(int::MIN ^ 2);"
);

// r[verify lina.op.wrap] r[verify lina.int.checked]
#[test]
fn int_wrap_zero_faults_and_mod_abs_overflow_preserved() {
    let zero_cases = [
        ("zero_zero", "let _ = (0).wrap(0);", "0.wrap(0): there is no range to wrap into"),
        ("pos_zero", "let _ = (3).wrap(0);", "3.wrap(0): there is no range to wrap into"),
        ("neg_zero", "let _ = (-1).wrap(0);", "-1.wrap(0): there is no range to wrap into"),
        (
            "min_zero_const",
            "let _ = int::MIN.wrap(0);",
            "-9223372036854775808.wrap(0): there is no range to wrap into",
        ),
        (
            "min_zero_local",
            "let n = -9223372036854775807 - 1; let m = 0; let _ = n.wrap(m);",
            "-9223372036854775808.wrap(0): there is no range to wrap into",
        ),
        (
            "max_zero",
            "let _ = int::MAX.wrap(0);",
            "9223372036854775807.wrap(0): there is no range to wrap into",
        ),
        (
            "helper_zero",
            "fn wrap_in_helper(n: int, m: int) -> int { n.wrap(m) }\nlet _ = wrap_in_helper(int::MIN, 0);",
            "-9223372036854775808.wrap(0): there is no range to wrap into",
        ),
    ];

    for (label, src, expected_msg) in zero_cases {
        let mut vm = vm::Vm::compile(src, library::std)
            .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));
        let err = vm
            .run()
            .expect_err(&format!("{label}: expected wrap(0) InvalidArgument fault"));
        let rt = err
            .downcast_ref::<vm::LocatedRtErr>()
            .unwrap_or_else(|| panic!("{label}: expected LocatedRtErr, got {err:?}"));
        match &rt.kind {
            vm::RtErr::InvalidArgument(msg) => {
                assert_eq!(msg, expected_msg, "{label}: unexpected InvalidArgument message");
            }
            other => panic!("{label}: expected RtErr::InvalidArgument, got {other:?}"),
        }
        if label == "helper_zero" {
            assert!(
                rt.backtrace
                    .iter()
                    .any(|f| f.function.as_deref() == Some("wrap_in_helper")),
                "helper_zero backtrace missing wrap_in_helper frame: {:?}",
                rt.backtrace
            );
        }
    }

    // Preserve checked R0102 overflow on `mod`, `rem`, and `abs` at `i64::MIN`,
    // contrasting directly with `wrap(-1) == 0`.
    let overflow_cases = [
        ("min_mod_neg1_const", "let _ = int::MIN mod -1;"),
        (
            "min_mod_neg1_local",
            "let n = -9223372036854775807 - 1; let m = -1; let _ = n mod m;",
        ),
        ("min_rem_neg1_const", "let _ = int::MIN rem -1;"),
        (
            "min_rem_neg1_local",
            "let n = -9223372036854775807 - 1; let m = -1; let _ = n rem m;",
        ),
        (
            "min_abs_local",
            "let n = -9223372036854775807 - 1; let _ = n.abs();",
        ),
    ];

    for (label, src) in overflow_cases {
        let mut vm = vm::Vm::compile(src, library::std)
            .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));
        let err = vm
            .run()
            .expect_err(&format!("{label}: expected R0102 overflow fault"));
        let rt = err
            .downcast_ref::<vm::LocatedRtErr>()
            .unwrap_or_else(|| panic!("{label}: expected LocatedRtErr, got {err:?}"));
        assert!(
            matches!(rt.kind, vm::RtErr::IntegerOverflow),
            "{label}: expected RtErr::IntegerOverflow, got {:?}",
            rt.kind
        );
        let diag = rt.to_agent_diagnostic();
        assert_eq!(diag.code, "R0102", "{label}: wrong diagnostic code");
        assert_eq!(
            diag.spec_ref.as_deref(),
            Some("lina.int.checked"),
            "{label}: wrong spec_ref"
        );
    }
}

// r[verify lina.int.checked]
#[test]
fn int_min_abs_scalar_and_bulk_trap_with_r0102() {
    let count_bulk_eval = |src: &str| -> usize {
        let (_prog, ir, _sources) =
            vm::Vm::compile_parts_ir(&[("<test>", src)], library::std).expect("compile failed");
        ir.bodies
            .values()
            .map(|b| {
                b.blocks
                    .values()
                    .flat_map(|blk| blk.stream.iter().map(|&id| &b.instructions[id]))
                    .filter(|inst| matches!(inst, compile::Inst::BulkEval { .. }))
                    .count()
            })
            .sum()
    };

    let repro_scalar = "\
fn run_scalar(xs: [int]) -> [int] {
    let out: [int] = [];
    for x in xs {
        out.push(x.abs());
    }
    out
}
let min_i = -9223372036854775807 - 1;
let _ = run_scalar([min_i]);
";
    let repro_bulk = "\
fn run_bulk(xs: [int]) -> [int] {
    for x in xs collect x.abs()
}
let min_i = -9223372036854775807 - 1;
let _ = run_bulk([min_i]);
";

    assert_eq!(
        count_bulk_eval(repro_scalar),
        0,
        "scalar repro must exercise native scalar int::abs, not BulkEval"
    );
    assert!(
        count_bulk_eval(repro_bulk) >= 1,
        "bulk repro must exercise BulkEval"
    );

    let cases = [
        ("direct_const", "let _ = int::MIN.abs();"),
        (
            "computed_local",
            "let min_i = -9223372036854775807 - 1; let _ = min_i.abs();",
        ),
        (
            "helper_scalar",
            "fn f(x: int) -> int { x.abs() }\nlet _ = f(int::MIN);",
        ),
        ("repro_scalar", repro_scalar),
        ("repro_bulk", repro_bulk),
        (
            "mixed_scalar",
            "fn run_scalar(xs: [int]) -> [int] { let out: [int] = []; for x in xs { out.push(x.abs()); } out }\nlet _ = run_scalar([int::MIN + 1, -1, 0, int::MIN]);",
        ),
        (
            "mixed_bulk",
            "fn run_bulk(xs: [int]) -> [int] { for x in xs collect x.abs() }\nlet _ = run_bulk([int::MIN + 1, -1, 0, int::MIN]);",
        ),
        (
            "lifted_helper",
            "fn my_abs(x: int) -> int { x.abs() }\nlet _ = my_abs([int::MIN]);",
        ),
    ];

    for (label, src) in cases {
        let mut vm = vm::Vm::compile(src, library::std)
            .unwrap_or_else(|e| panic!("{label}: compile failed: {e}"));
        let err = vm
            .run()
            .expect_err(&format!("{label}: expected R0102 overflow fault"));
        let rt = err
            .downcast_ref::<vm::LocatedRtErr>()
            .unwrap_or_else(|| panic!("{label}: expected LocatedRtErr, got {err:?}"));
        assert!(
            matches!(rt.kind, vm::RtErr::IntegerOverflow),
            "{label}: expected RtErr::IntegerOverflow, got {:?}",
            rt.kind
        );
        let diag = rt.to_agent_diagnostic();
        assert_eq!(diag.code, "R0102", "{label}: wrong diagnostic code");
        assert_eq!(
            diag.spec_ref.as_deref(),
            Some("lina.int.checked"),
            "{label}: wrong spec_ref"
        );
        assert_eq!(
            diag.message, "integer arithmetic overflowed",
            "{label}: wrong diagnostic message"
        );
        if label == "repro_scalar" {
            assert!(
                rt.backtrace
                    .iter()
                    .any(|f| f.function.as_deref() == Some("run_scalar")),
                "repro_scalar backtrace missing run_scalar frame: {:?}",
                rt.backtrace
            );
        }
        if label == "repro_bulk" {
            assert!(
                rt.backtrace
                    .iter()
                    .any(|f| f.function.as_deref() == Some("run_bulk")),
                "repro_bulk backtrace missing run_bulk frame: {:?}",
                rt.backtrace
            );
        }
    }
}

// r[verify lina.int.checked]
test_fail!(
    array_sum_int_overflow_faults_cleanly,
    "print([int::MAX, 1].sum());",
    "print([int::MAX, 1, -1].sum());",
    "print([int::MIN, -1, 1].sum());",
    "print([[int::MAX, 1, -1]].sum());",
    "print([[int::MIN, -1, 1]].sum());",
);

// divide / modulo by zero (the integer floor-div operator is ~/)
test_fail!(
    div_mod_by_zero_faults,
    "print(5 ~/ 0);",
    "let d = 0; print(5 ~/ d);",
    "print(5 mod 0);",
    "let d = 0; print(7 mod d);"
);

// array index out of bounds
test_fail!(
    index_out_of_bounds_faults,
    "let a = [0]; print(a[10]);",
    "let a = [0]; print(a[-1]);",
    "let a = [1, 2, 3]; let i = -5; print(a[i]);",
    "let a: [int] = []; print(a[0]);",
    "let a = [1, 2, 3]; print(a[3]);"
);

// unwrapping null / a missing dict key with !
test_fail!(
    unwrap_null_faults,
    "let x: int? = null; print(x!);",
    r#"let d = { a : 1 }; print(d["missing"]!);"#
);

// unwrapping a raised result with !
test_fail!(
    unwrap_raised_result,
    "fn f() -> int! { raise \"e\" }
     print(f()!);",
    "fn f() -> ()! { raise \"e\" }
     f()!;"
);

// ()! unwraps clean: ()'s repr is Null but the unwrap must not fault on success
test_run!(
    unwrap_unit_result,
    "fn f() -> ()! { return () }",
    "f()!" => "null",
    "f() absolve |_| ()" => "null"
);
test_run!(
    unwrap_unit_raised_absolve,
    "fn f() -> ()! { raise \"e\" }",
    "f() absolve |_| ()" => "null"
);

// `expr?` in a `T?` function: a raise or a null hands back null early
// (the full table is in tests/it/propagate.rs)
test_run!(
    propagate_in_option_fn,
    "fn raises() -> int! { raise \"e\" }
     fn gives() -> int! { return 5 }
     fn via_raise() -> int? { raises()? + 1 }
     fn via_give() -> int? { gives()? + 1 }",
    "via_raise()" => "null",
    "via_give()" => "6"
);

// match panic terminator (trailing `!`) reached
test_fail!(
    match_panic_terminator_reached,
    r#"let n = 5;
     let x = match n {
       1 => "one",
       2 => "two",
       ! ,
     };
     print(x);"#
);

// invalid bit shift (>= 64, or negative)
test_fail!(
    invalid_shift_faults,
    "print(1 << 64);",
    "let s = 64; print(1 << s);",
    "let s = -1; print(1 << s);",
    "let s = 64; print(256 >> s);"
);

// user panic / todo fault
test_fail!(
    user_panic_todo_faults,
    r#"panic("boom");"#,
    r#"let x = panic("nope"); print(x);"#,
    r#"print(todo("not done yet"));"#
);

// out-of-range int into a narrow/unsigned native param panics the host instead of faulting
test_fail!(
    native_arg_out_of_range_ices,
    "print(\"abc\".repeat(-3));",
    "print((3.14).format(-1));"
);

// native math/string ops fault cleanly
test_fail!(
    native_extreme_arg_ices,
    "print(\"abc\".repeat(9000000000000000000));",
    "print((3.14).format(9000000000000000000));",
    "print((5).clamp(10, 2));"
);
