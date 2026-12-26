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
    "print(int::MIN ~/ -1);",
    "print(int::MIN mod -1);",
    "print(2 ^ 63);",
    "print((-2) ^ 64);",
    "print(2 ^ int::MAX);",
    "print(int::MIN ^ 2);"
);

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
