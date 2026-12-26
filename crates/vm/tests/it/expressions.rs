use vm::Captured::*;

test_vm!(
    literals,
    "true" => Bool(true),
    "false" => Bool(false),
    "1" => Int(1),
    "0xf" => Int(15),
    "0.5" => Float(0.5),
    "\"foo\"" => str!("foo"),
    "[0]" => array!(Int(0)),
    "(0,)" => array!(Int(0)),
    "{ foo: 0 }" => dict!({
        foo: Int(0)
    }),
);

test_vm!(
    null_value,
    "let n: int? = null;",
    "n" => Null
);

test_vm!(
    unit_is_runtime_null,
    "fn foo() {}",
    "foo()" => Null
);

test_vm!(
    grouping,
    "(0)" => Int(0)
);

test_vm!(
    // `-` continues an identifier (kebab-case) only when it sits directly between two identifier
    // chars with no whitespace on either side -- that's what disambiguates it from subtraction,
    // which needs spaces around the `-`. See crates/parse/src/tests/lex_tokens.rs for the
    // lexer-level cases this rests on.
    kebab_case_identifiers,
    "let my-var = 5; let other-var = 3;",
    "my-var" => Int(5),
    "my-var - other-var" => Int(2),
);

test_vm!(
    block,
    "{ 0 }" => Int(0),
    "{ let a = 0; { let b = 1; a + b } }" => Int(1),
);

test_vm!(
    scope_shadows_inner,
    "let a = 0;
    {
        let a = 5;
    }",
    "a" => Int(0),
);

test_vm!(
    scope_assigns_outer,
    "let a = 0;
    {
        a = 5;
    }",
    "a" => Int(5),
);

test_vm!(
    block_propagates_compound_assign,
    "let a = 10;
     {
        a += 5;
     }",
    "a" => Int(15),
);

test_vm!(
    equality,
    "0 == 0" => Bool(true),
    "0 == 1" => Bool(false),
    "0 != 1" => Bool(true),
    "0 > 0" => Bool(false),
    "0 >= 0" => Bool(true),
    "0 < 0" => Bool(false),
    "0 <= 0" => Bool(true),
    r#""foo" == "foo""# => Bool(true),
    r#""foo" == "bar""# => Bool(false),
    r#""good_song" != "logical""# => Bool(true),
);

// bool operands via params (so they aren't const-folded) exercise the BoolEq/BoolNe ops
test_vm!(
    bool_equality,
    "fn eq(a: bool, b: bool) -> bool { a == b }
     fn ne(a: bool, b: bool) -> bool { a != b }",
    "eq(true, true)" => Bool(true),
    "eq(true, false)" => Bool(false),
    "ne(true, false)" => Bool(true),
    "ne(false, false)" => Bool(false),
);

test_vm!(
    // r[verify lina.num.div]
    arithmetic,
    r#""foo" + "bar""# => str!("foobar"),
    "0.5 + 0.5" => Float(1.0),
    "0.5 - 0.5" => Float(0.0),
    "0.5 * 2.0" => Float(1.0),
    "2.0 / 2.0" => Float(1.0),
    "5.0 ~/ 2.0" => Float(2.0),
    "0 + 1" => Int(1),
    "0 - 1" => Int(-1),
    "0 * 2" => Int(0),
    "5 ~/ 2" => Int(2),
    "5 mod 2" => Int(1),
    "-5 + 3" => Int(-2),
    "5 + -3" => Int(2),
    "-1.0 + 2.0" => Float(1.0),
);

// `/` is always float, even on two ints that divide evenly
test_vm!(
    slash_always_float,
    "10 / 5" => Float(2.0),
    "1 / 4" => Float(0.25),
    "10 / 4" => Float(2.5),
);

test_vm!(
    slash_result_is_float_typed,
    "let r = 10 / 2;",
    "r + 0.5" => Float(5.5),
);

// `~/` floor-divides within the operand domain: int stays int, float stays float
test_vm!(
    floordiv_stays_in_domain,
    "5 ~/ 2" => Int(2),
    "7 ~/ 3" => Int(2),
    "5.0 ~/ 2.0" => Float(2.0),
);

test_vm!(
    int_float_mixed,
    "1 + 2.0" => Float(3.0),
    "2.0 + 1" => Float(3.0),
    "1 < 2.0" => Bool(true),
    "2.0 > 1" => Bool(true),
    "1.0 == 1" => Bool(true),
    "1 == 1.0" => Bool(true),
);

// whole floats print without a trailing `.0` (heap.rs uses `{f}`)
test_vm!(
    whole_float_prints_bare,
    "2.0 + 2.0" => Float(4.0),
    "8.0 / 2.0" => Float(4.0),
    "3.0 * 3.0" => Float(9.0),
);

// float div-by-zero yields inf, no fault
test_vm!(
    float_div_zero_is_inf,
    "let r = 1.0 / 0.0;",
    "r > 1.0e9 || r == r" => Bool(true),
);

// `mod` sign follows the lhs
test_vm!(
    mod_sign_follows_lhs,
    "5 mod 2" => Int(1),
    "-5 mod 3" => Int(-2),
    "5 mod -3" => Int(2),
    "-5 mod -3" => Int(-2),
    "-5.0 mod 3.0" => Float(-2.0),
    "5.0 mod -3.0" => Float(2.0),
);

test_vm!(
    tuple_arithmetic,
    r#"("foo", "fizz") + ("bar", "buzz")"# => array!(str!("foobar"), str!("fizzbuzz")),
    "(0.5, 9.0) + (0.5, 1.0)" => array!(Float(1.0), Float(10.0)),
    "(0.5, 10.0) - (0.5, 6.0)" => array!(Float(0.0), Float(4.0)),
    "(0.5, 5.0) * (2.0, 4.0)" => array!(Float(1.0), Float(20.0)),
    "(2.0, 3.0) / (2.0, 0.5)" => array!(Float(1.0), Float(6.0)),
    "(5.0, 5.0) ~/ (2.0, 3.0)" => array!(Float(2.0), Float(1.0)),
    "(5, 5) mod (2, 3)" => array!(Int(1), Int(2)),
    "(0, 0) + (1, 2)" => array!(Int(1), Int(2)),
    "(5, 4) - (1, 2)" => array!(Int(4), Int(2)),
    "(0, 1) * (2, 5)" => array!(Int(0), Int(5)),
    "(2, 4) / (2, 1)" => array!(Float(1.0), Float(4.0)),
    "(5, 10) ~/ (2, 2)" => array!(Int(2), Int(5)),
    "(5, 10) mod (2, 1)" => array!(Int(1), Int(0)),
    "(10, 10) * 2" => array!(Int(20), Int(20)),
    "(10, 10) / 2" => array!(Float(5.0), Float(5.0)),
);

test_vm!(
    unary,
    "-(1.1)" => Float(-1.1),
    "+1.0" => Float(1.0),
    "-1" => Int(-1),
    "+1" => Int(1),
    "+(-1)" => Int(1),
    "!true" => Bool(false),
);

test_vm!(
    bit_not,
    "~0" => Int(-1),
    "~5" => Int(-6),
    "~-1" => Int(0),
);

test_vm!(
    bit_ops_combined,
    "(0xff & 0xf0) | 0x0f" => Int(0xff),
    "0xff ⊕ 0xff" => Int(0),
);

test_vm!(
    shifts,
    "1 << 4" => Int(16),
    "16 >> 2" => Int(4),
    "1 << 0" => Int(1),
);

test_vm!(
    // r[verify lina.int.range]
    hex_literals,
    "0xff" => Int(255),
    "0xFF" => Int(255),
    "0xFFFF" => Int(65535),
    "0x7FFFFFFFFFFFFFFF" => Int(9223372036854775807),
    "-0xff" => Int(-255),
);

test_vm!(
    // r[verify lina.int.range]
    underscore_separators,
    "1_000" => Int(1000),
    "1_000_000" => Int(1000000),
    "1_000.5" => Float(1000.5),
);

test_vm!(
    int_boundaries,
    "9223372036854775807" => Int(9223372036854775807),
);

test_vm!(
    int_min_via_subtraction,
    "let big = 9223372036854775807;
     let m = -big - 1;",
    "m" => Int(-9223372036854775808),
);

test_vm!(
    assignment,
    "let a = 0;
    a = 1;",
    "a" => Int(1),
);

test_vm!(
    compound_assignment,
    "let a = 10;
     a -= 3;
     a *= 2;
     a %= 5;",
    "a" => Int(4),
);

test_vm!(
    plus_equal,
    "let a = 0;
    a += 1;",
    "a" => Int(1)
);

test_vm!(
    plus_equal_str,
    "let a = \"foo\";
    a += \"bar\";",
    "a" => str!("foobar")
);

test_vm!(
    bool_precedence,
    "true && true || false" => Bool(true),
    "false || true && true" => Bool(true),
    "true && false" => Bool(false),
);

// `&&` / `||` don't evaluate their rhs once the result is settled
test_vm!(
    bool_short_circuits,
    "fn boom() -> bool { raise_it() }
     fn raise_it() -> bool { true }
     let a = false && boom();
     let b = true || boom();",
    "a" => Bool(false),
    "b" => Bool(true),
);

test_vm!(
    fstring_literal_only,
    r#"f"hello""# => str!("hello"),
);

test_vm!(
    fstring_with_int,
    r#"let a = 0;"#,
    r#"f"{a} and {1 + 1}""# => str!("0 and 2"),
);

test_vm!(
    fstring_with_str,
    r#"let name = "world";"#,
    r#"f"hello {name}!""# => str!("hello world!"),
);

test_vm!(
    fstring_brace_escapes,
    "let n = 3;",
    // r[verify lina.str.fstring]
    "f\"{{{n}}}\"" => str!(r#"{3}"#),
    "f\"{{x}}\"" => str!(r#"{x}"#),
);

// `\{` / `\}` are an alternate brace escape -- the form `fodder/ty.mim` uses for `~\{ T \}`
test_vm!(
    fstring_backslash_brace_escapes,
    r#"let t = "int";"#,
    r#"f"\{ {t} \}""# => str!("{ int }"),
    r#"f"~\{ {t} \}""# => str!("~{ int }"),
);

// the two brace-escape forms mix freely in one string
test_vm!(
    fstring_brace_escape_forms_mix,
    r#"f"\{ {{ \} }}""# => str!("{ { } }"),
);

test_vm!(
    array_membership,
    "let a = [0];",
    "0 in a" => Bool(true),
    "0 !in a" => Bool(false),
);
test_vm!(
    dict_membership,
    "let a = { foo: 0 };",
    "\"foo\" in a" => Bool(true),
    "\"foo\" !in a" => Bool(false),
);
test_vm!(
    str_membership,
    "let a = \"foo\";",
    "\"f\" in a" => Bool(true),
    "\"f\" !in a" => Bool(false),
);

// regular (non-f) strings keep `\{` / `\}` verbatim -- braces aren't special outside f-strings
test_vm!(
    plain_string_keeps_backslash_braces,
    r#""\{ hi \}""# => str!(r#"\{ hi \}"#),
);

test_vm!(
    array_structural_inequality,
    "[1, 2, 3] != [1, 2, 3]" => Bool(false),
);

test_vm!(
    array_structural_inequality_differs,
    "[1, 2, 3] != [1, 2, 4]" => Bool(true),
);

test_vm!(
    nested_array_structural_eq,
    "[[1, 2], [3, 4]] != [[1, 2], [3, 4]]" => Bool(false),
);

test_vm!(
    dict_structural_eq,
    "({ a: 1, b: 2 }) == ({ a: 1, b: 2 })" => Bool(true),
);

// order-independent
test_vm!(
    dict_structural_eq_reordered,
    "({ a: 1, b: 2 }) == ({ b: 2, a: 1 })" => Bool(true),
);

test_vm!(
    dict_structural_neq,
    "({ a: 1 }) == ({ a: 2 })" => Bool(false),
);

test_vm!(
    instance_structural_eq,
    "struct P { x: int, y: int }
     let a = P { x = 1, y = 2 };
     let b = P { x = 1, y = 2 };",
    "a == b" => Bool(true),
);

test_vm!(
    instance_structural_neq,
    "struct P { x: int, y: int }
     let a = P { x = 1, y = 2 };
     let b = P { x = 1, y = 9 };",
    "a == b" => Bool(false),
);

// nested struct fields compare recursively
test_vm!(
    nested_instance_structural_eq,
    "struct Inner { v: int }
     struct Outer { i: Inner }
     let a = Outer { i = Inner { v = 5 } };
     let b = Outer { i = Inner { v = 5 } };",
    "a == b" => Bool(true),
);

// `==` is structural (one bool) on every type — it used to broadcast over lists
test_vm!(
    list_equality_is_structural,
    "[1, 2] == [1, 2]" => Bool(true),
    "[1, 2] == [5, 6]" => Bool(false),
    "[1, 2] == [2, 1]" => Bool(false),
    "[[1], [2]] == [[1], [2]]" => Bool(true),
    "[1, 2] != [1, 2]" => Bool(false)
);

// an arm (or else branch) that is already `T?` after a plain `T` one widens the join to `T?`,
// as a literal `null` arm does
test_vm!(
    option_branch_after_plain_branch_widens,
    "fn f(b: bool, o: int?) -> int? { match b { true => 1, false => o } }\nfn g(b: bool, o: int?) -> int? { if b { 1 } else { o } }\nfn h(b: bool, o: int?) -> int? { match b { false => o, true => 1 } }",
    "f(true, null)" => Int(1),
    "f(false, null)" => Null,
    "f(false, 7)" => Int(7),
    "g(false, null)" => Null,
    "g(true, null)" => Int(1),
    "h(true, null)" => Int(1)
);

// a type error inside a later match arm nested in another match arm is reported, not swallowed
// into an emitter panic
test_fail!(
    nested_match_arm_error_is_reported,
    "fn h() -> int? { null }\nfn g(l: int, a: int) -> int? { match l { 0 => null, _ => { match h() { null => a, m => if a > m { a } else { m } } } } }"
);

// `len` on a value without one is a runtime error, not a VM abort
test_fail!(
    len_of_null_is_an_error,
    "let x: str? = null; let n = x!.len();",
    "fn f(s: str?) -> int { s.len() }"
);

// reading or writing a field of `null` is a runtime error, not a VM abort
test_fail!(
    field_of_null_is_an_error,
    "struct P { a: int }\nlet p: P? = null;\nlet x = p!.a;",
    "struct P { a: int }\nlet p: P? = null;\np!.a = 1;"
);

// a type name declared twice (two scripts each defining `Shape`) resolves, at each use, to the most
// recent declaration before it -- reading order
test_vm!(
    redeclared_types_resolve_by_reading_order,
    "struct P { a: int }
     fn first() -> int { let p = P { a = 1 }; p.a }
     struct P { b: int }
     fn second() -> int { let p = P { b = 2 }; p.b }",
    "first()" => Int(1),
    "second()" => Int(2)
);

test_vm!(
    a_later_enum_shadows_an_earlier_struct,
    "struct S { a: int }
     fn old() -> int { let s = S { a = 5 }; s.a }
     enum S { X, Y { n: int } }
     fn new() -> int { let v = S::Y { n = 7 }; match v { S::X => 0, S::Y { n } => n } }",
    "old()" => Int(5),
    "new()" => Int(7)
);

// `use "page";` compiles (the host splices that script in beforehand); the compiler ignores it
test_vm!(
    use_a_host_script_is_accepted,
    "use \"some-page\";\nfn f() -> int { 3 }",
    "f()" => Int(3)
);

// `if` is an operand too: `a + if c { 1 } else { 0 }` reads the `if` as the
// right side of the `+`, like `let x = if …` already did -- the old parse
// refused it with "expected expression" (r[verify lina.expr.operand-kw]).
test_vm!(
    if_as_infix_operand,
    "let a = 1
     let c = true
     let total = a + if c { 1 } else { 0 }",
    "total" => Int(2),
);

test_vm!(
    shift_const_literal_dynamic_dead_branch_parity,
    "const C_L0 = 1 << 0;
     const C_L63 = 1 << 63;
     const C_LMIN = (-9223372036854775807 - 1) << 1;
     const C_R0 = 1 >> 0;
     const C_R63 = -1 >> 63;
     const C_RMIN = (-9223372036854775807 - 1) >> 63;
     const C_DEAD_L = if false { 1 << 64 } else { 7 };
     const C_DEAD_R = if true { 7 } else { 1 >> 64 };
     const C_DEAD_NEG = if false { 1 << -1 } else { 7 };
     fn dshl(a: int, b: int) -> int { a << b }
     fn dshr(a: int, b: int) -> int { a >> b }
     fn pick(cond: bool, k: int) -> int { if cond { 1 << k } else { 7 } }
     const C_DEAD_FN = pick(false, 64);
     const C_OK_FN = pick(true, 63);
     let m = -9223372036854775807 - 1;",
    "C_L0 == (1 << 0) && C_L0 == dshl(1, 0)" => Bool(true),
    "C_L63 == (1 << 63) && C_L63 == dshl(1, 63)" => Bool(true),
    "C_LMIN == (m << 1) && C_LMIN == dshl(m, 1) && C_LMIN == 0" => Bool(true),
    "C_R0 == (1 >> 0) && C_R0 == dshr(1, 0)" => Bool(true),
    "C_R63 == (-1 >> 63) && C_R63 == dshr(-1, 63) && C_R63 == -1" => Bool(true),
    "C_RMIN == (m >> 63) && C_RMIN == dshr(m, 63) && C_RMIN == -1" => Bool(true),
    "C_DEAD_L == (if false { 1 << 64 } else { 7 }) && C_DEAD_L == 7" => Bool(true),
    "C_DEAD_R == (if true { 7 } else { 1 >> 64 }) && C_DEAD_R == 7" => Bool(true),
    "C_DEAD_NEG == (if false { 1 << -1 } else { 7 }) && C_DEAD_NEG == 7" => Bool(true),
    "C_DEAD_FN == pick(false, 64) && C_DEAD_FN == 7" => Bool(true),
    "C_OK_FN == pick(true, 63) && C_OK_FN == C_L63" => Bool(true),
    "false && ((1 << 64) == 0)" => Bool(false),
    "true || ((1 >> 64) == 0)" => Bool(true),
);

#[test]
fn shift_invalid_const_literal_dynamic_and_error_order() {
    use vm::Vm;
    let check_err = |src: &str, needle: &str| {
        let err = match Vm::execute(src, |_| {}) {
            Ok(_) => panic!("expected failure for `{src}`"),
            Err(err) => err,
        };
        let msg = err.0.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };

    // Const invalid shifts fail at compile time with InvalidShift.
    for src in [
        "const X = 1 << 64; let TEST_VALUE = X;",
        "const X = 1 >> 64; let TEST_VALUE = X;",
        "const X = 1 << 65; let TEST_VALUE = X;",
        "const X = 1 >> 65; let TEST_VALUE = X;",
        "const X = 1 << 100; let TEST_VALUE = X;",
        "const X = 1 >> 100; let TEST_VALUE = X;",
        "const X = 1 << 4294967295; let TEST_VALUE = X;",
        "const X = 1 >> 4294967295; let TEST_VALUE = X;",
        "const X = 1 << 4294967296; let TEST_VALUE = X;",
        "const X = 1 >> 4294967296; let TEST_VALUE = X;",
        "const X = 1 << -1; let TEST_VALUE = X;",
        "const X = 1 >> -1; let TEST_VALUE = X;",
        "const X = 0 << 64; let TEST_VALUE = X;",
        "const X = 0 >> 64; let TEST_VALUE = X;",
    ] {
        check_err(src, "attempted to shift by an invalid integer");
    }

    // Ordinary literal and dynamic invalid shifts fail at runtime with RtErr::InvalidShift.
    for src in [
        "let x = 1 << 64;",
        "let x = 1 >> 64;",
        "let x = 1 << 65;",
        "let x = 1 >> 65;",
        "let x = 1 << 4294967295;",
        "let x = 1 << 4294967296;",
        "let x = 1 << -1;",
        "let x = 1 >> -1;",
        "let x = 0 << 64;",
        "let x = 0 >> 64;",
        "fn f(a: int, b: int) -> int { a << b } let x = f(1, 64);",
        "fn f(a: int, b: int) -> int { a >> b } let x = f(1, 64);",
        "fn f(a: int, b: int) -> int { a << b } let x = f(1, -1);",
        "fn f(a: int, b: int) -> int { a >> b } let x = f(1, 4294967296);",
    ] {
        check_err(src, "shift amount out of range");
    }

    // Error order preserved across const and runtime.
    check_err(
        "const X = (1 << 64) + (1 ~/ 0); let y = X;",
        "attempted to shift by an invalid integer",
    );
    check_err(
        "const X = (1 ~/ 0) + (1 << 64); let y = X;",
        "attempted to divide by zero",
    );
    check_err("let x = (1 << 64) + (1 ~/ 0);", "shift amount out of range");
    check_err("let x = (1 ~/ 0) + (1 << 64);", "divided by zero");
}

test_vm!(
    const_logical_short_circuit_matches_native_vm,
    "const C_AND_WIDE_L = false && ((1 << 64) == 0);
     const C_AND_WIDE_R = false && ((1 >> 64) == 0);
     const C_AND_NEG_L = false && ((1 << -1) == 0);
     const C_AND_NEG_R = false && ((1 >> -1) == 0);
     const C_AND_DIV = false && ((1 ~/ 0) == 0);
     const C_OR_WIDE_L = true || ((1 << 64) == 0);
     const C_OR_WIDE_R = true || ((1 >> 64) == 0);
     const C_OR_NEG_L = true || ((1 << -1) == 0);
     const C_OR_NEG_R = true || ((1 >> -1) == 0);
     const C_OR_DIV = true || ((1 ~/ 0) == 0);
     const C_VALID_AND_T = true && ((1 << 63) < 0);
     const C_VALID_AND_F = true && ((1 << 0) == 2);
     const C_VALID_OR_T = false || ((-1 >> 63) == -1);
     const C_VALID_OR_F = false || ((1 >> 63) == 1);
     fn dyn_and(x: bool) -> bool { x && ((1 << 64) == 0) }
     fn dyn_or(x: bool) -> bool { x || ((1 >> 64) == 0) }
     fn dyn_and_neg(x: bool) -> bool { x && ((1 << -1) == 0) }
     fn dyn_or_neg(x: bool) -> bool { x || ((1 >> -1) == 0) }",
    "C_AND_WIDE_L == (false && ((1 << 64) == 0)) && C_AND_WIDE_L == dyn_and(false) && !C_AND_WIDE_L" => Bool(true),
    "C_AND_WIDE_R == (false && ((1 >> 64) == 0)) && !C_AND_WIDE_R" => Bool(true),
    "C_AND_NEG_L == (false && ((1 << -1) == 0)) && C_AND_NEG_L == dyn_and_neg(false) && !C_AND_NEG_L" => Bool(true),
    "C_AND_NEG_R == (false && ((1 >> -1) == 0)) && !C_AND_NEG_R" => Bool(true),
    "C_AND_DIV == (false && ((1 ~/ 0) == 0)) && !C_AND_DIV" => Bool(true),
    "C_OR_WIDE_L == (true || ((1 << 64) == 0)) && C_OR_WIDE_L" => Bool(true),
    "C_OR_WIDE_R == (true || ((1 >> 64) == 0)) && C_OR_WIDE_R == dyn_or(true) && C_OR_WIDE_R" => Bool(true),
    "C_OR_NEG_L == (true || ((1 << -1) == 0)) && C_OR_NEG_L" => Bool(true),
    "C_OR_NEG_R == (true || ((1 >> -1) == 0)) && C_OR_NEG_R == dyn_or_neg(true) && C_OR_NEG_R" => Bool(true),
    "C_OR_DIV == (true || ((1 ~/ 0) == 0)) && C_OR_DIV" => Bool(true),
    "C_VALID_AND_T && !C_VALID_AND_F && C_VALID_OR_T && !C_VALID_OR_F" => Bool(true),
);

#[test]
fn const_and_runtime_logical_errors_and_invalid_shift_label() {
    use vm::Vm;
    let run_err = |src: &str| match Vm::execute(src, |_| {}) {
        Ok(_) => panic!("expected failure for `{src}`"),
        Err(err) => (err.0.to_string(), format!("{:?}", err.0)),
    };

    // Runtime InvalidShift diagnostic label states 0..63, not "unsigned 32 bit".
    for src in [
        "let x = 1 << 64;",
        "let x = 1 >> 64;",
        "let x = 1 << -1;",
        "fn f(a: int, b: int) -> int { a << b } let x = f(1, 64);",
        "fn f(x: bool) -> bool { x && ((1 << 64) == 0) } let y = f(true);",
        "fn f(x: bool) -> bool { x || ((1 >> -1) == 0) } let y = f(false);",
        "let x = true && ((1 << 64) == 0);",
        "let x = false || ((1 >> -1) == 0);",
        "let x = ((1 << 64) == 0) && ((1 ~/ 0) == 0);",
    ] {
        let (msg, rendered) = run_err(src);
        assert!(
            msg.contains("shift amount out of range"),
            "for `{src}` expected `shift amount out of range`, got `{msg}`"
        );
        assert!(
            rendered.contains("bit shift count must be between 0 and 63"),
            "for `{src}` expected updated 0..63 label in diagnostic, got:\n{rendered}"
        );
        assert!(
            !rendered.contains("unsigned 32 bit"),
            "for `{src}` stale `unsigned 32 bit` label leaked into diagnostic:\n{rendered}"
        );
    }

    // Const logical evaluated-operand errors preserve left-to-right diagnostics and 0..63 label.
    for src in [
        "const X = true && ((1 << 64) == 0); let y = X;",
        "const X = false || ((1 >> 64) == 0); let y = X;",
        "const X = true && ((1 << -1) == 0); let y = X;",
        "const X = ((1 << 64) == 0) && ((1 ~/ 0) == 0); let y = X;",
        "const X = ({ let a = 1 << 64; a == 0 }) && ((1 ~/ 0) == 0); let y = X;",
    ] {
        let (msg, rendered) = run_err(src);
        assert!(
            msg.contains("attempted to shift by an invalid integer"),
            "for `{src}` expected InvalidShift, got `{msg}`"
        );
        assert!(
            rendered.contains("bit shift count must be between 0 and 63"),
            "for `{src}` expected 0..63 label, got:\n{rendered}"
        );
        assert!(!rendered.contains("unsigned 32 bit"));
    }

    // Left-to-right DivByZero before InvalidShift in both const and runtime logical ops.
    let (msg, _) = run_err("const X = ((1 ~/ 0) == 0) && ((1 << 64) == 0); let y = X;");
    assert!(msg.contains("attempted to divide by zero"), "got `{msg}`");
    let (msg, _) = run_err("let x = ((1 ~/ 0) == 0) && ((1 << 64) == 0);");
    assert!(msg.contains("divided by zero"), "got `{msg}`");
}

test_vm!(
    const_and_runtime_int_boundaries_and_dead_branches,
    "const C_MAX = 9223372036854775807;
     const C_MIN = -9223372036854775807 - 1;
     const C_NEG_MAX = -C_MAX;
     const C_POS_NEG_MAX = +(-C_MAX);
     const C_MIN_DIV1 = C_MIN ~/ 1;
     const C_MIN_MOD1 = C_MIN mod 1;
     const C_CMP_MAX = C_MAX > (C_MAX - 1);
     const C_CMP_MIN = C_MIN < (C_MIN + 1);
     const C_DEAD_ADD = if false { 9223372036854775807 + 1 } else { 7 };
     const C_DEAD_NEG = if true { 7 } else { -C_MIN };
     const C_DEAD_POS = if true { 7 } else { +C_MIN };
     const C_DEAD_DIV = if false { C_MIN ~/ -1 } else { 7 };
     const C_DEAD_MOD = if false { C_MIN mod -1 } else { 7 };
     const C_DEAD_AND = false && ((C_MAX + 1) == 0);
     const C_DEAD_OR = true || ((C_MIN mod -1) == 0);
     fn pick(cond: bool, x: int) -> int { if cond { x + 1 } else { 7 } }
     const C_DEAD_FN = pick(false, C_MAX);
     fn pos_only(x: int) -> int where x > 0 { x }
     fn branch_over(live: bool) -> int { if live { 9223372036854775807 + 1 } else { 10 } }
     fn branch_neg_min(live: bool) -> int { if live { -(-9223372036854775807 - 1) } else { 11 } }
     struct DefOver { x: int = 9223372036854775807 + 1 }
     const C_DEF_OVERRIDE = DefOver { x = 9 };
     let rt_max = 9223372036854775807;
     let rt_min = -9223372036854775807 - 1;",
    "C_MAX == rt_max && C_MIN == rt_min" => Bool(true),
    "C_NEG_MAX == -rt_max && C_POS_NEG_MAX == +(-rt_max) && C_POS_NEG_MAX == C_MAX" => Bool(true),
    "C_MIN_DIV1 == (rt_min ~/ 1) && C_MIN_MOD1 == (rt_min mod 1) && C_MIN_MOD1 == 0" => Bool(true),
    "C_CMP_MAX && C_CMP_MIN && (rt_max > (rt_max - 1)) && (rt_min < (rt_min + 1))" => Bool(true),
    "C_DEAD_ADD == 7 && C_DEAD_NEG == 7 && C_DEAD_POS == 7 && C_DEAD_DIV == 7 && C_DEAD_MOD == 7" => Bool(true),
    "!C_DEAD_AND && C_DEAD_OR && C_DEAD_FN == 7" => Bool(true),
    "branch_over(false) == 10 && branch_neg_min(false) == 11" => Bool(true),
    "C_DEF_OVERRIDE.x == 9 && (if false { DefOver {}.x } else { 9 }) == 9" => Bool(true),
    "if false { 9223372036854775807 + 1 } else { 42 }" => Int(42),
    "if false { -rt_min } else { 42 }" => Int(42),
    "if false { rt_min ~/ -1 } else { 42 }" => Int(42),
    "if false { rt_min mod -1 } else { 42 }" => Int(42),
    "if false { pos_only(9223372036854775807 + 1) } else { 42 }" => Int(42),
    "false && ((9223372036854775807 + 1) == 0)" => Bool(false),
    "true || ((rt_min mod -1) == 0)" => Bool(true),
);

#[test]
fn const_and_runtime_int_overflow_parity_and_fault_order() {
    use vm::Vm;
    let check_err = |src: &str, needle: &str| {
        let err = match Vm::execute(src, |_| {}) {
            Ok(_) => panic!("expected failure for `{src}`"),
            Err(err) => err,
        };
        let msg = err.0.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };

    // Required const overflows fail at compile time with ConstOverflow.
    for src in [
        "const X = 9223372036854775807 + 1; let y = X;",
        "const X = (-9223372036854775807 - 1) - 1; let y = X;",
        "const X = 9223372036854775807 * 2; let y = X;",
        "const X = (-9223372036854775807 - 1) * -1; let y = X;",
        "const X = -(-9223372036854775807 - 1); let y = X;",
        "const X = +(-9223372036854775807 - 1); let y = X;",
        "const X = (-9223372036854775807 - 1) ~/ -1; let y = X;",
        "const X = (-9223372036854775807 - 1) mod -1; let y = X;",
        "fn add1(x: int) -> int { x + 1 } const X = add1(9223372036854775807); let y = X;",
        "struct S { x: int } const S0 = S(9223372036854775807 + 1); let y = S0;",
        "const (A, B) = (9223372036854775807 + 1, 2); let y = A;",
        "fn f(x: int = 9223372036854775807 + 1) -> int { x } let y = f(1);",
    ] {
        check_err(src, "integer arithmetic overflows");
    }

    // Runtime literal and dynamic overflows fail cleanly with RtErr::IntegerOverflow (no panic).
    for src in [
        "let x = 9223372036854775807 + 1;",
        "let x = (-9223372036854775807 - 1) - 1;",
        "let x = 9223372036854775807 * 2;",
        "let x = (-9223372036854775807 - 1) * -1;",
        "let x = -(-9223372036854775807 - 1);",
        "let x = +(-9223372036854775807 - 1);",
        "let x = (-9223372036854775807 - 1) ~/ -1;",
        "let x = (-9223372036854775807 - 1) mod -1;",
        "const NEG1 = -1; let m = -9223372036854775807 - 1; let x = m mod NEG1;",
        "let m = -9223372036854775807 - 1; let n = -1; let x = m mod n;",
        "fn f(a: int, b: int) -> int { a + b } let x = f(9223372036854775807, 1);",
        "fn f(a: int) -> int { -a } let x = f(-9223372036854775807 - 1);",
        "fn f(a: int) -> int { +a } let x = f(-9223372036854775807 - 1);",
        "fn f(a: int, b: int) -> int { a ~/ b } let x = f(-9223372036854775807 - 1, -1);",
        "fn f(a: int, b: int) -> int { a mod b } let x = f(-9223372036854775807 - 1, -1);",
        "fn branch_over(live: bool) -> int { if live { 9223372036854775807 + 1 } else { 10 } } let x = branch_over(true);",
        "struct DefOver { x: int = 9223372036854775807 + 1 } let s = DefOver {};",
    ] {
        check_err(src, "integer arithmetic overflowed");
    }

    // Left-to-right fault order parity across const and runtime.
    check_err(
        "const X = (9223372036854775807 + 1) + (1 ~/ 0); let y = X;",
        "integer arithmetic overflows",
    );
    check_err(
        "const X = (1 ~/ 0) + (9223372036854775807 + 1); let y = X;",
        "attempted to divide by zero",
    );
    check_err(
        "const X = (9223372036854775807 + 1) + (1 << 64); let y = X;",
        "integer arithmetic overflows",
    );
    check_err(
        "const X = (1 << 64) + (9223372036854775807 + 1); let y = X;",
        "attempted to shift by an invalid integer",
    );
    check_err(
        "let x = (9223372036854775807 + 1) + (1 ~/ 0);",
        "integer arithmetic overflowed",
    );
    check_err(
        "let x = (1 ~/ 0) + (9223372036854775807 + 1);",
        "divided by zero",
    );
    check_err(
        "let x = (9223372036854775807 + 1) + (1 << 64);",
        "integer arithmetic overflowed",
    );
    check_err(
        "let x = (1 << 64) + (9223372036854775807 + 1);",
        "shift amount out of range",
    );
}
