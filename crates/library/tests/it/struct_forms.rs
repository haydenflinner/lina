//! Struct forms agree (L3, C10): a pattern renames with `:` as a literal
//! does, a field may have a default, a `fn` parameter may be a pattern, and
//! a struct pattern binds in `let`.

const P: &str = "struct P { x: int, y: int }
let p = P { x = 3, y = 4 };";

test_run!(
    // r[verify lina.struct.pattern-eq]
    // (a) `:` renames a field in a pattern, as in a literal
    a_pattern_renames_with_a_colon,
    P,
    "match p { P { x: a, y } => a * 10 + y }" => "34",
    "match p { P { x = a, y: b } => a + b }" => "7",
);

test_run!(
    // r[verify lina.struct.let-pattern]
    // C10: a struct pattern binds in `let`
    a_struct_pattern_binds_in_let,
    P,
    "{ let P { x, y } = p; x * 10 + y }" => "34",
    "{ let P { x = a, y: b } = p; a - b }" => "-1",
);

const M: &str = "struct M { name: str, size: int = 10, tags: [str] = [\"new\"] }";

test_run!(
    // r[verify lina.struct.field-default]
    // (b) a literal may leave out a field with a default; default() uses it
    a_field_default_fills_a_literal_and_default,
    M,
    "M { name = \"a\" }.size" => "10",
    "M { name = \"a\", size = 2 }.size" => "2",
    "M { name = \"a\" }.tags.len()" => "1",
    "M::default().size" => "10",
    "M::default().name" => "\"\"",
);

test_fail!(
    // r[verify lina.struct.field-default]
    // a field without a default must still be written
    a_field_without_a_default_is_still_required,
    "struct M { name: str, size: int = 10 }\nlet TEST_VALUE = M { size = 1 };"
);

test_run!(
    // r[verify lina.fn.pattern-param]
    // (c) a fn parameter may be a pattern, as a closure's may
    a_fn_parameter_may_be_a_pattern,
    "fn add((a, b): (int, int)) -> int { a + b }
fn first((a, _b): (int, int), k: int) -> int { a * k }",
    "add((2, 3))" => "5",
    "first((4, 9), 2)" => "8",
);

// r[verify lina.struct.field-default]
test_run!(
    const_structs_with_default_fields_fold_and_run,
    "const N: int = 3;
     struct S { x: int = 1, y: int = 2 }
     const S0 = S {};
     const S1 = S { y = 9 };
     const S2 = S { y = 7, ..S0 };
     const S_GRP = (S {});
     const S_EQ = S {} == S { x = 1, y = 2 };
     const S_ARR = [S {}, S { x = 5 }];
     struct Inner { a: int = 4 }
     struct Outer { inner: Inner = Inner {}, b: int = 8 }
     const O0 = Outer {};
     const O1 = O0 with { inner.a = 12 };
     enum E { V { a: int, b: int = 9 }, W { x: int = 6 } }
     const E0 = E::W {};
     const E1 = E::V { a = 2 };
     const E2 = E::V(2);
     fn e_val(e: E) -> int { match e { E::V { a, b } => a * 10 + b, E::W { x } => x } }
     struct Wide { f: float = N + 1 }
     const W0 = Wide {};
     const W1 = Wide { f = N };
     fn sum3() -> int { let s = 0; for i in 0..4 { s += i; } s }
     struct Comp { x: int = sum3() }
     const COMP0 = Comp {};",
    "S0.x" => "1",
    "S0.y" => "2",
    "S1.x" => "1",
    "S1.y" => "9",
    "S2.x" => "1",
    "S2.y" => "7",
    "S_GRP.x" => "1",
    "S_EQ" => "true",
    "S_ARR[0].x + S_ARR[1].x" => "6",
    "O0.inner.a + O0.b" => "12",
    "O1.inner.a" => "12",
    "e_val(E0)" => "6",
    "e_val(E1)" => "29",
    "e_val(E2)" => "29",
    "W0.f" => "4.0",
    "W1.f" => "3.0",
    "COMP0.x" => "6",
);

// r[verify lina.struct.field-default] r[verify lina.const.computed]
test_fail!(
    const_struct_impure_and_invalid_defaults_fail_at_compile_time,
    "fn loud() -> int { print(\"hi\"); 1 } struct S { x: int = loud() } const S0 = S {};",
    "fn rng() -> int { int::random(5) } struct S { x: int = rng() } const S0 = S {};",
    "struct Over { x: int = 9223372036854775807 + 1 } const S0 = Over {};",
);
