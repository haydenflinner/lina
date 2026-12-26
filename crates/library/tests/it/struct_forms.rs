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

// Compile-time constant equality matches runtime equality for reordered named
// fields, defaults, nested composites, updates, positional/record/tuple forms,
// distinct values/variants, inequality, and numeric edge cases.
test_run!(
    const_equality_matches_runtime_for_reordered_fields_and_composites,
    "struct S { x: int, y: int }
     const A = S { x = 1, y = 2 };
     const B = S { y = 2, x = 1 };
     const D = S { y = 3, x = 1 };
     const P_POS = S(1, 2);
     const P_REC: S = { y: 2, x: 1 };
     const P_TUP: S = (1, 2);
     impl S { const SELF_S: S = Self { y = 2, x = 1 }; }
     const C_EQ = A == B;
     const C_NE = A != B;
     const C_DIFF_EQ = A == D;
     const C_DIFF_NE = A != D;
     const C_POS = P_POS == B;
     const C_REC = P_REC == A;
     const C_TUP = P_TUP == B;
     const C_SELF = S::SELF_S == A;

     struct Def { x: int = 1, y: int = 2 }
     const D0 = Def {};
     const D_PART = Def { y = 2 };
     const D_EXP = Def { x = 1, y = 2 };
     const D_UPD = Def { y = 9, ..D0 };
     const D_UPD_EXP = Def { x = 1, y = 9 };
     const C_DEF_EQ = D_PART == D_EXP;
     const C_DEF_D0 = D_PART == D0;
     const C_DEF_NE = D_PART != D_EXP;
     const C_UPD_EQ = D_UPD == D_UPD_EXP;
     const C_UPD_NE = D_UPD != D0;

     struct Outer { inner: Def, tag: int = 5 }
     const O1 = Outer { inner = Def { y = 2 } };
     const O2 = Outer { tag = 5, inner = Def { x = 1, y = 2 } };
     const O3 = O1 with { inner.y = 9 };
     const O4 = Outer { tag = 5, inner = Def { y = 9, x = 1 } };
     const C_NEST_EQ = O1 == O2;
     const C_WITH_EQ = O3 == O4;
     const C_NEST_NE = O1 != O3;
     const DICT1 = { a: 1, b: 2 };
     const DICT2 = { b: 2, a: 1 };
     const C_DICT_EQ = DICT1 == DICT2;
     const C_DICT_NE = DICT1 != DICT2;

     enum E { Empty, Other, V { a: int, b: int = 9 }, W { a: int, b: int = 9 } }
     const EV1: E = E::V { b = 9, a = 1 };
     const EV2: E = E::V(1);
     const EW1: E = E::W { a = 1, b = 9 };
     const C_EV_EQ = EV1 == EV2;
     const C_EV_DIFF = EV1 == EW1;
     const C_EV_DIFF_NE = EV1 != EW1;
     const C_UNIT_DIFF = E::Empty == E::Other;
     const C_UNIT_NE = E::Empty != E::Other;

     struct F { x: float, y: float }
     const INF = 1e308 * 10.0;
     const NAN = INF - INF;
     const FZ1 = F { x = -0.0, y = 1.0 };
     const FZ2 = F { y = 1.0, x = 0.0 };
     const FN1 = F { x = NAN, y = 1.0 };
     const FN2 = F { y = 1.0, x = NAN };
     const C_FZ_EQ = FZ1 == FZ2;
     const C_FN_EQ = FN1 == FN2;
     const C_FN_NE = FN1 != FN2;
     const BIG1 = S { x = 9007199254740992, y = 0 };
     const BIG2 = S { y = 0, x = 9007199254740993 };
     const C_BIG_EQ = BIG1 == BIG2;
     const C_BIG_NE = BIG1 != BIG2;
     const OPT_S: S? = { y: 2, x: 1 };
     const OPT_N: S? = null;
     const C_OPT_EQ = OPT_S == A;
     const C_OPT_NULL = OPT_S == OPT_N;",
    "C_EQ" => "true",
    "A == B" => "true",
    "C_EQ == (A == B)" => "true",
    "C_NE" => "false",
    "A != B" => "false",
    "C_DIFF_EQ" => "false",
    "C_DIFF_NE" => "true",
    "C_POS == (P_POS == B)" => "true",
    "C_POS" => "true",
    "C_REC == (P_REC == A)" => "true",
    "C_REC" => "true",
    "C_TUP == (P_TUP == B)" => "true",
    "C_TUP" => "true",
    "C_SELF == (S::SELF_S == A)" => "true",
    "C_SELF" => "true",
    "C_DEF_EQ == (D_PART == D_EXP)" => "true",
    "C_DEF_EQ" => "true",
    "C_DEF_D0" => "true",
    "C_DEF_NE" => "false",
    "C_UPD_EQ == (D_UPD == D_UPD_EXP)" => "true",
    "C_UPD_EQ" => "true",
    "C_UPD_NE" => "true",
    "C_NEST_EQ == (O1 == O2)" => "true",
    "C_NEST_EQ" => "true",
    "C_WITH_EQ == (O3 == O4)" => "true",
    "C_WITH_EQ" => "true",
    "C_NEST_NE" => "true",
    "C_DICT_EQ == (DICT1 == DICT2)" => "true",
    "C_DICT_EQ" => "true",
    "C_DICT_NE" => "false",
    "C_EV_EQ == (EV1 == EV2)" => "true",
    "C_EV_EQ" => "true",
    "C_EV_DIFF == (EV1 == EW1)" => "true",
    "C_EV_DIFF" => "false",
    "C_EV_DIFF_NE" => "true",
    "C_UNIT_DIFF" => "false",
    "C_UNIT_NE" => "true",
    "C_FZ_EQ == (FZ1 == FZ2)" => "true",
    "C_FZ_EQ" => "true",
    "C_FN_EQ == (FN1 == FN2)" => "true",
    "C_FN_EQ" => "false",
    "C_FN_NE == (FN1 != FN2)" => "true",
    "C_FN_NE" => "true",
    "C_BIG_EQ == (BIG1 == BIG2)" => "true",
    "C_BIG_EQ" => "false",
    "C_BIG_NE" => "true",
    "C_OPT_EQ == (OPT_S == A)" => "true",
    "C_OPT_EQ" => "true",
    "C_OPT_NULL == (OPT_S == OPT_N)" => "true",
    "C_OPT_NULL" => "false",
);
