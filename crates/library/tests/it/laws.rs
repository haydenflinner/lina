//! Laws as checks (`mimas.pact.law`). Each `check |x| …` line of a pact gives
//! every impl one check, which runs the law over the samples of the type.
use vm::Vm;

fn results(src: &str) -> Vec<(String, Option<String>)> {
    let mut vm = Vm::compile(src, |api| library::std(api)).unwrap_or_else(|e| panic!("{e:?}"));
    vm.run().unwrap();
    vm.run_tests().into_iter().map(|t| (t.name, t.error)).collect()
}

const TURNABLE: &str = "
struct Move { a: float, b: float, c: float, d: float }
const ↻ = Move { a: 0.0, b: -1.0, c: 1.0, d: 0.0 };
const ⇄ = Move { a: -1.0, b: 0.0, c: 0.0, d: 1.0 };
pact Turnable {
    fn turned(self, m: Move) -> Self;
    check |x| x.turned(↻).turned(↻).turned(↻).turned(↻) == x
    check |x| x.turned(⇄).turned(⇄) == x
}";

// r[verify lina.pact.law.impl] r[verify lina.pact.samples]
#[test]
fn every_impl_checks_every_law() {
    let src = format!(
        "{TURNABLE}
        // an enum's samples are its variants
        enum Facing {{ N, E, S, W }}
        impl Turnable for Facing {{
            fn turned(self, m: Move) -> Facing {{
                if m == ↻ {{ match self {{ Facing::N => Facing::E, Facing::E => Facing::S, Facing::S => Facing::W, Facing::W => Facing::N }} }}
                else {{ match self {{ Facing::E => Facing::W, Facing::W => Facing::E, _ => self }} }}
            }}
        }}
        // a struct lists its own
        struct Cell {{ x: int, y: int }}
        impl Cell {{ fn samples() -> [Cell] {{ [Cell {{ x: 1, y: 0 }}, Cell {{ x: 2, y: 3 }}] }} }}
        impl Turnable for Cell {{
            fn turned(self, m: Move) -> Cell {{
                if m == ↻ {{ Cell {{ x: -self.y, y: self.x }} }} else {{ Cell {{ x: -self.x, y: self.y }} }}
            }}
        }}"
    );
    let r = results(&src);
    let laws: Vec<_> = r.iter().filter(|(n, _)| n.starts_with("law ")).collect();
    assert_eq!(laws.len(), 4, "{r:?}");
    assert!(laws.iter().all(|(_, e)| e.is_none()), "{r:?}");
    assert!(laws.iter().any(|(n, _)| n == "law Turnable for Cell: |x| x.turned(⇄).turned(⇄) == x"), "{r:?}");
}

// r[verify lina.pact.law.impl]
#[test]
fn a_broken_impl_fails_naming_the_sample() {
    let src = format!(
        "{TURNABLE}
        struct Bad {{ v: int }}
        impl Bad {{ fn samples() -> [Bad] {{ [Bad {{ v: 1 }}] }} }}
        impl Turnable for Bad {{
            fn turned(self, m: Move) -> Bad {{ if m == ↻ {{ Bad {{ v: -self.v }} }} else {{ Bad {{ v: self.v + 1 }} }} }}
        }}"
    );
    let r = results(&src);
    let (_, rot) = r.iter().find(|(n, _)| n.contains("turned(↻)")).unwrap();
    assert!(rot.is_none(), "{r:?}");
    let (_, flip) = r.iter().find(|(n, _)| n.contains("turned(⇄)")).unwrap();
    let flip = flip.as_ref().expect("the flip law fails for Bad");
    assert!(flip.contains("fails for x = Bad"), "{flip}");
}

// r[verify lina.pact.law.impl]
#[test]
fn a_law_over_two_values_takes_every_pair() {
    let r = results(
        "pact Merge {
            fn merge(self, o: Self) -> Self;
            check |a, b| a.merge(b) == b.merge(a)
        }
        impl Merge for int { fn merge(self, o: int) -> int { self + o } }",
    );
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(r[0].1.is_none(), "{r:?}");
    assert_eq!(r[0].0, "law Merge for int: |a, b| a.merge(b) == b.merge(a)");
}

// r[verify lina.pact.samples]
#[test]
fn a_type_without_samples_is_told_what_to_add() {
    // a field the derived generator can't draw (a function) keeps the
    // no-samples error — it names `samples()` and `Arbitrary`
    let err = Vm::compile(
        &format!(
            "{TURNABLE}
            struct Lone {{ f: (int) -> int }}
            impl Turnable for Lone {{ fn turned(self, m: Move) -> Lone {{ self }} }}"
        ),
        |api| library::std(api),
    )
    .err()
    .expect("a type with no samples doesn't compile");
    let msg = format!("{err:?}");
    assert!(msg.contains("whose laws need sample values"), "{msg}");
}

// r[verify lina.pact.law]
#[test]
fn a_law_is_a_closure() {
    let err = Vm::compile("pact P { fn f(self) -> int; check 1 == 1 }", |api| library::std(api))
        .err()
        .expect("a law that isn't a closure is an error");
    assert!(format!("{err:?}").contains("law over the pact's values"), "{err:?}");
}

// r[verify lina.pact.law.impl]
#[test]
fn law_checks_keep_the_programs_own_units() {
    // the generated checks parse after the program; a page's `unit` decls
    // must survive that parse, or every annotation using them goes undefined
    let r = results(
        "unit elixir;
        fn cost(c: elixir) -> elixir { c }
        pact Twice {
            fn flip(self) -> Self;
            check |x| x.flip().flip() == x
        }
        enum Side { L, R }
        impl Twice for Side { fn flip(self) -> Side { match self { Side::L => Side::R, Side::R => Side::L } } }",
    );
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(r[0].1.is_none(), "{r:?}");
}

// r[verify lina.pact.samples] r[verify lina.pact.samples.arb]
#[test]
fn a_structs_fields_generate_its_samples() {
    // `Cell` has no `samples()`, but its `int` fields are generatable —
    // the law checks run off derived draws instead of failing to compile
    let src = format!(
        "{TURNABLE}
        struct Cell2 {{ x: int, y: int }}
        impl Turnable for Cell2 {{
            fn turned(self, m: Move) -> Cell2 {{
                if m == ↻ {{ Cell2 {{ x = -self.y, y = self.x }} }} else {{ Cell2 {{ x = -self.x, y = self.y }} }}
            }}
        }}"
    );
    let r = results(&src);
    let laws: Vec<_> = r.iter().filter(|(n, _)| n.starts_with("law ")).collect();
    assert_eq!(laws.len(), 2, "{r:?}");
    assert!(laws.iter().all(|(_, e)| e.is_none()), "{r:?}");
}

// r[verify lina.pact.samples] r[verify lina.pact.samples.arb]
#[test]
fn an_enums_payloads_generate_too() {
    let src = format!(
        "{TURNABLE}
        enum D {{ N, V(int) }}
        impl Turnable for D {{
            fn turned(self, m: Move) -> D {{ self }}
        }}"
    );
    let r = results(&src);
    assert_eq!(r.len(), 2, "{r:?}");
    assert!(r.iter().all(|(_, e)| e.is_none()), "{r:?}");
}

// r[verify lina.pact.samples] r[verify lina.pact.samples.arb]
#[test]
fn a_failing_law_names_the_minimal_witness() {
    // `v > 3` breaks the law; the int field's shrink walks any witness
    // down to `v = 4`, the smallest value that still fails
    let src = "pact Small {
        fn v(self) -> int;
        check |x| x.v() <= 3
    }
    struct S { v: int }
    impl Small for S { fn v(self) -> int { self.v } }";
    let r = results(src);
    assert_eq!(r.len(), 1, "{r:?}");
    let err = r[0].1.as_ref().expect("the law fails for v > 3");
    assert!(err.contains("fails for x = S { v: 4 }"), "{err}");
}

// r[verify lina.pact.samples] r[verify lina.pact.samples.arb]
#[test]
fn generated_samples_replay_on_the_same_seed() {
    let src = "pact Small {
        fn v(self) -> int;
        check |x| x.v() <= 3
    }
    struct S { v: int }
    impl Small for S { fn v(self) -> int { self.v } }";
    assert_eq!(results(src), results(src));
}

// r[verify lina.pact.samples] r[verify lina.pact.samples.arb]
#[test]
fn an_arbitrary_impl_drives_draws_and_shrink() {
    // a declared `impl Arbitrary` overrides the derivation: gen always
    // yields v = 9 (law fails), shrink hands back v = 4
    let src = "pact Small {
        fn v(self) -> int;
        check |x| x.v() <= 3
    }
    struct N { v: int }
    impl Arbitrary for N {
        fn gen(size: int) -> N { N { v = 9 } }
        fn shrink(self) -> [N] { [N { v = 4 }] }
    }
    impl Small for N { fn v(self) -> int { self.v } }";
    let r = results(src);
    let err = r[0].1.as_ref().expect("the law fails for v = 9");
    assert!(err.contains("fails for x = N { v: 4 }"), "{err}");
}

// r[verify lina.pact.law.impl]
#[test]
fn a_broken_law_on_a_primitive_shrinks_to_zero() {
    // even over the fixed primitive samples, a failing law reports the
    // minimal pair — subtraction here is never commutative
    let r = results(
        "pact Merge {
            fn merge(self, o: Self) -> Self;
            check |a, b| a.merge(b) == b.merge(a)
        }
        impl Merge for int { fn merge(self, o: int) -> int { self - o } }",
    );
    let err = r[0].1.as_ref().expect("the law fails");
    assert!(err.contains("a = 0, b = 1"), "{err}");
}

// r[verify lina.pact.samples] r[verify lina.pact.samples.arb]
#[test]
fn a_recursive_type_generates_through_its_option() {
    // `next: Node?` is a carried self-edge — bounded by `size`, it
    // terminates instead of recursing forever
    let src = "pact Id { fn id(self) -> Self; check |x| x.id() == x }
    struct Node { next: Node? }
    impl Id for Node { fn id(self) -> Node { self } }";
    let r = results(src);
    assert_eq!(r.len(), 1, "{r:?}");
    assert!(r[0].1.is_none(), "{r:?}");
}


// Every `impl Add for T` checks `Add`'s laws on samples of `T`; float
// fields compare up to rounding, so a float vector passes associativity.
// r[verify lina.std.ops.laws] r[verify lina.pact.law.float]
#[test]
fn an_operator_impl_checks_its_laws_up_to_rounding() {
    let r = results(
        "struct V { x: float, y: float }
        impl Add for V { type Out = V; fn add(self, o: V) -> V { V { x: self.x + o.x, y: self.y + o.y } } }
        impl Mul for V { type Out = V; fn mul(self, o: V) -> V { V { x: self.x * o.x, y: self.y * o.y } } }",
    );
    let laws: Vec<_> = r.iter().filter(|(n, _)| n.starts_with("law ")).collect();
    assert_eq!(laws.len(), 3, "{r:?}");
    assert!(laws.iter().all(|(_, e)| e.is_none()), "{r:?}");
    assert!(laws.iter().any(|(n, _)| n.starts_with("law Add for V: associative, ")), "{r:?}");
    assert!(laws.iter().any(|(n, _)| n.starts_with("law Mul for V: associative, ")), "{r:?}");
}

// A law the impl breaks fails; `@skip_law(name, "why")` takes that one
// law out for that impl, and the others still run.
// r[verify lina.pact.law.named] r[verify lina.pact.law.skip]
#[test]
fn an_impl_skips_a_named_law_with_a_reason() {
    let cat = "struct Cat { s: str }
        impl Cat { fn samples() -> [Cat] { [Cat { s: \"a\" }, Cat { s: \"b\" }] } }";
    let broken = results(&format!(
        "{cat}\nimpl Add for Cat {{ type Out = Cat; fn add(self, o: Cat) -> Cat {{ Cat {{ s: self.s + o.s }} }} }}"
    ));
    let failed: Vec<_> = broken.iter().filter(|(n, e)| n.starts_with("law ") && e.is_some()).collect();
    assert_eq!(failed.len(), 1, "{broken:?}");
    assert!(failed[0].0.contains("commutative"), "{broken:?}");
    let skipped = results(&format!(
        "{cat}\nimpl Add for Cat @skip_law(commutative, \"joining keeps the order\") {{ type Out = Cat; fn add(self, o: Cat) -> Cat {{ Cat {{ s: self.s + o.s }} }} }}"
    ));
    let laws: Vec<_> = skipped.iter().filter(|(n, _)| n.starts_with("law ")).collect();
    assert_eq!(laws.len(), 1, "{skipped:?}");
    assert!(laws[0].0.contains("associative") && laws[0].1.is_none(), "{skipped:?}");
}

// r[verify lina.pact.law.skip]
#[test]
fn a_skip_needs_a_named_law_and_a_reason() {
    let bad = |attr: &str| {
        let src = format!(
            "struct C {{ n: int }}\nimpl C {{ fn samples() -> [C] {{ [C {{ n: 1 }}] }} }}\nimpl Add for C {attr} {{ type Out = C; fn add(self, o: C) -> C {{ C {{ n: self.n + o.n }} }} }}"
        );
        let err = Vm::compile(&src, |api| library::std(api)).err().expect("refused");
        format!("{err:?}")
    };
    assert!(bad("@skip_law(commutative)").contains("says why"));
    assert!(bad("@skip_law(commutative, \"\")").contains("says why"));
    assert!(bad("@skip_law(closed, \"no such law\")").contains("no law named `closed`"));
}

// r[verify lina.pact.law.float]
#[test]
fn law_float_tolerance_covers_packed_and_nested_lists_and_structs() {
    let r = results(
        "pact PackedLaw {
            fn add(self, o: Self) -> Self;
            fn val(self) -> float;
            check packed_list |a, b, c| [(a.val() + b.val()) + c.val()] == [a.val() + (b.val() + c.val())]
            check nested_list |a, b, c| [[(a.val() + b.val()) + c.val()]] == [[a.val() + (b.val() + c.val())]]
            check struct_list |a, b, c| [(a + b) + c] == [a + (b + c)]
            check combo_ops |a, b, c| { ([(a.val() + b.val()) + c.val()] == [a.val() + (b.val() + c.val())]) && ([a.val() + 1.0] != [a.val()]) }
        }
        struct Flt { x: float }
        impl Flt { fn samples() -> [Flt] { [Flt { x = 0.1 }, Flt { x = 0.2 }, Flt { x = 0.3 }] } }
        impl PackedLaw for Flt {
            fn add(self, o: Flt) -> Flt { Flt { x = self.x + o.x } }
            fn val(self) -> float { self.x }
        }
        pact NestedWrap {
            fn add(self, o: Self) -> Self;
            check assoc |a, b, c| (a + b) + c == a + (b + c)
        }
        struct Inner { xs: [float] }
        struct Outer { items: [Inner] }
        impl Outer {
            fn samples() -> [Outer] {
                [
                    Outer { items = [Inner { xs = [0.1, 1.0e6] }] },
                    Outer { items = [Inner { xs = [0.2, 2.0e6] }] },
                    Outer { items = [Inner { xs = [0.3, 3.0e6] }] },
                ]
            }
        }
        impl NestedWrap for Outer {
            fn add(self, o: Outer) -> Outer {
                if self.items.len() == 0 || o.items.len() == 0 {
                    Outer { items = [] }
                } else {
                    let a = self.items[0].xs;
                    let b = o.items[0].xs;
                    if a.len() < 2 || b.len() < 2 {
                        Outer { items = [] }
                    } else {
                        Outer { items = [Inner { xs = [a[0] + b[0], a[1] + b[1]] }] }
                    }
                }
            }
        }",
    );
    let laws: Vec<_> = r.iter().filter(|(n, _)| n.starts_with("law ")).collect();
    assert_eq!(laws.len(), 5, "{r:?}");
    assert!(laws.iter().all(|(_, e)| e.is_none()), "{r:?}");
}

// r[verify lina.pact.law.float]
#[test]
fn law_float_neq_and_boundary_tolerance_reject_mismatches() {
    // `!=` on packed `[float]` rounding differences must fail (the values are law-equal).
    let neq_packed = results(
        "pact NeqPacked {
            fn val(self) -> float;
            check bad_neq |a| [((a.val() + 0.1) + 0.2) + 0.3] != [(a.val() + 0.1) + (0.2 + 0.3)]
        }
        struct Flt { x: float }
        impl Flt { fn samples() -> [Flt] { [Flt { x = 0.0 }] } }
        impl NeqPacked for Flt { fn val(self) -> float { self.x } }",
    );
    assert_eq!(neq_packed.len(), 1, "{neq_packed:?}");
    assert!(neq_packed[0].1.is_some(), "packed != rounding should fail: {neq_packed:?}");

    // Boundary tolerance inside a pact law: <= 1e-9 * max(|x|, |y|, 1.0) passes; > fails.
    let boundary = results(
        "pact Tol {
            fn val(self) -> float;
            check small_in |a| [a.val()] == [a.val() + 1.0e-9]
            check small_out |a| [a.val()] == [a.val() + 2.0e-9]
            check large_in |a| [a.val() + 1.0e9] == [a.val() + 1.0e9 + 1.0]
            check large_out |a| [a.val() + 1.0e9] == [a.val() + 1.0e9 + 2.0]
        }
        struct Z { x: float }
        impl Z { fn samples() -> [Z] { [Z { x = 0.0 }] } }
        impl Tol for Z { fn val(self) -> float { self.x } }",
    );
    let status = |name: &str| {
        boundary
            .iter()
            .find(|(n, _)| n.contains(name))
            .map(|(_, e)| e.is_none())
            .unwrap_or_else(|| panic!("missing law {name} in {boundary:?}"))
    };
    assert!(status("small_in"), "{boundary:?}");
    assert!(!status("small_out"), "{boundary:?}");
    assert!(status("large_in"), "{boundary:?}");
    assert!(!status("large_out"), "{boundary:?}");
}

// r[verify lina.pact.law.float]
#[test]
fn law_float_rejects_finite_vs_inf_and_opposite_infs_and_preserves_nan() {
    let r = results(
        "pact NonFinite {
            fn val(self) -> float;
            check fin_vs_pinf |a| a.val() == (1.0 / 0.0)
            check fin_vs_ninf |a| a.val() == (-1.0 / 0.0)
            check opp_inf |a| (1.0 / 0.0) == (-1.0 / 0.0)
            check packed_fin_vs_pinf |a| [a.val()] == [1.0 / 0.0]
            check packed_opp_inf |a| [1.0 / 0.0] == [-1.0 / 0.0]
            check same_pinf |a| [1.0 / 0.0] == [1.0 / 0.0]
            check same_ninf |a| [-1.0 / 0.0] == [-1.0 / 0.0]
            check nan_nan_scalar |a| (0.0 / 0.0) == (0.0 / 0.0)
            check nan_nan_packed |a| [0.0 / 0.0] == [0.0 / 0.0]
            check nan_vs_fin |a| [0.0 / 0.0] == [a.val()]
            check nan_vs_inf |a| [0.0 / 0.0] == [1.0 / 0.0]
        }
        struct Z { x: float }
        impl Z { fn samples() -> [Z] { [Z { x = 1.0 }] } }
        impl NonFinite for Z { fn val(self) -> float { self.x } }",
    );
    let passed = |name: &str| {
        r.iter()
            .find(|(n, _)| n.contains(name))
            .map(|(_, e)| e.is_none())
            .unwrap_or_else(|| panic!("missing law {name} in {r:?}"))
    };
    assert!(!passed("fin_vs_pinf"), "{r:?}");
    assert!(!passed("fin_vs_ninf"), "{r:?}");
    assert!(!passed("opp_inf"), "{r:?}");
    assert!(!passed("packed_fin_vs_pinf"), "{r:?}");
    assert!(!passed("packed_opp_inf"), "{r:?}");
    assert!(passed("same_pinf"), "{r:?}");
    assert!(passed("same_ninf"), "{r:?}");
    assert!(passed("nan_nan_scalar"), "{r:?}");
    assert!(passed("nan_nan_packed"), "{r:?}");
    assert!(!passed("nan_vs_fin"), "{r:?}");
    assert!(!passed("nan_vs_inf"), "{r:?}");
}

// r[verify lina.pact.law.float]
#[test]
fn ordinary_and_pact_level_checks_keep_exact_equality() {
    // Ordinary checks outside pact laws stay exact on scalars, packed lists, and NaN.
    let ordinary = results(
        "check ((0.1 + 0.2) + 0.3 == 0.1 + (0.2 + 0.3)) == false
         check ([(0.1 + 0.2) + 0.3] == [0.1 + (0.2 + 0.3)]) == false
         check ((0.0 / 0.0) == (0.0 / 0.0)) == false
         check (1.0 == (1.0 / 0.0)) == false
         check ((1.0 / 0.0) == (-1.0 / 0.0)) == false",
    );
    assert_eq!(ordinary.len(), 5, "{ordinary:?}");
    assert!(ordinary.iter().all(|(_, e)| e.is_none()), "{ordinary:?}");

    // Checking the law against the pact keeps exact typed `==` (not untyped `__law_eq`).
    let err = Vm::compile(
        "pact BadEq {
            fn id(self) -> Self;
            check |x| x == \"wrong_type\"
        }",
        |api| library::std(api),
    )
    .err()
    .expect("pact-level law check must keep exact typed `==`");
    let msg = format!("{err:?}");
    assert!(msg.contains("type") || msg.contains("mismatch") || msg.contains("expected"), "{msg}");
}
