use crate::test_runner;

// `Foo { x }` is field punning — `Foo { x = x }` — and mixes with explicit fields
test_run!(
    // r[verify lina.struct.shorthand]
    struct_field_punning,
    "struct W { x: int, y: int }
     let x = 1;
     let w = W { x, y = 2 };
     struct P { a: int }
     let a = 9;
     let p = P { a };",
    "w.x" => "1",
    "w.y" => "2",
    "p.a" => "9",
    // struct patterns pun too: `P { a }` binds `a`
    "match p { P { a } => a, _ => 0 }" => "9",
);

test_fail!(
    struct_pun_only_takes_idents,
    "struct W { x: int } fn f() -> int { 1 } let w = W { f() };",
    "struct W { x: int } let a = 1; let w = W { a.x };",
);

// A const array may hold struct consts (game-kit's `DIRS4`). It is one value,
// read-only all the way down (`mimas.const.frozen`). Code that wants to change
// one takes a copy with `deep_clone`, and the constant stays as it is.
test_run!(
    // r[verify lina.const.variant]
    const_array_of_struct_consts,
    "struct Dir { dx: float, dy: float }
     const RIGHT = Dir { dx = 1.0, dy = 0.0 };
     const DOWN = Dir { dx = 0.0, dy = 1.0 };
     const DIRS = [RIGHT DOWN];
     const NESTED = [[RIGHT], [DOWN RIGHT]];
     fn poke() -> float { let ds = deep_clone(DIRS); ds[0] = DOWN; ds[0].dx }",
    "DIRS.len()" => "2",
    "DIRS[1].dy" => "1.0",
    "NESTED[1][1].dx" => "1.0",
    "poke()" => "0.0",
    "DIRS[0].dx" => "1.0",
    "{ let s = 0.0; for d in DIRS { s = s + d.dx + d.dy } s }" => "2.0",
);

// A field-ctor assoc fn packs its args into the receiver's named fields and
// nothing else — inferred from its literal body — so a const may hold the
// call: `Vec2::new(1.0, 0.0)` is the
// `Vec2 { x = 1.0, y = 0.0 }` struct literal spelled as a call. Bare and
// inside a const array (one frozen value, like a struct const).
test_run!(
    // r[verify lina.const.ctor]
    const_holds_a_ctor_call,
    "use std::math::{Vec2, Vec3};
     const ORIGIN = Vec2::new(0.0, 0.0);
     const P = Vec2::new(1.0 + 1.0, 3.0);
     const POINTS = [Vec2::new(1.0, 0.0), Vec2::new(0.0, 1.0)];
     const NESTED = [[Vec3::new(1.0, 2.0, 3.0)], [Vec3::new(4.0, 5.0, 6.0)]];
     fn poke() -> float { let ps = deep_clone(POINTS); ps[0] = Vec2::new(9.0, 9.0); ps[0].x }",
    "ORIGIN.x" => "0.0",
    "ORIGIN.y" => "0.0",
    "P.x" => "2.0",
    "POINTS.len()" => "2",
    "POINTS[1].y" => "1.0",
    "NESTED[0][0].z" => "3.0",
    "poke()" => "9.0",
    "POINTS[0].x" => "1.0",
);

// Only a field-ctor call may sit in a const: an ordinary assoc fn, a
// non-const arg, or a named arg all stay compile errors.
test_fail!(
    non_ctor_calls_stay_non_const,
    "use std::math::Vec2; const V = Vec2::from_angle(0.5rad);",
    "use std::math::Vec2; const V = Vec2::new(Vec2::from_angle(0.5rad).x, 2.0);",
    "use std::math::Vec2; const V = Vec2::new(x = 1.0, y = 2.0);",
);

// A `const` may call a Mimas fn whose whole body folds: params bind to the
// literal args, `let`s inside the block bind in turn, `if` picks its branch,
// and the tail expr is the value. Field access on a literal struct and
// defaults work too.
test_run!(
    // r[verify lina.const.eval]
    const_calls_a_folding_fn,
    "fn sq(x: int) -> int { x * x }
     fn area(w: int, h: int) -> int { let s = w * h; s }
     fn pick(c) -> int { if c { 1 } else { 2 } }
     fn add(a: int, b = 10) -> int { a + b }
     struct V { x: float, y: float }
     fn norm2(v: V) -> float { v.x * v.x + v.y * v.y }
     fn via() -> int { sq(6) }
     const A = sq(5);
     const B = area(6, 7);
     const C = pick(1 == 1) + add(1);
     const D = norm2(V { x = 3.0, y = 4.0 });
     const E = via();
     const XS = [sq(1), sq(2), sq(3)];",
    "A" => "25",
    "B" => "42",
    "C" => "12",
    "D" => "25.0",
    "E" => "36",
    "XS[2]" => "9",
);

// A method folds the same way — the dot-call's receiver is `self`'s literal.
test_run!(
    // r[verify lina.const.eval]
    const_calls_a_folding_method,
    "struct V { x: float, y: float }
     impl V {
         fn scale(self, k: float) -> V { V { x = self.x * k, y = self.y * k } }
         fn origin() -> V { V { x = 0.0, y = 0.0 } }
     }
     const BIG = V { x = 3.0, y = 4.0 }.scale(2.0);
     const ZERO = V::origin();",
    "BIG.x" => "6.0",
    "BIG.y" => "8.0",
    "ZERO.x" => "0.0",
);

// A call stays a runtime call — and a compile error in a `const` — when the
// body doesn't fold: a non-const callee, a `let` over a runtime value, an
// assignment or `return`, a non-const arg, or recursion.
// a native nobody annotated with its effects fails closed: the const can't
// be computed before the program runs (`mimas.const.computed`)
test_fail!(
    non_folding_calls_stay_non_const,
    "use std::math::Vec2; fn f(x: int) -> int { x + 1 } const A = f(Vec2::from_angle(0.5rad).x.to_int());",
    "use std::math::Vec2; fn f(x: float) -> float { let y = Vec2::from_angle(0.5rad).x; x + y } const A = f(1);",
    "use std::math::Vec2; fn f(x: float) -> float { Vec2::from_angle(0.5rad).x + x } const A = f(1.0);",
);

// a pure body that folding can't run (an assignment, a `return`, recursion)
// is computed once before the program runs instead
// r[verify lina.const.computed]
test_run!(
    pure_non_folding_calls_are_computed,
    "fn f(x: int) -> int { x = x + 1; x } const A = f(1);
     fn g(x: int) -> int { return x } const B = g(1);
     fn h(x: int) -> int { if x > 0 { h(x - 1) } else { 0 } } const C = h(3);",
    "A" => "2",
    "B" => "1",
    "C" => "0",
);

// An operator through a pact: the built-in `pact Opp { fn inv(self)
// -> Self; }` declares `!`'s method, so `!x` on a `Opp`-typed value
// calls whichever implementer's `inv` the value turns out to be, at
// runtime -- the same dispatch `x.inv()` through the pact gets.
test_run!(
    // r[verify lina.pact.operator]
    unary_operator_through_a_pact,
    "struct Dial { lo: float, hi: float }
     impl Opp for Dial { fn inv(self) -> Dial { Dial { lo = self.hi, hi = self.lo } } }
     enum Sky { Sun, Moon }
     impl Opp for Sky {
         fn inv(self) -> Sky { match self { Sky::Sun => Sky::Moon, Sky::Moon => Sky::Sun } }
     }
     fn involutive(x: Opp) -> bool { !(!x) == x }
     fn flipped(x: Opp) -> Opp { !x }",
    "involutive(Dial { lo = 5.0, hi = 95.0 })" => "true",
    "involutive(Sky::Sun)" => "true",
    "flipped(Sky::Sun) == Sky::Moon" => "true",
    "flipped(Dial { lo = 5.0, hi = 95.0 }) == Dial { lo = 95.0, hi = 5.0 }" => "true",
    "!true" => "false",
);

// `opp Sky { Sun, Moon }` declares a dichotomy: the enum of its two ends
// plus a synthesized `impl Opp` whose `inv` swaps them. `opp` stays
// an ordinary name anywhere a type name and `{` don't follow it, and a
// unit variant prints as its bare name.
test_run!(
    // r[verify lina.opp.decl]
    // r[verify lina.opp.builtin]
    opp_declares_a_dichotomy,
    "opp Sky { Sun, Moon }
     opp Hand { Left, Right }
     fn involutive(x: Opp) -> bool { !(!x) == x }
     fn other(x: Opp) -> Opp { !x }
     let opp = 3;",
    "!Sky::Sun == Sky::Moon" => "true",
    "not Hand::Right == Hand::Left" => "true",
    "Sky::Moon.inv() == Sky::Sun" => "true",
    "involutive(Sky::Sun) && involutive(Hand::Right)" => "true",
    "other(Hand::Left) == Hand::Right" => "true",
    "match !Sky::Moon { Sky::Sun => 1, Sky::Moon => 2 }" => "1",
    "f\"{!Sky::Sun}\"" => "\"Sky::Moon\"",
    "opp + 1" => "4",
    // r[verify lina.opp.builtin]
    // the built-in pairs every program has
    "!BigSmall::Big == BigSmall::Small && !PosNeg::Neg == PosNeg::Pos" => "true",
    "!DayNight::Day == DayNight::Night && !LightDark::Light == LightDark::Dark" => "true",
    "!AscDesc::Asc == AscDesc::Desc" => "true",
    "involutive(DayNight::Night) && involutive(StartEnd::Start) && involutive(LightDark::Dark)" => "true",
);

// Std's operations on the built-in opps, and the mirror law each obeys:
// flipping the opp is reversing the result.
test_run!(
    // r[verify lina.std.order-rank]
    // r[verify lina.std.side-pad]
    builtin_opp_operations_mirror,
    "fn rev<T>(xs: [T]) -> [T] {
         let out: [T] = [];
         for k in xs.len() { out.push(xs[xs.len() - 1 - k]) }
         out
     }
     let ks = [3.0, 9.0, 1.0, 9.0, 4.0];
     let xs = [1, 2];",
    "AscDesc::Asc.rank(ks) == [2, 0, 4, 1, 3]" => "true",
    "(!AscDesc::Asc).rank(ks) == rev(AscDesc::Asc.rank(ks))" => "true",
    "{ let names = [\"c\", \"i\", \"a\", \"j\", \"d\"]; names.reorder(AscDesc::Desc.rank(ks)); names }" => "[\"j\", \"i\", \"d\", \"c\", \"a\"]",
    "StartEnd::End.pad(xs, 4, 0) == [1, 2, 0, 0] && StartEnd::Start.pad(xs, 4, 0) == [0, 0, 1, 2]" => "true",
    "(!StartEnd::End).pad(xs, 4, 0) == rev(StartEnd::End.pad(rev(xs), 4, 0))" => "true",
    "StartEnd::End.pad(xs, 1, 0) == xs" => "true",
    "StartEnd::Start.justify(\"7\", 3) + \"|\" + StartEnd::End.justify(\"7\", 3, \"0\")" => "\"  7|700\"",
);

// A field-less variant is a constant: `const ME = Team::Blue` (built at
// each use, like any struct const), and a const array may hold variants.
// A tuple variant's constructor is a fn, not a value -- still rejected.
test_run!(
    // r[verify lina.const.variant]
    unit_variant_consts,
    "opp Team { Blue, Red }
     enum Shape { Dot, Box(int) }
     const ME = Team::Blue;
     const BOTH = [Team::Blue, Team::Red];
     const D = Shape::Dot;
     fn mine(t: Team) -> bool { t == ME }",
    "mine(Team::Blue) && !mine(!ME)" => "true",
    "BOTH[1] == Team::Red && BOTH.len() == 2" => "true",
    "D == Shape::Dot" => "true",
);

// `bool` is the first opp: the built-in source's `impl Opp for bool` lets a
// bool go wherever an `Opp` is expected -- through the same runtime dispatch
// as an enum -- while `!b` stays the built-in op.
test_run!(
    // r[verify lina.opp.builtin]
    bool_is_an_opp,
    "opp Sky { Sun, Moon }
     fn involutive(x: Opp) -> bool { !(!x) == x }
     fn flips(x: Opp) -> bool { !x != x }",
    "involutive(true) && involutive(false)" => "true",
    "involutive(Sky::Sun) && involutive(true)" => "true",
    "flips(false) && flips(Sky::Moon)" => "true",
    "true.inv() == false" => "true",
    "!true" => "false",
    "!(1 < 2)" => "false",
);

// `space` — axes taken together: the struct of its fields plus a flip of
// every field (`impl Opp`), so a space is an axis itself and nests. Ordered
// quantities are axes (their flip is negation); a field without a flip is a
// targeted error. A number serves static flips only: it doesn't travel as an
// `Opp`-typed value (that dispatch tests the value's kind at runtime).
test_run!(
    // r[verify lina.space.decl]
    // r[verify lina.opp.number]
    space_flips_every_axis,
    "opp Hand { Left, Right }
     opp Grip { Lib, Auth }
     space Politics { econ: Hand, power: Grip }
     space Frame { x: float, y: int, on: bool, view: Politics, w: px }
     fn involutive(o: Opp) -> bool { !(!o) == o }
     let p = Politics { econ = Hand::Left, power = Grip::Auth };
     let f = Frame { x = 1.5, y = 2, on = true, view = p, w = 10.0px };",
    "!p == Politics { econ = Hand::Right, power = Grip::Lib }" => "true",
    "involutive(p)" => "true",
    "(!f).x == -1.5 && (!f).y == -2 && !(!f).on && (!f).view == !p" => "true",
    "(!f).w == -10.0px" => "true",
    "!(!f) == f" => "true",
);

// r[verify lina.space.axes]
// r[verify lina.opp.number]
#[test]
fn space_fields_must_be_axes() {
    let reject = |src: &str, needle: &str| {
        let err = test_runner::try_execute(src).expect_err(src);
        let text = format!("{err:?}");
        assert!(
            text.contains(needle),
            "`{src}`: expected `{needle}` in:\n{text}"
        );
    };
    reject("space Bad { name: str }", "`name: str` isn't an axis");
    reject(
        "struct Data { n: int }\nspace Bad { d: Data }",
        "`d: Data` isn't an axis",
    );
    reject("space Empty {}", "a `space` needs at least one axis");
}

// r[verify lina.opp.number]
// r[verify lina.pact.primitive]
// a number goes where an `Opp` is expected too: the chain tests the value's
// kind at run time and its flip is negation
test_run!(
    numbers_pass_as_opp_values,
    "fn flip(o: Opp) -> Opp { !o }
     fn involutive(o: Opp) -> bool { !(!o) == o }",
    "flip(3.0) == -3.0" => "true",
    "flip(2) == -2" => "true",
    "involutive(1.5) && involutive(-4)" => "true",
);

// r[verify lina.struct.update]
// `S { f = v, ..base }`: the listed fields change, the rest are read from
// `base` once; the base must be the same struct, and an enum variant's
// fields can't be filled this way.
test_run!(
    struct_update,
    "struct P { x: int, y: int, z: int }
     fn up(p: P) -> P { P { y = p.y + 1, ..p } }
     fn calls() -> int { 0 }
     let n = 0;
     fn base() -> P { n += 1; P { x = 1, y = 2, z = 3 } }",
    "up(P { x = 1, y = 2, z = 3 }).y" => "3",
    "up(P { x = 1, y = 2, z = 3 }).z" => "3",
    "{ let q = P { x = 9, ..base() }; q.x + q.y + q.z }" => "14",
    "{ let _q = P { x = 9, ..base() }; n }" => "1",
);

#[test]
fn struct_update_is_checked() {
    let rejected = |src: &str, needle: &str| {
        let err = test_runner::try_execute(src).expect_err("should be rejected");
        let text = format!("{err:?}");
        assert!(
            text.contains(needle),
            "`{src}`: expected `{needle}` in:\n{text}"
        );
    };
    rejected(
        "struct P { x: int, y: int }\nstruct Q { x: int, y: int }\nlet q = Q { x = 1, y = 2 };\nlet p = P { x = 3, ..q };",
        "mismatch",
    );
    rejected(
        "enum E { A { x: int, y: int }, B { x: int, y: int } }\nlet b = E::B { x = 1, y = 2 };\nlet a = E::A { x = 3, ..b };",
        "needs a struct",
    );
}

// -- bounded type params with the std in scope -------------------------------
// `<T: Show>` reaches the pact's methods through a closure over `[T]`: the array's
// `map` is a std method, so the solver/vm harnesses (no std) can't host this one.
test_run!(
    bounded_param_maps_over_array,
    "pact Show { fn show(self) -> str; }
     struct Dot { x: int }
     impl Show for Dot { fn show(self) -> str { f\"d{self.x}\" } }
     fn labels<T: Show>(xs: [T]) -> [str] { xs.map(|x| x.show()) }
     fn same<T>(xs: [T]) -> [T] { xs.map(|x| x) }",
    "labels([Dot { x = 1 }, Dot { x = 2 }])" => "[\"d1\", \"d2\"]",
    "same([1, 2])" => "[1, 2]",
);

// A parameter default may name a `const` -- declared before or after the
// fn -- and is read when the caller leaves the argument out. A default
// lives in the callee's header as a bytecode constant, so one that would
// allocate (a struct, a dict) is a compile error, not an internal one.
test_run!(
    // r[verify lina.fn.default-const]
    default_param_names_a_const,
    "const K = 5;
     fn f(a: int = K) -> int { a }
     fn g(a: int = LATER + 1) -> int { a }
     const LATER = 10;
     fn k(s: str = NAME) -> str { s }
     const NAME = \"#0b1020\";
     const XS = [1, 2];
     fn n(xs: [int] = XS) -> int { xs.len() }",
    "f()" => "5",
    "f(2)" => "2",
    "g()" => "11",
    "k()" => r##""#0b1020""##,
    "n()" => "2",
);
test_fail!(
    // r[verify lina.fn.default-const]
    default_param_cannot_allocate,
    "struct P { x: float, y: float }
     fn h(p: P = P { x = 0.0, y = 0.0 }) -> float { p.x }",
    "struct P { x: float, y: float }
     const ORIGIN = P { x = 0.0, y = 0.0 };
     fn h(p: P = ORIGIN) -> float { p.x }",
    "fn d(m: {int} = dict::new()) -> int { m.len() }",
);
