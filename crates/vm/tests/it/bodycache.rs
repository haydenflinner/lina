//! Compiled bodies kept across compiles (`compile::bodycache`): a second
//! compile of the same program takes every body from the cache, an edit
//! recompiles only what it touched, and what comes out always runs as a
//! fresh compile would. Stats are per thread, so these hold with the other
//! tests compiling in parallel.

use vm::{Captured, Vm};

fn value(source: &str) -> Captured {
    let mut vm = Vm::execute(source, |_| {}).expect("compiled and ran");
    vm.resolve_name("TEST_VALUE").expect("TEST_VALUE bound")
}

const PROGRAM: &str = "
struct P { x: int, y: int }
fn sum(p: P) -> int { p.x + p.y }
fn scale(p: P, k: int) -> P { P { x: p.x * k, y: p.y * k } }
fn tri(n: int) -> int { if n == 0 { 0 } else { n + tri(n - 1) } }
fn pick(n: int) -> int { if n > 5 { sum(P { x: n, y: 1 }) } else { tri(n) } }
let TEST_VALUE = sum(scale(P { x: 1, y: 2 }, 3)) + tri(10) + pick(7);
";

// r[verify lina.bodycache]
#[test]
fn a_recompile_takes_every_body_from_the_cache() {
    // the store is process-wide, and the other tests here compile PROGRAM
    // in parallel: a `tri` of its own keeps this test's first compile cold
    // whatever ran before it
    let program = PROGRAM.replace("if n == 0 { 0 }", "if n <= 0 { 0 }");
    assert_eq!(value(&program), Captured::Int(9 + 55 + 8));
    let (_, cold_misses) = compile::body_cache_stats();
    assert!(cold_misses > 0 || std::env::var("LINA_BODYCACHE").or_else(|_| std::env::var("MIMAS_BODYCACHE")).is_ok_and(|v| v == "0"));
    assert_eq!(value(&program), Captured::Int(9 + 55 + 8));
    let (hits, misses) = compile::body_cache_stats();
    if std::env::var("LINA_BODYCACHE").or_else(|_| std::env::var("MIMAS_BODYCACHE")).is_ok_and(|v| v == "0") {
        return;
    }
    assert_eq!(misses, 0, "an unchanged program missed");
    assert!(hits >= 4, "only {hits} hits");
}

// r[verify lina.bodycache]
#[test]
fn an_edit_recompiles_what_it_touched_and_runs_the_new_code() {
    assert_eq!(value(PROGRAM), Captured::Int(9 + 55 + 8));
    // `tri`'s base case moves: tri(10) and nothing else changes
    let edited = PROGRAM.replace("if n == 0 { 0 }", "if n == 0 { 100 }");
    assert_eq!(value(&edited), Captured::Int(9 + 155 + 8));
    let (hits, misses) = compile::body_cache_stats();
    if std::env::var("LINA_BODYCACHE").or_else(|_| std::env::var("MIMAS_BODYCACHE")).is_ok_and(|v| v == "0") {
        return;
    }
    assert!(misses >= 1, "the edited body hit");
    assert!(hits >= 2, "the untouched bodies missed ({hits} hits, {misses} misses)");
    // and back: the first form's bodies are still there
    assert_eq!(value(PROGRAM), Captured::Int(9 + 55 + 8));
    assert_eq!(compile::body_cache_stats().1, 0);
}

// r[verify lina.bodycache.key]
#[test]
fn a_changed_struct_recompiles_the_bodies_that_read_it() {
    // `get` is the same text in both programs; only the type of `P.x` moves
    let a = "
struct P { x: int }
fn get(p: P) -> P { let q = p; q }
let TEST_VALUE = get(P { x: 3 }).x;
";
    let b = "
struct P { x: str }
fn get(p: P) -> P { let q = p; q }
let TEST_VALUE = get(P { x: \"three\" }).x;
";
    assert_eq!(value(a), Captured::Int(3));
    assert_eq!(value(b), Captured::Str("three".to_string()));
    assert_eq!(value(a), Captured::Int(3));
}

// ---------------------------------------------------------------------
// The key covers what an edit changes.
//
// Each test below is a sequence of programs, as a page passes through
// them while someone edits it. The sequence is compiled three ways: with
// the cache off, with the cache on, and with every hit compiled again
// and compared (`body_cache_verified`, which panics on a difference).
// The three runs must give the same values. A body whose own text stands
// while something it reads moves is the case each one aims at: a hit
// there would run the old code.

/// `TEST_VALUE` of each program, compiled in order.
fn values(programs: &[&str]) -> Vec<Captured> {
    programs.iter().map(|p| value(p)).collect()
}

/// Compile `programs` in order with the cache off, on, and verified, and
/// answer the values, which must agree.
#[track_caller]
fn through_the_edits(programs: &[&str]) -> Vec<Captured> {
    let cold = compile::body_cache_off(|| values(programs));
    let warm = values(programs);
    assert_eq!(warm, cold, "the cache changed what a program computes");
    // a second pass: every body of every program is in the store now
    let verified = compile::body_cache_verified(|| values(programs));
    assert_eq!(verified, cold, "a verified hit changed what a program computes");
    cold
}

// r[verify lina.bodycache.key]
#[test]
fn an_edit_to_an_inlined_callee_reaches_its_callers() {
    // `inc` is small, so the optimizer copies it into `twice`, and
    // `twice` into `far`. Their texts stand, and their code must not.
    let a = "
fn inc(n: int) -> int { n + 1 }
fn twice(n: int) -> int { inc(inc(n)) }
fn far(n: int) -> int { twice(n) * 2 }
let TEST_VALUE = far(3);
";
    let b = a.replace("n + 1", "n + 2");
    let got = through_the_edits(&[a, &b, a, &b, a]);
    assert_eq!(got, vec![Captured::Int(10), Captured::Int(14), Captured::Int(10), Captured::Int(14), Captured::Int(10)]);
}

// r[verify lina.bodycache.key]
#[test]
fn a_global_that_moves_is_read_where_it_is() {
    // `read` names two globals. A `let` added above them moves their
    // registers in the entry frame.
    let a = "
let A = 1;
let B = 2;
fn read() -> int { B * 10 + A }
let TEST_VALUE = read();
";
    let b = "
let Z = 7;
let A = 1;
let B = 2;
fn read() -> int { B * 10 + A }
let TEST_VALUE = read() + Z;
";
    let c = "
let B = 2;
let A = 1;
fn read() -> int { B * 10 + A }
let TEST_VALUE = read();
";
    let got = through_the_edits(&[a, b, c, a, b, c]);
    assert_eq!(got[..3], [Captured::Int(21), Captured::Int(28), Captured::Int(21)]);
    assert_eq!(got[3..], got[..3]);
}

// r[verify lina.bodycache.key]
#[test]
fn a_global_whose_type_moves_recompiles_its_readers() {
    // `show` reads `G`. Its text stands while `G` goes from an int to a
    // float and to a struct.
    let a = "
struct P { x: int }
let G = 3;
fn show() { G }
let TEST_VALUE = show() + 1;
";
    let b = "
struct P { x: int }
let G = 3.5;
fn show() { G }
let TEST_VALUE = show() + 1.0;
";
    let c = "
struct P { x: int }
let G = P { x = 9 };
fn show() { G }
let TEST_VALUE = show().x + 1;
";
    let got = through_the_edits(&[a, b, c, b, a, c]);
    assert_eq!(got[..3], [Captured::Int(4), Captured::Float(4.5), Captured::Int(10)]);
}

// r[verify lina.bodycache.key]
#[test]
fn a_field_that_moves_is_read_at_its_new_slot() {
    // `gety` reads `p.y` by name. A field added ahead of it moves the slot.
    let a = "
struct P { x: int, y: int }
fn gety(p: P) -> int { p.y }
fn mk() -> P { P { x = 1, y = 2 } }
let TEST_VALUE = gety(mk());
";
    let b = "
struct P { w: int, x: int, y: int }
fn gety(p: P) -> int { p.y }
fn mk() -> P { P { w = 5, x = 1, y = 2 } }
let TEST_VALUE = gety(mk()) + mk().w;
";
    let c = "
struct P { y: int, x: int }
fn gety(p: P) -> int { p.y }
fn mk() -> P { P { x = 1, y = 2 } }
let TEST_VALUE = gety(mk());
";
    let got = through_the_edits(&[a, b, c, a, b, c]);
    assert_eq!(got[..3], [Captured::Int(2), Captured::Int(7), Captured::Int(2)]);
}

// r[verify lina.bodycache.key]
#[test]
fn a_struct_that_starts_to_be_written_is_shared_again() {
    // With no write to a `C`, the optimizer treats `C` as a value and
    // dissolves it. `poke` writes a field: a `C` is then one shared
    // object, and `twin`, whose text stands, must see the write.
    let a = "
struct C { n: int }
fn twin(c: C) -> int { let d = c; d.n + c.n }
fn make() -> C { C { n = 1 } }
let TEST_VALUE = twin(make());
";
    let b = "
struct C { n: int }
fn poke(c: C) { c.n = 5; }
fn twin(c: C) -> int { let d = c; d.n + c.n }
fn make() -> C { C { n = 1 } }
fn poked() -> C { let c = make(); poke(c); c }
let TEST_VALUE = twin(poked());
";
    let got = through_the_edits(&[a, b, a, b]);
    assert_eq!(got, vec![Captured::Int(2), Captured::Int(10), Captured::Int(2), Captured::Int(10)]);
}

// r[verify lina.bodycache.key]
#[test]
fn a_variant_that_moves_keeps_its_arm() {
    // `size` has a wildcard arm, so its text stands while the enum's
    // variants change order and one is added.
    let a = "
enum Sh { Dot, Line(int) }
fn size(s: Sh) -> int { match s { Sh::Line(n) => n, _ => 0 } }
let TEST_VALUE = size(Sh::Line(7)) * 10 + size(Sh::Dot);
";
    let b = "
enum Sh { Line(int), Dot }
fn size(s: Sh) -> int { match s { Sh::Line(n) => n, _ => 0 } }
let TEST_VALUE = size(Sh::Line(7)) * 10 + size(Sh::Dot);
";
    let c = "
enum Sh { Box(int, int), Dot, Line(int) }
fn size(s: Sh) -> int { match s { Sh::Line(n) => n, _ => 0 } }
let TEST_VALUE = size(Sh::Line(7)) * 10 + size(Sh::Box(2, 3)) + size(Sh::Dot);
";
    let got = through_the_edits(&[a, b, c, a, b, c]);
    assert!(got.iter().all(|v| *v == Captured::Int(70)), "{got:?}");
}

// r[verify lina.bodycache.key]
#[test]
fn a_local_that_a_closure_starts_to_write_becomes_a_cell() {
    // In `a` nothing captures `n`. In `b` a closure writes it, so `n`
    // lives in a capture cell, and the rest of `count` reads the cell.
    let a = "
fn count() -> int {
    let n = 0;
    n += 1;
    n * 10
}
let TEST_VALUE = count();
";
    let b = "
fn count() -> int {
    let n = 0;
    let inc = || { n += 1; };
    inc(); inc();
    n * 10
}
let TEST_VALUE = count();
";
    let got = through_the_edits(&[a, b, a, b]);
    assert_eq!(got, vec![Captured::Int(10), Captured::Int(20), Captured::Int(10), Captured::Int(20)]);
}

// r[verify lina.bodycache.key]
#[test]
fn a_generic_body_is_a_hit_on_the_next_compile() {
    // The solver numbers type parameters from a counter that runs on
    // across compiles. The key numbers them by first appearance, or no
    // generic body would ever hit.
    let program = "
struct Pair<T> { a: T, b: T }
fn first<T>(p: Pair<T>) -> T { p.a }
fn swap<T>(p: Pair<T>) -> Pair<T> { Pair { a = p.b, b = p.a } }
let TEST_VALUE = first(swap(Pair { a = 4, b = 9 })) * 100 + first(Pair { a = 6, b = 0 });
";
    assert_eq!(through_the_edits(&[program, program]), vec![Captured::Int(906), Captured::Int(906)]);
    if std::env::var("LINA_BODYCACHE").or_else(|_| std::env::var("MIMAS_BODYCACHE")).is_ok_and(|v| v == "0") {
        return;
    }
    assert_eq!(value(program), Captured::Int(906));
    assert_eq!(compile::body_cache_stats().1, 0, "a generic body missed on a text met before");
}

// r[verify lina.bodycache]
#[test]
fn a_walk_through_many_edits_matches_cold_compiles() {
    // One program with five places that each have two forms: 32 texts.
    // A fixed walk visits 60 of them, so most compiles meet bodies kept
    // from a text several edits back, in every combination.
    let text = |bits: u32| {
        let pick = |k: u32, off: &'static str, on: &'static str| if bits >> k & 1 == 1 { on } else { off };
        format!(
            "
struct V {{ x: int, y: int{field} }}
enum Op {{ {variants} }}
let K = {k};
fn step(n: int) -> int {{ n + {step} }}
fn run(n: int) -> int {{ step(step(n)) + K }}
fn norm(v: V) -> int {{ v.x * v.x + v.y * v.y }}
fn apply(o: Op, n: int) -> int {{ match o {{ Op::Add(k) => n + k, _ => n }} }}
{poke}
fn mk() -> V {{ let v = V {{ x = 3, y = 4{init} }}; {call} v }}
let TEST_VALUE = run(1) * 1000 + norm(mk()) + apply(Op::Add(5), 2);
",
            field = pick(0, "", ", z: int"),
            init = pick(0, "", ", z = 1"),
            variants = pick(1, "Add(int), Neg", "Neg, Add(int)"),
            k = pick(2, "1", "2"),
            step = pick(3, "1", "10"),
            poke = pick(4, "", "fn poke(v: V) { v.x = v.x + 1; }"),
            call = pick(4, "", "poke(v);"),
        )
    };
    let want = |bits: u32| {
        let step = if bits >> 3 & 1 == 1 { 10 } else { 1 };
        let k = if bits >> 2 & 1 == 1 { 2 } else { 1 };
        let x = if bits >> 4 & 1 == 1 { 4 } else { 3 };
        Captured::Int((1 + 2 * step + k) * 1000 + x * x + 16 + 7)
    };
    // a walk with no short cycle: x -> 5x + 3 mod 32 visits every text
    let mut bits = 0u32;
    let mut walk = Vec::new();
    for _ in 0..60 {
        walk.push(bits);
        bits = (bits * 5 + 3) % 32;
    }
    let programs: Vec<String> = walk.iter().map(|b| text(*b)).collect();
    let refs: Vec<&str> = programs.iter().map(String::as_str).collect();
    let got = through_the_edits(&refs);
    for (bits, v) in walk.iter().zip(&got) {
        assert_eq!(*v, want(*bits), "the program of bits {bits:05b}");
    }
}

// r[verify lina.bodycache.modes]
#[test]
fn the_modes_last_for_one_closure() {
    // `body_cache_off` and `body_cache_verified` set this thread's mode
    // and put the old one back, also when they nest.
    let program = PROGRAM.replace("if n == 0 { 0 }", "if n < 1 { 0 }");
    if std::env::var("LINA_BODYCACHE").or_else(|_| std::env::var("MIMAS_BODYCACHE")).is_ok() {
        return;
    }
    assert_eq!(value(&program), Captured::Int(9 + 55 + 8));
    compile::body_cache_off(|| {
        assert_eq!(value(&program), Captured::Int(9 + 55 + 8));
        assert_eq!(compile::body_cache_stats(), (0, 0), "the cache was read while off");
        compile::body_cache_verified(|| {
            assert_eq!(value(&program), Captured::Int(9 + 55 + 8));
            assert!(compile::body_cache_stats().0 >= 4, "verified found no hit to verify");
        });
        assert_eq!(value(&program), Captured::Int(9 + 55 + 8));
        assert_eq!(compile::body_cache_stats(), (0, 0), "off did not come back after the nested mode");
    });
    assert_eq!(value(&program), Captured::Int(9 + 55 + 8));
    assert_eq!(compile::body_cache_stats().1, 0, "on did not come back");
}
