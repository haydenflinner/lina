//! Pact effects at parse: `needs { Pact }` on a `fn` lowers to a hidden
//! handler parameter, a call passes the handlers in scope, `P::m(…)` calls
//! the `P` handler, and `with P = h { … }` binds it for a region.

use super::utils::{parse, parse_to_strings};

fn errors(source: &str) -> Vec<String> {
    let (_, errors) = parse(source);
    errors.iter().map(ToString::to_string).collect()
}

const PACTS: &str = "pact Fs { fn read(self, path: str) -> str }
pact Clock { fn now(self) -> int }
pact Net { fn get(self, url: str) -> str }
";

// r[verify lina.fx.fn-needs]
#[test]
fn fn_needs_adds_a_handler_parameter() {
    let (stmts, errs) = parse_to_strings(&format!(
        "{PACTS}fn load(path: str) -> str needs {{ Fs, Clock }} {{ Fs::read(path) }}"
    ));
    assert!(errs.is_empty(), "{errs:?}");
    let load = stmts.last().unwrap();
    assert!(load.contains("__FxFs"), "{load}");
    assert!(load.contains("__fx_Fs"), "{load}");
    assert!(load.contains("__fx_Clock"), "{load}");
    // the effect call reads the handler
    assert!(load.contains("__fx_Fs.read(path)"), "{load}");
}

// r[verify lina.fx.fn-needs]
#[test]
fn fn_needs_takes_bits_and_pacts_in_either_place() {
    for src in [
        "fn f(x: int) -> int needs { net, Fs } where x > 0 { x }",
        "fn f(x: int) -> int where x > 0 needs { net, Fs } { x }",
        "fn f() needs {} { 1 }",
    ] {
        let errs = errors(&format!("{PACTS}{src}"));
        assert!(errs.is_empty(), "`{src}`: {errs:?}");
    }
    let errs = errors("fn f() needs { speed } { 1 }");
    assert!(
        errs.iter().any(|e| e.contains("expected an effect name")),
        "{errs:?}"
    );
}

// r[verify lina.fx.pact-effect]
#[test]
fn an_undeclared_pact_call_is_refused_by_name() {
    let errs = errors(&format!(
        "{PACTS}fn save(path: str) -> str needs {{ Fs, Clock }} {{ Net::get(path) }}"
    ));
    assert!(
        errs.iter().any(|e| e.contains("`Net` not in needs")),
        "{errs:?}"
    );
}

// r[verify lina.fx.pact-effect]
#[test]
fn a_call_to_a_needs_fn_is_left_for_the_solver() {
    // the parser does not know which fn a call reaches (a local closure, a
    // fn of another file, a method of one type among several): it leaves
    // the call as written, and the solver adds the handlers by resolution
    let (stmts, errs) = parse_to_strings(&format!(
        "{PACTS}fn load(p: str) -> str needs {{ Fs }} {{ Fs::read(p) }}
fn run_it(p: str) -> str needs {{ Clock }} {{ load(p) }}"
    ));
    assert!(errs.is_empty(), "{errs:?}");
    let run_it = stmts.last().unwrap();
    assert!(run_it.contains("load(p)"), "{run_it}");
    assert!(!run_it.contains("load(p, "), "{run_it}");
}

// r[verify lina.fx.with-discharge]
#[test]
fn with_discharges_the_pact() {
    let (stmts, errs) = parse_to_strings(&format!(
        "{PACTS}fn load(p: str) -> str needs {{ Fs }} {{ Fs::read(p) }}
fn run_it(p: str) -> str needs {{ Clock }} {{ with Fs = mem() {{ load(p) }} }}"
    ));
    assert!(errs.is_empty(), "{errs:?}");
    let main = stmts.last().unwrap();
    assert!(main.contains("let __fx_Fs = mem()"), "{main}");
    assert!(main.contains("load(p)"), "{main}");
}

// r[verify lina.fx.with-discharge]
#[test]
fn with_takes_several_bindings() {
    let (stmts, errs) = parse_to_strings(&format!(
        "{PACTS}let _x = with Fs = mem(), Clock = fixed(1700) {{ Clock::now() }};"
    ));
    assert!(errs.is_empty(), "{errs:?}");
    let x = stmts.last().unwrap();
    assert!(x.contains("let __fx_Fs = mem()"), "{x}");
    assert!(x.contains("let __fx_Clock = fixed(1700)"), "{x}");
    assert!(x.contains("__fx_Clock.now()"), "{x}");
    // a built-in bit and a pact in one region
    let errs = errors(&format!(
        "{PACTS}let _y = with rng = 7, Fs = mem() {{ 1 }};"
    ));
    assert!(errs.is_empty(), "{errs:?}");
}

// r[verify lina.fx.with-discharge]
#[test]
fn a_pact_only_region_lets_exits_through() {
    // a pact handler is a local: scope restores it on every exit
    let errs = errors(&format!(
        "{PACTS}fn f() -> int {{ with Fs = mem() {{ return 0 }} }}
fn g() -> int! {{ with Fs = mem() {{ h()? }} }}"
    ));
    assert!(!errs.iter().any(|e| e.contains("can't leave")), "{errs:?}");
    // a pushed bit in the same region still refuses the jump
    let errs = errors(&format!(
        "{PACTS}fn f() -> int {{ with rng = 1, Fs = mem() {{ return 0 }} }}"
    ));
    assert!(
        errs.iter()
            .any(|e| e.contains("can't leave a `with` region")),
        "{errs:?}"
    );
}

// r[verify lina.fx.with-discharge]
#[test]
fn a_nested_fn_does_not_see_the_outer_handler() {
    let errs = errors(&format!(
        "{PACTS}fn outer() -> str needs {{ Fs }} {{
    fn inner() -> str needs {{ Clock }} {{ Fs::read(\"a\") }}
    inner()
}}"
    ));
    assert!(
        errs.iter().any(|e| e.contains("`Fs` not in needs")),
        "{errs:?}"
    );
}

// r[verify lina.fx.grant-pact]
#[test]
fn needs_and_granting_name_pacts() {
    let errs = errors("needs { Fs, net }; use \"kit\" granting { Clock };");
    assert!(errs.is_empty(), "{errs:?}");
    let errs = errors("use \"kit\" granting { clock };");
    assert!(
        errs.iter().any(|e| e.contains("expected an effect name")),
        "{errs:?}"
    );
}

// r[verify lina.fx.pact-effect]
#[test]
fn pact_calls_outside_effect_scopes_stay_plain() {
    // no `needs` and no `with`: `Fs::read(x)` keeps its old meaning
    let (stmts, errs) = parse_to_strings(&format!(
        "{PACTS}fn f(x: Mem) -> str {{ Fs::read(x, y) }}"
    ));
    assert!(errs.is_empty(), "{errs:?}");
    assert!(
        stmts.last().unwrap().contains("Fs::read(x, y)"),
        "{stmts:?}"
    );
}

// r[verify lina.fx.pact-effect]
#[test]
fn a_pact_may_be_a_module_path() {
    // `needs`, the hidden bound, `with` and the effect call all take a path;
    // the handler is named for the whole path, so `a::Clock` and
    // `b::Clock` get two slots
    let (stmts, errs) = parse_to_strings(
        "fn load(p: str) -> str needs { std::io::Fs } { std::io::Fs::read(p) }
let _x = with k::Clock = fixed(1) { k::Clock::now() };",
    );
    assert!(errs.is_empty(), "{errs:?}");
    let load = &stmts[stmts.len() - 2];
    assert!(load.contains("__Fxstd__io__Fs: std::io::Fs"), "{load}");
    assert!(load.contains("__fx_std__io__Fs: __Fxstd__io__Fs"), "{load}");
    assert!(load.contains("__fx_std__io__Fs.read(p)"), "{load}");
    let x = stmts.last().unwrap();
    assert!(x.contains("let __fx_k__Clock = fixed(1)"), "{x}");
    assert!(x.contains("__fx_k__Clock.now()"), "{x}");
}

// r[verify lina.fx.pact-effect]
#[test]
fn two_pacts_of_one_name_get_two_handlers() {
    let (stmts, errs) = parse_to_strings(
        "fn both() -> int needs { a::Clock, b::Clock } { a::Clock::now() + b::Clock::now() }",
    );
    assert!(errs.is_empty(), "{errs:?}");
    let both = stmts.last().unwrap();
    assert!(both.contains("__fx_a__Clock.now() + __fx_b__Clock.now()"), "{both}");
}

// r[verify lina.fx.pact-effect]
#[test]
fn a_plain_name_reads_a_qualified_handler() {
    // `Clock::now()` under `needs { k::Clock }` in a file with no pact
    // `Clock` of its own: the one handler whose path ends in `Clock`
    let (stmts, errs) =
        parse_to_strings("fn f() -> int needs { k::Clock } { Clock::now() }");
    assert!(errs.is_empty(), "{errs:?}");
    assert!(stmts.last().unwrap().contains("__fx_k__Clock.now()"), "{stmts:?}");
    // with two such handlers the plain name is not rewritten to either
    let (stmts, _) =
        parse_to_strings("fn f() -> int needs { a::Clock, b::Clock } { Clock::now() }");
    let f = stmts.last().unwrap();
    assert!(!f.contains("__fx_a__Clock.now()") && !f.contains("__fx_b__Clock.now()"), "{f}");
}

// r[verify lina.generic.bound]
#[test]
fn a_bound_may_name_a_pact_of_a_module() {
    let (stmts, errs) = parse_to_strings("fn f<C: k::Clock>(c: C) -> int { c.now() }");
    assert!(errs.is_empty(), "{errs:?}");
    assert!(stmts.last().unwrap().contains("C: k::Clock"), "{stmts:?}");
}
