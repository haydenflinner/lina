//! Typed pact effects end to end: `fn … needs { Fs, Clock }`, the effect
//! calls `Fs::read(…)` against the handler in scope, `with` regions that
//! install and discharge handlers, and the static `with` specialization.
//! The parser lowers each pact to a hidden handler parameter (evidence
//! passing), so these run on the ordinary VM; `LINA_WITH_MONO` only
//! changes how the calls dispatch, never what they return.

use vm::{Captured, Vm};

/// The pacts and the deterministic handlers every case shares.
const KIT: &str = r#"
pact Fs {
    fn read(self, path: str) -> str
    fn write(self, path: str, body: str) -> int
}
pact Clock { fn now(self) -> int }
pact Net { fn get(self, url: str) -> str }
struct MemFs { files: {str: str} }
impl Fs for MemFs {
    fn read(self, path: str) -> str { self.files.get(path) ?? "" }
    fn write(self, path: str, body: str) -> int { self.files[path] = body; body.len() }
}
struct FixedClock { t: int }
impl Clock for FixedClock { fn now(self) -> int { self.t } }
fn save_note(path: str, body: str) -> int needs { Fs, Clock } {
    Fs::write(path, f"{Clock::now()}: {body}")
}
fn stamp() -> int needs { Clock } { Clock::now() }
"#;

fn run(src: &str) -> Vm {
    let mut vm = Vm::compile(&format!("{KIT}{src}"), library::std).expect("typed effects compiled");
    vm.run().expect("typed effects ran");
    vm
}

fn get(vm: &mut Vm, name: &str) -> Captured {
    vm.resolve_name(name).unwrap()
}

fn refusal(src: &str) -> String {
    match Vm::compile(&format!("{KIT}{src}"), library::std) {
        Ok(_) => panic!("expected a compile refusal for `{src}`"),
        Err(e) => e.to_string(),
    }
}

// r[verify lina.fx.fn-needs]
// r[verify lina.fx.pact-effect]
#[test]
fn save_note_runs_on_injected_handlers() {
    let mut vm = run(r#"
let mem = MemFs { files = {:} };
let n = with Fs = mem, Clock = (FixedClock { t = 1700 }) { save_note("a.md", "hi") };
let back = mem.read("a.md");
"#);
    assert_eq!(get(&mut vm, "n"), Captured::Int(8));
    assert_eq!(get(&mut vm, "back"), Captured::Str("1700: hi".into()));
}

// r[verify lina.fx.pact-effect]
#[test]
fn an_undeclared_pact_is_a_compile_error() {
    let e = refusal(r#"fn sync(p: str) -> str needs { Fs, Clock } { Net::get(p) }"#);
    assert!(e.contains("`Net` not in needs"), "{e}");
}

// r[verify lina.fx.with-discharge]
#[test]
fn a_callee_pact_must_be_held_or_discharged() {
    let e = refusal(r#"fn tick() -> int needs { Fs } { save_note("a", "b") }"#);
    assert!(e.contains("`Clock` not in needs"), "{e}");
    let mut vm = run(r#"
fn tick() -> int needs { Clock } { with Fs = (MemFs { files = {:} }) { save_note("a", "b") } }
let n = with Clock = (FixedClock { t = 9 }) { tick() };
"#);
    assert_eq!(get(&mut vm, "n"), Captured::Int(4));
}

// r[verify lina.fx.with-discharge]
#[test]
fn nested_with_shadows_and_restores() {
    let mut vm = run(r#"
let seen = with Clock = (FixedClock { t = 1 }) {
    let outer = stamp();
    let inner = with Clock = (FixedClock { t = 2 }) { stamp() };
    [outer, inner, stamp()]
};
"#);
    assert_eq!(
        get(&mut vm, "seen"),
        Captured::Array(vec![Captured::Int(1), Captured::Int(2), Captured::Int(1)])
    );
}

// r[verify lina.fx.with-discharge]
#[test]
fn an_early_exit_restores_the_outer_handler() {
    let mut vm = run(r#"
fn early(flag: bool) -> int needs { Clock } {
    let inner = with Clock = (FixedClock { t = 5 }) {
        if flag { return stamp() }
        stamp()
    };
    inner + stamp()
}
fn fallible(flag: bool) -> int! needs { Clock } {
    let inner = with Clock = (FixedClock { t = 5 }) {
        if flag { raise "stop" }
        stamp()
    };
    inner + stamp()
}
let a = with Clock = (FixedClock { t = 7 }) { early(true) };
let b = with Clock = (FixedClock { t = 7 }) { early(false) };
let c = with Clock = (FixedClock { t = 7 }) { fallible(false)! };
let d = with Clock = (FixedClock { t = 7 }) { fallible(true) };
let after = with Clock = (FixedClock { t = 7 }) { let _x = fallible(true); stamp() };
"#);
    assert_eq!(get(&mut vm, "a"), Captured::Int(5));
    assert_eq!(get(&mut vm, "b"), Captured::Int(12));
    assert_eq!(get(&mut vm, "c"), Captured::Int(12));
    assert_eq!(
        get(&mut vm, "d"),
        Captured::Raised(Box::new(Captured::Str("stop".into())))
    );
    assert_eq!(get(&mut vm, "after"), Captured::Int(7));
}

// r[verify lina.fx.with-discharge]
// r[verify lina.fx.with.restore]
#[test]
fn a_pact_and_a_bit_share_one_region() {
    let mut vm = run(r#"
let a = with rng = 7, Clock = (FixedClock { t = 100 }) { stamp() + int::random(10) };
let b = with rng = 7, Clock = (FixedClock { t = 100 }) { stamp() + int::random(10) };
"#);
    assert_eq!(get(&mut vm, "a"), get(&mut vm, "b"));
}

// r[verify lina.fx.fn-needs]
#[test]
fn fn_needs_bounds_built_in_bits() {
    let e = refusal(r#"fn loud() needs {} { print("x") }"#);
    assert!(e.contains("beyond its declared"), "{e}");
    let _ok = run(r#"fn loud() needs { io } { print("x") }"#);
}

/// The kit as a second file: its fns are parsed apart from the caller, so
/// only the solver's resolution can tell a call takes handlers.
fn run_files(files: &[(&str, &str)]) -> Vm {
    let mut vm = Vm::compile_files(files, library::std).expect("typed effects compiled");
    vm.run().expect("typed effects ran");
    vm
}

fn refusal_files(files: &[(&str, &str)]) -> String {
    match Vm::compile_files(files, library::std) {
        Ok(_) => panic!("expected a compile refusal for {files:?}"),
        Err(e) => e.to_string(),
    }
}

// r[verify lina.fx.with-discharge]
#[test]
fn a_needs_fn_of_another_file_takes_the_handler() {
    let mut vm = run_files(&[
        ("kit", KIT),
        (
            "main",
            r#"
fn twice() -> int needs { Clock } { stamp() + stamp() }
let n = with Clock = (FixedClock { t = 20 }) { twice() + 2 };
let mem = MemFs { files = {:} };
let k = with Fs = mem, Clock = (FixedClock { t = 3 }) { save_note("x", "y") };
"#,
        ),
    ]);
    assert_eq!(get(&mut vm, "n"), Captured::Int(42));
    assert_eq!(get(&mut vm, "k"), Captured::Int(4));
    let e = refusal_files(&[("kit", KIT), ("main", "fn bad() -> int { stamp() }")]);
    assert!(e.contains("`Clock` not in needs"), "{e}");
}

/// A module kit: `pub` items, read through `k::`.
const MOD_KIT: &str = r#"module k;
pub pact Clock { fn now(self) -> int }
pub struct FixedClock { t: int }
impl Clock for FixedClock { fn now(self) -> int { self.t } }
pub fn stamp() -> int needs { Clock } { Clock::now() + 1 }
"#;

// r[verify lina.fx.pact-effect]
// r[verify lina.generic.bound]
#[test]
fn a_pact_of_a_module_by_its_path() {
    let mut vm = run_files(&[
        ("k", MOD_KIT),
        (
            "main",
            r#"
fn mine() -> int needs { k::Clock } { k::Clock::now() * 10 + k::stamp() }
let a = with k::Clock = (k::FixedClock { t = 4 }) { mine() };
fn bounded<C: k::Clock>(c: C) -> int { c.now() }
let b = bounded(k::FixedClock { t = 7 });
"#,
        ),
    ]);
    assert_eq!(get(&mut vm, "a"), Captured::Int(45));
    assert_eq!(get(&mut vm, "b"), Captured::Int(7));
}

// r[verify lina.fx.with-discharge]
#[test]
fn a_method_takes_handlers_by_its_own_type() {
    // two types each have a method `m`; only `A.m` needs a `Clock`
    let src = r#"
struct A { x: int }
impl A { fn m(self) -> int needs { Clock } { self.x + Clock::now() } }
struct B { x: int }
impl B { fn m(self) -> int { self.x * 10 } }
let a = A { x = 1 };
let b = B { x = 2 };
let v = with Clock = (FixedClock { t = 100 }) { a.m() + b.m() };
let w = b.m();
"#;
    let mut vm = run(src);
    assert_eq!(get(&mut vm, "v"), Captured::Int(121));
    assert_eq!(get(&mut vm, "w"), Captured::Int(20));
    let e = refusal(&format!("{src}\nlet bad = a.m();"));
    assert!(e.contains("`Clock` not in needs: `m`"), "{e}");
}

// r[verify lina.fx.with-discharge]
#[test]
fn a_local_of_a_needs_fn_name_takes_no_handler() {
    // resolution picks the closure, so the call gets no handler argument
    let mut vm = run(r#"
let shadow = with Clock = (FixedClock { t = 1 }) {
    let stamp = |x: int| x * 100;
    stamp(2)
};
let ys = with Clock = (FixedClock { t = 5 }) { [1, 2].map(|i| i + stamp()) };
"#);
    assert_eq!(get(&mut vm, "shadow"), Captured::Int(200));
    assert_eq!(
        get(&mut vm, "ys"),
        Captured::Array(vec![Captured::Int(6), Captured::Int(7)])
    );
}

/// The #510 kits: an outside author's `Clock` kit and a `Net` kit, each a
/// file of its own, as `lina run` loads a `use "./…"` include.
const CLOCK_KIT: &str = r#"pact Clock { fn now(self) -> int }
fn stamp(note: str) -> str needs { Clock } { f"{Clock::now()}: {note}" }
"#;
const NET_KIT: &str = r#"pact Net { fn get(self, url: str) -> str }
fn fetch_title(url: str) -> str needs { Net } { Net::get(url) }
"#;

// r[verify lina.fx.grant-pact]
// r[verify lina.use.page.grant-check]
#[test]
fn a_file_include_grant_holds_its_kit_to_the_pacts() {
    let mut vm = run_files(&[
        ("clock-kit", CLOCK_KIT),
        (
            "grant",
            r#"use "./clock-kit" granting { Clock };
struct Fixed { t: int }
impl Clock for Fixed { fn now(self) -> int { self.t } }
fn note_now(n: str) -> str needs { Clock } { stamp(n) }
let s = with Clock = (Fixed { t = 9 }) { note_now("granted") };
"#,
        ),
    ]);
    assert_eq!(get(&mut vm, "s"), Captured::Str("9: granted".into()));
    // the kit needs `Net`; the page grants only `Clock`
    let e = refusal_files(&[
        ("net-kit", NET_KIT),
        ("deny", "use \"./net-kit\" granting { Clock };\npact Clock { fn now(self) -> int }"),
    ]);
    assert!(e.contains("needs pact `Net` in `fetch_title`"), "{e}");
    // a call from a fn that holds only `Clock` is refused at the call first
    let e = refusal_files(&[
        ("net-kit", NET_KIT),
        (
            "deny",
            "use \"./net-kit\" granting { Clock };\npact Clock { fn now(self) -> int }\n\
             fn read_title(u: str) -> str needs { Clock } { fetch_title(u) }",
        ),
    ]);
    assert!(e.contains("`Net` not in needs: `fetch_title`"), "{e}");
}

// r[verify lina.use.page.grant-check]
#[test]
fn a_file_include_grant_holds_its_kit_to_the_bits() {
    let e = refusal_files(&[
        ("iokit", "fn loud() { print(\"x\") }"),
        ("main", "use \"./iokit\" granting {};"),
    ]);
    assert!(e.contains("`fn loud` needs {io}"), "{e}");
    let _ok = run_files(&[
        ("iokit", "fn loud() { print(\"x\") }"),
        ("main", "use \"./iokit\" granting { io };"),
    ]);
}

/// The dogfood job: a sync over `Clock`, `Store`, `Net` and `Cancel`, its
/// kit a file of its own under a grant. The checks are Lina
/// (`tests/fx/sync.lina`): deterministic handlers, cancellation, a raise
/// through the region, record and replay, and a dynamic install.
const SYNC_KIT: &str = include_str!("../fx/sync-kit.lina");
const SYNC_CHECKS: &str = include_str!("../fx/sync.lina");

// r[verify lina.fx.with-discharge]
// r[verify lina.fx.grant-pact]
#[test]
fn the_sync_dogfood_checks_pass() {
    let mut vm = Vm::compile_files(&[("sync-kit", SYNC_KIT), ("sync", SYNC_CHECKS)], library::std)
        .unwrap_or_else(|e| panic!("tests/fx did not compile: {e}"));
    let results = vm.run_tests();
    assert!(results.len() >= 18, "only {} checks ran", results.len());
    let failed: Vec<_> = results.iter().filter(|r| !r.passed()).collect();
    assert!(failed.is_empty(), "{failed:?}");
}

// r[verify lina.fx.grant-pact]
#[test]
fn the_sync_kit_is_refused_without_net() {
    let narrowed = SYNC_CHECKS.replace(
        "granting { Clock, Store, Net, Cancel }",
        "granting { Clock, Store, Cancel }",
    );
    assert_ne!(narrowed, SYNC_CHECKS);
    let e = refusal_files(&[("sync-kit", SYNC_KIT), ("sync", &narrowed)]);
    assert!(e.contains("needs pact `Net` in `sync`"), "{e}");
}

/// Two module kits that each declare a pact `Clock`: one name, two pacts.
const A_KIT: &str = r#"module a;
pub pact Clock { fn now(self) -> int }
pub struct A { t: int }
impl Clock for A { fn now(self) -> int { self.t } }
pub fn stamp() -> int needs { Clock } { Clock::now() }
"#;
const B_KIT: &str = r#"module b;
pub pact Clock { fn now(self) -> int }
pub struct B { t: int }
impl Clock for B { fn now(self) -> int { self.t * 100 } }
pub fn stamp() -> int needs { Clock } { Clock::now() }
"#;

// r[verify lina.fx.pact-effect]
// r[verify lina.fx.with-discharge]
#[test]
fn two_pacts_of_one_name_keep_two_handlers() {
    let mut vm = run_files(&[
        ("a", A_KIT),
        ("b", B_KIT),
        (
            "main",
            r#"
fn both() -> int needs { a::Clock, b::Clock } {
    a::Clock::now() + b::Clock::now() + a::stamp() + b::stamp()
}
let v = with a::Clock = (a::A { t = 1 }), b::Clock = (b::B { t = 2 }) { both() };
let w = with b::Clock = (b::B { t = 3 }), a::Clock = (a::A { t = 4 }) { a::stamp() + b::stamp() };
"#,
        ),
    ]);
    assert_eq!(get(&mut vm, "v"), Captured::Int(402));
    assert_eq!(get(&mut vm, "w"), Captured::Int(304));
}

// r[verify lina.fx.pact-effect]
#[test]
fn a_handler_of_one_pact_does_not_serve_its_namesake() {
    // the effect call names `b::Clock`; only `a::Clock` is held
    let e = refusal_files(&[
        ("a", A_KIT),
        ("b", B_KIT),
        ("main", "fn one() -> int needs { a::Clock } { b::Clock::now() }"),
    ]);
    assert!(e.contains("`b::Clock` not in needs"), "{e}");
    // `b::stamp` needs `b`'s `Clock`; an `a::Clock` handler is no handler of it
    let e = refusal_files(&[
        ("a", A_KIT),
        ("b", B_KIT),
        ("main", "let v = with a::Clock = (a::A { t = 1 }) { b::stamp() };"),
    ]);
    assert!(e.contains("`Clock` not in needs: `b::stamp`"), "{e}");
    let e = refusal_files(&[
        ("a", A_KIT),
        ("b", B_KIT),
        ("main", "fn two() -> int needs { a::Clock } { a::stamp() + b::stamp() }"),
    ]);
    assert!(e.contains("`Clock` not in needs: `b::stamp`"), "{e}");
    // a plain `Clock` under two `Clock` needs is neither of them
    let e = refusal_files(&[
        ("a", A_KIT),
        ("b", B_KIT),
        ("main", "fn amb() -> int needs { a::Clock, b::Clock } { Clock::now() }"),
    ]);
    assert!(!e.is_empty(), "{e}");
}

// r[verify lina.fx.grant-pact]
#[test]
fn a_grant_of_one_pact_does_not_cover_its_namesake() {
    // the kit `b` needs `b::Clock`; the grant names `a::Clock`
    let e = refusal_files(&[
        ("a", A_KIT),
        ("b", B_KIT),
        ("main", "use \"./b\" granting { a::Clock };"),
    ]);
    assert!(e.contains("needs pact `Clock` in `stamp`"), "{e}");
    assert!(e.contains("grants only {a::Clock}"), "{e}");
    let mut vm = run_files(&[
        ("a", A_KIT),
        ("b", B_KIT),
        (
            "main",
            "use \"./b\" granting { b::Clock };\n\
             let v = with b::Clock = (b::B { t = 5 }) { b::stamp() };",
        ),
    ]);
    assert_eq!(get(&mut vm, "v"), Captured::Int(500));
}

// r[verify lina.fx.grant-pact]
#[test]
fn a_grant_of_a_path_no_module_declares_grants_nothing() {
    // `b` has no pact of its own; its `stamp` needs `a::Clock`. The grant
    // names `b::Clock`, which no module declares, so it covers nothing,
    // not the one `Clock` there is.
    let b_uses_a = "module b;\npub fn stamp() -> int needs { a::Clock } { a::Clock::now() }\n";
    let e = refusal_files(&[
        ("a", A_KIT),
        ("b", b_uses_a),
        ("main", "use \"./b\" granting { b::Clock };"),
    ]);
    assert!(e.contains("needs pact `a::Clock` in `stamp`"), "{e}");
    let _ok = run_files(&[("a", A_KIT), ("b", b_uses_a), ("main", "use \"./b\" granting { a::Clock };")]);
}

/// Higher-order code: a closure's body, or a fn named as a value, is
/// charged where it is written; a call through the value adds nothing.
const HO: &str = r#"
fn apply(f: (int) -> int, x: int) -> int needs {} { f(x) }
fn twice(f: (int) -> int, x: int) -> int needs {} { let g = f; g(g(x)) }
struct Cb { f: (int) -> int }
fn run_cb(c: Cb) -> int needs {} { (c.f)(1) }
fn shout(x: int) -> int { print("x"); x }
"#;

// r[verify lina.fx.fn-value]
#[test]
fn a_call_through_a_fn_value_adds_no_effect_of_its_own() {
    let mut vm = run(&format!(
        "{HO}
fn inc_all(xs: [int]) -> [int] needs {{}} {{ xs.map(|i| i + 1) }}
fn quiet() -> int needs {{}} {{
    apply(|x| x * 2, 1) + twice(|x| x + 1, 1) + run_cb(Cb {{ f = |x| x + 3 }})
}}
fn loud() -> int needs {{ io }} {{ apply(shout, 1) + [2].map(shout)[0] }}
fn later() -> int needs {{ Clock }} {{ apply(|x| Clock::now() + x, 1) }}
let n = 3;
fn reads_global() -> int needs {{}} {{ n + 1 }}
let a = inc_all([1, 2]);
let q = quiet();
let l = loud();
let t = with Clock = (FixedClock {{ t = 40 }}) {{ later() }};
let r = reads_global();
"
    ));
    assert_eq!(get(&mut vm, "q"), Captured::Int(9));
    assert_eq!(get(&mut vm, "l"), Captured::Int(3));
    assert_eq!(get(&mut vm, "t"), Captured::Int(41));
    assert_eq!(get(&mut vm, "r"), Captured::Int(4));
}

// r[verify lina.fx.fn-value]
#[test]
fn a_fn_value_brings_its_effects_where_it_is_made() {
    for (body, why) in [
        ("fn bad() -> int needs {} { apply(|x| { print(\"x\"); x }, 1) }", "closure"),
        ("fn bad() -> int needs {} { apply(shout, 1) }", "fn item"),
        ("fn bad() -> [int] needs {} { [1].map(shout) }", "fn item to a native"),
        ("fn bad() -> int needs {} { run_cb(Cb { f = |x| { print(\"x\"); x } }) }", "field"),
        ("fn bad() -> (int) -> int needs {} { |x| { print(\"x\"); x } }", "returned closure"),
        ("fn bad() needs {} { [\"x\"].map(print) }", "native as a value"),
    ] {
        let e = refusal(&format!("{HO}{body}"));
        assert!(e.contains("`bad` does {io}"), "{why}: {e}");
    }
}

// r[verify lina.fx.fn-value]
#[test]
fn a_fn_value_from_a_top_level_let_counts_as_every_effect() {
    // the value did not come in through the call, so its body's effects
    // are not the caller's to answer for
    for body in [
        "let g = |x: int| { print(\"x\"); x };\nfn bad() -> int needs {} { g(1) }",
        "let g = |x: int| { print(\"x\"); x };\nfn bad() -> int needs {} { let h = g; h(1) }",
        "let reg = Cb { f = |x| x };\nfn bad() -> int needs {} { (reg.f)(1) }",
        "let reg = Cb { f = |x| x };\nfn bad() -> int needs {} { let c = reg; run_cb(c) }",
    ] {
        let e = refusal(&format!("{HO}{body}"));
        assert!(e.contains("`bad` does {doc, net"), "{body}: {e}");
    }
}
