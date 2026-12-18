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

// r[verify lina.fx.fn-needs] r[verify lina.fx.pact-effect]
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

// r[verify lina.fx.with-discharge] r[verify lina.fx.with.restore]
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
