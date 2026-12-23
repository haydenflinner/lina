//! The shared typed-effects fixture (`fixtures/lanes/effects_lanes.lina`)
//! on the interpreter and on the Cranelift JIT, in both `with_mono` modes.
//! The same file runs as wasm (`wasmgen/tests/emit_waffle.rs`) and as
//! TypeScript (`host/tsgen/tests/pacts.rs`); `effects_lanes.expected` holds
//! the interpreter's observations that every lane compares with.
//!
//! The fixture calls `to_int`, so this harness installs the scalar methods
//! (`natives::install_scalar`). `note` is the `keep` native here, so the kept log is what the program
//! observed at run time: the ordered handler effects, then the results and
//! the handler state. `TEST_VALUE` and the error are what the run emitted.
//! The digest is an emitted value that the test decodes into the order of
//! the Log effects.

use jit_test::natives;
use vm::{Captured, Vm};

const FIXTURE: &str = include_str!("../../fixtures/lanes/effects_lanes.lina");
const EXPECTED: &str = include_str!("../../fixtures/lanes/effects_lanes.expected");

/// The two Log effects of `checked`, in the other order: a fixture that a
/// lane must not pass.
const SWAP: (&str, &str) = (
    "    Log::put(4.0);\n    let t = Clock::now();",
    "    let t = Clock::now();\n    Log::put(4.0);",
);

/// One run: `TEST_VALUE`, the kept notes, the error.
type Run = (Option<Captured>, Vec<Captured>, Option<String>);

fn run(source: &str, jit: bool) -> Run {
    let (program, sources) = Vm::compile_parts(&[("main", source)], natives::install_scalar).expect("fixture compiles");
    let j = jit.then(|| jit::compile(&program).expect("jit compile"));
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install_scalar);
    if let Some(j) = &j {
        let bodies = j.bodies();
        assert!(bodies.iter().all(Option::is_some), "the JIT left a body to the interpreter");
        vm.install_bc(bodies);
    }
    let err = vm.run().err().map(|e| e.to_string());
    let value = vm.resolve_name("TEST_VALUE");
    let kept = vm.fixture::<natives::Kept>().0.borrow().clone();
    (value, kept, err)
}

fn line(key: &str) -> String {
    EXPECTED.lines().find_map(|l| l.strip_prefix(key)).unwrap_or_else(|| panic!("{key}")).to_string()
}

fn notes(section: &str) -> Vec<Captured> {
    EXPECTED
        .lines()
        .filter_map(|l| l.strip_prefix(&format!("{section} note ")))
        .map(|v| Captured::Float(v.parse().expect("a note value")))
        .collect()
}

fn decode(mut d: f64) -> Vec<f64> {
    let mut out = Vec::new();
    while d > 0.0 {
        out.insert(0, d % 8.0);
        d = (d / 8.0).floor();
    }
    out
}

/// The three runs of `fixture` on one lane, checked against the expected
/// observations. `Err` names the first difference.
fn compare(fixture: &str, jit: bool) -> Result<(), String> {
    let src = |entry: &str| format!("{fixture}\nfn note(x: float) {{ keep(x) }}\n{entry}\n");
    let ok = run(&src("let TEST_VALUE = run_ok();"), jit);
    let want_result = Captured::Float(line("ok result ").parse().unwrap());
    if ok.2.is_some() || ok.0.as_ref() != Some(&want_result) || ok.1 != notes("ok") {
        return Err(format!("run_ok: {ok:?}"));
    }
    let order: Vec<f64> = line("ok order ").split(' ').map(|c| c.parse().unwrap()).collect();
    match ok.1.get(ok.1.len() - 1) {
        Some(Captured::Float(d)) if decode(*d) == order => {}
        other => return Err(format!("the decoded effect order differs: {other:?}")),
    }
    let fault = run(&src("let TEST_VALUE = run_fault()!;"), jit);
    let error = fault.2.clone().unwrap_or_default();
    // the raise stops the run before TEST_VALUE is bound: it reads null
    if !matches!(fault.0, None | Some(Captured::Null)) || !error.contains(&line("fault error ")) || fault.1 != notes("fault") {
        return Err(format!("run_fault: {fault:?}"));
    }
    let rendered = run(&src("let TEST_VALUE = rendered();"), jit);
    if rendered.0 != Some(Captured::Str(line("render "))) {
        return Err(format!("rendered: {rendered:?}"));
    }
    Ok(())
}

// r[verify lina.fx.mono] r[verify lina.fx.with-discharge]
#[test]
fn the_shared_effects_fixture_matches_on_the_interpreter_and_the_jit() {
    assert_eq!(decode(line("ok digest ").parse().unwrap()), line("ok order ").split(' ').map(|c| c.parse::<f64>().unwrap()).collect::<Vec<_>>());
    let diverged = FIXTURE.replace(SWAP.0, SWAP.1);
    assert_ne!(diverged, FIXTURE);
    for on in [true, false] {
        compile::with_mono_mode(on, || {
            for jit in [false, true] {
                compare(FIXTURE, jit).unwrap_or_else(|e| panic!("mono {on} jit {jit}: {e}"));
                // negative control: effects in another order fail the lane
                assert!(compare(&diverged, jit).is_err(), "mono {on} jit {jit}: a diverged fixture passed");
            }
            // and the two lanes give the same runs, line for line
            let entry = "\nfn note(x: float) { keep(x) }\nlet TEST_VALUE = run_ok();\n";
            assert_eq!(run(&format!("{FIXTURE}{entry}"), false), run(&format!("{FIXTURE}{entry}"), true));
        });
    }
}

/// The raise fixture (`fixtures/lanes/raise_through.lina`), also run as
/// wasm in `wasmgen/tests/emit_waffle.rs`.
const RAISE: &str = include_str!("../../fixtures/lanes/raise_through.lina");

/// Each entry of the raise fixture, with what the interpreter gives.
const RAISE_ENTRIES: [&str; 10] = [
    "run_caught()",
    "run_uncaught()!",
    "run_dropped()",
    "message()",
    "run_trap()",
    "run_stored()",
    "run_stored_trap()",
    "run_nested()",
    "run_code()!",
    "run_deep_trap()",
];

/// One entry of `fixture` on one lane: `TEST_VALUE`, the notes, and the
/// first line of the error (the rest is a backtrace).
fn raise_run(fixture: &str, entry: &str, jit: bool) -> Run {
    let (value, kept, err) = run(
        &format!("{fixture}\nfn note(x: float) {{ keep(x) }}\nlet TEST_VALUE = {entry};\n"),
        jit,
    );
    (
        value,
        kept,
        err.map(|e| e.lines().next().unwrap_or("").to_string()),
    )
}

/// The raise fixture on the interpreter and the JIT, in both `with_mono`
/// modes: the same value, notes and error for every entry. The
/// interpreter's own results pin the fixture's meaning. A copy where
/// `stash` returns the raise it kept must change `run_stored` on both
/// lanes alike.
#[test]
fn the_raise_fixture_matches_on_the_interpreter_and_the_jit() {
    let stored = RAISE.replace(
        "        return y\n    }\n    5.0",
        "        return y\n    }\n    y",
    );
    assert_ne!(stored, RAISE);
    for on in [true, false] {
        compile::with_mono_mode(on, || {
            for entry in RAISE_ENTRIES {
                let vm = raise_run(RAISE, entry, false);
                let jit = raise_run(RAISE, entry, true);
                assert_eq!(vm, jit, "mono {on}: {entry}");
            }
            let value = |entry: &str| raise_run(RAISE, entry, false).0;
            assert_eq!(value("run_caught()"), Some(Captured::Float(2.5)));
            assert_eq!(value("run_stored()"), Some(Captured::Float(-6.5)));
            assert_eq!(value("run_nested()"), Some(Captured::Float(7.0)));
            assert_eq!(value("message()"), Some(Captured::Str("big".into())));
            let err = |entry: &str| raise_run(RAISE, entry, true).2.unwrap_or_default();
            assert!(
                err("run_uncaught()!").contains("raised error: big"),
                "{}",
                err("run_uncaught()!")
            );
            assert!(
                err("run_code()!").contains("raised error: 7"),
                "{}",
                err("run_code()!")
            );
            assert!(
                err("run_deep_trap()").contains("divided by zero"),
                "{}",
                err("run_deep_trap()")
            );
            // the control: both lanes see the change, and still agree
            let (a, b) = (
                raise_run(&stored, "run_stored()", false),
                raise_run(&stored, "run_stored()", true),
            );
            assert_eq!(a, b, "mono {on}: the stored copy");
            assert_ne!(
                a,
                raise_run(RAISE, "run_stored()", true),
                "mono {on}: the stored copy passed"
            );
        });
    }
}

/// The indirect raise fixture (`fixtures/lanes/raise_indirect.lina`): a
/// raise from a closure or a pact call. The same file runs as wasm
/// (`wasmgen/tests/emit_waffle.rs`), on bcgen bodies
/// (`bcgen-test/tests/parity.rs`) and as TypeScript
/// (`host/tsgen/tests/pacts.rs`).
const INDIRECT: &str = include_str!("../../fixtures/lanes/raise_indirect.lina");

/// Each entry of the indirect fixture, with `!` where it returns `float!`.
const INDIRECT_ENTRIES: [&str; 9] = [
    "late_catch()",
    "dropped()",
    "returned()",
    "uncaught()!",
    "later_trap()",
    "shown()",
    "shown_raise()",
    "escaped()",
    "uncaught_wide()!",
];

/// The pact calls each entry makes. The JIT hands each of these `CallPact`
/// ops to the interpreter (`vm::bc::take_delegated`), and no other op.
const INDIRECT_PACT_CALLS: [(&str, u64); 6] = [
    ("late_catch()", 2),
    ("dropped()", 2),
    ("returned()", 2),
    ("uncaught()!", 1),
    ("shown()", 2),
    ("shown_raise()", 1),
];

/// What the interpreter renders for `escaped()`: Rust's `{:?}` of each
/// payload, inside `<raised …>`.
const ESCAPED: &str = "<raised \"say \\\"hi\\\" \\\\ now\">|<raised \"tab\\there\\nnew\\rret\\0nul\">|\
<raised \"bell\\u{7}del\\u{7f}c1\\u{85}nb\\u{a0}shy\\u{ad}e\\u{301}\">|<raised \"é ü ß 日本 😀\">|\
<raised \"say \\\"hi\\\" \\\\ now\">";

/// The indirect fixture on the interpreter and the JIT, in both
/// `with_mono` modes: the same value, notes and first error line for
/// every entry. `run` fails when the JIT leaves any body to the
/// interpreter. Inside the bodies, only the `CallPact` ops run on the
/// interpreter (`INDIRECT_PACT_CALLS`). The interpreter's own
/// results pin the fixture's meaning. A copy with another escaped payload
/// must change `escaped()` on both lanes alike, in each mode.
// r[verify lina.fx.mono]
#[test]
fn the_indirect_raise_fixture_matches_on_the_interpreter_and_the_jit() {
    let changed = INDIRECT.replace("raise \"say \\\"hi\\\" \\\\ now\"", "raise \"say \\\"ho\\\" \\\\ now\"");
    assert_ne!(changed, INDIRECT);
    let mut bad = Vec::new();
    for on in [true, false] {
        compile::with_mono_mode(on, || {
            for entry in INDIRECT_ENTRIES {
                let vm = raise_run(INDIRECT, entry, false);
                vm::bc::record_delegated();
                let jit = raise_run(INDIRECT, entry, true);
                let handed = vm::bc::take_delegated();
                eprintln!("mono {on}: {entry}: ops the JIT handed to the interpreter: {handed:?}");
                // the JIT emits no pact dispatch: each `CallPact` op runs on
                // the interpreter, and the callee's body runs native again
                let pact_calls = INDIRECT_PACT_CALLS.iter().find(|(e, _)| *e == entry).map_or(0, |(_, n)| *n);
                let want: std::collections::BTreeMap<String, u64> =
                    (pact_calls > 0).then(|| ("CallPact".to_string(), pact_calls)).into_iter().collect();
                if handed != want {
                    bad.push(format!("mono {on}: {entry}: the interpreter ran {handed:?}, want {want:?}"));
                }
                if vm != jit {
                    bad.push(format!("mono {on}: {entry}: VM {vm:?}, JIT {jit:?}"));
                }
            }
            let value = |entry: &str| raise_run(INDIRECT, entry, false).0;
            let pins = [
                ("late_catch()", Captured::Float(2.0)),
                ("dropped()", Captured::Float(6.0)),
                ("returned()", Captured::Float(-11.25)),
                ("shown()", Captured::Str("4.0|-1.0|0|3.0|1.0".into())),
                ("shown_raise()", Captured::Str("<raised \"half\">|<raised 9>".into())),
                ("escaped()", Captured::Str(ESCAPED.into())),
            ];
            for (entry, want) in pins {
                if value(entry) != Some(want.clone()) {
                    bad.push(format!("mono {on}: {entry}: VM {:?}, want {want:?}", value(entry)));
                }
            }
            let err = |entry: &str| raise_run(INDIRECT, entry, false).2.unwrap_or_default();
            if !err("uncaught()!").contains("raised error: big") {
                bad.push(format!("mono {on}: uncaught: {}", err("uncaught()!")));
            }
            if !err("uncaught_wide()!").contains("raised error: é ü ß 日本 😀") {
                bad.push(format!("mono {on}: uncaught_wide: {}", err("uncaught_wide()!")));
            }
            if !err("later_trap()").contains("divided by zero") {
                bad.push(format!("mono {on}: later_trap: {}", err("later_trap()")));
            }
            // the control, in this mode on its own
            let (a, b) = (raise_run(&changed, "escaped()", false), raise_run(&changed, "escaped()", true));
            if a != b || a == raise_run(INDIRECT, "escaped()", false) {
                bad.push(format!("mono {on}: the changed payload: VM {a:?}, JIT {b:?}"));
            }
        });
    }
    assert!(bad.is_empty(), "{bad:#?}");
}
