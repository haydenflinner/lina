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
