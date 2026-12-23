//! Runs each fixture twice — once on the plain interpreter, once with the
//! bcgen-specialized body table installed — and diffs `TEST_VALUE`, the `keep`
//! log, and the error outcome.

use bcgen_test::{generated, natives};
use vm::{Captured, Vm};

fn run(
    source: &str,
    bodies: Option<Vec<Option<vm::bc::BodyFn>>>,
) -> (Option<Captured>, Vec<Captured>, Option<String>) {
    let (program, sources) =
        Vm::compile_parts(&[("main", source)], natives::install).expect("fixture compiles");
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install);
    if let Some(bodies) = bodies {
        vm.install_bc(bodies);
    }
    let err = vm.run().err().map(|e| e.to_string());
    let test_value = vm.resolve_name("TEST_VALUE");
    let kept = vm.fixture::<natives::Kept>().0.borrow().clone();
    (test_value, kept, err)
}

#[test]
fn cold_parity() {
    let source = include_str!("../fixtures/cold.lina");
    assert_eq!(
        run(source, None),
        run(source, Some(generated::cold::bodies()))
    );
}

/// The emitter covers the entire op set — the only `step` call site left in
/// generated source should be the one `_ =>` catch-all per body fn. If this
/// fails, either a new op landed (emit an arm for it) or an arm silently fell
/// back to delegation.
#[test]
fn every_op_specialized() {
    for src in [
        include_str!(concat!(env!("OUT_DIR"), "/basic.rs")),
        include_str!(concat!(env!("OUT_DIR"), "/cold.rs")),
        include_str!(concat!(env!("OUT_DIR"), "/deep.rs")),
        include_str!(concat!(env!("OUT_DIR"), "/mixed.rs")),
    ] {
        // the inner-body signature is `-> u8` (the gout/tag call convention);
        // the outlined cold exit helper `gbail` shares it — don't count it
        let bodies = src.matches(") -> u8 {").count() - src.matches("fn gbail").count();
        // shadow-init bails also say `=> return step(`; the catch-all is the
        // only `_ =>` arm (it sets `*op_ip` first, then flushes shadows)
        let delegates = src.matches("_ => { *io.op_ip = code.ip;").count();
        assert_eq!(bodies, delegates, "an op arm delegated to the interpreter");
    }
}

#[test]
fn basic_parity() {
    let source = include_str!("../fixtures/basic.lina");
    let bodies = generated::basic::bodies();
    assert!(!bodies.is_empty());
    assert_eq!(run(source, None), run(source, Some(bodies)));
}

/// Recursion past `INLINE_CALL_DEPTH` — the body fast-path hands off to
/// `Flow::Call` at the cap; both lanes must still land the same answer.
#[test]
fn deep_parity() {
    let source = include_str!("../fixtures/deep.lina");
    let (v, k, e) = run(source, Some(generated::deep::bodies()));
    assert!(e.is_none(), "specialized deep run errored: {e:?}");
    assert!(matches!(v, Some(Captured::Int(400))));
    assert_eq!(run(source, None), (v, k, e));
}

#[test]
fn mixed_parity() {
    let source = include_str!("../fixtures/mixed.lina");
    assert_eq!(
        run(source, None),
        run(source, Some(generated::mixed::bodies()))
    );
}

/// Sanity that the specialized path is actually being exercised, not silently
/// skipped — a bc-run fixture must produce the right answer, not just *an*
/// answer matching the interpreter's (which would also pass if `install_bc`
/// were a no-op and both runs ran plain).
#[test]
fn specialized_run_produces_values() {
    let source = include_str!("../fixtures/basic.lina");
    let (test_value, kept, err) = run(source, Some(generated::basic::bodies()));
    assert!(err.is_none(), "specialized run errored: {err:?}");
    assert!(matches!(test_value, Some(Captured::Int(208))));
    assert_eq!(kept.len(), 2);
}

// A program that prints `Show` values nested in lists and fields prints the
// same text on the interpreter and on bcgen bodies: a generated body's
// display op stops for the pending `show`s and resumes at that op, as an
// interpreted one does (r[verify lina.show.runtime]).
#[test]
fn show_parity() {
    let source = include_str!("../fixtures/show.lina");
    let interpreted = run(source, None);
    assert!(
        matches!(&interpreted.0, Some(Captured::Str(s)) if s.starts_with("[dot 1, dot 2]|Box { d: dot 3, n: 4 }|")),
        "{interpreted:?}"
    );
    assert_eq!(interpreted, run(source, Some(generated::show::bodies())));
}

// Pact dispatch whose arms include built-in receivers (`int`, `str`, a
// list) runs the same on bcgen bodies as on the interpreter.
#[test]
fn pact_dispatch_on_built_ins_parity() {
    let source = include_str!("../fixtures/pact_prim.lina");
    let interpreted = run(source, None);
    assert!(matches!(interpreted.0, Some(Captured::Int(111100))), "{interpreted:?}");
    assert_eq!(interpreted, run(source, Some(generated::pact_prim::bodies())));
}

/// Typed pact effects: static handlers (specialized clones), a dynamic one
/// (pact dispatch), a stateful handler, a raise through `with`, and a
/// rendered value. The native lane must match the interpreter exactly.
// r[verify lina.fx.mono] r[verify lina.fx.with-discharge]
#[test]
fn typed_effects_parity() {
    let source = include_str!("../fixtures/effects.lina");
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(
        plain.0,
        Some(Captured::Str("23|6|19|-89|23|-1|7@3|[11, 12, -1]".into()))
    );
    assert_eq!(plain, run(source, Some(generated::effects::bodies())));
}

/// A handler that faults inside a specialized callee: the same fault and
/// the same `keep` log in both lanes.
// r[verify lina.fx.mono]
#[test]
fn typed_effects_fault_parity() {
    let source = include_str!("../fixtures/effects_fault.lina");
    let plain = run(source, None);
    assert!(
        plain.2.as_deref().is_some_and(|e| e.contains("index out of bounds")),
        "{plain:?}"
    );
    assert_eq!(plain.1, vec![Captured::Int(4)]);
    assert_eq!(plain, run(source, Some(generated::effects_fault::bodies())));
}
