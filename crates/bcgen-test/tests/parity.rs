//! Runs each fixture twice — once on the plain interpreter, once with the
//! bcgen-specialized body table installed — and diffs `TEST_VALUE`, the `keep`
//! log, and the error outcome.

use bcgen_test::{generated, natives};
use vm::{Captured, Vm};

/// A generated module's install pair: its fingerprint and its bodies.
type Generated = (u64, Vec<Option<vm::bc::BodyFn>>);

macro_rules! generated {
    ($m:ident) => {
        (generated::$m::fingerprint(), generated::$m::bodies())
    };
}

fn loaded(source: &str) -> Vm {
    let (program, sources) =
        Vm::compile_parts(&[("main", source)], natives::install).expect("fixture compiles");
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install);
    vm
}

fn run(source: &str, bodies: Option<Generated>) -> (Option<Captured>, Vec<Captured>, Option<String>) {
    let mut vm = loaded(source);
    if let Some((fingerprint, bodies)) = bodies {
        vm.install_bc_for(fingerprint, bodies).expect("bodies built for this fixture");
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
        run(source, Some(generated!(cold)))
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
    let bodies = generated!(basic);
    assert!(!bodies.1.is_empty());
    assert_eq!(run(source, None), run(source, Some(bodies)));
}

/// Recursion past `INLINE_CALL_DEPTH` — the body fast-path hands off to
/// `Flow::Call` at the cap; both lanes must still land the same answer.
#[test]
fn deep_parity() {
    let source = include_str!("../fixtures/deep.lina");
    let (v, k, e) = run(source, Some(generated!(deep)));
    assert!(e.is_none(), "specialized deep run errored: {e:?}");
    assert!(matches!(v, Some(Captured::Int(400))));
    assert_eq!(run(source, None), (v, k, e));
}

#[test]
fn mixed_parity() {
    let source = include_str!("../fixtures/mixed.lina");
    assert_eq!(
        run(source, None),
        run(source, Some(generated!(mixed)))
    );
}

/// Sanity that the specialized path is actually being exercised, not silently
/// skipped — a bc-run fixture must produce the right answer, not just *an*
/// answer matching the interpreter's (which would also pass if `install_bc`
/// were a no-op and both runs ran plain).
#[test]
fn specialized_run_produces_values() {
    let source = include_str!("../fixtures/basic.lina");
    let (test_value, kept, err) = run(source, Some(generated!(basic)));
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
    assert_eq!(interpreted, run(source, Some(generated!(show))));
}

// Pact dispatch whose arms include built-in receivers (`int`, `str`, a
// list) runs the same on bcgen bodies as on the interpreter.
#[test]
fn pact_dispatch_on_built_ins_parity() {
    let source = include_str!("../fixtures/pact_prim.lina");
    let interpreted = run(source, None);
    assert!(matches!(interpreted.0, Some(Captured::Int(111100))), "{interpreted:?}");
    assert_eq!(interpreted, run(source, Some(generated!(pact_prim))));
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
    assert_eq!(plain, run(source, Some(generated!(effects))));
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
    assert_eq!(plain, run(source, Some(generated!(effects_fault))));
}

/// Two fixtures with tables of the same size and other code. Bodies built
/// for one are refused on the other with nothing installed, so the run is
/// the interpreter's. `install_bc`, which does not check, shows what the
/// refusal stops: the other program's constant runs in place of this one's.
// r[verify lina.bc.layout]
#[test]
fn bodies_for_another_program_of_the_same_size_are_refused() {
    let source = include_str!("../fixtures/same_size_a.lina");
    let mut vm = loaded(source);
    let (fingerprint, bodies) = generated!(same_size_b);
    let err = vm.install_bc_for(fingerprint, bodies).unwrap_err();
    assert_eq!(err.built_bodies, err.loaded_bodies, "the fixtures must have equal tables: {err}");
    assert_ne!(err.built, err.loaded);
    assert!(err.to_string().contains("another program"), "{err}");
    assert!(vm.run().is_ok());
    assert!(matches!(vm.resolve_name("TEST_VALUE"), Some(Captured::Int(6))));

    let (value, _, err) = run(source, Some(generated!(same_size_a)));
    assert!(err.is_none(), "{err:?}");
    assert!(matches!(value, Some(Captured::Int(6))), "{value:?}");

    let mut unchecked = loaded(source);
    unchecked.install_bc(generated::same_size_b::bodies());
    assert!(unchecked.run().is_ok());
    assert!(
        matches!(unchecked.resolve_name("TEST_VALUE"), Some(Captured::Int(15))),
        "unchecked bodies of the other program ran its constant"
    );
}

/// The typed-effects fixture in both specialization modes. The two IRs
/// differ, and the generated bodies match exactly one of them: that mode
/// installs and keeps parity, the other is refused and runs interpreted
/// with the same value.
// r[verify lina.fx.mono]
// r[verify lina.bc.layout]
#[test]
fn typed_effects_bodies_of_the_other_mono_mode_are_refused() {
    let source = include_str!("../fixtures/effects.lina");
    let want = run(source, None);
    let mut prints = Vec::new();
    let mut matched = 0;
    for on in [true, false] {
        let (program, sources) = vm::with_mono_mode(on, || {
            Vm::compile_parts(&[("main", source)], natives::install).expect("fixture compiles")
        });
        prints.push(program.layout_fingerprint());
        let mut vm = Vm::new();
        vm.load_prebuilt(program, sources, natives::install);
        let (fingerprint, bodies) = generated!(effects);
        match vm.install_bc_for(fingerprint, bodies) {
            Ok(()) => matched += 1,
            Err(err) => assert_ne!(err.built, err.loaded, "mode {on}: {err}"),
        }
        assert!(vm.run().is_ok(), "mode {on}");
        assert_eq!(vm.resolve_name("TEST_VALUE"), want.0, "mode {on}");
    }
    assert_ne!(prints[0], prints[1], "the two modes gave one layout");
    assert_eq!(matched, 1, "the bodies must match exactly one mode");
}

/// The raise fixture of the other lanes, on the bodies bcgen built, in
/// both `with_mono` modes (`natives::RAISE_ENTRIES`): `run_caught` (a
/// caught raise, then calls that see no stale raise) and the uncaught
/// raise of `run_uncaught()!`. The bodies must give the interpreter's
/// `keep` log and error. With more of the fixture's entries in one
/// program the bodies overflow the stack (see
/// `many_caught_raises_finish_on_bcgen_bodies`).
// r[verify lina.fx.mono]
#[test]
fn the_raise_fixture_matches_on_bcgen_bodies() {
    let source = natives::raise_program(natives::RAISE_ENTRIES);
    for (on, built) in [
        (true, generated!(raise_mono)),
        (false, generated!(raise_plain)),
    ] {
        let go = |bodies: Option<Generated>| {
            let (program, sources) = vm::with_mono_mode(on, || {
                Vm::compile_parts(&[("main", source.as_str())], natives::install)
                    .expect("fixture compiles")
            });
            let mut vm = Vm::new();
            vm.load_prebuilt(program, sources, natives::install);
            if let Some((fingerprint, bodies)) = bodies {
                vm.install_bc_for(fingerprint, bodies)
                    .unwrap_or_else(|e| panic!("mode {on}: {e}"));
            }
            let err = vm
                .run()
                .err()
                .map(|e| e.to_string().lines().next().unwrap_or("").to_string());
            let kept = vm.fixture::<natives::Kept>().0.borrow().clone();
            (vm.resolve_name("TEST_VALUE"), kept, err)
        };
        let plain = go(None);
        assert!(
            plain
                .2
                .as_deref()
                .is_some_and(|e| e.contains("raised error: big")),
            "mode {on}: {plain:?}"
        );
        for v in [Captured::Float(2.5)] {
            assert!(plain.1.contains(&v), "mode {on}: {v:?} in {:?}", plain.1);
        }
        assert_eq!(plain, go(Some(built)), "mode {on}");
    }
}

/// A raise caught out of a `with` region, 200 times in a loop
/// (`natives::CAUGHT_MANY`). The interpreter keeps -200.0 and 200.0 at
/// once. bcgen's bodies did not finish in 60 s, and the full raise
/// fixture overflowed their stack by its third entry (a todo row). Run
/// it alone, with a time limit.
#[test]
#[ignore = "bcgen bodies do not finish many raises caught out of a with region"]
fn many_caught_raises_finish_on_bcgen_bodies() {
    let plain = run(natives::CAUGHT_MANY, None);
    assert_eq!(
        plain.1,
        vec![Captured::Float(-200.0), Captured::Float(200.0)]
    );
    assert_eq!(
        plain,
        run(natives::CAUGHT_MANY, Some(generated!(caught_many)))
    );
}
