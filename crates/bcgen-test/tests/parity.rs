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

#[test]
fn bulk_collect_parity() {
    let source = include_str!("../fixtures/bulk_collect.lina");
    let plain = run(source, None);
    assert!(plain.2.is_none(), "plain bulk_collect errored: {:?}", plain.2);
    assert!(
        matches!(plain.0, Some(Captured::Int(1322))),
        "unexpected TEST_VALUE: {:?}",
        plain.0
    );

    vm::bc::record_delegated();
    let bc = run(source, Some(generated!(bulk_collect)));
    let handed = vm::bc::take_delegated();
    assert_eq!(plain, bc, "bcgen bulk_collect diverged from interpreter");
    assert!(
        handed.get("BulkEval").copied().unwrap_or(0) >= 5,
        "expected BulkEval ops executed inside bcgen bodies, saw: {handed:?}"
    );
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

/// The raise fixture's program, compiled in one `with_mono` mode and
/// loaded on a new VM, with or without the bodies bcgen built for it.
fn raise_vm(on: bool, bodies: Option<Generated>) -> Vm {
    let source = natives::raise_program(natives::RAISE_ENTRIES);
    let (program, sources) = vm::with_mono_mode(on, || {
        Vm::compile_parts(&[("main", source.as_str())], natives::install).expect("fixture compiles")
    });
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install);
    if let Some((fingerprint, bodies)) = bodies {
        vm.install_bc_for(fingerprint, bodies)
            .unwrap_or_else(|e| panic!("mode {on}: {e}"));
    }
    vm
}

/// The raise fixture of the other lanes, on the bodies bcgen built, in
/// both `with_mono` modes (`natives::RAISE_ENTRIES`): the entries that
/// return, at the top level, then the uncaught raise of
/// `run_uncaught()!`. The bodies must give the interpreter's `keep` log
/// and error.
// r[verify lina.fx.mono]
#[test]
fn the_raise_fixture_matches_on_bcgen_bodies() {
    for (on, built) in [
        (true, generated!(raise_mono)),
        (false, generated!(raise_plain)),
    ] {
        let go = |bodies: Option<Generated>| {
            let mut vm = raise_vm(on, bodies);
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
        // the returns of run_caught, run_dropped, message and run_nested
        for v in [
            Captured::Float(2.5),
            Captured::Float(7.0),
            Captured::Str("big".into()),
            Captured::Float(18.0),
        ] {
            assert!(plain.1.contains(&v), "mode {on}: {v:?} in {:?}", plain.1);
        }
        assert_eq!(plain, go(Some(built)), "mode {on}");
    }
}

/// The raise fixture's ten entries, in its order. `run_uncaught` and
/// `run_code` return a raise; `run_trap`, `run_stored_trap` and
/// `run_deep_trap` stop on a fault.
const RAISE_CALLS: [&str; 10] = [
    "run_caught",
    "run_uncaught",
    "run_dropped",
    "message",
    "run_trap",
    "run_stored",
    "run_stored_trap",
    "run_nested",
    "run_code",
    "run_deep_trap",
];

/// What one call of an entry by name left: its return or the first line
/// of its fault, the `keep` log it added, every live frame (chunk, ip,
/// base and registers), and the live GC objects and bytes after a full
/// collection.
type CallTrace = (
    Result<Captured, String>,
    Vec<Captured>,
    Vec<String>,
    (usize, usize),
);

/// Runs the top level, then calls all ten raise entries by name in three
/// rounds on that one VM, with no reset between calls.
fn raise_calls(mut vm: Vm) -> Vec<CallTrace> {
    let top = vm.run().err().map(|e| e.to_string());
    assert!(
        top.as_deref()
            .is_some_and(|e| e.contains("raised error: big")),
        "{top:?}"
    );
    let mut seen = vm.fixture::<natives::Kept>().0.borrow().len();
    let mut out = Vec::new();
    for _round in 0..3 {
        for name in RAISE_CALLS {
            let ret = vm
                .call_fn_result(name)
                .map_err(|e| e.to_string().lines().next().unwrap_or("").to_string());
            let kept = vm.fixture::<natives::Kept>().0.borrow().clone();
            let frames = vm
                .frames()
                .iter()
                .map(|f| {
                    format!(
                        "{:?} ip={} base={} {:?}",
                        f.chunk, f.ip, f.base, f.registers
                    )
                })
                .collect();
            let live = vm.mem_settle();
            out.push((ret, kept[seen..].to_vec(), frames, (vm.gc_count(), live)));
            seen = kept.len();
        }
    }
    out
}

/// All ten raise entries, called by name in turn on one VM in three
/// rounds, in both `with_mono` modes: the bodies bcgen built must give
/// the interpreter's return or fault, `keep` log, frames and live GC
/// object count after every call. A call leaves only the entry frame,
/// and a round leaves no more live objects than the round before it, so
/// no caught raise, fault or `with` region leaves a frame, a handler or
/// a value behind.
// r[verify lina.fx.mono]
#[test]
fn every_raise_entry_matches_on_one_bcgen_instance() {
    for (on, built) in [
        (true, generated!(raise_mono)),
        (false, generated!(raise_plain)),
    ] {
        let plain = raise_calls(raise_vm(on, None));
        let n = RAISE_CALLS.len();
        for (i, (ret, _, frames, _)) in plain.iter().enumerate() {
            let name = RAISE_CALLS[i % n];
            assert_eq!(frames.len(), 1, "mode {on}: {name} left frames {frames:?}");
            let fault = matches!(name, "run_trap" | "run_stored_trap" | "run_deep_trap");
            assert_eq!(ret.is_err(), fault, "mode {on}: {name} gave {ret:?}");
            if matches!(name, "run_uncaught" | "run_code") {
                assert!(
                    matches!(ret, Ok(Captured::Raised(_))),
                    "mode {on}: {name} gave {ret:?}"
                );
            }
        }
        // the rounds are the same, the live heap included: no entry sees
        // or keeps what an earlier call left
        assert_eq!(plain[n..2 * n], plain[2 * n..], "mode {on}");
        let bodies = raise_calls(raise_vm(on, Some(built)));
        for (i, (p, b)) in plain.iter().zip(&bodies).enumerate() {
            assert_eq!(p, b, "mode {on}: call {i} ({})", RAISE_CALLS[i % n]);
        }
    }
}

/// A raise caught out of a `with` region 200 times, then one caught out
/// of a plain call 200 times (`natives::CAUGHT_MANY`). The bodies did not
/// finish the first loop: an op that emitted no code (`Shadow`,
/// `TraceEdge`) left `code.ip` on itself, so a fuel exit at its gate
/// resumed on the same arm forever.
#[test]
fn many_caught_raises_finish_on_bcgen_bodies() {
    let plain = run(natives::CAUGHT_MANY, None);
    assert_eq!(
        plain.1,
        vec![
            Captured::Float(-200.0),
            Captured::Float(200.0),
            Captured::Float(-200.0)
        ]
    );
    assert_eq!(
        plain,
        run(natives::CAUGHT_MANY, Some(generated!(caught_many)))
    );
}

/// Every op arm moves `code.ip` on or leaves the body: an arm that is
/// only its gate runs again on each resume at that op, and never ends
/// (`many_caught_raises_finish_on_bcgen_bodies`).
#[test]
fn no_arm_is_only_a_gate() {
    for (name, src) in [
        ("basic", include_str!(concat!(env!("OUT_DIR"), "/basic.rs"))),
        (
            "effects",
            include_str!(concat!(env!("OUT_DIR"), "/effects.rs")),
        ),
        (
            "raise_mono",
            include_str!(concat!(env!("OUT_DIR"), "/raise_mono.rs")),
        ),
        (
            "raise_plain",
            include_str!(concat!(env!("OUT_DIR"), "/raise_plain.rs")),
        ),
        (
            "caught_many",
            include_str!(concat!(env!("OUT_DIR"), "/caught_many.rs")),
        ),
    ] {
        let lines: Vec<&str> = src.lines().map(str::trim).collect();
        for w in lines.windows(3) {
            let arm = w[0].ends_with("=> {")
                && w[0]
                    .split(' ')
                    .next()
                    .is_some_and(|ip| ip.parse::<usize>().is_ok());
            let gate = w[1] == "gateq!();" || w[1] == "gatep!();";
            assert!(
                !(arm && gate && w[2] == "}"),
                "{name}: arm {} is only a gate",
                w[0]
            );
        }
    }
}

/// The indirect raise fixture's program, compiled in one `with_mono` mode
/// and loaded on a new VM, with or without the bodies bcgen built for it.
fn indirect_vm(on: bool, bodies: Option<Generated>) -> Vm {
    let source = natives::indirect_program();
    let (program, sources) = vm::with_mono_mode(on, || {
        Vm::compile_parts(&[("main", source.as_str())], natives::install).expect("fixture compiles")
    });
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install);
    if let Some((fingerprint, bodies)) = bodies {
        vm.install_bc_for(fingerprint, bodies)
            .unwrap_or_else(|e| panic!("mode {on}: {e}"));
    }
    vm
}

/// The indirect fixture's entries, in its order. `uncaught` and
/// `uncaught_wide` return a raise; `later_trap` stops on a fault.
const INDIRECT_CALLS: [&str; 9] = [
    "late_catch",
    "dropped",
    "returned",
    "uncaught",
    "later_trap",
    "shown",
    "shown_raise",
    "escaped",
    "uncaught_wide",
];

/// What the interpreter renders for `escaped()`: Rust's `{:?}` of each
/// payload, inside `<raised …>`.
const ESCAPED: &str = "<raised \"say \\\"hi\\\" \\\\ now\">|<raised \"tab\\there\\nnew\\rret\\0nul\">|\
<raised \"bell\\u{7}del\\u{7f}c1\\u{85}nb\\u{a0}shy\\u{ad}e\\u{301}\">|<raised \"é ü ß 日本 😀\">|\
<raised \"say \\\"hi\\\" \\\\ now\">";

/// The top level of the indirect program (its first error line and its
/// `keep` log), then every entry called by name in three rounds on that
/// one VM, as `raise_calls` records them.
fn indirect_calls(mut vm: Vm) -> (Option<String>, Vec<Captured>, Vec<CallTrace>) {
    let top = vm
        .run()
        .err()
        .map(|e| e.to_string().lines().next().unwrap_or("").to_string());
    let mut seen = vm.fixture::<natives::Kept>().0.borrow().len();
    let first = vm.fixture::<natives::Kept>().0.borrow().clone();
    let mut out = Vec::new();
    for _round in 0..3 {
        for name in INDIRECT_CALLS {
            let ret = vm
                .call_fn_result(name)
                .map_err(|e| e.to_string().lines().next().unwrap_or("").to_string());
            let kept = vm.fixture::<natives::Kept>().0.borrow().clone();
            let frames = vm
                .frames()
                .iter()
                .map(|f| format!("{:?} ip={} base={} {:?}", f.chunk, f.ip, f.base, f.registers))
                .collect();
            let live = vm.mem_settle();
            out.push((ret, kept[seen..].to_vec(), frames, (vm.gc_count(), live)));
            seen = kept.len();
        }
    }
    (top, first, out)
}

/// The indirect raise fixture on the bodies bcgen built, in both
/// `with_mono` modes: the top level (`natives::INDIRECT_ENTRIES`), then
/// all nine entries by name in three rounds on one VM. The bodies must
/// give the interpreter's error, `keep` log, returns, faults, frames and
/// live heap. Every body of the program has a bcgen body, and the ops
/// those bodies hand to the interpreter (`vm::bc::take_delegated`) are
/// pinned, so native execution stays apart from the fallback.
// r[verify lina.fx.mono]
#[test]
fn the_indirect_raise_fixture_matches_on_bcgen_bodies() {
    let mut bad = Vec::new();
    for (on, built) in [
        (true, generated!(indirect_mono)),
        (false, generated!(indirect_plain)),
    ] {
        let missing = built.1.iter().filter(|b| b.is_none()).count();
        if missing > 0 {
            bad.push(format!("mode {on}: {missing} of {} bodies have no bcgen body", built.1.len()));
        }
        let plain = indirect_calls(indirect_vm(on, None));
        if !plain.0.as_deref().is_some_and(|e| e.contains("raised error: big")) {
            bad.push(format!("mode {on}: the top level gave {:?}", plain.0));
        }
        for v in [
            Captured::Float(2.0),
            Captured::Float(6.0),
            Captured::Float(-11.25),
            Captured::Str("4.0|-1.0|0|3.0|1.0".into()),
            Captured::Str("<raised \"half\">|<raised 9>".into()),
            Captured::Str(ESCAPED.into()),
        ] {
            if !plain.1.contains(&v) {
                bad.push(format!("mode {on}: no {v:?} in {:?}", plain.1));
            }
        }
        let n = INDIRECT_CALLS.len();
        for (i, (ret, _, frames, _)) in plain.2.iter().enumerate() {
            let name = INDIRECT_CALLS[i % n];
            if frames.len() != 1 {
                bad.push(format!("mode {on}: {name} left frames {frames:?}"));
            }
            let ok = match name {
                "later_trap" => ret.as_ref().is_err_and(|e| e.contains("divided by zero")),
                "uncaught" | "uncaught_wide" => matches!(ret, Ok(Captured::Raised(_))),
                _ => ret.is_ok(),
            };
            if !ok {
                bad.push(format!("mode {on}: {name} gave {ret:?}"));
            }
        }
        if plain.2[n..2 * n] != plain.2[2 * n..] {
            bad.push(format!("mode {on}: the second and third rounds differ"));
        }
        vm::bc::record_delegated();
        let bodies = indirect_calls(indirect_vm(on, Some(built)));
        let handed = vm::bc::take_delegated();
        eprintln!("mode {on}: ops the bcgen bodies handed to the interpreter: {handed:?}");
        // bcgen emits no pact dispatch: each pact call's `CallPact` op runs
        // on the interpreter, 10 at the top level and 10 in each round
        let want: std::collections::BTreeMap<String, u64> = [("CallPact".to_string(), 40)].into();
        if handed != want {
            bad.push(format!("mode {on}: the interpreter ran {handed:?}, want {want:?}"));
        }
        if (&plain.0, &plain.1) != (&bodies.0, &bodies.1) {
            bad.push(format!("mode {on}: top level: VM {:?} {:?}, bodies {:?} {:?}", plain.0, plain.1, bodies.0, bodies.1));
        }
        for (i, (p, b)) in plain.2.iter().zip(&bodies.2).enumerate() {
            if p != b {
                bad.push(format!("mode {on}: call {i} ({}): VM {p:?}, bodies {b:?}", INDIRECT_CALLS[i % n]));
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// Remainder parity (#758): valid dynamic & immediate remainders, `i64::MIN mod -1`
/// checked overflow (`RtErr::IntegerOverflow`, never a Rust panic), divisor zero
/// (`RtErr::ModByZero` including immediate `mod 0` in both dead and taken branches),
/// dependent octagon proved-safe vs unsafe `d < 0`, and mutated/shadowed locals.
#[test]
fn rem_parity() {
    const CALLS: &[(&str, Option<&str>)] = &[
        ("run_valid", None),
        ("run_min_neg1_dyn", Some("overflow")),
        ("run_min_neg1_imm", Some("overflow")),
        ("run_div_zero_dyn", Some("zero")),
        ("run_div_zero_imm", Some("zero")),
        ("run_div_zero_imm_taken_branch", Some("zero")),
        ("run_octagon_neg_trap", Some("overflow")),
        ("run_octagon_range_trap", Some("overflow")),
        ("run_octagon_if_trap", Some("overflow")),
        ("run_reassign_zero", Some("zero")),
        ("run_reassign_min", Some("overflow")),
        ("run_shadow_min", Some("overflow")),
        ("run_while_zero", Some("zero")),
    ];

    let source = include_str!("../fixtures/rem_parity.lina");
    let run_all = |bodies: Option<Generated>| {
        let mut vm = loaded(source);
        if let Some((fingerprint, bodies)) = bodies {
            vm.install_bc_for(fingerprint, bodies)
                .expect("rem_parity bodies match program");
        }
        let top_err = vm.run().err().map(|e| e.to_string());
        let top_val = vm.resolve_name("TEST_VALUE");
        let mut seen = vm.fixture::<natives::Kept>().0.borrow().len();
        let mut rows = Vec::new();
        for &(name, _) in CALLS {
            let ret = vm
                .call_fn_result(name)
                .map_err(|e| e.to_string().lines().next().unwrap_or("").to_string());
            let kept = vm.fixture::<natives::Kept>().0.borrow().clone();
            rows.push((name, ret, kept[seen..].to_vec()));
            seen = kept.len();
        }
        (top_val, top_err, rows)
    };

    let plain = run_all(None);
    assert!(plain.1.is_none(), "plain top-level errored: {:?}", plain.1);
    for ((name, want_err), (_, got, kept)) in CALLS.iter().zip(&plain.2) {
        match want_err {
            None => assert!(got.is_ok(), "plain {name} errored: {got:?}"),
            Some(needle) => assert!(
                got.as_ref()
                    .err()
                    .is_some_and(|e| e.to_lowercase().contains(needle)),
                "plain {name}: expected error containing `{needle}`, got {got:?}"
            ),
        }
        assert!(!kept.is_empty(), "plain {name} should log keep before exit");
    }

    vm::bc::record_delegated();
    let bc = run_all(Some(generated!(rem_parity)));
    let handed = vm::bc::take_delegated();
    assert_eq!(plain, bc, "bcgen rem_parity diverged from interpreter");
    assert!(
        handed.is_empty(),
        "expected every rem_parity op specialized in bcgen (zero delegation), saw: {handed:?}"
    );
}
