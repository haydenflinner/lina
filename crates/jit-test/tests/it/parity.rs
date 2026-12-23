//! Runs each fixture twice — once on the plain interpreter, once with the
//! Cranelift-JIT body table installed — and diffs `TEST_VALUE`, the `keep`
//! log, and the error outcome. Mirrors `bcgen-test`'s harness.

use jit_test::natives;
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

/// Compile the fixture and JIT all its bodies. The returned [`jit::Jit`] owns
/// the code memory — callers must keep it alive for the whole `install_bc`
/// run (the body table is raw pointers into the module).
fn jit_bodies(source: &str) -> jit::Jit {
    let (program, _sources) =
        Vm::compile_parts(&[("main", source)], natives::install).expect("fixture compiles");
    jit::compile(&program).expect("jit compile")
}

#[test]
fn basic_parity() {
    let source = include_str!("../../fixtures/basic.lina");
    let j = jit_bodies(source);
    let bodies = j.bodies();
    assert!(!bodies.is_empty());
    assert!(bodies.iter().all(|b| b.is_some()));
    assert_eq!(run(source, None), run(source, Some(bodies)));
}

// A frozen value (a dict's struct key here, or a value an ECS world keeps)
// faults on a write in both lanes. The JIT's inline store sees the held
// borrow and takes the helper, which reports the interpreter's error.
// r[verify lina.const.frozen]
#[test]
fn frozen_field_write_faults_in_both_lanes() {
    let source = "struct P { x: int }
fn bump(p: P) -> int { p.x = 2; p.x }
fn walk() -> int {
    let d: {P: int} = {:};
    d[P { x: 1 }] = 5;
    let s = 0;
    for (k, v) in d { s += bump(k) + v; }
    s
}
let TEST_VALUE = walk();";
    let pushes = "fn grow(xs: [int]) -> int { xs.push(1); xs.len() }
fn walk() -> int {
    let xs = [1, 2];
    freeze(xs);
    grow(xs)
}
let TEST_VALUE = walk();";
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(
        plain
            .2
            .as_deref()
            .is_some_and(|e| e.contains("cannot change a constant")),
        "{plain:?}"
    );
    assert_eq!(plain, run(source, Some(j.bodies())));
    let j = jit_bodies(pushes);
    let plain = run(pushes, None);
    assert!(
        plain
            .2
            .as_deref()
            .is_some_and(|e| e.contains("cannot change a constant")),
        "{plain:?}"
    );
    assert_eq!(plain, run(pushes, Some(j.bodies())));
}

// r[verify lina.dict.key.for]
#[test]
fn dict_keys_parity() {
    let source = include_str!("../../fixtures/dict_keys.lina");
    let j = jit_bodies(source);
    let (v, k, e) = run(source, Some(j.bodies()));
    assert!(e.is_none(), "jit dict run errored: {e:?}");
    // 10*100+1 + 0*100+2 + 3*100+3 = 1306; hits (0,0),(2,0),(4,0) = 3; n = 3; d[0] = 2
    assert!(matches!(v, Some(Captured::Int(1306035))), "{v:?}");
    assert_eq!(run(source, None), (v, k, e));
}

/// The helpers that took `Ctx` by value at the 6th integer slot crashed on
/// x86_64 Linux: `new_closure` (SIGSEGV in `basic_parity`), `new_instance`,
/// `bin`, `get_index` and `get_field`. This fixture makes closures with zero
/// to five captures, closures that share a captured local, a struct past the
/// inline field count, and index and field reads, and runs both lanes.
/// `abi::jit_abi_no_by_value_ctx` is the static half of the same check.
#[test]
fn closures_parity() {
    let source = include_str!("../../fixtures/closures.lina");
    let j = jit_bodies(source);
    assert!(j.bodies().iter().all(|b| b.is_some()));
    let (v, k, e) = run(source, Some(j.bodies()));
    assert!(e.is_none(), "jit closures run errored: {e:?}");
    // 7 + 27 + 33 + 46 + 10 + 7 + 2, see the fixture
    assert!(matches!(v, Some(Captured::Int(132))), "{v:?}");
    assert_eq!(run(source, None), (v, k, e));
}

#[test]
fn cold_parity() {
    let source = include_str!("../../fixtures/cold.lina");
    let j = jit_bodies(source);
    assert_eq!(run(source, None), run(source, Some(j.bodies())));
}

/// Recursion past `INLINE_CALL_DEPTH` — the body fast-path hands off to
/// `Flow::Call` at the cap; both lanes must still land the same answer.
#[test]
fn deep_parity() {
    let source = include_str!("../../fixtures/deep.lina");
    let j = jit_bodies(source);
    let (v, k, e) = run(source, Some(j.bodies()));
    assert!(e.is_none(), "jit deep run errored: {e:?}");
    assert!(matches!(v, Some(Captured::Int(600))));
    assert_eq!(run(source, None), (v, k, e));
}

#[test]
fn mixed_parity() {
    let source = include_str!("../../fixtures/mixed.lina");
    let j = jit_bodies(source);
    assert_eq!(run(source, None), run(source, Some(j.bodies())));
}

/// Accessor arms, borrowed places, place removal and a generator that
/// suspends while a borrow is live — the op families this cycle added.
/// `step_at` should make parity total, and this fixture proves it for
/// the new lowering paths rather than assuming it.
#[test]
fn subscripts_parity() {
    let source = include_str!("../../fixtures/subscripts.lina");
    let (program, _) =
        Vm::compile_parts(&[("main", source)], natives::install).expect("fixture compiles");
    let j = jit_bodies(source);
    let bodies = j.bodies();
    assert_eq!(bodies.len(), program.chunks.len());
    for (id, chunk) in program.chunks.iter() {
        assert_eq!(
            bodies[id.index()].is_some(),
            !vm::is_generator_chunk(chunk),
            "unexpected jit slot state for body {}",
            id.index()
        );
    }
    let (v, k, e) = run(source, Some(bodies));
    assert!(e.is_none(), "jit subscripts run errored: {e:?}");
    assert_eq!(run(source, None), (v, k, e));
}

/// Sanity that the JIT path is actually being exercised, not silently skipped
/// — a jit-run fixture must produce the right answer, not just *an* answer
/// matching the interpreter's (which would also pass if `install_bc` were a
/// no-op and both runs ran plain).
#[test]
fn jit_run_produces_values() {
    let source = include_str!("../../fixtures/basic.lina");
    let j = jit_bodies(source);
    let (test_value, kept, err) = run(source, Some(j.bodies()));
    assert!(err.is_none(), "jit run errored: {err:?}");
    assert!(matches!(test_value, Some(Captured::Int(208))));
    assert_eq!(kept.len(), 2);
}

/// Build a Vm for `source`, optionally with JIT bodies installed.
fn vm_for(source: &str, bodies: Option<Vec<Option<vm::bc::BodyFn>>>) -> Vm {
    let (program, sources) =
        Vm::compile_parts(&[("main", source)], natives::install).expect("fixture compiles");
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install);
    if let Some(bodies) = bodies {
        vm.install_bc(bodies);
    }
    vm
}

/// The host's per-entry op budget: an unbounded loop must fault with the same
/// "ran too long" error in both lanes — the JIT body decrements `ops_left`
/// itself, so the *count* it consumes must match the interpreter's.
#[test]
fn op_budget_parity() {
    let source = "let i = 0;\nwhile true { i += 1; }";
    let j = jit_bodies(source);

    let mut plain = vm_for(source, None);
    plain.set_op_budget(50_000);
    let err_plain = plain.run().unwrap_err().to_string();

    let mut jitted = vm_for(source, Some(j.bodies()));
    jitted.set_op_budget(50_000);
    let err_jit = jitted.run().unwrap_err().to_string();

    assert!(err_plain.contains("ran too long"), "{err_plain}");
    assert_eq!(err_plain, err_jit);
    assert_eq!(plain.ops_left(), jitted.ops_left());
}

/// A finite loop consumes the same budget under both lanes — this catches
/// bookkeeping drift (an op double-counted or skipped) that same-result tests
/// would hide.
#[test]
fn op_budget_consumption_parity() {
    let source = "let i = 0;\nwhile i < 100 { i += 1; }\nlet TEST_VALUE = i;";
    let j = jit_bodies(source);

    let mut plain = vm_for(source, None);
    plain.set_op_budget(1_000_000);
    plain.run().unwrap();

    let mut jitted = vm_for(source, Some(j.bodies()));
    jitted.set_op_budget(1_000_000);
    jitted.run().unwrap();

    assert_eq!(plain.ops_left(), jitted.ops_left());
}

/// The dispatch `fuel` window (FUEL ops per `run_dispatch` entry) — a loop far
/// past it forces the body to return `Flow::Next` mid-body and the driver to
/// re-enter at the exact op boundary.
#[test]
fn fuel_window_parity() {
    let source = "let i = 0;\nlet t = 0;\nwhile i < 10000 { i += 1; t += i mod 3; }\nkeep(i);\nlet TEST_VALUE = t;";
    let j = jit_bodies(source);
    assert_eq!(run(source, None), run(source, Some(j.bodies())));
}

/// Cooperative pause: `pause()` latches `state.paused` inside a native; the
/// next op boundary must observe it and hand control back (`run_frame` →
/// `false`), with the body's register shadows fully flushed and the top
/// frame's ip saved — resuming must continue at the right op.
#[test]
fn pause_parity() {
    let source = r#"
let hits = 0;
let i = 0;
while i < 5 {
    i += 1;
    pause();
    keep(i);
    hits += i;
}
let TEST_VALUE = hits;
"#;
    let j = jit_bodies(source);

    let run_frames = |bodies: Option<Vec<Option<vm::bc::BodyFn>>>| {
        let mut vm = vm_for(source, bodies);
        let mut frames = 0;
        loop {
            frames += 1;
            if vm.run_frame().expect("frame runs") {
                break;
            }
            assert!(frames < 100, "program never finished");
        }
        (
            frames,
            vm.resolve_name("TEST_VALUE"),
            vm.fixture::<natives::Kept>().0.borrow().clone(),
        )
    };

    let plain = run_frames(None);
    let jitted = run_frames(Some(j.bodies()));
    assert_eq!(plain, jitted);
    // five pauses → five paused frames plus the finishing one
    assert_eq!(plain.0, 6);
}

/// Single-word integer returns through nested compiled frames: exact values at
/// the fast sign/magnitude boundary, the first magnitudes that must use the
/// memory fallback, and the matching negative cases. `keep` records each one
/// independently so one bad decode cannot cancel against another.
#[test]
fn integer_boundary_nested_parity() {
    let source = r#"
fn leaf(x: int) -> int { x }
fn nest3(x: int) -> int { leaf(x) }
fn nest2(x: int) -> int { nest3(x) }
fn nest1(x: int) -> int { nest2(x) }
keep(nest1(4611686018427387903));
keep(nest1(4611686018427387904));
keep(nest1(-4611686018427387903));
keep(nest1(-4611686018427387904));
let TEST_VALUE = 0;
"#;
    let j = jit_bodies(source);
    let (v, k, e) = run(source, Some(j.bodies()));
    assert!(e.is_none(), "jit boundary run errored: {e:?}");
    assert_eq!(
        k,
        vec![
            Captured::Int(4611686018427387903),
            Captured::Int(4611686018427387904),
            Captured::Int(-4611686018427387903),
            Captured::Int(-4611686018427387904),
        ]
    );
    assert_eq!(run(source, None), (v, k, e));
}

/// A payload-free arithmetic error starts in a deeply inlined compiled callee
/// and crosses several compiled caller boundaries unchanged. The exact error
/// text — including its location — must match the interpreter lane.
#[test]
fn payload_free_error_crosses_inlined_calls_parity() {
    let source = r#"
fn leaf(z: int) -> int { 1 ~/ z }
fn nest2(z: int) -> int { leaf(z) + 1 }
fn nest1(z: int) -> int { nest2(z) + 1 }
let TEST_VALUE = nest1(0);
"#;
    let j = jit_bodies(source);
    let jit_result = run(source, Some(j.bodies()));
    let plain_result = run(source, None);
    assert_eq!(plain_result, jit_result);
    assert!(jit_result.2.is_some(), "division by zero did not error");
}

/// A cooperative pause inside an inlined compiled callee produces `Next` in
/// the callee, across the compiled caller boundary, and out to the driver.
/// The post-pause native call forces a real op boundary inside the callee —
/// a bare constant return can fold away the boundary this test exists for.
/// Resuming must re-enter the callee frame and return the integer through the
/// same boundary exactly — a corrupted `Next` would lose or finish the wrong
/// frame.
#[test]
fn pause_next_crosses_inlined_call_parity() {
    let source = r#"
fn callee() -> int {
    pause();
    host_add(1, 40)
}
fn caller() -> int {
    callee() + 1
}
let TEST_VALUE = caller();
"#;
    let j = jit_bodies(source);

    let run_frames = |bodies: Option<Vec<Option<vm::bc::BodyFn>>>| {
        let mut vm = vm_for(source, bodies);
        assert!(
            !vm.run_frame().expect("first frame runs"),
            "pause did not yield"
        );
        assert!(vm.run_frame().expect("second frame runs"), "did not finish");
        vm.resolve_name("TEST_VALUE")
    };

    let plain = run_frames(None);
    vm::bc::jit::flow_probe_reset();
    let jitted = run_frames(Some(j.bodies()));
    let probe = vm::bc::jit::flow_probe_snapshot();
    assert_eq!(plain, jitted);
    assert!(matches!(jitted, Some(Captured::Int(42))), "{jitted:?}");
    // With `vm/flow-probe` enabled this is the fast/word proof: a memory-
    // degraded `Next` is counted when the driver reads the fallback slot.
    // Without the feature the snapshot is always zero and the exactness check
    // above is the correctness half of the pair.
    assert_eq!(
        probe[vm::bc::jit::FLOW_PROBE_MEMORY_NEXT],
        0,
        "inlined-call Next degraded to the memory round-trip"
    );
}

/// A `Snapshot` taken mid-run (at a pause boundary) restores verbatim in the
/// other lane's world-view: restore the jit-run snapshot into a fresh jit VM,
/// run to completion, and the tail of the run must match the interpreter's.
#[test]
fn snapshot_restore_parity() {
    let source = r#"
let arr = [1, 2, 3];
let t = 0;
pause();
t = arr[0] + arr[1] + arr[2];
keep(t);
let TEST_VALUE = t;
"#;
    let j = jit_bodies(source);

    // jit lane: run to the pause, snapshot, then finish.
    let mut jit_vm = vm_for(source, Some(j.bodies()));
    assert_eq!(jit_vm.run_frame().unwrap(), false, "first frame pauses");
    let snap = jit_vm.snapshot().expect("snapshot at pause boundary");
    assert!(jit_vm.run_frame().unwrap(), "second frame finishes");
    let jit_tail = (
        jit_vm.resolve_name("TEST_VALUE"),
        jit_vm.fixture::<natives::Kept>().0.borrow().clone(),
    );

    // interpreter lane: same script, snapshot, restore the jit snapshot mid-run,
    // finish — must land the identical result.
    let mut plain_vm = vm_for(source, None);
    assert_eq!(plain_vm.run_frame().unwrap(), false);
    plain_vm.restore(&snap).expect("restore jit snapshot");
    assert!(plain_vm.run_frame().unwrap());
    let plain_tail = (
        plain_vm.resolve_name("TEST_VALUE"),
        plain_vm.fixture::<natives::Kept>().0.borrow().clone(),
    );

    assert_eq!(jit_tail, plain_tail);
    assert!(matches!(plain_tail.0, Some(Captured::Int(6))));
}

/// GC pressure: a loop that allocates fresh arrays/dicts every iteration while
/// scalar shadows stay live in registers — the body's flush-on-alloc keeps the
/// GC window consistent, and `collect_debt` between fuel batches must not
/// collect values the body still holds only in SSA vars... or in the window.
#[test]
fn gc_alloc_parity() {
    let source = r#"
let total = 0;
let i = 0;
while i < 500 {
    let a = [i, i * 2];
    let d = { k : a[1] };
    total += a[0] + d["k"]!;
    i += 1;
}
keep(total);
let TEST_VALUE = total;
"#;
    let j = jit_bodies(source);
    assert_eq!(run(source, None), run(source, Some(j.bodies())));
}

// A program that prints `Show` values nested in lists and fields prints
// the same text on the interpreter and on JIT bodies: a generated body's
// display op stops for the pending `show`s and resumes at that op, as an
// interpreted one does (r[verify lina.show.runtime]).
#[test]
fn show_parity() {
    let source = include_str!("../../fixtures/show.lina");
    let j = jit_bodies(source);
    let interpreted = run(source, None);
    assert!(
        matches!(&interpreted.0, Some(Captured::Str(s)) if s.starts_with("[dot 1, dot 2]|Box { d: dot 3, n: 4 }|")),
        "{interpreted:?}"
    );
    assert_eq!(interpreted, run(source, Some(j.bodies())));
}

// Pact dispatch whose arms include built-in receivers (`int`, `str`, a
// list) runs the same on JIT bodies as on the interpreter.
#[test]
fn pact_dispatch_on_built_ins_parity() {
    let source = include_str!("../../fixtures/pact_prim.lina");
    let j = jit_bodies(source);
    let interpreted = run(source, None);
    assert!(
        matches!(interpreted.0, Some(Captured::Int(111100))),
        "{interpreted:?}"
    );
    assert_eq!(interpreted, run(source, Some(j.bodies())));
}

// `+` on two lists whose element types meet (a generic leaf `V<?T>` beside
// a `[V<M>]`, and `[] + xs`), `while let v? = …` over an option and over a
// result, and an `if` expression as a call argument run the same on JIT
// bodies as on the interpreter.
// r[verify lina.list.concat.unify] r[verify lina.while.nullbind]
#[test]
fn papercut_fixes_parity() {
    let source = r#"
struct V<T> { name: str, kids: [V<T>] }
fn text<T>(s: str) -> V<T> { V { name = s, kids = [] } }
struct M { n: int }
fn btn(s: str) -> V<M> { V { name = s, kids = [] } }
fn lead(bs: [V<M>]) -> [V<M>] { [text("Why?")] + bs + [text("end")] }
fn opt(i: int) -> int? { if i < 3 { i } else { null } }
fn step(i: int) -> int! { if i < 4 { i } else { raise "done" } }
fn add(a: int, b: int) -> int { a + b }
let joined = lead([btn("a"), btn("b")]).len();
let empty = ([] + [1, 2, 3]).len();
let total = 0;
let i = 0;
while let v? = opt(i) { total += v; i += 1; }
let j = 0;
while let v? = step(j) { total += v * 10; j += 1; }
let picked = add(if total > 10 { 100 } else { 0 }, 1);
keep(joined);
keep(picked);
let TEST_VALUE = joined * 10000 + empty * 1000 + total * 10 + picked;
"#;
    let j = jit_bodies(source);
    let interpreted = run(source, None);
    // joined 4, empty 3, total 0+1+2 + (0+1+2+3)*10 = 63, picked 101
    assert!(
        matches!(interpreted.0, Some(Captured::Int(43731))),
        "{interpreted:?}"
    );
    assert_eq!(interpreted, run(source, Some(j.bodies())));
}

// A static `with` handler specializes its callees to direct calls
// (`compile::specialize_with`); the JIT runs the specialized bodies and
// must return what the interpreter returns.
// r[verify lina.fx.mono]
#[test]
fn typed_effects_with_parity() {
    let source = "pact Clock { fn now(self) -> int }
struct Fixed { t: int }
impl Clock for Fixed { fn now(self) -> int { self.t } }
struct Wall { t: int }
impl Clock for Wall { fn now(self) -> int { self.t * 2 } }
fn stamp() -> int needs { Clock } { Clock::now() }
fn twice() -> int needs { Clock } { stamp() + stamp() }
fn sum(n: int) -> int needs { Clock } {
    let s = 0;
    for i in 0..n { s += stamp() + i; }
    s
}
let a = with Clock = (Fixed { t = 3 }) { twice() + sum(10) };
let b = with Clock = (Wall { t = 3 }) { twice() + sum(10) };
let TEST_VALUE = [a, b];";
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(
        plain.0,
        Some(Captured::Array(vec![Captured::Int(81), Captured::Int(117)]))
    );
    assert_eq!(plain, run(source, Some(j.bodies())));
}

// Direct JIT dict[str] get/set, inline Array len, and inline null equality
// match the interpreter across inline ASCII, heap UTF-8, alternating keys,
// DynCheck integer shadows, non-string keys, and frozen-dict write errors.
#[test]
fn dict_str_len_null_eq_parity() {
    let source = r#"
fn count_keys(keys: [str]) -> int {
    let counts: {int} = {:};
    let n = keys.len();
    for i in 0..n {
        let k = keys[i];
        let prev = counts[k];
        let cur: int = if prev != null { prev } else { 0 };
        counts[k] = cur + 1;
    }
    let nulls = 0;
    if counts["missing"] == null { nulls += 1; }
    if null == counts["missing"] { nulls += 1; }
    if counts["alpha"] != null { nulls += 1; }
    if null != counts["alpha"] { nulls += 1; }
    let sum = 0;
    for (_, v) in counts { sum += v; }
    let arr_len = keys.len();
    let d_len = counts.len();
    sum * 1000 + d_len * 100 + arr_len * 10 + nulls
}
let keys = ["a", "alpha", "long-utf8-日本語-key", "a", "1", "long-utf8-日本語-key", "🦀", "a", "1"];
let TEST_VALUE = count_keys(keys);
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(plain, run(source, Some(j.bodies())));
}

#[test]
fn dict_str_frozen_write_parity() {
    let source = r#"
fn put(d: {int}, k: str, v: int) -> int {
    d[k] = v;
    d[k] ?? 0
}
fn walk() -> int {
    let d: {int} = {:};
    d["a"] = 1;
    freeze(d);
    put(d, "a", 2)
}
let TEST_VALUE = walk();
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(
        plain
            .2
            .as_deref()
            .is_some_and(|e| e.contains("cannot change a constant")),
        "{plain:?}"
    );
    assert_eq!(plain, run(source, Some(j.bodies())));
}

#[test]
fn dict_mixed_key_and_dyn_check_parity() {
    let source = r#"
fn mix() -> int {
    let d: {int: int} = {:};
    d[1] = 10;
    d[2] = 20;
    let x: int = d[1] ?? 0;
    let y: int = d[3] ?? 7;
    let a = [1, 2, 3];
    let n = a.len();
    let z = if d[1] == null { 100 } else { 0 };
    x + y + n + z + d.len()
}
let TEST_VALUE = mix();
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(plain, run(source, Some(j.bodies())));
}

// Regression test for dirty-shadow preservation across inline `Op::Len` and
// `Op::Bin(Identity/NotEqual)` fast paths before `NewArray`/`Push` returns.
#[test]
fn inline_len_and_null_eq_preserve_dirty_shadow_before_return_tuple() {
    let source = r#"
fn run_loop(xs: [int]) -> (int, int) {
    let dist = 0;
    let count = 0;
    let opt: int? = null;
    for x in xs {
        dist += x;
        count += 1;
    }
    let _flag = opt != null;
    (dist, count)
}
let xs: [int] = [];
for i in 0..4000 { xs.push(i mod 6 + 1); }
let TEST_VALUE = run_loop(xs);
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(plain, run(source, Some(j.bodies())));
}

// Combined #663 + #664 interaction: pure-loop ArrayStore hoisting, `Op::Len`
// across Dict/Array/compact stores, mixed `DivFloat` + `ModInt`, `Dict[Str]`
// direct get/set (including read-modify-write and missing null checks), and
// dirty scalar shadows before tuple return.
#[test]
fn dict_str_pure_loop_len_div_and_dirty_shadow_parity() {
    let source = r#"
fn grid_and_dict(trees: [int], occupied: [bool], keys: [str], w: int) -> (int, int, int, int) {
    let hits = 0;
    let sum_rc = 0;
    let n = trees.len();
    let fsum = 0.0;
    for i in 0..n {
        let p = trees[i];
        let q = p / w;
        let c = p mod w;
        fsum += q;
        if occupied[p] {
            hits += 1;
            sum_rc += c;
        }
    }
    let counts: {int} = {:};
    let nulls = 0;
    for j in 0..keys.len() {
        let k = keys[j];
        let prev = counts[k];
        if prev == null { nulls += 1; }
        let cur: int = if prev != null { prev } else { 0 };
        counts[k] = cur + 1;
    }
    let a = trees.len();
    let b = occupied.len();
    let d = counts.len();
    let miss_ok = counts["missing"] == null;
    let _chk = miss_ok != false;
    let fchk = if fsum > 0.0 { 1 } else { 0 };
    (hits, sum_rc + nulls + fchk, a + b + d, counts["alpha"] ?? 0)
}
let trees: [int] = [];
for i in 0..300 { trees.push((i * 7) mod 400); }
let occupied: [bool] = [];
for i in 0..400 { occupied.push(i mod 3 == 0); }
let keys = ["alpha", "b", "alpha", "long-utf8-日本語-key", "alpha", "🦀", "b"];
let TEST_VALUE = grid_and_dict(trees, occupied, keys, 20);
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(plain, run(source, Some(j.bodies())));
}

// Pure loop guard must reject a `Dict[Str]` receiver and still produce exact
// results when the same function reads a compact `ArrayStore` and a `Dict`
// through the same `Op::GetIndex` opcode (plus `d[k] == null` and `Len`).
#[test]
fn pure_loop_dict_fallback_and_bits_bool_forwarding_parity() {
    let source = r#"
fn lookup_dict(d: {int}, keys: [str]) -> int {
    let total = 0;
    for i in 0..keys.len() {
        let k = keys[i];
        let v = d[k];
        if v != null {
            total += v;
        }
    }
    total + d.len()
}
fn scan_bits(bits: [bool], idxs: [int]) -> int {
    let hits = 0;
    for i in 0..idxs.len() {
        let flag = bits[idxs[i]];
        let copy = flag;
        if copy { hits += 1; }
    }
    hits + bits.len()
}
let d: {int} = {:};
d["a"] = 5;
d["alpha"] = 10;
d["long-utf8-key"] = 20;
let keys = ["a", "miss", "alpha", "long-utf8-key", "a"];
let bits: [bool] = [];
for i in 0..130 { bits.push(i mod 2 == 0); }
let idxs: [int] = [];
for i in 0..300 { idxs.push(i mod 130); }
let TEST_VALUE = (lookup_dict(d, keys), scan_bits(bits, idxs));
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(plain, run(source, Some(j.bodies())));
}

// Hoisted pure-loop out-of-bounds retry must flush shadow-only hoisted
// `GetIndex` writes back to registers before taking the unspecialized retry
// and raising, and must preserve `Dict[Str]` updates done before the loop.
#[test]
fn pure_loop_oob_retry_flushes_hoisted_shadow_after_dict_write() {
    let source = r#"
fn boom(xs: [int], idxs: [int], d: {int}) -> int {
    d["before"] = 42;
    let acc = 0;
    for i in 0..idxs.len() {
        let j = idxs[i];
        acc += xs[j];
    }
    acc + (d["before"] ?? 0)
}
let xs: [int] = [];
for i in 0..300 { xs.push(i); }
let idxs: [int] = [];
for i in 0..10 { idxs.push(i); }
idxs.push(999);
let d: {int} = {:};
let TEST_VALUE = boom(xs, idxs, d);
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_some(), "expected OOB error, got {plain:?}");
    assert_eq!(plain, run(source, Some(j.bodies())));
}

// Direct `Dict[Str]` alias/self-assignment (`d[k] = d[k]`) and polymorphic
// `Op::Len` + null checks across `Val::Array`, `ArrayStore::U8/U16/Bits/Ints`,
// and `Dict`, including `DynCheck` int shadow refresh on dict lookup.
#[test]
fn dict_alias_and_polymorphic_len_parity() {
    let source = r#"
fn len_ints(x: [int]) -> int {
    let dummy = 0;
    dummy += 1;
    let n = x.len();
    n + dummy - 1
}
fn len_bools(x: [bool]) -> int {
    let dummy = 0;
    dummy += 1;
    let n = x.len();
    n + dummy - 1
}
fn len_dict(x: {int}) -> int {
    let dummy = 0;
    dummy += 1;
    let n = x.len();
    n + dummy - 1
}
fn len_opts(x: [int?]) -> int {
    let dummy = 0;
    dummy += 1;
    let n = x.len();
    n + dummy - 1
}
fn self_update_and_lens() -> (int, int, int, int) {
    let d: {int} = {:};
    d["a"] = 7;
    d["b"] = 11;
    d["a"] = d["a"] ?? 0;
    let x: int = d["a"] ?? 0;
    let y: int = d["missing"] ?? -1;
    let u8s: [int] = [];
    for i in 0..12 { u8s.push(i); }
    let u16s: [int] = [];
    for i in 0..300 { u16s.push(i); }
    let u32s: [int] = [];
    u32s.push(70000);
    let i64s: [int] = [];
    i64s.push(-5);
    i64s.push(5000000000);
    let bits: [bool] = [];
    for i in 0..70 { bits.push(i mod 2 == 1); }
    let mixed: [int?] = [1, null, 3, null];
    let z = if mixed[1] == null { 10 } else { 0 };
    (x + y + z, len_ints(u8s) + len_ints(u32s) + len_ints(i64s), len_ints(u16s) + len_bools(bits), len_dict(d) + len_opts(mixed))
}
let TEST_VALUE = self_update_and_lens();
"#;
    let j = jit_bodies(source);
    let plain = run(source, None);
    assert!(plain.2.is_none(), "{plain:?}");
    assert_eq!(plain, run(source, Some(j.bodies())));
}

/// The bcgen fixtures for typed effects, under the JIT: static and dynamic
/// handlers, a stateful handler, a raise through `with`, rendering, and a
/// handler fault.
// r[verify lina.fx.mono] r[verify lina.fx.with-discharge]
#[test]
fn typed_effects_fixture_parity() {
    for source in [
        include_str!("../../../bcgen-test/fixtures/effects.lina"),
        include_str!("../../../bcgen-test/fixtures/effects_fault.lina"),
    ] {
        let j = jit_bodies(source);
        let plain = run(source, None);
        assert!(plain.0.is_some() || plain.2.is_some(), "{plain:?}");
        assert_eq!(plain, run(source, Some(j.bodies())));
    }
}
