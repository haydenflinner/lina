//! The adaptive-tiering loop end to end: hotness counting in the
//! interpreter, threshold-triggered compilation at batch boundaries,
//! mid-run installation, the knob policy seam, and the inertness
//! refusal for generators. Correctness of the *mechanics* is the point
//! — the compiled code itself is the same cranelift emission `parity`
//! covers whole-program.

use jit_test::natives;
use vm::{Captured, Vm, tier};

/// Compile `source`, return the parts every test Vm is built from.
fn parts(source: &str) -> (compile::Program, vm::Sources) {
    Vm::compile_parts(&[("main", source)], natives::install).expect("fixture compiles")
}

/// A fresh tiered Vm for `source` — cranelift compiler, `threshold` ops
/// per chunk before it queues for compilation.
fn tiered_vm(program: &compile::Program, sources: &vm::Sources, threshold: u32) -> Vm {
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering(
        Box::new(jit::Compiler::new()),
        tier::Config {
            threshold,
            ..Default::default()
        },
    );
    vm
}

/// The never-completing timing extreme. Requests are accepted and dropped;
/// every body must simply keep interpreting.
struct NeverSink;

impl tier::CompileSink for NeverSink {
    fn submit(&mut self, _request: tier::CompileRequest) {}

    fn drain(&mut self) -> Vec<tier::CompileCompletion> {
        Vec::new()
    }
}

/// A test-controlled sink. Requests wait in plain sight until the test calls
/// `complete_one`, which makes snapshot, epoch and backpressure assertions
/// independent of worker scheduling.
#[derive(Clone, Default)]
struct ManualSink {
    state: std::sync::Arc<
        std::sync::Mutex<(
            std::collections::VecDeque<tier::CompileRequest>,
            std::collections::VecDeque<tier::CompileCompletion>,
        )>,
    >,
}

impl ManualSink {
    fn complete_one(&self) -> bool {
        let request = {
            let mut state = self.state.lock().unwrap();
            state.0.pop_front()
        };
        let Some(request) = request else {
            return false;
        };
        let t0 = std::time::Instant::now();
        let mut compiler = jit::Compiler::new();
        let results = tier::Compiler::compile_chunks(
            &mut compiler,
            &request.input.chunks,
            &request.input.bytes,
            &request.bodies,
            &[],
            &request.knobs,
        );
        let compile_time = t0.elapsed();
        self.state
            .lock()
            .unwrap()
            .1
            .push_back(tier::CompileCompletion {
                epoch: request.epoch,
                id: request.id,
                results,
                compile_time,
            });
        true
    }

    fn queued(&self) -> usize {
        self.state.lock().unwrap().0.len()
    }
}

impl tier::CompileSink for ManualSink {
    fn submit(&mut self, request: tier::CompileRequest) {
        self.state.lock().unwrap().0.push_back(request);
    }

    fn drain(&mut self) -> Vec<tier::CompileCompletion> {
        self.state.lock().unwrap().1.drain(..).collect()
    }
}

fn run_plain(
    program: &compile::Program,
    sources: &vm::Sources,
) -> (Option<Captured>, Vec<Captured>) {
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    assert!(vm.run().is_ok());
    (
        vm.resolve_name("TEST_VALUE"),
        vm.fixture::<natives::Kept>().0.borrow().clone(),
    )
}

/// One long-running loop inside a single function — the canonical
/// tier-up shape. `hot` runs about 6 ops per iteration, 100k iterations
/// ≈ 600k ops interpreted if nothing ever tiered.
const HOT: &str = "
fn hot(n: int) -> int {
    let s = 0;
    for i in n {
        s += i * 2;
    }
    s
}
let TEST_VALUE = hot(100000);
";

/// The central claim: a chunk that crosses the hotness threshold is
/// compiled *while the program is still running* and the running frame
/// goes native at the next batch boundary — with the result identical
/// to the interpreter's.
#[test]
fn tier_up_mid_run() {
    let (program, sources) = parts(HOT);
    let (want, _) = run_plain(&program, &sources);

    let threshold = 512u32;
    let mut vm = tiered_vm(&program, &sources, threshold);
    assert!(vm.run().is_ok(), "tiered run errored");
    assert_eq!(
        vm.resolve_name("TEST_VALUE"),
        want,
        "tiered result diverged"
    );

    let report = vm.tier_report().expect("tiering was enabled");
    assert!(
        !report.compiled.is_empty(),
        "nothing tiered up — the loop never compiled"
    );
    assert!(
        report.failed.is_empty(),
        "compile failures: {:?}",
        report.failed
    );
    // the observable proof installation happened mid-run: counting stops
    // when the body goes native, so the hot chunk's counter froze within
    // one FUEL batch of the threshold — nowhere near the ~600k ops the
    // loop actually executed
    for record in &report.compiled {
        let count = report.counts[record.body.index()];
        assert!(
            count <= threshold as u64 + 1024,
            "body {} counted {count} ops — past threshold+FUEL, so it kept \
             dispatching interpreted after tier-up (or never went native)",
            record.body.index(),
        );
        assert!(
            record.code_size > 0,
            "compiled body {} has no code",
            record.body.index()
        );
        assert!(
            record.chunk_ops > 0,
            "compiled body {} has no op metadata",
            record.body.index()
        );
        assert!(
            record.registers > 0,
            "compiled body {} has no register metadata",
            record.body.index()
        );
        assert!(
            record.flush_sites > 0,
            "compiled body {} has no flush metadata",
            record.body.index()
        );
    }
    assert!(
        report
            .compiled
            .iter()
            .any(|record| report.native_counts[record.body.index()] > 0),
        "no compiled body counted post-compile ops: {:?}",
        report.native_counts
    );
    assert!(
        report.native_ops > 100_000,
        "the tiered 100k-iteration loop counted only {} native ops",
        report.native_ops
    );
    assert!(
        report.total_ops > 100_000,
        "cumulative accounting counted only {} total ops",
        report.total_ops
    );
    assert_eq!(report.total_ops, report.interpreted_ops + report.native_ops);
}

#[test]
fn hot_counts_match_trace_exactly_across_calls() {
    let source = "
fn even(n: int) -> int { if n == 0 { 0 } else { odd(n - 1) + 1 } }
fn odd(n: int) -> int { if n == 0 { 0 } else { even(n - 1) + 1 } }
let r = 0;
for i in 20 { r = (r + even(80)) mod 1000; }
let TEST_VALUE = r;
";
    let (program, sources) = parts(source);
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(NeverSink),
        tier::Config {
            threshold: u32::MAX,
            ..Default::default()
        },
    );
    vm.run().unwrap();
    let report = vm.tier_report().unwrap();

    let mut ranges: Vec<(usize, usize, usize)> = vm
        .trace_map()
        .into_iter()
        .map(|chunk| (chunk.offset as usize, usize::MAX, chunk.body))
        .collect();
    ranges.sort_unstable();
    for i in 0..ranges.len() {
        if let Some(&(next, _, _)) = ranges.get(i + 1) {
            ranges[i].1 = next;
        }
    }
    let mut independent = vec![0; report.counts.len()];
    let (flat, _) = vm.trace_take();
    for hit in flat.chunks_exact(2) {
        let ip = hit[0] as usize;
        let (_, _, body) = ranges
            .iter()
            .copied()
            .find(|(start, end, _)| ip >= *start && ip < *end)
            .expect("trace hit belongs to a chunk");
        independent[body] += hit[1] as u64;
    }
    assert_eq!(report.counts, independent);
    assert!(
        independent.iter().filter(|n| **n > 0).count() > 2,
        "the fixture did not spread ops across entry, outer and helper: {independent:?}"
    );
    assert!(
        independent.iter().any(|n| *n > 1024),
        "the fixture did not cross a FUEL batch: {independent:?}"
    );
}

/// Everything the interpreter does must still be exactly what it does —
/// the tiered lane and the never-tiered lane agree on `TEST_VALUE`, the
/// `keep` log and the error outcome, on a fixture that exercises more
/// than arithmetic: strings, formatting, lists, closures.
#[test]
fn tier_parity() {
    let source = "
fn fib(n: int) -> int {
    if n <= 1 { n } else { fib(n - 1) + fib(n - 2) }
}
fn churn(n: int) -> int {
    let s = 0;
    for i in n {
        let t = f\"{i}:{i mod 7}\";
        if t == \"1000:4\" { s += 1; }
        if t == f\"{i}:{i mod 7}\" { s += 2; }
    }
    s
}
keep(fib(15));
let TEST_VALUE = churn(3000) + fib(12);
";
    let (program, sources) = parts(source);
    let (want_value, want_kept) = run_plain(&program, &sources);

    let mut vm = tiered_vm(&program, &sources, 256);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want_value);
    assert_eq!(*vm.fixture::<natives::Kept>().0.borrow(), want_kept,);
    let report = vm.tier_report().unwrap();
    assert!(!report.compiled.is_empty(), "nothing tiered up");
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// Helper-dense torture before any ABI change: scalar state stays live across
/// calls, container helpers, string formatting and a direct call on every
/// iteration. The tiered run must be bit-exact against the interpreter — the
/// failure mode this shape catches is a live shadow or context value silently
/// clobbered across a helper boundary.
#[test]
fn tier_helper_dense_torture() {
    let source = "
fn leaf(x: int) -> int {
    x * 3 + 1
}
fn churn(n: int) -> int {
    let acc = 1;
    let f = 0.5;
    let arr = [0];
    let d = { a: 0 };
    for i in n {
        arr.push(acc + i);
        acc = (acc + leaf(i) + d[\"a\"]!) mod 1009;
        f = f * 1.01 + 0.125;
        if f > 1000.0 { f = f * 0.5; acc += 1; }
        let s = f\"{acc}:{i mod 7}:{arr[0]}\";
        if s == \"never\" { acc += 1; }
        if i mod 5 == 0 { arr[0] = acc mod 17; }
        d[\"a\"] = (d[\"a\"]! + arr[0] + acc) mod 89;
    }
    acc * 100000 + arr[0] * 1000 + d[\"a\"]! + arr[1] mod 97
}
let TEST_VALUE = churn(1800);
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = tiered_vm(&program, &sources, 128);
    assert!(vm.run().is_ok(), "tiered torture errored");
    assert_eq!(
        vm.resolve_name("TEST_VALUE"),
        want,
        "tiered torture diverged"
    );
    let report = vm.tier_report().unwrap();
    assert!(!report.compiled.is_empty(), "nothing tiered up");
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// Dirty-writeback control-flow torture: scalar registers are written on one
/// side of nested branches but not the other, across helper calls inside and
/// outside those branches. A merge may keep a register dirty even when one
/// predecessor synchronized it; a later boundary must still write exactly the
/// live image. The values are chosen so a stale shadow changes the result.
#[test]
fn tier_dirty_writeback_control_flow_torture() {
    let source = "
fn churn(n: int) -> int {
    let x = 7;
    let y = 11;
    let z = 3;
    let w = 5;
    let arr = [0];
    for i in n {
        arr.push(z);
        if i mod 2 == 0 {
            x = (x + i + 1) mod 101;
            arr.push(y);
            if i mod 4 == 0 {
                w = (w + x) mod 59;
                arr.push(w);
            } else {
                arr.push(z);
            }
        } else {
            y = (y + i + 2) mod 103;
            if i mod 3 == 0 {
                arr.push(y);
            }
        }
        if i mod 5 == 0 {
            z = (z + y) mod 97;
        }
        arr.push(x + y + z + w);
    }
    x * 1000000 + y * 10000 + z * 100 + w + arr[0]
}
let TEST_VALUE = churn(900);
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = tiered_vm(&program, &sources, 96);
    assert!(vm.run().is_ok(), "tiered dirty-control torture errored");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(!report.compiled.is_empty(), "nothing tiered up");
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// A pause is a host-visible memory boundary. A register dirtied immediately
/// before the native `pause()` call must be in the snapshot, while registers
/// left clean across helper calls must already have been exact in memory.
/// Restoring the tiered snapshot into the interpreter proves the snapshot saw
/// the same register image the unconditional writeback would have produced.
#[test]
fn tier_dirty_writeback_snapshot_boundary() {
    let source = "
fn churn(n: int) -> int {
    let clean_a = 17;
    let clean_b = 23;
    let x = 1;
    let arr = [0];
    for i in n {
        arr.push(clean_a);
        arr.push(clean_b);
        if i mod 2 == 0 {
            x = (x + i) mod 251;
        }
        if i == 420 {
            x = x + 19;
            pause();
        }
    }
    x * 1000 + clean_a + clean_b + arr[0]
}
let TEST_VALUE = churn(800);
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);

    let mut vm = tiered_vm(&program, &sources, 64);
    assert!(!vm.run_frame().unwrap(), "tiered run did not pause");
    let report = vm.tier_report().unwrap();
    assert!(
        !report.compiled.is_empty(),
        "the pause happened before the loop tiered"
    );
    let snap = vm.snapshot().expect("snapshot at pause boundary");
    assert!(vm.run_frame().unwrap(), "tiered run did not finish");
    let tiered_tail = vm.resolve_name("TEST_VALUE");
    assert_eq!(tiered_tail, want);

    let mut plain = Vm::new();
    plain.load_prebuilt(program.clone(), sources.clone(), natives::install);
    assert!(!plain.run_frame().unwrap(), "interpreter run did not pause");
    plain.restore(&snap).expect("restore tiered snapshot");
    assert!(plain.run_frame().unwrap(), "restored run did not finish");
    assert_eq!(plain.resolve_name("TEST_VALUE"), want);
}

/// Mutually recursive functions in different chunks: whichever compiles
/// first bakes a table in which the other is still null, so its calls
/// ride `Flow::Call` through the driver until the callee tiers too —
/// the null-entry fallback path. The result must be exact either way.
#[test]
fn tier_cross_chunk_calls() {
    let source = "
fn is_even(n: int) -> bool {
    if n == 0 { true } else { is_odd(n - 1) }
}
fn is_odd(n: int) -> bool {
    if n == 0 { false } else { is_even(n - 1) }
}
let s = 0;
for i in 4000 {
    if is_even(i) { s += 1; }
}
let TEST_VALUE = s;
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);

    let mut vm = tiered_vm(&program, &sources, 256);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    // both halves of the recursion run hot — both should compile
    assert!(
        report.compiled.len() >= 2,
        "expected both chunks of the mutual recursion to tier, got {:?}",
        report
            .compiled
            .iter()
            .map(|r| r.body.index())
            .collect::<Vec<_>>()
    );
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// Shallow mutual recursion stays below the native inline-depth cap, so once
/// both chunks have tiered their cross-calls must enter through the live
/// installed-body table rather than degrade to `Flow::Call`. The integer
/// returns also exercise the fast-result epilogue across the indirect
/// tier-crossing call. The flow probe is compile-time optional; without it
/// the snapshot is zero and the parity half of the test still runs.
#[test]
fn tier_cross_chunk_calls_use_live_body_table() {
    let source = "
fn down_even(n: int) -> int {
    if n == 0 { 0 } else { down_odd(n - 1) + 1 }
}
fn down_odd(n: int) -> int {
    if n == 0 { 0 } else { down_even(n - 1) + 1 }
}
let s = 0;
for i in 100 {
    if down_even(20) == 20 { s += 1; }
}
pause();
for i in 4000 {
    if down_even(20) == 20 { s += 1; }
}
let TEST_VALUE = s;
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = tiered_vm(&program, &sources, 256);
    assert!(!vm.run_frame().unwrap(), "warmup frame did not pause");
    vm::bc::jit::flow_probe_reset();
    assert!(vm.run_frame().unwrap(), "program did not finish");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let probe = vm::bc::jit::flow_probe_snapshot();
    assert_eq!(
        probe[vm::bc::jit::FLOW_PROBE_CALL],
        0,
        "shallow cross-chunk calls degraded to the driver after both sides tiered"
    );
}

/// Payload-free error propagation through mixed compiled and interpreted
/// frames: `hot_err` tiers up inside its loop and then faults with integer
/// division by zero, while `mid` and `outer` stay cold interpreter frames.
/// The error identity and location text must match the never-tiered lane.
#[test]
fn tier_error_propagates_through_mixed_frames() {
    let source = "
fn hot_err(z: int) -> int {
    let s = 0;
    for i in 4000 { s += (i mod 7) - z; }
    if z == 0 { 1 ~/ z } else { s }
}
fn mid() -> int { hot_err(0) + 1 }
fn outer() -> int { mid() + 1 }
let TEST_VALUE = outer();
";
    let (program, sources) = parts(source);
    let mut plain = Vm::new();
    plain.load_prebuilt(program.clone(), sources.clone(), natives::install);
    let want = plain.run().unwrap_err().to_string();

    let mut vm = tiered_vm(&program, &sources, 128);
    let got = vm.run().unwrap_err().to_string();
    assert_eq!(got, want);
    let report = vm.tier_report().unwrap();
    assert!(!report.compiled.is_empty(), "hot error body never tiered");
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// Admission is a static cost gate, never a correctness rule: an over-cap
/// body stays interpreted, the result is exact, and the report says why.
#[test]
fn tier_admission_refuses_large_body() {
    let (program, sources) = parts(HOT);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering(
        Box::new(jit::Compiler::new()),
        tier::Config {
            threshold: 64,
            admission: tier::Admission {
                max_chunk_ops: Some(1),
                max_registers: None,
            },
            ..Default::default()
        },
    );
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(report.compiled.is_empty(), "over-cap body compiled");
    assert!(
        report
            .failed
            .iter()
            .any(|(_, e)| e.contains("admission refused")),
        "missing admission refusal: {:?}",
        report.failed
    );
}

/// A shadow cap leaves most scalar registers canonical. Correctness is
/// unchanged, and the report shows the cap reached the emitter.
#[test]
fn tier_shadow_cap_limits_shadow_metadata() {
    let (program, sources) = parts(HOT);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering(
        Box::new(jit::Compiler::new()),
        tier::Config {
            threshold: 64,
            knobs: tier::Knobs {
                shadow_cap: Some(1),
                ..Default::default()
            },
            ..Default::default()
        },
    );
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(!report.compiled.is_empty(), "nothing tiered up");
    for body in &report.compiled {
        assert!(
            body.shadow_ints + body.shadow_floats <= 1,
            "body {} exceeded the shadow cap",
            body.body.index()
        );
    }
}

/// The knob-policy seam: the controller asks the policy per compile,
/// and what it answers lands in cranelift's settings *and* the report.
/// Proof the per-compile tuning vector is plumbed end to end — the
/// hook a per-CPU-model profile hangs off.
#[test]
fn tier_knob_plumbing() {
    let (program, sources) = parts(HOT);
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering(
        Box::new(jit::Compiler::new()),
        tier::Config {
            threshold: 256,
            // even-indexed chunks compile fast+loose, odd ones optimized —
            // arbitrary but distinguishable in the report
            policy: Some(Box::new(|q: &tier::Query<'_>| tier::Knobs {
                opt_level: if q.body.index() % 2 == 0 {
                    "none"
                } else {
                    "speed"
                }
                .into(),
                tier: 1,
                ..Default::default()
            })),
            ..Default::default()
        },
    );
    assert!(vm.run().is_ok());
    let report = vm.tier_report().unwrap();
    assert!(!report.compiled.is_empty(), "nothing tiered up");
    assert!(report.failed.is_empty(), "{:?}", report.failed);
    for record in &report.compiled {
        let want = if record.body.index() % 2 == 0 {
            "none"
        } else {
            "speed"
        };
        assert_eq!(
            record.knobs.opt_level,
            want,
            "body {} did not compile with the policy's knobs",
            record.body.index(),
        );
    }
}

/// Per-CPU specialization as it stands: the compiler detects the host's
/// features once and every module is built for exactly this machine
/// (cranelift-native). The profile is the key a per-model tuning table
/// would look up — the test proves the detection is plumbed and
/// non-empty on any host.
#[test]
fn cpu_profile_detected() {
    let compiler = jit::Compiler::new();
    let cpu = compiler.cpu();
    assert!(!cpu.desc.is_empty());
    assert!(cpu.desc.starts_with(std::env::consts::ARCH), "{}", cpu.desc);
    #[cfg(target_arch = "aarch64")]
    assert!(cpu.features.iter().any(|f| f == "neon"), "{cpu:?}");
}

/// Generators stay interpreted while non-generator chunks remain eligible
/// for selective tiering and `install_bc`: generator bodies are recorded in
/// `inert_bodies`, never compiled, and never reported as failures. Dynamic
/// calls bounce generator closures back to `run_dispatch`'s interpreted path,
/// so results remain bit-identical to the interpreter.
#[test]
fn tier_inert_with_generators() {
    let source = include_str!("../../fixtures/subscripts.lina");
    let (program, sources) = parts(source);
    let (want, want_kept) = run_plain(&program, &sources);

    let mut vm = tiered_vm(&program, &sources, 64);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    assert_eq!(*vm.fixture::<natives::Kept>().0.borrow(), want_kept);
    let report = vm.tier_report().unwrap();
    assert!(
        !report.inert,
        "non-generator chunks remain eligible for selective tiering"
    );
    assert!(
        !report.inert_bodies.is_empty(),
        "expected generator bodies in inert_bodies"
    );
    assert!(report.failed.is_empty(), "failures: {:?}", report.failed);
    for body in &report.inert_bodies {
        assert!(
            vm::is_generator_chunk(&program.chunks[*body]),
            "inert body {} is not a generator chunk",
            body.index()
        );
        assert!(
            report.compiled.iter().all(|r| r.body != *body),
            "generator body {} must never compile",
            body.index()
        );
    }
    assert!(
        report.compiled.iter().all(|r| !report.inert_bodies.contains(&r.body)),
        "compiled body overlaps inert_bodies"
    );
}

#[test]
fn tier_selective_with_generator_hot_caller() {
    let source = "
subscript upto(n: int) -> int {
    let c = 0;
    while c < n {
        yield c;
        c += 1;
    }
}
fn burn(n: int) -> int {
    let total = 0;
    for i in 0..n { total += i; }
    total
}
fn interleave(n: int) -> int {
    let a = upto(n);
    let b = upto(n);
    let s = 0;
    let i = 0;
    while i < n {
        let x = a();
        let y = b();
        if x != null { s += x!; }
        if y != null { s += y! * 2; }
        i += 1;
    }
    s
}
let TEST_VALUE = burn(50000) + interleave(30);
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);

    let mut vm = tiered_vm(&program, &sources, 64);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(!report.inert);
    assert!(!report.inert_bodies.is_empty());
    assert!(report.failed.is_empty(), "{:?}", report.failed);
    assert!(
        report.native_ops > 10_000,
        "expected hot non-generator work to execute natively, got {}",
        report.native_ops
    );
    for r in &report.compiled {
        assert!(!report.inert_bodies.contains(&r.body));
    }
}

#[test]
fn tier_generator_indirect_call_and_wrong_arity() {
    let source = "
subscript pair() -> int {
    yield 10;
    yield 20;
}
fn call_dyn(f: () -> int?) -> int? {
    f()
}
fn drive(n: int) -> int {
    let s = 0;
    for i in 0..n {
        let g = pair();
        let a = call_dyn(g);
        if a != null { s += a!; }
        let b = call_dyn(g);
        if b != null { s += b!; }
        let c = call_dyn(g);
        if c != null { s += c!; }
    }
    s
}
let TEST_VALUE = drive(2000);
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = tiered_vm(&program, &sources, 64);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(!report.inert_bodies.is_empty());
    assert!(report.failed.is_empty(), "{:?}", report.failed);
    assert!(report.native_ops > 1000, "native_ops={}", report.native_ops);

    let reenter = "
struct Hold { f: (() -> int?)? }
let h = Hold { f = null };
subscript reenter() -> int {
    let g = h.f!;
    let x = g();
    yield x ?? 1;
}
fn run_hot(n: int) -> int {
    let s = 0;
    for i in 0..n { s += i; }
    s
}
let warm = run_hot(2000);
let g = reenter();
h.f = g;
let TEST_VALUE = g();
";
    let (bad_prog, bad_src) = parts(reenter);
    let mut plain = Vm::new();
    plain.load_prebuilt(bad_prog.clone(), bad_src.clone(), natives::install);
    let want_err = plain.run().unwrap_err().to_string();
    assert!(want_err.contains("resume itself"), "{want_err}");
    let mut tiered = tiered_vm(&bad_prog, &bad_src, 64);
    let got_err = tiered.run().unwrap_err().to_string();
    assert_eq!(got_err, want_err);
    assert!(tiered.tier_report().unwrap().native_ops > 0);
}

#[test]
fn tier_generator_entry_globals_and_pause() {
    let source = "
let global_acc = 0;
subscript step_gen(n: int) -> int {
    let i = 0;
    while i < n {
        global_acc += i;
        if i == 5 { pause(); }
        yield global_acc;
        i += 1;
    }
}
fn run_all(n: int) -> int {
    let s = 0;
    for v in step_gen(n) {
        s += v;
    }
    s
}
let warm = 0;
for i in 0..5000 { warm += i; }
let TEST_VALUE = warm + run_all(12) + global_acc;
";
    let (program, sources) = parts(source);
    let mut plain = Vm::new();
    plain.load_prebuilt(program.clone(), sources.clone(), natives::install);
    while !plain.run_frame().unwrap() {}
    let want = plain.resolve_name("TEST_VALUE");

    let mut vm = tiered_vm(&program, &sources, 64);
    let mut pauses = 0;
    while !vm.run_frame().unwrap() {
        pauses += 1;
        assert!(pauses < 100, "too many pauses");
    }
    assert!(pauses >= 1, "expected pause inside generator");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(!report.inert_bodies.is_empty());
    assert!(report.failed.is_empty(), "{:?}", report.failed);
    assert!(report.native_ops > 1000, "native_ops={}", report.native_ops);
}

#[test]
fn tier_generator_fuel_and_trap_parity() {
    let trap_src = "
subscript boom(limit: int) -> int {
    let i = 0;
    while i < limit {
        yield i;
        i += 1;
    }
    let z = 0;
    yield 1 ~/ z;
}
fn drive(n: int) -> int {
    let s = 0;
    for x in boom(n) { s += x; }
    s
}
let TEST_VALUE = drive(500);
";
    let (prog, src) = parts(trap_src);
    let mut plain = Vm::new();
    plain.load_prebuilt(prog.clone(), src.clone(), natives::install);
    let want_err = plain.run().unwrap_err().to_string();
    let mut tiered = tiered_vm(&prog, &src, 64);
    let got_err = tiered.run().unwrap_err().to_string();
    assert_eq!(got_err, want_err);
    assert!(tiered.tier_report().unwrap().native_ops > 0);

    let fuel_src = "
subscript spin() -> int {
    let i = 0;
    while true {
        yield i;
        i += 1;
    }
}
fn drive() -> int {
    let s = 0;
    for x in spin() { s += x; }
    s
}
let TEST_VALUE = drive();
";
    let (fprog, fsrc) = parts(fuel_src);
    let mut plain = Vm::new();
    plain.load_prebuilt(fprog.clone(), fsrc.clone(), natives::install);
    plain.set_op_budget(20_000);
    let want_fuel_err = plain.run().unwrap_err().to_string();
    let mut tiered = tiered_vm(&fprog, &fsrc, 64);
    tiered.set_op_budget(20_000);
    let got_fuel_err = tiered.run().unwrap_err().to_string();
    assert_eq!(got_fuel_err, want_fuel_err);
    assert!(got_fuel_err.contains("budget") || got_fuel_err.contains("fuel") || got_fuel_err.contains("limit"), "{got_fuel_err}");
}

#[test]
fn tier_generator_host_callback_and_masking() {
    #[derive(Default)]
    struct StashedVals(std::cell::RefCell<Vec<vm::Stashed>>);
    fn stash<'gc>(ctx: vm::Ctx<'gc>, v: vm::Val<'gc>) {
        let s = ctx.stash(v);
        ctx.fixture::<StashedVals>().0.borrow_mut().push(s);
    }
    fn install_with_stash<'gc>(api: &mut vm::api::Api<'_, 'gc>) {
        natives::install(api);
        api.add_named("stash", stash);
    }

    let source = "
subscript gen() -> int { yield 7; }
fn normal(x: int) -> int { x + 1 }
let g = gen();
let f = normal;
stash(g);
stash(f);
let TEST_VALUE = normal(10);
";
    let (program, sources) =
        Vm::compile_parts(&[("main", source)], install_with_stash).expect("fixture compiles");

    // Whole-program jit::compile must leave generator slots None.
    let jitted = jit::compile(&program).expect("jit compile with generator");
    let gen_ids: Vec<vm::BodyId> = program
        .chunks
        .iter()
        .filter(|(_, c)| vm::is_generator_chunk(c))
        .map(|(id, _)| id)
        .collect();
    assert!(!gen_ids.is_empty());
    for gid in &gen_ids {
        assert!(
            jitted.bodies()[gid.index()].is_none(),
            "jit::compile must skip generator body {}",
            gid.index()
        );
    }

    // Direct batch compile must refuse a generator chunk.
    let mut compiler = jit::Compiler::new();
    let err = tier::Compiler::compile_chunk(
        &mut compiler,
        &program.chunks,
        &program.bytes,
        gen_ids[0],
        &[],
        &tier::Knobs::default(),
    )
    .err()
    .expect("compiler must refuse generator chunk");
    assert!(err.contains("generator"), "{err}");

    // install_bc masks generator slots even if a caller supplies a non-None fn.
    let non_gen_id = program
        .chunks
        .iter()
        .find(|(_, c)| !vm::is_generator_chunk(c))
        .map(|(id, _)| id)
        .expect("non-generator chunk");
    let mut masked_table = jitted.bodies();
    let dummy = masked_table[non_gen_id.index()].expect("non-generator body compiled");
    masked_table[gen_ids[0].index()] = Some(dummy);
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), install_with_stash);
    vm.install_bc(masked_table);
    assert!(vm.run().is_ok());

    // Host callback must reject a generator closure directly while allowing a normal fn.
    let stashed = std::mem::take(&mut *vm.fixture::<StashedVals>().0.borrow_mut());
    assert_eq!(stashed.len(), 2);
    let g_handle = &stashed[0];
    let f_handle = &stashed[1];
    let err = vm
        .call_value::<i64>(g_handle, ())
        .err()
        .expect("host call into generator closure must fail");
    assert!(err.to_string().contains("generator"), "{err}");
    assert_eq!(vm.call_value::<i64>(f_handle, (41i64,)).unwrap(), 42);
}

/// Without `enable_tiering` nothing counts and nothing compiles — the
/// VM's default shape is bit-identical to before the lane existed.
#[test]
fn untiered_vm_is_untouched() {
    let (program, sources) = parts(HOT);
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install);
    assert!(vm.run().is_ok());
    assert!(vm.tier_report().is_none());
}

/// Loading a second program into a tiered Vm resets the controller:
/// chunks of the old program mean nothing in the new one, so counters
/// restart and the old compiled modules are dropped — a stale `BodyFn`
/// must never survive into the new program's table.
#[test]
fn tier_resets_on_load() {
    let (program, sources) = parts(HOT);
    let mut vm = tiered_vm(&program, &sources, 256);
    assert!(vm.run().is_ok());
    assert!(!vm.tier_report().unwrap().compiled.is_empty());

    let cold = "let TEST_VALUE = 7;";
    let (program2, sources2) = parts(cold);
    vm.load_prebuilt(program2, sources2, natives::install);
    assert!(vm.run().is_ok());
    let report = vm.tier_report().unwrap();
    assert!(
        report.compiled.is_empty(),
        "stale compiles survived a program load"
    );
    assert_eq!(vm.resolve_name("TEST_VALUE"), Some(Captured::Int(7)));
}

fn async_tiered_vm(program: &compile::Program, sources: &vm::Sources, threshold: u32) -> Vm {
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(jit::CompileThread::new()),
        tier::Config {
            threshold,
            ..Default::default()
        },
    );
    vm
}

/// Timing independence is the correctness bar: tiny thresholds make compile
/// work genuinely overlap execution, and repeated runs must produce exactly
/// the interpreter's value no matter where the worker happens to finish.
#[test]
fn tier_async_thread_results_are_timing_independent() {
    let (program, sources) = parts(HOT);
    let (want, _) = run_plain(&program, &sources);
    for _ in 0..12 {
        let mut vm = async_tiered_vm(&program, &sources, 1);
        assert!(vm.run().is_ok(), "async tiered run errored");
        assert_eq!(vm.resolve_name("TEST_VALUE"), want);
        let report = vm.tier_report().unwrap();
        assert!(report.failed.is_empty(), "{:?}", report.failed);
        assert!(report.requests > 0, "tiny threshold made no request");
    }
}

/// A short run can finish before the compiler thread gets scheduled. Hold
/// requests until a known pause, then deliver real worker results before
/// resuming so installation and native execution are exercised every time.
#[test]
fn tier_async_thread_installs_after_pause() {
    use tier::CompileSink;

    let source = "
fn hot(n: int) -> int {
    let s = 0;
    for i in n {
        if i == 700 { pause(); }
        s += i * 2;
    }
    s
}
let TEST_VALUE = hot(100000);
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);
    let sink = ManualSink::default();
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, natives::install);
    vm.enable_tiering_sink(
        Box::new(sink.clone()),
        tier::Config {
            threshold: 1,
            ..Default::default()
        },
    );
    assert!(!vm.run_frame().unwrap(), "expected a pause in hot");
    let requests = std::mem::take(&mut sink.state.lock().unwrap().0);
    let count = requests.len();
    assert!(count > 0, "no work queued before pause");
    let mut worker = jit::CompileThread::new();
    for request in requests {
        worker.submit(request);
    }
    let start = std::time::Instant::now();
    let mut done = Vec::new();
    while done.len() < count {
        done.extend(worker.drain());
        if done.len() < count {
            assert!(start.elapsed().as_secs() < 30, "compile thread stalled");
            std::thread::yield_now();
        }
    }
    sink.state.lock().unwrap().1.extend(done);
    assert!(vm.run_frame().unwrap(), "expected completion after pause");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(report.failed.is_empty(), "{:?}", report.failed);
    assert!(!report.compiled.is_empty(), "worker results never installed");
    assert!(report.native_ops > 0, "installed code never ran");
}

/// A [`jit::CompileThread`] the VM owns as its sink while the test keeps a
/// handle, so the test can wait for the worker between run frames.
#[derive(Clone)]
struct SharedThread(std::sync::Arc<std::sync::Mutex<jit::CompileThread>>);

impl SharedThread {
    fn new(thread: jit::CompileThread) -> Self {
        SharedThread(std::sync::Arc::new(std::sync::Mutex::new(thread)))
    }

    /// Waits for every request now in flight to come back.
    fn wait_all(&self) -> usize {
        let mut thread = self.0.lock().unwrap();
        let mut n = 0;
        while thread.wait_completion() {
            n += 1;
        }
        n
    }
}

impl tier::CompileSink for SharedThread {
    fn submit(&mut self, request: tier::CompileRequest) {
        tier::CompileSink::submit(&mut *self.0.lock().unwrap(), request);
    }

    fn drain(&mut self) -> Vec<tier::CompileCompletion> {
        tier::CompileSink::drain(&mut *self.0.lock().unwrap())
    }
}

/// HOT with a pause early in its loop: the first frame ends there with the
/// hot body already requested, and the rest of the loop runs after it.
const HOT_PAUSE: &str = "
fn hot(n: int) -> int {
    let s = 0;
    for i in n {
        s += i * 2;
        if i == 2000 { pause(); }
    }
    s
}
let TEST_VALUE = hot(100000);
";

fn thread_vm(program: &compile::Program, sources: &vm::Sources, sink: SharedThread) -> Vm {
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(sink),
        tier::Config {
            threshold: 1,
            ..Default::default()
        },
    );
    vm
}

/// The production compile thread, with completion made explicit: the run
/// stops at a pause with the hot body's request held at the gate, so
/// nothing can have installed yet. The test then lets the worker compile,
/// waits until every compile came back, and the resumed frame must install
/// and run them natively. What installs no longer hangs on machine load.
#[test]
fn tier_async_thread_installs_a_compile_that_finished_at_a_pause() {
    let (program, sources) = parts(HOT_PAUSE);
    let (want, _) = run_plain(&program, &sources);
    let (thread, gate) = jit::CompileThread::gated();
    let thread = SharedThread::new(thread);
    let mut vm = thread_vm(&program, &sources, thread.clone());
    assert!(!vm.run_frame().unwrap(), "fixture did not pause");
    gate.wait_parked();
    let before = vm.tier_report().unwrap();
    assert!(before.requests > 0, "threshold 1 made no request");
    assert!(before.compiled.is_empty(), "installed before the test let it");
    gate.open(u64::MAX / 2);
    assert!(thread.wait_all() > 0, "no compile came back");
    assert!(vm.run_frame().unwrap(), "resumed run did not finish");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(report.failed.is_empty(), "{:?}", report.failed);
    assert!(!report.compiled.is_empty(), "a finished compile did not install");
    assert!(report.native_ops > 0, "the installed body never ran natively");
}

/// The adverse order, forced: at the pause the gated worker holds the hot
/// body's request and may not start it until the run has ended. The run
/// stays exact on the interpreter, the late completion comes back after
/// the end, and the next program drops it as stale instead of installing
/// it.
#[test]
fn tier_async_thread_completion_after_the_run_ends_never_installs() {
    let (program, sources) = parts(HOT_PAUSE);
    let (want, _) = run_plain(&program, &sources);
    let (thread, gate) = jit::CompileThread::gated();
    let thread = SharedThread::new(thread);
    let mut vm = thread_vm(&program, &sources, thread.clone());
    assert!(!vm.run_frame().unwrap(), "fixture did not pause");
    gate.wait_parked();
    assert!(vm.run_frame().unwrap(), "resumed run did not finish");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(report.requests > 0, "threshold 1 made no request");
    assert!(report.compiled.is_empty(), "a held compile installed");
    assert!(report.inflight_bodies > 0, "nothing was left in flight");
    assert_eq!(report.native_ops, 0);

    gate.open(u64::MAX / 2);
    assert!(thread.wait_all() > 0, "the late compile never came back");
    let (program2, sources2) = parts(
        "
fn spin(n: int) -> int {
    let s = 0;
    for i in n { s += i mod 17; }
    s
}
let TEST_VALUE = spin(3000);
",
    );
    let (want2, _) = run_plain(&program2, &sources2);
    vm.load_prebuilt(program2, sources2, natives::install);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want2);
    let report = vm.tier_report().unwrap();
    assert!(report.dropped_completions > 0, "the late completion was not dropped: {report:?}");
}

/// The failure path: a worker that is gone answers every request with a
/// compile failure. Nothing installs, nothing waits forever, and the value
/// is the interpreter's.
#[test]
fn tier_async_stopped_thread_keeps_the_interpreter_floor() {
    let (program, sources) = parts(HOT_PAUSE);
    let (want, _) = run_plain(&program, &sources);
    let thread = SharedThread::new(jit::CompileThread::stopped());
    let mut vm = thread_vm(&program, &sources, thread.clone());
    assert!(!vm.run_frame().unwrap(), "fixture did not pause");
    assert_eq!(thread.wait_all(), 0, "a stopped worker has nothing in flight");
    assert!(vm.run_frame().unwrap(), "resumed run did not finish");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(report.requests > 0, "threshold 1 made no request");
    assert!(report.compiled.is_empty(), "a stopped worker installed code");
    assert!(
        !report.failed.is_empty() && report.failed.iter().all(|(_, e)| e.contains("compile thread stopped")),
        "{:?}",
        report.failed
    );
    assert_eq!(report.inflight_bodies, 0, "a failed request stayed in flight");
}

/// The never-completing sink is the non-pessimality proof. Compilation may
/// be in flight forever; the result and the worst-case execution lane are
/// still just the interpreter.
#[test]
fn tier_async_never_completing_sink_keeps_interpreter_floor() {
    let (program, sources) = parts(HOT);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(NeverSink),
        tier::Config {
            threshold: 32,
            ..Default::default()
        },
    );
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(report.requests > 0, "nothing was requested");
    assert!(
        report.inflight_bodies > 0,
        "the never sink completed somehow"
    );
    assert!(report.compiled.is_empty());
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// The opposite timing extreme: an inline sink has a completion ready at the
/// same safepoint. The second drain in `tier_boundary` installs it there, so
/// instant compilation is correct rather than a request-lifetime special case.
#[test]
fn tier_async_instant_sink_installs_at_same_safepoint() {
    let (program, sources) = parts(HOT);
    let (want, _) = run_plain(&program, &sources);
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(tier::InlineCompileSink::new(Box::new(jit::Compiler::new()))),
        tier::Config {
            threshold: 32,
            ..Default::default()
        },
    );
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(
        !report.compiled.is_empty(),
        "instant compile did not install"
    );
    assert_eq!(report.inflight_bodies, 0);
    assert!(report.native_ops > 0, "installed body never ran natively");
}

/// Snapshot/restore is epoch-preserving: a compile in flight when the
/// snapshot is taken may install after the restore, because it is a pure
/// artifact of the same program bytes. The restored run remains exact.
#[test]
fn tier_async_snapshot_restore_completion_is_harmless() {
    let source = "
fn churn(n: int) -> int {
    let x = 0;
    for i in n {
        x = (x + i * 3) mod 10007;
        if i == 700 { pause(); }
    }
    x
}
let TEST_VALUE = churn(1600);
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);
    let sink = ManualSink::default();
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(sink.clone()),
        tier::Config {
            threshold: 16,
            ..Default::default()
        },
    );
    assert!(!vm.run_frame().unwrap(), "fixture did not pause");
    assert!(vm.tier_report().unwrap().requests > 0, "nothing in flight");
    let snap = vm.snapshot().expect("snapshot at pause");
    assert!(sink.complete_one(), "no queued request to complete");
    vm.restore(&snap).expect("restore with compile in flight");
    assert!(vm.run_frame().unwrap(), "restored run did not finish");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    let report = vm.tier_report().unwrap();
    assert!(
        !report.compiled.is_empty(),
        "same-program completion did not install after restore"
    );
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// Program replacement is the epoch boundary. A completion compiled from the
/// old program is drained and dropped after the load, never installed into
/// the new body table.
#[test]
fn tier_async_drops_completion_from_old_program_epoch() {
    let (program, sources) = parts(HOT);
    let sink = ManualSink::default();
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(sink.clone()),
        tier::Config {
            threshold: 32,
            ..Default::default()
        },
    );
    assert!(vm.run().is_ok());
    assert!(vm.tier_report().unwrap().requests > 0, "nothing in flight");
    assert!(sink.complete_one(), "no old-program request to complete");

    let (program2, sources2) = parts(
        "
fn spin(n: int) -> int {
    let s = 0;
    for i in n { s += i mod 17; }
    s
}
let TEST_VALUE = spin(3000);
",
    );
    vm.load_prebuilt(program2, sources2, natives::install);
    assert!(vm.run().is_ok());
    let report = vm.tier_report().unwrap();
    assert!(
        report.dropped_completions > 0,
        "old-epoch completion was not dropped: {:?}",
        report
    );
    assert!(
        report.compiled.is_empty(),
        "stale artifact installed into the new program"
    );
}

/// Backpressure is bounded and non-duplicating. With capacity for one body,
/// repeated scans keep the other hot bodies interpreted but do not queue them
/// behind the sink or request the in-flight body again.
#[test]
fn tier_async_backpressure_never_requests_twice() {
    let source = "
fn spin_a(n: int) -> int {
    let s = 0;
    for i in n { s += (i * 3) mod 101; }
    s
}
fn spin_b(n: int) -> int {
    let s = 0;
    for i in n { s += (i * 5) mod 103; }
    s
}
fn spin_c(n: int) -> int {
    let s = 0;
    for i in n { s += (i * 7) mod 107; }
    s
}
let x = 0;
for r in 4 {
    x += spin_a(120);
    x += spin_b(120);
    x += spin_c(120);
    if r == 0 { pause(); }
}
let TEST_VALUE = x;
";
    let (program, sources) = parts(source);
    let (want, _) = run_plain(&program, &sources);
    let sink = ManualSink::default();
    let mut vm = Vm::new();
    vm.load_prebuilt(program.clone(), sources.clone(), natives::install);
    vm.enable_tiering_sink(
        Box::new(sink.clone()),
        tier::Config {
            threshold: 4,
            max_compiles_per_boundary: 8,
            max_inflight_bodies: 1,
            ..Default::default()
        },
    );
    assert!(!vm.run_frame().unwrap(), "fixture did not pause");
    let report = vm.tier_report().unwrap();
    assert_eq!(
        report.requests, 1,
        "backpressure queued extra bodies or duplicated one: {:?}",
        report
    );
    assert_eq!(report.inflight_bodies, 1);
    assert_eq!(sink.queued(), 1);
    assert!(sink.complete_one());
    assert!(vm.run_frame().unwrap(), "resumed run did not finish");
    assert_eq!(vm.resolve_name("TEST_VALUE"), want);
}

// ---- timing probe (not a gate) ----
//
//     cargo test -p mimas-jit-test --test it -- tier::speed --ignored --nocapture
//
// The tiering payoff shape: the interpreted baseline against the same
// program tiered (compile cost included — it happens inside the run),
// and against upfront whole-program JIT for reference. Asserts nothing
// about ratios — the machine decides — but prints them.

#[cfg(test)]
mod speed {
    use super::*;
    use std::time::Instant;

    fn time_it(
        program: &compile::Program,
        sources: &vm::Sources,
        f: impl Fn(&mut Vm),
    ) -> std::time::Duration {
        let mut vm = Vm::new();
        vm.load_prebuilt(program.clone(), sources.clone(), super::natives::install);
        f(&mut vm);
        let t = Instant::now();
        vm.run().unwrap();
        t.elapsed()
    }

    fn probe_line(p: [u64; vm::bc::jit::FLOW_PROBE_LEN]) -> String {
        format!(
            "next={} err={} call={} mem={} memnext={} ret[null={} bool={} int={} float={} fn={} str={} container={} closure={} other={}]",
            p[vm::bc::jit::FLOW_PROBE_NEXT],
            p[vm::bc::jit::FLOW_PROBE_ERR],
            p[vm::bc::jit::FLOW_PROBE_CALL],
            p[vm::bc::jit::FLOW_PROBE_MEMORY],
            p[vm::bc::jit::FLOW_PROBE_MEMORY_NEXT],
            p[vm::bc::jit::FLOW_PROBE_RET_NULL],
            p[vm::bc::jit::FLOW_PROBE_RET_BOOL],
            p[vm::bc::jit::FLOW_PROBE_RET_INT],
            p[vm::bc::jit::FLOW_PROBE_RET_FLOAT],
            p[vm::bc::jit::FLOW_PROBE_RET_FN],
            p[vm::bc::jit::FLOW_PROBE_RET_STR],
            p[vm::bc::jit::FLOW_PROBE_RET_CONTAINER],
            p[vm::bc::jit::FLOW_PROBE_RET_CLOSURE],
            p[vm::bc::jit::FLOW_PROBE_RET_OTHER],
        )
    }

    fn compare(name: &str, source: &str, threshold: u32) {
        let (program, sources) = parts(source);
        let j = jit::compile(&program).expect("jit compile");
        let interp = time_it(&program, &sources, |_| {});
        let mut tvm = Vm::new();
        tvm.load_prebuilt(program.clone(), sources.clone(), super::natives::install);
        tvm.enable_tiering_sink(
            Box::new(jit::CompileThread::new()),
            tier::Config {
                threshold,
                ..Default::default()
            },
        );
        vm::bc::jit::flow_probe_reset();
        let t = Instant::now();
        tvm.run().unwrap();
        let tiered = t.elapsed();
        let tier_probe = vm::bc::jit::flow_probe_snapshot();
        let report = tvm.tier_report().unwrap();
        let mut nvm = Vm::new();
        nvm.load_prebuilt(program.clone(), sources.clone(), super::natives::install);
        nvm.enable_tiering_sink(
            Box::new(super::NeverSink),
            tier::Config {
                threshold,
                ..Default::default()
            },
        );
        let t = Instant::now();
        nvm.run().unwrap();
        let never = t.elapsed();
        let never_report = nvm.tier_report().unwrap();
        // Threshold zero disables the hotness accounting lane in this VM while
        // leaving the controller and completion safepoint installed. That
        // separates counter settlement from boundary polling without changing
        // the implementation under test.
        let mut cvm = Vm::new();
        cvm.load_prebuilt(program.clone(), sources.clone(), super::natives::install);
        cvm.enable_tiering_sink(
            Box::new(super::NeverSink),
            tier::Config {
                threshold: 0,
                ..Default::default()
            },
        );
        let t = Instant::now();
        cvm.run().unwrap();
        let cold = t.elapsed();
        vm::bc::jit::flow_probe_reset();
        let upfront = time_it(&program, &sources, |vm| vm.install_bc(j.bodies()));
        let upfront_probe = vm::bc::jit::flow_probe_snapshot();
        let bodies = report
            .compiled
            .iter()
            .map(|r| {
                format!(
                    "b{} {:?}/{}B ops={} regs={} shadow={}/{} flush={}/{} frozen={} native={}",
                    r.body.index(),
                    r.compile_time,
                    r.code_size,
                    r.chunk_ops,
                    r.registers,
                    r.shadow_ints,
                    r.shadow_floats,
                    r.flush_sites,
                    r.flush_entries,
                    report.counts.get(r.body.index()).copied().unwrap_or(0),
                    report
                        .native_counts
                        .get(r.body.index())
                        .copied()
                        .unwrap_or(0),
                )
            })
            .collect::<Vec<_>>()
            .join(" ");
        eprintln!(
            "{name}: interp {interp:?}  tiered {tiered:?} ({:.2}x)  never-compile {never:?} ({:.2}x interp-floor)  poll-only {cold:?} ({:.2}x untiered)  upfront-jit {upfront:?} ({:.2}x)  [compile total {:?}, {} chunks: {} requests={} inflight={} never-requests={}] flow[tier {} upfront {}]",
            interp.as_secs_f64() / tiered.as_secs_f64(),
            interp.as_secs_f64() / never.as_secs_f64(),
            interp.as_secs_f64() / cold.as_secs_f64(),
            interp.as_secs_f64() / upfront.as_secs_f64(),
            report.compile_time_total,
            report.compiled.len(),
            bodies,
            report.requests,
            report.inflight_bodies,
            never_report.requests,
            probe_line(tier_probe),
            probe_line(upfront_probe),
        );
    }

    fn lever_once(
        program: &compile::Program,
        sources: &vm::Sources,
        bodies: &[vm::bc::BodyId],
        opt: &str,
    ) -> (std::time::Duration, std::time::Duration, usize) {
        let mut compiler = jit::Compiler::new();
        let shadow_cap = match std::env::var("LINA_TEST_SHADOW_CAP").or_else(|_| std::env::var("MIMAS_TEST_SHADOW_CAP")) {
            Ok(v) if v == "off" => None,
            Ok(v) => Some(v.parse::<usize>().expect("shadow cap")),
            Err(_) => Some(32),
        };
        let knobs = tier::Knobs {
            opt_level: opt.into(),
            shadow_cap,
            ..Default::default()
        };
        let t0 = Instant::now();
        let results = vm::tier::Compiler::compile_chunks(
            &mut compiler,
            &program.chunks,
            &program.bytes,
            bodies,
            &[],
            &knobs,
        );
        let compile_time = t0.elapsed();
        let mut table = vec![None; program.chunks.len()];
        let mut keepalives = Vec::new();
        let mut code_bytes = 0;
        for (body, result) in bodies.iter().zip(results) {
            let compiled = result.expect("lever compile");
            table[body.index()] = Some(compiled.body);
            code_bytes += compiled.code_size;
            keepalives.push(compiled.keepalive);
        }
        let mut vm = Vm::new();
        vm.load_prebuilt(program.clone(), sources.clone(), super::natives::install);
        vm.install_bc(table);
        let t0 = Instant::now();
        vm.run().unwrap();
        let native = t0.elapsed();
        drop(keepalives);
        (compile_time, native, code_bytes)
    }

    fn lever_shape(name: &str, source: &str, bodies: &[u32]) {
        let (program, sources) = parts(source);
        let interp = time_it(&program, &sources, |_| {});
        let bids = bodies
            .iter()
            .map(|n| vm::bc::BodyId::from(*n))
            .collect::<Vec<_>>();
        for round in 0..4 {
            let order: [&str; 2] = if round % 2 == 0 {
                ["none", "speed"]
            } else {
                ["speed", "none"]
            };
            for opt in order {
                let (compile, native, code_bytes) = lever_once(&program, &sources, &bids, opt);
                eprintln!(
                    "lever {name}: opt={opt} round={round} compile_ms={:.3} native_ms={:.3} native_speedup={:.2}x code_bytes={code_bytes}",
                    compile.as_secs_f64() * 1000.0,
                    native.as_secs_f64() * 1000.0,
                    interp.as_secs_f64() / native.as_secs_f64(),
                );
            }
        }
    }

    #[test]
    #[ignore = "compiler lever timing probe, not a gate"]
    fn tier_compile_levers() {
        lever_shape(
            "hot_loop",
            "fn hot(n: int) -> int {
                let s = 0;
                for i in n { s += i * 2 - (i mod 3); }
                s
            }
            let TEST_VALUE = hot(3000000);",
            &[1],
        );
        lever_shape(
            "fib_iter",
            "fn fib(n: int) -> int {
                let a = 0; let b = 1;
                for i in n { let t = (a + b) mod 1000003; a = b; b = t; }
                a
            }
            let r = 0;
            for i in 300 { r = fib(300000) mod 1000; }
            let TEST_VALUE = r;",
            &[1],
        );
        lever_shape(
            "fib_rec",
            "fn fib(n: int) -> int { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }
            let r = 0;
            for i in 8 { r = fib(24); }
            let TEST_VALUE = r;",
            &[1],
        );
        lever_shape(
            "mutual_rec",
            "fn even(n: int) -> int { if n == 0 { 0 } else { odd(n - 1) + 1 } }
            fn odd(n: int) -> int { if n == 0 { 0 } else { even(n - 1) + 1 } }
            let r = 0;
            for i in 200 { r = (r + even(300)) mod 1000; }
            let TEST_VALUE = r;",
            &[1, 2],
        );
        lever_shape(
            "floats",
            "let z = 0.0; let s = 0;
            for i in 600000 {
                z = z * 0.9999 + 0.25;
                if z * z > 3.0 { s += 1; z = z * 0.5; }
            }
            let TEST_VALUE = s;",
            &[0],
        );
    }

    #[test]
    #[ignore = "timing probe, not a gate"]
    fn tier_speed() {
        compare(
            "hot_loop",
            "fn hot(n: int) -> int {
                let s = 0;
                for i in n { s += i * 2 - (i mod 3); }
                s
            }
            let TEST_VALUE = hot(3000000);",
            4096,
        );
        compare(
            "fib_iter",
            "fn fib(n: int) -> int {
                let a = 0; let b = 1;
                for i in n { let t = (a + b) mod 1000003; a = b; b = t; }
                a
            }
            let r = 0;
            for i in 300 { r = fib(300000) mod 1000; }
            let TEST_VALUE = r;",
            4096,
        );
        compare(
            "fib_rec",
            "fn fib(n: int) -> int { if n < 2 { n } else { fib(n - 1) + fib(n - 2) } }
            let r = 0;
            for i in 8 { r = fib(24); }
            let TEST_VALUE = r;",
            4096,
        );
        compare(
            "mutual_rec",
            "fn even(n: int) -> int { if n == 0 { 0 } else { odd(n - 1) + 1 } }
            fn odd(n: int) -> int { if n == 0 { 0 } else { even(n - 1) + 1 } }
            let r = 0;
            for i in 200 { r = (r + even(300)) mod 1000; }
            let TEST_VALUE = r;",
            1024,
        );
        compare(
            "floats",
            "let z = 0.0; let s = 0;
            for i in 600000 {
                z = z * 0.9999 + 0.25;
                if z * z > 3.0 { s += 1; z = z * 0.5; }
            }
            let TEST_VALUE = s;",
            4096,
        );
        compare(
            "helper_dense",
            "fn dense(n: int) -> int {
                let c0 = 1; let c1 = 2; let c2 = 3; let c3 = 4;
                let c4 = 5; let c5 = 6; let c6 = 7; let c7 = 8;
                let z = 0.5;
                let acc = 0;
                let arr = [0];
                for i in n {
                    arr.push(c0);
                    arr.push(c1);
                    arr.push(c2);
                    arr.push(c3);
                    arr.push(c4);
                    arr.push(c5);
                    if i mod 64 == 0 { acc += 1; }
                }
                if z * 2.0 > 0.5 { acc += 1; }
                acc + c0 + c1 + c2 + c3 + c4 + c5 + c6 + c7 + arr[0]
            }
            let TEST_VALUE = dense(30000);",
            1024,
        );
    }
}

/// Typed lists (`[float]` and `[int]` held as raw `f64`/`i64` stores) read
/// and write inline in tiered code. The tiered run must match the
/// interpreter bit for bit, including the writes that demote a store
/// (an int into a float list, a string into an int list), which leave
/// the inline path for the helper.
#[test]
fn tier_typed_lists() {
    let source = "
fn grid(n: int) -> float {
    let w = [0.5];
    let k = [3];
    let i = 1;
    while i < n {
        w.push(i * 0.25);
        k.push(i * 7);
        i += 1;
    }
    let acc = 0.0;
    let r = 0;
    while r < 400 {
        let j = 0;
        while j < n {
            w[j] = w[j] * 0.5 + w[(j + 1) mod n] * 0.25 + 1.0;
            k[j] = (k[j] * 3 + j) mod 1009;
            acc += w[j] + k[j];
            j += 1;
        }
        r += 1;
    }
    acc
}
fn demote() -> int {
    let f = [1.5, 2.5, 3.5];
    let s = 0;
    let r = 0;
    while r < 300 {
        let t = f[r mod 3];
        if t > 2.0 { s += 1; }
        if r == 150 { f[1] = 7; }
        r += 1;
    }
    let q = [1, 2, 3];
    let z = 0;
    r = 0;
    while r < 300 {
        z += q[r mod 3];
        if r == 200 { q[0] = 11; }
        r += 1;
    }
    s * 1000 + z
}
keep(demote());
let TEST_VALUE = grid(64);
";
    let (program, sources) = parts(source);
    let (want_value, want_kept) = run_plain(&program, &sources);
    let mut vm = tiered_vm(&program, &sources, 256);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want_value);
    assert_eq!(*vm.fixture::<natives::Kept>().0.borrow(), want_kept);
    let report = vm.tier_report().unwrap();
    assert!(!report.compiled.is_empty(), "nothing tiered up");
    assert!(report.failed.is_empty(), "{:?}", report.failed);
}

/// An index past the end of a typed list raises the interpreter's error
/// in tiered code too: the inline read leaves for the helper.
#[test]
fn tier_typed_list_out_of_range() {
    let source = "
fn walk(n: int) -> float {
    let w = [0.5, 1.5];
    let i = 0;
    let acc = 0.0;
    while i < n {
        acc += w[i mod 2];
        i += 1;
    }
    acc + w[n]
}
let TEST_VALUE = walk(5000);
";
    let (program, sources) = parts(source);
    let mut plain = Vm::new();
    plain.load_prebuilt(program.clone(), sources.clone(), natives::install);
    let want = plain.run().err().map(|e| e.to_string());
    assert!(want.is_some(), "the fixture must fail");
    let mut vm = tiered_vm(&program, &sources, 256);
    let got = vm.run().err().map(|e| e.to_string());
    assert_eq!(got, want);
}

/// A float op on an int-written register (`acc += 0.5 + i` with an int
/// counter) runs on the interpreter through `estep`, which promotes the
/// int. Native code must then re-read its shadows from the registers:
/// before the fix it kept `acc`'s older shadow, so the sum froze at its
/// value when the loop tiered up (793,294 instead of 8,000,000).
#[test]
fn tier_mixed_int_float() {
    let source = "
fn g() -> float {
    let acc = 0.0;
    let r = 0;
    while r < 4000 {
        acc += 0.5 + r;
        r += 1;
    }
    acc
}
let TEST_VALUE = g();
";
    let (program, sources) = parts(source);
    let (want_value, _) = run_plain(&program, &sources);
    assert_eq!(want_value, Some(Captured::Float(8000000.0)));
    let mut vm = tiered_vm(&program, &sources, 256);
    assert!(vm.run().is_ok());
    assert_eq!(vm.resolve_name("TEST_VALUE"), want_value);
    assert!(!vm.tier_report().unwrap().compiled.is_empty(), "nothing tiered up");
}
