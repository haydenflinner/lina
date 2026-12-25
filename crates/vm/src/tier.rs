//! HotSpot-style adaptive tiering: the interpreter watches per-chunk op
//! counters, and a chunk whose count crosses a threshold is compiled to
//! native code and patched into the running program — the loop a JVM runs
//! with its C1/C2 compilers, reduced to its mechanics.
//!
//! # How the pieces fit
//!
//! - **Hotness detection** lives in the dispatch loop's interpreted lane: the dispatch batch's
//!   existing fuel countdown measures a contiguous interpreted segment in one body, and the
//!   segment settles into that body's saturating counter when the body changes or the dispatch
//!   exits. Counts remain exact interpreted-op counts, but tight loops pay no counter memory
//!   traffic per op. Compiled bodies never increment those hotness counters — they no longer
//!   dispatch per op, and they are already native. They do settle a separate post-tier-up op
//!   count for the economics report.
//! - **The trigger** is a batch boundary. `run`/`run_frame` dispatch in FUEL-sized batches; between
//!   batches the Vm scans the counters (only when the dirty flag says one crossed). It does not
//!   compile in the scan. It builds a [`CompileRequest`] — owned, immutable plain data — and
//!   submits it to the host's [`CompileSink`]. Interpretation resumes immediately.
//! - **The protocol is in the VM, the mechanism is in the host.** A sink may compile on a native
//!   worker thread, in a browser promise/worker shape, or inline for compatibility. The VM only
//!   submits requests and drains completion messages at safepoints. The compile side never
//!   touches VM state; the two message queues are the whole concurrent surface.
//! - **Installation is mid-body safe and VM-thread-only.** The VM drains completions at the same
//!   dispatch-batch safepoints that used to compile synchronously. A valid completion changes a
//!   body-table word from zero to a valid body pointer. The table is consulted per dispatch
//!   iteration, not at frame entry; a compiled body enters at whatever `code.ip` the frame is at
//!   (the ip2idx dispatcher — fuel batches already force mid-body re-entry); register state is
//!   canonical at every observable boundary because shadow writeback flushes there. So a frame
//!   that is *inside* a hot loop when its chunk tiers up goes native at the next batch — the
//!   limited form of on-stack-replacement this interpreter gets for free. What it does not do:
//!   mid-batch patching (a batch is at most FUEL ops) and frames entered with `usize::MAX` fuel
//!   (host-injected calls), which never batch-break.
//! - **Interpretation is the floor.** A body whose compile is queued, in flight, failed, or never
//!   completed keeps dispatching through `step_one`. Generated callers treat a zero live-table
//!   entry as the ordinary interpreter fallback. Correctness and the performance worst case
//!   therefore never depend on a compile finishing.
//! - **The compiler is a trait object** ([`Compiler`]) so a different backend — the pliron lane —
//!   can plug in without the VM changing. [`Knobs`] is the per-compile tuning vector a
//!   per-CPU-model or per-workload policy would compute; the default policy hands every chunk the
//!   same knobs. The sink carries compiler output back as owned artifacts; backend compilation
//!   itself remains outside the VM protocol.
//!
//! Tiering is opt-in ([`Vm::enable_tiering`](crate::Vm::enable_tiering) for an
//! inline compiler, [`Vm::enable_tiering_sink`](crate::Vm::enable_tiering_sink)
//! for a host compile mechanism). With no compiler installed the counter
//! pointer is null, so no interpreted op pays hotness work. Programs
//! containing generators remain selectively safe: generator body chunks are
//! marked inert and refused by `install_bc`, while non-generator chunks may
//! still compile and run natively. Dynamic calls bounce generator closures
//! back to `run_dispatch`'s interpreted generator resume path.
//!
//! # Epochs and staleness
//!
//! `program_epoch` increments every time the VM loads a program. Requests and
//! completions carry that epoch. A completion from any older epoch is dropped,
//! because its `BodyId`s and bytes belong to a dead program. A completion whose
//! request id is unknown, or whose body is no longer in the `Compiling` state,
//! is also dropped; that covers duplicate messages and already-installed slots.
//!
//! Snapshot/restore is deliberately epoch-preserving. Compilation inputs are
//! program bytes, chunk metadata and knobs — never register, frame or heap
//! state — so an artifact produced across a snapshot boundary describes the
//! same program and may complete harmlessly. This is the simple correct rule:
//! restore changes where execution resumes, not what the bytecode means.

use std::{
    cell::{Cell, RefCell},
    collections::{HashMap, VecDeque},
    sync::Arc,
    time::{Duration, Instant},
};

use compile::{BodyId, Chunk};
use shared::IdVec;

use crate::bc::BodyFn;

/// The dispatch-side counting state, on `State` so the loop can reach it
/// through `ctx`. All plain data — no `Gc` pointers.
#[derive(Clone, Default)]
pub struct Hot {
    /// Exact interpreted ops executed per chunk, indexed by `BodyId`. Empty
    /// when tiering is inert (no compiler, or no program loaded since
    /// enabling) — the dispatch loop then carries a null counter pointer and
    /// its segment settles are no-ops. Saturating: a chunk that never tiers
    /// cannot overflow. The `RefCell` borrow is held only long enough to
    /// capture the stable vector pointer at dispatch entry — the vector never
    /// resizes during one loaded program, and a nested dispatch (generators,
    /// cleanups) must never meet a live borrow.
    pub(crate) counts: RefCell<Vec<u64>>,
    /// Ops executed after tier-up per chunk. Compiled bodies write this
    /// through a raw pointer in `BodyEnv`; the vector length is fixed for
    /// the life of one loaded program, so the buffer address is stable.
    pub(crate) native_counts: RefCell<Vec<u64>>,
    /// Some counter reached the threshold since the last scan. Read by the
    /// batch loop; cleared by the controller's scan.
    pub(crate) dirty: Cell<bool>,
    /// The op count that queues a chunk for compilation, copied from the
    /// controller config so the hot loop doesn't chase the `Vm`.
    pub(crate) threshold: Cell<u64>,
}

/// The per-compile tuning vector — what a per-CPU-model or per-workload
/// policy computes. The cranelift backend reads `opt_level`; everything
/// else is carried for backends that can use it.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Knobs {
    /// Backend optimization level — cranelift's `opt_level` setting
    /// (`"none"`, `"size"`, `"speed"`).
    pub opt_level: String,
    /// Which tier this compile is for. Always 1 in the stub; a multi-tier
    /// future (C1 fast+instrumented, then C2 aggressive) would recompile a
    /// hotter chunk at tier 2 with a longer compile budget.
    pub tier: u32,
    /// Maximum combined int/float scalar shadows. `None` keeps the emitter's
    /// full static set; a cap correctness-neutrally leaves the rest in
    /// canonical register memory.
    pub shadow_cap: Option<usize>,
}

impl Default for Knobs {
    fn default() -> Self {
        Knobs {
            opt_level: "none".into(),
            tier: 1,
            shadow_cap: Some(32),
        }
    }
}

/// What the knob policy sees about one hot chunk.
pub struct Query<'a> {
    pub body: BodyId,
    /// The op count that tripped the threshold (saturating — a lower bound
    /// past it).
    pub ops: u64,
    /// Exact decoded bytecode-op count, also used by admission.
    pub chunk_ops: usize,
    pub chunk: &'a Chunk,
}

/// Static shape diagnostics for one compiled chunk — the emission-cost
/// inputs the economics policy reasons about.
#[derive(Clone, Copy, Debug, Default)]
pub struct Shape {
    /// Decoded bytecode operations in this chunk.
    pub chunk_ops: usize,
    /// Register-window slots in this chunk.
    pub registers: u16,
    /// Scalar shadow-set sizes the emitter chose.
    pub shadow_ints: usize,
    pub shadow_floats: usize,
    /// Observable boundaries where the emitter writes shadows back.
    pub flush_sites: usize,
    /// Scalar writeback entries emitted across those sites.
    pub flush_entries: usize,
}

/// Owned code memory or another backend object that must live as long as its
/// body pointer. Artifacts cross the compile boundary, so the owner must be
/// `Send`; the VM still installs and drops it only on the VM thread.
pub type Keepalive = Box<dyn std::any::Any + Send>;

/// One compiled chunk: the body fn to install, plus the owner of its code
/// memory. Dropping the keepalive invalidates `body` — the controller holds
/// them together for the life of the program.
pub struct Compiled {
    pub body: BodyFn,
    pub keepalive: Keepalive,
    /// Machine-code bytes emitted, for the report.
    pub code_size: usize,
    /// Emitter shape diagnostics: chunk size, register count, shadow-set
    /// sizes and observable writeback-site count.
    pub shape: Shape,
}

/// The immutable program input one compile needs. This is copied out of the
/// VM when a program is loaded and shared by reference count with compile
/// mechanisms. It contains no VM state, no pointers into the arena, and no
/// installed-body table: generated code reads the live table through
/// `BodyEnv`, so a compile never needs raw body pointers as input.
pub struct CompileInput {
    pub chunks: IdVec<BodyId, Chunk>,
    pub bytes: Vec<u8>,
}

/// One batch of compile work. Bodies in one request share the same knob
/// vector; backends may compile them into one module and resolve their
/// static calls directly. The epoch is the program identity rule documented
/// in the module docs.
#[derive(Clone)]
pub struct CompileRequest {
    pub epoch: u64,
    pub id: u64,
    pub bodies: Vec<BodyId>,
    pub input: Arc<CompileInput>,
    pub knobs: Knobs,
}

/// The completion message for one request. `results` are in the request's
/// body order. `compile_time` is backend work time, not queue wait: the
/// report keeps the cost of compilation visible even when that cost is off
/// the VM's critical path.
pub struct CompileCompletion {
    pub epoch: u64,
    pub id: u64,
    pub results: Vec<std::result::Result<Compiled, String>>,
    pub compile_time: Duration,
}

/// The host-provided compile mechanism. The VM calls both methods only on
/// the VM thread, at safepoints. `submit` must be nonblocking for a real
/// async host: it transfers ownership of `request` to the mechanism. `drain`
/// is nonblocking and returns every completion now available.
///
/// The request and completion types are owned data and `Send`, so a native
/// sink can move them across a channel. Neither type mentions GC state,
/// decoder state, raw installed-body tables, or references into the VM.
/// A promise-driven browser sink has the same shape: `submit` starts the
/// asynchronous work, and `drain` returns completions the event loop has
/// already delivered.
pub trait CompileSink {
    fn submit(&mut self, request: CompileRequest);
    fn drain(&mut self) -> Vec<CompileCompletion>;
}

/// Compatibility sink for the original synchronous compiler seam. It runs
/// the compile inside `submit`, so it is not a performance mechanism; it
/// exists so `Vm::enable_tiering` keeps its old meaning and so tests can
/// exercise the instant-completion timing extreme.
pub struct InlineCompileSink {
    compiler: Box<dyn Compiler>,
    done: VecDeque<CompileCompletion>,
}

impl InlineCompileSink {
    pub fn new(compiler: Box<dyn Compiler>) -> Self {
        InlineCompileSink {
            compiler,
            done: VecDeque::new(),
        }
    }
}

impl CompileSink for InlineCompileSink {
    fn submit(&mut self, request: CompileRequest) {
        let t0 = std::time::Instant::now();
        let results = self.compiler.compile_chunks(
            &request.input.chunks,
            &request.input.bytes,
            &request.bodies,
            &[],
            &request.knobs,
        );
        let compile_time = t0.elapsed();
        self.done.push_back(CompileCompletion {
            epoch: request.epoch,
            id: request.id,
            results,
            compile_time,
        });
    }

    fn drain(&mut self) -> Vec<CompileCompletion> {
        self.done.drain(..).collect()
    }
}

/// The tier-1 compiler seam. mimas-jit implements it over cranelift; a
/// pliron-backed compiler (deep optimization, per-CPU-model schedules)
/// implements the same trait — the VM neither knows nor cares. This trait is
/// backend mechanics used inside a sink; the VM controller talks to
/// [`CompileSink`], not directly to this trait.
///
/// `installed` is the controller's current body table, one entry per
/// `BodyId`, for backends that bake cross-call targets into compiled code.
/// Entries are raw pointers into memory the controller keeps alive. The
/// cranelift backend instead reads the live install table through `BodyEnv`,
/// so chunks compiled later become visible to modules that already tiered in.
/// Asynchronous compile requests deliberately do not carry this table: raw
/// body pointers are not thread-safe protocol data, and a zero entry is
/// always a correct fallback.
pub trait Compiler {
    fn compile_chunk(
        &mut self,
        chunks: &IdVec<BodyId, Chunk>,
        bytes: &[u8],
        body: BodyId,
        installed: &[Option<BodyFn>],
        knobs: &Knobs,
    ) -> std::result::Result<Compiled, String>;

    /// Compile one batch-boundary group with the same knobs. Backends may
    /// share module construction and make the group's static calls direct;
    /// the default keeps the original one-module-per-chunk behavior. The
    /// returned vector is one result per requested body, in request order.
    fn compile_chunks(
        &mut self,
        chunks: &IdVec<BodyId, Chunk>,
        bytes: &[u8],
        bodies: &[BodyId],
        installed: &[Option<BodyFn>],
        knobs: &Knobs,
    ) -> Vec<std::result::Result<Compiled, String>> {
        bodies
            .iter()
            .map(|body| self.compile_chunk(chunks, bytes, *body, installed, knobs))
            .collect()
    }
}

/// Static admission limits for a compile candidate. These are policy
/// guesses, not correctness rules: a refused body stays interpreted.
#[derive(Clone, Debug)]
pub struct Admission {
    /// Most decoded bytecode ops the tier compiler may accept. The cap keeps
    /// optimizer-produced mega-bodies out of a quadratic emission lane.
    pub max_chunk_ops: Option<usize>,
    /// Most register slots the tier compiler may accept.
    pub max_registers: Option<u16>,
}

impl Default for Admission {
    fn default() -> Self {
        Admission {
            max_chunk_ops: Some(2048),
            max_registers: None,
        }
    }
}

/// Host configuration for [`Vm::enable_tiering`](crate::Vm::enable_tiering)
/// and [`Vm::enable_tiering_sink`](crate::Vm::enable_tiering_sink).
pub struct Config {
    /// Ops in one chunk that queue it for compilation. The FUEL batch is
    /// 1024 ops, so the default lets a hot loop run interpreted for a
    /// handful of batches before paying a compile.
    pub threshold: u32,
    /// Knobs every chunk compiles with when no `policy` is set.
    pub knobs: Knobs,
    /// Per-compile knob picker — the seam a per-CPU-model profile plugs
    /// into. `None` compiles everything with `knobs`.
    pub policy: Option<Box<dyn FnMut(&Query<'_>) -> Knobs>>,
    /// Most chunks requested per batch boundary — a scan cap so a program
    /// that crosses many thresholds in one batch starts its compiles over
    /// several boundaries, hottest first.
    pub max_compiles_per_boundary: usize,
    /// Most bodies allowed in flight at once. When the cap is full the scan
    /// skips further requests; those bodies stay interpreted and become
    /// eligible again when capacity returns. This is the protocol's
    /// backpressure rule: interpretation is the bounded-queue fallback.
    pub max_inflight_bodies: usize,
    /// Static cost admission for compile candidates.
    pub admission: Admission,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            threshold: 16384,
            knobs: Knobs::default(),
            policy: None,
            max_compiles_per_boundary: 4,
            max_inflight_bodies: 8,
            admission: Admission::default(),
        }
    }
}

/// One entry in the report: a chunk that tiered up.
#[derive(Clone, Debug)]
pub struct CompiledRecord {
    pub body: BodyId,
    pub code_size: usize,
    pub compile_time: Duration,
    /// Time from the current program arming tiering to request submission.
    pub submit_elapsed: Duration,
    /// Time from the current program arming tiering to installation.
    pub install_elapsed: Duration,
    pub knobs: Knobs,
    /// Decoded bytecode operations in this chunk.
    pub chunk_ops: usize,
    /// Register-window slots in this chunk.
    pub registers: u16,
    /// Scalar shadow-set sizes the emitter chose.
    pub shadow_ints: usize,
    pub shadow_floats: usize,
    /// Observable boundaries where the emitter writes shadows back.
    pub flush_sites: usize,
    /// Scalar writeback entries emitted across those sites.
    pub flush_entries: usize,
    /// Best source name the program table can prove, if any.
    pub name: Option<String>,
    /// First real source location in the chunk, when one exists.
    pub source: Option<shared::Location>,
    /// Name of that location's source file, when the VM knows it.
    pub source_file: Option<String>,
}

/// What [`Vm::tier_report`] returns: the tiering controller's state for
/// tests, benches and the devlog.
#[derive(Clone, Debug, Default)]
pub struct Report {
    /// True when no chunk in this program is eligible for tiering. In that
    /// state the op totals are zero because dispatch deliberately skips
    /// counting. Programs containing generators are normally only partially
    /// inert; their excluded chunks appear in `inert_bodies`.
    pub inert: bool,
    /// Chunks excluded from tiering (for example generator bodies).
    pub inert_bodies: Vec<BodyId>,
    /// Chunks compiled so far, in compile order.
    pub compiled: Vec<CompiledRecord>,
    /// Chunks whose compile failed (they stay interpreted; not retried).
    pub failed: Vec<(BodyId, String)>,
    /// The hot counters as they now stand.
    pub counts: Vec<u64>,
    /// Post-tier-up op counters as they now stand.
    pub native_counts: Vec<u64>,
    /// Sum of `counts`: interpreted ops executed since tiering armed for
    /// this program.
    /// Unlike host rewind counters, this includes work a snapshot restore
    /// later abandoned.
    pub interpreted_ops: u64,
    /// Sum of `native_counts`: post-tier-up ops executed since tiering
    /// armed for this program, including work a snapshot restore later
    /// abandoned.
    pub native_ops: u64,
    /// `interpreted_ops + native_ops` — cumulative VM work for this program.
    pub total_ops: u64,
    /// Total backend compile time. With an asynchronous sink this is work
    /// done off the VM thread, not time added to the dispatch critical path.
    pub compile_time_total: Duration,
    /// Compile requests submitted for this program.
    pub requests: u64,
    /// Bodies currently in compile requests that have not completed.
    pub inflight_bodies: usize,
    /// Completions dropped as stale, duplicate, or no longer wanted.
    pub dropped_completions: u64,
    /// Batch boundaries where hot work existed but the in-flight body cap
    /// was the reason not all of it could be requested.
    pub backpressure_boundaries: u64,
}

/// The controller, on the `Vm` (not the arena): the compile sink,
/// the install table being built up, and the keepalives.
pub(crate) struct Ctl {
    pub(crate) sink: Box<dyn CompileSink>,
    pub(crate) config: Config,
    /// The install table — one slot per `BodyId`, `Some` where compiled.
    /// Rebuilt whole into `install_bc` at every boundary that installs.
    pub(crate) table: Vec<Option<BodyFn>>,
    /// Which chunks are cold, compiling, compiled (`Some`) or failed.
    pub(crate) state: Vec<SlotState>,
    /// Code-memory owners, kept for the program's life.
    pub(crate) keepalives: Vec<Keepalive>,
    pub(crate) compiled: Vec<CompiledRecord>,
    pub(crate) failed: Vec<(BodyId, String)>,
    pub(crate) compile_time_total: Duration,
    /// True when no chunk in this program is eligible for tiering.
    pub(crate) inert: bool,
    /// Chunks excluded from tiering (for example generator bodies).
    pub(crate) inert_bodies: Vec<BodyId>,
    /// Program generation for staleness. Incremented by every program load.
    pub(crate) program_epoch: u64,
    /// Immutable compile input for the current program.
    pub(crate) input: Option<Arc<CompileInput>>,
    pub(crate) next_request: u64,
    /// Request id -> bodies, shared knob vector, and submission time relative
    /// to this program's tiering start. The map is the backpressure
    /// accounting; a body enters it exactly once and leaves exactly once.
    pub(crate) inflight: HashMap<u64, (Vec<BodyId>, Knobs, Duration)>,
    pub(crate) requests: u64,
    pub(crate) dropped_completions: u64,
    pub(crate) backpressure_boundaries: u64,
    pub(crate) armed_at: Instant,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotState {
    Cold,
    Inert,
    Compiling,
    Compiled,
    Failed,
}

impl Ctl {
    pub(crate) fn new(sink: Box<dyn CompileSink>, config: Config) -> Self {
        Ctl {
            sink,
            config,
            table: Vec::new(),
            state: Vec::new(),
            keepalives: Vec::new(),
            compiled: Vec::new(),
            failed: Vec::new(),
            compile_time_total: Duration::ZERO,
            inert: false,
            inert_bodies: Vec::new(),
            program_epoch: 0,
            input: None,
            next_request: 1,
            inflight: HashMap::new(),
            requests: 0,
            dropped_completions: 0,
            backpressure_boundaries: 0,
            armed_at: Instant::now(),
        }
    }

    pub(crate) fn inflight_bodies(&self) -> usize {
        self.inflight.values().map(|(bodies, _, _)| bodies.len()).sum()
    }
}

// The message boundary is only useful if every byte of it can cross to a
// compile mechanism. `Compiled` holds a plain function pointer plus a Send
/// owner; `CompileInput` is owned immutable bytecode metadata.
#[allow(dead_code)]
fn assert_message_types_are_send() {
    fn assert_send<T: Send>() {}
    assert_send::<CompileRequest>();
    assert_send::<CompileCompletion>();
    assert_send::<Compiled>();
}
