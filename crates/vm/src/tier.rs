//! HotSpot-style adaptive tiering: the interpreter watches per-chunk op
//! counters, and a chunk whose count crosses a threshold gets compiled to
//! native code and patched into the running program — the loop a JVM runs
//! with its C1/C2 compilers, reduced to its mechanics.
//!
//! # How the pieces fit
//!
//! - **Hotness detection** lives in the dispatch loop's interpreted lane: one saturating increment
//!   of the top frame's per-chunk counter per op (the same cost shape as the `Trace` fixture's
//!   per-op tick, which is already unconditional). Compiled bodies never increment those hotness
//!   counters — they no longer dispatch per op, and they are already native. They do settle a
//!   separate post-tier-up op count for the economics report.
//! - **The trigger** is a batch boundary. `run`/`run_frame` dispatch in FUEL-sized batches; between
//!   batches the Vm scans the counters (only when the dirty flag says one crossed), compiles the
//!   hot chunks synchronously through the installed [`Compiler`], and rebuilds the `install_bc`
//!   table. Synchronous compile-at-boundary is the stub's stand-in for HotSpot's compiler threads:
//!   the seam is exactly here.
//! - **Installation is mid-body safe.** The body table is consulted per dispatch iteration, not at
//!   frame entry; a compiled body enters at whatever `code.ip` the frame is at (the ip2idx
//!   dispatcher — fuel batches already force mid-body re-entry); register state is canonical at
//!   every observable boundary because shadow writeback flushes there. So a frame that is *inside*
//!   a hot loop when its chunk tiers up goes native at the next batch — the limited form of
//!   on-stack-replacement this interpreter gets for free. What it does not do: mid-batch patching
//!   (a batch is at most FUEL ops) and frames entered with `usize::MAX` fuel (host-injected calls),
//!   which never batch-break.
//! - **The compiler is a trait object** ([`Compiler`]) so a different backend — the pliron lane —
//!   can plug in without the VM changing. [`Knobs`] is the per-compile tuning vector a
//!   per-CPU-model or per-workload policy would compute; the default policy hands every chunk the
//!   same knobs.
//!
//! Tiering is opt-in ([`Vm::enable_tiering`](crate::Vm::enable_tiering));
//! with no compiler installed the counting is a branch on an empty vec per
//! dispatch entry. Programs containing generators are inert: `install_bc`
//! refuses them (the compiled dynamic-call cache cannot tell a generator's
//! register stack apart), so the controller never starts.

use std::{
    cell::{Cell, RefCell},
    time::Duration,
};

use compile::{BodyId, Chunk};
use shared::IdVec;

use crate::bc::BodyFn;

/// The dispatch-side counting state, on `State` so the loop can reach it
/// through `ctx`. All plain data — no `Gc` pointers.
#[derive(Clone, Default)]
pub struct Hot {
    /// Ops executed per chunk, indexed by `BodyId`. Empty when tiering is
    /// inert (no compiler, or no program loaded since enabling) — the
    /// dispatch loop reads emptiness once per entry, so an untiered VM
    /// pays one branch per batch. Saturating: a chunk that never tiers
    /// cannot overflow. The `RefCell` borrow is held only for the
    /// increment — the `Trace::tick` discipline, because a nested dispatch
    /// (generators, cleanups) must never meet a live borrow.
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

/// One compiled chunk: the body fn to install, plus the owner of its code
/// memory. Dropping the keepalive invalidates `body` — the controller holds
/// them together for the life of the program.
pub struct Compiled {
    pub body: BodyFn,
    pub keepalive: Box<dyn std::any::Any>,
    /// Machine-code bytes emitted, for the report.
    pub code_size: usize,
    /// Emitter shape diagnostics: chunk size, register count, shadow-set
    /// sizes and observable writeback-site count.
    pub shape: Shape,
}

/// The tier-1 compiler seam. mimas-jit implements it over cranelift; a
/// pliron-backed compiler (deep optimization, per-CPU-model schedules)
/// implements the same trait — the VM neither knows nor cares.
///
/// `installed` is the controller's current body table, one entry per
/// `BodyId`, for backends that bake cross-call targets into compiled code.
/// Entries are raw pointers into memory the controller keeps alive. The
/// cranelift backend instead reads the live install table through `BodyEnv`,
/// so chunks compiled later become visible to modules that already tiered in.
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

/// Host configuration for [`Vm::enable_tiering`](crate::Vm::enable_tiering).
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
    /// Most chunks compiled per batch boundary — a stall cap so a program
    /// that crosses many thresholds in one batch pays its compiles over
    /// several boundaries, hottest first.
    pub max_compiles_per_boundary: usize,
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
    /// Generator use made tiering inert for this program. In that state
    /// the op totals are zero because dispatch deliberately skips counting.
    pub inert: bool,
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
    /// Total time spent compiling inside batch boundaries.
    pub compile_time_total: Duration,
}

/// The controller, on the `Vm` (not the arena): the compiler trait object,
/// the install table being built up, and the keepalives.
pub(crate) struct Ctl {
    pub(crate) compiler: Box<dyn Compiler>,
    pub(crate) config: Config,
    /// The install table — one slot per `BodyId`, `Some` where compiled.
    /// Rebuilt whole into `install_bc` at every boundary that compiles.
    pub(crate) table: Vec<Option<BodyFn>>,
    /// Which chunks are compiled (`Some`) or failed — both skip recompiles.
    pub(crate) state: Vec<SlotState>,
    /// Code-memory owners, kept for the program's life.
    pub(crate) keepalives: Vec<Box<dyn std::any::Any>>,
    pub(crate) compiled: Vec<CompiledRecord>,
    pub(crate) failed: Vec<(BodyId, String)>,
    pub(crate) compile_time_total: Duration,
    /// Chunks contain a generator — tiering inert for this program, the
    /// same refusal `install_bc` makes.
    pub(crate) inert: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotState {
    Cold,
    Compiled,
    Failed,
}

impl Ctl {
    pub(crate) fn new(compiler: Box<dyn Compiler>, config: Config) -> Self {
        Ctl {
            compiler,
            config,
            table: Vec::new(),
            state: Vec::new(),
            keepalives: Vec::new(),
            compiled: Vec::new(),
            failed: Vec::new(),
            compile_time_total: Duration::ZERO,
            inert: false,
        }
    }
}
