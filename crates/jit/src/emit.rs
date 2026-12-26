//! Per-chunk CLIF emission — the JIT twin of `bcgen`'s `emit_op`.
//!
//! Each body compiles to one `extern "C"` fn at the `BodyFn` ABI:
//!
//! ```text
//! entry:   hoist env pointers, init scalar shadows from the reg window
//! dispatch: code.ip → dense op index (ip2idx data table) → br_table
//! op_i:    [paused/fuel/ops_left preamble] → op semantics → jump successor
//! writeback: every observable boundary inlines the shadow writeback
//!          (`flush_seq`) so the window is authoritative before helpers,
//!          calls, and exits
//! exits:   enext (pause/fuel) / eoof (ops budget) / estep (interpreter
//!          fallback) / eerr (RtErr) / eret (propagate `out`)
//! ```
//!
//! `code.ip` stays a *byte offset* — the dispatcher maps it through a u32
//! lookup blob (`mj_ip2idx`) to the dense op index `br_table` wants. In-op flow
//! is direct block-to-block jumps; the dispatcher is only re-entered after a
//! `step` fallback (which may jump anywhere) and at body entry.
//!
//! Scalar shadows are `Variable`s (`def_var`/`use_var`, the frontend does SSA
//! construction); every boundary that can observe `thread.regs` — exits,
//! helper calls, inlined calls — routes through FLUSH so the window is
//! authoritative exactly when the interpreter contract needs it.

use std::collections::{HashMap, HashSet, VecDeque};

use crate::H;
use compile::{AccessKind, BinOp, BlockTarget, Constant, Decode, Op, Reg};
use cranelift_codegen::{
    Context,
    ir::{
        self, Block, BlockArg, FuncRef, InstBuilder, JumpTableData, MemFlagsData, SigRef,
        Signature, StackSlot, StackSlotData, StackSlotKind, Type, Value,
        condcodes::{FloatCC, IntCC},
        types,
    },
};
use cranelift_frontend::{FunctionBuilder, FunctionBuilderContext, Variable};
use cranelift_jit::JITModule;
use cranelift_module::{DataDescription, FuncId, Module, ModuleResult};
use vm::bc::{
    BODYRET_ERR_BASE, BODYRET_INT_MAG_MASK, BODYRET_INT_SIGN, BODYRET_MEMORY, BODYRET_NEXT,
    BodyEnv, BodyId, Chunk, IdVec, JIT_INLINE_CALL_DEPTH, jit::Layout,
};

const I64: ir::Type = types::I64;
const I32: ir::Type = types::I32;
const I8: ir::Type = types::I8;
const F64: ir::Type = types::F64;

fn tf() -> MemFlagsData {
    MemFlagsData::trusted()
}

/// `RtErr` kind codes matching `jit::out_err`'s table.
const ERR_PANIC: i64 = 0; // MatchPanicReached
const ERR_MOD0: i64 = 2; // ModByZero
const ERR_OVFW: i64 = 7; // IntegerOverflow
const ERR_OOF: i64 = 10; // OutOfFuel

/// Which scalar kind every writer of a register provably produces — bcgen's
/// `W`, verbatim.
#[derive(Clone, Copy, PartialEq)]
enum W {
    Int,
    Float,
    Copy(u32),
    /// `GetIndex`/`GetField` writes a dynamically-typed value, but the JIT
    /// probes the loaded element's tag and refreshes the shadow `(sv, ok)`
    /// pair — so the write is compatible with either scalar shadow *if* the
    /// reg is actually read as that scalar (the read-set gate keeps purely
    /// dynamic dsts like `balls[i]`'s Instance out of the shadow sets).
    DynCheck,
    Dyn,
}

/// bcgen's `analyze`, verbatim: the set of registers eligible for an int/float
/// SSA shadow — every writer is that scalar kind or a `Copy` of a member.
struct Sh {
    int: HashSet<u32>,
    float: HashSet<u32>,
}

fn analyze(ops: &[(usize, Op)], nregs: u32) -> Sh {
    let mut writes: HashMap<u32, Vec<W>> = HashMap::new();
    let mut put = |r: Reg, w: W| writes.entry(r.index() as u32).or_default().push(w);
    let mut int_reads: HashSet<u32> = HashSet::new();
    let mut float_reads: HashSet<u32> = HashSet::new();
    let mut iread = |r: Reg| {
        int_reads.insert(r.index() as u32);
    };
    let mut fread = |r: Reg| {
        float_reads.insert(r.index() as u32);
    };
    for (_, op) in ops {
        match op {
            Op::Move { dst, src } => put(*dst, W::Copy(src.index() as u32)),
            Op::LoadConst { dst, constant } => put(
                *dst,
                match constant {
                    Constant::Int(_) => W::Int,
                    Constant::Float(_) => W::Float,
                    _ => W::Dyn,
                },
            ),
            Op::AddInt { dst, left, right }
            | Op::SubInt { dst, left, right }
            | Op::MultInt { dst, left, right }
            | Op::ModInt { dst, left, right }
            | Op::IntLt { dst, left, right }
            | Op::IntLe { dst, left, right }
            | Op::IntGt { dst, left, right }
            | Op::IntGe { dst, left, right }
            | Op::IntEq { dst, left, right }
            | Op::IntNe { dst, left, right } => {
                iread(*left);
                iread(*right);
                put(
                    *dst,
                    if matches!(
                        op,
                        Op::AddInt { .. }
                            | Op::SubInt { .. }
                            | Op::MultInt { .. }
                            | Op::ModInt { .. }
                    ) {
                        W::Int
                    } else {
                        W::Dyn
                    },
                );
            }
            Op::AddIntImm { dst, left, .. }
            | Op::SubIntImm { dst, left, .. }
            | Op::MultIntImm { dst, left, .. }
            | Op::ModIntImm { dst, left, .. } => {
                iread(*left);
                put(*dst, W::Int);
            }
            Op::IntLtImm { dst, left, .. }
            | Op::IntLeImm { dst, left, .. }
            | Op::IntGtImm { dst, left, .. }
            | Op::IntGeImm { dst, left, .. }
            | Op::IntEqImm { dst, left, .. }
            | Op::IntNeImm { dst, left, .. } => {
                iread(*left);
                put(*dst, W::Dyn);
            }
            Op::AddFloat { dst, left, right }
            | Op::SubFloat { dst, left, right }
            | Op::MultFloat { dst, left, right }
            | Op::DivFloat { dst, left, right } => {
                fread(*left);
                fread(*right);
                put(*dst, W::Float);
            }
            Op::FloatLt { dst, left, right }
            | Op::FloatLe { dst, left, right }
            | Op::FloatGt { dst, left, right }
            | Op::FloatGe { dst, left, right }
            | Op::FloatEq { dst, left, right }
            | Op::FloatNe { dst, left, right } => {
                fread(*left);
                fread(*right);
                put(*dst, W::Dyn);
            }
            Op::AddFloatImm { dst, left, .. }
            | Op::SubFloatImm { dst, left, .. }
            | Op::MultFloatImm { dst, left, .. }
            | Op::ModFloatImm { dst, left, .. } => {
                fread(*left);
                put(*dst, W::Float);
            }
            Op::FloatLtImm { dst, left, .. }
            | Op::FloatLeImm { dst, left, .. }
            | Op::FloatGtImm { dst, left, .. }
            | Op::FloatGeImm { dst, left, .. }
            | Op::FloatEqImm { dst, left, .. }
            | Op::FloatNeImm { dst, left, .. } => {
                fread(*left);
                put(*dst, W::Dyn);
            }
            Op::Len { dst, .. } => put(*dst, W::Int),
            Op::ToFloat { dst, src } => {
                iread(*src);
                put(*dst, W::Float);
            }
            Op::ToInt { dst, src } => {
                fread(*src);
                put(*dst, W::Int);
            }
            Op::Sqrt { dst, src } => {
                fread(*src);
                put(*dst, W::Float);
            }
            Op::ForNext { idx, bound, .. } => {
                iread(*idx);
                iread(*bound);
                put(*idx, W::Int);
            }
            Op::BIntLt { left, right, .. }
            | Op::BIntLe { left, right, .. }
            | Op::BIntGt { left, right, .. }
            | Op::BIntGe { left, right, .. }
            | Op::BIntEq { left, right, .. }
            | Op::BIntNe { left, right, .. } => {
                iread(*left);
                iread(*right);
            }
            Op::BIntLtImm { left, .. }
            | Op::BIntLeImm { left, .. }
            | Op::BIntGtImm { left, .. }
            | Op::BIntGeImm { left, .. }
            | Op::BIntEqImm { left, .. }
            | Op::BIntNeImm { left, .. } => iread(*left),
            Op::BFloatLt { left, right, .. }
            | Op::BFloatLe { left, right, .. }
            | Op::BFloatGt { left, right, .. }
            | Op::BFloatGe { left, right, .. }
            | Op::BFloatEq { left, right, .. }
            | Op::BFloatNe { left, right, .. } => {
                fread(*left);
                fread(*right);
            }
            Op::BFloatLtImm { left, .. }
            | Op::BFloatLeImm { left, .. }
            | Op::BFloatGtImm { left, .. }
            | Op::BFloatGeImm { left, .. }
            | Op::BFloatEqImm { left, .. }
            | Op::BFloatNeImm { left, .. } => fread(*left),
            // container reads produce a dynamically-typed value, but the
            // inline emitters refresh the scalar shadow themselves (`DynCheck`)
            Op::GetField { dst, .. } | Op::GetIndex { dst, .. } => {
                put(*dst, W::DynCheck);
            }
            // every other op that carries a dst writes a dynamically-typed value
            Op::LoadBody { dst, .. }
            | Op::LoadEntry { dst, .. }
            | Op::BoolEq { dst, .. }
            | Op::BoolNe { dst, .. }
            | Op::StrEq { dst, .. }
            | Op::StrNe { dst, .. }
            | Op::Bin { dst, .. }
            | Op::Unary { dst, .. }
            | Op::In { dst, .. }
            | Op::IsInstance { dst, .. }
            | Op::IsRaised { dst, .. }
            | Op::UnwrapRaised { dst, .. }
            | Op::Unwrap { dst, .. }
            | Op::UnwrapUnit { dst, .. }
            | Op::NewArray { dst }
            | Op::NewDict { dst }
            | Op::NewInstance { dst, .. }
            | Op::NewClosure { dst, .. }
            | Op::Format { dst, .. }
            | Op::Call { dst, .. }
            | Op::CallDirect { dst, .. }
            | Op::CallNative { dst, .. }
            | Op::CallPact { dst, .. }
            | Op::BulkEval { dst, .. } => put(*dst, W::Dyn),
            Op::Jump { .. }
            | Op::JumpIf { .. }
            | Op::Switch { .. }
            | Op::Push { .. }
            | Op::Insert { .. }
            | Op::SetIndex { .. }
            | Op::SetField { .. }
            | Op::StoreEntry { .. }
            | Op::Return { .. }
            | Op::Panic {}
            | Op::TraceEdge { .. }
            | Op::Shadow { .. }
            | Op::EnterRegion {}
            | Op::ExitRegion {}
            | Op::Raise { .. } => {}
        }
    }

    // Propagate int reads backward through `Move` so `GetIndex` destinations
    // copied straight into an int-shadowed local (e.g. `for a in trees`) get
    // shadowed too, avoiding a memory store + tag-check reload per iteration.
    loop {
        let mut changed = false;
        for (_, op) in ops {
            if let Op::Move { dst, src } = op {
                let d = dst.index() as u32;
                let s = src.index() as u32;
                if int_reads.contains(&d) && !int_reads.contains(&s) {
                    int_reads.insert(s);
                    changed = true;
                }
            }
        }
        if !changed {
            break;
        }
    }
    let mut int: HashSet<u32> = HashSet::new();
    let mut float: HashSet<u32> = HashSet::new();
    for r in 0..nregs {
        if writes.contains_key(&r) {
            continue;
        }
        match (int_reads.contains(&r), float_reads.contains(&r)) {
            (true, false) => {
                int.insert(r);
            }
            (false, true) => {
                float.insert(r);
            }
            _ => {}
        }
    }
    loop {
        let mut changed = false;
        for (&r, ws) in &writes {
            // a DynCheck write only carries a shadow if `r` is genuinely read
            // as that scalar — otherwise `(sv, ok)` would be pure overhead
            let has_chk = ws.iter().any(|w| matches!(w, W::DynCheck));
            let ok_i = ws.iter().all(|w| match w {
                W::Int | W::DynCheck => true,
                W::Copy(src) => int.contains(src),
                _ => false,
            }) && (!has_chk || int_reads.contains(&r));
            let ok_f = ws.iter().all(|w| match w {
                W::Float | W::DynCheck => true,
                W::Copy(src) => float.contains(src),
                _ => false,
            }) && (!has_chk || float_reads.contains(&r));
            if ok_i != int.contains(&r) {
                if ok_i {
                    int.insert(r);
                } else {
                    int.remove(&r);
                }
                changed = true;
            }
            if ok_f != float.contains(&r) {
                if ok_f {
                    float.insert(r);
                } else {
                    float.remove(&r);
                }
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    Sh { int, float }
}

/// Correctness-neutral shadow-set cap. The first lever is deliberately
/// simple: keep the lowest-numbered scalar slots, leave the rest canonical.
fn cap_shadows(sh: &mut Sh, cap: Option<usize>) {
    let Some(cap) = cap else {
        return;
    };
    if sh.int.len() + sh.float.len() <= cap {
        return;
    }
    // Cap writeback entries, not just distinct registers: a DynCheck register
    // can in principle carry both shadow kinds and then costs two writebacks.
    let mut all: Vec<(u32, bool)> = sh
        .int
        .iter()
        .map(|r| (*r, true))
        .chain(sh.float.iter().map(|r| (*r, false)))
        .collect();
    all.sort_unstable();
    let keep: HashSet<(u32, bool)> = all.into_iter().take(cap).collect();
    sh.int.retain(|r| keep.contains(&(*r, true)));
    sh.float.retain(|r| keep.contains(&(*r, false)));
}

/// Compile-time dirtiness as a bitset over register indexes. A set bit means
/// the register's memory slot may be stale because a scalar shadow write has
/// happened since the last synchronization boundary. The lattice is the
/// dirty-may union: control-flow merges union sets, while a boundary every
/// continuation crosses clears them. Registers at or above bit 128 are
/// conservatively always dirty; shadow caps keep tiered bodies far below that
/// limit, and the approximation costs writeback bytes rather than correctness.
#[derive(Clone, Copy, PartialEq, Eq)]
struct Dirty {
    bits: u128,
}

impl Dirty {
    fn new() -> Self {
        Self { bits: 0 }
    }

    fn set(&mut self, r: u32) {
        if r < 128 {
            self.bits |= 1u128 << r;
        }
    }

    fn contains(&self, r: u32) -> bool {
        r >= 128 || (self.bits & (1u128 << r)) != 0
    }

    /// Union `other` into `self`; returns whether anything changed.
    fn union_with(&mut self, other: &Self) -> bool {
        let n = self.bits | other.bits;
        let changed = n != self.bits;
        self.bits = n;
        changed
    }
}

fn shadowed(sh: &Sh, r: u32) -> bool {
    sh.int.contains(&r) || sh.float.contains(&r)
}

/// Registers this op may write through a scalar shadow without writing the
/// memory slot immediately. Memory-and-shadow-together writes (typed-list
/// reads, helper-result refreshes) are synchronization-preserving and are not
/// dirty writes. Compare/branch destinations are dynamically typed and stay
/// outside the shadow sets by `analyze`.
fn dirty_writes(op: &Op, sh: &Sh) -> Dirty {
    let mut out = Dirty::new();
    let mut put = |r: Reg| {
        let r = r.index() as u32;
        if shadowed(sh, r) {
            out.set(r);
        }
    };
    match op {
        Op::Move { dst, .. }
        | Op::Len { dst, .. }
        | Op::ToFloat { dst, .. }
        | Op::ToInt { dst, .. }
        | Op::Sqrt { dst, .. }
        | Op::Call { dst, .. }
        | Op::CallDirect { dst, .. }
        | Op::CallPact { dst, .. }
        | Op::BulkEval { dst, .. }
        | Op::AddInt { dst, .. }
        | Op::SubInt { dst, .. }
        | Op::MultInt { dst, .. }
        | Op::ModInt { dst, .. }
        | Op::AddIntImm { dst, .. }
        | Op::SubIntImm { dst, .. }
        | Op::MultIntImm { dst, .. }
        | Op::ModIntImm { dst, .. }
        | Op::AddFloat { dst, .. }
        | Op::SubFloat { dst, .. }
        | Op::MultFloat { dst, .. }
        | Op::DivFloat { dst, .. }
        | Op::AddFloatImm { dst, .. }
        | Op::SubFloatImm { dst, .. }
        | Op::MultFloatImm { dst, .. }
        | Op::ModFloatImm { dst, .. } => put(*dst),
        Op::LoadConst { dst, constant } => {
            if matches!(constant, Constant::Int(_) | Constant::Float(_)) {
                put(*dst);
            }
        }
        Op::ForNext { idx, .. } => put(*idx),
        _ => {}
    }
    out
}

/// True when every normal continuation of this op crossed a boundary that
/// first wrote the dirty shadow image back to memory. Inline fast/slow pairs
/// are deliberately false: the slow helper synchronizes, but the fast path
/// bypasses it, so their merge may not clear anything.
fn syncs_on_every_continuation(op: &Op) -> bool {
    match op {
        Op::Format { .. }
        | Op::StrEq { .. }
        | Op::StrNe { .. }
        | Op::NewArray { .. }
        | Op::NewDict { .. }
        | Op::NewInstance { .. }
        | Op::NewClosure { .. }
        | Op::Push { .. }
        | Op::Insert { .. }
        | Op::In { .. }
        | Op::IsInstance { .. }
        | Op::IsRaised { .. }
        | Op::UnwrapRaised { .. }
        | Op::Unwrap { .. }
        | Op::UnwrapUnit { .. }
        | Op::Unary { .. }
        | Op::CallNative { .. }
        | Op::Call { .. }
        | Op::CallDirect { .. }
        | Op::CallPact { .. }
        | Op::BulkEval { .. }
        | Op::Switch { .. } => true,
        // `Op::Len` (Array fast path) and `Op::Bin` (`==`/`!=` null fast path)
        // bypass `flush_seq()` on their inline fast paths, so their merge may
        // not clear dirty shadows.
        Op::Len { .. } => false,
        Op::Bin { op, .. } => {
            !(matches!(op, BinOp::Identity | BinOp::NotEqual)
                && vm::bc::jit::null_eq_is_tag_only())
        }
        Op::LoadConst { constant, .. } => matches!(
            constant,
            Constant::Str(_) | Constant::Array(_) | Constant::Dec(_)
        ),
        Op::GetIndex { kind, .. } | Op::GetField { kind, .. } => *kind != AccessKind::Direct,
        _ => false,
    }
}

fn falls_through(op: &Op) -> bool {
    !matches!(
        op,
        Op::Jump { .. } | Op::Switch { .. } | Op::Return { .. } | Op::Panic {} | Op::Raise { .. }
    )
}

/// Forward dirty-may dataflow over the decoded body. The returned entry for
/// op `i` is the set of shadowed registers whose memory slots may be stale
/// when op `i` starts.
/// Entry starts clean because the body reloads shadows from authoritative
/// memory; a batch re-entry does the same. Shared cold exits still flush
/// unconditionally because they merge many unlike program points.
fn dirty_analysis(ops: &[(usize, Op)], sh: &Sh) -> Vec<Dirty> {
    let n = ops.len();
    let writes: Vec<Dirty> = ops.iter().map(|(_, op)| dirty_writes(op, sh)).collect();
    let sync: Vec<bool> = ops
        .iter()
        .map(|(_, op)| syncs_on_every_continuation(op))
        .collect();
    let off2idx: HashMap<usize, usize> =
        ops.iter().enumerate().map(|(i, (o, _))| (*o, i)).collect();
    let mut succs: Vec<Vec<usize>> = Vec::with_capacity(n);
    for (i, (_, op)) in ops.iter().enumerate() {
        let mut out = Vec::new();
        if falls_through(op) && i + 1 < n {
            out.push(i + 1);
        }
        for target in op.targets() {
            let BlockTarget::ByteOffset(off) = target else {
                panic!("unresolved BlockTarget in dirty analysis")
            };
            if let Some(j) = off2idx.get(&off) {
                out.push(*j);
            }
        }
        out.sort_unstable();
        out.dedup();
        succs.push(out);
    }

    let mut input = vec![Dirty::new(); n];
    let mut queue: VecDeque<usize> = (0..n).collect();
    let mut queued = vec![true; n];
    while let Some(i) = queue.pop_front() {
        queued[i] = false;
        let mut out = if sync[i] { writes[i] } else { input[i].clone() };
        if !sync[i] {
            out.union_with(&writes[i]);
        }
        for &j in &succs[i] {
            if input[j].union_with(&out) && !queued[j] {
                queued[j] = true;
                queue.push_back(j);
            }
        }
    }
    input
}

/// Immutable body-wide values: the `BodyFn` env pointer, the fields loaded
/// out of it once at entry, plus pointers hoisted into stable cells (the
/// cells live in `State`/`ThreadState`, stable for the call).
#[derive(Clone, Copy)]
struct Env {
    /// `*const BodyEnv` — forwarded verbatim to `call_body`/`call_dyn` and to
    /// direct callee calls (the callee reads the same fields out of it).
    env: Value,
    thread: Value,
    code: Value,
    ctx0: Value,
    ctx1: Value,
    strs: Value,
    fuel_p: Value,
    opip_p: Value,
    out: Value,
    paused_p: Value,
    opsleft_p: Value,
    ip_p: Value,
    base: Value,
    nregs: Value,
    /// Dispatch-entry live installed-body table — `body_id`-indexed raw
    /// machine words, zero where no compiled body exists.
    bodies_tbl: Value,
    tier_counts: Value,
}

/// The body's mutable state as frontend `Variable`s — `def_var`/`use_var` and
/// the frontend's SSA construction handle the joins.
struct Vs {
    /// Window base pointer (`thread.regs + base`), refreshed after resizes.
    regs: Variable,
    /// Byte offset of the op currently executing (for `code.ip`/`*op_ip`).
    cur_ip: Variable,
    /// `RtErr` code for the `eerr` exit.
    ekind: Variable,
    /// Batched op quota — `min(*fuel, thread.ops_left)` at the last re-arm;
    /// decremented per op, `settle`d back into the real counters at every
    /// observable boundary. bcgen's `bcn`/`bcn0`, verbatim.
    bcn: Variable,
    bcn0: Variable,
    /// Scalar shadows: `(value, ok)` vars per register.
    int: HashMap<u32, (Variable, Variable)>,
    float: HashMap<u32, (Variable, Variable)>,
}

/// Shared exit/trampoline blocks.
struct Ex {
    #[allow(dead_code)]
    dispatch: Block,
    /// `code.ip` isn't a known op start of this chunk → hand it to `step`.
    #[allow(dead_code)]
    edef: Block,
    enext: Block,
    eoof: Block,
    estep: Block,
    /// `edef`/`eend` route here first — `run_dispatch` checks the quota and
    /// charges one op even for a garbage decode.
    estep_g: Block,
    /// Shared cold quota/pause exit: settles `bcn`, routes `paused || fuel == 0`
    /// to `enext`, `ops_left == 0` to `eoof`, or re-arms and resumes via `dispatch`.
    /// Replaces per-op 3-block cold trampolines (`tramp`/`t2`/`t3`).
    egate: Block,
    eerr: Block,
    /// Propagate `out` verbatim (inlined-callee results, helper errors).
    eret: Block,
    /// Fallthrough past the last op: `code.ip = usize::MAX` → `step` (the
    /// interpreter decodes garbage exactly as bcgen's `_ =>` arm does).
    eend: Block,
}

struct Em<'a> {
    fb: FunctionBuilder<'a>,
    hrefs: Vec<FuncRef>,
    env: Env,
    v: Vs,
    ex: Ex,
    sh: &'a Sh,
    ops: &'a [(usize, Op)],
    /// Probed VM layouts — `Val` tag/payload offsets, `ThreadState`/`Frame`/
    /// `Decoder` field offsets, `Vec` header order. Emitted code reads and
    /// writes these inline instead of FFI-ing per access.
    lyt: Layout,
    /// Every chunk of the program — `CallDirect` needs the callee's `Chunk`
    /// (offset, regs, param mapping) to emit the inline frame push.
    chunks: &'a IdVec<BodyId, Chunk>,
    /// `FuncRef`s for `CallDirect` targets in this module, so their fast
    /// path is a direct native `call`. Tier-crossing targets use the same
    /// signature indirectly through the live body table.
    call_refs: HashMap<u32, FuncRef>,
    /// Imported copy of the `BodyFn` signature for `call_indirect`.
    body_sigref: SigRef,
    blocks: Vec<Block>,
    off2idx: HashMap<usize, usize>,
    slot_i: StackSlot,
    slot_f: StackSlot,
    slot_b: StackSlot,
    slot_c: StackSlot,
    count_native: bool,
    flush_sites: usize,
    /// Scalar writeback entries emitted across those sites.
    flush_entries: usize,
    /// Per-op-entry dirty sets from `dirty_analysis`.
    dirty_in: &'a [Dirty],
    /// Dense op index currently being emitted. Shared exits are emitted
    /// outside op emission and use `flush_all_seq` instead.
    cur_op: usize,
    /// Straight-line quota run length starting at op `i`: `> 0` for a run head
    /// (checked once for `bcn >= run_len[i]`), `0` for an interior op of the
    /// preceding run (no per-op branch or `br_table` entry).
    run_len: &'a [usize],
    /// Current body id, for querying `CheckedOp::Proved` octagon metadata.
    body_id: BodyId,
    /// Single-register bool forwarding inside a straight-line quota run
    /// (cleared at every run head and on any write to that register).
    /// Avoids reloading `Val::Bool` immediately after `int_*` compares or
    /// `ArrayStore::Bits` reads.
    last_bool: Option<(u32, Value)>,
    /// Registers read at most once (only by the immediately following op),
    /// for fusing `DivFloat` + `ToInt` safely when the intermediate float is dead.
    single_use_div_to_int: HashSet<usize>,
    /// Preheader guard blocks redirecting external edges of pure inner loops
    /// to their hoisted/versioned fast clones (never entered from `dispatch`).
    loop_guards: HashMap<usize, Block>,
    /// Active pure-loop clone state while emitting a versioned fast loop body.
    fast_loop: Option<FastLoopState>,
}

const FAST_SEQ_U8: i64 = 0;
const FAST_SEQ_U16: i64 = 1;
const FAST_SEQ_U32: i64 = 2;
const FAST_SEQ_INTS: i64 = 3;

#[derive(Clone, Copy, PartialEq, Eq)]
enum FastSeqExpect {
    BitsOnly,
    IntOrLen,
}

#[derive(Clone)]
struct PureLoop {
    header: usize,
    body: HashSet<usize>,
    body_sorted: Vec<usize>,
    seqs: Vec<(u32, FastSeqExpect)>,
    /// `(for_idx_reg, for_bound_reg, arr_reg)` when the loop's single `ForNext`
    /// index stays within `arr`'s hoisted length (preheader verifies `bound == vl`
    /// and `idx < bound`).
    bound_check: Option<(u32, u32, u32)>,
    /// `(left_reg, right_reg)` if a `ModInt` and a fused `DivFloat+ToInt` in
    /// the loop share identical loop-body operands so one `udiv` feeds both.
    shared_div_pair: Option<(u32, u32)>,
}

#[derive(Clone, Copy)]
struct HoistedSeq {
    vl: Value,
    vp: Value,
    /// `None` when statically guaranteed `ArrayStore::Bits`.
    int_kind: Option<Value>,
}

struct FastLoopState {
    blocks: HashMap<usize, Block>,
    exit_tramps: HashMap<usize, Block>,
    retry_tramps: HashMap<usize, Block>,
    seqs: HashMap<u32, HoistedSeq>,
    bound_check: Option<(u32, u32, u32)>,
    q_cache: Option<(u32, u32, Variable, Variable, Variable, Variable)>,
}

fn is_pure_loop_op(op: &Op) -> bool {
    matches!(
        op,
        Op::Move { .. }
            | Op::Jump { .. }
            | Op::JumpIf { .. }
            | Op::ForNext { .. }
            | Op::LoadConst {
                constant: Constant::Int(_) | Constant::Float(_) | Constant::Bool(_) | Constant::Null,
                ..
            }
            | Op::AddInt { .. }
            | Op::SubInt { .. }
            | Op::MultInt { .. }
            | Op::ModInt { .. }
            | Op::AddIntImm { .. }
            | Op::SubIntImm { .. }
            | Op::MultIntImm { .. }
            | Op::ModIntImm { .. }
            | Op::IntLt { .. }
            | Op::IntLe { .. }
            | Op::IntGt { .. }
            | Op::IntGe { .. }
            | Op::IntEq { .. }
            | Op::IntNe { .. }
            | Op::IntLtImm { .. }
            | Op::IntLeImm { .. }
            | Op::IntGtImm { .. }
            | Op::IntGeImm { .. }
            | Op::IntEqImm { .. }
            | Op::IntNeImm { .. }
            | Op::AddFloat { .. }
            | Op::SubFloat { .. }
            | Op::MultFloat { .. }
            | Op::DivFloat { .. }
            | Op::AddFloatImm { .. }
            | Op::SubFloatImm { .. }
            | Op::MultFloatImm { .. }
            | Op::ModFloatImm { .. }
            | Op::FloatLt { .. }
            | Op::FloatLe { .. }
            | Op::FloatGt { .. }
            | Op::FloatGe { .. }
            | Op::FloatEq { .. }
            | Op::FloatNe { .. }
            | Op::FloatLtImm { .. }
            | Op::FloatLeImm { .. }
            | Op::FloatGtImm { .. }
            | Op::FloatGeImm { .. }
            | Op::FloatEqImm { .. }
            | Op::FloatNeImm { .. }
            | Op::ToFloat { .. }
            | Op::ToInt { .. }
            | Op::Sqrt { .. }
            | Op::BoolEq { .. }
            | Op::BoolNe { .. }
            | Op::Len { .. }
            | Op::GetIndex {
                kind: AccessKind::Direct,
                ..
            }
    )
}

fn op_written_reg(op: &Op) -> Option<u32> {
    let r = match op {
        Op::Move { dst, .. }
        | Op::LoadConst { dst, .. }
        | Op::AddInt { dst, .. }
        | Op::SubInt { dst, .. }
        | Op::MultInt { dst, .. }
        | Op::ModInt { dst, .. }
        | Op::AddIntImm { dst, .. }
        | Op::SubIntImm { dst, .. }
        | Op::MultIntImm { dst, .. }
        | Op::ModIntImm { dst, .. }
        | Op::IntLt { dst, .. }
        | Op::IntLe { dst, .. }
        | Op::IntGt { dst, .. }
        | Op::IntGe { dst, .. }
        | Op::IntEq { dst, .. }
        | Op::IntNe { dst, .. }
        | Op::IntLtImm { dst, .. }
        | Op::IntLeImm { dst, .. }
        | Op::IntGtImm { dst, .. }
        | Op::IntGeImm { dst, .. }
        | Op::IntEqImm { dst, .. }
        | Op::IntNeImm { dst, .. }
        | Op::AddFloat { dst, .. }
        | Op::SubFloat { dst, .. }
        | Op::MultFloat { dst, .. }
        | Op::DivFloat { dst, .. }
        | Op::AddFloatImm { dst, .. }
        | Op::SubFloatImm { dst, .. }
        | Op::MultFloatImm { dst, .. }
        | Op::ModFloatImm { dst, .. }
        | Op::FloatLt { dst, .. }
        | Op::FloatLe { dst, .. }
        | Op::FloatGt { dst, .. }
        | Op::FloatGe { dst, .. }
        | Op::FloatEq { dst, .. }
        | Op::FloatNe { dst, .. }
        | Op::FloatLtImm { dst, .. }
        | Op::FloatLeImm { dst, .. }
        | Op::FloatGtImm { dst, .. }
        | Op::FloatGeImm { dst, .. }
        | Op::FloatEqImm { dst, .. }
        | Op::FloatNeImm { dst, .. }
        | Op::ToFloat { dst, .. }
        | Op::ToInt { dst, .. }
        | Op::Sqrt { dst, .. }
        | Op::BoolEq { dst, .. }
        | Op::BoolNe { dst, .. }
        | Op::Len { dst, .. }
        | Op::GetIndex { dst, .. } => *dst,
        Op::ForNext { idx, .. } => *idx,
        _ => return None,
    };
    Some(r.index() as u32)
}

/// Discover single-header pure inner `ForNext` loops with 1..=4 loop-invariant
/// sequence registers (`bcheck` + `licm` pattern).
fn find_pure_loops(
    ops: &[(usize, Op)],
    off2idx: &HashMap<usize, usize>,
    single_use_div_to_int: &HashSet<usize>,
    sh: &Sh,
) -> Vec<PureLoop> {
    let n = ops.len();
    let mut succs: Vec<Vec<usize>> = vec![Vec::new(); n];
    let mut preds: Vec<Vec<usize>> = vec![Vec::new(); n];
    for (i, (_, op)) in ops.iter().enumerate() {
        if falls_through(op) && i + 1 < n {
            succs[i].push(i + 1);
            preds[i + 1].push(i);
        }
        for t in op.targets() {
            if let BlockTarget::ByteOffset(off) = t
                && let Some(&j) = off2idx.get(&off)
            {
                succs[i].push(j);
                preds[j].push(i);
            }
        }
    }

    let mut found: Vec<PureLoop> = Vec::new();
    let mut claimed: HashSet<usize> = HashSet::new();
    for (latch, (_, op)) in ops.iter().enumerate() {
        let Op::ForNext {
            idx: for_idx,
            bound: for_bound,
            target: BlockTarget::ByteOffset(hdr_off),
        } = op
        else {
            continue;
        };
        let Some(&header) = off2idx.get(hdr_off) else {
            continue;
        };
        if header >= latch {
            continue;
        }
        // Natural loop body via backward walk from latch stopping at header.
        let mut body: HashSet<usize> = HashSet::new();
        let mut work = vec![latch];
        body.insert(header);
        while let Some(x) = work.pop() {
            if body.insert(x) {
                if x == header {
                    continue;
                }
                for &p in &preds[x] {
                    if !body.contains(&p) {
                        work.push(p);
                    }
                }
            }
        }
        if body.len() < 3 || body.len() > 64 {
            continue;
        }
        if body.iter().any(|x| claimed.contains(x)) {
            continue;
        }
        // Every op must be pure, no nested ForNext targeting another header.
        let mut ok = true;
        let mut written: HashSet<u32> = HashSet::new();
        for &x in &body {
            let ox = &ops[x].1;
            if !is_pure_loop_op(ox) {
                ok = false;
                break;
            }
            if let Op::ForNext { target, .. } = ox
                && !matches!(target, BlockTarget::ByteOffset(o) if o == hdr_off)
            {
                ok = false;
                break;
            }
            if x != latch
                && matches!(ox, Op::ForNext { .. })
            {
                ok = false;
                break;
            }
            if let Some(w) = op_written_reg(ox) {
                written.insert(w);
            }
        }
        if !ok {
            continue;
        }
        // Single external entry at header (and at least one external pred).
        let mut has_ext_entry = false;
        for &x in &body {
            for &p in &preds[x] {
                if !body.contains(&p) {
                    if x != header {
                        ok = false;
                        break;
                    }
                    has_ext_entry = true;
                }
            }
            if !ok {
                break;
            }
        }
        if !ok || !has_ext_entry {
            continue;
        }
        // Collect loop-invariant sequence registers used by GetIndex / Len.
        let mut seq_map: HashMap<u32, FastSeqExpect> = HashMap::new();
        let mut seq_order: Vec<u32> = Vec::new();
        for &x in &body {
            match &ops[x].1 {
                Op::Len { src, .. } => {
                    let r = src.index() as u32;
                    if written.contains(&r) {
                        ok = false;
                        break;
                    }
                    if let std::collections::hash_map::Entry::Vacant(e) = seq_map.entry(r) {
                        e.insert(FastSeqExpect::IntOrLen);
                        seq_order.push(r);
                    }
                }
                Op::GetIndex { dst, set, .. } => {
                    let r = set.index() as u32;
                    if written.contains(&r) {
                        ok = false;
                        break;
                    }
                    let d = dst.index() as u32;
                    let mut is_scalar = sh.int.contains(&d) || sh.float.contains(&d);
                    if !is_scalar {
                        for &y in &body {
                            if let Op::Move { dst: d2, src: s2 } = ops[y].1
                                && s2.index() as u32 == d
                                && (sh.int.contains(&(d2.index() as u32))
                                    || sh.float.contains(&(d2.index() as u32)))
                            {
                                is_scalar = true;
                                break;
                            }
                        }
                    }
                    let exp = if is_scalar {
                        FastSeqExpect::IntOrLen
                    } else {
                        FastSeqExpect::BitsOnly
                    };
                    match seq_map.get_mut(&r) {
                        Some(prev) => {
                            if *prev != exp {
                                ok = false;
                                break;
                            }
                        }
                        None => {
                            seq_map.insert(r, exp);
                            seq_order.push(r);
                        }
                    }
                }
                _ => {}
            }
        }
        if !ok || seq_order.is_empty() || seq_order.len() > 4 {
            continue;
        }
        let seqs: Vec<(u32, FastSeqExpect)> =
            seq_order.into_iter().map(|r| (r, seq_map[&r])).collect();

        // Check if `for_idx` is only written by `ForNext` and `for_bound` is invariant;
        // if a `GetIndex` uses `for_idx` on an `IntOrLen` array, verify `bound == vl`
        // and `idx < bound` once in the preheader (`bcheck`).
        let fidx = for_idx.index() as u32;
        let fbound = for_bound.index() as u32;
        let idx_only_latch = body.iter().all(|&x| {
            x == latch || op_written_reg(&ops[x].1) != Some(fidx)
        });
        let bound_arr = if idx_only_latch && !written.contains(&fbound) {
            seqs.iter().find_map(|&(arr, exp)| {
                if exp == FastSeqExpect::IntOrLen
                    && body.iter().any(|&x| {
                        matches!(
                            ops[x].1,
                            Op::GetIndex { set, index, .. }
                                if set.index() as u32 == arr && index.index() as u32 == fidx
                        )
                    })
                {
                    Some((fidx, fbound, arr))
                } else {
                    None
                }
            })
        } else {
            None
        };

        // Check for a shared `(left, right)` between a `ModInt` and a fused
        // `DivFloat+ToInt` inside this loop.
        let mut shared_div_pair = None;
        for &x in &body {
            if let Op::ModInt { left, right, .. } = ops[x].1 {
                let (lr, rr) = (left.index() as u32, right.index() as u32);
                let has_div = body.iter().any(|&y| {
                    single_use_div_to_int.contains(&y)
                        && matches!(
                            ops[y].1,
                            Op::DivFloat { left: l2, right: r2, .. }
                                if l2.index() as u32 == lr && r2.index() as u32 == rr
                        )
                });
                if has_div {
                    shared_div_pair = Some((lr, rr));
                    break;
                }
            }
        }

        let mut body_sorted: Vec<usize> = body.iter().copied().collect();
        body_sorted.sort_unstable();
        claimed.extend(&body);
        found.push(PureLoop {
            header,
            body,
            body_sorted,
            seqs,
            bound_check: bound_arr,
            shared_div_pair,
        });
    }
    found
}

impl Em<'_> {
    #[inline]
    fn is_proved(&self, abs_off: usize) -> bool {
        let chunk = &self.chunks[self.body_id];
        abs_off
            .checked_sub(chunk.offset)
            .and_then(|r| u32::try_from(r).ok())
            .is_some_and(|rel| chunk.checked_op(rel).is_proved())
    }

    // ---- small IR helpers ----

    fn iconst(&mut self, v: i64) -> Value {
        self.fb.ins().iconst(I64, v)
    }

    fn iconst8(&mut self, v: i64) -> Value {
        self.fb.ins().iconst(I8, v)
    }

    fn iconst32(&mut self, v: i64) -> Value {
        self.fb.ins().iconst(I32, v)
    }

    fn regs(&mut self) -> Value {
        self.fb.use_var(self.v.regs)
    }

    // ---- inline `Val` access over the probed layout (`lyt`) — the emit-time
    // twin of `bc::jit`'s `ri`/`wr_*`/`rval` FFI helpers ----

    /// `thread.frames.len()` — one load through the probed Vec header.
    fn frames_len(&mut self) -> Value {
        self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.frames_off + self.lyt.vec_len) as i32,
        )
    }

    /// `regs + r*val_size` — `&regs[r]` for a window base `regs`.
    fn vaddr(&mut self, regs: Value, r: u32) -> Value {
        self.fb
            .ins()
            .iadd_imm_s(regs, r as i64 * self.lyt.val_size as i64)
    }

    /// The discriminant's CLIF type (its probed byte width).
    fn tag_ty(&self) -> ir::Type {
        match self.lyt.tag_size {
            1 => I8,
            2 => types::I16,
            4 => I32,
            8 => I64,
            d => unreachable!("bad tag width {d}"),
        }
    }

    /// A discriminant constant at the probed width.
    fn tconst(&mut self, t: u64) -> Value {
        let ty = self.tag_ty();
        self.fb.ins().iconst(ty, t as i64)
    }

    /// `regs[r]`'s discriminant.
    fn ld_tag(&mut self, a: Value) -> Value {
        let ty = self.tag_ty();
        self.fb.ins().load(ty, tf(), a, self.lyt.val_tag as i32)
    }

    /// `regs[r]` as `Val::Int`: inline tag probe → payload load; a miss routes
    /// to `estep` exactly like the `ri` helper's `0` return did.
    fn ld_int(&mut self, regs: Value, r: u32) -> Value {
        let good = self.fb.create_block();
        let a = self.vaddr(regs, r);
        let t = self.ld_tag(a);
        let want = self.tconst(self.lyt.t_int);
        let hit = self.fb.ins().icmp(IntCC::Equal, t, want);
        self.fb.ins().brif(hit, good, &[], self.ex.estep, &[]);
        self.fb.switch_to_block(good);
        self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32)
    }

    /// `regs[r]` as `Val::Float`.
    fn ld_float(&mut self, regs: Value, r: u32) -> Value {
        let good = self.fb.create_block();
        let a = self.vaddr(regs, r);
        let t = self.ld_tag(a);
        let want = self.tconst(self.lyt.t_float);
        let hit = self.fb.ins().icmp(IntCC::Equal, t, want);
        self.fb.ins().brif(hit, good, &[], self.ex.estep, &[]);
        self.fb.switch_to_block(good);
        self.fb.ins().load(F64, tf(), a, self.lyt.val_pay as i32)
    }

    /// `*a = Val::Int(v)` — tag byte plus the 8-byte union slot.
    fn st_int(&mut self, a: Value, v: Value) {
        let t = self.tconst(self.lyt.t_int);
        self.fb.ins().store(tf(), t, a, self.lyt.val_tag as i32);
        self.fb.ins().store(tf(), v, a, self.lyt.val_pay as i32);
    }

    /// `*a = Val::Float(v)` (ditto, `f64` store).
    fn st_float(&mut self, a: Value, v: Value) {
        let t = self.tconst(self.lyt.t_float);
        self.fb.ins().store(tf(), t, a, self.lyt.val_tag as i32);
        self.fb.ins().store(tf(), v, a, self.lyt.val_pay as i32);
    }

    /// `*a = Val::Bool(v8)` — tag plus the `u8` union slot.
    fn st_bool(&mut self, a: Value, v8: Value) {
        let t = self.tconst(self.lyt.t_bool);
        self.fb.ins().store(tf(), t, a, self.lyt.val_tag as i32);
        self.fb.ins().store(tf(), v8, a, self.lyt.bool_pay as i32);
    }

    /// `*a = Val::Null` — only the tag byte is read for payload-less
    /// variants, so only it is written.
    fn st_null(&mut self, a: Value) {
        let t = self.tconst(self.lyt.t_null);
        self.fb.ins().store(tf(), t, a, self.lyt.val_tag as i32);
    }

    /// `*a = Val::Fn(body)` — tag plus the `u32` index in the union slot.
    fn st_fn(&mut self, a: Value, body32: Value) {
        let t = self.tconst(self.lyt.t_fn);
        self.fb.ins().store(tf(), t, a, self.lyt.val_tag as i32);
        self.fb.ins().store(tf(), body32, a, self.lyt.fn_pay as i32);
    }

    /// `val_size`-byte `Val` copy `*d = *s` (eight-byte chunks; the probe
    /// asserts the stride is a multiple of 8).
    fn cpy_val(&mut self, d: Value, s: Value) {
        for k in 0..(self.lyt.val_size / 8) as i32 {
            let w = self.fb.ins().load(I64, tf(), s, k * 8);
            self.fb.ins().store(tf(), w, d, k * 8);
        }
    }

    /// Call a `vm::bc::jit` helper; returns the `u8` status if the signature
    /// has one.
    fn hcall(&mut self, h: H, args: &[Value]) -> Option<Value> {
        let inst = self.fb.ins().call(self.hrefs[h as usize], args);
        self.fb.inst_results(inst).first().copied()
    }

    /// The block implementing the op at byte offset `t` — jump targets always
    /// land on op starts, so the dense map is exact.
    fn tgt_blk(&self, t: &BlockTarget) -> Block {
        let BlockTarget::ByteOffset(o) = t else {
            panic!("unresolved BlockTarget in compiled program")
        };
        let j = self.off2idx[o];
        if let Some(fl) = &self.fast_loop {
            if let Some(&fb) = fl.blocks.get(&j) {
                return fb;
            }
            return fl.exit_tramps[&j];
        }
        if let Some(&gb) = self.loop_guards.get(&j) {
            return gb;
        }
        self.blocks[j]
    }

    /// Successor block for fallthrough (`next` op, or `eend` off the end).
    fn next_blk(&self, i: usize) -> Block {
        let j = i + 1;
        if let Some(fl) = &self.fast_loop {
            if j < self.ops.len() {
                if let Some(&fb) = fl.blocks.get(&j) {
                    return fb;
                }
                return fl.exit_tramps[&j];
            }
            return fl.exit_tramps[&usize::MAX];
        }
        if j < self.ops.len() {
            if let Some(&gb) = self.loop_guards.get(&j) {
                return gb;
            }
            self.blocks[j]
        } else {
            self.ex.eend
        }
    }

    /// The op-local shadow-writeback sequence. Branch-free: a dead shadow
    /// (`ok == 0`) means the window is already
    /// authoritative, so the tag/payload stores rewrite the bytes just
    /// loaded — a `select` per field instead of a branch per reg.
    fn flush_seq(&mut self) {
        self.flush_sites += 1;
        let dirty_in = self.dirty_in;
        self.flush_selected(Some(&dirty_in[self.cur_op]));
    }

    /// The unconditional form, kept for shared cold exits whose incoming
    /// control-flow edges carry unlike dirty states.
    fn flush_all_seq(&mut self) {
        self.flush_sites += 1;
        self.flush_selected(None);
    }

    fn flush_all_jump(&mut self, cont: Block) {
        self.flush_all_seq();
        self.fb.ins().jump(cont, &[]);
    }

    /// Emit writeback for a dirty set; `None` is the unconditional form.
    fn flush_selected(&mut self, dirty: Option<&Dirty>) {
        let mut ints: Vec<u32> = self.sh.int.iter().copied().collect();
        ints.sort_unstable();
        let mut floats: Vec<u32> = self.sh.float.iter().copied().collect();
        floats.sort_unstable();
        if let Some(dirty) = dirty {
            ints.retain(|r| dirty.contains(*r));
            floats.retain(|r| dirty.contains(*r));
        }
        if ints.is_empty() && floats.is_empty() {
            return;
        }
        self.flush_entries += ints.len() + floats.len();
        let regs = self.regs();
        let tint = self.tconst(self.lyt.t_int);
        for r in ints {
            let (sv, ok) = self.v.int[&r];
            let okv = self.fb.use_var(ok);
            let v = self.fb.use_var(sv);
            let a = self.vaddr(regs, r);
            let old = self.ld_tag(a);
            let nt = self.fb.ins().select(okv, tint, old);
            self.fb.ins().store(tf(), nt, a, self.lyt.val_tag as i32);
            let oldp = self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32);
            let np = self.fb.ins().select(okv, v, oldp);
            self.fb.ins().store(tf(), np, a, self.lyt.val_pay as i32);
        }
        let tflt = self.tconst(self.lyt.t_float);
        for r in floats {
            let (sv, ok) = self.v.float[&r];
            let okv = self.fb.use_var(ok);
            let v = self.fb.use_var(sv);
            let a = self.vaddr(regs, r);
            let old = self.ld_tag(a);
            let nt = self.fb.ins().select(okv, tflt, old);
            self.fb.ins().store(tf(), nt, a, self.lyt.val_tag as i32);
            let oldp = self.fb.ins().load(F64, tf(), a, self.lyt.val_pay as i32);
            let np = self.fb.ins().select(okv, v, oldp);
            self.fb.ins().store(tf(), np, a, self.lyt.val_pay as i32);
        }
    }

    /// `code.ip = v` through the hoisted cell pointer.
    fn store_ip(&mut self, v: Value) {
        self.fb.ins().store(tf(), v, self.env.ip_p, 0);
    }

    /// `*op_ip = v` through the hoisted cell pointer.
    fn store_opip(&mut self, v: Value) {
        self.fb.ins().store(tf(), v, self.env.opip_p, 0);
    }

    /// `code.ip = next; *op_ip = off` — bcgen's pre-helper/pre-call idiom.
    fn mark_op(&mut self, off: usize, next: usize) {
        let n = self.iconst(next as i64);
        let o = self.iconst(off as i64);
        self.store_ip(n);
        self.store_opip(o);
    }

    /// Route an `RtErr` kind to the `eerr` exit through a tiny trampoline that
    /// just sets `ekind` — `brif` targets can't carry the constant themselves.
    /// The block is created empty and *returned* for use as a `brif` target;
    /// call [`Em::fill_err`] after the current path is terminated (switching
    /// mid-emission from a partially-filled block is illegal).
    fn err_tramp(&mut self) -> Block {
        self.fb.create_block()
    }

    /// Fill a trampoline created by [`Em::err_tramp`]: `ekind = kind; →eerr`.
    /// Switches to `t` (must be called when the current block is terminated).
    fn fill_err(&mut self, t: Block, kind: i64) {
        self.fb.switch_to_block(t);
        let k = self.iconst8(kind);
        self.fb.def_var(self.v.ekind, k);
        self.fb.ins().jump(self.ex.eerr, &[]);
    }

    /// Read `regs[r]` as an i64 — shadow when eligible, else the `ri` helper.
    /// A miss routes to `estep`: `step` runs the op verbatim — the same
    /// outcome bcgen's `bin_cold`/`branch_cold` tail-calls produce.
    fn int_opnd(&mut self, r: u32) -> Value {
        if let Some(&(sv, ok)) = self.v.int.get(&r) {
            let good = self.fb.create_block();
            let okv = self.fb.use_var(ok);
            self.fb.ins().brif(okv, good, &[], self.ex.estep, &[]);
            self.fb.switch_to_block(good);
            self.fb.use_var(sv)
        } else {
            // a float shadow may hold the live value: write it back first,
            // so the tag probe reads `regs[r]` as it is now
            self.val_ptr(r);
            let regs = self.regs();
            self.ld_int(regs, r)
        }
    }

    fn float_opnd(&mut self, r: u32) -> Value {
        if let Some(&(sv, ok)) = self.v.float.get(&r) {
            let good = self.fb.create_block();
            let okv = self.fb.use_var(ok);
            self.fb.ins().brif(okv, good, &[], self.ex.estep, &[]);
            self.fb.switch_to_block(good);
            self.fb.use_var(sv)
        } else {
            // an int-written register read as a float (`acc += 0.5 + i`
            // reads the counter `i` this way): its live value may be in
            // the int shadow, and `regs[r]` stale. Write it back first, so
            // the probe misses on the Int tag and the interpreter promotes
            // the current value (tier_mixed_int_float).
            self.val_ptr(r);
            let regs = self.regs();
            self.ld_float(regs, r)
        }
    }

    /// Scalar write into `dst`: shadow-var update when shadowed, else an
    /// inline `Val` store.
    fn wr_int_dst(&mut self, d: u32, v: Value) {
        // A register can carry both shadows (an int writer and a float
        // reader, as in `acc += 0.5 + i`). Writing one kind makes the other
        // kind's shadow stale: without this, a later float read of `d`
        // returned the float shadow's old value (tier_mixed_int_float).
        if let Some(&(_, fok)) = self.v.float.get(&d) {
            let zero = self.iconst8(0);
            self.fb.def_var(fok, zero);
        }
        if let Some(&(sv, ok)) = self.v.int.get(&d) {
            self.fb.def_var(sv, v);
            let one = self.iconst8(1);
            self.fb.def_var(ok, one);
        } else {
            let regs = self.regs();
            let a = self.vaddr(regs, d);
            self.st_int(a, v);
        }
    }

    fn wr_float_dst(&mut self, d: u32, v: Value) {
        if let Some(&(_, iok)) = self.v.int.get(&d) {
            let zero = self.iconst8(0);
            self.fb.def_var(iok, zero);
        }
        if let Some(&(sv, ok)) = self.v.float.get(&d) {
            self.fb.def_var(sv, v);
            let one = self.iconst8(1);
            self.fb.def_var(ok, one);
        } else {
            let regs = self.regs();
            let a = self.vaddr(regs, d);
            self.st_float(a, v);
        }
    }

    /// Bool write into `dst` — eval dsts are always `W::Dyn` (unshadowed).
    fn wr_bool_dst(&mut self, d: u32, v8: Value) {
        let regs = self.regs();
        let a = self.vaddr(regs, d);
        self.st_bool(a, v8);
    }

    /// A `*const Val` for reg `s`, materializing a live shadow first — after
    /// this `regs[s]` is authoritative for the read.
    fn val_ptr(&mut self, s: u32) -> Value {
        if let Some(&(sv, ok)) = self.v.int.get(&s) {
            let c = self.fb.create_block();
            let m = self.fb.create_block();
            let okv = self.fb.use_var(ok);
            self.fb.ins().brif(okv, m, &[], c, &[]);
            self.fb.switch_to_block(m);
            let regs = self.regs();
            let a = self.vaddr(regs, s);
            let v = self.fb.use_var(sv);
            self.st_int(a, v);
            self.fb.ins().jump(c, &[]);
            self.fb.switch_to_block(c);
        } else if let Some(&(sv, ok)) = self.v.float.get(&s) {
            let c = self.fb.create_block();
            let m = self.fb.create_block();
            let okv = self.fb.use_var(ok);
            self.fb.ins().brif(okv, m, &[], c, &[]);
            self.fb.switch_to_block(m);
            let regs = self.regs();
            let a = self.vaddr(regs, s);
            let v = self.fb.use_var(sv);
            self.st_float(a, v);
            self.fb.ins().jump(c, &[]);
            self.fb.switch_to_block(c);
        }
        let regs = self.regs();
        self.vaddr(regs, s)
    }

    /// Helper-op shape: inline shadow writeback, then stores `code.ip`/
    /// `*op_ip`, calls the `u8` helper, then `1`→`eret` / `0`→fallthrough.
    /// `args` are built by the caller before this runs — the writeback blocks
    /// are all dominated by the current block, so they stay usable.
    fn helper_op(&mut self, i: usize, off: usize, next: usize, h: H, args: &[Value]) {
        self.flush_seq();
        self.mark_op(off, next);
        let k = self.hcall(h, args).unwrap();
        let nb = self.next_blk(i);
        self.fb.ins().brif(k, self.ex.eret, &[], nb, &[]);
    }

    /// Same but the helper returns void — always continues.
    fn helper_op_v(&mut self, i: usize, off: usize, next: usize, h: H, args: &[Value]) {
        self.flush_seq();
        self.mark_op(off, next);
        self.hcall(h, args);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    /// After a helper wrote `regs[r]` behind the shadow's back (a container
    /// read's slow path), re-derive the `DynCheck` `(sv, ok)` pair from the
    /// authoritative slot — `ok` tracks the loaded tag exactly like the
    /// inline `read_elem` refresh.
    fn refresh_shadow(&mut self, r: u32) {
        if !self.v.int.contains_key(&r) && !self.v.float.contains_key(&r) {
            return;
        }
        let regs = self.regs();
        let a = self.vaddr(regs, r);
        let t = self.ld_tag(a);
        if let Some(&(sv, ok)) = self.v.int.get(&r) {
            let want = self.tconst(self.lyt.t_int);
            let k = self.fb.ins().icmp(IntCC::Equal, t, want);
            let pv = self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32);
            self.fb.def_var(sv, pv);
            self.fb.def_var(ok, k);
        }
        if let Some(&(sv, ok)) = self.v.float.get(&r) {
            let want = self.tconst(self.lyt.t_float);
            let k = self.fb.ins().icmp(IntCC::Equal, t, want);
            let pv = self.fb.ins().load(F64, tf(), a, self.lyt.val_pay as i32);
            self.fb.def_var(sv, pv);
            self.fb.def_var(ok, k);
        }
    }

    /// `helper_op` + a post-call [`Em::refresh_shadow`] on `dst` — every
    /// `GetIndex`/`GetField` helper invocation (slow tails AND `Option`-kind
    /// ops) must go through this so a `DynCheck`-shadowed dst stays coherent.
    fn helper_op_read(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        h: H,
        args: &[Value],
        dst: Reg,
    ) {
        self.flush_seq();
        self.mark_op(off, next);
        let k = self.hcall(h, args).unwrap();
        let post = self.fb.create_block();
        self.fb.ins().brif(k, self.ex.eret, &[], post, &[]);
        self.fb.switch_to_block(post);
        self.refresh_shadow(dst.index() as u32);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
    }

    /// A `u32` register-index list (call args / field regs / captures) spilled
    /// to a stack slot; returns the slot address for the helper.
    fn reg_list_slot(&mut self, regs_idx: &[Reg]) -> Value {
        let size = (regs_idx.len().max(1) * 4) as u32;
        let slot = self.fb.create_sized_stack_slot(StackSlotData::new(
            StackSlotKind::ExplicitSlot,
            size,
            3,
        ));
        for (j, r) in regs_idx.iter().enumerate() {
            let v = self.iconst32(r.index() as i64);
            self.fb.ins().stack_store(I64, v, slot, (j * 4) as i32);
        }
        self.fb.ins().stack_addr(I64, slot, 0)
    }

    /// `if frames.len() == 1 { flush }` before producing `Flow::Return` —
    /// the host reads the root frame's regs after `run()`. Continues in
    /// `cont` either way.
    fn root_flush(&mut self, cont: Block) {
        let flen = self.frames_len();
        let one = self.iconst(1);
        let is_root = self.fb.ins().icmp(IntCC::Equal, flen, one);
        let ft = self.fb.create_block();
        self.fb.ins().brif(is_root, ft, &[], cont, &[]);
        self.fb.switch_to_block(ft);
        self.flush_all_jump(cont);
    }

    /// `StepAt`-backed whole-op fallback: nothing is stored here — `estep`
    /// itself writes `code.ip`/`*op_ip` from `cur_ip` and runs `step`.
    fn estep(&mut self) {
        self.fb.ins().jump(self.ex.estep, &[]);
    }

    // ---- batched quota (`bcn`) plumbing — bcgen's settle!/gexit!/gateq! ----

    /// `spent = bcn0 - bcn; bcn0 = bcn; *fuel -= spent; ops_left -= spent`.
    /// Idempotent (a second settle charges 0), so exits can run it
    /// unconditionally. Returns the post-settle `(fuel, ops_left)` values.
    fn settle_seq(&mut self) -> (Value, Value) {
        let b0 = self.fb.use_var(self.v.bcn0);
        let b = self.fb.use_var(self.v.bcn);
        let spent = self.fb.ins().isub(b0, b);
        self.fb.def_var(self.v.bcn0, b);
        let f = self.fb.ins().load(I64, tf(), self.env.fuel_p, 0);
        let f2 = self.fb.ins().isub(f, spent);
        self.fb.ins().store(tf(), f2, self.env.fuel_p, 0);
        let ol = self.fb.ins().load(I64, tf(), self.env.opsleft_p, 0);
        let ol2 = self.fb.ins().isub(ol, spent);
        self.fb.ins().store(tf(), ol2, self.env.opsleft_p, 0);
        if self.count_native {
            let c = self.fb.ins().load(I64, tf(), self.env.tier_counts, 0);
            let c2 = self.fb.ins().iadd(c, spent);
            self.fb.ins().store(tf(), c2, self.env.tier_counts, 0);
        }
        (f2, ol2)
    }

    /// `bcn = min(*fuel, ops_left); bcn0 = bcn` — armed at entry and re-armed
    /// wherever quota was spent outside our count (an inlined callee draws
    /// from the same counters through its own `bcn`).
    fn rearm_seq(&mut self) {
        let f = self.fb.ins().load(I64, tf(), self.env.fuel_p, 0);
        let ol = self.fb.ins().load(I64, tf(), self.env.opsleft_p, 0);
        let m = self.fb.ins().umin(f, ol);
        self.fb.def_var(self.v.bcn, m);
        self.fb.def_var(self.v.bcn0, m);
    }

    /// Quota gate for a run head of length `k >= 1`: `paused` is only loaded
    /// when the static fallthrough predecessor can run foreign code
    /// (`may_pause`). For `k == 1`, `bcn == 0` jumps to the shared cold
    /// `ex.egate`; for `k > 1`, `bcn < k` routes to `ex.estep_g` so the last
    /// `< k` ops step one-by-one through the interpreter with bit-exact
    /// `fuel`/`ops_left` stopping, while the fast path (`bcn >= k`) executes all
    /// `k` ops straight-line with zero intermediate quota branches.
    fn gate_head(&mut self, i: usize, off: usize, k: usize) {
        let o = self.iconst(off as i64);
        self.fb.def_var(self.v.cur_ip, o);
        if i > 0 && may_pause(&self.ops[i - 1].1) {
            let p = self.fb.ins().load(I8, tf(), self.env.paused_p, 0);
            let g = self.fb.create_block();
            self.fb.ins().brif(p, self.ex.egate, &[], g, &[]);
            self.fb.switch_to_block(g);
        }
        let cont = self.fb.create_block();
        let bcnv = self.fb.use_var(self.v.bcn);
        if k <= 1 {
            let z = self.iconst(0);
            let bz = self.fb.ins().icmp(IntCC::Equal, bcnv, z);
            self.fb.ins().brif(bz, self.ex.egate, &[], cont, &[]);
        } else {
            let kc = self.iconst(k as i64);
            let short = self.fb.ins().icmp(IntCC::UnsignedLessThan, bcnv, kc);
            self.fb.ins().brif(short, self.ex.estep_g, &[], cont, &[]);
        }
        self.fb.switch_to_block(cont);
        let cur = self.fb.use_var(self.v.bcn);
        let b1 = self.fb.ins().iadd_imm_s(cur, -1);
        self.fb.def_var(self.v.bcn, b1);
    }

    /// Fill the shared cold gate block `ex.egate` once per function: settle,
    /// then `paused || fuel == 0` → `enext`, `ops_left == 0` → `eoof`, else
    /// re-arm and resume via `dispatch`.
    fn fill_shared_gate(&mut self) {
        self.fb.switch_to_block(self.ex.egate);
        let (f, ol) = self.settle_seq();
        let p = self.fb.ins().load(I8, tf(), self.env.paused_p, 0);
        let z = self.iconst(0);
        let fz = self.fb.ins().icmp(IntCC::Equal, f, z);
        let nx = self.fb.ins().bor(p, fz);
        let t2 = self.fb.create_block();
        self.fb.set_cold_block(t2);
        self.fb.ins().brif(nx, self.ex.enext, &[], t2, &[]);
        self.fb.switch_to_block(t2);
        let oz = self.fb.ins().icmp(IntCC::Equal, ol, z);
        let t3 = self.fb.create_block();
        self.fb.set_cold_block(t3);
        self.fb.ins().brif(oz, self.ex.eoof, &[], t3, &[]);
        self.fb.switch_to_block(t3);
        self.rearm_seq();
        let ip = self.fb.use_var(self.v.cur_ip);
        self.store_ip(ip);
        self.fb.ins().jump(self.ex.dispatch, &[]);
    }
}

/// Ops that end a straight-line quota run: branches, terminators, and foreign/callee
/// ops (`may_pause`).
fn ends_quota_run(op: &Op) -> bool {
    !falls_through(op) || !op.targets().is_empty() || may_pause(op)
}

/// Partition `ops` into straight-line quota runs. Returns a vector parallel to
/// `ops`: `run_len[i] > 0` marks a run head covering `i..i + run_len[i]`, and
/// `run_len[j] == 0` marks an interior op whose quota was already proven by its
/// run head.
pub(crate) fn compute_quota_runs(
    ops: &[(usize, Op)],
    off2idx: &HashMap<usize, usize>,
) -> Vec<usize> {
    let n = ops.len();
    if n == 0 {
        return Vec::new();
    }
    let mut is_head = vec![false; n];
    is_head[0] = true;
    for (i, (_, op)) in ops.iter().enumerate() {
        for target in op.targets() {
            if let BlockTarget::ByteOffset(off) = target
                && let Some(&j) = off2idx.get(&off)
            {
                is_head[j] = true;
            }
        }
        if ends_quota_run(op) && i + 1 < n {
            is_head[i + 1] = true;
        }
    }
    let mut run_len = vec![0usize; n];
    let mut i = 0;
    while i < n {
        debug_assert!(is_head[i]);
        let mut end = i + 1;
        while end < n && !is_head[end] {
            end += 1;
        }
        run_len[i] = end - i;
        i = end;
    }
    run_len
}

/// bcgen's `may_pause`, verbatim: the `paused` flag can only change inside an
/// op that runs foreign code — `bin`/`unary` can reach registered instance-op
/// impls, and `Call*`/`CallNative` run natives and callee bodies (whose own
/// gates propagate a pause as `Flow::Next`). An op gates on `paused` iff its
/// static fallthrough predecessor is one of these.
fn may_pause(op: &Op) -> bool {
    matches!(
        op,
        Op::Bin { .. }
            | Op::Unary { .. }
            | Op::Call { .. }
            | Op::CallDirect { .. }
            | Op::CallNative { .. }
            | Op::CallPact { .. }
            | Op::BulkEval { .. }
    )
}

#[allow(dead_code)]
fn tgt(t: &BlockTarget) -> usize {
    let BlockTarget::ByteOffset(o) = t else {
        panic!("unresolved BlockTarget in compiled program")
    };
    *o
}

/// `compile::Program::ops` over the pieces the Vm keeps — the tier compiler
/// never holds a `Program`, just the chunk table and the byte stream.
/// (Inherits the original's shape: the decoder owns a copy of the bytes.)
pub(crate) fn decode_ops(
    chunks: &IdVec<BodyId, Chunk>,
    bytes: &[u8],
    body: BodyId,
) -> Vec<(usize, Op)> {
    let chunk = &chunks[body];
    let end = chunks
        .iter()
        .map(|(_, c)| c.offset)
        .filter(|o| *o > chunk.offset)
        .min()
        .unwrap_or(bytes.len());
    let mut decoder = vm::bc::Decoder {
        bytes: bytes.to_vec(),
        ip: chunk.offset,
    };
    let mut out = Vec::new();
    while decoder.ip < end {
        let offset = decoder.ip;
        out.push((offset, Op::decode(&mut decoder)));
    }
    out
}

/// Static emission facts the tier report carries back to the controller.
pub(crate) struct EmitShape {
    pub(crate) chunk_ops: usize,
    pub(crate) shadow_ints: usize,
    pub(crate) shadow_floats: usize,
    pub(crate) flush_sites: usize,
    pub(crate) flush_entries: usize,
}

/// Find `ops[i]` indices where `Op::DivFloat { dst: fd, .. }` is followed
/// straight-line (`run_len[i + 1] == 0`) by `Op::ToInt { src: fd, .. }` and
/// `fd` is never referenced anywhere else in `ops` (so skipping the intermediate
/// float write on the fast exact-integer path is unobservable).
fn find_div_to_int_pairs(ops: &[(usize, Op)], run_len: &[usize]) -> HashSet<usize> {
    let mut out = HashSet::new();
    let mut use_counts: HashMap<u32, usize> = HashMap::new();
    for (_, op) in ops {
        let mut saw_dynamic = false;
        let mut bump = |r: Reg| {
            *use_counts.entry(r.index() as u32).or_default() += 1;
        };
        match op {
            Op::Move { src, .. }
            | Op::JumpIf { cond: src, .. }
            | Op::Return { val: src }
            | Op::Raise { val: src }
            | Op::StoreEntry { src, .. }
            | Op::AddIntImm { left: src, .. }
            | Op::SubIntImm { left: src, .. }
            | Op::MultIntImm { left: src, .. }
            | Op::ModIntImm { left: src, .. }
            | Op::IntLtImm { left: src, .. }
            | Op::IntLeImm { left: src, .. }
            | Op::IntGtImm { left: src, .. }
            | Op::IntGeImm { left: src, .. }
            | Op::IntEqImm { left: src, .. }
            | Op::IntNeImm { left: src, .. }
            | Op::AddFloatImm { left: src, .. }
            | Op::SubFloatImm { left: src, .. }
            | Op::MultFloatImm { left: src, .. }
            | Op::ModFloatImm { left: src, .. }
            | Op::FloatLtImm { left: src, .. }
            | Op::FloatLeImm { left: src, .. }
            | Op::FloatGtImm { left: src, .. }
            | Op::FloatGeImm { left: src, .. }
            | Op::FloatEqImm { left: src, .. }
            | Op::FloatNeImm { left: src, .. }
            | Op::BIntLtImm { left: src, .. }
            | Op::BIntLeImm { left: src, .. }
            | Op::BIntGtImm { left: src, .. }
            | Op::BIntGeImm { left: src, .. }
            | Op::BIntEqImm { left: src, .. }
            | Op::BIntNeImm { left: src, .. }
            | Op::BFloatLtImm { left: src, .. }
            | Op::BFloatLeImm { left: src, .. }
            | Op::BFloatGtImm { left: src, .. }
            | Op::BFloatGeImm { left: src, .. }
            | Op::BFloatEqImm { left: src, .. }
            | Op::BFloatNeImm { left: src, .. }
            | Op::ToFloat { src, .. }
            | Op::ToInt { src, .. }
            | Op::Sqrt { src, .. }
            | Op::Len { src, .. }
            | Op::GetField { src, .. }
            | Op::IsInstance { src, .. }
            | Op::IsRaised { src, .. }
            | Op::UnwrapRaised { src, .. }
            | Op::Unwrap { src, .. }
            | Op::UnwrapUnit { src, .. }
            | Op::Unary { src, .. } => bump(*src),
            Op::ForNext { idx: a, bound: b, .. }
            | Op::BoolEq { left: a, right: b, .. }
            | Op::BoolNe { left: a, right: b, .. }
            | Op::AddInt { left: a, right: b, .. }
            | Op::SubInt { left: a, right: b, .. }
            | Op::MultInt { left: a, right: b, .. }
            | Op::ModInt { left: a, right: b, .. }
            | Op::IntLt { left: a, right: b, .. }
            | Op::IntLe { left: a, right: b, .. }
            | Op::IntGt { left: a, right: b, .. }
            | Op::IntGe { left: a, right: b, .. }
            | Op::IntEq { left: a, right: b, .. }
            | Op::IntNe { left: a, right: b, .. }
            | Op::AddFloat { left: a, right: b, .. }
            | Op::SubFloat { left: a, right: b, .. }
            | Op::MultFloat { left: a, right: b, .. }
            | Op::DivFloat { left: a, right: b, .. }
            | Op::FloatLt { left: a, right: b, .. }
            | Op::FloatLe { left: a, right: b, .. }
            | Op::FloatGt { left: a, right: b, .. }
            | Op::FloatGe { left: a, right: b, .. }
            | Op::FloatEq { left: a, right: b, .. }
            | Op::FloatNe { left: a, right: b, .. }
            | Op::StrEq { left: a, right: b, .. }
            | Op::StrNe { left: a, right: b, .. }
            | Op::BIntLt { left: a, right: b, .. }
            | Op::BIntLe { left: a, right: b, .. }
            | Op::BIntGt { left: a, right: b, .. }
            | Op::BIntGe { left: a, right: b, .. }
            | Op::BIntEq { left: a, right: b, .. }
            | Op::BIntNe { left: a, right: b, .. }
            | Op::BFloatLt { left: a, right: b, .. }
            | Op::BFloatLe { left: a, right: b, .. }
            | Op::BFloatGt { left: a, right: b, .. }
            | Op::BFloatGe { left: a, right: b, .. }
            | Op::BFloatEq { left: a, right: b, .. }
            | Op::BFloatNe { left: a, right: b, .. }
            | Op::Push { array: a, value: b }
            | Op::Insert { dict: a, value: b, .. }
            | Op::GetIndex { set: a, index: b, .. }
            | Op::SetField { receiver: a, value: b, .. }
            | Op::In { needle: a, haystack: b, .. }
            | Op::Bin { left: a, right: b, .. } => {
                bump(*a);
                bump(*b);
            }
            Op::SetIndex { set, index, value } => {
                bump(*set);
                bump(*index);
                bump(*value);
            }
            Op::NewInstance { fields: list, .. }
            | Op::NewClosure { captures: list, .. }
            | Op::CallNative { args: list, .. }
            | Op::CallDirect { args: list, .. } => {
                for r in list {
                    bump(*r);
                }
            }
            Op::Call { callee, args, .. } => {
                bump(*callee);
                for r in args {
                    bump(*r);
                }
            }
            Op::Format { .. }
            | Op::Switch { .. }
            | Op::CallPact { .. }
            | Op::BulkEval { .. } => {
                saw_dynamic = true;
            }
            Op::Jump { .. }
            | Op::Panic {}
            | Op::TraceEdge { .. }
            | Op::Shadow { .. }
            | Op::EnterRegion {}
            | Op::ExitRegion {}
            | Op::LoadConst { .. }
            | Op::LoadBody { .. }
            | Op::LoadEntry { .. }
            | Op::NewArray { .. }
            | Op::NewDict { .. } => {}
        }
        if saw_dynamic {
            return out;
        }
    }
    for i in 0..ops.len().saturating_sub(1) {
        if run_len[i + 1] != 0 {
            continue;
        }
        if let (
            Op::DivFloat { dst: fd, .. },
            Op::ToInt { src, .. },
        ) = (&ops[i].1, &ops[i + 1].1)
            && fd == src
            && use_counts.get(&(fd.index() as u32)).copied().unwrap_or(0) == 1
        {
            out.insert(i);
        }
    }
    out
}

/// Compile `chunks[body]` into `ctx.func` and define it as `own_id`.
///
/// `direct` is the set of `CallDirect` targets the inline fast path may
/// call as a native `call` — whole-program compiles pass every body, a
/// single-chunk tier compile passes only the chunk itself (the others are
/// not in its module); targets outside the set take the `mj_call_body`
/// megashim, which enters them through the live body table carried by
/// `BodyEnv` or — zero there, a callee not yet compiled — returns
/// `Flow::Call` for the driver. Same semantics either way.
#[allow(clippy::too_many_arguments)]
pub(crate) fn emit_body(
    module: &mut JITModule,
    chunks: &IdVec<BodyId, Chunk>,
    bytes: &[u8],
    body: usize,
    body_sig: &Signature,
    helper_ids: &[FuncId],
    own_id: FuncId,
    direct: &HashMap<u32, FuncId>,
    lyt: &Layout,
    fbc: &mut FunctionBuilderContext,
    ctx: &mut Context,
    count_native: bool,
    shadow_cap: Option<usize>,
) -> ModuleResult<EmitShape> {
    let body_id = compile::BodyId::from(body as u32);
    let ops = decode_ops(chunks, bytes, body_id);
    let chunk = &chunks[body_id];
    let chunk_off = chunk.offset;
    // this chunk's byte span ends where the next chunk's stream begins
    let end = chunks
        .iter()
        .map(|(_, c)| c.offset)
        .filter(|o| *o > chunk_off)
        .min()
        .unwrap_or(bytes.len());
    let span = end - chunk_off;
    let mut sh = analyze(&ops, chunk.regs as u32);
    cap_shadows(&mut sh, shadow_cap);
    let dirty_in = dirty_analysis(&ops, &sh);
    let off2idx: HashMap<usize, usize> =
        ops.iter().enumerate().map(|(i, (o, _))| (*o, i)).collect();
    let run_len = compute_quota_runs(&ops, &off2idx);
    let single_use_div_to_int = find_div_to_int_pairs(&ops, &run_len);
    let pure_loops = find_pure_loops(&ops, &off2idx, &single_use_div_to_int, &sh);

    // ip2idx blob: dense run-head index per byte of this chunk's span, MAX
    // elsewhere (including interior ops of coalesced runs, which step through
    // `edef`/`estep_g` on mid-run OSR or low-fuel boundary entry).
    let mut head_ops: Vec<usize> = Vec::new();
    let map_data = {
        let mut map = vec![u32::MAX; span.max(1)];
        for (i, (off, _)) in ops.iter().enumerate() {
            if run_len[i] > 0 {
                let dense = head_ops.len() as u32;
                head_ops.push(i);
                map[off - chunk_off] = dense;
            }
        }
        let bytes: Vec<u8> = map.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let id = module.declare_anonymous_data(false, false)?;
        let mut dd = DataDescription::new();
        dd.define(bytes.into());
        module.define_data(id, &dd)?;
        id
    };
    // A tier body normally receives the live counter vector through
    // `BodyEnv`. The ABI also permits null there (no tier controller), so
    // the counter update needs a harmless sink rather than a null store.
    let count_sink = if count_native {
        let id = module.declare_anonymous_data(true, false)?;
        let mut dd = DataDescription::new();
        dd.define(vec![0u8; 8].into());
        dd.set_align(8);
        module.define_data(id, &dd)?;
        Some(id)
    } else {
        None
    };

    module.clear_context(ctx);
    ctx.func.signature = body_sig.clone();

    let hrefs: Vec<FuncRef> = helper_ids
        .iter()
        .map(|id| module.declare_func_in_func(*id, &mut ctx.func))
        .collect();
    let map_gv = module.declare_data_in_func(map_data, &mut ctx.func);
    let count_sink_gv = count_sink.map(|id| module.declare_data_in_func(id, &mut ctx.func));
    // `CallDirect`'s inline fast path calls the callee's native body directly —
    // one FuncRef per distinct target the caller said is in this module.
    let call_refs: HashMap<u32, FuncRef> = ops
        .iter()
        .filter_map(|(_, op)| match op {
            Op::CallDirect { body, .. } => Some(*body),
            _ => None,
        })
        .collect::<HashSet<_>>()
        .into_iter()
        .filter_map(|b| {
            direct.get(&(b.index() as u32)).map(|id| {
                (
                    b.index() as u32,
                    module.declare_func_in_func(*id, &mut ctx.func),
                )
            })
        })
        .collect();

    let mut fb = FunctionBuilder::new(&mut ctx.func, fbc);
    let body_sigref = fb.func.import_signature(body_sig.clone());

    // ---- vars ----
    let v_regs = fb.declare_var(I64);
    let v_cur_ip = fb.declare_var(I64);
    let v_ekind = fb.declare_var(I8);
    let v_bcn = fb.declare_var(I64);
    let v_bcn0 = fb.declare_var(I64);
    let mut int_vars = HashMap::new();
    let mut float_vars = HashMap::new();
    for &r in &sh.int {
        int_vars.insert(r, (fb.declare_var(I64), fb.declare_var(I8)));
    }
    for &r in &sh.float {
        float_vars.insert(r, (fb.declare_var(F64), fb.declare_var(I8)));
    }

    // ---- blocks ----
    let entry = fb.create_block();
    let dispatch = fb.create_block();
    let edef = fb.create_block();
    let enext = fb.create_block();
    let eoof = fb.create_block();
    let estep = fb.create_block();
    let estep_g = fb.create_block();
    let egate = fb.create_block();
    let eerr = fb.create_block();
    let eret = fb.create_block();
    let eend = fb.create_block();
    fb.set_cold_block(edef);
    fb.set_cold_block(estep);
    fb.set_cold_block(estep_g);
    fb.set_cold_block(egate);
    fb.set_cold_block(eerr);
    fb.set_cold_block(eoof);
    let blocks: Vec<Block> = ops.iter().map(|_| fb.create_block()).collect();

    // ---- entry ----
    fb.append_block_params_for_function_params(entry);
    fb.switch_to_block(entry);
    let p: Vec<Value> = fb.block_params(entry).to_vec();
    let env_p = p[0];
    // `BodyEnv` is `#[repr(C)]` with pointer-width fields — each load pulls
    // the word the env carries for what used to be a flat param. `offset_of!`
    // makes a field reorder a different immediate, never silent breakage.
    macro_rules! envf {
        ($f:ident) => {
            fb.ins().load(
                I64,
                tf(),
                env_p,
                std::mem::offset_of!(BodyEnv<'_>, $f) as i32,
            )
        };
    }
    let env = Env {
        env: env_p,
        thread: envf!(thread),
        code: envf!(code),
        ctx0: envf!(mutation),
        ctx1: envf!(state),
        strs: envf!(strs),
        fuel_p: envf!(fuel),
        opip_p: envf!(op_ip),
        out: envf!(out),
        paused_p: Value::from_u32(0),
        opsleft_p: Value::from_u32(0),
        ip_p: Value::from_u32(0),
        base: Value::from_u32(0),
        nregs: Value::from_u32(0),
        bodies_tbl: envf!(bodies),
        tier_counts: envf!(tier_native_counts),
    };
    let loop_guards: HashMap<usize, Block> = pure_loops
        .iter()
        .map(|pl| (pl.header, fb.create_block()))
        .collect();
    let mut em = Em {
        fb,
        hrefs,
        env,
        v: Vs {
            regs: v_regs,
            cur_ip: v_cur_ip,
            ekind: v_ekind,
            bcn: v_bcn,
            bcn0: v_bcn0,
            int: int_vars,
            float: float_vars,
        },
        ex: Ex {
            dispatch,
            edef,
            enext,
            eoof,
            estep,
            estep_g,
            egate,
            eerr,
            eret,
            eend,
        },
        sh: &sh,
        ops: &ops,
        lyt: *lyt,
        chunks,
        call_refs,
        body_sigref,
        blocks,
        off2idx,
        slot_i: StackSlot::from_u32(0),
        slot_f: StackSlot::from_u32(0),
        slot_b: StackSlot::from_u32(0),
        slot_c: StackSlot::from_u32(0),
        count_native,
        flush_sites: 0,
        flush_entries: 0,
        dirty_in: &dirty_in,
        cur_op: 0,
        run_len: &run_len,
        body_id,
        last_bool: None,
        single_use_div_to_int,
        loop_guards,
        fast_loop: None,
    };
    let mk_slot = |fb: &mut FunctionBuilder, size: u32| {
        fb.create_sized_stack_slot(StackSlotData::new(StackSlotKind::ExplicitSlot, size, 3))
    };
    em.slot_i = mk_slot(&mut em.fb, 8);
    em.slot_f = mk_slot(&mut em.fb, 8);
    em.slot_b = mk_slot(&mut em.fb, 8);
    em.slot_c = mk_slot(&mut em.fb, 24);

    // hoist environment pointers — `&state.paused` is one add off `Ctx`'s
    // second word now that `State`'s layout is probed; everything else —
    // `&code.ip`, `&thread.ops_left`, the top frame's `base`, the `regs`
    // buffer — is a handful of loads over the probed layout. `nregs` is the
    // chunk's own `regs` field: a compile-time constant.
    let paused_p = em.fb.ins().iadd_imm_s(em.env.ctx1, lyt.state_paused as i64);
    let opsleft_p = em
        .fb
        .ins()
        .iadd_imm_s(em.env.thread, lyt.ops_left_off as i64);
    let ip_p = em.fb.ins().iadd_imm_s(em.env.code, lyt.code_ip as i64);
    // `thread.frames.last().unwrap().base`
    let fptr = em.fb.ins().load(
        I64,
        tf(),
        em.env.thread,
        (lyt.frames_off + lyt.vec_ptr) as i32,
    );
    let flen = em.fb.ins().load(
        I64,
        tf(),
        em.env.thread,
        (lyt.frames_off + lyt.vec_len) as i32,
    );
    let fm1 = em.fb.ins().iadd_imm_s(flen, -1);
    let foff = em.fb.ins().imul_imm_s(fm1, lyt.frame_size as i64);
    let faddr = em.fb.ins().iadd(fptr, foff);
    let base = em.fb.ins().load(I64, tf(), faddr, lyt.frame_base as i32);
    // `thread.regs.as_mut_ptr()`
    let rp = em.fb.ins().load(
        I64,
        tf(),
        em.env.thread,
        (lyt.regs_off + lyt.vec_ptr) as i32,
    );
    let boff = em.fb.ins().imul_imm_s(base, lyt.val_size as i64);
    let regs0 = em.fb.ins().iadd(rp, boff);
    let nregs = em.iconst(chunk.regs as i64);
    let map_addr = em.fb.ins().symbol_value(I64, map_gv);
    em.env.paused_p = paused_p;
    em.env.opsleft_p = opsleft_p;
    em.env.ip_p = ip_p;
    em.env.base = base;
    em.env.nregs = nregs;
    if count_native {
        let raw = em.env.tier_counts;
        let z = em.iconst(0);
        let isnull = em.fb.ins().icmp(IntCC::Equal, raw, z);
        let sink = em.fb.ins().symbol_value(I64, count_sink_gv.unwrap());
        let indexed = em.fb.ins().iadd_imm_s(raw, (body * 8) as i64);
        em.env.tier_counts = em.fb.ins().select(isnull, sink, indexed);
    }
    em.fb.def_var(v_regs, regs0);
    let z64 = em.iconst(0);
    em.fb.def_var(v_cur_ip, z64);
    let z8 = em.iconst8(0);
    em.fb.def_var(v_ekind, z8);
    // arm the batched quota: `bcn = min(*fuel, ops_left)` (bcgen's entry arm).
    // The driver already checked paused/fuel/ops_left before invoking the
    // body, so bcn >= 1 here.
    em.rearm_seq();

    // shadow init: `(v, ok) = match regs[r] { Int(v) => (v, true), _ => (0,false) }`
    em.reload_shadows(regs0);
    em.fb.ins().jump(dispatch, &[]);

    // ---- dispatch: code.ip → dense index → op block ----
    em.fb.switch_to_block(dispatch);
    if ops.is_empty() {
        em.fb.ins().jump(edef, &[]);
        em.fb.switch_to_block(edef);
        em.fb.def_var(v_cur_ip, z64);
        em.fb.ins().jump(estep_g, &[]);
    } else {
        let ip = em.fb.ins().load(I64, tf(), ip_p, 0);
        let rel = em.fb.ins().iadd_imm_s(ip, -(chunk_off as i64));
        let spanc = em.iconst(span as i64);
        let inb = em.fb.ins().icmp(IntCC::UnsignedLessThan, rel, spanc);
        let l_ok = em.fb.create_block();
        em.fb.ins().brif(inb, l_ok, &[], edef, &[]);
        em.fb.switch_to_block(l_ok);
        let sh2 = em.fb.ins().ishl_imm_s(rel, 2);
        let adr = em.fb.ins().iadd(map_addr, sh2);
        let idx = em.fb.ins().load(I32, tf().with_readonly(), adr, 0);
        let neg1 = em.iconst32(-1);
        let bad = em.fb.ins().icmp(IntCC::Equal, idx, neg1);
        let tbl_blk = em.fb.create_block();
        em.fb.ins().brif(bad, edef, &[], tbl_blk, &[]);
        em.fb.switch_to_block(tbl_blk);
        let def_bc = em.fb.func.dfg.block_call(edef, &[]);
        let calls: Vec<_> = head_ops
            .iter()
            .map(|&i| em.fb.func.dfg.block_call(em.blocks[i], &[]))
            .collect();
        let table = em.fb.create_jump_table(JumpTableData::new(def_bc, &calls));
        em.fb.ins().br_table(idx, table);
        // `edef` needs the raw ip for the step fallback
        em.fb.switch_to_block(edef);
        em.fb.def_var(v_cur_ip, ip);
        em.fb.ins().jump(estep_g, &[]);
    }

    // ---- shared exits ----
    // `estep_g` — the quota gate for `edef`/`eend`: `run_dispatch` runs its
    // paused/fuel/ops_left checks and charges one op even for a garbage
    // decode, so the fallback entry gates `bcn` exactly like an op would
    // (`gatep` — the stepped op before a re-dispatch can be anything).
    em.fb.switch_to_block(estep_g);
    let g_cont = em.fb.create_block();
    let pv = em.fb.ins().load(I8, tf(), em.env.paused_p, 0);
    em.fb.ins().brif(pv, em.ex.egate, &[], g_cont, &[]);
    em.fb.switch_to_block(g_cont);
    let g2 = em.fb.create_block();
    let bcnv = em.fb.use_var(v_bcn);
    let g0 = em.iconst(0);
    let bz = em.fb.ins().icmp(IntCC::Equal, bcnv, g0);
    em.fb.ins().brif(bz, em.ex.egate, &[], g2, &[]);
    em.fb.switch_to_block(g2);
    let cur = em.fb.use_var(v_bcn);
    let b1 = em.fb.ins().iadd_imm_s(cur, -1);
    em.fb.def_var(v_bcn, b1);
    em.fb.ins().jump(estep, &[]);
    em.fill_shared_gate();

    em.fb.switch_to_block(enext);
    em.settle_seq();
    em.flush_all_seq();
    let ip = em.fb.use_var(v_cur_ip);
    em.store_ip(ip);
    let br = em.iconst(BODYRET_NEXT as i64);
    em.fb.ins().return_(&[br]);

    em.fb.switch_to_block(eoof);
    em.settle_seq();
    em.flush_all_seq();
    let ip = em.fb.use_var(v_cur_ip);
    em.store_opip(ip);
    let br = em.iconst((BODYRET_ERR_BASE + ERR_OOF as u64) as i64);
    em.fb.ins().return_(&[br]);

    em.fb.switch_to_block(estep);
    em.settle_seq();
    em.flush_all_seq();
    let ip = em.fb.use_var(v_cur_ip);
    em.store_ip(ip);
    em.store_opip(ip);
    let regs = em.regs();
    let k = em
        .hcall(
            H::StepAt,
            &[
                em.env.thread,
                regs,
                em.env.nregs,
                em.env.code,
                em.env.ctx0,
                em.env.ctx1,
                em.env.strs,
                em.env.out,
            ],
        )
        .unwrap();
    // The interpreter just ran the op on `regs`; every scalar shadow must be
    // re-read from there before native code resumes, or the op's result is
    // lost to the shadow's older value (tier_mixed_int_float: `acc += 0.5 +
    // i` froze `acc` at its value when the loop tiered up).
    let resume = em.fb.create_block();
    em.fb.ins().brif(k, eret, &[], resume, &[]);
    em.fb.switch_to_block(resume);
    let regs_now = em.regs();
    em.reload_shadows(regs_now);
    em.fb.ins().jump(dispatch, &[]);

    em.fb.switch_to_block(eerr);
    em.settle_seq();
    em.flush_all_seq();
    let ip = em.fb.use_var(v_cur_ip);
    em.store_opip(ip);
    let kk = em.fb.use_var(v_ekind);
    let kk64 = em.fb.ins().uextend(I64, kk);
    let br = em.fb.ins().iadd_imm_s(kk64, BODYRET_ERR_BASE as i64);
    em.fb.ins().return_(&[br]);

    em.fb.switch_to_block(eret);
    em.settle_seq();
    let br = em.iconst(BODYRET_MEMORY as i64);
    em.fb.ins().return_(&[br]);

    em.fb.switch_to_block(eend);
    let max = em.iconst(-1); // usize::MAX — garbage decode, same as bcgen's `_ =>`
    em.fb.def_var(v_cur_ip, max);
    em.fb.ins().jump(estep_g, &[]);

    // ---- op blocks ----
    for (i, (off, op)) in ops.iter().enumerate() {
        let next = ops.get(i + 1).map(|(o, _)| *o).unwrap_or(usize::MAX);
        em.emit_op(i, *off, next, op);
    }

    // ---- versioned pure inner loops (bcheck + hoisted ArrayStore + shared udiv) ----
    for pl in &pure_loops {
        em.emit_pure_loop(pl);
    }

    let (flush_sites, flush_entries) = (em.flush_sites, em.flush_entries);
    em.fb.seal_all_blocks();
    let fe_cfg = module.isa().frontend_config();
    em.fb.finalize(fe_cfg);
    let info = EmitShape {
        chunk_ops: ops.len(),
        shadow_ints: sh.int.len(),
        shadow_floats: sh.float.len(),
        flush_sites,
        flush_entries,
    };
    module.define_function(own_id, ctx).map_err(|e| {
        // surface verifier details — `ModuleError`'s Display hides them
        if let cranelift_module::ModuleError::Compilation(
            cranelift_codegen::CodegenError::Verifier(errs),
        ) = &e
        {
            eprintln!(
                "verifier errors in body {body}:\n{errs}\n{}",
                ctx.func.display()
            );
        }
        e
    })?;
    Ok(info)
}

impl Em<'_> {
    /// One op block: run heads gate `bcn` once for their whole straight-line
    /// run (routing cold/low-quota exits to the shared `egate`/`estep_g`);
    /// interior ops skip the quota branch and only update `cur_ip` and `bcn`.
    fn emit_op(&mut self, i: usize, off: usize, next: usize, op: &Op) {
        self.cur_op = i;
        let blk = self
            .fast_loop
            .as_ref()
            .and_then(|fl| fl.blocks.get(&i).copied())
            .unwrap_or(self.blocks[i]);
        self.fb.switch_to_block(blk);
        let k = self.run_len[i];
        if k > 0 {
            self.last_bool = None;
            self.gate_head(i, off, k);
        } else {
            let o = self.iconst(off as i64);
            self.fb.def_var(self.v.cur_ip, o);
            let cur = self.fb.use_var(self.v.bcn);
            let b1 = self.fb.ins().iadd_imm_s(cur, -1);
            self.fb.def_var(self.v.bcn, b1);
        }
        self.semantics(i, off, next, op);
    }

    fn emit_pure_loop(&mut self, pl: &PureLoop) {
        let orig_hdr = self.blocks[pl.header];
        let guard_blk = self.loop_guards[&pl.header];
        self.fb.switch_to_block(guard_blk);

        // Hoist and validate every loop-invariant compact sequence.
        let mut hoisted_seqs: HashMap<u32, HoistedSeq> = HashMap::new();
        for &(arr, exp) in &pl.seqs {
            let sa = self.val_ptr(arr);
            let st = self.ld_tag(sa);
            let tf_ = self.tconst(self.lyt.t_floatarray);
            let ti_ = self.tconst(self.lyt.t_intarray);
            let isf = self.fb.ins().icmp(IntCC::Equal, st, tf_);
            let isi = self.fb.ins().icmp(IntCC::Equal, st, ti_);
            let isseq = self.fb.ins().bor(isf, isi);
            let seqb = self.fb.create_block();
            self.fb.ins().brif(isseq, seqb, &[], orig_hdr, &[]);
            self.fb.switch_to_block(seqb);
            let gc = self.fb.ins().load(I64, tf(), sa, self.lyt.seq_pay as i32);
            let fok = self.borrow_ok(gc, self.lyt.rl_flag_s, false);
            let okb = self.fb.create_block();
            self.fb.ins().brif(fok, okb, &[], orig_hdr, &[]);
            self.fb.switch_to_block(okb);
            let store = self.fb.ins().iadd_imm_s(gc, self.lyt.rl_seq as i64);
            let ty = self.seq_tag_ty();
            let tag = self.fb.ins().load(ty, tf(), store, self.lyt.as_tag as i32);

            match exp {
                FastSeqExpect::BitsOnly => {
                    let want = self.fb.ins().iconst(ty, self.lyt.as_bits as i64);
                    let eq = self.fb.ins().icmp(IntCC::Equal, tag, want);
                    let hit = self.fb.create_block();
                    self.fb.ins().brif(eq, hit, &[], orig_hdr, &[]);
                    self.fb.switch_to_block(hit);
                    let vl = self
                        .fb
                        .ins()
                        .load(I64, tf(), store, self.lyt.as_bits_len as i32);
                    let vp = self.fb.ins().load(
                        I64,
                        tf(),
                        store,
                        (self.lyt.as_bits_vec + self.lyt.vec_ptr) as i32,
                    );
                    hoisted_seqs.insert(
                        arr,
                        HoistedSeq {
                            vl,
                            vp,
                            int_kind: None,
                        },
                    );
                }
                FastSeqExpect::IntOrLen => {
                    let merged = self.fb.create_block();
                    self.fb.append_block_param(merged, I64); // vl
                    self.fb.append_block_param(merged, I64); // vp
                    self.fb.append_block_param(merged, I8); // kind
                    for (disc, vec_off, kind_id) in [
                        (self.lyt.as_u16, self.lyt.as_u16_vec, FAST_SEQ_U16),
                        (self.lyt.as_u8, self.lyt.as_u8_vec, FAST_SEQ_U8),
                        (self.lyt.as_u32, self.lyt.as_u32_vec, FAST_SEQ_U32),
                        (self.lyt.as_ints, self.lyt.as_ints_vec, FAST_SEQ_INTS),
                    ] {
                        let want = self.fb.ins().iconst(ty, disc as i64);
                        let eq = self.fb.ins().icmp(IntCC::Equal, tag, want);
                        let hit = self.fb.create_block();
                        let miss = self.fb.create_block();
                        self.fb.ins().brif(eq, hit, &[], miss, &[]);
                        self.fb.switch_to_block(hit);
                        let (vl, vp) = self.seq_vec(store, vec_off);
                        let kv = self.iconst8(kind_id);
                        self.fb.ins().jump(
                            merged,
                            &[BlockArg::Value(vl), BlockArg::Value(vp), BlockArg::Value(kv)],
                        );
                        self.fb.switch_to_block(miss);
                    }
                    self.fb.ins().jump(orig_hdr, &[]);
                    self.fb.switch_to_block(merged);
                    let params = self.fb.block_params(merged);
                    hoisted_seqs.insert(
                        arr,
                        HoistedSeq {
                            vl: params[0],
                            vp: params[1],
                            int_kind: Some(params[2]),
                        },
                    );
                }
            }
        }

        // Preheader bounds proof (`bcheck`): if `for_bound == vl` and
        // `for_idx < for_bound` (unsigned), then every `arr[for_idx]` inside
        // the loop is guaranteed in-bounds without a per-iteration check.
        let mut verified_bound = None;
        if let Some((fidx, fbound, arr)) = pl.bound_check {
            let idx_v = self.try_int_shadow_val(fidx, orig_hdr);
            let bnd_v = self.try_int_shadow_val(fbound, orig_hdr);
            let vl = hoisted_seqs[&arr].vl;
            let eq_len = self.fb.ins().icmp(IntCC::Equal, bnd_v, vl);
            let in_rng = self.fb.ins().icmp(IntCC::UnsignedLessThan, idx_v, bnd_v);
            let ok = self.fb.ins().band(eq_len, in_rng);
            let next_g = self.fb.create_block();
            self.fb.ins().brif(ok, next_g, &[], orig_hdr, &[]);
            self.fb.switch_to_block(next_g);
            verified_bound = Some((fidx, fbound, arr));
        }

        // Optional shared `udiv` cache between `ModInt` and fused `DivFloat+ToInt`.
        let q_cache = pl.shared_div_pair.map(|(lr, rr)| {
            let v_q = self.fb.declare_var(I64);
            let v_qa = self.fb.declare_var(I64);
            let v_qb = self.fb.declare_var(I64);
            let v_qok = self.fb.declare_var(I8);
            let z64 = self.iconst(0);
            let z8 = self.iconst8(0);
            self.fb.def_var(v_q, z64);
            self.fb.def_var(v_qa, z64);
            self.fb.def_var(v_qb, z64);
            self.fb.def_var(v_qok, z8);
            (lr, rr, v_q, v_qa, v_qb, v_qok)
        });

        let mut fast_blocks: HashMap<usize, Block> = HashMap::new();
        for &i in &pl.body_sorted {
            fast_blocks.insert(i, self.fb.create_block());
        }
        let mut exit_tramps: HashMap<usize, Block> = HashMap::new();
        let mut retry_tramps: HashMap<usize, Block> = HashMap::new();
        for &i in &pl.body_sorted {
            let op = &self.ops[i].1;
            if falls_through(op) {
                let j = i + 1;
                if j < self.ops.len() {
                    if !pl.body.contains(&j) {
                        exit_tramps.entry(j).or_insert_with(|| self.fb.create_block());
                    }
                } else {
                    exit_tramps
                        .entry(usize::MAX)
                        .or_insert_with(|| self.fb.create_block());
                }
            }
            for t in op.targets() {
                if let BlockTarget::ByteOffset(off) = t {
                    let j = self.off2idx[&off];
                    if !pl.body.contains(&j) {
                        exit_tramps.entry(j).or_insert_with(|| self.fb.create_block());
                    }
                }
            }
            if matches!(op, Op::GetIndex { kind: AccessKind::Direct, .. }) {
                retry_tramps.insert(i, self.fb.create_block());
            }
        }

        // Jump from preheader guard into fast loop header.
        self.fb.ins().jump(fast_blocks[&pl.header], &[]);

        self.fast_loop = Some(FastLoopState {
            blocks: fast_blocks,
            exit_tramps,
            retry_tramps,
            seqs: hoisted_seqs,
            bound_check: verified_bound,
            q_cache,
        });

        for &i in &pl.body_sorted {
            let (off, op) = &self.ops[i];
            let next = self.ops.get(i + 1).map(|(o, _)| *o).unwrap_or(usize::MAX);
            // Clone op locally to keep borrow checker happy without unsafe.
            let op_clone = op.clone();
            self.emit_op(i, *off, next, &op_clone);
        }

        let fl = self.fast_loop.take().unwrap();
        let mut exits: Vec<(usize, Block)> = fl.exit_tramps.into_iter().collect();
        exits.sort_unstable_by_key(|(j, _)| *j);
        for (j, tb) in exits {
            self.fb.switch_to_block(tb);
            self.flush_all_seq();
            let dst = if j == usize::MAX {
                self.ex.eend
            } else {
                self.blocks[j]
            };
            self.fb.ins().jump(dst, &[]);
        }
        let mut retries: Vec<(usize, Block)> = fl.retry_tramps.into_iter().collect();
        retries.sort_unstable_by_key(|(i, _)| *i);
        for (i, rb) in retries {
            self.fb.switch_to_block(rb);
            // Undo the `bcn -= 1` taken at entry to the fast op block before
            // retrying the original op (which decrements `bcn` once).
            let cur = self.fb.use_var(self.v.bcn);
            let b_plus = self.fb.ins().iadd_imm_s(cur, 1);
            self.fb.def_var(self.v.bcn, b_plus);
            self.flush_all_seq();
            self.fb.ins().jump(self.blocks[i], &[]);
        }
    }

    fn semantics(&mut self, i: usize, off: usize, next: usize, op: &Op) {
        let prev_bool = self.last_bool.take();
        match op {
            Op::Move { dst, src } => {
                let fwd = prev_bool
                    .filter(|(r, _)| *r == src.index() as u32)
                    .map(|(_, v)| v);
                self.emit_move(*dst, *src);
                self.last_bool = fwd.map(|v| (dst.index() as u32, v));
                {
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            Op::Jump { target } => {
                let t = self.tgt_blk(target);
                self.fb.ins().jump(t, &[]);
            }
            Op::JumpIf {
                cond,
                target,
                is_true,
            } => {
                let hit = if let Some((r, b8)) = prev_bool
                    && r == cond.index() as u32
                {
                    if *is_true {
                        b8
                    } else {
                        let z8 = self.iconst8(0);
                        self.fb.ins().icmp(IntCC::Equal, b8, z8)
                    }
                } else {
                    // `regs[cond] == Val::Bool(is_true)` — tag + payload byte.
                    let regs = self.regs();
                    let a = self.vaddr(regs, cond.index() as u32);
                    let t = self.ld_tag(a);
                    let want = self.tconst(self.lyt.t_bool);
                    let tb2 = self.fb.ins().icmp(IntCC::Equal, t, want);
                    let pb = self.fb.ins().load(I8, tf(), a, self.lyt.bool_pay as i32);
                    let bv = self.iconst8(*is_true as i64);
                    let peq = self.fb.ins().icmp(IntCC::Equal, pb, bv);
                    let k = self.fb.ins().band(tb2, peq);
                    self.mask_by_shadow(*cond, k)
                };
                let (tb, fb) = (self.tgt_blk(target), self.next_blk(i));
                self.fb.ins().brif(hit, tb, &[], fb, &[]);
            }
            Op::ForNext { idx, bound, target } => {
                let iv = self.int_opnd(idx.index() as u32);
                let bv = self.int_opnd(bound.index() as u32);
                let i2 = self.fb.ins().iadd_imm_s(iv, 1);
                self.wr_int_dst(idx.index() as u32, i2);
                let hit = self.fb.ins().icmp(IntCC::SignedLessThan, i2, bv);
                let (tb, fb) = (self.tgt_blk(target), self.next_blk(i));
                self.fb.ins().brif(hit, tb, &[], fb, &[]);
            }
            Op::Switch { .. } => self.estep(),
            Op::Format { .. } => {
                // `mj_format` can return through `out`, so this is an
                // observable boundary for the whole frame, not only for the
                // value parts it reads. Dirty writeback covers exactly the
                // registers whose memory image may be stale.
                self.flush_seq();
                self.mark_op(off, next);
                let (regs, o) = (self.regs(), self.iconst(off as i64));
                let k = self
                    .hcall(
                        H::Format,
                        &[
                            regs,
                            self.env.code,
                            o,
                            self.env.ctx0,
                            self.env.ctx1,
                            self.env.strs,
                            self.env.out,
                        ],
                    )
                    .unwrap();
                let nb = self.next_blk(i);
                self.fb.ins().brif(k, self.ex.eret, &[], nb, &[]);
            }
            Op::Return { val } => {
                let vp = self.val_ptr(val.index() as u32);
                let do_ret = self.fb.create_block();
                self.root_flush(do_ret);
                self.fb.switch_to_block(do_ret);
                self.settle_seq();
                let br = self
                    .hcall(H::OutReturn, &[self.env.out, vp])
                    .expect("out_return returns the body-result word");
                self.fb.ins().return_(&[br]);
            }
            Op::Panic {} => {
                let k = self.iconst8(ERR_PANIC);
                self.fb.def_var(self.v.ekind, k);
                self.fb.ins().jump(self.ex.eerr, &[]);
            }
            // JIT bodies bypass call tracing like bcgen ones; nothing to emit
            Op::TraceEdge { .. } | Op::Shadow { .. } => {
                // no debugger reads a JIT frame: the shadow copy is dropped.
                // Still a semantic no-op, but every arm must terminate its
                // block before `fill_gate_tramp` runs.
                let nb = self.next_blk(i);
                self.fb.ins().jump(nb, &[]);
            }
            Op::EnterRegion {} => {
                self.hcall(H::EnterRegion, &[self.env.ctx0, self.env.ctx1]);
                let nb = self.next_blk(i);
                self.fb.ins().jump(nb, &[]);
            }
            Op::ExitRegion {} => {
                self.hcall(H::ExitRegion, &[self.env.ctx0, self.env.ctx1]);
                let nb = self.next_blk(i);
                self.fb.ins().jump(nb, &[]);
            }
            Op::Raise { val } => {
                self.flush_seq();
                self.mark_op(off, next);
                let (regs, s) = (self.regs(), self.iconst(val.index() as i64));
                self.hcall(
                    H::Raise,
                    &[regs, s, self.env.ctx0, self.env.ctx1, self.env.out],
                );
                self.root_flush(self.ex.eret);
            }
            Op::LoadConst { dst, constant } => match constant {
                Constant::Int(v) => {
                    let v = self.iconst(*v);
                    self.wr_int_dst(dst.index() as u32, v);
                    {
                        let nb = self.next_blk(i);
                        self.fb.ins().jump(nb, &[]);
                    }
                }
                Constant::Float(v) => {
                    let v = self.fb.ins().f64const(*v);
                    self.wr_float_dst(dst.index() as u32, v);
                    {
                        let nb = self.next_blk(i);
                        self.fb.ins().jump(nb, &[]);
                    }
                }
                Constant::Bool(b) => {
                    let v = self.iconst8(*b as i64);
                    let regs = self.regs();
                    let a = self.vaddr(regs, dst.index() as u32);
                    self.st_bool(a, v);
                    {
                        let nb = self.next_blk(i);
                        self.fb.ins().jump(nb, &[]);
                    }
                }
                Constant::Null => {
                    let regs = self.regs();
                    let a = self.vaddr(regs, dst.index() as u32);
                    self.st_null(a);
                    {
                        let nb = self.next_blk(i);
                        self.fb.ins().jump(nb, &[]);
                    }
                }
                Constant::Str(id) => {
                    let (regs, d, id) = (
                        self.regs(),
                        self.iconst(dst.index() as i64),
                        self.iconst32(id.index() as i64),
                    );
                    self.helper_op_v(
                        i,
                        off,
                        next,
                        H::LoadConstStr,
                        &[regs, d, id, self.env.ctx0, self.env.ctx1, self.env.strs],
                    );
                }
                Constant::Array(_) | Constant::Dec(_) => {
                    let (regs, o) = (self.regs(), self.iconst(off as i64));
                    self.helper_op_v(
                        i,
                        off,
                        next,
                        H::LoadConstOp,
                        &[
                            regs,
                            self.env.code,
                            o,
                            self.env.ctx0,
                            self.env.ctx1,
                            self.env.strs,
                        ],
                    );
                }
            },
            Op::LoadBody { dst, body } => {
                let regs = self.regs();
                let a = self.vaddr(regs, dst.index() as u32);
                let b = self.iconst32(body.index() as i64);
                self.st_fn(a, b);
                {
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            Op::LoadEntry { dst, slot } => {
                // entry-frame absolute slot: tb = regs - base*VS; v = tb[slot]
                let (regs, base) = (self.regs(), self.env.base);
                let boff = self.fb.ins().imul_imm_s(base, self.lyt.val_size as i64);
                let tb = self.fb.ins().isub(regs, boff);
                let vp = self
                    .fb
                    .ins()
                    .iadd_imm_s(tb, slot.index() as i64 * self.lyt.val_size as i64);
                let d = self.vaddr(regs, dst.index() as u32);
                self.cpy_val(d, vp);
                {
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            Op::StoreEntry { slot, src } => {
                let vp = self.val_ptr(src.index() as u32);
                let (regs, base) = (self.regs(), self.env.base);
                let boff = self.fb.ins().imul_imm_s(base, self.lyt.val_size as i64);
                let tb = self.fb.ins().isub(regs, boff);
                let d = self
                    .fb
                    .ins()
                    .iadd_imm_s(tb, slot.index() as i64 * self.lyt.val_size as i64);
                self.cpy_val(d, vp);
                {
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            Op::BoolEq { dst, left, right } => self.emit_bool(i, *dst, *left, *right, true),
            Op::BoolNe { dst, left, right } => self.emit_bool(i, *dst, *left, *right, false),
            Op::AddInt { dst, left, right } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.int_opnd(right.index() as u32);
                if self.is_proved(off) {
                    let v = self.fb.ins().iadd(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    self.emit_checked(i, *dst, a, b, false);
                }
            }
            Op::SubInt { dst, left, right } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.int_opnd(right.index() as u32);
                if self.is_proved(off) {
                    let v = self.fb.ins().isub(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    self.emit_checked(i, *dst, a, b, true);
                }
            }
            Op::MultInt { dst, left, right } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.int_opnd(right.index() as u32);
                if self.is_proved(off) {
                    let v = self.fb.ins().imul(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    let (v, of) = self.fb.ins().smul_overflow(a, b);
                    let okb = self.fb.create_block();
                    let t = self.err_tramp();
                    self.fb.ins().brif(of, t, &[], okb, &[]);
                    self.fb.switch_to_block(okb);
                    self.wr_int_dst(dst.index() as u32, v);
                    {
                        let nb = self.next_blk(i);
                        self.fb.ins().jump(nb, &[]);
                    }
                    self.fill_err(t, ERR_OVFW);
                }
            }
            Op::ModInt { dst, left, right } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.int_opnd(right.index() as u32);
                if self.is_proved(off) {
                    let v = self.fb.ins().srem(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    self.emit_mod_int(i, *dst, a, b, Some((left.index() as u32, right.index() as u32)));
                }
            }
            Op::IntLt { dst, left, right } => {
                self.emit_eval_i(i, *dst, *left, *right, IntCC::SignedLessThan)
            }
            Op::IntLe { dst, left, right } => {
                self.emit_eval_i(i, *dst, *left, *right, IntCC::SignedLessThanOrEqual)
            }
            Op::IntGt { dst, left, right } => {
                self.emit_eval_i(i, *dst, *left, *right, IntCC::SignedGreaterThan)
            }
            Op::IntGe { dst, left, right } => {
                self.emit_eval_i(i, *dst, *left, *right, IntCC::SignedGreaterThanOrEqual)
            }
            Op::IntEq { dst, left, right } => {
                self.emit_eval_i(i, *dst, *left, *right, IntCC::Equal)
            }
            Op::IntNe { dst, left, right } => {
                self.emit_eval_i(i, *dst, *left, *right, IntCC::NotEqual)
            }
            Op::AddIntImm { dst, left, val } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.iconst(*val);
                if self.is_proved(off) {
                    let v = self.fb.ins().iadd(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    self.emit_checked(i, *dst, a, b, false);
                }
            }
            Op::SubIntImm { dst, left, val } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.iconst(*val);
                if self.is_proved(off) {
                    let v = self.fb.ins().isub(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    self.emit_checked(i, *dst, a, b, true);
                }
            }
            Op::MultIntImm { dst, left, val } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.iconst(*val);
                if self.is_proved(off) {
                    let v = self.fb.ins().imul(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    let (v, of) = self.fb.ins().smul_overflow(a, b);
                    let okb = self.fb.create_block();
                    let t = self.err_tramp();
                    self.fb.ins().brif(of, t, &[], okb, &[]);
                    self.fb.switch_to_block(okb);
                    self.wr_int_dst(dst.index() as u32, v);
                    {
                        let nb = self.next_blk(i);
                        self.fb.ins().jump(nb, &[]);
                    }
                    self.fill_err(t, ERR_OVFW);
                }
            }
            Op::ModIntImm { dst, left, val } => {
                let a = self.int_opnd(left.index() as u32);
                let b = self.iconst(*val);
                if self.is_proved(off) {
                    let v = self.fb.ins().srem(a, b);
                    self.wr_int_dst(dst.index() as u32, v);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                } else {
                    self.emit_mod_int(i, *dst, a, b, None);
                }
            }
            Op::IntLtImm { dst, left, val } => {
                self.emit_eval_imm_i(i, *dst, *left, *val, IntCC::SignedLessThan)
            }
            Op::IntLeImm { dst, left, val } => {
                self.emit_eval_imm_i(i, *dst, *left, *val, IntCC::SignedLessThanOrEqual)
            }
            Op::IntGtImm { dst, left, val } => {
                self.emit_eval_imm_i(i, *dst, *left, *val, IntCC::SignedGreaterThan)
            }
            Op::IntGeImm { dst, left, val } => {
                self.emit_eval_imm_i(i, *dst, *left, *val, IntCC::SignedGreaterThanOrEqual)
            }
            Op::IntEqImm { dst, left, val } => {
                self.emit_eval_imm_i(i, *dst, *left, *val, IntCC::Equal)
            }
            Op::IntNeImm { dst, left, val } => {
                self.emit_eval_imm_i(i, *dst, *left, *val, IntCC::NotEqual)
            }
            Op::AddFloat { dst, left, right } => self.emit_farit(i, *dst, *left, *right, FOp::Add),
            Op::SubFloat { dst, left, right } => self.emit_farit(i, *dst, *left, *right, FOp::Sub),
            Op::MultFloat { dst, left, right } => self.emit_farit(i, *dst, *left, *right, FOp::Mul),
            Op::DivFloat { dst, left, right } => {
                if self.single_use_div_to_int.contains(&i)
                    && let Op::ToInt { dst: idst, .. } = self.ops[i + 1].1
                {
                    self.emit_div_float_to_int(i, *dst, idst, *left, *right);
                } else {
                    self.emit_div_float(i, *dst, *left, *right);
                }
            }
            Op::FloatLt { dst, left, right } => {
                self.emit_eval_f(i, *dst, *left, *right, FloatCC::LessThan)
            }
            Op::FloatLe { dst, left, right } => {
                self.emit_eval_f(i, *dst, *left, *right, FloatCC::LessThanOrEqual)
            }
            Op::FloatGt { dst, left, right } => {
                self.emit_eval_f(i, *dst, *left, *right, FloatCC::GreaterThan)
            }
            Op::FloatGe { dst, left, right } => {
                self.emit_eval_f(i, *dst, *left, *right, FloatCC::GreaterThanOrEqual)
            }
            Op::FloatEq { dst, left, right } => {
                self.emit_eval_f(i, *dst, *left, *right, FloatCC::Equal)
            }
            Op::FloatNe { dst, left, right } => {
                self.emit_eval_f(i, *dst, *left, *right, FloatCC::NotEqual)
            }
            Op::AddFloatImm { dst, left, val } => {
                self.emit_farit_imm(i, *dst, *left, *val, FOp::Add)
            }
            Op::SubFloatImm { dst, left, val } => {
                self.emit_farit_imm(i, *dst, *left, *val, FOp::Sub)
            }
            Op::MultFloatImm { dst, left, val } => {
                self.emit_farit_imm(i, *dst, *left, *val, FOp::Mul)
            }
            Op::ModFloatImm { dst, left, val } => {
                self.emit_farit_imm(i, *dst, *left, *val, FOp::Mod)
            }
            Op::FloatLtImm { dst, left, val } => {
                self.emit_eval_fimm(i, *dst, *left, *val, FloatCC::LessThan)
            }
            Op::FloatLeImm { dst, left, val } => {
                self.emit_eval_fimm(i, *dst, *left, *val, FloatCC::LessThanOrEqual)
            }
            Op::FloatGtImm { dst, left, val } => {
                self.emit_eval_fimm(i, *dst, *left, *val, FloatCC::GreaterThan)
            }
            Op::FloatGeImm { dst, left, val } => {
                self.emit_eval_fimm(i, *dst, *left, *val, FloatCC::GreaterThanOrEqual)
            }
            Op::FloatEqImm { dst, left, val } => {
                self.emit_eval_fimm(i, *dst, *left, *val, FloatCC::Equal)
            }
            Op::FloatNeImm { dst, left, val } => {
                self.emit_eval_fimm(i, *dst, *left, *val, FloatCC::NotEqual)
            }
            Op::StrEq { dst, left, right } => {
                self.emit_str_eval(i, off, next, *dst, *left, *right, true)
            }
            Op::StrNe { dst, left, right } => {
                self.emit_str_eval(i, off, next, *dst, *left, *right, false)
            }
            Op::BIntLt {
                target,
                left,
                right,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                IntCC::SignedLessThan,
            ),
            Op::BIntLe {
                target,
                left,
                right,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                IntCC::SignedLessThanOrEqual,
            ),
            Op::BIntGt {
                target,
                left,
                right,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                IntCC::SignedGreaterThan,
            ),
            Op::BIntGe {
                target,
                left,
                right,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                IntCC::SignedGreaterThanOrEqual,
            ),
            Op::BIntEq {
                target,
                left,
                right,
                is_true,
            } => self.emit_brr(i, target, *left, Some(*right), None, *is_true, IntCC::Equal),
            Op::BIntNe {
                target,
                left,
                right,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                IntCC::NotEqual,
            ),
            Op::BIntLtImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                IntCC::SignedLessThan,
            ),
            Op::BIntLeImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                IntCC::SignedLessThanOrEqual,
            ),
            Op::BIntGtImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                IntCC::SignedGreaterThan,
            ),
            Op::BIntGeImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                IntCC::SignedGreaterThanOrEqual,
            ),
            Op::BIntEqImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brr(i, target, *left, None, Some(*val), *is_true, IntCC::Equal),
            Op::BIntNeImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brr(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                IntCC::NotEqual,
            ),
            Op::BFloatLt {
                target,
                left,
                right,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                FloatCC::LessThan,
            ),
            Op::BFloatLe {
                target,
                left,
                right,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                FloatCC::LessThanOrEqual,
            ),
            Op::BFloatGt {
                target,
                left,
                right,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                FloatCC::GreaterThan,
            ),
            Op::BFloatGe {
                target,
                left,
                right,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                FloatCC::GreaterThanOrEqual,
            ),
            Op::BFloatEq {
                target,
                left,
                right,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                FloatCC::Equal,
            ),
            Op::BFloatNe {
                target,
                left,
                right,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                Some(*right),
                None,
                *is_true,
                FloatCC::NotEqual,
            ),
            Op::BFloatLtImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                FloatCC::LessThan,
            ),
            Op::BFloatLeImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                FloatCC::LessThanOrEqual,
            ),
            Op::BFloatGtImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                FloatCC::GreaterThan,
            ),
            Op::BFloatGeImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                FloatCC::GreaterThanOrEqual,
            ),
            Op::BFloatEqImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brf(i, target, *left, None, Some(*val), *is_true, FloatCC::Equal),
            Op::BFloatNeImm {
                target,
                left,
                val,
                is_true,
            } => self.emit_brf(
                i,
                target,
                *left,
                None,
                Some(*val),
                *is_true,
                FloatCC::NotEqual,
            ),
            Op::ToFloat { dst, src } => {
                let iv = self.int_opnd(src.index() as u32);
                let f = self.fb.ins().fcvt_from_sint(F64, iv);
                self.wr_float_dst(dst.index() as u32, f);
                {
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            Op::ToInt { dst, src } => {
                let f = self.float_opnd(src.index() as u32);
                let iv = self.fb.ins().fcvt_to_sint_sat(I64, f);
                self.wr_int_dst(dst.index() as u32, iv);
                {
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            Op::Sqrt { dst, src } => {
                let f = self.float_opnd(src.index() as u32);
                let r = self.fb.ins().sqrt(f);
                self.wr_float_dst(dst.index() as u32, r);
                {
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            // ---- helper-backed ops ----
            Op::NewArray { dst } => {
                let (regs, d) = (self.regs(), self.iconst(dst.index() as i64));
                self.helper_op_v(
                    i,
                    off,
                    next,
                    H::NewArray,
                    &[regs, d, self.env.ctx0, self.env.ctx1],
                );
            }
            Op::NewDict { dst } => {
                let (regs, d) = (self.regs(), self.iconst(dst.index() as i64));
                self.helper_op_v(
                    i,
                    off,
                    next,
                    H::NewDict,
                    &[regs, d, self.env.ctx0, self.env.ctx1],
                );
            }
            Op::NewInstance { dst, adt, fields } => {
                let fp = self.reg_list_slot(fields);
                let (regs, d, a, n) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst32(adt.index() as i64),
                    self.iconst(fields.len() as i64),
                );
                self.helper_op_v(
                    i,
                    off,
                    next,
                    H::NewInstance,
                    &[regs, d, a, fp, n, self.env.ctx0, self.env.ctx1],
                );
            }
            Op::NewClosure {
                dst,
                body,
                captures,
            } => {
                let cp = self.reg_list_slot(captures);
                let (regs, d, b, n) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst32(body.index() as i64),
                    self.iconst(captures.len() as i64),
                );
                self.helper_op_v(
                    i,
                    off,
                    next,
                    H::NewClosure,
                    &[regs, d, b, cp, n, self.env.ctx0, self.env.ctx1],
                );
            }
            Op::Push { array, value } => {
                let (regs, a, v) = (
                    self.regs(),
                    self.iconst(array.index() as i64),
                    self.iconst(value.index() as i64),
                );
                self.helper_op(
                    i,
                    off,
                    next,
                    H::Push,
                    &[regs, a, v, self.env.ctx0, self.env.ctx1, self.env.out],
                );
            }
            Op::Insert { dict, key, value } => {
                let (regs, d, k, v) = (
                    self.regs(),
                    self.iconst(dict.index() as i64),
                    self.iconst32(key.index() as i64),
                    self.iconst(value.index() as i64),
                );
                self.helper_op_v(
                    i,
                    off,
                    next,
                    H::Insert,
                    &[regs, d, k, v, self.env.ctx0, self.env.ctx1, self.env.strs],
                );
            }
            Op::SetIndex { set, index, value } => {
                self.emit_set_index(i, off, next, *set, *index, *value);
            }
            Op::GetIndex {
                dst,
                set,
                index,
                kind,
            } => {
                self.emit_get_index(i, off, next, *dst, *set, *index, *kind);
            }
            Op::GetField {
                dst,
                src,
                slot,
                kind,
            } => {
                self.emit_get_field(i, off, next, *dst, *src, *slot, *kind);
            }
            Op::SetField {
                receiver,
                slot,
                value,
            } => {
                self.emit_set_field(i, off, next, *receiver, *slot, *value);
            }
            Op::In {
                dst,
                needle,
                haystack,
                condition,
            } => {
                let (regs, d, n, h, c) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst(needle.index() as i64),
                    self.iconst(haystack.index() as i64),
                    self.iconst8(*condition as i64),
                );
                self.helper_op(
                    i,
                    off,
                    next,
                    H::ContainsOp,
                    &[regs, d, n, h, c, self.env.out],
                );
            }
            Op::IsInstance { dst, src, adt } => {
                let (regs, d, s, a) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst(src.index() as i64),
                    self.iconst32(adt.index() as i64),
                );
                self.helper_op_v(i, off, next, H::IsInstance, &[regs, d, s, a]);
            }
            Op::IsRaised { dst, src } => {
                let (regs, d, s) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst(src.index() as i64),
                );
                self.helper_op_v(i, off, next, H::IsRaised, &[regs, d, s]);
            }
            Op::UnwrapRaised { dst, src } => {
                let (regs, d, s) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst(src.index() as i64),
                );
                self.helper_op_v(i, off, next, H::UnwrapRaised, &[regs, d, s]);
            }
            Op::Unwrap { dst, src } => {
                let (regs, d, s) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst(src.index() as i64),
                );
                self.helper_op(
                    i,
                    off,
                    next,
                    H::Unwrap,
                    &[regs, d, s, self.env.ctx0, self.env.ctx1, self.env.out],
                );
            }
            Op::UnwrapUnit { dst, src } => {
                let (regs, d, s) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst(src.index() as i64),
                );
                self.helper_op(
                    i,
                    off,
                    next,
                    H::UnwrapUnit,
                    &[regs, d, s, self.env.ctx0, self.env.ctx1, self.env.out],
                );
            }
            Op::Len { dst, src } => {
                self.emit_len(i, off, next, *dst, *src);
            }
            Op::Bin {
                dst,
                left,
                op,
                right,
            } => {
                if matches!(op, BinOp::Identity | BinOp::NotEqual)
                    && vm::bc::jit::null_eq_is_tag_only()
                {
                    let slow = self.fb.create_block();
                    self.fb.set_cold_block(slow);
                    let fast = self.fb.create_block();
                    let la = self.val_ptr(left.index() as u32);
                    let ra = self.val_ptr(right.index() as u32);
                    let lt = self.ld_tag(la);
                    let rt = self.ld_tag(ra);
                    let tnull = self.tconst(self.lyt.t_null);
                    let ln = self.fb.ins().icmp(IntCC::Equal, lt, tnull);
                    let rn = self.fb.ins().icmp(IntCC::Equal, rt, tnull);
                    let either = self.fb.ins().bor(ln, rn);
                    self.fb.ins().brif(either, fast, &[], slow, &[]);
                    self.fb.switch_to_block(fast);
                    let cc = if *op == BinOp::Identity {
                        IntCC::Equal
                    } else {
                        IntCC::NotEqual
                    };
                    let eq = self.fb.ins().icmp(cc, lt, rt);
                    self.wr_bool_dst(dst.index() as u32, eq);
                    {
                        let nb = self.next_blk(i);
                        self.fb.ins().jump(nb, &[]);
                    }
                    self.fb.switch_to_block(slow);
                }
                let (regs, d, l, o, r) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst(left.index() as i64),
                    self.iconst8(*op as i64),
                    self.iconst(right.index() as i64),
                );
                self.helper_op(
                    i,
                    off,
                    next,
                    H::Bin,
                    &[regs, d, l, o, r, self.env.ctx0, self.env.ctx1, self.env.out],
                );
            }
            Op::Unary { dst, op, src } => {
                let (regs, d, o, s) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst8(*op as i64),
                    self.iconst(src.index() as i64),
                );
                self.helper_op(
                    i,
                    off,
                    next,
                    H::Unary,
                    &[regs, d, o, s, self.env.ctx0, self.env.ctx1, self.env.out],
                );
            }
            Op::CallNative { dst, id, args } => {
                let ap = self.reg_list_slot(args);
                let (regs, d, nid, n) = (
                    self.regs(),
                    self.iconst(dst.index() as i64),
                    self.iconst32(id.index() as i64),
                    self.iconst(args.len() as i64),
                );
                self.helper_op(
                    i,
                    off,
                    next,
                    H::CallNative,
                    &[
                        self.env.thread,
                        regs,
                        d,
                        nid,
                        ap,
                        n,
                        self.env.code,
                        self.env.ctx0,
                        self.env.ctx1,
                        self.env.out,
                    ],
                );
            }
            Op::CallDirect { dst, body, args } => {
                self.emit_call_direct(i, off, next, *dst, *body, args);
            }
            Op::Call { dst, callee, args } => {
                self.emit_call(i, off, next, *dst, *callee, args);
            }
            Op::CallPact { .. } | Op::BulkEval { .. } => self.estep(),
        }
    }

    /// A masked `is_bool` answer: a cond reg with a live scalar shadow holds an
    /// `Int`/`Float` — definitely not `Val::Bool(is_true)` — bcgen's defer
    /// rewrite makes the same read produce the scalar `Val`, so compare-false.
    fn mask_by_shadow(&mut self, r: Reg, k: Value) -> Value {
        let ok = self
            .v
            .int
            .get(&(r.index() as u32))
            .map(|&(_, o)| o)
            .or_else(|| self.v.float.get(&(r.index() as u32)).map(|&(_, o)| o));
        match ok {
            None => k,
            Some(ok) => {
                let okv = self.fb.use_var(ok);
                let z8 = self.iconst8(0);
                let not = self.fb.ins().icmp(IntCC::Equal, okv, z8);
                self.fb.ins().band(k, not)
            }
        }
    }

    /// `let Some(v) = a.checked_add/sub(b)` — on overflow, `RtErr::IntegerOverflow`
    /// with `*op_ip = off` (the `eerr` block does both stores from `cur_ip`).
    fn emit_checked(&mut self, i: usize, dst: Reg, a: Value, b: Value, sub: bool) {
        let (v, of) = if sub {
            self.fb.ins().ssub_overflow(a, b)
        } else {
            self.fb.ins().sadd_overflow(a, b)
        };
        let okb = self.fb.create_block();
        let t = self.err_tramp();
        self.fb.ins().brif(of, t, &[], okb, &[]);
        self.fb.switch_to_block(okb);
        self.wr_int_dst(dst.index() as u32, v);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
        self.fill_err(t, ERR_OVFW);
    }

    fn emit_bool(&mut self, i: usize, dst: Reg, left: Reg, right: Reg, eq: bool) {
        // `let Val::Bool(l) = ...` twice — a miss is the interpreter's
        // `unreachable!`; `estep` reproduces it (panic inside `step`).
        let l = self.bool_opnd(left);
        let r = self.bool_opnd(right);
        let cc = if eq { IntCC::Equal } else { IntCC::NotEqual };
        let c = self.fb.ins().icmp(cc, l, r);
        self.wr_bool_dst(dst.index() as u32, c);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    fn bool_opnd(&mut self, r: Reg) -> Value {
        let idx = r.index() as u32;
        if let Some(&(_, ok)) = self.v.int.get(&idx).or_else(|| self.v.float.get(&idx)) {
            // a live scalar shadow means the reg is NOT a Bool → estep
            let okv = self.fb.use_var(ok);
            let z8 = self.iconst8(0);
            let notok = self.fb.ins().icmp(IntCC::Equal, okv, z8);
            let nb = self.fb.create_block();
            self.fb.ins().brif(notok, nb, &[], self.ex.estep, &[]);
            self.fb.switch_to_block(nb);
        }
        let good = self.fb.create_block();
        let regs = self.regs();
        let a = self.vaddr(regs, idx);
        let t = self.ld_tag(a);
        let want = self.tconst(self.lyt.t_bool);
        let ok = self.fb.ins().icmp(IntCC::Equal, t, want);
        self.fb.ins().brif(ok, good, &[], self.ex.estep, &[]);
        self.fb.switch_to_block(good);
        self.fb.ins().load(I8, tf(), a, self.lyt.bool_pay as i32)
    }

    fn emit_mod_int(
        &mut self,
        i: usize,
        dst: Reg,
        a: Value,
        b: Value,
        reg_pair: Option<(u32, u32)>,
    ) {
        // Fast path for non-negative `a` and positive `b`: `udiv` + `msub`
        // avoids Cranelift's `srem` zero/MIN%-1 traps completely.
        let ab = self.fb.ins().bor(a, b);
        let z = self.iconst(0);
        let nonneg = self.fb.ins().icmp(IntCC::SignedGreaterThanOrEqual, ab, z);
        let bnz = self.fb.ins().icmp(IntCC::NotEqual, b, z);
        let fast_ok = self.fb.ins().band(nonneg, bnz);
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        let done = self.fb.create_block();
        self.fb.append_block_param(done, I64);
        self.fb.set_cold_block(slow);
        self.fb.ins().brif(fast_ok, fast, &[], slow, &[]);

        self.fb.switch_to_block(fast);
        let q = self.fb.ins().udiv(a, b);
        if let Some((lr, rr)) = reg_pair
            && let Some(fl) = &self.fast_loop
            && let Some((cl, cr, v_q, v_qa, v_qb, v_qok)) = fl.q_cache
            && cl == lr
            && cr == rr
        {
            self.fb.def_var(v_q, q);
            self.fb.def_var(v_qa, a);
            self.fb.def_var(v_qb, b);
            let one8 = self.iconst8(1);
            self.fb.def_var(v_qok, one8);
        }
        let p = self.fb.ins().imul(q, b);
        let rem = self.fb.ins().isub(a, p);
        self.fb.ins().jump(done, &[BlockArg::Value(rem)]);

        // b == 0 → Err(ModByZero); i64::MIN % -1 panics in the interpreter —
        // route that pair to `estep` so `step` hits the identical panic.
        self.fb.switch_to_block(slow);
        let bz = self.fb.ins().icmp(IntCC::Equal, b, z);
        let run = self.fb.create_block();
        let tramp = self.err_tramp();
        self.fb.ins().brif(bz, tramp, &[], run, &[]);
        self.fb.switch_to_block(run);
        let c_min = self.iconst(i64::MIN);
        let c_m1 = self.iconst(-1);
        let amin = self.fb.ins().icmp(IntCC::Equal, a, c_min);
        let bm1 = self.fb.ins().icmp(IntCC::Equal, b, c_m1);
        let bad = self.fb.ins().band(amin, bm1);
        let run2 = self.fb.create_block();
        self.fb.ins().brif(bad, self.ex.estep, &[], run2, &[]);
        self.fb.switch_to_block(run2);
        let v = self.fb.ins().srem(a, b);
        self.fb.ins().jump(done, &[BlockArg::Value(v)]);

        self.fb.switch_to_block(done);
        let res = self.fb.block_params(done)[0];
        self.wr_int_dst(dst.index() as u32, res);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
        self.fill_err(tramp, ERR_MOD0);
    }

    fn emit_eval_i(&mut self, i: usize, dst: Reg, left: Reg, right: Reg, cc: IntCC) {
        let a = self.int_opnd(left.index() as u32);
        let b = self.int_opnd(right.index() as u32);
        let c = self.fb.ins().icmp(cc, a, b);
        self.wr_bool_dst(dst.index() as u32, c);
        self.last_bool = Some((dst.index() as u32, c));
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    fn emit_eval_imm_i(&mut self, i: usize, dst: Reg, left: Reg, val: i64, cc: IntCC) {
        let a = self.int_opnd(left.index() as u32);
        let b = self.iconst(val);
        let c = self.fb.ins().icmp(cc, a, b);
        self.wr_bool_dst(dst.index() as u32, c);
        self.last_bool = Some((dst.index() as u32, c));
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    fn emit_eval_f(&mut self, i: usize, dst: Reg, left: Reg, right: Reg, cc: FloatCC) {
        let a = self.float_opnd(left.index() as u32);
        let b = self.float_opnd(right.index() as u32);
        let c = self.fb.ins().fcmp(cc, a, b);
        self.wr_bool_dst(dst.index() as u32, c);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    fn emit_eval_fimm(&mut self, i: usize, dst: Reg, left: Reg, val: i64, cc: FloatCC) {
        let a = self.float_opnd(left.index() as u32);
        let b = self.fb.ins().f64const(f64::from_bits(val as u64));
        let c = self.fb.ins().fcmp(cc, a, b);
        self.wr_bool_dst(dst.index() as u32, c);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    fn num_as_f64_opnd(&mut self, r: u32) -> Value {
        let done = self.fb.create_block();
        self.fb.append_block_param(done, F64);
        match (self.v.float.get(&r).copied(), self.v.int.get(&r).copied()) {
            (Some((fsv, fok)), Some((isv, iok))) => {
                let notf = self.fb.create_block();
                let isf = self.fb.create_block();
                let fokv = self.fb.use_var(fok);
                self.fb.ins().brif(fokv, isf, &[], notf, &[]);
                self.fb.switch_to_block(isf);
                let fv = self.fb.use_var(fsv);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
                self.fb.switch_to_block(notf);
                let isi = self.fb.create_block();
                let iokv = self.fb.use_var(iok);
                self.fb.ins().brif(iokv, isi, &[], self.ex.estep, &[]);
                self.fb.switch_to_block(isi);
                let iv = self.fb.use_var(isv);
                let fv = self.fb.ins().fcvt_from_sint(F64, iv);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
            }
            (Some((fsv, fok)), None) => {
                let isf = self.fb.create_block();
                let notf = self.fb.create_block();
                let fokv = self.fb.use_var(fok);
                self.fb.ins().brif(fokv, isf, &[], notf, &[]);
                self.fb.switch_to_block(isf);
                let fv = self.fb.use_var(fsv);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
                self.fb.switch_to_block(notf);
                let regs = self.regs();
                let a = self.vaddr(regs, r);
                let t = self.ld_tag(a);
                let ti = self.tconst(self.lyt.t_int);
                let isi_k = self.fb.ins().icmp(IntCC::Equal, t, ti);
                let isi = self.fb.create_block();
                self.fb.ins().brif(isi_k, isi, &[], self.ex.estep, &[]);
                self.fb.switch_to_block(isi);
                let iv = self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32);
                let fv = self.fb.ins().fcvt_from_sint(F64, iv);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
            }
            (None, Some((isv, iok))) => {
                let isi = self.fb.create_block();
                let noti = self.fb.create_block();
                let iokv = self.fb.use_var(iok);
                self.fb.ins().brif(iokv, isi, &[], noti, &[]);
                self.fb.switch_to_block(isi);
                let iv = self.fb.use_var(isv);
                let fv = self.fb.ins().fcvt_from_sint(F64, iv);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
                self.fb.switch_to_block(noti);
                let regs = self.regs();
                let a = self.vaddr(regs, r);
                let t = self.ld_tag(a);
                let tf_ = self.tconst(self.lyt.t_float);
                let isf_k = self.fb.ins().icmp(IntCC::Equal, t, tf_);
                let isf = self.fb.create_block();
                self.fb.ins().brif(isf_k, isf, &[], self.ex.estep, &[]);
                self.fb.switch_to_block(isf);
                let fv = self.fb.ins().load(F64, tf(), a, self.lyt.val_pay as i32);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
            }
            (None, None) => {
                let regs = self.regs();
                let a = self.vaddr(regs, r);
                let t = self.ld_tag(a);
                let tf_ = self.tconst(self.lyt.t_float);
                let isf_k = self.fb.ins().icmp(IntCC::Equal, t, tf_);
                let isf = self.fb.create_block();
                let notf = self.fb.create_block();
                self.fb.ins().brif(isf_k, isf, &[], notf, &[]);
                self.fb.switch_to_block(isf);
                let fv = self.fb.ins().load(F64, tf(), a, self.lyt.val_pay as i32);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
                self.fb.switch_to_block(notf);
                let ti = self.tconst(self.lyt.t_int);
                let isi_k = self.fb.ins().icmp(IntCC::Equal, t, ti);
                let isi = self.fb.create_block();
                self.fb.ins().brif(isi_k, isi, &[], self.ex.estep, &[]);
                self.fb.switch_to_block(isi);
                let iv = self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32);
                let fv = self.fb.ins().fcvt_from_sint(F64, iv);
                self.fb.ins().jump(done, &[BlockArg::Value(fv)]);
            }
        }
        self.fb.switch_to_block(done);
        self.fb.block_params(done)[0]
    }

    fn try_int_shadow_val(&mut self, r: u32, miss: Block) -> Value {
        if let Some(&(isv, iok)) = self.v.int.get(&r) {
            let ok = self.fb.create_block();
            let iokv = self.fb.use_var(iok);
            self.fb.ins().brif(iokv, ok, &[], miss, &[]);
            self.fb.switch_to_block(ok);
            self.fb.use_var(isv)
        } else {
            let regs = self.regs();
            let a = self.vaddr(regs, r);
            let t = self.ld_tag(a);
            let ti = self.tconst(self.lyt.t_int);
            let isi = self.fb.ins().icmp(IntCC::Equal, t, ti);
            let ok = self.fb.create_block();
            self.fb.ins().brif(isi, ok, &[], miss, &[]);
            self.fb.switch_to_block(ok);
            self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32)
        }
    }

    /// Exact fusion of `DivFloat(a, b)` followed straight-line by `ToInt`:
    /// for integers with `0 <= a < 2^52` and `0 < b < 2^52`, `a + b < 2^53`
    /// guarantees `(a as f64 / b as f64) as i64 == a / b` bit-for-bit.
    fn emit_div_float_to_int(
        &mut self,
        i: usize,
        fdst: Reg,
        idst: Reg,
        left: Reg,
        right: Reg,
    ) {
        let slow = self.fb.create_block();
        self.fb.set_cold_block(slow);

        let a = self.try_int_shadow_val(left.index() as u32, slow);
        let b = self.try_int_shadow_val(right.index() as u32, slow);
        let ab = self.fb.ins().bor(a, b);
        let lim = self.iconst(1i64 << 52);
        let inr = self.fb.ins().icmp(IntCC::UnsignedLessThan, ab, lim);
        let z = self.iconst(0);
        let bnz = self.fb.ins().icmp(IntCC::NotEqual, b, z);
        let fast_ok = self.fb.ins().band(inr, bnz);
        let fast = self.fb.create_block();
        self.fb.ins().brif(fast_ok, fast, &[], slow, &[]);

        self.fb.switch_to_block(fast);
        let q = if let Some(fl) = &self.fast_loop
            && let Some((cl, cr, v_q, v_qa, v_qb, v_qok)) = fl.q_cache
            && cl == left.index() as u32
            && cr == right.index() as u32
        {
            let qok = self.fb.use_var(v_qok);
            let qa = self.fb.use_var(v_qa);
            let qb = self.fb.use_var(v_qb);
            let ea = self.fb.ins().icmp(IntCC::Equal, qa, a);
            let eb = self.fb.ins().icmp(IntCC::Equal, qb, b);
            let em = self.fb.ins().band(ea, eb);
            let z8 = self.iconst8(0);
            let qok_b = self.fb.ins().icmp(IntCC::NotEqual, qok, z8);
            let hit_k = self.fb.ins().band(qok_b, em);
            let hit = self.fb.create_block();
            let miss = self.fb.create_block();
            let qm = self.fb.create_block();
            self.fb.append_block_param(qm, I64);
            self.fb.ins().brif(hit_k, hit, &[], miss, &[]);
            self.fb.switch_to_block(hit);
            let qv = self.fb.use_var(v_q);
            self.fb.ins().jump(qm, &[BlockArg::Value(qv)]);
            self.fb.switch_to_block(miss);
            let qv = self.fb.ins().udiv(a, b);
            self.fb.ins().jump(qm, &[BlockArg::Value(qv)]);
            self.fb.switch_to_block(qm);
            self.fb.block_params(qm)[0]
        } else {
            self.fb.ins().udiv(a, b)
        };
        self.wr_int_dst(idst.index() as u32, q);
        // Account for the fused `ToInt` op in the batched quota so fuel,
        // `ops_left`, and `native_ops` stay bit-exact.
        let cur = self.fb.use_var(self.v.bcn);
        let b1 = self.fb.ins().iadd_imm_s(cur, -1);
        self.fb.def_var(self.v.bcn, b1);
        let nb2 = self.next_blk(i + 1);
        self.fb.ins().jump(nb2, &[]);

        self.fb.switch_to_block(slow);
        self.emit_div_float(i, fdst, left, right);
    }

    fn emit_div_float(&mut self, i: usize, dst: Reg, left: Reg, right: Reg) {
        let a = self.num_as_f64_opnd(left.index() as u32);
        let b = self.num_as_f64_opnd(right.index() as u32);
        let v = self.fb.ins().fdiv(a, b);
        self.wr_float_dst(dst.index() as u32, v);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
    }

    fn emit_farit(&mut self, i: usize, dst: Reg, left: Reg, right: Reg, o: FOp) {
        let a = self.float_opnd(left.index() as u32);
        let b = self.float_opnd(right.index() as u32);
        let v = o.emit(&mut self.fb, a, b);
        self.wr_float_dst(dst.index() as u32, v);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    fn emit_farit_imm(&mut self, i: usize, dst: Reg, left: Reg, val: i64, o: FOp) {
        let a = self.float_opnd(left.index() as u32);
        let b = self.fb.ins().f64const(f64::from_bits(val as u64));
        let v = o.emit(&mut self.fb, a, b);
        self.wr_float_dst(dst.index() as u32, v);
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }

    /// `StrEq`/`StrNe`: the (Str, Str) fast path via `bin_str`; anything else
    /// runs the op through `step` (which reaches `bin_cold` for the general
    /// pair — the interpreter's own behavior).
    fn emit_str_eval(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        dst: Reg,
        left: Reg,
        right: Reg,
        eq: bool,
    ) {
        self.flush_seq();
        self.mark_op(off, next);
        let (regs, d, l, r, e) = (
            self.regs(),
            self.iconst(dst.index() as i64),
            self.iconst(left.index() as i64),
            self.iconst(right.index() as i64),
            self.iconst8(eq as i64),
        );
        // 0 → wrote regs[dst]; 1 → both-Str fast path missed → `step`
        let k = self.hcall(H::BinStr, &[regs, d, l, r, e]).unwrap();
        let nb = self.next_blk(i);
        self.fb.ins().brif(k, self.ex.estep, &[], nb, &[]);
    }

    /// `B*` register/imm branch ops: `hit = a cc b`, then
    /// `code.ip = if hit == is_true { t } else { next }`.
    fn emit_brr(
        &mut self,
        i: usize,
        target: &BlockTarget,
        left: Reg,
        right: Option<Reg>,
        imm: Option<i64>,
        is_true: bool,
        cc: IntCC,
    ) {
        let a = self.int_opnd(left.index() as u32);
        let b = match right {
            Some(r) => self.int_opnd(r.index() as u32),
            None => self.iconst(imm.unwrap()),
        };
        let hit = self.fb.ins().icmp(cc, a, b);
        let (tb, nb) = (self.tgt_blk(target), self.next_blk(i));
        let (t, f) = if is_true { (tb, nb) } else { (nb, tb) };
        self.fb.ins().brif(hit, t, &[], f, &[]);
    }

    fn emit_brf(
        &mut self,
        i: usize,
        target: &BlockTarget,
        left: Reg,
        right: Option<Reg>,
        imm: Option<i64>,
        is_true: bool,
        cc: FloatCC,
    ) {
        let a = self.float_opnd(left.index() as u32);
        let b = match right {
            Some(r) => self.float_opnd(r.index() as u32),
            None => self.fb.ins().f64const(f64::from_bits(imm.unwrap() as u64)),
        };
        let hit = self.fb.ins().fcmp(cc, a, b);
        let (tb, nb) = (self.tgt_blk(target), self.next_blk(i));
        let (t, f) = if is_true { (tb, nb) } else { (nb, tb) };
        self.fb.ins().brif(hit, t, &[], f, &[]);
    }

    // ---- typed container access (the physics path) ----
    //
    // `(Array, Int)` index and `Instance`/`Array` field ops inline over the
    // probed layout instead of FFI-ing a helper. Every fast-path miss —
    // wrong tags, borrow-flag contention, out-of-bounds (the interpreter's
    // own indexing panics), Gc-carrying writes (the write barrier `borrow_mut`
    // performs) — routes to the same helper the op used before, so nothing
    // observable changes: the helpers hold the verbatim arm.
    //
    // Barrier rule: a `Val` store may adopt a `Gc` pointer, which requires
    // `Gc::write`'s backward barrier — that's what `borrow_mut(&ctx)` does
    // behind the helper. The inline store is only reached when the value's
    // tag is Null/Bool/Int/Float/Fn — non-Gc payloads adopt nothing, so the
    // barrier is a no-op for them and may be skipped.

    /// `regs[r]`'s discriminant widened to i64 for mask arithmetic.
    fn ld_tag64(&mut self, a: Value) -> Value {
        let t = self.ld_tag(a);
        if self.lyt.tag_size < 8 {
            self.fb.ins().uextend(I64, t)
        } else {
            t
        }
    }

    /// `tag` (i64) names a non-Gc `Val` variant → the value adopts nothing and
    /// a container write may skip `Gc::write`'s barrier.
    fn is_non_gc_tag(&mut self, t64: Value) -> Value {
        let mask: u64 = [
            self.lyt.t_null,
            self.lyt.t_bool,
            self.lyt.t_int,
            self.lyt.t_float,
            self.lyt.t_fn,
        ]
        .iter()
        .map(|t| {
            assert!(*t < 64, "Val discriminant exceeds mask domain");
            1u64 << t
        })
        .sum();
        let m = self.iconst(mask as i64);
        let one = self.iconst(1);
        let bit = self.fb.ins().ishl(one, t64);
        let hit = self.fb.ins().band(bit, m);
        // guard the shift domain: a tag >= 64 can't be a real discriminant,
        // but a masked-out answer must be *certain*, not just plausible
        let inr = self.fb.ins().icmp_imm_u(IntCC::UnsignedLessThan, t64, 64);
        let nz = self.fb.ins().icmp_imm_u(IntCC::NotEqual, hit, 0);
        self.fb.ins().band(nz, inr)
    }

    /// Load a container's `RefCell` borrow flag; returns the `flag passes`
    /// condition (`mutable` picks `borrow_mut`'s flag==0 precondition, reads
    /// `borrow()`'s flag>=0). Folded into the elem-access `brif` — a failed
    /// flag routes to `slow`, where the helper's own `borrow`/`borrow_mut`
    /// reproduces the panic.
    fn borrow_ok(&mut self, gc: Value, flag_off: usize, mutable: bool) -> Value {
        let flag = self.fb.ins().load(I64, tf(), gc, flag_off as i32);
        let z = self.iconst(0);
        let cc = if mutable {
            IntCC::Equal
        } else {
            IntCC::SignedGreaterThanOrEqual
        };
        self.fb.ins().icmp(cc, flag, z)
    }

    /// `*dst = data[slot]` under `pre && slot < len` — the shared tail of the
    /// container reads. A miss → `slow` (the helper/indexing panic lives
    /// there). `pre` carries the borrow-flag (and Fields-tag / non-Gc)
    /// checks, folded into the same `brif` so the fast path is one branch.
    /// Also refreshes `dst`'s scalar shadows: `GetField`/`GetIndex` dsts are
    /// `W::DynCheck`-eligible, so a hit keeps float temps in registers.
    #[allow(clippy::too_many_arguments)]
    fn read_elem(
        &mut self,
        i: usize,
        dst: Reg,
        slot: Value,
        len: Value,
        data: Value,
        pre: Value,
        slow: Block,
    ) {
        let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, slot, len);
        let k = self.fb.ins().band(pre, inb);
        let good = self.fb.create_block();
        self.fb.ins().brif(k, good, &[], slow, &[]);
        self.fb.switch_to_block(good);
        let off = self.fb.ins().imul_imm_s(slot, self.lyt.val_size as i64);
        let sa = self.fb.ins().iadd(data, off);
        let d = dst.index() as u32;
        if self.v.int.contains_key(&d) || self.v.float.contains_key(&d) {
            // DynCheck shadow refresh: tag-probe the loaded elem, keep the
            // payload in `sv` + `ok` for downstream scalar ops.
            let t = self.ld_tag(sa);
            if let Some(&(sv, ok)) = self.v.int.get(&d) {
                let want = self.tconst(self.lyt.t_int);
                let k = self.fb.ins().icmp(IntCC::Equal, t, want);
                let pv = self.fb.ins().load(I64, tf(), sa, self.lyt.val_pay as i32);
                self.fb.def_var(sv, pv);
                self.fb.def_var(ok, k);
            }
            if let Some(&(sv, ok)) = self.v.float.get(&d) {
                let want = self.tconst(self.lyt.t_float);
                let k = self.fb.ins().icmp(IntCC::Equal, t, want);
                let pv = self.fb.ins().load(F64, tf(), sa, self.lyt.val_pay as i32);
                self.fb.def_var(sv, pv);
                self.fb.def_var(ok, k);
            }
        }
        let regs = self.regs();
        let dd = self.vaddr(regs, d);
        self.cpy_val(dd, sa);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
    }

    /// `data[slot] = *srcv` under `pre && slot < len` — the shared tail of the
    /// container writes.
    fn write_elem(
        &mut self,
        i: usize,
        slot: Value,
        len: Value,
        data: Value,
        srcv: Value,
        pre: Value,
        slow: Block,
    ) {
        let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, slot, len);
        let k = self.fb.ins().band(pre, inb);
        let good = self.fb.create_block();
        self.fb.ins().brif(k, good, &[], slow, &[]);
        self.fb.switch_to_block(good);
        let off = self.fb.ins().imul_imm_s(slot, self.lyt.val_size as i64);
        let sa = self.fb.ins().iadd(data, off);
        self.cpy_val(sa, srcv);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
    }

    /// `(v, ok) = match regs[r] { Int(v) => (v, true), _ => (0, false) }` for
    /// every int shadow, and the same for every float shadow: the shadows
    /// as the canonical registers at `regs` hold them now. Run at body
    /// entry and after an op the interpreter ran (`estep`).
    fn reload_shadows(&mut self, regs: Value) {
        let z64 = self.iconst(0);
        let mut int_keys: Vec<u32> = self.v.int.keys().copied().collect();
        int_keys.sort_unstable();
        for r in int_keys {
            let (sv, ok) = self.v.int[&r];
            let a = self.vaddr(regs, r);
            let t = self.ld_tag(a);
            let want = self.tconst(self.lyt.t_int);
            let k = self.fb.ins().icmp(IntCC::Equal, t, want);
            let v = self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32);
            let sv0 = self.fb.ins().select(k, v, z64);
            self.fb.def_var(sv, sv0);
            self.fb.def_var(ok, k);
        }
        let mut float_keys: Vec<u32> = self.v.float.keys().copied().collect();
        float_keys.sort_unstable();
        for r in float_keys {
            let (sv, ok) = self.v.float[&r];
            let a = self.vaddr(regs, r);
            let t = self.ld_tag(a);
            let want = self.tconst(self.lyt.t_float);
            let k = self.fb.ins().icmp(IntCC::Equal, t, want);
            let v = self.fb.ins().load(F64, tf(), a, self.lyt.val_pay as i32);
            let zf = self.fb.ins().f64const(0.0);
            let sv0 = self.fb.ins().select(k, v, zf);
            self.fb.def_var(sv, sv0);
            self.fb.def_var(ok, k);
        }
    }

    /// The `ArrayStore` behind a typed-list `Val` at `sa` whose tag is
    /// `st`: branches to `slow` unless the tag is `IntArray`/`FloatArray`
    /// and the borrow flag allows the access, then returns a pointer to the
    /// `ArrayStore` itself.
    fn seq_store(&mut self, st: Value, sa: Value, mutable: bool, slow: Block) -> Value {
        let tf_ = self.tconst(self.lyt.t_floatarray);
        let ti_ = self.tconst(self.lyt.t_intarray);
        let isf = self.fb.ins().icmp(IntCC::Equal, st, tf_);
        let isi = self.fb.ins().icmp(IntCC::Equal, st, ti_);
        let isseq = self.fb.ins().bor(isf, isi);
        let seqb = self.fb.create_block();
        self.fb.ins().brif(isseq, seqb, &[], slow, &[]);
        self.fb.switch_to_block(seqb);
        let gc = self.fb.ins().load(I64, tf(), sa, self.lyt.seq_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag_s, mutable);
        let okb = self.fb.create_block();
        self.fb.ins().brif(fok, okb, &[], slow, &[]);
        self.fb.switch_to_block(okb);
        self.fb.ins().iadd_imm_s(gc, self.lyt.rl_seq as i64)
    }

    /// The `ArrayStore` discriminant type matching `as_tsz`.
    fn seq_tag_ty(&self) -> Type {
        match self.lyt.as_tsz {
            1 => I8,
            2 => types::I16,
            4 => I32,
            8 => I64,
            d => unreachable!("bad ArrayStore tag width {d}"),
        }
    }

    /// The `ArrayStore` discriminant at `store`, and the probed constants
    /// for `Ints` and `Floats` at the same width.
    fn seq_kind(&mut self, store: Value) -> (Value, Value, Value) {
        let ty = self.seq_tag_ty();
        let tag = self.fb.ins().load(ty, tf(), store, self.lyt.as_tag as i32);
        let ints = self.fb.ins().iconst(ty, self.lyt.as_ints as i64);
        let floats = self.fb.ins().iconst(ty, self.lyt.as_floats as i64);
        let isi = self.fb.ins().icmp(IntCC::Equal, tag, ints);
        let isf = self.fb.ins().icmp(IntCC::Equal, tag, floats);
        (tag, isi, isf)
    }

    /// Inline `Op::Len` for `Val::Array` and compact `ArrayStore` sequences
    /// (`Empty`, `Ints`, `Floats`, `U8`, `U16`, `U32`, `I32`, `F32`, `Bits`).
    /// Everything else (`Vals`, `Range`, `View`, `Dict`, `Str`, `Int`, borrow
    /// contention) goes through the cold `H::Len` helper verbatim.
    fn emit_len(&mut self, i: usize, off: usize, next: usize, dst: Reg, src: Reg) {
        if let Some(fl) = &self.fast_loop
            && let Some(hs) = fl.seqs.get(&(src.index() as u32)).copied()
        {
            self.wr_int_dst(dst.index() as u32, hs.vl);
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
            return;
        }
        let slow = self.fb.create_block();
        self.fb.set_cold_block(slow);
        let done = self.fb.create_block();
        self.fb.append_block_param(done, I64);

        let sa = self.val_ptr(src.index() as u32);
        let st = self.ld_tag(sa);
        let tarr = self.tconst(self.lyt.t_array);
        let isarr = self.fb.ins().icmp(IntCC::Equal, st, tarr);
        let arrb = self.fb.create_block();
        let notarr = self.fb.create_block();
        self.fb.ins().brif(isarr, arrb, &[], notarr, &[]);

        self.fb.switch_to_block(arrb);
        let gc = self.fb.ins().load(I64, tf(), sa, self.lyt.arr_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag, false);
        let arr_ok = self.fb.create_block();
        self.fb.ins().brif(fok, arr_ok, &[], slow, &[]);
        self.fb.switch_to_block(arr_ok);
        let vl = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_len) as i32);
        self.fb.ins().jump(done, &[BlockArg::Value(vl)]);

        self.fb.switch_to_block(notarr);
        let store = self.seq_store(st, sa, false, slow);
        let ty = self.seq_tag_ty();
        let tag = self.fb.ins().load(ty, tf(), store, self.lyt.as_tag as i32);

        let cases = [
            (self.lyt.as_u16, Some(self.lyt.as_u16_vec + self.lyt.vec_len)),
            (self.lyt.as_bits, Some(self.lyt.as_bits_len)),
            (self.lyt.as_ints, Some(self.lyt.as_ints_vec + self.lyt.vec_len)),
            (
                self.lyt.as_floats,
                Some(self.lyt.as_floats_vec + self.lyt.vec_len),
            ),
            (self.lyt.as_u8, Some(self.lyt.as_u8_vec + self.lyt.vec_len)),
            (self.lyt.as_u32, Some(self.lyt.as_u32_vec + self.lyt.vec_len)),
            (self.lyt.as_i32, Some(self.lyt.as_i32_vec + self.lyt.vec_len)),
            (self.lyt.as_f32, Some(self.lyt.as_f32_vec + self.lyt.vec_len)),
            (self.lyt.as_empty, None),
        ];
        for (disc, len_off) in cases {
            let want = self.fb.ins().iconst(ty, disc as i64);
            let eq = self.fb.ins().icmp(IntCC::Equal, tag, want);
            let hit = self.fb.create_block();
            let miss = self.fb.create_block();
            self.fb.ins().brif(eq, hit, &[], miss, &[]);
            self.fb.switch_to_block(hit);
            let vl = match len_off {
                Some(lo) => self.fb.ins().load(I64, tf(), store, lo as i32),
                None => self.iconst(0),
            };
            self.fb.ins().jump(done, &[BlockArg::Value(vl)]);
            self.fb.switch_to_block(miss);
        }
        self.fb.ins().jump(slow, &[]);

        self.fb.switch_to_block(done);
        let vl = self.fb.block_params(done)[0];
        self.wr_int_dst(dst.index() as u32, vl);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);

        self.fb.switch_to_block(slow);
        self.flush_seq();
        self.mark_op(off, next);
        let (regs, s, v) = (
            self.regs(),
            self.iconst(src.index() as i64),
            self.fb.ins().stack_addr(I64, self.slot_i, 0),
        );
        let k = self.hcall(H::Len, &[regs, s, v, self.env.out]).unwrap();
        let w = self.fb.create_block();
        self.fb.ins().brif(k, self.ex.eret, &[], w, &[]);
        self.fb.switch_to_block(w);
        let v = self.fb.ins().stack_load(I64, I64, self.slot_i, 0);
        self.wr_int_dst(dst.index() as u32, v);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
    }

    /// `(len, data)` of the `Vec<i64>`/`Vec<f64>` at `store + vec_off`.
    fn seq_vec(&mut self, store: Value, vec_off: usize) -> (Value, Value) {
        let vp = self
            .fb
            .ins()
            .load(I64, tf(), store, (vec_off + self.lyt.vec_ptr) as i32);
        let vl = self
            .fb
            .ins()
            .load(I64, tf(), store, (vec_off + self.lyt.vec_len) as i32);
        (vl, vp)
    }

    /// `regs[dst] = list[idx]` for a typed list holding `Ints`/`Floats`/
    /// `U8`/`U16`/`U32`/`I32`/`F32`/`Bits`: the raw element is loaded and
    /// boxed straight into `dst` (and into its scalar shadow, when it has
    /// one). Any other store kind, a borrowed list or an index out of range
    /// goes to `slow`, where the helper raises or demotes exactly as the
    /// interpreter does.
    fn read_seq_elem(&mut self, i: usize, dst: Reg, st: Value, sa: Value, iv: Value, slow: Block) {
        let store = self.seq_store(st, sa, false, slow);
        let ty = self.seq_tag_ty();
        let tag = self.fb.ins().load(ty, tf(), store, self.lyt.as_tag as i32);
        let d = dst.index() as u32;

        // ---- Bits (packed bools) ----
        let c_bits = self.fb.ins().iconst(ty, self.lyt.as_bits as i64);
        let is_bits = self.fb.ins().icmp(IntCC::Equal, tag, c_bits);
        let b_blk = self.fb.create_block();
        let not_bits = self.fb.create_block();
        self.fb.ins().brif(is_bits, b_blk, &[], not_bits, &[]);
        self.fb.switch_to_block(b_blk);
        let vl = self
            .fb
            .ins()
            .load(I64, tf(), store, self.lyt.as_bits_len as i32);
        let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, iv, vl);
        let bgood = self.fb.create_block();
        self.fb.ins().brif(inb, bgood, &[], slow, &[]);
        self.fb.switch_to_block(bgood);
        let vp = self
            .fb
            .ins()
            .load(I64, tf(), store, (self.lyt.as_bits_vec + self.lyt.vec_ptr) as i32);
        let widx = self.fb.ins().ushr_imm_u(iv, 6);
        let woff = self.fb.ins().ishl_imm_s(widx, 3);
        let wa = self.fb.ins().iadd(vp, woff);
        let word = self.fb.ins().load(I64, tf(), wa, 0);
        let bit_pos = self.fb.ins().band_imm_u(iv, 63);
        let shifted = self.fb.ins().ushr(word, bit_pos);
        let bit64 = self.fb.ins().band_imm_u(shifted, 1);
        let bit8 = self.fb.ins().ireduce(I8, bit64);
        let regs = self.regs();
        let da = self.vaddr(regs, d);
        self.st_bool(da, bit8);
        self.seq_shadows(d, None, None);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);

        // ---- Compact unsigned/signed integer arrays ----
        self.fb.switch_to_block(not_bits);
        let int_cases = [
            (self.lyt.as_u16, self.lyt.as_u16_vec, 1u32, false, 16u32),
            (self.lyt.as_u8, self.lyt.as_u8_vec, 0u32, false, 8u32),
            (self.lyt.as_u32, self.lyt.as_u32_vec, 2u32, false, 32u32),
            (self.lyt.as_ints, self.lyt.as_ints_vec, 3u32, false, 64u32),
            (self.lyt.as_i32, self.lyt.as_i32_vec, 2u32, true, 32u32),
        ];
        for (disc, vec_off, shift, signed, bits) in int_cases {
            let want = self.fb.ins().iconst(ty, disc as i64);
            let eq = self.fb.ins().icmp(IntCC::Equal, tag, want);
            let hit = self.fb.create_block();
            let miss = self.fb.create_block();
            self.fb.ins().brif(eq, hit, &[], miss, &[]);
            self.fb.switch_to_block(hit);
            let (vl, vp) = self.seq_vec(store, vec_off);
            let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, iv, vl);
            let good = self.fb.create_block();
            self.fb.ins().brif(inb, good, &[], slow, &[]);
            self.fb.switch_to_block(good);
            let off = if shift == 0 {
                iv
            } else {
                self.fb.ins().ishl_imm_s(iv, shift as i64)
            };
            let ea = self.fb.ins().iadd(vp, off);
            let ivl = match (bits, signed) {
                (8, false) => self.fb.ins().uload8(I64, tf(), ea, 0),
                (16, false) => self.fb.ins().uload16(I64, tf(), ea, 0),
                (32, false) => self.fb.ins().uload32(tf(), ea, 0),
                (32, true) => self.fb.ins().sload32(tf(), ea, 0),
                (64, _) => self.fb.ins().load(I64, tf(), ea, 0),
                _ => unreachable!(),
            };
            let regs = self.regs();
            let da = self.vaddr(regs, d);
            self.st_int(da, ivl);
            self.seq_shadows(d, None, Some(ivl));
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
            self.fb.switch_to_block(miss);
        }

        // ---- Floats ----
        let c_f64 = self.fb.ins().iconst(ty, self.lyt.as_floats as i64);
        let isf = self.fb.ins().icmp(IntCC::Equal, tag, c_f64);
        let fb_ = self.fb.create_block();
        let notf = self.fb.create_block();
        self.fb.ins().brif(isf, fb_, &[], notf, &[]);
        self.fb.switch_to_block(fb_);
        let (vl, vp) = self.seq_vec(store, self.lyt.as_floats_vec);
        let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, iv, vl);
        let fgood = self.fb.create_block();
        self.fb.ins().brif(inb, fgood, &[], slow, &[]);
        self.fb.switch_to_block(fgood);
        let off = self.fb.ins().ishl_imm_s(iv, 3);
        let ea = self.fb.ins().iadd(vp, off);
        let fv = self.fb.ins().load(F64, tf(), ea, 0);
        let regs = self.regs();
        let da = self.vaddr(regs, d);
        self.st_float(da, fv);
        self.seq_shadows(d, Some(fv), None);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);

        // ---- F32 ----
        self.fb.switch_to_block(notf);
        let c_f32 = self.fb.ins().iconst(ty, self.lyt.as_f32 as i64);
        let isf32 = self.fb.ins().icmp(IntCC::Equal, tag, c_f32);
        let f32b = self.fb.create_block();
        self.fb.ins().brif(isf32, f32b, &[], slow, &[]);
        self.fb.switch_to_block(f32b);
        let (vl, vp) = self.seq_vec(store, self.lyt.as_f32_vec);
        let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, iv, vl);
        let f32good = self.fb.create_block();
        self.fb.ins().brif(inb, f32good, &[], slow, &[]);
        self.fb.switch_to_block(f32good);
        let off = self.fb.ins().ishl_imm_s(iv, 2);
        let ea = self.fb.ins().iadd(vp, off);
        let fv32 = self.fb.ins().load(types::F32, tf(), ea, 0);
        let fv = self.fb.ins().fpromote(F64, fv32);
        let regs = self.regs();
        let da = self.vaddr(regs, d);
        self.st_float(da, fv);
        self.seq_shadows(d, Some(fv), None);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
    }

    /// After a typed-list read wrote `regs[d]`: a scalar shadow of the
    /// element's own kind takes the value; a shadow of the other kind is
    /// marked stale, so `regs[d]` is what later ops read.
    fn seq_shadows(&mut self, d: u32, fv: Option<Value>, iv: Option<Value>) {
        if let Some(&(sv, ok)) = self.v.float.get(&d) {
            let flag = if let Some(v) = fv {
                self.fb.def_var(sv, v);
                1
            } else {
                0
            };
            let k = self.iconst8(flag);
            self.fb.def_var(ok, k);
        }
        if let Some(&(sv, ok)) = self.v.int.get(&d) {
            let flag = if let Some(v) = iv {
                self.fb.def_var(sv, v);
                1
            } else {
                0
            };
            let k = self.iconst8(flag);
            self.fb.def_var(ok, k);
        }
    }

    /// `list[idx] = regs[value]` for a typed list: a `Val::Float` into
    /// `Floats` or a `Val::Int` into `Ints` is a raw 8-byte store (no Gc
    /// pointer, so no write barrier). Every other case, a store that would
    /// demote among them, goes to `slow`.
    fn write_seq_elem(
        &mut self,
        i: usize,
        st: Value,
        sa: Value,
        iv: Value,
        va: Value,
        slow: Block,
    ) {
        let store = self.seq_store(st, sa, true, slow);
        let (_tag, isi, isf) = self.seq_kind(store);
        let vt = self.ld_tag(va);
        let tfl = self.tconst(self.lyt.t_float);
        let tin = self.tconst(self.lyt.t_int);
        let vf = self.fb.ins().icmp(IntCC::Equal, vt, tfl);
        let vi = self.fb.ins().icmp(IntCC::Equal, vt, tin);
        let fcase = self.fb.ins().band(isf, vf);
        let icase = self.fb.ins().band(isi, vi);
        let fb_ = self.fb.create_block();
        let notf = self.fb.create_block();
        self.fb.ins().brif(fcase, fb_, &[], notf, &[]);
        // ---- Floats ← Float ----
        self.fb.switch_to_block(fb_);
        let (vl, vp) = self.seq_vec(store, self.lyt.as_floats_vec);
        let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, iv, vl);
        let fgood = self.fb.create_block();
        self.fb.ins().brif(inb, fgood, &[], slow, &[]);
        self.fb.switch_to_block(fgood);
        let off = self.fb.ins().imul_imm_s(iv, 8);
        let ea = self.fb.ins().iadd(vp, off);
        let fv = self.fb.ins().load(F64, tf(), va, self.lyt.val_pay as i32);
        self.fb.ins().store(tf(), fv, ea, 0);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
        // ---- Ints ← Int ----
        self.fb.switch_to_block(notf);
        let ib_ = self.fb.create_block();
        self.fb.ins().brif(icase, ib_, &[], slow, &[]);
        self.fb.switch_to_block(ib_);
        let (vl, vp) = self.seq_vec(store, self.lyt.as_ints_vec);
        let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, iv, vl);
        let igood = self.fb.create_block();
        self.fb.ins().brif(inb, igood, &[], slow, &[]);
        self.fb.switch_to_block(igood);
        let off = self.fb.ins().imul_imm_s(iv, 8);
        let ea = self.fb.ins().iadd(vp, off);
        let ivl = self.fb.ins().load(I64, tf(), va, self.lyt.val_pay as i32);
        self.fb.ins().store(tf(), ivl, ea, 0);
        let nb = self.next_blk(i);
        self.fb.ins().jump(nb, &[]);
    }

    /// `(len, data)` of an `Instance`'s `Fields` at `fp`, restricted to the
    /// `Inline` variant: returns the `(len, data, isinl)` triple so callers
    /// fold the tag check into the access `brif`; `Spilled` therefore routes
    /// to `slow`, where the helper's `Fields` `Index` covers it identically.
    /// The `len` byte sits inside the enum's allocation either way, so the
    /// unconditional load is safe.
    fn fields_inline(&mut self, fp: Value) -> (Value, Value, Value) {
        let fty = match self.lyt.fld_tsz {
            1 => I8,
            2 => types::I16,
            4 => I32,
            8 => I64,
            d => unreachable!("bad Fields tag width {d}"),
        };
        let ftag = self.fb.ins().load(fty, tf(), fp, self.lyt.fld_tag as i32);
        let want = self.fb.ins().iconst(fty, self.lyt.fld_inline as i64);
        let isinl = self.fb.ins().icmp(IntCC::Equal, ftag, want);
        let l8 = self.fb.ins().load(I8, tf(), fp, self.lyt.fld_len as i32);
        let len = self.fb.ins().uextend(I64, l8);
        let data = self.fb.ins().iadd_imm_s(fp, self.lyt.fld_data as i64);
        (len, data, isinl)
    }

    /// `Op::GetIndex` — inline `(Array, Int)`; `kind == Option` and every
    /// miss go through the `mj_get_index` helper.
    fn emit_get_index(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        dst: Reg,
        set: Reg,
        index: Reg,
        kind: AccessKind,
    ) {
        if kind == AccessKind::Direct
            && let Some((hs, skip_bounds, retry_blk)) = self.fast_loop.as_ref().and_then(|fl| {
                fl.seqs.get(&(set.index() as u32)).copied().map(|hs| {
                    let skip = fl.bound_check.is_some_and(|(fidx, _, farr)| {
                        farr == set.index() as u32 && fidx == index.index() as u32
                    });
                    (hs, skip, fl.retry_tramps[&i])
                })
            })
        {
            let iv = self.int_opnd(index.index() as u32);
            if !skip_bounds {
                let inb = self.fb.ins().icmp(IntCC::UnsignedLessThan, iv, hs.vl);
                let okb = self.fb.create_block();
                self.fb.ins().brif(inb, okb, &[], retry_blk, &[]);
                self.fb.switch_to_block(okb);
            }
            let d = dst.index() as u32;
            match hs.int_kind {
                None => {
                    // Statically verified `ArrayStore::Bits`.
                    let widx = self.fb.ins().ushr_imm_u(iv, 6);
                    let woff = self.fb.ins().ishl_imm_s(widx, 3);
                    let wa = self.fb.ins().iadd(hs.vp, woff);
                    let word = self.fb.ins().load(I64, tf(), wa, 0);
                    let bit_pos = self.fb.ins().band_imm_u(iv, 63);
                    let shifted = self.fb.ins().ushr(word, bit_pos);
                    let bit64 = self.fb.ins().band_imm_u(shifted, 1);
                    let bit8 = self.fb.ins().ireduce(I8, bit64);
                    let regs = self.regs();
                    let da = self.vaddr(regs, d);
                    self.st_bool(da, bit8);
                    self.seq_shadows(d, None, None);
                    self.last_bool = Some((d, bit8));
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
                Some(kind_v) => {
                    let done = self.fb.create_block();
                    self.fb.append_block_param(done, I64);
                    for (kid, shift, bits) in [
                        (FAST_SEQ_U16, 1i64, 16u32),
                        (FAST_SEQ_U8, 0i64, 8u32),
                        (FAST_SEQ_U32, 2i64, 32u32),
                        (FAST_SEQ_INTS, 3i64, 64u32),
                    ] {
                        let is_last = kid == FAST_SEQ_INTS;
                        let hit = if is_last {
                            None
                        } else {
                            let kv = self.iconst8(kid);
                            let eq = self.fb.ins().icmp(IntCC::Equal, kind_v, kv);
                            let h = self.fb.create_block();
                            let m = self.fb.create_block();
                            self.fb.ins().brif(eq, h, &[], m, &[]);
                            self.fb.switch_to_block(h);
                            Some(m)
                        };
                        let off_b = if shift == 0 {
                            iv
                        } else {
                            self.fb.ins().ishl_imm_s(iv, shift)
                        };
                        let ea = self.fb.ins().iadd(hs.vp, off_b);
                        let ivl = match bits {
                            8 => self.fb.ins().uload8(I64, tf(), ea, 0),
                            16 => self.fb.ins().uload16(I64, tf(), ea, 0),
                            32 => self.fb.ins().uload32(tf(), ea, 0),
                            64 => self.fb.ins().load(I64, tf(), ea, 0),
                            _ => unreachable!(),
                        };
                        self.fb.ins().jump(done, &[BlockArg::Value(ivl)]);
                        if let Some(m) = hit {
                            self.fb.switch_to_block(m);
                        }
                    }
                    self.fb.switch_to_block(done);
                    let ivl = self.fb.block_params(done)[0];
                    // Shadow-only write inside the hoisted fast loop; exit and
                    // retry trampolines flush all shadows back to `regs`.
                    self.wr_int_dst(d, ivl);
                    let nb = self.next_blk(i);
                    self.fb.ins().jump(nb, &[]);
                }
            }
            return;
        }
        if kind != AccessKind::Direct {
            let (regs, d, s, ii, kk) = (
                self.regs(),
                self.iconst(dst.index() as i64),
                self.iconst(set.index() as i64),
                self.iconst(index.index() as i64),
                self.iconst8(kind as i64),
            );
            return self.helper_op_read(
                i,
                off,
                next,
                H::GetIndex,
                &[
                    regs,
                    d,
                    s,
                    ii,
                    kk,
                    self.env.ctx0,
                    self.env.ctx1,
                    self.env.out,
                ],
                dst,
            );
        }
        // No `flush_seq`/`mark_op` on the fast path: the only `regs` slot read
        // here is `set` (materialized by `val_ptr`), `estep` marks from
        // `cur_ip` and re-flushes, and the `slow` helper re-marks anyway.
        let slow = self.fb.create_block();
        self.fb.set_cold_block(slow);
        let sa = self.val_ptr(set.index() as u32);
        let st = self.ld_tag(sa);
        let tarr = self.tconst(self.lyt.t_array);
        let isarr = self.fb.ins().icmp(IntCC::Equal, st, tarr);
        let arrb = self.fb.create_block();
        let notarr = self.fb.create_block();
        self.fb.ins().brif(isarr, arrb, &[], notarr, &[]);
        self.fb.switch_to_block(arrb);
        // index must be Int — a shadow/tag miss runs the op under `step`,
        // which reaches the same `get_index` arm
        let iv = self.int_opnd(index.index() as u32);
        let gc = self.fb.ins().load(I64, tf(), sa, self.lyt.arr_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag, false);
        let vp = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_ptr) as i32);
        let vl = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_len) as i32);
        self.read_elem(i, dst, iv, vl, vp, fok, slow);
        // ---- dict[str] direct lookup (no flush_seq / estep / reload) ----
        self.fb.switch_to_block(notarr);
        let tdict = self.tconst(self.lyt.t_dict);
        let isdict = self.fb.ins().icmp(IntCC::Equal, st, tdict);
        let dictb = self.fb.create_block();
        let notdict = self.fb.create_block();
        self.fb.ins().brif(isdict, dictb, &[], notdict, &[]);
        self.fb.switch_to_block(dictb);
        let ia = self.val_ptr(index.index() as u32);
        let it = self.ld_tag(ia);
        let tstr = self.tconst(self.lyt.t_str);
        let isstr = self.fb.ins().icmp(IntCC::Equal, it, tstr);
        let dictstr = self.fb.create_block();
        self.fb.ins().brif(isstr, dictstr, &[], slow, &[]);
        self.fb.switch_to_block(dictstr);
        {
            let (regs, d, s, ii) = (
                self.regs(),
                self.iconst(dst.index() as i64),
                self.iconst(set.index() as i64),
                self.iconst(index.index() as i64),
            );
            self.hcall(H::DictGetStr, &[regs, d, s, ii]);
            self.refresh_shadow(dst.index() as u32);
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
        // ---- a typed list (`IntArray`/`FloatArray` over `Ints`/`Floats`) ----
        self.fb.switch_to_block(notdict);
        let ti_ = self.tconst(self.lyt.t_intarray);
        let tf_ = self.tconst(self.lyt.t_floatarray);
        let isi = self.fb.ins().icmp(IntCC::Equal, st, ti_);
        let isf = self.fb.ins().icmp(IntCC::Equal, st, tf_);
        let isseq = self.fb.ins().bor(isi, isf);
        let seqb = self.fb.create_block();
        self.fb.ins().brif(isseq, seqb, &[], slow, &[]);
        self.fb.switch_to_block(seqb);
        let iv_seq = self.int_opnd(index.index() as u32);
        self.read_seq_elem(i, dst, st, sa, iv_seq, slow);
        // ---- slow: verbatim helper + DynCheck shadow refresh ----
        self.fb.switch_to_block(slow);
        let (regs, d, s, ii) = (
            self.regs(),
            self.iconst(dst.index() as i64),
            self.iconst(set.index() as i64),
            self.iconst(index.index() as i64),
        );
        let kk = self.iconst8(kind as i64);
        self.helper_op_read(
            i,
            off,
            next,
            H::GetIndex,
            &[
                regs,
                d,
                s,
                ii,
                kk,
                self.env.ctx0,
                self.env.ctx1,
                self.env.out,
            ],
            dst,
        );
    }

    /// `Op::SetIndex` — inline `(Array, Int, non-Gc)`; everything else goes
    /// through the `mj_set_index` helper (which carries the write barrier).
    fn emit_set_index(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        set: Reg,
        index: Reg,
        value: Reg,
    ) {
        // selective materialization instead of `flush_seq` — see
        // `emit_get_index`.
        let slow = self.fb.create_block();
        self.fb.set_cold_block(slow);
        let sa = self.val_ptr(set.index() as u32);
        let st = self.ld_tag(sa);
        let tarr = self.tconst(self.lyt.t_array);
        let isarr = self.fb.ins().icmp(IntCC::Equal, st, tarr);
        let arrb = self.fb.create_block();
        let notarr = self.fb.create_block();
        // the value is read on both paths; materialize it before the split
        let va = self.val_ptr(value.index() as u32);
        self.fb.ins().brif(isarr, arrb, &[], notarr, &[]);
        // ---- dict[str] direct update (no flush_seq / estep / reload) ----
        self.fb.switch_to_block(notarr);
        let tdict = self.tconst(self.lyt.t_dict);
        let isdict = self.fb.ins().icmp(IntCC::Equal, st, tdict);
        let dictb = self.fb.create_block();
        let notdict = self.fb.create_block();
        self.fb.ins().brif(isdict, dictb, &[], notdict, &[]);
        self.fb.switch_to_block(dictb);
        let ia = self.val_ptr(index.index() as u32);
        let it = self.ld_tag(ia);
        let tstr = self.tconst(self.lyt.t_str);
        let isstr = self.fb.ins().icmp(IntCC::Equal, it, tstr);
        let dictstr = self.fb.create_block();
        self.fb.ins().brif(isstr, dictstr, &[], slow, &[]);
        self.fb.switch_to_block(dictstr);
        {
            self.mark_op(off, next);
            let (regs, s, ii, v) = (
                self.regs(),
                self.iconst(set.index() as i64),
                self.iconst(index.index() as i64),
                self.iconst(value.index() as i64),
            );
            let k = self
                .hcall(
                    H::DictSetStr,
                    &[regs, s, ii, v, self.env.ctx0, self.env.ctx1, self.env.out],
                )
                .unwrap();
            let errb = self.fb.create_block();
            self.fb.set_cold_block(errb);
            let nb = self.next_blk(i);
            self.fb.ins().brif(k, errb, &[], nb, &[]);
            self.fb.switch_to_block(errb);
            self.flush_all_seq();
            self.fb.ins().jump(self.ex.eret, &[]);
        }
        // ---- a typed list: a raw `i64`/`f64` store of a same-kind scalar ----
        self.fb.switch_to_block(notdict);
        let ti_ = self.tconst(self.lyt.t_intarray);
        let tf_ = self.tconst(self.lyt.t_floatarray);
        let isi = self.fb.ins().icmp(IntCC::Equal, st, ti_);
        let isf = self.fb.ins().icmp(IntCC::Equal, st, tf_);
        let isseq = self.fb.ins().bor(isi, isf);
        let seqb = self.fb.create_block();
        self.fb.ins().brif(isseq, seqb, &[], slow, &[]);
        self.fb.switch_to_block(seqb);
        let iv_seq = self.int_opnd(index.index() as u32);
        self.write_seq_elem(i, st, sa, iv_seq, va, slow);
        self.fb.switch_to_block(arrb);
        let iv = self.int_opnd(index.index() as u32);
        let gc = self.fb.ins().load(I64, tf(), sa, self.lyt.arr_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag, true);
        // value must adopt no Gc pointer → the write barrier is a no-op
        let vt = self.ld_tag64(va);
        let ngc = self.is_non_gc_tag(vt);
        let pre = self.fb.ins().band(fok, ngc);
        let vp = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_ptr) as i32);
        let vl = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_len) as i32);
        self.write_elem(i, iv, vl, vp, va, pre, slow);
        // ---- slow: verbatim helper ----
        self.fb.switch_to_block(slow);
        let (regs, s, ii, v) = (
            self.regs(),
            self.iconst(set.index() as i64),
            self.iconst(index.index() as i64),
            self.iconst(value.index() as i64),
        );
        self.helper_op(
            i,
            off,
            next,
            H::SetIndex,
            &[regs, s, ii, v, self.env.ctx0, self.env.ctx1, self.env.out],
        );
    }

    /// `Op::GetField` — inline `Instance`/`Array` receivers at `kind ==
    /// Direct`; `Option` and misses go through the `mj_get_field` helper.
    #[allow(clippy::too_many_arguments)]
    fn emit_get_field(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        dst: Reg,
        src: Reg,
        slot: u32,
        kind: AccessKind,
    ) {
        if kind != AccessKind::Direct {
            let (regs, d, s, sl, kk) = (
                self.regs(),
                self.iconst(dst.index() as i64),
                self.iconst(src.index() as i64),
                self.iconst(slot as i64),
                self.iconst8(kind as i64),
            );
            return self.helper_op_read(
                i,
                off,
                next,
                H::GetField,
                &[
                    regs,
                    d,
                    s,
                    sl,
                    kk,
                    self.env.ctx0,
                    self.env.ctx1,
                    self.env.out,
                ],
                dst,
            );
        }
        // selective materialization instead of `flush_seq` — see
        // `emit_get_index`
        let slow = self.fb.create_block();
        self.fb.set_cold_block(slow);
        let ra = self.val_ptr(src.index() as u32);
        let rt = self.ld_tag(ra);
        let tinst = self.tconst(self.lyt.t_instance);
        let isinst = self.fb.ins().icmp(IntCC::Equal, rt, tinst);
        let instb = self.fb.create_block();
        let noti = self.fb.create_block();
        self.fb.ins().brif(isinst, instb, &[], noti, &[]);
        // ---- receiver is Array: `a.0.borrow()[slot]` ----
        self.fb.switch_to_block(noti);
        let tarr = self.tconst(self.lyt.t_array);
        let isarr = self.fb.ins().icmp(IntCC::Equal, rt, tarr);
        let arrb = self.fb.create_block();
        self.fb.ins().brif(isarr, arrb, &[], slow, &[]);
        self.fb.switch_to_block(arrb);
        let gc = self.fb.ins().load(I64, tf(), ra, self.lyt.arr_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag, false);
        let vp = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_ptr) as i32);
        let vl = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_len) as i32);
        let sv = self.iconst(slot as i64);
        self.read_elem(i, dst, sv, vl, vp, fok, slow);
        // ---- receiver is Instance: `i.0.borrow().fields[slot]` ----
        // (`Fields::Spilled` goes to `slow` — the helper's `Index` covers it.)
        self.fb.switch_to_block(instb);
        let gc = self.fb.ins().load(I64, tf(), ra, self.lyt.inst_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag_i, false);
        let fp = self
            .fb
            .ins()
            .iadd_imm_s(gc, (self.lyt.rl_inst + self.lyt.id_fields) as i64);
        let (len, data, isinl) = self.fields_inline(fp);
        let pre = self.fb.ins().band(fok, isinl);
        let sv = self.iconst(slot as i64);
        self.read_elem(i, dst, sv, len, data, pre, slow);
        // ---- slow: verbatim helper + DynCheck shadow refresh ----
        self.fb.switch_to_block(slow);
        let (regs, d, s, sl, kk) = (
            self.regs(),
            self.iconst(dst.index() as i64),
            self.iconst(src.index() as i64),
            self.iconst(slot as i64),
            self.iconst8(kind as i64),
        );
        self.helper_op_read(
            i,
            off,
            next,
            H::GetField,
            &[
                regs,
                d,
                s,
                sl,
                kk,
                self.env.ctx0,
                self.env.ctx1,
                self.env.out,
            ],
            dst,
        );
    }

    /// `Op::SetField` — inline `Instance`/`Array` receivers storing non-Gc
    /// values; misses and Gc-carrying values go through `mj_set_field`.
    fn emit_set_field(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        receiver: Reg,
        slot: u32,
        value: Reg,
    ) {
        // selective materialization instead of `flush_seq` — see
        // `emit_get_index`
        let slow = self.fb.create_block();
        self.fb.set_cold_block(slow);
        let ra = self.val_ptr(receiver.index() as u32);
        let rt = self.ld_tag(ra);
        // the value's tag decides whether the write needs the GC barrier —
        // checked once here, in the dominating block
        let va = self.val_ptr(value.index() as u32);
        let vt = self.ld_tag64(va);
        let ngc = self.is_non_gc_tag(vt);
        let tinst = self.tconst(self.lyt.t_instance);
        let isinst = self.fb.ins().icmp(IntCC::Equal, rt, tinst);
        let instb = self.fb.create_block();
        let noti = self.fb.create_block();
        self.fb.ins().brif(isinst, instb, &[], noti, &[]);
        // ---- receiver is Array: `a.0.borrow_mut(&ctx)[slot] = v` ----
        self.fb.switch_to_block(noti);
        let tarr = self.tconst(self.lyt.t_array);
        let isarr = self.fb.ins().icmp(IntCC::Equal, rt, tarr);
        let arrb = self.fb.create_block();
        self.fb.ins().brif(isarr, arrb, &[], slow, &[]);
        self.fb.switch_to_block(arrb);
        let gc = self.fb.ins().load(I64, tf(), ra, self.lyt.arr_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag, true);
        let pre = self.fb.ins().band(fok, ngc);
        let vp = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_ptr) as i32);
        let vl = self
            .fb
            .ins()
            .load(I64, tf(), gc, (self.lyt.rl_vec + self.lyt.vec_len) as i32);
        let sv = self.iconst(slot as i64);
        self.write_elem(i, sv, vl, vp, va, pre, slow);
        // ---- receiver is Instance: `i.0.borrow_mut(&ctx).fields[slot] = v` ----
        self.fb.switch_to_block(instb);
        let gc = self.fb.ins().load(I64, tf(), ra, self.lyt.inst_pay as i32);
        let fok = self.borrow_ok(gc, self.lyt.rl_flag_i, true);
        let fp = self
            .fb
            .ins()
            .iadd_imm_s(gc, (self.lyt.rl_inst + self.lyt.id_fields) as i64);
        let (len, data, isinl) = self.fields_inline(fp);
        let pre = self.fb.ins().band(fok, ngc);
        let pre = self.fb.ins().band(pre, isinl);
        let sv = self.iconst(slot as i64);
        self.write_elem(i, sv, len, data, va, pre, slow);
        // ---- slow: verbatim helper ----
        self.fb.switch_to_block(slow);
        let (regs, r, sl, v) = (
            self.regs(),
            self.iconst(receiver.index() as i64),
            self.iconst(slot as i64),
            self.iconst(value.index() as i64),
        );
        self.helper_op(
            i,
            off,
            next,
            H::SetField,
            &[regs, r, sl, v, self.env.ctx0, self.env.ctx1, self.env.out],
        );
    }

    /// `Move` — bcgen's flag-propagating copy for same-kind shadow pairs, the
    /// `wr_val` shape for mixed, a plain copy otherwise.
    fn emit_move(&mut self, dst: Reg, src: Reg) {
        let d = dst.index() as u32;
        let s = src.index() as u32;
        let di = self.v.int.get(&d).copied();
        let df = self.v.float.get(&d).copied();
        let si = self.v.int.get(&s).copied();
        let sf = self.v.float.get(&s).copied();
        if di.is_some() && si.is_some() {
            // `d = s; dok = sok; if !dok { wr(d, rd(s)) }`
            let (dsv, dok) = di.unwrap();
            let (ssv, sok) = si.unwrap();
            let v = self.fb.use_var(ssv);
            let k = self.fb.use_var(sok);
            self.fb.def_var(dsv, v);
            self.fb.def_var(dok, k);
            let c = self.fb.create_block();
            let w = self.fb.create_block();
            let dokv = self.fb.use_var(dok);
            self.fb.ins().brif(dokv, c, &[], w, &[]);
            self.fb.switch_to_block(w);
            let regs = self.regs();
            let vp = self.vaddr(regs, s);
            let dd = self.vaddr(regs, d);
            self.cpy_val(dd, vp);
            self.fb.ins().jump(c, &[]);
            self.fb.switch_to_block(c);
        } else if df.is_some() && sf.is_some() {
            let (dsv, dok) = df.unwrap();
            let (ssv, sok) = sf.unwrap();
            let v = self.fb.use_var(ssv);
            let k = self.fb.use_var(sok);
            self.fb.def_var(dsv, v);
            self.fb.def_var(dok, k);
            let c = self.fb.create_block();
            let w = self.fb.create_block();
            let dokv = self.fb.use_var(dok);
            self.fb.ins().brif(dokv, c, &[], w, &[]);
            self.fb.switch_to_block(w);
            let regs = self.regs();
            let vp = self.vaddr(regs, s);
            let dd = self.vaddr(regs, d);
            self.cpy_val(dd, vp);
            self.fb.ins().jump(c, &[]);
            self.fb.switch_to_block(c);
        } else if let Some(dv) = di {
            // dst int-shadowed, src not int: `match v { Int(x) => shadow, v
            // => { ok=0; wr(d,v) } }` — bcgen's `wr_val` arm.
            self.emit_move_wrv(d, s, dv, sf, true);
        } else if let Some(dv) = df {
            self.emit_move_wrv(d, s, dv, si, false);
        } else {
            // unshadowed dst: materialize a live shadow src into regs first
            let vp = self.val_ptr(s);
            let regs = self.regs();
            let dd = self.vaddr(regs, d);
            self.cpy_val(dd, vp);
        }
    }

    /// dst scalar-shadowed / src not same-kind-shadowed: probe the (possibly
    /// opposite-kind-shadowed) src for the right tag; hit → shadow write,
    /// miss → `ok = 0; wr(d, regs[s])`.
    fn emit_move_wrv(
        &mut self,
        d: u32,
        s: u32,
        dv: (Variable, Variable),
        osrc: Option<(Variable, Variable)>,
        dst_is_int: bool,
    ) {
        let (dsv, dok) = dv;
        let miss = self.fb.create_block();
        let good = self.fb.create_block();
        let done = self.fb.create_block();
        if let Some((ssv, sok)) = osrc {
            // src carries a live opposite-kind shadow → the Val is that scalar
            // → miss arm writes it through directly.
            let okv = self.fb.use_var(sok);
            let genb = self.fb.create_block();
            let fmiss = self.fb.create_block();
            self.fb.ins().brif(okv, fmiss, &[], genb, &[]);
            self.fb.switch_to_block(fmiss);
            let v = self.fb.use_var(ssv);
            let regs = self.regs();
            let dd = self.vaddr(regs, d);
            if dst_is_int {
                self.st_float(dd, v);
            } else {
                self.st_int(dd, v);
            }
            let z = self.iconst8(0);
            self.fb.def_var(dok, z);
            self.fb.ins().jump(done, &[]);
            self.fb.switch_to_block(genb);
        }
        // generic: probe the authoritative slot for the wanted tag
        let want = if dst_is_int {
            self.lyt.t_int
        } else {
            self.lyt.t_float
        };
        let regs = self.regs();
        let sa = self.vaddr(regs, s);
        let t = self.ld_tag(sa);
        let w8 = self.tconst(want);
        let k = self.fb.ins().icmp(IntCC::Equal, t, w8);
        self.fb.ins().brif(k, good, &[], miss, &[]);
        self.fb.switch_to_block(good);
        let v = self.fb.ins().load(
            if dst_is_int { I64 } else { F64 },
            tf(),
            sa,
            self.lyt.val_pay as i32,
        );
        self.fb.def_var(dsv, v);
        let one = self.iconst8(1);
        self.fb.def_var(dok, one);
        self.fb.ins().jump(done, &[]);
        self.fb.switch_to_block(miss);
        let regs = self.regs();
        let vp = self.vaddr(regs, s);
        let dd = self.vaddr(regs, d);
        self.cpy_val(dd, vp);
        let z = self.iconst8(0);
        self.fb.def_var(dok, z);
        self.fb.ins().jump(done, &[]);
        self.fb.switch_to_block(done);
    }

    /// `CallDirect`. Fast path (inline, no FFI): depth below
    /// `JIT_INLINE_CALL_DEPTH`, `thread.regs`/`thread.frames` capacity already
    /// sufficient, static arity match — then the `enter_call_regs` frame push
    /// is emitted inline over the probed layout, the callee runs as a direct
    /// native `call`, and the emitted post-call epilogue runs the driver's
    /// `Flow::Return` handling. Anything slower — capacity growth, depth cap
    /// (which must produce `Flow::Call`), or a malformed arity — routes to the
    /// `mj_call_body` megashim, unchanged.
    fn emit_call_direct(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        dst: Reg,
        body: compile::BodyId,
        args: &[Reg],
    ) {
        let cchunk = &self.chunks[body];
        // Compile-time gates: a static arity miss and a callee with captures
        // (only ever entered through `Val::Closure`) keep the megashim, which
        // reports `WrongArity` / hits the captures debug_assert exactly like
        // before. Large frames take the shim too — the unrolled Null fill
        // isn't worth it there. A callee outside this module (a tier-compiled
        // single chunk holds only itself) uses the same emitted frame push but
        // an indirect call through the live installed-body table in `BodyEnv`;
        // a zero table entry takes the megashim's ordinary `Flow::Call` path.
        let fast_ok = args.len() == cchunk.args as usize
            && cchunk.captures.is_empty()
            && (cchunk.regs as usize) <= 64;
        if fast_ok {
            return self.emit_call_direct_inline(i, off, next, dst, body, args, cchunk);
        }
        let ap = self.reg_list_slot(args);
        let nargs = args.len();
        self.flush_seq();
        // `code.ip = next; *op_ip = off` before the call (the shim's frame
        // push saves `code.ip` as the caller resume slot; errors locate via
        // op_ip).
        self.mark_op(off, next);
        // the callee draws fuel/ops_left through its own `bcn` — charge our
        // spent ops first so its reads are exact
        self.settle_seq();
        let (b, d, n) = (
            self.iconst(body.index() as i64),
            self.iconst(dst.index() as i64),
            self.iconst(nargs as i64),
        );
        let rp = self
            .hcall(
                H::CallBody,
                &[self.env.env, self.env.bodies_tbl, b, d, ap, n],
            )
            .unwrap();
        self.post_call(i, dst, rp);
    }

    /// The inline `CallDirect` fast path — see [`Em::emit_call_direct`].
    #[allow(clippy::too_many_arguments)]
    fn emit_call_direct_inline(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        dst: Reg,
        body: compile::BodyId,
        args: &[Reg],
        cchunk: &compile::Chunk,
    ) {
        let vs = self.lyt.val_size as i64;
        let fsz = self.lyt.frame_size as i64;
        self.flush_seq();
        // `code.ip = next; *op_ip = off` — on the fast path `code.ip` gets
        // overwritten with the callee offset below, but `*op_ip` locates this
        // op for any propagated error, and the slow path needs both.
        self.mark_op(off, next);
        self.settle_seq();

        // Runtime gates, all checked in the pre-branch block so the fast
        // block can reuse the loaded Vec headers:
        //   frames.len() < JIT_INLINE_CALL_DEPTH    (else Flow::Call to driver)
        //   regs.cap - regs.len >= callee.regs  (else Vec grow → shim)
        //   frames.len() < frames.cap           (ditto for the push)
        let flen = self.frames_len();
        let dcap = self.iconst(JIT_INLINE_CALL_DEPTH as i64);
        let depth_ok = self.fb.ins().icmp(IntCC::UnsignedLessThan, flen, dcap);
        let rlen = self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.regs_off + self.lyt.vec_len) as i32,
        );
        let rcap = self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.regs_off + self.lyt.vec_cap) as i32,
        );
        let slack = self.fb.ins().isub(rcap, rlen);
        let need = self.iconst(cchunk.regs as i64);
        let regs_ok = self
            .fb
            .ins()
            .icmp(IntCC::UnsignedGreaterThanOrEqual, slack, need);
        let fcap = self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.frames_off + self.lyt.vec_cap) as i32,
        );
        let frames_ok = self.fb.ins().icmp(IntCC::UnsignedLessThan, flen, fcap);
        let direct_ref = self.call_refs.get(&(body.index() as u32)).copied();
        // Cross-module callees are not linked into this cranelift module.
        // Their fast path is the identical frame push plus a `call_indirect`
        // through the dispatch entry's live body table; a zero entry means
        // the callee has not tiered yet and must use the driver path.
        let indirect_entry = if direct_ref.is_none() {
            let entry = self.fb.ins().load(
                I64,
                tf(),
                self.env.bodies_tbl,
                (body.index() * std::mem::size_of::<usize>()) as i32,
            );
            Some(entry)
        } else {
            None
        };
        let ok01 = self.fb.ins().band(depth_ok, regs_ok);
        let ok02 = self.fb.ins().band(ok01, frames_ok);
        let ok = if let Some(entry) = indirect_entry {
            let z = self.iconst(0);
            let present = self.fb.ins().icmp(IntCC::NotEqual, entry, z);
            self.fb.ins().band(ok02, present)
        } else {
            ok02
        };
        let fast = self.fb.create_block();
        let slow = self.fb.create_block();
        self.fb.set_cold_block(slow);
        self.fb.ins().brif(ok, fast, &[], slow, &[]);

        // ---- slow: the megashim handles Flow::Call-at-cap, grows, errors ----
        self.fb.switch_to_block(slow);
        let ap = self.reg_list_slot(args);
        let (b, d, n) = (
            self.iconst(body.index() as i64),
            self.iconst(dst.index() as i64),
            self.iconst(args.len() as i64),
        );
        let rp = self
            .hcall(
                H::CallBody,
                &[self.env.env, self.env.bodies_tbl, b, d, ap, n],
            )
            .unwrap();
        self.post_call(i, dst, rp);

        // ---- fast: enter_call_regs inline ----
        self.fb.switch_to_block(fast);
        let rp0 = self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.regs_off + self.lyt.vec_ptr) as i32,
        );
        // new_base = old regs.len (loaded above as `rlen`)
        let nboff = self.fb.ins().imul_imm_s(rlen, vs);
        let nwin = self.fb.ins().iadd(rp0, nboff); // callee window base
        // resize fill: `Val::Null` — only the tag byte is ever read
        let tnull = self.tconst(self.lyt.t_null);
        for k in 0..cchunk.regs as i32 {
            let a = self
                .fb
                .ins()
                .iadd_imm_s(nwin, k as i64 * vs + self.lyt.val_tag as i64);
            self.fb.ins().store(tf(), tnull, a, 0);
        }
        let nlen = self.fb.ins().iadd_imm_s(rlen, cchunk.regs as i64);
        self.fb.ins().store(
            tf(),
            nlen,
            self.env.thread,
            (self.lyt.regs_off + self.lyt.vec_len) as i32,
        );
        // arg copies: `regs[new_base + param] = regs[caller_base + arg]` —
        // both indices are compile-time constants; the caller window is
        // `v.regs` (unmoved — capacity was checked).
        let caller = self.regs();
        for (i, &pr) in cchunk.params.iter().enumerate() {
            let s = self.vaddr(caller, args[i].index() as u32);
            let d = self.vaddr(nwin, pr.index() as u32);
            self.cpy_val(d, s);
        }
        // caller frame's saved ip = resume offset (what `code.ip` held)
        let fptr = self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.frames_off + self.lyt.vec_ptr) as i32,
        );
        let fm1 = self.fb.ins().iadd_imm_s(flen, -1);
        let cfo = self.fb.ins().imul_imm_s(fm1, fsz);
        let cf = self.fb.ins().iadd(fptr, cfo);
        let nxt = self.iconst(next as i64);
        self.fb.ins().store(tf(), nxt, cf, self.lyt.frame_ip as i32);
        // push the callee frame
        let nfo = self.fb.ins().imul_imm_s(flen, fsz);
        let nf = self.fb.ins().iadd(fptr, nfo);
        let bi = self.iconst32(body.index() as i64);
        self.fb
            .ins()
            .store(tf(), bi, nf, self.lyt.frame_chunk as i32);
        let cip = self.iconst(cchunk.offset as i64);
        self.fb.ins().store(tf(), cip, nf, self.lyt.frame_ip as i32);
        let rr = self.iconst32(dst.index() as i64);
        self.fb.ins().store(tf(), rr, nf, self.lyt.frame_ret as i32);
        self.fb
            .ins()
            .store(tf(), rlen, nf, self.lyt.frame_base as i32);
        let nfl = self.fb.ins().iadd_imm_s(flen, 1);
        self.fb.ins().store(
            tf(),
            nfl,
            self.env.thread,
            (self.lyt.frames_off + self.lyt.vec_len) as i32,
        );
        // code.ip = callee chunk offset
        self.store_ip(cip);
        // the call itself — direct when the callee linked into this module,
        // indirect through the live body table when it did not. Same `env`
        // bundle either way (the callee reads its own fields out of it;
        // `env.out` is shared). Its result word either carries a fast outcome
        // or selects the memory fallback in `env.out`.
        let inst = if let Some(fref) = direct_ref {
            self.fb.ins().call(fref, &[self.env.env])
        } else {
            self.fb.ins().call_indirect(
                self.body_sigref,
                indirect_entry.expect("indirect call has a table entry"),
                &[self.env.env],
            )
        };
        let br = self.fb.inst_results(inst)[0];
        self.finish_inlined_result(i, dst, br);
    }

    /// Shared result epilogue for a callee frame this body entered inline —
    /// whether the callee was reached by a direct native call or through a
    /// megashim. Fast nonlocal words propagate unchanged; memory outcomes
    /// other than `Flow::Return` propagate through `eret`; returns pop the
    /// callee frame and deliver the value to this call's destination.
    fn finish_inlined_result(&mut self, i: usize, dst: Reg, br: Value) {
        let vs = self.lyt.val_size as i64;
        let fsz = self.lyt.frame_size as i64;
        let z = self.iconst(BODYRET_MEMORY as i64);
        let is_mem = self.fb.ins().icmp(IntCC::Equal, br, z);
        let memcheck = self.fb.create_block();
        let fastclass = self.fb.create_block();
        let resumed = self.fb.create_block();
        self.fb.ins().brif(is_mem, memcheck, &[], fastclass, &[]);

        // A fast nonlocal outcome (Next or a payload-free error) propagates
        // as the same word. Any other nonzero word is a fast integer return
        // and is consumed by this call frame below.
        self.fb.switch_to_block(fastclass);
        let nextw = self.iconst(BODYRET_NEXT as i64);
        let isnext = self.fb.ins().icmp(IntCC::Equal, br, nextw);
        let errbase = self.iconst(BODYRET_ERR_BASE as i64);
        let errrel = self.fb.ins().isub(br, errbase);
        let errlim = self.iconst(256);
        let iserr = self.fb.ins().icmp(IntCC::UnsignedLessThan, errrel, errlim);
        let isprop = self.fb.ins().bor(isnext, iserr);
        let propfast = self.fb.create_block();
        self.fb.ins().brif(isprop, propfast, &[], resumed, &[]);
        self.fb.switch_to_block(propfast);
        self.settle_seq();
        self.fb.ins().return_(&[br]);

        // Memory fallback: only `Ok(Flow::Return(_))` is consumed here; all
        // other wide outcomes propagate through the shared memory exit.
        self.fb.switch_to_block(memcheck);
        let oty = match self.lyt.out_tsz {
            1 => I8,
            2 => types::I16,
            4 => I32,
            8 => I64,
            d => unreachable!("bad out tag width {d}"),
        };
        let otag = self
            .fb
            .ins()
            .load(oty, tf(), self.env.out, self.lyt.out_tag as i32);
        let orwant = self.fb.ins().iconst(oty, self.lyt.out_ret as i64);
        let isret = self.fb.ins().icmp(IntCC::Equal, otag, orwant);
        self.fb.ins().brif(isret, resumed, &[], self.ex.eret, &[]);

        // driver's `Flow::Return` pop, inlined over the probed Frame layout:
        // pop the callee frame, truncate `regs`, restore the caller's saved
        // ip, and write the return value into the `return_reg` slot.
        self.fb.switch_to_block(resumed);
        let flen2 = self.frames_len();
        let fptr2 = self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.frames_off + self.lyt.vec_ptr) as i32,
        );
        let fm2 = self.fb.ins().iadd_imm_s(flen2, -1);
        let pfo = self.fb.ins().imul_imm_s(fm2, fsz);
        let pf = self.fb.ins().iadd(fptr2, pfo);
        let pbase = self
            .fb
            .ins()
            .load(I64, tf(), pf, self.lyt.frame_base as i32);
        let pret32 = self.fb.ins().load(I32, tf(), pf, self.lyt.frame_ret as i32);
        let pret = self.fb.ins().uextend(I64, pret32);
        self.fb.ins().store(
            tf(),
            fm2,
            self.env.thread,
            (self.lyt.frames_off + self.lyt.vec_len) as i32,
        );
        self.fb.ins().store(
            tf(),
            pbase,
            self.env.thread,
            (self.lyt.regs_off + self.lyt.vec_len) as i32,
        );
        // caller = frames[flen-2]; code.ip = caller.ip
        let fm3 = self.fb.ins().iadd_imm_s(flen2, -2);
        let cfo2 = self.fb.ins().imul_imm_s(fm3, fsz);
        let cf2 = self.fb.ins().iadd(fptr2, cfo2);
        let cip2 = self.fb.ins().load(I64, tf(), cf2, self.lyt.frame_ip as i32);
        self.store_ip(cip2);
        let cbase = self
            .fb
            .ins()
            .load(I64, tf(), cf2, self.lyt.frame_base as i32);
        // `thread.regs` may have moved under the callee — rebuild the window
        // and write the return value into `caller_base + return_reg`
        let rp2 = self.fb.ins().load(
            I64,
            tf(),
            self.env.thread,
            (self.lyt.regs_off + self.lyt.vec_ptr) as i32,
        );
        let widx = self.fb.ins().iadd(cbase, pret);
        let woff = self.fb.ins().imul_imm_s(widx, vs);
        let daddr = self.fb.ins().iadd(rp2, woff);

        let memwrite = self.fb.create_block();
        let fastwrite = self.fb.create_block();
        let writedone = self.fb.create_block();
        self.fb.ins().brif(is_mem, memwrite, &[], fastwrite, &[]);
        self.fb.switch_to_block(memwrite);
        let retp = self
            .fb
            .ins()
            .iadd_imm_s(self.env.out, self.lyt.out_ret_pay as i64);
        self.cpy_val(daddr, retp);
        self.fb.ins().jump(writedone, &[]);

        self.fb.switch_to_block(fastwrite);
        let magmask = self.iconst(BODYRET_INT_MAG_MASK as i64);
        let mag = self.fb.ins().band(br, magmask);
        let signmask = self.iconst(BODYRET_INT_SIGN as i64);
        let sign = self.fb.ins().band(br, signmask);
        let zz = self.iconst(0);
        let isneg = self.fb.ins().icmp(IntCC::NotEqual, sign, zz);
        let neg = self.fb.ins().isub(zz, mag);
        let iv = self.fb.ins().select(isneg, neg, mag);
        let d = dst.index() as u32;
        if let Some(&(sv, ok)) = self.v.int.get(&d) {
            // The common recursive-call shape: the destination is already an
            // integer-shadowed register, so the result word can become the
            // shadow directly. Memory catches up at the next ordinary flush,
            // exactly as it does after an integer arithmetic op.
            self.fb.def_var(sv, iv);
            let one = self.iconst8(1);
            self.fb.def_var(ok, one);
            if let Some(&(_, fok)) = self.v.float.get(&d) {
                let zero = self.iconst8(0);
                self.fb.def_var(fok, zero);
            }
            let fastdone = self.fb.create_block();
            self.fb.ins().jump(fastdone, &[]);
            self.fb.switch_to_block(fastdone);
            let boff2 = self.fb.ins().imul_imm_s(cbase, vs);
            let regs2 = self.fb.ins().iadd(rp2, boff2);
            self.fb.def_var(self.v.regs, regs2);
            self.rearm_seq();
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        } else {
            self.st_int(daddr, iv);
            if let Some(&(_, fok)) = self.v.float.get(&d) {
                let zero = self.iconst8(0);
                self.fb.def_var(fok, zero);
            }
            self.fb.ins().jump(writedone, &[]);
        }

        self.fb.switch_to_block(writedone);
        let boff2 = self.fb.ins().imul_imm_s(cbase, vs);
        let regs2 = self.fb.ins().iadd(rp2, boff2);
        self.fb.def_var(self.v.regs, regs2);
        self.rearm_seq();
        self.dst_refresh(i, dst, regs2);
    }

    /// `Call` — one `mj_call_dyn` hop: callee resolution (incl. the
    /// `CallTarget::Value` signature check), depth cap, enter/run.
    fn emit_call(
        &mut self,
        i: usize,
        off: usize,
        next: usize,
        dst: Reg,
        callee: Reg,
        args: &[Reg],
    ) {
        // Flush first — the shim reads the callee Val and arg slots out of
        // the window. `code.ip = next; *op_ip = off` before the call: a
        // `not_callable` error locates via `op_ip` exactly like the
        // interpreter's decoder-advanced arm.
        self.flush_seq();
        self.mark_op(off, next);
        self.settle_seq();
        let ap = self.reg_list_slot(args);
        let nargs = args.len();
        let (regs, c, d, n) = (
            self.regs(),
            self.iconst(callee.index() as i64),
            self.iconst(dst.index() as i64),
            self.iconst(nargs as i64),
        );
        let rp = self
            .hcall(
                H::CallDyn,
                &[self.env.env, self.env.bodies_tbl, regs, c, d, ap, n],
            )
            .unwrap();
        self.post_call(i, dst, rp);
    }

    /// After an inlined callee returns through the megashim. The shim only
    /// enters the frame and invokes the body; this emitted epilogue consumes
    /// the same result-word contract a direct native callee returns.
    fn post_call(&mut self, i: usize, dst: Reg, word: Value) {
        self.finish_inlined_result(i, dst, word);
    }

    /// Post-call tail: `regs[dst]` now holds the callee's return value —
    /// refresh its scalar shadow (if any) and resume at the next op.
    fn dst_refresh(&mut self, i: usize, dst: Reg, regs2: Value) {
        let d = dst.index() as u32;
        if let Some(&(sv, ok)) = self.v.int.get(&d) {
            let a = self.vaddr(regs2, d);
            let t = self.ld_tag(a);
            let want = self.tconst(self.lyt.t_int);
            let k = self.fb.ins().icmp(IntCC::Equal, t, want);
            let v = self.fb.ins().load(I64, tf(), a, self.lyt.val_pay as i32);
            let z = self.iconst(0);
            let sv0 = self.fb.ins().select(k, v, z);
            self.fb.def_var(sv, sv0);
            self.fb.def_var(ok, k);
        } else if let Some(&(sv, ok)) = self.v.float.get(&d) {
            let a = self.vaddr(regs2, d);
            let t = self.ld_tag(a);
            let want = self.tconst(self.lyt.t_float);
            let k = self.fb.ins().icmp(IntCC::Equal, t, want);
            let v = self.fb.ins().load(F64, tf(), a, self.lyt.val_pay as i32);
            let z = self.fb.ins().f64const(0.0);
            let sv0 = self.fb.ins().select(k, v, z);
            self.fb.def_var(sv, sv0);
            self.fb.def_var(ok, k);
        }
        {
            let nb = self.next_blk(i);
            self.fb.ins().jump(nb, &[]);
        }
    }
}

#[derive(Clone, Copy)]
enum FOp {
    Add,
    Sub,
    Mul,
    Mod,
}

impl FOp {
    fn emit(self, fb: &mut FunctionBuilder, a: Value, b: Value) -> Value {
        match self {
            FOp::Add => fb.ins().fadd(a, b),
            FOp::Sub => fb.ins().fsub(a, b),
            FOp::Mul => fb.ins().fmul(a, b),
            FOp::Mod => {
                // Rust `%` on f64 → `a - trunc(a/b)*b` (fmod semantics)
                let q = fb.ins().fdiv(a, b);
                let t = fb.ins().trunc(q);
                let p = fb.ins().fmul(t, b);
                fb.ins().fsub(a, p)
            }
        }
    }
}

#[cfg(test)]
mod dirty_tests {
    use super::*;

    fn sh(regs: &[u32]) -> Sh {
        Sh {
            int: regs.iter().copied().collect(),
            float: HashSet::new(),
        }
    }

    fn int_const(dst: u32) -> Op {
        Op::LoadConst {
            dst: Reg::from(dst),
            constant: Constant::Int(1),
        }
    }

    fn push() -> Op {
        Op::Push {
            array: Reg::from(90),
            value: Reg::from(91),
        }
    }

    #[test]
    fn dirty_helper_clears_prior_write() {
        let ops = vec![(0, int_const(0)), (1, push()), (2, int_const(1))];
        let sh = sh(&[0, 1]);
        let dirty = dirty_analysis(&ops, &sh);
        assert!(dirty[1].contains(0));
        assert!(!dirty[2].contains(0));
        assert!(!dirty[2].contains(1));
    }

    #[test]
    fn inline_len_and_null_eq_do_not_clear_dirty_shadows() {
        let ops = vec![
            (0, int_const(0)),
            (
                1,
                Op::Len {
                    dst: Reg::from(2),
                    src: Reg::from(3),
                },
            ),
            (
                2,
                Op::Bin {
                    dst: Reg::from(4),
                    left: Reg::from(0),
                    op: BinOp::NotEqual,
                    right: Reg::from(5),
                },
            ),
            (3, push()),
        ];
        let sh = sh(&[0, 2]);
        let dirty = dirty_analysis(&ops, &sh);
        assert!(dirty[2].contains(0));
        assert!(dirty[3].contains(0));
        assert!(dirty[3].contains(2));
    }

    #[test]
    fn dirty_merge_unions_unsynchronized_branches() {
        let ops = vec![
            (
                0,
                Op::JumpIf {
                    cond: Reg::from(80),
                    target: BlockTarget::ByteOffset(3),
                    is_true: true,
                },
            ),
            (1, int_const(0)),
            (
                2,
                Op::Jump {
                    target: BlockTarget::ByteOffset(4),
                },
            ),
            (3, int_const(1)),
            (4, push()),
        ];
        let sh = sh(&[0, 1]);
        let dirty = dirty_analysis(&ops, &sh);
        assert!(dirty[4].contains(0));
        assert!(dirty[4].contains(1));
    }

    #[test]
    fn dirty_high_registers_are_conservative() {
        let clean = Dirty::new();
        assert!(clean.contains(128));
        assert!(clean.contains(500));
        assert!(!clean.contains(127));
    }

    #[test]
    fn dirty_loop_write_survives_to_exit() {
        let ops = vec![
            (
                0,
                Op::ForNext {
                    idx: Reg::from(2),
                    bound: Reg::from(81),
                    target: BlockTarget::ByteOffset(3),
                },
            ),
            (1, push()),
            (
                2,
                Op::Jump {
                    target: BlockTarget::ByteOffset(0),
                },
            ),
            (3, int_const(0)),
        ];
        let sh = sh(&[0, 2]);
        let dirty = dirty_analysis(&ops, &sh);
        assert!(dirty[1].contains(2));
        assert!(dirty[3].contains(2));
        assert!(!dirty[3].contains(0));
    }

    #[test]
    fn quota_runs_coalesce_straight_line_and_split_at_branches_and_calls() {
        let ops = vec![
            (0, int_const(0)),
            (1, int_const(1)),
            (2, int_const(2)),
            (
                3,
                Op::JumpIf {
                    cond: Reg::from(0),
                    target: BlockTarget::ByteOffset(6),
                    is_true: true,
                },
            ),
            (4, int_const(3)),
            (
                5,
                Op::CallDirect {
                    dst: Reg::from(4),
                    body: BodyId::from(1u32),
                    args: vec![],
                },
            ),
            (6, int_const(5)),
            (7, int_const(6)),
        ];
        let off2idx: HashMap<usize, usize> =
            ops.iter().enumerate().map(|(i, (o, _))| (*o, i)).collect();
        let runs = compute_quota_runs(&ops, &off2idx);
        // 0..=3 coalesce into a 4-op run (JumpIf ends the run);
        // 4..=5 coalesce into a 2-op run (CallDirect ends the run);
        // 6..=7 coalesce into a 2-op run (branch target starts a new run).
        assert_eq!(runs, vec![4, 0, 0, 0, 2, 0, 2, 0]);
    }

    #[test]
    fn inline_len_does_not_clear_dirty_shadows() {
        assert!(!syncs_on_every_continuation(&Op::Len {
            dst: Reg::from(1),
            src: Reg::from(0),
        }));
        let ops = vec![
            (0, int_const(2)),
            (
                1,
                Op::Len {
                    dst: Reg::from(3),
                    src: Reg::from(0),
                },
            ),
            (2, push()),
        ];
        let sh = sh(&[2, 3]);
        let dirty = dirty_analysis(&ops, &sh);
        assert!(
            dirty[2].contains(2),
            "Op::Len fast path must not clear prior dirty shadows"
        );
        assert!(dirty[2].contains(3));
    }

    #[test]
    fn div_to_int_pairs_requires_straight_line_single_use() {
        let pair = |extra_read: bool| {
            let mut ops = vec![
                (
                    0,
                    Op::DivFloat {
                        dst: Reg::from(10),
                        left: Reg::from(1),
                        right: Reg::from(2),
                    },
                ),
                (
                    1,
                    Op::ToInt {
                        dst: Reg::from(11),
                        src: Reg::from(10),
                    },
                ),
            ];
            if extra_read {
                ops.push((
                    2,
                    Op::Return {
                        val: Reg::from(10),
                    },
                ));
            }
            let off2idx: HashMap<usize, usize> =
                ops.iter().enumerate().map(|(i, (o, _))| (*o, i)).collect();
            let runs = compute_quota_runs(&ops, &off2idx);
            find_div_to_int_pairs(&ops, &runs)
        };
        assert!(pair(false).contains(&0));
        assert!(!pair(true).contains(&0));
    }

    #[test]
    fn pure_loop_detects_move_aliased_seq_and_rejects_impure() {
        let build = |with_push: bool| {
            let mut ops = vec![
                (
                    0,
                    Op::Len {
                        dst: Reg::from(53),
                        src: Reg::from(4),
                    },
                ),
                (
                    1,
                    Op::GetIndex {
                        dst: Reg::from(56),
                        set: Reg::from(4),
                        index: Reg::from(17),
                        kind: AccessKind::Direct,
                    },
                ),
                (
                    2,
                    Op::Move {
                        dst: Reg::from(18),
                        src: Reg::from(56),
                    },
                ),
                (
                    3,
                    Op::ModInt {
                        dst: Reg::from(19),
                        left: Reg::from(18),
                        right: Reg::from(2),
                    },
                ),
                (
                    4,
                    Op::DivFloat {
                        dst: Reg::from(67),
                        left: Reg::from(18),
                        right: Reg::from(2),
                    },
                ),
                (
                    5,
                    Op::ToInt {
                        dst: Reg::from(68),
                        src: Reg::from(67),
                    },
                ),
                (
                    6,
                    Op::Len {
                        dst: Reg::from(58),
                        src: Reg::from(4),
                    },
                ),
            ];
            if with_push {
                ops.push((7, push()));
            }
            ops.push((
                8,
                Op::ForNext {
                    idx: Reg::from(17),
                    bound: Reg::from(53),
                    target: BlockTarget::ByteOffset(1),
                },
            ));
            let off2idx: HashMap<usize, usize> =
                ops.iter().enumerate().map(|(i, (o, _))| (*o, i)).collect();
            let runs = compute_quota_runs(&ops, &off2idx);
            let fused = find_div_to_int_pairs(&ops, &runs);
            let sh = analyze(&ops, 70);
            find_pure_loops(&ops, &off2idx, &fused, &sh)
        };
        let loops = build(false);
        assert_eq!(loops.len(), 1);
        assert_eq!(loops[0].bound_check, Some((17, 53, 4)));
        assert_eq!(loops[0].shared_div_pair, Some((18, 2)));
        assert!(build(true).is_empty());
    }
}
