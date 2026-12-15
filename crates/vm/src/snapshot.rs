//! A [`Snapshot`] is the whole paused state of a [`Vm`] cloned out of the GC arena into plain
//! data: the thread's registers and call frames, the decoder's `ip`, and every heap object still
//! reachable. [`Vm::restore`] writes one back — allocating fresh `Gc` objects for the snapshot's
//! nodes and rewiring the thread — so the program resumes exactly where the snapshot caught it.
//!
//! Why clone instead of serialize: snapshots are a host-memory structure (the replay panel's
//! checkpoint ring keeps a few dozen). They never cross a wire, so they keep `Arc<str>` and
//! `BodyId` handles rather than bytes — no encode/decode step, no format.
//!
//! Two boundary rules:
//!
//! * A snapshot belongs to the Vm **and program** it was taken on — node `BodyId`s index that
//!   program's chunks. `Vm::load_program` makes every outstanding snapshot meaningless; hosts
//!   must drop them when they swap programs (the wasm bridge keys them per slot for this).
//! * Only `regs`-reachable state survives — that's the same root set the collector keeps.
//!   `Stashed` handles are host-side and invalid after restore (`restore` resets the root set,
//!   so a stale handle fails loudly via [`Ctx::holds`] rather than silently reading an orphaned
//!   object). A `DataFrame` or `PlExpr` clones out as a node (polars shares its
//!   columns, so that is a handle copy). Values that can't be cloned out — a `GroupBy`,
//!   `DarklyImage` or `Tensor` held mid-game — make the snapshot itself fail with
//!   [`SnapError::Unshareable`]; the host's fallback is replaying inputs from frame 0.
//!
//! Sharing and cycles are preserved: every `Gc` object is a node in `nodes`, keyed by pointer
//! identity on snapshot and re-created exactly once on restore, so two aliases of one array stay
//! aliases (and `==`'s `Gc::ptr_eq` fast path still answers honestly).

use std::collections::{HashSet, VecDeque};

use gc_arena::Gc;
use rustc_hash::FxHashMap;
use shared::{BodyId, Location};

use crate::{
    Fields, Val,
    fixtures::{DebugInfo, Prints},
    heap::Frame,
    val::{DictMap, SharedStr},
    vm::Vm,
};

/// A [`Val`] as plain data. `Node(i)` indexes [`Snapshot::nodes`]; the leaf kinds are inline.
#[derive(Debug, Clone)]
pub enum SnapVal {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// `Val::Dec`, as its 64 bits.
    Dec(i64),
    /// `Val::Fn` — a program-level body, stable for the snapshot's lifetime.
    Fn(u32),
    /// Strings travel by content and re-intern on restore — `Str` equality is content-wise,
    /// so identity needn't survive (and can't: the interner dedupes).
    Str(SharedStr),
    /// `raise` payloads travel whole — a raised dict snapshots as its
    /// node, not its display text.
    Raised(Box<SnapVal>),
    /// Unboxed inline scalar value struct — carries no GC handles and restores directly.
    InlineStruct(crate::region::InlineStruct),
    Node(u32),
}

/// One heap object, children already snapped. `Closure` is immutable once created (no
/// `RefLock`), so on restore it's built whole with resolved captures — see the two-phase
/// comment in [`Vm::restore`].
#[derive(Debug, Clone)]
pub enum SnapNode {
    Array(Vec<SnapVal>),
    /// A live `IntArray`/`FloatArray` holding a primitive store — the raw
    /// elements ride the snapshot unboxed, so a typed array restores as a
    /// typed array. A typed array whose store demoted to `Vals` snapshots as
    /// `SnapNode::Array` of the *inner* handle (see `Snapper::val`) and
    /// restores as `Val::Array` — same contents, same aliasing.
    IntArray(Vec<i64>),
    FloatArray(Vec<f64>),
    /// Entries in insertion order. A string key is `SnapVal::Str`; a tuple or struct key is
    /// the node of its frozen copy (`Snapshot::frozen` lists it).
    Dict(Vec<(SnapVal, SnapVal)>),
    Instance {
        struct_id: u32,
        fields: Vec<SnapVal>,
    },
    Closure {
        function: u32,
        captures: Vec<SnapVal>,
        generator: Option<(Vec<Frame>, Vec<SnapVal>, Vec<(usize, SnapVal)>)>,
    },
    /// A data frame — polars columns are `Arc`-shared, so the clone is a
    /// handle copy, and a write after restore copies on write like any
    /// other polars mutation. Restores as a fresh object holding it.
    #[cfg(feature = "dataframe")]
    DataFrame(polars::frame::DataFrame),
    /// A query expression: immutable, cloned whole.
    #[cfg(feature = "dataframe")]
    PlExpr(polars::prelude::Expr),
}

/// A call [`Frame`] as plain data — `chunk`/`ip` are only meaningful to the snapshot's program.
#[derive(Debug, Clone)]
pub struct SnapFrame {
    pub chunk: u32,
    pub ip: usize,
    pub return_reg: u32,
    pub base: usize,
}

/// Everything [`Vm::restore`] needs to resume the thread mid-flight.
#[derive(Debug)]
pub struct Snapshot {
    /// `Decoder::ip` — the live instruction pointer (the top frame's `ip` is only a save slot).
    pub ip: usize,
    /// `ThreadState::ops_left` at snapshot time — hosts re-arm budgets per entry anyway.
    pub ops_left: u64,
    /// The flat register file — every live frame's window sits inside it.
    pub regs: Vec<SnapVal>,
    pub frames: Vec<SnapFrame>,
    pub cleanups: Vec<(usize, SnapVal)>,
    /// Heap objects in discovery order — `SnapVal::Node` indexes here.
    pub nodes: Vec<SnapNode>,
    /// `Prints`' warn-dedupe set — carries across a restore so a warn that already fired
    /// inside a per-frame loop doesn't re-fire once into the host's popovers.
    pub warned: HashSet<(Location, String)>,
    /// The nodes that were frozen: the values of `const`s, and what is inside them
    /// (`Ctx::freeze`). A restore builds new objects, and freezes these again.
    pub frozen: Vec<u32>,
}

/// Why a snapshot or restore couldn't happen.
#[derive(Debug)]
pub enum SnapError {
    /// A `regs`-reachable value can't leave the arena (a polars `DataFrame`/`Expr`/`GroupBy` or
    /// a `DarklyImage` — all host-foreign types). The host's fallback is input replay.
    Unshareable(&'static str),
    /// Restore hit a closure-capture cycle — unreachable in practice (a closure can only
    /// capture what existed when it was made), defended so the walk can't recurse forever.
    ClosureCycle,
}

impl std::fmt::Display for SnapError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SnapError::Unshareable(kind) => write!(f, "a {kind} in game state can't snapshot"),
            SnapError::ClosureCycle => write!(f, "closure capture cycle in snapshot restore"),
        }
    }
}

impl std::error::Error for SnapError {}

/// The walk's bookkeeping: `Gc` pointer → node index, plus the queue of nodes whose contents
/// still need snapping (breadth-first — a node's own children may reference the node itself).
#[derive(Default)]
struct Snapper<'gc> {
    nodes: Vec<SnapNode>,
    ids: FxHashMap<*const (), u32>,
    pending: VecDeque<(u32, Val<'gc>)>,
}

impl<'gc> Snapper<'gc> {
    /// Register `ptr`/`val` as a node (or reuse its existing index) and queue it for filling.
    fn node(&mut self, ptr: *const (), val: Val<'gc>) -> SnapVal {
        if let Some(&i) = self.ids.get(&ptr) {
            return SnapVal::Node(i);
        }
        let i = self.nodes.len() as u32;
        self.nodes.push(SnapNode::Array(Vec::new())); // placeholder, filled from `pending`
        self.ids.insert(ptr, i);
        self.pending.push_back((i, val));
        SnapVal::Node(i)
    }

    fn val(&mut self, v: Val<'gc>) -> Result<SnapVal, SnapError> {
        Ok(match v {
            Val::Null => SnapVal::Null,
            Val::Bool(b) => SnapVal::Bool(b),
            Val::Int(i) => SnapVal::Int(i),
            Val::Float(f) => SnapVal::Float(f),
            Val::Dec(d) => SnapVal::Dec(d.to_bits()),
            Val::Fn(b) => SnapVal::Fn(b.into()),
            Val::Str(s) => SnapVal::Str(SharedStr::from(s.as_str())),
            Val::Raised(s) => SnapVal::Raised(Box::new(self.val(*s)?)),
            Val::Array(a) => self.node(Gc::as_ptr(a.0) as *const (), v),
            // A demoted typed array snaps as the *inner* `Array`'s node —
            // keyed on the inner `Gc` — so a `Val::Array` handle a native
            // pulled out of it earlier (via `as_untyped_array`) snaps to the
            // same node and the alias survives restore.
            Val::IntArray(a) | Val::FloatArray(a)
                if matches!(&*a.0.borrow(), crate::val::ArrayStore::Vals(_)) =>
            {
                let crate::val::ArrayStore::Vals(inner) = &*a.0.borrow() else {
                    unreachable!()
                };
                self.node(Gc::as_ptr(inner.0) as *const (), Val::Array(*inner))
            }
            Val::IntArray(a) => self.node(Gc::as_ptr(a.0) as *const (), v),
            Val::FloatArray(a) => self.node(Gc::as_ptr(a.0) as *const (), v),
            Val::Dict(d) => self.node(Gc::as_ptr(d.0) as *const (), v),
            Val::Instance(i) => self.node(Gc::as_ptr(i.0) as *const (), v),
            Val::InlineStruct(s) => SnapVal::InlineStruct(s),
            Val::RegionInstance(_) => return Err(SnapError::Unshareable("region_instance")),
            Val::Closure(c) => self.node(Gc::as_ptr(c.0) as *const (), v),
            Val::Bytes(_) => return Err(SnapError::Unshareable("bytes")),
            // r[impl game.state.dataframe]
            #[cfg(feature = "dataframe")]
            Val::DataFrame(d) => self.node(Gc::as_ptr(d.0) as *const (), v),
            #[cfg(feature = "dataframe")]
            Val::PlExpr(e) => self.node(Gc::as_ptr(e.0) as *const (), v),
            #[cfg(feature = "dataframe")]
            Val::GroupBy(_) => return Err(SnapError::Unshareable("group_by")),
            #[cfg(feature = "darkly")]
            Val::DarklyImage(_) => return Err(SnapError::Unshareable("image")),
            #[cfg(feature = "tensor")]
            Val::Tensor(_) => return Err(SnapError::Unshareable("tensor")),
        })
    }

    /// Snap a queued node's contents into `nodes[i]` — children are copied out under a shared
    /// borrow first so the recursive `val` calls can't re-borrow the same `RefLock`.
    fn fill(&mut self, i: u32, v: Val<'gc>) -> Result<(), SnapError> {
        self.nodes[i as usize] = match v {
            Val::Array(a) => {
                let items: Vec<Val> = a.0.borrow().to_vec();
                let items = items
                    .iter()
                    .map(|&v| self.val(v))
                    .collect::<Result<_, _>>()?;
                SnapNode::Array(items)
            }
            // primitives ride unboxed; the node's tag is chosen by the store's
            // content kind (an `IntArray` holding `Floats` after a mixed-write
            // restore comes back a `FloatArray` — tags are birth hints only).
            // `Vals` never reaches here: `val` forwards demoted stores to the
            // inner `Array`'s node.
            Val::IntArray(a) | Val::FloatArray(a) => match &*a.0.borrow() {
                crate::val::ArrayStore::Empty => SnapNode::IntArray(Vec::new()),
                s @ (crate::val::ArrayStore::Bits(..) | crate::val::ArrayStore::Range(_) | crate::val::ArrayStore::View(..)) =>
                    SnapNode::Array(s.to_vals().into_iter().map(|v| self.val(v)).collect::<Result<_,_>>()?),
                s @ (crate::val::ArrayStore::U8(_) | crate::val::ArrayStore::U16(_) | crate::val::ArrayStore::U32(_)) =>
                    SnapNode::IntArray((0..s.len()).map(|i| s.integer(i).unwrap()).collect()),
                crate::val::ArrayStore::I32(v) => SnapNode::IntArray(v.iter().copied().map(i64::from).collect()),
                crate::val::ArrayStore::F32(v) => SnapNode::FloatArray(v.iter().copied().map(f64::from).collect()),
                crate::val::ArrayStore::Ints(v) => SnapNode::IntArray(v.clone()),
                crate::val::ArrayStore::Floats(v) => SnapNode::FloatArray(v.clone()),
                crate::val::ArrayStore::Vals(_) => {
                    unreachable!("demoted stores snap as the inner array's node")
                }
            },
            Val::Dict(d) => {
                let items: Vec<(Val, Val)> = d.0.borrow().iter().map(|(&k, &v)| (k, v)).collect();
                let items = items
                    .into_iter()
                    .map(|(k, v)| Ok((self.val(k)?, self.val(v)?)))
                    .collect::<Result<_, SnapError>>()?;
                SnapNode::Dict(items)
            }
            Val::Instance(inst) => {
                let (struct_id, fields): (u32, Vec<Val>) = {
                    let b = inst.0.borrow();
                    (b.struct_id, b.fields.as_slice().to_vec())
                };
                let fields = fields
                    .iter()
                    .map(|&v| self.val(v))
                    .collect::<Result<_, _>>()?;
                SnapNode::Instance { struct_id, fields }
            }
            Val::Closure(c) => {
                let (function, captures): (u32, Vec<Val>) = {
                    let data = Gc::as_ref(c.0);
                    (data.function.into(), data.captures.clone())
                };
                let captures = captures
                    .iter()
                    .map(|&v| self.val(v))
                    .collect::<Result<_, _>>()?;
                // r[impl lina.generator.snapshot]
                let generator = if let Some(thread) = c.0.generator {
                    let thread = thread.borrow();
                    let regs = thread
                        .regs
                        .iter()
                        .map(|&v| self.val(v))
                        .collect::<Result<_, _>>()?;
                    let cleanups = thread.cleanups.borrow().iter()
                        .map(|c| Ok((c.depth, self.val(c.action)?)))
                        .collect::<Result<Vec<_>, SnapError>>()?;
                    Some((thread.frames.clone(), regs, cleanups))
                } else {
                    None
                };
                SnapNode::Closure {
                    function,
                    captures,
                    generator,
                }
            }
            #[cfg(feature = "dataframe")]
            Val::DataFrame(d) => SnapNode::DataFrame(d.0.borrow().0.clone()),
            #[cfg(feature = "dataframe")]
            Val::PlExpr(e) => SnapNode::PlExpr(Gc::as_ref(e.0).0.clone()),
            _ => unreachable!("only container vals queue as nodes"),
        };
        Ok(())
    }
}

/// The restore's value resolver — `resolved[i]` memoizes each node's fresh `Gc`. Containers
/// (which hold their children through a `RefLock`) are pre-allocated empty before resolution
/// starts, so a `SnapVal::Node` pointing at one returns its handle immediately and heap cycles
/// resolve without recursion. Closures are built on demand with their captures already thawed —
/// they can't be pre-allocated (immutable) and can't cycle (a capture names an older value).
struct Thaw<'gc, 'a> {
    nodes: &'a [SnapNode],
    resolved: Vec<Option<Val<'gc>>>,
    visiting: HashSet<u32>,
    ctx: crate::Ctx<'gc>,
}

impl<'gc> Thaw<'gc, '_> {
    fn thaw(&mut self, sv: &SnapVal) -> Result<Val<'gc>, SnapError> {
        Ok(match sv {
            SnapVal::Null => Val::Null,
            SnapVal::Bool(b) => Val::Bool(*b),
            SnapVal::Int(i) => Val::Int(*i),
            SnapVal::Float(f) => Val::Float(*f),
            SnapVal::Dec(b) => Val::Dec(shared::dec::Dec::from_bits(*b)),
            SnapVal::Fn(b) => Val::Fn(BodyId::from(*b)),
            SnapVal::Str(s) => Val::Str(self.ctx.intern(s)),
            SnapVal::Raised(s) => Val::Raised(Gc::new(self.ctx.mutation(), self.thaw(s)?)),
            SnapVal::InlineStruct(s) => Val::InlineStruct(*s),
            SnapVal::Node(i) => match self.resolved[*i as usize] {
                Some(v) => v,
                None => self.thaw_closure(*i)?,
            },
        })
    }

    fn thaw_closure(&mut self, i: u32) -> Result<Val<'gc>, SnapError> {
        let SnapNode::Closure {
            function,
            captures,
            generator,
        } = &self.nodes[i as usize]
        else {
            unreachable!("pre-allocated nodes are never thawed");
        };
        if !self.visiting.insert(i) {
            return Err(SnapError::ClosureCycle);
        }
        let captures = captures
            .iter()
            .map(|sv| self.thaw(sv))
            .collect::<Result<Vec<_>, _>>()?;
        let mut c = self.ctx.new_closure(BodyId::from(*function), captures);
        if let Some((frames, regs, cleanups)) = generator {
            c = self.ctx.new_generator(c);
            let regs = regs
                .iter()
                .map(|v| self.thaw(v))
                .collect::<Result<Vec<_>, _>>()?;
            let mut thread = c.0.generator.unwrap().borrow_mut(&self.ctx);
            thread.frames = frames.clone();
            thread.regs = regs;
            *thread.cleanups.borrow_mut(&self.ctx) = cleanups.iter()
                .map(|(depth, action)| Ok(crate::heap::Cleanup { depth: *depth, action: self.thaw(action)? }))
                .collect::<Result<Vec<_>, SnapError>>()?;
        }
        self.visiting.remove(&i);
        let v = Val::Closure(c);
        self.resolved[i as usize] = Some(v);
        Ok(v)
    }
}

impl Vm {
    /// Clone the paused thread's full reachable state out of the arena. Meaningful only between
    /// dispatch runs (a host's frame boundary) — mid-op state isn't a resumable point.
    pub fn snapshot(&mut self) -> Result<Snapshot, SnapError> {
        let Vm { code, arena, .. } = self;
        let ip = code.ip;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let mut frozen = Vec::new();
            let mut snapper = Snapper::default();
            let (regs, frames, ops_left, cleanups) = {
                let t = state.thread.borrow();
                let regs = t
                    .regs
                    .iter()
                    .map(|&v| snapper.val(v))
                    .collect::<Result<Vec<_>, _>>()?;
                let frames = t
                    .frames
                    .iter()
                    .map(|f| SnapFrame {
                        chunk: f.chunk.into(),
                        ip: f.ip,
                        return_reg: f.return_reg,
                        base: f.base,
                    })
                    .collect();
                let cleanups = t.cleanups.borrow().iter()
                    .map(|c| Ok((c.depth, snapper.val(c.action)?)))
                    .collect::<Result<Vec<_>, SnapError>>()?;
                (regs, frames, t.ops_left, cleanups)
            };
            while let Some((i, v)) = snapper.pending.pop_front() {
                // between dispatch runs nothing else holds a borrow, so a value
                // that refuses the write lock is a frozen one
                if ctx.is_frozen(v) {
                    frozen.push(i);
                }
                snapper.fill(i, v)?;
            }
            let warned = state.fixtures.get::<Prints>().warned.borrow().clone();
            Ok(Snapshot {
                ip,
                ops_left,
                regs,
                frames,
                cleanups,
                nodes: snapper.nodes,
                warned,
                frozen,
            })
        })
    }

    /// Write `snap` back: fresh heap objects for its nodes, the thread's registers/frames
    /// restored verbatim, `code.ip` rewound. Objects the restore replaces stay allocated until
    /// the next collection — the arena is never cleared, the root set simply moves on.
    ///
    /// The snapshot must come from this same Vm and program — `BodyId`s index its chunks.
    pub fn restore(&mut self, snap: &Snapshot) -> Result<(), SnapError> {
        let Vm { code, arena, .. } = self;
        arena.mutate(|mc, state| {
            let ctx = state.ctx(mc);
            let mut thaw = Thaw {
                nodes: &snap.nodes,
                resolved: vec![None; snap.nodes.len()],
                visiting: HashSet::new(),
                ctx,
            };
            // Pre-allocate every mutable container so cycles and closures resolve against real
            // handles; fill them once resolution exists.
            for (i, node) in snap.nodes.iter().enumerate() {
                thaw.resolved[i] = Some(match node {
                    SnapNode::Array(_) => Val::Array(ctx.new_array(Vec::new())),
                    SnapNode::IntArray(_) => Val::IntArray(ctx.new_int_array(Vec::new())),
                    SnapNode::FloatArray(_) => Val::FloatArray(ctx.new_float_array(Vec::new())),
                    SnapNode::Dict(_) => Val::Dict(ctx.new_dict(DictMap::new())),
                    SnapNode::Instance { struct_id, .. } => {
                        Val::Instance(ctx.new_instance(*struct_id, Fields::new(Vec::new())))
                    }
                    SnapNode::Closure { .. } => continue,
                    #[cfg(feature = "dataframe")]
                    SnapNode::DataFrame(df) => Val::DataFrame(ctx.new_dataframe(df.clone())),
                    #[cfg(feature = "dataframe")]
                    SnapNode::PlExpr(e) => Val::PlExpr(ctx.new_plexpr(e.clone())),
                });
            }
            let regs = snap
                .regs
                .iter()
                .map(|sv| thaw.thaw(sv))
                .collect::<Result<Vec<_>, _>>()?;
            let mut dicts = Vec::new();
            for (i, node) in snap.nodes.iter().enumerate() {
                match (node, thaw.resolved[i]) {
                    (SnapNode::Array(items), Some(Val::Array(a))) => {
                        let vals = items
                            .iter()
                            .map(|sv| thaw.thaw(sv))
                            .collect::<Result<Vec<_>, _>>()?;
                        *a.0.borrow_mut(mc) = vals.into();
                    }
                    (SnapNode::IntArray(items), Some(Val::IntArray(a))) => {
                        *a.0.borrow_mut(mc) = crate::val::ArrayStore::Ints(items.clone());
                    }
                    (SnapNode::FloatArray(items), Some(Val::FloatArray(a))) => {
                        *a.0.borrow_mut(mc) = crate::val::ArrayStore::Floats(items.clone());
                    }
                    // r[impl lina.dict.key.snapshot]
                    // a tuple or struct key may be a node this pass has not filled yet, so
                    // its hash is not known: the entries go in now, the index after the fill
                    (SnapNode::Dict(items), Some(Val::Dict(d))) => {
                        let mut map = DictMap::new();
                        for (k, sv) in items {
                            map.push_unindexed(thaw.thaw(k)?, thaw.thaw(sv)?);
                        }
                        *d.0.borrow_mut(mc) = map;
                        dicts.push(d);
                    }
                    (SnapNode::Instance { fields, .. }, Some(Val::Instance(inst))) => {
                        let vals = fields
                            .iter()
                            .map(|sv| thaw.thaw(sv))
                            .collect::<Result<Vec<_>, _>>()?;
                        inst.0.borrow_mut(mc).fields = Fields::new(vals);
                    }
                    (SnapNode::Closure { .. }, _) => {} // built whole in `thaw_closure`
                    #[cfg(feature = "dataframe")]
                    (SnapNode::DataFrame(_) | SnapNode::PlExpr(_), _) => {} // whole at pre-allocation
                    _ => unreachable!("thawed node kind matches its snapshot kind"),
                }
            }
            for d in dicts {
                d.0.borrow_mut(mc).reindex();
            }
            // r[impl lina.const.frozen]
            // the values of consts are read-only in the new heap too
            for &i in &snap.frozen {
                if let Some(v) = thaw.resolved[i as usize] {
                    ctx.freeze(v);
                }
            }
            {
                let mut t = state.thread.borrow_mut(mc);
                t.regs = regs;
                t.frames = snap
                    .frames
                    .iter()
                    .map(|f| Frame {
                        chunk: BodyId::from(f.chunk),
                        ip: f.ip,
                        return_reg: f.return_reg,
                        base: f.base,
                    })
                    .collect();
                t.ops_left = snap.ops_left;
                *t.cleanups.borrow_mut(mc) = snap.cleanups.iter()
                    .map(|(depth, action)| Ok(crate::heap::Cleanup { depth: *depth, action: thaw.thaw(action)? }))
                    .collect::<Result<Vec<_>, SnapError>>()?;
                state.active_cleanups.set(mc, t.cleanups);
            }
            code.ip = snap.ip;
            // Stashed host handles name the heap the snapshot replaced — invalidate them
            // rather than let a fetch return an orphaned object.
            ctx.reset_roots();
            *state.fixtures.get::<Prints>().warned.borrow_mut() = snap.warned.clone();
            // Rebuild the (chunk, ip) mirror `DebugInfo` keeps for warn call sites: parents
            // hold their frozen return-site ips, the top frame the live `code.ip`.
            let mut stack: Vec<(BodyId, u32)> = snap
                .frames
                .iter()
                .map(|f| (BodyId::from(f.chunk), f.ip as u32))
                .collect();
            if let Some(top) = stack.last_mut() {
                top.1 = snap.ip as u32;
            }
            *state.fixtures.get::<DebugInfo>().stack.borrow_mut() = stack;
            Ok(())
        })
    }
}
