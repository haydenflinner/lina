//! A body's compiled form, kept across compiles in one process: the edit
//! loop recompiles the whole spliced program on every keystroke, but an edit
//! changes a few bodies. Spliced includes come ahead of the page's own code
//! (`include.order`), so the ids of everything an include defines (decs,
//! adts, bodies, interned strings) do not move when the page below changes,
//! and the includes' bodies come out of the whole-program passes the same.
//!
//! The key of a body is everything its compile reads, taken after the
//! whole-program half of the optimizer (`opt::optimize_global`), so the
//! bodies inlined into it are part of it:
//!
//! - the body itself: blocks, instructions, locals, locations, the solved
//!   kind of each instruction, its artifact names and debugger shadows;
//! - the decs of its locals, and of the entry locals it reads (`GetEntry`):
//!   their solved types, whether they are globals and whether they live
//!   in a capture cell (`ty_of`, `local_kinds`, `named_locals`);
//! - every adt reachable from those types, from `NewInstance`/`IsInstance`
//!   and from the shadows, closed over member types: member types, dispatch
//!   ids, type params, and whether it is a value type (`forward_value_fields`,
//!   `split_struct_phis`);
//! - the knobs that change the passes (`MIMAS_OPT`, `MIMAS_SSA`, shadows).
//!
//! The value is the body's ops, with jump targets relative to the body's
//! first byte, and its `Chunk` (registers, params, locations: all already
//! relative). A hit skips `optimize_body`, `clean` and register allocation
//! for the body; the ops are relocated to where the body lands in this
//! program's byte stream.
//!
//! `MIMAS_BODYCACHE=0` turns it off. `MIMAS_BODYCACHE=check` compiles every
//! hit anyway and panics when the result differs from the cached one: run a
//! corpus under it after changing what a body's compile reads (a read the
//! key misses is a stale body, not a slow one). `MIMAS_BODYCACHE_MB` caps
//! the store (default 64); the least recently used bodies go first.
//! `MIMAS_COMPILE_TIMING=1` prints the hits per compile.
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::hash::{BuildHasher, Hash, Hasher};
use std::sync::Mutex;

use solve::Resolutions;
use solve::ResolvedDeclKind;
use solve::components::{AdtId, DecId, Ty};

use super::opt::Global;
use super::program::Chunk;
use crate::{BlockTarget, Inst, Op, ir::Body};

/// Bump when what a key covers changes shape.
const VERSION: u32 = 5;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mode {
    Off,
    On,
    Check,
}

// r[impl lina.bodycache.modes]
pub(crate) fn mode() -> Mode {
    if let Some(m) = MODE.get() {
        return m;
    }
    match std::env::var("LINA_BODYCACHE")
        .or_else(|_| std::env::var("MIMAS_BODYCACHE"))
        .as_deref()
    {
        Ok("0") => Mode::Off,
        Ok("check") => Mode::Check,
        _ => Mode::On,
    }
}

thread_local! {
    /// This thread's mode, over the environment's (`body_cache_verified`,
    /// `body_cache_off`).
    static MODE: std::cell::Cell<Option<Mode>> = const { std::cell::Cell::new(None) };
    /// Optional per-body `solve::query::CodegenKey` hex map (`BodyId::index() -> hex`)
    /// supplied by a Capillary-aware caller via `body_cache_with_codegen_keys`.
    static ACTIVE_CODEGEN_KEYS: std::cell::RefCell<HashMap<usize, String>> =
        std::cell::RefCell::new(HashMap::new());
    static LAST_CODEGEN: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// Run `f` with a mapping from `BodyId::index()` to `CodegenKey::hex()` so
/// bytecode compilation checks and populates the `CodegenKey` secondary index.
pub fn body_cache_with_codegen_keys<R>(keys: HashMap<usize, String>, f: impl FnOnce() -> R) -> R {
    struct Restore(HashMap<usize, String>);
    impl Drop for Restore {
        fn drop(&mut self) {
            let prev = std::mem::take(&mut self.0);
            ACTIVE_CODEGEN_KEYS.with(|cell| {
                *cell.borrow_mut() = prev;
            });
        }
    }
    let prev = ACTIVE_CODEGEN_KEYS.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), keys));
    let _restore = Restore(prev);
    f()
}

/// Lookup the `solve::query::Tier::Bytecode` hex digest for `name` from `db`.
#[cfg(feature = "capillary")]
pub fn body_cache_codegen_key(db: &solve::query::QueryDb, name: &str) -> Option<String> {
    db.codegen_key(name, solve::query::Tier::Bytecode)
        .map(|k| k.hex())
}

/// `(hits, misses)` for the `CodegenKey` secondary index on the last compile
/// on this thread.
pub fn body_cache_codegen_stats() -> (usize, usize) {
    LAST_CODEGEN.with(|c| c.get())
}

pub(crate) fn active_codegen_key(body_index: usize) -> Option<String> {
    ACTIVE_CODEGEN_KEYS.with(|cell| cell.borrow().get(&body_index).cloned())
}

pub(crate) fn record_codegen(hits: usize, misses: usize) {
    LAST_CODEGEN.with(|c| c.set((hits, misses)));
}

fn with_mode<R>(m: Mode, f: impl FnOnce() -> R) -> R {
    struct Back(Option<Mode>);
    impl Drop for Back {
        fn drop(&mut self) {
            MODE.set(self.0);
        }
    }
    let _back = Back(MODE.replace(Some(m)));
    f()
}

/// Run `f` with every cache hit on this thread compiled again and
/// compared (`MIMAS_BODYCACHE=check`, for one closure): a compile inside
/// `f` panics when a body's cached form differs from its fresh one. A
/// test runs a sequence of edits under it to prove the key covers what
/// those edits change. The store is the process's: bodies other threads
/// compiled are hits here too, and are verified the same way.
pub fn body_cache_verified<R>(f: impl FnOnce() -> R) -> R {
    with_mode(Mode::Check, f)
}

/// Run `f` with the cache off on this thread (`MIMAS_BODYCACHE=0`, for
/// one closure): the compiles inside read and write no kept body.
pub fn body_cache_off<R>(f: impl FnOnce() -> R) -> R {
    with_mode(Mode::Off, f)
}

/// A body's key: a fast process-local hash of what its compile reads, plus
/// its shape as a cheap second check against a collision.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub(crate) struct Key {
    hash: u64,
    insts: u32,
    blocks: u32,
    locals: u32,
}

/// The process-local cache key hasher. Keys never leave the process, but
/// they must be deterministic across compiles so an unchanged body can hit.
type KeyHasher = foldhash::quality::FoldHasher<'static>;

fn key_hasher() -> KeyHasher {
    foldhash::quality::FixedState::default().build_hasher()
}

/// Key sections are separated explicitly, so two concatenated values cannot
/// read as one longer value.
fn sep(hasher: &mut KeyHasher, dump: &mut Option<String>) {
    hasher.write_u8(0xff);
    if let Some(t) = dump {
        t.push('\n');
    }
}

/// Type parameters and type variables numbered by first appearance in the
/// key. The solver draws both from counters that run on across compiles in
/// one process, so a generic body's decs read `Param(ParamId(26163))` on one
/// compile and `Param(ParamId(45448))` on the next. What a body's compile
/// does with them depends only on which are equal (`ty_of`'s phi rule,
/// `adt_of_ty`), and one renaming covers the whole key, so renaming keeps
/// every equality the passes can see.
#[derive(Default)]
struct Canon {
    params: HashMap<shared::ParamId, u32>,
    vids: HashMap<shared::Vid, u32>,
}

impl Canon {
    fn param_n(&mut self, p: shared::ParamId) -> u32 {
        let n = self.params.len() as u32;
        *self.params.entry(p).or_insert(n)
    }
    fn vid_n(&mut self, v: shared::Vid) -> u32 {
        let n = self.vids.len() as u32;
        *self.vids.entry(v).or_insert(n)
    }
    fn param(&mut self, p: shared::ParamId) -> shared::ParamId {
        shared::ParamId::from(self.param_n(p))
    }
    fn ty(&mut self, t: &Ty) -> Ty {
        let tys = |ts: &[Ty], c: &mut Canon| ts.iter().map(|t| c.ty(t)).collect::<Vec<_>>();
        match t {
            Ty::Param(p) => Ty::Param(self.param(*p)),
            Ty::Vid(v) => {
                let n = self.vids.len() as u32;
                Ty::Vid(shared::Vid::from(*self.vids.entry(*v).or_insert(n)))
            }
            Ty::Array(e, l) => Ty::Array(Box::new(self.ty(e)), l.clone()),
            Ty::Dict(k, v) => Ty::Dict(Box::new(self.ty(k)), Box::new(self.ty(v))),
            Ty::Option(e) => Ty::Option(Box::new(self.ty(e))),
            Ty::Result(e) => Ty::Result(Box::new(self.ty(e))),
            Ty::Tuple(ts) => Ty::Tuple(tys(ts, self)),
            Ty::Union(ts) => Ty::union(tys(ts, self)),
            Ty::Alias(id, args) => Ty::Alias(*id, tys(args, self)),
            Ty::Adt(id, args) => Ty::Adt(*id, tys(args, self)),
            Ty::Identity(id, args) => Ty::Identity(*id, tys(args, self)),
            Ty::Fn(h) => {
                let mut h = h.clone();
                for p in &mut h.parameters {
                    p.ty = self.ty(&p.ty);
                }
                h.return_ty = Box::new(self.ty(&h.return_ty));
                Ty::Fn(h)
            }
            other => other.clone(),
        }
    }
}

/// Hash a type structurally, canonicalizing solver-minted parameter and
/// variable ids in place. This covers the same fields as the former `Debug`
/// key text without paying the formatting machinery for every body on every
/// compile.
fn hash_ty(hasher: &mut KeyHasher, canon: &mut Canon, t: &Ty) {
    match t {
        Ty::Unit => hasher.write_u8(0),
        Ty::Never => hasher.write_u8(1),
        Ty::Null => hasher.write_u8(2),
        Ty::Bool => hasher.write_u8(3),
        Ty::Int => hasher.write_u8(4),
        Ty::Float => hasher.write_u8(5),
        Ty::Str => hasher.write_u8(6),
        Ty::Any => hasher.write_u8(7),
        Ty::Vid(v) => {
            hasher.write_u8(8);
            canon.vid_n(*v).hash(hasher);
        }
        Ty::Anon(n) => {
            hasher.write_u8(9);
            n.hash(hasher);
        }
        Ty::Param(p) => {
            hasher.write_u8(10);
            canon.param_n(*p).hash(hasher);
        }
        Ty::Array(elem, len) => {
            hasher.write_u8(11);
            hash_ty(hasher, canon, elem);
            match len {
                shared::Len::Unknown => hasher.write_u8(0),
                shared::Len::Const(n) => {
                    hasher.write_u8(1);
                    n.hash(hasher);
                }
            }
        }
        Ty::Dict(k, v) => {
            hasher.write_u8(12);
            hash_ty(hasher, canon, k);
            hash_ty(hasher, canon, v);
        }
        Ty::Tuple(ts) => {
            hasher.write_u8(13);
            hash_ty_list(hasher, canon, ts);
        }
        Ty::Fn(header) => {
            hasher.write_u8(14);
            header.parameters.len().hash(hasher);
            for p in &header.parameters {
                p.name.hash(hasher);
                hash_ty(hasher, canon, &p.ty);
                p.has_default.hash(hasher);
            }
            hash_ty(hasher, canon, &header.return_ty);
            header.is_method.hash(hasher);
            header.is_ctor.hash(hasher);
        }
        Ty::Adt(id, args) => {
            hasher.write_u8(15);
            id.hash(hasher);
            hash_ty_list(hasher, canon, args);
        }
        Ty::Option(inner) => {
            hasher.write_u8(16);
            hash_ty(hasher, canon, inner);
        }
        Ty::Result(inner) => {
            hasher.write_u8(17);
            hash_ty(hasher, canon, inner);
        }
        Ty::Identity(id, args) => {
            hasher.write_u8(18);
            id.hash(hasher);
            hash_ty_list(hasher, canon, args);
        }
        Ty::Pacts(pacts) => {
            hasher.write_u8(19);
            pacts.hash(hasher);
        }
        Ty::Union(ts) => {
            hasher.write_u8(20);
            hash_ty_list(hasher, canon, ts);
        }
        Ty::Alias(id, args) => {
            hasher.write_u8(21);
            id.hash(hasher);
            hash_ty_list(hasher, canon, args);
        }
        Ty::Skolem(pact) => {
            hasher.write_u8(22);
            pact.hash(hasher);
        }
        Ty::App(head, args) => {
            hasher.write_u8(23);
            hash_ty(hasher, canon, head);
            hash_ty_list(hasher, canon, args);
        }
        Ty::Graded(inner, grade) => {
            hasher.write_u8(24);
            hash_ty(hasher, canon, inner);
            grade.hash(hasher);
        }
    }
}

fn hash_ty_list(hasher: &mut KeyHasher, canon: &mut Canon, ts: &[Ty]) {
    ts.len().hash(hasher);
    for t in ts {
        hash_ty(hasher, canon, t);
    }
}

/// The adts in `t`.
fn adts_of(t: &Ty, out: &mut Vec<AdtId>) {
    match t {
        Ty::Adt(id, args) | Ty::Identity(id, args) => {
            out.push(*id);
            for a in args {
                adts_of(a, out);
            }
        }
        Ty::App(head, args) => {
            adts_of(head, out);
            args.iter().for_each(|t| adts_of(t, out));
        }
        Ty::Dict(k, v) => {
            adts_of(k, out);
            adts_of(v, out);
        }
        Ty::Array(e, _) | Ty::Option(e) | Ty::Result(e) => adts_of(e, out),
        Ty::Tuple(ts) | Ty::Union(ts) => ts.iter().for_each(|t| adts_of(t, out)),
        Ty::Alias(_, args) => args.iter().for_each(|t| adts_of(t, out)),
        Ty::Fn(h) => {
            for p in &h.parameters {
                adts_of(&p.ty, out);
            }
            adts_of(&h.return_ty, out);
        }
        _ => {}
    }
}

/// The key of `body`'s compiled form. `config` carries the knobs that change
/// the passes (see `compiler.rs`).
pub(crate) fn key(
    body: &Body,
    res: &Resolutions,
    g: &Global,
    bulk_plans: &[crate::BulkPlan],
    config: u8,
) -> Key {
    key_text(body, res, g, bulk_plans, config, false).0
}

/// The key, and with `text` the text it hashes (a miss's, for
/// `MIMAS_BODYCACHE_DUMP`: diff two compiles' to see what moved).
// r[impl lina.bodycache.key]
pub(crate) fn key_text(
    body: &Body,
    res: &Resolutions,
    g: &Global,
    bulk_plans: &[crate::BulkPlan],
    config: u8,
    text: bool,
) -> (Key, String) {
    let mut hasher = key_hasher();
    let mut dump = text.then(String::new);
    hasher.write_u32(VERSION);
    hasher.write_u8(config);

    // the body, hashed field by field (its `Debug` text only for a dump)
    let mut d2l: Vec<_> = body
        .dec_to_local
        .iter()
        .map(|(d, l)| (d.index(), l.index()))
        .collect();
    d2l.sort_unstable();
    let mut arts: Vec<_> = body.artifacts.iter().map(|(l, n)| (l.index(), n)).collect();
    arts.sort_unstable();
    let mut kinds: Vec<_> = body.kinds.iter().map(|(i, k)| (i.index(), *k)).collect();
    kinds.sort_unstable_by_key(|(i, _)| *i);
    let mut shadows: Vec<_> = body.shadows.iter().map(|(l, s)| (l.index(), s)).collect();
    shadows.sort_unstable_by_key(|(l, _)| *l);
    {
        let hs = &mut hasher;
        body.blocks.len().hash(hs);
        for block in body.blocks.values() {
            block.stream.hash(hs);
        }
        body.instructions.len().hash(hs);
        for inst in body.instructions.values() {
            inst.hash(hs);
            if let Inst::BulkEval { plan, .. } = inst
                && let Some(bp) = bulk_plans.get(*plan as usize)
            {
                bp.hash(hs);
            }
        }
        for d in body.locals.values() {
            d.hash(hs);
        }
        body.params.hash(hs);
        body.captures.hash(hs);
        for loc in body.locs.values() {
            loc.hash(hs);
        }
        d2l.hash(hs);
        arts.hash(hs);
        kinds.hash(hs);
        shadows.hash(hs);
    }
    if let Some(t) = &mut dump {
        for (bid, block) in body.blocks.iter() {
            let _ = writeln!(t, "{}:{:?}", bid.index(), block.stream);
        }
        for (iid, inst) in body.instructions.iter() {
            let _ = writeln!(t, "{} {inst:?} @{:?}", iid.index(), body.locs.get(iid));
        }
        let _ = writeln!(
            t,
            "{:?}|{:?}|{:?}|{d2l:?}|{arts:?}|{kinds:?}|{shadows:?}",
            body.locals, body.params, body.captures
        );
    }
    sep(&mut hasher, &mut dump);

    // the decs it reads
    let mut decs: Vec<DecId> = body.locals.values().copied().collect();
    let mut adts: Vec<AdtId> = Vec::new();
    for inst in body.instructions.values() {
        match inst {
            Inst::GetEntry(l) | Inst::SetEntry(l, _) => {
                if let Some(&d) = g.entry_locals.get(l.index()) {
                    decs.push(d);
                }
            }
            Inst::NewInstance { adt, .. } | Inst::IsInstance { adt, .. } => adts.push(*adt),
            _ => {}
        }
    }
    decs.sort_unstable_by_key(|d| d.index());
    decs.dedup();
    let mut canon = Canon::default();
    for d in decs {
        if d == DecId::DANGLING {
            continue;
        }
        let dec = &res.decs[d];
        let global = matches!(dec.kind, ResolvedDeclKind::Global);
        // a capture cell's register holds the cell (`local_kinds`, `ty_of`)
        let cell = res.capture_cells.contains(&d);
        d.index().hash(&mut hasher);
        global.hash(&mut hasher);
        cell.hash(&mut hasher);
        hash_ty(&mut hasher, &mut canon, &dec.ty);
        if let Some(t) = &mut dump {
            let _ = write!(t, "{}:{global}:{cell}:{:?};", d.index(), canon.ty(&dec.ty));
        }
        adts_of(&dec.ty, &mut adts);
    }
    sep(&mut hasher, &mut dump);

    // the adts reachable from them
    fn shadow_adts(s: &crate::Shadow<crate::Local>, out: &mut Vec<AdtId>) {
        if let crate::Shadow::Struct { adt, fields } = s {
            out.push(*adt);
            fields.iter().for_each(|f| shadow_adts(f, out));
        }
    }
    for s in body.shadows.values() {
        shadow_adts(s, &mut adts);
    }
    let mut seen: HashSet<AdtId> = HashSet::new();
    let mut closure: Vec<AdtId> = Vec::new();
    while let Some(a) = adts.pop() {
        if !seen.insert(a) {
            continue;
        }
        closure.push(a);
        // a primitive's sentinel id (`impl Num for float`) has no adt
        let Some(adt) = res.adts.get(a) else { continue };
        for t in &adt.member_tys {
            adts_of(t, &mut adts);
        }
        adts.extend(adt.dispatch_ids.iter().copied());
    }
    closure.sort_unstable_by_key(|a| a.index());
    for a in closure {
        a.index().hash(&mut hasher);
        let Some(adt) = res.adts.get(a) else {
            hasher.write_u8(1);
            if let Some(t) = &mut dump {
                let _ = write!(t, "{}:prim;", a.index());
            }
            continue;
        };
        hasher.write_u8(0);
        g.values.contains(&a).hash(&mut hasher);
        hash_ty_list(&mut hasher, &mut canon, &adt.member_tys);
        adt.dispatch_ids.hash(&mut hasher);
        adt.type_params.len().hash(&mut hasher);
        for p in &adt.type_params {
            canon.param_n(*p).hash(&mut hasher);
        }
        if let Some(t) = &mut dump {
            let member_tys: Vec<Ty> = adt.member_tys.iter().map(|ty| canon.ty(ty)).collect();
            let type_params: Vec<_> = adt.type_params.iter().map(|p| canon.param(*p)).collect();
            let _ = write!(
                t,
                "{}:{}:{member_tys:?}:{:?}:{type_params:?};",
                a.index(),
                g.values.contains(&a),
                adt.dispatch_ids,
            );
        }
    }

    let k = Key {
        hash: hasher.finish(),
        insts: body.instructions.len() as u32,
        blocks: body.blocks.len() as u32,
        locals: body.locals.len() as u32,
    };
    (k, dump.unwrap_or_default())
}

/// Starts the compile number, for naming dumps.
pub(crate) fn generation() -> u64 {
    STORE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map_or(0, |s| s.generation)
}

/// A body's compiled form, relocatable: jump targets relative to the body's
/// first byte, the chunk's offset 0.
#[derive(Clone)]
pub(crate) struct Entry {
    pub(crate) ops: Vec<Op>,
    pub(crate) chunk: Chunk,
    used: u64,
    size: usize,
}

fn retarget(ops: &mut [Op], f: impl Fn(usize) -> usize) {
    for op in ops {
        let one = |t: &mut BlockTarget| {
            if let BlockTarget::ByteOffset(o) = t {
                *o = f(*o);
            }
        };
        match op {
            Op::Jump { target }
            | Op::JumpIf { target, .. }
            | Op::BIntLt { target, .. }
            | Op::BIntLe { target, .. }
            | Op::BIntGt { target, .. }
            | Op::BIntGe { target, .. }
            | Op::BIntEq { target, .. }
            | Op::BIntNe { target, .. }
            | Op::BIntLtImm { target, .. }
            | Op::BIntLeImm { target, .. }
            | Op::BIntGtImm { target, .. }
            | Op::BIntGeImm { target, .. }
            | Op::BIntEqImm { target, .. }
            | Op::BIntNeImm { target, .. }
            | Op::BFloatLt { target, .. }
            | Op::BFloatLe { target, .. }
            | Op::BFloatGt { target, .. }
            | Op::BFloatGe { target, .. }
            | Op::BFloatEq { target, .. }
            | Op::BFloatNe { target, .. }
            | Op::BFloatLtImm { target, .. }
            | Op::BFloatLeImm { target, .. }
            | Op::BFloatGtImm { target, .. }
            | Op::BFloatGeImm { target, .. }
            | Op::BFloatEqImm { target, .. }
            | Op::BFloatNeImm { target, .. }
            | Op::ForNext { target, .. } => one(target),
            Op::Switch { default, table, .. } => {
                one(default);
                table.iter_mut().for_each(one);
            }
            _ => {}
        }
    }
}

impl Entry {
    /// `ops` and `chunk` as compiled at `chunk.offset`.
    pub(crate) fn new(ops: &[Op], chunk: &Chunk) -> Self {
        let base = chunk.offset;
        let mut ops = ops.to_vec();
        retarget(&mut ops, |o| o - base);
        let mut chunk = chunk.clone();
        chunk.offset = 0;
        // a rough footprint for the cap: ops and their side tables
        let size = ops.len() * std::mem::size_of::<Op>()
            + chunk.locs.len() * 32
            + chunk.kinds.len()
            + (chunk.locals.len() + chunk.scoped.len()) * 48
            + 256;
        Entry {
            ops,
            chunk,
            used: 0,
            size,
        }
    }

    /// The ops and chunk relocated to `offset`.
    pub(crate) fn at(&self, offset: usize) -> (Vec<Op>, Chunk) {
        let mut ops = self.ops.clone();
        retarget(&mut ops, |o| o + offset);
        let mut chunk = self.chunk.clone();
        chunk.offset = offset;
        (ops, chunk)
    }

    /// The compiled form as text, one op per line, the chunk's maps sorted
    /// (their `HashMap` order is per process).
    fn text(&self) -> String {
        let mut s = String::new();
        for op in &self.ops {
            let _ = writeln!(s, "{op:?}");
        }
        let c = &self.chunk;
        let mut locals: Vec<_> = c.locals.iter().collect();
        locals.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut scoped: Vec<_> = c.scoped.iter().collect();
        scoped.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let mut shadows: Vec<_> = c.shadows.iter().collect();
        shadows.sort_unstable_by(|a, b| a.0.cmp(b.0));
        let _ = writeln!(
            s,
            "args {} regs {} params {:?} captures {:?}\nlocals {locals:?}\nscoped {scoped:?}\nshadows {shadows:?}\ncells {:?}\nlocs {:?}\nkinds {:?}",
            c.args, c.regs, c.params, c.captures, c.cells, c.locs, c.kinds
        );
        s
    }

    /// Writes `text` (`MIMAS_BODYCACHE_DUMP`, on a `Mode::Check` mismatch).
    pub(crate) fn dump(&self, path: &str) {
        let _ = std::fs::write(path, self.text());
    }

    /// Whether `other` is the same compiled form (for `Mode::Check`).
    pub(crate) fn same(&self, other: &Entry) -> bool {
        self.text() == other.text()
    }
}

struct Store {
    map: HashMap<Key, Entry>,
    /// Secondary index: `CodegenKey::hex()` (`Tier::Bytecode`) -> `Key`.
    codegen_index: HashMap<String, Key>,
    /// Compiles so far: an entry's `used` is the last one that read it.
    generation: u64,
    bytes: usize,
}

static STORE: Mutex<Option<Store>> = Mutex::new(None);

thread_local! {
    static LAST: std::cell::Cell<(usize, usize)> = const { std::cell::Cell::new((0, 0)) };
}

/// The hits and misses of the last compile on this thread (the entry body
/// counts as neither).
pub fn body_cache_stats() -> (usize, usize) {
    LAST.with(|c| c.get())
}

pub(crate) fn record(hits: usize, misses: usize) {
    LAST.with(|c| c.set((hits, misses)));
}

fn cap_bytes() -> usize {
    std::env::var("LINA_BODYCACHE_MB")
        .or_else(|_| std::env::var("MIMAS_BODYCACHE_MB"))
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .unwrap_or(64)
        << 20
}

/// Starts a compile: later `get`s mark what they read as used by it.
pub(crate) fn begin() {
    let mut s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let s = s.get_or_insert_with(|| Store {
        map: HashMap::new(),
        codegen_index: HashMap::new(),
        generation: 0,
        bytes: 0,
    });
    s.generation += 1;
}

// r[impl lina.bodycache]
pub(crate) fn get(k: &Key) -> Option<Entry> {
    let mut s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let s = s.as_mut()?;
    let g = s.generation;
    let e = s.map.get_mut(k)?;
    e.used = g;
    Some(e.clone())
}

// r[impl capillary.codegen-key.bytecode]
pub(crate) fn get_by_codegen_key(codegen_hex: &str) -> Option<Entry> {
    let mut s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let s = s.as_mut()?;
    let k = *s.codegen_index.get(codegen_hex)?;
    let g = s.generation;
    let e = s.map.get_mut(&k)?;
    e.used = g;
    Some(e.clone())
}

pub(crate) fn put_with_codegen_key(k: Key, mut e: Entry, codegen_hex: Option<String>) {
    let mut s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = s.as_mut() else { return };
    e.used = s.generation;
    s.bytes += e.size;
    if let Some(old) = s.map.insert(k, e) {
        s.bytes -= old.size;
    }
    if let Some(hex) = codegen_hex {
        s.codegen_index.insert(hex, k);
    }
}

pub fn body_cache_has_codegen_key(codegen_hex: &str) -> bool {
    let s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = s.as_ref() else { return false };
    s.codegen_index
        .get(codegen_hex)
        .is_some_and(|k| s.map.contains_key(k))
}

#[allow(dead_code)]
pub(crate) fn put(k: Key, e: Entry) {
    put_with_codegen_key(k, e, None);
}

/// Ends a compile: over the cap, drop the least recently used entries, never
/// one this compile read or wrote.
pub(crate) fn end() {
    let mut s = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(s) = s.as_mut() else { return };
    evict_to_cap(s, cap_bytes());
}

fn evict_to_cap(s: &mut Store, cap: usize) {
    if s.bytes <= cap {
        return;
    }
    let mut by_age: Vec<(u64, Key, usize)> = s
        .map
        .iter()
        .filter(|(_, e)| e.used < s.generation)
        .map(|(k, e)| (e.used, *k, e.size))
        .collect();
    by_age.sort_unstable_by_key(|(u, _, _)| *u);
    for (_, k, size) in by_age {
        if s.bytes <= cap {
            break;
        }
        s.map.remove(&k);
        s.bytes -= size;
    }
    s.codegen_index.retain(|_, k| s.map.contains_key(k));
}

#[cfg(test)]
mod tests {
    use super::*;

    fn compile_src(src: &str) -> crate::Program {
        let lexer = parse::lex::Lexer::new(src, 0, String::new());
        let ast = parse::Parser::new(lexer).try_into_ast().unwrap();
        let mut solver = solve::Solver::new();
        solver.solve(&ast).unwrap();
        let resolutions = solver.into();
        let mut ir = crate::Ir::new(resolutions, Default::default());
        ir.lower(&ast.unpack());
        let mut compiler = crate::Compiler::new();
        compiler.compile(&mut ir)
    }

    // r[verify capillary.codegen-key.bytecode]
    #[test]
    fn codegen_key_secondary_index_hits_and_cleans_up_on_lru_eviction() {
        let cg_hex = "item308_bc_verify_key_0001".to_string();
        let mut keys = HashMap::new();
        keys.insert(1usize, cg_hex.clone());

        // Cold compile: populates primary cache and secondary CodegenKey index.
        let src_a =
            "fn item308_alpha_a(x: int) -> int { x + 30801 }\nlet out_a = item308_alpha_a(1);";
        body_cache_with_codegen_keys(keys.clone(), || {
            let _ = compile_src(src_a);
        });
        assert!(
            body_cache_has_codegen_key(&cg_hex),
            "cold compile must index CodegenKey in bodycache"
        );
        let (cold_hits, cold_misses) = body_cache_codegen_stats();
        assert_eq!(cold_hits, 0);
        assert_eq!(cold_misses, 1);

        // Alpha-renamed/shifted layout misses primary structural Key, then hits
        // the secondary CodegenKey index with the unchanged key.
        let src_b = "let item308_pad = 99;\nfn item308_alpha_b(y: int) -> int { y + 30801 }\nlet out_b = item308_alpha_b(1);";
        body_cache_with_codegen_keys(keys, || {
            let _ = compile_src(src_b);
        });
        let (warm_hits, warm_misses) = body_cache_codegen_stats();
        assert_eq!(
            warm_hits, 1,
            "unchanged CodegenKey must hit secondary index"
        );
        assert_eq!(warm_misses, 0);

        // LRU eviction removes old entries from both `map` and `codegen_index`.
        let empty_chunk = Chunk {
            offset: 0,
            args: 0,
            regs: 0,
            params: Vec::new(),
            captures: Vec::new(),
            locals: HashMap::new(),
            scoped: HashMap::new(),
            shadows: HashMap::new(),
            cells: Vec::new(),
            locs: Vec::new(),
            kinds: Vec::new(),
            proved_ops: std::collections::HashSet::new(),
            step_fallbacks: Vec::new(),
        };
        let mut e_old = Entry::new(&[], &empty_chunk);
        e_old.used = 1;
        let mut e_new = Entry::new(&[], &empty_chunk);
        e_new.used = 2;
        let keep_size = e_new.size;

        let k_old = Key {
            hash: 1,
            insts: 1,
            blocks: 1,
            locals: 1,
        };
        let k_new = Key {
            hash: 2,
            insts: 1,
            blocks: 1,
            locals: 1,
        };
        let mut store = Store {
            map: HashMap::new(),
            codegen_index: HashMap::new(),
            generation: 2,
            bytes: e_old.size + e_new.size,
        };
        store.map.insert(k_old, e_old);
        store.map.insert(k_new, e_new);
        store.codegen_index.insert("cg_old".to_string(), k_old);
        store.codegen_index.insert("cg_new".to_string(), k_new);

        evict_to_cap(&mut store, keep_size);
        assert!(!store.map.contains_key(&k_old));
        assert!(store.map.contains_key(&k_new));
        assert!(
            !store.codegen_index.contains_key("cg_old"),
            "evicted entry must be removed from codegen_index"
        );
        assert_eq!(store.codegen_index.get("cg_new"), Some(&k_new));
    }
}
