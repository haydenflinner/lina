use std::collections::HashMap;

use api::NativeId;
use indexmap::IndexMap;
use parse::AccessKind;
pub use shared::Ty;
use shared::{Error, FnHeader, IdVec, Location, Result, StrId, StrInterner};
pub use solve::components::AdtId;
pub use solve::components::Vis;

use crate::{
    BinOp, BlockTarget, BodyId, Constant, ConstantCode, Op, OpCode, OpFormatPart, OpFormatPartCode,
    OperandKind, Reg, UnaryOp,
};

/// One resolved target in a pact method's runtime dispatch vtable.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PactTarget {
    Body(BodyId),
    Native(NativeId),
    BinOp(BinOp),
    UnaryOp(UnaryOp),
}

/// Built-in runtime value kind indices for [`PactVtable::prims`].
pub const PACT_PRIM_INT: usize = 0;
pub const PACT_PRIM_FLOAT: usize = 1;
pub const PACT_PRIM_STR: usize = 2;
pub const PACT_PRIM_BOOL: usize = 3;
pub const PACT_PRIM_DEC: usize = 4;
pub const PACT_PRIM_LIST: usize = 5;
pub const PACT_PRIM_DICT: usize = 6;
pub const PACT_PRIM_FRAME: usize = 7;
pub const PACT_PRIM_COUNT: usize = 8;

/// Map a built-in library type name to its `PactVtable::prims` index.
pub fn pact_prim_index(name: &str) -> Option<usize> {
    Some(match name {
        "int" => PACT_PRIM_INT,
        "float" => PACT_PRIM_FLOAT,
        "str" => PACT_PRIM_STR,
        "bool" => PACT_PRIM_BOOL,
        "dec" => PACT_PRIM_DEC,
        "array" => PACT_PRIM_LIST,
        "dict" => PACT_PRIM_DICT,
        "DataFrame" => PACT_PRIM_FRAME,
        _ => return None,
    })
}

/// O(1) dispatch vtable for one pact method slot `(pids, method)`.
/// Indexed directly by `AdtId` (`struct_id`) for structs/enum variants, and by
/// `PACT_PRIM_*` for built-in runtime value kinds.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct PactVtable {
    pub adts: Vec<Option<PactTarget>>,
    pub prims: [Option<PactTarget>; PACT_PRIM_COUNT],
}

#[derive(Clone)]
pub struct Program {
    pub entry: BodyId,
    pub chunks: IdVec<BodyId, Chunk>,
    pub signatures: IdVec<BodyId, Option<Function>>,
    pub strs: StrInterner,
    pub bytes: Vec<u8>,
    pub root: Module,
    /// Struct/variant names, indexed by the same `AdtId`/`struct_id` that `NewInstance` and
    /// runtime instances carry -- lets `print`/`display` show `Node { .. }` instead of `@3 { .. }`.
    pub struct_names: IdVec<AdtId, String>,
    /// Method name -> `BodyId`, indexed the same way as `struct_names` -- lets a host call an
    /// instance method by name from outside the running program (a debugger asking a live value
    /// to render itself via a user-defined pact, say) without the call needing to be written
    /// into the script's own source. Not used by the interpreter itself: every in-script method
    /// call already resolves straight to a `CallDirect` (monomorphic) or a compiled `IsInstance`
    /// chain (dispatch through a pact-typed value) at compile time, neither of which needs a
    /// runtime table -- see `emit_pact_dispatch`.
    pub methods: IdVec<AdtId, HashMap<String, BodyId>>,
    /// Declared field names in slot order, indexed the same way as `struct_names` -- lets a
    /// host label an instance's fields by name instead of position (a debugger's structural
    /// inspector, say). Tuple-struct members show up as their positional index stringified
    /// ("0", "1", ..), matching `solve::ResolvedAdt::fields`, which this is copied from.
    pub field_names: IdVec<AdtId, Vec<String>>,
    /// For an adt that is one enum variant's layout, its index in the enum's
    /// declaration order (`Out::Playing` → 0, `Out::Won` → 1, `Out::Draw` → 2);
    /// `None` for structs and single-variant layouts that are their own adt.
    /// Lets a host read a variant instance as its channel ordinal the way the
    /// old int flags read — `Playing` is falsy, any decided variant is not.
    pub variant_ordinals: IdVec<AdtId, Option<u32>>,
    /// Declared unit per field, parallel to `field_names` -- copied from
    /// `solve::ResolvedAdt::member_dims`. A host's value diagram reads
    /// `index` fields as pointers into an array.
    pub field_dims: IdVec<AdtId, Vec<Option<shared::units::Dim>>>,
    /// `print`/`dbg`/`warn` call site -> the dimension of the reported value, computed by
    /// the dims pass — the natives append it so `print(25kW)` reads `25000 W`
    /// rather than a bare `25000`. Keyed by the same call `Location` the `Prints`
    /// fixture attributes; empty in programs a loader didn't solve.
    pub print_dims: HashMap<Location, shared::units::Dim>,
    /// Top-level echo site -> how the echoed quantity shows: in the unit the
    /// program wrote for its dimension (`12lb` echoes `12 lb`). Empty in programs
    /// a loader didn't solve.
    pub echo_units: HashMap<Location, shared::units::Shown>,
    /// Display site (`print`/`dbg`/`warn` call, top-level echo) -> the shown
    /// value's static shape: tuple parentheses and units the runtime value
    /// cannot tell (r[impl lina.display.one]).
    pub print_shapes: HashMap<Location, shared::units::Shape>,
    /// The shapes `__shown` renders f-string holes by, by index.
    pub hole_shapes: Vec<shared::units::Shape>,
    /// Per adt, each field's display shape (its declared unit), parallel to
    /// `field_names`.
    pub field_shapes: IdVec<AdtId, Vec<shared::units::Shape>>,
    /// The unit the page wrote for each dimension a display names.
    pub shown_units: HashMap<shared::units::Dim, shared::units::Shown>,
    /// Per adt (a variant's id too), the body of its `show` when its type
    /// implements `Show`: the renderer calls it for a nested value
    /// (r[impl lina.show.runtime]).
    pub show_bodies: IdVec<AdtId, Option<BodyId>>,
    /// Declared member types, parallel to `field_names` -- copied from
    /// `solve::ResolvedAdt::member_tys`. `Ty::Param`s stand for the adt's
    /// own params (see `member_tys`), so generic fields stay generic until
    /// a host substitutes call-site args. This is the heap-walker's real
    /// type table: it replaces per-field *value* inference (a field read
    /// as Int everywhere may still declare `float`) and lets snapshot
    /// marking follow exactly the fields that can hold heap pointers.
    pub field_tys: IdVec<AdtId, Vec<Ty>>,
    /// Per adt, whether the program never mutates it (no `set_field`, no
    /// `set_index` into a tuple struct, no receiver-mutating native): such an
    /// instance has no identity anyone can observe, so a host may draw it
    /// inline in its holder like a scalar. Inferred by `codegen::opt`.
    pub value_adts: IdVec<AdtId, bool>,
    /// Per adt, whether it was declared `value struct` / `struct S @value`:
    /// inline unboxed scalar layout (`Val::InlineStruct`) with zero GC boxing.
    pub unboxed_adts: IdVec<AdtId, bool>,
    /// Functions marked `#[test]`, in source order. Each name is a fn path in `root`.
    pub tests: Vec<String>,
    /// The program's `unit` declarations, snapshotted when it finished
    /// parsing — the names `18tile`-style literals were lexed against.
    /// A `Vm` installs them before dispatch so `.to("tile")` still resolves
    /// after a different program compiled in between.
    pub units: std::rc::Rc<shared::units::CustomUnits>,
    /// O(1) runtime dispatch vtables for pact methods (`Op::CallPact`), indexed
    /// by the dense table id assigned during IR lowering.
    pub pact_vtables: Vec<PactVtable>,
    /// Compiled typed bulk-execution kernels (`Op::BulkEval`), indexed by plan id.
    pub bulk_plans: Vec<crate::BulkPlan>,
    /// Compact source-span records for every runtime trap check eliminated by
    /// octagon / difference-logic analysis.
    // r[impl lina.blood3.octagon]
    pub proved_traps: Vec<shared::ProvedTrap>,
    /// Compiled `machine` declarations for bounded BFS model checking.
    pub machines: Vec<crate::MachineSpec>,
    /// Compiled `@refines` / `law refines` obligations for differential checks.
    pub refines: Vec<crate::CompiledRefinesSpec>,
}

/// Everything a script declares, in declaration order: the fns, consts, types, and modules of
/// each scope.
#[derive(Debug, Clone, Default)]
pub struct Module {
    pub functions: IndexMap<String, Function>,
    pub constants: IndexMap<String, Constant>,
    pub types: IndexMap<String, Type>,
    pub modules: IndexMap<String, Module>,
}

impl Module {
    /// Looks a fn up by `::` path from this module, so `"tick"` and `"game::tick"` both work.
    pub fn function(&self, path: &str) -> Option<&Function> {
        match path.rsplit_once("::") {
            Some((module, name)) => self.module(module)?.functions.get(name),
            None => self.functions.get(path),
        }
    }

    /// Looks a type up by `::` path, so `"Foo"` and `"game::Foo"` both work.
    pub fn ty(&self, path: &str) -> Option<&Type> {
        match path.rsplit_once("::") {
            Some((module, name)) => self.module(module)?.types.get(name),
            None => self.types.get(path),
        }
    }

    /// Looks a method up by `::` path, so `"Foo::bar"` and `"game::Foo::bar"` both work.
    pub fn method(&self, path: &str) -> Option<&Function> {
        let (ty, name) = path.rsplit_once("::")?;
        self.ty(ty)?.methods.get(name)
    }

    pub fn module(&self, path: &str) -> Option<&Module> {
        path.split("::")
            .try_fold(self, |module, name| module.modules.get(name))
    }
}

impl Program {
    /// [`layout_fingerprint`] of this program.
    pub fn layout_fingerprint(&self) -> u64 {
        layout_fingerprint(self.entry, &self.chunks, &self.bytes, &self.strs)
    }

    /// Decode one body/chunk's op stream into `(offset, op)` pairs — offsets are
    /// absolute into [`Self::bytes`] (so `BlockTarget::ByteOffset` targets and
    /// generated `code.ip` writes line up). The chunk's stream ends at the next
    /// chunk's offset or the end of `bytes`.
    pub fn ops(&self, body: BodyId) -> Vec<(usize, Op)> {
        let chunk = &self.chunks[body];
        let end = self
            .chunks
            .iter()
            .map(|(_, c)| c.offset)
            .filter(|o| *o > chunk.offset)
            .min()
            .unwrap_or(self.bytes.len());
        let mut decoder = Decoder {
            bytes: self.bytes.clone(),
            ip: chunk.offset,
        };
        let mut out = Vec::new();
        while decoder.ip < end {
            let offset = decoder.ip;
            out.push((offset, Op::decode(&mut decoder)));
        }
        out
    }

    /// Whether the opcode at absolute byte offset `abs_ip` inside `body` was
    /// proved trap-free by octagon analysis.
    pub fn checked_op(&self, body: BodyId, abs_ip: usize) -> shared::CheckedOp {
        let chunk = &self.chunks[body];
        match abs_ip.checked_sub(chunk.offset).and_then(|r| u32::try_from(r).ok()) {
            Some(rel) => chunk.checked_op(rel),
            None => shared::CheckedOp::Checked,
        }
    }
}

/// A hash of everything a generated body bakes in from its program: the
/// code bytes, each chunk's offset, args, regs, params, captures and
/// proved-trap-free ops, the string table and the entry. Unlike
/// [`content_hashes`] it sees addresses: a `BodyId`, `StrId` or chunk
/// offset that moves changes it. bcgen puts it in its output, and
/// `Vm::install_bc_for` refuses bodies whose hash is not the loaded
/// program's, even when the two body tables are the same size.
pub fn layout_fingerprint(entry: BodyId, chunks: &IdVec<BodyId, Chunk>, bytes: &[u8], strs: &StrInterner) -> u64 {
    struct Fnv(u64);
    impl Fnv {
        fn bytes(&mut self, b: &[u8]) {
            for &x in b {
                self.0 = (self.0 ^ u64::from(x)).wrapping_mul(0x0000_0100_0000_01b3);
            }
        }
        fn word(&mut self, w: u64) {
            self.bytes(&w.to_le_bytes());
        }
    }
    let mut h = Fnv(0xcbf2_9ce4_8422_2325);
    h.word(entry.index() as u64);
    h.word(bytes.len() as u64);
    h.bytes(bytes);
    h.word(chunks.len() as u64);
    for (_, c) in chunks.iter() {
        h.word(c.offset as u64);
        h.word(u64::from(c.args));
        h.word(u64::from(c.regs));
        h.word(c.params.len() as u64);
        for r in &c.params {
            h.word(r.index() as u64);
        }
        h.word(c.captures.len() as u64);
        for r in &c.captures {
            h.word(r.index() as u64);
        }
        let mut proved: Vec<u32> = c.proved_ops.iter().copied().collect();
        proved.sort_unstable();
        h.word(proved.len() as u64);
        for ip in proved {
            h.word(u64::from(ip));
        }
        h.word(c.step_fallbacks.len() as u64);
        for &(from, to) in &c.step_fallbacks {
            h.word(u64::from(from));
            h.word(u64::from(to));
        }
    }
    h.word(strs.len() as u64);
    for i in 0..strs.len() {
        let s = strs.id_at(i).unwrap_or("");
        h.word(s.len() as u64);
        h.bytes(s.as_bytes());
    }
    h.0
}

/// A `BodyId` operand is an *address*, not content: re-emitting a
/// program in a different body order rewrites every `call_direct`,
/// `new_closure`, `load_body` and `trace_edge` operand without changing
/// what the code does. `content_hashes` gives each body a hash that is
/// blind to that — every `BodyId` operand is re-encoded carrying the
/// callee's own content hash instead of its index, iterated so the
/// normalization propagates up the call graph. Acyclic graphs reach a
/// fixpoint within `ROUNDS` passes; recursive cycles keep mutating but
/// still deterministically — two compilations of the same program take
/// the same trajectory and land on the same hashes regardless.
///
/// Residual addresses: `AdtId`/`StrId` operands are compile-order too
/// but follow source order, not lambda emission order, so they survive
/// the index shifts `BodyId` sees. `Reg`, `BlockTarget` (chunk-
/// relative) and inline `Constant` values are already content.
pub fn content_hashes(chunks: &IdVec<BodyId, Chunk>, bytes: &[u8]) -> Vec<u32> {
    let mut ends: Vec<usize> = chunks.iter().map(|(_, c)| c.offset).collect();
    ends.sort_unstable();
    let ops_of: Vec<Vec<Op>> = chunks
        .iter()
        .map(|(_, c)| {
            let end = ends
                .iter()
                .find(|e| **e > c.offset)
                .copied()
                .unwrap_or(bytes.len());
            let mut d = Decoder {
                bytes: bytes.to_vec(),
                ip: c.offset,
            };
            let mut v = Vec::new();
            while d.ip < end {
                v.push(Op::decode(&mut d));
            }
            v
        })
        .collect();
    // `BodyId::from(hash)` plants the callee's content hash where its
    // index would encode — encode carries the u32, it never validates.
    const ROUNDS: usize = 8;
    let mut h = vec![0u32; ops_of.len()];
    for _ in 0..ROUNDS {
        let mut next = Vec::with_capacity(ops_of.len());
        for ops in &ops_of {
            let mut e = Encoder::new();
            for op in ops {
                let op = match op {
                    Op::NewClosure { dst, body, captures } => Op::NewClosure {
                        dst: *dst,
                        body: BodyId::from(h[body.index()]),
                        captures: captures.clone(),
                    },
                    Op::LoadBody { dst, body } => Op::LoadBody {
                        dst: *dst,
                        body: BodyId::from(h[body.index()]),
                    },
                    Op::CallDirect { dst, body, args } => Op::CallDirect {
                        dst: *dst,
                        body: BodyId::from(h[body.index()]),
                        args: args.clone(),
                    },
                    Op::TraceEdge { callee } => Op::TraceEdge {
                        callee: BodyId::from(h[callee.index()]),
                    },
                    _ => op.clone(),
                };
                op.encode(&mut e);
            }
            let mut hash: u32 = 0x811c_9dc5;
            for b in e.finish() {
                hash = (hash ^ b as u32).wrapping_mul(0x0100_0193);
            }
            next.push(hash);
        }
        if next == h {
            break;
        }
        h = next;
    }
    h
}

/// A struct or enum the script declared with whatever its `impl` blocks put on it.
#[derive(Debug, Clone, Default)]
pub struct Type {
    pub vis: Vis,
    /// Field names in declaration order, or the indices of a tuple struct. Empty for an enum.
    pub fields: Vec<String>,
    /// Sorted by name, since the solver doesn't keep impls in declaration order.
    pub methods: IndexMap<String, Function>,
    /// Names of the pacts this type implements (`impl Game for W` → `"Game"`),
    /// sorted by declaration — how a host asks "which pacts does this page's
    /// type opt into" rather than guessing at method names.
    pub implements: Vec<String>,
}

#[derive(Debug, Clone)]
pub struct Function {
    pub body: BodyId,
    pub vis: Vis,
    pub header: FnHeader,
    pub defaults: Vec<Option<Constant>>,
}

impl Function {
    /// Checks a host call against the signature. `given` are the argument types (`None` for a
    /// non-mimas type, trailing defaulted parameters may be left out) and `returns` is what the
    /// host expects back.
    pub fn check(&self, path: &str, given: &[Option<Ty>], returns: Option<&Ty>) -> Result<()> {
        let params = &self.header.parameters;
        let required = params
            .iter()
            .position(|p| p.has_default)
            .unwrap_or(params.len());
        if !(required..=params.len()).contains(&given.len()) {
            let takes = if required == params.len() {
                params.len().to_string()
            } else {
                format!("{required} to {}", params.len())
            };
            return Err(Error::msg(format!(
                "`{path}` takes {takes} arguments, got {}",
                given.len()
            )));
        }
        for (i, (param, ty)) in params.iter().zip(given).enumerate() {
            if ty.as_ref() != Some(&param.ty) {
                return Err(Error::msg(format!(
                    "argument {} of `{path}` is `{}`, but a `{}` was passed",
                    i + 1,
                    param.ty,
                    ty.as_ref()
                        .map_or("non-mimas type".to_string(), Ty::to_string)
                )));
            }
        }
        if returns != Some(&*self.header.return_ty) {
            return Err(Error::msg(format!(
                "`{path}` returns `{}`, but the host asked for `{}`",
                self.header.return_ty,
                returns.map_or("a non-mimas type".to_string(), Ty::to_string)
            )));
        }
        Ok(())
    }
}

#[derive(Debug, Clone)]
pub struct Chunk {
    pub offset: usize,
    pub args: u16,
    pub regs: u16,
    pub params: Vec<Reg>,
    pub captures: Vec<Reg>,
    /// The names a host reads: in the entry body, the program's top-level
    /// bindings, what `Vm::resolve_name` finds and what a page lists as its
    /// values; in any other body, its own locals.
    pub locals: HashMap<String, Reg>,
    /// Named locals that stay out of `locals`: a local the compiler made
    /// (`$fidx`, the index a `for` over a list walks with) in any body, and
    /// in the entry body a local of a block, a loop or a match arm, which
    /// belongs to that construct and not to the top level. Only
    /// `Vm::rebind` reads these, so a live edit still resumes a paused loop
    /// in place. A debug compile keeps the entry body's source-named ones
    /// in `locals` for the step debugger. r[impl lina.inspect.scoped]
    pub scoped: HashMap<String, Reg>,
    /// Named struct locals the optimizer dissolved, by name: the registers to
    /// rebuild each from (`locals` still maps the name to its unwritten slot).
    pub shadows: HashMap<String, crate::Shadow<Reg>>,
    /// Registers of named locals that hold a capture cell, a `__Cell`
    /// instance: a frame view reads the local's value out of its one field.
    /// r[impl lina.closure.capture-cell]
    pub cells: Vec<Reg>,
    // chunk-relative byte offset -> loc that applies from that offset up to the next entry.
    // sorted and deduped against the previous loc -- hermes/v8-style sparse table. consult via
    // `loc_at`; an empty table or an ip before the first entry resolves to `Location::SYNTHETIC`.
    pub locs: Vec<(u32, Location)>,
    /// Value class of each register, indexed by `Reg`. Registers are only reused within one
    /// class (`Str`/`Generic` share a class and widen to `Generic`), so every write to a
    /// register holds a value of its kind. The VM ignores this; wasmgen's
    /// `analyze_body` re-derives classes rather than reading it.
    pub kinds: Vec<OperandKind>,
    /// Chunk-relative byte offsets of ops proven trap-free by octagon analysis.
    // r[impl lina.blood3.octagon]
    pub proved_ops: std::collections::HashSet<u32>,
    /// Sorted `(bulk_eval_rel_ip, cold_fallback_rel_ip)` redirects for entry-body
    /// `OpCode::BulkEval` ops that inlined direct user function calls. Empty for
    /// ordinary chunks; consulted only by `Vm::debug_step` before dispatching.
    pub step_fallbacks: Vec<(u32, u32)>,
}

impl Chunk {
    /// Resolve the loc for the opcode whose start byte is at chunk-relative `ip`.
    pub fn loc_at(&self, ip: u32) -> Location {
        let idx = self.locs.partition_point(|(off, _)| *off <= ip);
        if idx == 0 {
            Location::SYNTHETIC
        } else {
            self.locs[idx - 1].1
        }
    }

    /// Whether the opcode at chunk-relative byte offset `ip` is proved trap-free.
    pub fn checked_op(&self, ip: u32) -> shared::CheckedOp {
        if self.proved_ops.contains(&ip) {
            shared::CheckedOp::Proved
        } else {
            shared::CheckedOp::Checked
        }
    }
}

pub(crate) struct Encoder(Vec<u8>);
impl Encoder {
    pub fn new() -> Self {
        Self(vec![])
    }

    pub fn len(&self) -> usize {
        self.0.len()
    }

    pub fn finish(self) -> Vec<u8> {
        self.0
    }

    pub fn u8(&mut self, v: impl Into<u8>) {
        self.0.push(v.into());
    }

    pub fn reg(&mut self, v: Reg) {
        self.u16(u16::try_from(u32::from(v)).unwrap());
    }

    pub fn u16(&mut self, v: impl Into<u16>) {
        self.0.extend(v.into().to_le_bytes());
    }

    pub fn u32(&mut self, v: impl Into<u32>) {
        self.0.extend(v.into().to_le_bytes());
    }

    pub fn i64(&mut self, v: impl Into<i64>) {
        self.0.extend(v.into().to_le_bytes());
    }

    pub fn f64(&mut self, v: impl Into<f64>) {
        self.0.extend(v.into().to_le_bytes());
    }
}

pub struct Decoder {
    pub bytes: Vec<u8>,
    pub ip: usize,
}

impl Decoder {
    #[inline(always)]
    pub fn u8(&mut self) -> u8 {
        debug_assert!(
            self.ip < self.bytes.len(),
            "decode past end: ip {} len {}",
            self.ip,
            self.bytes.len()
        );
        let v = unsafe { *self.bytes.as_ptr().add(self.ip) };
        self.ip += 1;
        v
    }

    #[inline(always)]
    pub fn u16(&mut self) -> u16 {
        debug_assert!(
            self.ip + 2 <= self.bytes.len(),
            "decode past end: ip {} len {}",
            self.ip,
            self.bytes.len()
        );
        let v = unsafe {
            self.bytes
                .as_ptr()
                .add(self.ip)
                .cast::<u16>()
                .read_unaligned()
        };
        self.ip += 2;
        u16::from_le(v)
    }

    #[inline(always)]
    pub fn u32(&mut self) -> u32 {
        debug_assert!(
            self.ip + 4 <= self.bytes.len(),
            "decode past end: ip {} len {}",
            self.ip,
            self.bytes.len()
        );
        let v = unsafe {
            self.bytes
                .as_ptr()
                .add(self.ip)
                .cast::<u32>()
                .read_unaligned()
        };
        self.ip += 4;
        u32::from_le(v)
    }

    #[inline(always)]
    pub fn peek_u32(&self, at: usize) -> u32 {
        debug_assert!(
            at + 4 <= self.bytes.len(),
            "peek past end: at {} len {}",
            at,
            self.bytes.len()
        );
        let v = unsafe { self.bytes.as_ptr().add(at).cast::<u32>().read_unaligned() };
        u32::from_le(v)
    }

    #[inline(always)]
    pub fn i64(&mut self) -> i64 {
        debug_assert!(
            self.ip + 8 <= self.bytes.len(),
            "decode past end: ip {} len {}",
            self.ip,
            self.bytes.len()
        );
        let v = unsafe {
            self.bytes
                .as_ptr()
                .add(self.ip)
                .cast::<i64>()
                .read_unaligned()
        };
        self.ip += 8;
        i64::from_le(v)
    }

    #[inline(always)]
    pub fn f64(&mut self) -> f64 {
        debug_assert!(
            self.ip + 8 <= self.bytes.len(),
            "decode past end: ip {} len {}",
            self.ip,
            self.bytes.len()
        );
        let v = unsafe {
            self.bytes
                .as_ptr()
                .add(self.ip)
                .cast::<u64>()
                .read_unaligned()
        };
        self.ip += 8;
        f64::from_bits(u64::from_le(v))
    }
}

pub trait Decode: Sized {
    fn decode(decoder: &mut Decoder) -> Self;
}

impl Decode for bool {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        decoder.u8() != 0
    }
}

impl Decode for OpCode {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        let b = decoder.u8();
        debug_assert!(
            (b as usize) < OpCode::COUNT,
            "invalid OpCode byte {b}: bytecode IP desync (codegen bug)"
        );
        unsafe { std::mem::transmute::<u8, OpCode>(b) }
    }
}

impl Decode for BinOp {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        let b = decoder.u8();
        debug_assert!(
            (b as usize) <= BinOp::Nor as usize,
            "invalid BinOp byte {b}: bytecode desync"
        );
        unsafe { std::mem::transmute::<u8, BinOp>(b) }
    }
}

impl Decode for UnaryOp {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        let b = decoder.u8();
        debug_assert!(
            (b as usize) <= UnaryOp::FloatAbs as usize,
            "invalid UnaryOp byte {b}: bytecode desync"
        );
        unsafe { std::mem::transmute::<u8, UnaryOp>(b) }
    }
}

impl Decode for Constant {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        let b = decoder.u8();
        debug_assert!(
            (b as usize) <= ConstantCode::Dec as usize,
            "invalid ConstantCode byte {b}: bytecode desync"
        );
        let code = unsafe { std::mem::transmute::<u8, ConstantCode>(b) };
        match code {
            ConstantCode::Bool => Constant::Bool(decoder.u8() == 1),
            ConstantCode::Int => Constant::Int(decoder.i64()),
            ConstantCode::Float => Constant::Float(decoder.f64()),
            ConstantCode::Str => Constant::Str(StrId::from(decoder.u32())),
            ConstantCode::Array => {
                let len = decoder.u32() as usize;
                let mut items = Vec::with_capacity(len);
                for _ in 0..len {
                    items.push(Constant::decode(decoder));
                }
                Constant::Array(items)
            }
            ConstantCode::Null => Constant::Null,
            ConstantCode::Dec => Constant::Dec(decoder.i64()),
        }
    }
}

impl Decode for Reg {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        Reg::from(u32::from(decoder.u16()))
    }
}

impl Decode for BodyId {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        BodyId::from(decoder.u32())
    }
}

impl Decode for AdtId {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        AdtId::from(decoder.u32())
    }
}

impl Decode for NativeId {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        NativeId::from(decoder.u32())
    }
}

impl Decode for BlockTarget {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        BlockTarget::ByteOffset(decoder.u32() as usize)
    }
}

impl Decode for AccessKind {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        let b = decoder.u8();
        debug_assert!(
            (b as usize) <= AccessKind::OptionalMask as usize,
            "invalid AccessKind byte {b}: bytecode desync"
        );
        unsafe { std::mem::transmute::<u8, AccessKind>(b) }
    }
}

impl Decode for OpFormatPart {
    #[inline(always)]
    fn decode(decoder: &mut Decoder) -> Self {
        let b = decoder.u8();
        debug_assert!(
            (b as usize) <= OpFormatPartCode::Value as usize,
            "invalid OpFormatPartCode byte {b}: bytecode desync"
        );
        let code = unsafe { std::mem::transmute::<u8, OpFormatPartCode>(b) };
        match code {
            OpFormatPartCode::Literal => OpFormatPart::Literal(StrId::from(decoder.u32())),
            OpFormatPartCode::Value => OpFormatPart::Value(Reg::decode(decoder)),
        }
    }
}
