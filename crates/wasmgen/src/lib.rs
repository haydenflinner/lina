//! mimas-wasmgen — emit a freestanding wasm module from a compiled mimas
//! [`compile::Ir`] (the SSA-ish block IR) via the Bytecode Alliance `waffle`
//! backend: [`wfull::emit_waffle_ir`].
//!
//! Third specialization lane next to bcgen (Rust source, AOT) and jit
//! (Cranelift, runtime/native): pure byte emission, so the emitter itself runs
//! anywhere — including inside wasm, i.e. runtime codegen on the browser host
//! where neither rustc nor Cranelift can produce executable code.
//!
//! A body that can't emit is skipped, not fatal — the caller keeps it on the
//! interpreter. Every body of every corpus game currently emits.
//!
//! Layout: `wrt` holds the shared substrate (class analysis, heap tags,
//! statics, hand-coded helpers, dynamic-call trampolines); `wfull` lowers
//! bodies to waffle `FunctionBody`s and assembles the module.
//!
//! Divergences from the interpreter, all deliberate at this stage:
//! - checked int arith traps (`unreachable`) instead of raising
//!   `RtErr::IntegerOverflow` — same halt, different payload.
//! - `x % 0` / `x / 0` trap in wasm where the interpreter raises
//!   `ModByZero`/`DivByZero` — same control transfer, no `RtErr`.
//! - out-of-range int shifts (`count < 0 || count >= 64`) trap (`unreachable`)
//!   in wasm where the interpreter raises `RtErr::InvalidShift` — same halt,
//!   different payload.
//! - `i64::MIN % -1` traps (`unreachable`) in wasm where the interpreter
//!   raises `RtErr::IntegerOverflow` — same halt, different payload.
//! - an inline `x.clamp(lo, hi)` with a NaN bound or `lo > hi` traps where
//!   the interpreter raises `InvalidArgument` ([`MathOp::Clamp`]).
//! - a `raise` writes its payload to the exported raise record
//!   ([`RAISED_NONE`] and the rest) and returns a zero of the body's
//!   result type. The record stays set while the zero passes through the
//!   callers that return it, up to the nearest call site that checks the
//!   result (`?`, `catch`, `!`) or drops it. That site reads and clears
//!   the record, so it sees what the interpreter sees. A raise with no
//!   such site above it (a host calls the export) traps (`unreachable`)
//!   with the record set.
//! - a raised value that a body keeps in a local or a join takes the
//!   record with it: the call site moves the record into a shadow class
//!   and payload that travel with the value. A `return` of the value
//!   raises it again, and a value the body drops takes its raise with it.
//!   A kept raise that reaches any other use (an f-string, an argument, a
//!   field) refuses the body ("where wasm cannot keep it"). The result of
//!   a call through a closure or a pact may raise too: if it escapes that
//!   way, the call runs with no catching site, so a raise traps with the
//!   record set.
//! - each export `bN` is an entry wrapper. It clears the record, sets
//!   `__catching` to 0, calls the body, and on a normal end puts back the
//!   `__catching` it found. One instance can run its exports in turn, and
//!   a raise or a trap in one call leaves nothing for the next. A trap
//!   ends with `__catching` as it was at the trap.

pub mod wasi_p2;
pub mod wfull;
mod wraise;
pub mod wrt;

/// Scalar register class — the wasm local's type.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug, PartialOrd, Ord)]
pub enum K {
    Int,
    Float,
    Bool,
    /// opaque 8-byte word — native passthrough for classless/handle values
    /// (never a register class; only an import-arg/ret kind)
    Word,
}
#[derive(Debug, Clone)]
pub struct Skip {
    pub body: usize,
    pub reason: String,
}

/// One emitted body.
#[derive(Debug, Clone)]
pub struct Body {
    /// Chunk index in the program.
    pub body: usize,
    /// Function index inside the module (emission order).
    pub func: u32,
    /// Export name — `b{body}`.
    pub name: String,
}

pub struct Wasmgen {
    /// Finished `.wasm` binary.
    pub bytes: Vec<u8>,
    /// Emitted bodies, in body order.
    pub bodies: Vec<Body>,
    /// Bodies skipped (unsupported inst or operand class).
    pub skipped: Vec<Skip>,
}

pub(crate) type Bail = String;

// ---------- analysis ----------

pub(crate) const K_INT: u8 = 1;
pub(crate) const K_FLOAT: u8 = 2;
pub(crate) const K_BOOL: u8 = 4;

pub(crate) fn kbit(k: K) -> u8 {
    match k {
        K::Int => K_INT,
        K::Float => K_FLOAT,
        K::Bool => K_BOOL,
        K::Word => 0,
    }
}
#[derive(Clone, Debug)]
pub(crate) struct Sig {
    pub params: Vec<K>,
    pub ret: Option<K>,
}

/// Emit the module. Skipped bodies are reported, not fatal — the caller keeps
/// them on the interpreter lane.
/// Instrumentation knobs for the structured lane.
#[derive(Default, Clone, Copy)]
pub struct Opts {
    /// Decrement imported mutable global `env.__fuel` per op; trap when it
    /// goes negative.
    pub fuel: bool,
    /// Trap when imported mutable global `env.__pause` is nonzero, checked at
    /// every loop back-edge. (Structured lane can't suspend mid-function —
    /// this halts, it doesn't resume.)
    pub pause: bool,
    /// Write one byte per executed op into exported `memory` at op index.
    pub coverage: bool,
}
/// Passthrough-native classification for [`wfull::emit_waffle_ir`]'s
/// linear-memory sink: the named natives record `(id, arg words)` into an
/// exported buffer instead of crossing the wasm import boundary, and the
/// host replays them in order. Return semantics are fixed per kind — the
/// sink is only for natives whose result the wasm side can produce itself.
#[derive(Clone, Copy)]
pub enum SinkKind {
    /// No result — `cov::hit(p)`.
    Hit,
    /// Result is the last argument, bit-preserved —
    /// `lhs`/`rhs`/`cmp`/`cond`/`dec` all follow this shape.
    Passthru,
    /// Result is constant 1 — `cov::begin(d)`'s always-true gate.
    Begin,
    /// Point-marker only: `cov::hit(p)` — writes `u8[ptmap+p]=1`, no record,
    /// no result. Point hits are ~70% of sink traffic; a bitmap drains them
    /// O(new-points) instead of O(hits).
    Point,
    /// Point-marker + passthrough: `cov::pass(p, v)` — marks `ptmap[p]` and
    /// returns `v` bit-preserved.
    PointPass,
    /// Operand push: `cov::lhs`/`cov::rhs` — pushes the arg onto the
    /// wasm-side operand stack (f64 + numeric flag), returns it bit-preserved.
    Leaf,
    /// Non-comparison leaf: `cov::cond(d, k, v)` — sets the leaf bit and
    /// the flag-side dist cell, returns `v`.
    Cond,
    /// Comparison leaf: `cov::cmp(d, k, op, v)` — pops two operands,
    /// computes the gap/near into the dist cells, sets the leaf bit,
    /// returns `v`.
    Cmp,
    /// Decision outcome: `cov::dec(d, v)` — writes one sink record
    /// `(d, v, leafbits[d])` for the row item, returns `v`.
    Dec,
}

/// native id -> sink kind; see [`SinkKind`].
pub type CovSink = std::collections::HashMap<u32, SinkKind>;

/// Pure math natives emitted inline as wasm float ops instead of as
/// `env` imports (a JS boundary call is ~100x an f64.abs). Each op keeps
/// the VM's result bit for bit, NaN and signed zero included. Where a
/// wasm op disagrees with the Rust native, the emitter adds the compare
/// and select that make it agree.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MathOp {
    /// `Float::abs` (f64 -> f64)
    Abs,
    /// `Float::min` (f64 f64 -> f64). Rust `f64::min`: a NaN operand gives
    /// the other operand. Wasm `f64.min` gives NaN, so the emitter selects.
    Min,
    /// `Float::max` (f64 f64 -> f64), NaN handled as for [`MathOp::Min`].
    Max,
    /// `Float::floor` (f64 -> f64)
    Floor,
    /// identity passthrough — `Float::to` (units are advisory; `x.to(m) = x`)
    Identity,
    /// `Float::clamp` (f64 f64 f64 -> f64). Rust `f64::clamp`: a NaN `x`
    /// stays NaN and `-0.0` stays `-0.0`, so this is two compares and two
    /// selects, not `f64.min(f64.max(..))` (which turns `-0.0` into `0.0`).
    /// A NaN bound or `lo > hi` is an error in the VM; here it traps.
    Clamp,
    /// `Float::to_int` (f64 -> i64). Rust `as i64` truncates toward zero,
    /// saturates out of range and gives 0 for NaN: `i64.trunc_sat_f64_s`
    /// does the same.
    ToInt,
}

impl MathOp {
    /// Whether a call with `n` args inlines. `Float::to` passes its unit
    /// as a second arg and returns the first unchanged. A call with any
    /// other count stays an import.
    pub fn takes(self, n: usize) -> bool {
        match self {
            MathOp::Identity => n >= 1,
            MathOp::Abs | MathOp::Floor | MathOp::ToInt => n == 1,
            MathOp::Min | MathOp::Max => n == 2,
            MathOp::Clamp => n == 3,
        }
    }
}

impl MathOp {
    /// The class a call with `n` args produces when it inlines. `Float::to`
    /// returns its first arg, whose class the call does not fix: `None`.
    /// A call that does not inline is `None` too.
    pub(crate) fn ret(self, n: usize) -> Option<K> {
        if !self.takes(n) {
            return None;
        }
        match self {
            MathOp::Identity => None,
            MathOp::ToInt => Some(K::Int),
            MathOp::Abs | MathOp::Floor | MathOp::Min | MathOp::Max | MathOp::Clamp => Some(K::Float),
        }
    }
}

/// The hosts' table of natives, keyed by `NativeId.index()`: the ones that
/// emit inline as wasm float ops ([`MathOp`]), and the declared result
/// class of the others ([`MathNatives::set_class`]).
///
/// A native that stays an import returns what its import returns. With no
/// class, its result is a word, and an f-string guesses its type: a word 0
/// prints as `null`, a float as the digits of its bits. A host that gives
/// the class from the native's declared return type
/// ([`native_class`]) gets an int or a float the formatter prints right.
#[derive(Clone, Debug, Default)]
pub struct MathNatives {
    ops: std::collections::HashMap<u32, MathOp>,
    classes: std::collections::HashMap<u32, K>,
}

impl MathNatives {
    pub fn new() -> Self {
        Self::default()
    }

    /// Emit native `id` inline as `op`.
    pub fn insert(&mut self, id: u32, op: MathOp) -> Option<MathOp> {
        self.ops.insert(id, op)
    }

    /// The inline op of native `id`, if it has one.
    pub fn get(&self, id: &u32) -> Option<&MathOp> {
        self.ops.get(id)
    }

    /// Native `id` returns a `class` value: its import returns that wasm
    /// type, and the emitter reads the result as that class.
    pub fn set_class(&mut self, id: u32, class: K) {
        self.classes.insert(id, class);
    }

    /// Native `id` returns a value of its declared return type `ret`: an
    /// int, float or bool sets that class ([`native_class`]). Any other
    /// type, or none, leaves the native's result a word. A host calls this
    /// for each native it lists, with the return type the library declares.
    pub fn declare(&mut self, id: u32, ret: Option<&shared::Ty>) {
        if let Some(k) = ret.and_then(native_class) {
            self.set_class(id, k);
        }
    }

    /// The class a call of native `id` with `n` args produces: the inline
    /// op's, else the declared class.
    pub(crate) fn result_class(&self, id: u32, n: usize) -> Option<K> {
        match self.ops.get(&id) {
            Some(op) if op.takes(n) => op.ret(n),
            _ => self.classes.get(&id).copied(),
        }
    }
}

/// The class of a native's declared return type, when it is a plain int,
/// float or bool. Every other type (a string, an option, a raisable
/// result, a struct) stays a word.
pub fn native_class(ty: &shared::Ty) -> Option<K> {
    match ty {
        shared::Ty::Int => Some(K::Int),
        shared::Ty::Float => Some(K::Float),
        shared::Ty::Bool => Some(K::Bool),
        _ => None,
    }
}

/// The inline op for a native named as the hosts name it
/// (`"float::clamp"`: receiver type, then method). One table for every
/// host, so a new op reaches `wgame`, the benches and the bake at once.
pub fn math_op(name: &str) -> Option<MathOp> {
    Some(match name {
        "float::abs" => MathOp::Abs,
        "float::min" => MathOp::Min,
        "float::max" => MathOp::Max,
        "float::floor" => MathOp::Floor,
        "float::to" => MathOp::Identity,
        "float::clamp" => MathOp::Clamp,
        "float::to_int" => MathOp::ToInt,
        _ => return None,
    })
}

// ---------- the raise record and string objects, for a host ----------

/// The raise record. A `raise` writes the payload to the exported global
/// `__raised` (i64) and its class to `__raised_k` (i32), then returns a
/// zero of the body's result type. The record stays pending through the
/// callers that return the zero, and the nearest call site that checks or
/// drops the result reads it and puts back the record it had before the
/// call. The exported global `__catching` (i32) counts those call sites
/// on the stack: when it is 0 the `raise` traps (`unreachable`) with the
/// record set, so a host that calls an export directly reads what was
/// raised ([`str_at`] for a string). `__raised_k` is [`RAISED_NONE`] when
/// nothing is pending, and after a trap with another cause (an integer
/// overflow, a division by zero, a failed unwrap of a value that was not
/// raised). The entry wrapper of each export clears the record and sets
/// `__catching` to 0 before the body runs, so a host can call exports of
/// one instance in turn.
pub const RAISED_NONE: i32 = 0;
/// `__raised` holds an int.
pub const RAISED_INT: i32 = 1;
/// `__raised` holds the bits of a float.
pub const RAISED_FLOAT: i32 = 2;
/// `__raised` holds 0 or 1.
pub const RAISED_BOOL: i32 = 3;
/// `__raised` holds the address of a heap object: read it with
/// [`str_at`] when it is a string.
pub const RAISED_WORD: i32 = 4;
/// The payload is `null`.
pub const RAISED_NULL: i32 = 5;

/// Why [`str_at`] read no string.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StrAtErr {
    /// The object header lies outside the memory.
    OutOfBounds { addr: u32 },
    /// The object at `addr` is not a string.
    NotStr { addr: u32, tag: u32 },
    /// The string is longer than the reader allows.
    TooLong { addr: u32, len: u32, max: u32 },
    /// The string's bytes lie outside the memory.
    BytesOutOfBounds { addr: u32, data: u32, len: u32 },
}

/// The bytes of the string object at `addr` in a module's memory: a tag
/// word, the data address, the length and the capacity, each a u32. Reads
/// at most `max` bytes and refuses any object that is not a string or does
/// not fit in `mem`.
pub fn str_at(mem: &[u8], addr: u32, max: u32) -> Result<&[u8], StrAtErr> {
    let word = |at: u32| -> Option<u32> {
        let a = at as usize;
        mem.get(a..a.checked_add(4)?).map(|b| u32::from_le_bytes(b.try_into().unwrap()))
    };
    let oob = StrAtErr::OutOfBounds { addr };
    let tag = word(addr).ok_or(oob.clone())?;
    if tag != wrt::TAG_STR {
        return Err(StrAtErr::NotStr { addr, tag });
    }
    let data = word(addr.checked_add(4).ok_or(oob.clone())?).ok_or(oob.clone())?;
    let len = word(addr.checked_add(8).ok_or(oob.clone())?).ok_or(oob)?;
    if len > max {
        return Err(StrAtErr::TooLong { addr, len, max });
    }
    let bytes = || StrAtErr::BytesOutOfBounds { addr, data, len };
    let end = (data as usize).checked_add(len as usize).ok_or_else(bytes)?;
    mem.get(data as usize..end).ok_or_else(bytes)
}
