use std::{
    cell::{Ref, RefCell},
    collections::HashMap,
    rc::Rc,
    sync::Arc,
};

use compile::{BinFault, BinOp, Scalar, UnaryOp};
#[cfg(any(feature = "dataframe", feature = "darkly", feature = "tensor"))]
use gc_arena::Static;
use gc_arena::{Collect, Gc, RefLock};
use shared::{BodyId, FnHeader};
use smallvec::SmallVec;

use crate::{RtErr, RtResult, heap::Ctx};

pub type SharedStr = Arc<str>;

#[derive(Copy, Clone, Default, Collect, Debug)]
#[collect(no_drop)]
pub enum Val<'gc> {
    #[default]
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// An exact decimal, 64 bits unboxed (`shared::dec`, docs/decimal.md).
    Dec(#[collect(require_static)] shared::dec::Dec),
    Fn(#[collect(require_static)] BodyId),
    Str(Str<'gc>),
    Array(Array<'gc>),
    /// A sequence backed by a homogeneous primitive store (`Vec<i64>` /
    /// `Vec<f64>`) instead of `Vec<Val>` — the structure-of-arrays twin of
    /// `Array`, born from `[]`/typed literals and demoting to a real `Array`
    /// in place on the first out-of-kind write. Distinct tag on purpose:
    /// every consumer that pattern-matches `Val::Array` (bcgen/JIT inline
    /// paths included) misses this and falls through to the helpers that box
    /// elements back into `Val`s. Semantically identical to `Array`.
    IntArray(IntArray<'gc>),
    /// Same storage as [`Val::IntArray`]; the tag records that the sequence
    /// was born from float content (see [`ArrayStore`]).
    FloatArray(FloatArray<'gc>),
    Dict(Dict<'gc>),
    Instance(Instance<'gc>),
    /// Unboxed inline scalar-aggregate `value struct` (up to 4 scalar fields).
    /// Stored directly inside `Val` with zero `Gc<RefLock<...>>` allocation.
    InlineStruct(crate::region::InlineStruct),
    /// Bump-allocated instance living inside an active lexical `region r { ... }`
    /// arena (`State::regions`), freed in O(1) on region exit with zero GC traffic.
    RegionInstance(crate::region::RegionRef),
    Closure(Closure<'gc>),
    /// A `raise`d value in flight — the payload is whatever `raise` was
    /// handed (a `str` note, a dict of context, a resume token), boxed on
    /// the heap since a `Val` can't hold a `Val` inline. Stringification
    /// only happens at the cold boundaries (`!` faults, `absolve` handlers,
    /// snapshotting); hosts reading `Flow::Return` or `Inspect::Raised` see
    /// the structured payload.
    Raised(Gc<'gc, Val<'gc>>),
    /// An immutable byte buffer (`std::bytes`): file contents, HTTP bodies,
    /// process pipes. Unlike `Str` it holds any byte, not only UTF-8, so
    /// binary data round-trips without loss. No `RefLock`: every op makes a
    /// new buffer, same reasoning as `PlExpr`.
    Bytes(Bytes<'gc>),
    #[cfg(feature = "dataframe")]
    DataFrame(DataFrame<'gc>),
    /// A `polars::prelude::Expr` under construction -- `col("x")`, `col("x") > 5`, and so on all
    /// build one of these instead of evaluating anything. Immutable once built (every polars
    /// `Expr` combinator consumes and returns a new node), so unlike `DataFrame` this doesn't
    /// need a `RefLock` -- same reasoning as `Str`.
    #[cfg(feature = "dataframe")]
    PlExpr(PlExpr<'gc>),
    /// A `polars::prelude::LazyGroupBy` -- `df.group_by([..])`'s result, before `.agg([..])`
    /// turns it into a `DataFrame`. Same no-`RefLock` reasoning as `PlExpr`: nothing mutates one
    /// in place, `.agg()` consumes it.
    #[cfg(feature = "dataframe")]
    GroupBy(GroupBy<'gc>),
    /// Decoded pixel bytes from a `.darkly` raster/mask layer (`std::darkly::open`). Immutable
    /// once decoded (nothing mutates one in place), so no `RefLock` -- same reasoning as `PlExpr`.
    #[cfg(feature = "darkly")]
    DarklyImage(DarklyImage<'gc>),
    /// An N-D tensor on the Burn Flex CPU backend (`std::tensor`). The payload is
    /// `TensorPrimitive` -- rank-erased, shape lives at runtime -- so one variant covers every
    /// rank. No `RefLock`: every burn op is functional (consumes and returns a new tensor), same
    /// reasoning as `PlExpr`.
    #[cfg(feature = "tensor")]
    Tensor(Tensor<'gc>),
}

/// `==` on two frames, set by the library (`std::polars`) at install:
/// `Some(answer)` when it has its own rule for the pair (two Z-sets compare
/// as Z-sets, whatever their row order), `None` to fall back to comparing
/// the rows in order, and an error for two weight kinds that do not meet
/// (a Z-set and a plain table). `bin` raises that error; `PartialEq`, which
/// cannot, answers `false`. `PartialEq` has no `Ctx`, so this is a static hook
/// rather than an `InstanceOps` fixture.
/// r[impl lina.query.zset.equal]
#[cfg(feature = "dataframe")]
pub static FRAME_EQ: std::sync::OnceLock<
    fn(&polars::frame::DataFrame, &polars::frame::DataFrame) -> Result<Option<bool>, String>,
> = std::sync::OnceLock::new();

impl<'gc> PartialEq for Val<'gc> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Val::Null, Val::Null) => true,
            (Val::Bool(a), Val::Bool(b)) => a == b,
            (Val::Int(a), Val::Int(b)) => a == b,
            (Val::Float(a), Val::Float(b)) => a == b,
            (Val::Str(a), Val::Str(b)) => a == b,
            (Val::Null, _) | (_, Val::Null) => false,
            (Val::Bool(_), _) | (_, Val::Bool(_)) => false,
            (Val::Str(_), _) | (_, Val::Str(_)) => false,
            _ => val_eq_slow(self, other),
        }
    }
}

#[inline(never)]
fn val_eq_slow<'gc>(lhs: &Val<'gc>, rhs: &Val<'gc>) -> bool {
    match (lhs, rhs) {
        // `0 == 0.0` — ordering ops already compare int/float through
        // `float_bin`; equality answers the same question numerically
        (Val::Int(a), Val::Float(b)) | (Val::Float(b), Val::Int(a)) => (*a as f64) == *b,
        // numeric: `1.0 == 1.00`, and a whole `dec` equals its `int`
        (Val::Dec(a), Val::Dec(b)) => a == b,
        (Val::Dec(a), Val::Int(b)) | (Val::Int(b), Val::Dec(a)) => {
            shared::dec::Dec::from_int(*b).is_ok_and(|b| *a == b)
        }
        // a `dec` with a `float` is a `float` (spec mimas.dec), so `==`
        // asks it as floats: `2.5dec == 2.5`. Without this arm the pair
        // fell through to `false`, and `dec == -2.68` (a negative literal
        // stays a float) was false while `!=` was true.
        (Val::Dec(a), Val::Float(b)) | (Val::Float(b), Val::Dec(a)) => a.to_f64() == *b,
        (Val::Fn(a), Val::Fn(b)) => a == b,
        (Val::Array(a), Val::Array(b)) => {
            Gc::ptr_eq(a.0, b.0) || *a.0.borrow() == *b.0.borrow()
        }
        // typed arrays compare element-wise against everything array-like --
        // `[1, 2] == [1, 2]` regardless of which side stores raw `i64`s
        (Val::IntArray(a), Val::IntArray(b))
        | (Val::IntArray(a), Val::FloatArray(b))
        | (Val::FloatArray(a), Val::IntArray(b))
        | (Val::FloatArray(a), Val::FloatArray(b)) => {
            Gc::ptr_eq(a.0, b.0) || a.0.borrow().store_eq(&b.0.borrow())
        }
        (Val::Array(a), Val::IntArray(b)) | (Val::Array(a), Val::FloatArray(b)) => {
            b.0.borrow().eq_slice(&a.0.borrow())
        }
        (Val::IntArray(b), Val::Array(a)) | (Val::FloatArray(b), Val::Array(a)) => {
            b.0.borrow().eq_slice(&a.0.borrow())
        }
        (Val::Dict(a), Val::Dict(b)) => Gc::ptr_eq(a.0, b.0) || *a.0.borrow() == *b.0.borrow(),
        (Val::Instance(a), Val::Instance(b)) => {
            Gc::ptr_eq(a.0, b.0) || {
                let (a, b) = (a.0.borrow(), b.0.borrow());
                a.struct_id == b.struct_id && a.fields.as_slice() == b.fields.as_slice()
            }
        }
        (Val::InlineStruct(a), Val::InlineStruct(b)) => a.eq_values(*b),
        (Val::InlineStruct(a), Val::Instance(b)) => {
            let b = b.0.borrow();
            a.struct_id() == b.struct_id
                && a.len() == b.fields.len()
                && (0..a.len()).all(|i| a.get_field(i) == b.fields[i])
        }
        (Val::Instance(a), Val::InlineStruct(b)) => {
            let a = a.0.borrow();
            a.struct_id == b.struct_id()
                && a.fields.len() == b.len()
                && (0..b.len()).all(|i| a.fields[i] == b.get_field(i))
        }
        (Val::RegionInstance(a), Val::RegionInstance(b)) => a == b,
        (Val::Closure(a), Val::Closure(b)) => Gc::ptr_eq(a.0, b.0),
        (Val::Raised(a), Val::Raised(b)) => *a == *b,
        (Val::Bytes(a), Val::Bytes(b)) => Gc::ptr_eq(a.0, b.0) || a.as_slice() == b.as_slice(),
        // an in-progress Expr tree has no structural equality -- same handle only, like
        // Closure. (A DataFrame compares by content, below.)
        #[cfg(feature = "dataframe")]
        (Val::DataFrame(a), Val::DataFrame(b)) => {
            // two Z-set frames compare as Z-sets (`FRAME_EQ`); any other
            // pair has the same columns, in order, holding the same cells
            // (nulls equal nulls)
            Gc::ptr_eq(a.0, b.0) || {
                let (a, b) = (&a.0.borrow().0, &b.0.borrow().0);
                match FRAME_EQ.get().map(|eq| eq(a, b)) {
                    Some(Ok(Some(same))) => same,
                    Some(Err(_)) => false,
                    _ => a.equals_missing(b),
                }
            }
        }
        #[cfg(feature = "dataframe")]
        (Val::PlExpr(a), Val::PlExpr(b)) => Gc::ptr_eq(a.0, b.0),
        #[cfg(feature = "dataframe")]
        (Val::GroupBy(a), Val::GroupBy(b)) => Gc::ptr_eq(a.0, b.0),
        #[cfg(feature = "darkly")]
        (Val::DarklyImage(a), Val::DarklyImage(b)) => Gc::ptr_eq(a.0, b.0),
        #[cfg(feature = "tensor")]
        // structural like Array: same shape and exact IEEE-754 f32 cell equality
        // (`-0.0 == 0.0`, `NaN != NaN`), matching pervasive tensor `==`. Do not
        // short-circuit on `Gc::ptr_eq`: tensors are immutable and cycle-free, and
        // pointer equality would make aliased NaN tensors compare equal while copies
        // compare unequal.
        (Val::Tensor(a), Val::Tensor(b)) => crate::tensor::all_equal(&a.0.0, &b.0.0),
        _ => false,
    }
}

/// Lists pack for snapshots at this length. Shorter lists keep the boxed
/// tree shape every structured reader already understands; the bulk-feed
/// threshold is the point where the packed representation wins.
const INSPECT_PACK_MIN: usize = 1024;

fn inspect_ints_eq(xs: &[Inspect], ys: &[i64]) -> bool {
    xs.len() == ys.len()
        && xs.iter()
            .zip(ys)
            .all(|(x, y)| matches!(x, Inspect::Int(i) if i == y))
}

fn inspect_floats_eq(xs: &[Inspect], ys: &[f64]) -> bool {
    xs.len() == ys.len()
        && xs.iter()
            .zip(ys)
            .all(|(x, y)| matches!(x, Inspect::Float(f) if f == y))
}

impl PartialEq for Inspect {
    /// Equality is semantic across the two array representations: packing a
    /// homogeneous list is an implementation detail, so `Ints([1, 2])`
    /// compares equal to `Array([Int(1), Int(2)])` as the language's own
    /// cross-representation equality does.
    fn eq(&self, other: &Self) -> bool {
        use Inspect::*;
        match (self, other) {
            (Null, Null) => true,
            (Bool(a), Bool(b)) => a == b,
            (Int(a), Int(b)) => a == b,
            (Float(a), Float(b)) => a == b,
            (Dec(a), Dec(b)) | (Str(a), Str(b)) => a == b,
            (Array(a), Array(b)) => a == b,
            (Ints(a), Ints(b)) => a == b,
            (Floats(a), Floats(b)) => a == b,
            (Array(a), Ints(b)) | (Ints(b), Array(a)) => inspect_ints_eq(a, b),
            (Array(a), Floats(b)) | (Floats(b), Array(a)) => inspect_floats_eq(a, b),
            (Dict(a), Dict(b)) => a == b,
            (
                Instance { type_name: an, fields: af, variant: av },
                Instance { type_name: bn, fields: bf, variant: bv },
            ) => an == bn && af == bf && av == bv,
            (Fn(a), Fn(b)) => a == b,
            (Raised(a), Raised(b)) => a == b,
            (
                Table { cols: ac, rows: ar, dropped: ad },
                Table { cols: bc, rows: br, dropped: bd },
            ) => ac == bc && ar == br && ad == bd,
            (Other, Other) | (Cycle, Cycle) => true,
            _ => false,
        }
    }
}

impl<'gc> Val<'gc> {
    #[inline]
    pub fn as_int(self) -> Option<i64> {
        if let Val::Int(n) = self {
            Some(n)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_float(self) -> Option<f64> {
        if let Val::Float(n) = self {
            Some(n)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_bool(self) -> Option<bool> {
        if let Val::Bool(b) = self {
            Some(b)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_str(self) -> Option<Str<'gc>> {
        if let Val::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
    /// The untyped `Array` handle only — deliberately does *not* match the
    /// typed variants, so call sites that borrow the `Vec<Val>` directly (the
    /// bcgen/JIT inline paths) can't misread a primitive store. Anything that
    /// wants "any sequence" uses [`seq_len`](Self::seq_len)/
    /// [`seq_get`](Self::seq_get) or [`as_untyped_array`](Self::as_untyped_array).
    #[inline]
    pub fn as_array(self) -> Option<Array<'gc>> {
        if let Val::Array(a) = self {
            Some(a)
        } else {
            None
        }
    }

    /// `true` for every sequence shape — `Array`, `IntArray`, `FloatArray`.
    #[inline]
    pub fn is_seq(&self) -> bool {
        matches!(self, Val::Array(_) | Val::IntArray(_) | Val::FloatArray(_))
    }

    /// Length of any sequence shape, `None` for non-sequences.
    #[inline]
    pub fn seq_len(&self) -> Option<usize> {
        match *self {
            Val::Array(a) => Some(a.0.borrow().len()),
            Val::IntArray(a) | Val::FloatArray(a) => Some(a.0.borrow().len()),
            _ => None,
        }
    }

    /// Element `i` of any sequence shape, boxed back into a `Val`
    /// (`IntArray[i]` yields `Val::Int`, `FloatArray[i]` `Val::Float`).
    /// `None` for non-sequences and out-of-bounds.
    #[inline]
    pub fn seq_get(&self, i: usize) -> Option<Val<'gc>> {
        match *self {
            Val::Array(a) => a.0.borrow().get(i).copied(),
            Val::IntArray(a) | Val::FloatArray(a) => a.0.borrow().get(i),
            _ => None,
        }
    }

    /// Remove one slot without demoting primitive stores or allocating a copy.
    // r[impl lina.place.list-remove]
    pub fn seq_remove(self, ctx: Ctx<'gc>, index: usize) -> RtResult<Val<'gc>> {
        if index >= self.seq_len().ok_or(RtErr::IndexOutOfBounds)? {
            return Err(RtErr::IndexOutOfBounds);
        }
        Ok(match self {
            Val::Array(a) => a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?.remove(index),
            Val::IntArray(a) | Val::FloatArray(a) => {
                let mut store = a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
                store.detach(ctx);
                match &mut *store {
                    ArrayStore::I32(_) | ArrayStore::F32(_) | ArrayStore::View(..) | ArrayStore::Range(..) => unreachable!(),
                    ArrayStore::Bits(..) => store.demote(ctx).0.borrow_mut(&ctx).remove(index),
                    ArrayStore::U8(v) => Val::Int(v.remove(index).into()),
                    ArrayStore::U16(v) => Val::Int(v.remove(index).into()),
                    ArrayStore::U32(v) => Val::Int(v.remove(index).into()),
                    ArrayStore::Ints(v) => Val::Int(v.remove(index)),
                    ArrayStore::Floats(v) => Val::Float(v.remove(index)),
                    ArrayStore::Vals(a) => a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?.remove(index),
                    ArrayStore::Empty => return Err(RtErr::IndexOutOfBounds),
                }
            }
            _ => return Err(RtErr::IndexOutOfBounds),
        })
    }

    /// Insert `value` at `index` without demoting primitive stores when the
    /// value fits. A mismatched scalar demotes the store to `Vals`, the same
    /// way any other heterogeneous write would. r[impl lina.place.list-insert]
    pub fn seq_insert(self, ctx: Ctx<'gc>, index: usize, value: Val<'gc>) -> RtResult<()> {
        if index > self.seq_len().ok_or(RtErr::IndexOutOfBounds)? {
            return Err(RtErr::IndexOutOfBounds);
        }
        match self {
            Val::Array(a) => a
                .0
                .try_borrow_mut(&ctx)
                .map_err(|_| RtErr::const_write())?
                .insert(index, value),
            Val::IntArray(a) | Val::FloatArray(a) => {
                let mut store = a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
                store.detach(ctx);
                store.widen();
                let demote = match (&mut *store, value) {
                    (ArrayStore::Ints(v), Val::Int(i)) => {
                        v.insert(index, i);
                        false
                    }
                    (ArrayStore::Floats(v), Val::Float(f)) => {
                        v.insert(index, f);
                        false
                    }
                    (ArrayStore::Floats(v), Val::Int(i)) => {
                        v.insert(index, i as f64);
                        false
                    }
                    (ArrayStore::Vals(a), v) => {
                        a.0
                            .try_borrow_mut(&ctx)
                            .map_err(|_| RtErr::const_write())?
                            .insert(index, v);
                        false
                    }
                    _ => true,
                };
                if demote {
                    let arr = store.demote(ctx);
                    arr.0
                        .try_borrow_mut(&ctx)
                        .map_err(|_| RtErr::const_write())?
                        .insert(index, value);
                }
            }
            _ => return Err(RtErr::IndexOutOfBounds),
        }
        Ok(())
    }

    /// An `Array` handle on this sequence's contents, whatever the backing.
    /// For a typed array this *demotes in place*: the store becomes
    /// [`ArrayStore::Vals`] wrapping a fresh `Array`, and that inner handle is
    /// returned — so a native handed it keeps mutating the very elements the
    /// script's `IntArray`/`FloatArray` value still points at. `None` for
    /// non-sequences.
    pub fn as_untyped_array(self, ctx: Ctx<'gc>) -> Option<Array<'gc>> {
        match self {
            Val::Array(a) => Some(a),
            Val::IntArray(a) | Val::FloatArray(a) => match a.0.try_borrow_mut(&ctx) {
                Ok(mut store) => Some(store.demote(ctx)),
                // A frozen list (the value of a `const`) cannot change its backing.
                // The native gets a copy of the items: what it writes there is lost,
                // and the constant stays as it is.
                Err(_) => {
                    let store = a.0.borrow();
                    let items: Vec<Val<'gc>> = (0..store.len()).map(|i| store.at(i)).collect();
                    Some(ctx.new_array(items))
                }
            },
            _ => None,
        }
    }

    #[inline]
    pub fn as_dict(self) -> Option<Dict<'gc>> {
        if let Val::Dict(d) = self {
            Some(d)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_instance(self) -> Option<Instance<'gc>> {
        if let Val::Instance(i) = self {
            Some(i)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_closure(self) -> Option<Closure<'gc>> {
        if let Val::Closure(c) = self {
            Some(c)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_fn(self) -> Option<BodyId> {
        if let Val::Fn(b) = self { Some(b) } else { None }
    }

    /// The signature of the header and return from what the compiler found. Read in place out of
    /// the loaded program's table rather than copied out of it -- see [`Ctx::signature`].
    pub fn signature(self, ctx: Ctx<'gc>) -> Option<Ref<'gc, FnHeader>> {
        let body = self
            .as_fn()
            .or_else(|| self.as_closure().map(|c| c.0.function))?;
        ctx.signature(body)
    }

    #[inline]
    pub fn as_raised(self) -> Option<Val<'gc>> {
        if let Val::Raised(s) = self {
            Some(*s)
        } else {
            None
        }
    }

    #[inline]
    pub fn as_bytes(self) -> Option<Bytes<'gc>> {
        if let Val::Bytes(b) = self {
            Some(b)
        } else {
            None
        }
    }

    #[cfg(feature = "dataframe")]
    #[inline]
    pub fn as_dataframe(self) -> Option<DataFrame<'gc>> {
        if let Val::DataFrame(d) = self {
            Some(d)
        } else {
            None
        }
    }

    #[cfg(feature = "dataframe")]
    #[inline]
    pub fn as_plexpr(self) -> Option<PlExpr<'gc>> {
        if let Val::PlExpr(e) = self {
            Some(e)
        } else {
            None
        }
    }

    #[cfg(feature = "dataframe")]
    #[inline]
    pub fn as_group_by(self) -> Option<GroupBy<'gc>> {
        if let Val::GroupBy(g) = self {
            Some(g)
        } else {
            None
        }
    }

    #[cfg(feature = "tensor")]
    #[inline]
    pub fn as_tensor(self) -> Option<Tensor<'gc>> {
        if let Val::Tensor(t) = self {
            Some(t)
        } else {
            None
        }
    }

    #[cfg(feature = "darkly")]
    #[inline]
    pub fn as_darkly_image(self) -> Option<DarklyImage<'gc>> {
        if let Val::DarklyImage(i) = self {
            Some(i)
        } else {
            None
        }
    }
}

/// A Mimas string — either an interned `Gc<'gc, SharedStr>` or a short
/// string packed directly into the word. Bit 0 of `raw` is the tag: clear
/// means the word is an aligned `Gc` pointer, set means bits 1..3 hold
/// the byte length (`0..=INLINE_MAX`) and the remaining bytes carry the
/// chars. Inline strings skip the interner
/// table and allocation entirely — `Ctx::intern` builds them whenever
/// they fit.
///
/// Layout is little-endian in memory (the inline chars follow the tag byte
/// of `raw`), so [`Str::inline`] only constructs on little-endian targets;
/// everywhere else every string is heap-backed and the decode is dead.
///
/// `PartialEq`/`Hash` are content-based so the two representations compare
/// and key identically (dicts mix them freely). Interned-vs-interned stays
/// O(1): dedup makes distinct `Gc`s distinct content, so the raw-equality
/// check settles them without a byte compare.
#[repr(transparent)]
#[derive(Copy, Clone)]
pub struct Str<'gc> {
    raw: usize,
    _gc: std::marker::PhantomData<Gc<'gc, SharedStr>>,
}

// SAFETY: `trace` reconstructs the `Gc` only when `raw` is untagged — an
// inline word holds plain bytes and traces nothing.
unsafe impl<'gc> Collect<'gc> for Str<'gc> {
    const NEEDS_TRACE: bool = true;
    #[inline]
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        if let Some(gc) = self.gc() {
            cc.trace(&gc);
        }
    }
}

impl std::fmt::Debug for Str<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.as_str().fmt(f)
    }
}

impl<'gc> Str<'gc> {
    /// Bit 0 of `raw`: set → the word IS the string.
    const INLINE_TAG: usize = 1;
    /// Bytes after the tag/length byte: seven on 64-bit, three on 32-bit.
    pub const INLINE_MAX: usize = std::mem::size_of::<usize>() - 1;

    /// Wrap an interned `Gc` — the constructor for heap strings. New
    /// strings come from [`Ctx::intern`]; this is for sites already
    /// holding a `Gc<SharedStr>` (snapshot restore, the layout probe).
    pub fn from_gc(gc: Gc<'gc, SharedStr>) -> Self {
        debug_assert_eq!(Gc::as_ptr(gc) as usize & Self::INLINE_TAG, 0);
        Str {
            raw: Gc::as_ptr(gc) as usize,
            _gc: std::marker::PhantomData,
        }
    }

    /// Pack `s` into the word — `Some` iff little-endian and
    /// `s.len() <= INLINE_MAX`. The fast path `Ctx::intern` takes for
    /// short strings: no table lookup, no allocation.
    #[inline]
    pub fn inline(s: &str) -> Option<Self> {
        let bytes = s.as_bytes();
        if !cfg!(target_endian = "little") || bytes.len() > Self::INLINE_MAX {
            return None;
        }
        // Pack directly without `copy_from_slice` so short strings never call
        // libc `memcpy` / `_platform_memmove`.
        let n = bytes.len();
        #[cfg(target_pointer_width = "64")]
        let word = match n {
            0 => 0usize,
            1 => bytes[0] as usize,
            2 => u16::from_le_bytes([bytes[0], bytes[1]]) as usize,
            3 => {
                u16::from_le_bytes([bytes[0], bytes[1]]) as usize | ((bytes[2] as usize) << 16)
            }
            4 => u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize,
            5 => {
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize
                    | ((bytes[4] as usize) << 32)
            }
            6 => {
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize
                    | ((u16::from_le_bytes([bytes[4], bytes[5]]) as usize) << 32)
            }
            7 => {
                u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize
                    | ((u16::from_le_bytes([bytes[4], bytes[5]]) as usize) << 32)
                    | ((bytes[6] as usize) << 48)
            }
            _ => unreachable!("INLINE_MAX <= 7"),
        };
        #[cfg(not(target_pointer_width = "64"))]
        let word = {
            let mut b = [0u8; std::mem::size_of::<usize>()];
            b[1..1 + n].copy_from_slice(bytes);
            usize::from_le_bytes(b) >> 8
        };
        let raw = (word << 8) | (n << 1) | Self::INLINE_TAG;
        Some(Str {
            raw,
            _gc: std::marker::PhantomData,
        })
    }

    /// Pack a single ASCII byte into the inline word without a slice copy.
    #[inline]
    pub fn inline_ascii(b: u8) -> Option<Self> {
        if !cfg!(target_endian = "little") || !b.is_ascii() || Self::INLINE_MAX < 1 {
            return None;
        }
        let raw = ((b as usize) << 8) | (1usize << 1) | Self::INLINE_TAG;
        Some(Str {
            raw,
            _gc: std::marker::PhantomData,
        })
    }

    /// The interned `Gc`, or `None` for an inline string.
    #[inline]
    pub fn gc(self) -> Option<Gc<'gc, SharedStr>> {
        if self.raw & Self::INLINE_TAG == 0 {
            // SAFETY: an untagged `raw` is a `Gc::as_ptr` result — only
            // `from_gc` produces it.
            Some(unsafe { Gc::from_ptr(self.raw as *const SharedStr) })
        } else {
            None
        }
    }

    /// `&'gc str` into arena memory for a heap string — `None` for inline
    /// (whose bytes live in `self`, not the arena). Sites needing the
    /// arena lifetime materialize through [`Ctx::intern_heap`].
    pub fn as_gc_str(self) -> Option<&'gc str> {
        self.gc().map(|gc| Gc::as_ref(gc).as_ref())
    }

    /// The word the `Val::Str` payload stores — `bc::layout` locates the
    /// payload offset through it.
    #[doc(hidden)]
    pub fn payload_bits(self) -> usize {
        self.raw
    }

    /// The string's bytes. Borrows `self`: for an interned string that is
    /// arena memory; for an inline string it is the word itself — either
    /// way the result lives as long as the borrow, never `'gc`.
    #[inline]
    pub fn as_str(&self) -> &str {
        if self.raw & Self::INLINE_TAG != 0 {
            let len = ((self.raw >> 1) & 0x7) as usize;
            // SAFETY: `inline` writes the chars at bytes 1..=len of the
            // word on little-endian, the only place it constructs them.
            unsafe {
                let p = (&self.raw as *const usize).cast::<u8>().add(1);
                std::str::from_utf8_unchecked(std::slice::from_raw_parts(p, len))
            }
        } else {
            // SAFETY: untagged `raw` is a live `Gc<SharedStr>` — see `gc`.
            unsafe { Gc::as_ref(Gc::from_ptr(self.raw as *const SharedStr)) }.as_ref()
        }
    }
}

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct Array<'gc>(pub Gc<'gc, RefLock<ValVec<'gc>>>);

/// The payload behind a [`Val::Array`]: a `Vec<Val>` (it derefs to one) whose `Collect::trace`
/// also tallies its buffer for the memory budget (see [`crate::mem`]). `repr(transparent)` keeps
/// the layout the JIT probes (`bc::layout`) read the `Vec` through.
#[repr(transparent)]
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ValVec<'gc>(pub Vec<Val<'gc>>);

impl<'gc> std::ops::Deref for ValVec<'gc> {
    type Target = Vec<Val<'gc>>;
    fn deref(&self) -> &Vec<Val<'gc>> {
        &self.0
    }
}

impl<'gc> std::ops::DerefMut for ValVec<'gc> {
    fn deref_mut(&mut self) -> &mut Vec<Val<'gc>> {
        &mut self.0
    }
}

impl<'gc> From<Vec<Val<'gc>>> for ValVec<'gc> {
    fn from(v: Vec<Val<'gc>>) -> Self {
        ValVec(v)
    }
}

impl<'gc> From<ValVec<'gc>> for Vec<Val<'gc>> {
    fn from(v: ValVec<'gc>) -> Self {
        v.0
    }
}

impl<'a, 'gc> IntoIterator for &'a ValVec<'gc> {
    type Item = &'a Val<'gc>;
    type IntoIter = std::slice::Iter<'a, Val<'gc>>;
    fn into_iter(self) -> Self::IntoIter {
        self.0.iter()
    }
}

unsafe impl<'gc> Collect<'gc> for ValVec<'gc> {
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        crate::mem::note_traced(self.0.capacity() * std::mem::size_of::<Val>());
        cc.trace(&self.0);
    }
}

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct Dict<'gc>(pub Gc<'gc, RefLock<DictMap<'gc>>>);

/// The payload behind both `Val::IntArray` and `Val::FloatArray` — one GC
/// cell holding an [`ArrayStore`]. The two `Val` tags share this payload
/// type on purpose: the tag is a birth hint while the store records the
/// truth (see [`ArrayStore`]), and one concrete type lets `IntArray(a) |
/// FloatArray(a)` patterns bind the same handle.
#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct Seq<'gc>(pub Gc<'gc, RefLock<ArrayStore<'gc>>>);

/// `Val::IntArray`'s payload — alias of [`Seq`] so the typed tags share one
/// handle type.
pub type IntArray<'gc> = Seq<'gc>;

/// `Val::FloatArray`'s payload — alias of [`Seq`].
pub type FloatArray<'gc> = Seq<'gc>;

/// What's inside an [`IntArray`]/[`FloatArray`]'s `RefLock` — the
/// structure-of-arrays backing for `Vec<Val>`-free sequences.
///
/// ```text
///        push(1)                push(9.9)               push("x")
///  Empty ──────► Ints ──┐         Empty ──────► Floats ──┐
///      │                │                  │             │ (any non-f64)
///      └────────────────┴──────────────────┴─────────────▼─────► Vals
///                    (first out-of-kind write demotes)
/// ```
///
/// `Vals` holds a real `Array` handle rather than a bare `Vec<Val>` so a
/// native that received `Array` via [`Val::as_untyped_array`] keeps writing
/// the same contents the script's typed value observes. A store never moves
/// backward: once `Vals`, always `Vals`. `Empty` is the pending state `[]`
/// starts in — the first push picks the store kind. Either tag can hold any
/// store shape (an `IntArray` that received `push(1.5)` as its first write
/// holds `Floats`); the tag is only a birth hint, the store is the truth.
#[derive(Debug)]
pub enum ArrayStore<'gc> {
    Empty,
    Ints(Vec<i64>),
    U8(Vec<u8>),
    U16(Vec<u16>),
    U32(Vec<u32>),
    I32(Vec<i32>),
    F32(Vec<f32>),
    Bits(Vec<u64>, usize),
    Range(usize),
    // The backing sequence is immutable and never exposed to Lina.
    View(Seq<'gc>, usize, usize, usize),
    Floats(Vec<f64>),
    Vals(Array<'gc>),
}

// Manual so a full mark tallies the primitive buffers for the memory budget (see `crate::mem`).
unsafe impl<'gc> Collect<'gc> for ArrayStore<'gc> {
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        match self {
            ArrayStore::Empty | ArrayStore::Range(_) => {}
            ArrayStore::Bits(v,_) => crate::mem::note_traced(v.capacity()*8),
            ArrayStore::View(base,..) => cc.trace(base),
            ArrayStore::U8(v) => crate::mem::note_traced(v.capacity()),
            ArrayStore::U16(v) => crate::mem::note_traced(v.capacity()*2),
            Self::I32(v) => crate::mem::note_traced(v.capacity()*4),
            Self::F32(v) => crate::mem::note_traced(v.capacity()*4),
            ArrayStore::U32(v) => crate::mem::note_traced(v.capacity()*4),
            ArrayStore::Ints(v) => crate::mem::note_traced(v.capacity() * 8),
            ArrayStore::Floats(v) => crate::mem::note_traced(v.capacity() * 8),
            ArrayStore::Vals(a) => cc.trace(a),
        }
    }
}

#[cold]
#[inline(never)]
fn len_vals(a: Array<'_>) -> usize {
    a.0.borrow().len()
}

impl<'gc> ArrayStore<'gc> {
    #[inline(always)]
    pub fn len(&self) -> usize {
        match self {
            ArrayStore::Empty => 0,
            ArrayStore::Range(n) | ArrayStore::View(_,_,_,n) | ArrayStore::Bits(_,n) => *n,
            ArrayStore::U8(v) => v.len(),
            ArrayStore::U16(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            ArrayStore::U32(v) => v.len(),
            ArrayStore::Ints(v) => v.len(),
            ArrayStore::Floats(v) => v.len(),
            ArrayStore::Vals(a) => len_vals(*a),
        }
    }

    #[inline(always)]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Element `i` boxed to a `Val`, `None` out of bounds.
    #[inline(always)]
    pub fn get(&self, i: usize) -> Option<Val<'gc>> {
        match self {
            ArrayStore::Bits(v, n) => {
                (i < *n).then(|| Val::Bool((v[i >> 6] >> (i & 63)) & 1 != 0))
            }
            ArrayStore::U8(v) => v.get(i).map(|&x| Val::Int(i64::from(x))),
            ArrayStore::U16(v) => v.get(i).map(|&x| Val::Int(i64::from(x))),
            ArrayStore::U32(v) => v.get(i).map(|&x| Val::Int(i64::from(x))),
            ArrayStore::Ints(v) => v.get(i).map(|&x| Val::Int(x)),
            ArrayStore::Floats(v) => v.get(i).map(|&x| Val::Float(x)),
            _ => self.get_slow(i),
        }
    }

    #[cold]
    #[inline(never)]
    fn get_slow(&self, i: usize) -> Option<Val<'gc>> {
        match self {
            ArrayStore::Empty => None,
            ArrayStore::Range(n) => (i < *n).then_some(Val::Int(i as i64)),
            ArrayStore::View(base, start, step, n) => {
                (i < *n).then(|| base.0.borrow().at(start + i * step))
            }
            Self::I32(v) => v.get(i).map(|&x| Val::Int(i64::from(x))),
            Self::F32(v) => v.get(i).map(|&x| Val::Float(f64::from(x))),
            ArrayStore::Vals(a) => a.0.borrow().get(i).copied(),
            _ => unreachable!(),
        }
    }

    /// Element `i` boxed to a `Val`, panicking out of bounds exactly like
    /// indexing a `Vec<Val>` does (this replaces `a.0.borrow()[i]` sites).
    #[inline]
    pub fn at(&self, i: usize) -> Val<'gc> {
        self.get(i).expect("index out of bounds on typed array")
    }

    /// Write `v` at `i`, demoting to `Vals` first if `v` doesn't fit the
    /// current primitive store. `i` is bounds-checked against the store the
    /// same way `v[i] = x` on a `Vec` is — a mismatch panics, never writes.
    pub fn set(&mut self, ctx: Ctx<'gc>, i: usize, v: Val<'gc>) {
        self.detach(ctx);
        match self {
            Self::I32(_) | Self::F32(_) | Self::Range(_) | Self::View(..) => unreachable!(),
            Self::Bits(words,_) => if let Val::Bool(b) = v {
                let mask = 1 << (i%64);
                if b { words[i/64] |= mask; } else { words[i/64] &= !mask; }
            } else { self.demote(ctx).0.borrow_mut(&ctx)[i] = v; },
            ArrayStore::U8(_) | ArrayStore::U16(_) | ArrayStore::U32(_) => match v {
                Val::Int(x) => self.write_int(i,x),
                _ => self.demote(ctx).0.borrow_mut(&ctx)[i] = v,
            },
            ArrayStore::Ints(vs) => match v {
                Val::Int(x) => vs[i] = x,
                _ => self.demote(ctx).0.borrow_mut(&ctx)[i] = v,
            },
            ArrayStore::Floats(vs) => match v {
                Val::Float(x) => vs[i] = x,
                _ => self.demote(ctx).0.borrow_mut(&ctx)[i] = v,
            },
            ArrayStore::Vals(a) => a.0.borrow_mut(&ctx)[i] = v,
            // `Empty[i]` has no slot — panic like `Vec::new()[i]`
            ArrayStore::Empty => {
                let empty: &[i64] = &[];
                empty[i];
            }
        }
    }

    /// Append `v`, picking the store kind on `Empty` and demoting on an
    /// incompatible write (the "any non-`i64` write to an `Ints`, any
    /// non-`f64` write to a `Floats`" rule — see the enum docs).
    pub fn push(&mut self, ctx: Ctx<'gc>, v: Val<'gc>) {
        ctx.charge(std::mem::size_of::<Val>());
        self.detach(ctx);
        match self {
            Self::I32(_) | Self::F32(_) | Self::Range(_) | Self::View(..) => unreachable!(),
            Self::Bits(words,n) => if let Val::Bool(b) = v {
                if *n % 64 == 0 { words.push(0); }
                if b { words[*n/64] |= 1 << (*n%64); }
                *n += 1;
            } else { self.demote(ctx).0.borrow_mut(&ctx).push(v); },
            ArrayStore::Empty => {
                *self = match v {
                    Val::Int(x) if u8::try_from(x).is_ok() => Self::U8(vec![x as u8]),
                    Val::Int(x) if u16::try_from(x).is_ok() => Self::U16(vec![x as u16]),
                    Val::Int(x) if u32::try_from(x).is_ok() => Self::U32(vec![x as u32]),
                    Val::Int(x) => Self::Ints(vec![x]),
                    Val::Float(x) => ArrayStore::Floats(vec![x]),
                    Val::Bool(b) => ArrayStore::Bits(vec![b as u64],1),
                    _ => ArrayStore::Vals(ctx.new_array(vec![v])),
                };
            }
            Self::U8(_) | Self::U16(_) | Self::U32(_) => {
                if let Val::Int(x) = v {
                    self.push_int(x);
                } else {
                    self.demote(ctx).0.borrow_mut(&ctx).push(v);
                }
            }
            ArrayStore::Ints(vs) => match v {
                Val::Int(x) => vs.push(x),
                _ => self.demote(ctx).0.borrow_mut(&ctx).push(v),
            },
            ArrayStore::Floats(vs) => match v {
                Val::Float(x) => vs.push(x),
                _ => self.demote(ctx).0.borrow_mut(&ctx).push(v),
            },
            ArrayStore::Vals(a) => a.0.borrow_mut(&ctx).push(v),
        }
    }

    /// Ensure `Vals` state: box the primitive contents into a fresh `Array`,
    /// swap it in, and return the shared handle. `Vals` is a no-op returning
    /// the existing handle, so this never breaks aliasing.
    pub fn demote(&mut self, ctx: Ctx<'gc>) -> Array<'gc> {
        let items: Vec<Val<'gc>> = match self {
            ArrayStore::Empty => Vec::new(),
            Self::Bits(..) | Self::I32(_) | Self::F32(_) | Self::Range(_) | Self::View(..) |
            ArrayStore::U8(_) | ArrayStore::U16(_) | ArrayStore::U32(_) => (0..self.len()).map(|i| self.at(i)).collect(),
            ArrayStore::Ints(v) => v.iter().map(|&x| Val::Int(x)).collect(),
            ArrayStore::Floats(v) => v.iter().map(|&x| Val::Float(x)).collect(),
            ArrayStore::Vals(a) => return *a,
        };
        let a = ctx.new_array(items);
        *self = ArrayStore::Vals(a);
        a
    }

    /// `contains(&needle)` semantics across all store shapes.
    pub fn contains(&self, needle: Val<'gc>) -> bool {
        match self {
            ArrayStore::Empty => false,
            Self::Bits(..) | Self::I32(_) | Self::F32(_) | Self::Range(_) | Self::View(..) |
            ArrayStore::U8(_) | ArrayStore::U16(_) | ArrayStore::U32(_) => (0..self.len()).any(|i| self.at(i)==needle),
            ArrayStore::Ints(v) => matches!(needle, Val::Int(i) if v.contains(&i)),
            ArrayStore::Floats(v) => matches!(needle, Val::Float(f) if v.contains(&f)),
            ArrayStore::Vals(a) => a.0.borrow().contains(&needle),
        }
    }

    /// Every element boxed to `Val` — for the snapshot/capture paths that
    /// need owned materialized contents.
    pub fn to_vals(&self) -> Vec<Val<'gc>> {
        match self {
            ArrayStore::Empty => Vec::new(),
            Self::Bits(..) | Self::I32(_) | Self::F32(_) | Self::Range(_) | Self::View(..) |
            ArrayStore::U8(_) | ArrayStore::U16(_) | ArrayStore::U32(_) => (0..self.len()).map(|i| self.at(i)).collect(),
            ArrayStore::Ints(v) => v.iter().map(|&x| Val::Int(x)).collect(),
            ArrayStore::Floats(v) => v.iter().map(|&x| Val::Float(x)).collect(),
            ArrayStore::Vals(a) => a.0.borrow().to_vec(),
        }
    }

    /// Element-wise equality against another store — `Vec` equality where the
    /// stores match kinds, boxed `Val` comparison otherwise.
    pub fn store_eq(&self, other: &ArrayStore<'gc>) -> bool {
        match (self, other) {
            (ArrayStore::Ints(a), ArrayStore::Ints(b)) => a == b,
            (ArrayStore::Floats(a), ArrayStore::Floats(b)) => a == b,
            (ArrayStore::U8(a), ArrayStore::U8(b)) => a == b,
            (ArrayStore::U16(a), ArrayStore::U16(b)) => a == b,
            (ArrayStore::U32(a), ArrayStore::U32(b)) => a == b,
            (ArrayStore::I32(a), ArrayStore::I32(b)) => a == b,
            (ArrayStore::F32(a), ArrayStore::F32(b)) => a == b,
            _ => self.len() == other.len() && (0..self.len()).all(|i| self.at(i) == other.at(i)),
        }
    }

    /// Element-wise equality against a `Vec<Val>` (the `Val::Array` side of a
    /// cross-shape `==`).
    pub fn eq_slice(&self, other: &[Val<'gc>]) -> bool {
        self.len() == other.len() && (0..self.len()).all(|i| self.at(i) == other[i])
    }
}

// generic over the value slot so natives can take a type-safe `DictMap<'gc, anon::T<'gc>>` view
// (see `anon::as_dict_mut`); gc storage is always the `V = Val` default.
//
// A key is a value, not only a string (spec `mimas.dict.key`): a string, int, bool, dec,
// float other than NaN, null, or a tuple or plain struct built from those. `Key` hashes it so
// that two values `==` calls equal hash the same (`1`, `1.0` and `1dec` are one key), and
// compares with `Val`'s own `==`. A string key hashes exactly as a bare `Str` did, so a
// string-keyed dict pays one tag test over the old `HashMap<Str, usize>`.
// r[impl lina.dict.key]
#[derive(Debug)]
pub struct DictMap<'gc, V = Val<'gc>> {
    // entries holds (key, value) in insertion order for stable positional iteration; index maps
    // each key to its slot in entries. invariant: index[k] == position of k in entries.
    entries: Vec<(Val<'gc>, V)>,
    index: HashMap<Key<'gc>, usize>,
    // One-slot read-modify-write hint (no GC pointer): avoids re-hashing the same string key
    // across `d[k]` followed by `d[k] = ...` while preserving randomized HashMap hashing.
    last_idx: std::cell::Cell<Option<u32>>,
}

/// A dict key in the index: a [`Val`] with the hash and equality of a key. Equality is
/// `Val`'s `PartialEq`, which is Mimas `==`; [`hash_key`] agrees with it.
#[derive(Copy, Clone, Debug, Collect)]
#[collect(no_drop)]
#[repr(transparent)]
pub struct Key<'gc>(pub Val<'gc>);

impl PartialEq for Key<'_> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        match (self.0, other.0) {
            (Val::Str(a), Val::Str(b)) => a == b,
            (a, b) => a == b,
        }
    }
}
// `Val`'s `==` is not reflexive for NaN, so a NaN never goes in as a key
// (`Ctx::dict_key` refuses it); every stored key equals itself.
impl Eq for Key<'_> {}

impl std::hash::Hash for Key<'_> {
    #[inline(always)]
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        hash_key(&self.0, h)
    }
}

/// The hash of a dict key. Values `==` calls equal hash the same:
/// - a string hashes its bytes, as `Str` does;
/// - numbers hash by value across `int`, `float` and `dec`: a whole number hashes as the
///   `i64` its double rounds to, any other number as its double's bits (so `-0.0` and `0`
///   are one key, and `0.5dec` meets `0.5`);
/// - a list or tuple hashes its length and its elements, whatever the store kind;
/// - a struct hashes its type and its fields.
///
/// A value that cannot be a key (a dict, a function) hashes as a constant: lookups with
/// one only miss, since nothing like it is ever stored.
/// r[impl lina.dict.key.hash]
#[inline(always)]
pub fn hash_key<H: std::hash::Hasher>(v: &Val<'_>, h: &mut H) {
    use std::hash::Hash;
    match v {
        Val::Str(s) => s.as_str().hash(h),
        Val::Int(i) => hash_int(*i, h),
        Val::Bool(b) => h.write_u8(0xB0 | *b as u8),
        Val::Null => h.write_u8(0xA0),
        _ => hash_key_slow(v, h),
    }
}

#[cold]
#[inline(never)]
fn hash_key_slow<H: std::hash::Hasher>(v: &Val<'_>, h: &mut H) {
    match v {
        Val::Float(f) => hash_float(*f, h),
        Val::Dec(d) => {
            let n = d.normalized();
            let (c, e) = (n.coefficient(), n.exponent());
            // a whole dec hashes as its int; a fraction as its double, which is what a
            // float compares it by
            match (e >= 0).then(|| 10i64.checked_pow(e as u32).and_then(|p| c.checked_mul(p))) {
                Some(Some(i)) => hash_int(i, h),
                _ => hash_float(d.to_f64(), h),
            }
        }
        Val::Array(a) => {
            let a = a.0.borrow();
            h.write_usize(a.len());
            for x in a.iter() {
                hash_key(x, h);
            }
        }
        Val::IntArray(a) | Val::FloatArray(a) => {
            let a = a.0.borrow();
            h.write_usize(a.len());
            for i in 0..a.len() {
                hash_key(&a.at(i), h);
            }
        }
        Val::Instance(i) => {
            let i = i.0.borrow();
            h.write_u32(i.struct_id);
            for x in i.fields.iter() {
                hash_key(x, h);
            }
        }
        Val::InlineStruct(s) => {
            h.write_u32(s.struct_id());
            for i in 0..s.len() {
                hash_key(&s.get_field(i), h);
            }
        }
        _ => h.write_u8(0xFF),
    }
}

/// A dict key as text, for the views that have no `Ctx` to render with (captures, the
/// inspector, the heap graph): a string key is itself, a number or bool prints as it reads,
/// a tuple as `(a, b)` and a struct as `{a, b}` (its field values; the name needs the
/// program's tables).
pub fn key_label(v: &Val<'_>) -> String {
    fn part(v: &Val<'_>, out: &mut String) {
        use std::fmt::Write;
        match v {
            Val::Str(s) => {
                let _ = write!(out, "{:?}", s.as_str());
            }
            Val::Int(i) => {
                let _ = write!(out, "{i}");
            }
            Val::Float(f) => {
                let _ = write!(out, "{f:?}");
            }
            Val::Dec(d) => {
                let _ = write!(out, "{d}");
            }
            Val::Bool(b) => {
                let _ = write!(out, "{b}");
            }
            Val::Null => out.push_str("null"),
            Val::Array(_) | Val::IntArray(_) | Val::FloatArray(_) => {
                out.push('(');
                let n = v.seq_len().unwrap_or(0);
                for i in 0..n {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    if let Some(x) = v.seq_get(i) {
                        part(&x, out);
                    }
                }
                out.push(')');
            }
            Val::Instance(inst) => {
                out.push('{');
                for (i, x) in inst.0.borrow().fields.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    part(x, out);
                }
                out.push('}');
            }
            Val::InlineStruct(s) => {
                out.push('{');
                for i in 0..s.len() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    part(&s.get_field(i), out);
                }
                out.push('}');
            }
            _ => out.push('?'),
        }
    }
    match v {
        Val::Str(s) => s.as_str().to_string(),
        v => {
            let mut out = String::new();
            part(v, &mut out);
            out
        }
    }
}

#[inline]
fn hash_int<H: std::hash::Hasher>(i: i64, h: &mut H) {
    // past 2^53 an int meets the float its double rounds to; hash that
    const EXACT: u64 = 1 << 53;
    h.write_i64(if i.unsigned_abs() <= EXACT { i } else { (i as f64) as i64 });
}

#[inline]
fn hash_float<H: std::hash::Hasher>(f: f64, h: &mut H) {
    if f.fract() == 0.0 && f.abs() < 9.2e18 {
        h.write_i64(f as i64);
    } else {
        h.write_u64(f.to_bits());
    }
}

// Manual so a full mark tallies the entry and index buffers for the memory budget (see
// `crate::mem`). The index holds the same keys as `entries`, so tracing `entries` covers it.
unsafe impl<'gc, V: Collect<'gc>> Collect<'gc> for DictMap<'gc, V> {
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        crate::mem::note_traced(self.heap_bytes());
        cc.trace(&self.entries);
        cc.trace(&self.index);
    }
}

impl<'gc, V> Default for DictMap<'gc, V> {
    fn default() -> Self {
        Self {
            entries: Vec::new(),
            index: HashMap::new(),
            last_idx: std::cell::Cell::new(None),
        }
    }
}

impl<'gc, V> DictMap<'gc, V> {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Bytes of the entry and index buffers — what the memory budget counts for this map.
    pub fn heap_bytes(&self) -> usize {
        self.entries.capacity() * std::mem::size_of::<(Val<'gc>, V)>()
            + self.index.capacity() * (std::mem::size_of::<(Key<'gc>, usize)>() + 1)
    }

    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// The value at string key `key`.
    #[inline]
    pub fn get(&self, key: &Str<'gc>) -> Option<&V> {
        self.get_key(Val::Str(*key))
    }

    /// The value at any key.
    #[inline]
    pub fn get_key(&self, key: Val<'gc>) -> Option<&V> {
        if let Some(i) = self.last_idx.get()
            && let Some((k, v)) = self.entries.get(i as usize)
            && matches!((*k, key), (Val::Str(a), Val::Str(b)) if a == b)
        {
            return Some(v);
        }
        let &i = self.index.get(&Key(key))?;
        self.last_idx.set(u32::try_from(i).ok());
        Some(&self.entries[i].1)
    }

    /// The value at any key, to change in place.
    #[inline]
    pub fn get_key_mut(&mut self, key: Val<'gc>) -> Option<&mut V> {
        if let Some(i) = self.last_idx.get()
            && let Some((k, _)) = self.entries.get(i as usize)
            && matches!((*k, key), (Val::Str(a), Val::Str(b)) if a == b)
        {
            return Some(&mut self.entries[i as usize].1);
        }
        let &i = self.index.get(&Key(key))?;
        self.last_idx.set(u32::try_from(i).ok());
        Some(&mut self.entries[i].1)
    }

    #[inline]
    pub fn contains_key(&self, key: &Str<'gc>) -> bool {
        self.contains(Val::Str(*key))
    }

    /// Whether any key `==` `key`.
    #[inline]
    pub fn contains(&self, key: Val<'gc>) -> bool {
        self.index.contains_key(&Key(key))
    }

    /// Set string key `key`.
    #[inline]
    pub fn insert(&mut self, key: Str<'gc>, val: V) -> Option<V> {
        self.insert_key(Val::Str(key), val)
    }

    /// Set any key. The key must already be one a dict can hold: a value from
    /// [`Ctx::dict_key`](crate::Ctx::dict_key), which refuses the others and stores a frozen
    /// copy of a tuple or struct. A replaced value keeps the key it was first stored under.
    #[inline]
    pub fn insert_key(&mut self, key: Val<'gc>, val: V) -> Option<V> {
        if let Some(i) = self.last_idx.get()
            && let Some((k, slot)) = self.entries.get_mut(i as usize)
            && matches!((*k, key), (Val::Str(a), Val::Str(b)) if a == b)
        {
            return Some(std::mem::replace(slot, val));
        }
        use std::collections::hash_map::Entry;
        match self.index.entry(Key(key)) {
            Entry::Occupied(e) => {
                let i = *e.get();
                self.last_idx.set(u32::try_from(i).ok());
                Some(std::mem::replace(&mut self.entries[i].1, val))
            }
            Entry::Vacant(e) => {
                let i = self.entries.len();
                e.insert(i);
                self.entries.push((key, val));
                self.last_idx.set(u32::try_from(i).ok());
                None
            }
        }
    }

    #[inline]
    pub fn remove(&mut self, key: &Str<'gc>) -> Option<V> {
        self.remove_key(Val::Str(*key))
    }

    pub fn remove_key(&mut self, key: Val<'gc>) -> Option<V> {
        self.last_idx.set(None);
        let i = self.index.remove(&Key(key))?;
        let (_, val) = self.entries.remove(i);
        // the later entries moved down one: fix their slots without hashing them again
        // (a tuple key would hash its whole content)
        if i < self.entries.len() {
            for slot in self.index.values_mut() {
                if *slot > i {
                    *slot -= 1;
                }
            }
        }
        Some(val)
    }

    pub fn entry_at(&self, i: usize) -> (Val<'gc>, V)
    where
        V: Copy,
    {
        self.entries[i]
    }

    /// Entries in insertion order.
    pub fn iter(&self) -> impl Iterator<Item = (&Val<'gc>, &V)> {
        self.entries.iter().map(|(k, v)| (k, v))
    }

    /// Append an entry without indexing it: a restore's first pass, whose keys are distinct
    /// but may point at objects not filled yet. [`reindex`](Self::reindex) must follow
    /// before any lookup.
    pub fn push_unindexed(&mut self, key: Val<'gc>, val: V) {
        self.entries.push((key, val));
    }

    /// Rebuild the index from the entries — after a restore filled the key objects the
    /// entries point at (their hashes were not known when they went in).
    pub fn reindex(&mut self) {
        self.last_idx.set(None);
        self.index.clear();
        self.index.reserve(self.entries.len());
        for (i, (k, _)) in self.entries.iter().enumerate() {
            self.index.insert(Key(*k), i);
        }
    }
}

impl<'gc, V: PartialEq> PartialEq for DictMap<'gc, V> {
    fn eq(&self, other: &Self) -> bool {
        self.len() == other.len() && self.iter().all(|(k, v)| other.get_key(*k) == Some(v))
    }
}

impl<'gc, V> FromIterator<(Str<'gc>, V)> for DictMap<'gc, V> {
    fn from_iter<I: IntoIterator<Item = (Str<'gc>, V)>>(iter: I) -> Self {
        let mut map = DictMap::new();
        for (k, v) in iter {
            map.insert(k, v);
        }
        map
    }
}

impl<'gc, V> FromIterator<(Val<'gc>, V)> for DictMap<'gc, V> {
    /// The keys must already be dict keys (see [`DictMap::insert_key`]).
    fn from_iter<I: IntoIterator<Item = (Val<'gc>, V)>>(iter: I) -> Self {
        let mut map = DictMap::new();
        for (k, v) in iter {
            map.insert_key(k, v);
        }
        map
    }
}

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct Instance<'gc>(pub Gc<'gc, RefLock<InstanceData<'gc>>>);

#[derive(Collect, Debug)]
#[collect(no_drop)]
pub struct InstanceData<'gc> {
    #[collect(require_static)]
    pub struct_id: u32,
    pub fields: Fields<'gc>,
}

/// The number of fields an ADT can have where we will inline its fields instead of spilling into a
/// newly allocated Vec.
///
/// This could/should eventually be configurable by the user. Depending on your project, you could
/// probably target what the exact cutoff is for your hot-path ADTs.
pub const INLINE_FIELDS: usize = 4;

#[derive(Clone, Debug)]
pub enum Fields<'gc> {
    Inline {
        len: u8,
        data: [Val<'gc>; INLINE_FIELDS],
    },
    Spilled(Vec<Val<'gc>>),
}

// Manual so a full mark tallies a spilled field buffer for the memory budget (see `crate::mem`).
unsafe impl<'gc> Collect<'gc> for Fields<'gc> {
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        match self {
            Fields::Inline { data, .. } => cc.trace(data),
            Fields::Spilled(v) => {
                crate::mem::note_traced(self.heap_bytes());
                cc.trace(v)
            }
        }
    }
}

impl<'gc> Fields<'gc> {
    pub fn new(values: Vec<Val<'gc>>) -> Self {
        if values.len() <= INLINE_FIELDS {
            let len = values.len() as u8;
            let mut data = [Val::Null; INLINE_FIELDS];
            for (slot, v) in values.into_iter().enumerate() {
                data[slot] = v;
            }
            Fields::Inline { len, data }
        } else {
            Fields::Spilled(values)
        }
    }

    pub fn len(&self) -> usize {
        match self {
            Fields::Inline { len, .. } => *len as usize,
            Fields::Spilled(v) => v.len(),
        }
    }

    /// Bytes outside the instance box: a spilled field buffer, else nothing.
    pub fn heap_bytes(&self) -> usize {
        match self {
            Fields::Inline { .. } => 0,
            Fields::Spilled(v) => v.capacity() * std::mem::size_of::<Val>(),
        }
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_slice(&self) -> &[Val<'gc>] {
        match self {
            Fields::Inline { len, data } => &data[..*len as usize],
            Fields::Spilled(v) => v,
        }
    }

    pub fn as_mut_slice(&mut self) -> &mut [Val<'gc>] {
        match self {
            Fields::Inline { len, data } => &mut data[..*len as usize],
            Fields::Spilled(v) => v,
        }
    }

    pub fn iter(&self) -> std::slice::Iter<'_, Val<'gc>> {
        self.as_slice().iter()
    }
}

impl<'gc> std::ops::Index<usize> for Fields<'gc> {
    type Output = Val<'gc>;
    fn index(&self, i: usize) -> &Val<'gc> {
        &self.as_slice()[i]
    }
}

impl<'gc> std::ops::IndexMut<usize> for Fields<'gc> {
    fn index_mut(&mut self, i: usize) -> &mut Val<'gc> {
        &mut self.as_mut_slice()[i]
    }
}

impl<'gc> IntoIterator for Fields<'gc> {
    type Item = Val<'gc>;
    type IntoIter = smallvec::IntoIter<[Val<'gc>; INLINE_FIELDS]>;
    fn into_iter(self) -> Self::IntoIter {
        let values: SmallVec<[Val<'gc>; INLINE_FIELDS]> = match self {
            Fields::Inline { len, data } => SmallVec::from_slice(&data[..len as usize]),
            Fields::Spilled(v) => SmallVec::from_vec(v),
        };
        values.into_iter()
    }
}

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct Closure<'gc>(pub Gc<'gc, ClosureData<'gc>>);

#[derive(Debug)]
pub struct ClosureData<'gc> {
    pub function: BodyId,
    pub captures: Vec<Val<'gc>>,
    pub generator: Option<crate::heap::Thread<'gc>>,
}

// Manual so a full mark tallies the capture buffer for the memory budget (see `crate::mem`).
unsafe impl<'gc> Collect<'gc> for ClosureData<'gc> {
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        crate::mem::note_traced(self.captures.capacity() * std::mem::size_of::<Val>());
        cc.trace(&self.captures);
        cc.trace(&self.generator);
    }
}

/// A `polars::frame::DataFrame`, heap-allocated like `Array`/`Dict`/`Instance` -- `RefLock` for
/// the same reason those have it (aliasing, mutation-through-reference). `Static` is
/// gc-arena's zero-cost "trust me, no `Gc` pointers inside" wrapper (`NEEDS_TRACE = false`):
/// a `polars::frame::DataFrame` is an ordinary `'static` Rust value (its own internal sharing is
/// `Arc`-based, nothing gc-arena needs to trace), so this is exactly what it's for.
#[cfg(feature = "dataframe")]
#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct DataFrame<'gc>(pub Gc<'gc, RefLock<Static<polars::frame::DataFrame>>>);

/// A `polars::prelude::Expr` under construction. No `RefLock`: `Expr` combinators are purely
/// functional (each one consumes and returns a new node), so nothing ever mutates one in place.
#[cfg(feature = "dataframe")]
#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct PlExpr<'gc>(pub Gc<'gc, Static<polars::prelude::Expr>>);

/// A `polars::prelude::LazyGroupBy`, between `df.group_by([..])` and `.agg([..])`. No `RefLock`
/// for the same reason as `PlExpr` -- `.agg()` consumes it, nothing mutates one in place.
/// `LazyGroupBy` doesn't implement `Debug` (unlike `Expr`/`DataFrame`), so this gets a manual,
/// placeholder `Debug` impl below instead of deriving one.
#[cfg(feature = "dataframe")]
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub struct GroupBy<'gc>(pub Gc<'gc, Static<polars::prelude::LazyGroupBy>>);

#[cfg(feature = "dataframe")]
impl std::fmt::Debug for GroupBy<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("GroupBy(..)")
    }
}

/// A Burn `TensorPrimitive` on the Flex backend -- a plain `'static` Rust value whose
/// internal sharing is `Arc`-based, so `Static` (no GC tracing) is what it's for. No `RefLock`:
/// burn ops are functional -- `a.matmul(b)` returns a new tensor rather than mutating -- so a
/// mimas-level mutation like `t[0] = x` would have to be implemented as read-modify-swap anyway.
#[cfg(feature = "tensor")]
#[derive(Copy, Clone, Collect)]
#[collect(no_drop)]
pub struct Tensor<'gc>(pub Gc<'gc, Static<crate::tensor::Prim>>);

#[cfg(feature = "tensor")]
impl std::fmt::Debug for Tensor<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Tensor{:?}", crate::tensor::dims(&self.0.0))
    }
}

#[cfg(feature = "tensor")]
impl<'gc> Tensor<'gc> {
    /// The backend primitive -- `Clone` is an `Arc` bump, so ops take it by value cheaply.
    pub fn inner(self) -> crate::tensor::Prim {
        self.0.0.clone()
    }
}

/// Immutable backing storage behind a `Bytes` view. Keeping the backing as an
/// enum separates storage ownership from views so static embedded bytes,
/// shared `Arc<[u8]>`, and read-only OS file mappings (`Arc<dyn ByteRegion>`)
/// never get copied into a `Box<[u8]>`.
pub enum ByteBacking {
    Owned(Box<[u8]>),
    Static(&'static [u8]),
    Shared(Arc<[u8]>),
    Mapped(Arc<dyn shared::zc::ByteRegion>),
}

impl ByteBacking {
    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match self {
            Self::Owned(b) => b,
            Self::Static(b) => b,
            Self::Shared(b) => b,
            Self::Mapped(r) => r.as_bytes(),
        }
    }

    #[inline]
    pub fn kind(&self) -> shared::zc::BackingKind {
        match self {
            Self::Owned(_) => shared::zc::BackingKind::Owned,
            Self::Static(_) => shared::zc::BackingKind::Static,
            Self::Shared(_) => shared::zc::BackingKind::Shared,
            Self::Mapped(r) => r.kind(),
        }
    }

    pub fn into_region(self) -> Arc<dyn shared::zc::ByteRegion> {
        match self {
            Self::Owned(b) => Arc::new(b),
            Self::Static(b) => Arc::new(b),
            Self::Shared(b) => Arc::new(b),
            Self::Mapped(r) => r,
        }
    }
}

impl std::fmt::Debug for ByteBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "ByteBacking({:?}, len={})", self.kind(), self.as_slice().len())
    }
}

/// A view keeps its immutable backing allocation or read-only map alive across collections.
#[derive(Collect, Debug)]
#[collect(no_drop)]
pub struct ByteView<'gc> {
    data: Gc<'gc, gc_arena::Static<ByteBacking>>,
    start: usize,
    end: usize,
}

#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct Bytes<'gc>(pub Gc<'gc, ByteView<'gc>>);

impl<'gc> Bytes<'gc> {
    pub(crate) fn new(ctx: Ctx<'gc>, bytes: Box<[u8]>) -> Self {
        Self::from_backing(ctx, ByteBacking::Owned(bytes))
    }

    pub fn from_backing(ctx: Ctx<'gc>, backing: ByteBacking) -> Self {
        let end = backing.as_slice().len();
        let data = Gc::new(ctx.mutation(), gc_arena::Static(backing));
        Self(Gc::new(
            ctx.mutation(),
            ByteView {
                data,
                start: 0,
                end,
            },
        ))
    }

    pub fn from_static(ctx: Ctx<'gc>, bytes: &'static [u8]) -> Self {
        Self::from_backing(ctx, ByteBacking::Static(bytes))
    }

    pub fn from_region(ctx: Ctx<'gc>, region: Arc<dyn shared::zc::ByteRegion>) -> Self {
        Self::from_backing(ctx, ByteBacking::Mapped(region))
    }

    pub fn view(self, ctx: Ctx<'gc>, lo: usize, hi: usize) -> Self {
        let start = self.0.start + lo.min(self.as_slice().len());
        let end = self.0.start + hi.min(self.as_slice().len());
        Self(Gc::new(
            ctx.mutation(),
            ByteView {
                data: self.0.data,
                start,
                end: end.max(start),
            },
        ))
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        &self.0.data.0.as_slice()[self.0.start..self.0.end]
    }

    #[inline]
    pub fn backing_kind(&self) -> shared::zc::BackingKind {
        self.0.data.0.kind()
    }

    /// Returns a `Arc<dyn ByteRegion>` sharing the exact underlying memory when
    /// possible (zero copy for `Shared` and `Mapped`/`Static`; clones `Owned`
    /// only once if it was not already an `Arc`).
    pub fn share_region(&self) -> Option<Arc<dyn shared::zc::ByteRegion>> {
        match &self.0.data.0 {
            ByteBacking::Static(s) => Some(Arc::new(*s)),
            ByteBacking::Shared(a) => Some(Arc::new(Arc::clone(a))),
            ByteBacking::Mapped(r) => Some(Arc::clone(r)),
            ByteBacking::Owned(_) => None,
        }
    }

    #[inline]
    pub fn offset(&self) -> usize {
        self.0.start
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.0.end - self.0.start
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.0.start == self.0.end
    }

    #[inline]
    pub fn backing_len(&self) -> usize {
        self.0.data.0.as_slice().len()
    }

    #[inline]
    pub fn shares_backing(&self, other: Self) -> bool {
        Gc::ptr_eq(self.0.data, other.0.data)
    }
}

/// Decoded pixel bytes from a `.darkly` raster/mask layer -- `width * height * channels` bytes,
/// tightly packed, no compression (that's exactly how `.darkly`'s own `.pixels` files store them
/// on disk, so `std_lib::darkly::open` reads them straight in with no decode step). `Static`
/// because `RawImage` is a plain owned Rust value with no `Gc` pointers inside, same reasoning as
/// `DataFrame`/`PlExpr`'s own wrapped external types. No `RefLock`: immutable once decoded.
#[cfg(feature = "darkly")]
#[derive(Copy, Clone, Collect, Debug)]
#[collect(no_drop)]
pub struct DarklyImage<'gc>(pub Gc<'gc, Static<RawImage>>);

#[cfg(feature = "darkly")]
#[derive(Debug)]
pub struct RawImage {
    pub width: u32,
    pub height: u32,
    /// 4 for `rgba8unorm` (a raster layer's own pixels), 1 for `r8unorm` (a mask).
    pub channels: u8,
    pub bytes: Box<[u8]>,
}

impl PartialEq for Str<'_> {
    #[inline(always)]
    fn eq(&self, other: &Self) -> bool {
        if self.raw == other.raw {
            return true;
        }
        // Both heap (deduped pointers) or both inline (canonical zero-padded
        // words): unequal raw bits imply unequal content. Only a mixed pair
        // (inline vs heap-materialized short string) needs a byte compare.
        if (self.raw ^ other.raw) & Str::INLINE_TAG == 0 {
            return false;
        }
        self.as_str() == other.as_str()
    }
}
impl Eq for Str<'_> {}

impl std::hash::Hash for Str<'_> {
    fn hash<H: std::hash::Hasher>(&self, h: &mut H) {
        self.as_str().hash(h);
    }
}

/// A gc-free snapshot of a [`Val<'gc>`] tree. Used for tests.
#[derive(Debug, Clone, PartialEq)]
pub enum Captured {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<Captured>),
    Dict(Vec<(String, Captured)>),
    Instance(Vec<Captured>),
    Fn(BodyId),
    Raised(Box<Captured>),
    /// Catch-all for Fn / Closure -- these aren't expected to appear as test outputs, but
    /// if they do, comparing against `Other` will fail loudly rather than panic.
    Other,
    /// An array/dict/instance that's already an ancestor of itself on the current path --
    /// e.g. a doubly-linked list, where a node's `next` and `prev` both lead back into the
    /// same live cycle. Detected by tracking the `Gc` pointers on the path down from the
    /// snapshot's root, not by a recursion-depth cutoff: depth alone doesn't catch this once a
    /// node has *two* live edges back into the cycle (as `next`/`prev` both do here) -- each
    /// recursion re-enters the cycle from a different field, so the *work* is exponential in
    /// the depth limit even though the call stack itself would happily fit. A depth cutoff only
    /// ever bounded the crash; this bounds the work.
    Cycle,
}

/// How many rows [`Inspect::Table`] carries — mirrors the `show_*`
/// `TableView` cap in spirit: enough to typeset a real table, bounded so
/// a million-row frame can't flood a snapshot (the rest report through
/// `dropped`).
pub const INSPECT_TABLE_ROWS: usize = 40;

/// The frame as a display shows it. The weight column
/// (`shared::weights::WEIGHT_COL`) shows as `w`, and it is left out when
/// every weight is 1 or the frame is a set, since a Z-set of plain rows
/// reads better without it. A plain table's own `w` column is data and
/// always shows. The data and `==` do not change; only the print, the
/// card's table and `show_*` tables read this. The CLI's print
/// (`heap.rs`), [`Inspect::Table`] and [`crate::table_data`] share it.
/// r[impl lina.query.zset.display]
#[cfg(feature = "dataframe")]
pub fn shown_frame(df: &polars::frame::DataFrame) -> std::borrow::Cow<'_, polars::frame::DataFrame> {
    use shared::weights::{USER_W, WEIGHT_COL};
    use std::borrow::Cow;
    let Ok(w) = df.column(WEIGHT_COL) else {
        return Cow::Borrowed(df);
    };
    let dt = w.dtype();
    let hide = df.width() >= 2
        && (dt == &polars::prelude::DataType::Boolean
            || w
                .as_materialized_series()
                .cast(&polars::prelude::DataType::Float64)
                .ok()
                .and_then(|f| f.f64().ok().map(|ca| (0..ca.len()).all(|i| ca.get(i) == Some(1.0))))
                .unwrap_or(false));
    if hide {
        if let Ok(out) = df.drop(WEIGHT_COL) {
            return Cow::Owned(out);
        }
    }
    if df.column(USER_W).is_err() {
        let mut out = df.clone();
        if out.rename(WEIGHT_COL, USER_W.into()).is_ok() {
            return Cow::Owned(out);
        }
    }
    Cow::Borrowed(df)
}

/// [`Inspect::Table`] for one frame: scalars keep their kind, everything
/// else (dates, nested lists, …) falls back to `AnyValue`'s display
/// text — the same fallback [`crate::table_data`] uses.
#[cfg(feature = "dataframe")]
fn inspect_frame(df: &polars::frame::DataFrame) -> Inspect {
    use polars::prelude::AnyValue;
    let df = &*shown_frame(df);
    let cols: Vec<String> = df
        .get_column_names()
        .iter()
        .map(|n| n.as_str().to_string())
        .collect();
    let series: Vec<polars::prelude::Series> = df
        .get_column_names()
        .iter()
        .filter_map(|n| df.column(n.as_str()).ok())
        .map(|c| c.as_materialized_series().clone())
        .collect();
    let shown = df.height().min(INSPECT_TABLE_ROWS);
    let mut rows = Vec::with_capacity(shown);
    for i in 0..shown {
        rows.push(
            series
                .iter()
                .map(|s| match s.get(i) {
                    Ok(AnyValue::Null) => Inspect::Null,
                    Ok(AnyValue::Boolean(b)) => Inspect::Bool(b),
                    Ok(AnyValue::Int8(v)) => Inspect::Int(v as i64),
                    Ok(AnyValue::Int16(v)) => Inspect::Int(v as i64),
                    Ok(AnyValue::Int32(v)) => Inspect::Int(v as i64),
                    Ok(AnyValue::Int64(v)) => Inspect::Int(v),
                    Ok(AnyValue::UInt8(v)) => Inspect::Int(v as i64),
                    Ok(AnyValue::UInt16(v)) => Inspect::Int(v as i64),
                    Ok(AnyValue::UInt32(v)) => Inspect::Int(v as i64),
                    Ok(AnyValue::UInt64(v)) => i64::try_from(v)
                        .map(Inspect::Int)
                        .unwrap_or(Inspect::Float(v as f64)),
                    Ok(AnyValue::Float32(v)) => Inspect::Float(v as f64),
                    Ok(AnyValue::Float64(v)) => Inspect::Float(v),
                    Ok(AnyValue::String(s)) => Inspect::Str(s.to_string()),
                    Ok(AnyValue::StringOwned(s)) => Inspect::Str(s.as_str().to_string()),
                    Ok(v) => Inspect::Str(format!("{v}")),
                    Err(_) => Inspect::Null,
                })
                .collect(),
        );
    }
    Inspect::Table {
        cols,
        rows,
        dropped: df.height() - shown,
    }
}

impl std::fmt::Display for Captured {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Captured::Null => f.write_str("null"),
            Captured::Bool(b) => write!(f, "{b}"),
            Captured::Int(i) => write!(f, "{i}"),
            Captured::Float(n) => f.write_str(&shared::float_text(*n)),
            Captured::Str(s) => write!(f, "{s:?}"),
            Captured::Array(items) => {
                f.write_str("[")?;
                for (i, v) in items.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_str("]")
            }
            Captured::Dict(entries) => {
                f.write_str("{")?;
                for (i, (k, v)) in entries.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{k}: {v}")?;
                }
                f.write_str("}")
            }
            Captured::Instance(fields) => {
                f.write_str("{ ")?;
                for (i, v) in fields.iter().enumerate() {
                    if i > 0 {
                        f.write_str(", ")?;
                    }
                    write!(f, "{v}")?;
                }
                f.write_str(" }")
            }
            Captured::Fn(body_id) => write!(f, "fn({})", body_id.index()),
            Captured::Raised(s) => write!(f, "raised({s})"),
            Captured::Other => f.write_str("<other>"),
            Captured::Cycle => f.write_str("∞"),
        }
    }
}

impl<'gc> Val<'gc> {
    /// Recursively snapshot `self` into a gc-free [`Captured`] tree. Must be called
    /// inside the arena's `mutate` scope; the resulting `Captured` can safely escape.
    ///
    /// Cuts a cycle to [`Captured::Cycle`] as soon as it re-enters an array/dict/instance
    /// that's already on the path down from `self` -- see that variant's docs for why a plain
    /// recursion-depth cutoff isn't enough once a node has more than one live edge back into
    /// the cycle (an ordinary doubly-linked list already does).
    pub fn capture(self) -> Captured {
        let mut path = std::collections::HashSet::new();
        self.capture_at(&mut path)
    }

    fn capture_at(self, path: &mut std::collections::HashSet<*const ()>) -> Captured {
        // shared by the three `Gc`-backed cases: bail with `Cycle` if `ptr` is already an
        // ancestor on this path, otherwise mark it visited for the duration of `body` and
        // unmark it again on the way back out -- so sibling branches that happen to reach the
        // same shared (non-cyclic) value are still captured in full, only a true cycle is cut.
        fn guarded(
            ptr: *const (),
            path: &mut std::collections::HashSet<*const ()>,
            body: impl FnOnce(&mut std::collections::HashSet<*const ()>) -> Captured,
        ) -> Captured {
            if !path.insert(ptr) {
                return Captured::Cycle;
            }
            let result = body(path);
            path.remove(&ptr);
            result
        }

        match self {
            Val::Null => Captured::Null,
            Val::Bool(b) => Captured::Bool(b),
            Val::Int(i) => Captured::Int(i),
            Val::Float(f) => Captured::Float(f),
            // a check compares; the host's boundary reads a decimal as its nearest double
            Val::Dec(d) => Captured::Float(d.to_f64()),
            Val::Str(s) => Captured::Str(s.as_str().to_string()),
            Val::Array(a) => guarded(Gc::as_ptr(a.0) as *const (), path, |path| {
                Captured::Array(a.0.borrow().iter().map(|v| v.capture_at(path)).collect())
            }),
            // typed arrays capture as ordinary `Captured::Array` — the
            // representation stays invisible at the snapshot boundary, and a
            // `Vals` store boxes its elements back out.
            Val::IntArray(a) | Val::FloatArray(a) => {
                guarded(Gc::as_ptr(a.0) as *const (), path, |path| {
                    Captured::Array(
                        a.0.borrow()
                            .to_vals()
                            .iter()
                            .map(|v| v.capture_at(path))
                            .collect(),
                    )
                })
            }
            Val::Dict(d) => guarded(Gc::as_ptr(d.0) as *const (), path, |path| {
                Captured::Dict(
                    d.0.borrow()
                        .iter()
                        .map(|(k, v)| (key_label(k), v.capture_at(path)))
                        .collect(),
                )
            }),
            Val::Instance(inst) => guarded(Gc::as_ptr(inst.0) as *const (), path, |path| {
                Captured::Instance(
                    inst.0
                        .borrow()
                        .fields
                        .iter()
                        .map(|v| v.capture_at(path))
                        .collect(),
                )
            }),
            Val::InlineStruct(s) => Captured::Instance(
                (0..s.len())
                    .map(|i| s.get_field(i).capture_at(path))
                    .collect(),
            ),
            Val::RegionInstance(_) => Captured::Other,
            Val::Fn(body_id) => Captured::Fn(body_id),
            Val::Raised(s) => Captured::Raised(Box::new((*s).capture_at(path))),
            Val::Closure(_) => Captured::Other,
            Val::Bytes(_) => Captured::Other,
            #[cfg(feature = "dataframe")]
            Val::DataFrame(_) | Val::PlExpr(_) | Val::GroupBy(_) => Captured::Other,
            #[cfg(feature = "darkly")]
            Val::DarklyImage(_) => Captured::Other,
            #[cfg(feature = "tensor")]
            Val::Tensor(_) => Captured::Other,
        }
    }
}

/// Like [`Captured`], but keeps the type information `Captured` throws away -- an instance's
/// struct name and each field's declared name, resolved via `Vm`'s `struct_names`/`field_names`
/// tables -- so a debugger's structural inspector can show `Node { val: 391, next: .. }` instead
/// of `{ 391, .. }`. Kept separate from `Captured` rather than adding names to it directly:
/// `Captured` is compared for equality by the test suite, which should stay indifferent to what
/// a struct's fields happen to be named. `PartialEq`, like `Captured` and for the same reason
/// (a `Float` can't be `Eq`): check results that carry `Inspect` trees compare them in tests.
#[derive(Debug, Clone)]
pub enum Inspect {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    /// An exact decimal, as its digits (`3.50`).
    Dec(String),
    Str(String),
    Array(Vec<Inspect>),
    /// A long homogeneous int list in the packed shape its runtime store
    /// already has. Semantically this is the array of those ints.
    Ints(Arc<Vec<i64>>),
    /// The float form of [`Inspect::Ints`].
    Floats(Arc<Vec<f64>>),
    Dict(Vec<(String, Inspect)>),
    Instance {
        type_name: String,
        fields: Vec<(String, Inspect)>,
        /// The variant's index in its enum's declaration order when this
        /// instance is one of an enum's layouts (`Out::Playing` → 0);
        /// `None` for a struct. Lets a numeric channel read a variant the
        /// way it read the old int flags — a `w.over` of `Playing` is 0.
        variant: Option<u32>,
    },
    Fn(BodyId),
    Raised(Box<Inspect>),
    /// A `DataFrame` flattened for display — column names plus up to
    /// [`INSPECT_TABLE_ROWS`] rows of typed cells. A host gets no raw
    /// frame handle, so a table it can typeset (or graph — cells keep
    /// their scalar `Inspect` kind) is the honest shape. `dropped`
    /// counts rows the cap left unread.
    Table {
        cols: Vec<String>,
        rows: Vec<Vec<Inspect>>,
        dropped: usize,
    },
    Other,
    /// A true cycle back to an ancestor on the current path (see [`Captured::Cycle`]) -- *or*,
    /// since `seen` in [`Val::inspect`] is shared across everything the caller inspects with it,
    /// a value already shown in full somewhere earlier in that same pass (e.g. two locals that
    /// alias into the same linked structure). Neither is a depth-limit cutoff: both are exact,
    /// pointer-identity dedup, so a shared-but-acyclic DAG can't blow up into copies of itself
    /// once per alias the way a naive per-value walk would.
    Cycle,
}

impl<'gc> Val<'gc> {
    /// Whether `self` holds more than `max` items in all: the elements of
    /// every list and the entries of every dict it reaches, through struct
    /// fields too, each container counted once. It stops at the first count
    /// past `max`, so a long list answers in the time it takes to read its
    /// length. `echo` asks before it formats a value (see
    /// [`Echoes::max_items`](crate::fixtures::Echoes)).
    pub fn holds_more_than(self, max: usize) -> bool {
        let mut n = 0usize;
        let mut seen = std::collections::HashSet::new();
        let mut stack = vec![self];
        while let Some(v) = stack.pop() {
            match v {
                Val::IntArray(a) | Val::FloatArray(a) => {
                    if !seen.insert(Gc::as_ptr(a.0) as *const ()) {
                        continue;
                    }
                    let store = a.0.borrow();
                    n = n.saturating_add(store.len());
                    if n > max {
                        return true;
                    }
                    // a store demoted to boxed values may hold containers
                    if let ArrayStore::Vals(inner) = &*store {
                        stack.push(Val::Array(*inner));
                        // its items are counted above; do not count them twice
                        n -= store.len();
                    }
                }
                Val::Array(a) => {
                    if !seen.insert(Gc::as_ptr(a.0) as *const ()) {
                        continue;
                    }
                    let items = a.0.borrow();
                    n = n.saturating_add(items.len());
                    if n > max {
                        return true;
                    }
                    stack.extend(items.iter().copied());
                }
                Val::Dict(d) => {
                    if !seen.insert(Gc::as_ptr(d.0) as *const ()) {
                        continue;
                    }
                    let entries = d.0.borrow();
                    n = n.saturating_add(entries.len());
                    if n > max {
                        return true;
                    }
                    stack.extend(entries.iter().map(|(_, v)| *v));
                }
                Val::Instance(inst) => {
                    if seen.insert(Gc::as_ptr(inst.0) as *const ()) {
                        stack.extend(inst.0.borrow().fields.iter().copied());
                    }
                }
                Val::Raised(s) => {
                    if seen.insert(Gc::as_ptr(s) as *const ()) {
                        stack.push(*s);
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Recursively snapshot `self` into a gc-free, name-labeled [`Inspect`] tree. Must be called
    /// inside the arena's `mutate` scope, like [`Val::capture`]. `struct_names`/`field_names` are
    /// `Vm`'s tables, indexed by `struct_id`; an id past either's end (shouldn't happen, but
    /// isn't a safety issue if it does) falls back to `@<id>` / positional numeric names.
    ///
    /// `seen` is caller-owned and never cleared here: pass a fresh one for a single self-
    /// contained snapshot, or thread the same one through several calls (e.g. every local in a
    /// frame) to dedup sharing *across* them too -- see [`Inspect::Cycle`].
    pub fn inspect(
        self,
        struct_names: &[String],
        field_names: &[Vec<String>],
        variant_ordinals: &[Option<u32>],
        seen: &mut std::collections::HashSet<*const ()>,
    ) -> Inspect {
        // unlike `capture_at`'s guard, this never un-marks a pointer on the way back out --
        // "seen" here means "already shown in full somewhere in this pass", not just "an
        // ancestor on the current path", so a value reachable two different (non-cyclic) ways
        // still only gets expanded once. See `Inspect::Cycle`.
        fn guarded(
            ptr: *const (),
            seen: &mut std::collections::HashSet<*const ()>,
            body: impl FnOnce(&mut std::collections::HashSet<*const ()>) -> Inspect,
        ) -> Inspect {
            if !seen.insert(ptr) {
                return Inspect::Cycle;
            }
            body(seen)
        }

        match self {
            Val::Null => Inspect::Null,
            Val::Bool(b) => Inspect::Bool(b),
            Val::Int(i) => Inspect::Int(i),
            Val::Float(f) => Inspect::Float(f),
            Val::Dec(d) => Inspect::Dec(d.to_string()),
            Val::Str(s) => Inspect::Str(s.as_str().to_string()),
            Val::Array(a) => guarded(Gc::as_ptr(a.0) as *const (), seen, |seen| {
                Inspect::Array(
                    a.0.borrow()
                        .iter()
                        .map(|v| v.inspect(struct_names, field_names, variant_ordinals, seen))
                        .collect(),
                )
            }),
            Val::IntArray(a) | Val::FloatArray(a) => {
                guarded(Gc::as_ptr(a.0) as *const (), seen, |seen| {
                    // A packed store's elements are plain numbers: write
                    // them straight out. Boxing each to a `Val` first, then
                    // inspecting that, made a second list as long as this one
                    // for every snapshot of a long list (a raster's pixels).
                    match &*a.0.borrow() {
                        ArrayStore::Ints(v) if v.len() >= INSPECT_PACK_MIN => {
                            Inspect::Ints(Arc::new(v.clone()))
                        }
                        ArrayStore::Floats(v) if v.len() >= INSPECT_PACK_MIN => {
                            Inspect::Floats(Arc::new(v.clone()))
                        }
                        store if store.len() >= INSPECT_PACK_MIN && store.integer(0).is_some() => {
                            Inspect::Ints(Arc::new((0..store.len()).map(|i| store.integer(i).unwrap()).collect()))
                        }
                        ArrayStore::Ints(v) => Inspect::Array(v.iter().map(|&x| Inspect::Int(x)).collect()),
                        ArrayStore::Floats(v) => Inspect::Array(v.iter().map(|&x| Inspect::Float(x)).collect()),
                        store => Inspect::Array(
                            store
                                .to_vals()
                                .iter()
                                .map(|v| v.inspect(struct_names, field_names, variant_ordinals, seen))
                                .collect(),
                        ),
                    }
                })
            }
            Val::Dict(d) => guarded(Gc::as_ptr(d.0) as *const (), seen, |seen| {
                Inspect::Dict(
                    d.0.borrow()
                        .iter()
                        .map(|(k, v)| {
                            (
                                key_label(k),
                                v.inspect(struct_names, field_names, variant_ordinals, seen),
                            )
                        })
                        .collect(),
                )
            }),
            Val::Instance(inst) => guarded(Gc::as_ptr(inst.0) as *const (), seen, |seen| {
                let inst_ref = inst.0.borrow();
                let struct_id = inst_ref.struct_id as usize;
                let type_name = struct_names
                    .get(struct_id)
                    .cloned()
                    .unwrap_or_else(|| format!("@{struct_id}"));
                let names = field_names.get(struct_id);
                let fields = inst_ref
                    .fields
                    .iter()
                    .enumerate()
                    .map(|(i, v)| {
                        let name = names
                            .and_then(|n| n.get(i))
                            .cloned()
                            .unwrap_or_else(|| i.to_string());
                        (
                            name,
                            v.inspect(struct_names, field_names, variant_ordinals, seen),
                        )
                    })
                    .collect();
                let variant = variant_ordinals.get(struct_id).copied().flatten();
                Inspect::Instance {
                    type_name,
                    fields,
                    variant,
                }
            }),
            Val::InlineStruct(s) => {
                let struct_id = s.struct_id() as usize;
                let type_name = struct_names
                    .get(struct_id)
                    .cloned()
                    .unwrap_or_else(|| format!("@{struct_id}"));
                let names = field_names.get(struct_id);
                let fields = (0..s.len())
                    .map(|i| {
                        let name = names
                            .and_then(|n| n.get(i))
                            .cloned()
                            .unwrap_or_else(|| i.to_string());
                        (
                            name,
                            s.get_field(i)
                                .inspect(struct_names, field_names, variant_ordinals, seen),
                        )
                    })
                    .collect();
                let variant = variant_ordinals.get(struct_id).copied().flatten();
                Inspect::Instance {
                    type_name,
                    fields,
                    variant,
                }
            }
            Val::RegionInstance(_) => Inspect::Other,
            Val::Fn(body_id) => Inspect::Fn(body_id),
            Val::Raised(s) => Inspect::Raised(Box::new(guarded(
                Gc::as_ptr(s) as *const (),
                seen,
                |seen| (*s).inspect(struct_names, field_names, variant_ordinals, seen),
            ))),
            Val::Closure(_) => Inspect::Other,
            Val::Bytes(_) => Inspect::Other,
            #[cfg(feature = "dataframe")]
            Val::DataFrame(d) => guarded(Gc::as_ptr(d.0) as *const (), seen, |_| {
                inspect_frame(&d.0.borrow().0)
            }),
            #[cfg(feature = "dataframe")]
            Val::PlExpr(_) | Val::GroupBy(_) => Inspect::Other,
            #[cfg(feature = "darkly")]
            Val::DarklyImage(_) => Inspect::Other,
            #[cfg(feature = "tensor")]
            Val::Tensor(_) => Inspect::Other,
        }
    }

    /// [`Val::inspect`]'s literal-oriented sibling: `Cycle` here means *only* a
    /// true cycle back to a live ancestor (the `Captured` semantics) — a shared
    /// acyclic subgraph expands once per alias, because a source literal can't
    /// spell "same as above". `budget` caps those expansions so a wide DAG can't
    /// blow up into 2^n copies before the host's printer gets to refuse it;
    /// exhausting it marks `Cycle` too (a refusal either way). Same arena-scope
    /// requirement as `inspect`.
    pub fn inspect_literal(
        self,
        struct_names: &[String],
        field_names: &[Vec<String>],
        variant_ordinals: &[Option<u32>],
        mut budget: usize,
    ) -> Inspect {
        fn guarded(
            ptr: *const (),
            seen: &mut std::collections::HashSet<*const ()>,
            budget: &mut usize,
            body: impl FnOnce(&mut std::collections::HashSet<*const ()>, &mut usize) -> Inspect,
        ) -> Inspect {
            if *budget == 0 || !seen.insert(ptr) {
                return Inspect::Cycle;
            }
            *budget -= 1;
            let out = body(seen, budget);
            seen.remove(&ptr);
            out
        }
        let mut seen = std::collections::HashSet::new();
        fn walk<'gc>(
            v: Val<'gc>,
            struct_names: &[String],
            field_names: &[Vec<String>],
            variant_ordinals: &[Option<u32>],
            seen: &mut std::collections::HashSet<*const ()>,
            budget: &mut usize,
        ) -> Inspect {
            match v {
                Val::Null => Inspect::Null,
                Val::Bool(b) => Inspect::Bool(b),
                Val::Int(i) => Inspect::Int(i),
                Val::Float(f) => Inspect::Float(f),
                Val::Dec(d) => Inspect::Dec(d.to_string()),
                Val::Str(s) => Inspect::Str(s.as_str().to_string()),
                Val::Array(a) => guarded(
                    Gc::as_ptr(a.0) as *const (),
                    seen,
                    budget,
                    |seen, budget| {
                        Inspect::Array(
                            a.0.borrow()
                                .iter()
                                .map(|v| {
                                    walk(
                                        *v,
                                        struct_names,
                                        field_names,
                                        variant_ordinals,
                                        seen,
                                        budget,
                                    )
                                })
                                .collect(),
                        )
                    },
                ),
                Val::IntArray(a) | Val::FloatArray(a) => guarded(
                    Gc::as_ptr(a.0) as *const (),
                    seen,
                    budget,
                    |seen, budget| match &*a.0.borrow() {
                        ArrayStore::Ints(v) if v.len() >= INSPECT_PACK_MIN => {
                            Inspect::Ints(Arc::new(v.clone()))
                        }
                        ArrayStore::Floats(v) if v.len() >= INSPECT_PACK_MIN => {
                            Inspect::Floats(Arc::new(v.clone()))
                        }
                        store if store.len() >= INSPECT_PACK_MIN && store.integer(0).is_some() => {
                            Inspect::Ints(Arc::new((0..store.len()).map(|i| store.integer(i).unwrap()).collect()))
                        }
                        store => Inspect::Array(
                            store
                                .to_vals()
                                .iter()
                                .map(|v| {
                                    walk(
                                        *v,
                                        struct_names,
                                        field_names,
                                        variant_ordinals,
                                        seen,
                                        budget,
                                    )
                                })
                                .collect(),
                        ),
                    },
                ),
                Val::Dict(d) => guarded(
                    Gc::as_ptr(d.0) as *const (),
                    seen,
                    budget,
                    |seen, budget| {
                        Inspect::Dict(
                            d.0.borrow()
                                .iter()
                                .map(|(k, v)| {
                                    (
                                        key_label(k),
                                        walk(
                                            *v,
                                            struct_names,
                                            field_names,
                                            variant_ordinals,
                                            seen,
                                            budget,
                                        ),
                                    )
                                })
                                .collect(),
                        )
                    },
                ),
                Val::Instance(inst) => guarded(
                    Gc::as_ptr(inst.0) as *const (),
                    seen,
                    budget,
                    |seen, budget| {
                        let inst_ref = inst.0.borrow();
                        let struct_id = inst_ref.struct_id as usize;
                        let type_name = struct_names
                            .get(struct_id)
                            .cloned()
                            .unwrap_or_else(|| format!("@{struct_id}"));
                        let names = field_names.get(struct_id);
                        let fields = inst_ref
                            .fields
                            .iter()
                            .enumerate()
                            .map(|(i, v)| {
                                let name = names
                                    .and_then(|n| n.get(i))
                                    .cloned()
                                    .unwrap_or_else(|| i.to_string());
                                (
                                    name,
                                    walk(
                                        *v,
                                        struct_names,
                                        field_names,
                                        variant_ordinals,
                                        seen,
                                        budget,
                                    ),
                                )
                            })
                            .collect();
                        let variant = variant_ordinals.get(struct_id).copied().flatten();
                        Inspect::Instance {
                            type_name,
                            fields,
                            variant,
                        }
                    },
                ),
                Val::InlineStruct(s) => {
                    let struct_id = s.struct_id() as usize;
                    let type_name = struct_names
                        .get(struct_id)
                        .cloned()
                        .unwrap_or_else(|| format!("@{struct_id}"));
                    let names = field_names.get(struct_id);
                    let fields = (0..s.len())
                        .map(|i| {
                            let name = names
                                .and_then(|n| n.get(i))
                                .cloned()
                                .unwrap_or_else(|| i.to_string());
                            (
                                name,
                                walk(
                                    s.get_field(i),
                                    struct_names,
                                    field_names,
                                    variant_ordinals,
                                    seen,
                                    budget,
                                ),
                            )
                        })
                        .collect();
                    let variant = variant_ordinals.get(struct_id).copied().flatten();
                    Inspect::Instance {
                        type_name,
                        fields,
                        variant,
                    }
                }
                Val::RegionInstance(_) => Inspect::Other,
                Val::Fn(body_id) => Inspect::Fn(body_id),
                Val::Raised(s) => Inspect::Raised(Box::new(guarded(
                    Gc::as_ptr(s) as *const (),
                    seen,
                    budget,
                    |seen, budget| {
                        walk(
                            *s,
                            struct_names,
                            field_names,
                            variant_ordinals,
                            seen,
                            budget,
                        )
                    },
                ))),
                Val::Closure(_) => Inspect::Other,
                Val::Bytes(_) => Inspect::Other,
                #[cfg(feature = "dataframe")]
                Val::DataFrame(d) => guarded(Gc::as_ptr(d.0) as *const (), seen, budget, |_, _| {
                    inspect_frame(&d.0.borrow().0)
                }),
                #[cfg(feature = "dataframe")]
                Val::PlExpr(_) | Val::GroupBy(_) => Inspect::Other,
                #[cfg(feature = "darkly")]
                Val::DarklyImage(_) => Inspect::Other,
                #[cfg(feature = "tensor")]
                Val::Tensor(_) => Inspect::Other,
            }
        }
        walk(
            self,
            struct_names,
            field_names,
            variant_ordinals,
            &mut seen,
            &mut budget,
        )
    }
}

/// `a <op> b` on an ADT instance — libraries register impls keyed by
/// `struct_id` through [`crate::api::Api::add_bin_op`]; the impl receives
/// the `op` and declines the ones it doesn't handle via
/// `RtErr::invalid_bin`. `Rc` so the dispatch can clone the impl out of
/// the `RefCell` before calling it: the impl may itself recurse into
/// [`bin`]/[`unary`].
pub type InstanceBin = dyn for<'gc> Fn(Ctx<'gc>, Val<'gc>, Val<'gc>, BinOp) -> RtResult<Val<'gc>>;
pub type InstanceUnary = dyn for<'gc> Fn(Ctx<'gc>, Val<'gc>, UnaryOp) -> RtResult<Val<'gc>>;

#[derive(Default)]
pub struct InstanceOps {
    pub bin: RefCell<HashMap<u32, Rc<InstanceBin>>>,
    pub unary: RefCell<HashMap<u32, Rc<InstanceUnary>>>,
    /// `a <op> b` where either side is a `DataFrame`, set through
    /// [`crate::api::Api::add_frame_bin_op`] (`z1 + z2` on Z-sets).
    pub frame: RefCell<Option<Rc<InstanceBin>>>,
    /// `-a` where `a` is a `DataFrame`, set through
    /// [`crate::api::Api::add_frame_unary_op`] (`-z` on Z-sets).
    pub frame_unary: RefCell<Option<Rc<InstanceUnary>>>,
}

/// Infix dispatch for `Val::Instance` operands — the impl registered on the
/// LHS's `struct_id` wins; when only the RHS is an instance its impl sees
/// both operands in source order, so one impl can cover `v * s` and
/// `s * v` alike. Returns `None` when no impl is registered.
fn instance_bin<'gc>(
    a: Val<'gc>,
    ctx: Ctx<'gc>,
    b: Val<'gc>,
    op: BinOp,
) -> Option<RtResult<Val<'gc>>> {
    let sid = |v: Val<'gc>| match v {
        Val::Instance(i) => Some(i.0.borrow().struct_id),
        Val::InlineStruct(s) => Some(s.struct_id()),
        _ => None,
    };
    let ops = ctx.fixture::<InstanceOps>();
    for v in [a, b] {
        let f = sid(v).and_then(|id| ops.bin.borrow().get(&id).cloned());
        if let Some(f) = f {
            return Some(f(ctx, a, b, op));
        }
    }
    #[cfg(feature = "dataframe")]
    if matches!(a, Val::DataFrame(_)) || matches!(b, Val::DataFrame(_)) {
        let f = ops.frame.borrow().clone();
        if let Some(f) = f {
            return Some(f(ctx, a, b, op));
        }
    }
    None
}

pub fn bin<'gc>(this: Val<'gc>, ctx: Ctx<'gc>, other: Val<'gc>, op: BinOp) -> RtResult<Val<'gc>> {
    #[cfg(not(any(feature = "dataframe", feature = "tensor")))]
    if matches!(this, Val::Null) || matches!(other, Val::Null) {
        match op {
            BinOp::Identity => {
                return Ok(Val::Bool(
                    matches!(this, Val::Null) && matches!(other, Val::Null),
                ));
            }
            BinOp::NotEqual => {
                return Ok(Val::Bool(
                    !(matches!(this, Val::Null) && matches!(other, Val::Null)),
                ));
            }
            _ => {}
        }
    }
    // inner helpers rebuild the operand `Val`s from their primitives so the
    // `InvalidBinOperands` error gets concrete context. for coerced operands
    // (e.g. Float * Int, both lowered to f64) the rebuilt vals reflect the
    // coerced form -- the lossless `this`/`other` are at the outer match.
    fn bool_bin<'gc>(op: BinOp, a: bool, b: bool) -> RtResult<Val<'gc>> {
        Ok(match op {
            BinOp::And | BinOp::BitAnd => Val::Bool(a && b),
            BinOp::Or | BinOp::BitOr => Val::Bool(a || b),
            BinOp::Xor | BinOp::BitXor => Val::Bool(a ^ b),
            // `nand`/`nor` on bools are the eager forms — both operands were
            // evaluated before `bin` ran, so unlike `&&`/`||` there is no
            // short-circuit to model here, just the gate's truth table.
            BinOp::Nand => Val::Bool(!(a && b)),
            BinOp::Nor => Val::Bool(!(a || b)),
            BinOp::Identity => Val::Bool(a == b),
            BinOp::NotEqual => Val::Bool(a != b),
            _ => Err(RtErr::invalid_bin(Val::Bool(a), op, Val::Bool(b)))?,
        })
    }

    fn scalar_val<'gc>(s: Scalar) -> Val<'gc> {
        match s {
            Scalar::Int(i) => Val::Int(i),
            Scalar::Bool(b) => Val::Bool(b),
            Scalar::Float(f) => Val::Float(f),
        }
    }

    fn float_bin<'gc>(op: BinOp, a: f64, b: f64) -> RtResult<Val<'gc>> {
        op.eval_float(a, b)
            .map(scalar_val)
            .map_err(|_| RtErr::invalid_bin(Val::Float(a), op, Val::Float(b)))
    }

    /// `dec` arithmetic: exact for `+ - *`, 16 digits for `/`, and an
    /// error, never a dropped digit, when the exact answer doesn't fit.
    // r[impl lina.dec]
    fn dec_bin<'gc>(op: BinOp, a: shared::dec::Dec, b: shared::dec::Dec) -> RtResult<Val<'gc>> {
        use shared::dec::DecError;
        let fault = |e: DecError| match e {
            DecError::DivByZero => RtErr::DivByZero,
            e => RtErr::Custom(format!("dec: {a} {} {b}: {e}", op_text(op))),
        };
        Ok(match op {
            BinOp::Add => Val::Dec(a.add(b).map_err(fault)?),
            BinOp::Sub => Val::Dec(a.sub(b).map_err(fault)?),
            BinOp::Mult => Val::Dec(a.mul(b).map_err(fault)?),
            BinOp::Div => Val::Dec(a.div(b).map_err(fault)?),
            BinOp::LessThan => Val::Bool(a < b),
            BinOp::LessEqual => Val::Bool(a <= b),
            BinOp::GreaterThan => Val::Bool(a > b),
            BinOp::GreaterEqual => Val::Bool(a >= b),
            _ => Err(RtErr::invalid_bin(Val::Dec(a), op, Val::Dec(b)))?,
        })
    }

    fn op_text(op: BinOp) -> &'static str {
        match op {
            BinOp::Add => "+",
            BinOp::Sub => "-",
            BinOp::Mult => "*",
            BinOp::Div => "/",
            _ => "?",
        }
    }

    fn int_bin<'gc>(op: BinOp, a: i64, b: i64) -> RtResult<Val<'gc>> {
        op.eval_int(a, b)
            .map(scalar_val)
            .map_err(|fault| match fault {
                BinFault::Overflow => RtErr::IntegerOverflow,
                BinFault::DivByZero => RtErr::DivByZero,
                BinFault::ModByZero => RtErr::ModByZero,
                BinFault::InvalidShift => RtErr::InvalidShift,
                BinFault::Type => RtErr::invalid_bin(Val::Int(a), op, Val::Int(b)),
            })
    }

    // `col("age") > 30 & col("city") == "SF"` -- builds a real `polars::prelude::Expr` tree
    // instead of evaluating anything, so any op where *either* side is already a `PlExpr` takes
    // over here first (ahead of the generic `NotEqual`/`Identity` catch-alls below, which would
    // otherwise compare `Val`s by `PartialEq` -- i.e. by-handle, not "build a polars `.neq()`").
    // A scalar on the other side is auto-promoted via `lit(..)`, matching how you'd write the
    // same comparison directly against polars' own Rust API. Note this is single `&`/`|`
    // (EvaluationOp::And/Or), not `&&`/`||` -- mimas's `&&`/`||` hard-require `Bool` on both
    // sides and short-circuit at codegen (see `Logical::solve`), so they never reach `bin()` at
    // all; `&`/`|` don't short-circuit and already double as mimas's boolean and/or, so they're
    // the only combinator PlExpr composition can actually reach.
    #[cfg(feature = "dataframe")]
    {
        fn to_pl_expr(v: Val<'_>) -> Option<polars::prelude::Expr> {
            use polars::prelude::lit;
            Some(match v {
                Val::PlExpr(e) => e.0.0.clone(),
                Val::Int(i) => lit(i),
                Val::Float(f) => lit(f),
                Val::Bool(b) => lit(b),
                Val::Str(s) => lit(s.as_str()),
                _ => return None,
            })
        }
        if matches!(this, Val::PlExpr(_)) || matches!(other, Val::PlExpr(_)) {
            let (Some(a), Some(b)) = (to_pl_expr(this), to_pl_expr(other)) else {
                Err(RtErr::invalid_bin(this, op, other))?
            };
            let expr = match op {
                BinOp::Add => a + b,
                BinOp::Sub => a - b,
                BinOp::Mult => a * b,
                BinOp::Div => a / b,
                BinOp::GreaterThan => a.gt(b),
                BinOp::GreaterEqual => a.gt_eq(b),
                BinOp::LessThan => a.lt(b),
                BinOp::LessEqual => a.lt_eq(b),
                BinOp::Identity => a.eq(b),
                BinOp::NotEqual => a.neq(b),
                // single `&`/`|` (`EvaluationOp::And`/`Or`) lower to `BinOp::BitAnd`/`BitOr`, not
                // `BinOp::And`/`Or` -- those are `&&`/`||`'s (`LogicalOp`), which short-circuit at
                // codegen and never reach `bin()` at all (see the note on `to_pl_expr` above).
                BinOp::BitAnd => a.and(b),
                BinOp::BitOr => a.or(b),
                _ => Err(RtErr::invalid_bin(this, op, other))?,
            };
            return Ok(Val::PlExpr(ctx.new_plexpr(expr)));
        }
    }

    Ok(match (op, this, other) {
        (BinOp::Add, Val::Str(a), Val::Str(b)) => {
            ctx.check_alloc(a.as_str().len().saturating_add(b.as_str().len()))?;
            let combined = format!("{}{}", a.as_str(), b.as_str());
            Val::Str(ctx.intern(&combined))
        }
        (BinOp::LessThan, Val::Str(a), Val::Str(b)) => Val::Bool(a.as_str() < b.as_str()),
        (BinOp::LessEqual, Val::Str(a), Val::Str(b)) => Val::Bool(a.as_str() <= b.as_str()),
        (BinOp::GreaterThan, Val::Str(a), Val::Str(b)) => Val::Bool(a.as_str() > b.as_str()),
        (BinOp::GreaterEqual, Val::Str(a), Val::Str(b)) => Val::Bool(a.as_str() >= b.as_str()),
        (BinOp::Coalesce, Val::Null, other) => other,
        (BinOp::Coalesce, this, _) => this,
        // `tensor + tensor` / `tensor * 0.5` / `2 - tensor` -- broadcasting elementwise via the
        // burn ops layer; dim mismatches surface the backend's message as a Custom runtime error
        // rather than unwinding (the ops are `catch_unwind`ed in `tensor::bin`). Tensor ops sit
        // ABOVE the structural `==` catch-all on purpose: `t == u` is pervasive like NumPy/Uiua
        // (elementwise 0/1 mask), while structural `Val::eq` still handles match/dict identity.
        #[cfg(feature = "tensor")]
        (op, Val::Tensor(a), Val::Tensor(b)) => Val::Tensor(
            ctx.new_tensor(crate::tensor::bin(a.inner(), op, b.inner()).map_err(RtErr::Custom)?),
        ),
        #[cfg(feature = "tensor")]
        (op, Val::Tensor(a), Val::Float(s)) => Val::Tensor(
            ctx.new_tensor(crate::tensor::bin_scalar(a.inner(), op, s).map_err(RtErr::Custom)?),
        ),
        #[cfg(feature = "tensor")]
        (op, Val::Tensor(a), Val::Int(s)) => Val::Tensor(ctx.new_tensor(
            crate::tensor::bin_scalar(a.inner(), op, s as f64).map_err(RtErr::Custom)?,
        )),
        #[cfg(feature = "tensor")]
        (op, Val::Float(s), Val::Tensor(b)) => Val::Tensor(
            ctx.new_tensor(crate::tensor::scalar_bin(s, op, b.inner()).map_err(RtErr::Custom)?),
        ),
        #[cfg(feature = "tensor")]
        (op, Val::Int(s), Val::Tensor(b)) => Val::Tensor(ctx.new_tensor(
            crate::tensor::scalar_bin(s as f64, op, b.inner()).map_err(RtErr::Custom)?,
        )),
        // a list against a scalar compares pervasively (`b[ln] == p` is a mask), nested lists
        // nesting the mask -- the checker types exactly these as `[bool]`. list-vs-list and
        // anything-vs-null stay structural below.
        (op @ (BinOp::Identity | BinOp::NotEqual), a, s)
            if a.is_seq() && !s.is_seq() && s != Val::Null =>
        {
            let n = a.seq_len().unwrap();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(bin(a.seq_get(i).unwrap(), ctx, s, op)?);
            }
            ctx.array_val(out)
        }
        (op @ (BinOp::Identity | BinOp::NotEqual), s, a)
            if a.is_seq() && !s.is_seq() && s != Val::Null =>
        {
            let n = a.seq_len().unwrap();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                out.push(bin(s, ctx, a.seq_get(i).unwrap(), op)?);
            }
            ctx.array_val(out)
        }
        // two frames of weight kinds that do not meet (a Z-set and a plain
        // table) are an error that names the conversion, not a quiet `false`
        // r[impl lina.query.zset.kind-mix]
        #[cfg(feature = "dataframe")]
        (op @ (BinOp::Identity | BinOp::NotEqual), Val::DataFrame(a), Val::DataFrame(b)) => {
            let same = Gc::ptr_eq(a.0, b.0) || {
                let (x, y) = (&a.0.borrow().0, &b.0.borrow().0);
                match FRAME_EQ.get().map(|eq| eq(x, y)) {
                    Some(Ok(Some(same))) => same,
                    Some(Err(msg)) => Err(RtErr::Custom(msg))?,
                    _ => x.equals_missing(y),
                }
            };
            Val::Bool(same == (op == BinOp::Identity))
        }
        // `==` is structural on every other non-tensor type, lists against lists included.
        // Ordering and arithmetic still broadcast.
        (BinOp::Identity, left, right) => Val::Bool(left == right),
        (BinOp::NotEqual, left, right) => Val::Bool(left != right),
        (op, Val::Bool(a), Val::Bool(b)) => bool_bin(op, a, b)?,
        (op, Val::Float(a), Val::Float(b)) => float_bin(op, a, b)?,
        (op, Val::Float(a), Val::Int(b)) => float_bin(op, a, b as f64)?,
        (op, Val::Int(a), Val::Float(b)) => float_bin(op, a as f64, b)?,
        (op, Val::Int(a), Val::Int(b)) => int_bin(op, a, b)?,
        // `dec` stays exact with `dec` and `int`; with a `float` the answer is a `float`
        (op, Val::Dec(a), Val::Dec(b)) => dec_bin(op, a, b)?,
        (op, Val::Dec(a), Val::Int(b)) => dec_bin(op, a, dec_of_int(b)?)?,
        (op, Val::Int(a), Val::Dec(b)) => dec_bin(op, dec_of_int(a)?, b)?,
        (op, Val::Dec(a), Val::Float(b)) => float_bin(op, a.to_f64(), b)?,
        (op, Val::Float(a), Val::Dec(b)) => float_bin(op, a, b.to_f64())?,
        // elementwise over any sequence pair — `IntArray`/`FloatArray` read
        // their elements boxed back into `Val`s, so a typed array broadcasts
        // exactly like the `Vec<Val>` it replaces.
        (op, a, b) if a.is_seq() && b.is_seq() => {
            let n = a.seq_len().unwrap();
            // a ragged pair is the program's error, not an unwrap: the
            // checker types `[[int]] op [[int]]` without the lengths
            let m = b.seq_len().unwrap();
            if n != m {
                Err(RtErr::Custom(format!(
                    "cannot apply `{op}` to lists of {n} and {m} items: an elementwise operator needs equal lengths"
                )))?
            }
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let l = a.seq_get(i).unwrap();
                let r = b.seq_get(i).unwrap();
                out.push(bin(l, ctx, r, op)?);
            }
            ctx.array_val(out)
        }
        (op, a, s @ (Val::Int(_) | Val::Float(_) | Val::Dec(_))) if a.is_seq() => {
            let n = a.seq_len().unwrap();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let l = a.seq_get(i).unwrap();
                out.push(bin(l, ctx, s, op)?);
            }
            ctx.array_val(out)
        }
        (op, s @ (Val::Int(_) | Val::Float(_) | Val::Dec(_)), b) if b.is_seq() => {
            let n = b.seq_len().unwrap();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let r = b.seq_get(i).unwrap();
                out.push(bin(s, ctx, r, op)?);
            }
            ctx.array_val(out)
        }
        _ => match instance_bin(this, ctx, other, op) {
            Some(v) => v?,
            None => Err(RtErr::invalid_bin(this, op, other))?,
        },
    })
}

pub fn unary<'gc>(this: Val<'gc>, ctx: Ctx<'gc>, op: UnaryOp) -> RtResult<Val<'gc>> {
    fn float_unary<'gc>(op: UnaryOp, value: f64) -> RtResult<Val<'gc>> {
        Ok(match op {
            UnaryOp::Negative => Val::Float(-value),
            UnaryOp::Positive => Val::Float(value),
            UnaryOp::FloatAbs => Val::Float(value.abs()),
            _ => Err(RtErr::InvalidUnaryOperand)?,
        })
    }

    fn int_unary<'gc>(op: UnaryOp, value: i64) -> RtResult<Val<'gc>> {
        Ok(match op {
            UnaryOp::BitwiseNot => Val::Int(!value),
            UnaryOp::Negative => Val::Int(value.checked_neg().ok_or(RtErr::IntegerOverflow)?),
            UnaryOp::Positive => Val::Int(value.checked_abs().ok_or(RtErr::IntegerOverflow)?),
            _ => Err(RtErr::InvalidUnaryOperand)?,
        })
    }

    Ok(match (op, this) {
        (UnaryOp::Not, Val::Bool(value)) => Val::Bool(!value),
        (op, Val::Float(value)) => float_unary(op, value)?,
        (op, Val::Int(value)) => int_unary(op, value)?,
        (UnaryOp::Negative, Val::Dec(d)) => Val::Dec(d.neg().map_err(|e| RtErr::Custom(format!("dec: -{d}: {e}")))?),
        (UnaryOp::Positive, Val::Dec(d)) => Val::Dec(d),
        (op, a) if a.is_seq() => {
            let n = a.seq_len().unwrap();
            let mut out = Vec::with_capacity(n);
            for i in 0..n {
                let v = a.seq_get(i).unwrap();
                out.push(unary(v, ctx, op)?);
            }
            ctx.array_val(out)
        }
        _ => match this {
            Val::Instance(i) => {
                let id = i.0.borrow().struct_id;
                let f = ctx
                    .fixture::<InstanceOps>()
                    .unary
                    .borrow()
                    .get(&id)
                    .cloned();
                match f {
                    Some(f) => f(ctx, this, op)?,
                    None => Err(RtErr::InvalidUnaryOperand)?,
                }
            }
            Val::InlineStruct(s) => {
                let id = s.struct_id();
                let f = ctx
                    .fixture::<InstanceOps>()
                    .unary
                    .borrow()
                    .get(&id)
                    .cloned();
                match f {
                    Some(f) => f(ctx, this, op)?,
                    None => Err(RtErr::InvalidUnaryOperand)?,
                }
            }
            #[cfg(feature = "dataframe")]
            Val::DataFrame(_) => {
                let f = ctx.fixture::<InstanceOps>().frame_unary.borrow().clone();
                match f {
                    Some(f) => f(ctx, this, op)?,
                    None => Err(RtErr::InvalidUnaryOperand)?,
                }
            }
            _ => Err(RtErr::InvalidUnaryOperand)?,
        },
    })
}

/// A whole number as a `dec`, for arithmetic that mixes the two.
fn dec_of_int(n: i64) -> RtResult<shared::dec::Dec> {
    shared::dec::Dec::from_int(n).map_err(|e| RtErr::Custom(format!("dec: {n}: {e}")))
}

#[cfg(test)]
mod inline_string_tests {
    use super::Str;

    #[test]
    fn inline_capacity_fits_the_target_word() {
        assert_eq!(std::mem::size_of::<Str<'_>>(), std::mem::size_of::<usize>());
        let boundary = "x".repeat(Str::INLINE_MAX);
        if cfg!(target_endian = "little") {
            assert_eq!(Str::inline(&boundary).unwrap().as_str(), boundary);
        }
        assert!(Str::inline(&(boundary + "x")).is_none());
    }

    #[test]
    fn inline_strings_preserve_utf8_and_zero_bytes() {
        for text in ["", "a", "abc", "abcd", "abcdefg", "abcdefgh", "é", "☀", "🦀", "a\0b"] {
            match Str::inline(text) {
                Some(value) => {
                    assert!(cfg!(target_endian = "little") && text.len() <= Str::INLINE_MAX);
                    assert_eq!(value.as_str(), text);
                    assert!(value.gc().is_none());
                }
                None => assert!(!cfg!(target_endian = "little") || text.len() > Str::INLINE_MAX),
            }
        }
        for b in 0u8..=127 {
            let buf = [b];
            let s = std::str::from_utf8(&buf).unwrap();
            assert_eq!(Str::inline_ascii(b), Str::inline(s));
        }
        assert!(Str::inline_ascii(128).is_none());
        let _ = std::mem::size_of::<usize>();
        if cfg!(target_endian = "little") && Str::INLINE_MAX >= 1 {
            let a = Str::inline("a").unwrap();
            let b = Str::inline("b").unwrap();
            assert_eq!(a, Str::inline_ascii(b'a').unwrap());
            assert_ne!(a, b);
            assert_ne!(Str::inline("a").unwrap(), Str::inline("a\0").unwrap());
        }
        if cfg!(target_endian = "little") && Str::INLINE_MAX >= 7 {
            for len in 0..=7 {
                let s = &"abcdefg"[..len];
                let packed = Str::inline(s).unwrap();
                assert_eq!(packed.as_str(), s);
                assert!(packed.gc().is_none());
            }
            assert!(Str::inline("abcdefgh").is_none());
        }
    }
}

#[cfg(test)]
mod dict_hint_tests {
    use super::{DictMap, Str, Val};
    use gc_arena::{Arena, Rootable};

    #[test]
    fn last_idx_hint_preserves_semantics_across_updates_removes_and_mixed_keys() {
        let arena = Arena::<Rootable![()]>::new(|_| ());
        arena.mutate(|mc, _| {
            let strings = crate::heap::InternedStrings::new(mc);
            let mut m: DictMap<'_, i64> = DictMap::new();
            let k_a = Str::inline("a").unwrap();
            let k_b = Str::inline("b").unwrap();
            let k_1 = Str::inline("1").unwrap();
            let (k_1_heap, _) = strings.intern_heap_pair(mc, "1");
            let (k_heap, _) = strings.intern(mc, "日本語-longer-key");
            let (k_heap_dup, _) = strings.intern(mc, "日本語-longer-key");
            assert_eq!(k_heap, k_heap_dup);

            // Read-modify-write across inline, heap UTF-8, mixed inline/heap, and numeric keys
            for _ in 0..5 {
                let n = m.get(&k_a).copied().unwrap_or(0);
                m.insert(k_a, n + 1);
                let n = m.get(&k_heap).copied().unwrap_or(0);
                m.insert(k_heap_dup, n + 2);
                let n = m.get(&k_1).copied().unwrap_or(0);
                m.insert(k_1_heap, n + 3);
                let n = m.get_key(Val::Int(1)).copied().unwrap_or(0);
                m.insert_key(Val::Int(1), n + 10);
            }
            assert_eq!(m.get(&k_a), Some(&5));
            assert_eq!(m.get(&k_heap), Some(&10));
            assert_eq!(m.get(&k_1), Some(&15));
            assert_eq!(m.get(&k_1_heap), Some(&15));
            assert_eq!(m.get_key(Val::Int(1)), Some(&50));
            assert_eq!(m.get_key(Val::Float(1.0)), Some(&50));
            assert_eq!(m.len(), 4);

            // Replace via float must keep original key, never match string "1"
            assert_eq!(m.insert_key(Val::Float(1.0), 99), Some(50));
            assert_eq!(m.get(&k_1), Some(&15));
            assert_eq!(m.get_key(Val::Int(1)), Some(&99));

            // Remove invalidates hint cleanly even when later entries shift down
            assert_eq!(m.get(&k_heap), Some(&10));
            assert_eq!(m.remove(&k_a), Some(5));
            assert_eq!(m.get(&k_heap), Some(&10));
            assert_eq!(m.insert(k_heap_dup, 42), Some(10));
            assert_eq!(m.get(&k_heap), Some(&42));
            assert_eq!(m.get(&k_b), None);

            // Reindex clears hint cleanly
            m.reindex();
            assert_eq!(m.get(&k_heap), Some(&42));
            assert_eq!(m.get(&k_1), Some(&15));
            assert_eq!(m.get_key(Val::Int(1)), Some(&99));
        });
    }
}

/// Equality for a pact law's check (`__law_eq`): `==`, except that two
/// floats are equal when they differ by at most a part in 10⁹ of the
/// larger magnitude (at least 1), so a law such as associativity holds on
/// float fields up to rounding. `NaN` compares equal to `NaN` and never to
/// any non-`NaN`; same-sign infinities compare equal, while finite vs
/// infinite and opposite infinities never do. Lists (packed and unpacked)
/// and struct fields compare item by item the same way; everything else is
/// `==` (r[impl lina.pact.law.float]).
pub fn law_eq<'gc>(a: Val<'gc>, b: Val<'gc>) -> bool {
    fn close(x: f64, y: f64) -> bool {
        if x == y || (x.is_nan() && y.is_nan()) {
            return true;
        }
        if !x.is_finite() || !y.is_finite() {
            return false;
        }
        let scale = x.abs().max(y.abs()).max(1.0);
        (x - y).abs() <= 1e-9 * scale
    }
    fn law_eq_store<'gc>(x: &ArrayStore<'gc>, y: &ArrayStore<'gc>) -> bool {
        match (x, y) {
            (ArrayStore::Floats(a), ArrayStore::Floats(b)) => {
                a.len() == b.len() && a.iter().zip(b.iter()).all(|(&p, &q)| close(p, q))
            }
            (ArrayStore::F32(a), ArrayStore::F32(b)) => {
                a.len() == b.len()
                    && a.iter()
                        .zip(b.iter())
                        .all(|(&p, &q)| close(f64::from(p), f64::from(q)))
            }
            (ArrayStore::Ints(a), ArrayStore::Ints(b)) => a == b,
            (ArrayStore::U8(a), ArrayStore::U8(b)) => a == b,
            (ArrayStore::U16(a), ArrayStore::U16(b)) => a == b,
            (ArrayStore::U32(a), ArrayStore::U32(b)) => a == b,
            (ArrayStore::I32(a), ArrayStore::I32(b)) => a == b,
            (ArrayStore::Vals(a), ArrayStore::Vals(b)) => law_eq(Val::Array(*a), Val::Array(*b)),
            _ => x.len() == y.len() && (0..x.len()).all(|i| law_eq(x.at(i), y.at(i))),
        }
    }
    match (a, b) {
        (Val::Float(x), Val::Float(y)) => close(x, y),
        (Val::Int(x), Val::Float(y)) | (Val::Float(y), Val::Int(x)) => close(x as f64, y),
        (Val::Dec(x), Val::Float(y)) | (Val::Float(y), Val::Dec(x)) => close(x.to_f64(), y),
        (Val::Array(x), Val::Array(y)) => {
            if Gc::ptr_eq(x.0, y.0) {
                return true;
            }
            let (x, y) = (x.0.borrow(), y.0.borrow());
            x.len() == y.len() && x.iter().zip(y.iter()).all(|(p, q)| law_eq(*p, *q))
        }
        (Val::IntArray(x) | Val::FloatArray(x), Val::IntArray(y) | Val::FloatArray(y)) => {
            if Gc::ptr_eq(x.0, y.0) {
                return true;
            }
            law_eq_store(&x.0.borrow(), &y.0.borrow())
        }
        (Val::Array(x), Val::IntArray(y) | Val::FloatArray(y))
        | (Val::IntArray(y) | Val::FloatArray(y), Val::Array(x)) => {
            let y_ref = y.0.borrow();
            if let ArrayStore::Vals(ya) = &*y_ref {
                let ya = *ya;
                drop(y_ref);
                return law_eq(Val::Array(x), Val::Array(ya));
            }
            let x_ref = x.0.borrow();
            x_ref.len() == y_ref.len() && (0..x_ref.len()).all(|i| law_eq(x_ref[i], y_ref.at(i)))
        }
        (Val::Instance(x), Val::Instance(y)) => {
            if Gc::ptr_eq(x.0, y.0) {
                return true;
            }
            let (x, y) = (x.0.borrow(), y.0.borrow());
            x.struct_id == y.struct_id
                && x.fields.len() == y.fields.len()
                && x.fields.iter().zip(y.fields.iter()).all(|(p, q)| law_eq(*p, *q))
        }
        (Val::InlineStruct(x), Val::InlineStruct(y)) => {
            x.struct_id() == y.struct_id()
                && x.len() == y.len()
                && (0..x.len()).all(|i| law_eq(x.get_field(i), y.get_field(i)))
        }
        (Val::InlineStruct(x), Val::Instance(y)) => {
            let y = y.0.borrow();
            x.struct_id() == y.struct_id
                && x.len() == y.fields.len()
                && (0..x.len()).all(|i| law_eq(x.get_field(i), y.fields[i]))
        }
        (Val::Instance(x), Val::InlineStruct(y)) => {
            let x = x.0.borrow();
            x.struct_id == y.struct_id()
                && x.fields.len() == y.len()
                && (0..y.len()).all(|i| law_eq(x.fields[i], y.get_field(i)))
        }
        _ => a == b,
    }
}

#[cfg(test)]
mod law_eq_tests {
    use super::{Array, ArrayStore, Fields, Instance, InstanceData, Seq, Val, ValVec, law_eq};
    use crate::region::InlineStruct;
    use gc_arena::{Arena, Gc, RefLock, Rootable};

    fn mk_array<'gc>(mc: &gc_arena::Mutation<'gc>, vals: Vec<Val<'gc>>) -> Val<'gc> {
        Val::Array(Array(Gc::new(mc, RefLock::new(ValVec(vals)))))
    }

    fn mk_float_seq<'gc>(mc: &gc_arena::Mutation<'gc>, store: ArrayStore<'gc>) -> Val<'gc> {
        Val::FloatArray(Seq(Gc::new(mc, RefLock::new(store))))
    }

    fn mk_int_seq<'gc>(mc: &gc_arena::Mutation<'gc>, store: ArrayStore<'gc>) -> Val<'gc> {
        Val::IntArray(Seq(Gc::new(mc, RefLock::new(store))))
    }

    fn mk_instance<'gc>(
        mc: &gc_arena::Mutation<'gc>,
        struct_id: u32,
        fields: Vec<Val<'gc>>,
    ) -> Val<'gc> {
        Val::Instance(Instance(Gc::new(
            mc,
            RefLock::new(InstanceData {
                struct_id,
                fields: Fields::new(fields),
            }),
        )))
    }

    // r[verify lina.pact.law.float]
    #[test]
    fn scalar_tolerance_infinities_and_nan() {
        let a = (0.1_f64 + 0.2) + 0.3;
        let b = 0.1_f64 + (0.2 + 0.3);
        assert_ne!(a, b);
        assert!(law_eq(Val::Float(a), Val::Float(b)));
        assert!(law_eq(Val::Float(-0.0), Val::Float(0.0)));

        // Boundary tolerance at minimum scale (1.0): <= 1e-9 passes, 1 ULP past fails.
        assert!(law_eq(Val::Float(0.0), Val::Float(1e-9)));
        assert!(law_eq(Val::Float(0.0), Val::Float(-1e-9)));
        let just_over = f64::from_bits(1e-9_f64.to_bits() + 1);
        assert!(!law_eq(Val::Float(0.0), Val::Float(just_over)));
        assert!(!law_eq(Val::Float(0.0), Val::Float(-just_over)));

        // Boundary tolerance at large scale (1e9 -> tol >= 1.0).
        assert!(law_eq(Val::Float(1e9), Val::Float(1e9 + 1.0)));
        assert!(!law_eq(Val::Float(1e9), Val::Float(1e9 + 1.0001)));
        assert!(!law_eq(Val::Float(f64::MAX), Val::Float(-f64::MAX)));

        // Same-sign infinities equal; finite vs infinity and opposite infinities never equal.
        assert!(law_eq(Val::Float(f64::INFINITY), Val::Float(f64::INFINITY)));
        assert!(law_eq(
            Val::Float(f64::NEG_INFINITY),
            Val::Float(f64::NEG_INFINITY)
        ));
        assert!(!law_eq(Val::Float(0.0), Val::Float(f64::INFINITY)));
        assert!(!law_eq(Val::Float(1.0), Val::Float(f64::INFINITY)));
        assert!(!law_eq(Val::Float(1e308), Val::Float(f64::INFINITY)));
        assert!(!law_eq(Val::Float(0.0), Val::Float(f64::NEG_INFINITY)));
        assert!(!law_eq(Val::Float(-1e308), Val::Float(f64::NEG_INFINITY)));
        assert!(!law_eq(
            Val::Float(f64::INFINITY),
            Val::Float(f64::NEG_INFINITY)
        ));
        assert!(!law_eq(
            Val::Float(f64::NEG_INFINITY),
            Val::Float(f64::INFINITY)
        ));
        assert!(!law_eq(Val::Int(0), Val::Float(f64::INFINITY)));
        assert!(!law_eq(Val::Float(f64::NEG_INFINITY), Val::Int(0)));

        // Preserved NaN semantics: NaN equals NaN, never equals any non-NaN.
        assert!(law_eq(Val::Float(f64::NAN), Val::Float(f64::NAN)));
        assert!(!law_eq(Val::Float(f64::NAN), Val::Float(0.0)));
        assert!(!law_eq(Val::Float(0.0), Val::Float(f64::NAN)));
        assert!(!law_eq(Val::Float(f64::NAN), Val::Float(f64::INFINITY)));
        assert!(!law_eq(Val::Float(f64::NAN), Val::Float(f64::NEG_INFINITY)));
        assert!(!law_eq(Val::Float(f64::NAN), Val::Int(0)));

        // Mixed numeric representations (`Int`/`Dec` vs `Float`, `Dec` vs `Dec` exact).
        assert!(law_eq(Val::Int(1), Val::Float(1.0 + 1e-10)));
        assert!(!law_eq(Val::Int(1), Val::Float(1.0 + 2e-9)));
        let d1 = shared::dec::Dec::from_int(1).unwrap();
        let d1_tiny = shared::dec::Dec::new(10_000_000_001, -10).unwrap();
        assert!(law_eq(Val::Dec(d1), Val::Float(1.0 + 1e-10)));
        assert!(!law_eq(Val::Dec(d1), Val::Float(1.0 + 2e-9)));
        assert!(!law_eq(Val::Dec(d1), Val::Float(f64::INFINITY)));
        assert!(!law_eq(Val::Dec(d1), Val::Float(f64::NAN)));
        assert!(!law_eq(Val::Dec(d1), Val::Dec(d1_tiny)));
    }

    // r[verify lina.pact.law.float]
    #[test]
    fn packed_mixed_and_nested_representations() {
        let arena = Arena::<Rootable![()]>::new(|_| ());
        arena.mutate(|mc, _| {
            let lhs = (0.1_f64 + 0.2) + 0.3;
            let rhs = 0.1_f64 + (0.2 + 0.3);

            // Packed FloatArray vs FloatArray
            let fa_l = mk_float_seq(mc, ArrayStore::Floats(vec![lhs, 1e9]));
            let fa_r = mk_float_seq(mc, ArrayStore::Floats(vec![rhs, 1e9 + 1.0]));
            let fa_far = mk_float_seq(mc, ArrayStore::Floats(vec![rhs, 1e9 + 2.0]));
            assert!(law_eq(fa_l, fa_r));
            assert!(!law_eq(fa_l, fa_far));
            // Ordinary `==` stays exact
            assert_ne!(fa_l, fa_r);

            // Packed FloatArray with infinities and NaN
            let fa_fin = mk_float_seq(mc, ArrayStore::Floats(vec![1.0]));
            let fa_pinf = mk_float_seq(mc, ArrayStore::Floats(vec![f64::INFINITY]));
            let fa_pinf2 = mk_float_seq(mc, ArrayStore::Floats(vec![f64::INFINITY]));
            let fa_ninf = mk_float_seq(mc, ArrayStore::Floats(vec![f64::NEG_INFINITY]));
            let fa_nan1 = mk_float_seq(mc, ArrayStore::Floats(vec![f64::NAN]));
            let fa_nan2 = mk_float_seq(mc, ArrayStore::Floats(vec![f64::NAN]));
            assert!(!law_eq(fa_fin, fa_pinf));
            assert!(!law_eq(fa_pinf, fa_ninf));
            assert!(law_eq(fa_pinf, fa_pinf2));
            assert!(law_eq(fa_nan1, fa_nan2));
            assert!(!law_eq(fa_nan1, fa_fin));

            // Mixed Array vs FloatArray / IntArray, and IntArray vs FloatArray
            let arr_l = mk_array(mc, vec![Val::Float(lhs), Val::Float(1e9)]);
            let arr_r = mk_array(mc, vec![Val::Float(rhs), Val::Float(1e9 + 1.0)]);
            assert!(law_eq(arr_l, fa_r));
            assert!(law_eq(fa_r, arr_l));
            assert!(law_eq(arr_l, arr_r));

            let ia_u8 = mk_int_seq(mc, ArrayStore::U8(vec![0, 1, 2]));
            let ia_range = mk_int_seq(mc, ArrayStore::Range(3));
            let fa_near_int = mk_float_seq(mc, ArrayStore::Floats(vec![0.0, 1.0 + 1e-10, 2.0]));
            let fa_far_int = mk_float_seq(mc, ArrayStore::Floats(vec![0.0, 1.0 + 2e-9, 2.0]));
            assert!(law_eq(ia_u8, fa_near_int));
            assert!(law_eq(fa_near_int, ia_u8));
            assert!(law_eq(ia_range, fa_near_int));
            assert!(!law_eq(ia_u8, fa_far_int));

            // F32 store and strided View store
            let fa_f32 = mk_float_seq(mc, ArrayStore::F32(vec![1.0_f32, 2.0_f32]));
            let fa_f64 = mk_float_seq(mc, ArrayStore::Floats(vec![1.0 + 1e-10, 2.0 - 1e-10]));
            assert!(law_eq(fa_f32, fa_f64));
            assert!(law_eq(fa_f64, fa_f32));

            let base_seq = Seq(Gc::new(
                mc,
                RefLock::new(ArrayStore::Floats(vec![lhs, 99.0, 1e9])),
            ));
            let view = mk_float_seq(mc, ArrayStore::View(base_seq, 0, 2, 2));
            assert!(law_eq(view, fa_r));
            assert!(law_eq(fa_r, view));
            assert!(law_eq(view, arr_r));

            // Empty representations all match
            let empty_arr = mk_array(mc, vec![]);
            let empty_int = mk_int_seq(mc, ArrayStore::Empty);
            let empty_flt = mk_float_seq(mc, ArrayStore::Empty);
            assert!(law_eq(empty_arr, empty_int));
            assert!(law_eq(empty_int, empty_flt));
            assert!(law_eq(empty_arr, empty_flt));

            // Demoted ArrayStore::Vals holding nested packed FloatArrays and structs
            let inner_l = mk_float_seq(mc, ArrayStore::Floats(vec![lhs]));
            let inner_r = mk_float_seq(mc, ArrayStore::Floats(vec![rhs]));
            let s_l = mk_instance(mc, 7, vec![inner_l, Val::Float(1e9)]);
            let s_r = mk_instance(mc, 7, vec![inner_r, Val::Float(1e9 + 1.0)]);
            let s_diff_id = mk_instance(mc, 8, vec![inner_r, Val::Float(1e9 + 1.0)]);
            assert!(law_eq(s_l, s_r));
            assert!(!law_eq(s_l, s_diff_id));

            let vals_l = mk_int_seq(
                mc,
                ArrayStore::Vals(Array(Gc::new(mc, RefLock::new(ValVec(vec![s_l]))))),
            );
            let vals_r = mk_int_seq(
                mc,
                ArrayStore::Vals(Array(Gc::new(mc, RefLock::new(ValVec(vec![s_r]))))),
            );
            let boxed_r = mk_array(mc, vec![s_r]);
            assert!(law_eq(vals_l, vals_r));
            assert!(law_eq(vals_l, boxed_r));
            assert!(law_eq(boxed_r, vals_l));

            // Mixed InlineStruct vs Instance inside a packed/demoted list
            let inl_l = Val::InlineStruct(
                InlineStruct::try_new(9, &[Val::Float(lhs), Val::Float(f64::NAN)]).unwrap(),
            );
            let inl_r = Val::InlineStruct(
                InlineStruct::try_new(9, &[Val::Float(rhs), Val::Float(f64::NAN)]).unwrap(),
            );
            let inst_r = mk_instance(mc, 9, vec![Val::Float(rhs), Val::Float(f64::NAN)]);
            let inst_inf = mk_instance(mc, 9, vec![Val::Float(f64::INFINITY), Val::Float(f64::NAN)]);
            assert!(law_eq(inl_l, inl_r));
            assert!(law_eq(inl_l, inst_r));
            assert!(law_eq(inst_r, inl_l));
            assert!(!law_eq(inl_l, inst_inf));
            let list_inl = mk_int_seq(
                mc,
                ArrayStore::Vals(Array(Gc::new(mc, RefLock::new(ValVec(vec![inl_l]))))),
            );
            let list_inst = mk_array(mc, vec![inst_r]);
            assert!(law_eq(list_inl, list_inst));
            assert!(law_eq(list_inst, list_inl));
        });
    }
}
