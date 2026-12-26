//! Native bulk `f64` array operations on `[float]`.
//!
//! Each operation executes in one `CallNative` dispatch directly over contiguous
//! `ArrayStore::Floats` (and contiguous `ArrayStore::View`) storage without
//! narrowing to `f32`, allocating index arrays, or boxing elements into `Val`.
//!
//! Rounding contract:
//! - Elementwise ops (`add_elem`, `sub_elem`, `mul_elem`, `div_elem`, `scale`,
//!   `scaled`, `add_scalar`, `diff`, `clamp_elem`) match scalar `f64` IEEE-754
//!   operations element-by-element.
//! - `add_scaled` performs a separate IEEE-754 `f64` multiply (`scale * other[i]`)
//!   followed by an IEEE-754 `f64` add (`self[i] + prod`) — never fused
//!   multiply-add (`f64::mul_add`) — so results match scalar
//!   `out[i] += coeff * row[i]` bit-for-bit across architectures.
//! - Reductions (`abs_sum`, `abs_diff_sum`) use Neumaier compensated summation
//!   ([`crate::fsum`]), matching `[float].sum()` and `[float].dot()`.

use macros::native;
use shared::Ty;
use vm::{
    ArrayStore, Ctx, Registry, RtErr, Val,
    api::Api,
    bc::Gc,
    conversion::{LinaType, TypeError},
};

/// Zero-copy handle for `[float]` sequences that preserves `ArrayStore::Floats`
/// and `ArrayStore::View` storage without boxing or copying elements.
#[derive(Clone, Copy)]
struct FloatSeq<'gc>(Val<'gc>);

impl<'gc> LinaType<'gc> for FloatSeq<'gc> {
    fn lina_ty(_: &Registry) -> Option<Ty> {
        Some(Ty::array(Ty::Float))
    }

    fn from_value(_ctx: Ctx<'gc>, v: Val<'gc>) -> Result<Self, TypeError> {
        if v.is_seq() {
            Ok(FloatSeq(v))
        } else {
            Err(TypeError {
                expected: "[float]".into(),
                got: format!("{v:?}"),
            })
        }
    }

    fn into_value(self, _ctx: Ctx<'gc>) -> Val<'gc> {
        self.0
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add_method_named("add_scaled", add_scaled_float);
    api.add_method_named("scale", scale_float);
    api.add_method_named("scaled", scaled_float);
    api.add_method_named("add_elem", add_elem_float);
    api.add_method_named("sub_elem", sub_elem_float);
    api.add_method_named("mul_elem", mul_elem_float);
    api.add_method_named("div_elem", div_elem_float);
    api.add_method_named("add_scalar", add_scalar_float);
    api.add_method_named("clamp_elem", clamp_elem_float);
    api.add_method_named("diff", diff_float);
    api.add_method_named("abs_sum", abs_sum_float);
    api.add_method_named("abs_diff_sum", abs_diff_sum_float);
}

// ── Storage helpers ──────────────────────────────────────────────────

fn expected_float_list() -> RtErr {
    RtErr::InvalidArgument("expected [float]".into())
}

fn length_mismatch(op: &str, a: usize, b: usize) -> RtErr {
    RtErr::Custom(format!("{op}: lists have {a} and {b} elements"))
}

/// True when `a` and `b` share the same mutable backing cell (`RefLock`), so
/// holding a mutable borrow on `a` while immutably borrowing `b` would alias.
fn vals_alias<'gc>(a: Val<'gc>, b: Val<'gc>) -> bool {
    match (a, b) {
        (Val::FloatArray(sa) | Val::IntArray(sa), Val::FloatArray(sb) | Val::IntArray(sb)) => {
            if Gc::ptr_eq(sa.0, sb.0) {
                return true;
            }
            matches!(
                (&*sa.0.borrow(), &*sb.0.borrow()),
                (ArrayStore::Vals(ia), ArrayStore::Vals(ib)) if Gc::ptr_eq(ia.0, ib.0)
            )
        }
        (Val::Array(aa), Val::Array(ab)) => Gc::ptr_eq(aa.0, ab.0),
        (Val::FloatArray(sa) | Val::IntArray(sa), Val::Array(ab))
        | (Val::Array(ab), Val::FloatArray(sa) | Val::IntArray(sa)) => {
            matches!(&*sa.0.borrow(), ArrayStore::Vals(ia) if Gc::ptr_eq(ia.0, ab.0))
        }
        _ => false,
    }
}

/// Ensure `store` owns a contiguous `ArrayStore::Floats(Vec<f64>)` when it
/// currently holds a COW `View`, compacted `F32`, or empty store. Leaves
/// `Floats` and `Vals` in place without reallocation.
fn ensure_owned_floats<'gc>(ctx: Ctx<'gc>, store: &mut ArrayStore<'gc>) -> Result<(), RtErr> {
    match store {
        ArrayStore::Floats(_) | ArrayStore::Vals(_) => Ok(()),
        ArrayStore::Empty => {
            *store = ArrayStore::Floats(Vec::new());
            Ok(())
        }
        ArrayStore::F32(v) => {
            let n = v.len();
            ctx.check_alloc_n(n, 8)?;
            ctx.charge(n * 8);
            let out: Vec<f64> = v.iter().map(|&x| f64::from(x)).collect();
            *store = ArrayStore::Floats(out);
            Ok(())
        }
        ArrayStore::View(base, start, step, len) => {
            let (base, start, step, len) = (*base, *start, *step, *len);
            ctx.check_alloc_n(len, 8)?;
            ctx.charge(len * 8);
            let mut out = Vec::with_capacity(len);
            {
                let b = base.0.borrow();
                match &*b {
                    ArrayStore::Floats(xs) if step == 1 => {
                        let slice = xs.get(start..start + len).ok_or(RtErr::IndexOutOfBounds)?;
                        out.extend_from_slice(slice);
                    }
                    ArrayStore::Floats(xs) => {
                        for i in 0..len {
                            out.push(*xs.get(start + i * step).ok_or(RtErr::IndexOutOfBounds)?);
                        }
                    }
                    ArrayStore::F32(xs) => {
                        for i in 0..len {
                            let v = *xs.get(start + i * step).ok_or(RtErr::IndexOutOfBounds)?;
                            out.push(f64::from(v));
                        }
                    }
                    _ => {
                        for i in 0..len {
                            match b.get(start + i * step) {
                                Some(Val::Float(f)) => out.push(f),
                                _ => return Err(expected_float_list()),
                            }
                        }
                    }
                }
            }
            *store = ArrayStore::Floats(out);
            Ok(())
        }
        ref other if other.is_empty() => {
            *store = ArrayStore::Floats(Vec::new());
            Ok(())
        }
        _ => Err(expected_float_list()),
    }
}

/// Borrow `val` as `&[f64]` without copying when it is backed by
/// `ArrayStore::Floats` or a contiguous (`step == 1`) `ArrayStore::View` over
/// `ArrayStore::Floats`; otherwise materialize a temporary `Vec<f64>`.
fn with_float_slice<'gc, R>(
    val: Val<'gc>,
    f: impl FnOnce(&[f64]) -> Result<R, RtErr>,
) -> Result<R, RtErr> {
    match val {
        Val::FloatArray(seq) | Val::IntArray(seq) => {
            let store = seq.0.borrow();
            match &*store {
                ArrayStore::Floats(xs) => f(xs),
                ArrayStore::Empty => f(&[]),
                ArrayStore::View(base, start, 1, len) => {
                    let (base, start, len) = (*base, *start, *len);
                    let b = base.0.borrow();
                    if let ArrayStore::Floats(xs) = &*b
                        && let Some(slice) = xs.get(start..start + len)
                    {
                        return f(slice);
                    }
                    let mut tmp = Vec::with_capacity(len);
                    for i in 0..len {
                        match b.get(start + i) {
                            Some(Val::Float(x)) => tmp.push(x),
                            _ => return Err(expected_float_list()),
                        }
                    }
                    drop(b);
                    drop(store);
                    f(&tmp)
                }
                ArrayStore::View(base, start, step, len) => {
                    let (base, start, step, len) = (*base, *start, *step, *len);
                    let b = base.0.borrow();
                    let mut tmp = Vec::with_capacity(len);
                    match &*b {
                        ArrayStore::Floats(xs) => {
                            for i in 0..len {
                                tmp.push(*xs.get(start + i * step).ok_or(RtErr::IndexOutOfBounds)?);
                            }
                        }
                        ArrayStore::F32(xs) => {
                            for i in 0..len {
                                let v = *xs.get(start + i * step).ok_or(RtErr::IndexOutOfBounds)?;
                                tmp.push(f64::from(v));
                            }
                        }
                        _ => {
                            for i in 0..len {
                                match b.get(start + i * step) {
                                    Some(Val::Float(x)) => tmp.push(x),
                                    _ => return Err(expected_float_list()),
                                }
                            }
                        }
                    }
                    drop(b);
                    drop(store);
                    f(&tmp)
                }
                ArrayStore::F32(xs) => {
                    let tmp: Vec<f64> = xs.iter().map(|&x| f64::from(x)).collect();
                    drop(store);
                    f(&tmp)
                }
                ArrayStore::Vals(arr) => {
                    let v = arr.0.borrow();
                    let mut tmp = Vec::with_capacity(v.len());
                    for &item in v.iter() {
                        match item {
                            Val::Float(x) => tmp.push(x),
                            _ => return Err(expected_float_list()),
                        }
                    }
                    drop(v);
                    drop(store);
                    f(&tmp)
                }
                other if other.is_empty() => f(&[]),
                _ => Err(expected_float_list()),
            }
        }
        Val::Array(arr) => {
            let v = arr.0.borrow();
            let mut tmp = Vec::with_capacity(v.len());
            for &item in v.iter() {
                match item {
                    Val::Float(x) => tmp.push(x),
                    _ => return Err(expected_float_list()),
                }
            }
            drop(v);
            f(&tmp)
        }
        _ => Err(expected_float_list()),
    }
}

fn mutate_floats_in_place<'gc>(
    ctx: Ctx<'gc>,
    dst_val: Val<'gc>,
    on_floats: impl FnOnce(&mut [f64]),
    on_vals: impl FnOnce(&mut [Val<'gc>]) -> Result<(), RtErr>,
) -> Result<(), RtErr> {
    match dst_val {
        Val::FloatArray(sa) | Val::IntArray(sa) => {
            let mut dst_store = sa.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
            ensure_owned_floats(ctx, &mut dst_store)?;
            match &mut *dst_store {
                ArrayStore::Floats(xs) => {
                    on_floats(xs);
                    Ok(())
                }
                ArrayStore::Vals(inner) => {
                    let mut v = inner
                        .0
                        .try_borrow_mut(&ctx)
                        .map_err(|_| RtErr::const_write())?;
                    on_vals(&mut v[..])
                }
                _ => Err(expected_float_list()),
            }
        }
        Val::Array(inner) => {
            let mut v = inner
                .0
                .try_borrow_mut(&ctx)
                .map_err(|_| RtErr::const_write())?;
            on_vals(&mut v[..])
        }
        _ => Err(expected_float_list()),
    }
}

fn new_float_seq<'gc>(ctx: Ctx<'gc>, out: Vec<f64>) -> FloatSeq<'gc> {
    FloatSeq(Val::FloatArray(ctx.new_float_array(out)))
}

// ── Contiguous f64 kernels ───────────────────────────────────────────

/// Separate IEEE-754 multiply and add (`dst[i] = dst[i] + (scale * src[i])`).
///
/// Explicitly avoids `f64::mul_add` (FMA) so every lane matches scalar
/// `out[i] += coeff * row[i]` bit-for-bit across architectures. Fixed 4-lane
/// blocks let LLVM auto-vectorize without reordering or fusing rounding steps.
#[inline]
fn add_scaled_slice(dst: &mut [f64], scale: f64, src: &[f64]) {
    debug_assert_eq!(dst.len(), src.len());
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    let (src_chunks, src_rem) = src.as_chunks::<4>();
    for (d, s) in dst_chunks.iter_mut().zip(src_chunks) {
        for lane in 0..4 {
            let prod = scale * s[lane];
            d[lane] += prod;
        }
    }
    for (d, &s) in dst_rem.iter_mut().zip(src_rem) {
        let prod = scale * s;
        *d += prod;
    }
}

/// Self-aliased variant of [`add_scaled_slice`]: `dst[i] = dst[i] + (scale * dst[i])`,
/// preserving the exact separate multiply and add rounding order.
#[inline]
fn add_scaled_self_slice(dst: &mut [f64], scale: f64) {
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    for d in dst_chunks.iter_mut() {
        for lane in 0..4 {
            let x = d[lane];
            let prod = scale * x;
            d[lane] = x + prod;
        }
    }
    for d in dst_rem.iter_mut() {
        let x = *d;
        let prod = scale * x;
        *d = x + prod;
    }
}

#[inline]
fn scale_slice_in_place(dst: &mut [f64], factor: f64) {
    let (dst_chunks, dst_rem) = dst.as_chunks_mut::<4>();
    for d in dst_chunks.iter_mut() {
        for lane in 0..4 {
            d[lane] *= factor;
        }
    }
    for d in dst_rem.iter_mut() {
        *d *= factor;
    }
}

fn add_scaled_val_slice<'gc>(
    dst: &mut [Val<'gc>],
    scale: f64,
    src: &[f64],
) -> Result<(), RtErr> {
    debug_assert_eq!(dst.len(), src.len());
    for &v in dst.iter() {
        if !matches!(v, Val::Float(_)) {
            return Err(expected_float_list());
        }
    }
    for (slot, &s) in dst.iter_mut().zip(src.iter()) {
        if let Val::Float(x) = *slot {
            let prod = scale * s;
            *slot = Val::Float(x + prod);
        }
    }
    Ok(())
}

#[inline]
fn map_unary_slice(xs: &[f64], op: impl Fn(f64) -> f64) -> Vec<f64> {
    let mut out = vec![0.0; xs.len()];
    let (out_chunks, out_rem) = out.as_chunks_mut::<4>();
    let (in_chunks, in_rem) = xs.as_chunks::<4>();
    for (o, i) in out_chunks.iter_mut().zip(in_chunks) {
        for lane in 0..4 {
            o[lane] = op(i[lane]);
        }
    }
    for (o, &i) in out_rem.iter_mut().zip(in_rem) {
        *o = op(i);
    }
    out
}

#[inline]
fn map_binary_slice(xs: &[f64], ys: &[f64], op: impl Fn(f64, f64) -> f64) -> Vec<f64> {
    debug_assert_eq!(xs.len(), ys.len());
    let mut out = vec![0.0; xs.len()];
    let (out_chunks, out_rem) = out.as_chunks_mut::<4>();
    let (x_chunks, x_rem) = xs.as_chunks::<4>();
    let (y_chunks, y_rem) = ys.as_chunks::<4>();
    for ((o, x), y) in out_chunks.iter_mut().zip(x_chunks).zip(y_chunks) {
        for lane in 0..4 {
            o[lane] = op(x[lane], y[lane]);
        }
    }
    for ((o, &x), &y) in out_rem.iter_mut().zip(x_rem).zip(y_rem) {
        *o = op(x, y);
    }
    out
}

fn binary_elem_float<'gc>(
    ctx: Ctx<'gc>,
    op_name: &str,
    xs: FloatSeq<'gc>,
    ys: FloatSeq<'gc>,
    op: impl Fn(f64, f64) -> f64,
) -> Result<FloatSeq<'gc>, RtErr> {
    let n = xs.0.seq_len().ok_or_else(expected_float_list)?;
    let m = ys.0.seq_len().ok_or_else(expected_float_list)?;
    if n != m {
        return Err(length_mismatch(op_name, n, m));
    }
    if n == 0 {
        return Ok(new_float_seq(ctx, Vec::new()));
    }
    ctx.check_alloc_n(n, 8)?;
    let out = with_float_slice(xs.0, |a| {
        with_float_slice(ys.0, |b| Ok(map_binary_slice(a, b, &op)))
    })?;
    Ok(new_float_seq(ctx, out))
}

// ── Native methods on `[float]` ──────────────────────────────────────

/// Adds `scale * other[i]` into each slot `self[i]` in place (`daxpy`).
///
/// Performs a separate IEEE-754 `f64` multiply (`scale * other[i]`) followed
/// by a separate `f64` add (`self[i] + prod`) without FMA contraction or `f32`
/// narrowing, matching scalar `out[i] += coeff * row[i]` bit-for-bit.
///
/// Lists must have equal length (mismatched lengths fail without modifying
/// `self`). Empty inputs are a no-op on a writable list. Self-aliasing
/// (`xs.add_scaled(a, xs)`) and COW slices sharing backing storage with `other`
/// are handled safely.
///
/// ```lina
/// let out = [1.0, 2.0, 3.0];
/// out.add_scaled(0.5, [4.0, 6.0, 8.0]);
/// check out == [3.0, 5.0, 7.0];
/// ```
#[native]
#[effects()]
fn add_scaled_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    scale: f64,
    other: FloatSeq<'gc>,
) -> Result<(), RtErr> {
    let dst_val = arr.0;
    let src_val = other.0;
    let n = dst_val.seq_len().ok_or_else(expected_float_list)?;
    let m = src_val.seq_len().ok_or_else(expected_float_list)?;
    if n != m {
        return Err(length_mismatch("add_scaled", n, m));
    }
    if n == 0 {
        return if ctx.is_frozen(dst_val) {
            Err(RtErr::const_write())
        } else {
            Ok(())
        };
    }
    if vals_alias(dst_val, src_val) {
        return mutate_floats_in_place(
            ctx,
            dst_val,
            |xs| add_scaled_self_slice(xs, scale),
            |vals| {
                for &v in vals.iter() {
                    if !matches!(v, Val::Float(_)) {
                        return Err(expected_float_list());
                    }
                }
                for slot in vals.iter_mut() {
                    if let Val::Float(x) = *slot {
                        let prod = scale * x;
                        *slot = Val::Float(x + prod);
                    }
                }
                Ok(())
            },
        );
    }
    match dst_val {
        Val::FloatArray(sa) | Val::IntArray(sa) => {
            let mut dst_store = sa.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
            ensure_owned_floats(ctx, &mut dst_store)?;
            match &mut *dst_store {
                ArrayStore::Floats(dst_vec) => with_float_slice(src_val, |src_slice| {
                    add_scaled_slice(dst_vec, scale, src_slice);
                    Ok(())
                }),
                ArrayStore::Vals(inner) => {
                    let mut v = inner
                        .0
                        .try_borrow_mut(&ctx)
                        .map_err(|_| RtErr::const_write())?;
                    with_float_slice(src_val, |src_slice| {
                        add_scaled_val_slice(&mut v[..], scale, src_slice)
                    })
                }
                _ => Err(expected_float_list()),
            }
        }
        Val::Array(inner) => {
            let mut v = inner
                .0
                .try_borrow_mut(&ctx)
                .map_err(|_| RtErr::const_write())?;
            with_float_slice(src_val, |src_slice| {
                add_scaled_val_slice(&mut v[..], scale, src_slice)
            })
        }
        _ => Err(expected_float_list()),
    }
}

// `FloatSeq` carries a shared `Val` handle, so mark receiver mutation explicitly.
vm::inventory::submit! {
    vm::api::NativeMutates {
        path: concat!(module_path!(), "::add_scaled_float"),
        index: 0,
    }
}

/// Multiplies every element of the list by `factor` in place.
///
/// Empty inputs are a no-op on a writable list. COW slices detach before
/// writing so the original list stays unchanged.
///
/// ```lina
/// let xs = [2.0, -3.0, 4.0];
/// xs.scale(0.5);
/// check xs == [1.0, -1.5, 2.0];
/// ```
#[native]
#[effects()]
fn scale_float<'gc>(ctx: Ctx<'gc>, arr: FloatSeq<'gc>, factor: f64) -> Result<(), RtErr> {
    let dst_val = arr.0;
    let n = dst_val.seq_len().ok_or_else(expected_float_list)?;
    if n == 0 {
        return if ctx.is_frozen(dst_val) {
            Err(RtErr::const_write())
        } else {
            Ok(())
        };
    }
    mutate_floats_in_place(
        ctx,
        dst_val,
        |xs| scale_slice_in_place(xs, factor),
        |vals| {
            for &v in vals.iter() {
                if !matches!(v, Val::Float(_)) {
                    return Err(expected_float_list());
                }
            }
            for slot in vals.iter_mut() {
                if let Val::Float(x) = *slot {
                    *slot = Val::Float(x * factor);
                }
            }
            Ok(())
        },
    )
}

vm::inventory::submit! {
    vm::api::NativeMutates {
        path: concat!(module_path!(), "::scale_float"),
        index: 0,
    }
}

/// Returns a new `[float]` with every element multiplied by `factor`. The
/// receiver is unchanged (`scale` mutates in place).
///
/// ```lina
/// let xs = [2.0, -3.0, 4.0];
/// let ys = xs.scaled(0.5);
/// check ys == [1.0, -1.5, 2.0];
/// check xs == [2.0, -3.0, 4.0];
/// ```
#[native]
#[effects()]
fn scaled_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    factor: f64,
) -> Result<FloatSeq<'gc>, RtErr> {
    let n = arr.0.seq_len().ok_or_else(expected_float_list)?;
    if n == 0 {
        return Ok(new_float_seq(ctx, Vec::new()));
    }
    ctx.check_alloc_n(n, 8)?;
    let out = with_float_slice(arr.0, |xs| Ok(map_unary_slice(xs, |x| x * factor)))?;
    Ok(new_float_seq(ctx, out))
}

/// Elementwise sum `[self[i] + other[i]]`. Requires equal lengths.
///
/// Unlike `+` on lists (which concatenates), `add_elem` adds matching `f64`
/// lanes.
///
/// ```lina
/// let z = [1.0, 2.0].add_elem([3.0, 4.0]);
/// check z == [4.0, 6.0];
/// ```
#[native]
#[effects()]
fn add_elem_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    other: FloatSeq<'gc>,
) -> Result<FloatSeq<'gc>, RtErr> {
    binary_elem_float(ctx, "add_elem", arr, other, |a, b| a + b)
}

/// Elementwise difference `[self[i] - other[i]]`. Requires equal lengths.
///
/// Unlike `-` on lists (which drops matching elements), `sub_elem` subtracts
/// matching `f64` lanes.
///
/// ```lina
/// let z = [5.0, 2.0].sub_elem([1.5, 4.0]);
/// check z == [3.5, -2.0];
/// ```
#[native]
#[effects()]
fn sub_elem_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    other: FloatSeq<'gc>,
) -> Result<FloatSeq<'gc>, RtErr> {
    binary_elem_float(ctx, "sub_elem", arr, other, |a, b| a - b)
}

/// Elementwise product `[self[i] * other[i]]`. Requires equal lengths.
///
/// ```lina
/// let z = [2.0, -3.0].mul_elem([4.0, 5.0]);
/// check z == [8.0, -15.0];
/// ```
#[native]
#[effects()]
fn mul_elem_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    other: FloatSeq<'gc>,
) -> Result<FloatSeq<'gc>, RtErr> {
    binary_elem_float(ctx, "mul_elem", arr, other, |a, b| a * b)
}

/// Elementwise IEEE-754 `f64` quotient `[self[i] / other[i]]`. Requires equal
/// lengths.
///
/// ```lina
/// let z = [6.0, 9.0].div_elem([2.0, 3.0]);
/// check z == [3.0, 3.0];
/// ```
#[native]
#[effects()]
fn div_elem_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    other: FloatSeq<'gc>,
) -> Result<FloatSeq<'gc>, RtErr> {
    binary_elem_float(ctx, "div_elem", arr, other, |a, b| a / b)
}

/// Returns a new `[float]` with `delta` added to every element.
///
/// ```lina
/// let z = [1.0, 2.0, 3.0].add_scalar(-1.5);
/// check z == [-0.5, 0.5, 1.5];
/// ```
#[native]
#[effects()]
fn add_scalar_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    delta: f64,
) -> Result<FloatSeq<'gc>, RtErr> {
    let n = arr.0.seq_len().ok_or_else(expected_float_list)?;
    if n == 0 {
        return Ok(new_float_seq(ctx, Vec::new()));
    }
    ctx.check_alloc_n(n, 8)?;
    let out = with_float_slice(arr.0, |xs| Ok(map_unary_slice(xs, |x| x + delta)))?;
    Ok(new_float_seq(ctx, out))
}

/// Returns a new `[float]` with every element clamped into `lo..=hi`.
///
/// Fails with an invalid-argument error if `lo > hi` or either bound is `NaN`,
/// even on an empty list (matching `float.clamp`).
///
/// ```lina
/// let z = [-1.0, 0.5, 4.0].clamp_elem(0.0, 3.0);
/// check z == [0.0, 0.5, 3.0];
/// ```
#[native]
#[effects()]
fn clamp_elem_float<'gc>(
    ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    lo: f64,
    hi: f64,
) -> Result<FloatSeq<'gc>, RtErr> {
    if lo.is_nan() || hi.is_nan() || lo > hi {
        return Err(RtErr::InvalidArgument("clamp_elem requires lo <= hi".into()));
    }
    let n = arr.0.seq_len().ok_or_else(expected_float_list)?;
    if n == 0 {
        return Ok(new_float_seq(ctx, Vec::new()));
    }
    ctx.check_alloc_n(n, 8)?;
    let out = with_float_slice(arr.0, |xs| Ok(map_unary_slice(xs, |x| x.clamp(lo, hi))))?;
    Ok(new_float_seq(ctx, out))
}

/// First differences `[self[i] - self[i - 1]]` for `i` in `1..self.len()`.
///
/// Returns `[]` for lists with fewer than two elements.
///
/// ```lina
/// let d = [1.0, 4.0, 2.5].diff();
/// check d == [3.0, -1.5];
/// ```
#[native]
#[effects()]
fn diff_float<'gc>(ctx: Ctx<'gc>, arr: FloatSeq<'gc>) -> Result<FloatSeq<'gc>, RtErr> {
    let n = arr.0.seq_len().ok_or_else(expected_float_list)?;
    if n <= 1 {
        return Ok(new_float_seq(ctx, Vec::new()));
    }
    let out_len = n - 1;
    ctx.check_alloc_n(out_len, 8)?;
    let out = with_float_slice(arr.0, |xs| Ok(map_binary_slice(&xs[1..], &xs[..out_len], |b, a| b - a)))?;
    Ok(new_float_seq(ctx, out))
}

/// Compensated L1 norm `∑ |self[i]|`. Returns `0.0` for an empty list.
///
/// ```lina
/// check [-1.5, 2.0, -0.5].abs_sum() == 4.0;
/// ```
#[native]
#[effects()]
fn abs_sum_float<'gc>(_ctx: Ctx<'gc>, arr: FloatSeq<'gc>) -> Result<f64, RtErr> {
    with_float_slice(arr.0, |xs| Ok(crate::fsum(xs.iter().map(|x| x.abs()))))
}

/// Compensated L1 distance `∑ |self[i] - other[i]|`. Requires equal lengths;
/// returns `0.0` for two empty lists.
///
/// ```lina
/// check [1.0, 5.0, 2.0].abs_diff_sum([2.5, 3.0, 2.0]) == 3.5;
/// ```
#[native]
#[effects()]
fn abs_diff_sum_float<'gc>(
    _ctx: Ctx<'gc>,
    arr: FloatSeq<'gc>,
    other: FloatSeq<'gc>,
) -> Result<f64, RtErr> {
    let n = arr.0.seq_len().ok_or_else(expected_float_list)?;
    let m = other.0.seq_len().ok_or_else(expected_float_list)?;
    if n != m {
        return Err(length_mismatch("abs_diff_sum", n, m));
    }
    if n == 0 {
        return Ok(0.0);
    }
    with_float_slice(arr.0, |a| {
        with_float_slice(other.0, |b| {
            Ok(crate::fsum(a.iter().zip(b.iter()).map(|(x, y)| (x - y).abs())))
        })
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn add_scaled_preserves_separate_multiply_and_add_rounding() {
        // Constructive IEEE-754 witness where separate multiply-then-add differs
        // from fused multiply-add (FMA):
        //   scale = x = 1 + 2^-52
        //   exact (scale * x) = 1 + 2^-51 + 2^-104
        //   rounded f64 (scale * x) = 1 + 2^-51
        //   acc = -(1 + 2^-51)
        // Separate rounding gives exact 0.0; FMA gives 2^-104 != 0.0.
        let eps = f64::EPSILON;
        let a = 1.0 + eps;
        let acc = -(1.0 + 2.0 * eps);
        assert_ne!(a.mul_add(a, acc), 0.0, "witness must distinguish FMA from separate rounding");
        assert_eq!(acc + (a * a), 0.0);

        // Cover full 4-lane chunks plus remainder tail (length 7).
        let mut dst = vec![acc; 7];
        let src = vec![a; 7];
        add_scaled_slice(&mut dst, a, &src);
        for (i, &v) in dst.iter().enumerate() {
            assert_eq!(v.to_bits(), 0.0f64.to_bits(), "lane {i} contracted to FMA");
        }
    }

    #[test]
    fn add_scaled_self_matches_non_aliased_bit_for_bit() {
        let initial = vec![-3.25, 0.0, -0.0, 1.0 + f64::EPSILON, 1e-300, 1e300, 0.3, 0.7, -19.125];
        for scale in [0.0, -1.0, 0.5, 1.0 + f64::EPSILON, 1.37] {
            let mut aliased = initial.clone();
            let mut separate = initial.clone();
            add_scaled_self_slice(&mut aliased, scale);
            add_scaled_slice(&mut separate, scale, &initial);
            for i in 0..initial.len() {
                assert_eq!(aliased[i].to_bits(), separate[i].to_bits());
            }
        }
    }

    #[test]
    fn slice_kernels_match_scalar_across_chunk_and_tail_lengths() {
        for n in [0usize, 1, 2, 3, 4, 5, 7, 8, 9, 17] {
            let a: Vec<f64> = (0..n).map(|i| (i as f64) * 0.37 - 1.25).collect();
            let b: Vec<f64> = (0..n).map(|i| (i as f64) * 0.53 + 0.75).collect();

            let mut out = a.clone();
            let mut ref_out = a.clone();
            let coeff = 0.05 * 0.05 * 17.0;
            add_scaled_slice(&mut out, coeff, &b);
            for i in 0..n {
                ref_out[i] += coeff * b[i];
                assert_eq!(out[i].to_bits(), ref_out[i].to_bits());
            }

            let sum = map_binary_slice(&a, &b, |x, y| x + y);
            let sub = map_binary_slice(&a, &b, |x, y| x - y);
            let mul = map_binary_slice(&a, &b, |x, y| x * y);
            let div = map_binary_slice(&a, &b, |x, y| x / y);
            let scl = map_unary_slice(&a, |x| x * -2.5);
            for i in 0..n {
                assert_eq!(sum[i].to_bits(), (a[i] + b[i]).to_bits());
                assert_eq!(sub[i].to_bits(), (a[i] - b[i]).to_bits());
                assert_eq!(mul[i].to_bits(), (a[i] * b[i]).to_bits());
                assert_eq!(div[i].to_bits(), (a[i] / b[i]).to_bits());
                assert_eq!(scl[i].to_bits(), (a[i] * -2.5).to_bits());
            }
        }
    }
}
