//! Everything Burn touches lives here. `Val::Tensor`'s payload is the backend
//! *primitive* (`FloatTensor<B>` = `FlexTensor`) rather than
//! `burn::Tensor<B, D>`: the public `Tensor` is const-generic over rank, but the
//! primitive carries its `Shape` at runtime, so one `Val` variant covers scalars
//! through N-D tensors.
//!
//! The backend is fixed at `Flex` (burn's pure-Rust CPU backend: gemm + SIMD,
//! compiles to wasm, no C deps) behind the `B` alias; swapping in `Autodiff<..>`
//! is a one-line change invisible to mimas code.
//!
//! Ops are `B::float_*` supertrait methods (`FloatTensorOps`, `ActivationOps`,
//! ...). Every fallible-looking call runs under `catch_unwind`: burn validates
//! shapes by panicking inside the op, and a Rust panic must never unwind out of
//! a native into the interpreter loop.

use std::panic::{AssertUnwindSafe, catch_unwind};

use burn_backend::{
    BoolDType, DType, FloatDType, IntDType, Shape, Slice, TensorData, TensorMetadata,
    backend::ops::{ActivationOps, BoolTensorOps, FloatTensorOps, IntTensorOps},
    tensor::{BoolTensor, Device, FloatTensor, IntTensor},
};
use burn_flex::Flex;

pub type B = Flex;
/// The stored payload: dynamic-rank f32 tensor.
pub type Prim = FloatTensor<B>;
/// `argmax`-style results come back as int primitives.
pub type IntPrim = IntTensor<B>;

fn dev() -> Device<B> {
    Default::default()
}

fn shape_of(dims: &[usize]) -> Shape {
    Shape::from(dims.to_vec())
}

/// Turn a burn-internal panic (`matmul` on mismatched inner dims, `reshape` to a
/// wrong element count, ...) into a string so natives can surface it as a mimas
/// `Raised` instead of crashing the host.
fn guard<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    catch_unwind(AssertUnwindSafe(f)).map_err(|e| {
        e.downcast_ref::<String>()
            .cloned()
            .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
            .unwrap_or_else(|| "tensor operation failed".into())
    })
}

// -- construction ------------------------------------------------------------

pub fn from_flat(data: Vec<f32>, dims: &[usize]) -> Result<Prim, String> {
    guard(|| B::float_from_data(TensorData::new(data, shape_of(dims)), &dev()))
}

pub fn zeros(dims: &[usize]) -> Result<Prim, String> {
    guard(|| B::float_zeros(shape_of(dims), &dev(), FloatDType::F32))
}

pub fn ones(dims: &[usize]) -> Result<Prim, String> {
    guard(|| B::float_ones(shape_of(dims), &dev(), FloatDType::F32))
}

pub fn full(dims: &[usize], value: f64) -> Result<Prim, String> {
    guard(|| {
        B::float_full(
            shape_of(dims),
            burn_backend::Scalar::new(value, &DType::F32),
            &dev(),
            FloatDType::F32,
        )
    })
}

pub fn randn(dims: &[usize]) -> Result<Prim, String> {
    guard(|| {
        B::float_random(
            shape_of(dims),
            burn_backend::Distribution::Normal(0.0, 1.0),
            &dev(),
            FloatDType::F32,
        )
    })
}

pub fn eye(n: usize) -> Result<Prim, String> {
    let data = (0..n * n)
        .map(|i| if i / n == i % n { 1.0 } else { 0.0 })
        .collect();
    from_flat(data, &[n, n])
}

// -- metadata -----------------------------------------------------------------

pub fn dims(t: &Prim) -> Vec<usize> {
    t.shape().to_vec()
}

pub fn rank(t: &Prim) -> usize {
    t.rank()
}

pub fn numel(t: &Prim) -> usize {
    dims(t).iter().product()
}

/// Flatten to row-major `f32`s plus the shape. `float_into_data` is a future even
/// for the synchronous CPU backend; `read_sync` drives it.
pub fn to_flat(t: &Prim) -> Result<(Vec<f32>, Vec<usize>), String> {
    let d = t.shape().to_vec();
    let data = burn_backend::try_read_sync(B::float_into_data(t.clone()))
        .ok_or("tensor read was not synchronous")?
        .map_err(|e| e.to_string())?;
    let vals: Vec<f32> = data.iter::<f32>().collect();
    Ok((vals, d))
}

/// Structural equality: same shape and exact IEEE-754 `f32` cell equality
/// (`-0.0 == 0.0`, `NaN != NaN`), not `all_close` and not bitwise.
pub fn all_equal(a: &Prim, b: &Prim) -> bool {
    if dims(a) != dims(b) {
        return false;
    }
    if numel(a) == 0 {
        return true;
    }
    if std::ptr::eq(a, b) {
        return match to_flat(a) {
            Ok((x, _)) => x.iter().all(|v| !v.is_nan()),
            Err(_) => false,
        };
    }
    match (to_flat(a), to_flat(b)) {
        (Ok((x, _)), Ok((y, _))) => x == y,
        _ => false,
    }
}

// -- elementwise + broadcasting -------------------------------------------------

fn scalar(v: f64) -> burn_backend::Scalar {
    burn_backend::Scalar::new(v, &DType::F32)
}

/// `t op t` -- broadcasting elementwise. `op` is a mimas `BinOp`; the six
/// comparisons are pervasive too and return a 0.0/1.0 float mask (bool prims
/// bridge back through int so masks stay arithmetically usable).
// r[impl lina.std.tensor.mask-cmp]
pub fn bin(a: Prim, op: crate::BinOp, b: Prim) -> Result<Prim, String> {
    use crate::BinOp::*;
    guard(move || {
        Ok(match op {
            Add => B::float_add(a, b),
            Sub => B::float_sub(a, b),
            Mult => B::float_mul(a, b),
            Div => B::float_div(a, b),
            Mod => B::float_remainder(a, b),
            Identity => mask(B::float_equal(a, b, BOOL_DTYPE)),
            NotEqual => mask(B::float_not_equal(a, b, BOOL_DTYPE)),
            LessThan => mask(B::float_lower(a, b, BOOL_DTYPE)),
            LessEqual => mask(B::float_lower_equal(a, b, BOOL_DTYPE)),
            GreaterThan => mask(B::float_greater(a, b, BOOL_DTYPE)),
            GreaterEqual => mask(B::float_greater_equal(a, b, BOOL_DTYPE)),
            _ => return Err("unsupported tensor operator".into()),
        })
    })?
}

/// `t op s` -- a scalar broadcast onto every element.
pub fn bin_scalar(t: Prim, op: crate::BinOp, s: f64) -> Result<Prim, String> {
    use crate::BinOp::*;
    guard(move || {
        let s = scalar(s);
        Ok(match op {
            Add => B::float_add_scalar(t, s),
            Sub => B::float_sub_scalar(t, s),
            Mult => B::float_mul_scalar(t, s),
            Div => B::float_div_scalar(t, s),
            Mod => B::float_remainder_scalar(t, s),
            Identity => mask(B::float_equal_elem(t, s, BOOL_DTYPE)),
            NotEqual => mask(B::float_not_equal_elem(t, s, BOOL_DTYPE)),
            LessThan => mask(B::float_lower_elem(t, s, BOOL_DTYPE)),
            LessEqual => mask(B::float_lower_equal_elem(t, s, BOOL_DTYPE)),
            GreaterThan => mask(B::float_greater_elem(t, s, BOOL_DTYPE)),
            GreaterEqual => mask(B::float_greater_equal_elem(t, s, BOOL_DTYPE)),
            _ => return Err("unsupported tensor-scalar operator".into()),
        })
    })?
}

/// `s op t` -- scalar on the left. No `*_scalar` reversal exists for `-`/`/`/`%`,
/// so compose them (`s - t` = `(-t) + s`); comparisons flip operands
/// (`s < t` ⇔ `t > s`).
pub fn scalar_bin(s: f64, op: crate::BinOp, t: Prim) -> Result<Prim, String> {
    use crate::BinOp::*;
    match op {
        Add | Mult => bin_scalar(t, op, s),
        Sub => bin_scalar(B::float_neg(t), Add, s),
        Div => bin_scalar(B::float_recip(t), Mult, s),
        Mod => Err("`scalar % tensor` is not supported".into()),
        Identity | NotEqual => bin_scalar(t, op, s),
        LessThan => bin_scalar(t, GreaterThan, s),
        LessEqual => bin_scalar(t, GreaterEqual, s),
        GreaterThan => bin_scalar(t, LessThan, s),
        GreaterEqual => bin_scalar(t, LessEqual, s),
        _ => Err("unsupported scalar-tensor operator".into()),
    }
}

// -- linear algebra -------------------------------------------------------------

/// `a.matmul(b)` -- last-two-dims contraction with leading-dim broadcasting.
/// Burn panics on a mismatched inner dim, so validate first for a real error.
pub fn matmul(a: Prim, b: Prim) -> Result<Prim, String> {
    let (da, db) = (dims(&a), dims(&b));
    if da.len() < 2 || db.len() < 2 {
        return Err(format!("matmul needs rank >= 2, got {da:?} x {db:?}"));
    }
    let (ka, kb) = (da[da.len() - 1], db[db.len() - 2]);
    if ka != kb {
        return Err(format!(
            "matmul dim mismatch: {da:?} x {db:?} -- inner dims {ka} != {kb}"
        ));
    }
    guard(|| B::float_matmul(a, b))
}

/// `a.dot(b)` -- 1-D inner product via rank-2 matmul views, reshaped back to a
/// scalar tensor.
pub fn dot(a: Prim, b: Prim) -> Result<Prim, String> {
    let (da, db) = (dims(&a), dims(&b));
    if da.len() != 1 || db.len() != 1 || da[0] != db[0] {
        return Err(format!("dot needs equal 1-D lengths, got {da:?} . {db:?}"));
    }
    let a2 = guard(|| B::float_reshape(a, shape_of(&[1, da[0]])))?;
    let b2 = guard(|| B::float_reshape(b, shape_of(&[db[0], 1])))?;
    let m = guard(|| B::float_matmul(a2, b2))?;
    // Scalars are kept rank-1 `[1]` (same convention as `sum`/`mean`).
    reshape(m, &[1])
}

// -- shape ops ------------------------------------------------------------------

pub fn reshape(t: Prim, dims: &[usize]) -> Result<Prim, String> {
    let want: usize = dims.iter().product();
    let have = numel(&t);
    if want != have {
        return Err(format!("cannot reshape {have} elements into {dims:?}"));
    }
    guard(|| B::float_reshape(t, shape_of(dims)))
}

/// `t()` -- swap the last two dims (matrix transpose); for rank < 2, identity.
pub fn t(t: Prim) -> Result<Prim, String> {
    let r = rank(&t);
    if r < 2 {
        return Ok(t);
    }
    swap_dims(t, r - 2, r - 1)
}

pub fn swap_dims(t: Prim, a: usize, b: usize) -> Result<Prim, String> {
    let r = rank(&t);
    if a >= r || b >= r {
        return Err(format!("swap_dims({a}, {b}) out of bounds for rank {r}"));
    }
    guard(|| B::float_swap_dims(t, a, b))
}

pub fn permute(t: Prim, axes: &[usize]) -> Result<Prim, String> {
    let rank = dims(&t).len();
    let mut seen = vec![false; rank];
    if axes.len() != rank {
        return Err(format!("permute({axes:?}) is not a permutation of rank {rank}"));
    }
    for &a in axes {
        if a >= rank || seen[a] {
            return Err(format!("permute({axes:?}) is not a permutation of rank {rank}"));
        }
        seen[a] = true;
    }
    guard(|| B::float_permute(t, axes))
}

pub fn unsqueeze(t: Prim, dim: usize) -> Result<Prim, String> {
    let mut d = dims(&t);
    if dim > d.len() {
        return Err(format!(
            "unsqueeze({dim}) out of bounds for rank {}",
            d.len()
        ));
    }
    d.insert(dim, 1);
    reshape(t, &d)
}

pub fn squeeze(t: Prim, dim: usize) -> Result<Prim, String> {
    let mut d = dims(&t);
    if dim >= d.len() {
        return Err(format!("squeeze({dim}) out of bounds for rank {}", d.len()));
    }
    if d[dim] != 1 {
        return Err(format!("squeeze({dim}): dim has size {}, not 1", d[dim]));
    }
    d.remove(dim);
    reshape(t, &d)
}

pub fn flatten(t: Prim) -> Result<Prim, String> {
    let n = numel(&t);
    guard(|| B::float_reshape(t, shape_of(&[n])))
}

pub fn cat(ts: Vec<Prim>, dim: usize) -> Result<Prim, String> {
    guard(|| B::float_cat(ts, dim))
}

// -- reductions ------------------------------------------------------------------

pub fn sum(t: Prim) -> Result<Prim, String> {
    guard(|| B::float_sum(t))
}

pub fn mean(t: Prim) -> Result<Prim, String> {
    guard(|| B::float_mean(t))
}

pub fn sum_dim(t: Prim, dim: usize) -> Result<Prim, String> {
    let r = rank(&t);
    if dim >= r {
        return Err(format!("sum_dim({dim}) out of bounds for rank {r}"));
    }
    guard(|| B::float_sum_dim(t, dim))
}

pub fn mean_dim(t: Prim, dim: usize) -> Result<Prim, String> {
    let r = rank(&t);
    if dim >= r {
        return Err(format!("mean_dim({dim}) out of bounds for rank {r}"));
    }
    guard(|| B::float_mean_dim(t, dim))
}

pub fn max(t: Prim) -> Result<Prim, String> {
    guard(|| B::float_max(t))
}

pub fn min(t: Prim) -> Result<Prim, String> {
    guard(|| B::float_min(t))
}

/// `argmax(dim)` -> flat `i64`s plus the surviving shape (dim kept at size 1),
/// for the native to re-box as a mimas array.
pub fn argmax(t: &Prim, dim: usize) -> Result<(Vec<i64>, Vec<usize>), String> {
    let r = rank(t);
    if dim >= r {
        return Err(format!("argmax({dim}) out of bounds for rank {r}"));
    }
    let idx = guard(|| B::float_argmax(t.clone(), dim, IntDType::I64))?;
    let d = idx.shape().to_vec();
    let data = burn_backend::try_read_sync(B::int_into_data(idx))
        .ok_or("tensor read was not synchronous")?
        .map_err(|e| e.to_string())?;
    Ok((data.iter::<i64>().collect(), d))
}

// -- elementwise math --------------------------------------------------------------

pub fn relu(t: Prim) -> Result<Prim, String> {
    guard(|| B::relu(t))
}

pub fn sigmoid(t: Prim) -> Result<Prim, String> {
    guard(|| B::sigmoid(t))
}

pub fn gelu(t: Prim) -> Result<Prim, String> {
    guard(|| B::gelu(t))
}

pub fn softmax(t: Prim, dim: usize) -> Result<Prim, String> {
    let r = rank(&t);
    if dim >= r {
        return Err(format!("softmax({dim}) out of bounds for rank {r}"));
    }
    guard(|| B::softmax(t, dim))
}

pub fn log_softmax(t: Prim, dim: usize) -> Result<Prim, String> {
    let r = rank(&t);
    if dim >= r {
        return Err(format!("log_softmax({dim}) out of bounds for rank {r}"));
    }
    guard(|| B::log_softmax(t, dim))
}

macro_rules! unary {
    ($name:ident, $op:ident) => {
        pub fn $name(t: Prim) -> Result<Prim, String> {
            guard(|| B::$op(t))
        }
    };
}

unary!(tanh, float_tanh);
unary!(exp, float_exp);
unary!(log, float_log);
unary!(sqrt, float_sqrt);
unary!(abs, float_abs);
unary!(neg, float_neg);
unary!(sin, float_sin);
unary!(cos, float_cos);

pub fn powf(t: Prim, s: f64) -> Result<Prim, String> {
    guard(|| B::float_powf_scalar(t, scalar(s)))
}

// -- masks / indexing -----------------------------------------------------------

const INT_DTYPE: IntDType = IntDType::I64;
const BOOL_DTYPE: BoolDType = BoolDType::Native;

/// bool prim -> 0.0/1.0 float mask (`bool -> int -> float`).
fn mask(m: BoolTensor<B>) -> Prim {
    B::int_into_float(B::bool_into_int(m, INT_DTYPE), FloatDType::F32)
}

/// A 0.0/1.0 float tensor as a bool prim, for `mask_fill`/`mask_where`.
fn as_bool_mask(t: Prim) -> BoolTensor<B> {
    B::float_not_equal_elem(t, scalar(0.0), BOOL_DTYPE)
}

/// Int indices as a backend tensor (for `select`/`gather`-style calls).
fn int_prim(indices: Vec<i64>, dims: &[usize]) -> Result<IntPrim, String> {
    guard(|| B::int_from_data(TensorData::new(indices, shape_of(dims)), &dev()))
}

fn int_to_list(t: &IntPrim) -> Result<Vec<i64>, String> {
    let data = burn_backend::try_read_sync(B::int_into_data(t.clone()))
        .ok_or("tensor read was not synchronous")?
        .map_err(|e| e.to_string())?;
    Ok(data.iter::<i64>().collect())
}

/// `t[lo..hi]` along `dim` -- the other dims come along whole.
pub fn slice(t: Prim, dim: usize, lo: usize, hi: usize) -> Result<Prim, String> {
    let d = dims(&t);
    if dim >= d.len() || lo > hi || hi > d[dim] {
        return Err(format!(
            "slice({dim}, {lo}, {hi}) out of bounds for shape {d:?}"
        ));
    }
    let mut ranges = vec![Slice::full(); d.len()];
    ranges[dim] = Slice::new(lo as isize, Some(hi as isize), 1);
    guard(|| B::float_slice(t, &ranges))
}

/// Rows/positions picked along `dim` by index list -- `w.select(0, tokens)` is
/// an embedding lookup.
pub fn select(t: Prim, dim: usize, idx: Vec<i64>) -> Result<Prim, String> {
    let ip = int_prim(idx.clone(), &[idx.len()])?;
    guard(|| B::float_select(t, dim, ip))
}

/// Uiua `stencil`'s raw form: unfold `dim` into `(windows, size)` -- the
/// `float_unfold` view is `[pre..., n_windows, size, post...]`, so chaining two
/// and reshaping is im2col for free.
pub fn unfold(t: Prim, dim: usize, size: usize, step: usize) -> Result<Prim, String> {
    if size == 0 || step == 0 {
        return Err("unfold needs size > 0 and step > 0".into());
    }
    guard(|| B::float_unfold(t, dim, size, step))
}

/// Indices that sort along `dim` (per-slice; flat list for rank-1).
pub fn argsort(t: &Prim, dim: usize, desc: bool) -> Result<Vec<i64>, String> {
    let idx = guard(|| B::float_argsort(t.clone(), dim, desc, INT_DTYPE))?;
    int_to_list(&idx)
}

/// `topk(dim, k)` -> `(values, flat indices)`. One sort with indices, then
/// slice the first `k` -- burn's `float_topk`/`float_argtopk` would each sort.
pub fn topk(t: Prim, dim: usize, k: usize) -> Result<(Prim, Vec<i64>), String> {
    check_dim(&t, dim)?;
    let n = dims(&t)[dim];
    if k == 0 || k > n {
        return Err(format!("topk needs 0 < k <= {n}, got {k}"));
    }
    let (vals, idx) = guard(|| B::float_sort_with_indices(t, dim, true, INT_DTYPE))?;
    let mut ranges = vec![Slice::full(); rank(&vals)];
    ranges[dim] = Slice::new(0, Some(k as isize), 1);
    let vals = guard(|| B::float_slice(vals, &ranges))?;
    let idx = guard(|| B::int_slice(idx, &ranges))?;
    Ok((vals, int_to_list(&idx)?))
}

/// `t.mask_fill(mask, v)` -- `v` wherever `mask != 0`.
// r[impl lina.std.tensor.mask-select]
pub fn mask_fill(t: Prim, mask_t: Prim, v: f64) -> Result<Prim, String> {
    let m = guard(|| as_bool_mask(mask_t))?;
    guard(|| B::float_mask_fill(t, m, scalar(v)))
}

/// `t.mask_where(mask, src)` -- take `src` wherever `mask != 0`.
pub fn mask_where(t: Prim, mask_t: Prim, src: Prim) -> Result<Prim, String> {
    let m = guard(|| as_bool_mask(mask_t))?;
    guard(|| B::float_mask_where(t, m, src))
}

/// Coordinates of nonzero cells, one `[i, j, ...]` per cell (row-major).
// r[impl lina.std.tensor.mask-nonzero]
pub fn nonzero(t: &Prim) -> Result<Vec<Vec<i64>>, String> {
    let (vals, d) = to_flat(t)?;
    let mut out = Vec::new();
    for (i, &v) in vals.iter().enumerate() {
        if v != 0.0 {
            let mut rem = i;
            let mut idx = vec![0i64; d.len()];
            for ax in (0..d.len()).rev() {
                idx[ax] = (rem % d[ax].max(1)) as i64;
                rem /= d[ax].max(1);
            }
            out.push(idx);
        }
    }
    Ok(out)
}

fn bool_item(t: BoolTensor<B>) -> Result<bool, String> {
    let data = burn_backend::try_read_sync(B::bool_into_data(t))
        .ok_or("tensor read was not synchronous")?
        .map_err(|e| e.to_string())?;
    let mut vals = data.iter::<bool>();
    match (vals.next(), vals.next()) {
        (Some(v), None) => Ok(v),
        _ => Err(format!(
            "boolean reduction returned {} elements, expected 1",
            data.num_elements()
        )),
    }
}

/// `t.all()`/`t.any()` -- collapse a mask (or any float tensor, nonzero =
/// truthy: per-cell `!= 0.0`, so `0.0` and `-0.0` are false while negative,
/// infinite, and `NaN` cells are true) to a bool.
///
/// Empty tensors (`numel == 0`) return the vacuous boolean identities
/// (`all == true`, `any == false`), matching `[bool]`'s `⨅`/`⨆` and
/// `all`/`any`. Non-empty tensors reduce on-device through `FloatTensorOps`
/// and read back only the 1-element boolean scalar (no full host copy).
// r[impl lina.std.tensor.mask-reduce]
pub fn all(t: &Prim) -> Result<bool, String> {
    if numel(t) == 0 {
        return Ok(true);
    }
    let reduced = guard(|| B::float_all(t.clone(), BOOL_DTYPE))?;
    bool_item(reduced)
}

pub fn any(t: &Prim) -> Result<bool, String> {
    if numel(t) == 0 {
        return Ok(false);
    }
    let reduced = guard(|| B::float_any(t.clone(), BOOL_DTYPE))?;
    bool_item(reduced)
}

// -- scan / order / tiling ---------------------------------------------------------

unary!(floor, float_floor);
unary!(ceil, float_ceil);
unary!(round, float_round);
unary!(sign, float_sign);
unary!(erf, float_erf);

/// `t.cumsum(dim)`/`cumprod` -- Uiua's `\` scan.
pub fn cumsum(t: Prim, dim: usize) -> Result<Prim, String> {
    check_dim(&t, dim)?;
    guard(|| B::float_cumsum(t, dim))
}

pub fn cumprod(t: Prim, dim: usize) -> Result<Prim, String> {
    check_dim(&t, dim)?;
    guard(|| B::float_cumprod(t, dim))
}

/// `t.reverse(dim)` -- Uiua `⇌`/`float_flip`.
pub fn reverse(t: Prim, dim: usize) -> Result<Prim, String> {
    check_dim(&t, dim)?;
    guard(|| B::float_flip(t, &[dim]))
}

/// `t.repeat(dim, n)` -- tile the whole dim `n` times.
pub fn repeat(t: Prim, dim: usize, n: usize) -> Result<Prim, String> {
    check_dim(&t, dim)?;
    guard(|| B::float_repeat_dim(t, dim, n))
}

/// `t.expand(shape)` -- broadcast size-1 dims out to `shape` (no copy of
/// semantics changes; the backend requires the target to be broadcastable).
pub fn expand(t: Prim, dims: &[usize]) -> Result<Prim, String> {
    guard(|| B::float_expand(t, shape_of(dims)))
}

/// `t.sort(dim, desc?)` -- values only; `argsort`/`topk` for indices.
pub fn sort(t: Prim, dim: usize, desc: bool) -> Result<Prim, String> {
    check_dim(&t, dim)?;
    guard(|| B::float_sort(t, dim, desc))
}

fn check_dim(t: &Prim, dim: usize) -> Result<(), String> {
    let r = rank(t);
    if dim >= r {
        Err(format!("dim {dim} out of bounds for rank {r}"))
    } else {
        Ok(())
    }
}

// -- scalar extraction -------------------------------------------------------------

/// `item()` -- pull the single element out of a numel-1 tensor of any rank.
pub fn item(t: &Prim) -> Result<f64, String> {
    if numel(t) != 1 {
        return Err(format!(
            "item() needs exactly one element, have shape {:?}",
            dims(t)
        ));
    }
    let (vals, _) = to_flat(t)?;
    Ok(vals[0] as f64)
}

// -- display ----------------------------------------------------------------------

/// `print(t)`/`test_run_display!` rendering: `tensor[4, 8]` plus the values for
/// small tensors, just the shape once it gets big (a 784x128 weight matrix is not
/// a thing you want typeset into a cell output).
pub fn render(t: &Prim) -> String {
    let d = dims(t);
    const MAX_PREVIEW: usize = 16;
    match to_flat(t) {
        Ok((vals, _)) if vals.len() <= MAX_PREVIEW => {
            let vals: Vec<String> = vals.iter().map(|v| format!("{v}")).collect();
            format!("tensor{d:?}([{}])", vals.join(", "))
        }
        Ok((vals, _)) => {
            let head: Vec<String> = vals[..MAX_PREVIEW].iter().map(|v| format!("{v}")).collect();
            format!("tensor{d:?}([{}, ...])", head.join(", "))
        }
        Err(_) => format!("tensor{d:?}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn assert_truth_matches_oracle(label: &str, t: &Prim) {
        let (vals, _) = to_flat(t).expect("to_flat");
        let want_all = vals.iter().all(|&x| x != 0.0);
        let want_any = vals.iter().any(|&x| x != 0.0);
        let got_all = all(t).expect("all");
        let got_any = any(t).expect("any");
        assert_eq!(got_all, want_all, "{label}: all mismatch");
        assert_eq!(got_any, want_any, "{label}: any mismatch");
        let nz_len = nonzero(t).expect("nonzero").len();
        assert_eq!(got_all, nz_len == numel(t), "{label}: all vs nonzero");
        assert_eq!(got_any, nz_len > 0, "{label}: any vs nonzero");
        if numel(t) > 0 {
            assert!(!got_all || got_any, "{label}: all => any violated");
        }
    }

    #[test]
    fn truth_reductions_handle_signed_zero_negative_inf_nan_and_subnormals() {
        let cases: &[(&str, &[f32], bool, bool)] = &[
            ("neg_and_zero", &[-1.0, 0.0], false, true),
            ("zero_and_neg", &[0.0, -1.0], false, true),
            ("neg_zero_pos", &[-1.0, 0.0, 2.0], false, true),
            ("neg_and_neg_zero", &[-1.0, -0.0], false, true),
            ("all_neg", &[-1.0, -2.0], true, true),
            ("zero_only", &[0.0], false, false),
            ("neg_zero_only", &[-0.0], false, false),
            ("signed_zeros", &[-0.0, 0.0], false, false),
            ("ninf_and_zero", &[f32::NEG_INFINITY, 0.0], false, true),
            ("ninf_and_neg_zero", &[f32::NEG_INFINITY, -0.0], false, true),
            ("pinf_and_zero", &[f32::INFINITY, 0.0], false, true),
            ("ninf_zero_pinf", &[f32::NEG_INFINITY, 0.0, f32::INFINITY], false, true),
            ("ninf_and_pinf", &[f32::NEG_INFINITY, f32::INFINITY], true, true),
            ("nan_and_zero", &[f32::NAN, 0.0], false, true),
            ("zero_and_nan", &[0.0, f32::NAN], false, true),
            ("nan_and_neg_zero", &[f32::NAN, -0.0], false, true),
            ("neg_nan_and_zero", &[-f32::NAN, 0.0], false, true),
            ("payload_nan_and_zero", &[f32::from_bits(0x7fc0_1234), 0.0], false, true),
            ("nan_only", &[f32::NAN], true, true),
            ("neg_nan_only", &[-f32::NAN], true, true),
            ("nan_and_neg", &[f32::NAN, -1.0], true, true),
            ("pos_subnormal", &[f32::from_bits(1)], true, true),
            ("neg_subnormal", &[f32::from_bits(0x8000_0001)], true, true),
            ("neg_subnormal_and_neg_zero", &[f32::from_bits(0x8000_0001), -0.0], false, true),
        ];
        for &(label, data, want_all, want_any) in cases {
            let t = from_flat(data.to_vec(), &[data.len()]).expect(label);
            assert_eq!(all(&t).expect(label), want_all, "{label}: all");
            assert_eq!(any(&t).expect(label), want_any, "{label}: any");
            assert_truth_matches_oracle(label, &t);
        }
    }

    #[test]
    fn truth_reductions_rank0_and_squeezed_offset() {
        let scalars: &[(&str, f32, bool)] = &[
            ("r0_zero", 0.0, false),
            ("r0_neg_zero", -0.0, false),
            ("r0_pos", 1.0, true),
            ("r0_neg", -3.0, true),
            ("r0_pinf", f32::INFINITY, true),
            ("r0_ninf", f32::NEG_INFINITY, true),
            ("r0_nan", f32::NAN, true),
        ];
        for &(label, val, want) in scalars {
            let t = from_flat(vec![val], &[]).expect(label);
            assert_eq!(dims(&t), Vec::<usize>::new(), "{label}: dims");
            assert_eq!(all(&t).expect(label), want, "{label}: all");
            assert_eq!(any(&t).expect(label), want, "{label}: any");
            assert_truth_matches_oracle(label, &t);
        }

        // Non-zero start_offset rank-0 views via slice + squeeze.
        let base = from_flat(vec![1.0, 0.0, -5.0, -0.0], &[4]).unwrap();
        let s_zero = squeeze(slice(base.clone(), 0, 1, 2).unwrap(), 0).unwrap();
        let s_neg = squeeze(slice(base.clone(), 0, 2, 3).unwrap(), 0).unwrap();
        let s_nzero = squeeze(slice(base, 0, 3, 4).unwrap(), 0).unwrap();
        assert_eq!((all(&s_zero).unwrap(), any(&s_zero).unwrap()), (false, false));
        assert_eq!((all(&s_neg).unwrap(), any(&s_neg).unwrap()), (true, true));
        assert_eq!((all(&s_nzero).unwrap(), any(&s_nzero).unwrap()), (false, false));
    }

    #[test]
    fn truth_reductions_multidim_and_non_contiguous_views() {
        let m22 = from_flat(vec![-1.0, 0.0, 0.0, -2.0], &[2, 2]).unwrap();
        assert_eq!((all(&m22).unwrap(), any(&m22).unwrap()), (false, true));
        assert_truth_matches_oracle("m22_transposed", &t(m22.clone()).unwrap());
        assert_truth_matches_oracle("m22_reversed", &reverse(m22.clone(), 0).unwrap());

        // Column slice of a 2D tensor is non-contiguous (stride [2, 1]).
        let col0 = slice(m22.clone(), 1, 0, 1).unwrap(); // [-1.0, 0.0]
        assert_eq!((all(&col0).unwrap(), any(&col0).unwrap()), (false, true));
        assert_truth_matches_oracle("m22_col0", &col0);

        let all_neg_2x2 = from_flat(vec![-1.0, 0.0, -2.0, 0.0], &[2, 2]).unwrap();
        let nonzero_col = slice(all_neg_2x2.clone(), 1, 0, 1).unwrap(); // [-1.0, -2.0]
        let zero_col = slice(all_neg_2x2, 1, 1, 2).unwrap(); // [0.0, 0.0]
        assert_eq!((all(&nonzero_col).unwrap(), any(&nonzero_col).unwrap()), (true, true));
        assert_eq!((all(&zero_col).unwrap(), any(&zero_col).unwrap()), (false, false));

        // 3D mixed, all-neg, all-signed-zero, and permuted views.
        let t3_neg = from_flat(vec![-1.0, -2.0, -3.0, -4.0], &[2, 1, 2]).unwrap();
        assert_truth_matches_oracle("t3_neg", &t3_neg);
        assert_truth_matches_oracle("t3_neg_perm", &permute(t3_neg, &[2, 0, 1]).unwrap());

        let t3_z = from_flat(vec![0.0, -0.0, -0.0, 0.0], &[2, 1, 2]).unwrap();
        assert_eq!((all(&t3_z).unwrap(), any(&t3_z).unwrap()), (false, false));

        let t3_nan = from_flat(vec![0.0, -0.0, 0.0, f32::NAN], &[2, 1, 2]).unwrap();
        assert_eq!((all(&t3_nan).unwrap(), any(&t3_nan).unwrap()), (false, true));
        assert_truth_matches_oracle("t3_nan_perm", &permute(t3_nan, &[2, 1, 0]).unwrap());

        // Zero-stride expanded views.
        let exp_mix = expand(from_flat(vec![-1.0, 0.0], &[2, 1]).unwrap(), &[2, 3]).unwrap();
        assert_eq!((all(&exp_mix).unwrap(), any(&exp_mix).unwrap()), (false, true));
        let exp_neg = expand(from_flat(vec![-2.0, f32::NAN], &[2, 1]).unwrap(), &[2, 3]).unwrap();
        assert_eq!((all(&exp_neg).unwrap(), any(&exp_neg).unwrap()), (true, true));
        let exp_zero = expand(from_flat(vec![-0.0], &[1, 1]).unwrap(), &[2, 3]).unwrap();
        assert_eq!((all(&exp_zero).unwrap(), any(&exp_zero).unwrap()), (false, false));
    }

    #[test]
    fn truth_reductions_empty_use_vacuous_identities() {
        let empties = [
            zeros(&[0]).unwrap(),
            zeros(&[2, 0]).unwrap(),
            zeros(&[0, 3]).unwrap(),
            zeros(&[2, 0, 3]).unwrap(),
            slice(from_flat(vec![-1.0, 2.0, 3.0], &[3]).unwrap(), 0, 2, 2).unwrap(),
            slice(from_flat(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap(), 1, 1, 1).unwrap(),
        ];
        for (i, e) in empties.iter().enumerate() {
            assert_eq!(numel(e), 0, "empty case {i}");
            assert_eq!(all(e).unwrap(), true, "empty case {i}: all must be vacuously true");
            assert_eq!(any(e).unwrap(), false, "empty case {i}: any must be vacuously false");
            assert_truth_matches_oracle(&format!("empty_{i}"), e);
        }
    }

    #[test]
    fn truth_reductions_exhaustive_special_palette() {
        let palette = [
            0.0_f32,
            -0.0_f32,
            1.0_f32,
            -1.0_f32,
            f32::INFINITY,
            f32::NEG_INFINITY,
            f32::NAN,
        ];
        for &a in &palette {
            let t1 = from_flat(vec![a], &[1]).unwrap();
            assert_truth_matches_oracle("1d_1", &t1);
            for &b in &palette {
                let t2 = from_flat(vec![a, b], &[2]).unwrap();
                assert_truth_matches_oracle("1d_2", &t2);
                for &c in &palette {
                    let t3 = from_flat(vec![a, b, c], &[3]).unwrap();
                    assert_truth_matches_oracle("1d_3", &t3);
                }
            }
        }
    }

    #[test]
    fn all_equal_rejects_aliased_and_copied_nan_and_matches_pervasive_ieee() {
        let nan_a = from_flat(vec![f32::NAN], &[1]).unwrap();
        let nan_b = from_flat(vec![f32::NAN], &[1]).unwrap();
        let neg_nan = from_flat(vec![-f32::NAN], &[1]).unwrap();
        let payload_nan = from_flat(vec![f32::from_bits(0x7fc0_1234)], &[1]).unwrap();
        let mixed_nan = from_flat(vec![1.0, f32::NAN, 2.0], &[3]).unwrap();
        let r0_nan = from_flat(vec![f32::NAN], &[]).unwrap();

        // Aliased (&x, &x) and copied (&x, &y) NaN tensors must both be false.
        assert!(!all_equal(&nan_a, &nan_a));
        assert!(!all_equal(&nan_a, &nan_b));
        assert!(!all_equal(&neg_nan, &neg_nan));
        assert!(!all_equal(&payload_nan, &payload_nan));
        assert!(!all_equal(&mixed_nan, &mixed_nan));
        assert!(!all_equal(&r0_nan, &r0_nan));

        // Signed zeros compare equal under IEEE-754 f32 rules.
        let z_pos = from_flat(vec![0.0], &[1]).unwrap();
        let z_neg = from_flat(vec![-0.0], &[1]).unwrap();
        assert!(all_equal(&z_pos, &z_pos));
        assert!(all_equal(&z_neg, &z_neg));
        assert!(all_equal(&z_pos, &z_neg));
        assert!(all_equal(&z_neg, &z_pos));

        // Finite, infinite, and subnormal values compare structurally.
        let fin_a = from_flat(vec![1.0, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(1)], &[5]).unwrap();
        let fin_b = from_flat(vec![1.0, -2.5, f32::INFINITY, f32::NEG_INFINITY, f32::from_bits(1)], &[5]).unwrap();
        let fin_c = from_flat(vec![1.0, -2.5, f32::INFINITY, f32::INFINITY, f32::from_bits(1)], &[5]).unwrap();
        assert!(all_equal(&fin_a, &fin_a));
        assert!(all_equal(&fin_a, &fin_b));
        assert!(!all_equal(&fin_a, &fin_c));

        // Non-contiguous views (transpose, slice, reverse, permute, expand).
        let m = from_flat(vec![1.0, 2.0, 3.0, 4.0], &[2, 2]).unwrap();
        let mt = t(m.clone()).unwrap();
        let mt_contig = from_flat(vec![1.0, 3.0, 2.0, 4.0], &[2, 2]).unwrap();
        assert!(all_equal(&mt, &mt));
        assert!(all_equal(&mt, &mt_contig));

        let m_nan = from_flat(vec![1.0, f32::NAN, 3.0, 4.0], &[2, 2]).unwrap();
        let m_nan_t = t(m_nan.clone()).unwrap();
        assert!(!all_equal(&m_nan_t, &m_nan_t));
        assert!(!all_equal(&m_nan_t, &t(m_nan.clone()).unwrap()));

        // Slice excluding vs including a NaN in the backing buffer.
        let backing = from_flat(vec![1.0, f32::NAN, 2.0], &[3]).unwrap();
        let clean_view = slice(backing.clone(), 0, 0, 1).unwrap();
        let dirty_view = slice(backing.clone(), 0, 1, 2).unwrap();
        let one = from_flat(vec![1.0], &[1]).unwrap();
        assert!(all_equal(&clean_view, &clean_view));
        assert!(all_equal(&clean_view, &one));
        assert!(!all_equal(&dirty_view, &dirty_view));
        assert!(!all_equal(&dirty_view, &nan_a));

        // Zero-stride expanded views (finite vs NaN).
        let exp_fin = expand(from_flat(vec![0.0], &[1, 1]).unwrap(), &[2, 3]).unwrap();
        let neg_zeros = from_flat(vec![-0.0; 6], &[2, 3]).unwrap();
        assert!(all_equal(&exp_fin, &exp_fin));
        assert!(all_equal(&exp_fin, &neg_zeros));
        let exp_nan = expand(from_flat(vec![f32::NAN], &[1, 1]).unwrap(), &[2, 3]).unwrap();
        assert!(!all_equal(&exp_nan, &exp_nan));

        // Shape sensitivity (no broadcasting; empty shapes compare by exact shape).
        assert!(!all_equal(&from_flat(vec![1.0], &[]).unwrap(), &one));
        assert!(!all_equal(&m, &flatten(m.clone()).unwrap()));
        let b21 = from_flat(vec![1.0, 1.0], &[2, 1]).unwrap();
        let b12 = from_flat(vec![1.0, 1.0], &[1, 2]).unwrap();
        assert!(!all_equal(&b21, &b12));
        let e0 = zeros(&[0]).unwrap();
        let e0_slice = slice(backing, 0, 1, 1).unwrap();
        let e20 = zeros(&[2, 0]).unwrap();
        let e02 = zeros(&[0, 2]).unwrap();
        assert!(all_equal(&e0, &e0));
        assert!(all_equal(&e0, &e0_slice));
        assert!(all_equal(&e20, &e20));
        assert!(!all_equal(&e0, &e20));
        assert!(!all_equal(&e20, &e02));

        // Exact agreement with pervasive `a == b` reduced by `.all()` for same shapes.
        let palette = [0.0_f32, -0.0_f32, 1.0_f32, -1.0_f32, f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
        for &x in &palette {
            let tx = from_flat(vec![x], &[1]).unwrap();
            let self_pervasive = all(&bin(tx.clone(), crate::BinOp::Identity, tx.clone()).unwrap()).unwrap();
            assert_eq!(all_equal(&tx, &tx), self_pervasive, "self alias for {x:?}");
            for &y in &palette {
                let ty = from_flat(vec![y], &[1]).unwrap();
                let pair_pervasive = all(&bin(tx.clone(), crate::BinOp::Identity, ty.clone()).unwrap()).unwrap();
                assert_eq!(all_equal(&tx, &ty), pair_pervasive, "pair ({x:?}, {y:?})");
            }
        }
    }
}
