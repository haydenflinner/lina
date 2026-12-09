//! `std::tensor` -- N-D `f32` tensors on Burn's Flex backend.
//!
//! `Tensor` is a real `Val` variant (`vm::val::Tensor` wrapping a dynamic-rank
//! `burn` primitive), not a `#[mimas] struct`, so this module is only the native
//! surface: constructors, shape/linalg/activation methods, and `to_list`/`item`
//! to get values back out. All actual burn contact is in `vm::tensor`; every
//! fallible op surfaces as `Raised` (`t.reshape(..)!` style) rather than a panic.
//!
//! Elementwise `+ - * / %` on tensors (and tensor-scalar broadcast) come from
//! `Val::bin`, not natives, so `w * 0.5` and `a + b` just work in mimas code.

use macros::native;
use vm::{
    Ctx, Val,
    api::Api,
    conversion::{Raisable, TensorTy},
    tensor as bt,
};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    // before any `add`/`add_method` below -- parameter/return types resolve
    // `Tensor` through the registry eagerly.
    api.add_adt::<TensorTy>();
    {
        let mut m = api.module("std::tensor");
        m.add(tensor);
        m.add(zeros);
        m.add(ones);
        m.add(full);
        m.add(randn);
        m.add(eye);
        m.add(arange);
        m.add(iota);
        m.add(cat);
        m.add(stack);
    }
    api.add_method(shape);
    api.add_method(rank);
    api.add_method(numel);
    api.add_method(reshape);
    api.add_method(t);
    api.add_method_named("trans", t);
    api.add_method(swap_dims);
    api.add_method(permute);
    api.add_method(unsqueeze);
    api.add_method(squeeze);
    api.add_method(flatten);
    api.add_method(matmul);
    api.add_method(dot);
    api.add_method(sum);
    api.add_method(mean);
    api.add_method(sum_dim);
    api.add_method(mean_dim);
    api.add_method(max);
    api.add_method(min);
    api.add_method(argmax);
    api.add_method(relu);
    api.add_method(sigmoid);
    api.add_method(gelu);
    api.add_method(tanh);
    api.add_method(exp);
    api.add_method(log);
    api.add_method(sqrt);
    api.add_method(abs);
    api.add_method(neg);
    api.add_method(sin);
    api.add_method(cos);
    api.add_method(powf);
    api.add_method(softmax);
    api.add_method(log_softmax);
    api.add_method(to_list);
    api.add_method(item);
    // masks/indexing (Uiua-flavored: comparisons themselves are the pervasive
    // `==`/`!=`/`<`/`>`/`<=`/`>=` operators, not methods)
    api.add_method(slice);
    api.add_method(select);
    api.add_method(rows);
    api.add_method(unfold);
    api.add_method(argsort);
    api.add_method(topk);
    api.add_method(mask_fill);
    api.add_method(mask_where);
    api.add_method(nonzero);
    api.add_method(all);
    api.add_method(any);
    api.add_method(inf);
    api.add_method(sup);
    // scan / order / tiling
    api.add_method(cumsum);
    api.add_method(cumprod);
    api.add_method(reverse);
    api.add_method(repeat);
    api.add_method(expand);
    api.add_method(sort);
    api.add_method(floor);
    api.add_method(ceil);
    api.add_method(round);
    api.add_method(sign);
    api.add_method(erf);
    // Vector-calculus (∇) & spectral (FFT) operators on N-D Tensors
    api.add_method(differentiate);
    api.add_method(diff);
    api.add_method(grad_mag);
    api.add_method(laplacian);
    api.add_method(div);
    api.add_method(fft);
    api.add_method(ifft);
    api.add_method(spectrum);
    // APL / Vector Pascal array algebra: Kronecker (`A ⊠ B`), outer, product (`∏ t`), scan
    api.add_method(kron);
    api.add_method_named("tensor", kron);
    api.add_method(outer);
    api.add_method(product);
    api.add_method(prod_dim);
    api.add_method_named("scan_add", cumsum);
    api.add_method_named("scan_mul", cumprod);
    // The order-sensitive ops ride `AscDesc`, not a bare bool — shipped as
    // library source so `Tensor` (registered above) resolves.
    // r[impl mimas.std.order-tensor]
    api.library.add_source(
        "<std::tensor::opp>",
        r#"// `AscDesc::Desc.sort(t, 0)` is `t.sort(0, true)` with its direction
// named by the opp — the same convention `AscDesc::Asc.rank` sets for arrays.
use std::tensor::Tensor;

impl AscDesc {
    /// `t` sorted along `dim` in this order.
    fn sort(self, t: Tensor, dim: int) -> Tensor {
        t.sort(dim, self == AscDesc::Desc)!
    }
    /// The flat per-slice sort indices along `dim` in this order.
    fn argsort(self, t: Tensor, dim: int) -> [int] {
        t.argsort(dim, self == AscDesc::Desc)!
    }
}
"#,
    );
}

/// Walk a nested mimas list into `(flat, dims)` for `from_flat`. Every row must
/// agree on width at every depth (a rectangular nest); ints promote to f32.
fn nested(v: Val) -> Result<(Vec<f32>, Vec<usize>), String> {
    let mut flat = Vec::new();
    let mut dims: Vec<usize> = Vec::new();
    fn walk<'gc>(
        v: Val<'gc>,
        depth: usize,
        dims: &mut Vec<usize>,
        flat: &mut Vec<f32>,
    ) -> Result<(), String> {
        if v.is_seq() {
            let n = v.seq_len().unwrap();
            match dims.get_mut(depth) {
                Some(d) if *d == n => {}
                Some(d) => {
                    return Err(format!(
                        "ragged array: dim {depth} has length {n}, expected {d}"
                    ));
                }
                None => dims.push(n),
            }
            for i in 0..n {
                walk(v.seq_get(i).unwrap(), depth + 1, dims, flat)?;
            }
            Ok(())
        } else if let Some(f) = v.as_float().or_else(|| v.as_int().map(|i| i as f64)) {
            if dims.len() != depth {
                return Err("ragged array: scalar at a different depth than siblings".into());
            }
            flat.push(f as f32);
            Ok(())
        } else {
            Err("tensor() takes nested lists of numbers".into())
        }
    }
    walk(v, 0, &mut dims, &mut flat)?;
    Ok((flat, dims))
}

/// Rebuild a nested mimas list of `Val::Float`s from `(flat, dims)`.
fn unnest<'gc>(ctx: Ctx<'gc>, flat: &[f32], dims: &[usize]) -> Val<'gc> {
    fn go<'gc>(ctx: Ctx<'gc>, flat: &mut std::slice::Iter<'_, f32>, dims: &[usize]) -> Val<'gc> {
        if dims.is_empty() {
            return Val::Float(*flat.next().unwrap() as f64);
        }
        let items: Vec<Val<'gc>> = (0..dims[0]).map(|_| go(ctx, flat, &dims[1..])).collect();
        ctx.array_val(items)
    }
    let mut it = flat.iter();
    go(ctx, &mut it, dims)
}

fn wrap<'gc>(ctx: Ctx<'gc>, r: Result<bt::Prim, String>) -> Raisable<vm::Tensor<'gc>> {
    r.map(|p| ctx.new_tensor(p)).into()
}

// -- constructors -------------------------------------------------------------

/// `tensor([[1, 2], [3, 4]])` -- a rank-N tensor from nested lists (ints promote
/// to f32). `tensor(1.5)` is a rank-0 scalar tensor.
#[native]
fn tensor<'gc>(ctx: Ctx<'gc>, data: Val<'gc>) -> Raisable<vm::Tensor<'gc>> {
    let r = nested(data).and_then(|(flat, dims)| bt::from_flat(flat, &dims));
    wrap(ctx, r)
}

/// `zeros([4, 8])` / `zeros([2, 3, 4])` -- an all-zeros tensor of the shape.
#[native]
fn zeros<'gc>(ctx: Ctx<'gc>, shape: Vec<i64>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, dims_of(&shape).and_then(|d| bt::zeros(&d)))
}

/// `ones([4, 8])`.
#[native]
fn ones<'gc>(ctx: Ctx<'gc>, shape: Vec<i64>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, dims_of(&shape).and_then(|d| bt::ones(&d)))
}

/// `full([4, 8], 0.5)` -- every element set to `value`.
#[native]
fn full<'gc>(ctx: Ctx<'gc>, shape: Vec<i64>, value: f64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, dims_of(&shape).and_then(|d| bt::full(&d, value)))
}

/// `randn([4, 8])` -- standard-normal samples.
#[native]
fn randn<'gc>(ctx: Ctx<'gc>, shape: Vec<i64>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, dims_of(&shape).and_then(|d| bt::randn(&d)))
}

/// `eye(4)` -- the rank-2 identity matrix.
#[native]
fn eye<'gc>(ctx: Ctx<'gc>, n: i64) -> Raisable<vm::Tensor<'gc>> {
    let r = if n <= 0 {
        Err(format!("eye({n}) needs a positive size"))
    } else {
        bt::eye(n as usize)
    };
    wrap(ctx, r)
}

/// `arange(6)` -- `[0, 1, 2, 3, 4, 5]` as a rank-1 float tensor.
#[native]
fn arange<'gc>(ctx: Ctx<'gc>, n: i64) -> Raisable<vm::Tensor<'gc>> {
    let r = if n < 0 {
        Err(format!("arange({n}) needs a non-negative length"))
    } else {
        bt::from_flat((0..n).map(|i| i as f32).collect(), &[n as usize])
    };
    wrap(ctx, r)
}

/// `iota(shape, dim)` -- Vector Pascal's multi-dimensional index tensor: every
/// element at coordinate `[i0, ..., id, ...]` equals `id.to_float()`.
#[native]
fn iota<'gc>(ctx: Ctx<'gc>, shape: Vec<i64>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    let inner = || -> Result<bt::Prim, String> {
        let dims = dims_of(&shape)?;
        let d = dim as usize;
        if dim < 0 || d >= dims.len() {
            return Err(format!("iota: dim {dim} out of range for rank {}", dims.len()));
        }
        let total: usize = dims.iter().product();
        let strides = strides_of(&dims);
        let stride = strides[d];
        let len = dims[d];
        let outer = stride * len;
        let mut flat = Vec::with_capacity(total);
        for idx in 0..total {
            let coord = (idx % outer) / stride;
            flat.push(coord as f32);
        }
        bt::from_flat(flat, &dims)
    };
    wrap(ctx, inner())
}

/// `cat([a, b], 0)` -- concatenate along an existing dim.
#[native]
fn cat<'gc>(ctx: Ctx<'gc>, tensors: Vec<vm::Tensor<'gc>>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    let prims = tensors.iter().map(|t| t.inner()).collect();
    wrap(ctx, bt::cat(prims, dim.max(0) as usize))
}

/// `stack([a, b], 0)` -- like `cat` on a *new* dim: each tensor is unsqueezed at
/// `dim` first, so stacking two `[3]` vectors gives `[2, 3]`.
#[native]
fn stack<'gc>(ctx: Ctx<'gc>, tensors: Vec<vm::Tensor<'gc>>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    let d = dim.max(0) as usize;
    let r = tensors
        .iter()
        .map(|t| bt::unsqueeze(t.inner(), d))
        .collect::<Result<Vec<_>, _>>()
        .and_then(|ps| bt::cat(ps, d));
    wrap(ctx, r)
}

fn dims_of(shape: &[i64]) -> Result<Vec<usize>, String> {
    shape
        .iter()
        .map(|&d| {
            if d < 0 {
                Err(format!("negative dim {d}"))
            } else {
                Ok(d as usize)
            }
        })
        .collect()
}

// -- metadata -------------------------------------------------------------------

/// `t.shape()` -> `[int]` -- the dims, e.g. `[784, 128]`. `where` clauses compare
/// these: `where x.shape() == [784]` checks at the fn boundary.
#[native]
fn shape(t: vm::Tensor) -> Vec<i64> {
    bt::dims(&t.inner()).iter().map(|&d| d as i64).collect()
}

/// `t.rank()` -> `int` -- the number of dims.
#[native]
fn rank(t: vm::Tensor) -> i64 {
    bt::rank(&t.inner()) as i64
}

/// `t.numel()` -> `int` -- the total element count.
#[native]
fn numel(t: vm::Tensor) -> i64 {
    bt::numel(&t.inner()) as i64
}

// -- shape ops --------------------------------------------------------------------

/// `t.reshape([4, 8])` -- same elements, new shape; sizes must multiply out.
#[native]
fn reshape<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, shape: Vec<i64>) -> Raisable<vm::Tensor<'gc>> {
    wrap(
        ctx,
        dims_of(&shape).and_then(|d| bt::reshape(t.inner(), &d)),
    )
}

/// `t.t()` -- matrix transpose (swaps the last two dims).
#[native]
fn t<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::t(t.inner()))
}

/// `t.swap_dims(0, 1)`.
#[native]
fn swap_dims<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, a: i64, b: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(
        ctx,
        bt::swap_dims(t.inner(), a.max(0) as usize, b.max(0) as usize),
    )
}

/// `t.permute([2, 0, 1])` -- rearrange dims into the given order.
#[native]
fn permute<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, axes: Vec<i64>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, dims_of(&axes).and_then(|a| bt::permute(t.inner(), &a)))
}

/// `t.unsqueeze(0)` -- insert a size-1 dim (row vector -> `[1, n]`).
#[native]
fn unsqueeze<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::unsqueeze(t.inner(), dim.max(0) as usize))
}

/// `t.squeeze(0)` -- drop a size-1 dim.
#[native]
fn squeeze<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::squeeze(t.inner(), dim.max(0) as usize))
}

/// `t.flatten()` -- collapse to rank 1.
#[native]
fn flatten<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::flatten(t.inner()))
}

// -- linalg ------------------------------------------------------------------------

/// `a.matmul(b)` -- matrix multiply (last two dims contract; leading dims broadcast).
/// `x.matmul(w)` for `x: [.., in]` and `w: [in, out]` gives `[.., out]`.
#[native]
fn matmul<'gc>(ctx: Ctx<'gc>, a: vm::Tensor<'gc>, b: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::matmul(a.inner(), b.inner()))
}

/// `a.dot(b)` -- 1-D inner product -> scalar tensor.
#[native]
fn dot<'gc>(ctx: Ctx<'gc>, a: vm::Tensor<'gc>, b: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    // `a ⋅ b` is contraction: the inner product on vectors, matmul on anything
    // higher -- one spelling for APL's `+.×`
    let (a, b) = (a.inner(), b.inner());
    if bt::dims(&a).len() == 1 && bt::dims(&b).len() == 1 {
        wrap(ctx, bt::dot(a, b))
    } else {
        wrap(ctx, bt::matmul(a, b))
    }
}

// -- reductions ----------------------------------------------------------------------

/// `t.sum()` -- total over every element (scalar tensor).
#[native]
fn sum<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::sum(t.inner()))
}

/// `t.mean()`.
#[native]
fn mean<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::mean(t.inner()))
}

/// `t.sum_dim(1)` -- reduce along `dim`; the dim stays at size 1.
#[native]
fn sum_dim<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::sum_dim(t.inner(), dim.max(0) as usize))
}

/// `t.mean_dim(1)`.
#[native]
fn mean_dim<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::mean_dim(t.inner(), dim.max(0) as usize))
}

/// `t.max()` / `t.min()` -- scalar extrema.
#[native]
fn max<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::max(t.inner()))
}

#[native]
fn min<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::min(t.inner()))
}

/// `t.argmax(1)` -- indices of the per-slice maxima along `dim` -> `[int]`.
#[native]
fn argmax(t: vm::Tensor, dim: i64) -> Raisable<Vec<i64>> {
    bt::argmax(&t.inner(), dim.max(0) as usize)
        .map(|(idx, _)| idx)
        .into()
}

// -- activations / elementwise math -----------------------------------------------------

#[native]
fn relu<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::relu(t.inner()))
}

#[native]
fn sigmoid<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::sigmoid(t.inner()))
}

#[native]
fn gelu<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::gelu(t.inner()))
}

#[native]
fn tanh<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::tanh(t.inner()))
}

#[native]
fn exp<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::exp(t.inner()))
}

#[native]
fn log<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::log(t.inner()))
}

#[native]
fn sqrt<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::sqrt(t.inner()))
}

#[native]
fn abs<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::abs(t.inner()))
}

#[native]
fn neg<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::neg(t.inner()))
}

#[native]
fn sin<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::sin(t.inner()))
}

#[native]
fn cos<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::cos(t.inner()))
}

/// `t.powf(2)` -- elementwise power.
#[native]
fn powf<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, s: f64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::powf(t.inner(), s))
}

/// `t.softmax()` / `t.softmax(1)` -- softmax along `dim` (last dim by default).
#[native]
fn softmax<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: Option<i64>) -> Raisable<vm::Tensor<'gc>> {
    let d = dim.map(|d| d.max(0) as usize).unwrap_or_else(|| {
        let r = bt::rank(&t.inner());
        r.saturating_sub(1)
    });
    wrap(ctx, bt::softmax(t.inner(), d))
}

/// `t.log_softmax(dim)` -- `log(softmax)`, numerically stabler for losses.
#[native]
fn log_softmax<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    dim: Option<i64>,
) -> Raisable<vm::Tensor<'gc>> {
    let d = dim.map(|d| d.max(0) as usize).unwrap_or_else(|| {
        let r = bt::rank(&t.inner());
        r.saturating_sub(1)
    });
    wrap(ctx, bt::log_softmax(t.inner(), d))
}

// -- back to lists ------------------------------------------------------------------------

// -- masks / indexing / scan ----------------------------------------------------------
//
// Comparisons aren't methods: `==`/`!=`/`<`/`>`/`<=`/`>=` are pervasive
// operators on tensors (`t > 0` is a 0.0/1.0 float mask, `t == u` is
// elementwise). These natives are the verbs masks feed.

/// `t.slice(dim, lo, hi)` -- `t[..., lo..hi, ...]`.
#[native]
fn slice<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    dim: i64,
    lo: i64,
    hi: i64,
) -> Raisable<vm::Tensor<'gc>> {
    wrap(
        ctx,
        bt::slice(
            t.inner(),
            dim.max(0) as usize,
            lo.max(0) as usize,
            hi.max(0) as usize,
        ),
    )
}

/// `t.select(dim, [i, j, ..])` -- gather positions along `dim` by index.
#[native]
fn select<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    dim: i64,
    idxs: Vec<i64>,
) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::select(t.inner(), dim.max(0) as usize, idxs))
}

/// `t.rows([i, j, ..])` -- `select(0, ..)`; `w.rows(tokens)` is an embedding
/// lookup (and `eye(k)!.rows(labels)` is one-hot).
#[native]
fn rows<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, idxs: Vec<i64>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::select(t.inner(), 0, idxs))
}

/// `t.unfold(dim, size, step)` -- sliding windows along `dim` (Uiua `stencil`'s
/// raw form); `[.., n, ..]` becomes `[.., n_windows, size, ..]`. Chain two dims
/// and reshape for im2col-style conv.
#[native]
fn unfold<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    dim: i64,
    size: i64,
    step: i64,
) -> Raisable<vm::Tensor<'gc>> {
    wrap(
        ctx,
        bt::unfold(
            t.inner(),
            dim.max(0) as usize,
            size.max(0) as usize,
            step.max(0) as usize,
        ),
    )
}

/// `t.argsort(dim, desc?)` -- flat list of the per-slice sort indices.
#[native]
fn argsort(t: vm::Tensor, dim: i64, desc: Option<bool>) -> Raisable<Vec<i64>> {
    bt::argsort(&t.inner(), dim.max(0) as usize, desc.unwrap_or(false)).into()
}

/// `t.topk(k)` / `t.topk(k, dim)` -- `(values_tensor, flat_index_list)`.
#[native]
fn topk<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    k: i64,
    dim: Option<i64>,
) -> Raisable<(vm::Tensor<'gc>, Vec<i64>)> {
    let d = dim
        .map(|d| d.max(0) as usize)
        .unwrap_or_else(|| bt::rank(&t.inner()) - 1);
    bt::topk(t.inner(), d, k.max(0) as usize)
        .map(|(v, i)| (ctx.new_tensor(v), i))
        .into()
}

/// `t.mask_fill(mask, v)` -- set `v` wherever `mask != 0`.
#[native]
fn mask_fill<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    mask: vm::Tensor<'gc>,
    v: f64,
) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::mask_fill(t.inner(), mask.inner(), v))
}

/// `t.mask_where(mask, src)` -- take `src`'s value wherever `mask != 0`.
#[native]
fn mask_where<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    mask: vm::Tensor<'gc>,
    src: vm::Tensor<'gc>,
) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::mask_where(t.inner(), mask.inner(), src.inner()))
}

/// `t.nonzero()` -- coordinates of nonzero cells, `[[i, j, ..]]` row-major.
#[native]
fn nonzero(t: vm::Tensor) -> Raisable<Vec<Vec<i64>>> {
    bt::nonzero(&t.inner()).into()
}

/// `t.all()` / `t.any()` -- collapse a mask to a bool (nonzero = truthy).
#[native]
fn all(t: vm::Tensor) -> Raisable<bool> {
    bt::all(&t.inner()).into()
}

#[native]
fn any(t: vm::Tensor) -> Raisable<bool> {
    bt::any(&t.inner()).into()
}

/// `⨅ t` / `⨆ t` -- the meet and join of a mask: `all` and `any` under their
/// reduction names, so `⨆⨅ (m == 3)` reads the same on a tensor as on a list.
#[native]
fn inf(t: vm::Tensor) -> Raisable<bool> {
    bt::all(&t.inner()).into()
}

#[native]
fn sup(t: vm::Tensor) -> Raisable<bool> {
    bt::any(&t.inner()).into()
}

/// `t.cumsum(dim)` / `t.cumprod(dim)` -- cumulative scan along `dim`.
#[native]
fn cumsum<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::cumsum(t.inner(), dim.max(0) as usize))
}

#[native]
fn cumprod<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::cumprod(t.inner(), dim.max(0) as usize))
}

/// `t.reverse(dim)` -- flip an axis.
#[native]
fn reverse<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::reverse(t.inner(), dim.max(0) as usize))
}

/// `t.repeat(dim, n)` -- tile `dim` `n` times.
#[native]
fn repeat<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64, n: i64) -> Raisable<vm::Tensor<'gc>> {
    wrap(
        ctx,
        bt::repeat(t.inner(), dim.max(0) as usize, n.max(0) as usize),
    )
}

/// `t.expand(shape)` -- broadcast size-1 dims out to `shape`.
#[native]
fn expand<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, shape: Vec<i64>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, dims_of(&shape).and_then(|d| bt::expand(t.inner(), &d)))
}

/// `t.sort(dim)` / `t.sort(dim, true)` -- values sorted along `dim`.
#[native]
fn sort<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
    dim: i64,
    desc: Option<bool>,
) -> Raisable<vm::Tensor<'gc>> {
    wrap(
        ctx,
        bt::sort(t.inner(), dim.max(0) as usize, desc.unwrap_or(false)),
    )
}

#[native]
fn floor<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::floor(t.inner()))
}

#[native]
fn ceil<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::ceil(t.inner()))
}

#[native]
fn round<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::round(t.inner()))
}

#[native]
fn sign<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::sign(t.inner()))
}

#[native]
fn erf<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    wrap(ctx, bt::erf(t.inner()))
}

/// `t.to_list()` -- back to nested mimas lists of floats. `Result<_, RtErr>`
/// rather than `Raisable` because `Val`'s type is `Unknown`, which would eat
/// the `!` unwrap -- a read failure (essentially unreachable on Flex) throws
/// as a runtime error instead.
#[native]
fn to_list<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Result<Val<'gc>, vm::RtErr> {
    let (flat, d) = bt::to_flat(&t.inner()).map_err(vm::RtErr::Custom)?;
    Ok(unnest(ctx, &flat, &d))
}

/// `t.item()` -- the single element of a numel-1 tensor as a `float`.
#[native]
fn item(t: vm::Tensor) -> Raisable<f64> {
    bt::item(&t.inner()).into()
}

// -- Vector-calculus (∇, Laplacian, Divergence) & Spectral (FFT) --------------

fn strides_of(dims: &[usize]) -> Vec<usize> {
    let mut s = vec![1usize; dims.len()];
    for i in (0..dims.len().saturating_sub(1)).rev() {
        s[i] = s[i + 1] * dims[i + 1];
    }
    s
}

/// Central finite difference along `axis` (one-sided at edges, 0 when len <= 1).
fn diff_axis(flat: &[f32], dims: &[usize], axis: usize) -> Vec<f32> {
    let n_total = flat.len();
    let mut out = vec![0.0f32; n_total];
    let len = dims[axis];
    if len <= 1 {
        return out;
    }
    let strides = strides_of(dims);
    let stride = strides[axis];
    let outer_block = stride * len;
    for idx in 0..n_total {
        let pos = (idx % outer_block) / stride;
        let v = if pos == 0 {
            flat[idx + stride] - flat[idx]
        } else if pos + 1 == len {
            flat[idx] - flat[idx - stride]
        } else {
            0.5 * (flat[idx + stride] - flat[idx - stride])
        };
        out[idx] = v;
    }
    out
}

/// `∇ t` / `t.differentiate()` -- discrete spatial gradient of an N-D tensor.
/// For 1D `[n]`, returns `[n]` (`∂t/∂x`). For rank `R >= 2` `[d0, d1, ...]`,
/// returns `[R, d0, d1, ...]` whose slice `k` is `∂t/∂x_k`.
#[native]
fn differentiate<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Result<vm::Tensor<'gc>, vm::RtErr> {
    let (flat, dims) = bt::to_flat(&t.inner()).map_err(vm::RtErr::Custom)?;
    if dims.is_empty() {
        let p = bt::from_flat(vec![0.0f32], &[]).map_err(vm::RtErr::Custom)?;
        return Ok(ctx.new_tensor(p));
    }
    if dims.len() == 1 {
        let g = diff_axis(&flat, &dims, 0);
        let p = bt::from_flat(g, &dims).map_err(vm::RtErr::Custom)?;
        return Ok(ctx.new_tensor(p));
    }
    let mut out = Vec::with_capacity(dims.len() * flat.len());
    for axis in 0..dims.len() {
        out.extend_from_slice(&diff_axis(&flat, &dims, axis));
    }
    let mut out_dims = Vec::with_capacity(dims.len() + 1);
    out_dims.push(dims.len());
    out_dims.extend_from_slice(&dims);
    let p = bt::from_flat(out, &out_dims).map_err(vm::RtErr::Custom)?;
    Ok(ctx.new_tensor(p))
}

/// `t.diff(dim)` -- central finite difference along axis `dim` (same shape as `t`).
#[native]
fn diff<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    let inner = || -> Result<bt::Prim, String> {
        let (flat, dims) = bt::to_flat(&t.inner())?;
        let d = dim as usize;
        if dim < 0 || d >= dims.len() {
            return Err(format!("diff: dim {dim} out of range for rank {}", dims.len()));
        }
        let g = diff_axis(&flat, &dims, d);
        bt::from_flat(g, &dims)
    };
    wrap(ctx, inner())
}

/// `t.grad_mag()` -- Euclidean gradient magnitude `‖∇ t‖₂` (same shape as `t`).
#[native]
fn grad_mag<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Result<vm::Tensor<'gc>, vm::RtErr> {
    let (flat, dims) = bt::to_flat(&t.inner()).map_err(vm::RtErr::Custom)?;
    let mut acc = vec![0.0f32; flat.len()];
    for axis in 0..dims.len() {
        let g = diff_axis(&flat, &dims, axis);
        for i in 0..flat.len() {
            acc[i] += g[i] * g[i];
        }
    }
    for v in &mut acc {
        *v = v.sqrt();
    }
    let p = bt::from_flat(acc, &dims).map_err(vm::RtErr::Custom)?;
    Ok(ctx.new_tensor(p))
}

/// `t.laplacian()` -- N-D discrete Laplacian `∇² t = Σ_k (t[i+e_k] - 2 t[i] + t[i-e_k])`
/// with zero-flux Neumann boundary clamping.
#[native]
fn laplacian<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Result<vm::Tensor<'gc>, vm::RtErr> {
    let (flat, dims) = bt::to_flat(&t.inner()).map_err(vm::RtErr::Custom)?;
    let n_total = flat.len();
    let mut out = vec![0.0f32; n_total];
    let strides = strides_of(&dims);
    for axis in 0..dims.len() {
        let len = dims[axis];
        if len <= 1 {
            continue;
        }
        let stride = strides[axis];
        let outer_block = stride * len;
        for idx in 0..n_total {
            let pos = (idx % outer_block) / stride;
            let prev = if pos == 0 { flat[idx] } else { flat[idx - stride] };
            let next = if pos + 1 == len { flat[idx] } else { flat[idx + stride] };
            out[idx] += prev - 2.0 * flat[idx] + next;
        }
    }
    let p = bt::from_flat(out, &dims).map_err(vm::RtErr::Custom)?;
    Ok(ctx.new_tensor(p))
}

/// `v.div()` -- discrete divergence `∇ · v` on a vector field of shape `[R, d0, ..., d_{R-1}]`,
/// returning scalar field `[d0, ..., d_{R-1}]`.
#[native]
fn div<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Raisable<vm::Tensor<'gc>> {
    let inner = || -> Result<bt::Prim, String> {
        let (flat, dims) = bt::to_flat(&t.inner())?;
        if dims.len() < 2 {
            return Err("div: expected vector-field tensor of shape [R, d0, ...]".into());
        }
        let comp = dims[0];
        let spatial = &dims[1..];
        if comp != spatial.len() {
            return Err(format!(
                "div: leading component dim {} does not match spatial rank {}",
                comp,
                spatial.len()
            ));
        }
        let slice_len: usize = spatial.iter().product();
        let mut out = vec![0.0f32; slice_len];
        for axis in 0..comp {
            let slice = &flat[axis * slice_len..(axis + 1) * slice_len];
            let d = diff_axis(slice, spatial, axis);
            for i in 0..slice_len {
                out[i] += d[i];
            }
        }
        bt::from_flat(out, spatial)
    };
    wrap(ctx, inner())
}

/// Cooley-Tukey radix-2 FFT (power-of-two) with exact DFT fallback for arbitrary N.
fn fft_1d(re_in: &[f64], im_in: &[f64], inverse: bool) -> (Vec<f64>, Vec<f64>) {
    let n = re_in.len();
    if n <= 1 {
        return (re_in.to_vec(), im_in.to_vec());
    }
    let sign = if inverse { 1.0f64 } else { -1.0f64 };
    if n.is_power_of_two() {
        let mut re = re_in.to_vec();
        let mut im = im_in.to_vec();
        // Bit-reversal permutation
        let mut j = 0usize;
        for i in 1..n {
            let mut bit = n >> 1;
            while (j & bit) != 0 {
                j ^= bit;
                bit >>= 1;
            }
            j ^= bit;
            if i < j {
                re.swap(i, j);
                im.swap(i, j);
            }
        }
        let mut len = 2usize;
        while len <= n {
            let ang = sign * 2.0 * std::f64::consts::PI / (len as f64);
            let wlen_re = ang.cos();
            let wlen_im = ang.sin();
            let half = len / 2;
            let mut i = 0usize;
            while i < n {
                let (mut w_re, mut w_im) = (1.0f64, 0.0f64);
                for k in 0..half {
                    let u_re = re[i + k];
                    let u_im = im[i + k];
                    let v_re = re[i + k + half] * w_re - im[i + k + half] * w_im;
                    let v_im = re[i + k + half] * w_im + im[i + k + half] * w_re;
                    re[i + k] = u_re + v_re;
                    im[i + k] = u_im + v_im;
                    re[i + k + half] = u_re - v_re;
                    im[i + k + half] = u_im - v_im;
                    let nw_re = w_re * wlen_re - w_im * wlen_im;
                    let nw_im = w_re * wlen_im + w_im * wlen_re;
                    w_re = nw_re;
                    w_im = nw_im;
                }
                i += len;
            }
            len <<= 1;
        }
        if inverse {
            let inv_n = 1.0 / (n as f64);
            for k in 0..n {
                re[k] *= inv_n;
                im[k] *= inv_n;
            }
        }
        return (re, im);
    }

    // Arbitrary-length exact DFT fallback
    let mut re = vec![0.0f64; n];
    let mut im = vec![0.0f64; n];
    let scale = if inverse { 1.0 / (n as f64) } else { 1.0 };
    for k in 0..n {
        let mut sr = 0.0;
        let mut si = 0.0;
        for t in 0..n {
            let ang = sign * 2.0 * std::f64::consts::PI * ((k * t) as f64) / (n as f64);
            let (s, c) = ang.sin_cos();
            sr += re_in[t] * c - im_in[t] * s;
            si += re_in[t] * s + im_in[t] * c;
        }
        re[k] = sr * scale;
        im[k] = si * scale;
    }
    (re, im)
}

/// `t.fft()` -- 1D Fast Fourier Transform along the last axis, returning `(re, im)`.
#[native]
fn fft<'gc>(
    ctx: Ctx<'gc>,
    t: vm::Tensor<'gc>,
) -> Result<(vm::Tensor<'gc>, vm::Tensor<'gc>), vm::RtErr> {
    let (flat, dims) = bt::to_flat(&t.inner()).map_err(vm::RtErr::Custom)?;
    if dims.is_empty() {
        let re = bt::from_flat(flat, &dims).map_err(vm::RtErr::Custom)?;
        let im = bt::zeros(&dims).map_err(vm::RtErr::Custom)?;
        return Ok((ctx.new_tensor(re), ctx.new_tensor(im)));
    }
    let n = *dims.last().unwrap();
    let rows = flat.len() / n.max(1);
    let mut out_re = Vec::with_capacity(flat.len());
    let mut out_im = Vec::with_capacity(flat.len());
    let zeros = vec![0.0f64; n];
    for r in 0..rows {
        let row: Vec<f64> = flat[r * n..(r + 1) * n].iter().map(|&v| v as f64).collect();
        let (re, im) = fft_1d(&row, &zeros, false);
        out_re.extend(re.into_iter().map(|v| v as f32));
        out_im.extend(im.into_iter().map(|v| v as f32));
    }
    let p_re = bt::from_flat(out_re, &dims).map_err(vm::RtErr::Custom)?;
    let p_im = bt::from_flat(out_im, &dims).map_err(vm::RtErr::Custom)?;
    Ok((ctx.new_tensor(p_re), ctx.new_tensor(p_im)))
}

/// `re.ifft(im)` -- inverse 1D FFT along the last axis, returning `(re, im)`.
#[native]
fn ifft<'gc>(
    ctx: Ctx<'gc>,
    re_t: vm::Tensor<'gc>,
    im_t: vm::Tensor<'gc>,
) -> Raisable<(vm::Tensor<'gc>, vm::Tensor<'gc>)> {
    let inner = || -> Result<(vm::Tensor<'gc>, vm::Tensor<'gc>), String> {
        let (f_re, d_re) = bt::to_flat(&re_t.inner())?;
        let (f_im, d_im) = bt::to_flat(&im_t.inner())?;
        if d_re != d_im {
            return Err(format!("ifft: shape mismatch {d_re:?} vs {d_im:?}"));
        }
        if d_re.is_empty() {
            let p_re = bt::from_flat(f_re, &d_re)?;
            let p_im = bt::from_flat(f_im, &d_im)?;
            return Ok((ctx.new_tensor(p_re), ctx.new_tensor(p_im)));
        }
        let n = *d_re.last().unwrap();
        let rows = f_re.len() / n.max(1);
        let mut out_re = Vec::with_capacity(f_re.len());
        let mut out_im = Vec::with_capacity(f_im.len());
        for r in 0..rows {
            let rr: Vec<f64> = f_re[r * n..(r + 1) * n].iter().map(|&v| v as f64).collect();
            let ri: Vec<f64> = f_im[r * n..(r + 1) * n].iter().map(|&v| v as f64).collect();
            let (re, im) = fft_1d(&rr, &ri, true);
            out_re.extend(re.into_iter().map(|v| v as f32));
            out_im.extend(im.into_iter().map(|v| v as f32));
        }
        let p_re = bt::from_flat(out_re, &d_re)?;
        let p_im = bt::from_flat(out_im, &d_im)?;
        Ok((ctx.new_tensor(p_re), ctx.new_tensor(p_im)))
    };
    inner().into()
}

/// `t.spectrum()` -- magnitude spectrum `|FFT(t)|` along the last axis.
#[native]
fn spectrum<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Result<vm::Tensor<'gc>, vm::RtErr> {
    let (flat, dims) = bt::to_flat(&t.inner()).map_err(vm::RtErr::Custom)?;
    if dims.is_empty() {
        let out: Vec<f32> = flat.into_iter().map(|v| v.abs()).collect();
        let p = bt::from_flat(out, &dims).map_err(vm::RtErr::Custom)?;
        return Ok(ctx.new_tensor(p));
    }
    let n = *dims.last().unwrap();
    let rows = flat.len() / n.max(1);
    let mut out = Vec::with_capacity(flat.len());
    let zeros = vec![0.0f64; n];
    for r in 0..rows {
        let row: Vec<f64> = flat[r * n..(r + 1) * n].iter().map(|&v| v as f64).collect();
        let (re, im) = fft_1d(&row, &zeros, false);
        for k in 0..n {
            out.push((re[k] * re[k] + im[k] * im[k]).sqrt() as f32);
        }
    }
    let p = bt::from_flat(out, &dims).map_err(vm::RtErr::Custom)?;
    Ok(ctx.new_tensor(p))
}

/// `a.kron(b)` / `a ⊠ b` -- generalized N-dimensional Kronecker product.
/// Aligns ranks by prepending size-1 axes, then produces shape `[a_k * b_k]`
/// where each entry `(i_k * b_k + j_k)` equals `a[i] * b[j]`.
#[native]
fn kron<'gc>(
    ctx: Ctx<'gc>,
    a: vm::Tensor<'gc>,
    b: vm::Tensor<'gc>,
) -> Raisable<vm::Tensor<'gc>> {
    let inner = || -> Result<bt::Prim, String> {
        let (fa, da) = bt::to_flat(&a.inner())?;
        let (fb, db) = bt::to_flat(&b.inner())?;
        let rank = da.len().max(db.len());
        if rank == 0 {
            return bt::from_flat(vec![fa[0] * fb[0]], &[]);
        }
        let mut pa = vec![1usize; rank - da.len()];
        pa.extend_from_slice(&da);
        let mut pb = vec![1usize; rank - db.len()];
        pb.extend_from_slice(&db);
        let out_dims: Vec<usize> = (0..rank).map(|k| pa[k] * pb[k]).collect();
        let sa = strides_of(&pa);
        let sb = strides_of(&pb);
        let so = strides_of(&out_dims);
        let total: usize = out_dims.iter().product();
        let mut out = Vec::with_capacity(total);
        for idx in 0..total {
            let mut rem = idx;
            let mut ia = 0usize;
            let mut ib = 0usize;
            for k in 0..rank {
                let coord = rem / so[k];
                rem %= so[k];
                let ca = coord / pb[k];
                let cb = coord % pb[k];
                ia += ca * sa[k];
                ib += cb * sb[k];
            }
            out.push(fa[ia] * fb[ib]);
        }
        bt::from_flat(out, &out_dims)
    };
    wrap(ctx, inner())
}

/// `a.outer(b)` -- 1D outer product `[m] x [n] -> [m, n]`.
#[native]
fn outer<'gc>(
    ctx: Ctx<'gc>,
    a: vm::Tensor<'gc>,
    b: vm::Tensor<'gc>,
) -> Raisable<vm::Tensor<'gc>> {
    let inner = || -> Result<bt::Prim, String> {
        let (fa, da) = bt::to_flat(&a.inner())?;
        let (fb, db) = bt::to_flat(&b.inner())?;
        if da.len() != 1 || db.len() != 1 {
            return Err(format!("outer: expected two 1D tensors, got {da:?} and {db:?}"));
        }
        let m = da[0];
        let n = db[0];
        let mut out = Vec::with_capacity(m * n);
        for i in 0..m {
            for j in 0..n {
                out.push(fa[i] * fb[j]);
            }
        }
        bt::from_flat(out, &[m, n])
    };
    wrap(ctx, inner())
}

/// `t.product()` / `∏ t` -- product of every element in `t` as a scalar tensor.
#[native]
fn product<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>) -> Result<vm::Tensor<'gc>, vm::RtErr> {
    let (flat, _) = bt::to_flat(&t.inner()).map_err(vm::RtErr::Custom)?;
    let prod: f32 = flat.iter().copied().product();
    let p = bt::from_flat(vec![prod], &[]).map_err(vm::RtErr::Custom)?;
    Ok(ctx.new_tensor(p))
}

/// `t.prod_dim(dim)` -- product reduction along `dim` (keeping size 1 at `dim`, matching `sum_dim`).
#[native]
fn prod_dim<'gc>(ctx: Ctx<'gc>, t: vm::Tensor<'gc>, dim: i64) -> Raisable<vm::Tensor<'gc>> {
    let inner = || -> Result<bt::Prim, String> {
        let (flat, dims) = bt::to_flat(&t.inner())?;
        let d = dim as usize;
        if dim < 0 || d >= dims.len() {
            return Err(format!("prod_dim: dim {dim} out of range for rank {}", dims.len()));
        }
        let mut out_dims = dims.clone();
        out_dims[d] = 1;
        let out_total: usize = out_dims.iter().product();
        let strides = strides_of(&dims);
        let out_strides = strides_of(&out_dims);
        let mut out = vec![1.0f32; out_total];
        for idx in 0..flat.len() {
            let mut rem = idx;
            let mut oidx = 0usize;
            for k in 0..dims.len() {
                let c = rem / strides[k];
                rem %= strides[k];
                if k != d {
                    oidx += c * out_strides[k];
                }
            }
            out[oidx] *= flat[idx];
        }
        bt::from_flat(out, &out_dims)
    };
    wrap(ctx, inner())
}
