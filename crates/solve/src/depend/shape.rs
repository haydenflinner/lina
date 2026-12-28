//! Symbolic and concrete shape elaboration built on the shared [`super::core`] NbE engine.
//!
//! All dimension comparisons go through [`ElabCtx::prove_eq`] (NbE conversion + bounded affine
//! algebra + assumed `where`/`if` equality facts). Dynamic shapes never fabricate static proof.

use super::core::{
    ElabCtx, EvalBudget, Evidence, Neutral, PureBinaryOp, Val, eval_binary, format_val,
};

pub(crate) type Shape = Vec<Val>;
pub(crate) type ShapeEv = Evidence<Shape>;

/// Structured diagnostic payload returned by shape elaboration rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ShapeError {
    pub msg: String,
    pub label: String,
    pub help: String,
}

impl ShapeError {
    fn new(
        msg: impl Into<String>,
        label: impl Into<String>,
        help: impl Into<String>,
    ) -> Self {
        Self {
            msg: msg.into(),
            label: label.into(),
            help: help.into(),
        }
    }
}

/// Format a shape using human-readable binder names from `ctx` where available.
pub(crate) fn format_shape(shape: &[Val], ctx: &ElabCtx) -> String {
    let parts: Vec<String> = shape.iter().map(|d| format_dim(d, ctx)).collect();
    format!("[{}]", parts.join(", "))
}

pub(crate) fn format_dim(dim: &Val, ctx: &ElabCtx) -> String {
    match dim {
        Val::Int(n) => n.to_string(),
        Val::Neu(Neutral::Var(lvl)) => ctx
            .names
            .get(lvl.0)
            .and_then(|n| n.as_deref())
            .map(str::to_string)
            .unwrap_or_else(|| format!("${}", lvl.0)),
        Val::Neu(Neutral::Binary(op, l, r)) => {
            let sym = match op {
                PureBinaryOp::Add => "+",
                PureBinaryOp::Sub => "-",
                PureBinaryOp::Mul => "*",
                _ => "?",
            };
            format!("{} {sym} {}", format_dim(l, ctx), format_dim(r, ctx))
        }
        other => format_val(other),
    }
}

/// Reject statically negative extents (e.g. `zeros([-1, 2])` or `where a == -1; zeros([a, 2])`).
pub(crate) fn check_non_negative_dims(shape: &[Val], ctx: &ElabCtx, op: &str) -> Result<(), ShapeError> {
    for (i, d) in shape.iter().enumerate() {
        if let Some(n) = ctx.known_int(d)
            && n < 0
        {
            return Err(ShapeError::new(
                format!("negative dimension `{n}` in `{op}` shape {}", format_shape(shape, ctx)),
                format!("axis {i} has negative extent {n}"),
                "tensor dimensions must be non-negative integers".to_string(),
            ));
        }
    }
    Ok(())
}

/// Require two dimensions to be provably equal; otherwise produce a diagnostic.
fn require_dim_eq(
    ctx: &ElabCtx,
    lhs: &Val,
    rhs: &Val,
    op: &str,
    context_msg: &str,
) -> Result<(), ShapeError> {
    match ctx.prove_eq(lhs, rhs) {
        Ok(Some(true)) => Ok(()),
        Ok(Some(false)) => Err(ShapeError::new(
            format!(
                "incompatible shapes in `{op}`: {context_msg} (`{}` != `{}`)",
                format_dim(lhs, ctx),
                format_dim(rhs, ctx)
            ),
            format!("expected `{}`, found `{}`", format_dim(lhs, ctx), format_dim(rhs, ctx)),
            "align the contracting/matching dimensions before calling this operation".to_string(),
        )),
        Ok(None) => Err(ShapeError::new(
            format!(
                "cannot prove equal dimensions in `{op}`: {context_msg} (`{}` vs `{}`)",
                format_dim(lhs, ctx),
                format_dim(rhs, ctx)
            ),
            format!(
                "`{}` and `{}` are not proved equal",
                format_dim(lhs, ctx),
                format_dim(rhs, ctx)
            ),
            format!(
                "add a guard (`if {} == {}`) or `where` contract, or accept dynamic `Tensor` inputs",
                format_dim(lhs, ctx),
                format_dim(rhs, ctx)
            ),
        )),
        Err(e) => Err(ShapeError::new(
            format!("normalization failed in `{op}`: {e}"),
            e.to_string(),
            "simplify the dimension expression so it terminates within the normalization budget"
                .to_string(),
        )),
    }
}

/// Right-aligned NumPy/Burn broadcast of two shapes.
pub(crate) fn infer_broadcast(
    ctx: &ElabCtx,
    lhs: &ShapeEv,
    rhs: &ShapeEv,
    op: &str,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(a), Evidence::Static(b)) = (lhs, rhs) else {
        return Ok(Evidence::dynamic(format!("dynamic operand in `{op}`")));
    };
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    for i in 0..rank {
        let da = a.len().checked_sub(rank - i).and_then(|idx| a.get(idx));
        let db = b.len().checked_sub(rank - i).and_then(|idx| b.get(idx));
        match (da, db) {
            (Some(x), Some(y)) => {
                if matches!(ctx.prove_eq(x, &Val::Int(1)), Ok(Some(true))) {
                    out.push(y.clone());
                } else if matches!(ctx.prove_eq(y, &Val::Int(1)), Ok(Some(true))) {
                    out.push(x.clone());
                } else {
                    require_dim_eq(
                        ctx,
                        x,
                        y,
                        op,
                        &format!("{} vs {}", format_shape(a, ctx), format_shape(b, ctx)),
                    )?;
                    out.push(x.clone());
                }
            }
            (Some(x), None) => out.push(x.clone()),
            (None, Some(y)) => out.push(y.clone()),
            (None, None) => {}
        }
    }
    Ok(Evidence::Static(out))
}

/// Right-aligned 3-way NumPy/Burn broadcast (e.g. `t.mask_where(mask, src)`).
///
/// When all three shapes are static, returns their static 3-way broadcast shape.
/// When exactly two shapes are static, checks pairwise broadcast compatibility of those two
/// (necessary for any runtime value of the third operand) and degrades the output to dynamic
/// so no static output shape is fabricated.
/// When fewer than two shapes are static, degrades to dynamic.
pub(crate) fn infer_broadcast3(
    ctx: &ElabCtx,
    a: &ShapeEv,
    b: &ShapeEv,
    c: &ShapeEv,
    op: &str,
) -> Result<ShapeEv, ShapeError> {
    match (a, b, c) {
        (Evidence::Static(_), Evidence::Static(_), Evidence::Static(_)) => {
            let ab = infer_broadcast(ctx, a, b, op)?;
            infer_broadcast(ctx, &ab, c, op)
        }
        (Evidence::Static(_), Evidence::Static(_), Evidence::Dynamic { .. }) => {
            let _ = infer_broadcast(ctx, a, b, op)?;
            Ok(Evidence::dynamic(format!("dynamic operand in `{op}`")))
        }
        (Evidence::Static(_), Evidence::Dynamic { .. }, Evidence::Static(_)) => {
            let _ = infer_broadcast(ctx, a, c, op)?;
            Ok(Evidence::dynamic(format!("dynamic operand in `{op}`")))
        }
        (Evidence::Dynamic { .. }, Evidence::Static(_), Evidence::Static(_)) => {
            let _ = infer_broadcast(ctx, b, c, op)?;
            Ok(Evidence::dynamic(format!("dynamic operand in `{op}`")))
        }
        _ => Ok(Evidence::dynamic(format!("dynamic operand in `{op}`"))),
    }
}

/// `matmul`: `[...b1, m, k] × [...b2, k, n] -> [...broadcast(b1, b2), m, n]`.
/// Mirrors `vm::tensor::matmul`: both operands must have rank >= 2.
pub(crate) fn infer_matmul(
    ctx: &ElabCtx,
    lhs: &ShapeEv,
    rhs: &ShapeEv,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(a), Evidence::Static(b)) = (lhs, rhs) else {
        return Ok(Evidence::dynamic("dynamic tensor shape in `matmul`"));
    };
    if a.len() < 2 || b.len() < 2 {
        return Err(ShapeError::new(
            format!(
                "incompatible shapes in `matmul`: {} × {} (rank must be >= 2)",
                format_shape(a, ctx),
                format_shape(b, ctx)
            ),
            format!("expected rank >= 2, got {} × {}", a.len(), b.len()),
            "use `.dot()` for 1-D inner products or reshape to rank >= 2".to_string(),
        ));
    }
    let ka = &a[a.len() - 1];
    let kb = &b[b.len() - 2];
    let desc = format!("{} × {}", format_shape(a, ctx), format_shape(b, ctx));
    require_dim_eq(ctx, ka, kb, "matmul", &desc)?;

    let batch_a = Evidence::Static(a[..a.len() - 2].to_vec());
    let batch_b = Evidence::Static(b[..b.len() - 2].to_vec());
    let mut out = match infer_broadcast(ctx, &batch_a, &batch_b, "matmul")? {
        Evidence::Static(batch) => batch,
        Evidence::Dynamic { reason } => return Ok(Evidence::Dynamic { reason }),
    };
    out.push(a[a.len() - 2].clone());
    out.push(b[b.len() - 1].clone());
    Ok(Evidence::Static(out))
}

/// `kron` / `⊠`: generalized N-dimensional Kronecker product.
/// Aligns ranks by prepending size-1 axes, then multiplies axis extents `[a_k * b_k]`.
pub(crate) fn infer_kron(
    ctx: &ElabCtx,
    lhs: &ShapeEv,
    rhs: &ShapeEv,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(a), Evidence::Static(b)) = (lhs, rhs) else {
        return Ok(Evidence::dynamic("dynamic tensor shape in `⊠`"));
    };
    let rank = a.len().max(b.len());
    let mut out = Vec::with_capacity(rank);
    let mut budget = EvalBudget::new(ctx.limits);
    for i in 0..rank {
        let da = a.len().checked_sub(rank - i).and_then(|idx| a.get(idx));
        let db = b.len().checked_sub(rank - i).and_then(|idx| b.get(idx));
        let dim = match (da, db) {
            (Some(x), Some(y)) => eval_binary(
                PureBinaryOp::Mul,
                x.clone(),
                y.clone(),
                &ctx.metas,
                &mut budget,
            )
            .map_err(|e| {
                ShapeError::new(
                    format!("normalization failed in `⊠`: {e}"),
                    e.to_string(),
                    "simplify the dimension expression so it terminates within the normalization budget"
                        .to_string(),
                )
            })?,
            (Some(x), None) => x.clone(),
            (None, Some(y)) => y.clone(),
            (None, None) => Val::Int(1),
        };
        out.push(dim);
    }
    Ok(Evidence::Static(out))
}

/// `dot`: `[k] . [k] -> [1]`, or delegates to `matmul` for higher ranks.
pub(crate) fn infer_dot(
    ctx: &ElabCtx,
    lhs: &ShapeEv,
    rhs: &ShapeEv,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(a), Evidence::Static(b)) = (lhs, rhs) else {
        return Ok(Evidence::dynamic("dynamic tensor shape in `dot`"));
    };
    if a.len() == 1 && b.len() == 1 {
        let desc = format!("{} ⋅ {}", format_shape(a, ctx), format_shape(b, ctx));
        require_dim_eq(ctx, &a[0], &b[0], "dot", &desc)?;
        return Ok(Evidence::Static(vec![Val::Int(1)]));
    }
    infer_matmul(ctx, lhs, rhs)
}

/// `t` / `trans`: swaps the last two axes of a tensor with rank >= 2.
pub(crate) fn infer_transpose(ctx: &ElabCtx, input: &ShapeEv) -> Result<ShapeEv, ShapeError> {
    let Evidence::Static(s) = input else {
        return Ok(Evidence::dynamic("dynamic tensor shape in `t`"));
    };
    if s.len() < 2 {
        return Err(ShapeError::new(
            format!("cannot transpose rank-{} tensor {}", s.len(), format_shape(s, ctx)),
            "expected rank >= 2".to_string(),
            "transpose swaps the last two axes".to_string(),
        ));
    }
    let mut out = s.clone();
    let n = out.len();
    out.swap(n - 2, n - 1);
    Ok(Evidence::Static(out))
}

/// `swap_dims(d1, d2)`.
pub(crate) fn infer_swap_dims(
    ctx: &ElabCtx,
    input: &ShapeEv,
    d1: Option<i64>,
    d2: Option<i64>,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(a), Some(b)) = (input, d1, d2) else {
        return Ok(Evidence::dynamic("dynamic shape or axis in `swap_dims`"));
    };
    let rank = s.len() as i64;
    if a < 0 || a >= rank || b < 0 || b >= rank {
        return Err(ShapeError::new(
            format!(
                "`swap_dims({a}, {b})` out of range for rank-{rank} shape {}",
                format_shape(s, ctx)
            ),
            format!("axes must be in 0..{rank}"),
            "supply valid axis indices".to_string(),
        ));
    }
    let mut out = s.clone();
    out.swap(a as usize, b as usize);
    Ok(Evidence::Static(out))
}

/// `permute(perm)`: verifies `perm` is a bijection on `0..rank`.
pub(crate) fn infer_permute(
    ctx: &ElabCtx,
    input: &ShapeEv,
    perm: Option<&[i64]>,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(p)) = (input, perm) else {
        return Ok(Evidence::dynamic("dynamic shape or permutation in `permute`"));
    };
    if p.len() != s.len() {
        return Err(ShapeError::new(
            format!(
                "`permute` length {} does not match rank {} of {}",
                p.len(),
                s.len(),
                format_shape(s, ctx)
            ),
            format!("expected {} axes, got {}", s.len(), p.len()),
            "provide one distinct axis index per dimension".to_string(),
        ));
    }
    let mut seen = vec![false; s.len()];
    let mut out = Vec::with_capacity(s.len());
    for &axis in p {
        if axis < 0 || (axis as usize) >= s.len() {
            return Err(ShapeError::new(
                format!(
                    "`permute` axis {axis} out of range for rank-{} shape {}",
                    s.len(),
                    format_shape(s, ctx)
                ),
                format!("axis {axis} must be in 0..{}", s.len()),
                "use a valid permutation of existing axes".to_string(),
            ));
        }
        let idx = axis as usize;
        if seen[idx] {
            return Err(ShapeError::new(
                format!("duplicate axis `{axis}` in `permute({p:?})`"),
                format!("axis {axis} appears more than once"),
                "each axis 0..rank must appear exactly once".to_string(),
            ));
        }
        seen[idx] = true;
        out.push(s[idx].clone());
    }
    Ok(Evidence::Static(out))
}

/// `cat([t0, t1, ...], dim)`: checks matching ranks and non-`dim` extents; sums along `dim`.
pub(crate) fn infer_cat(
    ctx: &ElabCtx,
    shapes: &[ShapeEv],
    dim: Option<i64>,
) -> Result<ShapeEv, ShapeError> {
    let Some(d_raw) = dim else {
        return Ok(Evidence::dynamic("dynamic axis in `cat`"));
    };
    if shapes.is_empty() {
        return Err(ShapeError::new(
            "`cat` requires at least one tensor",
            "empty tensor list",
            "pass at least one tensor to `cat`",
        ));
    }
    let mut concrete = Vec::with_capacity(shapes.len());
    for s in shapes {
        match s {
            Evidence::Static(v) => concrete.push(v),
            Evidence::Dynamic { reason } => return Ok(Evidence::Dynamic { reason: reason.clone() }),
        }
    }
    let rank = concrete[0].len();
    if d_raw < 0 || (d_raw as usize) >= rank {
        return Err(ShapeError::new(
            format!(
                "`cat` axis {d_raw} out of range for rank-{rank} shape {}",
                format_shape(concrete[0], ctx)
            ),
            format!("axis must be in 0..{rank}"),
            "choose an existing axis".to_string(),
        ));
    }
    let d = d_raw as usize;
    let mut out = concrete[0].clone();
    for s in &concrete[1..] {
        if s.len() != rank {
            return Err(ShapeError::new(
                format!(
                    "incompatible ranks in `cat`: {} vs {}",
                    format_shape(concrete[0], ctx),
                    format_shape(s, ctx)
                ),
                format!("expected rank {rank}, got {}", s.len()),
                "all tensors passed to `cat` must share the same rank".to_string(),
            ));
        }
        for axis in 0..rank {
            if axis != d {
                let desc = format!(
                    "axis {axis}: {} vs {}",
                    format_shape(concrete[0], ctx),
                    format_shape(s, ctx)
                );
                require_dim_eq(ctx, &concrete[0][axis], &s[axis], "cat", &desc)?;
            }
        }
        let mut budget = EvalBudget::new(ctx.limits);
        out[d] = eval_binary(
            PureBinaryOp::Add,
            out[d].clone(),
            s[d].clone(),
            &ctx.metas,
            &mut budget,
        )
        .map_err(|e| ShapeError::new(e.to_string(), e.to_string(), "check dim overflow"))?;
    }
    Ok(Evidence::Static(out))
}

/// `stack([t0, t1, ...], dim)`: checks all shapes equal; inserts `len` at `dim`.
pub(crate) fn infer_stack(
    ctx: &ElabCtx,
    shapes: &[ShapeEv],
    dim: Option<i64>,
) -> Result<ShapeEv, ShapeError> {
    let Some(d_raw) = dim else {
        return Ok(Evidence::dynamic("dynamic axis in `stack`"));
    };
    if shapes.is_empty() {
        return Err(ShapeError::new(
            "`stack` requires at least one tensor",
            "empty tensor list",
            "pass at least one tensor to `stack`",
        ));
    }
    let mut concrete = Vec::with_capacity(shapes.len());
    for s in shapes {
        match s {
            Evidence::Static(v) => concrete.push(v),
            Evidence::Dynamic { reason } => return Ok(Evidence::Dynamic { reason: reason.clone() }),
        }
    }
    let rank = concrete[0].len();
    if d_raw < 0 || (d_raw as usize) > rank {
        return Err(ShapeError::new(
            format!(
                "`stack` axis {d_raw} out of range for rank-{rank} shape {}",
                format_shape(concrete[0], ctx)
            ),
            format!("axis must be in 0..={rank}"),
            "choose a valid insertion axis".to_string(),
        ));
    }
    for s in &concrete[1..] {
        if s.len() != rank {
            return Err(ShapeError::new(
                format!(
                    "incompatible ranks in `stack`: {} vs {}",
                    format_shape(concrete[0], ctx),
                    format_shape(s, ctx)
                ),
                format!("expected rank {rank}, got {}", s.len()),
                "all tensors passed to `stack` must share the exact same shape".to_string(),
            ));
        }
        for axis in 0..rank {
            let desc = format!(
                "axis {axis}: {} vs {}",
                format_shape(concrete[0], ctx),
                format_shape(s, ctx)
            );
            require_dim_eq(ctx, &concrete[0][axis], &s[axis], "stack", &desc)?;
        }
    }
    let mut out = concrete[0].clone();
    out.insert(d_raw as usize, Val::Int(concrete.len() as i64));
    Ok(Evidence::Static(out))
}

/// Product of all dimensions using bounded pure multiplication (normalizes `m * k ≡ k * m`).
pub(crate) fn product_of(ctx: &ElabCtx, shape: &[Val]) -> Result<Val, ShapeError> {
    let mut acc = Val::Int(1);
    let mut budget = EvalBudget::new(ctx.limits);
    for d in shape {
        acc = eval_binary(
            PureBinaryOp::Mul,
            acc,
            d.clone(),
            &ctx.metas,
            &mut budget,
        )
        .map_err(|e| ShapeError::new(e.to_string(), e.to_string(), "check dim overflow"))?;
    }
    Ok(acc)
}

/// `reshape`: checks element count conservation `∏ input == ∏ target`.
pub(crate) fn infer_reshape(
    ctx: &ElabCtx,
    input: &ShapeEv,
    target: &ShapeEv,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(src), Evidence::Static(dst)) = (input, target) else {
        return Ok(Evidence::dynamic("dynamic shape in `reshape`"));
    };
    check_non_negative_dims(dst, ctx, "reshape")?;
    let p_src = product_of(ctx, src)?;
    let p_dst = product_of(ctx, dst)?;
    match ctx.prove_eq(&p_src, &p_dst) {
        Ok(Some(true)) => Ok(Evidence::Static(dst.clone())),
        Ok(Some(false)) => Err(ShapeError::new(
            format!(
                "cannot reshape {} (numel `{}`) into {} (numel `{}`)",
                format_shape(src, ctx),
                format_dim(&p_src, ctx),
                format_shape(dst, ctx),
                format_dim(&p_dst, ctx)
            ),
            format!(
                "element count mismatch: `{}` != `{}`",
                format_dim(&p_src, ctx),
                format_dim(&p_dst, ctx)
            ),
            "target shape product must equal the input element count".to_string(),
        )),
        Ok(None) => Err(ShapeError::new(
            format!(
                "cannot prove element count equality for reshape {} -> {}",
                format_shape(src, ctx),
                format_shape(dst, ctx)
            ),
            format!(
                "`{}` vs `{}` not proved equal",
                format_dim(&p_src, ctx),
                format_dim(&p_dst, ctx)
            ),
            "prove the products match or reshape dynamically".to_string(),
        )),
        Err(e) => Err(ShapeError::new(
            e.to_string(),
            e.to_string(),
            "simplify reshape dimension expression".to_string(),
        )),
    }
}

/// `flatten`: collapses any shape to `[∏ shape]`.
pub(crate) fn infer_flatten(ctx: &ElabCtx, input: &ShapeEv) -> Result<ShapeEv, ShapeError> {
    let Evidence::Static(s) = input else {
        return Ok(Evidence::dynamic("dynamic shape in `flatten`"));
    };
    let prod = product_of(ctx, s)?;
    Ok(Evidence::Static(vec![prod]))
}

/// `unsqueeze(dim)`: inserts an axis of size `1`.
pub(crate) fn infer_unsqueeze(
    ctx: &ElabCtx,
    input: &ShapeEv,
    dim: Option<i64>,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(d)) = (input, dim) else {
        return Ok(Evidence::dynamic("dynamic shape or axis in `unsqueeze`"));
    };
    if d < 0 || (d as usize) > s.len() {
        return Err(ShapeError::new(
            format!(
                "`unsqueeze({d})` out of range for rank-{} shape {}",
                s.len(),
                format_shape(s, ctx)
            ),
            format!("axis must be in 0..={}", s.len()),
            "choose a valid insertion axis".to_string(),
        ));
    }
    let mut out = s.clone();
    out.insert(d as usize, Val::Int(1));
    Ok(Evidence::Static(out))
}

/// `squeeze(dim)`: removes an axis only if it is provably size `1`.
pub(crate) fn infer_squeeze(
    ctx: &ElabCtx,
    input: &ShapeEv,
    dim: Option<i64>,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(d)) = (input, dim) else {
        return Ok(Evidence::dynamic("dynamic shape or axis in `squeeze`"));
    };
    if d < 0 || (d as usize) >= s.len() {
        return Err(ShapeError::new(
            format!(
                "`squeeze({d})` out of range for rank-{} shape {}",
                s.len(),
                format_shape(s, ctx)
            ),
            format!("axis must be in 0..{}", s.len()),
            "choose an existing axis of size 1".to_string(),
        ));
    }
    let idx = d as usize;
    require_dim_eq(
        ctx,
        &s[idx],
        &Val::Int(1),
        "squeeze",
        &format!("axis {idx} of {}", format_shape(s, ctx)),
    )?;
    let mut out = s.clone();
    out.remove(idx);
    Ok(Evidence::Static(out))
}

/// `sum_dim(d)` / `mean_dim(d)` / `prod_dim(d)`: reduces axis `d` to size `1`.
pub(crate) fn infer_reduce_dim(
    ctx: &ElabCtx,
    input: &ShapeEv,
    dim: Option<i64>,
    op: &str,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(d)) = (input, dim) else {
        return Ok(Evidence::dynamic(format!("dynamic shape or axis in `{op}`")));
    };
    if d < 0 || (d as usize) >= s.len() {
        return Err(ShapeError::new(
            format!(
                "`{op}({d})` out of range for rank-{} shape {}",
                s.len(),
                format_shape(s, ctx)
            ),
            format!("axis must be in 0..{}", s.len()),
            "choose an existing axis".to_string(),
        ));
    }
    let mut out = s.clone();
    out[d as usize] = Val::Int(1);
    Ok(Evidence::Static(out))
}

/// `slice(dim, start, end)`: checks `0 <= start <= end <= extent`.
pub(crate) fn infer_slice(
    ctx: &ElabCtx,
    input: &ShapeEv,
    dim: Option<i64>,
    start: Option<i64>,
    end: Option<i64>,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(d), Some(st), Some(en)) = (input, dim, start, end) else {
        return Ok(Evidence::dynamic("dynamic bounds in `slice`"));
    };
    if d < 0 || (d as usize) >= s.len() {
        return Err(ShapeError::new(
            format!("`slice` axis {d} out of range for {}", format_shape(s, ctx)),
            format!("axis must be in 0..{}", s.len()),
            "choose an existing axis".to_string(),
        ));
    }
    if st < 0 || en < st {
        return Err(ShapeError::new(
            format!("invalid `slice` range `{st}..{en}`"),
            "require 0 <= start <= end".to_string(),
            "adjust slice bounds".to_string(),
        ));
    }
    let extent = &s[d as usize];
    if let Some(n) = ctx.known_int(extent) {
        if en > n {
            return Err(ShapeError::new(
                format!(
                    "`slice({d}, {st}, {en})` exceeds axis {d} length `{n}` in {}",
                    format_shape(s, ctx)
                ),
                format!("end `{en}` > extent `{n}`"),
                format!("slice end must be <= {n}"),
            ));
        }
        let mut out = s.clone();
        out[d as usize] = Val::Int(en - st);
        return Ok(Evidence::Static(out));
    }
    // Without a static upper bound on `extent`, do not fabricate a static post-slice shape.
    Ok(Evidence::dynamic("unproved symbolic upper bound in `slice`"))
}

/// `unfold(dim, size, step)`: checks `size <= extent` when statically known.
pub(crate) fn infer_unfold(
    ctx: &ElabCtx,
    input: &ShapeEv,
    dim: Option<i64>,
    size: Option<i64>,
    step: Option<i64>,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(d), Some(win), Some(st)) = (input, dim, size, step) else {
        return Ok(Evidence::dynamic("dynamic arguments in `unfold`"));
    };
    if d < 0 || (d as usize) >= s.len() {
        return Err(ShapeError::new(
            format!("`unfold` axis {d} out of range for {}", format_shape(s, ctx)),
            format!("axis must be in 0..{}", s.len()),
            "choose an existing axis".to_string(),
        ));
    }
    if win <= 0 || st <= 0 {
        return Err(ShapeError::new(
            format!("`unfold` window ({win}) and step ({st}) must be positive"),
            "require size > 0 and step > 0".to_string(),
            "supply positive window and step".to_string(),
        ));
    }
    let Some(n) = ctx.known_int(&s[d as usize]) else {
        return Ok(Evidence::dynamic("symbolic unfold output length"));
    };
    if win > n {
        return Err(ShapeError::new(
            format!(
                "`unfold` window `{win}` exceeds axis {d} length `{n}` in {}",
                format_shape(s, ctx)
            ),
            format!("window `{win}` > extent `{n}`"),
            format!("window size must be <= {n}"),
        ));
    }
    let mut out = s.clone();
    out[d as usize] = Val::Int((n - win) / st + 1);
    out.push(Val::Int(win));
    Ok(Evidence::Static(out))
}

/// `cumsum(dim)` / `cumprod(dim)`: verifies `0 <= dim < rank` and preserves shape.
pub(crate) fn infer_axis_preserving(
    ctx: &ElabCtx,
    input: &ShapeEv,
    dim: Option<i64>,
    op: &str,
) -> Result<ShapeEv, ShapeError> {
    let (Evidence::Static(s), Some(d)) = (input, dim) else {
        return Ok(Evidence::dynamic(format!("dynamic shape or axis in `{op}`")));
    };
    if d < 0 || (d as usize) >= s.len() {
        return Err(ShapeError::new(
            format!(
                "`{op}({d})` out of range for rank-{} shape {}",
                s.len(),
                format_shape(s, ctx)
            ),
            format!("axis must be in 0..{}", s.len()),
            "choose an existing axis".to_string(),
        ));
    }
    Ok(Evidence::Static(s.clone()))
}

