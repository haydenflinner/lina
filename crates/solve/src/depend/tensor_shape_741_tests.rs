//! Unit tests for #741 dependent tensor shape analysis:
//! - `infer_broadcast` and `infer_broadcast3` across broadcasts, rank-0, empty extents,
//!   symbolic dimensions with `where` facts, partial-dynamic 3-way fallback, and diagnostics.

use crate::depend::{
    core::{ElabCtx, EvalBudget, Evidence, PureBinaryOp, Val, eval_binary},
    shape::{format_shape, infer_broadcast, infer_broadcast3, infer_kron},
};

fn static_ints(dims: &[i64]) -> Evidence<Vec<Val>> {
    Evidence::Static(dims.iter().copied().map(Val::Int).collect())
}

#[test]
fn broadcast2_empty_rank0_and_invalid_combinations() {
    let ctx = ElabCtx::default();

    // Rank-0 and standard right-aligned broadcasts.
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[]), &static_ints(&[]), "mask_fill").unwrap(),
        static_ints(&[])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[]), &static_ints(&[2, 3]), "mask_fill").unwrap(),
        static_ints(&[2, 3])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[2, 3]), &static_ints(&[]), "mask_fill").unwrap(),
        static_ints(&[2, 3])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[2, 1]), &static_ints(&[1, 3]), "mask_fill").unwrap(),
        static_ints(&[2, 3])
    );

    // Empty extent (size-0) broadcasts: 0 pairs with 0, 1, or absent leading axis; rejects >= 2.
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[0]), &static_ints(&[0]), "mask_fill").unwrap(),
        static_ints(&[0])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[0]), &static_ints(&[1]), "mask_fill").unwrap(),
        static_ints(&[0])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[1]), &static_ints(&[0]), "mask_fill").unwrap(),
        static_ints(&[0])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[0]), &static_ints(&[]), "mask_fill").unwrap(),
        static_ints(&[0])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[]), &static_ints(&[0, 2]), "mask_fill").unwrap(),
        static_ints(&[0, 2])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[2, 0]), &static_ints(&[1, 1]), "mask_fill").unwrap(),
        static_ints(&[2, 0])
    );
    assert_eq!(
        infer_broadcast(&ctx, &static_ints(&[0, 1]), &static_ints(&[1, 2]), "mask_fill").unwrap(),
        static_ints(&[0, 2])
    );

    // Invalid empty and non-empty combinations report incompatible shapes.
    for (a, b, op) in [
        (&[0i64][..], &[3i64][..], "mask_fill"),
        (&[3][..], &[0][..], "mask_fill"),
        (&[2, 0][..], &[2, 3][..], "=="),
        (&[2, 3][..], &[2, 0][..], ">"),
        (&[2, 3][..], &[2, 2][..], "mask_fill"),
    ] {
        let err = infer_broadcast(&ctx, &static_ints(a), &static_ints(b), op).unwrap_err();
        assert!(
            err.msg.contains("incompatible shapes") && err.msg.contains(op),
            "unexpected error for {a:?} vs {b:?} ({op}): {err:?}"
        );
    }
}

#[test]
fn broadcast3_all_static_valid_empty_rank0_and_invalid() {
    let ctx = ElabCtx::default();

    // 3-way mutual broadcasts, rank-0, and empty extents.
    assert_eq!(
        infer_broadcast3(
            &ctx,
            &static_ints(&[2, 1, 1]),
            &static_ints(&[1, 3, 1]),
            &static_ints(&[1, 1, 4]),
            "mask_where",
        )
        .unwrap(),
        static_ints(&[2, 3, 4])
    );
    assert_eq!(
        infer_broadcast3(
            &ctx,
            &static_ints(&[1]),
            &static_ints(&[2, 1]),
            &static_ints(&[1, 3]),
            "mask_where",
        )
        .unwrap(),
        static_ints(&[2, 3])
    );
    assert_eq!(
        infer_broadcast3(
            &ctx,
            &static_ints(&[]),
            &static_ints(&[]),
            &static_ints(&[]),
            "mask_where",
        )
        .unwrap(),
        static_ints(&[])
    );
    assert_eq!(
        infer_broadcast3(
            &ctx,
            &static_ints(&[]),
            &static_ints(&[2]),
            &static_ints(&[1, 2]),
            "mask_where",
        )
        .unwrap(),
        static_ints(&[1, 2])
    );
    assert_eq!(
        infer_broadcast3(
            &ctx,
            &static_ints(&[0, 1]),
            &static_ints(&[1, 2]),
            &static_ints(&[1, 1]),
            "mask_where",
        )
        .unwrap(),
        static_ints(&[0, 2])
    );
    assert_eq!(
        infer_broadcast3(
            &ctx,
            &static_ints(&[1, 2]),
            &static_ints(&[0, 1]),
            &static_ints(&[1, 2]),
            "mask_where",
        )
        .unwrap(),
        static_ints(&[0, 2])
    );
    assert_eq!(
        infer_broadcast3(
            &ctx,
            &static_ints(&[1, 1]),
            &static_ints(&[1, 1]),
            &static_ints(&[2, 0]),
            "mask_where",
        )
        .unwrap(),
        static_ints(&[2, 0])
    );

    // Invalid 3-way mismatches in every pair position.
    for (a, b, c) in [
        (&[2i64][..], &[3i64][..], &[1i64][..]),
        (&[2][..], &[1][..], &[3][..]),
        (&[1][..], &[2][..], &[3][..]),
        (&[2, 1][..], &[1, 3][..], &[2, 4][..]),
        (&[2, 1][..], &[1, 3][..], &[4, 3][..]),
        (&[0][..], &[0][..], &[3][..]),
        (&[1][..], &[0][..], &[3][..]),
        (&[3][..], &[1][..], &[0][..]),
        (&[0, 1][..], &[2, 1][..], &[1, 3][..]),
    ] {
        let err = infer_broadcast3(
            &ctx,
            &static_ints(a),
            &static_ints(b),
            &static_ints(c),
            "mask_where",
        )
        .unwrap_err();
        assert!(
            err.msg.contains("incompatible shapes") && err.msg.contains("mask_where"),
            "unexpected error for {a:?}, {b:?}, {c:?}: {err:?}"
        );
    }
}

#[test]
fn broadcast3_partial_and_full_dynamic_soundness() {
    let ctx = ElabCtx::default();
    let dyn_ev = Evidence::dynamic("runtime tensor");

    // 1 dynamic + 2 compatible static -> must degrade to Dynamic (never fabricate static output).
    assert!(
        !infer_broadcast3(&ctx, &dyn_ev, &static_ints(&[2, 1]), &static_ints(&[1, 3]), "mask_where")
            .unwrap()
            .is_static()
    );
    assert!(
        !infer_broadcast3(&ctx, &static_ints(&[2, 1]), &dyn_ev, &static_ints(&[1, 3]), "mask_where")
            .unwrap()
            .is_static()
    );
    assert!(
        !infer_broadcast3(&ctx, &static_ints(&[2, 1]), &static_ints(&[1, 3]), &dyn_ev, "mask_where")
            .unwrap()
            .is_static()
    );

    // 1 dynamic + 2 incompatible static -> must reject statically in every position.
    for (a, b, c) in [
        (dyn_ev.clone(), static_ints(&[2]), static_ints(&[3])),
        (static_ints(&[2]), dyn_ev.clone(), static_ints(&[3])),
        (static_ints(&[2]), static_ints(&[3]), dyn_ev.clone()),
        (dyn_ev.clone(), static_ints(&[0]), static_ints(&[3])),
        (static_ints(&[3]), dyn_ev.clone(), static_ints(&[0])),
        (static_ints(&[0]), static_ints(&[3]), dyn_ev.clone()),
    ] {
        let err = infer_broadcast3(&ctx, &a, &b, &c, "mask_where").unwrap_err();
        assert!(
            err.msg.contains("incompatible shapes") && err.msg.contains("mask_where"),
            "expected static rejection for partial-dynamic mismatch: {err:?}"
        );
    }

    // 2 or 3 dynamic -> always Dynamic, never errors.
    for (a, b, c) in [
        (static_ints(&[2]), dyn_ev.clone(), dyn_ev.clone()),
        (dyn_ev.clone(), static_ints(&[2]), dyn_ev.clone()),
        (dyn_ev.clone(), dyn_ev.clone(), static_ints(&[2])),
        (dyn_ev.clone(), dyn_ev.clone(), dyn_ev.clone()),
    ] {
        assert!(
            !infer_broadcast3(&ctx, &a, &b, &c, "mask_where")
                .unwrap()
                .is_static()
        );
    }
}

#[test]
fn broadcast3_symbolic_dims_and_assumed_facts() {
    let mut ctx = ElabCtx::default();
    let m = ctx.push_param(Some("m".into()), Val::sort_int());
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let one = ctx.push_param(Some("one".into()), Val::sort_int());
    let zero = ctx.push_param(Some("zero".into()), Val::sort_int());

    // Unguarded distinct symbols rejected with clear unproved-equality diagnostic.
    let err_unguarded = infer_broadcast3(
        &ctx,
        &Evidence::Static(vec![m.clone(), a.clone()]),
        &Evidence::Static(vec![Val::Int(1), b.clone()]),
        &Evidence::Static(vec![m.clone(), Val::Int(1)]),
        "mask_where",
    )
    .unwrap_err();
    assert!(
        err_unguarded.msg.contains("cannot prove equal dimensions")
            && err_unguarded.msg.contains("mask_where"),
        "got: {err_unguarded:?}"
    );

    // With `a == b`, `one == 1`, `zero == 0` assumed, symbolic 3-way broadcast proves cleanly.
    ctx.assume_eq(a.clone(), b.clone());
    ctx.assume_eq(one.clone(), Val::Int(1));
    ctx.assume_eq(zero.clone(), Val::Int(0));

    let out = infer_broadcast3(
        &ctx,
        &Evidence::Static(vec![m.clone(), one.clone()]),
        &Evidence::Static(vec![Val::Int(1), b.clone()]),
        &Evidence::Static(vec![m.clone(), a.clone()]),
        "mask_where",
    )
    .unwrap();
    assert_eq!(format_shape(out.as_static().unwrap(), &ctx), "[m, b]");

    let out_zero = infer_broadcast3(
        &ctx,
        &Evidence::Static(vec![zero.clone()]),
        &Evidence::Static(vec![one.clone()]),
        &Evidence::Static(vec![Val::Int(0)]),
        "mask_where",
    )
    .unwrap();
    assert_eq!(format_shape(out_zero.as_static().unwrap(), &ctx), "[zero]");

    let err_zero = infer_broadcast3(
        &ctx,
        &Evidence::Static(vec![zero.clone()]),
        &Evidence::Static(vec![one.clone()]),
        &Evidence::Static(vec![Val::Int(3)]),
        "mask_where",
    )
    .unwrap_err();
    assert!(err_zero.msg.contains("incompatible shapes"), "{err_zero:?}");

    // Provable affine offset `a` vs `a + 1` fails statically.
    let mut budget = EvalBudget::new(ctx.limits);
    let a_plus_1 =
        eval_binary(PureBinaryOp::Add, a.clone(), Val::Int(1), &ctx.metas, &mut budget).unwrap();
    let err_affine = infer_broadcast3(
        &ctx,
        &Evidence::Static(vec![m.clone(), a]),
        &Evidence::Static(vec![Val::Int(1), a_plus_1]),
        &Evidence::Static(vec![m, Val::Int(1)]),
        "mask_where",
    )
    .unwrap_err();
    assert!(
        err_affine.msg.contains("incompatible shapes"),
        "{err_affine:?}"
    );
}

#[test]
fn kron_multiplies_axes_and_prepends_leading_ones() {
    let mut ctx = ElabCtx::default();

    // 2x2 kron 2x3 -> 4x6 (not broadcastable, valid Kronecker product).
    assert_eq!(
        infer_kron(&ctx, &static_ints(&[2, 2]), &static_ints(&[2, 3])).unwrap(),
        static_ints(&[4, 6])
    );

    // 3D higher-rank Kronecker: [1, 1, 1] kron [2, 2, 3] -> [2, 2, 3].
    assert_eq!(
        infer_kron(&ctx, &static_ints(&[1, 1, 1]), &static_ints(&[2, 2, 3])).unwrap(),
        static_ints(&[2, 2, 3])
    );

    // Rank alignment prepends size-1 axes: [2] kron [3, 4] -> [3, 8].
    assert_eq!(
        infer_kron(&ctx, &static_ints(&[2]), &static_ints(&[3, 4])).unwrap(),
        static_ints(&[3, 8])
    );

    // Rank-0 Kronecker.
    assert_eq!(
        infer_kron(&ctx, &static_ints(&[]), &static_ints(&[2, 3])).unwrap(),
        static_ints(&[2, 3])
    );

    // Symbolic extents multiply symbolically: [m, n] kron [p, q] -> [m * p, n * q].
    let m = ctx.push_param(Some("m".into()), Val::sort_int());
    let n = ctx.push_param(Some("n".into()), Val::sort_int());
    let p = ctx.push_param(Some("p".into()), Val::sort_int());
    let q = ctx.push_param(Some("q".into()), Val::sort_int());
    let sym = infer_kron(
        &ctx,
        &Evidence::Static(vec![m, n]),
        &Evidence::Static(vec![p, q]),
    )
    .unwrap();
    assert_eq!(format_shape(sym.as_static().unwrap(), &ctx), "[m * p, n * q]");

    // Dynamic operand degrades cleanly to dynamic without error.
    let dyn_ev = Evidence::dynamic("runtime");
    assert!(!infer_kron(&ctx, &static_ints(&[2, 2]), &dyn_ev).unwrap().is_static());
    assert!(!infer_kron(&ctx, &dyn_ev, &static_ints(&[2, 3])).unwrap().is_static());
}
