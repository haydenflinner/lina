use super::*;

#[test]
fn rollback_across_meta_rebuild_that_shrinks_eq_store_does_not_panic() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let c = ctx.push_param(Some("c".into()), Val::sort_int());
    let m0 = ctx.metas.fresh();

    // Outer scope records a meta-bearing equality: eq_store now has 2 nodes, 1 merge.
    assert!(ctx.try_assume_eq(Val::Meta(m0), a.clone()));
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), Some(true));

    let cp = ctx.checkpoint();

    // Inside scope: solve m0 := a so rebuilding eq_store skips `a == a` (0 nodes, 0 merges < cp).
    let mut budget = EvalBudget::new(ctx.limits);
    ctx.metas.solve(m0, a.clone(), &mut budget).unwrap();
    assert!(ctx.try_assume_eq(a.clone(), a.clone()));
    assert_eq!(ctx.eq_store.dsu.len(), 0);
    assert_eq!(ctx.eq_store.dsu.history_len(), 0);

    // Previously panicked inside RollbackDsu::rollback because rebuilt store was smaller than cp.
    ctx.try_rollback(cp).unwrap();

    assert_eq!(ctx.metas.get(m0), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), None);
}

#[test]
fn rollback_across_meta_rebuild_does_not_leak_rolled_back_meta_solution() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let c = ctx.push_param(Some("c".into()), Val::sort_int());
    let m0 = ctx.metas.fresh();

    assert!(ctx.try_assume_eq(Val::Meta(m0), a.clone()));
    let cp = ctx.checkpoint();

    // Solve m0 := 7 and trigger sync_eq_store_for_metas() via assume_eq(b, c).
    // Rebuilt eq_store has 4 nodes: Int(7), a, b, c (2 merges), so counts >= cp.
    let mut budget = EvalBudget::new(ctx.limits);
    ctx.metas.solve(m0, Val::Int(7), &mut budget).unwrap();
    assert!(ctx.try_assume_eq(b.clone(), c.clone()));
    assert_eq!(ctx.prove_eq(&a, &Val::Int(7)).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), Some(true));

    // Previously truncated rebuilt store to (Int(7) == a) and marked it synced,
    // causing `prove_eq(&a, &Val::Int(7))` to return `Ok(Some(true))` after rollback!
    ctx.try_rollback(cp).unwrap();

    assert_eq!(ctx.metas.get(m0), None);
    assert_eq!(ctx.prove_eq(&a, &Val::Int(7)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), Some(true));
}

#[test]
fn nested_rollback_across_multiple_meta_rebuilds_and_checkpoint_reuse() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let c = ctx.push_param(Some("c".into()), Val::sort_int());
    let d = ctx.push_param(Some("d".into()), Val::sort_int());
    let e = ctx.push_param(Some("e".into()), Val::sort_int());
    let m0 = ctx.metas.fresh();
    let m1 = ctx.metas.fresh();

    // Level 0: Meta(m0) == a
    assert!(ctx.try_assume_eq(Val::Meta(m0), a.clone()));
    let cp_outer = ctx.checkpoint();

    // Level 1: solve m0 := 7 and rebuild via assume_eq(b, c)
    let mut budget = EvalBudget::new(ctx.limits);
    ctx.metas.solve(m0, Val::Int(7), &mut budget).unwrap();
    assert!(ctx.try_assume_eq(b.clone(), c.clone()));
    assert!(ctx.try_assume_eq(Val::Meta(m1), d.clone()));
    let cp_mid = ctx.checkpoint();

    // Level 2 (Branch A): fast-path rollback without meta rebuild
    assert!(ctx.try_assume_eq(c.clone(), e.clone()));
    assert_eq!(ctx.prove_eq(&b, &e).unwrap(), Some(true));
    ctx.try_rollback(cp_mid).unwrap();
    assert_eq!(ctx.prove_eq(&b, &e).unwrap(), None);
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&a, &Val::Int(7)).unwrap(), Some(true));

    // Level 2 (Branch B): solve m1 := 9 and trigger another rebuild, then roll back to cp_mid
    ctx.metas.solve(m1, Val::Int(9), &mut budget).unwrap();
    assert!(ctx.try_assume_eq(d.clone(), e.clone()));
    let cp_inner = ctx.checkpoint();
    assert_eq!(ctx.prove_eq(&e, &Val::Int(9)).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&a, &Val::Int(7)).unwrap(), Some(true));

    ctx.try_rollback(cp_mid).unwrap();
    assert_eq!(ctx.metas.get(m1), None);
    assert_eq!(ctx.metas.get(m0), Some(&Val::Int(7)));
    assert_eq!(ctx.prove_eq(&a, &Val::Int(7)).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&d, &Val::Int(9)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&d, &e).unwrap(), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m1), &d).unwrap(), Some(true));

    // cp_inner was invalidated by rolling back to cp_mid.
    assert!(matches!(
        ctx.try_rollback(cp_inner),
        Err(RollbackError::StaleCheckpoint { kind: "ElabCtx", .. })
    ));

    // Level 2 (Branch C): reuse cp_mid with a different solution m1 := 11 and rebuild again.
    ctx.metas.solve(m1, Val::Int(11), &mut budget).unwrap();
    assert!(ctx.try_assume_eq(c.clone(), e.clone()));
    assert_eq!(ctx.prove_eq(&d, &Val::Int(11)).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&b, &e).unwrap(), Some(true));

    // Roll back all the way to cp_outer across multiple rebuild epochs.
    ctx.try_rollback(cp_outer).unwrap();
    assert_eq!(ctx.metas.get(m0), None);
    assert_eq!(ctx.metas.get(m1), None);
    assert_eq!(ctx.prove_eq(&a, &Val::Int(7)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), None);
    assert_eq!(ctx.prove_eq(&d, &Val::Int(11)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), Some(true));

    // cp_mid is now stale; cp_outer remains reusable.
    assert!(matches!(
        ctx.try_rollback(cp_mid),
        Err(RollbackError::StaleCheckpoint { kind: "ElabCtx", .. })
    ));

    // Reuse cp_outer for a brand new branch (m0 := 99) and roll back cleanly again.
    ctx.metas.solve(m0, Val::Int(99), &mut budget).unwrap();
    assert!(ctx.try_assume_eq(c.clone(), d.clone()));
    assert_eq!(ctx.prove_eq(&a, &Val::Int(99)).unwrap(), Some(true));
    ctx.try_rollback(cp_outer).unwrap();
    assert_eq!(ctx.metas.get(m0), None);
    assert_eq!(ctx.prove_eq(&a, &Val::Int(99)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&c, &d).unwrap(), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), Some(true));
}

#[test]
fn try_speculate_and_with_scope_across_meta_rebuild_and_no_checkpoint_leak() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let m0 = ctx.metas.fresh();
    assert!(ctx.try_assume_eq(Val::Meta(m0), a.clone()));

    let res: Result<(), &'static str> = ctx.try_speculate(|ctx| {
        let mut budget = EvalBudget::new(ctx.limits);
        ctx.metas.solve(m0, Val::Int(5), &mut budget).unwrap();
        assert!(ctx.try_assume_eq(a.clone(), b.clone()));
        assert_eq!(ctx.prove_eq(&b, &Val::Int(5)).unwrap(), Some(true));
        Err("reject")
    });
    assert_eq!(res, Err("reject"));
    assert_eq!(ctx.metas.get(m0), None);
    assert_eq!(ctx.prove_eq(&a, &Val::Int(5)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&b, &Val::Int(5)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), Some(true));
    assert!(ctx.live_checkpoints.is_empty());

    // Repeated with_scope + rebuild must not leak live checkpoints.
    for i in 0..32 {
        ctx.with_scope(|ctx| {
            let mut budget = EvalBudget::new(ctx.limits);
            ctx.metas.solve(m0, Val::Int(i), &mut budget).unwrap();
            assert!(ctx.try_assume_eq(b.clone(), Val::Int(i)));
            assert_eq!(ctx.prove_eq(&a, &b).unwrap(), Some(true));
        });
    }
    assert!(ctx.live_checkpoints.is_empty());
    assert!(ctx.metas.live_checkpoints.is_empty());
    assert_eq!(ctx.eq_store.dsu.live_checkpoint_count(), 0);
    assert_eq!(ctx.prove_eq(&a, &b).unwrap(), None);
}

#[test]
fn closure_body_meta_triggers_eq_store_rebuild_and_rolls_back_cleanly() {
    let mut ctx = ElabCtx::default();
    let m0 = ctx.metas.fresh();
    let f = ctx.push_param(Some("f".into()), Val::sort_int());

    // Literal CoreTerm::Meta(m0) inside a lambda body with empty closure env.
    let lam_with_meta = Val::Lam {
        name: Some("x".into()),
        body: Clos {
            env: Vec::new(),
            body: CoreTerm::Meta(m0),
        },
    };
    let lam_const_42 = Val::Lam {
        name: Some("x".into()),
        body: Clos {
            env: Vec::new(),
            body: CoreTerm::IntLit(42),
        },
    };

    assert!(ctx.try_assume_eq(lam_with_meta.clone(), f.clone()));
    assert_eq!(ctx.meta_fact_count, 1);

    let cp = ctx.checkpoint();
    let mut budget = EvalBudget::new(ctx.limits);
    ctx.metas.solve(m0, Val::Int(42), &mut budget).unwrap();
    assert_eq!(ctx.prove_eq(&f, &lam_const_42).unwrap(), Some(true));

    // Trigger eager rebuild inside scope, then roll back.
    assert!(ctx.try_assume_eq(f.clone(), f.clone()));
    ctx.try_rollback(cp).unwrap();

    assert_eq!(ctx.metas.get(m0), None);
    assert_eq!(ctx.prove_eq(&f, &lam_const_42).unwrap(), None);
    assert_eq!(ctx.prove_eq(&lam_with_meta, &f).unwrap(), Some(true));
}

#[test]
fn dirty_eq_store_after_budget_exhausted_rollback_never_trusts_stale_store() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let m0 = ctx.metas.fresh();

    assert!(ctx.try_assume_eq(Val::Meta(m0), a.clone()));
    let cp = ctx.checkpoint();

    let mut budget = EvalBudget::new(ctx.limits);
    ctx.metas.solve(m0, Val::Int(10), &mut budget).unwrap();
    assert!(ctx.try_assume_eq(a.clone(), b.clone()));
    assert_eq!(ctx.prove_eq(&b, &Val::Int(10)).unwrap(), Some(true));

    // Force rebuild_eq_store_after_rollback() to hit budget limit on rollback.
    ctx.limits = EvalLimits {
        max_steps: 0,
        max_depth: 64,
    };
    ctx.try_rollback(cp).unwrap();
    assert!(ctx.eq_store_dirty);
    // While dirty with 0 budget, try_assume_eq refuses rather than writing into a stale store.
    assert!(!ctx.try_assume_eq(a.clone(), b.clone()));
    assert!(matches!(
        ctx.prove_eq(&Val::Meta(m0), &a),
        Err(NormError::StepBudgetExceeded { limit: 0 })
    ));

    // Restoring budget allows authoritative fact_trail rebuild cleanly.
    ctx.limits = EvalLimits::default();
    assert_eq!(ctx.prove_eq(&a, &Val::Int(10)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), Some(true));
    assert!(ctx.try_assume_eq(a.clone(), b.clone()));
    assert!(!ctx.eq_store_dirty);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &b).unwrap(), Some(true));
}

#[test]
fn elab_ctx_rejects_stale_foreign_and_cloned_checkpoints_atomically() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let c = ctx.push_param(Some("c".into()), Val::sort_int());

    let cp0 = ctx.checkpoint();
    assert!(ctx.try_assume_eq(a.clone(), b.clone()));
    let cp1 = ctx.checkpoint(); // fact_trail_len = 1
    let cp1_dup = ctx.checkpoint(); // zero-mutation adjacent checkpoint

    // Roll back to cp1: cp1_dup becomes stale immediately.
    ctx.try_rollback(cp1).unwrap();
    assert!(matches!(
        ctx.try_rollback(cp1_dup),
        Err(RollbackError::StaleCheckpoint { kind: "ElabCtx", .. })
    ));

    // Roll back to cp0: cp1 becomes stale.
    ctx.try_rollback(cp0).unwrap();
    assert_eq!(ctx.prove_eq(&a, &b).unwrap(), None);

    // Regrow fact_trail to exact same length (1) on an alternative branch (`b == c`).
    assert!(ctx.try_assume_eq(b.clone(), c.clone()));
    assert_eq!(ctx.assumed_fact_count(), 1);
    assert!(matches!(
        ctx.try_rollback(cp1),
        Err(RollbackError::StaleCheckpoint { kind: "ElabCtx", .. })
    ));
    // Rejected stale rollback must not mutate state!
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), Some(true));
    assert_eq!(ctx.assumed_fact_count(), 1);

    // Foreign checkpoint from a distinct ElabCtx rejected with zero mutation.
    let mut other = ElabCtx::default();
    let _oa = other.push_param(Some("a".into()), Val::sort_int());
    let other_cp = other.checkpoint();
    assert!(matches!(
        ctx.try_rollback(other_cp),
        Err(RollbackError::ForeignCheckpoint { kind: "ElabCtx", .. })
    ));
    assert_eq!(ctx.prove_eq(&b, &c).unwrap(), Some(true));

    // Cloned ElabCtx gets a fresh identity so original checkpoints are foreign on the clone.
    let mut cloned = ctx.clone();
    let cp_on_orig = ctx.checkpoint();
    assert!(cloned.try_assume_eq(a.clone(), c.clone()));
    assert!(matches!(
        cloned.try_rollback(cp_on_orig),
        Err(RollbackError::ForeignCheckpoint { kind: "ElabCtx", .. })
    ));
    assert_eq!(cloned.prove_eq(&a, &c).unwrap(), Some(true));

    // Replacing `pub ctx.metas` makes prior ElabCheckpoint fail atomically before truncating env.
    let mut atomic = ElabCtx::default();
    let x = atomic.push_param(Some("x".into()), Val::sort_int());
    let cp_before = atomic.checkpoint();
    let y = atomic.push_param(Some("y".into()), Val::sort_int());
    assert!(atomic.try_assume_eq(x.clone(), y.clone()));
    atomic.metas = MetaTable::new();
    assert!(matches!(
        atomic.try_rollback(cp_before),
        Err(RollbackError::ForeignCheckpoint {
            kind: "MetaTable",
            ..
        })
    ));
    // Verify atomic refusal left env and facts completely untouched.
    assert_eq!(atomic.size(), 2);
    assert_eq!(atomic.assumed_fact_count(), 1);
    assert_eq!(atomic.prove_eq(&x, &y).unwrap(), Some(true));
}

#[test]
fn meta_table_rejects_stale_foreign_and_cloned_checkpoints_without_mutation() {
    let mut budget = EvalBudget::new(EvalLimits::default());
    let mut metas = MetaTable::new();
    let m0 = metas.fresh();
    let m1 = metas.fresh();

    let cp0 = metas.checkpoint();
    metas.solve(m0, Val::Int(1), &mut budget).unwrap();
    let cp1 = metas.checkpoint(); // undo_len = 1

    metas.try_rollback(cp0).unwrap();
    assert_eq!(metas.get(m0), None);

    // Regrow undo_len past cp1 on a different branch.
    metas.solve(m1, Val::Int(2), &mut budget).unwrap();
    metas.solve(m0, Val::Int(9), &mut budget).unwrap();

    // Stale cp1 must be rejected without mutating m0 or m1.
    assert!(matches!(
        metas.try_rollback(cp1),
        Err(RollbackError::StaleCheckpoint {
            kind: "MetaTable",
            ..
        })
    ));
    assert_eq!(metas.get(m0), Some(&Val::Int(9)));
    assert_eq!(metas.get(m1), Some(&Val::Int(2)));

    // Foreign MetaTable and clone checkpoints are rejected without mutation.
    let mut other = MetaTable::new();
    let other_cp = other.checkpoint();
    assert!(matches!(
        metas.try_rollback(other_cp),
        Err(RollbackError::ForeignCheckpoint {
            kind: "MetaTable",
            ..
        })
    ));

    let mut cloned = metas.clone();
    assert!(matches!(
        cloned.try_rollback(cp0),
        Err(RollbackError::ForeignCheckpoint {
            kind: "MetaTable",
            ..
        })
    ));
    assert_eq!(cloned.get(m0), Some(&Val::Int(9)));
    assert_eq!(cloned.get(m1), Some(&Val::Int(2)));
}
