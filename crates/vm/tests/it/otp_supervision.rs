// r[verify lina.otp.supervision-tree]
// r[verify lina.otp.restart-intensity]
// r[verify lina.otp.link-monitor]
// r[verify lina.otp.dbg-trace]
// r[verify lina.otp.observer-snapshot]
// r[verify lina.otp.backend-parity]
//! Integration tests for declarative OTP supervision trees, sliding-window
//! restart intensity budgets, link/monitor exit propagation, bounded `M:F/A`
//! `dbg` tracing, read-only `:observer` snapshots, and static backend parity.

use vm::{
    ActorBackend, ActorPayload, ActorRuntime, ExitReason, ReductionBudget,
    dbg_trace::{
        BoundedDbgTracer, DbgEventKind, DbgTraceConfig, MfaFilter, MfaKey, PROF_KIT_MAGIC,
        TraceRecordStatus,
    },
    observer::{OTP_BACKEND_PARITY_TABLE, capture_observer_snapshot, otp_backend_parity},
    supervisor::{
        ChildSpec, RestartAction, RestartIntensity, RestartPolicy, ShutdownMode, Strategy,
        SupervisorConfig, SupervisorTree,
    },
};

#[test]
fn one_for_one_restarts_only_failed_child() {
    let mut rt = ActorRuntime::new_virtual(0);
    let mut tree = SupervisorTree::new();
    let sup = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new("root", Strategy::OneForOne, RestartIntensity::new(3, 5_000)),
            None,
        )
        .unwrap();
    let a = tree
        .start_child(&mut rt, sup, ChildSpec::new("a", RestartPolicy::Permanent))
        .unwrap();
    let b = tree
        .start_child(&mut rt, sup, ChildSpec::new("b", RestartPolicy::Permanent))
        .unwrap();

    let action = tree.handle_child_exit(&mut rt, sup, a, ExitReason::Crashed("boom".into()));
    match action {
        RestartAction::Restarted {
            strategy,
            trigger_child,
            stopped,
            restarted,
            window_count,
            ..
        } => {
            assert_eq!(strategy, Strategy::OneForOne);
            assert_eq!(trigger_child, "a");
            assert!(stopped.is_empty());
            assert_eq!(restarted.len(), 1);
            assert_eq!(restarted[0].0, "a");
            assert_ne!(restarted[0].1, a);
            assert_eq!(window_count, 1);
        }
        other => panic!("expected Restarted, got {other:?}"),
    }
    assert!(!rt.is_alive(a));
    assert!(rt.is_alive(b));
    assert_eq!(tree.child_actor(sup, "b"), Some(b));
    assert_ne!(tree.child_actor(sup, "a"), Some(a));
}

#[test]
fn one_for_all_cascades_and_skips_permanently_stopped_temporary_child() {
    let mut rt = ActorRuntime::new_virtual(0);
    let mut tree = SupervisorTree::new();
    let sup = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new(
                "cluster",
                Strategy::OneForAll,
                RestartIntensity::new(4, 5_000),
            ),
            None,
        )
        .unwrap();
    let c1 = tree
        .start_child(&mut rt, sup, ChildSpec::new("c1", RestartPolicy::Permanent))
        .unwrap();
    let temp = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("temp", RestartPolicy::Temporary),
        )
        .unwrap();
    let c3 = tree
        .start_child(&mut rt, sup, ChildSpec::new("c3", RestartPolicy::Permanent))
        .unwrap();

    // Temporary child exits and must NOT be restarted now or during later cascades.
    let ig = tree.handle_child_exit(&mut rt, sup, temp, ExitReason::Crashed("one-shot".into()));
    assert!(matches!(ig, RestartAction::Ignored { .. }));

    let action = tree.handle_child_exit(&mut rt, sup, c1, ExitReason::Crashed("fault".into()));
    match action {
        RestartAction::Restarted {
            stopped, restarted, ..
        } => {
            assert_eq!(stopped, vec![c3]);
            let names: Vec<&str> = restarted.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(names, vec!["c1", "c3"]);
        }
        other => panic!("expected Restarted, got {other:?}"),
    }
    assert!(!rt.is_alive(c1));
    assert!(!rt.is_alive(temp));
    assert!(!rt.is_alive(c3));
    assert!(rt.is_alive(tree.child_actor(sup, "c1").unwrap()));
    assert!(rt.is_alive(tree.child_actor(sup, "c3").unwrap()));
}

#[test]
fn rest_for_one_preserves_earlier_siblings_and_restarts_tail_in_order() {
    let mut rt = ActorRuntime::new_virtual(0);
    let mut tree = SupervisorTree::new();
    let sup = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new(
                "pipeline",
                Strategy::RestForOne,
                RestartIntensity::new(3, 5_000),
            ),
            None,
        )
        .unwrap();
    let first = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("ingest", RestartPolicy::Permanent),
        )
        .unwrap();
    let mid = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("parse", RestartPolicy::Permanent),
        )
        .unwrap();
    let last = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("sink", RestartPolicy::Permanent),
        )
        .unwrap();

    let action = tree.handle_child_exit(&mut rt, sup, mid, ExitReason::Crashed("bad frame".into()));
    match action {
        RestartAction::Restarted {
            stopped, restarted, ..
        } => {
            assert_eq!(stopped, vec![last]);
            let names: Vec<&str> = restarted.iter().map(|(n, _)| n.as_str()).collect();
            assert_eq!(names, vec!["parse", "sink"]);
        }
        other => panic!("expected Restarted, got {other:?}"),
    }
    assert!(rt.is_alive(first));
    assert_eq!(tree.child_actor(sup, "ingest"), Some(first));
    assert_ne!(tree.child_actor(sup, "parse"), Some(mid));
    assert_ne!(tree.child_actor(sup, "sink"), Some(last));
}

#[test]
fn restart_policies_distinguish_normal_and_abnormal_exits() {
    let mut rt = ActorRuntime::new_virtual(0);
    let mut tree = SupervisorTree::new();
    let sup = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new(
                "policies",
                Strategy::OneForOne,
                RestartIntensity::new(5, 5_000),
            ),
            None,
        )
        .unwrap();
    let perm = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("perm", RestartPolicy::Permanent),
        )
        .unwrap();
    let trans = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("trans", RestartPolicy::Transient),
        )
        .unwrap();
    let temp = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("temp", RestartPolicy::Temporary),
        )
        .unwrap();

    assert!(matches!(
        tree.handle_child_exit(&mut rt, sup, perm, ExitReason::Normal),
        RestartAction::Restarted { .. }
    ));
    assert!(matches!(
        tree.handle_child_exit(&mut rt, sup, trans, ExitReason::Normal),
        RestartAction::Ignored { .. }
    ));
    // Re-delivering an exit for an already permanently stopped child is idempotent.
    assert!(matches!(
        tree.handle_child_exit(&mut rt, sup, trans, ExitReason::Normal),
        RestartAction::AlreadyHandled { .. }
    ));
    assert!(matches!(
        tree.handle_child_exit(&mut rt, sup, temp, ExitReason::Crashed("x".into())),
        RestartAction::Ignored { .. }
    ));

    let trans2 = tree
        .start_child(
            &mut rt,
            sup,
            ChildSpec::new("trans2", RestartPolicy::Transient),
        )
        .unwrap();
    assert!(matches!(
        tree.handle_child_exit(&mut rt, sup, trans2, ExitReason::Crashed("err".into())),
        RestartAction::Restarted { .. }
    ));
}

#[test]
fn sliding_window_intensity_budget_prunes_old_restarts_and_escalates_on_burst() {
    let mut rt = ActorRuntime::new_virtual(0);
    let mut tree = SupervisorTree::new();
    let root = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new(
                "root",
                Strategy::OneForOne,
                RestartIntensity::new(2, 10_000),
            ),
            None,
        )
        .unwrap();
    let sub = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new("sub", Strategy::OneForOne, RestartIntensity::new(2, 1_000)),
            Some(root),
        )
        .unwrap();
    let w = tree
        .start_child(&mut rt, sub, ChildSpec::new("w", RestartPolicy::Permanent))
        .unwrap();

    // Two crashes at t=0 and t=500 stay within budget (2/1000ms).
    let r1 = tree.handle_child_exit(&mut rt, sub, w, ExitReason::Crashed("c1".into()));
    let w2 = match r1 {
        RestartAction::Restarted { restarted, .. } => restarted[0].1,
        other => panic!("expected Restarted, got {other:?}"),
    };
    rt.advance_virtual_ms(500);
    let r2 = tree.handle_child_exit(&mut rt, sub, w2, ExitReason::Crashed("c2".into()));
    let w3 = match r2 {
        RestartAction::Restarted { restarted, .. } => restarted[0].1,
        other => panic!("expected Restarted, got {other:?}"),
    };

    // Waiting past the 1000ms window prunes the t=0 entry (t=1600 - 0 > 1000).
    rt.advance_virtual_ms(1_100);
    let r3 = tree.handle_child_exit(&mut rt, sub, w3, ExitReason::Crashed("c3".into()));
    let w4 = match r3 {
        RestartAction::Restarted {
            restarted,
            window_count,
            ..
        } => {
            assert_eq!(window_count, 1);
            restarted[0].1
        }
        other => panic!("expected Restarted, got {other:?}"),
    };

    // Two more crashes inside 100ms breach the 2/1000ms budget and escalate to root.
    rt.advance_virtual_ms(50);
    let r4 = tree.handle_child_exit(&mut rt, sub, w4, ExitReason::Crashed("c4".into()));
    let w5 = match r4 {
        RestartAction::Restarted { restarted, .. } => restarted[0].1,
        other => panic!("expected Restarted, got {other:?}"),
    };
    rt.advance_virtual_ms(50);
    let r5 = tree.handle_child_exit(&mut rt, sub, w5, ExitReason::Crashed("c5".into()));
    match r5 {
        RestartAction::Escalated {
            supervisor,
            parent,
            window_count,
            max_restarts,
            within_ms,
            ..
        } => {
            assert_eq!(supervisor, sub);
            assert_eq!(parent, Some(root));
            assert_eq!(window_count, 3);
            assert_eq!(max_restarts, 2);
            assert_eq!(within_ms, 1_000);
        }
        other => panic!("expected Escalated, got {other:?}"),
    }
    // Root had budget left, so root stays alive and records the escalation event.
    assert!(rt.is_alive(tree.supervisor_actor(root).unwrap()));
    assert!(
        tree.restart_history()
            .iter()
            .any(|ev| ev.supervisor == sub && ev.escalated)
    );
}

#[test]
fn link_propagation_respects_normal_exit_and_trap_exit() {
    let mut rt = ActorRuntime::new_virtual(42);
    let mut tree = SupervisorTree::new();
    let a = rt.spawn("a", None, ReductionBudget::default(), 4096);
    let b = rt.spawn("b", None, ReductionBudget::default(), 4096);
    let c = rt.spawn("c", None, ReductionBudget::default(), 4096);
    let trapper = rt.spawn("trapper", None, ReductionBudget::default(), 4096);
    tree.set_trap_exit(trapper, true);

    let l_ab = tree.link(&mut rt, a, b).unwrap();
    let _l_bc = tree.link(&mut rt, b, c).unwrap();
    let _l_bt = tree.link(&mut rt, b, trapper).unwrap();
    assert_eq!(tree.active_links().len(), 3);

    // Normal exit spares linked peer b.
    let norm = tree.propagate_exit(&mut rt, a, ExitReason::Normal);
    assert!(norm.is_empty());
    assert!(rt.is_alive(b));

    // Re-link and unlink check.
    let l_temp = tree.link(&mut rt, a, b).unwrap();
    assert_ne!(l_ab, l_temp);
    assert!(tree.unlink(l_temp));
    assert!(!tree.unlink(l_temp));

    // Abnormal exit cascades from b -> c, while trapper survives and receives signal.
    let signals = tree.propagate_exit(&mut rt, b, ExitReason::Crashed("panic".into()));
    assert!(signals.len() >= 2);
    assert!(!rt.is_alive(c));
    assert!(rt.is_alive(trapper));
    let trapped = tree.drain_link_signals(trapper);
    assert_eq!(trapped.len(), 1);
    assert!(trapped[0].trapped);
    assert_eq!(trapped[0].from, b);
    assert_eq!(trapped[0].at_ms, 42);
}

#[test]
fn poll_runtime_downs_and_ordered_shutdown_work_end_to_end() {
    let mut rt = ActorRuntime::new_virtual(10);
    let mut tree = SupervisorTree::new();
    let root = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new("root", Strategy::OneForOne, RestartIntensity::new(3, 5_000)),
            None,
        )
        .unwrap();
    let first = tree
        .start_child(
            &mut rt,
            root,
            ChildSpec::new("first", RestartPolicy::Permanent)
                .with_shutdown(ShutdownMode::Graceful { timeout_ms: 250 }),
        )
        .unwrap();
    let second = tree
        .start_child(
            &mut rt,
            root,
            ChildSpec::new("second", RestartPolicy::Permanent)
                .with_shutdown(ShutdownMode::BrutalKill)
                .with_schema_version(1),
        )
        .unwrap();

    // Runtime crash queues DownEvent; poll_runtime_downs restarts automatically.
    rt.crash_actor(first, "oom").unwrap();
    let actions = tree.poll_runtime_downs(&mut rt);
    assert_eq!(actions.len(), 1);
    assert!(matches!(actions[0], RestartAction::Restarted { .. }));

    // Schema upgrade marker pairs with Upgrade<From>.
    assert_eq!(
        tree.upgrade_child_schema(root, "second", 2).unwrap(),
        (1, 2)
    );

    let report = tree.shutdown_supervisor(&mut rt, root).unwrap();
    let stopped_names: Vec<&str> = report
        .stopped_order
        .iter()
        .map(|(n, _, _)| n.as_str())
        .collect();
    assert_eq!(stopped_names, vec!["second", "first"]);
    assert!(!rt.is_alive(second));
    assert!(!rt.is_alive(tree.supervisor_actor(root).unwrap()));
}

#[test]
fn bounded_dbg_tracer_enforces_auto_cutoff_filter_ring_and_mxpf_export() {
    let mut rt = ActorRuntime::new_virtual(0);
    let a = rt.spawn("alpha", None, ReductionBudget::default(), 4096);
    let b = rt.spawn("beta", None, ReductionBudget::default(), 4096);

    // Zero cap starts immediately capped and never records.
    let mut zero = BoundedDbgTracer::new(DbgTraceConfig::bounded(0));
    assert!(zero.cutoff_reached());
    assert!(!zero.is_active());
    assert!(matches!(
        zero.record_call(0, a, MfaKey::new("m", "f", 0), ""),
        TraceRecordStatus::CutoffReached {
            total_captured: 0,
            max_events: 0
        }
    ));

    let cfg = DbgTraceConfig::bounded(3)
        .with_ring_capacity(2)
        .with_filter(MfaFilter::all().module("kv").actor(a));
    let mut tracer = BoundedDbgTracer::new(cfg);

    // Filtered out by actor and module.
    assert_eq!(
        tracer.record_call(1, b, MfaKey::new("kv", "get", 1), "k"),
        TraceRecordStatus::FilteredOut
    );
    assert_eq!(
        tracer.record_call(1, a, MfaKey::new("other", "get", 1), "k"),
        TraceRecordStatus::FilteredOut
    );

    let long_utf8 = "é".repeat(100);
    assert!(matches!(
        tracer.record_call(2, a, MfaKey::new("kv", "put", 2), &long_utf8),
        TraceRecordStatus::Recorded {
            seq: 1,
            remaining_budget: 2
        }
    ));
    assert!(matches!(
        tracer.record_return(3, a, MfaKey::new("kv", "put", 2), "ok"),
        TraceRecordStatus::Recorded {
            seq: 2,
            remaining_budget: 1
        }
    ));
    assert!(matches!(
        tracer.record_exception(4, a, MfaKey::new("kv", "put", 2), "timeout\nretry"),
        TraceRecordStatus::Recorded {
            seq: 3,
            remaining_budget: 0
        }
    ));
    assert!(tracer.cutoff_reached());
    assert!(!tracer.is_active());
    assert!(matches!(
        tracer.record_call(5, a, MfaKey::new("kv", "put", 2), "after-cutoff"),
        TraceRecordStatus::CutoffReached {
            total_captured: 3,
            max_events: 3
        }
    ));

    let sum = tracer.summary();
    assert_eq!(sum.captured_total, 3);
    assert_eq!(sum.buffered_events, 2);
    assert_eq!(sum.dropped_overwritten, 1);
    assert_eq!(sum.suppressed_after_cutoff, 1);
    assert_eq!(sum.filtered_out, 2);

    let meta = tracer.export_prof_metadata();
    assert!(meta.starts_with(PROF_KIT_MAGIC));
    assert!(meta.contains("kv:put/2"));
    assert!(meta.contains("lane=vm cat=vm"));
    assert!(meta.contains("timeout retry"));
    let seqs: Vec<u64> = tracer.events().iter().map(|ev| ev.seq).collect();
    assert_eq!(seqs, vec![2, 3]);
    assert!(
        tracer
            .events()
            .iter()
            .all(|ev| ev.kind != DbgEventKind::Call)
    );
}

#[test]
fn observer_snapshot_and_backend_parity_table_are_complete() {
    let mut rt = ActorRuntime::new_virtual(100);
    let mut tree = SupervisorTree::new();
    let root = tree
        .create_supervisor(
            &mut rt,
            SupervisorConfig::new("root", Strategy::OneForOne, RestartIntensity::new(3, 5_000)),
            None,
        )
        .unwrap();
    let worker = tree
        .start_child(
            &mut rt,
            root,
            ChildSpec::new("worker", RestartPolicy::Permanent),
        )
        .unwrap();

    rt.send_raw(None, worker, ActorPayload::Str("ping".into()))
        .unwrap();
    rt.send_raw(None, worker, ActorPayload::Str("pong".into()))
        .unwrap();
    let _ = rt.charge_actor_reductions(worker, 120).unwrap();

    let mut tracer = BoundedDbgTracer::new(DbgTraceConfig::bounded(8));
    let _ = tracer.record_call(100, worker, MfaKey::new("app", "work", 1), "ping");

    let snap = capture_observer_snapshot(&rt, &tree, &tracer, &[]);
    assert_eq!(snap.captured_at_ms, 100);
    assert!(snap.virtual_clock);
    assert_eq!(snap.supervisors.len(), 1);
    assert_eq!(snap.edges.len(), 1);
    assert_eq!(snap.max_mailbox_depth(), 2);
    assert_eq!(snap.total_reductions(), 120);
    assert_eq!(snap.trace_events.len(), 1);

    let text = snap.format_summary_text();
    assert!(text.contains("observer t=100ms"));
    assert!(text.contains("sup#1 name=root strategy=one_for_one"));
    assert!(text.contains("max_mailbox=2"));

    assert_eq!(OTP_BACKEND_PARITY_TABLE.len(), ActorBackend::ALL.len());
    for &backend in ActorBackend::ALL {
        let entry = otp_backend_parity(backend);
        assert_eq!(entry.backend, backend);
        assert_eq!(entry.new_opcodes, 0);
        let joined = format!(
            "{} {} {} {} {}",
            entry.supervision_trees,
            entry.intensity_budgets,
            entry.dbg_trace,
            entry.observer_snapshot,
            entry.notes
        )
        .to_lowercase();
        assert!(!joined.contains("todo!"));
        assert!(!joined.contains("unimplemented!"));
    }
}
