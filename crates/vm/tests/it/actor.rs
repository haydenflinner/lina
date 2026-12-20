// r[verify lina.actor.region-heap]
// r[verify lina.actor.reduction-budget]
// r[verify lina.actor.subject-selector]
// r[verify lina.actor.backend-parity]
//! Integration tests for isolated actor region heaps, reduction-budget
//! preemption, typed `Subject<Msg>` mailboxes, `Selector<T>` multi-wait,
//! deterministic virtual-clock scheduling, and static backend parity.

use vm::{
    ACTOR_BACKEND_PARITY_TABLE, ActorBackend, ActorError, ActorPayload, ActorRegionHeap,
    ActorRuntime, ActorSliceOutcome, ActorState, BudgetCheck, DownEvent, ExitReason, InlineStruct,
    MessageCodec, ReductionBudget, Selector, TimerId, Val, Vm, actor_backend_parity, run_vm_slice,
};

#[derive(Clone, Debug, PartialEq, Eq)]
enum WorkerMsg {
    Ping(i64),
    Label(String),
}

impl MessageCodec for WorkerMsg {
    const TYPE_TAG: &'static str = "WorkerMsg";

    fn encode(&self) -> ActorPayload {
        match self {
            Self::Ping(n) => ActorPayload::List(vec![
                ActorPayload::Str("ping".into()),
                ActorPayload::Int(*n),
            ]),
            Self::Label(s) => ActorPayload::List(vec![
                ActorPayload::Str("label".into()),
                ActorPayload::Str(s.clone()),
            ]),
        }
    }

    fn decode(payload: &ActorPayload) -> Option<Self> {
        let ActorPayload::List(items) = payload else {
            return None;
        };
        match (items.first()?, items.get(1)?) {
            (ActorPayload::Str(tag), ActorPayload::Int(n)) if tag == "ping" => Some(Self::Ping(*n)),
            (ActorPayload::Str(tag), ActorPayload::Str(s)) if tag == "label" => {
                Some(Self::Label(s.clone()))
            }
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SelectedEvent {
    Msg(WorkerMsg),
    Count(i64),
    Timeout(TimerId, u64),
    Down(DownEvent),
}

#[test]
fn region_heap_lexical_reset_and_inline_struct_reuse() {
    let mut rt = ActorRuntime::new_virtual(0);
    let actor = rt.spawn("worker", None, ReductionBudget::default(), 64 * 1024);
    let mut heap = ActorRegionHeap::new(actor, 64 * 1024);

    let inline = InlineStruct::try_new(7, &[Val::Int(42), Val::Bool(true)]).unwrap();
    let base_ref = heap.alloc(ActorPayload::Inline(inline)).unwrap();
    assert_eq!(heap.live_slots(), 1);

    let _gen = heap.enter();
    let temp_ref = heap.alloc(ActorPayload::Str("ephemeral".into())).unwrap();
    assert_eq!(heap.live_slots(), 2);
    assert!(heap.get(temp_ref).is_some());

    assert!(heap.exit());
    assert_eq!(heap.live_slots(), 1);
    assert!(heap.get(temp_ref).is_none());
    assert!(heap.get(base_ref).is_some());
    assert_eq!(heap.total_resets, 1);
}

#[test]
fn region_heap_enforces_limit_without_corrupting_existing_slots() {
    let mut rt = ActorRuntime::new_virtual(0);
    let actor = rt.spawn("bounded", None, ReductionBudget::default(), 1024);
    let keep = rt.alloc_in_actor(actor, ActorPayload::Int(99)).unwrap();
    let err = rt
        .alloc_in_actor(actor, ActorPayload::Bytes(vec![0u8; 2048]))
        .unwrap_err();
    assert!(matches!(err, ActorError::HeapLimitExceeded { .. }));
    assert_eq!(
        rt.get_in_actor(actor, keep).unwrap(),
        &ActorPayload::Int(99)
    );
}

#[test]
fn crash_teardown_is_o1_and_isolated_from_parent_and_peers() {
    let mut rt = ActorRuntime::new_virtual(10);
    let parent = rt.spawn("parent", None, ReductionBudget::default(), 64 * 1024);
    let peer = rt.spawn("peer", Some(parent), ReductionBudget::default(), 64 * 1024);
    let victim = rt.spawn(
        "victim",
        Some(parent),
        ReductionBudget::default(),
        64 * 1024,
    );

    let parent_ref = rt
        .alloc_in_actor(parent, ActorPayload::Str("parent-state".into()))
        .unwrap();
    let peer_ref = rt
        .alloc_in_actor(peer, ActorPayload::Str("peer-state".into()))
        .unwrap();
    let victim_refs: Vec<_> = (0..32)
        .map(|i| rt.alloc_in_actor(victim, ActorPayload::Int(i)).unwrap())
        .collect();

    let mref = rt.monitor(parent, victim).unwrap();
    let receipt = rt.crash_actor(victim, "divide by zero").unwrap();
    assert!(receipt.o1_truncate);
    assert_eq!(receipt.freed_slots, 32);
    assert!(!rt.is_alive(victim));

    // Victim handles are immediately invalid.
    for stale in victim_refs {
        assert!(matches!(
            rt.get_in_actor(victim, stale),
            Err(ActorError::StaleRegionRef { .. })
        ));
    }

    // Parent and peer heaps stay completely intact.
    assert!(rt.is_alive(parent));
    assert!(rt.is_alive(peer));
    assert_eq!(
        rt.get_in_actor(parent, parent_ref).unwrap(),
        &ActorPayload::Str("parent-state".into())
    );
    assert_eq!(
        rt.get_in_actor(peer, peer_ref).unwrap(),
        &ActorPayload::Str("peer-state".into())
    );

    // Parent receives a DownEvent carrying the crash reason and virtual timestamp.
    let sel = Selector::new().selecting_down(mref, SelectedEvent::Down);
    let ev = rt.select(parent, &sel).unwrap().unwrap();
    match ev {
        SelectedEvent::Down(down) => {
            assert_eq!(down.monitor, mref);
            assert_eq!(down.target, victim);
            assert_eq!(down.at_ms, 10);
            assert_eq!(down.reason, ExitReason::Crashed("divide by zero".into()));
        }
        other => panic!("expected Down event, got {other:?}"),
    }
}

#[test]
fn runaway_vm_loop_yields_on_reduction_quantum_and_terminates_at_hard_limit() {
    let mut vm = Vm::compile("let i = 0;\nwhile true { i += 1; }", |_| {}).unwrap();
    let mut budget = ReductionBudget::new(250, Some(600));

    let s1 = run_vm_slice(&mut vm, &mut budget).unwrap();
    assert_eq!(s1, ActorSliceOutcome::Yielded { consumed: 250 });
    assert_eq!(budget.yield_count, 1);
    budget.rearm();

    let s2 = run_vm_slice(&mut vm, &mut budget).unwrap();
    assert_eq!(s2, ActorSliceOutcome::Yielded { consumed: 250 });
    assert_eq!(budget.yield_count, 2);
    budget.rearm();

    let s3 = run_vm_slice(&mut vm, &mut budget).unwrap();
    assert_eq!(
        s3,
        ActorSliceOutcome::Terminated {
            total_consumed: 600,
            hard_limit: 600,
        }
    );
    assert_eq!(budget.exhausted_count, 1);
}

#[test]
fn reduction_scheduler_isolates_runaway_actor_from_healthy_peer() {
    let mut rt = ActorRuntime::new_virtual(0);
    let healthy = rt.spawn("healthy", None, ReductionBudget::new(100, None), 64 * 1024);
    let runaway = rt.spawn(
        "runaway",
        None,
        ReductionBudget::new(100, Some(250)),
        64 * 1024,
    );
    let mon = rt.monitor(healthy, runaway).unwrap();

    let summary = rt.run_scheduler(10, |id| if id == runaway { 120 } else { 20 });
    assert!(summary.terminations >= 1);
    assert!(rt.is_alive(healthy));
    assert!(!rt.is_alive(runaway));

    let sel = Selector::new().selecting_down(mon, SelectedEvent::Down);
    let ev = rt.select(healthy, &sel).unwrap().unwrap();
    assert!(matches!(
        ev,
        SelectedEvent::Down(DownEvent {
            reason: ExitReason::ReductionLimitExceeded { .. },
            ..
        })
    ));
}

#[test]
fn typed_subject_and_selector_multi_wait_round_trips() {
    let mut rt = ActorRuntime::new_virtual(100);
    let owner = rt.spawn("owner", None, ReductionBudget::default(), 64 * 1024);
    let peer = rt.spawn("peer", None, ReductionBudget::default(), 64 * 1024);

    let msg_sub = rt.new_subject::<WorkerMsg>(owner).unwrap();
    let cnt_sub = rt.new_subject::<i64>(owner).unwrap();
    let timer = rt.after_ms(owner, 50).unwrap();
    let mon = rt.monitor(owner, peer).unwrap();

    let sel = Selector::new()
        .selecting(&msg_sub, SelectedEvent::Msg)
        .selecting(&cnt_sub, SelectedEvent::Count)
        .selecting_timer(timer, SelectedEvent::Timeout)
        .selecting_down(mon, SelectedEvent::Down);

    // Nothing ready before send, timer deadline, or peer crash.
    assert!(rt.select(owner, &sel).unwrap().is_none());
    assert_eq!(rt.next_due_timer_ms(), Some(150));

    // Typed subject round-trips.
    rt.send_subject(&msg_sub, WorkerMsg::Label("ready".into()))
        .unwrap();
    rt.send_subject(&cnt_sub, 77).unwrap();
    assert_eq!(
        rt.select(owner, &sel).unwrap(),
        Some(SelectedEvent::Msg(WorkerMsg::Label("ready".into())))
    );
    assert_eq!(
        rt.select(owner, &sel).unwrap(),
        Some(SelectedEvent::Count(77))
    );

    // Virtual timer fires only once the clock crosses its due timestamp.
    rt.advance_virtual_ms(49);
    assert!(rt.select(owner, &sel).unwrap().is_none());
    rt.advance_virtual_ms(1);
    assert_eq!(
        rt.select(owner, &sel).unwrap(),
        Some(SelectedEvent::Timeout(timer, 150))
    );

    // Timer fires once and does not re-trigger.
    assert!(rt.select(owner, &sel).unwrap().is_none());

    // Monitor Down fires when peer crashes.
    rt.crash_actor(peer, "boom").unwrap();
    assert!(matches!(
        rt.select(owner, &sel).unwrap(),
        Some(SelectedEvent::Down(DownEvent {
            target,
            reason: ExitReason::Crashed(_),
            ..
        })) if target == peer
    ));
}

#[test]
fn deterministic_virtual_clock_scheduling_replay_matches() {
    fn run_once() -> (usize, usize, usize, u64, bool) {
        let mut rt = ActorRuntime::new_virtual(0);
        let a = rt.spawn("a", None, ReductionBudget::new(50, Some(200)), 16 * 1024);
        let b = rt.spawn("b", None, ReductionBudget::new(50, Some(500)), 16 * 1024);
        let t = rt.after_ms(b, 25).unwrap();
        let summary = rt.run_scheduler(12, |id| if id == a { 60 } else { 30 });
        rt.advance_virtual_ms(25);
        let sel = Selector::new().selecting_timer(t, |id, due| (id, due));
        let fired = rt.select(b, &sel).unwrap().is_some();
        (
            summary.steps_executed,
            summary.yields,
            summary.terminations,
            rt.now_ms(),
            fired,
        )
    }

    assert_eq!(run_once(), run_once());
}

#[test]
fn budget_charge_semantics_yield_and_terminate() {
    let mut b = ReductionBudget::new(10, Some(25));
    assert_eq!(b.charge(4), BudgetCheck::Continue { remaining: 6 });
    assert!(matches!(b.charge(6), BudgetCheck::Yielded { .. }));
    b.rearm();
    assert!(matches!(b.charge(10), BudgetCheck::Yielded { .. }));
    b.rearm();
    assert_eq!(
        b.charge(10),
        BudgetCheck::Terminated {
            total_consumed: 25,
            hard_limit: 25,
        }
    );
}

#[test]
fn backend_parity_table_is_exhaustive_and_has_no_stubs() {
    assert_eq!(ACTOR_BACKEND_PARITY_TABLE.len(), ActorBackend::ALL.len());
    for &backend in ActorBackend::ALL {
        let entry = actor_backend_parity(backend);
        assert_eq!(entry.backend, backend);
        assert!(!entry.name.is_empty());
        assert!(!entry.region_heap.is_empty());
        assert!(!entry.reduction_budget.is_empty());
        assert!(!entry.subject_selector.is_empty());
        let joined = format!(
            "{} {} {} {}",
            entry.region_heap, entry.reduction_budget, entry.subject_selector, entry.notes
        )
        .to_lowercase();
        assert!(!joined.contains("todo!"), "{}", entry.name);
        assert!(!joined.contains("unimplemented!"), "{}", entry.name);
    }
    assert!(
        ACTOR_BACKEND_PARITY_TABLE
            .iter()
            .any(|e| e.backend == ActorBackend::Vm)
    );
    assert!(
        ACTOR_BACKEND_PARITY_TABLE
            .iter()
            .any(|e| e.backend == ActorBackend::Wasmgen)
    );
}

#[test]
fn actor_state_tracks_exit_after_reap() {
    let mut rt = ActorRuntime::new_virtual(0);
    let first = rt.spawn("ephemeral", None, ReductionBudget::default(), 4096);
    rt.crash_actor(first, "stop").unwrap();
    assert!(matches!(
        rt.actor(first).unwrap().state,
        ActorState::Exited(ExitReason::Crashed(_))
    ));
    assert!(rt.reap(first));
    let second = rt.spawn("respawn", None, ReductionBudget::default(), 4096);
    assert_ne!(first, second);
    assert!(!rt.is_alive(first));
    assert!(rt.is_alive(second));
}
