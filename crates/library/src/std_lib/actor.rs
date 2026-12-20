// r[impl lina.actor.region-heap]
// r[impl lina.actor.reduction-budget]
// r[impl lina.actor.subject-selector]
//! `std::actor` — isolated actors backed by per-actor bump-allocated region
//! heaps, reduction-count preemption budgets, virtual/real clocks, and `Down`
//! monitors.

use macros::native;
use vm::{
    ActorId, ActorPayload, ActorRuntimeFixture, BudgetCheck, Ctx, DEFAULT_ACTOR_HEAP_LIMIT_BYTES,
    DEFAULT_REDUCTION_BUDGET, ReductionBudget, api::Api, conversion::Raisable,
};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::actor");
    m.add(spawn);
    m.add(is_alive);
    m.add(send_text);
    m.add(recv_text);
    m.add(charge_reductions);
    m.add(crash);
    m.add(monitor);
    m.add(advance_virtual_ms);
    m.add(now_ms);
    m.add(heap_live_bytes);
    m.add(backend_count);
}

/// Spawn a new isolated actor with optional reduction `quantum`, lifetime
/// `hard_limit`, and isolated region `heap_limit_bytes`.
#[native]
#[effects()]
fn spawn<'gc>(
    ctx: Ctx<'gc>,
    name: &str,
    quantum: Option<i64>,
    hard_limit: Option<i64>,
    heap_limit_bytes: Option<i64>,
) -> i64 {
    let q = quantum
        .map(|v| v.max(1) as u64)
        .unwrap_or(DEFAULT_REDUCTION_BUDGET);
    let cap = hard_limit.map(|v| v.max(1) as u64);
    let heap = heap_limit_bytes
        .map(|v| v.max(1024) as usize)
        .unwrap_or(DEFAULT_ACTOR_HEAP_LIMIT_BYTES);
    let mut rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow_mut();
    rt.spawn(name, None, ReductionBudget::new(q, cap), heap)
        .to_raw()
}

/// True if `actor_raw` refers to a live actor that has not exited or crashed.
#[native]
#[effects()]
fn is_alive<'gc>(ctx: Ctx<'gc>, actor_raw: i64) -> bool {
    let rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow();
    rt.is_alive(ActorId::from_raw(actor_raw))
}

/// Send an owned UTF-8 message payload to `to_raw`'s isolated mailbox.
#[native]
#[effects()]
fn send_text<'gc>(ctx: Ctx<'gc>, to_raw: i64, text: &str) -> Raisable<i64> {
    let mut rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow_mut();
    rt.send_raw(
        None,
        ActorId::from_raw(to_raw),
        ActorPayload::Str(text.to_string()),
    )
    .map(|seq| seq as i64)
    .map_err(|e| e.to_string())
    .into()
}

/// Pop the next UTF-8 message payload from `actor_raw`'s mailbox, if present.
#[native]
#[effects()]
fn recv_text<'gc>(ctx: Ctx<'gc>, actor_raw: i64) -> Option<String> {
    let mut rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow_mut();
    let env = rt.recv_raw(ActorId::from_raw(actor_raw)).ok()??;
    match env.payload {
        ActorPayload::Str(s) => Some(s),
        _ => None,
    }
}

/// Charge `work_units` reductions against `actor_raw`. Returns `"continue"`,
/// `"yielded"`, or `"terminated"`.
#[native]
#[effects()]
fn charge_reductions<'gc>(ctx: Ctx<'gc>, actor_raw: i64, work_units: i64) -> Raisable<String> {
    let mut rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow_mut();
    rt.charge_actor_reductions(ActorId::from_raw(actor_raw), work_units.max(0) as u64)
        .map(|check| match check {
            BudgetCheck::Continue { .. } => "continue".to_string(),
            BudgetCheck::Yielded { .. } => "yielded".to_string(),
            BudgetCheck::Terminated { .. } => "terminated".to_string(),
        })
        .map_err(|e| e.to_string())
        .into()
}

/// Crash `actor_raw`, reclaiming its isolated region heap in O(1) without
/// touching parent or peer heaps, and returning the number of freed slots.
#[native]
#[effects()]
fn crash<'gc>(ctx: Ctx<'gc>, actor_raw: i64, reason: &str) -> i64 {
    let mut rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow_mut();
    rt.crash_actor(ActorId::from_raw(actor_raw), reason)
        .map(|receipt| receipt.freed_slots as i64)
        .unwrap_or(0)
}

/// Register a `Down` monitor so `watcher_raw` observes exits of `target_raw`.
#[native]
#[effects()]
fn monitor<'gc>(ctx: Ctx<'gc>, watcher_raw: i64, target_raw: i64) -> Raisable<i64> {
    let mut rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow_mut();
    rt.monitor(
        ActorId::from_raw(watcher_raw),
        ActorId::from_raw(target_raw),
    )
    .map(|m| m.0 as i64)
    .map_err(|e| e.to_string())
    .into()
}

/// Advance the deterministic virtual clock by `delta_ms` milliseconds.
#[native]
#[effects()]
fn advance_virtual_ms<'gc>(ctx: Ctx<'gc>, delta_ms: i64) -> i64 {
    let mut rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow_mut();
    rt.advance_virtual_ms(delta_ms.max(0) as u64) as i64
}

/// Current actor runtime clock timestamp in milliseconds.
#[native]
#[effects()]
fn now_ms<'gc>(ctx: Ctx<'gc>) -> i64 {
    let rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow();
    rt.now_ms() as i64
}

/// Live byte count currently allocated inside `actor_raw`'s isolated region heap.
#[native]
#[effects()]
fn heap_live_bytes<'gc>(ctx: Ctx<'gc>, actor_raw: i64) -> i64 {
    let rt = ctx.fixture::<ActorRuntimeFixture>().0.borrow();
    rt.actor(ActorId::from_raw(actor_raw))
        .map(|rec| rec.heap.live_bytes() as i64)
        .unwrap_or(0)
}

/// Number of backends covered by the exhaustive `std::actor` parity table.
#[native]
#[effects()]
fn backend_count() -> i64 {
    vm::ACTOR_BACKEND_PARITY_TABLE.len() as i64
}
