// r[impl lina.actor.region-heap]
// r[impl lina.actor.reduction-budget]
//! Isolated actor runtime backed by per-actor bump-allocated region heaps and
//! BEAM-style reduction-count preemption budgets.
//!
//! Each actor owns an independent [`ActorRegionHeap`] reusing [`RegionRef`]
//! generation-guarded handles and [`InlineStruct`] unboxed scalar aggregates
//! from [`crate::region`]. A crashing actor reclaims its entire region heap in
//! O(1) without tracing parent or peer heaps, and runaway execution either
//! yields at its reduction quantum or terminates cleanly when its hard limit is
//! exceeded.

use std::{cell::RefCell, collections::VecDeque};

use web_time::Instant;

use crate::{
    Error, LocatedRtErr, RtErr, Vm,
    region::{InlineStruct, RegionRef},
};

/// Default BEAM-style reduction quantum per actor scheduling slice.
pub const DEFAULT_REDUCTION_BUDGET: u64 = 4_000;

/// Default per-actor isolated region heap cap (4 MiB).
pub const DEFAULT_ACTOR_HEAP_LIMIT_BYTES: usize = 4 << 20;

/// Generation-tagged actor identifier. Stale IDs after crash or exit never
/// alias a newly spawned actor occupying the same table slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ActorId {
    pub index: u32,
    pub generation: u32,
}

impl ActorId {
    /// Pack `(index, generation)` into a stable 64-bit integer handle.
    pub fn to_raw(self) -> i64 {
        (((self.generation as u64) << 32) | (self.index as u64)) as i64
    }

    /// Unpack a handle previously returned by [`ActorId::to_raw`].
    pub fn from_raw(raw: i64) -> Self {
        let bits = raw as u64;
        Self {
            index: bits as u32,
            generation: (bits >> 32) as u32,
        }
    }
}

/// Owned, GC-free payload stored inside an actor's isolated region heap and
/// copied across actor mailbox boundaries. No `gc-arena` handle can ever cross
/// between actors or into a parent VM heap.
#[derive(Clone, Debug, PartialEq)]
pub enum ActorPayload {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
    /// Unboxed 4-slot scalar aggregate reused directly from [`crate::region`].
    Inline(InlineStruct),
    List(Vec<ActorPayload>),
    Dict(Vec<(String, ActorPayload)>),
}

impl ActorPayload {
    /// Conservative heap-byte estimate charged against the owning actor's
    /// [`ActorRegionHeap`] budget.
    pub fn approx_bytes(&self) -> usize {
        match self {
            Self::Null | Self::Bool(_) | Self::Int(_) | Self::Float(_) => 16,
            Self::Inline(_) => 48,
            Self::Str(s) => 24 + s.len(),
            Self::Bytes(b) => 24 + b.len(),
            Self::List(items) => 24 + items.iter().map(Self::approx_bytes).sum::<usize>(),
            Self::Dict(entries) => {
                24 + entries
                    .iter()
                    .map(|(k, v)| 24 + k.len() + v.approx_bytes())
                    .sum::<usize>()
            }
        }
    }
}

/// One bump-allocated slot inside an actor's private [`ActorRegionHeap`].
#[derive(Clone, Debug)]
pub struct ActorRegionSlot {
    pub generation: u32,
    pub struct_id: u32,
    pub payload: ActorPayload,
    pub bytes: usize,
}

/// Summary returned by an O(1) crash or reset teardown on an actor's region.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct TeardownReceipt {
    pub actor: ActorId,
    pub freed_slots: usize,
    pub freed_bytes: usize,
    pub invalidated_generation: u32,
    pub o1_truncate: bool,
}

/// Errors produced by per-actor isolated region operations or scheduler calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActorError {
    /// Target actor does not exist or its generation no longer matches.
    DeadActor(ActorId),
    /// Target actor has already exited with the recorded reason.
    ExitedActor(ActorId, ExitReason),
    /// Allocation would exceed the actor's isolated region heap limit.
    HeapLimitExceeded {
        actor: ActorId,
        used: usize,
        limit: usize,
    },
    /// Reduction budget reached the hard termination limit.
    ReductionLimitExceeded {
        actor: ActorId,
        consumed: u64,
        limit: u64,
    },
    /// Stale or mismatched [`RegionRef`] handle passed to an actor heap.
    StaleRegionRef { actor: ActorId, handle: RegionRef },
    /// Attempted to access a region frame when none is active.
    InvalidOperation(String),
}

impl std::fmt::Display for ActorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::DeadActor(id) => {
                write!(f, "actor {}@{} is not alive", id.index, id.generation)
            }
            Self::ExitedActor(id, reason) => {
                write!(f, "actor {}@{} exited: {reason}", id.index, id.generation)
            }
            Self::HeapLimitExceeded { actor, used, limit } => {
                write!(
                    f,
                    "actor {}@{} heap limit exceeded ({used} > {limit} bytes)",
                    actor.index, actor.generation
                )
            }
            Self::ReductionLimitExceeded {
                actor,
                consumed,
                limit,
            } => {
                write!(
                    f,
                    "actor {}@{} exceeded reduction limit ({consumed} > {limit})",
                    actor.index, actor.generation
                )
            }
            Self::StaleRegionRef { actor, handle } => {
                write!(
                    f,
                    "stale region ref ({}, {}) on actor {}@{}",
                    handle.slot, handle.generation, actor.index, actor.generation
                )
            }
            Self::InvalidOperation(msg) => f.write_str(msg),
        }
    }
}

impl std::error::Error for ActorError {}

/// Isolated per-actor bump-allocated region heap.
///
/// Mirrors [`crate::region::RegionStack`] semantics without sharing a
/// `gc-arena` heap with parent or sibling actors. Exiting a lexical frame or
/// crashing the actor truncates slots in O(1) and bumps `next_gen` so every
/// prior [`RegionRef`] becomes immediately unresolvable.
#[derive(Clone, Debug)]
pub struct ActorRegionHeap {
    owner: ActorId,
    slots: Vec<ActorRegionSlot>,
    frames: Vec<(usize, u32, usize)>,
    next_gen: u32,
    live_bytes: usize,
    limit_bytes: usize,
    pub total_allocs: u64,
    pub total_resets: u64,
    pub total_teardowns: u64,
}

impl ActorRegionHeap {
    /// Create a fresh isolated heap for `owner` capped at `limit_bytes`.
    pub fn new(owner: ActorId, limit_bytes: usize) -> Self {
        Self {
            owner: owner,
            slots: Vec::new(),
            frames: Vec::new(),
            next_gen: 1,
            live_bytes: 0,
            limit_bytes: limit_bytes,
            total_allocs: 0,
            total_resets: 0,
            total_teardowns: 0,
        }
    }

    pub fn owner(&self) -> ActorId {
        self.owner
    }

    pub fn live_slots(&self) -> usize {
        self.slots.len()
    }

    pub fn live_bytes(&self) -> usize {
        self.live_bytes
    }

    pub fn limit_bytes(&self) -> usize {
        self.limit_bytes
    }

    pub fn frame_depth(&self) -> usize {
        self.frames.len()
    }

    pub fn current_generation(&self) -> u32 {
        self.frames
            .last()
            .map(|&(_, g, _)| g)
            .unwrap_or(self.next_gen)
    }

    /// Push a lexical region frame mark inside this actor's isolated heap.
    pub fn enter(&mut self) -> u32 {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.frames
            .push((self.slots.len(), generation, self.live_bytes));
        generation
    }

    /// Pop the innermost region frame and reclaim all its slots in O(1).
    pub fn exit(&mut self) -> bool {
        if let Some((mark, _, saved_bytes)) = self.frames.pop() {
            self.slots.truncate(mark);
            self.live_bytes = saved_bytes;
            self.total_resets = self.total_resets.saturating_add(1);
            true
        } else {
            false
        }
    }

    /// Allocate a GC-free [`ActorPayload`] in this actor's private heap.
    pub fn alloc(&mut self, payload: ActorPayload) -> Result<RegionRef, ActorError> {
        self.alloc_with_struct(0, payload)
    }

    /// Allocate a typed struct payload tagged with `struct_id` in this heap.
    pub fn alloc_with_struct(
        &mut self,
        struct_id: u32,
        payload: ActorPayload,
    ) -> Result<RegionRef, ActorError> {
        let bytes = payload.approx_bytes();
        let next_bytes = self.live_bytes.saturating_add(bytes);
        if next_bytes > self.limit_bytes {
            return Err(ActorError::HeapLimitExceeded {
                actor: self.owner,
                used: next_bytes,
                limit: self.limit_bytes,
            });
        }
        let generation = self.current_generation();
        let slot = self.slots.len() as u32;
        self.slots.push(ActorRegionSlot {
            generation: generation,
            struct_id: struct_id,
            payload: payload,
            bytes: bytes,
        });
        self.live_bytes = next_bytes;
        self.total_allocs = self.total_allocs.saturating_add(1);
        Ok(RegionRef {
            generation: generation,
            slot: slot,
        })
    }

    /// Look up a live slot guarded by its generation tag.
    pub fn get(&self, handle: RegionRef) -> Option<&ActorRegionSlot> {
        let entry = self.slots.get(handle.slot as usize)?;
        (entry.generation == handle.generation).then_some(entry)
    }

    /// Mutably look up a live slot guarded by its generation tag.
    pub fn get_mut(&mut self, handle: RegionRef) -> Option<&mut ActorRegionSlot> {
        let entry = self.slots.get_mut(handle.slot as usize)?;
        (entry.generation == handle.generation).then_some(entry)
    }

    /// Reset all slots in O(1) while retaining buffer capacity for reuse.
    pub fn reset_o1(&mut self) -> TeardownReceipt {
        let invalidated = self.current_generation();
        let freed_slots = self.slots.len();
        let freed_bytes = self.live_bytes;
        self.slots.clear();
        self.frames.clear();
        self.live_bytes = 0;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.total_resets = self.total_resets.saturating_add(1);
        TeardownReceipt {
            actor: self.owner,
            freed_slots: freed_slots,
            freed_bytes: freed_bytes,
            invalidated_generation: invalidated,
            o1_truncate: true,
        }
    }

    /// Tear down the entire actor region heap in O(1) after a crash or kill,
    /// freeing backing storage and invalidating every outstanding handle.
    pub fn crash_teardown_o1(&mut self) -> TeardownReceipt {
        let invalidated = self.current_generation();
        let freed_slots = self.slots.len();
        let freed_bytes = self.live_bytes;
        self.slots.truncate(0);
        self.slots.shrink_to_fit();
        self.frames.clear();
        self.live_bytes = 0;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.total_teardowns = self.total_teardowns.saturating_add(1);
        TeardownReceipt {
            actor: self.owner,
            freed_slots: freed_slots,
            freed_bytes: freed_bytes,
            invalidated_generation: invalidated,
            o1_truncate: true,
        }
    }
}

/// Outcome of charging reductions against an actor's [`ReductionBudget`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum BudgetCheck {
    Continue {
        remaining: u64,
    },
    Yielded {
        consumed_in_slice: u64,
        total_consumed: u64,
    },
    Terminated {
        total_consumed: u64,
        hard_limit: u64,
    },
}

/// Cooperative/preemptive BEAM-style reduction counter for one actor.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct ReductionBudget {
    /// Reductions granted per scheduling slice before forcing a yield.
    pub quantum: u64,
    /// Reductions remaining in the current slice.
    pub remaining: u64,
    /// Cumulative reductions consumed across all slices.
    pub total_consumed: u64,
    /// Optional hard lifetime cap that triggers controlled termination.
    pub hard_limit: Option<u64>,
    /// Number of times this actor yielded because its slice quantum ran out.
    pub yield_count: u64,
    /// Number of times this actor hit its hard reduction cap.
    pub exhausted_count: u64,
}

impl Default for ReductionBudget {
    fn default() -> Self {
        Self::new(DEFAULT_REDUCTION_BUDGET, None)
    }
}

impl ReductionBudget {
    /// Construct a budget with slice `quantum` and optional lifetime `hard_limit`.
    pub fn new(quantum: u64, hard_limit: Option<u64>) -> Self {
        let q = quantum.max(1);
        Self {
            quantum: q,
            remaining: q,
            total_consumed: 0,
            hard_limit: hard_limit,
            yield_count: 0,
            exhausted_count: 0,
        }
    }

    /// Re-arm the slice quantum when the scheduler resumes this actor.
    pub fn rearm(&mut self) {
        self.remaining = self.quantum;
    }

    /// Charge `cost` reductions. Never panics or wraps; returns `Yielded` when
    /// the current quantum empties or `Terminated` when `hard_limit` is hit.
    pub fn charge(&mut self, cost: u64) -> BudgetCheck {
        let next_total = self.total_consumed.saturating_add(cost);
        if let Some(limit) = self.hard_limit
            && next_total > limit
        {
            self.total_consumed = limit;
            self.remaining = 0;
            self.exhausted_count = self.exhausted_count.saturating_add(1);
            return BudgetCheck::Terminated {
                total_consumed: self.total_consumed,
                hard_limit: limit,
            };
        }
        self.total_consumed = next_total;
        if cost >= self.remaining {
            let consumed_in_slice = self
                .quantum
                .saturating_sub(self.remaining)
                .saturating_add(cost);
            self.remaining = 0;
            self.yield_count = self.yield_count.saturating_add(1);
            BudgetCheck::Yielded {
                consumed_in_slice: consumed_in_slice,
                total_consumed: self.total_consumed,
            }
        } else {
            self.remaining -= cost;
            BudgetCheck::Continue {
                remaining: self.remaining,
            }
        }
    }
}

/// Result of running one preemptible VM execution slice under a [`ReductionBudget`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActorSliceOutcome {
    /// Execution completed normally within the slice.
    Finished { consumed: u64 },
    /// Execution consumed its slice quantum and yielded cooperatively.
    Yielded { consumed: u64 },
    /// Execution hit the actor's hard reduction limit and was terminated safely.
    Terminated {
        total_consumed: u64,
        hard_limit: u64,
    },
}

/// Execute one bounded slice of `vm` charged against `budget`.
///
/// Maps VM `OutOfFuel` cleanly to [`ActorSliceOutcome::Yielded`] (when within
/// `hard_limit`) or [`ActorSliceOutcome::Terminated`] (when the lifetime cap
/// is exhausted), ensuring runaway code never freezes the host scheduler.
pub fn run_vm_slice(vm: &mut Vm, budget: &mut ReductionBudget) -> Result<ActorSliceOutcome, Error> {
    let slice_cap = match budget.hard_limit {
        Some(limit) => {
            let lifetime_left = limit.saturating_sub(budget.total_consumed);
            if lifetime_left == 0 {
                budget.exhausted_count = budget.exhausted_count.saturating_add(1);
                return Ok(ActorSliceOutcome::Terminated {
                    total_consumed: budget.total_consumed,
                    hard_limit: limit,
                });
            }
            budget.remaining.min(lifetime_left).max(1)
        }
        None => budget.remaining.max(1),
    };

    vm.set_op_budget(slice_cap);
    match vm.run_frame() {
        Ok(done) => {
            let consumed = slice_cap.saturating_sub(vm.ops_left());
            let check = budget.charge(consumed);
            if done {
                Ok(ActorSliceOutcome::Finished { consumed })
            } else if let BudgetCheck::Terminated {
                total_consumed,
                hard_limit,
            } = check
            {
                Ok(ActorSliceOutcome::Terminated {
                    total_consumed,
                    hard_limit,
                })
            } else if let Some(limit) = budget.hard_limit
                && budget.total_consumed >= limit
            {
                budget.exhausted_count = budget.exhausted_count.saturating_add(1);
                Ok(ActorSliceOutcome::Terminated {
                    total_consumed: budget.total_consumed,
                    hard_limit: limit,
                })
            } else {
                Ok(ActorSliceOutcome::Yielded { consumed })
            }
        }
        Err(err) => {
            let is_fuel = err
                .downcast_ref::<LocatedRtErr>()
                .is_some_and(|loc| matches!(loc.kind, RtErr::OutOfFuel));
            if is_fuel {
                match budget.charge(slice_cap) {
                    BudgetCheck::Terminated {
                        total_consumed,
                        hard_limit,
                    } => Ok(ActorSliceOutcome::Terminated {
                        total_consumed: total_consumed,
                        hard_limit: hard_limit,
                    }),
                    BudgetCheck::Yielded { .. } | BudgetCheck::Continue { .. } => {
                        if let Some(limit) = budget.hard_limit
                            && budget.total_consumed >= limit
                        {
                            budget.exhausted_count = budget.exhausted_count.saturating_add(1);
                            Ok(ActorSliceOutcome::Terminated {
                                total_consumed: budget.total_consumed,
                                hard_limit: limit,
                            })
                        } else {
                            Ok(ActorSliceOutcome::Yielded {
                                consumed: slice_cap,
                            })
                        }
                    }
                }
            } else {
                Err(err)
            }
        }
    }
}

/// Reason an actor transitioned to [`ActorState::Exited`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ExitReason {
    Normal,
    Crashed(String),
    ReductionLimitExceeded { consumed: u64, limit: u64 },
    HeapLimitExceeded { used: usize, limit: usize },
    Killed(String),
}

impl std::fmt::Display for ExitReason {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Normal => f.write_str("normal"),
            Self::Crashed(msg) => write!(f, "crashed: {msg}"),
            Self::ReductionLimitExceeded { consumed, limit } => {
                write!(f, "reduction limit exceeded ({consumed}/{limit})")
            }
            Self::HeapLimitExceeded { used, limit } => {
                write!(f, "heap limit exceeded ({used}/{limit} bytes)")
            }
            Self::Killed(msg) => write!(f, "killed: {msg}"),
        }
    }
}

/// Scheduling lifecycle state for an actor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActorState {
    Ready,
    Waiting,
    Yielded,
    Exited(ExitReason),
}

/// Monotonic millisecond clock abstraction enabling deterministic simulation
/// alongside real-time host scheduling (wasm32-safe via `web_time::Instant`).
pub trait ActorClock {
    fn now_ms(&self) -> u64;
    fn is_virtual(&self) -> bool;
}

/// Deterministic manual clock for simulation tests and repeatable replays.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct VirtualClock {
    now_ms: u64,
}

impl VirtualClock {
    pub fn new(start_ms: u64) -> Self {
        Self { now_ms: start_ms }
    }

    pub fn advance_ms(&mut self, delta_ms: u64) -> u64 {
        self.now_ms = self.now_ms.saturating_add(delta_ms);
        self.now_ms
    }

    pub fn set_ms(&mut self, ms: u64) {
        self.now_ms = ms;
    }
}

impl ActorClock for VirtualClock {
    fn now_ms(&self) -> u64 {
        self.now_ms
    }

    fn is_virtual(&self) -> bool {
        true
    }
}

/// Real-time monotonic clock backed by `web_time::Instant` (safe on wasm32).
#[derive(Clone, Debug)]
pub struct RealClock {
    origin: Instant,
}

impl Default for RealClock {
    fn default() -> Self {
        Self {
            origin: Instant::now(),
        }
    }
}

impl ActorClock for RealClock {
    fn now_ms(&self) -> u64 {
        self.origin.elapsed().as_millis() as u64
    }

    fn is_virtual(&self) -> bool {
        false
    }
}

/// Envelope delivered into an actor's private raw mailbox.
#[derive(Clone, Debug)]
pub struct ActorEnvelope {
    pub seq: u64,
    pub sent_at_ms: u64,
    pub from: Option<ActorId>,
    pub payload: ActorPayload,
}

/// Live actor slot managed by [`ActorRuntime`].
#[derive(Debug)]
pub struct ActorRecord {
    pub id: ActorId,
    pub name: String,
    pub parent: Option<ActorId>,
    pub state: ActorState,
    pub heap: ActorRegionHeap,
    pub budget: ReductionBudget,
    pub mailbox: VecDeque<ActorEnvelope>,
    pub last_teardown: Option<TeardownReceipt>,
}

/// Summary returned by [`ActorRuntime::run_scheduler`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct SchedulerSummary {
    pub steps_executed: usize,
    pub yields: usize,
    pub terminations: usize,
    pub remaining_ready: usize,
}

/// Cooperative, reduction-preempted actor runtime with per-actor isolated
/// region heaps and deterministic scheduling.
#[derive(Debug)]
pub struct ActorRuntime {
    slots: Vec<Option<ActorRecord>>,
    next_gen: u32,
    next_seq: u64,
    ready_queue: VecDeque<ActorId>,
    virtual_clock: VirtualClock,
    real_clock: Option<RealClock>,
    pub total_spawns: u64,
    pub total_crashes: u64,
    pub total_messages: u64,
}

impl Default for ActorRuntime {
    fn default() -> Self {
        Self::new_virtual(0)
    }
}

impl ActorRuntime {
    /// Create a runtime driven by a deterministic [`VirtualClock`].
    pub fn new_virtual(start_ms: u64) -> Self {
        Self {
            slots: Vec::new(),
            next_gen: 1,
            next_seq: 1,
            ready_queue: VecDeque::new(),
            virtual_clock: VirtualClock::new(start_ms),
            real_clock: None,
            total_spawns: 0,
            total_crashes: 0,
            total_messages: 0,
        }
    }

    /// Create a runtime driven by a monotonic [`RealClock`].
    pub fn new_realtime() -> Self {
        Self {
            slots: Vec::new(),
            next_gen: 1,
            next_seq: 1,
            ready_queue: VecDeque::new(),
            virtual_clock: VirtualClock::new(0),
            real_clock: Some(RealClock::default()),
            total_spawns: 0,
            total_crashes: 0,
            total_messages: 0,
        }
    }

    /// Current timestamp in milliseconds (virtual or real clock).
    pub fn now_ms(&self) -> u64 {
        match &self.real_clock {
            Some(real) => real.now_ms(),
            None => self.virtual_clock.now_ms(),
        }
    }

    pub fn is_virtual_clock(&self) -> bool {
        self.real_clock.is_none()
    }

    /// Advance the virtual clock deterministically by `delta_ms`.
    pub fn advance_virtual_ms(&mut self, delta_ms: u64) -> u64 {
        self.virtual_clock.advance_ms(delta_ms)
    }

    /// Spawn a new isolated actor with its own region heap and reduction budget.
    pub fn spawn(
        &mut self,
        name: impl Into<String>,
        parent: Option<ActorId>,
        budget: ReductionBudget,
        heap_limit_bytes: usize,
    ) -> ActorId {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        let index = self
            .slots
            .iter()
            .position(|slot| slot.is_none())
            .unwrap_or_else(|| {
                let idx = self.slots.len();
                self.slots.push(None);
                idx
            });
        let id = ActorId {
            index: index as u32,
            generation: generation,
        };
        let record = ActorRecord {
            id: id,
            name: name.into(),
            parent: parent,
            state: ActorState::Ready,
            heap: ActorRegionHeap::new(id, heap_limit_bytes),
            budget: budget,
            mailbox: VecDeque::new(),
            last_teardown: None,
        };
        self.slots[index] = Some(record);
        self.ready_queue.push_back(id);
        self.total_spawns = self.total_spawns.saturating_add(1);
        id
    }

    /// Look up an actor record if the ID and generation match.
    pub fn actor(&self, id: ActorId) -> Option<&ActorRecord> {
        let record = self.slots.get(id.index as usize)?.as_ref()?;
        (record.id.generation == id.generation).then_some(record)
    }

    /// Mutably look up an actor record if the ID and generation match.
    pub fn actor_mut(&mut self, id: ActorId) -> Option<&mut ActorRecord> {
        let record = self.slots.get_mut(id.index as usize)?.as_mut()?;
        (record.id.generation == id.generation).then_some(record)
    }

    /// True if `id` refers to a live actor that has not exited.
    pub fn is_alive(&self, id: ActorId) -> bool {
        self.actor(id)
            .is_some_and(|r| !matches!(r.state, ActorState::Exited(_)))
    }

    /// Allocate a payload directly inside `id`'s isolated region heap.
    pub fn alloc_in_actor(
        &mut self,
        id: ActorId,
        payload: ActorPayload,
    ) -> Result<RegionRef, ActorError> {
        let record = self.actor_mut(id).ok_or(ActorError::DeadActor(id))?;
        if let ActorState::Exited(reason) = &record.state {
            return Err(ActorError::ExitedActor(id, reason.clone()));
        }
        record.heap.alloc(payload)
    }

    /// Read a payload from `id`'s isolated region heap using a generation-guarded handle.
    pub fn get_in_actor(
        &self,
        id: ActorId,
        handle: RegionRef,
    ) -> Result<&ActorPayload, ActorError> {
        let record = self.actor(id).ok_or(ActorError::DeadActor(id))?;
        record
            .heap
            .get(handle)
            .map(|slot| &slot.payload)
            .ok_or(ActorError::StaleRegionRef {
                actor: id,
                handle: handle,
            })
    }

    /// Send an owned GC-free payload into `to`'s private mailbox.
    pub fn send_raw(
        &mut self,
        from: Option<ActorId>,
        to: ActorId,
        payload: ActorPayload,
    ) -> Result<u64, ActorError> {
        let sent_at_ms = self.now_ms();
        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        let needs_wake = {
            let record = self.actor_mut(to).ok_or(ActorError::DeadActor(to))?;
            if let ActorState::Exited(reason) = &record.state {
                return Err(ActorError::ExitedActor(to, reason.clone()));
            }
            record.mailbox.push_back(ActorEnvelope {
                seq: seq,
                sent_at_ms: sent_at_ms,
                from: from,
                payload: payload,
            });
            let wake = matches!(record.state, ActorState::Waiting);
            if wake {
                record.state = ActorState::Ready;
            }
            wake
        };
        if needs_wake {
            self.ready_queue.push_back(to);
        }
        self.total_messages = self.total_messages.saturating_add(1);
        Ok(seq)
    }

    /// Pop the next FIFO envelope from `id`'s private mailbox.
    pub fn recv_raw(&mut self, id: ActorId) -> Result<Option<ActorEnvelope>, ActorError> {
        let record = self.actor_mut(id).ok_or(ActorError::DeadActor(id))?;
        if let ActorState::Exited(reason) = &record.state {
            return Err(ActorError::ExitedActor(id, reason.clone()));
        }
        Ok(record.mailbox.pop_front())
    }

    /// Crash `id` and reclaim ONLY `id`'s isolated region heap in O(1).
    /// Parent and peer actor heaps remain untouched.
    pub fn crash_actor(
        &mut self,
        id: ActorId,
        reason: impl Into<String>,
    ) -> Option<TeardownReceipt> {
        let reason_str = reason.into();
        let record = self.actor_mut(id)?;
        if matches!(record.state, ActorState::Exited(_)) {
            return record.last_teardown;
        }
        let receipt = record.heap.crash_teardown_o1();
        record.mailbox.clear();
        record.state = ActorState::Exited(ExitReason::Crashed(reason_str));
        record.last_teardown = Some(receipt);
        self.ready_queue.retain(|&queued| queued != id);
        self.total_crashes = self.total_crashes.saturating_add(1);
        Some(receipt)
    }

    /// Charge `work_units` reductions against `id`. Yields round-robin when the
    /// slice quantum is exhausted, or terminates and tears down `id`'s heap in
    /// O(1) when its hard lifetime limit is exceeded.
    pub fn charge_actor_reductions(
        &mut self,
        id: ActorId,
        work_units: u64,
    ) -> Result<BudgetCheck, ActorError> {
        let outcome = {
            let record = self.actor_mut(id).ok_or(ActorError::DeadActor(id))?;
            if let ActorState::Exited(reason) = &record.state {
                return Err(ActorError::ExitedActor(id, reason.clone()));
            }
            let check = record.budget.charge(work_units);
            match check {
                BudgetCheck::Continue { .. } => {}
                BudgetCheck::Yielded { .. } => {
                    record.state = ActorState::Yielded;
                }
                BudgetCheck::Terminated {
                    total_consumed,
                    hard_limit,
                } => {
                    let receipt = record.heap.crash_teardown_o1();
                    record.mailbox.clear();
                    record.last_teardown = Some(receipt);
                    record.state = ActorState::Exited(ExitReason::ReductionLimitExceeded {
                        consumed: total_consumed,
                        limit: hard_limit,
                    });
                }
            }
            check
        };
        match outcome {
            BudgetCheck::Continue { .. } => {}
            BudgetCheck::Yielded { .. } => {
                self.ready_queue.retain(|&queued| queued != id);
                self.ready_queue.push_back(id);
                if let Some(record) = self.actor_mut(id) {
                    record.budget.rearm();
                }
            }
            BudgetCheck::Terminated { .. } => {
                self.ready_queue.retain(|&queued| queued != id);
                self.total_crashes = self.total_crashes.saturating_add(1);
            }
        }
        Ok(outcome)
    }

    /// Run a deterministic round-robin scheduler over ready actors, charging
    /// each popped actor with `work_per_step(id)` until the ready queue empties
    /// or `max_steps` is reached.
    pub fn run_scheduler(
        &mut self,
        max_steps: usize,
        mut work_per_step: impl FnMut(ActorId) -> u64,
    ) -> SchedulerSummary {
        let mut steps_executed = 0usize;
        let mut yields = 0usize;
        let mut terminations = 0usize;
        while steps_executed < max_steps {
            let Some(id) = self.ready_queue.pop_front() else {
                break;
            };
            if !self.is_alive(id) {
                continue;
            }
            let cost = work_per_step(id);
            steps_executed += 1;
            if let Ok(check) = self.charge_actor_reductions(id, cost) {
                match check {
                    BudgetCheck::Continue { .. } => {
                        if self.is_alive(id) {
                            self.ready_queue.push_back(id);
                        }
                    }
                    BudgetCheck::Yielded { .. } => {
                        yields += 1;
                    }
                    BudgetCheck::Terminated { .. } => {
                        terminations += 1;
                    }
                }
            }
        }
        SchedulerSummary {
            steps_executed: steps_executed,
            yields: yields,
            terminations: terminations,
            remaining_ready: self.ready_queue.len(),
        }
    }

    /// Remove an exited actor slot so its index can be reused by a future spawn
    /// with a fresh generation tag.
    pub fn reap(&mut self, id: ActorId) -> bool {
        let Some(slot) = self.slots.get_mut(id.index as usize) else {
            return false;
        };
        let matches = slot.as_ref().is_some_and(|r| {
            r.id.generation == id.generation && matches!(r.state, ActorState::Exited(_))
        });
        if matches {
            *slot = None;
            true
        } else {
            false
        }
    }
}

/// Per-`Vm` fixture owning an isolated [`ActorRuntime`].
#[derive(Default)]
pub struct ActorRuntimeFixture(pub RefCell<ActorRuntime>);
