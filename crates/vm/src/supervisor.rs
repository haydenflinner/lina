// r[impl lina.otp.supervision-tree]
// r[impl lina.otp.restart-intensity]
// r[impl lina.otp.link-monitor]
//! Declarative OTP supervision trees layered cleanly over [`crate::actor::ActorRuntime`].
//!
//! Provides:
//! - Restart strategies: [`Strategy::OneForOne`], [`Strategy::OneForAll`], and
//!   [`Strategy::RestForOne`].
//! - Restart policies: [`RestartPolicy::Permanent`], [`RestartPolicy::Transient`],
//!   and [`RestartPolicy::Temporary`].
//! - Sliding-window restart intensity budgets ([`RestartIntensity`]) that
//!   escalate to the parent supervisor on breach.
//! - Bidirectional `link` / `unlink`, `trap_exit`, `Down` monitor consumption,
//!   and reverse-order graceful/brutal shutdown.
//!
//! Zero new VM opcodes are required; every supervisor and child runs as an
//! isolated actor inside [`ActorRuntime`].

use std::collections::{HashMap, HashSet, VecDeque};

use crate::actor::{
    ActorError, ActorId, ActorRuntime, ActorState, DownEvent, ExitReason, MonitorRef,
    ReductionBudget, Selector,
};

/// Stable handle for a supervisor node inside a [`SupervisorTree`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct SupervisorId(pub u64);

/// Stable handle for a bidirectional actor link managed by [`SupervisorTree`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct LinkId(pub u64);

/// OTP supervision restart strategy.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum Strategy {
    /// Restart only the child that exited.
    OneForOne,
    /// Stop all other live children in reverse start order, then restart all
    /// active children in forward start order.
    OneForAll,
    /// Stop all live children started after the failed child in reverse start
    /// order, then restart the failed child and those later siblings in forward
    /// start order.
    RestForOne,
}

impl Strategy {
    /// Stable lowercase identifier for diagnostics, snapshots, and UI display.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::OneForOne => "one_for_one",
            Self::OneForAll => "one_for_all",
            Self::RestForOne => "rest_for_one",
        }
    }
}

/// OTP child restart policy controlling which exit reasons trigger a restart.
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum RestartPolicy {
    /// Restart after any exit reason, including [`ExitReason::Normal`].
    Permanent,
    /// Restart only after abnormal exits (everything except [`ExitReason::Normal`]).
    Transient,
    /// Never restart automatically.
    Temporary,
}

impl RestartPolicy {
    /// True when an exit with `reason` should trigger a supervised restart.
    pub const fn should_restart(self, reason: &ExitReason) -> bool {
        match self {
            Self::Permanent => true,
            Self::Transient => !matches!(reason, ExitReason::Normal),
            Self::Temporary => false,
        }
    }

    /// Stable lowercase identifier for diagnostics, snapshots, and UI display.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Permanent => "permanent",
            Self::Transient => "transient",
            Self::Temporary => "temporary",
        }
    }
}

/// Sliding-window restart intensity budget for one supervisor.
///
/// Permits at most `max_restarts` restarts within `within_ms` milliseconds
/// (inclusive window `[now_ms - within_ms, now_ms]`). The `(max_restarts + 1)`-th
/// restart inside that window breaches the budget and escalates failure to the
/// parent supervisor (or shuts down the root tree).
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct RestartIntensity {
    pub max_restarts: usize,
    pub within_ms: u64,
}

impl Default for RestartIntensity {
    fn default() -> Self {
        Self::new(3, 5_000)
    }
}

impl RestartIntensity {
    pub const fn new(max_restarts: usize, within_ms: u64) -> Self {
        Self {
            max_restarts,
            within_ms,
        }
    }
}

/// How a supervisor stops a child during strategy cascades or shutdown.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ShutdownMode {
    /// Allow up to `timeout_ms` for graceful cleanup before forced teardown.
    Graceful { timeout_ms: u64 },
    /// Force immediate teardown with no grace window.
    BrutalKill,
}

impl Default for ShutdownMode {
    fn default() -> Self {
        Self::Graceful { timeout_ms: 5_000 }
    }
}

/// Declarative specification for one supervised child actor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChildSpec {
    pub id: String,
    pub policy: RestartPolicy,
    pub shutdown: ShutdownMode,
    pub budget: ReductionBudget,
    pub heap_limit_bytes: usize,
    /// Logical state schema version paired conceptually with `Upgrade<From>`.
    pub schema_version: u32,
}

impl ChildSpec {
    pub fn new(id: impl Into<String>, policy: RestartPolicy) -> Self {
        Self {
            id: id.into(),
            policy,
            shutdown: ShutdownMode::default(),
            budget: ReductionBudget::default(),
            heap_limit_bytes: crate::actor::DEFAULT_ACTOR_HEAP_LIMIT_BYTES,
            schema_version: 1,
        }
    }

    pub fn with_shutdown(mut self, shutdown: ShutdownMode) -> Self {
        self.shutdown = shutdown;
        self
    }

    pub fn with_budget(mut self, budget: ReductionBudget) -> Self {
        self.budget = budget;
        self
    }

    pub fn with_heap_limit(mut self, heap_limit_bytes: usize) -> Self {
        self.heap_limit_bytes = heap_limit_bytes;
        self
    }

    pub fn with_schema_version(mut self, schema_version: u32) -> Self {
        self.schema_version = schema_version;
        self
    }
}

/// Declarative configuration for creating a supervisor node.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupervisorConfig {
    pub name: String,
    pub strategy: Strategy,
    pub intensity: RestartIntensity,
    pub budget: ReductionBudget,
    pub heap_limit_bytes: usize,
}

impl SupervisorConfig {
    pub fn new(name: impl Into<String>, strategy: Strategy, intensity: RestartIntensity) -> Self {
        Self {
            name: name.into(),
            strategy,
            intensity,
            budget: ReductionBudget::default(),
            heap_limit_bytes: crate::actor::DEFAULT_ACTOR_HEAP_LIMIT_BYTES,
        }
    }

    pub fn with_budget(mut self, budget: ReductionBudget) -> Self {
        self.budget = budget;
        self
    }

    pub fn with_heap_limit(mut self, heap_limit_bytes: usize) -> Self {
        self.heap_limit_bytes = heap_limit_bytes;
        self
    }
}

/// Active or retired bidirectional link between two actors.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct LinkRecord {
    pub id: LinkId,
    pub a: ActorId,
    pub b: ActorId,
    pub active: bool,
}

/// Notification produced when a linked peer exits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkSignal {
    pub link: LinkId,
    pub from: ActorId,
    pub to: ActorId,
    pub reason: ExitReason,
    pub at_ms: u64,
    /// True when `to` had `trap_exit` enabled and absorbed the exit as data.
    pub trapped: bool,
}

/// Immutable audit record emitted on every restart decision or escalation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RestartEvent {
    pub seq: u64,
    pub at_ms: u64,
    pub supervisor: SupervisorId,
    pub child_id: String,
    pub old_actor: ActorId,
    pub new_actor: Option<ActorId>,
    pub reason: ExitReason,
    pub strategy: Strategy,
    pub escalated: bool,
}

/// Result of handling one child exit inside a supervisor.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum RestartAction {
    /// Exit did not trigger a restart (`Temporary`, or `Transient` with `Normal`).
    Ignored {
        supervisor: SupervisorId,
        child_id: String,
        reason: ExitReason,
    },
    /// Strategy restarted the trigger child (and any cascaded siblings).
    Restarted {
        supervisor: SupervisorId,
        strategy: Strategy,
        trigger_child: String,
        stopped: Vec<ActorId>,
        restarted: Vec<(String, ActorId)>,
        window_count: usize,
        max_restarts: usize,
    },
    /// Intensity budget was exceeded; supervisor shut down its subtree and
    /// escalated to `parent` (if any).
    Escalated {
        supervisor: SupervisorId,
        parent: Option<SupervisorId>,
        reason: ExitReason,
        window_count: usize,
        max_restarts: usize,
        within_ms: u64,
        stopped: Vec<ActorId>,
    },
    /// Actor was already stopped or not supervised by the target supervisor.
    AlreadyHandled { actor: ActorId },
}

/// Ordered shutdown transcript proving reverse start-order teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ShutdownReport {
    pub supervisor: SupervisorId,
    pub stopped_order: Vec<(String, ActorId, ShutdownMode)>,
    pub supervisor_actor: ActorId,
    pub at_ms: u64,
}

/// Point-in-time summary of one child slot for `:observer` snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ChildSnapshot {
    pub id: String,
    pub actor: ActorId,
    pub policy: RestartPolicy,
    pub shutdown: ShutdownMode,
    pub start_order: usize,
    pub alive: bool,
    pub permanently_stopped: bool,
    pub restart_count: u64,
    pub schema_version: u32,
    pub last_exit: Option<ExitReason>,
}

/// Point-in-time summary of one supervisor node for `:observer` snapshots.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SupervisorSnapshot {
    pub id: SupervisorId,
    pub name: String,
    pub actor: ActorId,
    pub parent: Option<SupervisorId>,
    pub strategy: Strategy,
    pub intensity: RestartIntensity,
    pub window_restarts: usize,
    pub escalated: bool,
    pub children: Vec<ChildSnapshot>,
    pub sub_supervisors: Vec<SupervisorId>,
}

/// Errors returned by [`SupervisorTree`] construction and management operations.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SupervisorError {
    UnknownSupervisor(SupervisorId),
    UnknownChild {
        supervisor: SupervisorId,
        child_id: String,
    },
    DuplicateChild {
        supervisor: SupervisorId,
        child_id: String,
    },
    Actor(ActorError),
}

impl std::fmt::Display for SupervisorError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::UnknownSupervisor(id) => write!(f, "unknown supervisor {}", id.0),
            Self::UnknownChild {
                supervisor,
                child_id,
            } => write!(
                f,
                "unknown child '{child_id}' on supervisor {}",
                supervisor.0
            ),
            Self::DuplicateChild {
                supervisor,
                child_id,
            } => write!(
                f,
                "duplicate child '{child_id}' on supervisor {}",
                supervisor.0
            ),
            Self::Actor(err) => err.fmt(f),
        }
    }
}

impl std::error::Error for SupervisorError {}

impl From<ActorError> for SupervisorError {
    fn from(err: ActorError) -> Self {
        Self::Actor(err)
    }
}

#[derive(Clone, Debug)]
struct ChildRuntime {
    spec: ChildSpec,
    actor: ActorId,
    monitor: Option<MonitorRef>,
    start_order: usize,
    restart_count: u64,
    alive: bool,
    permanently_stopped: bool,
    last_exit: Option<ExitReason>,
}

#[derive(Clone, Debug)]
struct SupervisorNode {
    id: SupervisorId,
    name: String,
    actor: ActorId,
    parent: Option<SupervisorId>,
    strategy: Strategy,
    intensity: RestartIntensity,
    budget: ReductionBudget,
    heap_limit_bytes: usize,
    children: Vec<ChildRuntime>,
    sub_supervisors: Vec<SupervisorId>,
    restart_timestamps: VecDeque<u64>,
    escalated: bool,
}

impl SupervisorNode {
    fn prune_window(&mut self, now_ms: u64) {
        let within = self.intensity.within_ms;
        while let Some(&front) = self.restart_timestamps.front() {
            if now_ms.saturating_sub(front) > within {
                self.restart_timestamps.pop_front();
            } else {
                break;
            }
        }
    }

    fn record_restart_and_check_breach(&mut self, now_ms: u64) -> (bool, usize) {
        self.prune_window(now_ms);
        self.restart_timestamps.push_back(now_ms);
        let count = self.restart_timestamps.len();
        (count > self.intensity.max_restarts, count)
    }
}

/// Manages one or more hierarchical OTP supervision trees layered over an
/// [`ActorRuntime`].
#[derive(Debug, Default)]
pub struct SupervisorTree {
    next_sup_id: u64,
    next_link_id: u64,
    next_event_seq: u64,
    supervisors: HashMap<SupervisorId, SupervisorNode>,
    supervisor_order: Vec<SupervisorId>,
    links: Vec<LinkRecord>,
    trap_exits: HashSet<ActorId>,
    trapped_queues: HashMap<ActorId, VecDeque<LinkSignal>>,
    history: Vec<RestartEvent>,
}

impl SupervisorTree {
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a root or child supervisor node and spawn its backing actor in `rt`.
    pub fn create_supervisor(
        &mut self,
        rt: &mut ActorRuntime,
        config: SupervisorConfig,
        parent: Option<SupervisorId>,
    ) -> Result<SupervisorId, SupervisorError> {
        let parent_actor = if let Some(pid) = parent {
            let pnode = self
                .supervisors
                .get(&pid)
                .ok_or(SupervisorError::UnknownSupervisor(pid))?;
            Some(pnode.actor)
        } else {
            None
        };

        let sup_actor = rt.spawn(
            config.name.clone(),
            parent_actor,
            config.budget,
            config.heap_limit_bytes,
        );
        let id = SupervisorId(self.next_sup_id.saturating_add(1));
        self.next_sup_id = id.0;

        let node = SupervisorNode {
            id,
            name: config.name,
            actor: sup_actor,
            parent,
            strategy: config.strategy,
            intensity: config.intensity,
            budget: config.budget,
            heap_limit_bytes: config.heap_limit_bytes,
            children: Vec::new(),
            sub_supervisors: Vec::new(),
            restart_timestamps: VecDeque::new(),
            escalated: false,
        };
        self.supervisors.insert(id, node);
        self.supervisor_order.push(id);

        if let Some(pid) = parent
            && let Some(pnode) = self.supervisors.get_mut(&pid)
        {
            pnode.sub_supervisors.push(id);
        }

        Ok(id)
    }

    /// Spawn and monitor a child actor according to `spec`.
    pub fn start_child(
        &mut self,
        rt: &mut ActorRuntime,
        sup_id: SupervisorId,
        spec: ChildSpec,
    ) -> Result<ActorId, SupervisorError> {
        let (sup_actor, start_order) = {
            let node = self
                .supervisors
                .get(&sup_id)
                .ok_or(SupervisorError::UnknownSupervisor(sup_id))?;
            if node.children.iter().any(|c| c.spec.id == spec.id) {
                return Err(SupervisorError::DuplicateChild {
                    supervisor: sup_id,
                    child_id: spec.id,
                });
            }
            (node.actor, node.children.len())
        };

        let child_actor = rt.spawn(
            spec.id.clone(),
            Some(sup_actor),
            spec.budget,
            spec.heap_limit_bytes,
        );
        let mon = rt.monitor(sup_actor, child_actor).ok();

        let node = self
            .supervisors
            .get_mut(&sup_id)
            .ok_or(SupervisorError::UnknownSupervisor(sup_id))?;
        node.children.push(ChildRuntime {
            spec,
            actor: child_actor,
            monitor: mon,
            start_order,
            restart_count: 0,
            alive: true,
            permanently_stopped: false,
            last_exit: None,
        });
        Ok(child_actor)
    }

    /// Resolve the backing [`ActorId`] for a supervisor node.
    pub fn supervisor_actor(&self, sup_id: SupervisorId) -> Option<ActorId> {
        self.supervisors.get(&sup_id).map(|n| n.actor)
    }

    /// Resolve the current [`ActorId`] for a named child under `sup_id`.
    pub fn child_actor(&self, sup_id: SupervisorId, child_id: &str) -> Option<ActorId> {
        self.supervisors
            .get(&sup_id)?
            .children
            .iter()
            .find(|c| c.spec.id == child_id)
            .map(|c| c.actor)
    }

    /// Update a child's recorded schema version (pairs with `Upgrade<From>`
    /// state-preserving hot upgrades across supervised restarts).
    pub fn upgrade_child_schema(
        &mut self,
        sup_id: SupervisorId,
        child_id: &str,
        next_version: u32,
    ) -> Result<(u32, u32), SupervisorError> {
        let node = self
            .supervisors
            .get_mut(&sup_id)
            .ok_or(SupervisorError::UnknownSupervisor(sup_id))?;
        let child = node
            .children
            .iter_mut()
            .find(|c| c.spec.id == child_id)
            .ok_or_else(|| SupervisorError::UnknownChild {
                supervisor: sup_id,
                child_id: child_id.to_string(),
            })?;
        let old = child.spec.schema_version;
        child.spec.schema_version = next_version;
        Ok((old, next_version))
    }

    /// Enable or disable `trap_exit` on `actor`. Actors with `trap_exit == true`
    /// convert abnormal exits from linked peers into [`LinkSignal`] data instead
    /// of crashing transitively.
    pub fn set_trap_exit(&mut self, actor: ActorId, trap: bool) {
        if trap {
            self.trap_exits.insert(actor);
        } else {
            self.trap_exits.remove(&actor);
        }
    }

    /// Create a bidirectional link between two live actors.
    pub fn link(
        &mut self,
        rt: &mut ActorRuntime,
        a: ActorId,
        b: ActorId,
    ) -> Result<LinkId, SupervisorError> {
        if !rt.is_alive(a) {
            return Err(SupervisorError::Actor(ActorError::DeadActor(a)));
        }
        if !rt.is_alive(b) {
            return Err(SupervisorError::Actor(ActorError::DeadActor(b)));
        }
        let id = LinkId(self.next_link_id.saturating_add(1));
        self.next_link_id = id.0;
        self.links.push(LinkRecord {
            id,
            a,
            b,
            active: true,
        });
        Ok(id)
    }

    /// Deactivate an existing link. Returns `true` if it was active.
    pub fn unlink(&mut self, link_id: LinkId) -> bool {
        if let Some(rec) = self.links.iter_mut().find(|l| l.id == link_id && l.active) {
            rec.active = false;
            true
        } else {
            false
        }
    }

    /// Return all currently active links.
    pub fn active_links(&self) -> Vec<LinkRecord> {
        self.links.iter().copied().filter(|l| l.active).collect()
    }

    /// Drain trapped [`LinkSignal`] notifications queued for `actor`.
    pub fn drain_link_signals(&mut self, actor: ActorId) -> Vec<LinkSignal> {
        self.trapped_queues
            .get_mut(&actor)
            .map(|q| q.drain(..).collect())
            .unwrap_or_default()
    }

    /// Propagate an exit across bidirectional links using breadth-first traversal.
    ///
    /// - [`ExitReason::Normal`] never kills linked peers; peers trapping exits
    ///   still receive a trapped [`LinkSignal`].
    /// - Abnormal exits terminate linked peers unless `trap_exit` is enabled on
    ///   the peer, in which case the peer survives and receives a trapped signal.
    pub fn propagate_exit(
        &mut self,
        rt: &mut ActorRuntime,
        exited: ActorId,
        reason: ExitReason,
    ) -> Vec<LinkSignal> {
        let at_ms = rt.now_ms();
        let mut emitted = Vec::new();
        let mut visited = HashSet::new();
        let mut queue = VecDeque::new();
        visited.insert(exited);
        queue.push_back((exited, reason));

        while let Some((current, cur_reason)) = queue.pop_front() {
            let mut touched = Vec::new();
            for rec in &mut self.links {
                if !rec.active {
                    continue;
                }
                if rec.a == current {
                    rec.active = false;
                    touched.push((rec.id, rec.b));
                } else if rec.b == current {
                    rec.active = false;
                    touched.push((rec.id, rec.a));
                }
            }

            for (link_id, peer) in touched {
                let trapped = self.trap_exits.contains(&peer);
                let is_normal = matches!(cur_reason, ExitReason::Normal);
                if trapped {
                    let sig = LinkSignal {
                        link: link_id,
                        from: current,
                        to: peer,
                        reason: cur_reason.clone(),
                        at_ms,
                        trapped: true,
                    };
                    self.trapped_queues
                        .entry(peer)
                        .or_default()
                        .push_back(sig.clone());
                    emitted.push(sig);
                } else if !is_normal {
                    if rt.is_alive(peer) {
                        let _ = rt.crash_actor(peer, format!("linked exit: {cur_reason}"));
                    }
                    let sig = LinkSignal {
                        link: link_id,
                        from: current,
                        to: peer,
                        reason: cur_reason.clone(),
                        at_ms,
                        trapped: false,
                    };
                    emitted.push(sig);
                    if visited.insert(peer) {
                        queue.push_back((peer, cur_reason.clone()));
                    }
                }
            }
        }

        emitted
    }

    /// Consume every pending runtime [`DownEvent`] delivered to any supervisor
    /// actor and apply the configured restart strategy / escalation rules.
    pub fn poll_runtime_downs(&mut self, rt: &mut ActorRuntime) -> Vec<RestartAction> {
        let sup_ids = self.supervisor_order.clone();
        let mut actions = Vec::new();
        let selector = Selector::new().selecting_any_down(|ev: DownEvent| ev);

        for sup_id in sup_ids {
            let (sup_actor, escalated) = match self.supervisors.get(&sup_id) {
                Some(node) => (node.actor, node.escalated),
                None => continue,
            };
            if escalated || !rt.is_alive(sup_actor) {
                continue;
            }
            while let Ok(Some(ev)) = rt.select(sup_actor, &selector) {
                actions.push(self.handle_child_exit(rt, sup_id, ev.target, ev.reason));
            }
        }

        actions
    }

    /// Process a child exit on `sup_id`, applying restart policy, strategy
    /// (`OneForOne`, `OneForAll`, `RestForOne`), sliding-window intensity
    /// budget, and parent escalation.
    pub fn handle_child_exit(
        &mut self,
        rt: &mut ActorRuntime,
        sup_id: SupervisorId,
        exited_actor: ActorId,
        reason: ExitReason,
    ) -> RestartAction {
        let now_ms = rt.now_ms();
        let (child_idx, child_id, policy, strategy, escalated, already_stopped) = {
            let Some(node) = self.supervisors.get(&sup_id) else {
                return RestartAction::AlreadyHandled {
                    actor: exited_actor,
                };
            };
            let Some(idx) = node.children.iter().position(|c| c.actor == exited_actor) else {
                return RestartAction::AlreadyHandled {
                    actor: exited_actor,
                };
            };
            let child = &node.children[idx];
            (
                idx,
                child.spec.id.clone(),
                child.spec.policy,
                node.strategy,
                node.escalated,
                !child.alive && child.permanently_stopped,
            )
        };

        if escalated || already_stopped {
            return RestartAction::AlreadyHandled {
                actor: exited_actor,
            };
        }

        // Ensure the exited child actor is terminated inside ActorRuntime.
        if rt.is_alive(exited_actor) {
            let _ = rt.crash_actor(exited_actor, format!("exit: {reason}"));
        }

        if let Some(node) = self.supervisors.get_mut(&sup_id)
            && let Some(child) = node.children.get_mut(child_idx)
        {
            child.alive = false;
            child.last_exit = Some(reason.clone());
        }

        if !policy.should_restart(&reason) {
            if let Some(node) = self.supervisors.get_mut(&sup_id)
                && let Some(child) = node.children.get_mut(child_idx)
            {
                child.permanently_stopped = true;
            }
            self.record_history(
                now_ms,
                sup_id,
                child_id.clone(),
                exited_actor,
                None,
                reason.clone(),
                strategy,
                false,
            );
            return RestartAction::Ignored {
                supervisor: sup_id,
                child_id,
                reason,
            };
        }

        let (breached, window_count, max_restarts, within_ms, parent) = {
            let Some(node) = self.supervisors.get_mut(&sup_id) else {
                return RestartAction::AlreadyHandled {
                    actor: exited_actor,
                };
            };
            let (b, count) = node.record_restart_and_check_breach(now_ms);
            (
                b,
                count,
                node.intensity.max_restarts,
                node.intensity.within_ms,
                node.parent,
            )
        };

        if breached {
            let stopped = self.escalate_subtree(rt, sup_id);
            self.record_history(
                now_ms,
                sup_id,
                child_id,
                exited_actor,
                None,
                reason.clone(),
                strategy,
                true,
            );
            if let Some(parent_id) = parent {
                let _ = self.handle_supervisor_escalation(rt, parent_id, sup_id, reason.clone());
            }
            return RestartAction::Escalated {
                supervisor: sup_id,
                parent,
                reason,
                window_count,
                max_restarts,
                within_ms,
                stopped,
            };
        }

        // Determine which child indices to stop (reverse start order) and
        // restart (forward start order).
        let (stop_indices, restart_indices) = {
            let Some(node) = self.supervisors.get(&sup_id) else {
                return RestartAction::AlreadyHandled {
                    actor: exited_actor,
                };
            };
            let mut to_stop = Vec::new();
            let mut to_restart = Vec::new();
            match strategy {
                Strategy::OneForOne => {
                    to_restart.push(child_idx);
                }
                Strategy::OneForAll => {
                    for (idx, child) in node.children.iter().enumerate() {
                        if child.permanently_stopped {
                            continue;
                        }
                        if idx != child_idx && child.alive {
                            to_stop.push(idx);
                        }
                        to_restart.push(idx);
                    }
                    to_stop.reverse();
                }
                Strategy::RestForOne => {
                    let trigger_order = node.children[child_idx].start_order;
                    for (idx, child) in node.children.iter().enumerate() {
                        if child.permanently_stopped {
                            continue;
                        }
                        if child.start_order > trigger_order && child.alive {
                            to_stop.push(idx);
                        }
                        if child.start_order >= trigger_order {
                            to_restart.push(idx);
                        }
                    }
                    to_stop.reverse();
                }
            }
            (to_stop, to_restart)
        };

        let mut stopped_actors = Vec::new();
        for idx in stop_indices {
            if let Some(node) = self.supervisors.get_mut(&sup_id)
                && let Some(child) = node.children.get_mut(idx)
            {
                let old = child.actor;
                if let Some(mon) = child.monitor.take() {
                    rt.demonitor(mon);
                }
                if rt.is_alive(old) {
                    let _ = rt.crash_actor(old, format!("cascade:{}", strategy.as_str()));
                }
                child.alive = false;
                stopped_actors.push(old);
            }
        }

        let sup_actor = match self.supervisors.get(&sup_id) {
            Some(n) => n.actor,
            None => {
                return RestartAction::AlreadyHandled {
                    actor: exited_actor,
                };
            }
        };

        let mut restarted = Vec::new();
        let mut trigger_new_actor = None;
        for idx in restart_indices {
            let spec_clone = {
                let Some(node) = self.supervisors.get(&sup_id) else {
                    break;
                };
                node.children[idx].spec.clone()
            };
            let new_actor = rt.spawn(
                spec_clone.id.clone(),
                Some(sup_actor),
                spec_clone.budget,
                spec_clone.heap_limit_bytes,
            );
            let mon = rt.monitor(sup_actor, new_actor).ok();
            if let Some(node) = self.supervisors.get_mut(&sup_id)
                && let Some(child) = node.children.get_mut(idx)
            {
                child.actor = new_actor;
                child.monitor = mon;
                child.alive = true;
                child.restart_count = child.restart_count.saturating_add(1);
                restarted.push((child.spec.id.clone(), new_actor));
                if idx == child_idx {
                    trigger_new_actor = Some(new_actor);
                }
            }
        }

        self.record_history(
            now_ms,
            sup_id,
            child_id.clone(),
            exited_actor,
            trigger_new_actor,
            reason,
            strategy,
            false,
        );

        RestartAction::Restarted {
            supervisor: sup_id,
            strategy,
            trigger_child: child_id,
            stopped: stopped_actors,
            restarted,
            window_count,
            max_restarts,
        }
    }

    fn handle_supervisor_escalation(
        &mut self,
        rt: &mut ActorRuntime,
        initial_parent: SupervisorId,
        initial_child_sup: SupervisorId,
        reason: ExitReason,
    ) -> Vec<ActorId> {
        let mut all_stopped = Vec::new();
        let mut queue = VecDeque::new();
        queue.push_back((initial_parent, initial_child_sup, reason));

        while let Some((parent_id, child_sup_id, cause)) = queue.pop_front() {
            let now_ms = rt.now_ms();
            let child_actor = self
                .supervisors
                .get(&child_sup_id)
                .map(|n| n.actor)
                .unwrap_or(ActorId {
                    index: 0,
                    generation: 0,
                });
            let (breached, sup_name, strategy, grandparent) = {
                let Some(parent_node) = self.supervisors.get_mut(&parent_id) else {
                    continue;
                };
                if parent_node.escalated {
                    continue;
                }
                let (b, _) = parent_node.record_restart_and_check_breach(now_ms);
                (
                    b,
                    parent_node.name.clone(),
                    parent_node.strategy,
                    parent_node.parent,
                )
            };

            self.record_history(
                now_ms,
                parent_id,
                format!("supervisor:{sup_name}:child#{}", child_sup_id.0),
                child_actor,
                None,
                cause.clone(),
                strategy,
                breached,
            );

            if breached {
                let stopped = self.escalate_subtree(rt, parent_id);
                all_stopped.extend(stopped);
                if let Some(gp) = grandparent {
                    queue.push_back((gp, parent_id, cause));
                }
            } else {
                // Re-spawn the escalated sub-supervisor's backing actor so the
                // parent marks the escalation handled and the subtree can start
                // fresh children on demand.
                let cfg = self.supervisors.get(&child_sup_id).map(|n| {
                    (
                        n.name.clone(),
                        n.budget,
                        n.heap_limit_bytes,
                        self.supervisors.get(&parent_id).map(|p| p.actor),
                    )
                });
                if let Some((name, budget, heap_limit, parent_actor)) = cfg {
                    let fresh = rt.spawn(name, parent_actor, budget, heap_limit);
                    if let Some(sub) = self.supervisors.get_mut(&child_sup_id) {
                        sub.actor = fresh;
                        sub.escalated = false;
                        sub.restart_timestamps.clear();
                    }
                }
            }
        }

        all_stopped
    }

    fn escalate_subtree(&mut self, rt: &mut ActorRuntime, root_id: SupervisorId) -> Vec<ActorId> {
        let mut stopped = Vec::new();
        let sub_ids = {
            let Some(node) = self.supervisors.get_mut(&root_id) else {
                return stopped;
            };
            node.escalated = true;
            node.sub_supervisors
                .iter()
                .copied()
                .rev()
                .collect::<Vec<_>>()
        };

        for sub in sub_ids {
            stopped.extend(self.escalate_subtree(rt, sub));
        }

        let (child_pairs, sup_actor) = {
            let Some(node) = self.supervisors.get_mut(&root_id) else {
                return stopped;
            };
            let pairs = node
                .children
                .iter_mut()
                .rev()
                .map(|c| (c.actor, c.monitor.take()))
                .collect::<Vec<_>>();
            for c in &mut node.children {
                c.alive = false;
            }
            (pairs, node.actor)
        };

        for (actor, mon) in child_pairs {
            if let Some(m) = mon {
                rt.demonitor(m);
            }
            if rt.is_alive(actor) {
                let _ = rt.crash_actor(actor, "supervisor escalation");
                stopped.push(actor);
            }
        }

        if rt.is_alive(sup_actor) {
            let _ = rt.crash_actor(sup_actor, "supervisor escalated");
            stopped.push(sup_actor);
        }

        stopped
    }

    /// Perform ordered reverse-start-order shutdown of `sup_id` and all attached
    /// sub-supervisors.
    pub fn shutdown_supervisor(
        &mut self,
        rt: &mut ActorRuntime,
        sup_id: SupervisorId,
    ) -> Result<ShutdownReport, SupervisorError> {
        let at_ms = rt.now_ms();
        let (sub_ids, sup_actor) = {
            let node = self
                .supervisors
                .get(&sup_id)
                .ok_or(SupervisorError::UnknownSupervisor(sup_id))?;
            (
                node.sub_supervisors
                    .iter()
                    .copied()
                    .rev()
                    .collect::<Vec<_>>(),
                node.actor,
            )
        };

        let mut stopped_order = Vec::new();
        for sub_id in sub_ids {
            if let Ok(sub_report) = self.shutdown_supervisor(rt, sub_id) {
                stopped_order.extend(sub_report.stopped_order);
            }
        }

        let child_entries = {
            let node = self
                .supervisors
                .get_mut(&sup_id)
                .ok_or(SupervisorError::UnknownSupervisor(sup_id))?;
            node.escalated = true;
            node.children
                .iter_mut()
                .rev()
                .map(|c| {
                    c.alive = false;
                    c.permanently_stopped = true;
                    c.last_exit = Some(ExitReason::Killed("shutdown".into()));
                    (
                        c.spec.id.clone(),
                        c.actor,
                        c.spec.shutdown,
                        c.monitor.take(),
                    )
                })
                .collect::<Vec<_>>()
        };

        for (cid, actor, mode, mon) in child_entries {
            if let Some(m) = mon {
                rt.demonitor(m);
            }
            if rt.is_alive(actor) {
                let tag = match mode {
                    ShutdownMode::Graceful { .. } => "graceful shutdown",
                    ShutdownMode::BrutalKill => "brutal kill",
                };
                let _ = rt.crash_actor(actor, tag);
            }
            stopped_order.push((cid, actor, mode));
        }

        if rt.is_alive(sup_actor) {
            let _ = rt.crash_actor(sup_actor, "supervisor shutdown");
        }

        Ok(ShutdownReport {
            supervisor: sup_id,
            stopped_order,
            supervisor_actor: sup_actor,
            at_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn record_history(
        &mut self,
        at_ms: u64,
        supervisor: SupervisorId,
        child_id: String,
        old_actor: ActorId,
        new_actor: Option<ActorId>,
        reason: ExitReason,
        strategy: Strategy,
        escalated: bool,
    ) {
        let seq = self.next_event_seq.saturating_add(1);
        self.next_event_seq = seq;
        self.history.push(RestartEvent {
            seq,
            at_ms,
            supervisor,
            child_id,
            old_actor,
            new_actor,
            reason,
            strategy,
            escalated,
        });
    }

    /// Full append-only restart and escalation history across this tree.
    pub fn restart_history(&self) -> &[RestartEvent] {
        &self.history
    }

    /// Capture a read-only [`SupervisorSnapshot`] for one supervisor node.
    pub fn snapshot(&self, sup_id: SupervisorId) -> Option<SupervisorSnapshot> {
        let node = self.supervisors.get(&sup_id)?;
        let children = node
            .children
            .iter()
            .map(|c| ChildSnapshot {
                id: c.spec.id.clone(),
                actor: c.actor,
                policy: c.spec.policy,
                shutdown: c.spec.shutdown,
                start_order: c.start_order,
                alive: c.alive,
                permanently_stopped: c.permanently_stopped,
                restart_count: c.restart_count,
                schema_version: c.spec.schema_version,
                last_exit: c.last_exit.clone(),
            })
            .collect();
        Some(SupervisorSnapshot {
            id: node.id,
            name: node.name.clone(),
            actor: node.actor,
            parent: node.parent,
            strategy: node.strategy,
            intensity: node.intensity,
            window_restarts: node.restart_timestamps.len(),
            escalated: node.escalated,
            children,
            sub_supervisors: node.sub_supervisors.clone(),
        })
    }

    /// Ordered snapshots for all supervisors in creation order.
    pub fn snapshots(&self) -> Vec<SupervisorSnapshot> {
        self.supervisor_order
            .iter()
            .filter_map(|&id| self.snapshot(id))
            .collect()
    }

    /// Every supervisor and child [`ActorId`] known to this tree (deduplicated
    /// and sorted deterministically).
    pub fn all_actor_ids(&self) -> Vec<ActorId> {
        let mut ids = Vec::new();
        for &sid in &self.supervisor_order {
            if let Some(node) = self.supervisors.get(&sid) {
                ids.push(node.actor);
                for child in &node.children {
                    ids.push(child.actor);
                }
            }
        }
        ids.sort();
        ids.dedup();
        ids
    }

    /// Check if `actor` currently has a matching live runtime state.
    pub fn is_actor_exited(rt: &ActorRuntime, actor: ActorId) -> bool {
        rt.actor(actor)
            .is_none_or(|rec| matches!(rec.state, ActorState::Exited(_)))
    }
}
