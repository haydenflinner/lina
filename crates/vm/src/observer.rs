// r[impl lina.otp.observer-snapshot]
// r[impl lina.otp.backend-parity]
//! Read-only `:observer` snapshot builder and exhaustive static OTP backend
//! parity table.
//!
//! Captures supervision tree DAG topology, mailbox queue depths, reduction
//! counts, isolated region-heap usage, restart history, and bounded `dbg` trace
//! events without mutating actors or stalling the scheduler.

use std::fmt::Write as _;

use crate::{
    actor::{ActorBackend, ActorId, ActorRuntime, ActorState},
    dbg_trace::{BoundedDbgTracer, DbgTraceEvent, DbgTraceSummary},
    supervisor::{RestartEvent, SupervisorId, SupervisorSnapshot, SupervisorTree},
};

/// Read-only runtime metrics for one actor included in an [`ObserverSnapshot`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObservedActorMetrics {
    pub id: ActorId,
    pub name: String,
    pub parent: Option<ActorId>,
    pub state: ActorState,
    pub alive: bool,
    pub mailbox_depth: usize,
    pub reductions_total: u64,
    pub reduction_quantum: u64,
    pub reduction_hard_limit: Option<u64>,
    pub yield_count: u64,
    pub exhausted_count: u64,
    pub heap_live_bytes: usize,
    pub heap_limit_bytes: usize,
    pub heap_live_slots: usize,
}

/// Directed edge in the `:observer` supervision tree DAG summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DagEdge {
    pub from_supervisor: SupervisorId,
    pub to_label: String,
    pub to_actor: Option<ActorId>,
    pub to_supervisor: Option<SupervisorId>,
    /// Either `"child"` or `"supervisor"`.
    pub kind: &'static str,
}

/// Point-in-time read-only `:observer` snapshot across runtime, supervision
/// tree, and bounded `dbg` tracer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ObserverSnapshot {
    pub captured_at_ms: u64,
    pub virtual_clock: bool,
    pub total_spawns: u64,
    pub total_crashes: u64,
    pub total_messages: u64,
    pub supervisors: Vec<SupervisorSnapshot>,
    pub edges: Vec<DagEdge>,
    pub actors: Vec<ObservedActorMetrics>,
    pub restart_history: Vec<RestartEvent>,
    pub trace_summary: DbgTraceSummary,
    pub trace_events: Vec<DbgTraceEvent>,
}

impl ObserverSnapshot {
    /// Highest mailbox queue depth across all observed actors.
    pub fn max_mailbox_depth(&self) -> usize {
        self.actors
            .iter()
            .map(|a| a.mailbox_depth)
            .max()
            .unwrap_or(0)
    }

    /// Sum of cumulative reductions consumed across all observed actors.
    pub fn total_reductions(&self) -> u64 {
        self.actors
            .iter()
            .fold(0u64, |acc, a| acc.saturating_add(a.reductions_total))
    }

    /// Deterministic plain-text summary suitable for CLI or agent inspection.
    pub fn format_summary_text(&self) -> String {
        let mut out = String::new();
        let _ = writeln!(
            out,
            "observer t={}ms clock={} supervisors={} actors={} spawns={} crashes={} messages={} restarts={} max_mailbox={} total_reductions={}",
            self.captured_at_ms,
            if self.virtual_clock {
                "virtual"
            } else {
                "real"
            },
            self.supervisors.len(),
            self.actors.len(),
            self.total_spawns,
            self.total_crashes,
            self.total_messages,
            self.restart_history.len(),
            self.max_mailbox_depth(),
            self.total_reductions(),
        );
        for sup in &self.supervisors {
            let _ = writeln!(
                out,
                "sup#{} name={} strategy={} intensity={}/{}ms window={} escalated={} children={} sub_sups={}",
                sup.id.0,
                sup.name,
                sup.strategy.as_str(),
                sup.intensity.max_restarts,
                sup.intensity.within_ms,
                sup.window_restarts,
                sup.escalated,
                sup.children.len(),
                sup.sub_supervisors.len(),
            );
        }
        for actor in &self.actors {
            let _ = writeln!(
                out,
                "actor={}@{} name={} alive={} mailbox={} reductions={} yields={} heap={}/{}B",
                actor.id.index,
                actor.id.generation,
                actor.name,
                actor.alive,
                actor.mailbox_depth,
                actor.reductions_total,
                actor.yield_count,
                actor.heap_live_bytes,
                actor.heap_limit_bytes,
            );
        }
        let _ = writeln!(
            out,
            "dbg active={} cutoff={} captured={}/{} buffered={} overwritten={} suppressed={}",
            self.trace_summary.active,
            self.trace_summary.cutoff_reached,
            self.trace_summary.captured_total,
            self.trace_summary.max_events,
            self.trace_summary.buffered_events,
            self.trace_summary.dropped_overwritten,
            self.trace_summary.suppressed_after_cutoff,
        );
        out
    }
}

/// Capture a deterministic, read-only [`ObserverSnapshot`] from `rt`, `tree`,
/// `tracer`, and any extra untracked actor IDs.
pub fn capture_observer_snapshot(
    rt: &ActorRuntime,
    tree: &SupervisorTree,
    tracer: &BoundedDbgTracer,
    extra_actors: &[ActorId],
) -> ObserverSnapshot {
    let supervisors = tree.snapshots();
    let mut edges = Vec::new();
    for sup in &supervisors {
        for &sub_id in &sup.sub_supervisors {
            edges.push(DagEdge {
                from_supervisor: sup.id,
                to_label: format!("sup#{}", sub_id.0),
                to_actor: None,
                to_supervisor: Some(sub_id),
                kind: "supervisor",
            });
        }
        for child in &sup.children {
            edges.push(DagEdge {
                from_supervisor: sup.id,
                to_label: child.id.clone(),
                to_actor: Some(child.actor),
                to_supervisor: None,
                kind: "child",
            });
        }
    }

    let mut actor_ids = tree.all_actor_ids();
    actor_ids.extend_from_slice(extra_actors);
    actor_ids.sort();
    actor_ids.dedup();

    let mut actors = Vec::with_capacity(actor_ids.len());
    for id in actor_ids {
        if let Some(rec) = rt.actor(id) {
            let alive = !matches!(rec.state, ActorState::Exited(_));
            actors.push(ObservedActorMetrics {
                id: rec.id,
                name: rec.name.clone(),
                parent: rec.parent,
                state: rec.state.clone(),
                alive,
                mailbox_depth: rec.mailbox.len(),
                reductions_total: rec.budget.total_consumed,
                reduction_quantum: rec.budget.quantum,
                reduction_hard_limit: rec.budget.hard_limit,
                yield_count: rec.budget.yield_count,
                exhausted_count: rec.budget.exhausted_count,
                heap_live_bytes: rec.heap.live_bytes(),
                heap_limit_bytes: rec.heap.limit_bytes(),
                heap_live_slots: rec.heap.live_slots(),
            });
        }
    }

    ObserverSnapshot {
        captured_at_ms: rt.now_ms(),
        virtual_clock: rt.is_virtual_clock(),
        total_spawns: rt.total_spawns,
        total_crashes: rt.total_crashes,
        total_messages: rt.total_messages,
        supervisors,
        edges,
        actors,
        restart_history: tree.restart_history().to_vec(),
        trace_summary: tracer.summary(),
        trace_events: tracer.events().iter().cloned().collect(),
    }
}

/// Static exhaustive backend parity entry for OTP supervision, bounded `dbg`
/// tracing, and `:observer` snapshots.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct OtpBackendParity {
    pub backend: ActorBackend,
    pub name: &'static str,
    pub supervision_trees: &'static str,
    pub intensity_budgets: &'static str,
    pub dbg_trace: &'static str,
    pub observer_snapshot: &'static str,
    pub new_opcodes: u32,
    pub notes: &'static str,
}

/// Exhaustive parity lookup across all 10 [`ActorBackend`] variants.
/// Contains zero wildcard arms, zero `todo!()`, and zero `unimplemented!()`.
pub const fn otp_backend_parity(backend: ActorBackend) -> OtpBackendParity {
    match backend {
        ActorBackend::Solve => OtpBackendParity {
            backend: ActorBackend::Solve,
            name: "solve",
            supervision_trees: "host/library contract",
            intensity_budgets: "host/library contract",
            dbg_trace: "host/library contract",
            observer_snapshot: "host/library contract",
            new_opcodes: 0,
            notes: "No syntax or solver changes needed; supervision builds cleanly over std::actor.",
        },
        ActorBackend::Compile => OtpBackendParity {
            backend: ActorBackend::Compile,
            name: "compile",
            supervision_trees: "zero new opcodes",
            intensity_budgets: "zero new opcodes",
            dbg_trace: "zero new opcodes",
            observer_snapshot: "zero new opcodes",
            new_opcodes: 0,
            notes: "Layered purely in dedicated vm modules over ActorRuntime.",
        },
        ActorBackend::Vm => OtpBackendParity {
            backend: ActorBackend::Vm,
            name: "vm",
            supervision_trees: "full (SupervisorTree)",
            intensity_budgets: "full (RestartIntensity)",
            dbg_trace: "full (BoundedDbgTracer)",
            observer_snapshot: "full (ObserverSnapshot)",
            new_opcodes: 0,
            notes: "Primary runtime providing OneForOne/OneForAll/RestForOne, link/trap_exit, and MXPF trace export.",
        },
        ActorBackend::Jit => OtpBackendParity {
            backend: ActorBackend::Jit,
            name: "jit",
            supervision_trees: "via vm host runtime",
            intensity_budgets: "via vm host runtime",
            dbg_trace: "via vm host runtime",
            observer_snapshot: "via vm host runtime",
            new_opcodes: 0,
            notes: "JIT bodies interact with supervision strictly through host runtime calls.",
        },
        ActorBackend::Plgen => OtpBackendParity {
            backend: ActorBackend::Plgen,
            name: "plgen",
            supervision_trees: "via vm host runtime",
            intensity_budgets: "via vm host runtime",
            dbg_trace: "via vm host runtime",
            observer_snapshot: "via vm host runtime",
            new_opcodes: 0,
            notes: "Consumes ordinary IR bodies with zero new opcodes.",
        },
        ActorBackend::Plwasm => OtpBackendParity {
            backend: ActorBackend::Plwasm,
            name: "plwasm",
            supervision_trees: "via vm host runtime",
            intensity_budgets: "via vm host runtime",
            dbg_trace: "via vm host runtime",
            observer_snapshot: "via vm host runtime",
            new_opcodes: 0,
            notes: "Uses deterministic virtual clocks or wasm32-safe web_time monotonic timestamps.",
        },
        ActorBackend::Wasmgen => OtpBackendParity {
            backend: ActorBackend::Wasmgen,
            name: "wasmgen",
            supervision_trees: "via vm host runtime",
            intensity_budgets: "via vm host runtime",
            dbg_trace: "via vm host runtime",
            observer_snapshot: "via vm host runtime",
            new_opcodes: 0,
            notes: "Zero std::time::Instant dependencies; runs safely under wasm32.",
        },
        ActorBackend::Bcgen => OtpBackendParity {
            backend: ActorBackend::Bcgen,
            name: "bcgen",
            supervision_trees: "via vm host runtime",
            intensity_budgets: "via vm host runtime",
            dbg_trace: "via vm host runtime",
            observer_snapshot: "via vm host runtime",
            new_opcodes: 0,
            notes: "Specializes ordinary bytecode chunks with zero new opcodes.",
        },
        ActorBackend::Rsgen => OtpBackendParity {
            backend: ActorBackend::Rsgen,
            name: "rsgen",
            supervision_trees: "not lowered (runtime API)",
            intensity_budgets: "not lowered (runtime API)",
            dbg_trace: "not lowered (runtime API)",
            observer_snapshot: "not lowered (runtime API)",
            new_opcodes: 0,
            notes: "Function-subset emitter skips non-function runtime APIs cleanly.",
        },
        ActorBackend::Cpp => OtpBackendParity {
            backend: ActorBackend::Cpp,
            name: "cpp",
            supervision_trees: "not lowered (runtime API)",
            intensity_budgets: "not lowered (runtime API)",
            dbg_trace: "not lowered (runtime API)",
            observer_snapshot: "not lowered (runtime API)",
            new_opcodes: 0,
            notes: "C++ emitter consumes ordinary functions only with zero new opcodes.",
        },
    }
}

/// Complete static OTP parity table across all 10 Lina backends.
pub const OTP_BACKEND_PARITY_TABLE: &[OtpBackendParity] = &[
    otp_backend_parity(ActorBackend::Solve),
    otp_backend_parity(ActorBackend::Compile),
    otp_backend_parity(ActorBackend::Vm),
    otp_backend_parity(ActorBackend::Jit),
    otp_backend_parity(ActorBackend::Plgen),
    otp_backend_parity(ActorBackend::Plwasm),
    otp_backend_parity(ActorBackend::Wasmgen),
    otp_backend_parity(ActorBackend::Bcgen),
    otp_backend_parity(ActorBackend::Rsgen),
    otp_backend_parity(ActorBackend::Cpp),
];
