// r[impl lina.otp.dbg-trace]
//! Production-safe bounded `M:F/A` call tracer with explicit `max_events`
//! auto-cutoff and deterministic `prof-kit` (`MXPF`) metadata export.
//!
//! Unlike unbounded BEAM `dbg` sessions that can flood mailboxes or stall
//! production nodes, [`BoundedDbgTracer`] enforces a hard `max_events` capture
//! cap. Once reached, tracing flips off immediately in O(1) and suppresses all
//! subsequent events without allocating.

use std::collections::VecDeque;

use crate::actor::ActorId;

/// Default maximum total events a tracer may record before auto-cutoff.
pub const DEFAULT_MAX_TRACE_EVENTS: usize = 256;

/// Default maximum UTF-8 bytes retained for call argument / return previews.
pub const MAX_TRACE_ARGS_PREVIEW: usize = 128;

/// `prof-kit` stream magic header reused for trace metadata correlation.
pub const PROF_KIT_MAGIC: &str = "MXPF";

/// `prof-kit` stream format version paired with metadata output.
pub const PROF_KIT_VERSION: u32 = 1;

/// Erlang/OTP-style `Module:Function/Arity` trace target key.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct MfaKey {
    pub module: String,
    pub function: String,
    pub arity: u8,
}

impl MfaKey {
    pub fn new(module: impl Into<String>, function: impl Into<String>, arity: u8) -> Self {
        Self {
            module: module.into(),
            function: function.into(),
            arity,
        }
    }

    /// Format as canonical `module:function/arity`.
    pub fn display_mfa(&self) -> String {
        format!("{}:{}/{}", self.module, self.function, self.arity)
    }

    /// True if this key satisfies all constraints set in `filter`.
    pub fn matches(&self, filter: &MfaFilter) -> bool {
        if let Some(mod_pat) = &filter.module
            && &self.module != mod_pat
        {
            return false;
        }
        if let Some(fn_pat) = &filter.function
            && &self.function != fn_pat
        {
            return false;
        }
        if let Some(arity_pat) = filter.arity
            && self.arity != arity_pat
        {
            return false;
        }
        true
    }
}

/// Optional match filter constraining which `M:F/A` calls and actors are traced.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct MfaFilter {
    pub module: Option<String>,
    pub function: Option<String>,
    pub arity: Option<u8>,
    pub actor: Option<ActorId>,
}

impl MfaFilter {
    pub fn all() -> Self {
        Self::default()
    }

    pub fn module(mut self, module: impl Into<String>) -> Self {
        self.module = Some(module.into());
        self
    }

    pub fn function(mut self, function: impl Into<String>) -> Self {
        self.function = Some(function.into());
        self
    }

    pub fn arity(mut self, arity: u8) -> Self {
        self.arity = Some(arity);
        self
    }

    pub fn actor(mut self, actor: ActorId) -> Self {
        self.actor = Some(actor);
        self
    }

    /// True when both `actor` and `mfa` match this filter.
    pub fn matches(&self, actor: ActorId, mfa: &MfaKey) -> bool {
        if let Some(target_actor) = self.actor
            && actor != target_actor
        {
            return false;
        }
        mfa.matches(self)
    }
}

/// Event kind captured by [`BoundedDbgTracer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub enum DbgEventKind {
    Call,
    Return,
    Exception,
}

impl DbgEventKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Call => "call",
            Self::Return => "return",
            Self::Exception => "exception",
        }
    }
}

/// One deterministic record stored inside the bounded trace ring buffer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DbgTraceEvent {
    pub seq: u64,
    pub ts_ms: u64,
    pub actor: ActorId,
    pub mfa: MfaKey,
    pub kind: DbgEventKind,
    pub detail: String,
    /// Lane kind aligned with `prof-kit` (`LANE_KINDS`: `"vm"`).
    pub prof_lane: &'static str,
    /// Span category aligned with `prof-kit` (`SPAN_CATS`: `"vm"`).
    pub prof_cat: &'static str,
}

impl DbgTraceEvent {
    /// Emit one deterministic single-line metadata record compatible with
    /// `prof-kit` text query output.
    pub fn to_prof_meta_line(&self) -> String {
        let escaped = sanitize_single_line(&self.detail);
        format!(
            "{PROF_KIT_MAGIC}/{PROF_KIT_VERSION} dbg seq={} ts_ms={} lane={} cat={} actor={}@{} kind={} mfa={} detail={}",
            self.seq,
            self.ts_ms,
            self.prof_lane,
            self.prof_cat,
            self.actor.index,
            self.actor.generation,
            self.kind.as_str(),
            self.mfa.display_mfa(),
            escaped,
        )
    }
}

/// Configuration for a [`BoundedDbgTracer`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DbgTraceConfig {
    /// Hard total event cap before automatic cutoff. Setting `0` disables
    /// capture immediately.
    pub max_events: usize,
    /// Maximum number of most recent events retained in the ring buffer.
    /// Clamped to `<= max_events` when `max_events > 0`.
    pub ring_capacity: usize,
    /// Optional `M:F/A` and actor match filter.
    pub filter: MfaFilter,
}

impl Default for DbgTraceConfig {
    fn default() -> Self {
        Self::bounded(DEFAULT_MAX_TRACE_EVENTS)
    }
}

impl DbgTraceConfig {
    pub fn bounded(max_events: usize) -> Self {
        Self {
            max_events,
            ring_capacity: max_events,
            filter: MfaFilter::all(),
        }
    }

    pub fn with_ring_capacity(mut self, ring_capacity: usize) -> Self {
        self.ring_capacity = if self.max_events == 0 {
            0
        } else {
            ring_capacity.max(1).min(self.max_events)
        };
        self
    }

    pub fn with_filter(mut self, filter: MfaFilter) -> Self {
        self.filter = filter;
        self
    }
}

/// Outcome of submitting one trace event to [`BoundedDbgTracer`].
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum TraceRecordStatus {
    Recorded {
        seq: u64,
        remaining_budget: usize,
    },
    FilteredOut,
    Disabled,
    CutoffReached {
        total_captured: u64,
        max_events: usize,
    },
}

/// Read-only accounting summary exported to `:observer` snapshots.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct DbgTraceSummary {
    pub active: bool,
    pub cutoff_reached: bool,
    pub max_events: usize,
    pub ring_capacity: usize,
    pub captured_total: u64,
    pub dropped_overwritten: u64,
    pub suppressed_after_cutoff: u64,
    pub filtered_out: u64,
    pub buffered_events: usize,
}

/// Zero-LLM deterministic bounded trace ring with explicit `max_events`
/// auto-cutoff.
#[derive(Clone, Debug)]
pub struct BoundedDbgTracer {
    config: DbgTraceConfig,
    active: bool,
    cutoff_reached: bool,
    next_seq: u64,
    captured_total: u64,
    dropped_overwritten: u64,
    suppressed_after_cutoff: u64,
    filtered_out: u64,
    ring: VecDeque<DbgTraceEvent>,
}

impl Default for BoundedDbgTracer {
    fn default() -> Self {
        Self::new(DbgTraceConfig::default())
    }
}

impl BoundedDbgTracer {
    /// Construct a new tracer. Automatically starts active when `max_events > 0`,
    /// or immediately at cutoff when `max_events == 0`.
    pub fn new(config: DbgTraceConfig) -> Self {
        let normalized_ring = if config.max_events == 0 {
            0
        } else {
            config.ring_capacity.max(1).min(config.max_events)
        };
        let normalized = DbgTraceConfig {
            max_events: config.max_events,
            ring_capacity: normalized_ring,
            filter: config.filter,
        };
        let already_capped = normalized.max_events == 0;
        Self {
            config: normalized,
            active: !already_capped,
            cutoff_reached: already_capped,
            next_seq: 1,
            captured_total: 0,
            dropped_overwritten: 0,
            suppressed_after_cutoff: 0,
            filtered_out: 0,
            ring: VecDeque::with_capacity(normalized_ring.min(64)),
        }
    }

    pub fn start(&mut self) {
        if !self.cutoff_reached && self.config.max_events > 0 {
            self.active = true;
        }
    }

    pub fn stop(&mut self) {
        self.active = false;
    }

    /// Clear buffered events and apply a fresh bounded configuration.
    pub fn reset(&mut self, config: DbgTraceConfig) {
        *self = Self::new(config);
    }

    pub fn is_active(&self) -> bool {
        self.active
    }

    pub fn cutoff_reached(&self) -> bool {
        self.cutoff_reached
    }

    pub fn config(&self) -> &DbgTraceConfig {
        &self.config
    }

    pub fn events(&self) -> &VecDeque<DbgTraceEvent> {
        &self.ring
    }

    pub fn record_call(
        &mut self,
        ts_ms: u64,
        actor: ActorId,
        mfa: MfaKey,
        args_preview: &str,
    ) -> TraceRecordStatus {
        self.record_event(ts_ms, actor, mfa, DbgEventKind::Call, args_preview)
    }

    pub fn record_return(
        &mut self,
        ts_ms: u64,
        actor: ActorId,
        mfa: MfaKey,
        result_preview: &str,
    ) -> TraceRecordStatus {
        self.record_event(ts_ms, actor, mfa, DbgEventKind::Return, result_preview)
    }

    pub fn record_exception(
        &mut self,
        ts_ms: u64,
        actor: ActorId,
        mfa: MfaKey,
        reason: &str,
    ) -> TraceRecordStatus {
        self.record_event(ts_ms, actor, mfa, DbgEventKind::Exception, reason)
    }

    /// Record one bounded trace event. Once `captured_total` hits `max_events`,
    /// the tracer automatically stops and returns [`TraceRecordStatus::CutoffReached`]
    /// in O(1) for every future call without allocating.
    pub fn record_event(
        &mut self,
        ts_ms: u64,
        actor: ActorId,
        mfa: MfaKey,
        kind: DbgEventKind,
        detail: &str,
    ) -> TraceRecordStatus {
        if self.cutoff_reached || self.captured_total >= self.config.max_events as u64 {
            self.active = false;
            self.cutoff_reached = true;
            self.suppressed_after_cutoff = self.suppressed_after_cutoff.saturating_add(1);
            return TraceRecordStatus::CutoffReached {
                total_captured: self.captured_total,
                max_events: self.config.max_events,
            };
        }
        if !self.active {
            return TraceRecordStatus::Disabled;
        }
        if !self.config.filter.matches(actor, &mfa) {
            self.filtered_out = self.filtered_out.saturating_add(1);
            return TraceRecordStatus::FilteredOut;
        }

        let seq = self.next_seq;
        self.next_seq = self.next_seq.saturating_add(1);
        self.captured_total = self.captured_total.saturating_add(1);

        if self.config.ring_capacity > 0 {
            if self.ring.len() >= self.config.ring_capacity {
                let _ = self.ring.pop_front();
                self.dropped_overwritten = self.dropped_overwritten.saturating_add(1);
            }
            self.ring.push_back(DbgTraceEvent {
                seq,
                ts_ms,
                actor,
                mfa,
                kind,
                detail: truncate_utf8(detail, MAX_TRACE_ARGS_PREVIEW),
                prof_lane: "vm",
                prof_cat: "vm",
            });
        }

        let remaining = self
            .config
            .max_events
            .saturating_sub(self.captured_total as usize);
        if remaining == 0 {
            self.active = false;
            self.cutoff_reached = true;
        }
        TraceRecordStatus::Recorded {
            seq,
            remaining_budget: remaining,
        }
    }

    pub fn summary(&self) -> DbgTraceSummary {
        DbgTraceSummary {
            active: self.active,
            cutoff_reached: self.cutoff_reached,
            max_events: self.config.max_events,
            ring_capacity: self.config.ring_capacity,
            captured_total: self.captured_total,
            dropped_overwritten: self.dropped_overwritten,
            suppressed_after_cutoff: self.suppressed_after_cutoff,
            filtered_out: self.filtered_out,
            buffered_events: self.ring.len(),
        }
    }

    /// Export a deterministic `prof-kit` (`MXPF`) metadata block covering the
    /// tracer budget header and every event currently in the ring buffer.
    pub fn export_prof_metadata(&self) -> String {
        let s = self.summary();
        let mut out = format!(
            "{PROF_KIT_MAGIC}/{PROF_KIT_VERSION} dbg_header active={} cutoff={} captured={}/{} ring={}/{} overwritten={} suppressed={} filtered={}",
            s.active,
            s.cutoff_reached,
            s.captured_total,
            s.max_events,
            s.buffered_events,
            s.ring_capacity,
            s.dropped_overwritten,
            s.suppressed_after_cutoff,
            s.filtered_out,
        );
        for ev in &self.ring {
            out.push('\n');
            out.push_str(&ev.to_prof_meta_line());
        }
        out
    }
}

fn truncate_utf8(input: &str, max_bytes: usize) -> String {
    if input.len() <= max_bytes {
        return input.to_string();
    }
    let mut end = 0;
    for (idx, ch) in input.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    let mut out = input[..end].to_string();
    out.push_str("...");
    out
}

fn sanitize_single_line(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '\n' | '\r' | '\t' => out.push(' '),
            other => out.push(other),
        }
    }
    out
}
