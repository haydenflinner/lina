//! Opt-in monotonic Chrome Trace Event JSON recorder shared across Lina crates.
//!
//! Design invariants:
//! - Zero overhead when disabled: one `Relaxed` `AtomicBool` load per site; no
//!   clock reads, no syscalls, no locks, no allocations, and no global allocator
//!   wrapper.
//! - Wasm-safe: compiles to no-ops on `wasm32`, never calling
//!   `std::time::Instant::now()`.
//! - Bounded storage: keeps at most [`EVENT_CAP`] events and counts drops
//!   explicitly in `metadata.boundaries.dropped_events` (never silent).
//! - Privacy-safe: never records source text, runtime values, script arguments,
//!   error message strings, or filesystem paths. Sources are represented by
//!   opaque IDs (`src:0`, `stdlib:0`, `prelude`, `eval`, `stdin`), roles,
//!   line/byte counts, and FNV-1a content hashes.
//! - Honest boundaries: pre-`main` time, post-flush teardown, skipped drops
//!   (`std::mem::forget`), and unavailable JIT are explicitly labeled as such
//!   rather than reported as zero cost.
//!
//! Output format is Chrome Trace Event JSON (`traceEvents`, `displayTimeUnit`,
//! plus `metadata`) directly loadable by Perfetto and `chrome://tracing`.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Main CLI / compiler thread lane. Matches Memex's `TID_APP = 1`.
pub const TID_MAIN: u32 = 1;
/// VM evaluation / frame-span thread lane. Matches Memex's `TID_EVAL = 2`.
pub const TID_EVAL: u32 = 2;
/// JIT compiler status / tier-up lane.
pub const TID_JIT: u32 = 3;

/// Hard cap on buffered trace events before drops increment `dropped_events`.
pub const EVENT_CAP: usize = 65_536;

/// Trace schema identifier shared between Lina CLI and Memex.
pub const SCHEMA_VERSION: &str = "lina-memex-trace/v1";

static ENABLED: AtomicBool = AtomicBool::new(false);
static FLOW_SEQ: AtomicU64 = AtomicU64::new(1);

/// Fast check: is tracing currently active? Always `false` on `wasm32`.
#[inline(always)]
pub fn is_enabled() -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        false
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        ENABLED.load(Ordering::Acquire)
    }
}

/// Deterministic FNV-1a 64-bit hash for safe content/revision attribution.
pub fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// Format an FNV-1a hash as `fnv1a64:<16-hex>`.
pub fn hash_tag(bytes: &[u8]) -> String {
    format!("fnv1a64:{:016x}", fnv1a64(bytes))
}

/// Allocate a process-unique flow correlation ID.
pub fn next_flow_id() -> u64 {
    FLOW_SEQ.fetch_add(1, Ordering::Relaxed)
}

#[cfg(not(target_arch = "wasm32"))]
mod inner {
    use super::*;
    use std::fmt::Write as _;
    use std::sync::{Mutex, OnceLock};
    use std::time::Instant;

    #[derive(Clone, Debug, Default)]
    pub struct AllocSnap {
        pub blocks_in_use: u64,
        pub size_in_use: u64,
        pub max_size_in_use: u64,
        pub size_allocated: u64,
        pub rss_max_bytes: u64,
        pub minflt: u64,
        pub majflt: u64,
        pub ok: bool,
    }

    #[cfg(target_os = "macos")]
    #[allow(non_camel_case_types)]
    mod sys {
        #[repr(C)]
        pub struct MachTimebaseInfo {
            pub numer: u32,
            pub denom: u32,
        }

        // Verified on macOS (arm64): offset 0 u32, offset 8..24 usize x3, total 32 bytes.
        #[repr(C)]
        pub struct MallocStatistics {
            pub blocks_in_use: u32,
            pub _pad: u32,
            pub size_in_use: usize,
            pub max_size_in_use: usize,
            pub size_allocated: usize,
        }

        #[repr(C)]
        #[derive(Copy, Clone)]
        pub struct Timeval {
            pub tv_sec: i64,
            pub tv_usec: i32,
            pub _pad: i32,
        }

        // Verified on macOS (arm64): sizeof(struct rusage) == 144,
        // offsets maxrss=32, minflt=64, majflt=72.
        #[repr(C)]
        pub struct Rusage {
            pub ru_utime: Timeval,
            pub ru_stime: Timeval,
            pub ru_maxrss: i64,
            pub ru_ixrss: i64,
            pub ru_idrss: i64,
            pub ru_isrss: i64,
            pub ru_minflt: i64,
            pub ru_majflt: i64,
            pub ru_nswap: i64,
            pub ru_inblock: i64,
            pub ru_oublock: i64,
            pub ru_msgsnd: i64,
            pub ru_msgrcv: i64,
            pub ru_nsignals: i64,
            pub ru_nvcsw: i64,
            pub ru_nivcsw: i64,
        }

        pub const CLOCK_MONOTONIC_RAW: i32 = 4;
        pub const CLOCK_UPTIME_RAW: i32 = 8;
        pub const RUSAGE_SELF: i32 = 0;

        unsafe extern "C" {
            pub fn clock_gettime_nsec_np(clock_id: i32) -> u64;
            pub fn mach_absolute_time() -> u64;
            pub fn mach_timebase_info(info: *mut MachTimebaseInfo) -> i32;
            pub fn malloc_zone_statistics(zone: *mut std::ffi::c_void, stats: *mut MallocStatistics);
            pub fn getrusage(who: i32, usage: *mut Rusage) -> i32;
        }
    }

    #[cfg(target_os = "macos")]
    pub fn sample_alloc() -> AllocSnap {
        let mut ms = sys::MallocStatistics {
            blocks_in_use: 0,
            _pad: 0,
            size_in_use: 0,
            max_size_in_use: 0,
            size_allocated: 0,
        };
        let mut ru = std::mem::MaybeUninit::<sys::Rusage>::zeroed();
        let rc = unsafe {
            sys::malloc_zone_statistics(std::ptr::null_mut(), &mut ms);
            sys::getrusage(sys::RUSAGE_SELF, ru.as_mut_ptr())
        };
        let ru = unsafe { ru.assume_init() };
        AllocSnap {
            blocks_in_use: ms.blocks_in_use as u64,
            size_in_use: ms.size_in_use as u64,
            max_size_in_use: ms.max_size_in_use as u64,
            size_allocated: ms.size_allocated as u64,
            rss_max_bytes: if rc == 0 {
                ru.ru_maxrss.max(0) as u64
            } else {
                0
            },
            minflt: if rc == 0 {
                ru.ru_minflt.max(0) as u64
            } else {
                0
            },
            majflt: if rc == 0 {
                ru.ru_majflt.max(0) as u64
            } else {
                0
            },
            ok: rc == 0,
        }
    }

    /// Cheap boundary sample (~0.25 µs on macOS) used on fine-grained compiler
    /// sub-laps to avoid `malloc_zone_statistics` (~22 µs/call) distorting the
    /// measured phase timings.
    #[cfg(target_os = "macos")]
    pub fn sample_rusage_only() -> AllocSnap {
        let mut ru = std::mem::MaybeUninit::<sys::Rusage>::zeroed();
        let rc = unsafe { sys::getrusage(sys::RUSAGE_SELF, ru.as_mut_ptr()) };
        let ru = unsafe { ru.assume_init() };
        AllocSnap {
            blocks_in_use: 0,
            size_in_use: 0,
            max_size_in_use: 0,
            size_allocated: 0,
            rss_max_bytes: if rc == 0 {
                ru.ru_maxrss.max(0) as u64
            } else {
                0
            },
            minflt: if rc == 0 {
                ru.ru_minflt.max(0) as u64
            } else {
                0
            },
            majflt: if rc == 0 {
                ru.ru_majflt.max(0) as u64
            } else {
                0
            },
            ok: rc == 0,
        }
    }

    #[cfg(not(target_os = "macos"))]
    pub fn sample_alloc() -> AllocSnap {
        AllocSnap::default()
    }

    #[cfg(not(target_os = "macos"))]
    pub fn sample_rusage_only() -> AllocSnap {
        AllocSnap::default()
    }

    #[derive(Clone, Debug)]
    pub struct ClockAnchor {
        pub platform: &'static str,
        pub clock_id: &'static str,
        pub clock_id_num: Option<i32>,
        pub main_entry_note: &'static str,
        pub recorder_init_monotonic_raw_ns: Option<u64>,
        pub recorder_init_uptime_raw_ns: Option<u64>,
        pub recorder_init_mach_absolute_time_ticks: Option<u64>,
        pub mach_timebase_numer: Option<u32>,
        pub mach_timebase_denom: Option<u32>,
        pub epoch: Instant,
    }

    impl ClockAnchor {
        pub fn capture() -> Self {
            let epoch = Instant::now();
            #[cfg(target_os = "macos")]
            {
                let mut tb = sys::MachTimebaseInfo { numer: 1, denom: 1 };
                let (mono_raw, uptime_raw, mach_ticks) = unsafe {
                    sys::mach_timebase_info(&mut tb);
                    (
                        sys::clock_gettime_nsec_np(sys::CLOCK_MONOTONIC_RAW),
                        sys::clock_gettime_nsec_np(sys::CLOCK_UPTIME_RAW),
                        sys::mach_absolute_time(),
                    )
                };
                Self {
                    platform: "macos",
                    clock_id: "CLOCK_MONOTONIC_RAW",
                    clock_id_num: Some(sys::CLOCK_MONOTONIC_RAW),
                    main_entry_note: "captured immediately after single argv read and raw --trace flag scan",
                    recorder_init_monotonic_raw_ns: Some(mono_raw),
                    recorder_init_uptime_raw_ns: Some(uptime_raw),
                    recorder_init_mach_absolute_time_ticks: Some(mach_ticks),
                    mach_timebase_numer: Some(tb.numer),
                    mach_timebase_denom: Some(tb.denom),
                    epoch,
                }
            }
            #[cfg(not(target_os = "macos"))]
            {
                Self {
                    platform: std::env::consts::OS,
                    clock_id: "std::time::Instant",
                    clock_id_num: None,
                    main_entry_note: "captured immediately after single argv read and raw --trace flag scan",
                    recorder_init_monotonic_raw_ns: None,
                    recorder_init_uptime_raw_ns: None,
                    recorder_init_mach_absolute_time_ticks: None,
                    mach_timebase_numer: None,
                    mach_timebase_denom: None,
                    epoch,
                }
            }
        }

        #[inline]
        pub fn now_us(&self) -> f64 {
            #[cfg(target_os = "macos")]
            if let Some(base) = self.recorder_init_monotonic_raw_ns {
                let now = unsafe { sys::clock_gettime_nsec_np(sys::CLOCK_MONOTONIC_RAW) };
                return now.saturating_sub(base) as f64 / 1000.0;
            }
            self.epoch.elapsed().as_nanos() as f64 / 1000.0
        }
    }

    #[derive(Clone, Debug)]
    pub struct SourceEntry {
        pub id: String,
        pub role: String,
        pub hash: String,
        pub lines: usize,
        pub bytes: usize,
    }

    #[derive(Clone, Debug)]
    pub enum EventArg {
        Str(String),
        Int(i64),
        U64(u64),
        Bool(bool),
        StrList(Vec<String>),
    }

    #[derive(Clone, Debug)]
    pub struct TraceEvent {
        pub name: String,
        pub cat: String,
        pub ph: char,
        pub ts_us: f64,
        pub dur_us: Option<f64>,
        pub tid: u32,
        pub scope: Option<char>,
        pub flow_id: Option<u64>,
        pub bp: Option<char>,
        pub args: Vec<(&'static str, EventArg)>,
    }

    #[derive(Clone, Debug)]
    pub struct JitStatus {
        pub status: String,
        pub reason: String,
        pub cost_is_observed_zero: bool,
        pub compiled_bodies: Option<u64>,
        pub compile_time_us: Option<f64>,
    }

    impl Default for JitStatus {
        fn default() -> Self {
            Self {
                status: "unavailable".into(),
                reason: "cranelift/jit backend (lina-jit) is not linked in lina-cli".into(),
                cost_is_observed_zero: false,
                compiled_bodies: None,
                compile_time_us: None,
            }
        }
    }

    pub struct State {
        pub producer: &'static str,
        pub session_id: String,
        pub anchor: ClockAnchor,
        pub events: Vec<TraceEvent>,
        pub dropped_events: u64,
        pub dropped_vm_spans: u64,
        pub sources: Vec<SourceEntry>,
        pub jit: JitStatus,
        pub lazy_skipped_fns: u64,
        pub lazy_skipped_methods: u64,
        pub teardown_notes: Vec<(&'static str, &'static str)>,
        pub baseline_alloc: AllocSnap,
        pub end_alloc: Option<AllocSnap>,
        pub outcome: &'static str,
        pub exit_code: Option<i32>,
    }

    static STATE: OnceLock<Mutex<State>> = OnceLock::new();

    pub fn init(producer: &'static str) -> ClockAnchor {
        let anchor = ClockAnchor::capture();
        let baseline_alloc = sample_alloc();
        let pid = std::process::id();
        let seed = anchor
            .recorder_init_monotonic_raw_ns
            .unwrap_or(0)
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            ^ (pid as u64);
        let session_id = format!("{seed:016x}");
        let mut st = State {
            producer,
            session_id,
            anchor: anchor.clone(),
            events: Vec::with_capacity(512),
            dropped_events: 0,
            dropped_vm_spans: 0,
            sources: Vec::new(),
            jit: JitStatus::default(),
            lazy_skipped_fns: 0,
            lazy_skipped_methods: 0,
            teardown_notes: Vec::new(),
            baseline_alloc,
            end_alloc: None,
            outcome: "ok",
            exit_code: None,
        };
        st.events.push(TraceEvent {
            name: "process_name".into(),
            cat: "__metadata".into(),
            ph: 'M',
            ts_us: 0.0,
            dur_us: None,
            tid: 0,
            scope: None,
            flow_id: None,
            bp: None,
            args: vec![("name", EventArg::Str(producer.into()))],
        });
        for (tid, label) in [
            (TID_MAIN, "cli"),
            (TID_EVAL, "eval"),
            (TID_JIT, "jit (unavailable)"),
        ] {
            st.events.push(TraceEvent {
                name: "thread_name".into(),
                cat: "__metadata".into(),
                ph: 'M',
                ts_us: 0.0,
                dur_us: None,
                tid,
                scope: None,
                flow_id: None,
                bp: None,
                args: vec![("name", EventArg::Str(label.into()))],
            });
        }
        let mut st_opt = Some(st);
        let m = STATE.get_or_init(|| Mutex::new(st_opt.take().unwrap()));
        if let Some(st) = st_opt
            && let Ok(mut guard) = m.lock()
        {
            *guard = st;
        }
        ENABLED.store(true, Ordering::Release);
        anchor
    }

    pub fn disable() {
        ENABLED.store(false, Ordering::Release);
    }

    pub fn with_state<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
        if !is_enabled() {
            return None;
        }
        let m = STATE.get()?;
        let mut guard = m.lock().ok()?;
        Some(f(&mut guard))
    }

    pub fn with_state_always<R>(f: impl FnOnce(&mut State) -> R) -> Option<R> {
        let m = STATE.get()?;
        let mut guard = m.lock().ok()?;
        Some(f(&mut guard))
    }

    pub fn now_us() -> f64 {
        STATE
            .get()
            .and_then(|m| m.lock().ok().map(|st| st.anchor.now_us()))
            .unwrap_or(0.0)
    }

    pub fn push_event(st: &mut State, ev: TraceEvent) {
        if st.events.len() < EVENT_CAP {
            st.events.push(ev);
        } else {
            st.dropped_events = st.dropped_events.saturating_add(1);
        }
    }

    pub fn push_alloc_args(
        args: &mut Vec<(&'static str, EventArg)>,
        a0: &AllocSnap,
        a1: &AllocSnap,
        include_malloc: bool,
    ) {
        if !a0.ok || !a1.ok {
            return;
        }
        if include_malloc {
            let db = a1.blocks_in_use as i64 - a0.blocks_in_use as i64;
            let di = a1.size_in_use as i64 - a0.size_in_use as i64;
            let da = a1.size_allocated as i64 - a0.size_allocated as i64;
            args.push(("alloc_blocks_delta", EventArg::Int(db)));
            args.push(("alloc_bytes_in_use_delta", EventArg::Int(di)));
            args.push(("alloc_size_allocated_delta", EventArg::Int(da)));
            if a1.max_size_in_use > 0 {
                args.push(("alloc_max_in_use", EventArg::U64(a1.max_size_in_use)));
            }
        }
        let dmin = a1.minflt as i64 - a0.minflt as i64;
        let dmaj = a1.majflt as i64 - a0.majflt as i64;
        args.push(("rss_max_bytes", EventArg::U64(a1.rss_max_bytes)));
        if dmin != 0 {
            args.push(("minflt_delta", EventArg::Int(dmin)));
        }
        if dmaj != 0 {
            args.push(("majflt_delta", EventArg::Int(dmaj)));
        }
    }

    pub fn json_escape(out: &mut String, s: &str) {
        out.push('"');
        for ch in s.chars() {
            match ch {
                '"' => out.push_str("\\\""),
                '\\' => out.push_str("\\\\"),
                '\n' => out.push_str("\\n"),
                '\r' => out.push_str("\\r"),
                '\t' => out.push_str("\\t"),
                c if (c as u32) < 0x20 => {
                    let _ = write!(out, "\\u{:04x}", c as u32);
                }
                c => out.push(c),
            }
        }
        out.push('"');
    }

    fn write_arg_val(out: &mut String, v: &EventArg) {
        match v {
            EventArg::Str(s) => json_escape(out, s),
            EventArg::Int(n) => {
                let _ = write!(out, "{n}");
            }
            EventArg::U64(n) => {
                let _ = write!(out, "{n}");
            }
            EventArg::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            EventArg::StrList(list) => {
                out.push('[');
                for (i, item) in list.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    json_escape(out, item);
                }
                out.push(']');
            }
        }
    }

    fn write_opt_u64(out: &mut String, v: Option<u64>) {
        match v {
            Some(n) => {
                let _ = write!(out, "{n}");
            }
            None => out.push_str("null"),
        }
    }

    fn write_opt_u32(out: &mut String, v: Option<u32>) {
        match v {
            Some(n) => {
                let _ = write!(out, "{n}");
            }
            None => out.push_str("null"),
        }
    }

    fn write_opt_i32(out: &mut String, v: Option<i32>) {
        match v {
            Some(n) => {
                let _ = write!(out, "{n}");
            }
            None => out.push_str("null"),
        }
    }

    fn write_opt_f64(out: &mut String, v: Option<f64>) {
        match v {
            Some(n) if n.is_finite() => {
                let _ = write!(out, "{n:.3}");
            }
            _ => out.push_str("null"),
        }
    }

    pub fn serialize(st: &State) -> String {
        let mut out = String::with_capacity(st.events.len() * 160 + 2048);
        out.push_str("{\"traceEvents\":[");
        for (i, ev) in st.events.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"name\":");
            json_escape(&mut out, &ev.name);
            out.push_str(",\"cat\":");
            json_escape(&mut out, &ev.cat);
            out.push_str(",\"ph\":\"");
            out.push(ev.ph);
            out.push('"');
            if ev.ph != 'M' {
                let ts = if ev.ts_us.is_finite() {
                    ev.ts_us.max(0.0)
                } else {
                    0.0
                };
                let _ = write!(out, ",\"ts\":{ts:.3}");
            }
            if let Some(dur) = ev.dur_us {
                let d = if dur.is_finite() { dur.max(0.0) } else { 0.0 };
                let _ = write!(out, ",\"dur\":{d:.3}");
            }
            if let Some(s) = ev.scope {
                out.push_str(",\"s\":\"");
                out.push(s);
                out.push('"');
            }
            if let Some(id) = ev.flow_id {
                let _ = write!(out, ",\"id\":\"{id}\"");
            }
            if let Some(bp) = ev.bp {
                out.push_str(",\"bp\":\"");
                out.push(bp);
                out.push('"');
            }
            let _ = write!(out, ",\"pid\":1,\"tid\":{}", ev.tid);
            if !ev.args.is_empty() {
                out.push_str(",\"args\":{");
                for (j, (k, v)) in ev.args.iter().enumerate() {
                    if j > 0 {
                        out.push(',');
                    }
                    json_escape(&mut out, k);
                    out.push(':');
                    write_arg_val(&mut out, v);
                }
                out.push('}');
            }
            out.push('}');
        }
        out.push_str("],\"displayTimeUnit\":\"ms\",\"metadata\":{\"schema\":");
        json_escape(&mut out, SCHEMA_VERSION);
        out.push_str(",\"producer\":");
        json_escape(&mut out, st.producer);
        out.push_str(",\"session_id\":");
        json_escape(&mut out, &st.session_id);
        let _ = write!(out, ",\"pid\":{}", std::process::id());
        out.push_str(",\"outcome\":");
        json_escape(&mut out, st.outcome);
        out.push_str(",\"exit_code\":");
        write_opt_i32(&mut out, st.exit_code);
        out.push_str(",\"clock\":{\"kind\":\"monotonic\",\"platform\":");
        json_escape(&mut out, st.anchor.platform);
        out.push_str(",\"clock_id\":");
        json_escape(&mut out, st.anchor.clock_id);
        out.push_str(",\"clock_id_num\":");
        write_opt_i32(&mut out, st.anchor.clock_id_num);
        out.push_str(",\"epoch_origin\":\"recorder_init\"");
        out.push_str(",\"epoch_origin_note\":");
        json_escape(&mut out, st.anchor.main_entry_note);
        out.push_str(",\"recorder_init_monotonic_raw_ns\":");
        write_opt_u64(&mut out, st.anchor.recorder_init_monotonic_raw_ns);
        out.push_str(",\"recorder_init_uptime_raw_ns\":");
        write_opt_u64(&mut out, st.anchor.recorder_init_uptime_raw_ns);
        out.push_str(",\"recorder_init_mach_absolute_time_ticks\":");
        write_opt_u64(&mut out, st.anchor.recorder_init_mach_absolute_time_ticks);
        out.push_str(",\"mach_timebase_numer\":");
        write_opt_u32(&mut out, st.anchor.mach_timebase_numer);
        out.push_str(",\"mach_timebase_denom\":");
        write_opt_u32(&mut out, st.anchor.mach_timebase_denom);
        out.push_str(",\"epoch_note\":\"ts and dur in traceEvents are microseconds relative to recorder init on clock_id (not literal main entry); pre_main and raw_flag_scan are unobserved\"");
        out.push_str("},\"allocation\":{");
        #[cfg(target_os = "macos")]
        {
            out.push_str("\"backend\":\"darwin_malloc_zone_statistics+getrusage\"");
            out.push_str(",\"global_allocator_wrapped\":false");
            out.push_str(",\"overhead_when_disabled\":\"none\"");
            out.push_str(",\"coverage\":\"coarse phase spans sample process default malloc zone (blocks_in_use, size_in_use, size_allocated) plus rusage; fine-grained compiler sub-laps sample rusage only (ru_maxrss, ru_minflt, ru_majflt) to minimize perturbation; does not count freed short-lived allocations; max_size_in_use is null when libmalloc leaves aggregate peak at 0\"");
        }
        #[cfg(not(target_os = "macos"))]
        {
            out.push_str("\"backend\":\"unavailable\"");
            out.push_str(",\"global_allocator_wrapped\":false");
            out.push_str(",\"overhead_when_disabled\":\"none\"");
            out.push_str(",\"coverage\":\"no platform allocation snapshot backend registered on this OS\"");
        }
        out.push_str(",\"cumulative_alloc_count\":null,\"cumulative_alloc_bytes\":null");
        if st.baseline_alloc.ok {
            let end = st.end_alloc.as_ref().unwrap_or(&st.baseline_alloc);
            let _ = write!(
                out,
                ",\"baseline_blocks_in_use\":{},\"baseline_size_in_use\":{},\"end_blocks_in_use\":{},\"end_size_in_use\":{},\"max_size_in_use\":",
                st.baseline_alloc.blocks_in_use,
                st.baseline_alloc.size_in_use,
                end.blocks_in_use,
                end.size_in_use,
            );
            write_opt_u64(
                &mut out,
                (end.max_size_in_use > 0).then_some(end.max_size_in_use),
            );
            let _ = write!(
                out,
                ",\"end_size_allocated\":{},\"max_rss_bytes\":{},\"minflt_total_delta\":{},\"majflt_total_delta\":{}",
                end.size_allocated,
                end.rss_max_bytes,
                end.minflt as i64 - st.baseline_alloc.minflt as i64,
                end.majflt as i64 - st.baseline_alloc.majflt as i64,
            );
        }
        out.push_str("},\"jit\":{\"status\":");
        json_escape(&mut out, &st.jit.status);
        out.push_str(",\"reason\":");
        json_escape(&mut out, &st.jit.reason);
        let _ = write!(
            out,
            ",\"cost_is_observed_zero\":{},\"compiled_bodies\":",
            if st.jit.cost_is_observed_zero {
                "true"
            } else {
                "false"
            }
        );
        write_opt_u64(&mut out, st.jit.compiled_bodies);
        out.push_str(",\"compile_time_us\":");
        write_opt_f64(&mut out, st.jit.compile_time_us);
        out.push_str("},\"boundaries\":{\"pre_main\":\"unobserved\",\"raw_flag_scan\":\"unobserved\",\"post_flush_teardown\":\"unobserved\",");
        let _ = write!(
            out,
            "\"dropped_events\":{},\"dropped_vm_spans\":{},\"capacity\":{},\"lazy_skipped_fns\":{},\"lazy_skipped_methods\":{}",
            st.dropped_events,
            st.dropped_vm_spans,
            EVENT_CAP,
            st.lazy_skipped_fns,
            st.lazy_skipped_methods,
        );
        if !st.teardown_notes.is_empty() {
            out.push_str(",\"teardown_notes\":[");
            for (i, (k, v)) in st.teardown_notes.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                out.push_str("{\"phase\":");
                json_escape(&mut out, k);
                out.push_str(",\"status\":");
                json_escape(&mut out, v);
                out.push('}');
            }
            out.push(']');
        }
        out.push_str("},\"sources\":[");
        for (i, s) in st.sources.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            out.push_str("{\"id\":");
            json_escape(&mut out, &s.id);
            out.push_str(",\"role\":");
            json_escape(&mut out, &s.role);
            out.push_str(",\"hash\":");
            json_escape(&mut out, &s.hash);
            let _ = write!(out, ",\"lines\":{},\"bytes\":{}}}", s.lines, s.bytes);
        }
        out.push_str("]}}\n");
        out
    }
}

/// Enable tracing and capture the `main()` entry clock anchor.
pub fn init(producer: &'static str) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        inner::init(producer);
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = producer;
    }
}

/// Stop recording new events (keeps buffered events for final flush).
pub fn disable() {
    #[cfg(not(target_arch = "wasm32"))]
    {
        inner::disable();
    }
}

/// Current monotonic timestamp in microseconds since `init()`.
#[inline]
pub fn now_us() -> f64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if is_enabled() {
            return inner::now_us();
        }
    }
    0.0
}

/// Record a safe source attribution entry (opaque ID, role, hash, counts).
/// Never pass filesystem paths or raw source text into `role`.
pub fn record_source(role: &str, bytes: usize, lines: usize, hash: String) -> String {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(id) = inner::with_state(|st| {
            let prefix = match role {
                "stdlib" => "stdlib",
                "prelude" => "prelude",
                "eval" => "eval",
                "stdin" => "stdin",
                _ => "src",
            };
            let id = if prefix == "prelude" || prefix == "eval" || prefix == "stdin" {
                prefix.to_string()
            } else {
                let idx = st.sources.iter().filter(|s| s.id.starts_with(prefix)).count();
                format!("{prefix}:{idx}")
            };
            st.sources.push(inner::SourceEntry {
                id: id.clone(),
                role: role.to_string(),
                hash,
                lines,
                bytes,
            });
            id
        }) {
            return id;
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (role, bytes, lines, hash);
    }
    String::new()
}

/// Record counts of deferred stdlib items skipped during unpack without activating them.
pub fn add_lazy_skipped(fns: u64, methods: u64) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        inner::with_state(|st| {
            st.lazy_skipped_fns = st.lazy_skipped_fns.saturating_add(fns);
            st.lazy_skipped_methods = st.lazy_skipped_methods.saturating_add(methods);
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (fns, methods);
    }
}

/// Record an explicit teardown boundary status (e.g., `skipped:mem_forget`).
pub fn note_teardown(phase: &'static str, status: &'static str) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        inner::with_state(|st| {
            st.teardown_notes.push((phase, status));
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (phase, status);
    }
}

/// Record an instant mark on the specified thread lane.
pub fn mark(
    tid: u32,
    name: &str,
    cat: &str,
    state: &'static str,
    outcome: &'static str,
    note: Option<&str>,
) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_enabled() {
            return;
        }
        inner::with_state(|st| {
            let ts = st.anchor.now_us();
            let mut args = vec![
                ("state", inner::EventArg::Str(state.into())),
                ("outcome", inner::EventArg::Str(outcome.into())),
            ];
            if let Some(n) = note {
                args.push(("note", inner::EventArg::Str(n.into())));
            }
            inner::push_event(
                st,
                inner::TraceEvent {
                    name: name.to_string(),
                    cat: cat.to_string(),
                    ph: 'i',
                    ts_us: ts,
                    dur_us: None,
                    tid,
                    scope: Some('p'),
                    flow_id: None,
                    bp: None,
                    args,
                },
            );
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (tid, name, cat, state, outcome, note);
    }
}

/// Emit a Chrome Trace flow-start (`"s"`) correlation event at the current time.
pub fn flow_start(tid: u32, name: &str, flow_id: u64, cat: &str) {
    flow_start_at(tid, name, flow_id, cat, now_us());
}

/// Emit a Chrome Trace flow-start (`"s"`) correlation event at `ts_us`.
pub fn flow_start_at(tid: u32, name: &str, flow_id: u64, cat: &str, ts_us: f64) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_enabled() {
            return;
        }
        inner::with_state(|st| {
            inner::push_event(
                st,
                inner::TraceEvent {
                    name: name.to_string(),
                    cat: cat.to_string(),
                    ph: 's',
                    ts_us,
                    dur_us: None,
                    tid,
                    scope: None,
                    flow_id: Some(flow_id),
                    bp: None,
                    args: vec![("flow_id", inner::EventArg::U64(flow_id))],
                },
            );
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (tid, name, flow_id, cat, ts_us);
    }
}

/// Emit a Chrome Trace flow-end (`"f"`) correlation event at the current time,
/// bound to its enclosing slice (`"bp": "e"`) for Perfetto import.
pub fn flow_end(tid: u32, name: &str, flow_id: u64, cat: &str) {
    flow_end_at(tid, name, flow_id, cat, now_us());
}

/// Emit a Chrome Trace flow-end (`"f"`) correlation event at `ts_us`, bound
/// to its enclosing slice (`"bp": "e"`) for Perfetto import.
pub fn flow_end_at(tid: u32, name: &str, flow_id: u64, cat: &str, ts_us: f64) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_enabled() {
            return;
        }
        inner::with_state(|st| {
            inner::push_event(
                st,
                inner::TraceEvent {
                    name: name.to_string(),
                    cat: cat.to_string(),
                    ph: 'f',
                    ts_us,
                    dur_us: None,
                    tid,
                    scope: None,
                    flow_id: Some(flow_id),
                    bp: Some('e'),
                    args: vec![("flow_id", inner::EventArg::U64(flow_id))],
                },
            );
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (tid, name, flow_id, cat, ts_us);
    }
}

/// Record the unavailable JIT status honestly (never zero cost).
pub fn mark_jit_unavailable(reason: &str) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_enabled() {
            return;
        }
        inner::with_state(|st| {
            st.jit.status = "unavailable".into();
            st.jit.reason = reason.into();
            st.jit.cost_is_observed_zero = false;
            st.jit.compiled_bodies = None;
            st.jit.compile_time_us = None;
            let ts = st.anchor.now_us();
            inner::push_event(
                st,
                inner::TraceEvent {
                    name: "jit.unavailable".into(),
                    cat: "jit".into(),
                    ph: 'i',
                    ts_us: ts,
                    dur_us: None,
                    tid: TID_JIT,
                    scope: Some('t'),
                    flow_id: None,
                    bp: None,
                    args: vec![
                        ("state", inner::EventArg::Str("unavailable".into())),
                        ("outcome", inner::EventArg::Str("unavailable".into())),
                        ("cost_is_observed_zero", inner::EventArg::Bool(false)),
                        ("reason", inner::EventArg::Str(reason.into())),
                    ],
                },
            );
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = reason;
    }
}

/// Record finished VM frame spans on [`TID_EVAL`], aligned to `vm_epoch_us`.
pub fn record_vm_spans(
    vm_epoch_us: f64,
    dropped: u64,
    flow_id: Option<u64>,
    spans: &[(u32, &str, f64, f64)],
) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_enabled() {
            return;
        }
        inner::with_state(|st| {
            st.dropped_vm_spans = st.dropped_vm_spans.saturating_add(dropped);
            for &(body, name, t0_us, dur_us) in spans {
                let mut args = vec![
                    ("body", inner::EventArg::U64(body as u64)),
                    ("state", inner::EventArg::Str("running".into())),
                    ("outcome", inner::EventArg::Str("ok".into())),
                ];
                if let Some(fid) = flow_id {
                    args.push(("flow_id", inner::EventArg::U64(fid)));
                }
                inner::push_event(
                    st,
                    inner::TraceEvent {
                        name: name.to_string(),
                        cat: "vm.frame".into(),
                        ph: 'X',
                        ts_us: vm_epoch_us + t0_us,
                        dur_us: Some(dur_us),
                        tid: TID_EVAL,
                        scope: None,
                        flow_id: None,
                        bp: None,
                        args,
                    },
                );
            }
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (vm_epoch_us, dropped, flow_id, spans);
    }
}

/// Record overall CLI run outcome and exit code in trace metadata.
pub fn set_outcome(outcome: &'static str, exit_code: i32) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        inner::with_state_always(|st| {
            st.outcome = outcome;
            st.exit_code = Some(exit_code);
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (outcome, exit_code);
    }
}

/// Serialize the collected trace and write it to `path`.
pub fn flush_to_file(path: &Path) -> std::io::Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let json = inner::with_state_always(|st| {
            let now = st.anchor.now_us();
            st.end_alloc = Some(inner::sample_alloc());
            inner::push_event(
                st,
                inner::TraceEvent {
                    name: "trace.flush".into(),
                    cat: "trace".into(),
                    ph: 'i',
                    ts_us: now,
                    dur_us: None,
                    tid: TID_MAIN,
                    scope: Some('p'),
                    flow_id: None,
                    bp: None,
                    args: vec![
                        ("state", inner::EventArg::Str("running".into())),
                        ("outcome", inner::EventArg::Str("ok".into())),
                        ("dropped_events", inner::EventArg::U64(st.dropped_events)),
                        ("dropped_vm_spans", inner::EventArg::U64(st.dropped_vm_spans)),
                        (
                            "post_flush_teardown",
                            inner::EventArg::Str("unobserved".into()),
                        ),
                    ],
                },
            );
            inner::serialize(st)
        });
        ENABLED.store(false, Ordering::Relaxed);
        let Some(json) = json else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        std::fs::write(path, json)
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = path;
        Ok(())
    }
}

/// Serialize the collected trace to a JSON string (used in tests).
pub fn to_json_string() -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        inner::with_state_always(|st| inner::serialize(st))
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

/// Record a completed span `[t0_us, t1_us]` directly (used by lap timers).
pub fn record_span(
    tid: u32,
    name: &str,
    cat: &str,
    t0_us: f64,
    t1_us: f64,
    state: &'static str,
    outcome: &'static str,
    count: Option<u64>,
) {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_enabled() {
            return;
        }
        inner::with_state(|st| {
            let mut args = vec![
                ("phase", inner::EventArg::Str(name.into())),
                ("state", inner::EventArg::Str(state.into())),
                ("outcome", inner::EventArg::Str(outcome.into())),
            ];
            if let Some(c) = count {
                args.push(("count", inner::EventArg::U64(c)));
            }
            inner::push_event(
                st,
                inner::TraceEvent {
                    name: name.to_string(),
                    cat: cat.to_string(),
                    ph: 'X',
                    ts_us: t0_us,
                    dur_us: Some((t1_us - t0_us).max(0.0)),
                    tid,
                    scope: None,
                    flow_id: None,
                    bp: None,
                    args,
                },
            );
        });
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (tid, name, cat, t0_us, t1_us, state, outcome, count);
    }
}

/// RAII duration span guard. Zero cost when [`is_enabled`] is `false`.
pub struct SpanGuard {
    #[cfg(not(target_arch = "wasm32"))]
    active: Option<ActiveSpan>,
}

#[cfg(not(target_arch = "wasm32"))]
struct ActiveSpan {
    name: String,
    cat: &'static str,
    tid: u32,
    t0_us: f64,
    alloc0: inner::AllocSnap,
    state: &'static str,
    outcome: &'static str,
    error_kind: Option<&'static str>,
    rev_id: Option<String>,
    dep_ids: Vec<String>,
    flow_id: Option<u64>,
    count: Option<u64>,
}

/// Open a duration span on [`TID_MAIN`].
#[inline]
pub fn span(name: impl Into<String>, cat: &'static str) -> SpanGuard {
    span_on(TID_MAIN, name, cat)
}

/// Open a duration span on a specific thread lane.
#[inline]
pub fn span_on(tid: u32, name: impl Into<String>, cat: &'static str) -> SpanGuard {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if !is_enabled() {
            return SpanGuard { active: None };
        }
        let t0_us = inner::now_us();
        let alloc0 = inner::sample_alloc();
        SpanGuard {
            active: Some(ActiveSpan {
                name: name.into(),
                cat,
                tid,
                t0_us,
                alloc0,
                state: "running",
                outcome: "ok",
                error_kind: None,
                rev_id: None,
                dep_ids: Vec::new(),
                flow_id: None,
                count: None,
            }),
        }
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (tid, name, cat);
        SpanGuard {}
    }
}

impl SpanGuard {
    pub fn set_state(&mut self, state: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.as_mut() {
            a.state = state;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = state;
    }

    pub fn set_outcome(&mut self, outcome: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.as_mut() {
            a.outcome = outcome;
        }
        #[cfg(target_arch = "wasm32")]
        let _ = outcome;
    }

    pub fn set_error_kind(&mut self, kind: &'static str) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.as_mut() {
            a.outcome = "err";
            a.error_kind = Some(kind);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = kind;
    }

    pub fn set_rev(&mut self, rev_id: impl Into<String>) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.as_mut() {
            a.rev_id = Some(rev_id.into());
        }
        #[cfg(target_arch = "wasm32")]
        let _ = rev_id;
    }

    pub fn add_dep(&mut self, dep_id: impl Into<String>) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.as_mut() {
            a.dep_ids.push(dep_id.into());
        }
        #[cfg(target_arch = "wasm32")]
        let _ = dep_id;
    }

    pub fn set_flow(&mut self, flow_id: u64) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.as_mut() {
            a.flow_id = Some(flow_id);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = flow_id;
    }

    pub fn set_count(&mut self, count: u64) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.as_mut() {
            a.count = Some(count);
        }
        #[cfg(target_arch = "wasm32")]
        let _ = count;
    }
}

impl Drop for SpanGuard {
    fn drop(&mut self) {
        #[cfg(not(target_arch = "wasm32"))]
        if let Some(a) = self.active.take() {
            let outcome = if std::thread::panicking() {
                "err"
            } else {
                a.outcome
            };
            let alloc1 = inner::sample_alloc();
            inner::with_state(|st| {
                let t1_us = st.anchor.now_us();
                let mut args = vec![
                    ("phase", inner::EventArg::Str(a.name.clone())),
                    ("state", inner::EventArg::Str(a.state.into())),
                    ("outcome", inner::EventArg::Str(outcome.into())),
                ];
                if let Some(ek) = a.error_kind {
                    args.push(("error_kind", inner::EventArg::Str(ek.into())));
                }
                if let Some(rev) = a.rev_id {
                    args.push(("rev_id", inner::EventArg::Str(rev)));
                }
                if !a.dep_ids.is_empty() {
                    args.push(("dep_ids", inner::EventArg::StrList(a.dep_ids)));
                }
                if let Some(fid) = a.flow_id {
                    args.push(("flow_id", inner::EventArg::U64(fid)));
                }
                if let Some(c) = a.count {
                    args.push(("count", inner::EventArg::U64(c)));
                }
                inner::push_alloc_args(&mut args, &a.alloc0, &alloc1, true);
                inner::push_event(
                    st,
                    inner::TraceEvent {
                        name: a.name,
                        cat: a.cat.into(),
                        ph: 'X',
                        ts_us: a.t0_us,
                        dur_us: Some((t1_us - a.t0_us).max(0.0)),
                        tid: a.tid,
                        scope: None,
                        flow_id: None,
                        bp: None,
                        args,
                    },
                );
            });
        }
    }
}

/// Phase lap helper matching existing `lap("phase")` call sites.
/// Preserves stderr timing when `timing` is true and records Chrome Trace
/// spans (with allocation deltas) when [`is_enabled`] is true. Zero cost when
/// both are off.
pub struct LapTimer {
    #[cfg(not(target_arch = "wasm32"))]
    prefix: &'static str,
    #[cfg(not(target_arch = "wasm32"))]
    cat: &'static str,
    #[cfg(not(target_arch = "wasm32"))]
    timing_prev: Option<std::time::Instant>,
    #[cfg(not(target_arch = "wasm32"))]
    trace_prev: Option<(f64, inner::AllocSnap)>,
}

impl LapTimer {
    #[inline]
    pub fn new(prefix: &'static str, cat: &'static str, timing: bool) -> Self {
        #[cfg(not(target_arch = "wasm32"))]
        {
            Self {
                prefix,
                cat,
                timing_prev: timing.then(std::time::Instant::now),
                trace_prev: if is_enabled() {
                    Some((inner::now_us(), inner::sample_rusage_only()))
                } else {
                    None
                },
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = (prefix, cat, timing);
            Self {}
        }
    }

    #[inline]
    pub fn lap(&mut self, step: &str) {
        #[cfg(not(target_arch = "wasm32"))]
        {
            if let Some(prev) = self.timing_prev {
                let now = std::time::Instant::now();
                eprintln!("{} {step}: {:?}", self.prefix, now - prev);
                self.timing_prev = Some(now);
            }
            if let Some((t0, a0)) = self.trace_prev.take() {
                let a1 = inner::sample_rusage_only();
                let t1 = inner::now_us();
                inner::with_state(|st| {
                    let mut args = vec![
                        ("phase", inner::EventArg::Str(format!("{}.{step}", self.cat))),
                        ("state", inner::EventArg::Str("running".into())),
                        ("outcome", inner::EventArg::Str("ok".into())),
                    ];
                    inner::push_alloc_args(&mut args, &a0, &a1, false);
                    inner::push_event(
                        st,
                        inner::TraceEvent {
                            name: format!("{}.{step}", self.cat),
                            cat: self.cat.into(),
                            ph: 'X',
                            ts_us: t0,
                            dur_us: Some((t1 - t0).max(0.0)),
                            tid: TID_MAIN,
                            scope: None,
                            flow_id: None,
                            bp: None,
                            args,
                        },
                    );
                });
                self.trace_prev = Some((t1, a1));
            }
        }
        #[cfg(target_arch = "wasm32")]
        {
            let _ = step;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn json_escape_handles_control_chars_and_quotes() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let mut out = String::new();
            inner::json_escape(&mut out, "a\"b\\c\n\t\x07");
            assert_eq!(out, "\"a\\\"b\\\\c\\n\\t\\u0007\"");
        }
    }

    #[test]
    fn fnv1a64_is_stable() {
        assert_eq!(hash_tag(b""), "fnv1a64:cbf29ce484222325");
        assert_ne!(fnv1a64(b"a"), fnv1a64(b"b"));
    }

    #[cfg(not(target_arch = "wasm32"))]
    static TRACE_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    #[cfg(not(target_arch = "wasm32"))]
    struct TraceTestGuard<'a> {
        _lock: std::sync::MutexGuard<'a, ()>,
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl<'a> TraceTestGuard<'a> {
        fn acquire() -> Self {
            let guard = TRACE_TEST_LOCK
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner());
            disable();
            Self { _lock: guard }
        }
    }

    #[cfg(not(target_arch = "wasm32"))]
    impl Drop for TraceTestGuard<'_> {
        fn drop(&mut self) {
            disable();
        }
    }

    #[test]
    fn flow_end_sets_enclosing_binding_point() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _guard = TraceTestGuard::acquire();
            init("lina-trace-test");
            let fid = next_flow_id();
            flow_start_at(TID_MAIN, "cli->eval", fid, "flow", 10.0);
            flow_end_at(TID_EVAL, "cli->eval", fid, "flow", 20.0);
            let raw = to_json_string().expect("trace json");
            disable();
            assert!(raw.contains("\"bp\":\"e\""), "missing bp:e in flow_end: {raw}");
        }
    }

    #[test]
    fn bounded_cap_counts_drops_and_preserves_metadata() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let _guard = TraceTestGuard::acquire();
            for _ in 0..3 {
                init("lina-trace-test");
                for i in 0..(EVENT_CAP + 5) {
                    mark(TID_MAIN, "tick", "test", "running", "ok", None);
                    let _ = i;
                }
                let raw = to_json_string().expect("trace json");
                disable();
                assert!(raw.contains("\"schema\":\"lina-memex-trace/v1\""));
                assert!(
                    raw.contains("\"dropped_events\":9"),
                    "expected 9 drops (4 meta + EVENT_CAP+5 - EVENT_CAP): {}",
                    &raw[raw.len().saturating_sub(400)..]
                );
                assert!(raw.contains("\"epoch_origin\":\"recorder_init\""));
            }
        }
    }

    #[test]
    fn recorder_tests_isolate_across_parallel_threads() {
        #[cfg(not(target_arch = "wasm32"))]
        {
            let handles: Vec<_> = (0..4)
                .map(|idx| {
                    std::thread::spawn(move || {
                        for _ in 0..2 {
                            let _guard = TraceTestGuard::acquire();
                            init("lina-trace-parallel");
                            if idx % 2 == 0 {
                                let fid = next_flow_id();
                                flow_start_at(TID_MAIN, "cli->eval", fid, "flow", 1.0);
                                flow_end_at(TID_EVAL, "cli->eval", fid, "flow", 2.0);
                                let raw = to_json_string().expect("trace json");
                                assert!(raw.contains("\"bp\":\"e\""));
                                assert!(raw.contains("\"dropped_events\":0"));
                            } else {
                                for _ in 0..(EVENT_CAP + 2) {
                                    mark(TID_MAIN, "tick", "test", "running", "ok", None);
                                }
                                let raw = to_json_string().expect("trace json");
                                assert!(
                                    raw.contains("\"dropped_events\":6"),
                                    "expected 6 drops: {}",
                                    &raw[raw.len().saturating_sub(400)..]
                                );
                            }
                        }
                    })
                })
                .collect();
            for h in handles {
                h.join().expect("thread panicked");
            }
        }
    }
}
