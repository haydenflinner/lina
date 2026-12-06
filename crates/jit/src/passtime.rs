//! Fine-grained cranelift pass timing for tier-compiler measurements.
//!
//! Cranelift's built-in display rounds to milliseconds, which hides the
//! shape of the small bodies this compiler emits. This profiler keeps the
//! same parent/child accounting with nanosecond durations. It is measurement
//! infrastructure: compilation installs it only for pass-timing measurement
//! processes, and the caller decides whether to print the result.

use cranelift_codegen::timing::{NUM_PASSES, Pass, Profiler, set_thread_profiler};
use std::{
    any::Any,
    cell::Cell,
    sync::{Arc, Mutex},
    time::{Duration, Instant},
};

thread_local! {
    static CURRENT_PASS: Cell<Pass> = const { Cell::new(Pass::None) };
}

#[derive(Clone, Default)]
pub struct PassTimes {
    total: Vec<Duration>,
    child: Vec<Duration>,
}

impl PassTimes {
    fn new() -> Self {
        PassTimes {
            total: vec![Duration::ZERO; NUM_PASSES],
            child: vec![Duration::ZERO; NUM_PASSES],
        }
    }

    pub fn total(&self, pass: Pass) -> Duration {
        self.total.get(pass as usize).copied().unwrap_or_default()
    }

    pub fn self_time(&self, pass: Pass) -> Duration {
        self.total(pass).saturating_sub(
            self.child.get(pass as usize).copied().unwrap_or_default(),
        )
    }

    pub fn line(&self) -> String {
        let mut parts = Vec::new();
        for pass in [
            Pass::compile,
            Pass::verifier,
            Pass::flowgraph,
            Pass::domtree,
            Pass::loop_analysis,
            Pass::egraph,
            Pass::vcode_lower,
            Pass::regalloc,
            Pass::vcode_emit,
            Pass::vcode_emit_finish,
        ] {
            let name = format!("{pass:?}");
            parts.push(format!(
                "{name}_ms={:.3}",
                self.self_time(pass).as_secs_f64() * 1000.0
            ));
        }
        parts.join(" ")
    }
}

struct BatchProfiler {
    times: Arc<Mutex<PassTimes>>,
}

struct Token {
    start: Instant,
    pass: Pass,
    prev: Pass,
    times: Arc<Mutex<PassTimes>>,
}

impl Profiler for BatchProfiler {
    fn start_pass(&self, pass: Pass) -> Box<dyn Any> {
        let prev = CURRENT_PASS.with(|current| current.replace(pass));
        Box::new(Token {
            start: Instant::now(),
            pass,
            prev,
            times: self.times.clone(),
        })
    }
}

impl Drop for Token {
    fn drop(&mut self) {
        let elapsed = self.start.elapsed();
        let old = CURRENT_PASS.with(|current| current.replace(self.prev));
        debug_assert_eq!(old, self.pass, "cranelift timing token out of order");
        let mut times = self.times.lock().expect("pass timing lock");
        if let Some(total) = times.total.get_mut(self.pass as usize) {
            *total += elapsed;
        }
        if let Some(child) = times.child.get_mut(self.prev as usize) {
            *child += elapsed;
        }
    }
}

/// Run `f` with the batch profiler installed, returning its result and the
/// accumulated pass times. `compile` remains the umbrella pass; leaf lines
/// are self times after the same child subtraction as cranelift's profiler.
pub fn measure<T>(f: impl FnOnce() -> T) -> (T, PassTimes) {
    let times = Arc::new(Mutex::new(PassTimes::new()));
    let profiler = Box::new(BatchProfiler {
        times: times.clone(),
    });
    let old = set_thread_profiler(profiler);
    let result = f();
    let _ = set_thread_profiler(old);
    let times = Arc::try_unwrap(times)
        .unwrap_or_else(|_| panic!("pass timing token outlived compile batch"))
        .into_inner()
        .expect("pass timing lock");
    (result, times)
}
