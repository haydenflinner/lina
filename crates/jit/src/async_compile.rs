//! Native compile-thread mechanism for the VM's async-compile protocol.
//!
//! One thread is the right default shape: cranelift compiles in the tiering
//! lane are small and serial in practice, so a queue plus one worker avoids
//! both unbounded threads and a shared-memory compile pool. The boundary is
//! deliberately narrow — [`CompileRequest`] in, [`CompileCompletion`] out.
//! Every cranelift object is constructed, used and frozen on the worker; no
//! VM state or compile-time object is shared with it.

use std::{
    collections::VecDeque,
    sync::{
        Arc, Condvar, Mutex,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, Sender, channel},
    },
    time::{Duration, Instant},
};

use vm::tier::{CompileCompletion, CompileRequest, CompileSink};

/// A single background cranelift compiler behind two channels. Dropping the
/// sink is nonblocking: it closes the request channel and asks the worker to
/// abandon queued work. Cranelift itself cannot be cancelled mid-compile, so
/// at most the compile already in progress finishes detached and is dropped.
/// That keeps even VM teardown on the interpreter-floor side of the protocol.
pub struct CompileThread {
    requests: Option<Sender<CompileRequest>>,
    completions: Receiver<CompileCompletion>,
    local: VecDeque<CompileCompletion>,
    shutdown: Arc<AtomicBool>,
    /// Requests sent to the worker whose completion has not come back.
    in_flight: usize,
    gate: Option<CompileGate>,
}

/// Decides when a gated [`CompileThread`] worker may start each compile.
/// The worker takes one permit per request and waits while there is none,
/// so a test can hold a compile until after a chosen point of the run.
#[derive(Clone, Default)]
pub struct CompileGate(Arc<(Mutex<GateState>, Condvar)>);

#[derive(Default)]
struct GateState {
    permits: u64,
    closed: bool,
    /// The worker holds a request and waits for a permit.
    parked: bool,
}

impl CompileGate {
    /// Lets the worker start `n` more compiles.
    pub fn open(&self, n: u64) {
        let (state, wake) = &*self.0;
        state.lock().unwrap().permits += n;
        wake.notify_all();
    }

    /// Blocks until the worker holds a request it may not start. From then
    /// on, nothing that request compiles can come back before the next
    /// [`CompileGate::open`].
    pub fn wait_parked(&self) {
        let (state, wake) = &*self.0;
        let mut s = state.lock().unwrap();
        while !s.parked {
            s = wake.wait(s).unwrap();
        }
    }

    /// Wakes a waiting worker for good; it then exits.
    fn close(&self) {
        let (state, wake) = &*self.0;
        state.lock().unwrap().closed = true;
        wake.notify_all();
    }

    /// Waits for a permit and takes it. False when the gate closed first.
    fn take(&self) -> bool {
        let (state, wake) = &*self.0;
        let mut s = state.lock().unwrap();
        while s.permits == 0 && !s.closed {
            s.parked = true;
            wake.notify_all();
            s = wake.wait(s).unwrap();
        }
        s.parked = false;
        if s.closed {
            return false;
        }
        s.permits -= 1;
        true
    }
}

impl CompileThread {
    pub fn new() -> Self {
        Self::spawn(None)
    }

    /// A compile thread whose worker starts a compile only for a permit of
    /// the returned gate. It starts with no permits.
    pub fn gated() -> (Self, CompileGate) {
        let gate = CompileGate::default();
        (Self::spawn(Some(gate.clone())), gate)
    }

    /// A compile thread whose worker is already gone. Every request comes
    /// back as a compile failure, which is the floor a dead worker must
    /// keep: the bodies stay interpreted.
    pub fn stopped() -> Self {
        let (requests, request_rx) = channel::<CompileRequest>();
        drop(request_rx);
        let (_completion_tx, completions) = channel::<CompileCompletion>();
        CompileThread {
            requests: Some(requests),
            completions,
            local: VecDeque::new(),
            shutdown: Arc::new(AtomicBool::new(true)),
            in_flight: 0,
            gate: None,
        }
    }

    /// Blocks until the worker sends back one more completion and keeps it
    /// for the next [`CompileSink::drain`]. False, at once, when no request
    /// is in flight or the worker is gone. With this, a test runs a VM to a
    /// pause, waits for its compiles and resumes, so what installs does not
    /// hang on how fast the worker was.
    pub fn wait_completion(&mut self) -> bool {
        if self.in_flight == 0 {
            return false;
        }
        match self.completions.recv() {
            Ok(completion) => {
                self.in_flight -= 1;
                self.local.push_back(completion);
                true
            }
            Err(_) => false,
        }
    }

    fn spawn(gate: Option<CompileGate>) -> Self {
        let worker_gate = gate.clone();
        let (request_tx, request_rx) = channel::<CompileRequest>();
        let (completion_tx, completions) = channel::<CompileCompletion>();
        let shutdown = Arc::new(AtomicBool::new(false));
        let worker_shutdown = shutdown.clone();
        let _worker = std::thread::Builder::new()
            .name("mimas-tier-compile".into())
            .spawn(move || {
                let mut compiler = crate::Compiler::new();
                while let Ok(request) = request_rx.recv() {
                    if worker_shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    if let Some(gate) = &worker_gate {
                        if !gate.take() {
                            break;
                        }
                    }
                    let t0 = Instant::now();
                    let results = vm::tier::Compiler::compile_chunks(
                        &mut compiler,
                        &request.input.chunks,
                        &request.input.bytes,
                        &request.bodies,
                        // The async protocol carries no raw installed-body
                        // table. Cranelift reads the live table through
                        // BodyEnv; zero entries remain the correct fallback.
                        &[],
                        &request.knobs,
                    );
                    let compile_time = t0.elapsed();
                    if worker_shutdown.load(Ordering::Relaxed) {
                        break;
                    }
                    if completion_tx
                        .send(CompileCompletion {
                            epoch: request.epoch,
                            id: request.id,
                            results,
                            compile_time,
                        })
                        .is_err()
                    {
                        // The owning VM is gone. Later requests cannot be
                        // useful either, so the worker exits rather than
                        // burning compiles nobody will install.
                        break;
                    }
                }
            })
            .expect("spawn mimas tier compile thread");
        CompileThread {
            requests: Some(request_tx),
            completions,
            local: VecDeque::new(),
            shutdown,
            in_flight: 0,
            gate,
        }
    }
}

impl Default for CompileThread {
    fn default() -> Self {
        Self::new()
    }
}

impl CompileSink for CompileThread {
    fn submit(&mut self, request: CompileRequest) {
        let Some(tx) = &self.requests else {
            return;
        };
        match tx.send(request) {
            Ok(()) => self.in_flight += 1,
            Err(err) => {
                // A dead worker must not wedge bodies in `Compiling` forever.
                // Return compile failures through the same protocol; the bodies
                // simply stay interpreted, which is the designed floor.
                let request = err.0;
                self.local.push_back(CompileCompletion {
                    epoch: request.epoch,
                    id: request.id,
                    results: request
                        .bodies
                        .iter()
                        .map(|_| Err("mimas compile thread stopped".to_string()))
                        .collect(),
                    compile_time: Duration::ZERO,
                });
            }
        }
    }

    fn drain(&mut self) -> Vec<CompileCompletion> {
        let mut out: Vec<_> = self.local.drain(..).collect();
        while let Ok(completion) = self.completions.try_recv() {
            self.in_flight -= 1;
            out.push(completion);
        }
        out
    }
}

impl Drop for CompileThread {
    fn drop(&mut self) {
        // Do not join: joining would reintroduce compile latency at VM
        // teardown. Closing the channel plus the shutdown word bounds the
        // detached tail to the compile already inside cranelift.
        self.shutdown.store(true, Ordering::Relaxed);
        if let Some(gate) = &self.gate {
            gate.close();
        }
        drop(self.requests.take());
    }
}
