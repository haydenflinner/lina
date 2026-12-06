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
        Arc,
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
}

impl CompileThread {
    pub fn new() -> Self {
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
        if let Err(err) = tx.send(request) {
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

    fn drain(&mut self) -> Vec<CompileCompletion> {
        let mut out: Vec<_> = self.local.drain(..).collect();
        while let Ok(completion) = self.completions.try_recv() {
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
        drop(self.requests.take());
    }
}
