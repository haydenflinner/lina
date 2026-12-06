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
    sync::mpsc::{Receiver, Sender, channel},
    thread::JoinHandle,
    time::{Duration, Instant},
};

use vm::tier::{CompileCompletion, CompileRequest, CompileSink};

/// A single background cranelift compiler behind two channels. Dropping the
/// sink closes the request channel; the worker finishes work already accepted
/// and then exits.
pub struct CompileThread {
    requests: Option<Sender<CompileRequest>>,
    completions: Receiver<CompileCompletion>,
    local: VecDeque<CompileCompletion>,
    worker: Option<JoinHandle<()>>,
}

impl CompileThread {
    pub fn new() -> Self {
        let (request_tx, request_rx) = channel::<CompileRequest>();
        let (completion_tx, completions) = channel::<CompileCompletion>();
        let worker = std::thread::Builder::new()
            .name("mimas-tier-compile".into())
            .spawn(move || {
                let mut compiler = crate::Compiler::new();
                while let Ok(request) = request_rx.recv() {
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
            worker: Some(worker),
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
        // Close the request side before joining. The worker owns every
        // cranelift compile still in progress and drops completed modules
        // whose completions could not be sent.
        drop(self.requests.take());
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}
