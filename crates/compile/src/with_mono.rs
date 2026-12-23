//! Static `with` monomorphization (r[impl lina.fx.mono]).
//!
//! A pact effect is passed as a hidden handler parameter (`__fx_Fs`, see
//! `parse::pact_fx`). A handler parameter is generic, so a call through it
//! is an `Inst::CallPact`: a vtable lookup on the handler's runtime type.
//! Inside `with Fs = MemFs::new() { … }` that type is known statically.
//!
//! This pass runs once over the lowered IR, before codegen, so every
//! backend that reads the compiled `Program` (VM, JIT, plgen, bcgen) gets
//! its result. Each body is walked with what it knows about its handler
//! locals:
//!
//! - a handler local whose solved type is one struct (`let __fx_Fs =
//!   MemFs::new()`), or a handler parameter of a specialized clone;
//! - a `CallPact` whose receiver is such a local becomes a `CallDirect` on
//!   the impl body the vtable holds for that struct;
//! - a `CallDirect` that passes such a local into a callee's handler
//!   parameter is pointed at a clone of the callee specialized for that
//!   struct, made once per `(callee, handler types)` and walked in turn.
//!
//! The result is observably the same program: the vtable would pick the
//! same body at run time. `LINA_WITH_MONO=0` turns the pass off, so a test
//! can compare the two; [`with_mono_mode`] does the same for one thread.

use std::collections::HashMap;

use solve::components::{AdtId, Ty};

use crate::{BodyId, Inst, InstId, Ir, Local, PactTarget, PactVtable};

/// The prefix of every handler local the parser makes.
const EVIDENCE: &str = "__fx_";

/// What the pass did, for tests and `LINA_COMPILE_TIMING`.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct MonoReport {
    /// `(original, specialized clone)` for each clone made.
    pub clones: Vec<(BodyId, BodyId)>,
    /// `CallPact`s rewritten to `CallDirect`.
    pub direct: usize,
}

thread_local! {
    /// A mode [`with_mono_mode`] set for this thread, over the env.
    static MODE: std::cell::Cell<Option<bool>> = const { std::cell::Cell::new(None) };
}

/// Whether the pass runs: the mode [`with_mono_mode`] set on this thread,
/// else on unless `LINA_WITH_MONO=0`.
pub fn enabled() -> bool {
    MODE.get()
        .unwrap_or_else(|| !matches!(std::env::var("LINA_WITH_MONO"), Ok(v) if v == "0"))
}

/// Runs `f` with the pass on or off for compiles on this thread, whatever
/// `LINA_WITH_MONO` says, and puts the earlier mode back after (also on a
/// panic). A test compiles both modes in one process this way, with no
/// change to the process env that other test threads read.
pub fn with_mono_mode<R>(on: bool, f: impl FnOnce() -> R) -> R {
    struct Restore(Option<bool>);
    impl Drop for Restore {
        fn drop(&mut self) {
            MODE.set(self.0);
        }
    }
    let _restore = Restore(MODE.replace(Some(on)));
    f()
}

/// Handler locals with a known struct type, by local.
type Fixed = HashMap<Local, AdtId>;

/// A clone's identity: the callee and, per specialized parameter
/// position, the struct's index.
type Key = (BodyId, Vec<(usize, usize)>);

fn is_evidence(ir: &Ir, body: BodyId, local: Local) -> bool {
    match ir.bodies[body].locals.get(local) {
        Some(dec) => ir.resolutions.decs[*dec].name.starts_with(EVIDENCE),
        None => false,
    }
}

/// The struct a handler local holds, when it is known statically.
fn known(ir: &Ir, body: BodyId, local: Local, fixed: &Fixed) -> Option<AdtId> {
    if !is_evidence(ir, body, local) {
        return None;
    }
    if let Some(adt) = fixed.get(&local) {
        return Some(*adt);
    }
    let dec = *ir.bodies[body].locals.get(local)?;
    match &ir.resolutions.decs[dec].ty {
        // one dispatch id: a struct, not an enum whose variants dispatch apart
        Ty::Adt(adt, _) if ir.resolutions.adts[*adt].dispatch_ids.len() == 1 => Some(*adt),
        _ => None,
    }
}

/// The handler local an instruction reads, if it is a plain local read.
fn read_local(ir: &Ir, body: BodyId, inst: InstId) -> Option<Local> {
    match ir.bodies[body].instructions.get(inst)? {
        Inst::GetLocal(local) => Some(*local),
        _ => None,
    }
}

/// The impl body a vtable slot holds for one struct.
fn target(ir: &Ir, vtables: &[PactVtable], table: u32, adt: AdtId) -> Option<BodyId> {
    let did = *ir.resolutions.adts[adt].dispatch_ids.first()?;
    match vtables.get(table as usize)?.adts.get(did.index())? {
        Some(PactTarget::Body(body)) => Some(*body),
        _ => None,
    }
}

/// Runs the pass over every body of `ir`.
///
/// The pass runs once per `Ir`: the clones it made stay in `ir.bodies` and
/// the calls already point at them, so a second compile of the same `Ir`
/// gets the first report back and adds nothing.
pub fn specialize_with(ir: &mut Ir) -> MonoReport {
    if ir.mono.is_none() && !enabled() {
        return MonoReport::default();
    }
    specialize(ir)
}

/// [`specialize_with`] whatever `LINA_WITH_MONO` says: the pass's own
/// tests run it this way, so they hold in both modes of the lanes.
pub(crate) fn specialize(ir: &mut Ir) -> MonoReport {
    if let Some(done) = &ir.mono {
        return done.clone();
    }
    let mut report = MonoReport::default();
    let vtables = ir.build_pact_vtables();
    let mut memo: HashMap<Key, BodyId> = HashMap::new();
    let mut queue: Vec<(BodyId, Fixed)> =
        ir.bodies.iter().map(|(id, _)| (id, Fixed::new())).collect();
    while let Some((bid, fixed)) = queue.pop() {
        let mut edits: Vec<(InstId, Inst)> = vec![];
        let mut wanted: Vec<(InstId, Key, Vec<InstId>)> = vec![];
        for (iid, inst) in ir.bodies[bid].instructions.iter() {
            match inst {
                Inst::CallPact { table, recv, args } => {
                    let Some(local) = read_local(ir, bid, *recv) else {
                        continue;
                    };
                    let Some(adt) = known(ir, bid, local, &fixed) else {
                        continue;
                    };
                    if let Some(body) = target(ir, &vtables, *table, adt) {
                        edits.push((
                            iid,
                            Inst::CallDirect {
                                body,
                                args: args.clone(),
                            },
                        ));
                    }
                }
                Inst::CallDirect { body: callee, args } => {
                    let params = &ir.bodies[*callee].params;
                    if params.len() != args.len() {
                        continue;
                    }
                    let mut spec = vec![];
                    for (k, arg) in args.iter().enumerate() {
                        let Some(local) = read_local(ir, bid, *arg) else {
                            continue;
                        };
                        let Some(adt) = known(ir, bid, local, &fixed) else {
                            continue;
                        };
                        if is_evidence(ir, *callee, params[k]) {
                            spec.push((k, adt.index()));
                        }
                    }
                    if !spec.is_empty() {
                        wanted.push((iid, (*callee, spec), args.clone()));
                    }
                }
                _ => {}
            }
        }
        report.direct += edits.len();
        for (iid, key, args) in wanted {
            let clone = match memo.get(&key) {
                Some(clone) => *clone,
                None => {
                    let (callee, spec) = &key;
                    let copy = ir.bodies[*callee].clone();
                    let mut pinned = Fixed::new();
                    for (k, adt) in spec {
                        pinned.insert(copy.params[*k], AdtId::from(*adt as u32));
                    }
                    let clone = ir.bodies.push(copy);
                    memo.insert(key.clone(), clone);
                    report.clones.push((*callee, clone));
                    queue.push((clone, pinned));
                    clone
                }
            };
            edits.push((iid, Inst::CallDirect { body: clone, args }));
        }
        let body = &mut ir.bodies[bid];
        for (iid, inst) in edits {
            body.instructions[iid] = inst;
        }
    }
    ir.mono = Some(report.clone());
    report
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_switch_reads_lina_with_mono() {
        // the variable is unset in the test harness: the pass runs
        if std::env::var_os("LINA_WITH_MONO").is_none() {
            assert!(enabled());
        }
    }

    #[test]
    fn a_thread_mode_wins_over_the_env_and_comes_back() {
        let env = enabled();
        with_mono_mode(!env, || {
            assert_eq!(enabled(), !env);
            with_mono_mode(env, || assert_eq!(enabled(), env));
            assert_eq!(enabled(), !env);
        });
        assert_eq!(enabled(), env);
        let other = std::thread::spawn(move || with_mono_mode(!env, enabled));
        assert_eq!(other.join().unwrap(), !env);
        assert_eq!(enabled(), env, "another thread's mode leaked here");
        let _ = std::panic::catch_unwind(|| with_mono_mode(!env, || panic!("inside the mode")));
        assert_eq!(enabled(), env, "a panic kept the mode");
    }
}
