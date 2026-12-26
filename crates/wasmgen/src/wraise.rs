//! Where a raise travels in a body, for the wasm lane.
//!
//! A `raise` writes the raise record and returns a zero
//! ([`crate::RAISED_NONE`]). The caller takes the record at the call site
//! and keeps it next to the call's value as a (class, payload) pair, the
//! value's shadow. The shadow goes where the value goes: into locals,
//! through phis, to a `return` (which raises it again) or to a check
//! (`is_raised`, `unwrap_raised`, `unwrap`) or to an f-string, which
//! prints it as the interpreter does (`<raised "big">`). So a raised value
//! that a body stores and does not return is dropped with the value, as
//! the interpreter drops it.
//!
//! The lowering of `?`, `catch` and `!` reads the raw value only on the
//! path where the check found no raise. So a checked value's other uses
//! carry no raise, and its shadow stops at the check.

use std::collections::{HashMap, HashSet};

use compile::{Body as IrBody, FormatPart, Inst, InstId, Ir};

use crate::Bail;

/// Whether a call of a body can give back a raise.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub(crate) enum Raisy {
    /// The body has no `raise` and returns no value that can be raised.
    No,
    /// The body returns the result of a closure or pact call, whose
    /// callee the emit does not know.
    Unknown,
    /// The body raises, or returns the result of a body that does.
    Known,
}

/// How a call site of a body takes the callee's raise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CallRaise {
    /// The callee cannot raise: a plain call.
    Plain,
    /// The result is checked or carried: keep the raise as the call's
    /// shadow.
    Snapshot,
    /// Nothing reads the result: drop a raise, as the interpreter does.
    Dropped,
    /// A closure or pact call whose result goes where no shadow can
    /// follow (an argument or a field). The call runs with no catcher,
    /// so a raise traps with the record set.
    NoCatcher,
}

/// The raise flow of one body.
pub(crate) struct RaiseFlow {
    /// Operands of `is_raised`, `unwrap_raised` and `unwrap`.
    pub checked: HashSet<u32>,
    pub calls: HashMap<u32, CallRaise>,
    /// Values with a shadow that do not stop at a check: carried calls,
    /// reads of carried locals and carried phis.
    pub carried: HashSet<u32>,
    /// Locals that hold a shadow, sorted.
    pub locals: Vec<u32>,
    /// Values that can hold a raised or null word, as a native returns it
    /// (sign bit set, or 0). A check of any other value finds no raise:
    /// the bits of a negative float or int are not a raise.
    pub words: HashSet<u32>,
}

impl RaiseFlow {
    /// `v` brings a shadow along: it is carried and no check stops it.
    pub fn flows(&self, v: InstId) -> bool {
        let ix = v.index() as u32;
        self.carried.contains(&ix) && !self.checked.contains(&ix)
    }
}

/// Every value operand of `inst`. `Phi` and `SetLocal` are value flow, and
/// the caller reads them on their own.
pub(crate) fn operands(inst: &Inst) -> Vec<InstId> {
    match inst {
        Inst::Constant(_)
        | Inst::NewArray
        | Inst::NewDict
        | Inst::Panic
        | Inst::RefBody(_)
        | Inst::GetLocal(_)
        | Inst::GetEntry(_)
        | Inst::Jump { .. }
        | Inst::Phi(_)
        | Inst::TraceEdge { .. }
        | Inst::EnterRegion
        | Inst::ExitRegion => vec![],
        Inst::SetLocal(_, v) | Inst::SetEntry(_, v) | Inst::Return(v) => vec![*v],
        Inst::JumpIfFalse { condition, .. } => vec![*condition],
        Inst::Switch { scrut, .. } => vec![*scrut],
        Inst::ForNext { idx, bound, .. } => vec![*idx, *bound],
        Inst::BinOp { left, right, .. } => vec![*left, *right],
        Inst::UnaryOp { right, .. } => vec![*right],
        Inst::SetIndex { set, index, value } => vec![*set, *index, *value],
        Inst::GetIndex { set, index, .. } => vec![*set, *index],
        Inst::GetField { src, .. } => vec![*src],
        Inst::SetField {
            receiver, value, ..
        } => vec![*receiver, *value],
        Inst::Push { array, value } => vec![*array, *value],
        Inst::Insert { dict, value, .. } => vec![*dict, *value],
        Inst::Len(v)
        | Inst::ToFloat(v)
        | Inst::ToInt(v)
        | Inst::Sqrt(v)
        | Inst::Unwrap(v)
        | Inst::UnwrapUnit(v)
        | Inst::Raise(v)
        | Inst::IsRaised(v)
        | Inst::UnwrapRaised(v)
        | Inst::Shadow { value: v, .. } => vec![*v],
        Inst::In(needle, haystack, _) => vec![*needle, *haystack],
        Inst::Format(parts) => parts
            .iter()
            .filter_map(|p| match p {
                FormatPart::Value(v) => Some(*v),
                FormatPart::Literal(_) => None,
            })
            .collect(),
        Inst::MakeClosure { captures, .. } => captures.clone(),
        Inst::Call { callee, args } => std::iter::once(*callee)
            .chain(args.iter().copied())
            .collect(),
        Inst::CallDirect { args, .. }
        | Inst::CallNative { args, .. }
        | Inst::BulkEval { args, .. } => args.clone(),
        Inst::CallPact { recv, args, .. } => {
            std::iter::once(*recv).chain(args.iter().copied()).collect()
        }
        Inst::NewInstance { fields, .. } => fields.clone(),
        Inst::IsInstance { src, .. } => vec![*src],
    }
}

fn stream(body: &IrBody) -> impl Iterator<Item = InstId> + '_ {
    body.blocks
        .iter()
        .flat_map(|(_, b)| b.stream.iter().copied())
}

fn checked(body: &IrBody) -> HashSet<u32> {
    stream(body)
        .filter_map(|i| match &body.instructions[i] {
            Inst::IsRaised(v) | Inst::UnwrapRaised(v) | Inst::Unwrap(v) => Some(v.index() as u32),
            _ => None,
        })
        .collect()
}

fn callee(inst: &Inst, raisy: &[Raisy]) -> Option<Raisy> {
    match inst {
        Inst::CallDirect { body, .. } => {
            Some(raisy.get(body.index()).copied().unwrap_or(Raisy::Unknown))
        }
        Inst::Call { .. } | Inst::CallPact { .. } => Some(Raisy::Unknown),
        _ => None,
    }
}

/// What each body can give back, over the whole program: a body that
/// raises is [`Raisy::Known`], and so is one that returns (through locals
/// and phis) the unchecked result of a call that can raise.
pub(crate) fn raise_kinds(ir: &Ir) -> Vec<Raisy> {
    let bodies: Vec<&IrBody> = ir.bodies.iter().map(|(_, b)| b).collect();
    let mut kinds: Vec<Raisy> = bodies
        .iter()
        .map(|b| {
            if stream(b).any(|i| matches!(b.instructions[i], Inst::Raise(_))) {
                Raisy::Known
            } else {
                Raisy::No
            }
        })
        .collect();
    let checks: Vec<HashSet<u32>> = bodies.iter().map(|b| checked(b)).collect();
    loop {
        let mut changed = false;
        for (bi, body) in bodies.iter().enumerate() {
            let got = returned(body, &checks[bi], &kinds);
            if got > kinds[bi] {
                kinds[bi] = got;
                changed = true;
            }
        }
        if !changed {
            return kinds;
        }
    }
}

/// The strongest raise a body's returned values can hold.
fn returned(body: &IrBody, checks: &HashSet<u32>, kinds: &[Raisy]) -> Raisy {
    let mut writes: HashMap<u32, Vec<InstId>> = HashMap::new();
    for i in stream(body) {
        if let Inst::SetLocal(l, v) = &body.instructions[i] {
            writes.entry(l.index() as u32).or_default().push(*v);
        }
    }
    let mut work: Vec<InstId> = stream(body)
        .filter_map(|i| match &body.instructions[i] {
            Inst::Return(v) => Some(*v),
            _ => None,
        })
        .collect();
    let mut seen: HashSet<u32> = HashSet::new();
    let mut seen_l: HashSet<u32> = HashSet::new();
    let mut best = Raisy::No;
    while let Some(v) = work.pop() {
        let ix = v.index() as u32;
        if checks.contains(&ix) || !seen.insert(ix) {
            continue;
        }
        let inst = &body.instructions[v];
        if let Some(k) = callee(inst, kinds) {
            best = best.max(k);
            continue;
        }
        match inst {
            Inst::Phi(args) => work.extend(args.iter().map(|(_, a)| *a)),
            Inst::GetLocal(l) => {
                let lx = l.index() as u32;
                if seen_l.insert(lx) {
                    work.extend(writes.get(&lx).into_iter().flatten().copied());
                }
            }
            _ => {}
        }
    }
    best
}

/// The raise flow of `body`. `live` holds the locals the emit keeps. A local that the entry body
/// keeps in memory (`memory_locals`) gets no shadow.
///
/// A value from a [`Raisy::Known`] call that reaches a use other than a
/// local, a phi, a return, a check or an f-string (an argument or a
/// field) is refused: wasm would carry a zero where the interpreter has
/// the raise.
pub(crate) fn raise_flow(
    body: &IrBody,
    raisy: &[Raisy],
    live: &HashSet<u32>,
    memory_locals: &HashSet<u32>,
) -> Result<RaiseFlow, Bail> {
    let checked = checked(body);
    // every value some inst reads; a class need misses a word argument
    let mut read: HashSet<u32> = HashSet::new();
    for i in stream(body) {
        match &body.instructions[i] {
            Inst::Phi(args) => read.extend(args.iter().map(|(_, a)| a.index() as u32)),
            inst => read.extend(operands(inst).iter().map(|o| o.index() as u32)),
        }
    }
    // body calls that are candidates for a carried shadow, with their kind
    let mut cands: HashMap<u32, Raisy> = HashMap::new();
    let mut calls: HashMap<u32, CallRaise> = HashMap::new();
    for i in stream(body) {
        let Some(k) = callee(&body.instructions[i], raisy) else {
            continue;
        };
        let ix = i.index() as u32;
        let how = if checked.contains(&ix) {
            CallRaise::Snapshot
        } else if !read.contains(&ix) {
            CallRaise::Dropped
        } else if k == Raisy::No {
            CallRaise::Plain
        } else {
            cands.insert(ix, k);
            CallRaise::Snapshot
        };
        calls.insert(ix, how);
    }
    loop {
        let (carried, locals, sources) = propagate(body, &cands, &checked);
        // a carried value used anywhere but a flow, a return or a check
        let mut demote: HashSet<u32> = HashSet::new();
        for i in stream(body) {
            let inst = &body.instructions[i];
            // an f-string prints a raise it gets (`format_kept`)
            let flow = matches!(
                inst,
                Inst::Return(_) | Inst::Shadow { .. } | Inst::Format(_)
            ) || matches!(inst, Inst::SetLocal(l, _) if !memory_locals.contains(&(l.index() as u32)));
            if flow {
                continue;
            }
            for o in operands(inst) {
                let ox = o.index() as u32;
                if !carried.contains(&ox) || checked.contains(&ox) {
                    continue;
                }
                for &s in &sources[&ox] {
                    if cands[&s] == Raisy::Known {
                        return Err(format!(
                            "the raise of call {s} reaches {inst:?} (inst {}), where wasm cannot keep it",
                            i.index()
                        ));
                    }
                    demote.insert(s);
                }
            }
        }
        if demote.is_empty() {
            let mut locals: Vec<u32> = locals.into_iter().filter(|l| live.contains(l)).collect();
            locals.sort();
            let words = words(body);
            return Ok(RaiseFlow {
                checked,
                calls,
                carried,
                locals,
                words,
            });
        }
        for s in demote {
            cands.remove(&s);
            calls.insert(s, CallRaise::NoCatcher);
        }
    }
}

type Sources = HashMap<u32, HashSet<u32>>;

/// Carried values and locals from the candidate calls, and for each
/// carried value the calls its shadow can come from.
fn propagate(
    body: &IrBody,
    cands: &HashMap<u32, Raisy>,
    checked: &HashSet<u32>,
) -> (HashSet<u32>, HashSet<u32>, Sources) {
    let mut src: Sources = cands.keys().map(|&c| (c, HashSet::from([c]))).collect();
    let mut lsrc: Sources = HashMap::new();
    loop {
        let mut changed = false;
        let add = |m: &mut Sources, k: u32, from: &HashSet<u32>| {
            let e = m.entry(k).or_default();
            let n = e.len();
            e.extend(from.iter().copied());
            e.len() != n
        };
        for i in stream(body) {
            let ix = i.index() as u32;
            match &body.instructions[i] {
                Inst::SetLocal(l, v) => {
                    let vx = v.index() as u32;
                    if checked.contains(&vx) {
                        continue;
                    }
                    if let Some(s) = src.get(&vx).cloned() {
                        changed |= add(&mut lsrc, l.index() as u32, &s);
                    }
                }
                Inst::GetLocal(l) => {
                    if let Some(s) = lsrc.get(&(l.index() as u32)).cloned() {
                        changed |= add(&mut src, ix, &s);
                    }
                }
                Inst::Phi(args) => {
                    for (_, a) in args {
                        let ax = a.index() as u32;
                        if checked.contains(&ax) {
                            continue;
                        }
                        if let Some(s) = src.get(&ax).cloned() {
                            changed |= add(&mut src, ix, &s);
                        }
                    }
                }
                _ => {}
            }
        }
        if !changed {
            let carried = src.keys().copied().collect();
            let locals = lsrc.keys().copied().collect();
            return (carried, locals, src);
        }
    }
}

/// Values that can hold a native's raised or null word: the result of a
/// native, a call, a field, an index or an entry read, a `null`, a param
/// or a capture, and what flows from them through locals and phis. The
/// optimizer can leave a check on a value that cannot be raised (a `?` on
/// an inlined body's result), and that check must find no raise.
fn words(body: &IrBody) -> HashSet<u32> {
    let mut words: HashSet<u32> = HashSet::new();
    let mut lwords: HashSet<u32> = body
        .params
        .iter()
        .chain(body.captures.iter())
        .map(|l| l.index() as u32)
        .collect();
    loop {
        let mut changed = false;
        for i in stream(body) {
            let ix = i.index() as u32;
            let word = match &body.instructions[i] {
                Inst::CallNative { .. }
                | Inst::Call { .. }
                | Inst::CallDirect { .. }
                | Inst::CallPact { .. }
                | Inst::BulkEval { .. }
                | Inst::GetField { .. }
                | Inst::GetIndex { .. }
                | Inst::GetEntry(_)
                | Inst::Constant(compile::Constant::Null) => true,
                Inst::GetLocal(l) => lwords.contains(&(l.index() as u32)),
                Inst::Phi(args) => args
                    .iter()
                    .any(|(_, a)| words.contains(&(a.index() as u32))),
                Inst::SetLocal(l, v) => {
                    if words.contains(&(v.index() as u32)) {
                        changed |= lwords.insert(l.index() as u32);
                    }
                    false
                }
                _ => false,
            };
            if word {
                changed |= words.insert(ix);
            }
        }
        if !changed {
            return words;
        }
    }
}
