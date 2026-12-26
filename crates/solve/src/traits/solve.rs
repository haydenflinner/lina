use crate::{
    Error, FnRun, FxHashMap, GuardSeg, LoopRun, Result, Solver, Unification, array,
    components::{
        Adt, AdtFlags, AdtId, DecId, DecKind, Field, Flow, FnHeader, FnParam, Len, Quantification,
        Ty, TyExt, Variant,
    },
    errors::*,
    option,
    resolutions::OpDispatch,
    traits::Query,
};
use parse::{
    components::{Binding, Pat, PatKind},
    *,
};
use shared::{Located, Location};

/// When a dot access `x.name` hits an unconstrained inference variable (`Ty::Vid`),
/// check whether `name` belongs to a single unique type in scope (builtin or ADT).
/// If so, instantiate that owner type and unify `lhs` (and `left`) with it so
/// expressions like `pull(df, "col")!.all(|s| s.trim() != "")` infer `s: str`
/// without manual type annotations. Ambiguous names (like `.len`) stay untouched.
fn infer_unique_dot_owner(
    solver: &mut Solver,
    left: &Expr,
    opt: bool,
    lhs: &mut Ty,
    name: &str,
    method_only: bool,
) -> Result<()> {
    if !matches!(lhs, Ty::Vid(_)) {
        return Ok(());
    }
    let mut found: Option<AdtId> = None;
    for (aid, adt) in solver.adts.iter() {
        if adt.enum_of.is_some() {
            continue;
        }
        let has_method =
            adt.impls.contains_key(name) || adt.native_overloads.contains_key(name);
        let has_field = !method_only
            && matches!(
                adt.as_singular(),
                Some(Variant::Struct(s)) if s.fields.contains_key(name)
            );
        if has_method || has_field {
            if found.is_some() {
                return Ok(());
            }
            found = Some(aid);
        }
    }
    let Some(aid) = found else {
        return Ok(());
    };
    let inferred = if solver.library.get("int") == Some(&aid) {
        Ty::Int
    } else if solver.library.get("float") == Some(&aid) {
        Ty::Float
    } else if solver.library.get("str") == Some(&aid) {
        Ty::Str
    } else if solver.library.get("bool") == Some(&aid) {
        Ty::Bool
    } else if solver.library.get("array") == Some(&aid) {
        Ty::Array(Box::new(Ty::Vid(solver.vid())), Len::Unknown)
    } else if solver.library.get("dict") == Some(&aid) {
        Ty::Dict(
            Box::new(Ty::Vid(solver.vid())),
            Box::new(Ty::Vid(solver.vid())),
        )
    } else {
        solver.instantiated_adt_at(aid, left.location())
    };
    let left_ty = if opt {
        Ty::Option(Box::new(inferred.clone()))
    } else {
        inferred.clone()
    };
    left.fulfill_ty(left_ty, solver)?;
    *lhs = inferred;
    Ok(())
}

/// Pick which native impl on `aid` named `name` dispatches for a receiver typed as `actual`.
///
/// Returns the unique matching candidate, or `None` if there's no method at all. With a single
/// candidate we skip the work and return it directly so non-overloaded methods keep their existing
/// behavior. With multiple, we freshen each candidate's recv pattern and dry-unify it against the
/// actual receiver: the substitution is computed but discarded (never `commit`ted), so testing a
/// loser only leaks unused vids. The unique success wins; zero matches surface as a type-mismatch
/// against the first candidate, multiple as ambiguity.
fn pick_method_overload(
    solver: &mut Solver,
    aid: AdtId,
    name: &str,
    actual: &Ty,
    location: Location,
) -> Result<Option<Field>> {
    // two pacts give the type `name` and nothing inherent does: say which
    // r[impl lina.pact.member-key]
    if let Some(pacts) = solver.ambiguous_members.get(&(aid, name.to_string())) {
        let names: Vec<String> = pacts
            .iter()
            .map(|p| solver.pacts[*p].name.clone())
            .collect();
        return Err(crate::errors::AmbiguousMethod {
            src: solver.src(location),
            at: location.into(),
            member: name.to_string(),
            ty: solver.adts[aid].name.clone(),
            pacts: names
                .iter()
                .map(|n| format!("`{n}`"))
                .collect::<Vec<_>>()
                .join(", "),
            spellings: names
                .iter()
                .map(|n| format!("`{n}::{name}(x)`"))
                .collect::<Vec<_>>()
                .join(", "),
        }
        .into());
    }
    let primary = solver.adts[aid].impls.get(name).cloned();
    let overloads = solver.adts[aid]
        .native_overloads
        .get(name)
        .cloned()
        .unwrap_or_default();
    let mut candidates: Vec<Field> = primary.into_iter().chain(overloads).collect();
    if candidates.len() <= 1 {
        return Ok(candidates.pop());
    }
    // `pick_method_overload` is always called on a value receiver (`x.m(...)`), so when a type
    // exposes both a static associated fn (`T::m`) and an instance method (`x.m`), prefer
    // `takes_self` candidates before recv-pattern matching.
    if candidates.iter().any(|c| {
        solver
            .dec_to_native
            .get(&c.dec)
            .is_some_and(|b| b.takes_self)
    }) {
        candidates.retain(|c| {
            solver
                .dec_to_native
                .get(&c.dec)
                .map_or(true, |b| b.takes_self)
        });
        if candidates.len() == 1 {
            return Ok(candidates.pop());
        }
    }

    let actual_norm = actual.clone().normalized(solver);
    let mut matches: Vec<Field> = Vec::new();
    let mut first_pat_str = String::new();
    for cand in &candidates {
        let recv_pat = solver
            .dec_to_native
            .get(&cand.dec)
            .and_then(|b| b.sig.recv.clone());
        // shouldn't happen for the overload path (only natives go through native_overloads), but
        // if a non-native or recv-less candidate sneaks in we have no recv to test, so keep it.
        let Some(recv_pat) = recv_pat else {
            matches.push(cand.clone());
            continue;
        };
        let mut memo = FxHashMap::default();
        let mut pat = solver.substitute_anons(&recv_pat, &mut memo);
        if first_pat_str.is_empty() {
            first_pat_str = pat.to_string();
        }
        let mut actual_clone = actual_norm.clone();
        if Unification::unify(&mut actual_clone, &mut pat, &*solver).is_ok() {
            matches.push(cand.clone());
        }
    }

    match matches.len() {
        0 => Err(TypeMismatch {
            src: solver.src(location),
            at: location.into(),
            expected: first_pat_str,
            found: actual_norm.to_string(),
        }
        .into()),
        1 => Ok(Some(matches.into_iter().next().unwrap())),
        _ => Err(AmbiguousPactMember {
            src: solver.src(location),
            at: location.into(),
            member: name.to_string(),
        }
        .into()),
    }
}

pub trait Solve {
    /// Evaluates this T and its inner nodes on the provided Session to discover its Ty.
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty>;
}

/// The method names an infix `a <op> b` desugars to — `a.<name>(b)` when the left
/// operand's type implements it, else `b.<rname>(a)` on the right's, the same
/// left-to-right order the native `add_bin_op` dispatch uses. `self` always owns
/// the impl, so `s - v` finds `v.rsub(s)` for `s - self`. The dodged spellings
/// (`rem`/`bxor`/`band`/`bor`/`inv`) keep call-space and op-space separate —
/// `mod`/`xor` could name methods (`fn xor` is an ordinary declaration),
/// `and`/`or`/`not` are shadowable words, and `inv` dodges `not`.
/// `nand`/`nor` deliberately *don't* dodge: the word, the method and the op
/// unify, so `a.nand(b)` and `a nand b` name the same call.
fn op_method_names(op: EvaluationOp) -> (&'static str, &'static str) {
    match op {
        EvaluationOp::Plus => ("add", "radd"),
        EvaluationOp::Minus => ("sub", "rsub"),
        EvaluationOp::Multiply => ("mul", "rmul"),
        EvaluationOp::Divide => ("div", "rdiv"),
        EvaluationOp::Div | EvaluationOp::Obelus => ("idiv", "ridiv"),
        EvaluationOp::Modulo => ("rem", "rrem"),
        EvaluationOp::And => ("band", "rband"),
        EvaluationOp::Or => ("bor", "rbor"),
        EvaluationOp::Xor => ("bxor", "rbxor"),
        EvaluationOp::Nand => ("nand", "rnand"),
        EvaluationOp::Nor => ("nor", "rnor"),
        EvaluationOp::BitShiftLeft => ("shl", "rshl"),
        EvaluationOp::BitShiftRight => ("shr", "rshr"),
        // the named operators (r[impl lina.op.named]): the glyph is the
        // method, and nothing else gives it meaning
        EvaluationOp::Wedge => ("wedge", "rwedge"),
        EvaluationOp::Vee => ("vee", "rvee"),
        EvaluationOp::Dot => ("dot", "rdot"),
        EvaluationOp::Cross => ("cross", "rcross"),
        EvaluationOp::Compose => ("compose", "rcompose"),
        EvaluationOp::Tensor => ("tensor", "rtensor"),
        EvaluationOp::Odot => ("odot", "rodot"),
        EvaluationOp::Boxplus => ("boxplus", "rboxplus"),
        EvaluationOp::Boxminus => ("boxminus", "rboxminus"),
        EvaluationOp::Intersect => ("intersect", "rintersect"),
        EvaluationOp::Union => ("union", "runion"),
        EvaluationOp::Ominus => ("ominus", "rominus"),
        EvaluationOp::Uplus => ("uplus", "ruplus"),
        EvaluationOp::Approx => ("approx", "rapprox"),
        EvaluationOp::Pow => ("pow", "rpow"),
    }
}

/// `x <op>= y` — `x = x.<name>(y)` under the same dispatch as the infix form.
pub(crate) fn op_assign_names(op: AssignmentOp) -> Option<(&'static str, &'static str)> {
    Some(match op {
        AssignmentOp::PlusEqual => ("add", "radd"),
        AssignmentOp::MinusEqual => ("sub", "rsub"),
        AssignmentOp::StarEqual => ("mul", "rmul"),
        AssignmentOp::SlashEqual => ("div", "rdiv"),
        AssignmentOp::DivEqual => ("idiv", "ridiv"),
        AssignmentOp::ModEqual => ("rem", "rrem"),
        AssignmentOp::AndEqual => ("band", "rband"),
        AssignmentOp::OrEqual => ("bor", "rbor"),
        AssignmentOp::XorEqual => ("bxor", "rbxor"),
        AssignmentOp::Identity | AssignmentOp::NullCoalescenceEqual => return None,
    })
}

/// `<` `<=` `>` `>=` — `a < b` ⇒ `a.lt(b)` / `b.rlt(a)`. `==`/`!=` never dispatch:
/// instance equality is structural, matching the `add_bin_op` contract.
fn cmp_method_names(op: EqualityOp) -> Option<(&'static str, &'static str)> {
    Some(match op {
        EqualityOp::Less => ("lt", "rlt"),
        EqualityOp::LessOrEqual => ("le", "rle"),
        EqualityOp::Greater => ("gt", "rgt"),
        EqualityOp::GreaterOrEqual => ("ge", "rge"),
        EqualityOp::Equal | EqualityOp::NotEqual => return None,
    })
}

/// `-a`/`+a`/`~a`/`!a` ⇒ `a.neg()`/`a.pos()`/`a.bnot()`/`a.inv()`. `!`'s name is
/// `inv`, not `not`: an ordinary identifier, so overloading `!` doesn't shadow
/// the `not` operator word for the whole program the way a `fn not` would.
/// Types without `inv` keep the bool-only rule — `!true` never dispatches.
fn un_method_name(op: UnaryOp) -> Option<&'static str> {
    match op {
        UnaryOp::Negative => Some("neg"),
        UnaryOp::Positive => Some("pos"),
        UnaryOp::BitwiseNot => Some("bnot"),
        UnaryOp::Not => Some("inv"),
    }
}

/// The shared lookup for operator dispatch: `recv_ty`'s adt (builtin containers
/// included — a native `rem` on `array` would dispatch the same way) offering a
/// method called `name`, specialized to the receiver's instantiation.
fn op_method_sig(
    solver: &mut Solver,
    aid: AdtId,
    name: &str,
    recv_ty: &Ty,
    args: &[Ty],
    location: Location,
) -> Result<Option<(crate::components::DecId, FnHeader)>> {
    let Some(field) = pick_method_overload(solver, aid, name, recv_ty, location)? else {
        return Ok(None);
    };
    solver.check_vis(field.dec, location)?;
    let sig = match solver.dec_to_native.get(&field.dec).map(|b| b.sig.clone()) {
        Some(sig) => solver.instantiate_native(&sig, Some((recv_ty, location)))?,
        None => solver.specialize(&field.ty, aid, args),
    };
    let Ty::Fn(f) = sig else { return Ok(None) };
    Ok(Some((field.dec, f)))
}

// r[impl lina.op.method]
/// `a <op> b` → `a.<name>(b)` when `a`'s type implements an operator-shaped
/// `<name>` method, else `b.<rname>(a)` when `b`'s does. "Operator-shaped" is
/// `self` plus exactly one operand — a same-named method of another arity just
/// isn't an operator impl and the search continues. Records the hit in
/// `op_decs` for codegen and returns the method's return type. `None` leaves
/// the caller's built-in rules — and their diagnostics — in place.
pub(crate) fn op_dispatch(
    solver: &mut Solver,
    id: NodeId,
    names: (&'static str, &'static str),
    left: &Expr,
    right: &Expr,
    lhs: &Ty,
    rhs: &Ty,
    location: Location,
) -> Result<Option<Ty>> {
    // an impl's own params, freshened per use, owe their bounds here
    // (`impl<T: B> Mul<Box<T>> for int`; r[impl lina.impl.generic]). A
    // candidate the operand does not fit leaves its vars open, which owe
    // nothing.
    let prev = solver.obligation_at.replace(location);
    let r = op_dispatch_at(solver, id, names, left, right, lhs, rhs, location);
    solver.obligation_at = prev;
    r
}

#[allow(clippy::too_many_arguments)]
fn op_dispatch_at(
    solver: &mut Solver,
    id: NodeId,
    names: (&'static str, &'static str),
    left: &Expr,
    right: &Expr,
    lhs: &Ty,
    rhs: &Ty,
    location: Location,
) -> Result<Option<Ty>> {
    for (recv_ty, name, arg, swap) in [(lhs, names.0, right, false), (rhs, names.1, left, true)] {
        // a primitive's `+` is built in; a named operator has no built-in
        // meaning, so on a primitive it is the method an impl gives it
        // (`impl Approx for float` is what makes `0.1 + 0.2 ≈ 0.3` work).
        // `2.0 * v` with `v` a struct is `impl Mul<Vec2> for float`'s, when
        // the left is the receiver (r[impl lina.op.pact])
        let other = if swap { lhs } else { rhs };
        let struct_operand = !swap && matches!(other, Ty::Adt(..) | Ty::Identity(..));
        if (is_primitive(recv_ty) || is_dec(solver, recv_ty))
            && !is_named_method(names.0)
            && !struct_operand
        {
            continue;
        }
        let (aid, args) = match recv_ty {
            Ty::Adt(a, args) | Ty::Identity(a, args) => (*a, args.clone()),
            other => match solver.builtin_adt(other) {
                Some(a) => (a, vec![]),
                None => continue,
            },
        };
        // the primary method first, then its operand-typed overloads
        // (r[impl lina.op.overload]) — check ambiguity before probing, then
        // specialize and test each candidate transactionally so a failed probe
        // leaks neither substitutions, hints, nor bound obligations.
        enum OpCand {
            Primary,
            Overload(crate::components::Field),
        }
        let mut cand_decs: Vec<(crate::components::DecId, OpCand)> = Vec::new();
        if let Some(primary) = pick_method_overload(solver, aid, name, recv_ty, location)? {
            cand_decs.push((primary.dec, OpCand::Primary));
        }
        for field in solver.adts[aid]
            .overloads
            .get(name)
            .cloned()
            .unwrap_or_default()
        {
            solver.check_vis(field.dec, location)?;
            cand_decs.push((field.dec, OpCand::Overload(field)));
        }
        ambiguous_impls_decs(
            solver,
            aid,
            name,
            arg,
            &cand_decs.iter().map(|(d, _)| *d).collect::<Vec<_>>(),
            location,
        )?;
        for (_dec, cand) in cand_decs {
            let snap = solver.probe_snapshot();
            let resolved = match cand {
                OpCand::Primary => op_method_sig(solver, aid, name, recv_ty, &args, location),
                OpCand::Overload(field) => match solver.specialize(&field.ty, aid, &args) {
                    Ty::Fn(f) => Ok(Some((field.dec, f))),
                    _ => Ok(None),
                },
            };
            let resolved = match resolved {
                Ok(r) => r,
                Err(e) => {
                    solver.restore_probe(snap);
                    return Err(e);
                }
            };
            let Some((dec, f)) = resolved else {
                solver.restore_probe(snap);
                continue;
            };
            // source methods carry `self` in parameters[0]; a native sig bound its
            // receiver during `instantiate_native`, so its params are all operands
            let operand = match f.parameters.as_slice() {
                [_, operand] if f.is_method => operand.ty.clone(),
                [operand] if !f.is_method => operand.ty.clone(),
                _ => {
                    solver.restore_probe(snap);
                    continue;
                }
            };
            let ret = f.return_ty.as_ref().clone();
            // an arg that doesn't fit this candidate isn't an error — the
            // search continues (`xs + ys` passes a list to `[T]::add`'s
            // element slot and still has `union`/`radd` to try). Whatever
            // nothing claims falls back to `eval`'s own diagnostics.
            if arg.fulfill_ty(operand, solver).is_err() {
                solver.restore_probe(snap);
                continue;
            }
            solver.probe_commit(snap);
            solver.op_decs.insert(id, OpDispatch { dec, swap });
            return Ok(Some(ret));
        }
    }
    Ok(None)
}

/// Among the instances of one pact a bounded receiver's pacts hold, the one
/// whose operand the call's one argument fits. `None` when the pacts that
/// give `name` are not all instances of one template, or there is no call.
fn pick_instance(
    solver: &mut Solver,
    access: NodeId,
    name: &str,
    recv: &Ty,
    location: Location,
) -> Result<Option<(shared::PactId, FnHeader)>> {
    let pids = solver.pacts_of(recv).unwrap_or_default();
    let owners: Vec<shared::PactId> = pids
        .into_iter()
        .filter(|p| solver.pacts[p].functions.contains_key(name))
        .collect();
    let bases: Vec<shared::PactId> = owners
        .iter()
        .filter_map(|p| solver.inst_of.get(p).map(|(b, _)| *b))
        .collect();
    if bases.len() != owners.len() || bases.windows(2).any(|w| w[0] != w[1]) {
        return Ok(None);
    }
    let Some(arg) = solver.call_args.get(&access).cloned() else {
        return Ok(None);
    };
    let arg_ty = arg.query(solver)?.normalized(solver);
    if matches!(arg_ty, Ty::Vid(_)) {
        let impls: Vec<String> = owners
            .iter()
            .map(|p| format!("`{}`", solver.pacts[p].name))
            .collect();
        return Err(crate::errors::AmbiguousImpl {
            src: solver.src(location),
            at: location.into(),
            member: name.to_string(),
            ty: recv.to_string(),
            count: impls.len(),
            impls: impls.join(", "),
        }
        .into());
    }
    // an operand of exactly the argument's type first, then one it fits
    for strict in [true, false] {
        for p in &owners {
            let (header, _) = solver.pacts[p].functions[name].clone();
            let Ty::Fn(f) = solver.instantiate_pact_fn(&header, recv) else {
                continue;
            };
            let [_, operand] = f.parameters.as_slice() else {
                continue;
            };
            let operand = operand.ty.clone().normalized(solver);
            let fits = if strict {
                crate::pact_params::same_ty(&operand, &arg_ty)
            } else {
                crate::pact_params::loose_eq(solver, &operand, &arg_ty)
                    && !matches!(operand, Ty::Vid(_))
            };
            if fits {
                return Ok(Some((*p, header)));
            }
        }
    }
    Ok(None)
}

/// Several impls of one pact give `name` (`impl Mul<Vec2> for Vec2` and
/// `impl Mul<float> for Vec2`), and the argument's type is still open: no
/// impl is picked, so say which could be (r[impl lina.pact.params.pick]).
fn ambiguous_impls_decs(
    solver: &mut Solver,
    aid: AdtId,
    name: &str,
    arg: &Expr,
    candidates: &[crate::components::DecId],
    location: Location,
) -> Result<()> {
    if candidates.len() < 2 {
        return Ok(());
    }
    let pacts: Vec<shared::PactId> = candidates
        .iter()
        .filter_map(|d| solver.member_pact.get(d).copied())
        .filter(|p| solver.inst_of.contains_key(p))
        .collect();
    if pacts.len() < 2 {
        return Ok(());
    }
    let arg_ty = arg.query(solver)?.normalized(solver);
    if !matches!(arg_ty, Ty::Vid(_)) {
        return Ok(());
    }
    let impls: Vec<String> = pacts
        .iter()
        .map(|p| {
            format!(
                "`impl {} for {}`",
                solver.pacts[*p].name, solver.adts[aid].name
            )
        })
        .collect();
    Err(crate::errors::AmbiguousImpl {
        src: solver.src(location),
        at: location.into(),
        member: name.to_string(),
        ty: solver.adts[aid].name.clone(),
        count: impls.len(),
        impls: impls.join(", "),
    }
    .into())
}

/// `xs + ys`/`xs - ys` — the Z-set list forms, dispatched to `[T]`'s
/// `union`/`minus` natives when the rhs is a same-element list (the
/// element shapes `add`/`sub` are `op_dispatch`'s business). `None`
/// leaves `eval`'s diagnostics — `[int] - "a"` still errors.
///
/// The two element types meet by unification, so a type var open on either
/// side takes the other side's type: `xs + []` and `[] + xs`, and
/// `[ui::text(s)] + buttons`, where the literal is a `[View<?T>]` and
/// `buttons` a `[View<M>]`. A probe that does not fit leaves no
/// substitution behind. (r[impl lina.list.concat.unify])
pub(crate) fn seq_op_dispatch(
    solver: &mut Solver,
    id: NodeId,
    op: EvaluationOp,
    right: &Expr,
    lhs: &Ty,
    rhs: &Ty,
    location: Location,
) -> Result<Option<Ty>> {
    let name = match op {
        EvaluationOp::Plus => "union",
        EvaluationOp::Minus => "minus",
        _ => return Ok(None),
    };
    let (Ty::Array(inner, _), Ty::Array(other, _)) = (lhs, rhs) else {
        return Ok(None);
    };
    let Some(aid) = solver.builtin_adt(lhs) else {
        return Ok(None);
    };
    // `xs + []`: an empty literal's element is still open -- it takes the left's
    // (r[impl lina.list.prelude])
    if !list_elems_meet(solver, inner, other) {
        return Ok(None);
    }
    let lhs = lhs.clone().normalized(solver);
    let Some((dec, f)) = op_method_sig(solver, aid, name, &lhs, &[], location)? else {
        return Ok(None);
    };
    let Some(operand) = f.parameters.first().map(|p| p.ty.clone()) else {
        return Ok(None);
    };
    right.fulfill_ty(operand, solver)?;
    solver.op_decs.insert(id, OpDispatch { dec, swap: false });
    Ok(Some(Ty::array(inner.as_ref().clone()).normalized(solver)))
}

/// Whether two list element types are one type, binding any type var that
/// is open on either side. The elements unify inside a list, so they meet
/// exactly: a union member does not inject into the union (`[Car]` and
/// `[Car | Truck]` stay apart), and a fixed length never enters the probe.
/// A failed probe restores the solver.
fn list_elems_meet(solver: &mut Solver, inner: &Ty, other: &Ty) -> bool {
    let mut l = Ty::array(inner.clone().normalized(solver));
    let mut r = Ty::array(other.clone().normalized(solver));
    if l == r {
        return true;
    }
    let snap = solver.probe_snapshot();
    if l.fulfill_ty(&mut r, solver).is_ok() {
        solver.probe_commit(snap);
        true
    } else {
        solver.restore_probe(snap);
        false
    }
}

/// `f ∘ g` with a function on each side: a call of the prelude's
/// `compose(f, g)`, recorded in `op_decs` so codegen calls it with the two
/// operands in source order. `None` when no `compose` is in scope.
// r[impl lina.op.compose-fn]
fn compose_fns(
    solver: &mut Solver,
    id: NodeId,
    left: &Expr,
    right: &Expr,
    location: Location,
) -> Result<Option<Ty>> {
    // the reserved name: a page's own `fn compose` never changes `∘`
    // r[impl lina.op.glyph-reserved]
    let name = Ident::new("__op_compose", location);
    let Some(dec) = solver.ribs.resolve(&name) else {
        return Ok(None);
    };
    let Ty::Fn(f) = solver.resolve_name(&name, location)?.normalized(solver) else {
        return Ok(None);
    };
    let [outer, inner] = f.parameters.as_slice() else {
        return Ok(None);
    };
    let (outer, inner) = (outer.ty.clone(), inner.ty.clone());
    left.fulfill_ty(outer, solver)?;
    right.fulfill_ty(inner, solver)?;
    solver.op_decs.insert(id, OpDispatch { dec, swap: false });
    Ok(Some(f.return_ty.as_ref().clone().normalized(solver)))
}

/// `int`/`float`/`str`/`bool`: their operators are built in, never dispatched
/// to a method, even when a pact impl gives them one of those names.
/// Whether `name` is the method of a named operator (`∧ ⋅ × … ≈`).
fn is_named_method(name: &str) -> bool {
    matches!(
        name,
        "wedge"
            | "vee"
            | "dot"
            | "cross"
            | "compose"
            | "tensor"
            | "odot"
            | "intersect"
            | "union"
            | "ominus"
            | "uplus"
            | "approx"
    )
}

fn is_primitive(ty: &Ty) -> bool {
    matches!(ty, Ty::Int | Ty::Float | Ty::Str | Ty::Bool)
}

/// `dec`'s `+ - * /` and `-x` are built in too: `impl AbelianGroup for dec`
/// gives it an `add`, and `self + o` inside that `add` must stay the
/// built-in sum, not call itself forever.
fn is_dec(solver: &Solver, ty: &Ty) -> bool {
    matches!(ty, Ty::Adt(a, _) | Ty::Identity(a, _) if solver.adts[*a].name == "dec")
}

/// `<op> a` → `a.<name>()` — the unary half of `op_dispatch`.
fn unary_dispatch(
    solver: &mut Solver,
    id: NodeId,
    name: &'static str,
    expr: &Expr,
    ty: &Ty,
    location: Location,
) -> Result<Option<Ty>> {
    // a pact-typed value, a bounded type param or a pact's `Self` (`-x` on
    // `x: T`, a law's `__Law`): the pact's `neg` owns the operator, as for
    // binary ops
    // r[impl lina.pact.unary]
    let union_pacts = match ty {
        Ty::Union(members) => {
            let pids = union_common_pacts(solver, members);
            (!pids.is_empty()).then_some(pids)
        }
        _ => None,
    };
    if !is_primitive(ty)
        && let Some(pids) = solver.pacts_of(ty).or(union_pacts)
    {
        return Ok(pact_unary_dispatch(solver, id, name, ty, &pids));
    }
    // a primitive's operators are built in -- `impl Opp for bool` gives `bool`
    // an `inv`, but `!b` stays the bool op (and `!self` inside that `inv`
    // can't recurse)
    if is_primitive(ty) || is_dec(solver, ty) {
        return Ok(None);
    }
    let (aid, args) = match ty {
        Ty::Adt(a, args) | Ty::Identity(a, args) => (*a, args.clone()),
        other => match solver.builtin_adt(other) {
            Some(a) => (a, vec![]),
            None => return Ok(None),
        },
    };
    let Some((dec, f)) = op_method_sig(solver, aid, name, ty, &args, location)? else {
        return Ok(None);
    };
    let nullary = f.parameters.len() == usize::from(f.is_method);
    if !nullary {
        return Ok(None);
    }
    let ret = f.return_ty.as_ref().clone();
    let _ = expr;
    solver.op_decs.insert(id, OpDispatch { dec, swap: false });
    Ok(Some(ret))
}

/// `<op> a` with `a` pact-typed (`!x`, `x: Dichotomy`): the pact declares the
/// operator's method (`fn inv(self) -> Self`), so the operator is a call
/// through the pact — every implementer has it. Recorded in `pact_ops`; emit
/// dispatches at runtime. A `Self` return widens to the bound, as it does for
/// `x.inv()`.
fn pact_unary_dispatch(
    solver: &mut Solver,
    id: NodeId,
    name: &'static str,
    ty: &Ty,
    pids: &[shared::PactId],
) -> Option<Ty> {
    let header = pids.iter().find_map(|pid| {
        solver.pacts[pid]
            .functions
            .get(name)
            .map(|(h, _)| h.clone())
    })?;
    if header.parameters.len() != usize::from(header.is_method) {
        return None;
    }
    let Ty::Fn(f) = solver.instantiate_pact_fn(&header, ty) else {
        return None;
    };
    solver.pact_ops.insert(
        id,
        crate::PactOp {
            pids: pids.to_vec(),
            method: name.to_string(),
            swap: false,
        },
    );
    Some(f.return_ty.as_ref().clone())
}

/// The adt whose impl table serves one union member. Variant layouts use
/// their parent enum, since `impl P for E` is declared there; primitives and
/// collections use their library adt.
fn union_member_impl_owner(solver: &Solver, member: &Ty) -> Option<AdtId> {
    match member.clone().normalized(solver) {
        Ty::Adt(layout, _) | Ty::Identity(layout, _) => {
            Some(solver.enum_parent(layout).unwrap_or(layout))
        }
        other => solver.builtin_adt(&other),
    }
}

/// The pacts every closed member of a union implements. Empty means the
/// union has no common method protocol to dispatch through.
fn union_common_pacts(solver: &Solver, members: &[Ty]) -> Vec<shared::PactId> {
    let mut common: Option<Vec<shared::PactId>> = None;
    for member in members {
        for member in solver.closed_members(member) {
            let Some(owner) = union_member_impl_owner(solver, &member) else {
                return Vec::new();
            };
            let implemented: Vec<_> = solver
                .pact_impls
                .iter()
                .filter_map(|(pid, aid)| (*aid == owner).then_some(*pid))
                .collect();
            common = Some(match common {
                None => implemented,
                Some(prior) => prior
                    .into_iter()
                    .filter(|pid| implemented.contains(pid))
                    .collect(),
            });
        }
    }
    common.unwrap_or_default()
}

/// The adt and type arguments whose inherent impl table serves one union
/// member. Variant layouts read methods through their parent enum, as an
/// `impl` for the enum is written there.
fn union_member_impl_parts(solver: &Solver, member: &Ty) -> Option<(AdtId, Vec<Ty>)> {
    match member.clone().normalized(solver) {
        Ty::Adt(layout, args) | Ty::Identity(layout, args) => {
            Some((solver.enum_parent(layout).unwrap_or(layout), args))
        }
        other => solver.builtin_adt(&other).map(|aid| (aid, vec![])),
    }
}

/// Two inherent-method signatures, ignoring only the receiver type. Names
/// and defaults must agree too: a named argument cannot mean different
/// parameter slots on different members.
fn same_inherent_signature(lhs: &FnHeader, rhs: &FnHeader) -> bool {
    lhs.is_method
        && rhs.is_method
        && lhs.parameters.len() == rhs.parameters.len()
        && lhs
            .parameters
            .iter()
            .zip(&rhs.parameters)
            .skip(usize::from(lhs.is_method))
            .all(|(l, r)| l.name == r.name && l.ty == r.ty && l.has_default == r.has_default)
        && lhs.return_ty == rhs.return_ty
}

/// A union receiver can call an inherent method when every member's impl
/// table has the name at one signature. The receiver parameter is the one
/// allowed difference; emission dispatches to the member's own method by
/// runtime tag. r[impl lina.union.method]
fn union_inherent_method(
    call_id: NodeId,
    ident: &Ident,
    lhs: &Ty,
    solver: &mut Solver,
) -> Result<Option<Ty>> {
    let Ty::Union(members) = lhs else {
        return Ok(None);
    };
    let name = &ident.lexeme;
    let mut signature: Option<(FnHeader, String)> = None;
    let mut cases = Vec::new();
    let mut looked = 0;
    for member in members {
        for member in solver.closed_members(member) {
            looked += 1;
            let Some((owner, args)) = union_member_impl_parts(solver, &member) else {
                if signature.is_some() {
                    return Err(FieldNotFound {
                        src: solver.src(ident.location()),
                        at: ident.location().into(),
                        field_name: name.clone(),
                    }
                    .into());
                }
                return Ok(None);
            };
            let field = pick_method_overload(solver, owner, name, &member, ident.location())?;
            let Some(field) = field else {
                if signature.is_some() {
                    return Err(FieldNotFound {
                        src: solver.src(ident.location()),
                        at: ident.location().into(),
                        field_name: name.clone(),
                    }
                    .into());
                }
                return Ok(None);
            };
            solver.check_vis(field.dec, ident.location())?;
            let sig = match solver.dec_to_native.get(&field.dec).map(|b| b.sig.clone()) {
                Some(native) => {
                    solver.instantiate_native(&native, Some((&member, ident.location())))?
                }
                None => solver.specialize(&field.ty, owner, &args),
            }
            .normalized(solver);
            let Ty::Fn(mut header) = sig else {
                return Ok(None);
            };
            // Native method headers store the receiver in `sig.recv`, not in
            // the parameter vector. Give the union-facing signature the same
            // shape a source method has so call checking and emission can use
            // one representation.
            if solver.dec_to_native.contains_key(&field.dec) && !header.is_method {
                header.parameters.insert(
                    0,
                    FnParam::new(Some("self".to_string()), member.clone(), false),
                );
                header.is_method = true;
            }
            if !header.is_method
                || header.parameters.is_empty()
                || solver.place_element(&header.parameters[0].ty).is_some()
                || header
                    .parameters
                    .iter()
                    .skip(1)
                    .any(|param| param.has_default)
            {
                // Defaults are entered at the callee, but dispatch has not
                // chosen the member yet. A place receiver likewise needs the
                // member's own slot, not the union value this call passes.
                // Stage 1 refuses both rather than borrowing the first
                // member's calling convention for every member.
                return Ok(None);
            }
            if let Some((base, first_member)) = &signature {
                if !same_inherent_signature(base, &header) {
                    return Err(UnionMethodMismatch {
                        src: solver.src(ident.location()),
                        at: ident.location().into(),
                        method: name.clone(),
                        first: first_member.clone(),
                        second: member.to_string(),
                    }
                    .into());
                }
            } else {
                let mut exposed = header.clone();
                exposed.parameters[0].ty = lhs.clone();
                signature = Some((exposed, member.to_string()));
            }
            for test in solver.runtime_ids(&member) {
                cases.push((test, field.dec));
            }
        }
    }
    if looked == 0 {
        return Ok(None);
    }
    let Some((exposed, _)) = signature else {
        return Ok(None);
    };
    solver.note(ident, Ty::Fn(exposed.clone()), None);
    solver.union_inherent_calls.insert(call_id, cases);
    Ok(Some(Ty::Fn(exposed)))
}

/// A union receiver can call a pact method when every member implements the
/// same pact. r[impl lina.union.method] The pact itself is the shared signature; each impl has already
/// been checked against it. Stage 1 still refuses `Self` outside the
/// receiver, because that parameter or result would differ by member.
fn union_pact_method(
    call_id: NodeId,
    ident: &Ident,
    lhs: &Ty,
    solver: &mut Solver,
) -> Result<Option<Ty>> {
    let Ty::Union(members) = lhs else {
        return Ok(None);
    };
    let pids = union_common_pacts(solver, members);
    let mut found = Vec::new();
    for pid in pids {
        if let Some((header, _)) = solver.pacts[&pid].functions.get(&ident.lexeme) {
            found.push((pid, header.clone()));
        }
    }
    if found.len() > 1 {
        return Err(AmbiguousPactMember {
            src: solver.src(ident.location()),
            at: ident.location().into(),
            member: ident.lexeme.clone(),
        }
        .into());
    }
    let Some((pid, header)) = found.into_iter().next() else {
        return Ok(None);
    };
    let self_outside_receiver = header
        .parameters
        .iter()
        .skip(usize::from(header.is_method))
        .any(|p| p.ty.contains_skolem())
        || header.return_ty.contains_skolem();
    if self_outside_receiver {
        return Err(PactMethodNotDispatchable {
            src: solver.src(ident.location()),
            at: ident.location().into(),
            member: ident.lexeme.clone(),
            param: "Self".into(),
            via: lhs.to_string(),
        }
        .into());
    }
    let ty = solver.instantiate_pact_fn(&header, lhs);
    let member = solver
        .pact_members
        .get(&(pid, ident.lexeme.clone()))
        .copied();
    solver.note(ident, ty.clone(), member);
    solver.union_method_calls.insert(
        call_id,
        crate::PactOp {
            pids: vec![pid],
            method: ident.lexeme.clone(),
            swap: false,
        },
    );
    Ok(Some(ty))
}

/// Read a named field every member of a union carries at one type.
/// r[impl lina.union.field] The
/// emitter receives each member layout's own slot because the union has no
/// wrapper and the field need not sit in the same position.
fn union_field_access(
    solver: &mut Solver,
    id: NodeId,
    members: &[Ty],
    name: &str,
    location: Location,
) -> Result<Ty> {
    let mut closed = Vec::new();
    for member in members {
        closed.extend(solver.closed_members(member));
    }

    let mut result: Option<Ty> = None;
    let mut accesses = Vec::new();
    for member in closed {
        let member = member.normalized(solver);
        let (layout, args) = match &member {
            Ty::Adt(layout, args) | Ty::Identity(layout, args) => (*layout, args.clone()),
            other => {
                return Err(TypeHasNoFields {
                    src: solver.src(location),
                    at: location.into(),
                    ty: other.to_string(),
                }
                .into());
            }
        };
        let variant = solver.adts[layout].as_singular().cloned();
        let Some(Variant::Struct(sv)) = variant else {
            return Err(TypeHasNoFields {
                src: solver.src(location),
                at: location.into(),
                ty: member.to_string(),
            }
            .into());
        };
        let Some(field) = sv.fields.get(name).cloned() else {
            return Err(FieldNotFound {
                src: solver.src(location),
                at: location.into(),
                field_name: name.to_string(),
            }
            .into());
        };
        let slot = sv
            .fields
            .keys()
            .position(|field_name| field_name == name)
            .expect("field came from this struct") as u32;
        let ty = solver
            .specialize(&field.ty, layout, &args)
            .normalized(solver);
        if let Some(first) = &result {
            if first != &ty {
                return Err(TypeMismatch {
                    src: solver.src(location),
                    at: location.into(),
                    expected: first.to_string(),
                    found: ty.to_string(),
                }
                .into());
            }
        } else {
            result = Some(ty);
        }
        accesses.push((layout, slot));
    }
    solver.union_field_accesses.insert(id, accesses);
    Ok(result.expect("a union always has at least one member"))
}

/// A variant constructor is its enum at inference time, except where the
/// slot it is checked against names the variant (possibly through a union).
fn constructor_result_ty(solver: &Solver, id: NodeId, ty: Ty, layout: AdtId, parent: AdtId) -> Ty {
    if layout != parent
        && let Some(expected) = solver.constructor_hints.get(&id)
        && solver.slot_names_layout(expected, layout)
        && let Ty::Adt(_, args) | Ty::Identity(_, args) = ty.clone().normalized(solver)
    {
        return Ty::Adt(layout, args);
    }
    ty
}

impl Solve for Access {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        // `p.read`/`p.write`/`p.remove` are the descriptor's own calls:
        // the receiver keeps its place type instead of reading through.
        // r[impl lina.place.field]
        if let Access::Dot { left, right, .. } = self
            && right
                .as_ident()
                .is_some_and(|i| matches!(i.lexeme.as_str(), "read" | "write" | "remove"))
        {
            solver.raw_places.insert(left.id());
        }
        // `r?.x` and `r?[i]` on a result read `(r?).x` and `(r?)[i]`
        // (r[impl lina.propagate.result-chain])
        if let Access::Dot {
            left,
            kind: AccessKind::Option,
            ..
        }
        | Access::Square {
            left,
            kind: AccessKind::Option,
            ..
        } = self
            && let Some(recv) = result_chain_receiver(solver, left)?
        {
            let mut direct = self.clone();
            if let Access::Dot { left, kind, .. } | Access::Square { left, kind, .. } = &mut direct
            {
                *left = recv;
                *kind = AccessKind::Direct;
            }
            let rewritten = Expr::new(ExprKind::Access(direct), location);
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        if let Some(ty) = solver.subscript_read(id, self, location)? {
            return Ok(ty);
        }

        fn handle_adt_access(
            id: NodeId,
            solver: &mut Solver,
            left: &Expr,
            right: &Ident,
        ) -> Result<Ty> {
            let aid = adt_from_type_path(left, solver)?;
            let adt = &solver.adts[aid];

            // variants live in `adt.variants`, not `adt.impls` -- try them first. an empty variant
            // is an instance value at the access site; a non-empty one is only accessible through a
            // constructor (`Foo::Bar(..)` or `Foo::Bar { .. }`) handled in Call / Literal::Struct.
            if let Some(variant) = adt.variants.get(&right.lexeme) {
                return if variant.is_empty() {
                    // resolve to the variant's first-class dec: the IR matches on
                    // `DeclKind::Variant { layout, .. }` to know what struct_id to build.
                    let dec = variant
                        .dec()
                        .expect("enum variant must have a dec set during hoist");
                    let layout = variant.layout();
                    solver.node_decs.insert(id, dec);
                    // `L::E` on a generic enum instantiates its params fresh, the same as a
                    // ctor call would -- each `E` can land on a different `List<T>`
                    let ty = solver.instantiated_adt(aid);
                    let ty = layout
                        .map(|layout| constructor_result_ty(solver, id, ty.clone(), layout, aid))
                        .unwrap_or(ty);
                    solver.note(right, ty.clone(), Some(dec));
                    Ok(ty)
                } else {
                    let ctor = variant
                        .layout()
                        .map(|l| format!("`{}`", variant.ctor(&solver.adts[l].name)));
                    Err(MissingTupleMembers {
                        src: solver.src(right.location()),
                        at: right.location().into(),
                        ctor,
                    })?
                };
            }

            // modules expose their items as fields, so fall back to fields when the ADT was
            // declared as a module. When a type defines both a static associated fn (`T::m`)
            // and an instance method (`x.m`) under the same name, `T::m` prefers the static one.
            let assoc_field = adt.impls.get(&right.lexeme).map(|primary| {
                let is_static = |f: &Field| {
                    solver
                        .dec_to_native
                        .get(&f.dec)
                        .map_or(true, |b| !b.takes_self)
                };
                if is_static(primary) {
                    primary
                } else {
                    adt.native_overloads
                        .get(&right.lexeme)
                        .and_then(|ov| ov.iter().find(|f| is_static(f)))
                        .unwrap_or(primary)
                }
            });
            let direct_field = assoc_field
                .or_else(|| {
                    if adt.flags.contains(AdtFlags::IS_MODULE) {
                        adt.as_struct().fields.get(&right.lexeme)
                    } else {
                        None
                    }
                })
                .or_else(|| Solver::impl_vs16(&adt.impls, &right.lexeme).map(|(_, f)| f))
                .or_else(|| {
                    if adt.flags.contains(AdtFlags::IS_MODULE) {
                        Solver::field_vs16(&adt.as_struct().fields.0, &right.lexeme).map(|(_, f)| f)
                    } else {
                        None
                    }
                })
                .cloned();
            let field = match direct_field {
                Some(f) => f,
                None => {
                    let link = solver
                        .lookup_name_link(crate::LinkScope::Free(aid), &right.lexeme)
                        .or_else(|| solver.lookup_name_link(crate::LinkScope::Type(aid), &right.lexeme))
                        .cloned();
                    if let Some(link) = link
                        && let Some(dec) = link.target
                    {
                        if !link.is_glyph {
                            solver.note_alias_use(right.location(), &right.lexeme, &link.canonical);
                        }
                        Field {
                            ty: Ty::Vid(solver.decs[dec].vid),
                            constant: true,
                            declaration_location: link.location,
                            dec,
                        }
                    } else {
                        Err(Error::from(FieldNotFound {
                            src: solver.src(right.location()),
                            at: right.location().into(),
                            field_name: right.lexeme.clone(),
                        }))?
                    }
                }
            };

            // a path that stops on a module hasn't named a value yet
            if solver.non_value != Some(id)
                && matches!(
                    field.ty.clone().normalized(solver),
                    Ty::Adt(inner, _) if solver.adts[&inner]
                        .flags
                        .intersects(AdtFlags::IS_MODULE | AdtFlags::IS_BUILTIN)
                )
            {
                Err(NotAValue {
                    src: solver.src(right.location()),
                    at: right.location().into(),
                    name: right.lexeme.clone(),
                })?
            }

            let dec = field.dec;
            // `mod::Pact` names a pact, not a value -- the same hole a bare
            // `P` hits through `Ident::solve`, one path further along.
            if solver.non_value != Some(id) && matches!(solver.decs[dec].kind, DecKind::Pact(_)) {
                Err(crate::errors::PactIsNotAValue {
                    src: solver.src(right.location()),
                    at: right.location().into(),
                })?;
            }
            solver.check_vis(dec, right.location())?;
            solver.node_decs.insert(id, dec);
            // module-nested natives need fresh type vars per call site, same as free natives.
            // generic items (fns with `<T>` params, generic adt assoc items) do too. module
            // fields store a bare `Ty::Vid` (see `sync_module_adt`), so normalize first to
            // reach any `Ty::Param`s underneath.
            let ty = if let Some(binding) = solver.dec_to_native.get(&dec) {
                let sig = binding.sig.clone();
                solver.instantiate_native(&sig, None)?
            } else {
                let stored = field.ty.normalized(solver);
                let prev = solver.obligation_at.replace(right.location());
                let ty = solver.instantiate_params(&stored);
                solver.obligation_at = prev;
                ty
            };
            solver.note(right, ty.clone(), Some(dec));
            Ok(ty)
        }
        // can a plain `[i]` / `.x` ride the short-circuit on `e`, or does `e` leave a *fresh*
        // option that needs its own `?`? the mental model is "one `?` per option you reach
        // through": a `?` rides cleanly through accesses that introduce no new option
        // (array index, field), but a dict index is a fresh option (the key might miss), so
        // the next access spends its own `?`. that's why `f["x"]?["y"][0]` is rejected --
        // the `["y"]` miss isn't acknowledged -- while `a[0]["foo"]?[0][0]` is fine, the
        // trailing accesses being array drills. a dict never rides, even as `?["y"]`: the
        // `?` consumes the *incoming* option but the key's own miss is still unhandled. a
        // plain index of a fresh option just falls through to the normal path below and
        // fails to unify (option vs array/dict), so no dedicated error is needed. only the solver
        // needs this; codegen still null-checks anything `?`-tainted, which stays correct for what
        // the solver lets through.
        // a `?.` on a result propagates instead (`result_chain_receiver`), so it starts no chain
        fn chains(solver: &mut Solver, kind: AccessKind, left: &Expr) -> bool {
            kind == AccessKind::Option
                && !left
                    .query(solver)
                    .is_ok_and(|t| matches!(t.normalized(solver).ungraded(), Ty::Result(_)))
        }
        fn rides(solver: &mut Solver, e: &Expr) -> bool {
            match e.kind() {
                ExprKind::Access(Access::Square { left, key, kind }) => {
                    // a dict index, by a string or any other key, is a fresh option
                    let dict = key
                        .query(solver)
                        .is_ok_and(|t| matches!(t.normalized(solver), Ty::Str))
                        || left
                            .query(solver)
                            .is_ok_and(|t| match t.normalized(solver) {
                                Ty::Dict(..) => true,
                                Ty::Option(inner) => matches!(*inner, Ty::Dict(..)),
                                _ => false,
                            });
                    !dict && (chains(solver, *kind, left) || rides(solver, left))
                }
                ExprKind::Access(Access::Dot { left, kind, .. }) => {
                    chains(solver, *kind, left) || rides(solver, left)
                }
                _ => false,
            }
        }
        match self {
            Access::Square { left, key, kind } => {
                let k = key.query(solver)?;
                let key_src = solver.src(location);

                // strings index by char position and never unify against the array/dict shape
                // below; a non-int key gets its own error so the shape's fresh vid never leaks
                // into a user-facing message
                let receiver = left.query(solver)?.normalized(solver);
                let optional = *kind == AccessKind::Option || rides(solver, left);
                if receiver == Ty::Str || (optional && receiver == option!(Ty::Str)) {
                    if k.normalized(solver) != Ty::Int {
                        return Err(StringIndexing {
                            src: solver.src(key.location()),
                            at: key.location().into(),
                        }
                        .into());
                    }
                    return Ok(if optional { option!(Ty::Str) } else { Ty::Str });
                }

                // r[impl lina.op.index]
                // `s[i]` on a type that declares an operator-shaped `index` method
                // (`fn index(self, i: int) -> T`) calls it: a stream of Z-sets reads
                // its steps this way
                if let Ty::Adt(aid, args) | Ty::Identity(aid, args) = &receiver
                    && !optional
                    && let Some((dec, f)) =
                        op_method_sig(solver, *aid, "index", &receiver, args, location)?
                {
                    let operand = match f.parameters.as_slice() {
                        [_, operand] if f.is_method => Some(operand.ty.clone()),
                        [operand] if !f.is_method => Some(operand.ty.clone()),
                        _ => None,
                    };
                    if let Some(operand) = operand {
                        key.fulfill_ty(operand, solver)?;
                        solver.op_decs.insert(id, OpDispatch { dec, swap: false });
                        return Ok(f.return_ty.as_ref().clone());
                    }
                }

                // r[impl lina.dict.key.index]
                // a known dict takes a key of its key type, whatever that type is, and
                // answers an option: `d[(1, 2)]` on a `{(int, int): bool}` is a `bool?`
                let known_dict = match &receiver {
                    Ty::Dict(kt, vt) => Some((kt.as_ref().clone(), vt.as_ref().clone())),
                    Ty::Option(inner) if optional => match inner.as_ref() {
                        Ty::Dict(kt, vt) => Some((kt.as_ref().clone(), vt.as_ref().clone())),
                        _ => None,
                    },
                    _ => None,
                };
                if let Some((kt, vt)) = known_dict {
                    key.fulfill_ty(kt.clone(), solver)?;
                    // `{:}` leaves the key type open: the first key settles it, and has
                    // to be a type a key can be
                    // r[impl lina.dict.key.refused]
                    let kt = kt.normalized(solver);
                    if let Some(why) = solver.key_problem(&kt) {
                        return Err(InvalidDictKey {
                            src: solver.src(key.location()),
                            at: key.location().into(),
                            ty: kt.to_string(),
                            why,
                        }
                        .into());
                    }
                    return Ok(option!(vt.normalized(solver)));
                }

                // `xs[idxs]` -- a list of ints gathers: `b[[0, 4, 8]]` is `[b[0], b[4], b[8]]`,
                // and a nested index list gathers a nested result (`b[LINES]` is `[[T]]`)
                let mut depth = 0;
                let mut key_inner = k.clone().normalized(solver);
                while let Ty::Array(inner, _) = key_inner {
                    depth += 1;
                    key_inner = inner.as_ref().clone().normalized(solver);
                }
                if ((depth > 0 && key_inner == Ty::Int) || (depth == 1 && key_inner == Ty::Bool))
                    && receiver != Ty::Str
                {
                    let value = solver.vid();
                    let optional = *kind == AccessKind::Option || rides(solver, left);
                    let seq = Ty::array(Ty::from(value));
                    left.fulfill_ty(if optional { option!(seq) } else { seq }, solver)?;
                    let mut out = Ty::from(value).normalized(solver);
                    for _ in 0..depth {
                        out = Ty::array(out);
                    }
                    return Ok(if optional { option!(out) } else { out });
                }

                let k_norm = k.clone().normalized(solver);
                let key_problem = solver.key_problem(&k_norm);
                // only a receiver whose type is still open becomes a dict keyed by a
                // non-string key; a list indexed by a float keeps its own error
                let receiver_open = match &receiver {
                    Ty::Vid(_) => true,
                    Ty::Option(inner) => matches!(inner.as_ref(), Ty::Vid(_)),
                    _ => false,
                };
                let shape = |inner: Ty| -> Result<Ty> {
                    match &k {
                        Ty::Int => Ok(Ty::array(inner)),
                        Ty::Str => Ok(Ty::dict(inner)),
                        // any other key type that can be a key makes the receiver a dict
                        // keyed by it
                        _ if receiver_open
                            && !matches!(k_norm, Ty::Vid(_) | Ty::Param(_) | Ty::Anon(_))
                            && key_problem.is_none() =>
                        {
                            Ok(Ty::dict_of(k_norm.clone(), inner))
                        }
                        _ if receiver_open && key_problem.is_some() => Err(InvalidDictKey {
                            src: key_src.clone(),
                            at: location.into(),
                            ty: k_norm.to_string(),
                            why: key_problem.clone().unwrap_or_default(),
                        })?,
                        _ => Err(InvalidAccess {
                            src: key_src.clone(),
                            at: location.into(),
                            ty: k.to_string(),
                        })?,
                    }
                };
                if *kind == AccessKind::Option || rides(solver, left) {
                    let dummy_var = solver.vid();
                    let ty = option!(shape(Ty::Vid(dummy_var))?);
                    left.fulfill_ty(ty, solver)?;
                    Ok(option!(Ty::Vid(dummy_var).normalized(solver)))
                } else {
                    let value = solver.vid();
                    let ty = shape(Ty::from(value))?;
                    let is_dict = matches!(ty, Ty::Dict(..));
                    left.fulfill_ty(ty, solver)?;

                    let out = if is_dict {
                        option!(Ty::from(value))
                    } else {
                        Ty::from(value)
                    };

                    Ok(out)
                }
            }
            Access::Dot { left, right, kind } => {
                let opt = kind == &AccessKind::Option || rides(solver, left);
                let lhs_outer = left.query(solver)?.normalized(solver).ungraded().clone();
                let mut lhs = if opt {
                    match lhs_outer {
                        Ty::Option(inner) => inner.as_ref().clone(),
                        ref l => Err(InvalidUnwrap {
                            src: solver.src(left.location()),
                            at: left.location().into(),
                            ty: l.to_string(),
                        })?,
                    }
                } else {
                    lhs_outer
                }
                .normalized(solver)
                .ungraded()
                .clone();

                if matches!(&lhs, Ty::Vid(_))
                    && let Some(ident) = right.as_ident()
                {
                    infer_unique_dot_owner(solver, left, opt, &mut lhs, &ident.lexeme, false)?;
                }

                let result = match &lhs {
                    Ty::Tuple(members) => {
                        // `pt.0`..`pt.3` index by slot; the axis names `x` `y`
                        // `z` `t` spell the same slots, so a `(px↔, px↕)`
                        // point reads `pt.x`/`pt.y` the way it means.
                        // r[impl lina.tuple.axis]
                        let i = match right.kind() {
                            ExprKind::Literal(Literal::Int(i)) => *i as usize,
                            ExprKind::Ident(id) => match id.lexeme.as_str() {
                                "x" => 0,
                                "y" => 1,
                                "z" => 2,
                                "t" => 3,
                                _ => Err(InvalidTupleIndex {
                                    src: solver.src(right.location()),
                                    at: right.location().into(),
                                })?,
                            },
                            _ => Err(InvalidTupleIndex {
                                src: solver.src(right.location()),
                                at: right.location().into(),
                            })?,
                        };
                        members.get(i).cloned().ok_or_else(|| {
                            Error::from(OutOfBoundsTupleRead {
                                src: solver.src(location),
                                at: location.into(),
                                tried_index: i,
                                max_index: members.len(),
                                ty: Ty::Tuple(members.clone()).to_string(),
                            })
                        })?
                    }
                    Ty::Union(members) => {
                        let Some(ident) = right.as_ident() else {
                            return Err(NotATuple {
                                src: solver.src(location),
                                at: location.into(),
                            }
                            .into());
                        };
                        union_field_access(solver, id, &members.clone(), &ident.lexeme, location)?
                    }
                    // a bound annotation, `Self` in a default body, a bounded type
                    // param (`x: T` under `<T: Draw>`), or a higher-kinded application
                    // (`x: F<A>` under `<F<_>: Functor>`): members come from the pacts
                    // r[impl lina.generic.bound]
                    Ty::Pacts(_) | Ty::Skolem(_) | Ty::Param(_) | Ty::App(_, _)
                        if solver.pacts_of(&lhs).is_some() =>
                    {
                        if let ExprKind::Literal(Literal::Int(_)) = right.kind() {
                            return Err(NotATuple {
                                src: solver.src(location),
                                at: location.into(),
                            }
                            .into());
                        }

                        // saftey: parser rejects any dot that is not ident or int
                        let name = &right.as_ident().unwrap().lexeme;
                        let mut con = None;
                        let mut fun = None;
                        let mut matches = 0;
                        // `self` in a default body is one implementer of its pact, not yet known
                        // which, so it reaches members the same way a bound does
                        for pid in &solver.pacts_of(&lhs).expect("narrowed by the outer arm") {
                            let pact = &solver.pacts[pid];
                            if let Some(c) = pact.constants.get(name) {
                                con = Some(c.clone());
                                matches += 1;
                            } else if let Some((header, _)) = pact.functions.get(name) {
                                fun = Some((*pid, header.clone()));
                                matches += 1;
                            }
                        }

                        // several instances of one pact give the name (`T: Plus<T> +
                        // Plus<float>`): the call's argument picks
                        // (r[impl lina.pact.params.pick])
                        if matches > 1
                            && con.is_none()
                            && let Some((p, h)) = pick_instance(solver, id, name, &lhs, location)?
                        {
                            fun = Some((p, h));
                            matches = 1;
                        }
                        if matches > 1 {
                            return Err(AmbiguousPactMember {
                                src: solver.src(right.location()),
                                at: right.location().into(),
                                member: name.clone(),
                            }
                            .into());
                        }
                        if con.is_some() {
                            // methods dispatch through `pact_impls`, but constants have no
                            // runtime dispatch -- every impl declares its own value and the
                            // receiver's concrete type isn't known here
                            return Err(PactConstantNotDispatchable {
                                src: solver.src(right.location()),
                                at: right.location().into(),
                                member: name.clone(),
                                via: lhs.to_string(),
                            }
                            .into());
                        } else if let Some((pid, header)) = fun {
                            // `Self` in a parameter is the receiver's concrete type (Skolem). a
                            // bound doesn't pin that down, so any implementer would satisfy it and
                            // the callee would read another type's fields by slot. only a concrete
                            // receiver may call it -- or `self` in a default body, where every
                            // `Self` is the same (unknown) type.
                            if let Ty::Pacts(_) = &lhs
                                && let Some(param) = header
                                    .parameters
                                    .iter()
                                    .skip(usize::from(header.is_method))
                                    .find(|p| p.ty.contains_skolem())
                            {
                                let param = match &param.name {
                                    Some(name) => format!("{name}: {}", param.ty),
                                    None => param.ty.to_string(),
                                };
                                return Err(PactMethodNotDispatchable {
                                    src: solver.src(right.location()),
                                    at: right.location().into(),
                                    member: name.clone(),
                                    param,
                                    via: lhs.to_string(),
                                }
                                .into());
                            }

                            if solver.non_value != Some(id) {
                                return Err(MethodIsNotAValue {
                                    src: solver.src(right.location()),
                                    at: right.location().into(),
                                }
                                .into());
                            }

                            // freshen so dispatch can't bind the pact header's shared self-slot
                            // vid, which would pollute every later use
                            // and impl signature check. through a bound, a `Self` return is some
                            // implementer of it, so it widens to the bound and the skolem never
                            // escapes its pact; on `self` in a default body it stays `Self`.
                            // For a higher-kinded pact (`pact Functor<_>`), `Self` is the type
                            // constructor head (`F`), not the applied receiver (`F<A>`).
                            let self_ty = match &lhs {
                                Ty::App(head, _) if solver.pacts[pid].self_arity > 0 => {
                                    head.as_ref()
                                }
                                _ => &lhs,
                            };
                            let ty = solver.instantiate_pact_fn(&header, self_ty);
                            let member = solver.pact_members.get(&(pid, name.clone())).copied();
                            solver.note(right.as_ident().unwrap(), ty.clone(), member);
                            ty
                        } else {
                            return Err(FieldNotFound {
                                src: solver.src(location),
                                at: location.into(),
                                field_name: name.clone(),
                            }
                            .into());
                        }
                    }
                    other => {
                        // adts/identity resolve directly. primitives and collections route
                        // through their library adt, which is where their methods live. `args`
                        // are the receiver's actual type args -- a generic struct's fields and a
                        // generic impl's methods are stored in terms of `Ty::Param`s and get
                        // `specialize`d onto them (`p.first` on `Pair<int, str>` gives `int`).
                        let (aid, args) = match other {
                            Ty::Adt(aid, args) | Ty::Identity(aid, args) => (*aid, args.clone()),
                            // an unbounded param is any type at all -- nothing to look
                            // a member up on. the fix is a bound, so say so.
                            Ty::Param(_) if right.as_ident().is_some() => {
                                return Err(ParamHasNoBound {
                                    src: solver.src(left.location()),
                                    at: left.location().into(),
                                    param: other.to_string(),
                                    member: right.as_ident().unwrap().lexeme.clone(),
                                }
                                .into());
                            }
                            // an option's members live on the value inside --
                            // `.x` on `T?` names the unwrap spellings. (a `?`
                            // access already unwrapped `lhs` above.)
                            // r[impl lina.option.access]
                            Ty::Option(_) => {
                                let member = match right.as_ident() {
                                    Some(id) => id.lexeme.clone(),
                                    None => match right.kind() {
                                        ExprKind::Literal(Literal::Int(i)) => i.to_string(),
                                        _ => String::new(),
                                    },
                                };
                                return Err(crate::errors::OptionAccess {
                                    src: solver.src(left.location()),
                                    at: left.location().into(),
                                    ty: other.to_string(),
                                    member,
                                }
                                .into());
                            }
                            l => (
                                solver.builtin_adt(l).ok_or_else(|| {
                                    Error::from(TypeHasNoFields {
                                        src: solver.src(left.location()),
                                        at: left.location().into(),
                                        ty: l.to_string(),
                                    })
                                })?,
                                vec![],
                            ),
                        };

                        if let ExprKind::Literal(Literal::Int(i)) = right.kind() {
                            let i = *i as usize;
                            let adt = &solver.adts[aid];
                            let tup_info = match adt.as_singular() {
                                Some(Variant::Tuple(t)) => Some((
                                    t.members.get(i).cloned(),
                                    t.members.len(),
                                    adt.name.clone(),
                                )),
                                _ => None,
                            };
                            match tup_info {
                                Some((Some(t), _, _)) => solver.specialize(&t, aid, &args),
                                Some((None, max, name)) => Err(OutOfBoundsTupleRead {
                                    src: solver.src(location),
                                    at: location.into(),
                                    tried_index: i,
                                    max_index: max,
                                    ty: name,
                                })?,
                                None => Err(NotATuple {
                                    src: solver.src(location),
                                    at: location.into(),
                                })?,
                            }
                        } else {
                            // saftey: parser rejects any dot that is not ident or int
                            let name = &right.as_ident().unwrap().lexeme;

                            // fields win over impls. method dispatch happens @ call
                            let field = match solver.adts[aid].as_singular() {
                                Some(Variant::Struct(s)) => {
                                    s.fields.get(name).map(|f| (f.ty.clone(), f.dec))
                                }
                                _ => None,
                            };

                            if let Some((ty, dec)) = field {
                                let ty = solver.specialize(&ty, aid, &args);
                                solver.note(right.as_ident().unwrap(), ty.clone(), Some(dec));
                                ty
                            } else {
                                let mut owner = aid;
                                let mut impl_field = pick_method_overload(
                                    solver,
                                    aid,
                                    name,
                                    &lhs,
                                    right.location(),
                                )?;
                                // A variant record reads the methods of its
                                // enum: the value is a value of the enum. A
                                // method that lends `self` stays out, since
                                // it may write another variant to the place.
                                // r[impl lina.variant.method]
                                if impl_field.is_none()
                                    && let Some(parent) = solver.enum_parent(aid)
                                {
                                    let found = pick_method_overload(
                                        solver,
                                        parent,
                                        name,
                                        &lhs,
                                        right.location(),
                                    )?;
                                    if let Some(field) = found
                                        && !solver.lends_self(&field.ty)
                                    {
                                        owner = parent;
                                        impl_field = Some(field);
                                    }
                                }
                                let Some(impl_field) = impl_field else {
                                    Err(FieldNotFound {
                                        src: solver.src(location),
                                        at: location.into(),
                                        field_name: name.clone(),
                                    })?
                                };
                                let dec = impl_field.dec;
                                solver.check_vis(dec, right.location())?;
                                solver.node_decs.insert(id, dec);
                                let member = if let Some(binding) = solver.dec_to_native.get(&dec) {
                                    let sig = binding.sig.clone();
                                    solver
                                        .instantiate_native(&sig, Some((&lhs, left.location())))?
                                } else {
                                    solver.specialize_at(&impl_field.ty, owner, &args, right.location())
                                };
                                // an associated const reads fine through a value, but a
                                // method only exists as a call's callee
                                if solver.non_value != Some(id)
                                    && matches!(member.clone().normalized(solver), Ty::Fn(_))
                                {
                                    return Err(MethodIsNotAValue {
                                        src: solver.src(right.location()),
                                        at: right.location().into(),
                                    }
                                    .into());
                                }
                                solver.note(right.as_ident().unwrap(), member.clone(), Some(dec));
                                member
                            }
                        }
                    }
                };

                if opt && !matches!(result, Ty::Fn(_)) {
                    Ok(Ty::Option(Box::new(result)))
                } else {
                    Ok(result)
                }
            }

            Access::Identity { .. } => {
                unreachable!("Access::Identity is never produced by the parser")
            }
            Access::DoubleColon { left, right } => {
                // `Self::member` inside a pact default resolves against the contextual pact.
                // There's no explicit `Pact::member` form -- concrete access goes
                // through the adt name.
                if let ExprKind::Ident(ident) = left.kind()
                    && ident.is_identity()
                    && let Some(pid) = solver.pact_self
                {
                    let pact = &solver.pacts[pid];
                    if pact.constants.contains_key(&right.lexeme) {
                        // a default body is compiled once and shared by every impl, so `Self`
                        // is still the abstract pact here and there's no single constant to
                        // point at -- same limitation as reaching one through a value
                        Err(PactConstantNotDispatchable {
                            src: solver.src(right.location),
                            at: right.location.into(),
                            member: right.lexeme.clone(),
                            via: "Self".into(),
                        }
                        .into())
                    } else if let Some((header, _)) = pact.functions.get(&right.lexeme) {
                        let header = header.clone();
                        Ok(solver.instantiate_pact_fn(&header, &Ty::Skolem(pid)))
                    } else {
                        Err(FieldNotFound {
                            src: solver.src(right.location),
                            at: right.location.into(),
                            field_name: right.lexeme.clone(),
                        }
                        .into())
                    }
                } else {
                    handle_adt_access(id, solver, left, right)
                }
            }
        }
    }
}

impl Solve for Block {
    fn solve(&self, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        solver.ribs.push_block();
        let narrow_len = solver.active_narrows.len();
        solver.hoist_block_consts(&self.body);
        let mut diverged = false;
        for stmt in &self.body {
            solver.paths_before_stmt(stmt);
            solver.visit_stmt(stmt)?;
            solver.paths_after_stmt(stmt);
            if let StmtKind::Expr(e) = stmt.kind()
                && matches!(e.query(solver)?, Ty::Never)
            {
                diverged = true;
            }
        }
        let yielded = self
            .yielded_expr
            .as_ref()
            .map(|v| v.query(solver))
            .transpose()?;
        let ty = if diverged {
            Ty::Never
        } else {
            yielded.unwrap_or(Ty::Unit)
        };
        solver.active_narrows.truncate(narrow_len);
        solver.ribs.pop();
        Ok(ty)
    }
}

impl Solve for Break {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let ty = self
            .value
            .as_ref()
            .map_or(Ok(Ty::Unit), |v| v.query(solver))?;
        let src = solver.src(location);
        solver.with_loop_mut(
            || {
                BreakOutsideLoop {
                    src: src.clone(),
                    at: location.into(),
                }
                .into()
            },
            |solver, loop_data| {
                solver
                    .regsiter_loop_control_flow_ty(ty, &mut loop_data.break_ty)
                    .map_err(|e| e.into_type_mismatch(solver, location))
            },
        )?;
        Ok(Ty::Never)
    }
}

impl Solve for Call {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        // `r?.m()` on a result calls `m` on `r?` (r[impl lina.propagate.result-chain])
        if let ExprKind::Access(Access::Dot {
            left,
            right,
            kind: AccessKind::Option,
        }) = self.left.kind()
            && let Some(recv) = result_chain_receiver(solver, left)?
        {
            let method = Expr::new(
                ExprKind::Access(Access::Dot {
                    left: recv,
                    right: right.clone(),
                    kind: AccessKind::Direct,
                }),
                self.left.location(),
            );
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: method,
                    arguments: self.arguments.clone(),
                }),
                location,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        // `E::parse(s)` and `e.name()` on a data-free enum (r[impl lina.enum.text])
        if let Some(rewritten) = derived_enum_call(self, location, solver)? {
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        // `s with { a.b.c = v }` deep functional record updates.
        // r[impl lina.cinch5.deep-update]
        if let Some(ty) = crate::paths_literals::solve_deep_update_call(self, id, location, solver)? {
            return Ok(ty);
        }
        // a failed call whose argument is a comma-grouped number written with
        // no space (`clamp(x,100,200)`) says so: grouping applies in a call
        // too, so `100,200` was one number (r[impl lina.num.group-hint])
        // `x.plus(a)` on `x: T` with two instances of one pact among its
        // bounds: the argument picks (r[impl lina.pact.params.pick])
        if let ExprKind::Access(Access::Dot { .. }) = self.left.kind()
            && let [arg] = self.arguments.as_slice()
            && arg.name.is_none()
        {
            solver.call_args.insert(self.left.id(), arg.value.clone());
        }
        let ty = solve_call(self, id, location, solver)
            .map_err(|e| grouped_number_hint(self, solver, e))?;
        solver
            .settle_assoc()
            .map_err(|e| e.into_type_mismatch(solver, location))?;
        Ok(ty)
    }
}

/// The hint a failed call adds when an argument, or an element of a list
/// literal argument, is a number written with a comma group and no space:
/// "`100,200` is one number here; write `100, 200` for two".
fn grouped_number_hint(call: &Call, solver: &Solver, e: Error) -> Error {
    fn grouped<'a>(expr: &'a Expr, solver: &Solver, out: &mut Vec<String>) {
        match expr.kind() {
            ExprKind::Literal(Literal::Int(_) | Literal::Float(_)) => {
                let src = solver.src(expr.location());
                let span = expr.location().span();
                if let Some(text) = src.inner().get(span.start()..span.end())
                    && text.contains(',')
                    && !text.contains(", ")
                {
                    out.push(text.to_string());
                }
            }
            ExprKind::Literal(Literal::Array(items)) => {
                for item in items {
                    grouped(item, solver, out);
                }
            }
            _ => {}
        }
    }
    let mut found = vec![];
    for arg in &call.arguments {
        grouped(&arg.value, solver, &mut found);
    }
    match found.first() {
        Some(text) => {
            let split = text.replacen(',', ", ", 1);
            e.wrap_err(format!(
                "`{text}` is one number here; write `{split}` for two"
            ))
        }
        None => e,
    }
}

/// The arguments of `f(…)` packed as one `Args` when `f`'s type implements
/// std's `Callable` (its `call` is a `Callable` member) or is a param a
/// `Callable` bounds: none is `()`, one is itself, more are a tuple. `None`
/// leaves the plain `call` rewrite (L12) or an ordinary call.
fn callable_args(solver: &Solver, ty: &Ty, call: &Call, location: Location) -> Option<Expr> {
    let is_callable = |p: &shared::PactId| {
        let base = solver.inst_of.get(p).map(|(b, _)| *b).unwrap_or(*p);
        solver.pacts[base].name == "Callable"
    };
    let ok = match ty {
        Ty::Adt(aid, _) | Ty::Identity(aid, _) => solver.adts[*aid]
            .impls
            .get("call")
            .and_then(|f| solver.member_pact.get(&f.dec))
            .is_some_and(is_callable),
        Ty::Param(p) => solver.param_bounds.get(p).is_some_and(|bs| {
            bs.iter()
                .any(|b| solver.pact_closure(*b).iter().any(is_callable))
        }),
        _ => false,
    };
    if !ok || call.arguments.iter().any(|a| a.name.is_some()) {
        return None;
    }
    let mut args: Vec<Expr> = call.arguments.iter().map(|a| a.value.clone()).collect();
    Some(match args.len() {
        0 => Expr::new(ExprKind::Literal(Literal::Unit), location),
        1 => args.pop().unwrap(),
        _ => Expr::new(ExprKind::Literal(Literal::Tuple(args)), location),
    })
}

/// The enum a bare capitalized name at `id` fills, when its slot expects an
/// enum with that variant (r[impl lina.enum.bare]).
fn bare_variant_slot(solver: &Solver, id: NodeId, name: &str) -> Option<AdtId> {
    let hint = solver.record_hints.get(&id)?;
    solver.enum_with_variant(hint, name)
}

/// A tuple whose members are all numbers, strings, bools or such tuples: `__val_cmp` orders
/// it item by item.
fn orderable_tuple(ty: &Ty) -> bool {
    fn member(t: &Ty) -> bool {
        match t {
            Ty::Int | Ty::Float | Ty::Str | Ty::Bool => true,
            Ty::Tuple(items) => items.iter().all(member),
            _ => false,
        }
    }
    matches!(ty, Ty::Tuple(items) if items.iter().all(member))
}

// r[impl lina.array.lane-tree]
// Rebuild scalar calls under a single loop. Accept only stable leaves:
// arbitrary arguments and reductions keep their evaluation point.
fn lane_tree(root: &Call, result: &Ty, id: NodeId, at: Location, solver: &mut Solver) -> Result<Option<Expr>> {
    fn ident(name: &str, at: Location) -> Expr {
        Expr::new(ExprKind::Ident(Ident::new(name, at)), at)
    }
    fn apply(name: &str, args: Vec<Expr>, at: Location) -> Expr {
        Expr::new(ExprKind::Call(Call {
            left: ident(name, at),
            arguments: args.into_iter().map(|value| Argument { name: None, value }).collect(),
        }), at)
    }
    // Keep an axis per trailing dimension. A singleton supplies its
    // first element, shorter ranks skip outer axes altogether.
    struct Plan<'a> {
        lane: &'a str,
        sizes: Vec<Option<Expr>>,
        reuse: Option<Expr>,
        result: &'a Ty,
    }
    fn sub(left: Expr, key: Expr, at: Location) -> Expr {
        Expr::new(ExprKind::Access(Access::Square { left, key, kind: AccessKind::Direct }), at)
    }
    fn visit(c: &Call, p: &mut Plan, solver: &mut Solver) -> Result<Option<Expr>> {
        let Some(name) = c.left.as_ident() else { return Ok(None) };
        if !solver.ribs.resolve(name).is_some_and(|d| solver.lane_arithmetic.contains(&d)) {
            return Ok(None)
        }
        let mut args = vec![];
        for a in &c.arguments {
            if a.name.is_some() { return Ok(None) }
            let at = a.value.location();
            let (base, gather) = match a.value.kind() {
                ExprKind::Call(inner) => {
                    let Some(x) = visit(inner,p,solver)? else { return Ok(None) };
                    args.push(x);
                    continue;
                }
                ExprKind::Literal(Literal::Int(_) | Literal::Float(_)) => {
                    args.push(a.value.clone());
                    continue;
                }
                ExprKind::Ident(_) => (&a.value, None),
                // Only move a leading gather. A later one could trap
                // before a shape error in the left operand.
                ExprKind::Access(Access::Square { left, key, kind: AccessKind::Direct })
                    if p.sizes.is_empty() && left.as_ident().is_some() && key.as_ident().is_some()
                    && matches!(left.query(solver)?.normalized(solver), Ty::Array(t,_) if matches!(*t,Ty::Int|Ty::Float))
                    && matches!(key.query(solver)?.normalized(solver), Ty::Array(t,_) if matches!(*t,Ty::Int))
                    => (key, left.as_ident()),
                _ => return Ok(None),
            };
            let i = base.as_ident().unwrap();
            let mut ty = base.query(solver)?.normalized(solver);
            let mut rank = 0;
            while let Ty::Array(t,_) = ty { rank += 1; ty = *t; }
            if !matches!(ty,Ty::Int|Ty::Float) { return Ok(None) }
            // Each use needs fresh node identities. A shape expression
            // and a lane read run in different closure scopes.
            let path = |start: usize| {
                let mut value = ident(&i.lexeme,at);
                for axis in (start..rank).rev() {
                    let k = ident(&format!("{}_{axis}",p.lane),at);
                    value = apply("__axis_at",vec![value,k],at);
                }
                value
            };
            if rank == 1 && gather.is_none() && &ty == p.result && p.reuse.is_none() {
                p.reuse = Some(ident(&i.lexeme, at));
            }
            if rank > p.sizes.len() { p.sizes.resize(rank,None); }
            for axis in (0..rank).rev() {
                let extent = if let Some(src) = gather {
                    apply("__axis_checked_size",vec![ident(&src.lexeme,at), path(axis+1)],at)
                } else { apply("__axis_size",vec![path(axis+1)],at) };
                p.sizes[axis] = Some(match p.sizes[axis].take() {
                    None => extent,
                    Some(n) => apply("__axis_join", vec![n,extent],at),
                });
            }
            let mut value = if rank == 0 { path(0) } else {
                let len = Expr::new(ExprKind::Call(Call {
                    left: Expr::new(ExprKind::Access(Access::Dot {
                        left: path(1), right: ident("len", at), kind: AccessKind::Direct,
                    }), at),
                    arguments: vec![],
                }), at);
                let key = Expr::new(ExprKind::Evaluation(Evaluation {
                    left: ident(&format!("{}_0",p.lane), at), op: EvaluationOp::Modulo, right: len,
                }),at);
                sub(path(1),key,at)
            };
            if let Some(src) = gather { value = sub(ident(&src.lexeme,at),value,at); }
            args.push(value);
        }
        Ok(Some(apply(&name.lexeme,args,c.left.location())))
    }
    if !root.arguments.iter().any(|a| matches!(a.value.kind(), ExprKind::Call(_) | ExprKind::Access(Access::Square { .. }))) { return Ok(None) }
    let lane = format!("$axis{}",id.index());
    let mut p = Plan { lane: &lane, sizes: vec![], reuse: None, result };
    let Some(mut body) = visit(root,&mut p,solver)? else { return Ok(None) };
    let rank = p.sizes.len();
    if rank == 0 { return Ok(None) }
    for (axis,n) in p.sizes.into_iter().enumerate() {
        let closure = Expr::new(ExprKind::Closure(Closure {
            parameters: vec![Binding {
                left: Pat::new(PatKind::Ident(Ident::new(format!("{lane}_{axis}"),at)),at),
                right: None, annotation: None, optional: false, rest: false, wheres: vec![],
            }],
            body,
            return_type: None,
        }),at);
        body = if rank == 1 && let Some(dst) = p.reuse.take() {
            let reuse = Expr::new(ExprKind::Literal(Literal::False),at);
            apply("__axis_into",vec![dst,reuse,n.unwrap(),closure],at)
        } else { apply("__axis_collect",vec![n.unwrap(),closure],at) };
    }
    Ok(Some(body))
}

fn solve_call(this: &Call, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
    // `n.sqrt()` on an `int`: `int` has no `sqrt`, `float` does, so the receiver widens --
    // `n.to_float().sqrt()` (r[impl lina.num.widen])
    if let ExprKind::Access(Access::Dot { left, right, kind: AccessKind::Direct }) = this.left.kind()
        && let Some(name) = right.as_ident()
        && let (Some(int), Some(float)) =
            (solver.builtin_adt(&Ty::Int), solver.builtin_adt(&Ty::Float))
        && !solver.adts[int].impls.contains_key(&name.lexeme)
        && solver.adts[float].impls.contains_key(&name.lexeme)
        && matches!(left.query(solver)?.normalized(solver), Ty::Int)
    {
        let at = location;
        let receiver = Expr::new(
            ExprKind::Call(Call {
                left: Expr::new(
                    ExprKind::Access(Access::Dot {
                        left: left.clone(),
                        right: Expr::new(ExprKind::Ident(Ident::new("to_float", at)), at),
                        kind: AccessKind::Direct,
                    }),
                    at,
                ),
                arguments: vec![],
            }),
            at,
        );
        let rewritten = Expr::new(
            ExprKind::Call(Call {
                left: Expr::new(
                    ExprKind::Access(Access::Dot {
                        left: receiver,
                        right: right.clone(),
                        kind: AccessKind::Direct,
                    }),
                    at,
                ),
                arguments: this.arguments.clone(),
            }),
            at,
        );
        let ty = rewritten.query(solver)?;
        solver.rewrites.insert(id, rewritten);
        return Ok(ty);
    }
    // `Note(s)` where enum `Op` is expected: `Op::Note(s)`, the arguments
    // as the variant's payload (r[impl lina.enum.bare])
    if let Some(ident) = this.left.as_ident()
        && let Some(eid) = bare_variant_slot(solver, id, &ident.lexeme)
    {
        solver.refuse_bare_clash(ident, eid)?;
        let named = this.arguments.iter().filter(|a| a.name.is_some()).count();
        let payload = if this.arguments.is_empty() {
            parse::AtomPayload::None
        } else if named == this.arguments.len() {
            parse::AtomPayload::Named(
                this.arguments
                    .iter()
                    .map(|a| (a.name.clone().unwrap(), a.value.clone()))
                    .collect(),
            )
        } else {
            parse::AtomPayload::Positional(this.arguments.iter().map(|a| a.value.clone()).collect())
        };
        let atom = Expr::new(
            ExprKind::Atom(parse::Atom::new(ident.clone(), payload)),
            location,
        );
        solver.note_record_hint(atom.id(), Ty::adt(eid));
        let ty = atom.query(solver)?;
        solver.rewrites.insert(id, atom);
        return Ok(ty);
    }
    // `v(…)` on a value whose type has `fn call(this, …)` is `v.call(…)`;
    // a type name called stays its constructor (r[impl lina.call.call-method])
    if let Some(ident) = this.left.as_ident()
        && let Some(dec) = solver.ribs.resolve(ident)
        && matches!(
            solver.decs[dec].kind,
            DecKind::Local | DecKind::Global | DecKind::LoopVar
        )
    {
        let ty = this.left.query(solver)?.normalized(solver);
        // `f(a, b)` on a value whose type implements `Callable<(A, B)>`, or
        // on `f: F` under `F: Callable<…>`: `f.call((a, b))`, the arguments
        // packed as the pact's one `Args` (r[impl lina.callable])
        if let Some(packed) = callable_args(solver, &ty, this, location) {
            let at = location;
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(
                        ExprKind::Access(Access::Dot {
                            left: this.left.clone(),
                            right: Expr::new(ExprKind::Ident(Ident::new("call", at)), at),
                            kind: parse::AccessKind::Direct,
                        }),
                        at,
                    ),
                    arguments: vec![Argument {
                        name: None,
                        value: packed,
                    }],
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        if let Ty::Adt(aid, _) | Ty::Identity(aid, _) = ty
            && solver.adts[aid]
                .impls
                .get("call")
                .is_some_and(|f| matches!(&f.ty, Ty::Fn(h) if h.is_method))
        {
            let at = location;
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(
                        ExprKind::Access(Access::Dot {
                            left: this.left.clone(),
                            right: Expr::new(ExprKind::Ident(Ident::new("call", at)), at),
                            kind: parse::AccessKind::Direct,
                        }),
                        at,
                    ),
                    arguments: this.arguments.clone(),
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
    }
    // combinators over anything that iterates: a pull (`() -> T?`), or a
    // value whose type has `iter()` and no method of the name itself.
    // `to_list()` is the one conversion, also on a list.
    // r[impl lina.iter.combinators]
    if let ExprKind::Access(Access::Dot {
        left: recv, right, ..
    }) = this.left.kind()
        && let Some(name) = right.as_ident().map(|i| i.lexeme.clone())
        && let Some(helper) = match name.as_str() {
            "map" | "each" => Some("__pull_map"),
            "filter" | "where" => Some("__pull_filter"),
            "fold" | "collapse" => Some("__pull_fold"),
            "find" => Some("__pull_find"),
            "any" => Some("__pull_any"),
            "all" => Some("__pull_all"),
            "enumerate" => Some("__pull_enumerate"),
            "zip" => Some("__pull_zip"),
            "flat_map" => Some("__pull_flat_map"),
            "to_list" => Some("__pull_to_list"),
            _ => None,
        }
        && this.arguments.iter().all(|a| a.name.is_none())
    {
        let recv_ty = recv.query(solver)?.normalized(solver);
        let at = location;
        let iter_of = |e: &Expr| -> Expr {
            let at = e.location();
            Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(
                        ExprKind::Access(Access::Dot {
                            left: e.clone(),
                            right: Expr::new(ExprKind::Ident(Ident::new("iter", at)), at),
                            kind: parse::AccessKind::Direct,
                        }),
                        at,
                    ),
                    arguments: vec![],
                }),
                at,
            )
        };
        let has_iter = |s: &Solver, t: &Ty| s.walks_by_iter(t);
        let is_pull = |t: &Ty| matches!(t, Ty::Fn(h) if h.parameters.is_empty() && matches!(h.return_ty.as_ref(), Ty::Option(_)));
        // a type's own method of the name wins: a list keeps its `map`
        let own = match &recv_ty {
            Ty::Adt(aid, _) | Ty::Identity(aid, _) => solver.adts[*aid].impls.contains_key(&name),
            Ty::Array(..) => true,
            // a bound whose pact declares the member: dispatch through
            // it, so an impl's own `map` answers
            Ty::Param(p) => solver.param_bounds.get(p).is_some_and(|bounds| {
                bounds.iter().any(|b| {
                    solver
                        .pact_closure(*b)
                        .into_iter()
                        .any(|q| solver.pacts[q].functions.contains_key(&name))
                })
            }),
            other => solver
                .builtin_adt(other)
                .is_some_and(|aid| solver.adts[aid].impls.contains_key(&name)),
        };
        let zip_is_policy = name == "zip"
            && this.arguments.len() == 2
            && {
                let last = &this.arguments[1].value;
                crate::zip_check::policy_kind_from_expr(last).is_some()
                    || (!matches!(last.kind(), ExprKind::Closure(_))
                        && last.query(solver).ok().is_some_and(|t| {
                            let norm = t.normalized(solver);
                            crate::zip_check::is_zip_policy_ty(solver, &norm)
                        }))
            };
        let is_stream_or_posts = match &recv_ty {
            Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
                matches!(solver.adts[*aid].name.as_str(), "Stream" | "Posts")
            }
            _ => false,
        };
        let source = if is_pull(&recv_ty) {
            Some(recv.clone())
        } else if zip_is_policy
            && !matches!(&recv_ty, Ty::Array(..))
            && !is_stream_or_posts
            && has_iter(solver, &recv_ty)
        {
            Some(iter_of(recv))
        } else if !own && has_iter(solver, &recv_ty) {
            Some(iter_of(recv))
        } else {
            None
        };
        let pull_helper = if zip_is_policy {
            "__pull_zip_policy"
        } else {
            helper
        };
        let helper = match (&recv_ty, name.as_str()) {
            (Ty::Array(..), "to_list") => Some(("__list_to_list", recv.clone())),
            _ => source.map(|s| (pull_helper, s)),
        };
        if let Some((helper, source)) = helper {
            let mut arguments = vec![Argument {
                name: None,
                value: source,
            }];
            for a in &this.arguments {
                // `zip`'s other side iterates the same way. Only `zip`
                // reads its argument here: a closure solved before the
                // pull has no type for its parameter (`|c| c.len()`)
                let zips = name == "zip" && {
                    let ty = a.value.query(solver)?.normalized(solver);
                    has_iter(solver, &ty)
                };
                let value = if zips {
                    iter_of(&a.value)
                } else {
                    a.value.clone()
                };
                arguments.push(Argument { name: None, value });
            }
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(ExprKind::Ident(Ident::new(helper, at)), at),
                    arguments,
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
    }
    // `xs.sorted()`, `.max()`, `.min()` on a list of an `Ord` type, and
    // `sorted_by`/`max_by`/`min_by` on any list, call the std helpers
    // over `Ord` (protocols.mim). r[impl lina.list.sort-ord]
    if let ExprKind::Access(Access::Dot {
        left: recv, right, ..
    }) = this.left.kind()
        && let Some(name) = right.as_ident().map(|i| i.lexeme.clone())
        && matches!(
            (name.as_str(), this.arguments.len()),
            ("sorted" | "max" | "min", 0) | ("sorted_by" | "max_by" | "min_by", 1)
        )
        && this.arguments.iter().all(|a| a.name.is_none())
    {
        let recv_ty = recv.query(solver)?.normalized(solver);
        let helper = match (&recv_ty, name.as_str()) {
            (Ty::Array(elem, _), "sorted" | "max" | "min") => {
                match elem.as_ref().clone().normalized(solver) {
                    Ty::Adt(aid, _) | Ty::Identity(aid, _)
                        if solver.implements_named(aid, "Ord") =>
                    {
                        Some(match name.as_str() {
                            "sorted" => "__sorted_ord",
                            "max" => "__max_ord",
                            _ => "__min_ord",
                        })
                    }
                    _ => None,
                }
            }
            (Ty::Array(..), "sorted_by") => Some("__sorted_by"),
            (Ty::Array(..), "max_by") => Some("__max_by"),
            (Ty::Array(..), "min_by") => Some("__min_by"),
            _ => None,
        };
        // a list of tuples orders item by item (r[impl lina.list.tuple-ord])
        let tuple_helper = match (&recv_ty, name.as_str()) {
            (Ty::Array(elem, _), "sorted" | "max" | "min") if this.arguments.is_empty() => {
                let elem = elem.as_ref().clone().normalized(solver);
                orderable_tuple(&elem).then(|| match name.as_str() {
                    "sorted" => "__list_sort_by_cmp",
                    "max" => "__max_cmp",
                    _ => "__min_cmp",
                })
            }
            _ => None,
        };
        if let Some(helper) = tuple_helper {
            let at = location;
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(ExprKind::Ident(Ident::new(helper, at)), at),
                    arguments: vec![
                        Argument { name: None, value: recv.clone() },
                        Argument {
                            name: None,
                            value: Expr::new(ExprKind::Ident(Ident::new("__val_order", at)), at),
                        },
                    ],
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        // a key that is a tuple of orderable items orders item by item, as
        // `sorted()` on a list of tuples does: `xs.sorted_by(|r| (r.score, r.id))`
        // (r[impl lina.list.tuple-key]). The key fn solves first, its parameter
        // typed by the list's element, so its result type picks the helper.
        if let (Ty::Array(elem, _), "sorted_by" | "max_by" | "min_by") = (&recv_ty, name.as_str()) {
            let key_fn = &this.arguments[0].value;
            let elem = elem.as_ref().clone().normalized(solver);
            let key = Ty::Vid(solver.vid());
            let want = Ty::Fn(FnHeader::new(
                vec![FnParam::new(None, elem, false)],
                key,
                false,
            ));
            solver.hint_records(key_fn, &want);
            let key_ty = match key_fn.query(solver)?.normalized(solver) {
                Ty::Fn(header) => header.return_ty.as_ref().clone().normalized(solver),
                _ => Ty::Unit,
            };
            if orderable_tuple(&key_ty) {
                let helper = match name.as_str() {
                    "sorted_by" => "__sorted_by_cmp",
                    "max_by" => "__max_by_cmp",
                    _ => "__min_by_cmp",
                };
                let at = location;
                let rewritten = Expr::new(
                    ExprKind::Call(Call {
                        left: Expr::new(ExprKind::Ident(Ident::new(helper, at)), at),
                        arguments: vec![
                            Argument {
                                name: None,
                                value: recv.clone(),
                            },
                            Argument {
                                name: None,
                                value: key_fn.clone(),
                            },
                            Argument {
                                name: None,
                                value: Expr::new(
                                    ExprKind::Ident(Ident::new("__val_order", at)),
                                    at,
                                ),
                            },
                        ],
                    }),
                    at,
                );
                let ty = rewritten.query(solver)?;
                solver.rewrites.insert(id, rewritten);
                return Ok(ty);
            }
        }
        if let Some(helper) = helper {
            let at = location;
            let mut arguments = vec![Argument {
                name: None,
                value: recv.clone(),
            }];
            arguments.extend(this.arguments.iter().cloned());
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(ExprKind::Ident(Ident::new(helper, at)), at),
                    arguments,
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
    }
    // `xs.running(f)`, `xs.running(from = init, f)`, `xs.running_back(f)`,
    // `xs.table(ys, f)`, `xs.zip(ys, f)`, `xs.collapse(f)` (and their `@glyph`
    // and weak `@alias` spellings). User-defined methods on the receiver win.
    // Check candidate name/arity BEFORE querying `recv` so subscript `.remove()`
    // on write-only/remove-only subscripts never triggers a `get` check.
    if let ExprKind::Access(Access::Dot {
        left: recv, right, kind: AccessKind::Direct,
    }) = this.left.kind()
        && let Some(ident) = right.as_ident()
        && matches!(this.arguments.len(), 1 | 2 | 3)
    {
        let raw_name = ident.lexeme.clone();
        let arr_aid = solver.builtin_adt(&Ty::array(Ty::Unit));
        let arr_native_has = arr_aid.is_some_and(|a| {
            solver.adts[a].impls.contains_key(&raw_name)
                || Solver::impl_vs16(&solver.adts[a].impls, &raw_name).is_some()
        });
        let (canon, linked) = if arr_native_has {
            (raw_name.clone(), None)
        } else if let Some(a) = arr_aid
            && let Some(link) = solver
                .lookup_name_link(crate::LinkScope::Type(a), &raw_name)
                .cloned()
        {
            (link.canonical.clone(), Some((link.is_glyph, link.canonical)))
        } else {
            (raw_name.clone(), None)
        };
        let is_combinator_candidate = matches!(
            (canon.as_str(), this.arguments.len()),
            ("running", 1 | 2)
                | ("running_back" | "collapse", 1)
                | ("table", 2)
                | ("zip", 2 | 3)
        );
        if is_combinator_candidate {
            let recv_ty = recv.query(solver)?.normalized(solver);
            if matches!(&recv_ty, Ty::Array(..)) {
                let rewrite_target: Option<(&'static str, Vec<Argument>)> = match (
                    canon.as_str(),
                    this.arguments.as_slice(),
                ) {
                    ("running", [f]) if f.name.is_none() => Some((
                        "__list_running",
                        vec![Argument { name: None, value: recv.clone() }, f.clone()],
                    )),
                    ("running", [a, b]) => {
                        let seed_and_fn = match (&a.name, &b.name) {
                            (None, None) => Some((a, b)),
                            (Some(n), None) if n.lexeme == "from" => Some((a, b)),
                            (None, Some(n)) if n.lexeme == "from" => Some((b, a)),
                            _ => None,
                        };
                        seed_and_fn.map(|(seed, f)| {
                            (
                                "__list_running_from",
                                vec![
                                    Argument { name: None, value: recv.clone() },
                                    Argument { name: None, value: seed.value.clone() },
                                    Argument { name: None, value: f.value.clone() },
                                ],
                            )
                        })
                    }
                    ("running_back", [f]) if f.name.is_none() => Some((
                        "__list_running_back",
                        vec![Argument { name: None, value: recv.clone() }, f.clone()],
                    )),
                    ("table", [ys, f]) if ys.name.is_none() && f.name.is_none() => Some((
                        "__list_table",
                        vec![
                            Argument { name: None, value: recv.clone() },
                            ys.clone(),
                            f.clone(),
                        ],
                    )),
                    ("zip", [ys, second]) if ys.name.is_none() && second.name.is_none() => {
                        let is_policy =
                            crate::zip_check::policy_kind_from_expr(&second.value).is_some()
                                || (!matches!(second.value.kind(), ExprKind::Closure(_))
                                    && second.value.query(solver).ok().is_some_and(|t| {
                                        let norm = t.normalized(solver);
                                        crate::zip_check::is_zip_policy_ty(solver, &norm)
                                    }));
                        let helper = if is_policy {
                            "__list_zip_policy"
                        } else {
                            "__list_zip_with"
                        };
                        Some((
                            helper,
                            vec![
                                Argument {
                                    name: None,
                                    value: recv.clone(),
                                },
                                ys.clone(),
                                second.clone(),
                            ],
                        ))
                    }
                    ("zip", [ys, f, policy])
                        if ys.name.is_none() && f.name.is_none() && policy.name.is_none() =>
                    {
                        Some((
                            "__list_zip_with_policy",
                            vec![
                                Argument {
                                    name: None,
                                    value: recv.clone(),
                                },
                                ys.clone(),
                                f.clone(),
                                policy.clone(),
                            ],
                        ))
                    }
                    ("collapse", [f]) if f.name.is_none() => Some((
                        "__list_collapse_1",
                        vec![Argument { name: None, value: recv.clone() }, f.clone()],
                    )),
                    _ => None,
                };
                if let Some((helper, arguments)) = rewrite_target {
                    if let Some((false, canonical)) = linked {
                        solver.note_alias_use(ident.location, &raw_name, &canonical);
                    }
                    let at = location;
                    let rewritten = Expr::new(
                        ExprKind::Call(Call {
                            left: Expr::new(ExprKind::Ident(Ident::new(helper, at)), at),
                            arguments,
                        }),
                        at,
                    );
                    let ty = rewritten.query(solver)?;
                    solver.rewrites.insert(id, rewritten);
                    return Ok(ty);
                }
            } else if canon == "zip"
                && let [other, policy] = this.arguments.as_slice()
                && other.name.is_none()
                && policy.name.is_none()
                && let Ty::Adt(recv_aid, _) | Ty::Identity(recv_aid, _) = &recv_ty
            {
                let recv_name = solver.adts[*recv_aid].name.clone();
                if matches!(recv_name.as_str(), "Stream" | "Posts") {
                    let other_ty = other.value.query(solver)?.normalized(solver);
                    if let Ty::Adt(other_aid, _) | Ty::Identity(other_aid, _) = &other_ty {
                        let other_name = solver.adts[*other_aid].name.as_str();
                        let helper = match (recv_name.as_str(), other_name) {
                            ("Stream", "Stream") => Some("__stream_zip_stream_policy"),
                            ("Stream", "Posts") => Some("__stream_zip_posts_policy"),
                            ("Posts", "Stream") => Some("__posts_zip_stream_policy"),
                            ("Posts", "Posts") => Some("__posts_zip_posts_policy"),
                            _ => None,
                        };
                        if let Some(helper) = helper {
                            let at = location;
                            let rewritten = Expr::new(
                                ExprKind::Call(Call {
                                    left: Expr::new(ExprKind::Ident(Ident::new(helper, at)), at),
                                    arguments: vec![
                                        Argument {
                                            name: None,
                                            value: recv.clone(),
                                        },
                                        other.clone(),
                                        policy.clone(),
                                    ],
                                }),
                                at,
                            );
                            let ty = rewritten.query(solver)?;
                            solver.rewrites.insert(id, rewritten);
                            return Ok(ty);
                        }
                    }
                }
            }
        }
    }
    // `xs.last()`, `xs.take(n)`, `d.copy()`, …: the everyday list and dict helpers live
    // in shipped Lina (`array_ops.lina`), so the method call becomes a helper call.
    // A native of the same name on the receiver's type wins.
    // r[impl lina.list.prelude]
    if let ExprKind::Access(Access::Dot {
        left: recv, right, kind: AccessKind::Direct,
    }) = this.left.kind()
        && let Some(raw_ident) = right.as_ident()
        && this.arguments.iter().all(|a| a.name.is_none())
    {
        let raw_name = raw_ident.lexeme.clone();
        let helper_arity = |n: &str| match n {
            "first" | "last" | "unique" | "copy" | "columns" | "where" | "key" | "ok" => Some(0),
            "segmented_scan" | "segmented_reduce" => Some(2),
            "index_of" | "membership" | "searchsorted" | "find_index" => Some(1),
            "slice" => Some(3),
            "count" | "take" | "drop" | "group_by" | "count_by" | "position" | "windows"
            | "chunks" | "sort_by_cmp" => Some(1),
            _ => None,
        };
        let arr_aid = solver.builtin_adt(&Ty::array(Ty::Unit));
        let arr_link = arr_aid.and_then(|a| {
            solver
                .lookup_name_link(crate::LinkScope::Type(a), &raw_name)
                .cloned()
        });
        let could_match = helper_arity(&raw_name) == Some(this.arguments.len())
            || arr_link
                .as_ref()
                .is_some_and(|l| helper_arity(&l.canonical) == Some(this.arguments.len()));
        if could_match {
            let recv_ty = recv.query(solver)?.normalized(solver);
            let aid = solver.builtin_adt(&recv_ty);
            let native_has = |solver: &Solver, ty: &Ty| {
                solver.builtin_adt(ty).is_some_and(|a| {
                    solver.adts[a].impls.contains_key(&raw_name)
                        || Solver::impl_vs16(&solver.adts[a].impls, &raw_name).is_some()
                })
            };
            let (name, linked) = if !native_has(solver, &recv_ty)
                && let Some(a) = aid
                && let Some(link) = solver
                    .lookup_name_link(crate::LinkScope::Type(a), &raw_name)
                    .cloned()
            {
                (link.canonical.clone(), Some((link.is_glyph, link.canonical)))
            } else {
                (raw_name.clone(), None)
            };
            if helper_arity(&name) == Some(this.arguments.len()) {
                let helper = match &recv_ty {
                    Ty::Array(elem, _) if name == "columns" && let Ty::Adt(aid, _) = elem.as_ref() => {
                        let derived = format!("__columns_{}", solver.adts[*aid].name);
                        Some(if solver.ribs.resolve(&Ident::new(derived.clone(), location)).is_some() {
                            derived
                        } else {
                            "__list_columns".into()
                        })
                    }
                    Ty::Array(..) if matches!(name.as_str(),"where" | "slice") || !native_has(solver, &recv_ty) => Some(format!("__list_{name}")),
                    Ty::Dict(..) if name == "copy" && !native_has(solver, &recv_ty) => {
                        Some("__dict_copy".to_string())
                    }
                    // `r.ok()`: a result's value, or `null` for its raise (r[impl lina.result.ok])
                    Ty::Result(_) if name == "ok" => Some("__result_ok".to_string()),
                    _ => None,
                };
                if let Some(helper) = helper {
                    if let Some((false, canonical)) = linked {
                        solver.note_alias_use(raw_ident.location, &raw_name, &canonical);
                    }
                    let at = location;
                    let mut arguments = vec![Argument { name: None, value: recv.clone() }];
                    arguments.extend(this.arguments.iter().cloned());
                    let rewritten = Expr::new(
                        ExprKind::Call(Call {
                            left: Expr::new(ExprKind::Ident(Ident::new(helper, at)), at),
                            arguments,
                        }),
                        at,
                    );
                    let ty = rewritten.query(solver)?;
                    solver.rewrites.insert(id, rewritten);
                    return Ok(ty);
                }
            }
        }
    }
    // `print(v)` on a type that implements `Show` prints `v.show()`
    // r[impl lina.protocol.show]
    if this.left.as_ident().is_some_and(|i| i.lexeme == "print")
        && this.arguments.len() == 1
        && this.arguments[0].name.is_none()
        && solver
            .ribs
            .resolve(this.left.as_ident().unwrap())
            .is_some_and(|d| solver.dec_to_native.contains_key(&d))
    {
        let ty = this.arguments[0].value.query(solver)?.normalized(solver);
        if solver.shows(&ty) {
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: this.left.clone(),
                    arguments: vec![Argument {
                        name: None,
                        value: show_call(&this.arguments[0].value),
                    }],
                }),
                location,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
    }
    if let Some(ty) = solver.validate_place_target(id, this, location)? {
        return Ok(ty);
    }
    if let Some(ty) = solver.borrow_place(id, this, location)? {
        return Ok(ty);
    }
    if let Some(ty) = solver.yield_place(id, this, location)? {
        return Ok(ty);
    }
    if let Some(ty) = solver.subscript_removal(id, this, location)? {
        return Ok(ty);
    }

    // `__fn_writes(f)` is `sig!`'s placeholder for the derived write set:
    // `[str]` now, rewritten to the literal once the grades fixpoint
    // settles. r[impl lina.fn.writes]
    if this
        .left
        .as_ident()
        .is_some_and(|i| i.lexeme == "__fn_writes")
    {
        let dec = this
            .arguments
            .first()
            .and_then(|a| a.value.as_ident())
            .and_then(|i| solver.ribs.resolve(i));
        solver.fn_writes_asks.insert(id, (dec, location));
        return Ok(Ty::Array(Box::new(Ty::Str), Len::Unknown));
    }

    // `p.read(..)`/`p.write(..)`/`p.remove(..)` are the descriptor's
    // own calls: the receiver keeps its place type. `method_intercept`
    // can reach the receiver without solving this access first, so the
    // mark lives here, not only in `Access::solve`.
    // r[impl lina.place.field]
    if let ExprKind::Access(Access::Dot { left, right, .. }) = this.left.kind()
        && right
            .as_ident()
            .is_some_and(|i| matches!(i.lexeme.as_str(), "read" | "write" | "remove"))
    {
        solver.raw_places.insert(left.id());
    }

    // `__generator_yield(__yield_value)` hands the pull its value as-is
    // -- when the bound value is a place (`yield &e` bodies annotate
    // `__yield_value: __Place<T>`) the descriptor IS the yielded value,
    // so the ident must not place-read. r[impl lina.generator.place]
    if this
        .left
        .as_ident()
        .is_some_and(|i| i.lexeme == "__generator_yield")
    {
        for argument in &this.arguments {
            solver.raw_places.insert(argument.value.id());
        }
    }

    let adt = match this.left.kind() {
        // `Pact::m(x, …)` names one pact's member: `x` seen as the pact,
        // then `.m(…)`. r[impl lina.pact.member-key]
        ExprKind::Access(Access::DoubleColon { left, right })
            if !this.arguments.is_empty()
                && left.as_ident().is_some_and(|i| {
                    !i.is_identity()
                        && solver
                            .ribs
                            .resolve(i)
                            .is_none_or(|d| matches!(solver.decs[d].kind, DecKind::Pact(_)))
                        && solver.pacts.iter().any(|(_, p)| p.name == i.lexeme)
                }) =>
        {
            let pact = left.as_ident().unwrap().clone();
            let pact_name = pact.lexeme.clone();
            let at = location;
            let recv = Ident::new("__pact_recv", at);
            // a receiver that is not a name binds first, unannotated, so it keeps its
            // own type for `pact_call_self` (r[impl lina.pact.member-self])
            let mut body = Vec::new();
            let arg = this.arguments[0].value.clone();
            let arg = if arg.as_ident().is_some() {
                arg
            } else {
                let tmp = Ident::new("__pact_arg", at);
                body.push(Stmt::new(
                    Let {
                        left: tmp.clone().into(),
                        annotation: None,
                        right: arg,
                        else_branch: None,
                    }
                    .into(),
                    NodeId::new(),
                    at,
                ));
                Expr::new(ExprKind::Ident(tmp), at)
            };
            let recv_node = arg.id();
            body.push(Stmt::new(
                Let {
                    left: recv.clone().into(),
                    annotation: Some(parse::components::Annotation::Ty(pact)),
                    right: arg,
                    else_branch: None,
                }
                .into(),
                NodeId::new(),
                at,
            ));
            let method = Expr::new(
                ExprKind::Access(Access::Dot {
                    left: Expr::new(ExprKind::Ident(Ident::new("__pact_recv", at)), at),
                    right: Expr::new(ExprKind::Ident(right.clone()), right.location),
                    kind: parse::AccessKind::Direct,
                }),
                at,
            );
            let call = Expr::new(
                ExprKind::Call(Call {
                    left: method,
                    arguments: this.arguments[1..].to_vec(),
                }),
                at,
            );
            let rewritten = Expr::new(
                ExprKind::Block(parse::Block {
                    body,
                    yielded_expr: Some(call),
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            let ty = pact_call_self(
                solver,
                &pact_name,
                &right.lexeme,
                recv_node,
                ty,
            );
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        ExprKind::Access(Access::DoubleColon { left, right }) => {
            let adt = match adt_from_type_path(left, solver) {
                Ok(adt) => adt,
                Err(_) => {
                    // `b::Clock::now()` with no `b::Clock` handler in scope
                    if let Some(err) =
                        crate::pact_fx::effect_outside_needs(solver, left, right, location)
                    {
                        return Err(err);
                    }
                    // an unknown head (`missing::f()`) reports itself as undefined
                    let ty = left.query(solver)?.to_string();
                    return Err(NotAStruct {
                        src: solver.src(location),
                        at: location.into(),
                        ty,
                    }
                    .into());
                }
            };

            let lock = &solver.adts[adt];
            if lock.flags.contains(AdtFlags::IS_MODULE) {
                // field.ty is the bare vid for a module item, so normalize to chase it to the
                // actual adt id before we treat it as a constructor target.
                let field_ty = lock
                    .as_struct()
                    .fields
                    .get(&right.lexeme)
                    .map(|f| f.ty.clone());
                field_ty.and_then(|ty| {
                    let layout = *ty.normalized(solver).as_adt()?;
                    Some((
                        layout,
                        solver.adts[layout].as_singular().unwrap().clone(),
                        layout,
                    ))
                })
            } else {
                let variant = lock.variants.get(&right.lexeme).cloned();
                if variant.is_none()
                    && right.lexeme == "default"
                    && !lock.impls.contains_key(&right.lexeme)
                {
                    // `S::default()` — every struct implicitly carries a
                    // zero-arg constructor filling each member with its
                    // type's default. A variant or impl member named
                    // `default` shadows it.
                    return default_ctor(this, id, right, adt, solver);
                }
                if let Some(variant) = &variant {
                    solver.note(right, Ty::adt(adt), variant.dec());
                }
                variant.map(|v| (v.layout().unwrap(), v, adt))
            }
        }
        ExprKind::Ident(ident) => match ident.query(solver)? {
            Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
                let (is_enum, name, singular, variants) = {
                    let adt = &solver.adts[aid];
                    let variants = if adt.flags.contains(AdtFlags::IS_ENUM) {
                        let shown = adt
                            .variants
                            .iter()
                            .take(4)
                            .map(|(n, v)| format!("`{}`", v.ctor(&format!("{}::{n}", adt.name))))
                            .collect::<Vec<_>>()
                            .join(", ");
                        if adt.variants.len() > 4 {
                            format!("{shown}, …")
                        } else {
                            shown
                        }
                    } else {
                        String::new()
                    };
                    (
                        adt.flags.contains(AdtFlags::IS_ENUM),
                        adt.name.clone(),
                        adt.as_singular().cloned(),
                        variants,
                    )
                };
                if is_enum {
                    Err(EnumNotConstructable {
                        src: solver.src(location),
                        at: location.into(),
                        name,
                        variants,
                    })?
                }
                singular.map(|v| (aid, v, aid))
            }
            _ => None,
        },
        _ => None,
    };

    if let Some((layout, variant, adt)) = adt {
        // the ctor spelling the mismatch errors suggest (`Stack(<int>)`,
        // `List::Cons { head = <int> }`) -- computed while `variant` is
        // still the enum; the arms destructure it
        let ctor_spelling = variant.ctor(&solver.adts[layout].name);
        match variant {
            Variant::Tuple(variant) => {
                if let Some(named) = this.arguments.iter().find(|a| a.name.is_some()) {
                    let name = named.name.as_ref().unwrap();
                    Err(UnknownNamedArgument {
                        src: solver.src(name.location),
                        at: name.location.into(),
                        name: name.lexeme.clone(),
                    })?
                }
                // a ctor on a generic adt gets a fresh instantiation of its params --
                // `List::C(1, ...)` and `List::C("x", ...)` pick different `T`s, and the
                // member types are specialized with the same args the result reports
                let adt_ty = solver.instantiated_adt_at(adt, location);
                let ctor_args: Vec<Ty> = match &adt_ty {
                    Ty::Adt(_, args) => args.clone(),
                    _ => vec![],
                };
                let mut args = this.arguments.clone().into_iter().peekable();
                let mut params = variant
                    .members
                    .iter()
                    .map(|m| solver.specialize(m, adt, &ctor_args))
                    .collect::<Vec<_>>()
                    .into_iter();

                loop {
                    match (args.next(), params.next()) {
                        (Some(arg), Some(param)) => arg.value.fulfill_ty(param, solver)?,
                        (Some(_), None) => Err(ExtraTupleMembers {
                            src: solver.src(location),
                            at: location.into(),
                            ctor: Some(format!("`{ctor_spelling}`")),
                        })?,
                        (None, Some(_)) => Err(MissingTupleMembers {
                            src: solver.src(location),
                            at: location.into(),
                            ctor: Some(format!("`{ctor_spelling}`")),
                        })?,
                        _ => break,
                    }
                }

                solver.shadow_expr_ty(this.left.id(), Ty::adt(layout), this.left.location())?;
                let ty = adt_ty.normalized(solver);
                Ok(constructor_result_ty(solver, id, ty, layout, adt))
            }
            // r[impl lina.struct.positional]
            // `Vec2(0, -1)`: the arguments fill the fields in declaration
            // order; a named one (`Vec2(y = -1, x = 0)`) fills its field by name
            Variant::Struct(variant) if !solver.adts[adt].flags.contains(AdtFlags::IS_ENUM) => {
                let names: Vec<String> = variant
                    .fields
                    .0
                    .iter()
                    .filter(|(_, f)| !f.constant)
                    .map(|(n, _)| n.clone())
                    .collect();
                let positional = this.arguments.iter().filter(|a| a.name.is_none()).count();
                if positional > names.len() {
                    Err(ExtraTupleMembers {
                        src: solver.src(location),
                        at: location.into(),
                        ctor: Some(format!("`{ctor_spelling}`")),
                    })?
                }
                let mut keyed: Vec<(FieldKey, &Expr)> = vec![];
                let mut order: Vec<String> = vec![];
                for (i, arg) in this.arguments.iter().enumerate() {
                    let key = match &arg.name {
                        Some(name) => name.clone(),
                        None => {
                            solver
                                .field_hints
                                .push((arg.value.location(), names[i].clone()));
                            Ident::new(names[i].clone(), arg.value.location())
                        }
                    };
                    order.push(key.lexeme.clone());
                    keyed.push((FieldKey::Ident(key), &arg.value));
                }
                let ty = struct_fields(solver, adt, &variant, layout, &keyed, None, location)?;
                // the field each argument fills, for the emitter
                let slots = order
                    .iter()
                    .map(|n| names.iter().position(|m| m == n).unwrap_or(usize::MAX))
                    .collect();
                solver.ctor_slots.insert(id, slots);
                solver.ctor_names.insert(id, order);
                solver.shadow_expr_ty(this.left.id(), Ty::adt(layout), this.left.location())?;
                Ok(ty)
            }
            // r[impl lina.enum.positional]
            // `V::Num(3.0)`: a variant with named fields calls like a struct
            // does -- the arguments fill its fields in declaration order (a
            // named one by name). It means the braced literal, so it solves,
            // checks and lowers as `V::Num { n = 3.0 }` with field defaults
            // and the missing-field error that literal has.
            Variant::Struct(variant) => {
                let names: Vec<String> = variant
                    .fields
                    .0
                    .iter()
                    .filter(|(_, f)| !f.constant)
                    .map(|(n, _)| n.clone())
                    .collect();
                let mut fields: Vec<(FieldKey, Expr)> = vec![];
                for (i, arg) in this.arguments.iter().enumerate() {
                    let key = match (&arg.name, names.get(i)) {
                        (Some(name), _) => name.clone(),
                        (None, Some(field)) => Ident::new(field.clone(), arg.value.location()),
                        (None, None) => Err(ExtraTupleMembers {
                            src: solver.src(location),
                            at: location.into(),
                            ctor: Some(format!("`{ctor_spelling}`")),
                        })?,
                    };
                    fields.push((FieldKey::Ident(key), arg.value.clone()));
                }
                let rewritten = Expr::new(
                    ExprKind::Literal(Literal::Struct(StructLiteral {
                        name: this.left.clone(),
                        fields,
                        base: None,
                    })),
                    location,
                );
                let ty = rewritten.query(solver)?;
                solver.rewrites.insert(id, rewritten);
                Ok(ty)
            }
        }
    } else {
        // methods win over same-named fields at call sites -- Access::Dot is field-first
        // for value reads, so short-circuit here to make the builder pattern work
        // (`s.power(5)` where `power` is also a field).
        fn method_intercept(
            call: &Call,
            call_id: NodeId,
            solver: &mut Solver,
        ) -> Result<Option<Ty>> {
            let ExprKind::Access(Access::Dot { left, right, kind }) = call.left.kind() else {
                return Ok(None);
            };
            let Some(ident) = right.as_ident() else {
                return Ok(None);
            };
            let mut lhs = match (kind, left.query(solver)?.normalized(solver)) {
                (AccessKind::Option, Ty::Option(inner)) => *inner,
                (AccessKind::Option, other) => Err(InvalidUnwrap {
                    src: solver.src(left.location()),
                    at: left.location().into(),
                    ty: other.to_string(),
                })?,
                (_, other) => other,
            };
            if matches!(&lhs, Ty::Vid(_)) {
                infer_unique_dot_owner(
                    solver,
                    left,
                    *kind == AccessKind::Option,
                    &mut lhs,
                    &ident.lexeme,
                    true,
                )?;
            }
            // a pact-typed or bounded receiver calling an overloaded member
            // (`x.mul(3.0)` on `x: T` under `<T: Num>`): the key is chosen by
            // the one argument, and the noted dec carries it for emit
            // r[impl lina.pact.overload]
            if let Some(pids) = solver.pacts_of(&lhs)
                && let [arg] = call.arguments.as_slice()
                && arg.name.is_none()
                && let Some((pid, keys)) = pids.iter().find_map(|pid| {
                    solver
                        .pact_groups
                        .get(&(*pid, ident.lexeme.clone()))
                        .map(|keys| (*pid, keys.clone()))
                })
            {
                for key in keys {
                    let (header, _) = solver.pacts[&pid].functions[&key].clone();
                    let ty = solver.instantiate_pact_fn(&header, &lhs);
                    let Ty::Fn(f) = &ty else { continue };
                    let [_, operand] = f.parameters.as_slice() else {
                        continue;
                    };
                    if arg.value.fulfill_ty(operand.ty.clone(), solver).is_err() {
                        continue;
                    }
                    let member = solver.pact_members[&(pid, key.clone())];
                    solver.check_vis(member, ident.location)?;
                    solver.node_decs.insert(call.left.id(), member);
                    solver.note(ident, ty.clone(), Some(member));
                    return Ok(Some(ty));
                }
                return Ok(None);
            }
            if let Some(ty) = union_inherent_method(call_id, ident, &lhs, solver)? {
                return Ok(Some(ty));
            }
            if let Some(ty) = union_pact_method(call_id, ident, &lhs, solver)? {
                return Ok(Some(ty));
            }
            let (aid, recv_args) = match &lhs {
                Ty::Adt(a, args) | Ty::Identity(a, args) => (*a, args.clone()),
                l => match solver.builtin_adt(l) {
                    Some(a) => (a, vec![]),
                    None => return Ok(None),
                },
            };
            let mut resolved_name = ident.lexeme.clone();
            let mut field =
                pick_method_overload(solver, aid, &resolved_name, &lhs, ident.location)?;
            if field.is_none()
                && let Some((matched, _)) =
                    Solver::impl_vs16(&solver.adts[aid].impls, &ident.lexeme)
            {
                resolved_name = matched.clone();
                field = pick_method_overload(solver, aid, &resolved_name, &lhs, ident.location)?;
            }
            if field.is_none()
                && let Some((canonical, _)) =
                    solver.resolve_method_link(aid, &ident.lexeme, ident.location)
            {
                resolved_name = canonical;
                field = pick_method_overload(solver, aid, &resolved_name, &lhs, ident.location)?;
            }
            let Some(field) = field else {
                return Ok(None);
            };
            let dec = field.dec;
            solver.check_vis(dec, ident.location)?;
            solver.node_decs.insert(call.left.id(), dec);
            // `push`/`pop`/`extend` on a `[T; n]` -- the type pins the length,
            // so length-changing methods are rejected outright
            if crate::lens::LEN_MUTATING.contains(&resolved_name.as_str())
                && let Ty::Array(_, Len::Const(n)) = lhs
            {
                Err(crate::errors::SizedArrayMutation {
                    src: solver.src(ident.location),
                    at: ident.location.into(),
                    method: resolved_name.clone(),
                    ty: format!("[_; {n}]"),
                })?
            }
            // a `&mut`-receiver method on a collection a `for` loop is iterating
            // (`xs.push(..)` inside `for x in xs`) -- see `check_iter_guard`
            if solver
                .dec_to_native
                .get(&dec)
                .is_some_and(|b| b.mutates_recv)
                && let Some((root, path)) = crate::root_and_path(left)
                && let Some(root_dec) = solver.ribs.resolve(root)
            {
                solver.check_iter_guard(root_dec, &path, left.location())?;
            }
            let (dec, ty) = if let Some(binding) = solver.dec_to_native.get(&dec) {
                let sig = binding.sig.clone();
                let ty = solver.instantiate_native(&sig, Some((&lhs, left.location())))?;
                // `v.mul(2.0)` beside `fn mul(this, o: V)` and `fn mul(this, k: float)`:
                // the call picks the overload its one argument fits, the same
                // choice `v * 2.0` makes (r[impl lina.op.overload])
                pick_source_overload(solver, aid, &resolved_name, &recv_args, call, dec, Some(ty), None)?
            } else {
                // a method stored on a generic adt holds `Ty::Param`s; defer specialization
                // of the primary into `pick_source_overload` when overloads exist so a
                // rejected primary rolls back its bound obligations cleanly.
                pick_source_overload(
                    solver,
                    aid,
                    &resolved_name,
                    &recv_args,
                    call,
                    dec,
                    None,
                    Some((field.ty.clone(), ident.location)),
                )?
            };
            solver.node_decs.insert(call.left.id(), dec);
            solver.note(ident, ty.clone(), Some(dec));
            Ok(Some(ty))
        }
        let ty = match method_intercept(this, id, solver)? {
            Some(t) => {
                solver.shadow_expr_ty(this.left.id(), t.clone(), this.left.location())?;
                t.normalized(solver)
            }
            // the callee is the one place a method access is legal
            None => solver.query_non_value(&this.left)?.normalized(solver),
        };
        let fn_data = match ty {
            Ty::Fn(fn_data) => fn_data,
            // unbound callee (e.g. `fn apply(f, x) { f(x) }` -- `f` has no annotation, so
            // its type is still an unresolved vid when we solve the body). synthesize a
            // fn shape with fresh vids for each arg + return and unify it back onto the
            // callee. cascading constraints fill the params/return when the outer call
            // (`apply(double, 5)`) supplies a concrete `double`.
            //
            // named args aren't supported in this path: the synthesized params have no
            // source names. anything that tried `f(b=1)` falls through to NotCallable
            // since we can't decide what `b` refers to without a real signature.
            Ty::Vid(_) if this.arguments.iter().all(|a| a.name.is_none()) => {
                let synth_params: Vec<FnParam> = this
                    .arguments
                    .iter()
                    .map(|_| FnParam::new(None, Ty::Vid(solver.vid()), false))
                    .collect();
                let synth_return = Ty::Vid(solver.vid());
                let synth = FnHeader::new(synth_params, synth_return, /* is_method */ false);
                this.left.fulfill_ty(Ty::Fn(synth.clone()), solver)?;
                synth
            }
            _ => Err(NotCallable {
                src: solver.src(location),
                at: location.into(),
                ty: ty.to_string(),
            })?,
        };
        // a callee that `needs` pacts takes the handlers in scope: the
        // resolved signature says which (r[impl lina.fx.with-discharge])
        if let Some(rewritten) = crate::pact_fx::with_evidence(this, &fn_data, location, solver)? {
            let result = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(result);
        }
        // r[impl lina.array.lift]
        if let Some(rewritten) = lane_tree(this,&fn_data.return_ty,id,location,solver)? {
            let result = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(result);
        }
        // Only promote a named scalar function. Existing array and generic
        // signatures continue through ordinary argument checking.
        if let [param] = fn_data.parameters.as_slice()
            && matches!(param.ty, Ty::Int | Ty::Float | Ty::Bool)
            && let [arg] = this.arguments.as_slice()
            && arg.name.is_none()
            && let Some(name) = this.left.as_ident()
            && let Some(dec) = solver.ribs.resolve(name)
            && !solver.dec_to_native.contains_key(&dec)
            && !solver.multis.contains_key(&dec)
            && let Ty::Array(_, _) = arg.value.query(solver)?.normalized(solver)
        {
            // Expose the previous map to the existing pipeline fusion pass.
            let base = solver
                .rewrites
                .get(&arg.value.id())
                .cloned()
                .unwrap_or_else(|| arg.value.clone());
            let it = Ident::new(format!("$lane{}", id.index()), location);
            let lane = Expr::new(ExprKind::Ident(it.clone()), location);
            let body = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(ExprKind::Ident(name.clone()), location),
                    arguments: vec![Argument {
                        name: None,
                        value: lane,
                    }],
                }),
                location,
            );
            let closure = Expr::new(
                ExprKind::Closure(Closure {
                    parameters: vec![Binding {
                        left: Pat::new(PatKind::Ident(it), location),
                        right: None,
                        annotation: None,
                        optional: false,
                        rest: false,
                        wheres: vec![],
                    }],
                    body,
                    return_type: None,
                }),
                location,
            );
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(
                        ExprKind::Access(Access::Dot {
                            left: base,
                            right: Expr::new(ExprKind::Ident(Ident::new("map", location)), location),
                            kind: AccessKind::Direct,
                        }),
                        location,
                    ),
                    arguments: vec![Argument {
                        name: None,
                        value: closure,
                    }],
                }),
                location,
            );
            let result = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(result);
        }
        // Evaluate both operands once before broadcasting a singleton.
        if fn_data.parameters.len() == 2
            && this.arguments.len() == 2
            && fn_data
                .parameters
                .iter()
                .all(|p| matches!(p.ty, Ty::Int | Ty::Float | Ty::Bool))
            && this.arguments.iter().all(|a| a.name.is_none())
            && let Some(name) = this.left.as_ident()
            && let Some(dec) = solver.ribs.resolve(name)
            && !solver.dec_to_native.contains_key(&dec)
            && !solver.multis.contains_key(&dec)
        {
            let mut rank = [0; 2];
            for (arg, depth) in this.arguments.iter().zip(&mut rank) {
                let mut ty = arg.value.query(solver)?.normalized(solver);
                while let Ty::Array(inner, _) = ty {
                    *depth += 1;
                    ty = *inner;
                }
            }
            let axes = rank[0].max(rank[1]);
            if axes > 0 {
                // Align from the last dimension. A shorter input supplies
                // one whole row at this level. Its inner axes are resolved
                // when the generated closure checks the recursive call.
                let mut args = this.arguments.clone();
                for (arg, depth) in args.iter_mut().zip(rank) {
                    if depth < axes {
                        arg.value = Expr::new(
                            ExprKind::Literal(Literal::Array(vec![arg.value.clone()])),
                            location,
                        );
                    }
                }
                let scalar = Expr::new(ExprKind::Ident(name.clone()), location);
                let apply = if axes == 1 {
                    scalar
                } else {
                    let lanes = ["lhs", "rhs"].map(|s| Ident::new(format!("${s}{}", id.index()), location));
                    let body = Expr::new(
                        ExprKind::Call(Call {
                            left: scalar,
                            arguments: lanes
                                .iter()
                                .map(|i| Argument {
                                    name: None,
                                    value: Expr::new(ExprKind::Ident(i.clone()), location),
                                })
                                .collect(),
                        }),
                        location,
                    );
                    Expr::new(
                        ExprKind::Closure(Closure {
                            parameters: lanes
                                .into_iter()
                                .map(|i| Binding {
                                    left: Pat::new(PatKind::Ident(i), location),
                                    right: None,
                                    annotation: None,
                                    optional: false,
                                    rest: false,
                                    wheres: vec![],
                                })
                                .collect(),
                            body,
                            return_type: None,
                        }),
                        location,
                    )
                };
                args.push(Argument {
                    name: None,
                    value: apply,
                });
                let rewritten = Expr::new(
                    ExprKind::Call(Call {
                        left: Expr::new(
                            ExprKind::Ident(Ident::new("__broadcast_pair", location)),
                            location,
                        ),
                        arguments: args,
                    }),
                    location,
                );
                let result = rewritten.query(solver)?;
                solver.rewrites.insert(id, rewritten);
                return Ok(result);
            }
        }
        // the callee names a `multi fn`: emit lowers this call as runtime
        // dispatch over the method arms, not a direct call. the header's
        // own params still check the arguments against the bound types.
        // r[impl lina.multi]
        if let Some(&gdec) = solver.node_decs.get(&this.left.id())
            && solver.multis.contains_key(&gdec)
        {
            solver.multi_calls.insert(id, gdec);
        }
        let params: Vec<FnParam> = fn_data.parameters;
        let mut filled = vec![false; params.len()];
        let mut cursor = 0usize;

        if fn_data.is_method
            && let ExprKind::Access(Access::Dot { left, kind, .. }) = this.left.kind()
            && let Some(first) = params.first()
        {
            if solver.place_element(&first.ty).is_some() {
                // `fn reset(inout this)` -- the caller lends the receiver's
                // own slot: `obj.reset()` mints `&obj` the same way a `&`
                // argument would, so `this = next` inside writes back the
                // caller's variable or field. arg-0 at emit is the minted
                // descriptor instead of the receiver's value.
                // r[impl lina.inout.self]
                if *kind == AccessKind::Option {
                    Err(crate::errors::SubscriptUse {
                        src: solver.src(left.location()),
                        at: left.location().into(),
                        message: "a `?.` call can't lend its receiver -- the \
                                      method writes `this` back, and an optional \
                                      has no slot to write"
                            .into(),
                    })?
                }
                let marker = Expr::new(
                    ExprKind::Call(Call {
                        left: Expr::new(
                            Ident::new("__borrow_place".to_string(), left.location()).into(),
                            left.location(),
                        ),
                        arguments: vec![Argument {
                            name: None,
                            value: left.clone(),
                        }],
                    }),
                    left.location(),
                );
                solver.allowed_borrows.insert(marker.id());
                solver.implicit_self_borrows.insert(marker.id());
                let mut want = first.ty.clone();
                let got = marker.query(solver)?;
                let Some((removable, mut elem)) = solver.place_element(&want) else {
                    unreachable!("place_element vetted param 0 above");
                };
                // the minted place lends like a `&` arg: a removable place
                // (`xs[i]`) still lends where removal is not on offer, and
                // the reverse would fabricate a `remove`.
                match solver.place_element(&got) {
                    Some((arg_removable, _)) if removable && !arg_removable => {
                        let mut arg_ty = got.clone();
                        arg_ty
                            .fulfill_ty(&mut want, solver)
                            .map_err(|e| e.into_type_mismatch(solver, left.location()))?;
                    }
                    Some((_, mut arg_elem)) => {
                        arg_elem
                            .fulfill_ty(&mut elem, solver)
                            .map_err(|e| e.into_type_mismatch(solver, left.location()))?;
                    }
                    None => {
                        let mut arg_ty = got;
                        arg_ty
                            .fulfill_ty(&mut want, solver)
                            .map_err(|e| e.into_type_mismatch(solver, left.location()))?;
                    }
                }
                if let Some(&writeback) = solver.binding_borrows.get(&marker.id()) {
                    solver
                        .inout_writebacks
                        .entry(id)
                        .or_default()
                        .push(writeback);
                }
                solver.self_place_mints.insert(id, marker);
                solver.inout_calls.insert(id);
                filled[0] = true;
                cursor = 1;
            } else {
                // a `?.` receiver is option-typed; dispatch is on the unwrapped inner
                // (method_intercept already vetted it), so expect Option(this) here
                let expected = if *kind == AccessKind::Option {
                    Ty::Option(Box::new(first.ty.clone()))
                } else {
                    first.ty.clone()
                };
                left.fulfill_ty(expected, solver)?;
                filled[0] = true;
                cursor = 1;
            }
        }

        // slot resolution + duplicate checks run in arg order first; the
        // fulfill_ty pass below is reordered so closures check last -- their
        // expected param types may hold still-unbound vids that a later
        // positional arg pins down (`under(at(2), |x| x * 10, xs)` -- `xs`
        // binds the lens's element vid before `|x|`'s body is checked).
        let mut args_by_slot: Vec<(usize, &parse::Argument)> = Vec::new();
        for arg in &this.arguments {
            let slot = match &arg.name {
                None => {
                    if cursor >= params.len() {
                        Err(ExtraArguments {
                            src: solver.src(location),
                            at: location.into(),
                        })?
                    }
                    let s = cursor;
                    cursor += 1;
                    s
                }
                Some(name) => params
                    .iter()
                    .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))
                    .ok_or_else(|| UnknownNamedArgument {
                        src: solver.src(name.location),
                        at: name.location.into(),
                        name: name.lexeme.clone(),
                    })?,
            };
            if filled[slot] {
                let name = arg.name.as_ref().unwrap();
                Err(DuplicateNamedArgument {
                    src: solver.src(name.location),
                    at: name.location.into(),
                    name: name.lexeme.clone(),
                })?
            }
            filled[slot] = true;
            args_by_slot.push((slot, arg));
        }
        let (closures, rest): (Vec<_>, Vec<_>) = args_by_slot
            .iter()
            .partition(|(_, arg)| matches!(arg.value.kind(), ExprKind::Closure(_)));
        // `&` loans collect their root decs and access paths so
        // exclusivity can check them pairwise -- `&w.tour` and
        // `&w.other` share a root without sharing a slot -- and
        // against the paths a sibling argument's derived writes reach.
        // r[impl lina.inout.exclusive]
        let mut lent: Vec<(DecId, Vec<GuardSeg>, String, Location)> = Vec::new();
        let mut plain_roots: Vec<(DecId, Vec<GuardSeg>, usize, String, Location)> = Vec::new();
        // a lent receiver (`obj.reset()` on `inout this`) counts as a `&`
        // loan on its root: `obj.reset(&obj.f)` overlaps like any pair.
        // r[impl lina.inout.self]
        if let Some(marker) = solver.self_place_mints.get(&id)
            && let Some((root, path)) = solver
                .place_sources
                .get(&marker.id())
                .and_then(crate::root_and_path)
            && let Some(dec) = solver.ribs.resolve(root)
        {
            lent.push((dec, path, root.lexeme.clone(), root.location()));
        }
        let borrow_root = |solver: &Solver, arg: &parse::Argument| {
            solver
                .place_sources
                .get(&arg.value.id())
                .and_then(crate::root_and_path)
                .and_then(|(root, path)| {
                    solver
                        .ribs
                        .resolve(root)
                        .map(|dec| (dec, path, root.lexeme.clone(), root.location()))
                })
        };
        for &(slot, arg) in rest.iter().chain(&closures) {
            // a closure where the parameter is plainly no function: say so
            // before its body solves against parameters nothing typed
            // (`xs.extend(|p| p.age)` takes a list, not a key fn)
            // r[impl lina.closure.expected]
            if matches!(arg.value.kind(), ExprKind::Closure(_)) {
                let want = match params[slot].ty.clone().normalized(solver) {
                    Ty::Option(inner) => inner.normalized(solver),
                    t => t,
                };
                if matches!(
                    want,
                    Ty::Bool
                        | Ty::Int
                        | Ty::Float
                        | Ty::Str
                        | Ty::Unit
                        | Ty::Null
                        | Ty::Array(..)
                        | Ty::Dict(..)
                        | Ty::Tuple(..)
                ) {
                    Err(crate::errors::TypeMismatch {
                        src: solver.src(arg.value.location()),
                        at: arg.value.location().into(),
                        expected: params[slot].ty.clone().normalized(solver).to_string(),
                        found: "a closure".into(),
                    })?
                }
            }
            if matches!(arg.value.kind(), ExprKind::Closure(_))
                && let Ty::Fn(header) = params[slot].ty.clone().normalized(solver)
            {
                solver
                    .expected_closures
                    .insert(arg.value.id(), header);
            }
            let is_borrow = matches!(arg.value.kind(), ExprKind::Call(c) if c
                    .left
                    .as_ident()
                    .is_some_and(|i| i.lexeme == "__borrow_place"));
            match solver.place_element(&params[slot].ty) {
                Some((removable, mut elem)) => {
                    // an `inout` parameter takes a place, spelled `&` at the
                    // call -- a bare value has no slot to write back through.
                    // r[impl lina.inout.param]
                    if !is_borrow {
                        Err(crate::errors::InoutArgument {
                            src: solver.src(arg.value.location()),
                            at: arg.value.location().into(),
                            param: params[slot]
                                .name
                                .clone()
                                .unwrap_or_else(|| "parameter".to_string()),
                        })?
                    }
                    solver.allowed_borrows.insert(arg.value.id());
                    let mut arg_ty = arg.value.query(solver)?;
                    match solver.place_element(&arg_ty) {
                        // a removable place still lends where removal is
                        // not on offer; the reverse would fabricate a
                        // `remove` the source place doesn't have.
                        Some((arg_removable, _)) if removable && !arg_removable => {
                            let mut want = params[slot].ty.clone();
                            arg_ty
                                .fulfill_ty(&mut want, solver)
                                .map_err(|e| e.into_type_mismatch(solver, arg.value.location()))?;
                        }
                        Some((_, mut arg_elem)) => {
                            arg_elem
                                .fulfill_ty(&mut elem, solver)
                                .map_err(|e| e.into_type_mismatch(solver, arg.value.location()))?;
                        }
                        None => {
                            arg.value.fulfill_ty(params[slot].ty.clone(), solver)?;
                        }
                    }
                    if let Some(rooted) = borrow_root(solver, arg) {
                        lent.push(rooted);
                    }
                    // a `&` under a `for` freeze names the place it
                    // loans -- the freeze's path check rides the same
                    // machinery, so nothing extra is recorded here.
                    solver.inout_calls.insert(id);
                    // a `&binding` loans through a cell: the call writes
                    // `__cell[0]` back into the binding when it returns.
                    // r[impl lina.inout.binding]
                    if let Some(&writeback) = solver.binding_borrows.get(&arg.value.id()) {
                        solver
                            .inout_writebacks
                            .entry(id)
                            .or_default()
                            .push(writeback);
                    }
                }
                None => {
                    // a `&` here was never claimed by an inout slot, so the
                    // borrow errors inside `fulfill_ty` -- only plain args
                    // reach the roots below.
                    arg.value.fulfill_ty(params[slot].ty.clone(), solver)?;
                    if let Some((root, path)) = crate::root_and_path(&arg.value)
                        && let Some(dec) = solver.ribs.resolve(root)
                    {
                        plain_roots.push((dec, path, slot, root.lexeme.clone(), root.location()));
                    }
                }
            }
        }
        // r[impl lina.inout.exclusive]
        let callee_dec = solver.node_decs.get(&this.left.id()).copied();
        for (i, (dec, path, name, at)) in lent.iter().enumerate() {
            // two `&` loans must name disjoint places: `swap(&x, &x)`
            // is out, `f(&w.tour, &w.other)` is in.
            if lent[..i].iter().any(|(d, p, ..)| {
                d == dec && (p.starts_with(path.as_slice()) || path.starts_with(p.as_slice()))
            }) {
                Err(crate::errors::InoutAlias {
                    src: solver.src(*at),
                    at: (*at).into(),
                    root: name.clone(),
                })?
            }
            // a plain sibling sharing the root is refused only when
            // the callee might write it under the lent path -- the
            // grades pass knows the callee's writes; an unresolvable
            // callee can't prove it reads only, so it errors here.
            for (d, ppath, slot, _pname, pat) in &plain_roots {
                if d != dec
                    || !(ppath.starts_with(path.as_slice()) || path.starts_with(ppath.as_slice()))
                {
                    continue;
                }
                match callee_dec {
                    Some(callee) => solver.deferred_inout.push(crate::DeferredInout {
                        at: *pat,
                        callee: Some(callee),
                        slot: *slot,
                        lent_path: path.clone(),
                        lent_name: name.clone(),
                    }),
                    None => Err(crate::errors::InoutAlias {
                        src: solver.src(*at),
                        at: (*at).into(),
                        root: name.clone(),
                    })?,
                }
            }
        }
        if params
            .iter()
            .zip(&filled)
            .any(|(p, &f)| !f && !p.has_default)
        {
            Err(MissingArguments {
                src: solver.src(location),
                at: location.into(),
            })?;
        }

        // a call under a `for` freeze could write the iterated place
        // through a body the freeze can't see -- the callee's derived
        // writes judge it after the grades fixpoint.
        // r[impl lina.for.inplace-freeze]
        if !solver.iter_guards.is_empty() {
            let mut arg_roots: Vec<Option<(DecId, Vec<GuardSeg>)>> = vec![None; params.len()];
            if fn_data.is_method
                && let ExprKind::Access(Access::Dot { left, .. }) = this.left.kind()
            {
                arg_roots[0] = crate::root_and_path(left)
                    .and_then(|(r, p)| solver.ribs.resolve(r).map(|d| (d, p)));
            }
            for (slot, arg) in &args_by_slot {
                let e = solver
                    .place_sources
                    .get(&arg.value.id())
                    .unwrap_or(&arg.value);
                arg_roots[*slot] = crate::root_and_path(e)
                    .and_then(|(r, p)| solver.ribs.resolve(r).map(|d| (d, p)));
            }
            solver.guarded_calls.push(crate::GuardedCall {
                at: location,
                callee: callee_dec,
                arg_roots,
                guards: solver.iter_guards.clone(),
            });
        }

        // `where` predicates on the callee: prove what the call site's args can
        // prove -- a predicate that's false-forever fails here, anything unknown
        // defers to the callee's entry check (see lens.rs).
        if let Some(&dec) = solver.node_decs.get(&this.left.id()) {
            let receiver = match this.left.kind() {
                ExprKind::Access(Access::Dot { left, .. }) if fn_data.is_method => Some(left),
                _ => None,
            };
            solver.check_call_wheres(dec, &params, &args_by_slot, receiver, location)?;
        }

        let ty = fn_data.return_ty.as_ref().clone().normalized(solver);
        // dataframe schemas ride beside the type system: `pull` gets the column's
        // concrete element type here, and `schema`/`table{}`/`__q_*` calls record
        // column maps for downstream calls (see frames.rs)
        let ty = solver.frame_call(id, this, ty)?;
        if let ExprKind::Access(Access::Dot {
            kind: AccessKind::Option,
            ..
        }) = this.left.kind()
        {
            Ok(Ty::Option(Box::new(ty)))
        } else {
            Ok(ty)
        }
    }
}

impl Solve for Closure {
    fn solve(&self, id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        solver.ribs.push_closure(id);
        if self
            .parameters
            .first()
            .and_then(|p| p.left.as_ident())
            .is_some_and(|i| i.lexeme == "__generator_type")
        {
            solver.run_once_closures.insert(id);
        }

        // a call site may have stashed the fn-typed parameter it expects here -- seed each closure
        // param's vid with it before the body solves, so `|n| n + 1` learns `n: int` from the
        // annotation rather than erroring on an unresolved vid. only when arities match; a mismatch
        // falls through to the call-site unification, which reports it.
        let expected = solver.expected_closures.swap_remove(&id);
        // a slot that states a fn type of another arity: say so in counts,
        // not as a mismatch of unresolved parameter types
        if let Some(e) = &expected
            && e.parameters.len() != self.parameters.len()
        {
            Err(crate::errors::ClosureArity {
                src: solver.src(_location),
                at: _location.into(),
                got: self.parameters.len(),
                want: e.parameters.len(),
            })?;
        }
        let expected = expected.filter(|e| e.parameters.len() == self.parameters.len());

        let mut parameters = vec![];
        for (i, binding) in self.parameters.iter().enumerate() {
            let mut param = solver.bind_parameter(binding)?;
            if let Some(expected) = &expected {
                let mut want = expected.parameters[i].ty.clone();
                param
                    .ty
                    .fulfill_ty(&mut want, solver)
                    .map_err(|e| e.into_type_mismatch(solver, binding.location()))?;
                param.ty = param.ty.normalized(solver);
            }
            // closures have no hoist phase, so the real per-body declare happens here. mirrors
            // the loop in `Function::solve`. `bind_parameter` itself no longer declares -- it
            // just resolves the param's type into an `FnParam`.
            solver.declare(
                binding.left.as_ident().unwrap(),
                binding.left.id(),
                param.ty.clone(),
            )?;
            if solver.inout_params.contains(&binding.left.id())
                && let Some(&dec) = solver.node_decs.get(&binding.left.id())
            {
                solver.inout_decs.insert(dec);
            }
            parameters.push(param);
        }

        // a `return` in here exits the closure (not the enclosing fn). without an annotation,
        // the first return or the body's value settles the type.
        let expected_ty = match &self.return_type {
            Some(annotation) => Ty::from_annotation(annotation.clone(), solver)?,
            None => match expected.map(|h| h.return_ty.normalized(solver)) {
                // Contextual checking applies to early returns as well as the
                // tail. Open and erased result slots still synthesize a type.
                Some(Ty::Vid(_) | Ty::Anon(_) | Ty::Any) | None => Ty::Vid(solver.vid()),
                Some(ty) => ty,
            },
        };
        solver.fn_stack.push(FnRun {
            expected_ty: expected_ty.clone(),
        });
        // `break`, `continue` and `collect` can't target a loop outside the closure (the body
        // compiles on its own)
        let outer_loops = std::mem::take(&mut solver.loop_stack);
        solver.control_flow.enter();
        solver.hint_records(&self.body, &expected_ty);
        solver.hint_returned_constructor(&self.body, &expected_ty);
        let body_ty = self.body.query(solver)?;
        solver.loop_stack = outer_loops;
        solver.fn_stack.pop().unwrap();
        let flow = solver.control_flow.exit();

        let expected_ty = expected_ty.normalized(solver);
        if body_ty != Ty::Unit || matches!(expected_ty, Ty::Vid(_)) {
            self.body.fulfill_ty(expected_ty.clone(), solver)?;
        } else if expected_ty != Ty::Unit
            && !is_unit_result(&expected_ty, solver)
            && solver.control_flow.quantify(&flow) != Quantification::Universal
        {
            Err(NotAllPathsReturn {
                src: solver.src(self.body.location()),
                at: self.body.location().into(),
                ty: expected_ty.to_string(),
            })?;
        }

        solver.ribs.pop();

        let return_ty = expected_ty.normalized(solver);
        Ok(Ty::Fn(FnHeader::new(parameters, return_ty, false)))
    }
}

impl Solve for Coalescence {
    fn solve(&self, id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        let lhs = self.left.query(solver)?.normalized(solver);
        if let Some(ty) = solver.narrowed_passthrough(id, &self.left, &lhs) {
            self.right.query(solver)?;
            return Ok(ty);
        }
        match lhs {
            Ty::Option(inner) => {
                let inner = *inner;
                self.right.fulfill_ty(inner.clone(), solver)?;
                Ok(inner)
            }
            Ty::Null => self.right.query(solver),
            other => Err(CoalesceNonOptional {
                src: solver.src(self.left.location()),
                at: self.left.location().into(),
                ty: other.to_string(),
            })?,
        }
    }
}

impl Solve for Collect {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let ty = self.value.query(solver)?;
        let src = solver.src(location);
        solver.with_loop_mut(
            || {
                CollectOutsideLoop {
                    src: src.clone(),
                    at: location.into(),
                }
                .into()
            },
            |solver, loop_data| {
                solver
                    .regsiter_loop_control_flow_ty(ty, &mut loop_data.collect_ty)
                    .map_err(|e| e.into_type_mismatch(solver, location))
            },
        )?;
        Ok(Ty::Never)
    }
}

impl Solve for Continue {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        if solver.loop_stack.last().is_none() {
            Err(ContinueOutOfLoop {
                src: solver.src(location),
                at: location.into(),
            })?
        }
        Ok(Ty::Never)
    }
}

impl Solve for Enum {
    fn solve(&self, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        let Some(adt) = self.head.query(solver)?.as_adt().copied() else {
            unreachable!()
        };

        // self-referential variants (`enum List { Cons(int, List), Nil }`) need filter_adt to
        // break the recursion check on field types -- same pattern as Struct::solve.
        solver.ribs.push_impl(adt);
        // `enum List<T> { .. }`: member annotations resolve `T` (and `List<T>`) through the
        // declared params -- stored as `Ty::Param`s for per-use instantiation
        let generic = solver.adts[adt].is_generic();
        if generic {
            solver.push_adt_params(adt);
        }

        let result = self
            .members
            .iter()
            .try_for_each(|(member_name, member)| match member {
                Member::Tuple(members) => {
                    members.iter().enumerate().try_for_each(|(i, annotation)| {
                        let mut ty = Ty::from_annotation(annotation.clone(), solver)?;
                        let mut field_ty = solver.adts[adt]
                            .variants
                            .get_mut(&member_name.lexeme)
                            .unwrap()
                            .as_tuple()
                            .members
                            .get(i)
                            .unwrap()
                            .clone();

                        field_ty
                            .fulfill_ty(&mut ty, solver)
                            .map_err(|v| v.into_type_mismatch(solver, member_name.location()))
                    })
                }
                Member::Struct(fields) => fields.iter().try_for_each(|field| {
                    let mut ty = Ty::from_annotation(field.annotation.clone(), solver)?;
                    let mut field_ty = solver.adts[adt]
                        .variants
                        .get_mut(&member_name.lexeme)
                        .unwrap()
                        .as_struct()
                        .ty(&field.name.to_string())
                        .unwrap();
                    field_ty
                        .fulfill_ty(&mut ty, solver)
                        .map_err(|v| v.into_type_mismatch(solver, field.location))
                }),
            });

        if generic {
            solver.pop_type_params();
        }
        solver.ribs.pop();
        result?;

        // todo: helper method on solver to avoid this clone
        let mut normalized = solver.adts[adt].clone();
        normalized.normalize_members(solver);
        let layouts: Vec<_> = normalized
            .variants
            .values()
            .filter_map(|variant| {
                variant.layout().map(|layout| {
                    let name = solver.adts[layout].name.clone();
                    (layout, Adt::new_variant_layout(name, variant))
                })
            })
            .collect();
        solver.adts[adt] = normalized;
        for (layout, mut layout_adt) in layouts {
            // the rebuild drops what hoist recorded: the layout still
            // belongs to this enum, or `enum_parent` can't answer and the
            // variant-is-a-enum widening below has nothing to find.
            // r[impl lina.multi]
            layout_adt.enum_of = Some(adt);
            solver.adts[layout] = layout_adt;
        }

        Ok(Ty::adt(adt))
    }
}

/// `col("age") > 30` (and `==`/`!=`/`<`/`<=`/`>=`, and `+ - * /` in [`Evaluation::solve`]) build a
/// real `polars::prelude::Expr` tree at runtime instead of evaluating anything -- see the
/// `to_pl_expr`-gated block at the top of `bin()` in `crates/vm/src/val.rs`. That's a dynamic
/// (VM-level) overload with no matching static concept, so the two solve impls special-case it
/// here by name: whenever either operand's type is the native `PlExpr` adt, the whole expression's
/// type is `PlExpr` too (an int/float/bool/str on the other side is fine -- the VM auto-promotes it
/// via `lit(..)`; anything else is a runtime error, same tradeoff the VM side already made). This
/// can't reach for a real vid-level "supports overload" trait bound; native adts are opaque to the
/// solver, so matching by name against the one adt that opts in is what's available.
fn plexpr_overload_ty(lhs: &Ty, rhs: &Ty, solver: &Solver) -> Option<Ty> {
    let is_plexpr = |ty: &Ty| matches!(ty, Ty::Adt(id, _) if solver.adts[*id].name == "PlExpr");
    if is_plexpr(lhs) {
        Some(lhs.clone())
    } else if is_plexpr(rhs) {
        Some(rhs.clone())
    } else {
        None
    }
}

/// `tensor + tensor` / `tensor * 0.5` / `2 - tensor` -- the same kind of dynamic VM-level
/// overload as `PlExpr`'s, resolved through the `Val::Tensor` arms of `bin()` (broadcast
/// elementwise on the burn backend). Either operand being the native `Tensor` adt types the
/// whole expr `Tensor`. In `Evaluation` that's arithmetic; in `Equality` the six comparisons
/// are pervasive too (`t > 0` is the 0/1 mask, NumPy/Uiua-style -- `.all()`/`.any()` collapse
/// it back to bool). The other side still has to be broadcastable -- numeric, tensor, or
/// still-unresolved (`Vid`/`Param`) -- so `t == "x"` keeps its real error rather than typing
/// a mask that can never run.
/// `dec` arithmetic: with a `dec` or an `int` the answer is a `dec`, exact;
/// with a `float` it is a `float` (docs/decimal.md). r[impl lina.dec]
pub(crate) fn dec_overload_ty(lhs: &Ty, rhs: &Ty, solver: &Solver) -> Option<Ty> {
    // `self` inside `impl … for dec` is the target as itself, `Identity(dec)`
    let is_dec = |ty: &Ty| is_dec(solver, ty);
    match (is_dec(lhs), is_dec(rhs)) {
        (true, true) => Some(lhs.clone()),
        (true, false) if matches!(rhs, Ty::Int) => Some(lhs.clone()),
        (false, true) if matches!(lhs, Ty::Int) => Some(rhs.clone()),
        (true, false) | (false, true) if matches!(lhs, Ty::Float) || matches!(rhs, Ty::Float) => {
            Some(Ty::Float)
        }
        _ => None,
    }
}

fn tensor_overload_ty(lhs: &Ty, rhs: &Ty, solver: &Solver) -> Option<Ty> {
    let is_tensor = |ty: &Ty| matches!(ty, Ty::Adt(id, _) if solver.adts[*id].name == "Tensor");
    let broadcastable =
        |ty: &Ty| matches!(ty, Ty::Int | Ty::Float | Ty::Vid(_) | Ty::Param(_)) || is_tensor(ty);
    if is_tensor(lhs) && broadcastable(rhs) {
        Some(lhs.clone())
    } else if is_tensor(rhs) && broadcastable(lhs) {
        Some(rhs.clone())
    } else {
        None
    }
}

/// `xs == 3`, `b[ln] == p`, `xs < 0` -- a list against a scalar compares pervasively and
/// answers a list of bools, as deep as the list nests (`[[T]] == T` is `[[bool]]`), the way
/// a tensor does. Two lists still compare structurally, a list against `null` is still the
/// option check, and an unresolved scalar keeps its inference (no mask is claimed for it).
/// An `any` side can hold a list itself, so `xs == v` with `v: any` stays one structural
/// comparison (r[impl lina.type.any]).
fn seq_cmp_overload_ty(lhs: &Ty, rhs: &Ty, solver: &mut Solver) -> Option<Ty> {
    fn mask(seq: &Ty, scalar: &Ty, solver: &mut Solver) -> Option<Ty> {
        let Ty::Array(inner, _) = seq else {
            return None;
        };
        let inner = inner.as_ref().clone().normalized(solver);
        if matches!(inner, Ty::Array(..)) {
            return mask(&inner, scalar, solver).map(Ty::array);
        }
        if matches!(
            scalar,
            Ty::Array(..)
                | Ty::Null
                | Ty::Option(_)
                | Ty::Vid(_)
                | Ty::Dict(..)
                | Ty::Tuple(_)
                | Ty::Any
        ) {
            return None;
        }
        // a `null` element is simply unequal to the scalar: compare the inner type
        let mut a = match inner {
            Ty::Option(inner) => inner.as_ref().clone(),
            inner => inner,
        };
        let mut b = scalar.clone();
        a.fulfill_ty(&mut b, solver).ok()?;
        Some(Ty::array(Ty::Bool))
    }
    mask(lhs, rhs, solver).or_else(|| mask(rhs, lhs, solver))
}

impl Solve for Equality {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        solver.dec_literal_beside(&self.left, &self.right)?;
        // `d == #Wed` with `d: Day`: the atom fits the other side's enum
        // (r[impl lina.atom.enum])
        // and so does a bare variant, `d == Wed` (r[impl lina.enum.bare])
        let bare = |e: &Expr| match e.kind() {
            ExprKind::Atom(_) => true,
            ExprKind::Ident(i) => {
                i.lexeme.starts_with(|c: char| c.is_uppercase()) && solver.ribs.resolve(i).is_none()
            }
            ExprKind::Call(c) => c.left.as_ident().is_some_and(|i| {
                i.lexeme.starts_with(|ch: char| ch.is_uppercase())
                    && solver.ribs.resolve(i).is_none()
            }),
            _ => false,
        };
        let (lb, rb) = (bare(&self.left), bare(&self.right));
        let (lhs, rhs) = match (self.left.kind(), self.right.kind()) {
            _ if rb && !lb => {
                let lhs = self.left.query(solver)?;
                solver.hint_records(&self.right, &lhs);
                (lhs, self.right.query(solver)?)
            }
            _ if lb && !rb => {
                let rhs = self.right.query(solver)?;
                solver.hint_records(&self.left, &rhs);
                (self.left.query(solver)?, rhs)
            }
            (l, ExprKind::Atom(_)) if !matches!(l, ExprKind::Atom(_)) => {
                let lhs = self.left.query(solver)?;
                solver.hint_records(&self.right, &lhs);
                (lhs, self.right.query(solver)?)
            }
            (ExprKind::Atom(_), r) if !matches!(r, ExprKind::Atom(_)) => {
                let rhs = self.right.query(solver)?;
                solver.hint_records(&self.left, &rhs);
                (self.left.query(solver)?, rhs)
            }
            _ => (self.left.query(solver)?, self.right.query(solver)?),
        };
        let lhs_n = lhs.clone().normalized(solver);
        let rhs_n = rhs.clone().normalized(solver);
        if let Some(ty) = plexpr_overload_ty(&lhs_n, &rhs_n, solver)
            .or_else(|| tensor_overload_ty(&lhs_n, &rhs_n, solver))
            .or_else(|| seq_cmp_overload_ty(&lhs_n, &rhs_n, solver))
        {
            return Ok(ty);
        }
        // `a == b` on two frames whose weight kinds do not meet (a Z-set and a
        // plain table) names the conversion (r[impl lina.query.zset.kind-mix])
        let is_frame = |t: &Ty| matches!(t, Ty::Adt(a, _) | Ty::Identity(a, _) if solver.adts[*a].name == "DataFrame");
        if matches!(self.op, EqualityOp::Equal | EqualityOp::NotEqual)
            && is_frame(&lhs_n)
            && is_frame(&rhs_n)
        {
            solver.check_kind_mix("==", &self.left, &self.right, location)?;
        }
        // a `dec` compares with a `dec`, an `int` or a `float` by value (r[impl lina.dec])
        if dec_overload_ty(&lhs_n, &rhs_n, solver).is_some() {
            return Ok(Ty::Bool);
        }
        // `(1, 2) < (1, 3)`: tuples of one arity order lexicographically,
        // each slot through its own `<` (so a slot of an `Ord` type compares
        // through `cmp`) r[impl lina.tuple.ord]
        if !matches!(self.op, EqualityOp::Equal | EqualityOp::NotEqual)
            && let (Ty::Tuple(a), Ty::Tuple(b)) = (&lhs_n, &rhs_n)
            && a.len() == b.len()
        {
            let at = location;
            let id_of = |n: &str| Expr::new(ExprKind::Ident(Ident::new(n, at)), at);
            let slot = |n: &str, i: usize| {
                Expr::new(
                    ExprKind::Access(Access::Dot {
                        left: id_of(n),
                        right: Expr::new(ExprKind::Literal(Literal::Int(i as i64)), at),
                        kind: parse::AccessKind::Direct,
                    }),
                    at,
                )
            };
            let lt = |l: Expr, r: Expr| {
                Expr::new(
                    ExprKind::Equality(Equality {
                        left: l,
                        op: EqualityOp::Less,
                        right: r,
                    }),
                    at,
                )
            };
            let int = |v: i64| Expr::new(ExprKind::Literal(Literal::Int(v)), at);
            let block = |e: Expr| {
                Expr::new(
                    ExprKind::Block(parse::Block {
                        body: vec![],
                        yielded_expr: Some(e),
                    }),
                    at,
                )
            };
            let mut chain = int(0);
            for i in (0..a.len()).rev() {
                let inner = Expr::new(
                    ExprKind::If(parse::If {
                        condition: lt(slot("__tb", i), slot("__ta", i)),
                        main_body: block(int(1)),
                        else_expr: Some(block(chain)),
                        binding: None,
                    }),
                    at,
                );
                chain = Expr::new(
                    ExprKind::If(parse::If {
                        condition: lt(slot("__ta", i), slot("__tb", i)),
                        main_body: block(int(-1)),
                        else_expr: Some(block(inner)),
                        binding: None,
                    }),
                    at,
                );
            }
            let bind = |n: &str, v: Expr| {
                Stmt::new(
                    Let {
                        left: Ident::new(n, at).into(),
                        annotation: None,
                        right: v,
                        else_branch: None,
                    }
                    .into(),
                    NodeId::new(),
                    at,
                )
            };
            let rewritten = Expr::new(
                ExprKind::Block(parse::Block {
                    body: vec![
                        bind("__ta", self.left.clone()),
                        bind("__tb", self.right.clone()),
                    ],
                    yielded_expr: Some(Expr::new(
                        ExprKind::Equality(Equality {
                            left: chain,
                            op: self.op,
                            right: int(0),
                        }),
                        at,
                    )),
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        // `<` `<=` `>` `>=` on an adt with registered operator impls (`Api::add_bin_op`)
        // dispatch at runtime and answer a bool -- `==`/`!=` stay structural.
        // `Percent` is stricter: it only compares against another `Percent` so
        // `growth > 5` (comparing 6% against bare 5) is caught at compile time.
        if !matches!(self.op, EqualityOp::Equal | EqualityOp::NotEqual) {
            let is_pct = |t: &Ty| matches!(t, Ty::Adt(id, _) if solver.adts[*id].name == "Percent");
            if is_pct(&lhs_n) || is_pct(&rhs_n) {
                if is_pct(&lhs_n) && is_pct(&rhs_n) {
                    return Ok(Ty::Bool);
                }
                let other = if is_pct(&lhs_n) { &rhs_n } else { &lhs_n };
                return Err(PercentOpError {
                    src: solver.src(location),
                    at: location.into(),
                    msg: format!("cannot compare `Percent` with `{other}`"),
                    label: "a percentage is a ratio, not a bare number".into(),
                    help: "compare two percentages (e.g. `50% < 400%`) or convert explicitly with `.ratio()`".into(),
                }
                .into());
            }
            let has_ops = |t: &Ty| matches!(t, Ty::Adt(id, _) if solver.adts[*id].flags.contains(AdtFlags::HAS_OPS));
            if has_ops(&lhs_n) || has_ops(&rhs_n) {
                return Ok(Ty::Bool);
            }
            if let Some(names) = cmp_method_names(self.op)
                && let Some(ty) = op_dispatch(
                    solver,
                    id,
                    names,
                    &self.left,
                    &self.right,
                    &lhs_n,
                    &rhs_n,
                    location,
                )?
            {
                return Ok(ty);
            }
            // a type that implements `Ord` and has no `lt`: `a < b` is
            // `a.cmp(b) < 0` r[impl lina.protocol.ord]
            if let Ty::Adt(aid, _) | Ty::Identity(aid, _) = &lhs_n
                && solver.implements_named(*aid, "Ord")
            {
                let at = location;
                let cmp = Expr::new(
                    ExprKind::Call(Call {
                        left: Expr::new(
                            ExprKind::Access(Access::Dot {
                                left: self.left.clone(),
                                right: Expr::new(ExprKind::Ident(Ident::new("cmp", at)), at),
                                kind: parse::AccessKind::Direct,
                            }),
                            at,
                        ),
                        arguments: vec![Argument {
                            name: None,
                            value: self.right.clone(),
                        }],
                    }),
                    at,
                );
                let rewritten = Expr::new(
                    ExprKind::Equality(Equality {
                        left: cmp,
                        op: self.op,
                        right: Expr::new(ExprKind::Literal(Literal::Int(0)), at),
                    }),
                    at,
                );
                let ty = rewritten.query(solver)?;
                solver.rewrites.insert(id, rewritten);
                return Ok(ty);
            }
            // unresolved operands on a relational op (`r.x <= r.w` inside `Rect<T>`):
            // anywhere the comparison could run both sides already agree, so a shared
            // var settles to `bool` and a lone vid pins to the concrete operand's type
            let mut lhs_n = lhs_n.clone();
            let mut rhs_n = rhs_n.clone();
            loop {
                match (&lhs_n, &rhs_n) {
                    (Ty::Vid(a), Ty::Vid(b)) if a == b => return Ok(Ty::Bool),
                    (Ty::Param(a), Ty::Param(b)) if a == b => return Ok(Ty::Bool),
                    (Ty::Vid(_), _) | (_, Ty::Vid(_)) => {
                        let mut l = lhs_n.clone();
                        let mut r = rhs_n.clone();
                        if l.fulfill_ty(&mut r, solver).is_err() {
                            break;
                        }
                        lhs_n = l.normalized(solver);
                        rhs_n = r.normalized(solver);
                    }
                    _ => {
                        return if (lhs_n.is_numeric() && rhs_n.is_numeric())
                            || (lhs_n == Ty::Str && rhs_n == Ty::Str)
                        {
                            Ok(Ty::Bool)
                        } else {
                            Err(InvalidComparison {
                                src: solver.src(location),
                                at: location.into(),
                            }
                            .into())
                        };
                    }
                }
            }
        }
        // `==`/`!=` on `any` (a `raise` payload): structural eq is total at
        // runtime, no static claim needed — `e == AscDesc::Desc` just asks.
        if matches!(self.op, EqualityOp::Equal | EqualityOp::NotEqual)
            && (lhs_n == Ty::Any || rhs_n == Ty::Any)
        {
            return Ok(Ty::Bool);
        }
        match (&lhs, &rhs) {
            (Ty::Null, Ty::Option(_)) | (Ty::Option(_), Ty::Null) => Ok(()),
            (l, r) if l.is_numeric() && r.is_numeric() => Ok(()),
            _ if matches!(self.op, EqualityOp::Equal | EqualityOp::NotEqual) => {
                // the LHS-driven rule lets `T? == T` coerce; mirror it when only the rhs
                // is optional so `T == T?` is equally legal (compare-inner -- null vs a
                // value is just false). the mirror needs a settled non-option lhs, so
                // inference for unresolved operands keeps pinning rhs to lhs as before.
                let l = lhs.clone().normalized(solver);
                let r = rhs.clone().normalized(solver);
                // `x == null` where x can never be null: the declaration is
                // what's wrong, not the `null` -- label the operand and name
                // the `?` it wants rather than a bare type mismatch.
                let settled = |t: &Ty| {
                    !matches!(
                        t,
                        Ty::Option(_) | Ty::Null | Ty::Any | Ty::Never | Ty::Vid(_)
                    )
                };
                let never_null = if matches!(r, Ty::Null) && settled(&l) {
                    Some((self.left.location(), l.to_string()))
                } else if matches!(l, Ty::Null) && settled(&r) {
                    Some((self.right.location(), r.to_string()))
                } else {
                    None
                };
                if let Some((at, ty)) = never_null {
                    let (op, answer) = match self.op {
                        EqualityOp::Equal => ("==", "false"),
                        _ => ("!=", "true"),
                    };
                    return Err(NeverNull {
                        src: solver.src(location),
                        at: at.into(),
                        ty,
                        op,
                        answer,
                    }
                    .into());
                }
                if matches!(r, Ty::Option(_)) && !matches!(l, Ty::Option(_) | Ty::Vid(_)) {
                    self.left.fulfill_ty(self.right.query(solver)?, solver)
                } else {
                    self.right.fulfill_ty(self.left.query(solver)?, solver)
                }
            }
            _ if lhs.clone().normalized(solver) == Ty::Str
                && rhs.clone().normalized(solver) == Ty::Str =>
            {
                Ok(())
            }
            _ => Err(InvalidComparison {
                src: solver.src(location),
                at: location.into(),
            })?,
        }?;

        Ok(Ty::Bool)
    }
}

impl Solve for Evaluation {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        if self.op == EvaluationOp::Pow {
            return solve_pow(self, id, location, solver);
        }
        solver.dec_literal_beside(&self.left, &self.right)?;
        fn eval(
            op: EvaluationOp,
            lhs: &Ty,
            rhs: &Ty,
            location: Location,
            solver: &Solver,
        ) -> Result<Ty> {
            // a named operator reaching here found no method on either side:
            // say which methods would have caught it (r[impl lina.op.named])
            // `a ∧ b` on two bools reads as logic, but `∧`/`∨` are named
            // operators: point at `&&`/`||`
            let plain = |t: &Ty| matches!(t, Ty::Bool | Ty::Int | Ty::Float);
            if matches!(op, EvaluationOp::Wedge | EvaluationOp::Vee) && plain(lhs) && plain(rhs) {
                let keyboard = if op == EvaluationOp::Wedge {
                    "&&"
                } else {
                    "||"
                };
                return Err(crate::errors::LogicGlyph {
                    src: solver.src(location),
                    at: location.into(),
                    op: op.to_string(),
                    keyboard,
                    lhs: lhs.to_string(),
                    rhs: rhs.to_string(),
                }
                .into());
            }
            if op.is_named() {
                let (method, rmethod) = op_method_names(op);
                return Err(UnboundOperator {
                    src: solver.src(location),
                    at: location.into(),
                    lhs: lhs.to_string(),
                    rhs: rhs.to_string(),
                    op: op.to_string(),
                    method,
                    rmethod,
                }
                .into());
            }
            match (lhs, rhs) {
                (Ty::Str, Ty::Str) if op == EvaluationOp::Plus => Ok(Ty::Str),
                (Ty::Bool, Ty::Bool) if op.is_binary() => Ok(Ty::Bool),
                (Ty::Int, Ty::Int) if op == EvaluationOp::Divide => Ok(Ty::Float),
                (Ty::Int, Ty::Int) => Ok(Ty::Int),
                (Ty::Float, Ty::Float) | (Ty::Int, Ty::Float) | (Ty::Float, Ty::Int)
                    if !op.is_bitwise() =>
                {
                    Ok(Ty::Float)
                }

                (Ty::Tuple(a), Ty::Tuple(b)) if a.len() == b.len() => a
                    .iter()
                    .zip(b)
                    .map(|(a, b)| eval(op, a, b, location, solver))
                    .collect::<Result<Vec<Ty>>>()
                    .map(Ty::Tuple),

                (Ty::Tuple(elems), s) if matches!(s, Ty::Int | Ty::Float) => elems
                    .iter()
                    .map(|e| eval(op, e, s, location, solver))
                    .collect::<Result<Vec<Ty>>>()
                    .map(Ty::Tuple),

                (s, Ty::Tuple(elems)) if matches!(s, Ty::Int | Ty::Float) => elems
                    .iter()
                    .map(|e| eval(op, s, e, location, solver))
                    .collect::<Result<Vec<Ty>>>()
                    .map(Ty::Tuple),

                // `Template` (`t"..."`) concatenates with `Template` or `str` via `+`,
                // always producing a `Template` that preserves all live holes.
                (l, r)
                    if matches!(l, Ty::Adt(id, _) if solver.adts[*id].name == "Template")
                        || matches!(r, Ty::Adt(id, _) if solver.adts[*id].name == "Template") =>
                {
                    let is_tpl =
                        |t: &Ty| matches!(t, Ty::Adt(id, _) if solver.adts[*id].name == "Template");
                    let tpl_ty = if is_tpl(l) { l.clone() } else { r.clone() };
                    match (is_tpl(l), is_tpl(r), op) {
                        (true, true, EvaluationOp::Plus) => Ok(tpl_ty),
                        (true, false, EvaluationOp::Plus) if matches!(r, Ty::Str) => Ok(tpl_ty),
                        (false, true, EvaluationOp::Plus) if matches!(l, Ty::Str) => Ok(tpl_ty),
                        _ => Err(InvalidEvaluation {
                            src: solver.src(location),
                            at: location.into(),
                            op: op.to_string(),
                            lhs: l.to_string(),
                            rhs: r.to_string(),
                        }
                        .into()),
                    }
                }

                // `Percent` is a first-class ratio:
                // - `Percent +|-|* Percent -> Percent`, `Percent / Percent -> float`
                // - `Percent * (int|float) -> float` (and commutative), `Percent / (int|float) -> Percent`
                // - `Percent * Interval -> Interval` (and commutative)
                // - Adding/subtracting `Percent` and a non-`Percent` is a compile error.
                (l, r)
                    if matches!(l, Ty::Adt(id, _) if solver.adts[*id].name == "Percent")
                        || matches!(r, Ty::Adt(id, _) if solver.adts[*id].name == "Percent") =>
                {
                    let is_pct = |t: &Ty| matches!(t, Ty::Adt(id, _) if solver.adts[*id].name == "Percent");
                    let is_iv = |t: &Ty| matches!(t, Ty::Adt(id, _) if solver.adts[*id].name == "Interval");
                    let is_num = |t: &Ty| matches!(t, Ty::Int | Ty::Float);
                    match (is_pct(l), is_pct(r), op) {
                        (true, true, EvaluationOp::Plus | EvaluationOp::Minus | EvaluationOp::Multiply) => {
                            Ok(lhs.clone())
                        }
                        (true, true, EvaluationOp::Divide) => Ok(Ty::Float),
                        (true, false, EvaluationOp::Multiply) if is_num(r) => Ok(Ty::Float),
                        (false, true, EvaluationOp::Multiply) if is_num(l) => Ok(Ty::Float),
                        (true, false, EvaluationOp::Divide) if is_num(r) => Ok(lhs.clone()),
                        (true, false, EvaluationOp::Multiply) if is_iv(r) => Ok(rhs.clone()),
                        (false, true, EvaluationOp::Multiply) if is_iv(l) => Ok(lhs.clone()),
                        (_, _, EvaluationOp::Plus | EvaluationOp::Minus) => {
                            let other = if is_pct(l) { r } else { l };
                            Err(PercentOpError {
                                src: solver.src(location),
                                at: location.into(),
                                msg: format!("cannot use `{op}` with `Percent` and `{other}`"),
                                label: "a percentage is a ratio, not an absolute quantity".into(),
                                help: "write `x * (100% + p)` or `x * (100% - p)` for a relative change, or `p.ratio()` for the bare float".into(),
                            }
                            .into())
                        }
                        _ => Err(PercentOpError {
                            src: solver.src(location),
                            at: location.into(),
                            msg: format!("cannot use `{op}` with `{l}` and `{r}`"),
                            label: "unsupported operation on `Percent`".into(),
                            help: "use `.ratio()` to convert a `Percent` to a dimensionless `float`".into(),
                        }
                        .into()),
                    }
                }

                // adts with registered operator impls (`Api::add_bin_op`) typecheck
                // here and dispatch at runtime — the result is the flagged operand's
                // type by convention (LHS wins when both are flagged).
                (Ty::Adt(l, _), _) if solver.adts[*l].flags.contains(AdtFlags::HAS_OPS) => {
                    Ok(lhs.clone())
                }
                (_, Ty::Adt(r, _)) if solver.adts[*r].flags.contains(AdtFlags::HAS_OPS) => {
                    Ok(rhs.clone())
                }

                // an option operand: the operator wants the value inside.
                // Name the unwrap (and the `x?` arm binding) rather than
                // "cannot use `+` with `int?` and `int`".
                // r[impl lina.option.operand]
                (opt @ Ty::Option(_), _) | (_, opt @ Ty::Option(_)) => Err(OptionOperand {
                    src: solver.src(location),
                    at: location.into(),
                    ty: opt.to_string(),
                    op: op.to_string(),
                }
                .into()),

                (lhs, rhs) => Err(InvalidEvaluation {
                    src: solver.src(location),
                    at: location.into(),
                    lhs: lhs.to_string(),
                    op: op.to_string(),
                    rhs: rhs.to_string(),
                }
                .into()),
            }
        }

        let lhs = self.left.query(solver)?;
        let rhs = self.right.query(solver)?;
        let mut lhs_n = lhs.clone().normalized(solver);
        let mut rhs_n = rhs.clone().normalized(solver);
        // `z1 + z2`, `z1 - z2`: two frames add as Z-sets (frames.rs)
        if let Some(ty) = solver.frame_evaluation(id, self, &lhs_n, &rhs_n, location)? {
            return Ok(ty);
        }
        // an operand typed by a pact (`x: Num`, or `x: T` under `<T: Num>`):
        // the operator is the pact's method, dispatched at runtime
        if let Some(ty) = pact_binary_dispatch(
            solver,
            id,
            op_method_names(self.op),
            &self.left,
            &self.right,
            &lhs_n,
            &rhs_n,
            location,
        )? {
            return Ok(ty);
        }
        // a pact-typed operand whose pacts declare neither method: nothing
        // could run this at runtime, so say so now r[impl lina.pact.binary]
        if solver.pacts_of(&lhs_n).is_some() || solver.pacts_of(&rhs_n).is_some() {
            let (method, rmethod) = op_method_names(self.op);
            return Err(UnboundOperator {
                src: solver.src(location),
                at: location.into(),
                lhs: lhs_n.to_string(),
                rhs: rhs_n.to_string(),
                op: self.op.to_string(),
                method,
                rmethod,
            }
            .into());
        }
        // the VM-level overloads of `PlExpr`/`Tensor` cover the arithmetic
        // operators only; a named operator on them is its method or nothing
        if !self.op.is_named()
            && let Some(ty) = plexpr_overload_ty(&lhs_n, &rhs_n, solver)
                .or_else(|| tensor_overload_ty(&lhs_n, &rhs_n, solver))
                .or_else(|| dec_overload_ty(&lhs_n, &rhs_n, solver))
        {
            return Ok(ty);
        }
        // unresolved operands -- `r.x + r.w` on a `Rect<T>` receiver, or two params of an
        // unannotated `fn` -- share one type wherever `op` could run, so unify them (or pin
        // a lone vid to the concrete side) and answer that type. `/` never rides the
        // operand var: `int / int` already widens to `float`. settling a vid can reveal a
        // `Param` pair, so loop until no vid remains.
        loop {
            match (&lhs_n, &rhs_n) {
                (Ty::Vid(a), Ty::Vid(b)) if a == b => {
                    return Ok(match self.op {
                        EvaluationOp::Divide => Ty::Float,
                        _ => lhs_n,
                    });
                }
                (Ty::Param(a), Ty::Param(b)) if a == b => {
                    return Ok(match self.op {
                        EvaluationOp::Divide => Ty::Float,
                        _ => lhs_n,
                    });
                }
                // `a.w * 0.5`-style scalar math: `int` keeps the param's slot (an `int`
                // instantiation stays `int`, `float` stays `float`), while a `float`
                // operand widens the answer the same way it widens `int`s
                (Ty::Param(_), t) | (t, Ty::Param(_)) if t.is_numeric() => {
                    return Ok(if self.op == EvaluationOp::Divide || *t == Ty::Float {
                        Ty::Float
                    } else if matches!(lhs_n, Ty::Param(_)) {
                        lhs_n.clone()
                    } else {
                        rhs_n.clone()
                    });
                }
                (Ty::Vid(_), Ty::Vid(_)) => {
                    let mut l = lhs_n.clone();
                    let mut r = rhs_n.clone();
                    l.fulfill_ty(&mut r, solver)
                        .map_err(|e| e.into_type_mismatch(solver, location))?;
                    lhs_n = l.normalized(solver);
                    rhs_n = r.normalized(solver);
                }
                (Ty::Vid(_), _) | (_, Ty::Vid(_)) => {
                    let mut l = lhs_n.clone();
                    let mut r = rhs_n.clone();
                    if l.fulfill_ty(&mut r, solver).is_err() {
                        break;
                    }
                    lhs_n = l.normalized(solver);
                    rhs_n = r.normalized(solver);
                }
                _ => break,
            }
        }
        // r[impl lina.op.compose-fn]
        // `f ∘ g` on two functions: the prelude's `compose(f, g)`
        if self.op == EvaluationOp::Compose
            && matches!(lhs_n, Ty::Fn(_))
            && matches!(rhs_n, Ty::Fn(_))
            && let Some(ty) = compose_fns(solver, id, &self.left, &self.right, location)?
        {
            return Ok(ty);
        }
        // two lists whose elements meet join first (`union`/`minus`), so `[] + [1, 2]`
        // is `[1, 2]`; only a right side that is not such a list reaches `add`/`sub`,
        // which take one item (r[impl lina.list.concat.unify])
        if let Some(ty) =
            seq_op_dispatch(solver, id, self.op, &self.right, &lhs_n, &rhs_n, location)?
        {
            return Ok(ty);
        }
        if let Some(ty) = op_dispatch(
            solver,
            id,
            op_method_names(self.op),
            &self.left,
            &self.right,
            &lhs_n,
            &rhs_n,
            location,
        )? {
            return Ok(ty);
        }
        // r[impl lina.group.affine.add-posts]
        if let Some(e) = crate::affine::binary(solver, self.op, &lhs_n, &rhs_n, location) {
            return Err(e);
        }
        eval(self.op, &lhs_n, &rhs_n, location, solver)
    }
}

/// `a ^ b` is `a.pow(b)`, through the `Pow` pact (r[impl lina.op.pow]).
/// On the numbers the operands are made to fit the built-in `pow`s, which
/// stay the fast path: `int ^ int` is an `int`, a negative literal int
/// exponent or any `float` operand gives a `float` (r[impl lina.op.pow.types]).
/// A literal exponent stays a literal, so the dims pass reads `w ^ 2` as `px^2`.
fn solve_pow(ev: &Evaluation, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
    let at = location;
    let lhs = ev.left.query(solver)?.normalized(solver);
    let rhs = ev.right.query(solver)?.normalized(solver);
    let to_float = |e: &Expr, solver: &mut Solver| -> Expr {
        match crate::utils::signed_int_lit(e) {
            Some(n) => Expr::new(ExprKind::Literal(Literal::Float(n as f64)), e.location()),
            None => {
                let call = Expr::new(
                    ExprKind::Call(Call {
                        left: Expr::new(
                            ExprKind::Access(Access::Dot {
                                left: e.clone(),
                                right: Expr::new(ExprKind::Ident(Ident::new("to_float", at)), at),
                                kind: parse::AccessKind::Direct,
                            }),
                            at,
                        ),
                        arguments: vec![],
                    }),
                    at,
                );
                solver.pow_to_floats.insert(call.id());
                call
            }
        }
    };
    let negative_lit = crate::utils::signed_int_lit(&ev.right).is_some_and(|n| n < 0);
    let (base, exp) = match (&lhs, &rhs) {
        (Ty::Int, Ty::Int) if negative_lit => {
            (to_float(&ev.left, solver), to_float(&ev.right, solver))
        }
        (Ty::Int, Ty::Int) | (Ty::Float, Ty::Float) => (ev.left.clone(), ev.right.clone()),
        (Ty::Float, Ty::Int) => (ev.left.clone(), to_float(&ev.right, solver)),
        (Ty::Int, Ty::Float) => (to_float(&ev.left, solver), ev.right.clone()),
        _ => (ev.left.clone(), ev.right.clone()),
    };
    let call = Expr::new(
        ExprKind::Call(Call {
            left: Expr::new(
                ExprKind::Access(Access::Dot {
                    left: base,
                    right: Expr::new(ExprKind::Ident(Ident::new("pow", at)), at),
                    kind: parse::AccessKind::Direct,
                }),
                at,
            ),
            arguments: vec![Argument {
                name: None,
                value: exp,
            }],
        }),
        at,
    );
    solver.caret_pows.insert(call.id());
    let ty = call.query(solver)?;
    solver.rewrites.insert(id, call);
    Ok(ty)
}

impl Solve for For {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        // `for x? in xs { body }` walks the non-null elements: it is
        // `for e in xs { if let x? = e { body } }` (r[impl lina.for.nullbind])
        if let PatKind::NullBind(_) = self.binding.kind() {
            let at = self.binding.location();
            let elem = Ident::new("__for_elem", at);
            let body = Expr::new(
                If {
                    condition: Expr::new(elem.clone().into(), at),
                    main_body: self.body.clone(),
                    else_expr: None,
                    binding: Some(self.binding.clone()),
                }
                .into(),
                self.body.location(),
            );
            let rewritten = Expr::new(
                For {
                    binding: Pat::new(PatKind::Ident(elem), at),
                    iterator: self.iterator.clone(),
                    body,
                }
                .into(),
                location,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        // `for r in &xs` iterates element places, not element copies -- the
        // `&` is the same marker an `inout` argument wears, scoped to a
        // loop's own freeze instead of a call's loan.
        // r[impl lina.for.inplace]
        let mut iterator = &self.iterator;
        while let ExprKind::Grouping(g) = iterator.kind() {
            iterator = &g.inner;
        }
        if let ExprKind::Call(c) = iterator.kind()
            && c.left
                .as_ident()
                .is_some_and(|i| i.lexeme == "__borrow_place")
        {
            return solver.solve_for_in_place(id, self, iterator, location);
        }

        // a range in the `for` head stays the counted loop, not a `Range`
        if let ExprKind::Range(_) = iterator.kind() {
            solver.for_ranges.insert(iterator.id());
        }

        // Run the loop
        solver.ribs.push_block();

        let iter_ty = self.iterator.query(solver)?.normalized(solver);
        // `for v in s.live` over a place generator binds the yielded
        // `__Place` itself: `v.f =` writes through the pull's descriptor,
        // `v =` stays the loop-variable error.
        // r[impl lina.for.place-iter]
        let place_elem = match &iter_ty {
            Ty::Fn(header)
                if header.parameters.is_empty()
                    && matches!(header.return_ty.as_ref(), Ty::Option(_)) =>
            {
                let Ty::Option(element) = header.return_ty.as_ref() else {
                    unreachable!()
                };
                solver
                    .is_place_type(&element.clone().normalized(solver))
                    .is_some()
            }
            _ => false,
        };
        match &iter_ty {
            Ty::Fn(header) if header.parameters.is_empty() => {
                if let Ty::Option(element) = header.return_ty.as_ref() {
                    solver.solve_pat(&self.binding, element.as_ref().clone())?;
                } else {
                    return Err(InvalidIterTarget {
                        src: solver.src(self.iterator.location()),
                        at: self.iterator.location().into(),
                        ty: iter_ty.to_string(),
                    }
                    .into());
                }
            }
            Ty::Str => {
                solver.solve_pat(&self.binding, Ty::Str)?;
            }
            Ty::Int => {
                solver.solve_pat(&self.binding, Ty::Int)?;
            }
            Ty::Array(value, _) => {
                solver.solve_pat(&self.binding, value.as_ref().clone())?;
            }
            // r[impl lina.dict.key.for]
            Ty::Dict(key, value) => {
                solver.solve_pat(
                    &self.binding,
                    Ty::Tuple(vec![key.as_ref().clone(), value.as_ref().clone()]),
                )?;
            }
            // a type with `fn iter(self) -> () -> T?` walks through its pull:
            // `for x in v` is `for x in v.iter()` r[impl lina.protocol.iter]
            ref t if solver.walks_by_iter(t) => {
                solver.ribs.pop();
                let at = self.iterator.location();
                let pull = Expr::new(
                    ExprKind::Call(Call {
                        left: Expr::new(
                            ExprKind::Access(Access::Dot {
                                left: self.iterator.clone(),
                                right: Expr::new(ExprKind::Ident(Ident::new("iter", at)), at),
                                kind: parse::AccessKind::Direct,
                            }),
                            at,
                        ),
                        arguments: vec![],
                    }),
                    at,
                );
                let rewritten = Expr::new(
                    ExprKind::For(For {
                        binding: self.binding.clone(),
                        iterator: pull,
                        body: self.body.clone(),
                    }),
                    location,
                );
                let ty = rewritten.query(solver)?;
                solver.rewrites.insert(id, rewritten);
                return Ok(ty);
            }
            other => Err(InvalidIterTarget {
                src: solver.src(self.iterator.location()),
                at: self.iterator.location().into(),
                ty: other.to_string(),
            })?,
        }

        // every name a `for` pattern binds is a loop variable -- `x`, and each member
        // of `for (i, v)` too: the member holds the pass's own copy, so `v = ...` /
        // `v += ...` must hit AssignToLoopVar exactly like `x = ...` does.
        // r[impl lina.for.elem-bind]
        for leaf in self.binding.bound_leaves() {
            if let Some(&dec_id) = solver.node_decs.get(&leaf.id()) {
                solver.decs[dec_id].kind = DecKind::LoopVar;
            }
        }

        // `for x in <not a place>` binds a fresh value every pass, so `x.f =` /
        // `x[i] =` writes on the element var die with it -- the assignment path
        // warns (r[lina.for.elem-write]). Dict iteration yields a fresh
        // `(key, value)` pair even when the dict itself is a place, so `p.1 =`
        // is dead there too.
        let fresh = if matches!(iter_ty, Ty::Dict(..)) {
            Some(crate::FreshElem::DictPair(self.iterator.to_string()))
        } else if place_elem {
            // the element IS a place descriptor -- `v.f =` writes through it
            // to the stored slot, the opposite of a dead copy.
            None
        } else if crate::root_and_path(&self.iterator)
            .and_then(|(root, _)| solver.ribs.resolve(root))
            .is_none()
        {
            Some(crate::FreshElem::Iterated(self.iterator.to_string()))
        } else {
            None
        };
        if let Some(fresh) = fresh
            && let Some(&dec_id) = solver.node_decs.get(&self.binding.id())
        {
            solver.ephemeral_elems.insert(dec_id, fresh);
        }

        // guard the iterated place against in-loop mutation -- `for x in xs { xs.push(0) }`
        // would grow the bound mid-loop. only arrays/dicts can be mutated at all, and only a
        // name-rooted iterator (`xs`, `s.arr`, `xs[0]` -- not `f()`) names a place to guard.
        let guard = match &iter_ty {
            Ty::Array(..) | Ty::Dict(..) => {
                crate::root_and_path(&self.iterator).and_then(|(root, path)| {
                    solver.ribs.resolve(root).map(|dec| crate::IterGuard {
                        dec,
                        path,
                        inplace: false,
                        iterated_at: self.iterator.location(),
                        name: self.iterator.to_string(),
                    })
                })
            }
            _ if place_elem => {
                // a place pull's open descriptors resolve through the
                // producer's store (`s.items` for `s.live`): freeze the
                // receiver root for the loop's extent so `s.items.push`,
                // `s.items = ` and `s = ` in the body can't stale them --
                // the same loan `for r in &xs` takes on its iterated place.
                // r[impl lina.for.place-iter-freeze]
                let produced_name = self
                    .iterator
                    .as_ident()
                    .and_then(|i| solver.ribs.resolve(i))
                    .and_then(|dec| solver.producer_roots.get(&dec))
                    .map(|(_, _, name)| name.clone());
                solver
                    .place_iter_receiver(&self.iterator)
                    .map(|(dec, path)| crate::IterGuard {
                        dec,
                        path,
                        inplace: true,
                        iterated_at: self.iterator.location(),
                        name: produced_name.unwrap_or_else(|| self.iterator.to_string()),
                    })
            }
            _ => None,
        };
        let guarded = guard.is_some();
        if let Some(guard) = guard {
            // a second place loan overlapping an in-place loan nests two
            // live sets of places into it (`for v in s.live` under `for v
            // in s.live`, or over `for r in &s.items`) -- refuse like a `&`
            // lend would. A plain `for` snapshots values and never conflicts.
            // r[impl lina.inout.exclusive]
            if guard.inplace {
                solver.check_iter_lend(guard.dec, &guard.path, self.iterator.location())?;
            }
            solver.iter_guards.push(guard);
        }
        let run = solver.run_loop_body(&self.body);
        if guarded {
            solver.iter_guards.pop();
        }
        let LoopRun {
            break_ty,
            collect_ty,
            ..
        } = run?;
        solver.ribs.pop();

        // Validate the types
        let break_ty = break_ty.unwrap_or_default();
        Ok(match (break_ty, collect_ty) {
            (Ty::Unit, None) => Ty::Unit,
            (bty, None) => Ty::Option(Box::new(bty)),
            (Ty::Unit, Some(cty)) => array!(cty),
            (_, Some(_)) => Err(BreakValueWhileCollection {
                src: solver.src(location),
                at: location.into(),
            })?,
        })
    }
}

impl Solve for FString {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let mut shows = false;
        for part in &self.parts {
            if let FStringPart::Expr(expr) = part {
                let ty = expr.query(solver)?.normalized(solver);
                shows |= solver.shows(&ty);
                // inside `T`'s `show`, every `T` this hole holds writes its
                // built-in form at run time too (r[impl lina.show.self])
                if let Some(aid) = solver.show_self {
                    solver.built_in_holes.insert(expr.id(), aid);
                }
            }
        }
        // a part whose type implements `Show` writes `part.show()`
        // r[impl lina.protocol.show]
        if shows {
            let mut parts = Vec::with_capacity(self.parts.len());
            for part in &self.parts {
                parts.push(match part {
                    FStringPart::Expr(expr)
                        if {
                            let ty = expr.query(solver)?.normalized(solver);
                            solver.shows(&ty)
                        } =>
                    {
                        FStringPart::Expr(show_call(expr))
                    }
                    other => other.clone(),
                });
            }
            let rewritten = Expr::new(ExprKind::FString(FString { parts }), location);
            rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
        }
        Ok(Ty::Str)
    }
}

/// `expr.show()`, for a value whose type implements `Show`.
fn show_call(expr: &Expr) -> Expr {
    let at = expr.location();
    Expr::new(
        ExprKind::Call(Call {
            left: Expr::new(
                ExprKind::Access(Access::Dot {
                    left: expr.clone(),
                    right: Expr::new(ExprKind::Ident(Ident::new("show", at)), at),
                    kind: parse::AccessKind::Direct,
                }),
                at,
            ),
            arguments: vec![],
        }),
        at,
    )
}

impl Solve for Function {
    fn solve(&self, id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        let vid = solver.node_vid(id);

        #[cfg(feature = "logging")]
        println!("{}", crate::utils::Printer::vid(&vid));

        // hoist only seeds the vid for top-level / impl-body fns. an unseeded vid here means
        // we're a `fn` inside a fn body -- mimas has no support for that scope, only closures.
        let Some(ty) = solver.sub(vid).cloned() else {
            Err(NestedFn {
                src: solver.src(self.name.location),
                at: self.name.location.into(),
                name: self.name.lexeme.clone(),
            })?
        };
        let Ty::Fn(fn_data) = ty else {
            unreachable!("hoist seeded the vid with something other than Ty::Fn")
        };
        let at = self.name.location;
        if solver.cached_bodies.contains(&(at.file_id, at.span.start)) {
            return Ok(Ty::Fn(fn_data));
        }
        if let Some(checked) = &mut solver.checked_bodies {
            checked.insert((at.file_id, at.span.start));
        }

        // declared type params are rigid names inside the body (`let y: T = x` is legal and
        // means exactly the caller's `T`). popped after the body's been checked
        solver.push_type_params(&self.type_params);

        // one rib holds the params and doubles as the capture barrier; the body's block pushes its
        // own scope on top.
        solver.ribs.push_function();
        let param_tys = fn_data.parameters.iter();
        let parse_params = self.parameters.iter();

        for (param, Binding { left, .. }) in param_tys.zip(parse_params) {
            solver.declare(left.as_ident().unwrap(), left.id(), param.ty.clone())?;
            // an `inout` param's dec holds a lent place: captures and returns
            // of it are escapes, so the name is worth remembering.
            // r[impl lina.inout.escape]
            if solver.inout_params.contains(&left.id())
                && let Some(&dec) = solver.node_decs.get(&left.id())
            {
                solver.inout_decs.insert(dec);
            }
        }

        // `where` predicates solve in the parameter scope -- `xs.len() > 2` sees
        // `xs` bound to its declared type. Each must be a bool; whether it provably
        // holds is a call-site question (see lens.rs), not a body-condition one.
        for w in &self.wheres {
            w.fulfill_ty(Ty::Bool, solver)?;
        }

        let expected_ty = fn_data.return_ty.as_ref().clone();
        solver.fn_stack.push(FnRun {
            expected_ty: expected_ty.clone(),
        });
        solver.control_flow.enter();
        solver.hint_records(&self.body, &expected_ty);
        solver.hint_returned_constructor(&self.body, &expected_ty);
        let body_ty = self.body.query(solver)?;
        solver.fn_stack.pop().unwrap();
        let flow = solver.control_flow.exit();

        if body_ty != Ty::Unit {
            // a `-> ()` body whose tail yields a settled value is a
            // missing `;`, not a type mismatch on the whole block
            let norm = body_ty.normalized(solver);
            let settled = !matches!(norm, Ty::Vid(_) | Ty::Never);
            if settled && expected_ty.clone().normalized(solver) == Ty::Unit {
                return Err(solver.unit_block_error(&self.body, norm));
            }
            self.body.fulfill_ty(expected_ty.clone(), solver)?;
        } else {
            let expected = expected_ty.clone().normalized(solver);
            // a still-open `->` isn't "known non-unit" -- skip NotAllPathsReturn
            // for it and let the settle below give it `()`. A `-> ()!` body
            // may fall off its end like a `-> ()` one: the fall-off is the
            // `Ok(())` a bare `return;` would give.
            if !matches!(expected, Ty::Vid(_))
                && expected != Ty::Unit
                && !is_unit_result(&expected, solver)
                && solver.control_flow.quantify(&flow) != Quantification::Universal
            {
                solver.pop_type_params();
                solver.ribs.pop();
                Err(NotAllPathsReturn {
                    src: solver.src(self.body.location()),
                    at: self.body.location().into(),
                    ty: expected.to_string(),
                })?;
            }
        }

        // r[impl lina.fn.inferred] an inferred `->` that stayed isolated --
        // never unified into any param's type, at any depth -- settles to
        // `()`: a call site must not get to pin the return of a body that
        // produced nothing for it. A `->` that reaches a param stays open
        // (`fn id(x) { x }` is `?x -> ?x`, `fn first(a) { a[0] }` is
        // `[?e] -> ?e`), and one that only aliases another fn's unsettled `->`
        // (`fn a() { b() }`) waits for that fn's own solve.
        if let Ty::Vid(v) = expected_ty
            && solver.sub(v).is_none()
            && !fn_data.parameters.iter().any(|p| p.ty.occurs(v, solver))
        {
            solver
                .register_sub(v, Ty::Unit)
                .map_err(|e| e.into_type_mismatch(solver, self.body.location()))?;
        }

        // `ensures` postconditions solve in a child scope over the parameters plus
        // `result` bound to the settled return type (r[impl lina.contract.ensures]).
        if !self.ensures.is_empty() {
            let ret_ty = expected_ty.clone().normalized(solver);
            solver.ribs.push_block();
            let result_ident = parse::expr::Ident::new("result", self.name.location);
            let result_node = NodeId::new();
            solver.declare(&result_ident, result_node, ret_ty)?;
            if let Some(&result_dec) = solver.node_decs.get(&result_node) {
                solver.ensures_result_decs.insert(id, result_dec);
            }
            for e in &self.ensures {
                e.fulfill_ty(Ty::Bool, solver)?;
            }
            solver.ribs.pop();
            solver.check_fn_ensures(
                &self.name.lexeme,
                &self.parameters,
                &self.wheres,
                &self.ensures,
                &self.body,
            )?;
        }

        solver.pop_type_params();
        solver.ribs.pop();

        // a `const` may call this fn if its body folds: record the body (its
        // node_decs are now in place) keyed by the fn's own dec so a call
        // site can bind params to literal args and fold (r[lina.const.eval])
        if let Some(&dec) = solver.node_decs.get(&id) {
            let params = self
                .parameters
                .iter()
                .filter_map(|b| solver.node_decs.get(&b.left.id()).copied())
                .collect();
            solver.const_items.insert(
                dec,
                crate::solver::ConstItem {
                    params,
                    body: self.body.clone(),
                    method: self.is_method(),
                },
            );
        }

        Ok(Ty::Fn(fn_data.clone()))
    }
}

impl Solve for Grouping {
    fn solve(&self, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        self.inner.query(solver)
    }
}

impl Solve for Ident {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        // `Down` where enum `Dir` is expected: `Dir::Down`, through the atom
        // that fits its slot (r[impl lina.enum.bare])
        if let Some(eid) = bare_variant_slot(solver, id, &self.lexeme) {
            solver.refuse_bare_clash(self, eid)?;
            let atom = Expr::new(
                ExprKind::Atom(parse::Atom::new(self.clone(), parse::AtomPayload::None)),
                location,
            );
            solver.note_record_hint(atom.id(), Ty::adt(eid));
            let ty = atom.query(solver)?;
            solver.rewrites.insert(id, atom);
            return Ok(ty);
        }
        let ty = self.query(solver)?;
        let resolved = solver.ribs.resolve_with_closures(self);
        // a unit constant (`kWh` reads as `1kWh`) or `@alias`/`@glyph` link resolved through
        // `resolve_name`'s fallback, not the ribs -- it counts as bound so the use site links its dec
        let resolved = resolved
            .or_else(|| {
                solver
                    .unit_consts
                    .get(&self.lexeme)
                    .map(|&(dec, _)| (dec, Vec::new()))
            })
            .or_else(|| solver.node_decs.get(&self.id).map(|&dec| (dec, Vec::new())));
        let bound = resolved.is_some();

        let ty = if let Some((dec_id, ref crossed)) = resolved
            && crossed.is_empty()
            && let Some((_, narrowed)) = solver
                .active_narrows
                .iter()
                .rev()
                .find(|(d, _)| *d == dec_id)
        {
            narrowed.clone()
        } else {
            ty
        };

        if let Some(value) = solver.place_read(id, self, &ty)? {
            return Ok(value);
        }

        // mark this usage; every closure boundary crossed on the way to the binding captures it
        if let Some((dec_id, crossed)) = resolved {
            solver.node_decs.insert(id, dec_id);
            if matches!(solver.decs[dec_id].kind, DecKind::Local | DecKind::LoopVar) {
                for closure in &crossed {
                    solver
                        .closure_captures
                        .entry(*closure)
                        .or_default()
                        .insert(dec_id);
                }
                // an inout param's place is lent for the call it arrived on --
                // a closure that keeps it would outlive the loan.
                // r[impl lina.inout.escape]
                if solver.inout_decs.contains(&dec_id) && !crossed.is_empty() {
                    Err(crate::errors::InoutEscape {
                        src: solver.src(self.location()),
                        at: self.location().into(),
                        name: self.lexeme.clone(),
                        via: "captured by a closure".to_string(),
                    })?;
                }
            }
            // a pact name resolves so `P::CONST` paths have a head type, but
            // it has no value form -- a bare use ICEs at codegen. The `let`
            // check covers only ident RHSes; expression statements like the
            // stray second name of `impl P for S via Q Q` land here.
            if matches!(solver.decs[dec_id].kind, DecKind::Pact(_)) {
                Err(crate::errors::PactIsNotAValue {
                    src: solver.src(self.location()),
                    at: self.location().into(),
                })?;
            }
        }

        if let Some((adt, _)) = ty.applied() {
            let members = {
                let lock = &solver.adts[&adt];
                (self.lexeme == lock.name && lock.is_tuple_struct())
                    .then(|| lock.as_tuple().members.clone())
            };
            if let Some(members) = members {
                // `let make = Point;` on `struct Point<T>(T, T)`: the ctor value instantiates
                // the adt's params fresh, so each `make(..)` call picks its own `T`
                let ret = solver.instantiated_adt(adt);
                let ctor_args: Vec<Ty> = match &ret {
                    Ty::Adt(_, args) => args.clone(),
                    _ => vec![],
                };
                let params = members
                    .into_iter()
                    .map(|m| {
                        FnParam::new(
                            None,
                            solver.specialize(&m, adt, &ctor_args).normalized(solver),
                            false,
                        )
                    })
                    .collect();
                return Ok(Ty::Fn(FnHeader::new(params, ret, false).ctor()));
            }
        }

        // modules and builtin namespaces have a type for `::` paths to resolve against (see
        // [Solver::resolve_path_head]), but they aren't values
        if let Ty::Adt(adt, _) = &ty {
            let flags = solver.adts[adt].flags;
            if !bound || flags.intersects(AdtFlags::IS_MODULE | AdtFlags::IS_BUILTIN) {
                Err(NotAValue {
                    src: solver.src(self.location()),
                    at: self.location().into(),
                    name: self.lexeme.clone(),
                })?
            }
        }
        Ok(ty)
    }
}

/// Look through the coverage probes' value argument. `cov::dec` returns
/// its decision value unchanged; instrumentation injects it around decisions,
/// and the wrapper must not hide the null test used for narrowing.
fn cov_probe_transparent(mut condition: &Expr) -> &Expr {
    loop {
        let ExprKind::Call(call) = condition.kind() else {
            return condition;
        };
        let ExprKind::Access(Access::DoubleColon { left, right }) = call.left.kind() else {
            return condition;
        };
        let cov = matches!(left.kind(), ExprKind::Ident(id) if id.lexeme == "cov");
        let identity = matches!(right.lexeme.as_str(), "dec");
        if !cov || !identity {
            return condition;
        }
        let Some(last) = call.arguments.last() else {
            return condition;
        };
        condition = &last.value;
    }
}

/// Read `x == null` / `x != null` as a narrowing test on a stable local.
/// r[impl lina.union.narrow.null]
/// Null is not a union member, so this stays separate from `is`: the useful
/// fact is whether an option's outer null half remains possible.
fn null_test_narrow(solver: &mut Solver, condition: &Expr) -> Option<(DecId, Ty, Ty)> {
    let ExprKind::Equality(eq) = condition.kind() else {
        return None;
    };
    if !matches!(eq.op, EqualityOp::Equal | EqualityOp::NotEqual) {
        return None;
    }
    let left = cov_probe_transparent(&eq.left);
    let right = cov_probe_transparent(&eq.right);
    let left_null = matches!(left.kind(), ExprKind::Literal(Literal::Null));
    let right_null = matches!(right.kind(), ExprKind::Literal(Literal::Null));
    let value = match (left_null, right_null) {
        (true, false) => right,
        (false, true) => left,
        _ => return None,
    };
    // a stable path (`p.a`, `d["k"]`) narrows through its synthetic dec
    // (r[impl lina.union.narrow.path])
    let dec = match value.as_ident() {
        Some(ident) => {
            let dec = solver.ribs.resolve(ident)?;
            let stable = matches!(solver.decs[dec].kind, DecKind::Local | DecKind::LoopVar)
                || ident.lexeme == "self";
            if !stable {
                return None;
            }
            dec
        }
        None => solver.path_dec(value)?,
    };
    let scrut = solver.node_ty(value.id())?.normalized(solver);
    let nonnull = match scrut.clone() {
        Ty::Option(inner) => {
            // an open payload (`Vid`) stays open here; note it so `x!` passes through
            // (r[impl lina.union.narrow.open-payload])
            solver.note_nonnull_payload(&inner);
            *inner
        }
        Ty::Null => Ty::Never,
        other => other,
    };
    let (positive, negative) = if matches!(eq.op, EqualityOp::Equal) {
        (Ty::Null, nonnull)
    } else {
        (nonnull, Ty::Null)
    };
    Some((dec, positive, negative))
}

/// `k in d` proves `d[k]` holds a value: it narrows the path `d[k]` to the dict's
/// value type. `k not in d` proves nothing about `d[k]` worth keeping.
/// r[impl lina.union.narrow.in]
fn in_test_narrow(solver: &mut Solver, test: &parse::In) -> Option<(DecId, Ty, Ty)> {
    let Ty::Dict(_, value) = solver.node_ty(test.right.id())?.normalized(solver) else {
        return None;
    };
    let read = Expr::new(
        ExprKind::Access(Access::Square {
            left: test.right.clone(),
            key: test.left.clone(),
            kind: parse::AccessKind::Direct,
        }),
        test.right.location(),
    );
    let dec = solver.path_dec(&read)?;
    let maybe = Ty::Option(value.clone());
    let value = value.normalized(solver);
    solver.note_nonnull_payload(&value);
    if test.condition { Some((dec, value, maybe)) } else { Some((dec, maybe, value)) }
}

/// The narrowing facts a boolean condition proves when it has outcome
/// `truth`. Composite short-circuit operators are asymmetric: `&&` proves
/// both sides when true but nothing single-sided when false, while `||`
/// proves both sides false when false but nothing single-sided when true.
/// Negation swaps the outcome. r[impl lina.union.narrow]
fn condition_narrows(solver: &mut Solver, condition: &Expr, truth: bool) -> Vec<(DecId, Ty)> {
    let condition = cov_probe_transparent(condition);
    match condition.kind() {
        ExprKind::Grouping(group) => condition_narrows(solver, &group.inner, truth),
        ExprKind::Unary(unary) if unary.op == UnaryOp::Not => {
            condition_narrows(solver, &unary.right, !truth)
        }
        ExprKind::Logical(logical) => match (logical.op, truth) {
            (LogicalOp::And, true) => {
                let mut out = condition_narrows(solver, &logical.left, true);
                out.extend(condition_narrows(solver, &logical.right, true));
                out
            }
            (LogicalOp::Or, false) => {
                let mut out = condition_narrows(solver, &logical.left, false);
                out.extend(condition_narrows(solver, &logical.right, false));
                out
            }
            _ => Vec::new(),
        },
        _ => {
            let narrow = match condition.kind() {
                ExprKind::Is(_) => solver
                    .is_narrows
                    .get(&condition.id())
                    .map(|n| (n.dec, n.positive.clone(), n.negative.clone())),
                ExprKind::Equality(_) => null_test_narrow(solver, condition),
                ExprKind::In(test) => in_test_narrow(solver, test),
                _ => None,
            };
            narrow
                .map(|(dec, positive, negative)| {
                    vec![(dec, if truth { positive } else { negative })]
                })
                .unwrap_or_default()
        }
    }
}

impl Solve for If {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        if let Some(binding) = self.binding.as_ref() {
            let scrut_ty = self.condition.query(solver)?.normalized(solver);
            solver.ribs.push_block();
            // `if let` over an option binds the unwrapped value (implicit null test). an explicit
            // `?` pattern does its own unwrapping, so leave the option intact for it.
            solver.solve_match_pat(binding, scrut_ty, false)?;
        } else {
            self.condition.fulfill_ty(Ty::Bool, solver)?;
        }

        let positive_narrows = condition_narrows(solver, &self.condition, true);
        let negative_narrows = condition_narrows(solver, &self.condition, false);
        let positive_narrow_len = solver.active_narrows.len();
        for (dec, ty) in &positive_narrows {
            solver.active_narrows.push((*dec, ty.clone()));
        }
        let paths_before = solver.path_keys_snapshot();
        let aliases_before = solver.alias_roots_snapshot();
        solver.control_flow.enter();
        let positive_ty = self.main_body.query(solver)?;
        let positive = solver.control_flow.exit();
        solver.active_narrows.truncate(positive_narrow_len);
        // the else arm starts from the paths as they were before the main arm wrote any
        let paths_after_main = solver.path_keys_swap(paths_before.clone());
        let aliases_after_main = solver.alias_roots_swap(aliases_before);

        // Ensure the branches match, or coercse an option.
        let positive_never = matches!(positive_ty.clone().normalized(solver), Ty::Never);
        let mut negative_never = false;
        let (ty, negative) = if let Some(else_expr) = self.else_expr.as_ref() {
            let negative_narrow_len = solver.active_narrows.len();
            for (dec, ty) in &negative_narrows {
                solver.active_narrows.push((*dec, ty.clone()));
            }
            solver.control_flow.enter();
            // an error *inside* the else arm is real -- only a failure to unify the
            // arm's type with the main body's may fall back to option coercion
            // (otherwise the retry below re-reads a half-solved cache and swallows
            // the error, leaving unresolved nodes for the emitter to panic on)
            let else_ty = else_expr.query(solver)?;
            negative_never = matches!(else_ty.clone().normalized(solver), Ty::Never);
            let ty = if matches!(positive_ty.clone().normalized(solver), Ty::Never) {
                else_ty
            } else if let Err(e) = else_expr.fulfill_ty(positive_ty.clone(), solver) {
                // the join is directional but sound in whichever direction it
                // closes: when the else arm doesn't fit the main arm's type,
                // retry the other way (the main arm fitting the else's, join
                // the else type) before the `null`/`?` rescues
                if positive_ty
                    .clone()
                    .fulfill_ty(&mut else_ty.clone(), solver)
                    .is_ok()
                {
                    else_ty
                } else if let Some(ty) = solver.variant_join(&else_ty, &positive_ty) {
                    ty
                } else if let Some(ty) = Ty::coerce_option(else_ty, positive_ty, solver) {
                    ty
                } else {
                    Err(e)?
                }
            } else {
                positive_ty.clone()
            };
            let flow = solver.control_flow.exit();
            solver.active_narrows.truncate(negative_narrow_len);
            (ty, flow)
        } else {
            // If there's no else then the main body must be ()
            self.main_body
                .fulfill_ty(Ty::Unit, solver)
                .map_err(|_| IfNeedsElse {
                    src: solver.src(location),
                    at: location.into(),
                })?;
            (Ty::Unit, solver.control_flow.push(Flow::Block(vec![])))
        };

        solver.path_keys_join(&paths_before, paths_after_main);
        solver.alias_roots_join(aliases_after_main);
        solver
            .control_flow
            .push(Flow::Potential { positive, negative });

        // Early-exit narrowing: r[impl lina.union.narrow.exit] when one branch cannot finish, reaching the
        // rest of this block means execution came through the other branch.
        // This holds with or without an `else`; the join's flow facts say
        // which side can still fall through.
        // A branch typed `Never` cannot finish either: `break` and `continue` leave the rest of
        // the loop body to the other branch, as `return` leaves the rest of the function
        // (r[impl lina.union.narrow.loop-exit]).
        let positive_exits = solver.control_flow.quantify(&positive) == Quantification::Universal
            || positive_never;
        let negative_exits = solver.control_flow.quantify(&negative) == Quantification::Universal
            || negative_never;
        let carry: &[(DecId, Ty)] = if positive_exits && !negative_exits {
            negative_narrows.as_slice()
        } else if negative_exits && !positive_exits {
            positive_narrows.as_slice()
        } else {
            &[]
        };
        for (dec, ty) in carry {
            solver.active_narrows.push((*dec, ty.clone()));
        }

        if self.binding.is_some() {
            solver.ribs.pop();
        }

        Ok(ty)
    }
}

impl Solve for Impl {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        // the impl's own params, in scope as at hoist (r[impl lina.impl.generic])
        if self.generics.is_empty() {
            return solve_impl(self, id, location, solver);
        }
        if self.pact.is_none() {
            let at = self.target.location();
            return Err(crate::errors::PactArgs {
                src: solver.src(at),
                at: at.into(),
                msg: "an impl's own type parameters belong to a pact impl".into(),
                label: "write `impl<T> P<…> for Type`, or drop the `<…>`".into(),
            }
            .into());
        }
        solver.push_type_params(&self.generics);
        let r = solve_impl(self, id, location, solver);
        solver.pop_type_params();
        r
    }
}

fn solve_impl(this: &Impl, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
    this.solve_plain(solver)
}

trait SolvePlain {
    fn solve_plain(&self, solver: &mut Solver) -> Result<Ty>;
}

impl SolvePlain for Impl {
    fn solve_plain(&self, solver: &mut Solver) -> Result<Ty> {
        // Find our target -- a pact impl may name a primitive (`impl Opp for
        // bool`), which lands on that primitive's library adt
        let primitive = match self.target.lexeme.as_str() {
            // `int`/`float` impls serve static calls (a space's flip calls a number
            // field's `inv` directly); only a `bool` may also travel as a pact-typed
            // value, since dispatch through a pact tests the value's kind at runtime
            // and only a bool has a cheap test (`x == true || x == false`)
            "bool" | "int" | "float" if self.pact.is_some() => {
                solver.library.get(self.target.lexeme.as_str()).copied()
            }
            _ => None,
        };
        let resolved = match primitive {
            Some(aid) => Some(aid),
            None => solver
                .resolve_name(&self.target, self.target.location())?
                .as_adt()
                .copied(),
        };
        let Some(aid) = resolved else {
            Err(InvalidImplTarget {
                src: solver.src(self.target.location()),
                at: self.target.location().into(),
            })?
        };

        // `impl Mul<float> for Vec2`: the instance the arguments name
        // (r[impl lina.pact.params])
        // Track only remaining uncovered member names instead of cloning the
        // whole Pact (which includes every default method AST body).
        let mut pact_state = match solver.impl_pact(self, aid)? {
            Some(pid) => {
                let p = &solver.pacts[pid];
                let rem_consts: crate::FxHashSet<String> = p.constants.keys().cloned().collect();
                let rem_fns: crate::FxHashSet<String> = p.functions.keys().cloned().collect();
                let impl_shows = p.name == "Show";
                let self_arity = p.self_arity;
                Some((pid, rem_consts, rem_fns, impl_shows, self_arity))
            }
            None => None,
        };

        // r[impl lina.show.self] the impl's own `show` writes its type built-in
        let impl_shows = pact_state.as_ref().is_some_and(|s| s.3);
        solver.ribs.push_impl(aid);
        // member signatures/annotations see the target's own declared params (`impl List` is
        // `impl List<T>` -- there's no specialization syntax)
        let generic = solver.adts[aid].is_generic() || self.shape.is_some();
        let mut prev_impl_overrides = None;
        if generic {
            solver.push_adt_params(aid);
            prev_impl_overrides = Some(solver.enter_impl_bounds(
                aid,
                &self.target.lexeme,
                &self.bounds,
                false,
            )?);
        }
        solver.enter_impl_shape(&self.shape)?;
        // `type Item = Card;`: member bodies name the impl's associated
        // types (r[impl lina.pact.assoc-type])
        let fixed: crate::FxHashMap<String, Ty> = match &pact_state {
            Some((pid, ..)) => self
                .assoc
                .iter()
                .filter_map(|(name, _)| {
                    let key = (*pid, aid, name.lexeme.clone());
                    solver
                        .assoc_bindings
                        .get(&key)
                        .map(|t| (name.lexeme.clone(), t.clone()))
                })
                .collect(),
            None => Default::default(),
        };
        solver.assoc_scope.push(fixed);

        // todo, I am not positive that these need to be in separate passes, it may be okay to do
        // them concurrently

        // First resolve all constants
        for (con, id) in self.items.iter().filter_map(|v| {
            if let ItemKind::Const(con) = v.kind() {
                Some((con, v.id()))
            } else {
                None
            }
        }) {
            let mut ty = solver.solve_const(con, id)?;

            if let Some((pid, rem_consts, ..)) = &mut pact_state {
                // a destructuring const can never satisfy a pact's `const NAME` requirement
                let name = con
                    .left
                    .as_ident()
                    .map(|i| i.lexeme.clone())
                    .unwrap_or_else(|| con.left.to_string());
                let mut pact_ty = if rem_consts.remove(&name) {
                    solver.pacts[*pid].constants[&name].clone()
                } else {
                    return Err(miette::Error::from(PactConstNotFound {
                        src: solver.src(con.left.location()),
                        at: con.left.location().into(),
                        name,
                        pact: solver.pacts[*pid].name.clone(),
                    }));
                };

                ty.fulfill_ty(&mut pact_ty, solver)
                    .map_err(|e| e.into_type_mismatch(solver, con.left.location()))?;
            }
        }

        // Run again to fire off fn impls
        let has_const = self
            .items
            .iter()
            .any(|it| matches!(it.kind(), ItemKind::Const(_)));
        if let Some(prep) = solver.lazy_prepare.as_mut() {
            prep.cur_impl_has_const = has_const;
        }
        let result: Result<()> = self.items.iter().enumerate().try_for_each(|(mi, item)| {
            let ItemKind::Function(function) = item.kind() else {
                return Ok(());
            };

            // memoized solve, mirrors `Query for Expr`. top-level fns get this for free via
            // visit_stmt, but impl method items only flow through here so we have to do it
            // ourselves.
            let deferred =
                solver.maybe_defer_lazy_std_fn(item, function, Some(mi), Some((aid, impl_shows)));
            if !deferred && solver.touch_node(item.id()) {
                // inside `impl Show for T`'s `show`, a `T` displays in its
                // built-in form, never through `show` again
                // (r[impl lina.show.self])
                let outer_show = solver.show_self;
                if impl_shows && function.name.lexeme == "show" {
                    solver.show_self = Some(aid);
                }
                let edge_mark = solver.lazy_eager_mark();
                let solved = function.solve(item.id(), item.location(), solver);
                if let Some(mark) = edge_mark {
                    let caller = solver.node_decs.get(&item.id()).copied();
                    solver.lazy_eager_finish(caller, mark);
                }
                solver.show_self = outer_show;
                let ty = solved?;
                let vid = solver.node_vid(item.id());
                solver
                    .register_sub(vid, ty)
                    .map_err(|e| e.into_type_mismatch(solver, item.location()))?;
            }
            let ty = Ty::Vid(solver.node_vid(item.id())).normalized(solver);

            // inherent methods are concrete fields; refresh the stored type with the solved one.
            // pact methods aren't fields (they dispatch via `pact_impls`), so this is a no-op
            // there.
            // an overload refreshes its own slot, never the primary's: match by dec
            let dec = solver.node_decs.get(&item.id()).copied();
            let name = &function.name.lexeme;
            if let Some(field) = solver.adts[aid]
                .impls
                .get_mut(name)
                .filter(|f| dec.is_none_or(|d| f.dec == d))
            {
                field.ty = ty.clone();
            } else if let Some(field) = solver.adts[aid]
                .overloads
                .get_mut(name)
                .and_then(|fs| fs.iter_mut().find(|f| Some(f.dec) == dec))
            {
                field.ty = ty.clone();
            }

            if let Some((pid, _, rem_fns, _, self_arity)) = &mut pact_state {
                // r[impl lina.pact.overload]
                // the member this fn implements: by name when the name is declared once;
                // among an overload group, the key whose operand is this fn's operand
                let keys: Vec<String> = rem_fns
                    .iter()
                    .filter(|k| crate::pact_key_base(k) == function.name.lexeme)
                    .cloned()
                    .collect();
                // every overload whose operand instantiates to this fn's operand:
                // for `impl Num for float`, `mul(self, o: Self)` and `mul(self, k:
                // float)` both read `float`, and one fn implements both
                // r[impl lina.pact.primitive]
                let chosen: Vec<String> = match keys.as_slice() {
                    [one] => vec![one.clone()],
                    [] => vec![],
                    many => {
                        let target = solver.impl_target_ty().unwrap();
                        let mine = overload_operand_of(&ty).map(|o| o.normalized(solver));
                        many.iter()
                            .filter(|k| {
                                let h = solver.pacts[*pid].functions[*k].0.clone();
                                let inst = solver.instantiate_pact_fn(&h, &target);
                                overload_operand_of(&inst)
                                    .map(|o| o.normalized(solver))
                                    .is_some_and(|o| {
                                        mine.as_ref().is_some_and(|m| same_operand(&o, m))
                                    })
                            })
                            .cloned()
                            .collect()
                    }
                };
                let mut found: Option<FnHeader> = None;
                for k in &chosen {
                    if rem_fns.remove(k) {
                        if let (Some(dec), Some(&member)) = (
                            solver.node_decs.get(&item.id()).copied(),
                            solver.pact_members.get(&(*pid, k.clone())),
                        ) {
                            solver.impl_member.entry(dec).or_default().push(member);
                        }
                        if found.is_none() {
                            found = Some(solver.pacts[*pid].functions[k].0.clone());
                        }
                    }
                }
                let pact_header = found.ok_or_else(|| {
                    miette::Error::from(PactFunctionNotFound {
                        src: solver.src(function.name.location),
                        at: function.name.location.into(),
                        name: function.name.lexeme.clone(),
                        pact: solver.pacts[*pid].name.clone(),
                    })
                })?;

                // unify the whole function type against the (freshened) pact requirement --
                // covers param count, per-param types, and the return type in one move.
                let mut impl_ty = ty;
                // `Self` is this impl's target: `other: Self` has to be exactly this adt, not
                // just any implementer. For a higher-kinded pact (`pact Functor<_>`), `Self` is
                // the bare type constructor (`ExprF`), which beta-reduces with `Self<A>` -> `ExprF<A>`.
                let self_target = if *self_arity > 0 {
                    Ty::Adt(aid, vec![])
                } else {
                    solver.impl_target_ty().unwrap()
                };
                let mut pact_ty = solver.instantiate_pact_fn(&pact_header, &self_target);
                impl_ty
                    .fulfill_ty(&mut pact_ty, solver)
                    .map_err(|e| e.into_type_mismatch(solver, function.name.location))?;
            }

            Ok(())
        });

        solver.assoc_scope.pop();
        solver.impl_shape = None;
        if let Some(prep) = solver.lazy_prepare.as_mut() {
            prep.cur_impl_has_const = false;
        }
        if let Some(prev) = prev_impl_overrides {
            solver.impl_param_overrides = prev;
        }
        if generic {
            solver.pop_type_params();
        }
        solver.ribs.pop();
        result?;

        if let Some((pid, rem_consts, rem_fns, ..)) = pact_state {
            // anything left in `rem_fns` is unimplemented, except functions carrying a
            // default body, which the impl may legally omit (the dispatch table was filled at
            // hoist) -- or a member a `via` impl forwards by name
            // r[impl lina.impl.via]
            // a method the target already has (a native type's own `neg`) answers
            // a member of the same name and arity: the impl may not declare it
            // again, so it need not (r[impl lina.pact.own-method])
            // `int`, `float`, `dec` and `DataFrame` have `+`, `-` and `-x`
            // built in, so those answer `add`, `sub` and `neg` with no method
            // (and claim no method name a page's own impl might want)
            let pact = &solver.pacts[pid];
            let builtin_ops = matches!(
                solver.adts[aid].name.as_str(),
                "int" | "float" | "dec" | "DataFrame"
            );
            // the numbers' `*`, `/` and `mod`, and a native type's registered
            // operators (`Vec2`'s), answer the operator pacts the same way
            // (r[impl lina.op.pact-std])
            let numeric = matches!(solver.adts[aid].name.as_str(), "int" | "float" | "dec");
            let native_ops = solver.adts[aid].flags.contains(AdtFlags::HAS_OPS);
            let own = |key: &str, h: &FnHeader| {
                (builtin_ops && matches!(key, "add" | "sub" | "neg"))
                    || (numeric && matches!(key, "mul" | "div" | "rem"))
                    || (native_ops && matches!(key, "add" | "sub" | "neg" | "mul" | "div"))
                    || solver.adts[aid].impls.get(key).is_some_and(|f| {
                    // a native's signature binds its receiver apart, so only
                    // a source method's arity is compared here
                    solver.dec_to_native.contains_key(&f.dec)
                        || matches!(&f.ty, Ty::Fn(g) if g.parameters.len() == h.parameters.len())
                })
            };
            let missing: Vec<String> = rem_fns
                .iter()
                .filter_map(|key| {
                    let (h, default) = &pact.functions[key];
                    if default.is_some()
                        || solver.via_covered.contains(&(aid, pid, key.clone()))
                        || own(key, h)
                    {
                        return None;
                    }
                    Some(match overload_operand_of(&Ty::Fn(h.clone())) {
                        Some(o)
                            if key.contains('#')
                                || pact.functions.keys().any(|k| {
                                    k != key && crate::pact_key_base(k) == crate::pact_key_base(key)
                                }) =>
                        {
                            format!("{}(self, _: {})", crate::pact_key_base(key), o)
                        }
                        _ => key.clone(),
                    })
                })
                .chain(
                    rem_consts
                        .iter()
                        .filter(|k| !solver.via_covered.contains(&(aid, pid, (*k).clone())))
                        .cloned(),
                )
                .collect();
            if !missing.is_empty() {
                Err(PactImplIncomplete {
                    src: solver.src(self.target.location()),
                    at: self.target.location().into(),
                    target: self.target.lexeme.clone(),
                    pact: pact.name.clone(),
                    missing: missing.join(", "),
                })?;
            }
        }

        Ok(Ty::Unit)
    }
}

impl Solve for Is {
    // r[impl lina.union.is]
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let scrut = self.left.query(solver)?.normalized(solver);
        let ty = Ty::from_annotation(self.ty.clone(), solver)?.normalized(solver);
        let ids = solver.runtime_ids(&ty);
        if ids.is_empty() {
            return Err(crate::errors::InvalidUnionMember {
                src: solver.src(location),
                at: location.into(),
                member: ty.to_string(),
            }
            .into());
        }
        solver.is_tests.insert(id, ids.clone());
        // Only stable local bindings narrow. Globals, fields, and expression
        // values can change under the test, so they keep their declared type.
        if let Some(ident) = self.left.as_ident()
            && let Some(dec) = solver.ribs.resolve(ident)
        {
            let stable = matches!(solver.decs[dec].kind, DecKind::Local | DecKind::LoopVar)
                || ident.lexeme == "self";
            if stable {
                let positive = solver.narrow_in(&scrut, &ty);
                let negative = solver.narrow_out(&scrut, &ty);
                solver.is_narrows.insert(
                    id,
                    crate::unions::IsNarrow {
                        dec,
                        positive,
                        negative,
                    },
                );
            }
        }
        Ok(Ty::Bool)
    }
}

impl Solve for In {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let rhs = self.right.query(solver)?;
        let rhs = match rhs.clone().normalized(solver) {
            n @ Ty::Adt(..) => n,
            _ => rhs,
        };
        // `x ∈ t` on a table or a type with a `contains(x)` method: a call of
        // that method, so a Z-set, a weighted table and a struct (a light
        // Z-set) each say what membership means
        // r[impl lina.query.zset.member]
        if let Ty::Adt(..) = rhs {
            let lhs = self.left.query(solver)?.normalized(solver);
            if let Some(t) = op_dispatch(
                solver,
                id,
                ("__in_left", "contains"),
                &self.left,
                &self.right,
                &lhs,
                &rhs,
                location,
            )? {
                if t.normalized(solver) == Ty::Bool {
                    return Ok(Ty::Bool);
                }
            }
        }
        match rhs {
            Ty::Array(ref inner, _) => {
                self.left.fulfill_ty(*inner.clone(), solver)?;
            }
            // r[impl lina.dict.key.in]
            Ty::Dict(key, _) => {
                self.left.fulfill_ty(*key, solver)?;
            }
            Ty::Str => {
                self.left.fulfill_ty(Ty::Str, solver)?;
            }
            _ => Err(InvalidInTarget {
                src: solver.src(location),
                at: location.into(),
                ty: rhs.to_string(),
            })?,
        }
        Ok(Ty::Bool)
    }
}

impl Solve for Literal {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        fn is_int_lit(e: &Expr) -> bool {
            matches!(e.kind(), ExprKind::Literal(Literal::Int(_)))
        }
        fn assemble(exprs: Vec<&Expr>, solver: &mut Solver) -> Result<Ty> {
            let ty = if let Some(expr) = exprs.first() {
                let mut first_ty = expr.query(solver)?;
                // `[i, 2.0]`: a list of ints and floats is a `[float]`, its ints widened
                // (r[impl lina.num.widen])
                let mut kinds = Vec::with_capacity(exprs.len());
                for e in &exprs {
                    kinds.push(e.query(solver)?.normalized(solver));
                }
                if kinds.iter().any(|t| matches!(t, Ty::Float))
                    && kinds.iter().all(|t| matches!(t, Ty::Float | Ty::Int))
                    && kinds.iter().any(|t| matches!(t, Ty::Int))
                {
                    for (e, t) in exprs.iter().zip(&kinds) {
                        if matches!(t, Ty::Int) && !is_int_lit(e) {
                            solver.widen_int(e)?;
                        } else if matches!(t, Ty::Int) {
                            solver.float_literal(e);
                        }
                    }
                    return Ok(Ty::Float);
                }
                for expr in exprs.iter().skip(1) {
                    // an error *inside* the element is real -- only a failure to unify the
                    // element's type with the accumulated one may fall back to coercion
                    // (otherwise the retry below re-reads a half-solved cache and swallows
                    // the error, leaving unresolved nodes for the emitter to panic on)
                    expr.query(solver)?;
                    first_ty = if let Err(e) = expr.fulfill_ty(first_ty.clone(), solver) {
                        let found = expr.query(solver)?;
                        // the join is directional but sound in whichever
                        // direction it closes: when the element doesn't fit the
                        // accumulated type, retry the accumulator fitting the
                        // element's (`[u, t]` of `u: E::V`, `t: E` joins on `E`)
                        if first_ty
                            .clone()
                            .fulfill_ty(&mut found.clone(), solver)
                            .is_ok()
                        {
                            found
                        } else if let Some(ty) =
                            Ty::coerce_option(found.clone(), first_ty.clone(), solver)
                        {
                            ty
                        } else if let Some(ty) = Ty::coerce_pacts(found, first_ty, solver) {
                            // mixed concrete types that share a pact widen to it, so
                            // `[Square, Circle]` can be a `[Draw]`
                            ty
                        } else {
                            Err(e)?
                        }
                    } else {
                        first_ty.clone()
                    };
                }
                first_ty
            } else {
                Ty::Vid(solver.vid())
            };
            Ok(ty)
        }
        // a literal member taken into its slot's own position: hints flow in
        // and the member's type must fulfill the position's — but the length
        // contract is the *owning* slot's, so a ragged `[float; 2]` row inside
        // a `[[..]]` literal defers to runtime exactly as it did when the
        // whole literal unified at once (`fulfill_ty` would check the member's
        // own contract and error early)
        fn inject_member(v: &Expr, want: &Ty, solver: &mut Solver) -> Result<()> {
            solver.hint_records(v, want);
            solver.hint_constructor(v, want);
            let mut found = v.query(solver)?.normalized(solver);
            let mut want = want.clone().normalized(solver);
            // r[impl lina.num.widen]
            found = solver.coerce_into(v, found, &want)?;
            Unification::unify(&mut found, &mut want, solver)
                .and_then(|s| s.commit(solver))
                .map_err(|e| e.into_type_mismatch(solver, v.location()))
        }
        Ok(match self {
            // literals stay growable `[T]` in the type; their exact length is a
            // `lens` fact consulted where a sized slot wants it
            Literal::Array(exprs) => {
                // `T: FromList<U>` literal overloading (`let s: IntSet = [1, 2]`).
                // r[impl lina.cinch5.from-literals]
                if let Some(ty) =
                    crate::paths_literals::solve_from_list(_id, exprs, location, solver)?
                {
                    return Ok(ty);
                }
                // a list literal in a list-typed slot takes each entry into
                // the element type — `[u]` of `u: T::New` fills `[T]` by
                // injecting `u` at its own position, the way a tuple literal
                // fills `(T, …)` per member. Only the literal gets this: a
                // named `[T::New]` still does not fit `[T]`, same
                // per-element rule as tuples (mimas.union.invariant).
                let elem_hint = solver
                    .record_hints
                    .get(&_id)
                    .cloned()
                    .map(|t| t.normalized(solver));
                match elem_hint {
                    Some(inner) => {
                        for item in exprs {
                            inject_member(item, &inner, solver)?;
                        }
                        Ty::array(inner)
                    }
                    None => Ty::array(assemble(exprs.iter().collect(), solver)?),
                }
            }
            Literal::Struct(StructLiteral { name, fields, base }) => {
                let (adt, variant, layout) = match name.kind() {
                    ExprKind::Access(Access::DoubleColon { left, right }) => {
                        let lhs = solver.resolve_path_head(left)?;
                        let adt = match lhs {
                            Ty::Adt(adt, _) | Ty::Identity(adt, _) => adt,
                            _ => Err(NotAStruct {
                                src: solver.src(location),
                                at: location.into(),
                                ty: lhs.to_string(),
                            })?,
                        };

                        if solver.adts[adt].flags.contains(AdtFlags::IS_MODULE) {
                            let lhs = name.query(solver)?;
                            let Ty::Adt(layout, _) = lhs else {
                                Err(NotAStruct {
                                    src: solver.src(location),
                                    at: location.into(),
                                    ty: lhs.to_string(),
                                })?
                            };
                            let variant = solver.adts[layout]
                                .try_as_struct()
                                .ok_or_else(|| {
                                    Error::from(NotAStruct {
                                        src: solver.src(location),
                                        at: location.into(),
                                        ty: solver.adts[layout].name.clone(),
                                    })
                                })?
                                .clone();
                            (layout, variant, layout)
                        } else if !solver.adts[adt].flags.contains(AdtFlags::IS_ENUM) {
                            let name = solver.adts[adt].name.clone();
                            Err(NotAnEnum {
                                src: solver.src(location),
                                at: location.into(),
                                ty: name,
                            })?
                        } else {
                            let variant = solver.adts[adt]
                                .variants
                                .get(&right.lexeme)
                                .cloned()
                                .ok_or_else(|| {
                                    Error::from(VariantNotFound {
                                        src: solver.src(location),
                                        at: location.into(),
                                        name: right.lexeme.clone(),
                                    })
                                })?;

                            let layout = variant.layout().unwrap();
                            solver.note(right, Ty::adt(adt), variant.dec());
                            let Variant::Struct(struct_variant) = variant else {
                                Err(NotAStruct {
                                    src: solver.src(location),
                                    at: location.into(),
                                    ty: right.lexeme.clone(),
                                })?
                            };

                            (adt, struct_variant, layout)
                        }
                    }
                    ExprKind::Ident(ident) if ident.lexeme == "Self" => {
                        let adt = *solver.impl_target().as_ref().ok_or_else(|| {
                            Error::from(SelfOutOfContext {
                                src: solver.src(ident.location()),
                                at: ident.location().into(),
                            })
                        })?;
                        let variant = solver.adts[adt]
                            .try_as_struct()
                            .ok_or_else(|| {
                                Error::from(NotAStruct {
                                    src: solver.src(location),
                                    at: location.into(),
                                    ty: solver.adts[adt].name.clone(),
                                })
                            })?
                            .clone();
                        (adt, variant, adt)
                    }
                    ExprKind::Ident(ident) => {
                        let lhs = solver.resolve_path_head(name)?;
                        let dec = solver.ribs.resolve(ident).ok_or_else(|| NotFound {
                            src: solver.src(ident.location),
                            at: ident.location.into(),
                            name: ident.lexeme.clone(),
                            help: None,
                        })?;
                        if solver.decs[dec].kind.as_adt().is_none() {
                            Err(NotAStruct {
                                src: solver.src(location),
                                at: location.into(),
                                ty: ident.lexeme.clone(),
                            })?
                        }
                        // `Ty::Identity` shows up when the named struct is the current impl
                        // target -- filter_adt rewrote it. treat it as the same adt.
                        let adt = match lhs {
                            Ty::Adt(adt, _) | Ty::Identity(adt, _) => adt,
                            _ => Err(NotAStruct {
                                src: solver.src(location),
                                at: location.into(),
                                ty: lhs.to_string(),
                            })?,
                        };
                        let variant = solver.adts[adt]
                            .try_as_struct()
                            .ok_or_else(|| {
                                Error::from(NotAStruct {
                                    src: solver.src(location),
                                    at: location.into(),
                                    ty: solver.adts[adt].name.clone(),
                                })
                            })?
                            .clone();
                        (adt, variant, adt)
                    }
                    _kind => {
                        let ty = name.query(solver)?.to_string();
                        Err(Error::from(NotAStruct {
                            src: solver.src(name.location()),
                            at: name.location().into(),
                            ty,
                        }))?
                    }
                };

                // a field the literal leaves out takes its declared default,
                // `__dflt_S_x()` (r[impl lina.struct.field-default])
                // a variant's layout is named `E::V`; its defaults are
                // `__dflt_E_V_f` (r[impl lina.enum.field-default])
                if base.is_none() {
                    let given: Vec<String> = fields.iter().map(|(k, _)| k.to_string()).collect();
                    let sname = solver.adts[layout].name.replace("::", "_");
                    let mut extra = vec![];
                    for (f, field) in variant.fields.0.iter() {
                        if field.constant || given.contains(f) {
                            continue;
                        }
                        let at = name.location();
                        let callee = Ident::new(format!("__dflt_{sname}_{f}"), at);
                        if solver.ribs.resolve(&callee).is_some() {
                            let call = Expr::new(
                                ExprKind::Call(Call {
                                    left: Expr::new(ExprKind::Ident(callee), at),
                                    arguments: vec![],
                                }),
                                at,
                            );
                            extra.push((FieldKey::Ident(Ident::new(f.clone(), at)), call));
                        }
                    }
                    if !extra.is_empty() {
                        let mut all = fields.clone();
                        all.extend(extra);
                        let rewritten = Expr::new(
                            ExprKind::Literal(Literal::Struct(StructLiteral {
                                name: name.clone(),
                                fields: all,
                                base: None,
                            })),
                            location,
                        );
                        // the rewritten literal fills the slot this one fills
                        if let Some(hint) = solver.constructor_hints.get(&_id).cloned() {
                            solver.note_constructor_hint(rewritten.id(), hint);
                        }
                        let ty = rewritten.query(solver)?;
                        solver.rewrites.insert(_id, rewritten);
                        return Ok(ty);
                    }
                }
                let keyed: Vec<(FieldKey, &Expr)> =
                    fields.iter().map(|(k, v)| (k.clone(), v)).collect();
                let ty = struct_fields(
                    solver,
                    adt,
                    &variant,
                    layout,
                    &keyed,
                    base.as_ref(),
                    location,
                )?;
                solver.shadow_expr_ty(name.id(), Ty::adt(layout), name.location())?;
                // r[impl lina.variant.construct]
                constructor_result_ty(solver, _id, ty, layout, adt)
            }
            // r[impl lina.record.context]
            Literal::Record(fields) => {
                // `T: FromMap<K, V>` literal overloading (`let m: OrdMap = { a: 1 }`).
                // r[impl lina.cinch5.from-literals]
                if let Some(ty) =
                    crate::paths_literals::solve_from_map(_id, fields, location, solver)?
                {
                    return Ok(ty);
                }
                // the struct the slot expects, when it expects one
                let hint = solver
                    .record_hints
                    .get(&_id)
                    .cloned()
                    .map(|t| t.normalized(solver));
                let hint = match hint {
                    Some(Ty::Option(inner)) => Some(*inner),
                    other => other,
                };
                let target = match hint {
                    Some(Ty::Adt(adt, _) | Ty::Identity(adt, _))
                        if !solver.adts[adt].flags.contains(AdtFlags::IS_ENUM)
                            && !solver.adts[adt].flags.contains(AdtFlags::IS_MODULE) =>
                    {
                        solver.adts[adt].try_as_struct().cloned().map(|v| (adt, v))
                    }
                    _ => None,
                };
                if let Some((adt, variant)) = target {
                    let keyed: Vec<(FieldKey, &Expr)> = fields
                        .iter()
                        .map(|(k, v)| (FieldKey::Ident(k.clone()), v))
                        .collect();
                    struct_fields(solver, adt, &variant, adt, &keyed, None, location)?
                } else if let Some(Ty::Dict(key_ty, val_ty)) = hint {
                    // r[impl lina.log.any-dict]
                    let key_ty = (*key_ty).normalized(solver);
                    let val_ty = (*val_ty).normalized(solver);
                    if matches!(val_ty, Ty::Any) {
                        for (_, v) in fields {
                            solver.hint_records(v, &Ty::Any);
                            v.query(solver)?;
                        }
                        Ty::dict_of(key_ty, Ty::Any)
                    } else {
                        let values: Vec<&Expr> = fields.iter().map(|(_, v)| v).collect();
                        let empty = values.is_empty();
                        match assemble(values, solver) {
                            Ok(t) if empty => Ty::dict_of(Ty::Vid(solver.vid()), t),
                            Ok(t) => Ty::dict(t),
                            Err(_) => Err(UntypedRecord {
                                src: solver.src(location),
                                at: location.into(),
                            })?,
                        }
                    }
                } else {
                    let values: Vec<&Expr> = fields.iter().map(|(_, v)| v).collect();
                    let empty = values.is_empty();
                    match assemble(values, solver) {
                        Ok(t) if empty => {
                            // `{:}`: the keys are whatever the dict's use makes them
                            Ty::dict_of(Ty::Vid(solver.vid()), t)
                        }
                        Ok(t) => Ty::dict(t),
                        Err(_) => Err(UntypedRecord {
                            src: solver.src(location),
                            at: location.into(),
                        })?,
                    }
                }
            }
            Literal::Tuple(members) => {
                // r[impl lina.struct.positional]
                // a tuple where a named-field struct is expected fills its
                // fields in declaration order: `cells: [(0, -1), (0, 0)]`
                let hint = solver
                    .record_hints
                    .get(&_id)
                    .cloned()
                    .map(|t| t.normalized(solver));
                let hint = match hint {
                    Some(Ty::Option(inner)) => Some(*inner),
                    other => other,
                };
                let target = match hint {
                    Some(Ty::Adt(adt, _) | Ty::Identity(adt, _))
                        if !solver.adts[adt]
                            .flags
                            .intersects(AdtFlags::IS_ENUM | AdtFlags::IS_MODULE)
                            && !solver.adts[adt].is_tuple_struct() =>
                    {
                        solver.adts[adt].try_as_struct().cloned().map(|v| (adt, v))
                    }
                    _ => None,
                };
                // a tuple literal in a tuple-typed slot injects each member at
                // its own position — `return (null, null)` into `(Node?, int?)`
                // takes `null` into each `?` the way a list literal takes each
                // entry into the element. Only the literal gets this: a named
                // `(null, null)` value still does not fit `(Node?, int?)`,
                // same per-element rule as lists (mimas.union.invariant).
                if let Some(Ty::Tuple(elems)) = &hint
                    && elems.len() == members.len()
                {
                    for (v, e) in members.iter().zip(elems) {
                        inject_member(v, e, solver)?;
                    }
                    return Ok(Ty::Tuple(elems.clone()));
                }
                match target {
                    Some((adt, variant)) => {
                        let names: Vec<String> = variant
                            .fields
                            .0
                            .iter()
                            .filter(|(_, f)| !f.constant)
                            .map(|(n, _)| n.clone())
                            .collect();
                        if members.len() != names.len() {
                            Err(if members.len() > names.len() {
                                Error::from(ExtraTupleMembers {
                                    src: solver.src(location),
                                    at: location.into(),
                                    ctor: Some(format!("`{}`", solver.adts[adt].name)),
                                })
                            } else {
                                Error::from(MissingTupleMembers {
                                    src: solver.src(location),
                                    at: location.into(),
                                    ctor: Some(format!("`{}`", solver.adts[adt].name)),
                                })
                            })?
                        }
                        for (v, n) in members.iter().zip(&names) {
                            solver.field_hints.push((v.location(), n.clone()));
                        }
                        let keyed: Vec<(FieldKey, &Expr)> = members
                            .iter()
                            .zip(&names)
                            .map(|(v, n)| (FieldKey::Ident(Ident::new(n.clone(), v.location())), v))
                            .collect();
                        struct_fields(solver, adt, &variant, adt, &keyed, None, location)?
                    }
                    None => Ty::Tuple(
                        members
                            .iter()
                            .map(|v| v.query(solver))
                            .collect::<Result<_>>()?,
                    ),
                }
            }
            _ => unreachable!(),
        })
    }
}

/// A struct literal's fields checked against `adt`'s declaration — shared by
/// `Foo { … }`, a bare `{ … }` whose slot expects `Foo`, and an atom that
/// fits a struct variant.
pub(crate) fn struct_fields(
    solver: &mut Solver,
    adt: AdtId,
    variant: &crate::components::StructVariant,
    layout: AdtId,
    fields: &[(FieldKey, &Expr)],
    base: Option<&Expr>,
    location: Location,
) -> Result<Ty> {
    // like a ctor call, the literal gets a fresh instantiation of the adt's
    // params; each field's stored `Ty::Param`s are specialized with those args so
    // what the fields end up as is exactly what the literal's type reports
    let adt_ty = solver.instantiated_adt_at(adt, location);
    let ctor_args: Vec<Ty> = match &adt_ty {
        Ty::Adt(_, args) => args.clone(),
        _ => vec![],
    };

    let mut prototype_fields = variant.fields.clone();
    for (field_name, value) in fields {
        let mut target = prototype_fields
            .swap_remove(&field_name.to_string())
            .ok_or_else(|| {
                Error::from(FieldNotFound {
                    src: solver.src(location),
                    at: location.into(),
                    field_name: field_name.to_string(),
                })
            })?;
        target.ty = solver.specialize(&target.ty, adt, &ctor_args);

        // `p = &x` into a `__Place` field keeps the minted descriptor
        // itself as the field's value -- the only spot `&` produces a
        // stored place rather than a loan or a kept binding.
        // r[impl lina.place.field]
        if matches!(
            target.ty.clone().normalized(solver),
            Ty::Adt(a, _)
                if matches!(
                    solver.adts[a].name.as_str(),
                    "__Place" | "__RemovablePlace"
                )
        ) {
            solver.allowed_borrows.insert(value.id());
        }

        if let FieldKey::Ident(key) = field_name {
            solver.note(key, target.ty.clone(), Some(target.dec));
        }
        solver
            .settle_field_ty(&target.ty, target.dec)
            .map_err(|e| e.into_type_mismatch(solver, value.location()))?;
        value.fulfill_ty(target.ty, solver)?;
    }

    // r[impl lina.struct.update]
    // `..base`: the rest of the fields come from a value of this very
    // type -- a struct, not an enum variant, whose layout the base's
    // own variant might not share
    if let Some(base) = base {
        if layout != adt {
            Err(UpdateNeedsStruct {
                src: solver.src(base.location()),
                at: base.location().into(),
            })?;
        }
        base.fulfill_ty(adt_ty.clone(), solver)?;
    }

    let remaining: Vec<String> = prototype_fields
        .iter()
        .filter(|(_, field)| !field.constant)
        .map(|v| v.0.clone())
        .collect();

    if base.is_none() && !remaining.is_empty() {
        Err(MissingStructFields {
            src: solver.src(location),
            at: location.into(),
            fields: remaining,
        })?;
    }

    Ok(adt_ty.normalized(solver))
}

impl Solve for Logical {
    fn solve(&self, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        self.left.fulfill_ty(Ty::Bool, solver)?;
        // The right side runs only on one truth outcome of the left: true
        // for `&&`, false for `||`. Carry those proven narrows while solving
        // it, so `x != null && x > 0` reads the second `x` as non-null.
        let truth = self.op == LogicalOp::And;
        let proven = condition_narrows(solver, &self.left, truth);
        let narrow_len = solver.active_narrows.len();
        for (dec, ty) in proven {
            solver.active_narrows.push((dec, ty));
        }
        let result = self.right.fulfill_ty(Ty::Bool, solver);
        solver.active_narrows.truncate(narrow_len);
        result?;
        Ok(Ty::Bool)
    }
}

impl Solve for Loop {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let LoopRun {
            break_ty,
            collect_ty,
            ..
        } = solver.run_loop_body(&self.body)?;
        let ty = match (break_ty, collect_ty) {
            (None, _) => Ty::Never,
            (Some(Ty::Unit), None) => Ty::Unit,
            (Some(bty), None) => bty,
            (Some(Ty::Unit), Some(cty)) => array!(cty),
            (_, Some(_)) => Err(BreakValueWhileCollection {
                src: solver.src(location),
                at: location.into(),
            })?,
        };
        Ok(ty)
    }
}

/// The type a pattern proves about its scrutinee at runtime. A literal only
/// proves its primitive kind (stage 1 has no literal types); a path-led
/// struct/variant pattern knows its exact layout type from `solve_match_pat`.
fn pattern_test_type(solver: &Solver, pat: &Pat) -> Option<Ty> {
    match pat.kind() {
        PatKind::Literal(lit) => Some(match lit {
            Literal::True | Literal::False => Ty::Bool,
            Literal::Null => Ty::Null,
            Literal::Unit => Ty::Unit,
            Literal::String(_) => Ty::Str,
            Literal::Int(_) | Literal::Hex(_) => Ty::Int,
            Literal::Float(_) => Ty::Float,
            _ => return None,
        }),
        PatKind::Ident(_)
        | PatKind::Variant(_)
        | PatKind::TupleVariant(_, _)
        | PatKind::Struct(_, _) => solver.pat_type_tests.get(&pat.id()).cloned(),
        PatKind::Or(alts) => alts
            .iter()
            .map(|alt| pattern_test_type(solver, alt))
            .collect::<Option<Vec<_>>>()
            .map(Ty::union),
        _ => None,
    }
}

/// The union members an unguarded pattern covers completely. Literals test
/// only some values of their primitive member, so they narrow inside the arm
/// but do not remove the member for later arms.
fn pattern_cover_type(solver: &Solver, pat: &Pat) -> Option<Ty> {
    match pat.kind() {
        PatKind::Literal(_) | PatKind::NullBind(_) | PatKind::Tuple(_) => None,
        PatKind::Or(alts) => alts
            .iter()
            .map(|alt| pattern_cover_type(solver, alt))
            .collect::<Option<Vec<_>>>()
            .map(Ty::union),
        PatKind::Ident(_)
        | PatKind::Variant(_)
        | PatKind::TupleVariant(_, _)
        | PatKind::Struct(_, _) => pattern_test_type(solver, pat),
        _ => None,
    }
}

fn pattern_is_catchall(solver: &Solver, pat: &Pat) -> bool {
    match pat.kind() {
        PatKind::Ident(ident) => solver.bare_type_pat_adt(ident).is_none(),
        PatKind::Or(alts) => alts.iter().any(|alt| pattern_is_catchall(solver, alt)),
        _ => false,
    }
}

fn stable_match_scrutinee(expr: &Expr, solver: &Solver) -> Option<DecId> {
    let ident = expr.as_ident()?;
    let (dec, crossed) = solver.ribs.resolve_with_closures(ident)?;
    if !crossed.is_empty() {
        return None;
    }
    (matches!(solver.decs[dec].kind, DecKind::Local | DecKind::LoopVar) || ident.lexeme == "self")
        .then_some(dec)
}

impl Solve for Match {
    // r[impl lina.union.match] r[impl lina.union.match.narrow]
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let scrut_ty = self.identity.query(solver)?.normalized(solver);
        let scrut_dec = stable_match_scrutinee(&self.identity, solver);
        let mut remaining = scrut_ty.clone();

        let mut result: Option<Ty> = None;
        for case in self.cases.iter() {
            solver.ribs.push_block();
            // Each unguarded type arm removes what it covers from the type a
            // later arm can see. In particular a plain binding after type
            // arms binds the rest of the union, not the original union.
            let pat_input = if pattern_is_catchall(solver, case.pat()) {
                remaining.clone()
            } else {
                scrut_ty.clone()
            };
            solver.solve_match_pat(case.pat(), pat_input, false)?;

            // Entering the arm proves its pattern. Narrow a stable scrutinee
            // for the guard and body; the rib still owns any explicit pattern
            // bindings, so this costs no runtime representation.
            let narrowed = pattern_test_type(solver, case.pat()).map(|test| {
                let arm_ty = solver.narrow_in(&remaining, &test);
                scrut_dec.map(|dec| (dec, arm_ty))
            });
            let narrowed = narrowed.flatten();
            if let Some((dec, ty)) = &narrowed {
                solver.active_narrows.push((*dec, ty.clone()));
            }

            let solve_arm = (|| {
                if let Some(guard) = case.guard() {
                    guard.fulfill_ty(Ty::Bool, solver)?;
                }
                let body = case.body();
                result = Some(match result.take() {
                    None => body.query(solver)?,
                    Some(acc) => {
                        // an error *inside* the arm is real -- only a failure to unify the arm's
                        // type with the earlier arms' may fall back to option coercion (otherwise
                        // the retry below re-reads a half-solved cache and swallows the error,
                        // leaving unresolved nodes for the emitter to panic on)
                        let arm_ty = body.query(solver)?;
                        if matches!(acc.clone().normalized(solver), Ty::Never) {
                            arm_ty
                        } else if let Err(e) = body.fulfill_ty(acc.clone(), solver) {
                            // the join is directional but sound in whichever
                            // direction it closes: retry the earlier arms' type
                            // fitting this arm's before the `null`/`?` rescues
                            if acc.clone().fulfill_ty(&mut arm_ty.clone(), solver).is_ok() {
                                arm_ty
                            } else if let Some(ty) = solver.variant_join(&arm_ty, &acc) {
                                // two arms with two variant records of one
                                // enum meet at the enum, as the branches of
                                // an `if` do. r[impl lina.variant.join]
                                ty
                            } else {
                                Ty::coerce_option(arm_ty, acc, solver).ok_or(e)?
                            }
                        } else {
                            acc
                        }
                    }
                });
                Ok::<(), Error>(())
            })();
            if narrowed.is_some() {
                solver.active_narrows.pop();
            }
            solve_arm?;
            solver.ribs.pop();

            if case.guard().is_none() {
                if pattern_is_catchall(solver, case.pat()) {
                    remaining = Ty::Never;
                } else if let Some(covered) = pattern_cover_type(solver, case.pat()) {
                    remaining = solver.narrow_out(&remaining, &covered);
                }
            }
        }

        let body_ty = result.unwrap_or(Ty::Never);
        // a match over atoms waits for the inferred sets: a closed one is
        // checked arm by arm after every body (r[impl lina.atom.match.exhaustive])
        let scrut_now = self.identity.query(solver)?.normalized(solver);
        let over_atoms = match &scrut_now {
            Ty::Adt(a, _) => solver.is_atom_adt(*a),
            Ty::Any => self.cases.iter().any(|c| pat_names_atom(c.pat())),
            _ => false,
        };
        if over_atoms {
            solver.atoms.matches.insert(_id);
            return Ok(body_ty);
        }
        if !self.panic_terminator
            && let Some(report) =
                crate::exhaustion::missing_witnesses(&self.cases, &scrut_ty, solver)
        {
            let summary = report.summary();
            let help = report.variant_defs.is_empty().then(|| {
                "add the missing arms, an `_` wildcard arm, or a `!` panic terminator".to_string()
            });
            Err(NonExhaustiveMatch {
                src: solver.src(location),
                at: location.into(),
                summary,
                help,
                variant_defs: report.variant_defs,
            })?
        }
        Ok(body_ty)
    }
}

/// Whether a pattern reads an atom at its head (`#A`, `#A(x) | _`).
fn pat_names_atom(pat: &parse::components::Pat) -> bool {
    use parse::components::PatKind;
    match pat.kind() {
        PatKind::Or(alts) => alts.iter().any(pat_names_atom),
        PatKind::Variant(p) | PatKind::TupleVariant(p, _) | PatKind::Struct(p, _) => {
            matches!(p.kind(), ExprKind::Atom(_))
        }
        _ => false,
    }
}

impl Solve for Return {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let mut expected_ty = solver
            .fn_stack
            .last()
            .ok_or_else(|| ReturnOutOfFunction {
                src: solver.src(location),
                at: location.into(),
            })?
            .expected_ty
            .clone();
        // the returned value fills the function's return slot
        if let Some(value) = &self.value {
            solver.hint_records(value, &expected_ty);
            solver.hint_returned_constructor(value, &expected_ty);
        }
        let mut this_ty = self
            .value
            .as_ref()
            .map_or(Ok(Ty::Unit), |e| e.query(solver))?;

        // `return &x` on an inout param: the lent place would outlive the call.
        // r[impl lina.inout.escape]
        if let Some(value) = &self.value
            && let Some(source) = solver.place_sources.get(&value.id())
            && let Some((root, _)) = crate::root_and_path(source)
        {
            let root_dec = solver.ribs.resolve(root);
            if root_dec.is_some_and(|d| solver.inout_decs.contains(&d)) {
                Err(crate::errors::InoutEscape {
                    src: solver.src(root.location()),
                    at: root.location().into(),
                    name: root.lexeme.clone(),
                    via: "returned".to_string(),
                })?;
            }
        }

        this_ty
            .fulfill_ty(&mut expected_ty, solver)
            .map_err(|e| e.into_type_mismatch(solver, location))?;

        solver.control_flow.push(Flow::Return);

        Ok(Ty::Never)
    }
}

impl Solve for Struct {
    fn solve(&self, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        let Some(adt) = self.name.query(solver)?.as_adt().copied() else {
            unreachable!()
        };

        // push an impl scope so field types that reference this struct (e.g. `struct Foo { f: Foo
        // }`) get filter_adt-ed to `Ty::Identity` -- breaks the recursion check that would
        // otherwise refuse the self-referential adt.
        solver.ribs.push_impl(adt);
        // `struct Pair<A, B>`: field annotations resolve `A`/`B`/`Pair<A, B>` through the
        // declared params
        let generic = solver.adts[adt].is_generic();
        if generic {
            solver.push_adt_params(adt);
        }

        let is_tuple = solver.adts[adt].is_tuple_struct();

        let result = self.fields.iter().enumerate().try_for_each(|(i, field)| {
            let mut member_ty = if is_tuple {
                solver.adts[adt].as_tuple().members[i].clone()
            } else {
                solver.adts[adt]
                    .as_struct_mut()
                    .fields
                    .get_mut(&field.name.to_string())
                    .unwrap()
                    .ty
                    .clone()
            };

            let mut ty = Ty::from_annotation(field.annotation.clone(), solver)?;
            member_ty
                .fulfill_ty(&mut ty, solver)
                .map_err(|v| v.into_type_mismatch(solver, field.location))
        });

        if generic {
            solver.pop_type_params();
        }
        solver.ribs.pop();
        result?;

        let mut normalized = solver.adts[adt].clone();
        normalized.normalize_members(solver);
        solver.adts[adt] = normalized;

        Ok(Ty::adt(adt))
    }
}

impl Solve for Unary {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        fn unary(op: UnaryOp, ty: &Ty, location: Location, solver: &Solver) -> Result<Ty> {
            match (op, ty) {
                (UnaryOp::Not, Ty::Bool) => Ok(Ty::Bool),
                (UnaryOp::BitwiseNot, Ty::Int) => Ok(Ty::Int),
                (UnaryOp::Negative | UnaryOp::Positive, Ty::Int) => Ok(Ty::Int),
                (UnaryOp::Negative | UnaryOp::Positive, Ty::Float) => Ok(Ty::Float),
                // `-price` on a `dec` stays exact (r[impl lina.dec])
                (UnaryOp::Negative | UnaryOp::Positive, Ty::Adt(id, _) | Ty::Identity(id, _))
                    if solver.adts[*id].name == "dec" =>
                {
                    Ok(ty.clone())
                }
                (op, Ty::Tuple(elems)) => elems
                    .iter()
                    .map(|e| unary(op, e, location, solver))
                    .collect::<Result<Vec<Ty>>>()
                    .map(Ty::Tuple),
                // adts with registered operator impls (`Api::add_unary_op`)
                // typecheck here and dispatch at runtime, same as `eval`'s.
                (_, Ty::Adt(id, _)) if solver.adts[*id].flags.contains(AdtFlags::HAS_OPS) => {
                    Ok(ty.clone())
                }
                _ => Err(InvalidUnary {
                    src: solver.src(location),
                    at: location.into(),
                    ty: ty.to_string(),
                    op: op.to_string(),
                })?,
            }
        }

        // for an unresolved operand, pin it to the scalar shape this op needs before checking
        let ty = self.right.query(solver)?.normalized(solver);
        if matches!(ty, Ty::Vid(_)) {
            let pin = match self.op {
                UnaryOp::Not => Ty::Bool,
                UnaryOp::BitwiseNot => Ty::Int,
                UnaryOp::Negative | UnaryOp::Positive => return Ok(ty),
            };
            self.right.fulfill_ty(pin.clone(), solver)?;
            return Ok(pin);
        }
        // `-z`: a frame negates as a Z-set (frames.rs)
        if let Some(t) = solver.frame_unary(id, self.op, &self.right, &ty)? {
            return Ok(t);
        }
        if let Some(name) = un_method_name(self.op)
            && let Some(t) = unary_dispatch(solver, id, name, &self.right, &ty, location)?
        {
            return Ok(t);
        }
        // r[impl lina.group.affine.scale]
        if let Some(e) = crate::affine::unary(solver, self.op, &ty, location) {
            return Err(e);
        }
        unary(self.op, &ty, location, solver)
    }
}

impl Solve for Unwrap {
    fn solve(&self, id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        let ty = self.expr.query(solver)?;
        if let Some(ty) = solver.narrowed_passthrough(id, &self.expr, &ty.clone().normalized(solver)) {
            return Ok(ty);
        }
        let new_ty = match ty.normalized(solver) {
            Ty::Option(inner) | Ty::Result(inner) => *inner,
            ty => Err(Error::from(InvalidUnwrap {
                src: solver.src(self.expr.location()),
                at: self.expr.location().into(),
                ty: ty.to_string(),
            }))?,
        };
        Ok(new_ty)
    }
}

// r[impl lina.propagate] r[impl lina.propagate.where]
impl Solve for parse::Propagate {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        // `expr?` is `expr`'s value, or an early exit from the enclosing
        // function: `return null` from a `U?` function, the same raise (or a
        // raise saying what was null) from a `U!` one.
        let ty = self.expr.query(solver)?;
        if let Some(ty) = solver.narrowed_passthrough(id, &self.expr, &ty.clone().normalized(solver)) {
            return Ok(ty);
        }
        let (inner, raised) = match ty.normalized(solver) {
            Ty::Option(inner) => (*inner, false),
            Ty::Result(inner) => (*inner, true),
            ty => Err(PropagateOnPlain {
                src: solver.src(self.expr.location()),
                at: self.expr.location().into(),
                ty: ty.to_string(),
            })?,
        };
        let how = if solver.in_try() {
            if raised {
                crate::Propagation::Reraise
            } else {
                crate::Propagation::RaiseNull(format!("`{}` was null", self.expr))
            }
        } else {
            let Some(ret) = solver.fn_stack.last().map(|run| run.expected_ty.clone()) else {
                Err(PropagateOutsideFallible {
                    src: solver.src(location),
                    at: location.into(),
                    why: "there's no function here to return from".into(),
                    help:
                        "at the top level, `x!` stops with an error and `x ?? fallback` picks a value"
                            .into(),
                })?
            };
            let mut ret = ret.normalized(solver);
            // a closure with no return annotation: `?` makes it return an option
            if let Ty::Vid(v) = ret {
                let opt = Ty::Option(Box::new(Ty::Vid(solver.vid())));
                solver
                    .register_sub(v, opt.clone())
                    .map_err(|e| e.into_type_mismatch(solver, location))?;
                ret = opt;
            }
            match ret {
                Ty::Option(_) => crate::Propagation::ReturnNull,
                Ty::Result(_) if raised => crate::Propagation::Reraise,
                Ty::Result(_) => crate::Propagation::RaiseNull(format!("`{}` was null", self.expr)),
                ret => Err(PropagateOutsideFallible {
                    src: solver.src(location),
                    at: location.into(),
                    why: format!(
                        "this function returns `{ret}`, which can't carry a null or a raise"
                    ),
                    help: format!(
                        "return `{ret}?` to pass the null on, or `{ret}!` to pass the raise on"
                    ),
                })?,
            }
        };
        solver.propagates.insert(id, how);
        Ok(inner)
    }
}

impl Solve for parse::Raise {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let in_try = solver.in_try();
        if !in_try {
            let expected_ty = solver
                .fn_stack
                .last()
                .ok_or_else(|| RaiseOutsideResult {
                    src: solver.src(location),
                    at: location.into(),
                })?
                .expected_ty
                .clone();

            if !matches!(expected_ty.normalized(solver), Ty::Result(_)) {
                Err(RaiseOutsideResult {
                    src: solver.src(location),
                    at: location.into(),
                })?
            }
        }

        // `raise` carries any value — the payload stays structured until a
        // boundary stringifies it (`!` faults) or a `catch`/`absolve` handler
        // narrows it by `match`.
        self.value.query(solver)?;
        if !in_try {
            solver.control_flow.push(Flow::Return);
        }
        Ok(Ty::Never)
    }
}

impl Solve for parse::Range {
    fn solve(&self, id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        // `a..b` outside a `for` head is a `Range` value (std
        // protocols.mim); the `for` head keeps its fast loop.
        // r[impl lina.range.value]
        if !solver.for_ranges.contains(&id) {
            let at = location;
            let rewritten = Expr::new(
                ExprKind::Call(Call {
                    left: Expr::new(ExprKind::Ident(Ident::new("__range", at)), at),
                    arguments: vec![
                        Argument {
                            name: None,
                            value: self.start.clone(),
                        },
                        Argument {
                            name: None,
                            value: self.end.clone(),
                        },
                        Argument {
                            name: None,
                            value: Expr::new(
                                ExprKind::Literal(if self.inclusive {
                                    Literal::True
                                } else {
                                    Literal::False
                                }),
                                at,
                            ),
                        },
                    ],
                }),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
        self.start.fulfill_ty(Ty::Int, solver)?;
        self.end.fulfill_ty(Ty::Int, solver)?;
        Ok(Ty::Int)
    }
}

impl Solve for parse::Absolve {
    fn solve(&self, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        let lhs = self.left.query(solver)?.normalized(solver);
        let Ty::Result(inner) = lhs else {
            Err(AbsolveNonResult {
                src: solver.src(self.left.location()),
                at: self.left.location().into(),
                ty: lhs.to_string(),
            })?
        };
        let inner = *inner;
        // the handler sees the raised payload itself, not a stringified
        // note — `e: any`, narrowed by `match` or formatted on use. seed the
        // expected params before the closure solves (same as call-site args)
        // or the body's own use would pin `e` to something concrete first.
        let handler_ty = Ty::Fn(FnHeader::new(
            vec![FnParam::new(None, Ty::Any, false)],
            inner.clone(),
            false,
        ));
        if let ExprKind::Closure(_) = self.handler.kind()
            && let Ty::Fn(h) = &handler_ty
        {
            solver
                .expected_closures
                .insert(self.handler.id(), h.clone());
        }
        self.handler.fulfill_ty(handler_ty, solver)?;
        Ok(inner)
    }
}

// r[impl lina.error.catch]
// r[impl lina.error.try]
impl Solve for parse::Catch {
    fn solve(&self, _id: NodeId, _location: Location, solver: &mut Solver) -> Result<Ty> {
        let ok_ty = if self.is_try {
            let fn_depth = solver.fn_stack.len();
            solver.try_fn_depths.push(fn_depth);
            solver.control_flow.enter();
            let res = self.body.query(solver);
            let _ = solver.control_flow.exit();
            solver.try_fn_depths.pop();
            let body_ty = res?.normalized(solver);
            match body_ty {
                Ty::Result(inner) => *inner,
                other => other,
            }
        } else {
            let lhs = self.body.query(solver)?.normalized(solver);
            let Ty::Result(inner) = lhs else {
                Err(AbsolveNonResult {
                    src: solver.src(self.body.location()),
                    at: self.body.location().into(),
                    ty: lhs.to_string(),
                })?
            };
            *inner
        };

        let ok_ty = ok_ty.normalized(solver);
        solver.ribs.push_block();
        solver.control_flow.enter();
        if let Some(binding) = &self.binding {
            // Bound as `any`, narrowed by `match` or closed inferred atom sets (`atoms.rs`).
            if let Err(err) = solver.declare(binding, binding.id, Ty::Any) {
                let _ = solver.control_flow.exit();
                solver.ribs.pop();
                return Err(err);
            }
        }
        solver.hint_records(&self.handler, &ok_ty);
        let handler_res = self.handler.query(solver);
        let _ = solver.control_flow.exit();
        solver.ribs.pop();
        let handler_ty = handler_res?.normalized(solver);

        if matches!(ok_ty, Ty::Never) {
            Ok(handler_ty)
        } else if matches!(handler_ty, Ty::Never) {
            Ok(ok_ty)
        } else if let Err(e) = self.handler.fulfill_ty(ok_ty.clone(), solver) {
            if ok_ty
                .clone()
                .fulfill_ty(&mut handler_ty.clone(), solver)
                .is_ok()
            {
                Ok(handler_ty)
            } else if let Some(ty) = solver.variant_join(&handler_ty, &ok_ty) {
                Ok(ty)
            } else if let Some(ty) = Ty::coerce_option(handler_ty, ok_ty, solver) {
                Ok(ty)
            } else {
                Err(e)?
            }
        } else {
            Ok(ok_ty.normalized(solver))
        }
    }
}

impl Solve for While {
    fn solve(&self, _id: NodeId, location: Location, solver: &mut Solver) -> Result<Ty> {
        let mut pushed_rib = false;
        if let Some(binding) = self.binding.as_ref() {
            solver.ribs.push_block();
            pushed_rib = true;
            let header_ty = self.header.query(solver)?;
            if let PatKind::NullBind(_) = binding.kind() {
                // `while let v? = opt`: the `?` pattern does its own unwrapping, as in
                // `if let v? = opt` (r[impl lina.while.nullbind])
                solver.solve_match_pat(binding, header_ty, false)?;
            } else {
                let binding_ty = if let Ty::Option(ty) = header_ty {
                    *ty
                } else {
                    header_ty
                };
                solver.solve_pat(binding, binding_ty)?;
            }
        } else {
            self.header.fulfill_ty(Ty::Bool, solver)?;
        };

        let LoopRun {
            break_ty,
            collect_ty,
            ..
        } = solver.run_loop_body(&self.body)?;

        if pushed_rib {
            solver.ribs.pop();
        }

        // Validate the types
        let break_ty = break_ty.unwrap_or_default();
        let ty = match (break_ty, collect_ty) {
            (Ty::Unit, None) => Ty::Unit,
            (bty, None) => Ty::Option(Box::new(bty)),
            (Ty::Unit, Some(cty)) => array!(cty),
            (_, Some(_)) => Err(BreakValueWhileCollection {
                src: solver.src(location),
                at: location.into(),
            })?,
        };
        Ok(ty)
    }
}

/// Pulls an `AdtId` out of an expression that names a type (the left of a `::`). A bare tuple
/// struct ident resolves to its constructor `Ty::Fn` via `Ident::solve`, so look through that to
/// reach the underlying adt.
/// The derived `match` for `E::parse(s)` or `e.name()`, when the call is one of them.
fn derived_enum_call(call: &Call, at: Location, solver: &mut Solver) -> Result<Option<Expr>> {
    match call.left.kind() {
        ExprKind::Access(Access::DoubleColon { left, right })
            if right.lexeme == "parse" && call.arguments.len() == 1 && call.arguments[0].name.is_none() =>
        {
            let aid = match left.as_ident() {
                Some(head) => {
                    let Some(dec) = solver.ribs.resolve(head) else { return Ok(None) };
                    let DecKind::Adt(aid) = solver.decs[dec].kind else { return Ok(None) };
                    aid
                }
                // `k::Kind::parse(s)`: an enum reached through a module path
                // (a page's `use "kit" as k;`, r[impl lina.use.page.as])
                None if matches!(left.kind(), ExprKind::Access(Access::DoubleColon { .. })) => {
                    match solver.resolve_path_head(left) {
                        Ok(Ty::Adt(aid, _) | Ty::Identity(aid, _)) => aid,
                        _ => return Ok(None),
                    }
                }
                None => return Ok(None),
            };
            Ok(solver.derive_enum_parse(aid, left, &call.arguments[0].value, at))
        }
        ExprKind::Access(Access::Dot { left, right, kind: AccessKind::Direct })
            if call.arguments.is_empty() && right.as_ident().is_some_and(|i| i.lexeme == "name") =>
        {
            let Ty::Adt(aid, _) = left.query(solver)?.normalized(solver) else { return Ok(None) };
            Ok(solver.derive_enum_name(aid, left, at))
        }
        _ => Ok(None),
    }
}

/// `r?.x`, `r?[i]` or `r?.m()` where `r` is a result (`T!`): a result has no null to chain
/// past, so its `?` is the propagate operator and the access reads `(r?).x`. On an option
/// `?.` stays the optional chain (`o?.x` is `null` when `o` is). The propagated receiver, or
/// `None` when `left` is not a result.
// r[impl lina.propagate.result-chain]
fn result_chain_receiver(solver: &mut Solver, left: &Expr) -> Result<Option<Expr>> {
    if !matches!(
        left.query(solver)?.normalized(solver).ungraded(),
        Ty::Result(_)
    ) {
        return Ok(None);
    }
    let propagate = parse::Propagate { expr: left.clone() };
    Ok(Some(Expr::new(
        ExprKind::Propagate(propagate),
        left.location(),
    )))
}

/// `Pact::m(x, …)` dispatches through `x` seen as the pact, so a `Self` in `m`'s result
/// comes back as the pact. When `x` has one concrete type, the impl that answers is that
/// type's own, and its `Self` is that type: `w = Game::tick(w, dt)` keeps `w: W`.
/// `got` is the result as the pact call typed it; each `Self` slot of the declared result
/// (bare, in an option, a result, a list or a tuple) takes `x`'s type.
// r[impl lina.pact.member-self]
fn pact_call_self(solver: &mut Solver, pact: &str, member: &str, recv: NodeId, got: Ty) -> Ty {
    fn slots(decl: &Ty, got: Ty, recv: &Ty) -> Ty {
        match (decl, got) {
            (Ty::Skolem(_), _) => recv.clone(),
            (Ty::Option(d), Ty::Option(g)) => Ty::Option(Box::new(slots(d, *g, recv))),
            (Ty::Result(d), Ty::Result(g)) => Ty::Result(Box::new(slots(d, *g, recv))),
            (Ty::Array(d, _), Ty::Array(g, len)) => Ty::Array(Box::new(slots(d, *g, recv)), len),
            (Ty::Tuple(ds), Ty::Tuple(gs)) if ds.len() == gs.len() => {
                Ty::Tuple(ds.iter().zip(gs).map(|(d, g)| slots(d, g, recv)).collect())
            }
            (_, got) => got,
        }
    }
    let mut found = solver
        .pacts
        .iter()
        .filter(|(_, p)| p.name == pact)
        .filter_map(|(_, p)| p.functions.get(member).map(|(h, _)| (*h.return_ty).clone()));
    let (Some(decl), None) = (found.next(), found.next()) else {
        return got;
    };
    if !decl.contains_skolem() {
        return got;
    }
    // the rewrite binds `let __pact_recv: Pact = x`, and a `let` shares its right
    // side's type var, so the node of `x` reads as the pact after the call is typed.
    // A named receiver keeps its own type on its binding.
    let Some(&dec) = solver.node_decs.get(&recv) else {
        return got;
    };
    let recv_ty = Ty::Vid(solver.decs[dec].vid).normalized(solver);
    if matches!(
        recv_ty,
        Ty::Vid(_)
            | Ty::Pacts(_)
            | Ty::Skolem(_)
            | Ty::Param(_)
            | Ty::App(..)
            | Ty::Union(_)
            | Ty::Any
            | Ty::Never
    ) {
        return got;
    }
    let got = got.normalized(solver);
    slots(&decl, got, &recv_ty)
}

fn adt_from_type_path(left: &Expr, solver: &mut Solver) -> Result<AdtId> {
    let ty = solver.resolve_path_head(left)?;
    match ty {
        Ty::Adt(adt, _) | Ty::Identity(adt, _) => Ok(adt),
        Ty::Fn(ref f) => match f.return_ty.as_ref() {
            Ty::Adt(adt, _) | Ty::Identity(adt, _) => Ok(*adt),
            _ => Err(TypeHasNoFields {
                src: solver.src(left.location()),
                at: left.location().into(),
                ty: ty.to_string(),
            })?,
        },
        _ => Err(TypeHasNoFields {
            src: solver.src(left.location()),
            at: left.location().into(),
            ty: ty.to_string(),
        })?,
    }
}

/// `S::default()` — the implicit memberwise-default constructor every
/// non-enum adt carries. No fn is minted: the call node lands in
/// `default_ctors` and codegen emits the `NewInstance` itself.
fn default_ctor(
    call: &Call,
    id: NodeId,
    right: &Ident,
    aid: AdtId,
    solver: &mut Solver,
) -> Result<Ty> {
    let name = solver.adts[aid].name.clone();
    if !call.arguments.is_empty() {
        Err(NoDefault {
            src: solver.src(right.location),
            at: right.location.into(),
            name: name.clone(),
            reason: "it takes no arguments".into(),
        })?
    }
    // a struct with field defaults: `S::default()` is `S { x = __dflt_S_x(),
    // ..<the memberwise default> }` (r[impl lina.struct.field-default])
    if !solver.plain_default_calls.contains(&id)
        && let ExprKind::Access(Access::DoubleColon { left, .. }) = call.left.kind()
        && let Some(variant) = solver.adts[aid].try_as_struct().cloned()
    {
        let at = call.left.location();
        let fields: Vec<(FieldKey, Expr)> = variant
            .fields
            .0
            .iter()
            .filter(|(_, f)| !f.constant)
            .filter_map(|(f, _)| {
                let callee = Ident::new(format!("__dflt_{name}_{f}"), at);
                solver.ribs.resolve(&callee)?;
                Some((
                    FieldKey::Ident(Ident::new(f.clone(), at)),
                    Expr::new(
                        ExprKind::Call(Call {
                            left: Expr::new(ExprKind::Ident(callee), at),
                            arguments: vec![],
                        }),
                        at,
                    ),
                ))
            })
            .collect();
        if !fields.is_empty() {
            let inner = Expr::new(
                ExprKind::Call(Call {
                    left: call.left.clone(),
                    arguments: vec![],
                }),
                at,
            );
            solver.plain_default_calls.insert(inner.id());
            let rewritten = Expr::new(
                ExprKind::Literal(Literal::Struct(StructLiteral {
                    name: left.clone(),
                    fields,
                    base: Some(inner),
                })),
                at,
            );
            let ty = rewritten.query(solver)?;
            solver.rewrites.insert(id, rewritten);
            return Ok(ty);
        }
    }
    let ty = solver.instantiated_adt(aid);
    let args = match &ty {
        Ty::Adt(_, args) | Ty::Identity(_, args) => args.clone(),
        _ => vec![],
    };
    check_defaultable(solver, &name, aid, &args, right.location, &mut vec![aid])?;
    solver.default_ctors.insert(id, aid);
    solver.shadow_expr_ty(call.left.id(), Ty::adt(aid), call.left.location())?;
    Ok(ty.normalized(solver))
}

/// Every member of `aid` must admit a default value for `::default()` to
/// exist. `call_name` names the type in errors (the call-site spelling,
/// not a nested member's owner); `at` labels the `default` in the source.
fn check_defaultable(
    solver: &mut Solver,
    call_name: &str,
    aid: AdtId,
    args: &[Ty],
    at: Location,
    visiting: &mut Vec<AdtId>,
) -> Result<()> {
    let adt = &solver.adts[aid];
    if adt.flags.contains(AdtFlags::IS_ENUM) {
        let name = adt.name.clone();
        Err(NoDefault {
            src: solver.src(at),
            at: at.into(),
            name: call_name.into(),
            reason: format!("`{name}` is an enum -- a default can't pick a variant"),
        })?
    }
    if adt
        .flags
        .intersects(AdtFlags::IS_MODULE | AdtFlags::IS_BUILTIN)
    {
        let name = adt.name.clone();
        Err(NoDefault {
            src: solver.src(at),
            at: at.into(),
            name: call_name.into(),
            reason: format!("`{name}` is a built-in -- no memberwise default exists"),
        })?
    }
    let members: Vec<(String, Location, Ty)> = match adt.as_singular() {
        Some(Variant::Struct(v)) => v
            .fields
            .iter()
            .map(|(n, f)| (n.clone(), f.declaration_location, f.ty.clone()))
            .collect(),
        Some(Variant::Tuple(v)) => v
            .members
            .iter()
            .enumerate()
            .map(|(i, t)| (format!("member {i}"), at, t.clone()))
            .collect(),
        None => vec![],
    };
    for (member, loc, ty) in members {
        let spec = solver.specialize(&ty, aid, args).normalized(solver);
        check_member_defaultable(solver, call_name, spec, &member, loc, visiting)?;
    }
    Ok(())
}

/// One member's defaultability. Containers always default (`[]`, `dict::new()`,
/// `null`) without ever materializing an element, so their inners aren't
/// visited; a nested struct member recurses; anything opaque reports.
fn check_member_defaultable(
    solver: &mut Solver,
    call_name: &str,
    ty: Ty,
    member: &str,
    loc: Location,
    visiting: &mut Vec<AdtId>,
) -> Result<()> {
    let fail = |solver: &Solver, reason: String| -> Error {
        NoDefault {
            src: solver.src(loc),
            at: loc.into(),
            name: call_name.into(),
            reason,
        }
        .into()
    };
    match ty {
        Ty::Unit | Ty::Null | Ty::Bool | Ty::Int | Ty::Float | Ty::Str => Ok(()),
        Ty::Array(..) | Ty::Dict(..) | Ty::Option(_) => Ok(()),
        Ty::Tuple(members) => {
            for m in members {
                check_member_defaultable(solver, call_name, m, member, loc, visiting)?;
            }
            Ok(())
        }
        Ty::Adt(inner, iargs) | Ty::Identity(inner, iargs) => {
            if visiting.contains(&inner) {
                Err(fail(
                    solver,
                    format!(
                        "`{member}` recurses through `{}` -- no default",
                        solver.adts[inner].name
                    ),
                ))?
            }
            visiting.push(inner);
            let r = check_defaultable(solver, call_name, inner, &iargs, loc, visiting);
            visiting.pop();
            r
        }
        Ty::Param(_) | Ty::Vid(_) | Ty::Anon(_) => Err(fail(
            solver,
            format!("`{member}`'s type is generic -- write `default` in an `impl`"),
        ))?,
        other => Err(fail(
            solver,
            format!("`{member}: {other}` has no default value"),
        ))?,
    }
}

/// Among `name`'s primary (`dec`, typed `ty`) and its operand-typed overloads
/// on `aid`, the one whose operand `call`'s single positional argument fits.
/// The primary stands when there are no overloads, the call isn't
/// single-argument, or nothing fits (the call's own checking then reports
/// the mismatch against the primary). r[impl lina.op.overload]
#[allow(clippy::too_many_arguments)]
fn pick_source_overload(
    solver: &mut Solver,
    aid: AdtId,
    name: &str,
    recv_args: &[Ty],
    call: &Call,
    dec: crate::components::DecId,
    native_ty: Option<Ty>,
    primary_source: Option<(Ty, Location)>,
) -> Result<(crate::components::DecId, Ty)> {
    let overloads = solver.adts[aid]
        .overloads
        .get(name)
        .cloned()
        .unwrap_or_default();
    let specialize_primary = |solver: &mut Solver| -> Ty {
        match (&native_ty, &primary_source) {
            (Some(t), _) => t.clone(),
            (None, Some((raw, loc))) => solver.specialize_at(raw, aid, recv_args, *loc),
            (None, None) => unreachable!(),
        }
    };
    let [arg] = call.arguments.as_slice() else {
        let ty = specialize_primary(solver);
        return Ok((dec, ty));
    };
    if overloads.is_empty() || arg.name.is_some() {
        let ty = specialize_primary(solver);
        return Ok((dec, ty));
    }
    let mut cand_decs = vec![dec];
    for field in &overloads {
        solver.check_vis(field.dec, call.left.location())?;
        cand_decs.push(field.dec);
    }
    ambiguous_impls_decs(
        solver,
        aid,
        name,
        &arg.value,
        &cand_decs,
        call.left.location(),
    )?;
    // Solve `arg.value` once before speculative overload probing so rolling back
    // a failed candidate's `subs` cannot orphan a newly-visited subexpression's
    // `node_visits` entry. Bare literals that take contextual hints stay deferred.
    if !matches!(
        arg.value.kind(),
        ExprKind::Literal(
            Literal::Record(_) | Literal::Tuple(_) | Literal::Int(_) | Literal::Float(_)
        ) | ExprKind::Atom(_)
    ) {
        let _ = arg.value.query(solver)?;
    }
    // Probe primary first, then overloads, rolling back failed candidates so no
    // substitutions, hints, or bound obligations leak from rejected overloads.
    let mut probed: Vec<(crate::components::DecId, Option<crate::components::Field>)> =
        vec![(dec, None)];
    for field in overloads {
        probed.push((field.dec, Some(field)));
    }
    for (cand_dec, field) in probed {
        let snap = solver.probe_snapshot();
        let sig = match field {
            None => specialize_primary(solver),
            Some(f) => solver.specialize_at(&f.ty, aid, recv_args, call.left.location()),
        };
        let Ty::Fn(f) = &sig else {
            solver.restore_probe(snap);
            continue;
        };
        let [_, operand] = f.parameters.as_slice() else {
            solver.restore_probe(snap);
            continue;
        };
        if arg.value.fulfill_ty(operand.ty.clone(), solver).is_ok() {
            solver.probe_commit(snap);
            return Ok((cand_dec, sig));
        }
        solver.restore_probe(snap);
    }
    let ty = specialize_primary(solver);
    Ok((dec, ty))
}

/// The declared type of an operator-shaped method's one operand (`self` plus
/// one written parameter), or `None`. The pact overload pairing's key.
fn overload_operand_of(ty: &Ty) -> Option<Ty> {
    match ty {
        Ty::Fn(h) if h.is_method && h.parameters.len() == 2 => Some(h.parameters[1].ty.clone()),
        _ => None,
    }
}

/// `a <op> b` with `a` (or `b`) pact-typed or a bounded type param: the pact
/// that declares the operator's method (`mul`, or `rmul` on the right) owns
/// the operator, and the call dispatches at runtime over the bound's
/// implementers. Among an overload group the first member whose operand the
/// other side fits wins. `Self` in the signature reads as the operand's own
/// type, so `x * x` on `x: T` stays `T`. Recorded in `pact_ops`.
/// r[impl lina.pact.binary] r[impl lina.pact.overload]
#[allow(clippy::too_many_arguments)]
fn pact_binary_dispatch(
    solver: &mut Solver,
    id: NodeId,
    names: (&'static str, &'static str),
    left: &Expr,
    right: &Expr,
    lhs: &Ty,
    rhs: &Ty,
    location: Location,
) -> Result<Option<Ty>> {
    for (recv_ty, name, arg, swap) in [(lhs, names.0, right, false), (rhs, names.1, left, true)] {
        // A union operator dispatches when every runtime member shares the
        // operator pact. The unwrapped value then uses the same implementer
        // chain as a pact-typed operand. r[impl lina.union.method]
        let common = match recv_ty {
            Ty::Union(members) => {
                let pids = union_common_pacts(solver, members);
                (!pids.is_empty()).then_some(pids)
            }
            _ => None,
        };
        let Some(pids) = solver.pacts_of(recv_ty).or(common) else {
            continue;
        };
        // each pact that declares the name, with its overload group: `T:
        // Mul<float> + Mul<T>` has two, and the operand picks
        // (r[impl lina.pact.params.pick])
        let owners: Vec<(shared::PactId, Vec<String>)> = pids
            .iter()
            .filter(|pid| solver.pacts[*pid].functions.contains_key(name))
            .map(|pid| {
                let keys = solver
                    .pact_groups
                    .get(&(*pid, name.to_string()))
                    .cloned()
                    .unwrap_or_else(|| vec![name.to_string()]);
                (*pid, keys)
            })
            .collect();
        for (pid, key) in owners
            .into_iter()
            .flat_map(|(pid, keys)| keys.into_iter().map(move |k| (pid, k)))
        {
            let (header, _) = solver.pacts[&pid].functions[&key].clone();
            // `Self` as a later parameter would mean `A + A` for one member
            // and `B + B` for another, while the union only proves that the
            // two operands are each *some* member. Skip that overload; a
            // `Self` return is sound because every such result remains in
            // the receiver union.
            if matches!(recv_ty, Ty::Union(_))
                && header
                    .parameters
                    .iter()
                    .skip(usize::from(header.is_method))
                    .any(|p| p.ty.contains_skolem())
            {
                continue;
            }
            let snap = solver.probe_snapshot();
            let Ty::Fn(f) = solver.instantiate_pact_fn(&header, recv_ty) else {
                solver.restore_probe(snap);
                continue;
            };
            let [_, operand] = f.parameters.as_slice() else {
                solver.restore_probe(snap);
                continue;
            };
            if arg.fulfill_ty(operand.ty.clone(), solver).is_err() {
                solver.restore_probe(snap);
                continue;
            }
            if let Err(e) = solver.check_vis(solver.pact_members[&(pid, key.clone())], location) {
                solver.restore_probe(snap);
                return Err(e);
            }
            solver.probe_commit(snap);
            // the chosen pact first: runtime dispatch reads its member key first
            let mut ordered = vec![pid];
            ordered.extend(pids.iter().copied().filter(|p| *p != pid));
            solver.pact_ops.insert(
                id,
                crate::PactOp {
                    pids: ordered,
                    method: key,
                    swap,
                },
            );
            return Ok(Some(f.return_ty.as_ref().clone()));
        }
    }
    Ok(None)
}

/// Two operand types that name the same thing: the impl target written as
/// itself (`o: R` inside `impl Num for R` is `Identity(R)`) matches the pact's
/// `Self` instantiated to the target (`Adt(R)`).
fn same_operand(a: &Ty, b: &Ty) -> bool {
    match (a, b) {
        (Ty::Adt(x, xa) | Ty::Identity(x, xa), Ty::Adt(y, ya) | Ty::Identity(y, ya)) => {
            x == y && xa == ya
        }
        _ => a == b,
    }
}

/// `()!`: a result whose ok value is unit. Its body may end on a statement.
fn is_unit_result(ty: &Ty, solver: &mut Solver) -> bool {
    match ty {
        Ty::Result(inner) => inner.as_ref().clone().normalized(solver) == Ty::Unit,
        _ => false,
    }
}

/// Solve one deferred stdlib `impl` method body inside its parent `impl`'s
/// exact type/bound/assoc/show context, without re-checking sibling methods.
pub(crate) fn solve_lazy_impl_method(
    this: &Impl,
    item: &Item,
    solver: &mut Solver,
) -> Result<()> {
    let ItemKind::Function(function) = item.kind() else {
        return Ok(());
    };
    let has_generics = !this.generics.is_empty();
    if has_generics {
        solver.push_type_params(&this.generics);
    }
    let res = solve_lazy_impl_method_inner(this, item, function, solver);
    if has_generics {
        solver.pop_type_params();
    }
    res
}

fn solve_lazy_impl_method_inner(
    this: &Impl,
    item: &Item,
    function: &parse::Function,
    solver: &mut Solver,
) -> Result<()> {
    let primitive = match this.target.lexeme.as_str() {
        "bool" | "int" | "float" if this.pact.is_some() => {
            solver.library.get(this.target.lexeme.as_str()).copied()
        }
        _ => None,
    };
    let resolved = match primitive {
        Some(aid) => Some(aid),
        None => solver
            .resolve_name(&this.target, this.target.location())?
            .as_adt()
            .copied(),
    };
    let Some(aid) = resolved else {
        return Ok(());
    };
    let pact = solver
        .impl_pact(this, aid)?
        .map(|pid| (solver.pacts[pid].clone(), pid));
    let impl_shows = pact.as_ref().is_some_and(|(p, _)| p.name == "Show");
    solver.ribs.push_impl(aid);
    let generic = solver.adts[aid].is_generic() || this.shape.is_some();
    let mut prev_impl_overrides = None;
    if generic {
        solver.push_adt_params(aid);
        prev_impl_overrides = Some(solver.enter_impl_bounds(
            aid,
            &this.target.lexeme,
            &this.bounds,
            false,
        )?);
    }
    solver.enter_impl_shape(&this.shape)?;
    let fixed: crate::FxHashMap<String, Ty> = match &pact {
        Some((_, pid)) => this
            .assoc
            .iter()
            .filter_map(|(name, _)| {
                let key = (*pid, aid, name.lexeme.clone());
                solver
                    .assoc_bindings
                    .get(&key)
                    .map(|t| (name.lexeme.clone(), t.clone()))
            })
            .collect(),
        None => Default::default(),
    };
    solver.assoc_scope.push(fixed);

    let res = if solver.touch_node(item.id()) {
        let outer_show = solver.show_self;
        if impl_shows && function.name.lexeme == "show" {
            solver.show_self = Some(aid);
        }
        let solved = function.solve(item.id(), item.location(), solver);
        solver.show_self = outer_show;
        solved.and_then(|ty| {
            let vid = solver.node_vid(item.id());
            solver
                .register_sub(vid, ty)
                .map_err(|e| e.into_type_mismatch(solver, item.location()))
        })
    } else {
        Ok(())
    };

    solver.assoc_scope.pop();
    solver.impl_shape = None;
    if let Some(prev) = prev_impl_overrides {
        solver.impl_param_overrides = prev;
    }
    if generic {
        solver.pop_type_params();
    }
    solver.ribs.pop();
    res
}
