//! Pact effects after the effect fixpoint: a fn's own `needs { … }` and
//! the pacts a `granting { … }` clause hands down.
//!
//! The parser lowers each pact in a `needs` to a hidden handler parameter
//! and refuses a pact call with no handler in scope (`parse::pact_fx`).
//! What is left for the solver is the built-in bits: a fn's inferred set
//! must fit the bits its `needs` names, joined with every effect a handler
//! of a named pact may carry. A pact names the authority of its
//! implementers, the same closed world `lina.fx.pact-call` infers through.

use miette::Report;
use parse::{Access, Argument, Call, Expr, ExprKind, Ident};
use shared::{FnHeader, Fx, Location};

use crate::{
    FxHashMap, Result, Solver,
    components::{DecId, Ty, TyExt},
};
use shared::PactId;

use parse::pact_fx::{EVIDENCE, evidence_pact};

/// The pact a handler local or parameter stands for. A handler typed by a
/// bounded parameter (`__fx_Clock: __FxClock` with `__FxClock: Clock`, or a
/// `with Clock = c` for `c: C`) answers by its bound. Any other handler is
/// a `with` binding of a concrete handler: its name is the pact path as
/// written, resolved where the call is (`__fx_a__Clock` is `a::Clock`).
fn handler_pact(solver: &mut Solver, name: &str, ty: &Ty, at: Location) -> Option<PactId> {
    if let Ty::Param(p) = ty.clone().normalized(solver)
        && let Some(first) = solver.param_bounds.get(&p).and_then(|b| b.first())
    {
        return Some(*first);
    }
    let path = evidence_pact(name)?;
    solver
        .resolve_bound_name(&Ident::new(path, at))
        .ok()
        .and_then(|t| t.as_single_pact())
}

/// The pacts a declared fn takes handlers for, by parameter name, from its
/// own signature: each `__fx_…` parameter and its bound.
// r[impl lina.fx.pact-effect]
pub(crate) fn needs_pacts(solver: &Solver, dec: DecId) -> Vec<(String, PactId)> {
    let Ty::Fn(header) = Ty::Vid(solver.decs[dec].vid).normalized(solver) else {
        return vec![];
    };
    header
        .parameters
        .iter()
        .filter_map(|p| {
            let name = p.name.as_deref()?;
            if !name.starts_with(EVIDENCE) {
                return None;
            }
            match p.ty.clone().normalized(solver) {
                Ty::Param(q) => Some((name.to_string(), *solver.param_bounds.get(&q)?.first()?)),
                _ => None,
            }
        })
        .collect()
}

/// A call to a fn or method whose `needs` names pacts, with its handlers
/// left out: the same call with each missing handler appended by name.
///
/// The callee is the one resolution picked (a free fn of this file or of
/// another one, or the method of the receiver's own type), so its own
/// signature says which pacts it takes handlers for. Each one takes the
/// innermost handler in scope that resolves to the same pact, whatever its
/// spelling there: `needs { Clock }` inside module `k` takes the handler
/// of `with k::Clock = …`, and `a::Clock` never takes the handler of
/// `b::Clock`. `None` when the callee takes no handler or the call passes
/// every one itself.
// r[impl lina.fx.with-discharge] r[impl lina.fx.pact-effect]
pub(crate) fn with_evidence(
    call: &Call,
    header: &FnHeader,
    location: Location,
    solver: &mut Solver,
) -> Result<Option<Expr>> {
    let missing: Vec<&str> = header
        .parameters
        .iter()
        .filter_map(|p| p.name.as_deref())
        .filter(|n| n.starts_with(EVIDENCE))
        .filter(|n| {
            !call
                .arguments
                .iter()
                .any(|a| a.name.as_ref().is_some_and(|m| m.lexeme == *n))
        })
        .collect();
    if missing.is_empty() {
        return Ok(None);
    }
    // the handlers go after the plain parameters: a call that already
    // fills a handler slot by position passes its handlers itself
    let receiver = usize::from(
        header.is_method && matches!(call.left.kind(), ExprKind::Access(Access::Dot { .. })),
    );
    let positional = call.arguments.iter().filter(|a| a.name.is_none()).count();
    let plain = header.parameters.len() - missing.len();
    if receiver + positional > plain {
        return Ok(None);
    }
    let callee = match call.left.kind() {
        ExprKind::Ident(id) => id.lexeme.clone(),
        ExprKind::Access(Access::Dot { right, .. }) => right
            .as_ident()
            .map_or_else(|| right.to_string(), |i| i.lexeme.clone()),
        // `b::stamp`, so a `Clock` of `b` reads apart from one of `a`
        ExprKind::Access(Access::DoubleColon { .. }) => {
            path_text(&call.left).unwrap_or_else(|| call.left.to_string())
        }
        _ => call.left.to_string(),
    };
    // the callee's own pacts, by its declaration
    let wanted: Vec<(String, PactId)> = solver
        .node_decs
        .get(&call.left.id())
        .copied()
        .map(|dec| needs_pacts(solver, dec))
        .unwrap_or_default();
    let in_scope = solver.ribs.evidence_in_scope();
    let mut arguments = call.arguments.clone();
    for name in missing {
        let shown = evidence_pact(name).unwrap_or_else(|| name.to_string());
        let pick = match wanted.iter().find(|(n, _)| n == name) {
            Some((_, pact)) => {
                let mut found = None;
                for (local, dec) in &in_scope {
                    let ty = Ty::Vid(solver.decs[*dec].vid);
                    if handler_pact(solver, local, &ty, location) == Some(*pact) {
                        found = Some(local.clone());
                        break;
                    }
                }
                found
            }
            // no declaration to read (a fn value): the handler of the name
            None => in_scope.iter().find(|(n, _)| n == name).map(|(n, _)| n.clone()),
        };
        let Some(local) = pick else {
            return Err(crate::errors::PactNotInNeeds {
                src: solver.src(location),
                at: location.into(),
                pact: shown,
                callee,
            }
            .into());
        };
        arguments.push(Argument {
            name: Some(Ident::new(name, location)),
            value: Expr::new(ExprKind::Ident(Ident::new(local, location)), location),
        });
    }
    Ok(Some(Expr::new(
        ExprKind::Call(Call {
            left: call.left.clone(),
            arguments,
        }),
        location,
    )))
}

/// One file's pact-effect declarations, as the grades walk found them.
#[derive(Debug, Default)]
pub(crate) struct PactDecls {
    /// `(fn dec, name site, declared bits, declared pacts)`.
    pub fn_needs: Vec<(DecId, Location, Fx, Vec<String>)>,
    /// A page-level `needs { … }`: `(site, the pacts it names)`.
    pub page_pacts: Vec<(Location, Vec<String>)>,
    /// `use "…" granting { … }`: `(site, spelled name, granted pacts)`.
    pub grants: Vec<(Location, String, Vec<String>)>,
}

fn last_segment(path: &str) -> &str {
    path.rsplit("::").next().unwrap_or(path)
}

/// The pact a name in a `needs` or `granting` clause stands for. The name
/// resolves where the grades pass reads it. When that fails, a plain name
/// stands for the one pact declared with it; with two or more (`a::Clock`
/// and `b::Clock`), the name stands for none, so a grant of it grants
/// nothing rather than both. A path (`k::Clock`) that does not resolve
/// stands for no pact: its last segment would pick `j::Clock` of another
/// module.
// r[impl lina.fx.grant-pact]
pub(crate) fn resolve_pact(solver: &mut Solver, written: &str) -> Option<PactId> {
    if let Some(pid) = solver
        .resolve_bound_name(&Ident::new(written, Location::default()))
        .ok()
        .and_then(|t| t.as_single_pact())
    {
        return Some(pid);
    }
    if written.contains("::") {
        return None;
    }
    let want = last_segment(written);
    let mut found: Option<PactId> = None;
    for (pid, pact) in solver.pacts.iter() {
        if pact.name != want {
            continue;
        }
        if found.is_some() {
            return None;
        }
        found = Some(pid);
    }
    found
}

/// Every effect a handler of `pact` may carry: the inferred sets of each
/// implementer's method for each member.
// r[impl lina.fx.pact-effect]
pub(crate) fn pact_allowance(solver: &Solver, fx_of: &dyn Fn(DecId) -> Fx, pact: PactId) -> Fx {
    let mut acc = Fx::empty();
    for ((pid, _), member) in solver.pact_members.iter() {
        if *pid != pact {
            continue;
        }
        for (mdec, _) in solver.member_impl_decs(*member) {
            acc |= fx_of(mdec);
        }
    }
    acc
}

/// The bits a `granting { … }` clause at `site` hands down through its
/// pacts: each granted pact's handler effects.
// r[impl lina.fx.grant-pact]
pub(crate) fn granted_allowance(solver: &mut Solver, decls: &PactDecls, site: &Location) -> Fx {
    let names: Vec<String> = decls
        .grants
        .iter()
        .filter(|(at, _, _)| at == site)
        .flat_map(|(_, _, pacts)| pacts.iter().cloned())
        .collect();
    let pids: Vec<PactId> = names.iter().filter_map(|n| resolve_pact(solver, n)).collect();
    let fx_of = |d: DecId| solver.fn_effects.get(&d).copied().unwrap_or(Fx::empty());
    pids.into_iter()
        .fold(Fx::empty(), |acc, p| acc | pact_allowance(solver, &fx_of, p))
}

/// The first pact of `dec`'s `needs` that no granted pact is: its name as
/// written in the kit.
fn ungranted(solver: &Solver, dec: DecId, granted: &[PactId]) -> Option<String> {
    needs_pacts(solver, dec)
        .into_iter()
        .find(|(_, pid)| !granted.contains(pid))
        .map(|(name, _)| evidence_pact(&name).unwrap_or(name))
}

/// `{doc, Fs}`: a declared `needs` as written, bits then pacts.
fn spelled(bits: Fx, pacts: &[String]) -> String {
    let shown = bits.to_string();
    let mut names: Vec<String> = shown
        .trim_start_matches('{')
        .trim_end_matches('}')
        .split(", ")
        .filter(|s| !s.is_empty())
        .map(String::from)
        .collect();
    names.extend(pacts.iter().cloned());
    format!("{{{}}}", names.join(", "))
}

/// Each fn's inferred set must fit its declared bits joined with its
/// pacts' handler effects.
// r[impl lina.fx.fn-needs]
pub(crate) fn check_fn_needs(
    solver: &Solver,
    fn_fx: &FxHashMap<DecId, Fx>,
    decls: &[PactDecls],
    errors: &mut Vec<Report>,
) {
    for file in decls {
        for (dec, site, bits, pacts) in &file.fn_needs {
            let inferred = fn_fx.get(dec).copied().unwrap_or(Fx::empty());
            let fx_of = |d: DecId| fn_fx.get(&d).copied().unwrap_or(Fx::empty());
            // the pacts the signature's handlers are bounded by, not names
            let allowed = needs_pacts(solver, *dec)
                .into_iter()
                .fold(*bits, |acc, (_, p)| acc | pact_allowance(solver, &fx_of, p));
            if inferred.fits(allowed) {
                continue;
            }
            errors.push(
                crate::errors::FnNeedsExceeded {
                    src: solver.src(*site),
                    at: (*site).into(),
                    name: solver.decs[*dec].name.clone(),
                    declared: spelled(*bits, pacts),
                    missing: inferred.difference(allowed).to_string(),
                }
                .into(),
            );
        }
    }
}

/// A `granting { … }` clause's pacts must be held by the page that wrote
/// it, and every fn of the included page must need only granted pacts.
// r[impl lina.fx.grant-pact]
pub(crate) fn check_pact_grants<'p>(
    solver: &mut Solver,
    decls: &PactDecls,
    page_of: &dyn Fn(usize) -> &'p str,
    errors: &mut Vec<Report>,
) {
    for (site, name, granted) in &decls.grants {
        let page = page_of(site.span.start);
        // grant-narrow over pacts: a page that writes `needs` holds only
        // the pacts it names; a page without one holds every pact
        let declared: Vec<String> = decls
            .page_pacts
            .iter()
            .filter(|(at, _)| page_of(at.span.start) == page)
            .flat_map(|(_, pacts)| pacts.iter().cloned())
            .collect();
        let wrote_needs = decls
            .page_pacts
            .iter()
            .any(|(at, _)| page_of(at.span.start) == page);
        let held: Option<Vec<PactId>> = wrote_needs
            .then(|| declared.iter().filter_map(|p| resolve_pact(solver, p)).collect());
        let granted_ids: Vec<PactId> = granted.iter().filter_map(|p| resolve_pact(solver, p)).collect();
        if let Some(held) = &held {
            for pact in granted {
                if !resolve_pact(solver, pact).is_some_and(|p| held.contains(&p)) {
                    errors.push(
                        crate::errors::PactGrantExceeded {
                            src: solver.src(*site),
                            at: (*site).into(),
                            name: name.clone(),
                            pact: pact.clone(),
                        }
                        .into(),
                    );
                }
            }
        }
        let page_part = match parse::use_target(name) {
            parse::UseTarget::Live(page) | parse::UseTarget::Follow(page) => page,
            parse::UseTarget::Pinned { page, .. } => page,
        };
        let shown = format!(
            "{{{}}}",
            granted
                .iter()
                .map(String::as_str)
                .collect::<Vec<_>>()
                .join(", ")
        );
        for (dec, at, _, pacts) in &decls.fn_needs {
            let home = page_of(at.span.start);
            if home.is_empty()
                || !(home.eq_ignore_ascii_case(name) || home.eq_ignore_ascii_case(page_part))
            {
                continue;
            }
            let _ = pacts;
            let Some(missing) = ungranted(solver, *dec, &granted_ids) else {
                continue;
            };
            errors.push(
                crate::errors::PactGrantDenied {
                    src: solver.src(*site),
                    at: (*site).into(),
                    name: name.clone(),
                    fn_name: solver.decs[*dec].name.clone(),
                    pact: missing,
                    granted: shown.clone(),
                }
                .into(),
            );
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spelled_lists_bits_then_pacts() {
        assert_eq!(spelled(Fx::NET | Fx::DOC, &["Fs".into()]), "{doc, net, Fs}");
        assert_eq!(spelled(Fx::empty(), &[]), "{}");
        assert_eq!(last_segment("std::io::Fs"), "Fs");
    }
}

/// `use "./kit" granting { … }` of a kit the CLI loaded as a file of its
/// own: every fn of the kit must need only granted pacts. The page form of
/// this check is [`check_pact_grants`].
// r[impl lina.fx.grant-pact]
pub(crate) fn check_file_pact_grant(
    solver: &mut Solver,
    (site, name, granted): (Location, &String, &[String]),
    kit: &PactDecls,
    errors: &mut Vec<Report>,
) {
    let granted_ids: Vec<PactId> = granted.iter().filter_map(|p| resolve_pact(solver, p)).collect();
    for (dec, _, _, _) in &kit.fn_needs {
        let Some(missing) = ungranted(solver, *dec, &granted_ids) else {
            continue;
        };
        errors.push(
            crate::errors::PactGrantDenied {
                src: solver.src(site),
                at: site.into(),
                name: name.clone(),
                fn_name: solver.decs[*dec].name.clone(),
                pact: missing,
                granted: format!("{{{}}}", granted.join(", ")),
            }
            .into(),
        );
        return;
    }
}

/// `a::b::C` as one name, or `None` when `expr` is not a plain path.
fn path_text(expr: &parse::Expr) -> Option<String> {
    match expr.kind() {
        parse::ExprKind::Ident(i) => Some(i.lexeme.clone()),
        parse::ExprKind::Access(parse::Access::DoubleColon { left, right }) => {
            Some(format!("{}::{}", path_text(left)?, right.lexeme))
        }
        _ => None,
    }
}

/// The error for `P::m()` where `P` names a pact but the parser found no
/// handler for it: a pact from another file (`b::Clock`) that the
/// enclosing fn does not need. `None` when `head` is not a pact.
// r[impl lina.fx.pact-effect]
pub(crate) fn effect_outside_needs(
    solver: &mut Solver,
    head: &parse::Expr,
    member: &Ident,
    location: Location,
) -> Option<crate::Error> {
    let name = path_text(head)?;
    let ty = solver.resolve_bound_name(&Ident::new(&name, location)).ok()?;
    ty.as_single_pact()?;
    Some(
        crate::errors::PactEffectNotInNeeds {
            src: solver.src(location),
            at: location.into(),
            pact: name,
            member: member.lexeme.clone(),
        }
        .into(),
    )
}
