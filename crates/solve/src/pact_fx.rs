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

use crate::{FxHashMap, Result, Solver, components::DecId};

/// The prefix of every handler parameter the parser adds for a pact in
/// `needs` (`parse::pact_fx::evidence`).
const EVIDENCE: &str = "__fx_";

/// A call to a fn or method whose `needs` names pacts, with its handlers
/// left out: the same call with each missing handler appended by name, read
/// from the handler local in scope (`__fx_Fs`).
///
/// The callee is the one resolution picked (a free fn of this file or of
/// another one, or the method of the receiver's own type), so its own
/// signature says which handlers it takes. `None` when the callee takes no
/// handler or the call passes every one itself.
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
        ExprKind::Access(Access::DoubleColon { right, .. }) => right.lexeme.clone(),
        _ => call.left.to_string(),
    };
    let mut arguments = call.arguments.clone();
    for name in missing {
        let handler = Ident::new(name, location);
        if solver.ribs.resolve(&handler).is_none() {
            return Err(crate::errors::PactNotInNeeds {
                src: solver.src(location),
                at: location.into(),
                pact: name.trim_start_matches(EVIDENCE).to_string(),
                callee,
            }
            .into());
        }
        arguments.push(Argument {
            name: Some(Ident::new(name, location)),
            value: Expr::new(ExprKind::Ident(handler), location),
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

/// Every effect a handler of the pact named `pact` may carry: the
/// inferred sets of each implementer's method for each member.
// r[impl lina.fx.pact-effect]
pub(crate) fn pact_allowance(solver: &Solver, fx_of: &dyn Fn(DecId) -> Fx, pact: &str) -> Fx {
    let want = last_segment(pact);
    let mut acc = Fx::empty();
    for ((pid, _), member) in solver.pact_members.iter() {
        if last_segment(&solver.pacts[*pid].name) != want {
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
pub(crate) fn granted_allowance(solver: &Solver, decls: &PactDecls, site: &Location) -> Fx {
    let fx_of = |d: DecId| solver.fn_effects.get(&d).copied().unwrap_or(Fx::empty());
    decls
        .grants
        .iter()
        .filter(|(at, _, _)| at == site)
        .flat_map(|(_, _, pacts)| pacts.iter())
        .fold(Fx::empty(), |acc, p| {
            acc | pact_allowance(solver, &fx_of, p)
        })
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
            let allowed = pacts
                .iter()
                .fold(*bits, |acc, p| acc | pact_allowance(solver, &fx_of, p));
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
    solver: &Solver,
    decls: &PactDecls,
    page_of: &dyn Fn(usize) -> &'p str,
    errors: &mut Vec<Report>,
) {
    for (site, name, granted) in &decls.grants {
        let page = page_of(site.span.start);
        // grant-narrow over pacts: a page that writes `needs` holds only
        // the pacts it names; a page without one holds every pact
        let held: Option<Vec<&str>> = {
            let mut declared = decls
                .page_pacts
                .iter()
                .filter(|(at, _)| page_of(at.span.start) == page)
                .peekable();
            declared.peek().is_some().then(|| {
                declared
                    .flat_map(|(_, pacts)| pacts.iter().map(|p| last_segment(p)))
                    .collect()
            })
        };
        if let Some(held) = &held {
            for pact in granted {
                if !held.contains(&last_segment(pact)) {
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
            let Some(missing) = pacts
                .iter()
                .find(|p| !granted.iter().any(|g| last_segment(g) == last_segment(p)))
            else {
                continue;
            };
            errors.push(
                crate::errors::PactGrantDenied {
                    src: solver.src(*site),
                    at: (*site).into(),
                    name: name.clone(),
                    fn_name: solver.decs[*dec].name.clone(),
                    pact: missing.clone(),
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
    solver: &Solver,
    (site, name, granted): (Location, &String, &[String]),
    kit: &PactDecls,
    errors: &mut Vec<Report>,
) {
    for (dec, _, _, pacts) in &kit.fn_needs {
        let Some(missing) = pacts
            .iter()
            .find(|p| !granted.iter().any(|g| last_segment(g) == last_segment(p)))
        else {
            continue;
        };
        errors.push(
            crate::errors::PactGrantDenied {
                src: solver.src(site),
                at: site.into(),
                name: name.clone(),
                fn_name: solver.decs[*dec].name.clone(),
                pact: missing.clone(),
                granted: format!("{{{}}}", granted.join(", ")),
            }
            .into(),
        );
        return;
    }
}
