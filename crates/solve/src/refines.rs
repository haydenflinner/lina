// r[impl lina.refines.law]
//! Static signature checking for `@refines(ref_fn)` and `law refines(fast_fn, ref_fn)`.

use crate::{
    Result, Solver,
    components::{FnHeader, Ty, TyExt},
};
use parse::{Ident, Refines, errors::Misdirection};
use shared::Location;

/// Check a `law refines(fast_fn, ref_fn)` item against the solved scope.
pub(crate) fn solve_refines_item(solver: &mut Solver, decl: &Refines) -> Result<()> {
    check_refines_pair(solver, &decl.fast_fn, &decl.ref_fn, decl.location)
}

/// Check a trailing `@refines(ref_fn)` attribute on function `fast_name`.
pub(crate) fn solve_refines_attr(
    solver: &mut Solver,
    fast_ident: &Ident,
    ref_name: &str,
    attr_loc: Location,
) -> Result<()> {
    let ref_ident = Ident::new(ref_name.to_string(), attr_loc);
    check_refines_pair(solver, fast_ident, &ref_ident, attr_loc)
}

/// Verify both functions exist, are callable, and share matching parameter
/// arity, parameter types, and return type.
pub(crate) fn check_refines_pair(
    solver: &mut Solver,
    fast_ident: &Ident,
    ref_ident: &Ident,
    loc: Location,
) -> Result<()> {
    let fast_ty = solver
        .resolve_name(fast_ident, fast_ident.location)?
        .normalized(solver);
    let ref_ty = solver
        .resolve_name(ref_ident, ref_ident.location)?
        .normalized(solver);

    let fast_hdr = match fast_ty {
        Ty::Fn(h) => h,
        other => {
            return Err(Misdirection {
                src: solver.src(loc),
                at: fast_ident.location.into(),
                msg: format!(
                    "`{}` must be a function in `refines({}, {})`, found `{other}`",
                    fast_ident.lexeme, fast_ident.lexeme, ref_ident.lexeme
                ),
                label: "name a function with matching signature".into(),
            }
            .into());
        }
    };

    let ref_hdr = match ref_ty {
        Ty::Fn(h) => h,
        other => {
            return Err(Misdirection {
                src: solver.src(loc),
                at: ref_ident.location.into(),
                msg: format!(
                    "`{}` must be a function in `refines({}, {})`, found `{other}`",
                    ref_ident.lexeme, fast_ident.lexeme, ref_ident.lexeme
                ),
                label: "name a reference function with matching signature".into(),
            }
            .into());
        }
    };

    check_headers_match(
        solver,
        &fast_ident.lexeme,
        &ref_ident.lexeme,
        &fast_hdr,
        &ref_hdr,
        loc,
    )
}

fn check_headers_match(
    solver: &Solver,
    fast_name: &str,
    ref_name: &str,
    fast: &FnHeader,
    reference: &FnHeader,
    loc: Location,
) -> Result<()> {
    if fast.parameters.len() != reference.parameters.len() {
        return Err(Misdirection {
            src: solver.src(loc),
            at: loc.into(),
            msg: format!(
                "`refines({fast_name}, {ref_name})` arity mismatch: `{fast_name}` takes {} parameter(s), `{ref_name}` takes {}",
                fast.parameters.len(),
                reference.parameters.len()
            ),
            label: "both functions must take the same number of parameters".into(),
        }
        .into());
    }

    for (i, (fp, rp)) in fast
        .parameters
        .iter()
        .zip(reference.parameters.iter())
        .enumerate()
    {
        let ft = fp.ty.clone().normalized(solver);
        let rt = rp.ty.clone().normalized(solver);
        if !tys_equivalent(solver, &ft, &rt) {
            return Err(Misdirection {
                src: solver.src(loc),
                at: loc.into(),
                msg: format!(
                    "`refines({fast_name}, {ref_name})` parameter {} type mismatch: `{ft}` vs `{rt}`",
                    i + 1
                ),
                label: "parameter types must match the reference function".into(),
            }
            .into());
        }
    }

    let fr = fast.return_ty.clone().normalized(solver);
    let rr = reference.return_ty.clone().normalized(solver);
    if !tys_equivalent(solver, &fr, &rr) {
        return Err(Misdirection {
            src: solver.src(loc),
            at: loc.into(),
            msg: format!(
                "`refines({fast_name}, {ref_name})` return type mismatch: `{fr}` vs `{rr}`"
            ),
            label: "return types must match the reference function".into(),
        }
        .into());
    }

    Ok(())
}

/// Structural equivalence on normalized solver types without mutating
/// unification state.
fn tys_equivalent(solver: &Solver, a: &Ty, b: &Ty) -> bool {
    let a = a.clone().normalized(solver);
    let b = b.clone().normalized(solver);
    match (&a, &b) {
        (Ty::Unit, Ty::Unit)
        | (Ty::Never, Ty::Never)
        | (Ty::Null, Ty::Null)
        | (Ty::Bool, Ty::Bool)
        | (Ty::Int, Ty::Int)
        | (Ty::Float, Ty::Float)
        | (Ty::Str, Ty::Str)
        | (Ty::Any, Ty::Any) => true,
        (Ty::Option(x), Ty::Option(y)) | (Ty::Result(x), Ty::Result(y)) => {
            tys_equivalent(solver, x, y)
        }
        (Ty::Array(x, lx), Ty::Array(y, ly)) => lx == ly && tys_equivalent(solver, x, y),
        (Ty::Dict(k1, v1), Ty::Dict(k2, v2)) => {
            tys_equivalent(solver, k1, k2) && tys_equivalent(solver, v1, v2)
        }
        (Ty::Tuple(xs), Ty::Tuple(ys)) | (Ty::Union(xs), Ty::Union(ys)) => {
            xs.len() == ys.len() && xs.iter().zip(ys).all(|(x, y)| tys_equivalent(solver, x, y))
        }
        (Ty::Adt(id1, args1), Ty::Adt(id2, args2)) => {
            id1 == id2
                && args1.len() == args2.len()
                && args1
                    .iter()
                    .zip(args2)
                    .all(|(x, y)| tys_equivalent(solver, x, y))
        }
        (Ty::Param(p1), Ty::Param(p2)) => p1 == p2,
        (Ty::Fn(f1), Ty::Fn(f2)) => {
            f1.parameters.len() == f2.parameters.len()
                && f1
                    .parameters
                    .iter()
                    .zip(&f2.parameters)
                    .all(|(p1, p2)| tys_equivalent(solver, &p1.ty, &p2.ty))
                && tys_equivalent(solver, &f1.return_ty, &f2.return_ty)
        }
        _ => a.to_string() == b.to_string(),
    }
}
