//! Solver support for deep record updates (`s with { a.b.c = v }`) and
//! `FromList<T>` / `FromMap<K, V>` literal overloading.
//!
//! All three lower to existing AST forms stored in `solver.rewrites`, so IR
//! emission and every backend reuse existing struct-update and call lowering
//! with zero new `Op`, `Inst`, or `ExprKind` variants.
//!
//! r[impl lina.cinch5.deep-update]
//! r[impl lina.cinch5.from-literals]

use crate::{
    Result, Solver,
    components::{AdtFlags, AdtId, DecKind, Ty, TyExt},
    errors::InvalidDeepUpdate,
    traits::{Query, struct_fields},
};
use parse::{
    Access, Argument, Call, Expr, ExprKind, FieldKey, Ident, Literal, NodeId, StructLiteral,
};
use shared::{Located, Location};

/// Rewrites `__cinch_with_fields(base, "f1", v1, ...)` produced by `s with { ... }`
/// into a typed `Literal::Struct` with `base: Some(base)`.
// r[impl lina.cinch5.deep-update]
pub(crate) fn solve_deep_update_call(
    call: &Call,
    id: NodeId,
    location: Location,
    solver: &mut Solver,
) -> Result<Option<Ty>> {
    let ExprKind::Ident(callee) = call.left.kind() else {
        return Ok(None);
    };
    if callee.lexeme != "__cinch_with_fields" {
        return Ok(None);
    }
    let Some(first) = call.arguments.first() else {
        return Err(InvalidDeepUpdate {
            src: solver.src(location),
            at: location.into(),
            ty: "<missing>".into(),
            reason: "internal `with` update missing receiver".into(),
        }
        .into());
    };
    let rest = &call.arguments[1..];
    if rest.len() % 2 != 0 {
        return Err(InvalidDeepUpdate {
            src: solver.src(location),
            at: location.into(),
            ty: "<malformed>".into(),
            reason: "internal `with` update expects field-name/value pairs".into(),
        }
        .into());
    }

    let base_expr = first.value.clone();
    let base_ty = base_expr.query(solver)?.normalized(solver);
    let (adt_id, variant) = match &base_ty {
        Ty::Adt(adt_id, _) | Ty::Identity(adt_id, _) => {
            let adt = &solver.adts[*adt_id];
            if adt.flags.contains(AdtFlags::IS_ENUM) || adt.flags.contains(AdtFlags::IS_MODULE) {
                return Err(InvalidDeepUpdate {
                    src: solver.src(location),
                    at: location.into(),
                    ty: adt.name.clone(),
                    reason: "expected a struct value, not an enum or module".into(),
                }
                .into());
            }
            let Some(variant) = adt.try_as_struct().cloned() else {
                return Err(InvalidDeepUpdate {
                    src: solver.src(location),
                    at: location.into(),
                    ty: adt.name.clone(),
                    reason: "expected a named-field struct value".into(),
                }
                .into());
            };
            (*adt_id, variant)
        }
        other => {
            return Err(InvalidDeepUpdate {
                src: solver.src(location),
                at: location.into(),
                ty: other.to_string(),
                reason: "expected a struct value".into(),
            }
            .into());
        }
    };

    let mut owned_fields: Vec<(FieldKey, Expr)> = Vec::with_capacity(rest.len() / 2);
    for pair in rest.chunks_exact(2) {
        let field_name = match pair[0].value.kind() {
            ExprKind::Literal(Literal::String(name)) => name.clone(),
            _ => {
                return Err(InvalidDeepUpdate {
                    src: solver.src(pair[0].value.location()),
                    at: pair[0].value.location().into(),
                    ty: solver.adts[adt_id].name.clone(),
                    reason: "expected a field name inside `with { ... }`".into(),
                }
                .into());
            }
        };
        let key = FieldKey::Ident(Ident::new(field_name, pair[0].value.location()));
        owned_fields.push((key, pair[1].value.clone()));
    }

    let keyed_refs: Vec<(FieldKey, &Expr)> =
        owned_fields.iter().map(|(k, v)| (k.clone(), v)).collect();
    let result_ty = struct_fields(
        solver,
        adt_id,
        &variant,
        adt_id,
        &keyed_refs,
        Some(&base_expr),
        location,
    )?;

    let adt_name = solver.adts[adt_id].name.clone();
    let name_expr = adt_name_expr(&adt_name, location);
    let adt_dec = solver.decs.iter().find_map(|(dec_id, dec)| match dec.kind {
        DecKind::Adt(found) if found == adt_id => Some(dec_id),
        _ => None,
    });
    if let ExprKind::Ident(ident) = name_expr.kind() {
        solver.note(ident, Ty::adt(adt_id), adt_dec);
    }
    solver.shadow_expr_ty(name_expr.id(), Ty::adt(adt_id), name_expr.location())?;

    let rewritten = Expr::new(
        ExprKind::Literal(Literal::Struct(StructLiteral {
            name: name_expr,
            fields: owned_fields,
            base: Some(base_expr),
        })),
        location,
    );
    solver.shadow_expr_ty(rewritten.id(), result_ty.clone(), location)?;
    solver.rewrites.insert(id, rewritten);
    Ok(Some(result_ty))
}

/// Returns `(adt_id, elem_ty)` when `ty` implements `FromList<elem_ty>`.
// r[impl lina.cinch5.from-literals]
pub(crate) fn from_list_hint(solver: &Solver, ty: &Ty) -> Option<(AdtId, Ty)> {
    let norm = match ty.clone().normalized(solver) {
        Ty::Option(inner) => inner.normalized(solver),
        other => other,
    };
    let adt_id = match norm {
        Ty::Adt(id, _) | Ty::Identity(id, _) => id,
        _ => return None,
    };
    let mut pairs: Vec<(shared::PactId, AdtId)> = solver
        .pact_impls
        .iter()
        .copied()
        .filter(|&(_, target)| target == adt_id)
        .collect();
    pairs.sort_by_key(|(pid, _)| pid.index());
    for (pid, _) in pairs {
        let Some((base_pid, args)) = solver.inst_of.get(&pid) else {
            continue;
        };
        if solver.pacts[*base_pid].name == "FromList" && args.len() == 1 {
            return Some((adt_id, args[0].clone()));
        }
    }
    None
}

/// Returns `(adt_id, key_ty, val_ty)` when `ty` implements `FromMap<key_ty, val_ty>`.
// r[impl lina.cinch5.from-literals]
pub(crate) fn from_map_hint(solver: &Solver, ty: &Ty) -> Option<(AdtId, Ty, Ty)> {
    let norm = match ty.clone().normalized(solver) {
        Ty::Option(inner) => inner.normalized(solver),
        other => other,
    };
    let adt_id = match norm {
        Ty::Adt(id, _) | Ty::Identity(id, _) => id,
        _ => return None,
    };
    let mut pairs: Vec<(shared::PactId, AdtId)> = solver
        .pact_impls
        .iter()
        .copied()
        .filter(|&(_, target)| target == adt_id)
        .collect();
    pairs.sort_by_key(|(pid, _)| pid.index());
    for (pid, _) in pairs {
        let Some((base_pid, args)) = solver.inst_of.get(&pid) else {
            continue;
        };
        if solver.pacts[*base_pid].name == "FromMap" && args.len() == 2 {
            return Some((adt_id, args[0].clone(), args[1].clone()));
        }
    }
    None
}

/// Lowers `[a, b, c]` in a `T: FromList<U>` slot to `T::from_list([a, b, c])`.
// r[impl lina.cinch5.from-literals]
pub(crate) fn solve_from_list(
    id: NodeId,
    exprs: &[Expr],
    location: Location,
    solver: &mut Solver,
) -> Result<Option<Ty>> {
    let Some(hint) = solver.record_hints.get(&id).cloned() else {
        return Ok(None);
    };
    let Some((adt_id, elem_ty)) = from_list_hint(solver, &hint) else {
        return Ok(None);
    };

    for item in exprs {
        solver.hint_records(item, &elem_ty);
    }

    let adt_name = solver.adts[adt_id].name.clone();
    let callee = Expr::new(
        ExprKind::Access(Access::DoubleColon {
            left: adt_name_expr(&adt_name, location),
            right: Ident::new("from_list", location),
        }),
        location,
    );
    let array_arg = Expr::new(ExprKind::Literal(Literal::Array(exprs.to_vec())), location);
    let rewritten = Expr::new(
        ExprKind::Call(Call {
            left: callee,
            arguments: vec![Argument {
                name: None,
                value: array_arg,
            }],
        }),
        location,
    );
    let ty = rewritten.query(solver)?;
    solver.rewrites.insert(id, rewritten);
    Ok(Some(ty))
}

/// Lowers `{ k: v, ... }` in a `T: FromMap<K, V>` slot to `T::from_map([(k, v), ...])`.
// r[impl lina.cinch5.from-literals]
pub(crate) fn solve_from_map(
    id: NodeId,
    fields: &[(Ident, Expr)],
    location: Location,
    solver: &mut Solver,
) -> Result<Option<Ty>> {
    let Some(hint) = solver.record_hints.get(&id).cloned() else {
        return Ok(None);
    };
    let Some((adt_id, _key_ty, val_ty)) = from_map_hint(solver, &hint) else {
        return Ok(None);
    };

    let mut entries = Vec::with_capacity(fields.len());
    for (key, value) in fields {
        solver.hint_records(value, &val_ty);
        let key_expr = Expr::new(
            ExprKind::Literal(Literal::String(key.lexeme.clone())),
            key.location,
        );
        let pair = Expr::new(
            ExprKind::Literal(Literal::Tuple(vec![key_expr, value.clone()])),
            key.location,
        );
        entries.push(pair);
    }

    let adt_name = solver.adts[adt_id].name.clone();
    let callee = Expr::new(
        ExprKind::Access(Access::DoubleColon {
            left: adt_name_expr(&adt_name, location),
            right: Ident::new("from_map", location),
        }),
        location,
    );
    let entries_arg = Expr::new(ExprKind::Literal(Literal::Array(entries)), location);
    let rewritten = Expr::new(
        ExprKind::Call(Call {
            left: callee,
            arguments: vec![Argument {
                name: None,
                value: entries_arg,
            }],
        }),
        location,
    );
    let ty = rewritten.query(solver)?;
    solver.rewrites.insert(id, rewritten);
    Ok(Some(ty))
}

fn adt_name_expr(adt_name: &str, location: Location) -> Expr {
    let mut parts = adt_name.split("::");
    let first = parts.next().unwrap_or(adt_name);
    let mut expr = Expr::new(ExprKind::Ident(Ident::new(first, location)), location);
    for seg in parts {
        expr = Expr::new(
            ExprKind::Access(Access::DoubleColon {
                left: expr,
                right: Ident::new(seg, location),
            }),
            location,
        );
    }
    expr
}
