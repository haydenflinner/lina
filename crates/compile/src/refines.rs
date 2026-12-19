// r[impl lina.refines.law]
//! Compiled descriptors for `@refines(ref_fn)` and `law refines(fast_fn, ref_fn)`.

use std::borrow::Borrow;

use crate::{BodyId, Ir};
use parse::Stmt;
use solve::components::Ty;

/// Input parameter domain descriptor used by the differential harness.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RefinesParamKind {
    Int,
    Float,
    Bool,
    Str,
    Unit,
    List(Box<RefinesParamKind>),
    Unsupported(String),
}

impl RefinesParamKind {
    /// Convert a solved parameter [`Ty`] into its differential generator domain.
    pub fn from_ty(ty: &Ty) -> Self {
        match ty {
            Ty::Int => Self::Int,
            Ty::Float => Self::Float,
            Ty::Bool => Self::Bool,
            Ty::Str => Self::Str,
            Ty::Unit => Self::Unit,
            Ty::Array(inner, _) => Self::List(Box::new(Self::from_ty(inner))),
            other => Self::Unsupported(other.to_string()),
        }
    }
}

/// Compiled refinement obligation carried on [`crate::Program::refines`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledRefinesSpec {
    pub fast_fn: String,
    pub ref_fn: String,
    pub fast_body: BodyId,
    pub ref_body: BodyId,
    pub param_kinds: Vec<RefinesParamKind>,
    pub via_law: bool,
}

/// Gather compiled refinement specs after all top-level items have been lowered.
pub(crate) fn collect<S: Borrow<Stmt>>(ir: &mut Ir, stmts: &[S]) {
    let raw = parse::collect_refines(stmts);
    for spec in raw {
        let Some((fast_dec, fast_body)) = find_fn_body(ir, &spec.fast_fn) else {
            continue;
        };
        let Some((_ref_dec, ref_body)) = find_fn_body(ir, &spec.ref_fn) else {
            continue;
        };
        let param_kinds = match &ir.resolutions.decs[fast_dec].ty {
            Ty::Fn(header) => header
                .parameters
                .iter()
                .map(|p| RefinesParamKind::from_ty(&p.ty))
                .collect(),
            _ => Vec::new(),
        };
        ir.refines.push(CompiledRefinesSpec {
            fast_fn: spec.fast_fn,
            ref_fn: spec.ref_fn,
            fast_body,
            ref_body,
            param_kinds,
            via_law: spec.via_law,
        });
    }
}

fn find_fn_body(ir: &Ir, name: &str) -> Option<(solve::components::DecId, BodyId)> {
    for (dec, decl) in ir.resolutions.decs.iter() {
        if decl.name == name
            && let Some(&body) = ir.item_bodies.get(&dec)
        {
            return Some((dec, body));
        }
    }
    None
}
