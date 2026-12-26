use crate::{
    Result,
    components::{Ty, TyExt},
    errors::InvalidHex,
    *,
};
use parse::*;
use shared::Located;

use super::Solve;

/// Select one representation change for a typed sink before structural
/// unification. Optional injection is erased. Never search a union for a
/// conversion or lift conversions through a mutable container.
impl Solver {
    pub(crate) fn coerce_into(&mut self, expr: &Expr, found: Ty, slot: &Ty) -> Result<Ty> {
        if self.widened.contains(&expr.id()) {
            return Ok(Ty::Float);
        }
        let base = match slot {
            Ty::Option(inner) => inner.as_ref(),
            ty => ty,
        };
        if matches!((&found, base), (Ty::Int, Ty::Float)) {
            self.widen_int(expr)?;
            return Ok(Ty::Float);
        }
        Ok(found)
    }
}

pub trait Query: Located {
    /// Enforces this item to fulfill the provided Ty, registering whatever subtitutions are
    /// discovered along the way.
    fn fulfill_ty(&self, ty: Ty, solver: &mut Solver) -> Result<()> {
        // query mutates subs, so normalize `ty` afterward -- otherwise a Vid->Vid chain from query
        // can cycle on commit. `found` normalizes too: a bound vid left raw would hit unify's
        // vid arm and re-unify inside register_sub with the found/expected roles reversed
        // (the cross-module-const inverted-mismatch bug).
        // a bare-brace literal takes its meaning from the slot it fills
        // r[impl lina.record.context]
        if let Some(expr) = self.contract_expr() {
            solver.hint_records(expr, &ty);
            solver.hint_constructor(expr, &ty);
        }
        let mut found = self.query(solver)?.normalized(solver);
        let mut ty = ty.normalized(solver);
        // r[impl lina.num.widen]
        if let Some(expr) = self.contract_expr() {
            found = solver.coerce_into(expr, found, &ty)?;
        }
        Unification::unify(&mut found, &mut ty, solver)
            .and_then(|v| v.commit(solver))
            .map_err(|e| e.into_type_mismatch(solver, self.location()))?;
        // `[T; n]` slots: unify let an unknown length through, so compare the
        // expr's provable dims now -- error when they disagree, runtime check
        // when they can't be proven (see lens.rs).
        if let Some(expr) = self.contract_expr() {
            solver.check_len_contract(expr, &ty)?;
        }
        Ok(())
    }

    /// The expression this query emanates from, when there is one. `Some` lets the
    /// sized-array contract key a runtime check onto the expr's node.
    fn contract_expr(&self) -> Option<&Expr> {
        None
    }

    /// Returns the Ty for this item normalized with all substitutions the solver has
    /// currently found. If this expression has never been visited, it is first solved.
    fn query(&self, solver: &mut Solver) -> Result<Ty>;
}

impl Query for Expr {
    fn contract_expr(&self) -> Option<&Expr> {
        Some(self)
    }

    /// Returns the Ty for this expression normalized with all substitutions the solver has
    /// currently found. If this expression has never been visited, it is first solved.
    fn query(&self, solver: &mut Solver) -> Result<Ty> {
        /// Returns the inner member of this Expr. Placeholder for moving everything to a more
        /// dyn API.
        fn inner(expr: &Expr) -> &dyn Solve {
            match expr.kind() {
                ExprKind::Absolve(v) => v,
                ExprKind::Catch(v) => v,
                ExprKind::Access(v) => v,
                ExprKind::Atom(v) => v,
                ExprKind::Block(v) => v,
                ExprKind::Break(v) => v,
                ExprKind::Call(v) => v,
                ExprKind::Closure(v) => v,
                ExprKind::Coalescence(v) => v,
                ExprKind::Propagate(v) => v,
                ExprKind::Collect(v) => v,
                ExprKind::Continue(v) => v,
                ExprKind::Equality(v) => v,
                ExprKind::Evaluation(v) => v,
                ExprKind::For(v) => v,
                ExprKind::FString(v) => v,
                ExprKind::Grouping(v) => v,
                ExprKind::Ident(v) => v,
                ExprKind::If(v) => v,
                ExprKind::In(v) => v,
                ExprKind::Is(v) => v,
                ExprKind::Literal(v) => v,
                ExprKind::Logical(v) => v,
                ExprKind::Loop(v) => v,
                ExprKind::Match(v) => v,
                ExprKind::Raise(v) => v,
                ExprKind::Range(v) => v,
                ExprKind::Return(v) => v,
                ExprKind::Unary(v) => v,
                ExprKind::Unwrap(v) => v,
                ExprKind::While(v) => v,
                ExprKind::Poison(poison) => poison.escaped(),
            }
        }

        // `#1.10` is a `dec` wherever it stands (r[impl lina.dec.exact-literal])
        if solver.exact_literals.contains(&self.id()) && !solver.dec_literals.contains(&self.id()) {
            solver.dec_literal(self);
        }
        match self.kind() {
            ExprKind::Literal(Literal::True) | ExprKind::Literal(Literal::False) => Ok(Ty::Bool),
            ExprKind::Literal(Literal::Null) => Ok(Ty::Null),
            ExprKind::Literal(Literal::Unit) => Ok(Ty::Unit),
            ExprKind::Literal(Literal::String(_)) => Ok(Ty::Str),
            // r[impl lina.dec.literal]
            ExprKind::Literal(Literal::Int(_) | Literal::Float(_))
                if solver.dec_literals.contains(&self.id()) && solver.dec_ty().is_some() =>
            {
                Ok(solver.dec_ty().unwrap())
            }
            ExprKind::Literal(Literal::Int(_)) if solver.int_as_float.contains(&self.id()) => {
                Ok(Ty::Float)
            }
            ExprKind::Literal(Literal::Int(_)) => Ok(Ty::Int),
            ExprKind::Literal(Literal::Hex(h)) => {
                if i64::from_str_radix(h, 16).is_err() {
                    Err(InvalidHex {
                        src: solver.src(self.location()),
                        at: self.location().into(),
                    })?
                }
                Ok(Ty::Int)
            }
            ExprKind::Literal(Literal::Float(_)) => Ok(Ty::Float),
            _ => {
                if solver.touch_node(self.id()) {
                    #[cfg(feature = "logging")]
                    println!("{}", utils::Printer::query(self));

                    let solved = inner(self).solve(self.id(), self.location(), solver);
                    // r[impl lina.group.affine.errors]
                    let solved = match self.kind() {
                        ExprKind::Call(call) => crate::affine::after_call(solver, call, solved),
                        _ => solved,
                    };
                    solved
                        .and_then(|ty| {
                            // a `__Place`-typed field (`c.p`, `ps[i]`)
                            // reads through its descriptor in value
                            // position; `.read`/`.write`/`.remove`
                            // receivers and write targets stay raw. An
                            // accessor subscript (`w.a[i]`) is skipped:
                            // its `inout`/`remove` invocations own the
                            // place semantics, not the descriptor read.
                            // r[impl lina.place.field]
                            let place_member = match self.kind() {
                                ExprKind::Access(access @ Access::Dot { .. }) => Some(access),
                                ExprKind::Access(access @ Access::Square { .. })
                                    if solver.subscript_target(self).ok().flatten().is_none() =>
                                {
                                    Some(access)
                                }
                                _ => None,
                            };
                            if let Some(access) = place_member
                                && !solver.raw_places.contains(&self.id())
                                && solver
                                    .is_place_type(&ty.clone().normalized(solver))
                                    .is_some()
                            {
                                return solver.place_field_read(
                                    self.id(),
                                    access,
                                    ty,
                                    self.location(),
                                );
                            }
                            // a path a test proved non-null reads as narrowed
                            // (r[impl lina.union.narrow.path])
                            if matches!(self.kind(), ExprKind::Access(_))
                                && let Some(narrowed) = solver.path_narrowed(self)
                            {
                                return Ok(narrowed);
                            }
                            Ok(ty)
                        })
                        .and_then(|ty| {
                            let vid = solver.node_vid(self.id());
                            solver
                                .register_sub(vid, ty)
                                .map_err(|e| e.into_type_mismatch(solver, self.location()))
                        })?;
                }

                Ok(Ty::Vid(solver.node_vid(self.id())).normalized(solver))
            }
        }
    }
}

impl Query for Ident {
    fn query(&self, solver: &mut Solver) -> Result<Ty> {
        solver.resolve_name(self, self.location())
    }
}
