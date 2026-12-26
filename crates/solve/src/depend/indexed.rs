//! Compose library contracts at direct calls. Facts describe a successful
//! return, never a proof permitting removal of the producer's runtime guard.
use super::*;
use crate::utils::reduce;

fn length_of(expr: &Expr) -> Option<&Expr> {
    let ExprKind::Call(c) = expr.kind() else {
        return None;
    };
    let ExprKind::Access(Access::Dot { left, right, .. }) = c.left.kind() else {
        return None;
    };
    (c.arguments.is_empty() && right.as_ident()?.lexeme == "len").then_some(left)
}

impl DependPass<'_> {
    pub(super) fn check_indexed_call(&mut self, expr: &Expr, call: &Call) -> Result<()> {
        let Some(dec) = self.callee_dec(call) else {
            return Ok(());
        };
        let DecKind::Item {
            wheres, ensures, ..
        } = &self.solver.decs[dec].kind
        else {
            return Ok(());
        };
        if (ensures.is_empty() && wheres.is_empty())
            || matches!(call.left.kind(), ExprKind::Access(Access::Dot { .. }))
        {
            return Ok(());
        }
        let Some(params) = self.fn_params.get(&dec) else {
            return Ok(());
        };
        // Only bind complete, unambiguous argument lists. Never guess a default.
        if params.len() != call.arguments.len()
            || params.iter().any(|p| p.is_empty() || p == "result")
        {
            return Ok(());
        }
        let mut args = FxHashMap::default();
        for (i, a) in call.arguments.iter().enumerate() {
            let name = a
                .name
                .as_ref()
                .map_or(params[i].as_str(), |n| n.lexeme.as_str());
            if !params.iter().any(|p| p == name) || args.insert(name, &a.value).is_some() {
                return Ok(());
            }
        }
        let resolve = |leaf: &Expr| -> Option<Literal> {
            let recv = length_of(leaf);
            let formal = recv.unwrap_or(leaf);
            let arg = *args.get(formal.as_ident()?.lexeme.as_str())?;
            // Postconditions observe parameters at exit. A reassigned or lent
            // parameter need not have the value supplied by the caller.
            let binding = self.dec_of_expr(formal)?;
            if self.mutated_anywhere.contains(&binding) {
                return None;
            }
            if recv.is_some() {
                if !matches!(self.expr_ty(arg), Some(Ty::Array(..))) {
                    return None;
                }
                let len = self
                    .result_lengths
                    .get(&arg.id())
                    .copied()
                    .or_else(|| self.solver.known_dims(arg).first().copied().flatten())?;
                Some(Literal::Int(i64::try_from(len).ok()?))
            } else {
                // Resolve scoped facts from the shared dependent kernel.
                // Unknown or budget-exhausted indices stay dynamic.
                if let Some(Tracked::Int(Evidence::Static(v))) = self.nodes.get(&arg.id())
                    && let Some(n) = self.ctx.known_int(v)
                {
                    return Some(Literal::Int(n));
                }
                match self.solver.reduce_const_expr(arg).ok()?? {
                    v @ Literal::Int(_) => Some(v),
                    _ => None,
                }
            }
        };
        if args
            .values()
            .any(|arg| self.result_lengths.contains_key(&arg.id()))
        {
            for w in wheres {
                if matches!(reduce(w, &resolve), Ok(Some(Literal::False))) {
                    return Err(self.err(
                        expr.location(),
                        format!("indexed result violates where {w}"),
                        "incompatible input length",
                        "check the producer's ensures clause and the consumer's precondition",
                    ));
                }
            }
        }
        if ensures.is_empty() || !matches!(self.expr_ty(expr), Some(Ty::Array(..))) {
            return Ok(());
        }
        for predicate in ensures {
            let ExprKind::Equality(eq) = predicate.kind() else {
                continue;
            };
            if eq.op != EqualityOp::Equal {
                continue;
            }
            let result = |e: &Expr| {
                length_of(e)
                    .and_then(Expr::as_ident)
                    .is_some_and(|i| i.lexeme == "result")
            };
            let rhs = if result(&eq.left) {
                &eq.right
            } else if result(&eq.right) {
                &eq.left
            } else {
                continue;
            };
            let Ok(Some(Literal::Int(n))) = reduce(rhs, &resolve) else {
                continue;
            };
            let Ok(n) = usize::try_from(n) else { continue };
            if let Some(Some(expected)) = self
                .solver
                .len_checks
                .get(&expr.id())
                .and_then(|d| d.first())
                && *expected != n
            {
                return Err(self.err(
                    expr.location(),
                    format!("indexed result has length {n}, expected {expected}"),
                    "incompatible output length",
                    "check the expected size against the producer's ensures clause",
                ));
            }
            self.result_lengths.insert(expr.id(), n);
            break;
        }
        Ok(())
    }
}
