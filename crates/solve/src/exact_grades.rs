//! Phase-one exact-use checking for explicit local annotations.
//!
//! This is deliberately a small pure-local checker, not a type system for
//! generalized modalities. It counts direct uses of parameters annotated
//! with `#[grade(name, "lo..hi")]`: sequential composition adds, branches
//! join, a variable occurrence is one use (dereliction), constructor and
//! literal match patterns inspect once, `_` inspects zero times, and a
//! closure bound and invoked locally multiplies its captured demand by its
//! invocation count. Constructs whose execution multiplicity this pass
//! cannot represent are rejected as unsupported rather than guessed.

use crate::{FxHashMap, components::DecId};
use miette::NamedSource;
use parse::{
    Access, Expr, ExprKind, FStringPart, Item, ItemKind, Literal, Stmt, StmtKind,
    components::{Pat, PatKind},
    walk_stmts,
};
use shared::{Located, Location};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum Count {
    N(u64),
    Inf,
}

impl Count {
    fn zero() -> Self {
        Self::N(0)
    }
    fn one() -> Self {
        Self::N(1)
    }
    fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Inf, _) | (_, Self::Inf) => Self::Inf,
            (Self::N(a), Self::N(b)) => Self::N(a.saturating_add(b)),
        }
    }
    fn join(self, other: Self) -> Self {
        match (self, other) {
            (Self::Inf, _) | (_, Self::Inf) => Self::Inf,
            (Self::N(a), Self::N(b)) => Self::N(a.max(b)),
        }
    }
    fn text(self) -> String {
        match self {
            Self::Inf => "∞".into(),
            Self::N(n) => n.to_string(),
        }
    }
}

#[derive(Clone, Debug)]
struct Uses(FxHashMap<DecId, Count>);

impl Uses {
    fn empty() -> Self {
        Self(FxHashMap::default())
    }
    fn one(dec: DecId) -> Self {
        let mut out = Self::empty();
        out.0.insert(dec, Count::one());
        out
    }
    fn add(&mut self, other: Self) {
        for (dec, count) in other.0 {
            let next = self
                .0
                .get(&dec)
                .copied()
                .unwrap_or(Count::zero())
                .add(count);
            self.0.insert(dec, next);
        }
    }
    fn join(&mut self, other: Self) {
        for (dec, count) in other.0 {
            let next = self
                .0
                .get(&dec)
                .copied()
                .unwrap_or(Count::zero())
                .join(count);
            self.0.insert(dec, next);
        }
    }
    fn get(&self, dec: DecId) -> Count {
        self.0.get(&dec).copied().unwrap_or(Count::zero())
    }
    fn is_empty(&self) -> bool {
        self.0.values().all(|c| *c == Count::zero())
    }
}

#[derive(Clone, Debug)]
struct Budget {
    lo: Count,
    hi: Count,
    text: String,
}

impl Budget {
    fn contains(&self, observed: Count) -> bool {
        let lower = match (self.lo, observed) {
            (Count::N(lo), Count::N(observed)) => lo <= observed,
            (Count::Inf, Count::Inf) => true,
            (Count::Inf, Count::N(_)) => false,
            (Count::N(_), Count::Inf) => true,
        };
        let upper = match (self.hi, observed) {
            (Count::Inf, _) => true,
            (_, Count::Inf) => false,
            (Count::N(hi), Count::N(observed)) => observed <= hi,
        };
        lower && upper
    }
}

fn parse_budget(text: &str) -> Option<Budget> {
    let atom = |a: &str| {
        if a == "∞" {
            Some(Count::Inf)
        } else {
            a.parse::<u64>().ok().map(Count::N)
        }
    };
    if let Some(n) = atom(text) {
        return Some(Budget {
            lo: n,
            hi: n,
            text: text.to_string(),
        });
    }
    let (lo, hi) = text.split_once("..")?;
    Some(Budget {
        lo: atom(lo)?,
        hi: atom(hi)?,
        text: text.to_string(),
    })
}

struct ExactItems<'a> {
    solver: &'a crate::Solver,
    errors: Vec<crate::Error>,
}

impl<'a> parse::Visitor for ExactItems<'a> {
    fn item(&mut self, item: &Item) {
        let ItemKind::Function(function) = item.kind() else {
            return;
        };
        let Some(attr) = item.attrs().iter().find(|a| a.name.lexeme == "grade") else {
            return;
        };
        self.check_function(function, attr, item.attrs());
    }
}

impl<'a> ExactItems<'a> {
    fn src(&self, at: Location) -> NamedSource<Arc<str>> {
        self.solver.src(at)
    }

    fn check_function(
        &mut self,
        function: &parse::item::Function,
        attr: &parse::Attribute,
        _attrs: &[parse::Attribute],
    ) {
        let mut specs = Vec::new();
        for pair in attr.args.chunks_exact(2) {
            let Some(budget) = parse_budget(&pair[1]) else {
                continue;
            };
            let Some(binding) = function.parameters.iter().find(|b| {
                b.left.as_ident().is_some_and(|i| {
                    i.lexeme
                        .split_once('·')
                        .map_or(i.lexeme.as_str(), |(plain, _)| plain)
                        == pair[0]
                })
            }) else {
                continue;
            };
            let Some(ident) = binding.left.as_ident() else {
                continue;
            };
            let Some(dec) = self.solver.node_decs.get(&ident.id).copied() else {
                continue;
            };
            specs.push((pair[0].clone(), ident.location, dec, budget));
        }
        if specs.is_empty() {
            return;
        }
        let tracked = specs.iter().map(|(_, _, dec, _)| *dec).collect();
        let mut analyzer = Analyzer {
            solver: self.solver,
            tracked,
            closures: FxHashMap::default(),
            unsupported: None,
        };
        let uses = analyzer.expr(&function.body);
        if let Some((at, construct, why)) = analyzer.unsupported {
            self.errors.push(
                crate::errors::ExactUseUnsupported {
                    src: self.src(at),
                    at: at.into(),
                    construct,
                    why,
                }
                .into(),
            );
            return;
        }
        for (name, at, dec, budget) in specs {
            let observed = uses.get(dec);
            if !budget.contains(observed) {
                self.errors.push(
                    crate::errors::ExactUseMismatch {
                        src: self.src(at),
                        at: at.into(),
                        name,
                        budget: budget.text,
                        observed: observed.text(),
                    }
                    .into(),
                );
            }
        }
    }
}

struct Analyzer<'a> {
    solver: &'a crate::Solver,
    tracked: std::collections::HashSet<DecId>,
    closures: FxHashMap<DecId, Uses>,
    unsupported: Option<(Location, String, String)>,
}

impl<'a> Analyzer<'a> {
    fn dec_of(&self, ident: &parse::Ident) -> Option<DecId> {
        self.solver.node_decs.get(&ident.id).copied()
    }

    fn unsupported(&mut self, at: Location, construct: &str, why: &str) -> Uses {
        if self.unsupported.is_none() {
            self.unsupported = Some((at, construct.to_string(), why.to_string()));
        }
        Uses::empty()
    }

    fn ident_use(&mut self, ident: &parse::Ident) -> Uses {
        let Some(dec) = self.dec_of(ident) else {
            return Uses::empty();
        };
        if self.tracked.contains(&dec) {
            Uses::one(dec)
        } else if let Some(captures) = self.closures.get(&dec) {
            // A closure value read outside call position escapes this local
            // checker. Empty captures are harmless; captured graded demand is not.
            if captures.is_empty() {
                Uses::empty()
            } else {
                self.unsupported(
                    ident.location,
                    "an escaping closure",
                    "a closure capturing a graded parameter may only be invoked directly in this function; returning, storing, or passing it needs the boxed-type machinery of a later grade phase",
                )
            }
        } else {
            Uses::empty()
        }
    }

    fn closure_captures(&mut self, closure: &parse::Closure) -> Uses {
        // The body's own formals are not tracked decs, so the result is
        // exactly the outer annotated demand per invocation. Nested local
        // closures use the same direct-call environment.
        self.expr(&closure.body)
    }

    fn pat_inspects(pat: &Pat) -> bool {
        match pat.kind() {
            PatKind::Ident(ident) => ident.lexeme != "_",
            PatKind::Tuple(pats) | PatKind::Or(pats) => pats.iter().any(Self::pat_inspects),
            PatKind::TupleVariant(_, pats) => true || pats.iter().any(Self::pat_inspects),
            PatKind::Struct(..) | PatKind::Variant(_) | PatKind::Literal(_) => true,
            PatKind::NullBind(inner) => Self::pat_inspects(inner),
            PatKind::Poison(_) => false,
        }
    }

    fn expr(&mut self, expr: &Expr) -> Uses {
        use ExprKind::*;
        if self.unsupported.is_some() {
            return Uses::empty();
        }
        match expr.kind() {
            Ident(ident) => self.ident_use(ident),
            Literal(literal) => self.literal(literal),
            Grouping(grouping) => self.expr(&grouping.inner),
            Unary(unary) => self.expr(&unary.right),
            Evaluation(evaluation) => {
                let mut out = self.expr(&evaluation.left);
                out.add(self.expr(&evaluation.right));
                out
            }
            Equality(equality) => {
                let mut out = self.expr(&equality.left);
                out.add(self.expr(&equality.right));
                out
            }
            In(i) => {
                let mut out = self.expr(&i.left);
                out.add(self.expr(&i.right));
                out
            }
            Is(i) => self.expr(&i.left),
            Logical(logical) => {
                // The left always runs; the right is an alternative future
                // guarded by it. Since absent is zero, this is addition in
                // the common case but still uses the branch combinator for right.
                let mut out = self.expr(&logical.left);
                let mut right_zero = Uses::empty();
                right_zero.join(self.expr(&logical.right));
                out.add(right_zero);
                out
            }
            Coalescence(coalescence) => {
                let mut out = self.expr(&coalescence.left);
                out.join(self.expr(&coalescence.right));
                out
            }
            Range(range) => {
                let mut out = self.expr(&range.start);
                out.add(self.expr(&range.end));
                out
            }
            FString(fstring) => {
                let mut out = Uses::empty();
                for part in &fstring.parts {
                    if let FStringPart::Expr(part) = part {
                        out.add(self.expr(part));
                    }
                }
                out
            }
            Access(access) => self.access(access),
            Call(call) => self.call(call),
            Block(block) => self.block(block),
            If(i) => self.if_expr(i),
            Match(mat) => self.match_expr(mat),
            Closure(closure) => {
                let captures = self.closure_captures(closure);
                if captures.is_empty() {
                    Uses::empty()
                } else {
                    self.unsupported(
                        expr.location(),
                        "an unbound closure",
                        "a capturing closure must be bound to a local name and invoked there, or invoked immediately; otherwise this phase cannot know its reuse grade",
                    )
                }
            }
            Collect(collect) => self.expr(&collect.value),
            Unwrap(unwrap) => self.expr(&unwrap.expr),
            Propagate(propagate) => self.expr(&propagate.expr),
            Return(ret) => ret
                .value
                .as_ref()
                .map(|value| self.expr(value))
                .unwrap_or_else(Uses::empty),
            Raise(raise) => self.expr(&raise.value),
            Atom(atom) => {
                let mut out = Uses::empty();
                for value in atom.payload.values() {
                    out.add(self.expr(value));
                }
                out
            }
            Break(_) | Continue(_) | Loop(_) | For(_) | While(_) | Absolve(_) => self.unsupported(
                expr.location(),
                "looping or control-transferring code",
                "phase one covers pure local functions; iteration and resumable control flow need execution multiplicities this checker does not yet represent",
            ),
            Poison(_) => Uses::empty(),
        }
    }

    fn literal(&mut self, literal: &Literal) -> Uses {
        let mut out = Uses::empty();
        match literal {
            Literal::Array(exprs) | Literal::Tuple(exprs) => {
                for expr in exprs {
                    out.add(self.expr(expr));
                }
            }
            Literal::Record(fields) => {
                for (_, value) in fields {
                    out.add(self.expr(value));
                }
            }
            Literal::Struct(struc) => {
                out.add(self.expr(&struc.name));
                for (_, value) in &struc.fields {
                    out.add(self.expr(value));
                }
                if let Some(base) = &struc.base {
                    out.add(self.expr(base));
                }
            }
            _ => {}
        }
        out
    }

    fn access(&mut self, access: &Access) -> Uses {
        match access {
            Access::Identity { .. } | Access::DoubleColon { .. } => Uses::empty(),
            Access::Dot { left, .. } => self.expr(left),
            Access::Square { left, key, .. } => {
                let mut out = self.expr(left);
                out.add(self.expr(key));
                out
            }
        }
    }

    fn call(&mut self, call: &parse::Call) -> Uses {
        let mut out = match call.left.kind() {
            ExprKind::Closure(closure) => self.closure_captures(closure),
            ExprKind::Ident(ident) => {
                if let Some(dec) = self.dec_of(ident)
                    && let Some(captures) = self.closures.get(&dec).cloned()
                {
                    captures
                } else {
                    self.expr(&call.left)
                }
            }
            _ => self.expr(&call.left),
        };
        for argument in &call.arguments {
            out.add(self.expr(&argument.value));
        }
        out
    }

    fn if_expr(&mut self, i: &parse::If) -> Uses {
        if i.binding.is_some() {
            return self.unsupported(
                i.condition.location(),
                "`if let`",
                "phase one implements constructor consumption for `match` but not the optional binding form yet",
            );
        }
        let mut out = self.expr(&i.condition);
        let mut branches = self.expr(&i.main_body);
        if let Some(else_expr) = &i.else_expr {
            branches.join(self.expr(else_expr));
        }
        out.add(branches);
        out
    }

    fn match_expr(&mut self, mat: &parse::Match) -> Uses {
        // A bare annotated scrutinee is charged by the pattern semantics:
        // `_` consumes nothing, constructor/literal inspection consumes one,
        // and an identifier binding is charged when the bound value is used.
        // A computed scrutinee has already charged its inputs normally.
        let bare_dec = mat
            .identity
            .as_ident()
            .and_then(|ident| self.dec_of(ident))
            .filter(|dec| self.tracked.contains(dec));
        let mut out = if bare_dec.is_some() {
            Uses::empty()
        } else {
            self.expr(&mat.identity)
        };
        let mut arms = Uses::empty();
        for case in &mat.cases {
            let mut arm = Uses::empty();
            if let Some(dec) = bare_dec
                && Self::pat_inspects(case.pat())
            {
                arm.add(Uses::one(dec));
            }
            if let Some(guard) = case.guard() {
                arm.add(self.expr(guard));
            }
            arm.add(self.expr(case.body()));
            arms.join(arm);
        }
        out.add(arms);
        out
    }

    fn block(&mut self, block: &parse::Block) -> Uses {
        let mut out = Uses::empty();
        let old_closures = self.closures.clone();
        for stmt in &block.body {
            out.add(self.stmt(stmt));
            if self.unsupported.is_some() {
                break;
            }
        }
        if self.unsupported.is_none()
            && let Some(yielded) = &block.yielded_expr
        {
            out.add(self.expr(yielded));
        }
        self.closures = old_closures;
        out
    }

    fn stmt(&mut self, stmt: &Stmt) -> Uses {
        match stmt.kind() {
            StmtKind::Let(l) => {
                if l.else_branch.is_some() {
                    return self.unsupported(
                        stmt.location(),
                        "`let … else`",
                        "its else edge is a branch this small checker does not yet join",
                    );
                }
                if let ExprKind::Closure(closure) = l.right.kind()
                    && let Some(ident) = l.left.as_ident()
                    && let Some(dec) = self.dec_of(ident)
                {
                    let captures = self.closure_captures(closure);
                    self.closures.insert(dec, captures);
                    Uses::empty()
                } else {
                    self.expr(&l.right)
                }
            }
            StmtKind::Expr(expr) => self.expr(expr),
            StmtKind::Assignment(_) => self.unsupported(
                stmt.location(),
                "assignment",
                "phase one covers pure local functions; mutation belongs to the later places integration",
            ),
            StmtKind::Item(_) | StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {
                Uses::empty()
            }
        }
    }
}

/// Run the phase-one checker after ordinary name resolution. The first
/// diagnostic is returned, matching the solver's existing error-oriented API.
pub(crate) fn check(solver: &crate::Solver, asts: &[&parse::Ast]) -> crate::Result<()> {
    let mut items = ExactItems {
        solver,
        errors: Vec::new(),
    };
    for ast in asts {
        walk_stmts(ast.stmts(), &mut items);
    }
    if let Some(error) = items.errors.into_iter().next() {
        Err(error)
    } else {
        Ok(())
    }
}
