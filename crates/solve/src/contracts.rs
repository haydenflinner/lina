//! Rattle/AnTT-inspired contract ladder (`@never_panics`, `@total`) and
//! type-level `where` refinement propagation.
//!
//! Callee bodies stay **opaque by default** during discharge: checking whether
//! a caller satisfies `@never_panics` or `@total` only reads each callee's
//! declared [`FnContract`] (plus `wheres`/`ensures` signatures), never the
//! callee's body. That keeps discharge strictly polynomial, non-backtracking,
//! and preserves Capillary early cutoff when a callee's body changes without
//! altering its contract.
// r[impl lina.blood3.refinements]
// r[impl lina.contracts.ladder]

use crate::{FxHashMap, FxHashSet, Result, Solver, components::DecId, errors::ContractViolation};
use parse::{
    Ast, Expr, ExprKind, Function, Item, ItemKind, Stmt, StmtKind,
    components::Binding,
    expr::{Access, Equality, Evaluation, Logical, Unary},
};
use shared::{Located, Location};

/// Declared contract ladder flags on a function item.
/// `@total` strictly implies `@never_panics` and termination.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FnContract {
    pub never_panics: bool,
    pub total: bool,
    pub no_alloc: bool,
}

impl FnContract {
    pub fn is_empty(self) -> bool {
        !self.never_panics && !self.total && !self.no_alloc
    }

    pub fn requires_no_panic(self) -> bool {
        self.never_panics || self.total
    }
}

/// Replace bare `it` references in a type-level refinement predicate with `target`.
/// Used when lifting parameter-level `x: int where 1 <= it <= 65535` into the
/// function's `where` clause so callers and the solver see `1 <= x <= 65535`.
pub(crate) fn subst_it(expr: &Expr, target: &str) -> Expr {
    let loc = expr.location();
    match expr.kind() {
        ExprKind::Ident(id) if id.lexeme == "it" => Expr::new(
            ExprKind::Ident(parse::Ident::new(target.to_string(), id.location)),
            loc,
        ),
        ExprKind::Grouping(g) => Expr::new(
            ExprKind::Grouping(parse::Grouping {
                inner: subst_it(&g.inner, target),
            }),
            loc,
        ),
        ExprKind::Unary(u) => Expr::new(
            ExprKind::Unary(Unary {
                op: u.op,
                right: subst_it(&u.right, target),
            }),
            loc,
        ),
        ExprKind::Equality(eq) => Expr::new(
            ExprKind::Equality(Equality {
                left: subst_it(&eq.left, target),
                op: eq.op,
                right: subst_it(&eq.right, target),
            }),
            loc,
        ),
        ExprKind::Logical(l) => Expr::new(
            ExprKind::Logical(Logical {
                left: subst_it(&l.left, target),
                op: l.op,
                right: subst_it(&l.right, target),
            }),
            loc,
        ),
        ExprKind::Evaluation(ev) => Expr::new(
            ExprKind::Evaluation(Evaluation {
                left: subst_it(&ev.left, target),
                op: ev.op,
                right: subst_it(&ev.right, target),
            }),
            loc,
        ),
        ExprKind::Access(Access::Dot { left, right, kind }) => Expr::new(
            ExprKind::Access(Access::Dot {
                left: subst_it(left, target),
                right: right.clone(),
                kind: *kind,
            }),
            loc,
        ),
        ExprKind::Call(c) => {
            let mut call = c.clone();
            call.left = subst_it(&c.left, target);
            for arg in &mut call.arguments {
                arg.value = subst_it(&arg.value, target);
            }
            Expr::new(ExprKind::Call(call), loc)
        }
        _ => expr.clone(),
    }
}

/// Collect parameter-level refinement predicates (`x: T where ...`) rewritten to
/// reference the parameter name instead of `it`.
pub(crate) fn lift_param_wheres(parameters: &[Binding]) -> Vec<Expr> {
    let mut out = Vec::new();
    for b in parameters {
        if b.wheres.is_empty() {
            continue;
        }
        if let Some(ident) = b.left.as_ident() {
            for pred in &b.wheres {
                out.push(subst_it(pred, &ident.lexeme));
            }
        }
    }
    out
}

/// Extract declared `@never_panics` / `@total` contract flags from item attributes.
pub(crate) fn contract_of_attrs(attrs: &[parse::item::Attribute]) -> FnContract {
    let total = attrs.iter().any(|a| a.name.lexeme == "total");
    let never_panics = total || attrs.iter().any(|a| a.name.lexeme == "never_panics");
    let no_alloc = parse::no_alloc::has_no_alloc_attr(attrs);
    FnContract {
        never_panics,
        total,
        no_alloc,
    }
}

/// Verify `@never_panics` and `@total` contracts across all ASTs using strictly
/// opaque callee contracts (never inspecting callee bodies).
// r[impl lina.contracts.ladder]
pub(crate) fn check(solver: &mut Solver, asts: &[&Ast]) -> Result<()> {
    if solver.fn_contracts.is_empty() {
        return Ok(());
    }
    let mut dec_by_site: FxHashMap<(usize, usize), DecId> = FxHashMap::default();
    for (id, dec) in solver.decs.iter() {
        if matches!(dec.kind, crate::components::DecKind::Item { .. }) {
            dec_by_site
                .entry((dec.location.file_id, dec.location.span.start))
                .or_insert(id);
        }
    }

    // Build opaque call graph only for `@total` cycle detection.
    let mut total_edges: FxHashMap<DecId, Vec<DecId>> = FxHashMap::default();
    let mut total_sites: FxHashMap<DecId, (String, Location)> = FxHashMap::default();

    for ast in asts {
        for stmt in ast.stmts() {
            check_stmt(
                solver,
                stmt,
                &dec_by_site,
                &mut total_edges,
                &mut total_sites,
            )?;
        }
    }

    // Polynomial cycle detection over `@total` functions (iterative DFS, O(V + E)).
    let total_nodes: Vec<DecId> = total_sites.keys().copied().collect();
    for start in total_nodes {
        let mut stack: Vec<DecId> = total_edges.get(&start).cloned().unwrap_or_default();
        let mut seen: FxHashSet<DecId> = FxHashSet::default();
        while let Some(node) = stack.pop() {
            if node == start {
                let (name, at) = &total_sites[&start];
                return Err(ContractViolation {
                    src: solver.src(*at),
                    at: (*at).into(),
                    contract: "@total".into(),
                    fn_name: name.clone(),
                    reason: "function participates in a recursive cycle without a terminating measure".into(),
                    help: "remove the recursion or drop `@total` (use `@never_panics` if it only guarantees panic-freedom)".into(),
                }
                .into());
            }
            if seen.insert(node)
                && let Some(nexts) = total_edges.get(&node)
            {
                stack.extend(nexts.iter().copied());
            }
        }
    }

    Ok(())
}

fn check_stmt(
    solver: &Solver,
    stmt: &Stmt,
    dec_by_site: &FxHashMap<(usize, usize), DecId>,
    total_edges: &mut FxHashMap<DecId, Vec<DecId>>,
    total_sites: &mut FxHashMap<DecId, (String, Location)>,
) -> Result<()> {
    if let StmtKind::Item(item) = stmt.kind() {
        check_item(solver, item, dec_by_site, total_edges, total_sites)?;
    }
    Ok(())
}

fn check_item(
    solver: &Solver,
    item: &Item,
    dec_by_site: &FxHashMap<(usize, usize), DecId>,
    total_edges: &mut FxHashMap<DecId, Vec<DecId>>,
    total_sites: &mut FxHashMap<DecId, (String, Location)>,
) -> Result<()> {
    match item.kind() {
        ItemKind::Function(f) => {
            let key = (f.name.location.file_id, f.name.location.span.start);
            if let Some(&dec) = dec_by_site.get(&key)
                && let Some(&contract) = solver.fn_contracts.get(&dec)
                && contract.requires_no_panic()
            {
                if contract.total {
                    total_sites.insert(dec, (f.name.lexeme.clone(), f.name.location));
                }
                check_fn_body(solver, dec, f, contract, total_edges)?;
            }
        }
        ItemKind::Impl(imp) => {
            for member in &imp.items {
                check_item(solver, member, dec_by_site, total_edges, total_sites)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_fn_body(
    solver: &Solver,
    fn_dec: DecId,
    f: &Function,
    contract: FnContract,
    total_edges: &mut FxHashMap<DecId, Vec<DecId>>,
) -> Result<()> {
    let mut ctx = BodyCheck {
        solver,
        fn_dec,
        fn_name: &f.name.lexeme,
        contract,
        edges: Vec::new(),
    };
    ctx.expr(&f.body)?;
    if contract.total {
        total_edges.insert(fn_dec, ctx.edges);
    }
    Ok(())
}

fn is_total_native_method(name: &str) -> bool {
    matches!(
        name,
        "len"
            | "is_empty"
            | "min"
            | "max"
            | "abs"
            | "floor"
            | "ceil"
            | "round"
            | "trunc"
            | "signum"
            | "to_float"
            | "to_int"
            | "to_str"
            | "contains"
            | "starts_with"
            | "ends_with"
            | "trim"
            | "to_lower"
            | "to_upper"
            | "is_nan"
            | "is_infinite"
            | "is_finite"
    )
}

struct BodyCheck<'a> {
    solver: &'a Solver,
    fn_dec: DecId,
    fn_name: &'a str,
    contract: FnContract,
    edges: Vec<DecId>,
}

impl<'a> BodyCheck<'a> {
    fn fail(&self, at: Location, reason: impl Into<String>, help: impl Into<String>) -> Result<()> {
        let tag = if self.contract.total {
            "@total"
        } else {
            "@never_panics"
        };
        Err(ContractViolation {
            src: self.solver.src(at),
            at: at.into(),
            contract: tag.into(),
            fn_name: self.fn_name.to_string(),
            reason: reason.into(),
            help: help.into(),
        }
        .into())
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt.kind() {
            StmtKind::Expr(e) => self.expr(e),
            StmtKind::Let(l) => {
                self.expr(&l.right)?;
                if let Some(el) = &l.else_branch {
                    self.expr(el)?;
                }
                Ok(())
            }
            StmtKind::Assignment(a) => {
                self.expr(&a.left)?;
                self.expr(&a.right)
            }
            _ => Ok(()),
        }
    }

    fn expr(&mut self, expr: &Expr) -> Result<()> {
        match expr.kind() {
            ExprKind::Unwrap(u) if self.contract.requires_no_panic() => {
                // `expr!` panics when `null` or `Raised` unless already narrowed away
                // by `narrow_paths.rs` (`self.solver.rewrites` holds the passthrough).
                if !self.solver.rewrites.contains_key(&expr.id()) {
                    return self.fail(
                        expr.location(),
                        "unwrapping with `!` may panic at runtime",
                        "propagate with `?`, handle with `??` / `match`, or prove non-null before `!`",
                    );
                }
                self.expr(&u.expr)
            }
            ExprKind::Loop(_) if self.contract.total => self.fail(
                expr.location(),
                "unbounded `loop` is not allowed in a `@total` function",
                "use a bounded `for` loop or remove `@total`",
            ),
            ExprKind::While(_) if self.contract.total => self.fail(
                expr.location(),
                "`while` loop termination is not statically provable for `@total`",
                "replace with a bounded `for` loop over a finite range/collection or remove `@total`",
            ),
            ExprKind::Call(call) => {
                self.expr(&call.left)?;
                for arg in &call.arguments {
                    self.expr(&arg.value)?;
                }
                // Check explicit panic/todo/unimplemented calls.
                if let Some(id) = call.left.as_ident()
                    && matches!(id.lexeme.as_str(), "panic" | "todo" | "unimplemented")
                    && self.contract.requires_no_panic()
                {
                    return self.fail(
                        expr.location(),
                        format!("calling `{}` may panic", id.lexeme),
                        "return a `Result` (`T!`) with `raise` instead of panicking",
                    );
                }
                // Opaque-by-default callee contract check: inspect only the callee's
                // declared `FnContract`, never its body!
                if let Some(&callee_dec) = self.solver.node_decs.get(&call.left.id())
                    && matches!(
                        self.solver.decs.get(callee_dec).map(|d| &d.kind),
                        Some(crate::components::DecKind::Item { .. })
                    )
                {
                    let callee_name = self.solver.decs[callee_dec].name.clone();
                    let callee_contract = self
                        .solver
                        .fn_contracts
                        .get(&callee_dec)
                        .copied()
                        .unwrap_or_else(|| {
                            if self.solver.dec_to_native.contains_key(&callee_dec)
                                && is_total_native_method(&callee_name)
                            {
                                FnContract {
                                    never_panics: true,
                                    total: true,
                                    no_alloc: false,
                                }
                            } else {
                                FnContract::default()
                            }
                        });
                    if self.contract.total {
                        if callee_dec == self.fn_dec {
                            self.edges.push(callee_dec);
                        } else if !callee_contract.total {
                            return self.fail(
                                expr.location(),
                                format!(
                                    "callee `{callee_name}` is not declared `@total` (callee bodies are opaque)"
                                ),
                                format!(
                                    "mark `{callee_name}` as `@total` or remove `@total` from `{}`",
                                    self.fn_name
                                ),
                            );
                        } else {
                            self.edges.push(callee_dec);
                        }
                    } else if self.contract.never_panics
                        && callee_dec != self.fn_dec
                        && !callee_contract.requires_no_panic()
                    {
                        return self.fail(
                            expr.location(),
                            format!(
                                "callee `{callee_name}` is not declared `@never_panics` or `@total` (callee bodies are opaque)"
                            ),
                            format!(
                                "mark `{callee_name}` as `@never_panics` or remove `@never_panics` from `{}`",
                                self.fn_name
                            ),
                        );
                    }
                }
                Ok(())
            }
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.stmt(s)?;
                }
                if let Some(tail) = &b.yielded_expr {
                    self.expr(tail)?;
                }
                Ok(())
            }
            ExprKind::If(i) => {
                self.expr(&i.condition)?;
                self.expr(&i.main_body)?;
                if let Some(el) = &i.else_expr {
                    self.expr(el)?;
                }
                Ok(())
            }
            ExprKind::For(fo) => {
                self.expr(&fo.iterator)?;
                self.expr(&fo.body)
            }
            ExprKind::Match(m) => {
                self.expr(&m.identity)?;
                for case in &m.cases {
                    if let Some(g) = case.guard() {
                        self.expr(g)?;
                    }
                    self.expr(case.body())?;
                }
                Ok(())
            }
            ExprKind::Grouping(g) => self.expr(&g.inner),
            ExprKind::Unary(u) => self.expr(&u.right),
            ExprKind::Evaluation(e) => {
                self.expr(&e.left)?;
                self.expr(&e.right)
            }
            ExprKind::Equality(e) => {
                self.expr(&e.left)?;
                self.expr(&e.right)
            }
            ExprKind::Logical(l) => {
                self.expr(&l.left)?;
                self.expr(&l.right)
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.expr(v)?;
                }
                Ok(())
            }
            ExprKind::Raise(r) => self.expr(&r.value),
            ExprKind::Access(Access::Dot { left, .. }) => self.expr(left),
            ExprKind::Access(Access::Square { left, key, .. }) => {
                self.expr(left)?;
                self.expr(key)
            }
            ExprKind::Closure(_) => Ok(()),
            _ => Ok(()),
        }
    }
}
