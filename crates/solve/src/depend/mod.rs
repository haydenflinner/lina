//! Dependent elaboration pass for standalone Lina.
//!
//! Built on the shared stratified NbE + bidirectional kernel in [`core`], this pass tracks pure
//! terminating value indices across three language-level domains without altering ordinary type
//! inference, `Ty`, `Prepared`, `LINAEAV1` stdlib images, or Capillary cache keys:
//!
//! 1. **Shape-indexed tensors** ([`shape`]): infers concrete and symbolic shapes through `matmul`,
//!    `dot`, `cat`, `stack`, `t`, `reshape`, broadcasts, reductions, and `where` shape contracts.
//! 2. **Zero-copy external schema views** ([`view`]): validates unchanged, unannotated structs
//!    against external schemas across `"capnp_rel"` and `"arrow_col"`, tracks borrowing provenance,
//!    and checks view accessors while keeping dynamic wire bytes explicitly fallible.
//! 3. **Relational output schemas** ([`rel`]): infers closed output schemas for `query rel` across
//!    both `DataFrame` and `Sqlite`, checking static identifiers, finite enum allowlists, and
//!    source column types while preserving parameter binding and mandatory `Scoped.scope`.
//!
//! Runtime-only dimensions, layouts, schemas, and column choices carry [`Evidence::Dynamic`] and
//! continue to require runtime validation; static evidence is never fabricated.

pub mod core;
pub mod dsu;
pub(crate) mod rel;
pub(crate) mod shape;
pub(crate) mod view;

pub(crate) use rel::infer_rel_output_schema;

use parse::{
    Access, Ast, Call, Expr, ExprKind, Function, Ident, Item, ItemKind, Literal, Stmt, StmtKind,
    components::{Pat, PatKind},
    expr::{EqualityOp, EvaluationOp, LogicalOp, UnaryOp},
};
use shared::{Located, Location, Ty};

use crate::{
    Error, FxHashMap, Result, Solver,
    components::{AdtId, DecId, DecKind, TyExt},
    errors::DependentError,
};

use self::core::{
    ElabCtx, EvalBudget, EvalLimits, Evidence, Neutral, PureBinaryOp, PureUnaryOp, Val,
    eval_binary,
};
use self::rel::{RelColKind, RelPredicateInfo, RelQueryPlan, RelSchema, SqlTableState};
use self::shape::ShapeEv;
use self::view::{ZcField, ZcFieldKind, ZcLayoutKind, ZcSchemaInfo, ZcViewInfo};

/// Compile-time cost telemetry for dependent elaboration.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DependStats {
    pub bindings_tracked: usize,
    pub calls_elaborated: usize,
    pub norm_steps: usize,
    pub constraints_proved: usize,
    pub constraints_deferred: usize,
    pub elapsed_us: u64,
}

/// Unified tracked dependent metadata carried per binding/expression.
#[derive(Clone, Debug)]
enum Tracked {
    Int(Evidence<Val>),
    Sym(Evidence<Vec<String>>),
    Shape(ShapeEv),
    ZcSchema(Evidence<ZcSchemaInfo>),
    ZcBytes(ZcViewInfo),
    ZcView(ZcViewInfo),
    RelSource {
        table_name: Evidence<String>,
        schema: Evidence<RelSchema>,
    },
    RelScoped {
        table_name: Evidence<String>,
        schema: Evidence<RelSchema>,
        scope: RelPredicateInfo,
    },
    RelPred(RelPredicateInfo),
    RelOutput(RelSchema),
}

/// Entry point called from `Solver::solve_all` after `upgrade::check`.
pub(crate) fn check(solver: &mut Solver, asts: &[&Ast]) -> Result<()> {
    #[cfg(not(target_arch = "wasm32"))]
    let start = std::time::Instant::now();

    let mut stats = DependStats::default();
    let mut pass = DependPass {
        solver,
        ctx: ElabCtx::new(EvalLimits::default()),
        decs: FxHashMap::default(),
        nodes: FxHashMap::default(),
        sql_tables: SqlTableState::default(),
        fn_params: FxHashMap::default(),
        mutated_decs: Vec::new(),
        stats: &mut stats,
    };

    for ast in asts {
        pass.index_fn_params(ast);
    }
    for ast in asts {
        pass.check_ast(ast)?;
    }

    #[cfg(not(target_arch = "wasm32"))]
    {
        stats.elapsed_us = start.elapsed().as_micros() as u64;
    }
    solver.depend_stats = stats;
    Ok(())
}

struct DependPass<'a> {
    solver: &'a Solver,
    ctx: ElabCtx,
    decs: FxHashMap<DecId, Tracked>,
    nodes: FxHashMap<parse::NodeId, Tracked>,
    /// Scoped, alias-aware static SQLite table schema tracker.
    sql_tables: SqlTableState,
    /// Declared parameter names per function dec, for positional `where` matching.
    fn_params: FxHashMap<DecId, Vec<String>>,
    /// Append-only log of bindings invalidated by assignment so nested blocks/branches propagate
    /// outer mutations on exit without leaking mutations across sibling branches.
    mutated_decs: Vec<DecId>,
    stats: &'a mut DependStats,
}

impl<'a> DependPass<'a> {
    fn index_fn_params(&mut self, ast: &Ast) {
        for stmt in ast.stmts() {
            if let StmtKind::Item(item) = stmt.kind() {
                self.index_item_params(item);
            }
        }
    }

    fn index_item_params(&mut self, item: &Item) {
        match item.kind() {
            ItemKind::Function(func) => {
                let dec = self
                    .solver
                    .node_decs
                    .get(&item.id())
                    .or_else(|| self.solver.node_decs.get(&func.name.id))
                    .copied();
                if let Some(dec) = dec {
                    let names = func
                        .parameters
                        .iter()
                        .map(|p| p.left.as_ident().map(|i| i.lexeme.clone()).unwrap_or_default())
                        .collect();
                    self.fn_params.insert(dec, names);
                }
            }
            ItemKind::Impl(imp) => {
                for sub in &imp.items {
                    self.index_item_params(sub);
                }
            }
            _ => {}
        }
    }

    fn dec_of_expr(&self, expr: &Expr) -> Option<DecId> {
        if let Some(&d) = self.solver.node_decs.get(&expr.id()) {
            return Some(d);
        }
        if let Some(ident) = expr.as_ident() {
            return self.solver.node_decs.get(&ident.id).copied();
        }
        None
    }

    fn expr_ty(&self, expr: &Expr) -> Option<Ty> {
        let raw = self
            .solver
            .node_ty(expr.id())
            .or_else(|| expr.as_ident().and_then(|id| self.solver.node_ty(id.id)))
            .or_else(|| {
                let dec = self.dec_of_expr(expr)?;
                Some(Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver))
            })?;
        Some(match raw.ungraded() {
            Ty::Result(r) => r.ungraded().clone(),
            Ty::Option(o) => o.ungraded().clone(),
            other => other.clone(),
        })
    }
    fn err(&self, loc: Location, msg: impl Into<String>, label: impl Into<String>, help: impl Into<String>) -> Error {
        DependentError {
            src: self.solver.src(loc),
            at: loc.into(),
            msg: msg.into(),
            label: label.into(),
            help: help.into(),
        }
        .into()
    }

    fn is_ty_named(&self, ty: Option<&Ty>, name: &str) -> bool {
        let Some(ty) = ty else {
            return false;
        };
        let inner = match ty.ungraded() {
            Ty::Result(r) => r.ungraded(),
            Ty::Option(o) => o.ungraded(),
            other => other,
        };
        matches!(inner, Ty::Adt(id, _) if self.solver.adts[*id].name == name)
    }

    fn unwrap_node_ty(&self, id: parse::NodeId) -> Option<Ty> {
        let ty = self.solver.node_ty(id)?;
        Some(match ty.ungraded() {
            Ty::Result(r) => r.ungraded().clone(),
            Ty::Option(o) => o.ungraded().clone(),
            other => other.clone(),
        })
    }

    fn elem_struct_adt(&self, expr: &Expr) -> Option<AdtId> {
        let ty = self.expr_ty(expr)?;
        if let Ty::Array(elem, _) = ty.ungraded()
            && let Ty::Adt(id, _) = elem.ungraded()
            && self.solver.adts[*id].try_as_struct().is_some()
        {
            return Some(*id);
        }
        None
    }

    fn check_ast(&mut self, ast: &Ast) -> Result<()> {
        for stmt in ast.stmts() {
            self.check_stmt(stmt)?;
        }
        Ok(())
    }

    fn check_stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt.kind() {
            StmtKind::Let(let_stmt) => {
                let val = self.check_expr(&let_stmt.right)?;
                if let Some(tracked) = val {
                    self.bind_pat(&let_stmt.left, tracked);
                }
                self.sql_tables
                    .bind_pat(&let_stmt.left, &let_stmt.right, self.solver);
                if let Some(else_br) = &let_stmt.else_branch {
                    self.check_expr(else_br)?;
                }
            }
            StmtKind::Assignment(assign) => {
                let _ = self.check_expr(&assign.right)?;
                // Mutable reassignment invalidates any prior static index on the target binding.
                if let Some(dec) = self.dec_of_expr(&assign.left) {
                    self.invalidate_dec(dec);
                    self.mutated_decs.push(dec);
                }
                self.sql_tables
                    .on_assign(&assign.left, &assign.right, self.solver);
            }
            StmtKind::Expr(expr) => {
                self.check_expr(expr)?;
            }
            StmtKind::Item(item) => self.check_item(item)?,
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
        Ok(())
    }

    fn check_item(&mut self, item: &Item) -> Result<()> {
        match item.kind() {
            ItemKind::Const(con) => {
                let val = self.check_expr(&con.right)?;
                if let Some(tracked) = val {
                    self.bind_pat(&con.left, tracked);
                }
                self.sql_tables
                    .bind_pat(&con.left, &con.right, self.solver);
            }
            ItemKind::Function(func) => {
                let fn_dec = self
                    .solver
                    .node_decs
                    .get(&item.id())
                    .or_else(|| self.solver.node_decs.get(&func.name.id))
                    .copied();
                let saved_sql = self.sql_tables.enter_function();
                self.sql_tables
                    .bind_params_sqlite(&func.parameters, self.solver);
                let res = self.check_function(func);
                self.sql_tables.exit_function(saved_sql, fn_dec);
                res?;
            }
            ItemKind::Impl(imp) => {
                for sub in &imp.items {
                    self.check_item(sub)?;
                }
            }
            ItemKind::Struct(_)
            | ItemKind::Enum(_)
            | ItemKind::Pact(_)
            | ItemKind::TypeAlias(_)
            | ItemKind::Use(_)
            | ItemKind::Tests(_)
            | ItemKind::Machine(_)
            | ItemKind::Refines(_)
            | ItemKind::Poison(_) => {}
        }
        Ok(())
    }

    fn invalidate_dec(&mut self, dec: DecId) {
        if let Some(prev) = self.decs.get(&dec) {
            match prev {
                Tracked::Int(_) => {
                    self.decs
                        .insert(dec, Tracked::Int(Evidence::dynamic("mutated binding")));
                }
                Tracked::Shape(_) => {
                    self.decs
                        .insert(dec, Tracked::Shape(Evidence::dynamic("mutated binding")));
                }
                Tracked::Sym(_) => {
                    self.decs
                        .insert(dec, Tracked::Sym(Evidence::dynamic("mutated binding")));
                }
                _ => {
                    self.decs.remove(&dec);
                }
            }
        }
        self.sql_tables.unbind_dec(dec);
    }

    fn apply_mutations_since(&mut self, start: usize) {
        for i in start..self.mutated_decs.len() {
            let dec = self.mutated_decs[i];
            if self.decs.contains_key(&dec) {
                self.invalidate_dec(dec);
            }
        }
    }

    fn check_function(&mut self, func: &Function) -> Result<()> {
        let cp = self.ctx.checkpoint();
        let saved_decs = self.decs.clone();
        let mut_start = self.mutated_decs.len();

        let res = (|| -> Result<()> {
            // Bind each integer parameter as a rigid symbolic variable in the stratified index sort.
            for param in &func.parameters {
                let Some(ident) = param.left.as_ident() else {
                    continue;
                };
                let dec = self
                    .solver
                    .node_decs
                    .get(&param.left.id())
                    .or_else(|| self.solver.node_decs.get(&ident.id))
                    .copied();
                if let Some(dec) = dec {
                    let ty = Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver);
                    if matches!(ty.ungraded(), Ty::Int) {
                        let sym = self.ctx.push_param(Some(ident.lexeme.clone()), Val::sort_int());
                        self.decs.insert(dec, Tracked::Int(Evidence::Static(sym)));
                        self.stats.bindings_tracked += 1;
                    }
                }
            }

            // Seed assumed equality facts from `where` predicates (e.g. `where k == p`).
            for w in &func.wheres {
                self.assume_guard_facts(w);
            }

            self.check_expr(&func.body)?;
            Ok(())
        })();

        self.ctx.rollback(cp);
        self.decs = saved_decs;
        self.mutated_decs.truncate(mut_start);
        res
    }

    fn bind_pat(&mut self, pat: &Pat, tracked: Tracked) {
        match pat.kind() {
            PatKind::Ident(ident) => {
                if let Some(&dec) = self
                    .solver
                    .node_decs
                    .get(&pat.id())
                    .or_else(|| self.solver.node_decs.get(&ident.id))
                {
                    self.decs.insert(dec, tracked);
                    self.stats.bindings_tracked += 1;
                }
            }
            PatKind::NullBind(inner) => self.bind_pat(inner, tracked),
            _ => {}
        }
    }

    fn assume_guard_facts(&mut self, cond: &Expr) {
        match cond.kind() {
            ExprKind::Grouping(g) => self.assume_guard_facts(&g.inner),
            ExprKind::Logical(l) if l.op == LogicalOp::And => {
                self.assume_guard_facts(&l.left);
                self.assume_guard_facts(&l.right);
            }
            ExprKind::Equality(eq) if eq.op == EqualityOp::Equal => {
                if let (Evidence::Static(l), Evidence::Static(r)) =
                    (self.eval_int_expr(&eq.left), self.eval_int_expr(&eq.right))
                {
                    self.ctx.assume_eq(l, r);
                }
            }
            _ => {}
        }
    }

    fn check_expr(&mut self, expr: &Expr) -> Result<Option<Tracked>> {
        let out = match expr.kind() {
            ExprKind::Grouping(g) => self.check_expr(&g.inner)?,
            ExprKind::Propagate(p) => self.check_expr(&p.expr)?,
            ExprKind::Unwrap(u) => self.check_expr(&u.expr)?,
            ExprKind::Absolve(a) => {
                let lhs = self.check_expr(&a.left)?;
                let _ = self.check_expr(&a.handler)?;
                lhs
            }
            ExprKind::Catch(c) => {
                let body = self.check_expr(&c.body)?;
                let _ = self.check_expr(&c.handler)?;
                body
            }
            ExprKind::Ident(ident) => self.lookup_dec_tracked(expr.id(), ident),
            ExprKind::Literal(lit) => self.check_literal(expr, lit)?,
            ExprKind::Block(b) => {
                let cp = self.ctx.checkpoint();
                let saved = self.decs.clone();
                let mut_start = self.mutated_decs.len();
                let res = (|| -> Result<Option<Tracked>> {
                    for s in &b.body {
                        self.check_stmt(s)?;
                    }
                    match &b.yielded_expr {
                        Some(y) => self.check_expr(y),
                        None => Ok(None),
                    }
                })();
                self.ctx.rollback(cp);
                self.decs = saved;
                self.apply_mutations_since(mut_start);
                if let Some(y) = &b.yielded_expr {
                    self.sql_tables.propagate_node(expr.id(), y, self.solver);
                }
                res?
            }
            ExprKind::If(if_e) => {
                self.check_expr(&if_e.condition)?;
                let cp = self.ctx.checkpoint();
                let saved_decs = self.decs.clone();
                let saved_sql = self.sql_tables.clone();
                let mut_start = self.mutated_decs.len();
                self.assume_guard_facts(&if_e.condition);
                let then_res = self.check_expr(&if_e.main_body);
                let then_sql = self.sql_tables.clone();
                self.ctx.rollback(cp);
                self.decs = saved_decs;
                self.sql_tables = saved_sql.clone();
                let then_t = then_res?;
                let (else_t, else_sql) = match &if_e.else_expr {
                    Some(el) => {
                        let else_cp = self.ctx.checkpoint();
                        let else_saved = self.decs.clone();
                        let else_res = self.check_expr(el);
                        let esql = self.sql_tables.clone();
                        self.ctx.rollback(else_cp);
                        self.decs = else_saved;
                        self.sql_tables = saved_sql;
                        (else_res?, esql)
                    }
                    None => (None, saved_sql),
                };
                self.sql_tables = SqlTableState::join_branches(&[then_sql, else_sql]);
                if let Some(el) = &if_e.else_expr {
                    self.sql_tables
                        .join_node_conns(expr.id(), &[&if_e.main_body, el], self.solver);
                }
                self.apply_mutations_since(mut_start);
                self.join_tracked(then_t, else_t)
            }
            ExprKind::Match(m) => {
                self.check_expr(&m.identity)?;
                let mut sym_set: Vec<String> = Vec::new();
                let mut all_static_syms = !m.cases.is_empty();
                let mut pred_cols: Vec<String> = Vec::new();
                let mut pred_kind: Option<RelColKind> = None;
                let mut all_static_preds = !m.cases.is_empty();
                let mut joined_shape: Option<Tracked> = None;
                let mut_start = self.mutated_decs.len();
                let saved_sql = self.sql_tables.clone();
                let mut arm_sql_states: Vec<SqlTableState> = Vec::with_capacity(m.cases.len());

                for case in &m.cases {
                    let arm_cp = self.ctx.checkpoint();
                    let arm_saved = self.decs.clone();
                    self.sql_tables = saved_sql.clone();
                    let arm_res = (|| -> Result<Option<Tracked>> {
                        if let Some(g) = case.guard() {
                            self.check_expr(g)?;
                            self.assume_guard_facts(g);
                        }
                        self.check_expr(case.body())
                    })();
                    let arm_sql = self.sql_tables.clone();
                    self.ctx.rollback(arm_cp);
                    self.decs = arm_saved;
                    self.sql_tables = saved_sql.clone();
                    let arm = arm_res?;
                    arm_sql_states.push(arm_sql);
                    // Collect finite string allowlist sets (e.g. `match by { By::Region => "region", ... }`).
                    match &arm {
                        Some(Tracked::Sym(Evidence::Static(vs))) => {
                            for v in vs {
                                if !sym_set.contains(v) {
                                    sym_set.push(v.clone());
                                }
                            }
                        }
                        _ => all_static_syms = false,
                    }
                    // Collect finite predicate allowlist sets.
                    match &arm {
                        Some(Tracked::RelPred(p)) => match &p.columns {
                            Evidence::Static(cs) => {
                                for c in cs {
                                    if !pred_cols.contains(c) {
                                        pred_cols.push(c.clone());
                                    }
                                }
                                pred_kind = match pred_kind {
                                    None => Some(p.expected_kind),
                                    Some(k) if k == p.expected_kind => Some(k),
                                    Some(_) => Some(RelColKind::Unknown),
                                };
                            }
                            Evidence::Dynamic { .. } => all_static_preds = false,
                        },
                        _ => all_static_preds = false,
                    }
                    joined_shape = match (joined_shape, arm) {
                        (None, a) => a,
                        (Some(a), b) => self.join_tracked(Some(a), b),
                    };
                }
                if arm_sql_states.is_empty() {
                    self.sql_tables = saved_sql;
                } else {
                    self.sql_tables = SqlTableState::join_branches(&arm_sql_states);
                    let bodies: Vec<&Expr> = m.cases.iter().map(|c| c.body()).collect();
                    self.sql_tables.join_node_conns(expr.id(), &bodies, self.solver);
                }
                self.apply_mutations_since(mut_start);

                if all_static_syms {
                    Some(Tracked::Sym(Evidence::Static(sym_set)))
                } else if all_static_preds {
                    Some(Tracked::RelPred(RelPredicateInfo {
                        columns: Evidence::Static(pred_cols),
                        expected_kind: pred_kind.unwrap_or(RelColKind::Unknown),
                    }))
                } else {
                    joined_shape
                }
            }
            ExprKind::Call(call) => self.check_call(expr, call)?,
            ExprKind::Evaluation(ev) => {
                let l = self.check_expr(&ev.left)?;
                let r = self.check_expr(&ev.right)?;
                let ty = self.unwrap_node_ty(expr.id());
                if self.is_ty_named(ty.as_ref(), "Tensor") {
                    let ls = self.as_shape_ev(l.as_ref());
                    let rs = self.as_shape_ev(r.as_ref());
                    let op = format!("{}", ev.op);
                    let res = match (ls, rs) {
                        (Some(a), Some(b)) => shape::infer_broadcast(&self.ctx, &a, &b, &op)
                            .map_err(|e| self.err(expr.location(), e.msg, e.label, e.help))?,
                        (Some(a), None) => a,
                        (None, Some(b)) => b,
                        (None, None) => Evidence::dynamic("untracked tensor operand"),
                    };
                    self.stats.calls_elaborated += 1;
                    Some(Tracked::Shape(res))
                } else if let Evidence::Static(v) = self.eval_int_expr(expr) {
                    Some(Tracked::Int(Evidence::Static(v)))
                } else {
                    None
                }
            }
            ExprKind::Equality(eq) => {
                let l = self.check_expr(&eq.left)?;
                let r = self.check_expr(&eq.right)?;
                // Pervasive tensor comparison checks broadcast compatibility.
                let lty = self.expr_ty(&eq.left);
                let rty = self.expr_ty(&eq.right);
                if self.is_ty_named(lty.as_ref(), "Tensor")
                    && self.is_ty_named(rty.as_ref(), "Tensor")
                {
                    if let (Some(a), Some(b)) = (self.as_shape_ev(l.as_ref()), self.as_shape_ev(r.as_ref())) {
                        let out = shape::infer_broadcast(&self.ctx, &a, &b, &format!("{}", eq.op))
                            .map_err(|e| self.err(expr.location(), e.msg, e.label, e.help))?;
                        self.stats.calls_elaborated += 1;
                        Some(Tracked::Shape(out))
                    } else {
                        None
                    }
                } else {
                    None
                }
            }
            ExprKind::Logical(l) => {
                self.check_expr(&l.left)?;
                self.check_expr(&l.right)?;
                None
            }
            ExprKind::Unary(u) => {
                let inner = self.check_expr(&u.right)?;
                if let Evidence::Static(v) = self.eval_int_expr(expr) {
                    Some(Tracked::Int(Evidence::Static(v)))
                } else if matches!(inner, Some(Tracked::Shape(_))) {
                    inner
                } else {
                    None
                }
            }
            ExprKind::Access(acc) => match acc {
                Access::Dot { left, .. } => {
                    self.check_expr(left)?;
                    None
                }
                Access::Square { left, key, .. } => {
                    self.check_expr(left)?;
                    self.check_expr(key)?;
                    None
                }
                Access::DoubleColon { .. } | Access::Identity { .. } => None,
            },
            ExprKind::Closure(cl) => {
                let cp = self.ctx.checkpoint();
                let saved_decs = self.decs.clone();
                let saved_sql = self.sql_tables.enter_closure();
                self.sql_tables.bind_params_sqlite(&cl.parameters, self.solver);
                let mut_start = self.mutated_decs.len();
                let res = (|| -> Result<()> {
                    for param in &cl.parameters {
                        let Some(ident) = param.left.as_ident() else {
                            continue;
                        };
                        let dec = self
                            .solver
                            .node_decs
                            .get(&param.left.id())
                            .or_else(|| self.solver.node_decs.get(&ident.id))
                            .copied();
                        if let Some(dec) = dec {
                            let ty = Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver);
                            if matches!(ty.ungraded(), Ty::Int) {
                                let sym = self
                                    .ctx
                                    .push_param(Some(ident.lexeme.clone()), Val::sort_int());
                                self.decs.insert(dec, Tracked::Int(Evidence::Static(sym)));
                                self.stats.bindings_tracked += 1;
                            }
                        }
                    }
                    self.check_expr(&cl.body)?;
                    Ok(())
                })();
                self.ctx.rollback(cp);
                self.decs = saved_decs;
                self.sql_tables.exit_closure(saved_sql, expr.id());
                self.apply_mutations_since(mut_start);
                res?;
                None
            }
            ExprKind::For(f) => {
                self.check_expr(&f.iterator)?;
                self.sql_tables.pre_invalidate_loop(&f.body, self.solver);
                let saved_sql = self.sql_tables.clone();
                self.check_expr(&f.body)?;
                self.sql_tables = SqlTableState::join_branches(&[saved_sql, self.sql_tables.clone()]);
                None
            }
            ExprKind::While(w) => {
                self.check_expr(&w.header)?;
                self.sql_tables.pre_invalidate_loop(&w.body, self.solver);
                let saved_sql = self.sql_tables.clone();
                self.check_expr(&w.body)?;
                self.sql_tables = SqlTableState::join_branches(&[saved_sql, self.sql_tables.clone()]);
                None
            }
            ExprKind::Loop(l) => {
                self.sql_tables.pre_invalidate_loop(&l.body, self.solver);
                let saved_sql = self.sql_tables.clone();
                self.check_expr(&l.body)?;
                self.sql_tables = SqlTableState::join_branches(&[saved_sql, self.sql_tables.clone()]);
                None
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.check_expr(v)?;
                }
                None
            }
            ExprKind::Raise(r) => {
                self.check_expr(&r.value)?;
                None
            }
            ExprKind::Collect(c) => {
                self.check_expr(&c.value)?;
                None
            }
            ExprKind::Coalescence(c) => {
                self.check_expr(&c.left)?;
                self.check_expr(&c.right)?;
                None
            }
            ExprKind::Range(r) => {
                self.check_expr(&r.start)?;
                self.check_expr(&r.end)?;
                None
            }
            ExprKind::In(i) => {
                self.check_expr(&i.left)?;
                self.check_expr(&i.right)?;
                None
            }
            ExprKind::Is(i) => {
                self.check_expr(&i.left)?;
                None
            }
            ExprKind::FString(fs) => {
                for p in &fs.parts {
                    if let parse::FStringPart::Expr(e) = p {
                        self.check_expr(e)?;
                    }
                }
                None
            }
            ExprKind::Atom(_) | ExprKind::Break(_) | ExprKind::Continue(_) | ExprKind::Poison(_) => {
                None
            }
        };

        if let Some(ref t) = out {
            self.nodes.insert(expr.id(), t.clone());
        }
        Ok(out)
    }

    fn check_literal(&mut self, expr: &Expr, lit: &Literal) -> Result<Option<Tracked>> {
        match lit {
            Literal::Int(n) => Ok(Some(Tracked::Int(Evidence::Static(Val::Int(*n))))),
            Literal::String(s) => Ok(Some(Tracked::Sym(Evidence::Static(vec![s.clone()])))),
            Literal::Array(elems) => {
                for e in elems {
                    self.check_expr(e)?;
                }
                Ok(None)
            }
            Literal::Tuple(elems) => {
                for e in elems {
                    self.check_expr(e)?;
                }
                Ok(None)
            }
            Literal::Record(fields) => {
                for (_, e) in fields {
                    self.check_expr(e)?;
                }
                Ok(None)
            }
            Literal::Struct(sl) => {
                let mut field_vals: FxHashMap<String, Option<Tracked>> = FxHashMap::default();
                for (key, val) in &sl.fields {
                    let t = self.check_expr(val)?;
                    if let parse::FieldKey::Ident(id) = key {
                        field_vals.insert(id.lexeme.clone(), t);
                    }
                }
                if let Some(base) = &sl.base {
                    self.check_expr(base)?;
                }
                let ty_name = sl.name.to_string();
                if ty_name.ends_with("Scoped") {
                    for (key, val) in &sl.fields {
                        if let parse::FieldKey::Ident(id) = key
                            && id.lexeme == "source"
                        {
                            self.sql_tables
                                .propagate_scoped_source(expr.id(), val, self.solver);
                        }
                    }
                    let (table_name, schema) = match field_vals.get("source").and_then(|o| o.as_ref()) {
                        Some(Tracked::RelSource { table_name, schema }) => {
                            (table_name.clone(), schema.clone())
                        }
                        _ => (
                            Evidence::dynamic("runtime relation source"),
                            Evidence::dynamic("runtime relation source"),
                        ),
                    };
                    let scope = match field_vals.get("scope").and_then(|o| o.as_ref()) {
                        Some(Tracked::RelPred(p)) => p.clone(),
                        _ => RelPredicateInfo {
                            columns: Evidence::dynamic("runtime scope predicate"),
                            expected_kind: RelColKind::Unknown,
                        },
                    };
                    return Ok(Some(Tracked::RelScoped {
                        table_name,
                        schema,
                        scope,
                    }));
                }
                let _ = expr;
                Ok(None)
            }
            Literal::Float(_)
            | Literal::True
            | Literal::False
            | Literal::Null
            | Literal::Unit
            | Literal::Hex(_) => Ok(None),
        }
    }

    fn check_call(&mut self, call_expr: &Expr, call: &Call) -> Result<Option<Tracked>> {
        // Recurse into arguments first, preserving per-argument tracked indices.
        let mut arg_tracked: Vec<Option<Tracked>> = Vec::with_capacity(call.arguments.len());
        for arg in &call.arguments {
            arg_tracked.push(self.check_expr(&arg.value)?);
        }

        // 1. Method calls (`recv.method(...)`).
        if let ExprKind::Access(Access::Dot {
            left: recv, right, ..
        }) = call.left.kind()
        {
            let recv_t = self.check_expr(recv)?;
            let Some(method) = right.as_ident().map(|i| i.lexeme.as_str()) else {
                return Ok(None);
            };
            let recv_ty = self.expr_ty(recv);
            if self.is_ty_named(recv_ty.as_ref(), "Tensor") {
                return self.check_tensor_method(call_expr, call, recv_t, &arg_tracked, method);
            }
            if self.is_ty_named(recv_ty.as_ref(), "ZcView") {
                return self.check_zc_view_method(call_expr, call, recv_t, method);
            }
            if self.is_ty_named(recv_ty.as_ref(), "Sqlite") {
                return self.check_sqlite_method(recv, call, method);
            }
            self.sql_tables.on_call(call_expr, call, self.solver);
            return Ok(None);
        }

        // 2. Module-qualified calls (`mod::fn(...)`).
        if let ExprKind::Access(Access::DoubleColon { left, right }) = call.left.kind() {
            let path = left.to_string();
            let name = right.lexeme.as_str();
            if path == "Sqlite" || path.ends_with("::Sqlite") {
                self.sql_tables.record_sqlite_ctor(call_expr.id(), name);
                return Ok(None);
            }
            if (path == "rel" || path.ends_with("::rel")) && name == "__rel_query" {
                return self.check_rel_query_call(call_expr, call, &arg_tracked);
            }
            if path == "zc" || path.ends_with("::zc") {
                return self.check_zc_fn(call_expr, call, &arg_tracked, name);
            }
            if path == "Relation" || path.ends_with("::Relation") {
                return self.check_relation_ctor(call_expr.id(), call, &arg_tracked, name);
            }
            if path == "Predicate" || path.ends_with("::Predicate") {
                return Ok(self.check_predicate_ctor(call, &arg_tracked, name));
            }
            if path == "tensor" || path.ends_with("::tensor") {
                return self.check_tensor_ctor(call_expr, call, name);
            }
            self.sql_tables.on_call(call_expr, call, self.solver);
            return Ok(None);
        }

        // 3. Bare identifier calls (constructors, imported std fns, `__rel_query`, `where` contracts).
        if let ExprKind::Ident(callee) = call.left.kind() {
            let cname = callee.lexeme.as_str();
            if cname == "__rel_query" {
                return self.check_rel_query_call(call_expr, call, &arg_tracked);
            }
            if cname != "__rel_metric" {
                self.sql_tables.on_call(call_expr, call, self.solver);
            }
            let ret_ty = self.unwrap_node_ty(call_expr.id());
            if self.is_ty_named(ret_ty.as_ref(), "Tensor") {
                return self.check_tensor_ctor(call_expr, call, cname);
            }
            // Enforce `where x.shape()...` / `where x.rank()...` contracts at call sites.
            if let Some(&dec) = self
                .solver
                .node_decs
                .get(&call.left.id())
                .or_else(|| self.solver.node_decs.get(&callee.id))
                && let DecKind::Item { wheres, .. } = &self.solver.decs[dec].kind
            {
                let wheres_clone = wheres.clone();
                if !wheres_clone.is_empty() {
                    self.check_callee_shape_wheres(call_expr, &wheres_clone, &arg_tracked, dec)?;
                }
            }
        } else {
            self.sql_tables.on_call(call_expr, call, self.solver);
        }

        Ok(None)
    }

    // ── Tensor shape elaboration ───────────────────────────────────────────────

    fn check_tensor_ctor(
        &mut self,
        call_expr: &Expr,
        call: &Call,
        name: &str,
    ) -> Result<Option<Tracked>> {
        self.stats.calls_elaborated += 1;
        let shape_ev = match name {
            "zeros" | "ones" | "full" | "randn" | "iota" => {
                let s = call
                    .arguments
                    .first()
                    .map(|a| self.eval_shape_arg(&a.value))
                    .unwrap_or_else(|| Evidence::dynamic("missing shape argument"));
                if let Evidence::Static(ref dims) = s {
                    shape::check_non_negative_dims(dims, &self.ctx, name)
                        .map_err(|e| self.err(call_expr.location(), e.msg, e.label, e.help))?;
                    self.stats.constraints_proved += 1;
                } else {
                    self.stats.constraints_deferred += 1;
                }
                s
            }
            "eye" => match call.arguments.first().map(|a| self.eval_int_expr(&a.value)) {
                Some(Evidence::Static(n)) => {
                    if let Val::Int(k) = n
                        && k <= 0
                    {
                        return Err(self.err(
                            call_expr.location(),
                            format!("`eye({k})` requires a positive integer size"),
                            format!("size is {k}"),
                            "supply a size >= 1",
                        ));
                    }
                    Evidence::Static(vec![n.clone(), n])
                }
                _ => Evidence::dynamic("dynamic size in `eye`"),
            },
            "arange" => match call.arguments.first().map(|a| self.eval_int_expr(&a.value)) {
                Some(Evidence::Static(n)) => {
                    if let Val::Int(k) = n
                        && k < 0
                    {
                        return Err(self.err(
                            call_expr.location(),
                            format!("`arange({k})` requires a non-negative length"),
                            format!("length is {k}"),
                            "supply a length >= 0",
                        ));
                    }
                    Evidence::Static(vec![n])
                }
                _ => Evidence::dynamic("dynamic length in `arange`"),
            },
            "tensor" => {
                if let Some(arg) = call.arguments.first() {
                    self.infer_nested_literal_shape(&arg.value, call_expr.location())?
                } else {
                    Evidence::dynamic("missing tensor literal")
                }
            }
            "cat" => {
                let shapes = self.eval_tensor_list_arg(call.arguments.first().map(|a| &a.value));
                let dim = call.arguments.get(1).and_then(|a| self.eval_const_int(&a.value));
                shape::infer_cat(&self.ctx, &shapes, dim)
                    .map_err(|e| self.err(call_expr.location(), e.msg, e.label, e.help))?
            }
            "stack" => {
                let shapes = self.eval_tensor_list_arg(call.arguments.first().map(|a| &a.value));
                let dim = call.arguments.get(1).and_then(|a| self.eval_const_int(&a.value));
                shape::infer_stack(&self.ctx, &shapes, dim)
                    .map_err(|e| self.err(call_expr.location(), e.msg, e.label, e.help))?
            }
            _ => return Ok(None),
        };
        Ok(Some(Tracked::Shape(shape_ev)))
    }

    fn check_tensor_method(
        &mut self,
        call_expr: &Expr,
        call: &Call,
        recv_t: Option<Tracked>,
        args: &[Option<Tracked>],
        method: &str,
    ) -> Result<Option<Tracked>> {
        let Some(lhs) = self.as_shape_ev(recv_t.as_ref()) else {
            return Ok(None);
        };
        self.stats.calls_elaborated += 1;
        let loc = call_expr.location();
        let res = match method {
            "matmul" => {
                let rhs = self
                    .as_shape_ev(args.first().and_then(Option::as_ref))
                    .unwrap_or_else(|| Evidence::dynamic("untracked rhs in `matmul`"));
                shape::infer_matmul(&self.ctx, &lhs, &rhs)
            }
            "dot" => {
                let rhs = self
                    .as_shape_ev(args.first().and_then(Option::as_ref))
                    .unwrap_or_else(|| Evidence::dynamic("untracked rhs in `dot`"));
                shape::infer_dot(&self.ctx, &lhs, &rhs)
            }
            "t" | "trans" => shape::infer_transpose(&self.ctx, &lhs),
            "swap_dims" => {
                let d1 = call.arguments.first().and_then(|a| self.eval_const_int(&a.value));
                let d2 = call.arguments.get(1).and_then(|a| self.eval_const_int(&a.value));
                shape::infer_swap_dims(&self.ctx, &lhs, d1, d2)
            }
            "permute" => {
                let perm = call.arguments.first().and_then(|a| self.eval_const_int_list(&a.value));
                shape::infer_permute(&self.ctx, &lhs, perm.as_deref())
            }
            "unsqueeze" => {
                let d = call.arguments.first().and_then(|a| self.eval_const_int(&a.value));
                shape::infer_unsqueeze(&self.ctx, &lhs, d)
            }
            "squeeze" => {
                let d = call.arguments.first().and_then(|a| self.eval_const_int(&a.value));
                shape::infer_squeeze(&self.ctx, &lhs, d)
            }
            "flatten" => shape::infer_flatten(&self.ctx, &lhs),
            "reshape" => {
                let target = call
                    .arguments
                    .first()
                    .map(|a| self.eval_shape_arg(&a.value))
                    .unwrap_or_else(|| Evidence::dynamic("missing reshape target"));
                shape::infer_reshape(&self.ctx, &lhs, &target)
            }
            "sum" | "mean" | "max" | "min" | "product" => Ok(Evidence::Static(vec![Val::Int(1)])),
            "sum_dim" | "mean_dim" | "prod_dim" => {
                let d = call.arguments.first().and_then(|a| self.eval_const_int(&a.value));
                shape::infer_reduce_dim(&self.ctx, &lhs, d, method)
            }
            "slice" => {
                let d = call.arguments.first().and_then(|a| self.eval_const_int(&a.value));
                let st = call.arguments.get(1).and_then(|a| self.eval_const_int(&a.value));
                let en = call.arguments.get(2).and_then(|a| self.eval_const_int(&a.value));
                shape::infer_slice(&self.ctx, &lhs, d, st, en)
            }
            "unfold" => {
                let d = call.arguments.first().and_then(|a| self.eval_const_int(&a.value));
                let size = call.arguments.get(1).and_then(|a| self.eval_const_int(&a.value));
                let step = call.arguments.get(2).and_then(|a| self.eval_const_int(&a.value));
                shape::infer_unfold(&self.ctx, &lhs, d, size, step)
            }
            "cumsum" | "cumprod" | "reverse" | "sort" | "softmax" | "log_softmax" | "diff" => {
                if matches!(method, "cumsum" | "cumprod") {
                    let d = call.arguments.first().and_then(|a| self.eval_const_int(&a.value));
                    shape::infer_axis_preserving(&self.ctx, &lhs, d, method)
                } else {
                    Ok(lhs)
                }
            }
            // Shape-preserving pointwise activations / transforms.
            "relu" | "sigmoid" | "gelu" | "tanh" | "exp" | "log" | "sqrt" | "abs" | "neg"
            | "sin" | "cos" | "powf" | "floor" | "ceil" | "round" | "sign" | "erf" => Ok(lhs),
            _ => return Ok(None),
        };
        let out = res.map_err(|e| self.err(loc, e.msg, e.label, e.help))?;
        if out.is_static() {
            self.stats.constraints_proved += 1;
        } else {
            self.stats.constraints_deferred += 1;
        }
        Ok(Some(Tracked::Shape(out)))
    }

    /// Check simple `where x.shape()[i] == w.shape()[j]` and `where x.rank() == k` contracts
    /// at call sites against tracked static shapes.
    fn check_callee_shape_wheres(
        &mut self,
        call_expr: &Expr,
        wheres: &[Expr],
        arg_tracked: &[Option<Tracked>],
        callee_dec: DecId,
    ) -> Result<()> {
        let _ = callee_dec;
        let mut by_pos: FxHashMap<String, ShapeEv> = FxHashMap::default();
        // Match positional shape predicates when arg shapes are tracked statically.
        for (i, t) in arg_tracked.iter().enumerate() {
            if let Some(Tracked::Shape(s)) = t.as_ref() {
                by_pos.insert(i.to_string(), s.clone());
            }
        }
        let _ = by_pos;
        let param_names = self.fn_params.get(&callee_dec).cloned();
        let find_named = |name: &str| -> Option<ShapeEv> {
            let names = param_names.as_ref()?;
            let idx = names.iter().position(|n| n == name)?;
            match arg_tracked.get(idx).and_then(Option::as_ref) {
                Some(Tracked::Shape(s)) => Some(s.clone()),
                _ => None,
            }
        };
        for w in wheres {
            if let ExprKind::Equality(eq) = w.kind()
                && eq.op == EqualityOp::Equal
            {
                // Extract `<ident>.shape()[i]` or `<ident>.rank()`
                if let (Some((ln, li)), Some((rn, ri))) =
                    (extract_shape_index(&eq.left), extract_shape_index(&eq.right))
                {
                    let ls = find_named(&ln).or_else(|| {
                        if arg_tracked.len() == 2 {
                            match arg_tracked[0].as_ref() {
                                Some(Tracked::Shape(s)) => Some(s.clone()),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    });
                    let rs = find_named(&rn).or_else(|| {
                        if arg_tracked.len() == 2 {
                            match arg_tracked[1].as_ref() {
                                Some(Tracked::Shape(s)) => Some(s.clone()),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    });
                    if let (Some(ls), Some(rs)) = (ls, rs)
                        && let (Evidence::Static(la), Evidence::Static(rb)) = (ls, rs)
                        && let (Some(dl), Some(dr)) = (la.get(li), rb.get(ri))
                    {
                        match self.ctx.prove_eq(dl, dr) {
                            Ok(Some(false)) => {
                                return Err(self.err(
                                    call_expr.location(),
                                    format!(
                                        "`where` shape contract violated: `{ln}.shape()[{li}]` is `{}`, `{rn}.shape()[{ri}]` is `{}`",
                                        shape::format_dim(dl, &self.ctx),
                                        shape::format_dim(dr, &self.ctx)
                                    ),
                                    "shape contract failed at call site",
                                    "align the input tensor shapes to satisfy the callee's `where` clause",
                                ));
                            }
                            Ok(Some(true)) => self.stats.constraints_proved += 1,
                            _ => self.stats.constraints_deferred += 1,
                        }
                    }
                } else if let Some(param_name) = extract_rank_call(&eq.left)
                    && let Some(want) = self.eval_const_int(&eq.right)
                    && let Some(Evidence::Static(dims)) = find_named(&param_name).or_else(|| {
                        if arg_tracked.len() == 1 {
                            match arg_tracked[0].as_ref() {
                                Some(Tracked::Shape(s)) => Some(s.clone()),
                                _ => None,
                            }
                        } else {
                            None
                        }
                    })
                    && dims.len() as i64 != want
                {
                    return Err(self.err(
                        call_expr.location(),
                        format!(
                            "`where` rank contract violated: `{param_name}.rank()` is {}, expected {want}",
                            dims.len()
                        ),
                        format!("got shape {}", shape::format_shape(&dims, &self.ctx)),
                        format!("pass a rank-{want} tensor"),
                    ));
                }
            }
        }
        Ok(())
    }


    fn infer_nested_literal_shape(&mut self, expr: &Expr, loc: Location) -> Result<ShapeEv> {
        match expr.kind() {
            ExprKind::Literal(Literal::Array(items)) => {
                if items.is_empty() {
                    return Ok(Evidence::Static(vec![Val::Int(0)]));
                }
                let first = self.infer_nested_literal_shape(&items[0], loc)?;
                let Evidence::Static(first_dims) = first else {
                    return Ok(Evidence::dynamic("dynamic nested tensor element"));
                };
                for item in &items[1..] {
                    let next = self.infer_nested_literal_shape(item, loc)?;
                    let Evidence::Static(next_dims) = next else {
                        return Ok(Evidence::dynamic("dynamic nested tensor element"));
                    };
                    if first_dims != next_dims {
                        return Err(self.err(
                            loc,
                            format!(
                                "ragged tensor literal: expected element shape {}, found {}",
                                shape::format_shape(&first_dims, &self.ctx),
                                shape::format_shape(&next_dims, &self.ctx)
                            ),
                            "sub-arrays have incompatible shapes",
                            "make every sub-array at the same nesting level the same length",
                        ));
                    }
                }
                let mut dims = Vec::with_capacity(1 + first_dims.len());
                dims.push(Val::Int(items.len() as i64));
                dims.extend(first_dims);
                Ok(Evidence::Static(dims))
            }
            ExprKind::Literal(Literal::Int(_) | Literal::Float(_))
            | ExprKind::Unary(_) => Ok(Evidence::Static(vec![])),
            _ => Ok(Evidence::dynamic("non-literal tensor initializer")),
        }
    }

    // ── Zero-copy external schema view elaboration ─────────────────────────────

    fn check_zc_fn(
        &mut self,
        call_expr: &Expr,
        call: &Call,
        args: &[Option<Tracked>],
        name: &str,
    ) -> Result<Option<Tracked>> {
        self.stats.calls_elaborated += 1;
        let loc = call_expr.location();
        match name {
            "schema" => {
                let sname = self.eval_static_str(call.arguments.first().map(|a| &a.value));
                let ver = call.arguments.get(1).and_then(|a| self.eval_const_int(&a.value));
                let fields = call.arguments.get(2).and_then(|a| self.eval_zc_fields(&a.value));
                match (sname, ver, fields) {
                    (Some(sn), Some(v), Some(fs)) => {
                        let info = ZcSchemaInfo {
                            name: sn,
                            version: v,
                            fields: fs,
                        };
                        view::validate_schema(&info).map_err(|msg| {
                            self.err(loc, msg, "invalid external zero-copy schema", "fix schema definition")
                        })?;
                        let _ = info.to_core_val();
                        self.stats.constraints_proved += 1;
                        Ok(Some(Tracked::ZcSchema(Evidence::Static(info))))
                    }
                    _ => {
                        self.stats.constraints_deferred += 1;
                        Ok(Some(Tracked::ZcSchema(Evidence::dynamic("runtime zero-copy schema"))))
                    }
                }
            }
            "schema_json" => {
                if let Some(raw) = self.eval_static_str(call.arguments.first().map(|a| &a.value)) {
                    let info = view::parse_schema_json(&raw).map_err(|msg| {
                        self.err(
                            loc,
                            msg,
                            "malformed external schema JSON",
                            "provide valid JSON with `name`, integer `version`, and non-empty `fields`",
                        )
                    })?;
                    let _ = info.to_core_val();
                    self.stats.constraints_proved += 1;
                    Ok(Some(Tracked::ZcSchema(Evidence::Static(info))))
                } else {
                    self.stats.constraints_deferred += 1;
                    Ok(Some(Tracked::ZcSchema(Evidence::dynamic("runtime schema JSON"))))
                }
            }
            "encode_rows" => {
                let schema_ev = match args.first().and_then(Option::as_ref) {
                    Some(Tracked::ZcSchema(s)) => s.clone(),
                    _ => Evidence::dynamic("untracked schema in `zc::encode_rows`"),
                };
                let layout_ev = match self.eval_static_str(call.arguments.get(1).map(|a| &a.value)) {
                    Some(raw) => {
                        let kind = ZcLayoutKind::parse(&raw).map_err(|msg| {
                            self.err(loc, msg, "unsupported zero-copy layout", "use `\"capnp_rel\"` or `\"arrow_col\"`")
                        })?;
                        Evidence::Static(kind)
                    }
                    None => Evidence::dynamic("runtime layout in `zc::encode_rows`"),
                };
                if let Evidence::Static(ref schema) = schema_ev
                    && let Some(rows_arg) = call.arguments.get(2)
                    && let Some(adt_id) = self.elem_struct_adt(&rows_arg.value)
                {
                    view::check_struct_matches_schema(self.solver, adt_id, schema).map_err(|msg| {
                        self.err(
                            rows_arg.value.location(),
                            msg,
                            "struct layout does not match external schema",
                            "align the struct's field names, order, types, and nullability with the external schema",
                        )
                    })?;
                    self.stats.constraints_proved += 1;
                } else {
                    self.stats.constraints_deferred += 1;
                }
                Ok(Some(Tracked::ZcBytes(ZcViewInfo {
                    schema: schema_ev,
                    layout: layout_ev,
                    evolved: false,
                    borrowed: true,
                    requires_runtime_byte_check: false,
                })))
            }
            "open_bytes" | "open_bytes_strict" | "open_bytes_evolved" => {
                let is_evolved = name == "open_bytes_evolved";
                let buf_info = match args.first().and_then(Option::as_ref) {
                    Some(Tracked::ZcBytes(b)) => Some(b),
                    _ => None,
                };
                let schema_ev = match args.get(1).and_then(Option::as_ref) {
                    Some(Tracked::ZcSchema(s)) => s.clone(),
                    _ => Evidence::dynamic("runtime schema at open"),
                };
                let layout_ev = if is_evolved {
                    Evidence::Static(ZcLayoutKind::CapnpRel)
                } else {
                    match call.arguments.get(2).and_then(|a| self.eval_static_str(Some(&a.value))) {
                        Some(raw) if raw.is_empty() => Evidence::dynamic("auto-detected layout"),
                        Some(raw) => {
                            let kind = ZcLayoutKind::parse(&raw).map_err(|msg| {
                                self.err(loc, msg, "unsupported zero-copy layout", "use `\"capnp_rel\"` or `\"arrow_col\"`")
                            })?;
                            Evidence::Static(kind)
                        }
                        None => Evidence::dynamic("runtime or omitted layout"),
                    }
                };
                if is_evolved {
                    view::check_evolved_layout(&layout_ev).map_err(|msg| {
                        self.err(loc, msg, "layout does not support schema evolution", "use `\"capnp_rel\"` for evolved views")
                    })?;
                }
                // Detect static layout mismatch when buffer came from a known `encode_rows`.
                if let Some(b) = buf_info
                    && let (Evidence::Static(bl), Evidence::Static(ol)) = (&b.layout, &layout_ev)
                    && bl != ol
                {
                    return Err(self.err(
                        loc,
                        format!(
                            "zero-copy layout mismatch: buffer was encoded as `\"{}\"`, opened as `\"{}\"`",
                            bl.as_str(),
                            ol.as_str()
                        ),
                        format!("expected `\"{}\"`", bl.as_str()),
                        "open the buffer with the same layout used to encode it",
                    ));
                }
                if schema_ev.is_static() {
                    self.stats.constraints_proved += 1;
                } else {
                    self.stats.constraints_deferred += 1;
                }
                Ok(Some(Tracked::ZcView(ZcViewInfo {
                    schema: schema_ev,
                    layout: layout_ev,
                    evolved: is_evolved,
                    borrowed: true,
                    // Dynamic wire bytes always require runtime header/checksum/bounds validation.
                    requires_runtime_byte_check: true,
                })))
            }
            "open_file" | "open_file_shared" => {
                let schema_ev = match args.get(1).and_then(Option::as_ref) {
                    Some(Tracked::ZcSchema(s)) => s.clone(),
                    _ => Evidence::dynamic("runtime schema at open_file"),
                };
                let layout_ev = match call.arguments.get(2).and_then(|a| self.eval_static_str(Some(&a.value))) {
                    Some(raw) if raw.is_empty() => Evidence::dynamic("auto-detected layout"),
                    Some(raw) => Evidence::Static(ZcLayoutKind::parse(&raw).map_err(|msg| {
                        self.err(loc, msg, "unsupported zero-copy layout", "use `\"capnp_rel\"` or `\"arrow_col\"`")
                    })?),
                    None => Evidence::dynamic("runtime or omitted layout"),
                };
                Ok(Some(Tracked::ZcView(ZcViewInfo {
                    schema: schema_ev,
                    layout: layout_ev,
                    evolved: false,
                    borrowed: true,
                    requires_runtime_byte_check: true,
                })))
            }
            _ => Ok(None),
        }
    }

    fn check_zc_view_method(
        &mut self,
        call_expr: &Expr,
        call: &Call,
        recv_t: Option<Tracked>,
        method: &str,
    ) -> Result<Option<Tracked>> {
        let Some(Tracked::ZcView(view_info)) = recv_t else {
            return Ok(None);
        };
        let col_arg_idx = match method {
            "sum_int" | "sum_float" | "find_int" => Some(0),
            "is_null" | "get_bool" | "get_int" | "get_float" | "get_str" | "get_str_bytes"
            | "get_bytes" => Some(1),
            _ => None,
        };
        if let Some(idx) = col_arg_idx
            && let Some(col_expr) = call.arguments.get(idx).map(|a| &a.value)
            && let Some(cols) = self.eval_static_sym_set(Some(col_expr))
        {
            self.stats.calls_elaborated += 1;
            for col in &cols {
                view::check_view_accessor(&view_info, method, col).map_err(|msg| {
                    self.err(
                        call_expr.location(),
                        msg,
                        "incompatible zero-copy view field access",
                        "check the field name and type in the external schema",
                    )
                })?;
            }
            self.stats.constraints_proved += 1;
        }
        Ok(None)
    }

    // ── Relational query elaboration (Polars & SQLite) ─────────────────────────

    fn check_sqlite_method(&mut self, recv: &Expr, call: &Call, method: &str) -> Result<Option<Tracked>> {
        if !matches!(method, "exec" | "exec_batch") {
            return Ok(None);
        }
        let sql = self.eval_static_str(call.arguments.first().map(|a| &a.value));
        self.sql_tables
            .apply_sqlite_method(recv, method, sql.as_deref(), self.solver);
        Ok(None)
    }

    fn check_relation_ctor(
        &mut self,
        call_node: parse::NodeId,
        call: &Call,
        _args: &[Option<Tracked>],
        variant: &str,
    ) -> Result<Option<Tracked>> {
        match variant {
            "Frame" => {
                let schema = call
                    .arguments
                    .first()
                    .and_then(|a| self.solver.frame_schema_of(&a.value))
                    .map(|fs| Evidence::Static(RelSchema::from_frame_schema(&fs)))
                    .unwrap_or_else(|| Evidence::dynamic("untracked DataFrame source"));
                Ok(Some(Tracked::RelSource {
                    table_name: Evidence::Static("<frame>".to_string()),
                    schema,
                }))
            }
            "Database" => {
                let table_ev = match self.eval_static_str(call.arguments.get(1).map(|a| &a.value)) {
                    Some(t) => Evidence::Static(t),
                    None => Evidence::dynamic("runtime SQLite table name"),
                };
                let schema_ev = match (&table_ev, call.arguments.first()) {
                    (Evidence::Static(tname), Some(db_arg)) => {
                        if let Some(schema) = self.sql_tables.record_and_lookup_relation_db(
                            call_node,
                            &db_arg.value,
                            tname,
                            self.solver,
                        ) {
                            Evidence::Static(schema)
                        } else {
                            Evidence::dynamic("unknown SQLite table schema")
                        }
                    }
                    _ => Evidence::dynamic("dynamic SQLite table"),
                };
                Ok(Some(Tracked::RelSource {
                    table_name: table_ev,
                    schema: schema_ev,
                }))
            }
            _ => Ok(None),
        }
    }

    fn check_predicate_ctor(
        &self,
        call: &Call,
        _args: &[Option<Tracked>],
        variant: &str,
    ) -> Option<Tracked> {
        let expected_kind = match variant {
            "TextEq" => RelColKind::Str,
            "IntEq" | "AtLeast" => RelColKind::Int,
            _ => return None,
        };
        let columns = match self.eval_static_sym_set(call.arguments.first().map(|a| &a.value)) {
            Some(cols) => Evidence::Static(cols),
            None => Evidence::dynamic("runtime predicate column"),
        };
        Some(Tracked::RelPred(RelPredicateInfo {
            columns,
            expected_kind,
        }))
    }

    fn check_rel_query_call(
        &mut self,
        call_expr: &Expr,
        call: &Call,
        args: &[Option<Tracked>],
    ) -> Result<Option<Tracked>> {
        self.stats.calls_elaborated += 1;
        let loc = call_expr.location();
        // `__rel_query(scoped, [filters], key, label, [metrics], [order], [down])`
        let (table_name, mut source_schema, scope_pred) = match args.first().and_then(Option::as_ref) {
            Some(Tracked::RelScoped {
                table_name,
                schema,
                scope,
            }) => (table_name.clone(), schema.clone(), Some(scope.clone())),
            _ => (
                Evidence::dynamic("runtime scoped relation"),
                Evidence::dynamic("runtime scoped relation"),
                None,
            ),
        };
        // Re-verify live SQLite table state so DDL/alias mutations after `let s = Scoped { ... }`
        // invalidate `s` instead of using a stale schema snapshot.
        if let Some(scoped_arg) = call.arguments.first()
            && let Some(live_schema) = self
                .sql_tables
                .lookup_live_scoped_db_schema(&scoped_arg.value, self.solver)
        {
            source_schema = live_schema;
        }

        let mut filters = Vec::new();
        if let Some(s) = scope_pred {
            filters.push(s);
        }
        if let Some(filter_arg) = call.arguments.get(1)
            && let ExprKind::Literal(Literal::Array(items)) = filter_arg.value.kind()
        {
            for item in items {
                if let Some(Tracked::RelPred(p)) = self.nodes.get(&item.id()) {
                    filters.push(p.clone());
                } else {
                    filters.push(RelPredicateInfo {
                        columns: Evidence::dynamic("runtime filter predicate"),
                        expected_kind: RelColKind::Unknown,
                    });
                }
            }
        }

        let key_columns = match self.eval_static_sym_set(call.arguments.get(2).map(|a| &a.value)) {
            Some(cols) => Evidence::Static(cols),
            None => Evidence::dynamic("runtime group key column"),
        };
        let label = self
            .eval_static_str(call.arguments.get(3).map(|a| &a.value))
            .unwrap_or_default();

        let mut metrics = Vec::new();
        if let Some(m_arg) = call.arguments.get(4)
            && let ExprKind::Literal(Literal::Array(items)) = m_arg.value.kind()
        {
            for item in items {
                if let ExprKind::Call(mc) = item.kind()
                    && mc.arguments.len() == 3
                    && let (Some(n), Some(op), Some(col)) = (
                        self.eval_static_str(Some(&mc.arguments[0].value)),
                        self.eval_static_str(Some(&mc.arguments[1].value)),
                        self.eval_static_str(Some(&mc.arguments[2].value)),
                    )
                {
                    metrics.push((n, op, col));
                }
            }
        }

        let mut order = Vec::new();
        let mut has_dynamic_order = false;
        if let Some(o_arg) = call.arguments.get(5)
            && let ExprKind::Literal(Literal::Array(items)) = o_arg.value.kind()
        {
            for item in items {
                if let Some(s) = self.eval_static_str(Some(item)) {
                    order.push(s);
                } else {
                    has_dynamic_order = true;
                }
            }
        }

        let plan = RelQueryPlan {
            table_name,
            source_schema,
            filters,
            key_columns,
            label,
            metrics,
            order,
            has_dynamic_order,
        };
        let info = rel::check_rel_query(&plan).map_err(|msg| {
            self.err(
                loc,
                msg,
                "invalid grouped relational query",
                "ensure column names, types, allowlists, and sort columns match the source schema",
            )
        })?;
        let _ = info.schema.to_core_val();
        if info.requires_runtime_check {
            self.stats.constraints_deferred += 1;
        } else {
            self.stats.constraints_proved += 1;
        }
        Ok(Some(Tracked::RelOutput(info.schema)))
    }

    // ── Pure terminating expression evaluation helpers ─────────────────────────

    fn lookup_dec_tracked(&self, expr_id: parse::NodeId, ident: &Ident) -> Option<Tracked> {
        let dec = self
            .solver
            .node_decs
            .get(&expr_id)
            .or_else(|| self.solver.node_decs.get(&ident.id))?;
        self.decs.get(dec).cloned()
    }

    fn as_shape_ev(&self, t: Option<&Tracked>) -> Option<ShapeEv> {
        match t {
            Some(Tracked::Shape(s)) => Some(s.clone()),
            _ => None,
        }
    }

    fn join_tracked(&self, a: Option<Tracked>, b: Option<Tracked>) -> Option<Tracked> {
        match (a, b) {
            (Some(Tracked::Shape(Evidence::Static(sa))), Some(Tracked::Shape(Evidence::Static(sb)))) => {
                if sa.len() == sb.len()
                    && sa
                        .iter()
                        .zip(sb.iter())
                        .all(|(x, y)| matches!(self.ctx.prove_eq(x, y), Ok(Some(true))))
                {
                    Some(Tracked::Shape(Evidence::Static(sa)))
                } else {
                    Some(Tracked::Shape(Evidence::dynamic("incompatible branch tensor shapes")))
                }
            }
            (Some(Tracked::Shape(_)), Some(Tracked::Shape(_))) => {
                Some(Tracked::Shape(Evidence::dynamic("dynamic branch tensor shape")))
            }
            (Some(Tracked::Sym(Evidence::Static(mut sa))), Some(Tracked::Sym(Evidence::Static(sb)))) => {
                for s in sb {
                    if !sa.contains(&s) {
                        sa.push(s);
                    }
                }
                Some(Tracked::Sym(Evidence::Static(sa)))
            }
            (Some(Tracked::RelScoped { table_name, schema, scope }), Some(Tracked::RelScoped { .. })) => {
                let _ = (table_name, schema, scope);
                None
            }
            _ => None,
        }
    }

    fn eval_int_expr(&mut self, expr: &Expr) -> Evidence<Val> {
        match expr.kind() {
            ExprKind::Literal(Literal::Int(n)) => Evidence::Static(Val::Int(*n)),
            ExprKind::Grouping(g) => self.eval_int_expr(&g.inner),
            ExprKind::Ident(id) => {
                if let Some(Tracked::Int(ev)) = self.lookup_dec_tracked(expr.id(), id) {
                    return ev;
                }
                if let Some(&dec) = self
                    .solver
                    .node_decs
                    .get(&expr.id())
                    .or_else(|| self.solver.node_decs.get(&id.id))
                    && let Some(Literal::Int(n)) = self.solver.decs[dec].kind.const_value()
                {
                    return Evidence::Static(Val::Int(*n));
                }
                Evidence::dynamic("runtime integer")
            }
            ExprKind::Unary(u) if u.op == UnaryOp::Negative => match self.eval_int_expr(&u.right) {
                Evidence::Static(Val::Int(n)) => n
                    .checked_neg()
                    .map(|v| Evidence::Static(Val::Int(v)))
                    .unwrap_or_else(|| Evidence::dynamic("integer overflow")),
                Evidence::Static(v) => Evidence::Static(Val::Neu(Neutral::Unary(
                    PureUnaryOp::Neg,
                    Box::new(Neutral::Binary(
                        PureBinaryOp::Add,
                        Box::new(v),
                        Box::new(Val::Int(0)),
                    )),
                ))),
                d => d,
            },
            ExprKind::Evaluation(ev) => {
                let op = match ev.op {
                    EvaluationOp::Plus => PureBinaryOp::Add,
                    EvaluationOp::Minus => PureBinaryOp::Sub,
                    EvaluationOp::Multiply => PureBinaryOp::Mul,
                    _ => return Evidence::dynamic("unsupported pure index op"),
                };
                let (Evidence::Static(l), Evidence::Static(r)) =
                    (self.eval_int_expr(&ev.left), self.eval_int_expr(&ev.right))
                else {
                    return Evidence::dynamic("dynamic operand in index expression");
                };
                let mut budget = EvalBudget::new(self.ctx.limits);
                match eval_binary(op, l, r, &self.ctx.metas, &mut budget) {
                    Ok(v) => {
                        self.stats.norm_steps += budget.steps;
                        Evidence::Static(v)
                    }
                    Err(_) => Evidence::dynamic("index normalization exceeded budget or overflowed"),
                }
            }
            _ => Evidence::dynamic("non-pure integer expression"),
        }
    }

    fn eval_const_int(&mut self, expr: &Expr) -> Option<i64> {
        match self.eval_int_expr(expr) {
            Evidence::Static(Val::Int(n)) => Some(n),
            _ => None,
        }
    }

    fn eval_const_int_list(&mut self, expr: &Expr) -> Option<Vec<i64>> {
        let ExprKind::Literal(Literal::Array(items)) = expr.kind() else {
            return None;
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(self.eval_const_int(item)?);
        }
        Some(out)
    }

    fn eval_shape_arg(&mut self, expr: &Expr) -> ShapeEv {
        match expr.kind() {
            ExprKind::Literal(Literal::Array(items)) => {
                let mut dims = Vec::with_capacity(items.len());
                for item in items {
                    match self.eval_int_expr(item) {
                        Evidence::Static(v) => dims.push(v),
                        Evidence::Dynamic { reason } => return Evidence::Dynamic { reason },
                    }
                }
                Evidence::Static(dims)
            }
            _ => Evidence::dynamic("dynamic shape array"),
        }
    }

    fn eval_tensor_list_arg(&self, expr: Option<&Expr>) -> Vec<ShapeEv> {
        let Some(ExprKind::Literal(Literal::Array(items))) = expr.map(Expr::kind) else {
            return Vec::new();
        };
        items
            .iter()
            .map(|e| {
                self.nodes
                    .get(&e.id())
                    .and_then(|t| self.as_shape_ev(Some(t)))
                    .unwrap_or_else(|| Evidence::dynamic("untracked tensor in list"))
            })
            .collect()
    }

    fn eval_static_str(&self, expr: Option<&Expr>) -> Option<String> {
        let expr = expr?;
        match expr.kind() {
            ExprKind::Literal(Literal::String(s)) => Some(s.clone()),
            ExprKind::Grouping(g) => self.eval_static_str(Some(&g.inner)),
            ExprKind::Ident(id) => {
                if let Some(Tracked::Sym(Evidence::Static(vs))) = self.lookup_dec_tracked(expr.id(), id)
                    && vs.len() == 1
                {
                    return Some(vs[0].clone());
                }
                if let Some(&dec) = self
                    .solver
                    .node_decs
                    .get(&expr.id())
                    .or_else(|| self.solver.node_decs.get(&id.id))
                    && let Some(Literal::String(s)) = self.solver.decs[dec].kind.const_value()
                {
                    return Some(s.clone());
                }
                None
            }
            _ => None,
        }
    }

    fn eval_static_sym_set(&self, expr: Option<&Expr>) -> Option<Vec<String>> {
        let expr = expr?;
        match expr.kind() {
            ExprKind::Literal(Literal::String(s)) => Some(vec![s.clone()]),
            ExprKind::Grouping(g) => self.eval_static_sym_set(Some(&g.inner)),
            ExprKind::Ident(id) => {
                if let Some(Tracked::Sym(Evidence::Static(vs))) = self.lookup_dec_tracked(expr.id(), id) {
                    return Some(vs);
                }
                if let Some(&dec) = self
                    .solver
                    .node_decs
                    .get(&expr.id())
                    .or_else(|| self.solver.node_decs.get(&id.id))
                    && let Some(Literal::String(s)) = self.solver.decs[dec].kind.const_value()
                {
                    return Some(vec![s.clone()]);
                }
                None
            }
            _ => self.nodes.get(&expr.id()).and_then(|t| match t {
                Tracked::Sym(Evidence::Static(vs)) => Some(vs.clone()),
                _ => None,
            }),
        }
    }

    fn eval_zc_fields(&self, expr: &Expr) -> Option<Vec<ZcField>> {
        let ExprKind::Literal(Literal::Array(items)) = expr.kind() else {
            return None;
        };
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            let ExprKind::Literal(Literal::Tuple(parts)) = item.kind() else {
                return None;
            };
            if parts.len() != 3 {
                return None;
            }
            let name = self.eval_static_str(Some(&parts[0]))?;
            let ty_str = self.eval_static_str(Some(&parts[1]))?;
            let ty = ZcFieldKind::parse(&ty_str).ok()?;
            let nullable = match parts[2].kind() {
                ExprKind::Literal(Literal::True) => true,
                ExprKind::Literal(Literal::False) => false,
                _ => return None,
            };
            out.push(ZcField { name, ty, nullable });
        }
        Some(out)
    }
}

fn extract_shape_index(expr: &Expr) -> Option<(String, usize)> {
    let ExprKind::Access(Access::Square { left, key, .. }) = expr.kind() else {
        return None;
    };
    let ExprKind::Literal(Literal::Int(idx)) = key.kind() else {
        return None;
    };
    let ExprKind::Call(c) = left.kind() else {
        return None;
    };
    let ExprKind::Access(Access::Dot {
        left: recv, right, ..
    }) = c.left.kind()
    else {
        return None;
    };
    if right.as_ident()?.lexeme != "shape" {
        return None;
    }
    Some((recv.as_ident()?.lexeme.clone(), (*idx).max(0) as usize))
}

fn extract_rank_call(expr: &Expr) -> Option<String> {
    let ExprKind::Call(c) = expr.kind() else {
        return None;
    };
    let ExprKind::Access(Access::Dot {
        left: recv, right, ..
    }) = c.left.kind()
    else {
        return None;
    };
    if right.as_ident()?.lexeme != "rank" {
        return None;
    }
    Some(recv.as_ident()?.lexeme.clone())
}

