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
mod indexed;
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
    Error, FxHashMap, FxHashSet, Result, Solver,
    components::{AdtId, DecId, DecKind, TyExt},
    errors::DependentError,
};

use self::core::{
    ElabCtx, EvalBudget, EvalLimits, Evidence, PureBinaryOp, Val, eval_binary,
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

    let std_tensor_decs = index_std_module_decs(solver, "tensor");
    let std_zc_decs = index_std_module_decs(solver, "zc");
    let mut stats = DependStats::default();
    let mut pass = DependPass {
        solver,
        ctx: ElabCtx::new(EvalLimits::default()),
        decs: FxHashMap::default(),
        nodes: FxHashMap::default(),
        sql_tables: SqlTableState::default(),
        fn_params: FxHashMap::default(),
        result_lengths: FxHashMap::default(),
        std_tensor_decs,
        std_zc_decs,
        fn_outer_muts: FxHashMap::default(),
        mutated_globals: FxHashSet::default(),
        mutated_anywhere: FxHashSet::default(),
        mutated_decs: Vec::new(),
        stats: &mut stats,
    };

    pass.index_asts(asts);
    pass.sql_tables.index_asts(asts, pass.solver);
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
    result_lengths: FxHashMap<parse::NodeId, usize>,
    /// Exact resolved `DecId -> canonical name` table for `std::tensor::*` free functions.
    std_tensor_decs: FxHashMap<DecId, String>,
    /// Exact resolved `DecId -> canonical name` table for `std::zc::*` free functions.
    std_zc_decs: FxHashMap<DecId, String>,
    /// Transitive outer/global bindings mutated when calling a given function `DecId`.
    fn_outer_muts: FxHashMap<DecId, Vec<DecId>>,
    /// All outer/global bindings mutated by any function in the program.
    mutated_globals: FxHashSet<DecId>,
    /// All bindings (locals or globals) mutated anywhere via assignment or `inout` lend.
    mutated_anywhere: FxHashSet<DecId>,
    /// Append-only log of bindings invalidated by assignment so nested blocks/branches propagate
    /// outer mutations on exit without leaking mutations across sibling branches.
    mutated_decs: Vec<DecId>,
    stats: &'a mut DependStats,
}

fn index_std_module_decs(solver: &Solver, submodule: &str) -> FxHashMap<DecId, String> {
    let mut out = FxHashMap::default();
    let Some(&std_adt) = solver
        .library
        .get("std")
        .or_else(|| solver.root_modules.get("std"))
    else {
        return out;
    };
    let Some(sub_adt) = solver.adts[std_adt]
        .try_as_struct()
        .and_then(|s| s.fields.get(submodule))
        .and_then(|f| f.ty.as_adt().copied())
    else {
        return out;
    };
    if let Some(sv) = solver.adts[sub_adt].try_as_struct() {
        for (name, field) in sv.fields.iter() {
            out.insert(field.dec, name.clone());
        }
    }
    out
}

impl<'a> DependPass<'a> {
    fn index_asts(&mut self, asts: &[&Ast]) {
        let mut fn_direct_muts: FxHashMap<DecId, Vec<DecId>> = FxHashMap::default();
        let mut fn_direct_calls: FxHashMap<DecId, Vec<DecId>> = FxHashMap::default();
        for ast in asts {
            for stmt in ast.stmts() {
                self.index_stmt_summary(stmt, None, &mut FxHashSet::default(), &mut fn_direct_muts, &mut fn_direct_calls);
            }
        }
        // Compute transitive closure of outer mutations across the static call graph.
        let mut closure = fn_direct_muts;
        let mut changed = true;
        while changed {
            changed = false;
            for (&caller, callees) in &fn_direct_calls {
                let mut additions = Vec::new();
                for &callee in callees {
                    if let Some(callee_muts) = closure.get(&callee) {
                        let existing = closure.get(&caller);
                        for &m in callee_muts {
                            if !existing.is_some_and(|list| list.contains(&m))
                                && !additions.contains(&m)
                            {
                                additions.push(m);
                            }
                        }
                    }
                }
                if !additions.is_empty() {
                    closure.entry(caller).or_default().extend(additions);
                    changed = true;
                }
            }
        }
        self.fn_outer_muts = closure;
    }

    fn collect_pat_decs(&self, pat: &Pat, out: &mut FxHashSet<DecId>) {
        match pat.kind() {
            PatKind::Ident(ident) => {
                if let Some(&dec) = self
                    .solver
                    .node_decs
                    .get(&pat.id())
                    .or_else(|| self.solver.node_decs.get(&ident.id))
                {
                    out.insert(dec);
                }
            }
            PatKind::NullBind(inner) => self.collect_pat_decs(inner, out),
            PatKind::Tuple(pats) | PatKind::TupleVariant(_, pats) | PatKind::Or(pats) => {
                for p in pats {
                    self.collect_pat_decs(p, out);
                }
            }
            PatKind::Struct(_, fields) => {
                for p in fields.values() {
                    self.collect_pat_decs(p, out);
                }
            }
            _ => {}
        }
    }

    fn record_summary_mutation(
        &mut self,
        target: DecId,
        current_fn: Option<DecId>,
        fn_locals: &FxHashSet<DecId>,
        fn_direct_muts: &mut FxHashMap<DecId, Vec<DecId>>,
    ) {
        self.mutated_anywhere.insert(target);
        if matches!(self.solver.decs[target].kind, DecKind::Global) {
            self.mutated_globals.insert(target);
        }
        if let Some(fn_dec) = current_fn
            && (matches!(self.solver.decs[target].kind, DecKind::Global)
                || !fn_locals.contains(&target))
        {
            let list = fn_direct_muts.entry(fn_dec).or_default();
            if !list.contains(&target) {
                list.push(target);
            }
            self.mutated_globals.insert(target);
        }
    }

    fn index_stmt_summary(
        &mut self,
        stmt: &Stmt,
        current_fn: Option<DecId>,
        fn_locals: &mut FxHashSet<DecId>,
        fn_direct_muts: &mut FxHashMap<DecId, Vec<DecId>>,
        fn_direct_calls: &mut FxHashMap<DecId, Vec<DecId>>,
    ) {
        match stmt.kind() {
            StmtKind::Let(let_stmt) => {
                self.index_expr_summary(&let_stmt.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                if current_fn.is_some() {
                    self.collect_pat_decs(&let_stmt.left, fn_locals);
                }
                if let Some(else_br) = &let_stmt.else_branch {
                    self.index_expr_summary(else_br, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
            }
            StmtKind::Assignment(assign) => {
                self.index_expr_summary(&assign.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&assign.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                if let Some(target) = self.root_dec_of_place(&assign.left) {
                    self.record_summary_mutation(target, current_fn, fn_locals, fn_direct_muts);
                }
            }
            StmtKind::Expr(expr) => {
                self.index_expr_summary(expr, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            StmtKind::Item(item) => {
                self.index_item_summary(item, fn_direct_muts, fn_direct_calls);
            }
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }

    fn index_item_summary(
        &mut self,
        item: &Item,
        fn_direct_muts: &mut FxHashMap<DecId, Vec<DecId>>,
        fn_direct_calls: &mut FxHashMap<DecId, Vec<DecId>>,
    ) {
        match item.kind() {
            ItemKind::Function(func) => {
                let dec = self
                    .solver
                    .node_decs
                    .get(&item.id())
                    .or_else(|| self.solver.node_decs.get(&func.name.id))
                    .copied();
                let mut locals = FxHashSet::default();
                for p in &func.parameters {
                    self.collect_pat_decs(&p.left, &mut locals);
                }
                if let Some(dec) = dec {
                    let names = func
                        .parameters
                        .iter()
                        .map(|p| p.left.as_ident().map(|i| i.lexeme.clone()).unwrap_or_default())
                        .collect();
                    self.fn_params.insert(dec, names);
                }
                self.index_expr_summary(&func.body, dec, &mut locals, fn_direct_muts, fn_direct_calls);
            }
            ItemKind::Impl(imp) => {
                for sub in &imp.items {
                    self.index_item_summary(sub, fn_direct_muts, fn_direct_calls);
                }
            }
            ItemKind::Const(con) => {
                self.index_expr_summary(&con.right, None, &mut FxHashSet::default(), fn_direct_muts, fn_direct_calls);
            }
            _ => {}
        }
    }

    fn index_expr_summary(
        &mut self,
        expr: &Expr,
        current_fn: Option<DecId>,
        fn_locals: &mut FxHashSet<DecId>,
        fn_direct_muts: &mut FxHashMap<DecId, Vec<DecId>>,
        fn_direct_calls: &mut FxHashMap<DecId, Vec<DecId>>,
    ) {
        match expr.kind() {
            ExprKind::Grouping(g) => {
                self.index_expr_summary(&g.inner, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Propagate(p) => {
                self.index_expr_summary(&p.expr, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Unwrap(u) => {
                self.index_expr_summary(&u.expr, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Absolve(a) => {
                self.index_expr_summary(&a.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&a.handler, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Catch(c) => {
                self.index_expr_summary(&c.body, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&c.handler, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.index_stmt_summary(s, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
                if let Some(y) = &b.yielded_expr {
                    self.index_expr_summary(y, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
            }
            ExprKind::If(if_e) => {
                self.index_expr_summary(&if_e.condition, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&if_e.main_body, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                if let Some(el) = &if_e.else_expr {
                    self.index_expr_summary(el, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
            }
            ExprKind::Match(m) => {
                self.index_expr_summary(&m.identity, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                for case in &m.cases {
                    if current_fn.is_some() {
                        self.collect_pat_decs(case.pat(), fn_locals);
                    }
                    if let Some(g) = case.guard() {
                        self.index_expr_summary(g, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    }
                    self.index_expr_summary(case.body(), current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
            }
            ExprKind::Call(call) => {
                if let Some(place) = borrow_place_arg(expr) {
                    self.index_expr_summary(place, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    if let Some((root_dec, _)) = self.solver.binding_borrows.get(&expr.id()).copied() {
                        self.record_summary_mutation(root_dec, current_fn, fn_locals, fn_direct_muts);
                    }
                    if let Some(target) = self.root_dec_of_place(place) {
                        self.record_summary_mutation(target, current_fn, fn_locals, fn_direct_muts);
                    }
                } else {
                    self.index_expr_summary(&call.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    for arg in &call.arguments {
                        self.index_expr_summary(&arg.value, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    }
                    for target in self.call_inout_targets(expr, call) {
                        self.record_summary_mutation(target, current_fn, fn_locals, fn_direct_muts);
                    }
                    if let Some(fn_dec) = current_fn
                        && let Some(callee) = self.callee_dec(call)
                    {
                        let list = fn_direct_calls.entry(fn_dec).or_default();
                        if !list.contains(&callee) {
                            list.push(callee);
                        }
                    }
                }
            }
            ExprKind::Evaluation(ev) => {
                self.index_expr_summary(&ev.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&ev.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Equality(eq) => {
                self.index_expr_summary(&eq.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&eq.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Logical(l) => {
                self.index_expr_summary(&l.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&l.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Unary(u) => {
                self.index_expr_summary(&u.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Access(acc) => match acc {
                Access::Dot { left, .. } => {
                    self.index_expr_summary(left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
                Access::Square { left, key, .. } => {
                    self.index_expr_summary(left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    self.index_expr_summary(key, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
                Access::DoubleColon { .. } | Access::Identity { .. } => {}
            },
            ExprKind::Closure(cl) => {
                for p in &cl.parameters {
                    self.collect_pat_decs(&p.left, fn_locals);
                }
                self.index_expr_summary(&cl.body, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::For(f) => {
                self.index_expr_summary(&f.iterator, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                if current_fn.is_some() {
                    self.collect_pat_decs(&f.binding, fn_locals);
                }
                self.index_expr_summary(&f.body, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::While(w) => {
                self.index_expr_summary(&w.header, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                if current_fn.is_some()
                    && let Some(binding) = &w.binding
                {
                    self.collect_pat_decs(binding, fn_locals);
                }
                self.index_expr_summary(&w.body, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Loop(l) => {
                self.index_expr_summary(&l.body, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.index_expr_summary(v, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
            }
            ExprKind::Raise(r) => {
                self.index_expr_summary(&r.value, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Collect(c) => {
                self.index_expr_summary(&c.value, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Coalescence(c) => {
                self.index_expr_summary(&c.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&c.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Range(r) => {
                self.index_expr_summary(&r.start, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&r.end, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::In(i) => {
                self.index_expr_summary(&i.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                self.index_expr_summary(&i.right, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::Is(i) => {
                self.index_expr_summary(&i.left, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
            }
            ExprKind::FString(fs) => {
                for p in &fs.parts {
                    if let parse::FStringPart::Expr(e) = p {
                        self.index_expr_summary(e, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    }
                }
            }
            ExprKind::Literal(lit) => match lit {
                Literal::Array(es) | Literal::Tuple(es) => {
                    for e in es {
                        self.index_expr_summary(e, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    }
                }
                Literal::Record(fs) => {
                    for (_, e) in fs {
                        self.index_expr_summary(e, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    }
                }
                Literal::Struct(sl) => {
                    for (_, e) in &sl.fields {
                        self.index_expr_summary(e, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    }
                    if let Some(base) = &sl.base {
                        self.index_expr_summary(base, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                    }
                }
                _ => {}
            },
            ExprKind::Atom(atom) => {
                for v in atom.payload.values() {
                    self.index_expr_summary(v, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
            }
            ExprKind::Break(brk) => {
                if let Some(v) = &brk.value {
                    self.index_expr_summary(v, current_fn, fn_locals, fn_direct_muts, fn_direct_calls);
                }
            }
            ExprKind::Ident(_) | ExprKind::Continue(_) | ExprKind::Poison(_) => {}
        }
    }

    fn callee_dec(&self, call: &Call) -> Option<DecId> {
        if let Some(&d) = self.solver.node_decs.get(&call.left.id()) {
            return Some(d);
        }
        match call.left.kind() {
            ExprKind::Ident(ident) => self.solver.node_decs.get(&ident.id).copied(),
            ExprKind::Access(Access::DoubleColon { right, .. }) => {
                self.solver.node_decs.get(&right.id).copied()
            }
            _ => None,
        }
    }

    fn root_dec_of_place(&self, expr: &Expr) -> Option<DecId> {
        match expr.kind() {
            ExprKind::Grouping(g) => self.root_dec_of_place(&g.inner),
            ExprKind::Access(Access::Dot { left, .. } | Access::Square { left, .. }) => {
                self.root_dec_of_place(left)
            }
            _ => self.dec_of_expr(expr),
        }
    }

    /// Collect root `DecId`s of places lent mutably (`inout` args or `inout self`) by `call_expr`.
    fn call_inout_targets(&self, call_expr: &Expr, call: &Call) -> Vec<DecId> {
        let mut targets = Vec::new();
        let mut push_unique = |dec: DecId| {
            if !targets.contains(&dec) {
                targets.push(dec);
            }
        };
        if let Some(writebacks) = self.solver.inout_writebacks.get(&call_expr.id()) {
            for &(root_dec, _) in writebacks {
                push_unique(root_dec);
            }
        }
        // Native collection mutators also change indices observed by ensures.
        let mutates_receiver = self.callee_dec(call)
            .and_then(|d| self.solver.dec_to_native.get(&d))
            .is_some_and(|native| native.mutates_recv);
        if (self.solver.self_place_mints.contains_key(&call_expr.id()) || mutates_receiver)
            && let ExprKind::Access(Access::Dot { left: recv, .. }) = call.left.kind()
            && let Some(dec) = self.root_dec_of_place(recv)
        {
            push_unique(dec);
        }
        for arg in &call.arguments {
            let mut val = &arg.value;
            while let ExprKind::Grouping(g) = val.kind() {
                val = &g.inner;
            }
            if let Some(&(root_dec, _)) = self.solver.binding_borrows.get(&val.id()) {
                push_unique(root_dec);
            }
            if let Some(place) = borrow_place_arg(val)
                && let Some(dec) = self.root_dec_of_place(place)
            {
                push_unique(dec);
            }
        }
        targets
    }

    fn collect_stmt_mutations(
        &self,
        stmt: &Stmt,
        out: &mut Vec<DecId>,
        has_indirect_call: &mut bool,
    ) {
        match stmt.kind() {
            StmtKind::Let(let_stmt) => {
                self.collect_expr_mutations(&let_stmt.right, out, has_indirect_call);
                if let Some(else_br) = &let_stmt.else_branch {
                    self.collect_expr_mutations(else_br, out, has_indirect_call);
                }
            }
            StmtKind::Assignment(assign) => {
                self.collect_expr_mutations(&assign.left, out, has_indirect_call);
                self.collect_expr_mutations(&assign.right, out, has_indirect_call);
                if let Some(target) = self.root_dec_of_place(&assign.left)
                    && !out.contains(&target)
                {
                    out.push(target);
                }
            }
            StmtKind::Expr(expr) => self.collect_expr_mutations(expr, out, has_indirect_call),
            StmtKind::Item(_) | StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }

    fn collect_expr_mutations(
        &self,
        expr: &Expr,
        out: &mut Vec<DecId>,
        has_indirect_call: &mut bool,
    ) {
        match expr.kind() {
            ExprKind::Grouping(g) => self.collect_expr_mutations(&g.inner, out, has_indirect_call),
            ExprKind::Propagate(p) => self.collect_expr_mutations(&p.expr, out, has_indirect_call),
            ExprKind::Unwrap(u) => self.collect_expr_mutations(&u.expr, out, has_indirect_call),
            ExprKind::Absolve(a) => {
                self.collect_expr_mutations(&a.left, out, has_indirect_call);
                self.collect_expr_mutations(&a.handler, out, has_indirect_call);
            }
            ExprKind::Catch(c) => {
                self.collect_expr_mutations(&c.body, out, has_indirect_call);
                self.collect_expr_mutations(&c.handler, out, has_indirect_call);
            }
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.collect_stmt_mutations(s, out, has_indirect_call);
                }
                if let Some(y) = &b.yielded_expr {
                    self.collect_expr_mutations(y, out, has_indirect_call);
                }
            }
            ExprKind::If(if_e) => {
                self.collect_expr_mutations(&if_e.condition, out, has_indirect_call);
                self.collect_expr_mutations(&if_e.main_body, out, has_indirect_call);
                if let Some(el) = &if_e.else_expr {
                    self.collect_expr_mutations(el, out, has_indirect_call);
                }
            }
            ExprKind::Match(m) => {
                self.collect_expr_mutations(&m.identity, out, has_indirect_call);
                for case in &m.cases {
                    if let Some(g) = case.guard() {
                        self.collect_expr_mutations(g, out, has_indirect_call);
                    }
                    self.collect_expr_mutations(case.body(), out, has_indirect_call);
                }
            }
            ExprKind::Call(call) => {
                if let Some(place) = borrow_place_arg(expr) {
                    self.collect_expr_mutations(place, out, has_indirect_call);
                    if let Some(&(root_dec, _)) = self.solver.binding_borrows.get(&expr.id())
                        && !out.contains(&root_dec)
                    {
                        out.push(root_dec);
                    }
                    if let Some(target) = self.root_dec_of_place(place)
                        && !out.contains(&target)
                    {
                        out.push(target);
                    }
                } else {
                    self.collect_expr_mutations(&call.left, out, has_indirect_call);
                    for arg in &call.arguments {
                        self.collect_expr_mutations(&arg.value, out, has_indirect_call);
                    }
                    for target in self.call_inout_targets(expr, call) {
                        if !out.contains(&target) {
                            out.push(target);
                        }
                    }
                    match self.callee_dec(call) {
                        Some(dec) => {
                            if let Some(muts) = self.fn_outer_muts.get(&dec) {
                                for &m in muts {
                                    if !out.contains(&m) {
                                        out.push(m);
                                    }
                                }
                            }
                            if !matches!(
                                self.solver.decs[dec].kind,
                                DecKind::Item { .. } | DecKind::Variant { .. }
                            ) {
                                *has_indirect_call = true;
                            }
                        }
                        None => {
                            if !matches!(call.left.kind(), ExprKind::Access(Access::Dot { .. })) {
                                *has_indirect_call = true;
                            }
                        }
                    }
                }
            }
            ExprKind::Evaluation(ev) => {
                self.collect_expr_mutations(&ev.left, out, has_indirect_call);
                self.collect_expr_mutations(&ev.right, out, has_indirect_call);
            }
            ExprKind::Equality(eq) => {
                self.collect_expr_mutations(&eq.left, out, has_indirect_call);
                self.collect_expr_mutations(&eq.right, out, has_indirect_call);
            }
            ExprKind::Logical(l) => {
                self.collect_expr_mutations(&l.left, out, has_indirect_call);
                self.collect_expr_mutations(&l.right, out, has_indirect_call);
            }
            ExprKind::Unary(u) => self.collect_expr_mutations(&u.right, out, has_indirect_call),
            ExprKind::Access(acc) => match acc {
                Access::Dot { left, .. } => self.collect_expr_mutations(left, out, has_indirect_call),
                Access::Square { left, key, .. } => {
                    self.collect_expr_mutations(left, out, has_indirect_call);
                    self.collect_expr_mutations(key, out, has_indirect_call);
                }
                Access::DoubleColon { .. } | Access::Identity { .. } => {}
            },
            ExprKind::Closure(cl) => self.collect_expr_mutations(&cl.body, out, has_indirect_call),
            ExprKind::For(f) => {
                self.collect_expr_mutations(&f.iterator, out, has_indirect_call);
                self.collect_expr_mutations(&f.body, out, has_indirect_call);
            }
            ExprKind::While(w) => {
                self.collect_expr_mutations(&w.header, out, has_indirect_call);
                self.collect_expr_mutations(&w.body, out, has_indirect_call);
            }
            ExprKind::Loop(l) => self.collect_expr_mutations(&l.body, out, has_indirect_call),
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.collect_expr_mutations(v, out, has_indirect_call);
                }
            }
            ExprKind::Raise(r) => self.collect_expr_mutations(&r.value, out, has_indirect_call),
            ExprKind::Collect(c) => self.collect_expr_mutations(&c.value, out, has_indirect_call),
            ExprKind::Coalescence(c) => {
                self.collect_expr_mutations(&c.left, out, has_indirect_call);
                self.collect_expr_mutations(&c.right, out, has_indirect_call);
            }
            ExprKind::Range(r) => {
                self.collect_expr_mutations(&r.start, out, has_indirect_call);
                self.collect_expr_mutations(&r.end, out, has_indirect_call);
            }
            ExprKind::In(i) => {
                self.collect_expr_mutations(&i.left, out, has_indirect_call);
                self.collect_expr_mutations(&i.right, out, has_indirect_call);
            }
            ExprKind::Is(i) => self.collect_expr_mutations(&i.left, out, has_indirect_call),
            ExprKind::FString(fs) => {
                for p in &fs.parts {
                    if let parse::FStringPart::Expr(e) = p {
                        self.collect_expr_mutations(e, out, has_indirect_call);
                    }
                }
            }
            ExprKind::Literal(lit) => match lit {
                Literal::Array(es) | Literal::Tuple(es) => {
                    for e in es {
                        self.collect_expr_mutations(e, out, has_indirect_call);
                    }
                }
                Literal::Record(fs) => {
                    for (_, e) in fs {
                        self.collect_expr_mutations(e, out, has_indirect_call);
                    }
                }
                Literal::Struct(sl) => {
                    for (_, e) in &sl.fields {
                        self.collect_expr_mutations(e, out, has_indirect_call);
                    }
                    if let Some(base) = &sl.base {
                        self.collect_expr_mutations(base, out, has_indirect_call);
                    }
                }
                _ => {}
            },
            ExprKind::Atom(atom) => {
                for v in atom.payload.values() {
                    self.collect_expr_mutations(v, out, has_indirect_call);
                }
            }
            ExprKind::Break(brk) => {
                if let Some(v) = &brk.value {
                    self.collect_expr_mutations(v, out, has_indirect_call);
                }
            }
            ExprKind::Ident(_) | ExprKind::Continue(_) | ExprKind::Poison(_) => {}
        }
    }

    fn invalidate_mutated_globals(&mut self, record_in_log: bool) {
        let globals: Vec<DecId> = self.mutated_globals.iter().copied().collect();
        for g in globals {
            self.invalidate_dec(g);
            if record_in_log {
                self.mutated_decs.push(g);
            }
        }
    }

    fn invalidate_tracked_mutated_anywhere(&mut self) {
        let targets: Vec<DecId> = self
            .decs
            .keys()
            .copied()
            .filter(|d| self.mutated_anywhere.contains(d))
            .collect();
        for d in targets {
            self.invalidate_dec(d);
        }
    }

    fn invalidate_loop_mutations(&mut self, exprs: &[&Expr]) {
        let mut muts = Vec::new();
        let mut has_indirect = false;
        for expr in exprs {
            self.collect_expr_mutations(expr, &mut muts, &mut has_indirect);
        }
        for dec in muts {
            self.invalidate_dec(dec);
            self.mutated_decs.push(dec);
        }
        if has_indirect {
            self.invalidate_mutated_globals(true);
        }
    }

    fn apply_call_outer_mutations(&mut self, callee_dec: Option<DecId>, is_method: bool) {
        match callee_dec {
            Some(dec) => {
                if let Some(muts) = self.fn_outer_muts.get(&dec).cloned() {
                    for m in muts {
                        self.invalidate_dec(m);
                        self.mutated_decs.push(m);
                    }
                }
                if !matches!(
                    self.solver.decs[dec].kind,
                    DecKind::Item { .. } | DecKind::Variant { .. }
                ) {
                    self.invalidate_mutated_globals(true);
                }
            }
            None => {
                if !is_method {
                    self.invalidate_mutated_globals(true);
                }
            }
        }
    }

    fn apply_call_inout_mutations(&mut self, call_expr: &Expr, call: &Call) {
        for dec in self.call_inout_targets(call_expr, call) {
            self.invalidate_dec(dec);
            self.mutated_decs.push(dec);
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
        matches!(inner, Ty::Adt(id, _) | Ty::Identity(id, _) if self.solver.adts[*id].name == name)
    }

    fn unwrap_node_ty(&self, id: parse::NodeId) -> Option<Ty> {
        let ty = self.solver.node_ty(id)?;
        Some(match ty.ungraded() {
            Ty::Result(r) => r.ungraded().clone(),
            Ty::Option(o) => o.ungraded().clone(),
            other => other.clone(),
        })
    }

    fn elem_struct_adt_with_args(&self, expr: &Expr) -> Option<(AdtId, Vec<Ty>)> {
        let ty = self.expr_ty(expr)?;
        if let Ty::Array(elem, _) = ty.ungraded()
            && let Ty::Adt(id, args) | Ty::Identity(id, args) = elem.ungraded()
            && self.solver.adts[*id].try_as_struct().is_some()
        {
            return Some((*id, args.clone()));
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
                if let Some(else_br) = &let_stmt.else_branch {
                    self.check_let_else_branch(else_br)?;
                }
                if let Some(tracked) = val {
                    self.bind_pat(&let_stmt.left, tracked);
                }
                self.sql_tables
                    .bind_pat(&let_stmt.left, &let_stmt.right, self.solver);
            }
            StmtKind::Assignment(assign) => {
                let _ = self.check_expr(&assign.left)?;
                let _ = self.check_expr(&assign.right)?;
                // Mutable reassignment invalidates any prior static index on the target binding.
                if let Some(dec) = self.root_dec_of_place(&assign.left) {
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
            // Any module-level/outer binding mutated anywhere in the program may already have
            // changed before this function is invoked; never assume its pre-call static value.
            self.invalidate_mutated_globals(false);
            self.invalidate_tracked_mutated_anywhere();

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
            ExprKind::Absolve(a) => self.check_absolve_expr(expr, a)?,
            ExprKind::Catch(c) => self.check_catch_expr(expr, c)?,
            ExprKind::Ident(ident) => self.lookup_dec_tracked(expr.id(), ident),
            ExprKind::Literal(lit) => self.check_literal(expr, lit)?,
            ExprKind::Block(b) => self.check_block_expr(expr, b)?,
            ExprKind::If(if_e) => self.check_if_expr(expr, if_e)?,
            ExprKind::Match(m) => self.check_match_expr(expr, m)?,
            ExprKind::Call(call) => self.check_call(expr, call)?,
            ExprKind::Evaluation(ev) => self.check_evaluation_expr(expr, ev)?,
            ExprKind::Equality(eq) => {
                let l = self.check_expr(&eq.left)?;
                let r = self.check_expr(&eq.right)?;
                // Pervasive tensor comparisons (Tensor op Tensor, Tensor op scalar, scalar op Tensor)
                // produce a Tensor mask with the broadcast shape.
                let ty = self.unwrap_node_ty(expr.id());
                if self.is_ty_named(ty.as_ref(), "Tensor") {
                    self.check_tensor_broadcast_expr(
                        expr.location(),
                        &eq.left,
                        &eq.right,
                        l,
                        r,
                        &format!("{}", eq.op),
                    )?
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
                if u.op == UnaryOp::Negative
                    && let Some(Tracked::Int(ev)) = inner
                {
                    match self.eval_int_binary(
                        PureBinaryOp::Sub,
                        Evidence::Static(Val::Int(0)),
                        ev,
                    ) {
                        Evidence::Static(v) => Some(Tracked::Int(Evidence::Static(v))),
                        Evidence::Dynamic { .. } => None,
                    }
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
            ExprKind::Closure(cl) => self.check_closure_expr(expr, cl)?,
            ExprKind::For(f) => {
                self.check_expr(&f.iterator)?;
                if let Some(place) = borrow_place_arg(&f.iterator) {
                    if let Some((root_dec, _)) =
                        self.solver.binding_borrows.get(&f.iterator.id()).copied()
                    {
                        self.invalidate_dec(root_dec);
                        self.mutated_decs.push(root_dec);
                    }
                    if let Some(dec) = self.root_dec_of_place(place) {
                        self.invalidate_dec(dec);
                        self.mutated_decs.push(dec);
                    }
                }
                self.check_loop_body(&[&f.body], &f.body)?;
                None
            }
            ExprKind::While(w) => {
                self.invalidate_loop_mutations(&[&w.header, &w.body]);
                self.check_expr(&w.header)?;
                self.check_loop_body(&[], &w.body)?;
                None
            }
            ExprKind::Loop(l) => {
                self.check_loop_body(&[&l.body], &l.body)?;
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

        if let ExprKind::Call(call) = expr.kind() {
            self.check_indexed_call(expr, call)?;
        }
        if let Some(ref t) = out {
            self.nodes.insert(expr.id(), t.clone());
        }
        Ok(out)
    }

    #[inline(never)]
    fn check_block_expr(&mut self, expr: &Expr, b: &parse::expr::Block) -> Result<Option<Tracked>> {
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
        res
    }

    #[inline(never)]
    fn check_if_expr(&mut self, expr: &Expr, if_e: &parse::expr::If) -> Result<Option<Tracked>> {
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
        Ok(self.join_tracked(then_t, else_t))
    }

    #[inline(never)]
    fn check_match_expr(
        &mut self,
        expr: &Expr,
        m: &parse::expr::Match,
    ) -> Result<Option<Tracked>> {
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
            Ok(Some(Tracked::Sym(Evidence::Static(sym_set))))
        } else if all_static_preds {
            Ok(Some(Tracked::RelPred(RelPredicateInfo {
                columns: Evidence::Static(pred_cols),
                expected_kind: pred_kind.unwrap_or(RelColKind::Unknown),
            })))
        } else {
            Ok(joined_shape)
        }
    }

    fn check_tensor_broadcast_expr(
        &mut self,
        loc: Location,
        left_expr: &Expr,
        right_expr: &Expr,
        l: Option<Tracked>,
        r: Option<Tracked>,
        op: &str,
    ) -> Result<Option<Tracked>> {
        let ls = self.as_shape_ev(l.as_ref());
        let rs = self.as_shape_ev(r.as_ref());
        let res = match (ls, rs) {
            (Some(a), Some(b)) => shape::infer_broadcast(&self.ctx, &a, &b, op)
                .map_err(|e| self.err(loc, e.msg, e.label, e.help))?,
            (Some(a), None) => {
                if self.is_scalar_broadcast_operand(right_expr) {
                    a
                } else {
                    Evidence::dynamic(format!("broadcast with untracked operand in `{op}`"))
                }
            }
            (None, Some(b)) => {
                if self.is_scalar_broadcast_operand(left_expr) {
                    b
                } else {
                    Evidence::dynamic(format!("broadcast with untracked operand in `{op}`"))
                }
            }
            (None, None) => Evidence::dynamic("untracked tensor operand"),
        };
        self.stats.calls_elaborated += 1;
        if res.is_static() {
            self.stats.constraints_proved += 1;
        } else {
            self.stats.constraints_deferred += 1;
        }
        Ok(Some(Tracked::Shape(res)))
    }

    #[inline(never)]
    fn check_evaluation_expr(
        &mut self,
        expr: &Expr,
        ev: &parse::expr::Evaluation,
    ) -> Result<Option<Tracked>> {
        let l = self.check_expr(&ev.left)?;
        let r = self.check_expr(&ev.right)?;
        let ty = self.unwrap_node_ty(expr.id());
        if self.is_ty_named(ty.as_ref(), "Tensor") {
            if !ev.op.is_named() {
                self.check_tensor_broadcast_expr(
                    expr.location(),
                    &ev.left,
                    &ev.right,
                    l,
                    r,
                    &format!("{}", ev.op),
                )
            } else if ev.op == EvaluationOp::Tensor {
                let lhs = self
                    .as_shape_ev(l.as_ref())
                    .unwrap_or_else(|| Evidence::dynamic("untracked lhs in `⊠`"));
                let rhs = self
                    .as_shape_ev(r.as_ref())
                    .unwrap_or_else(|| Evidence::dynamic("untracked rhs in `⊠`"));
                let res = shape::infer_kron(&self.ctx, &lhs, &rhs)
                    .map_err(|e| self.err(expr.location(), e.msg, e.label, e.help))?;
                self.stats.calls_elaborated += 1;
                if res.is_static() {
                    self.stats.constraints_proved += 1;
                } else {
                    self.stats.constraints_deferred += 1;
                }
                Ok(Some(Tracked::Shape(res)))
            } else if ev.op == EvaluationOp::Dot {
                let lhs = self
                    .as_shape_ev(l.as_ref())
                    .unwrap_or_else(|| Evidence::dynamic("untracked lhs in `⋅`"));
                let rhs = self
                    .as_shape_ev(r.as_ref())
                    .unwrap_or_else(|| Evidence::dynamic("untracked rhs in `⋅`"));
                let res = shape::infer_dot(&self.ctx, &lhs, &rhs)
                    .map_err(|e| self.err(expr.location(), e.msg, e.label, e.help))?;
                self.stats.calls_elaborated += 1;
                if res.is_static() {
                    self.stats.constraints_proved += 1;
                } else {
                    self.stats.constraints_deferred += 1;
                }
                Ok(Some(Tracked::Shape(res)))
            } else {
                Ok(None)
            }
        } else if let Some(op) = match ev.op {
            EvaluationOp::Plus => Some(PureBinaryOp::Add),
            EvaluationOp::Minus => Some(PureBinaryOp::Sub),
            EvaluationOp::Multiply => Some(PureBinaryOp::Mul),
            _ => None,
        } {
            let lhs_ev = match l {
                Some(Tracked::Int(v)) => v,
                _ => Evidence::dynamic("dynamic operand in index expression"),
            };
            let rhs_ev = match r {
                Some(Tracked::Int(v)) => v,
                _ => Evidence::dynamic("dynamic operand in index expression"),
            };
            match self.eval_int_binary(op, lhs_ev, rhs_ev) {
                Evidence::Static(v) => Ok(Some(Tracked::Int(Evidence::Static(v)))),
                Evidence::Dynamic { .. } => Ok(None),
            }
        } else {
            Ok(None)
        }
    }

    fn is_scalar_broadcast_operand(&self, mut expr: &Expr) -> bool {
        while let ExprKind::Grouping(g) = expr.kind() {
            expr = &g.inner;
        }
        if matches!(
            expr.kind(),
            ExprKind::Literal(Literal::Int(_) | Literal::Float(_))
        ) {
            return true;
        }
        if let ExprKind::Unary(u) = expr.kind()
            && u.op == UnaryOp::Negative
            && self.is_scalar_broadcast_operand(&u.right)
        {
            return true;
        }
        let raw = self
            .solver
            .node_ty(expr.id())
            .or_else(|| expr.as_ident().and_then(|id| self.solver.node_ty(id.id)))
            .or_else(|| {
                let dec = self.dec_of_expr(expr)?;
                Some(Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver))
            });
        raw.is_some_and(|ty| matches!(ty.ungraded(), Ty::Int | Ty::Float))
    }

    fn expr_diverges(&self, mut expr: &Expr) -> bool {
        while let ExprKind::Grouping(g) = expr.kind() {
            expr = &g.inner;
        }
        self.solver
            .node_ty(expr.id())
            .is_some_and(|t| matches!(t.ungraded(), Ty::Never))
            || matches!(
                expr.kind(),
                ExprKind::Raise(_)
                    | ExprKind::Return(_)
                    | ExprKind::Break(_)
                    | ExprKind::Continue(_)
            )
    }

    fn stmt_contains_return(stmt: &Stmt) -> bool {
        match stmt.kind() {
            StmtKind::Let(let_stmt) => {
                Self::expr_contains_return(&let_stmt.right)
                    || let_stmt
                        .else_branch
                        .as_ref()
                        .is_some_and(Self::expr_contains_return)
            }
            StmtKind::Assignment(assign) => {
                Self::expr_contains_return(&assign.left)
                    || Self::expr_contains_return(&assign.right)
            }
            StmtKind::Expr(expr) => Self::expr_contains_return(expr),
            StmtKind::Item(_) | StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {
                false
            }
        }
    }

    fn expr_contains_return(expr: &Expr) -> bool {
        match expr.kind() {
            ExprKind::Return(_) => true,
            // Nested closures have their own `return` target.
            ExprKind::Closure(_) => false,
            ExprKind::Grouping(g) => Self::expr_contains_return(&g.inner),
            ExprKind::Propagate(p) => Self::expr_contains_return(&p.expr),
            ExprKind::Unwrap(u) => Self::expr_contains_return(&u.expr),
            ExprKind::Absolve(a) => {
                Self::expr_contains_return(&a.left) || Self::expr_contains_return(&a.handler)
            }
            ExprKind::Catch(c) => {
                Self::expr_contains_return(&c.body) || Self::expr_contains_return(&c.handler)
            }
            ExprKind::Block(b) => {
                b.body.iter().any(Self::stmt_contains_return)
                    || b.yielded_expr
                        .as_ref()
                        .is_some_and(Self::expr_contains_return)
            }
            ExprKind::If(if_e) => {
                Self::expr_contains_return(&if_e.condition)
                    || Self::expr_contains_return(&if_e.main_body)
                    || if_e
                        .else_expr
                        .as_ref()
                        .is_some_and(Self::expr_contains_return)
            }
            ExprKind::Match(m) => {
                Self::expr_contains_return(&m.identity)
                    || m.cases.iter().any(|case| {
                        case.guard().is_some_and(Self::expr_contains_return)
                            || Self::expr_contains_return(case.body())
                    })
            }
            ExprKind::Call(call) => {
                Self::expr_contains_return(&call.left)
                    || call
                        .arguments
                        .iter()
                        .any(|arg| Self::expr_contains_return(&arg.value))
            }
            ExprKind::Evaluation(ev) => {
                Self::expr_contains_return(&ev.left) || Self::expr_contains_return(&ev.right)
            }
            ExprKind::Equality(eq) => {
                Self::expr_contains_return(&eq.left) || Self::expr_contains_return(&eq.right)
            }
            ExprKind::Logical(l) => {
                Self::expr_contains_return(&l.left) || Self::expr_contains_return(&l.right)
            }
            ExprKind::Unary(u) => Self::expr_contains_return(&u.right),
            ExprKind::Access(acc) => match acc {
                Access::Dot { left, .. } => Self::expr_contains_return(left),
                Access::Square { left, key, .. } => {
                    Self::expr_contains_return(left) || Self::expr_contains_return(key)
                }
                Access::DoubleColon { .. } | Access::Identity { .. } => false,
            },
            ExprKind::For(f) => {
                Self::expr_contains_return(&f.iterator) || Self::expr_contains_return(&f.body)
            }
            ExprKind::While(w) => {
                Self::expr_contains_return(&w.header) || Self::expr_contains_return(&w.body)
            }
            ExprKind::Loop(l) => Self::expr_contains_return(&l.body),
            ExprKind::Raise(r) => Self::expr_contains_return(&r.value),
            ExprKind::Collect(c) => Self::expr_contains_return(&c.value),
            ExprKind::Coalescence(c) => {
                Self::expr_contains_return(&c.left) || Self::expr_contains_return(&c.right)
            }
            ExprKind::Range(r) => {
                Self::expr_contains_return(&r.start) || Self::expr_contains_return(&r.end)
            }
            ExprKind::In(i) => {
                Self::expr_contains_return(&i.left) || Self::expr_contains_return(&i.right)
            }
            ExprKind::Is(i) => Self::expr_contains_return(&i.left),
            ExprKind::FString(fs) => fs.parts.iter().any(|p| {
                matches!(p, parse::FStringPart::Expr(e) if Self::expr_contains_return(e))
            }),
            ExprKind::Literal(lit) => match lit {
                Literal::Array(es) | Literal::Tuple(es) => {
                    es.iter().any(Self::expr_contains_return)
                }
                Literal::Record(fs) => fs.iter().any(|(_, e)| Self::expr_contains_return(e)),
                Literal::Struct(sl) => {
                    sl.fields.iter().any(|(_, e)| Self::expr_contains_return(e))
                        || sl.base.as_ref().is_some_and(Self::expr_contains_return)
                }
                _ => false,
            },
            ExprKind::Ident(_)
            | ExprKind::Atom(_)
            | ExprKind::Break(_)
            | ExprKind::Continue(_)
            | ExprKind::Poison(_) => false,
        }
    }

    fn join_handler_tracked(
        &self,
        primary: Option<Tracked>,
        handler: Option<Tracked>,
    ) -> Option<Tracked> {
        match (primary, handler) {
            (
                Some(Tracked::Shape(Evidence::Static(ok_dims))),
                Some(Tracked::Shape(Evidence::Static(fallback_dims))),
            ) => {
                if ok_dims.len() == fallback_dims.len()
                    && ok_dims
                        .iter()
                        .zip(fallback_dims.iter())
                        .all(|(x, y)| matches!(self.ctx.prove_eq(x, y), Ok(Some(true))))
                {
                    Some(Tracked::Shape(Evidence::Static(ok_dims)))
                } else {
                    Some(Tracked::Shape(Evidence::dynamic(
                        "incompatible handler tensor shapes",
                    )))
                }
            }
            (Some(Tracked::Shape(_)), _) | (_, Some(Tracked::Shape(_))) => Some(Tracked::Shape(
                Evidence::dynamic("dynamic handler tensor shape"),
            )),
            (
                Some(Tracked::Int(Evidence::Static(ok_val))),
                Some(Tracked::Int(Evidence::Static(fallback_val))),
            ) => {
                if matches!(self.ctx.prove_eq(&ok_val, &fallback_val), Ok(Some(true))) {
                    Some(Tracked::Int(Evidence::Static(ok_val)))
                } else {
                    Some(Tracked::Int(Evidence::dynamic(
                        "incompatible handler integer values",
                    )))
                }
            }
            (Some(Tracked::Int(_)), _) | (_, Some(Tracked::Int(_))) => Some(Tracked::Int(
                Evidence::dynamic("dynamic handler integer value"),
            )),
            (
                Some(Tracked::Sym(Evidence::Static(mut ok_syms))),
                Some(Tracked::Sym(Evidence::Static(fallback_syms))),
            ) => {
                for sym in fallback_syms {
                    if !ok_syms.contains(&sym) {
                        ok_syms.push(sym);
                    }
                }
                Some(Tracked::Sym(Evidence::Static(ok_syms)))
            }
            (Some(Tracked::Sym(_)), _) | (_, Some(Tracked::Sym(_))) => {
                Some(Tracked::Sym(Evidence::dynamic("dynamic handler symbol")))
            }
            (Some(Tracked::RelPred(ok_pred)), Some(Tracked::RelPred(fallback_pred))) => {
                match (ok_pred.columns, fallback_pred.columns) {
                    (Evidence::Static(mut ok_cols), Evidence::Static(fallback_cols)) => {
                        for col in fallback_cols {
                            if !ok_cols.contains(&col) {
                                ok_cols.push(col);
                            }
                        }
                        let expected_kind = if ok_pred.expected_kind == fallback_pred.expected_kind
                        {
                            ok_pred.expected_kind
                        } else {
                            RelColKind::Unknown
                        };
                        Some(Tracked::RelPred(RelPredicateInfo {
                            columns: Evidence::Static(ok_cols),
                            expected_kind,
                        }))
                    }
                    _ => None,
                }
            }
            _ => None,
        }
    }

    #[inline(never)]
    fn check_absolve_expr(
        &mut self,
        expr: &Expr,
        a: &parse::expr::Absolve,
    ) -> Result<Option<Tracked>> {
        let pre_sql = self.sql_tables.clone();
        let lhs = self.check_expr(&a.left)?;
        let post_lhs_sql = self.sql_tables.clone();

        let mut handler_expr = &a.handler;
        while let ExprKind::Grouping(g) = handler_expr.kind() {
            handler_expr = &g.inner;
        }

        let cp = self.ctx.checkpoint();
        let saved_decs = self.decs.clone();
        let mut_start = self.mutated_decs.len();
        self.sql_tables = SqlTableState::join_branches(&[pre_sql, post_lhs_sql.clone()]);

        let handler_res = if let ExprKind::Closure(cl) = handler_expr.kind() {
            self.sql_tables
                .bind_params_sqlite(&cl.parameters, self.solver);
            (|| -> Result<Option<Tracked>> {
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
                let body_val = self.check_expr(&cl.body)?;
                if Self::expr_contains_return(&cl.body) {
                    Ok(None)
                } else {
                    Ok(body_val)
                }
            })()
        } else {
            let res = self.check_expr(&a.handler);
            if res.is_ok() {
                let h_dec = self.dec_of_expr(handler_expr);
                self.apply_call_outer_mutations(h_dec, false);
                self.sql_tables.on_callable_expr(handler_expr, self.solver);
            }
            res.map(|_| None)
        };

        let handler_sql = self.sql_tables.clone();
        self.ctx.rollback(cp);
        self.decs = saved_decs;
        self.apply_mutations_since(mut_start);
        self.sql_tables = SqlTableState::join_branches(&[post_lhs_sql, handler_sql]);
        if let ExprKind::Closure(cl) = handler_expr.kind() {
            self.sql_tables
                .join_node_conns(expr.id(), &[&a.left, &cl.body], self.solver);
        } else {
            self.sql_tables
                .join_node_conns(expr.id(), &[&a.left, &a.handler], self.solver);
        }

        let handler_val = handler_res?;
        Ok(self.join_handler_tracked(lhs, handler_val))
    }

    #[inline(never)]
    fn check_catch_expr(
        &mut self,
        expr: &Expr,
        c: &parse::expr::Catch,
    ) -> Result<Option<Tracked>> {
        let pre_sql = self.sql_tables.clone();
        let body_t = self.check_expr(&c.body)?;
        let post_body_sql = self.sql_tables.clone();
        let body_diverges = self.expr_diverges(&c.body);

        let cp = self.ctx.checkpoint();
        let saved_decs = self.decs.clone();
        let mut_start = self.mutated_decs.len();
        self.sql_tables = SqlTableState::join_branches(&[pre_sql, post_body_sql.clone()]);
        let handler_res = self.check_expr(&c.handler);
        let handler_sql = self.sql_tables.clone();
        self.ctx.rollback(cp);
        self.decs = saved_decs;

        let handler_diverges = self.expr_diverges(&c.handler);
        let handler_t = match handler_res {
            Ok(val) => val,
            Err(err) => {
                self.sql_tables.restore_diverging_branch(post_body_sql);
                self.apply_mutations_since(mut_start);
                return Err(err);
            }
        };

        if handler_diverges {
            // Handler never falls through (`return`/`raise`/`break`/`continue`); only the
            // normal `body` path reaches subsequent statements, while any outer SQLite
            // effects recorded on the diverging path stay visible to callers of an
            // enclosing function or closure.
            self.sql_tables.restore_diverging_branch(post_body_sql);
            if body_diverges {
                Ok(None)
            } else {
                self.sql_tables
                    .propagate_node(expr.id(), &c.body, self.solver);
                Ok(body_t)
            }
        } else if body_diverges {
            // Body never succeeds normally; only the handler path reaches subsequent statements.
            self.apply_mutations_since(mut_start);
            self.sql_tables = handler_sql;
            self.sql_tables
                .propagate_node(expr.id(), &c.handler, self.solver);
            Ok(handler_t)
        } else {
            self.apply_mutations_since(mut_start);
            self.sql_tables = SqlTableState::join_branches(&[post_body_sql, handler_sql]);
            self.sql_tables
                .join_node_conns(expr.id(), &[&c.body, &c.handler], self.solver);
            Ok(self.join_handler_tracked(body_t, handler_t))
        }
    }

    #[inline(never)]
    fn check_closure_expr(
        &mut self,
        expr: &Expr,
        cl: &parse::expr::Closure,
    ) -> Result<Option<Tracked>> {
        let cp = self.ctx.checkpoint();
        let saved_decs = self.decs.clone();
        let saved_sql = self.sql_tables.enter_closure();
        self.sql_tables.bind_params_sqlite(&cl.parameters, self.solver);
        let mut_start = self.mutated_decs.len();
        let res = (|| -> Result<()> {
            // A closure may run after later mutations to any captured outer binding
            // (including locals mutated after closure definition or via `inout` lends).
            self.invalidate_mutated_globals(false);
            self.invalidate_tracked_mutated_anywhere();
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
        Ok(None)
    }

    #[inline(never)]
    fn check_loop_body(&mut self, pre_invalidate: &[&Expr], body: &Expr) -> Result<()> {
        if !pre_invalidate.is_empty() {
            self.invalidate_loop_mutations(pre_invalidate);
        }
        self.sql_tables.pre_invalidate_loop(body, self.solver);
        let cp = self.ctx.checkpoint();
        let saved_decs = self.decs.clone();
        let saved_sql = self.sql_tables.clone();
        let mut_start = self.mutated_decs.len();
        let res = self.check_expr(body);
        self.ctx.rollback(cp);
        self.decs = saved_decs;
        self.sql_tables = SqlTableState::join_branches(&[saved_sql, self.sql_tables.clone()]);
        self.apply_mutations_since(mut_start);
        res?;
        Ok(())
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
        // Desugared `&place` / `yield &place` markers are place loans, not indirect calls.
        if let Some(place) = borrow_place_arg(call_expr) {
            let _ = self.check_expr(place)?;
            self.sql_tables.on_call(call_expr, call, self.solver);
            if self.solver.kept_borrows.contains(&call_expr.id())
                || self.solver.element_borrows.contains(&call_expr.id())
                || call
                    .left
                    .as_ident()
                    .is_some_and(|i| i.lexeme == "__yield_place")
            {
                if let Some((root_dec, _)) =
                    self.solver.binding_borrows.get(&call_expr.id()).copied()
                {
                    self.invalidate_dec(root_dec);
                    self.mutated_decs.push(root_dec);
                }
                if let Some(dec) = self.root_dec_of_place(place) {
                    self.invalidate_dec(dec);
                    self.mutated_decs.push(dec);
                }
            }
            return Ok(None);
        }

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
            let method_dec = self.callee_dec(call);
            self.apply_call_outer_mutations(method_dec, true);
            self.apply_call_inout_mutations(call_expr, call);
            if let Some(dec) = method_dec
                && let DecKind::Item { wheres, .. } = &self.solver.decs[dec].kind
                && !wheres.is_empty()
            {
                let wheres_clone = wheres.clone();
                let mut with_self = Vec::with_capacity(arg_tracked.len() + 1);
                with_self.push(recv_t.clone());
                with_self.extend(arg_tracked.iter().cloned());
                self.check_callee_shape_wheres(call_expr, &wheres_clone, &with_self, dec)?;
            }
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

        let callee_dec = self.callee_dec(call);
        self.apply_call_outer_mutations(callee_dec, false);
        self.apply_call_inout_mutations(call_expr, call);

        // 2. Exact `DecId` dispatch for `std::zc::*` and `std::tensor::*` free functions.
        // Works identically across `zc::fn`, `std::zc::fn`, `use std::zc::*`, and named imports
        // while never hijacking user-defined functions that happen to share a name like `zeros`.
        if let Some(dec) = callee_dec {
            if let Some(zc_name) = self.std_zc_decs.get(&dec).cloned() {
                return self.check_zc_fn(call_expr, call, &arg_tracked, &zc_name);
            }
            if let Some(tensor_name) = self.std_tensor_decs.get(&dec).cloned() {
                return self.check_tensor_ctor(call_expr, call, &tensor_name);
            }
        }

        // 3. Module-qualified calls (`mod::fn(...)`).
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
            if self.std_zc_decs.is_empty() && (path == "zc" || path.ends_with("::zc")) {
                return self.check_zc_fn(call_expr, call, &arg_tracked, name);
            }
            if path == "Relation" || path.ends_with("::Relation") {
                return self.check_relation_ctor(call_expr.id(), call, &arg_tracked, name);
            }
            if path == "Predicate" || path.ends_with("::Predicate") {
                return Ok(self.check_predicate_ctor(call, &arg_tracked, name));
            }
            if self.std_tensor_decs.is_empty() && (path == "tensor" || path.ends_with("::tensor")) {
                return self.check_tensor_ctor(call_expr, call, name);
            }
            // Fall through so user module-qualified calls update `sql_tables` via the `else`
            // branch below AND enforce `where` contracts in step 5.
        }

        // 4. Bare identifier calls (`__rel_query`, standalone unit-test tensor stubs).
        if let ExprKind::Ident(callee) = call.left.kind() {
            let cname = callee.lexeme.as_str();
            if cname == "__rel_query" {
                return self.check_rel_query_call(call_expr, call, &arg_tracked);
            }
            if cname != "__rel_metric" {
                self.sql_tables.on_call(call_expr, call, self.solver);
            }
            if self.std_tensor_decs.is_empty()
                && matches!(
                    cname,
                    "zeros"
                        | "ones"
                        | "full"
                        | "randn"
                        | "iota"
                        | "eye"
                        | "arange"
                        | "tensor"
                        | "cat"
                        | "stack"
                )
            {
                let ret_ty = self.unwrap_node_ty(call_expr.id());
                if self.is_ty_named(ret_ty.as_ref(), "Tensor") {
                    return self.check_tensor_ctor(call_expr, call, cname);
                }
            }
        } else {
            self.sql_tables.on_call(call_expr, call, self.solver);
        }

        // 5. Enforce `where x.shape()...` / `where x.rank()...` contracts on ALL user callees,
        // including functions returning `Tensor` or `Tensor!` and module-qualified calls.
        if let Some(dec) = callee_dec
            && let DecKind::Item { wheres, .. } = &self.solver.decs[dec].kind
            && !wheres.is_empty()
        {
            let wheres_clone = wheres.clone();
            self.check_callee_shape_wheres(call_expr, &wheres_clone, &arg_tracked, dec)?;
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
                    if let Some(k) = self.ctx.known_int(&n)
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
                    if let Some(k) = self.ctx.known_int(&n)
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
                let Some(shapes) =
                    self.eval_tensor_list_arg(call.arguments.first().map(|a| &a.value))
                else {
                    self.stats.constraints_deferred += 1;
                    return Ok(Some(Tracked::Shape(Evidence::dynamic(
                        "dynamic tensor list in `cat`",
                    ))));
                };
                let dim = call.arguments.get(1).and_then(|a| self.eval_const_int(&a.value));
                shape::infer_cat(&self.ctx, &shapes, dim)
                    .map_err(|e| self.err(call_expr.location(), e.msg, e.label, e.help))?
            }
            "stack" => {
                let Some(shapes) =
                    self.eval_tensor_list_arg(call.arguments.first().map(|a| &a.value))
                else {
                    self.stats.constraints_deferred += 1;
                    return Ok(Some(Tracked::Shape(Evidence::dynamic(
                        "dynamic tensor list in `stack`",
                    ))));
                };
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
        let loc = call_expr.location();
        if matches!(method, "mask_fill" | "mask_where") {
            self.stats.calls_elaborated += 1;
            let lhs = self
                .as_shape_ev(recv_t.as_ref())
                .unwrap_or_else(|| Evidence::dynamic(format!("untracked receiver in `{method}`")));
            let mask = self
                .as_shape_ev(args.first().and_then(Option::as_ref))
                .unwrap_or_else(|| Evidence::dynamic(format!("untracked mask in `{method}`")));
            let res = if method == "mask_fill" {
                shape::infer_broadcast(&self.ctx, &lhs, &mask, "mask_fill")
            } else {
                let src = self
                    .as_shape_ev(args.get(1).and_then(Option::as_ref))
                    .unwrap_or_else(|| Evidence::dynamic("untracked src in `mask_where`"));
                shape::infer_broadcast3(&self.ctx, &lhs, &mask, &src, "mask_where")
            };
            let out = res.map_err(|e| self.err(loc, e.msg, e.label, e.help))?;
            if out.is_static() {
                self.stats.constraints_proved += 1;
            } else {
                self.stats.constraints_deferred += 1;
            }
            return Ok(Some(Tracked::Shape(out)));
        }
        let Some(lhs) = self.as_shape_ev(recv_t.as_ref()) else {
            return Ok(None);
        };
        self.stats.calls_elaborated += 1;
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
            "kron" | "tensor" => {
                let rhs = self
                    .as_shape_ev(args.first().and_then(Option::as_ref))
                    .unwrap_or_else(|| Evidence::dynamic("untracked rhs in `kron`"));
                shape::infer_kron(&self.ctx, &lhs, &rhs)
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
        let param_names = self.fn_params.get(&callee_dec).cloned();
        for w in wheres {
            self.check_single_shape_where(call_expr, w, arg_tracked, param_names.as_deref())?;
        }
        Ok(())
    }

    fn check_single_shape_where(
        &mut self,
        call_expr: &Expr,
        w: &Expr,
        arg_tracked: &[Option<Tracked>],
        param_names: Option<&[String]>,
    ) -> Result<()> {
        match w.kind() {
            ExprKind::Grouping(g) => {
                return self.check_single_shape_where(call_expr, &g.inner, arg_tracked, param_names);
            }
            ExprKind::Logical(l) if l.op == LogicalOp::And => {
                self.check_single_shape_where(call_expr, &l.left, arg_tracked, param_names)?;
                return self.check_single_shape_where(call_expr, &l.right, arg_tracked, param_names);
            }
            _ => {}
        }
        let find_named = |name: &str| -> Option<ShapeEv> {
            let names = param_names?;
            let idx = names.iter().position(|n| n == name)?;
            match arg_tracked.get(idx).and_then(Option::as_ref) {
                Some(Tracked::Shape(s)) => Some(s.clone()),
                _ => None,
            }
        };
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
                if let (Some(ls), Some(rs)) = (ls, rs) {
                    if let (Evidence::Static(la), Evidence::Static(rb)) = (ls, rs) {
                        let Some(dl) = la.get(li) else {
                            return Err(self.err(
                                call_expr.location(),
                                format!(
                                    "`where` shape contract violated: `{ln}.shape()[{li}]` out of bounds for rank-{} shape {}",
                                    la.len(),
                                    shape::format_shape(&la, &self.ctx)
                                ),
                                "axis out of range at call site",
                                "pass a tensor with sufficient rank to satisfy the callee's `where` clause",
                            ));
                        };
                        let Some(dr) = rb.get(ri) else {
                            return Err(self.err(
                                call_expr.location(),
                                format!(
                                    "`where` shape contract violated: `{rn}.shape()[{ri}]` out of bounds for rank-{} shape {}",
                                    rb.len(),
                                    shape::format_shape(&rb, &self.ctx)
                                ),
                                "axis out of range at call site",
                                "pass a tensor with sufficient rank to satisfy the callee's `where` clause",
                            ));
                        };
                        match self.ctx.prove_eq(dl, dr) {
                            Ok(Some(true)) => self.stats.constraints_proved += 1,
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
                            Ok(None) => {
                                return Err(self.err(
                                    call_expr.location(),
                                    format!(
                                        "cannot prove `where` shape contract: `{ln}.shape()[{li}]` (`{}`) vs `{rn}.shape()[{ri}]` (`{}`)",
                                        shape::format_dim(dl, &self.ctx),
                                        shape::format_dim(dr, &self.ctx)
                                    ),
                                    format!(
                                        "`{}` and `{}` are not proved equal",
                                        shape::format_dim(dl, &self.ctx),
                                        shape::format_dim(dr, &self.ctx)
                                    ),
                                    format!(
                                        "add a guard (`if {} == {}`) or `where` contract, or pass dynamic `Tensor` inputs",
                                        shape::format_dim(dl, &self.ctx),
                                        shape::format_dim(dr, &self.ctx)
                                    ),
                                ));
                            }
                            Err(e) => {
                                return Err(self.err(
                                    call_expr.location(),
                                    format!("normalization failed in `where` shape contract: {e}"),
                                    e.to_string(),
                                    "simplify the dimension expression so it terminates within the normalization budget",
                                ));
                            }
                        }
                    } else {
                        self.stats.constraints_deferred += 1;
                    }
                }
            } else if let Some(param_name) = extract_rank_call(&eq.left)
                && let Some(want) = self.eval_const_int(&eq.right)
                && let Some(shape_ev) = find_named(&param_name).or_else(|| {
                    if arg_tracked.len() == 1 {
                        match arg_tracked[0].as_ref() {
                            Some(Tracked::Shape(s)) => Some(s.clone()),
                            _ => None,
                        }
                    } else {
                        None
                    }
                })
            {
                match shape_ev {
                    Evidence::Static(dims) => {
                        if dims.len() as i64 != want {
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
                        self.stats.constraints_proved += 1;
                    }
                    Evidence::Dynamic { .. } => self.stats.constraints_deferred += 1,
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
                    && let Some((adt_id, type_args)) = self.elem_struct_adt_with_args(&rows_arg.value)
                {
                    view::check_struct_matches_schema_with_args(
                        self.solver,
                        adt_id,
                        &type_args,
                        schema,
                    )
                    .map_err(|msg| {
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
                // Detect static layout and schema incompatibilities when buffer came from `encode_rows`.
                if let Some(b) = buf_info {
                    if is_evolved {
                        view::check_evolved_layout(&b.layout).map_err(|msg| {
                            self.err(
                                loc,
                                msg,
                                "buffer layout does not support schema evolution",
                                "encode the buffer with `\"capnp_rel\"` for evolved views",
                            )
                        })?;
                    }
                    if let (Evidence::Static(bl), Evidence::Static(ol)) = (&b.layout, &layout_ev)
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
                    view::check_open_schema_compat(&b.schema, &schema_ev, is_evolved).map_err(
                        |msg| {
                            self.err(
                                loc,
                                msg,
                                "incompatible zero-copy schema at open",
                                if is_evolved {
                                    "keep shared prefix field names and types identical when evolving a schema"
                                } else {
                                    "open the buffer with the exact schema used to encode it, or use `open_bytes_evolved`"
                                },
                            )
                        },
                    )?;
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

    #[inline(never)]
    fn check_let_else_branch(&mut self, else_br: &Expr) -> Result<()> {
        let cp = self.ctx.checkpoint();
        let saved_decs = self.decs.clone();
        let saved_sql = self.sql_tables.clone();
        let mut_start = self.mutated_decs.len();
        let res = self.check_expr(else_br);
        self.ctx.rollback(cp);
        self.decs = saved_decs;
        self.sql_tables.restore_diverging_branch(saved_sql);
        self.mutated_decs.truncate(mut_start);
        res?;
        Ok(())
    }

    fn check_sqlite_method(&mut self, recv: &Expr, call: &Call, method: &str) -> Result<Option<Tracked>> {
        if !rel::is_sqlite_sql_method(method) {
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
        if let Some(tracked) = self.decs.get(dec) {
            return Some(tracked.clone());
        }
        match self.solver.decs[*dec].kind.const_value() {
            Some(Literal::Int(n)) => Some(Tracked::Int(Evidence::Static(Val::Int(*n)))),
            Some(Literal::String(s)) => Some(Tracked::Sym(Evidence::Static(vec![s.clone()]))),
            _ => None,
        }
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

    fn eval_int_binary(
        &mut self,
        op: PureBinaryOp,
        lhs: Evidence<Val>,
        rhs: Evidence<Val>,
    ) -> Evidence<Val> {
        let (Evidence::Static(l), Evidence::Static(r)) = (lhs, rhs) else {
            return Evidence::dynamic("dynamic operand in index expression");
        };
        let mut budget = EvalBudget::new(self.ctx.limits);
        match eval_binary(op, l, r, &self.ctx.metas, &mut budget) {
            Ok(v) => {
                self.stats.norm_steps += budget.steps;
                Evidence::Static(v)
            }
            Err(_) => {
                self.stats.norm_steps += budget.steps;
                Evidence::dynamic("index normalization exceeded budget or overflowed")
            }
        }
    }

    fn eval_int_expr(&mut self, expr: &Expr) -> Evidence<Val> {
        let mut budget = EvalBudget::new(self.ctx.limits);
        let out = self.eval_int_expr_budgeted(expr, &mut budget);
        self.stats.norm_steps += budget.steps;
        out
    }

    fn eval_int_expr_budgeted(&self, expr: &Expr, budget: &mut EvalBudget) -> Evidence<Val> {
        if budget.enter().is_err() {
            return Evidence::dynamic("index normalization exceeded budget");
        }
        let out = match expr.kind() {
            ExprKind::Literal(Literal::Int(n)) => Evidence::Static(Val::Int(*n)),
            ExprKind::Grouping(g) => self.eval_int_expr_budgeted(&g.inner, budget),
            ExprKind::Ident(id) => {
                if let Some(Tracked::Int(ev)) = self.lookup_dec_tracked(expr.id(), id) {
                    ev
                } else {
                    Evidence::dynamic("runtime integer")
                }
            }
            ExprKind::Unary(u) if u.op == UnaryOp::Negative => {
                if let Some(Tracked::Int(ev)) = self.nodes.get(&expr.id()) {
                    ev.clone()
                } else {
                    match self.eval_int_expr_budgeted(&u.right, budget) {
                        Evidence::Static(v) => match eval_binary(
                            PureBinaryOp::Sub,
                            Val::Int(0),
                            v,
                            &self.ctx.metas,
                            budget,
                        ) {
                            Ok(neg) => Evidence::Static(neg),
                            Err(_) => {
                                Evidence::dynamic("index normalization exceeded budget or overflowed")
                            }
                        },
                        d => d,
                    }
                }
            }
            ExprKind::Evaluation(ev) => {
                if let Some(Tracked::Int(cached)) = self.nodes.get(&expr.id()) {
                    cached.clone()
                } else {
                    let op = match ev.op {
                        EvaluationOp::Plus => PureBinaryOp::Add,
                        EvaluationOp::Minus => PureBinaryOp::Sub,
                        EvaluationOp::Multiply => PureBinaryOp::Mul,
                        _ => {
                            budget.leave();
                            return Evidence::dynamic("unsupported pure index op");
                        }
                    };
                    let (Evidence::Static(l), Evidence::Static(r)) = (
                        self.eval_int_expr_budgeted(&ev.left, budget),
                        self.eval_int_expr_budgeted(&ev.right, budget),
                    ) else {
                        budget.leave();
                        return Evidence::dynamic("dynamic operand in index expression");
                    };
                    match eval_binary(op, l, r, &self.ctx.metas, budget) {
                        Ok(v) => Evidence::Static(v),
                        Err(_) => {
                            Evidence::dynamic("index normalization exceeded budget or overflowed")
                        }
                    }
                }
            }
            _ => Evidence::dynamic("non-pure integer expression"),
        };
        budget.leave();
        out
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

    fn eval_tensor_list_arg(&self, expr: Option<&Expr>) -> Option<Vec<ShapeEv>> {
        let ExprKind::Literal(Literal::Array(items)) = expr?.kind() else {
            return None;
        };
        Some(
            items
                .iter()
                .map(|e| {
                    self.nodes
                        .get(&e.id())
                        .and_then(|t| self.as_shape_ev(Some(t)))
                        .unwrap_or_else(|| Evidence::dynamic("untracked tensor in list"))
                })
                .collect(),
        )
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

/// If `expr` is a desugared `&place` (`__borrow_place(place)`) or `yield &place`
/// (`__yield_place(place)`), return the borrowed place expression.
fn borrow_place_arg(expr: &Expr) -> Option<&Expr> {
    let mut inner = expr;
    while let ExprKind::Grouping(g) = inner.kind() {
        inner = &g.inner;
    }
    if let ExprKind::Call(c) = inner.kind()
        && c.left
            .as_ident()
            .is_some_and(|i| i.lexeme == "__borrow_place" || i.lexeme == "__yield_place")
    {
        return c.arguments.first().map(|a| &a.value);
    }
    None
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
    if *idx < 0 {
        return None;
    }
    Some((recv.as_ident()?.lexeme.clone(), *idx as usize))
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

#[cfg(test)]
mod repair_703_tests;
#[cfg(test)]
mod tensor_shape_741_tests;

