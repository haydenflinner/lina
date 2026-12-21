//! Value struct validation, automatic unboxed value-struct inference, and static
//! region-escape checking (`region r { ... }`).
//!
//! 1. **Unboxed Value Structs**:
//!    - Explicit `value struct` / `struct S @value` acts as a compile-time
//!      guarantee/assertion: marks `AdtFlags::IS_VALUE` and fails compilation
//!      if a field stores a generic parameter or another non-scalar, or
//!      if the struct exceeds four fields. Phantom parameters take no space.
//!    - Automatic inference inspects every plain user-defined `struct` and
//!      automatically marks `AdtFlags::IS_VALUE` (zero-GC `Val::InlineStruct`)
//!      whenever it is structurally eligible (`<= 4` inline scalar fields such
//!      as `int`, `float`, `bool`, `dec`, or optional scalars; non-generic;
//!      non-recursive) AND has no observable reference-identity mutation hazard
//!      (either never field-mutated, or every field mutation targets a freshly
//!      constructed, unaliased, function-local `let` binding before any escape,
//!      with no `&s.field` place borrows or indexed mutations).
//!    - Plain structs that are ineligible (wide `>4` fields, non-scalar fields,
//!      or shared-reference mutation) silently stay boxed (`Val::Instance` or
//!      `Val::RegionInstance` inside a `region r { ... }` block).
//! 2. **Scoped Region Arenas**: checks every lexical `region r { ... }` block so
//!    non-scalar, non-value instances allocated inside `r` cannot escape `r` via:
//!    - yielding from the region block,
//!    - returning from an enclosing function,
//!    - assigning to an outer binding, outer field, or outer index,
//!    - pushing/inserting into an outer collection, or
//!    - capturing in an escaping closure.
//!    Scalars and unboxed value structs (explicit or inferred) copy by value
//!    and may return freely out of any region.

use crate::{
    FxHashMap, FxHashSet,
    components::{AdtFlags, AdtId, DecId, Ty, TyExt},
};
use parse::{
    Access, AssignmentOp, Expr, ExprKind, FStringPart, Item, ItemKind, Literal, NodeId, PactItem,
    Stmt, StmtKind,
    components::{Pat, PatKind},
    walk_stmts,
};
use shared::{Located, Location};

const MAX_VALUE_STRUCT_FIELDS: usize = 4;

/// True if `call` is a struct/tuple-struct/variant constructor call (`Pair(1, 2)`,
/// `Vec2(0.0, 1.0)`, `S::default()`, `Shape::Circle(r)`), as opposed to a regular
/// function or `Callable` instance invocation.
fn is_struct_ctor_call(solver: &crate::Solver, call: &parse::Call, expr_id: NodeId) -> bool {
    if solver.ctor_names.contains_key(&expr_id) || solver.default_ctors.contains_key(&expr_id) {
        return true;
    }
    let left_dec = solver.node_decs.get(&call.left.id()).copied().or_else(|| {
        call.left
            .as_ident()
            .and_then(|i| solver.node_decs.get(&i.id).copied())
    });
    if let Some(dec) = left_dec
        && solver.decs[dec].kind.as_adt().is_some()
    {
        return true;
    }
    solver
        .node_to_vid
        .get(&call.left.id())
        .map(|&v| Ty::Vid(v).normalized(solver))
        .is_some_and(|t| match t.ungraded() {
            Ty::Fn(h) if h.is_ctor => true,
            Ty::Identity(..) => true,
            // Tuple/positional struct constructors shadow `call.left`'s type to
            // `Ty::Adt(layout)` without binding a local variable dec.
            Ty::Adt(..) => left_dec.is_none(),
            _ => false,
        })
}

fn is_inline_scalar_ty(solver: &crate::Solver, ty: &Ty) -> bool {
    let norm = ty.clone().normalized(solver);
    match norm.ungraded() {
        Ty::Unit | Ty::Never | Ty::Null | Ty::Bool | Ty::Int | Ty::Float => true,
        Ty::Option(inner) => is_inline_scalar_ty(solver, inner),
        Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
            // `dec` is an unboxed 64-bit scalar ADT in std/builtin.
            solver.adts[*aid].name == "dec"
        }
        _ => false,
    }
}

/// True if a value of type `ty` is copied by value (scalar or `value struct`)
/// and therefore never allocates inside a `RegionArena`.
fn is_copy_value_ty(solver: &crate::Solver, ty: &Ty) -> bool {
    let norm = ty.clone().normalized(solver);
    match norm.ungraded() {
        Ty::Unit | Ty::Never | Ty::Null | Ty::Bool | Ty::Int | Ty::Float | Ty::Str => true,
        Ty::Option(inner) => is_copy_value_ty(solver, inner),
        Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
            let adt = &solver.adts[*aid];
            adt.name == "dec" || adt.flags.contains(AdtFlags::IS_VALUE)
        }
        _ => false,
    }
}

fn struct_fields(solver: &crate::Solver, aid: AdtId, name_loc: Location) -> Vec<(String, Ty, Location)> {
    match solver.adts[aid].try_as_struct() {
        Some(sv) => sv
            .fields
            .iter()
            .map(|(fname, f)| {
                (
                    fname.clone(),
                    f.ty.clone().normalized(solver),
                    f.declaration_location,
                )
            })
            .collect(),
        None => match solver.adts[aid].as_singular() {
            Some(crate::components::Variant::Tuple(tv)) => tv
                .members
                .iter()
                .enumerate()
                .map(|(i, t)| (i.to_string(), t.clone().normalized(solver), name_loc))
                .collect(),
            _ => vec![],
        },
    }
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
enum LocalOwnership {
    /// Freshly constructed inline struct local that has not been aliased/escaped.
    Fresh,
    /// Value may share identity with another binding, container, closure, or caller.
    Escaped,
}

/// Whole-program mutation & aliasing hazard analyzer for automatic unboxed value
/// struct inference.
///
/// A candidate plain struct `S` is safe to store inline (`Val::InlineStruct`)
/// iff every mutation of `S` in the program is a direct dot-field write `d.f = v`
/// on a `let`-bound local `d` declared inside the current non-top-level scope
/// (or block), initialized/reassigned from a freshly constructed `S`, and never
/// aliased/escaped before that write (nor borrowed via `&s.f` or written via
/// `s[i] = v` or a union field).
struct AutoValueAnalyzer<'a> {
    solver: &'a crate::Solver,
    candidates: &'a FxHashSet<AdtId>,
    capture_cells: FxHashSet<DecId>,
    disqualified: FxHashSet<AdtId>,
    fail_closed: bool,
}

impl<'a> AutoValueAnalyzer<'a> {
    fn new(solver: &'a crate::Solver, candidates: &'a FxHashSet<AdtId>) -> Self {
        Self {
            capture_cells: solver.capture_cells(),
            solver,
            candidates,
            disqualified: FxHashSet::default(),
            fail_closed: false,
        }
    }

    fn dec_of_expr(&self, expr: &Expr, ident: &parse::Ident) -> Option<DecId> {
        self.solver
            .node_decs
            .get(&expr.id())
            .or_else(|| self.solver.node_decs.get(&ident.id))
            .copied()
    }

    fn dec_of(&self, ident: &parse::Ident) -> Option<DecId> {
        self.solver.node_decs.get(&ident.id).copied()
    }

    fn expr_ty(&self, id: NodeId) -> Option<Ty> {
        self.solver
            .node_to_vid
            .get(&id)
            .map(|&v| Ty::Vid(v).normalized(self.solver))
    }

    /// Disqualify any candidate ADTs reachable through `ty`. If `fail_on_unknown`
    /// is set and `ty` could hold an unknown instance (`Any`/`Vid`/`Param`),
    /// fail closed for all inferred candidates.
    fn disqualify_ty(&mut self, ty: Option<&Ty>, fail_on_unknown: bool) {
        let Some(ty) = ty else {
            if fail_on_unknown {
                self.fail_closed = true;
            }
            return;
        };
        let norm = ty.clone().normalized(self.solver);
        match norm.ungraded() {
            Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
                if self.candidates.contains(aid) {
                    self.disqualified.insert(*aid);
                }
            }
            Ty::Option(inner) => self.disqualify_ty(Some(inner), fail_on_unknown),
            Ty::Union(members) => {
                for m in members {
                    self.disqualify_ty(Some(m), fail_on_unknown);
                }
            }
            Ty::Any | Ty::Vid(_) | Ty::Param(_) => {
                if fail_on_unknown {
                    self.fail_closed = true;
                }
            }
            _ => {}
        }
    }

    fn unwrap_grouping(mut expr: &Expr) -> &Expr {
        while let ExprKind::Grouping(g) = expr.kind() {
            expr = &g.inner;
        }
        expr
    }

    fn run_body(&mut self, stmts: &[Stmt], expr: Option<&Expr>, is_top_level: bool) {
        let mut scope = BodyScope {
            analyzer: self,
            body_locals: FxHashSet::default(),
            state: FxHashMap::default(),
            is_top_level,
            block_depth: 0,
        };
        for stmt in stmts {
            scope.stmt(stmt);
            if scope.analyzer.fail_closed {
                return;
            }
        }
        if let Some(e) = expr {
            scope.expr(e);
        }
    }
}

struct BodyScope<'a, 'b> {
    analyzer: &'b mut AutoValueAnalyzer<'a>,
    /// `let`-bound locals declared inside this body (excluding top-level globals
    /// at `block_depth == 0`, params, consts, inout params, and capture cells).
    body_locals: FxHashSet<DecId>,
    state: FxHashMap<DecId, LocalOwnership>,
    is_top_level: bool,
    block_depth: usize,
}

impl<'a, 'b> BodyScope<'a, 'b> {
    fn mark_escaped(&mut self, dec: DecId) {
        if self.body_locals.contains(&dec) {
            self.state.insert(dec, LocalOwnership::Escaped);
        }
    }

    fn join_state(&mut self, other: &FxHashMap<DecId, LocalOwnership>) {
        for (&dec, &st) in other {
            if st == LocalOwnership::Escaped && self.body_locals.contains(&dec) {
                self.state.insert(dec, LocalOwnership::Escaped);
            }
        }
    }

    fn can_own_local(&self, dec: DecId) -> bool {
        !(self.is_top_level && self.block_depth == 0)
            && !self.analyzer.solver.inout_decs.contains(&dec)
            && !self.analyzer.capture_cells.contains(&dec)
    }

    fn expr_is_fresh_candidate_struct(&self, expr: &Expr) -> bool {
        let Some(ty) = self.analyzer.expr_ty(expr.id()) else {
            return false;
        };
        let is_cand_ty = matches!(
            ty.ungraded(),
            Ty::Adt(aid, _) | Ty::Identity(aid, _) if self.analyzer.candidates.contains(aid)
        );
        if !is_cand_ty {
            return false;
        }
        match expr.kind() {
            ExprKind::Literal(Literal::Struct(_) | Literal::Tuple(_) | Literal::Record(_)) => true,
            ExprKind::Call(call) => is_struct_ctor_call(self.analyzer.solver, call, expr.id()),
            _ => false,
        }
    }

    /// Evaluate `expr` and return whether it produces a freshly constructed,
    /// unaliased instance of a candidate struct.
    fn eval_value_expr(&mut self, expr: &Expr) -> bool {
        match expr.kind() {
            ExprKind::Grouping(g) => self.eval_value_expr(&g.inner),
            ExprKind::Block(blk) => self.block(blk),
            ExprKind::If(i) => {
                self.expr(&i.condition);
                let before = self.state.clone();
                if let Some(pat) = &i.binding {
                    self.bind_pat_escaped(pat);
                }
                let then_fresh = self.eval_value_expr(&i.main_body);
                let after_then = self.state.clone();
                self.state = before;
                let else_fresh = i
                    .else_expr
                    .as_ref()
                    .map(|e| self.eval_value_expr(e))
                    .unwrap_or(false);
                self.join_state(&after_then);
                then_fresh && else_fresh
            }
            _ => {
                let fresh = self.expr_is_fresh_candidate_struct(expr);
                self.expr(expr);
                fresh
            }
        }
    }

    fn bind_pat_escaped(&mut self, pat: &Pat) {
        match pat.kind() {
            PatKind::Ident(ident) => {
                if let Some(dec) = self.analyzer.dec_of(ident)
                    && self.can_own_local(dec)
                {
                    self.body_locals.insert(dec);
                    self.state.insert(dec, LocalOwnership::Escaped);
                }
            }
            PatKind::Tuple(ps) | PatKind::TupleVariant(_, ps) | PatKind::Or(ps) => {
                for p in ps {
                    self.bind_pat_escaped(p);
                }
            }
            PatKind::Struct(_, fields) => {
                for (_, p) in fields {
                    self.bind_pat_escaped(p);
                }
            }
            PatKind::NullBind(inner) => self.bind_pat_escaped(inner),
            PatKind::Variant(_) | PatKind::Literal(_) | PatKind::Poison(_) => {}
        }
    }

    fn block(&mut self, block: &parse::Block) -> bool {
        self.block_depth += 1;
        for stmt in &block.body {
            self.stmt(stmt);
            if self.analyzer.fail_closed {
                self.block_depth -= 1;
                return false;
            }
        }
        let fresh = block
            .yielded_expr
            .as_ref()
            .is_some_and(|e| self.eval_value_expr(e));
        self.block_depth -= 1;
        fresh
    }

    fn stmt(&mut self, stmt: &Stmt) {
        if self.analyzer.fail_closed {
            return;
        }
        match stmt.kind() {
            StmtKind::Let(l) => {
                let fresh = self.eval_value_expr(&l.right);
                if let Some(else_br) = &l.else_branch {
                    self.expr(else_br);
                }
                if let PatKind::Ident(ident) = l.left.kind()
                    && let Some(dec) = self.analyzer.dec_of(ident)
                {
                    if self.can_own_local(dec) {
                        self.body_locals.insert(dec);
                        self.state.insert(
                            dec,
                            if fresh {
                                LocalOwnership::Fresh
                            } else {
                                LocalOwnership::Escaped
                            },
                        );
                    }
                } else {
                    self.bind_pat_escaped(&l.left);
                }
            }
            StmtKind::Expr(e) => self.expr(e),
            StmtKind::Assignment(ass) => self.assignment(ass),
            StmtKind::Item(item) => self.item(item),
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }

    fn assignment(&mut self, ass: &parse::Assignment) {
        let lhs = AutoValueAnalyzer::unwrap_grouping(&ass.left);
        match lhs.kind() {
            ExprKind::Ident(ident) => {
                if ass.op == AssignmentOp::Identity {
                    let fresh = self.eval_value_expr(&ass.right);
                    if let Some(dec) = self.analyzer.dec_of_expr(lhs, ident)
                        && self.body_locals.contains(&dec)
                    {
                        self.state.insert(
                            dec,
                            if fresh {
                                LocalOwnership::Fresh
                            } else {
                                LocalOwnership::Escaped
                            },
                        );
                    }
                } else {
                    self.expr(&ass.right);
                    if let Some(dec) = self.analyzer.dec_of_expr(lhs, ident) {
                        self.mark_escaped(dec);
                    }
                }
            }
            ExprKind::Access(Access::Dot { left: recv, .. }) => {
                // Evaluate RHS first so `q.x = steal(q)` escapes `q` before the write check.
                self.expr(&ass.right);

                let recv_ty = self.analyzer.expr_ty(recv.id());
                let is_union_field = self
                    .analyzer
                    .solver
                    .union_field_accesses
                    .contains_key(&lhs.id());

                let single_cand = if !is_union_field {
                    recv_ty.as_ref().and_then(|t| match t.ungraded() {
                        Ty::Adt(aid, _) | Ty::Identity(aid, _)
                            if self.analyzer.candidates.contains(aid) =>
                        {
                            Some(*aid)
                        }
                        _ => None,
                    })
                } else {
                    None
                };

                let recv_inner = AutoValueAnalyzer::unwrap_grouping(recv);
                if let Some(aid) = single_cand {
                    let safe_local_write = match recv_inner.kind() {
                        ExprKind::Ident(ident) => self
                            .analyzer
                            .dec_of_expr(recv_inner, ident)
                            .is_some_and(|d| {
                                self.body_locals.contains(&d)
                                    && self.state.get(&d) == Some(&LocalOwnership::Fresh)
                            }),
                        _ => false,
                    };
                    if !safe_local_write {
                        self.analyzer.disqualified.insert(aid);
                    }
                } else {
                    self.analyzer.disqualify_ty(recv_ty.as_ref(), true);
                }

                // Walk non-ident receivers (e.g. `xs[i].x = v`, `a.b.x = v`, `foo().x = v`).
                if !matches!(recv_inner.kind(), ExprKind::Ident(_)) {
                    self.expr(recv);
                }
            }
            ExprKind::Access(Access::Square { left: recv, key, .. }) => {
                self.expr(key);
                self.expr(&ass.right);
                let recv_ty = self.analyzer.expr_ty(recv.id());
                // Indexed write (`t[0] = v`) on a struct cannot write back to a
                // register-held `Val::InlineStruct`; disqualify any candidate struct.
                self.analyzer.disqualify_ty(recv_ty.as_ref(), false);
                self.expr(recv);
            }
            _ => {
                self.expr(&ass.left);
                self.expr(&ass.right);
            }
        }
    }

    fn item(&mut self, item: &Item) {
        match item.kind() {
            ItemKind::Function(f) => {
                // Any outer local referenced by a nested `fn` escapes.
                self.escape_idents_in(&f.body);
                self.analyzer.run_body(&[], Some(&f.body), false);
            }
            ItemKind::Impl(imp) => {
                for sub in &imp.items {
                    self.item(sub);
                }
            }
            ItemKind::Pact(pact) => {
                for pi in &pact.items {
                    if let PactItem::Fn {
                        default: Some(body),
                        ..
                    } = pi
                    {
                        self.analyzer.run_body(&[], Some(body), false);
                    }
                }
            }
            ItemKind::Const(con) => {
                self.analyzer.run_body(&[], Some(&con.right), false);
            }
            ItemKind::Tests(tests) => {
                for case in &tests.cases {
                    self.analyzer.run_body(&[], Some(&case.expr), false);
                }
            }
            _ => {}
        }
    }

    /// Mark any local of the current body referenced anywhere inside `expr` as
    /// escaped (used when a nested `fn` could observe an outer binding).
    fn escape_idents_in(&mut self, expr: &Expr) {
        struct IdentCollector(Vec<NodeId>);
        impl parse::Visitor for IdentCollector {
            fn ident(&mut self, ident: &parse::Ident) {
                self.0.push(ident.id);
            }
        }
        let mut c = IdentCollector(Vec::new());
        parse::walk_expr(expr, &mut c);
        for id in c.0 {
            if let Some(&dec) = self.analyzer.solver.node_decs.get(&id) {
                self.mark_escaped(dec);
            }
        }
    }

    /// True if `expr` is a direct scalar field read (`d.x`) off a local `d`
    /// belonging to the current body (which reads a scalar without aliasing `d`).
    fn is_non_escaping_scalar_read(&self, expr: &Expr) -> bool {
        let ExprKind::Access(Access::Dot { left: recv, .. }) = expr.kind() else {
            return false;
        };
        let recv_inner = AutoValueAnalyzer::unwrap_grouping(recv);
        let ExprKind::Ident(ident) = recv_inner.kind() else {
            return false;
        };
        let Some(dec) = self.analyzer.dec_of_expr(recv_inner, ident) else {
            return false;
        };
        if !self.body_locals.contains(&dec) {
            return false;
        }
        let Some(field_ty) = self.analyzer.expr_ty(expr.id()) else {
            return false;
        };
        is_inline_scalar_ty(self.analyzer.solver, &field_ty)
    }

    fn expr(&mut self, expr: &Expr) {
        if self.analyzer.fail_closed {
            return;
        }
        use ExprKind::*;
        match expr.kind() {
            Ident(ident) => {
                // Reading a local as a whole value may alias/escape it.
                if let Some(dec) = self.analyzer.dec_of_expr(expr, ident) {
                    self.mark_escaped(dec);
                }
            }
            Literal(lit) => match lit {
                parse::Literal::Array(es) | parse::Literal::Tuple(es) => {
                    for e in es {
                        self.expr(e);
                    }
                }
                parse::Literal::Record(fs) => {
                    for (_, v) in fs {
                        self.expr(v);
                    }
                }
                parse::Literal::Struct(s) => {
                    for (_, v) in &s.fields {
                        self.expr(v);
                    }
                    if let Some(b) = &s.base {
                        self.expr(b);
                    }
                }
                _ => {}
            },
            Grouping(g) => self.expr(&g.inner),
            Unary(u) => self.expr(&u.right),
            Evaluation(e) => {
                self.expr(&e.left);
                self.expr(&e.right);
            }
            Equality(e) => {
                // Structural `==` / `!=` only inspects values and does not retain aliases.
                let visit_cmp_side = |this: &mut Self, side: &Expr| {
                    let inner = AutoValueAnalyzer::unwrap_grouping(side);
                    if !matches!(inner.kind(), ExprKind::Ident(_)) {
                        this.expr(side);
                    }
                };
                visit_cmp_side(self, &e.left);
                visit_cmp_side(self, &e.right);
            }
            In(i) => {
                self.expr(&i.left);
                self.expr(&i.right);
            }
            Is(i) => self.expr(&i.left),
            Logical(l) => {
                self.expr(&l.left);
                let before = self.state.clone();
                self.expr(&l.right);
                self.join_state(&before);
            }
            Coalescence(c) => {
                self.expr(&c.left);
                let before = self.state.clone();
                self.expr(&c.right);
                self.join_state(&before);
            }
            Range(r) => {
                self.expr(&r.start);
                self.expr(&r.end);
            }
            FString(f) => {
                for p in &f.parts {
                    if let FStringPart::Expr(e) = p {
                        self.expr(e);
                    }
                }
            }
            Access(acc) => match acc {
                parse::Access::Identity { .. } | parse::Access::DoubleColon { .. } => {}
                parse::Access::Dot { left, .. } => {
                    if !self.is_non_escaping_scalar_read(expr) {
                        self.expr(left);
                    }
                }
                parse::Access::Square { left, key, .. } => {
                    self.expr(left);
                    self.expr(key);
                }
            },
            Call(call) => {
                // `&place` parses as `__borrow_place(place)`: borrowing a field
                // or index of a struct lends a mutable reference into it!
                if call
                    .left
                    .as_ident()
                    .is_some_and(|i| i.lexeme == "__borrow_place")
                {
                    if let Some(arg) = call.arguments.first() {
                        let place = AutoValueAnalyzer::unwrap_grouping(&arg.value);
                        if let ExprKind::Access(
                            parse::Access::Dot { left: recv, .. }
                            | parse::Access::Square { left: recv, .. },
                        ) = place.kind()
                        {
                            let recv_ty = self.analyzer.expr_ty(recv.id());
                            self.analyzer.disqualify_ty(recv_ty.as_ref(), true);
                        }
                        self.expr(&arg.value);
                    }
                    return;
                }
                // Method calls `d.foo(args)` pass `d` as whole-value `self`,
                // so never treat `call.left`'s dot receiver as a scalar field read.
                match call.left.kind() {
                    ExprKind::Access(parse::Access::Dot { left: recv, .. }) => {
                        self.expr(recv);
                    }
                    _ => self.expr(&call.left),
                }
                for arg in &call.arguments {
                    self.expr(&arg.value);
                }
            }
            Block(blk) => {
                self.block(blk);
            }
            If(i) => {
                self.expr(&i.condition);
                let before = self.state.clone();
                if let Some(pat) = &i.binding {
                    self.bind_pat_escaped(pat);
                }
                self.expr(&i.main_body);
                let after_then = self.state.clone();
                self.state = before;
                if let Some(else_e) = &i.else_expr {
                    self.expr(else_e);
                }
                self.join_state(&after_then);
            }
            Match(m) => {
                self.expr(&m.identity);
                let before = self.state.clone();
                let mut joined = before.clone();
                for c in &m.cases {
                    self.state = before.clone();
                    self.bind_pat_escaped(c.pat());
                    if let Some(g) = c.guard() {
                        self.expr(g);
                    }
                    self.expr(c.body());
                    for (&dec, &st) in &self.state {
                        if st == LocalOwnership::Escaped {
                            joined.insert(dec, LocalOwnership::Escaped);
                        }
                    }
                }
                self.state = joined;
            }
            Closure(cl) => {
                // Any local captured by this closure is aliased by the closure!
                for cap in self.analyzer.solver.closure_captures_for(expr.id()) {
                    self.mark_escaped(cap);
                }
                self.analyzer.run_body(&[], Some(&cl.body), false);
            }
            Collect(c) => self.expr(&c.value),
            Unwrap(u) => self.expr(&u.expr),
            Propagate(p) => self.expr(&p.expr),
            Return(r) => {
                if let Some(val) = &r.value {
                    self.expr(val);
                }
            }
            Raise(r) => self.expr(&r.value),
            Break(b) => {
                if let Some(val) = &b.value {
                    self.expr(val);
                }
            }
            Continue(_) | Poison(_) => {}
            Loop(l) => {
                // Two passes reach fixed-point over `{Fresh, Escaped}` for loop-carried escapes.
                for _ in 0..2 {
                    self.expr(&l.body);
                }
            }
            While(w) => {
                self.expr(&w.header);
                for _ in 0..2 {
                    let before = self.state.clone();
                    if let Some(pat) = &w.binding {
                        self.bind_pat_escaped(pat);
                    }
                    self.expr(&w.body);
                    self.expr(&w.header);
                    self.join_state(&before);
                }
            }
            For(f) => {
                self.expr(&f.iterator);
                self.bind_pat_escaped(&f.binding);
                for _ in 0..2 {
                    let before = self.state.clone();
                    self.expr(&f.body);
                    self.join_state(&before);
                }
            }
            Atom(a) => {
                for v in a.payload.values() {
                    self.expr(v);
                }
            }
            Absolve(a) => {
                self.expr(&a.left);
                self.expr(&a.handler);
            }
            Catch(c) => {
                self.expr(&c.body);
                self.expr(&c.handler);
            }
        }
    }
}

/// Pass 1: validate every explicit `value struct` / `struct S @value` as a
/// compile-time guarantee (at most four inline scalar fields) and
/// automatically infer `AdtFlags::IS_VALUE` for every plain user-defined
/// `struct` that is structurally eligible and free of reference-identity
/// mutation hazards.
fn check_value_structs(solver: &mut crate::Solver, asts: &[&parse::Ast]) -> crate::Result<()> {
    struct StructFinder {
        explicit: Vec<(NodeId, Location, String)>,
        plain: Vec<(NodeId, Location)>,
    }
    impl parse::Visitor for StructFinder {
        fn item(&mut self, item: &Item) {
            let ItemKind::Struct(s) = item.kind() else {
                return;
            };
            if item.attrs().iter().any(|a| a.name.lexeme == "value") {
                self.explicit
                    .push((s.name.id, s.name.location, s.name.lexeme.clone()));
            } else {
                self.plain.push((s.name.id, s.name.location));
            }
        }
    }

    let mut finder = StructFinder {
        explicit: Vec::new(),
        plain: Vec::new(),
    };
    for ast in asts {
        walk_stmts(ast.stmts(), &mut finder);
    }

    // 1. Explicit `value struct` / `struct S @value`: static guarantee!
    for (name_id, name_loc, name) in finder.explicit {
        let Some(&dec) = solver.node_decs.get(&name_id) else {
            continue;
        };
        let ty = Ty::Vid(solver.decs[dec].vid).normalized(solver);
        let Some(aid) = ty.as_adt().copied() else {
            continue;
        };
        // Phantom parameters such as the table in Ref<T> never reach
        // storage. The scalar check below still rejects fields of type T.
        let fields = struct_fields(solver, aid, name_loc);
        if fields.len() > MAX_VALUE_STRUCT_FIELDS {
            return Err(crate::errors::InvalidValueStructField {
                src: solver.src(name_loc),
                at: name_loc.into(),
                name,
                field: format!("({} fields)", fields.len()),
                ty: format!("at most {MAX_VALUE_STRUCT_FIELDS} inline fields supported"),
            }
            .into());
        }
        for (fname, fty, floc) in fields {
            if !is_inline_scalar_ty(solver, &fty) {
                return Err(crate::errors::InvalidValueStructField {
                    src: solver.src(floc),
                    at: floc.into(),
                    name,
                    field: fname,
                    ty: match &fty {
                        Ty::Param(_) => format!("generic parameter {fty}"),
                        _ => fty.to_string(),
                    },
                }
                .into());
            }
        }
        solver.adts[aid].flags |= AdtFlags::IS_VALUE;
    }

    // 2. Plain `struct`s: gather structurally eligible candidates for automatic unboxing.
    let mut candidates = FxHashSet::default();
    for (name_id, name_loc) in finder.plain {
        let Some(&dec) = solver.node_decs.get(&name_id) else {
            continue;
        };
        let ty = Ty::Vid(solver.decs[dec].vid).normalized(solver);
        let Some(aid) = ty.as_adt().copied() else {
            continue;
        };
        let adt = &solver.adts[aid];
        if adt.flags.intersects(
            AdtFlags::IS_VALUE
                | AdtFlags::IS_ENUM
                | AdtFlags::IS_MODULE
                | AdtFlags::IS_BUILTIN
                | AdtFlags::HAS_OPS,
        ) || adt.enum_of.is_some()
            || !adt.type_params.is_empty()
            || adt.name.starts_with('#')
            || adt.name == "__Cell"
        {
            continue;
        }
        let fields = struct_fields(solver, aid, name_loc);
        if fields.len() > MAX_VALUE_STRUCT_FIELDS {
            continue;
        }
        if fields.iter().all(|(_, fty, _)| is_inline_scalar_ty(solver, fty)) {
            candidates.insert(aid);
        }
    }

    if candidates.is_empty() {
        return Ok(());
    }

    // 3. Whole-program mutation & aliasing safety analysis.
    let (fail_closed, disqualified) = {
        let mut analyzer = AutoValueAnalyzer::new(solver, &candidates);
        for ast in asts {
            analyzer.run_body(ast.stmts(), None, true);
            if analyzer.fail_closed {
                break;
            }
        }
        (analyzer.fail_closed, analyzer.disqualified)
    };
    if !fail_closed {
        for aid in candidates {
            if !disqualified.contains(&aid) {
                solver.adts[aid].flags |= AdtFlags::IS_VALUE;
            }
        }
    }
    Ok(())
}

/// Static region-escape analyzer over one function or top-level statement stream.
struct RegionChecker<'a> {
    solver: &'a crate::Solver,
    /// Active lexical region stack: index `i` has region depth `i + 1`.
    regions: Vec<String>,
    /// For each local binding, the deepest region (`1..=N`) whose memory it may point into (`0` = heap).
    value_depth: FxHashMap<DecId, usize>,
    /// For each local binding, the region depth at which the binding itself was declared.
    decl_depth: FxHashMap<DecId, usize>,
    errors: Vec<crate::Error>,
}

impl<'a> RegionChecker<'a> {
    fn new(solver: &'a crate::Solver) -> Self {
        Self {
            solver,
            regions: Vec::new(),
            value_depth: FxHashMap::default(),
            decl_depth: FxHashMap::default(),
            errors: Vec::new(),
        }
    }

    fn current_depth(&self) -> usize {
        self.regions.len()
    }

    fn region_name(&self, depth: usize) -> String {
        if depth == 0 {
            String::new()
        } else {
            self.regions
                .get(depth - 1)
                .cloned()
                .unwrap_or_else(|| format!("r{depth}"))
        }
    }

    fn dec_of_expr(&self, expr: &Expr, ident: &parse::Ident) -> Option<DecId> {
        self.solver
            .node_decs
            .get(&expr.id())
            .or_else(|| self.solver.node_decs.get(&ident.id))
            .copied()
    }

    fn dec_of(&self, ident: &parse::Ident) -> Option<DecId> {
        self.solver.node_decs.get(&ident.id).copied()
    }

    fn expr_is_copy(&self, id: NodeId) -> bool {
        let Some(vid) = self.solver.node_to_vid.get(&id).copied() else {
            return false;
        };
        let ty = Ty::Vid(vid).normalized(self.solver);
        is_copy_value_ty(self.solver, &ty)
    }

    fn push_escape(&mut self, at: Location, depth: usize, reason: impl Into<String>) {
        if self.errors.is_empty() && depth > 0 {
            self.errors.push(
                crate::errors::RegionEscape {
                    src: self.solver.src(at),
                    at: at.into(),
                    region: self.region_name(depth),
                    reason: reason.into(),
                }
                .into(),
            );
        }
    }

    /// Root variable `DecId` of a place expression (`x`, `x.f`, `x[i]`).
    fn root_dec(&self, expr: &Expr) -> Option<DecId> {
        match expr.kind() {
            ExprKind::Ident(i) => self.dec_of_expr(expr, i),
            ExprKind::Access(Access::Dot { left, .. } | Access::Square { left, .. }) => {
                self.root_dec(left)
            }
            ExprKind::Grouping(g) => self.root_dec(&g.inner),
            _ => None,
        }
    }

    fn bind_pat(&mut self, pat: &Pat, val_depth: usize) {
        let cur = self.current_depth();
        match pat.kind() {
            PatKind::Ident(ident) => {
                if let Some(dec) = self.dec_of(ident) {
                    self.decl_depth.insert(dec, cur);
                    let ty = Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver);
                    let effective = if is_copy_value_ty(self.solver, &ty) {
                        0
                    } else {
                        val_depth
                    };
                    self.value_depth.insert(dec, effective);
                }
            }
            PatKind::Tuple(ps) | PatKind::TupleVariant(_, ps) | PatKind::Or(ps) => {
                for p in ps {
                    self.bind_pat(p, val_depth);
                }
            }
            PatKind::Struct(_, fields) => {
                for (_, p) in fields {
                    self.bind_pat(p, val_depth);
                }
            }
            PatKind::NullBind(inner) => self.bind_pat(inner, val_depth),
            PatKind::Variant(_) | PatKind::Literal(_) | PatKind::Poison(_) => {}
        }
    }

    /// Returns the deepest region depth (`0` = heap/copy) that the value produced
    /// by `expr` may reference.
    fn expr(&mut self, expr: &Expr) -> usize {
        if !self.errors.is_empty() {
            return 0;
        }
        use ExprKind::*;
        let d = match expr.kind() {
            Ident(ident) => {
                let Some(dec) = self.dec_of_expr(expr, ident) else {
                    return 0;
                };
                self.value_depth.get(&dec).copied().unwrap_or(0)
            }
            Literal(lit) => self.literal(lit, expr.id()),
            Grouping(g) => self.expr(&g.inner),
            Unary(u) => self.expr(&u.right),
            Evaluation(e) => {
                self.expr(&e.left);
                self.expr(&e.right);
                0
            }
            Equality(e) => {
                self.expr(&e.left);
                self.expr(&e.right);
                0
            }
            In(i) => {
                self.expr(&i.left);
                self.expr(&i.right);
                0
            }
            Is(i) => {
                self.expr(&i.left);
                0
            }
            Logical(l) => {
                self.expr(&l.left);
                self.expr(&l.right);
                0
            }
            Coalescence(c) => {
                let a = self.expr(&c.left);
                let b = self.expr(&c.right);
                a.max(b)
            }
            Range(r) => {
                self.expr(&r.start);
                self.expr(&r.end);
                0
            }
            FString(f) => {
                for p in &f.parts {
                    if let FStringPart::Expr(e) = p {
                        self.expr(e);
                    }
                }
                0
            }
            Access(acc) => match acc {
                parse::Access::Identity { .. } | parse::Access::DoubleColon { .. } => 0,
                parse::Access::Dot { left, .. } => {
                    let ld = self.expr(left);
                    if self.expr_is_copy(expr.id()) { 0 } else { ld }
                }
                parse::Access::Square { left, key, .. } => {
                    let ld = self.expr(left);
                    self.expr(key);
                    if self.expr_is_copy(expr.id()) { 0 } else { ld }
                }
            },
            Call(call) => self.call(call, expr.id()),
            Block(blk) => self.block(blk, expr.id(), expr.location()),
            If(i) => {
                let cd = self.expr(&i.condition);
                if let Some(pat) = &i.binding {
                    self.bind_pat(pat, cd);
                }
                let td = self.expr(&i.main_body);
                let ed = i.else_expr.as_ref().map(|e| self.expr(e)).unwrap_or(0);
                td.max(ed)
            }
            Match(m) => {
                let sd = self.expr(&m.identity);
                let mut out = 0usize;
                for c in &m.cases {
                    self.bind_pat(c.pat(), sd);
                    if let Some(g) = c.guard() {
                        self.expr(g);
                    }
                    out = out.max(self.expr(c.body()));
                }
                out
            }
            Closure(cl) => {
                let body_depth = self.expr(&cl.body);
                // If closure captures any binding from an active region, tag the closure
                // with that region depth so it cannot escape the region!
                let cap_depth = self
                    .solver
                    .closure_captures_for(expr.id())
                    .into_iter()
                    .filter_map(|d| self.value_depth.get(&d).copied())
                    .max()
                    .unwrap_or(0);
                body_depth.max(cap_depth)
            }
            Collect(c) => self.expr(&c.value),
            Unwrap(u) => self.expr(&u.expr),
            Propagate(p) => self.expr(&p.expr),
            Return(r) => {
                if let Some(val) = &r.value {
                    let vd = self.expr(val);
                    if vd > 0 {
                        self.push_escape(
                            val.location(),
                            vd,
                            format!(
                                "cannot return a value from region `{}` out of the function",
                                self.region_name(vd)
                            ),
                        );
                    }
                }
                0
            }
            Raise(r) => {
                let vd = self.expr(&r.value);
                if vd > 0 {
                    self.push_escape(
                        r.value.location(),
                        vd,
                        format!(
                            "cannot raise a value allocated inside region `{}`",
                            self.region_name(vd)
                        ),
                    );
                }
                0
            }
            Break(b) => {
                if let Some(val) = &b.value {
                    let vd = self.expr(val);
                    if vd > 0 {
                        self.push_escape(
                            val.location(),
                            vd,
                            format!(
                                "cannot break with a value allocated inside region `{}`",
                                self.region_name(vd)
                            ),
                        );
                    }
                }
                0
            }
            Continue(_) | Poison(_) => 0,
            Loop(l) => {
                self.expr(&l.body);
                0
            }
            While(w) => {
                let hd = self.expr(&w.header);
                if let Some(pat) = &w.binding {
                    self.bind_pat(pat, hd);
                }
                self.expr(&w.body);
                0
            }
            For(f) => {
                let it = self.expr(&f.iterator);
                self.bind_pat(&f.binding, it);
                self.expr(&f.body);
                0
            }
            Atom(a) => {
                let mut d = 0;
                for v in a.payload.values() {
                    d = d.max(self.expr(v));
                }
                d
            }
            Absolve(a) => {
                let ld = self.expr(&a.left);
                let hd = self.expr(&a.handler);
                ld.max(hd)
            }
            Catch(c) => {
                let ld = self.expr(&c.body);
                let hd = self.expr(&c.handler);
                ld.max(hd)
            }
        };
        if self.expr_is_copy(expr.id()) { 0 } else { d }
    }

    fn literal(&mut self, lit: &Literal, expr_id: NodeId) -> usize {
        let mut child_depth = 0usize;
        match lit {
            Literal::Array(es) | Literal::Tuple(es) => {
                for e in es {
                    child_depth = child_depth.max(self.expr(e));
                }
            }
            Literal::Record(fs) => {
                for (_, v) in fs {
                    child_depth = child_depth.max(self.expr(v));
                }
            }
            Literal::Struct(s) => {
                self.expr(&s.name);
                for (_, v) in &s.fields {
                    child_depth = child_depth.max(self.expr(v));
                }
                if let Some(b) = &s.base {
                    child_depth = child_depth.max(self.expr(b));
                }
                if self.expr_is_copy(expr_id) {
                    return 0;
                }
                // Struct constructed inside an active region lives in that region!
                return self.current_depth().max(child_depth);
            }
            _ => return 0,
        }
        if self.expr_is_copy(expr_id) {
            0
        } else {
            child_depth
        }
    }

    fn call(&mut self, call: &parse::Call, expr_id: NodeId) -> usize {
        let callee_depth = self.expr(&call.left);
        let mut arg_depths = Vec::with_capacity(call.arguments.len());
        for arg in &call.arguments {
            arg_depths.push((arg.value.location(), self.expr(&arg.value)));
        }
        // Check mutating collection methods (`outer.push(region_val)` / `outer.insert(...)`)
        if let ExprKind::Access(Access::Dot { left, right, .. }) = call.left.kind()
            && let Some(method) = right.as_ident()
            && matches!(method.lexeme.as_str(), "push" | "insert" | "set")
            && let Some(recv_dec) = self.root_dec(left)
        {
            let target_decl = self.decl_depth.get(&recv_dec).copied().unwrap_or(0);
            for (loc, ad) in &arg_depths {
                if *ad > target_decl {
                    self.push_escape(
                        *loc,
                        *ad,
                        format!(
                            "cannot store a value from region `{}` into an outer collection",
                            self.region_name(*ad)
                        ),
                    );
                }
            }
        }
        if self.expr_is_copy(expr_id) {
            return 0;
        }
        // A struct/tuple-struct constructor called inside an active region allocates in that region!
        let is_ctor_call = is_struct_ctor_call(self.solver, call, expr_id);
        let max_arg = arg_depths.iter().map(|&(_, d)| d).max().unwrap_or(0);
        if is_ctor_call {
            self.current_depth().max(max_arg)
        } else {
            callee_depth.max(max_arg)
        }
    }

    fn block(&mut self, block: &parse::Block, block_id: NodeId, block_loc: Location) -> usize {
        let region_name = self.solver.region_blocks.get(&block_id).cloned();
        let entered_depth = if let Some(name) = region_name {
            self.regions.push(name);
            Some(self.regions.len())
        } else {
            None
        };

        for stmt in &block.body {
            self.stmt(stmt);
            if !self.errors.is_empty() {
                break;
            }
        }
        let yield_depth = if self.errors.is_empty()
            && let Some(yielded) = &block.yielded_expr
        {
            let yd = self.expr(yielded);
            if let Some(r_depth) = entered_depth
                && yd >= r_depth
            {
                self.push_escape(
                    yielded.location(),
                    yd,
                    format!(
                        "cannot yield a value allocated inside region `{}` past its block exit",
                        self.region_name(yd)
                    ),
                );
            }
            yd
        } else {
            0
        };

        if let Some(r_depth) = entered_depth {
            if yield_depth >= r_depth && self.errors.is_empty() {
                self.push_escape(
                    block_loc,
                    yield_depth,
                    format!(
                        "value allocated in region `{}` escapes block",
                        self.region_name(yield_depth)
                    ),
                );
            }
            self.regions.pop();
        }
        if entered_depth.is_some() {
            // Anything that escaped was already flagged; valid returns are scalar/outer.
            yield_depth.min(self.current_depth())
        } else {
            yield_depth
        }
    }

    fn stmt(&mut self, stmt: &Stmt) {
        if !self.errors.is_empty() {
            return;
        }
        match stmt.kind() {
            StmtKind::Let(l) => {
                let rd = self.expr(&l.right);
                if let Some(else_br) = &l.else_branch {
                    self.expr(else_br);
                }
                self.bind_pat(&l.left, rd);
            }
            StmtKind::Expr(e) => {
                self.expr(e);
            }
            StmtKind::Assignment(a) => {
                let rd = self.expr(&a.right);
                if let Some(lhs_dec) = self.root_dec(&a.left) {
                    let target_decl = self.decl_depth.get(&lhs_dec).copied().unwrap_or(0);
                    if rd > target_decl {
                        self.push_escape(
                            a.right.location(),
                            rd,
                            format!(
                                "cannot assign a value from region `{}` into an outer binding",
                                self.region_name(rd)
                            ),
                        );
                    } else if matches!(a.left.kind(), ExprKind::Ident(_)) {
                        self.value_depth.insert(lhs_dec, rd);
                    }
                } else {
                    self.expr(&a.left);
                }
            }
            StmtKind::Item(item) => {
                if let ItemKind::Function(f) = item.kind() {
                    let mut inner = RegionChecker::new(self.solver);
                    for p in &f.parameters {
                        inner.bind_pat(&p.left, 0);
                    }
                    inner.expr(&f.body);
                    if let Some(err) = inner.errors.into_iter().next() {
                        self.errors.push(err);
                    }
                }
            }
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }
}

/// Run value-struct validation (`AdtFlags::IS_VALUE`) and static region-escape
/// analysis after type solving.
pub(crate) fn check(solver: &mut crate::Solver, asts: &[&parse::Ast]) -> crate::Result<()> {
    check_value_structs(solver, asts)?;
    if solver.region_blocks.is_empty() {
        return Ok(());
    }
    let mut checker = RegionChecker::new(solver);
    for ast in asts {
        for stmt in ast.own_stmts() {
            checker.stmt(stmt);
            if let Some(err) = checker.errors.drain(..).next() {
                return Err(err);
            }
        }
    }
    Ok(())
}
