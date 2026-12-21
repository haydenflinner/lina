//! Blood #4 `grade = 1` linear resource checker (`linear struct` / `linear enum`).
//!
//! Enforces exact single consumption on every control-flow path for types
//! declared with `linear struct`, `linear enum`, or `@linear`, plus any struct,
//! enum, tuple, `Option`, or `Result` that transitively contains a linear value.
//!
//! Obligation duality with Hylo `inout`:
//! - A `linear` binding is an owned obligation: it must be consumed exactly once
//!   before leaving scope, returning early, or being overwritten.
//! - An exclusive `inout` borrow (`&x`, `inout` parameter, or `inout self`
//!   method call) verifies the binding is still live without consuming it, so
//!   callers can mutate a linear handle repeatedly and then consume it once via
//!   `move x`, `match move x { ... }`, or a consuming call.
//!
//! Arbitrary substructural grades beyond `grade = 1` remain in `exact_grades.rs`.

use crate::{
    FxHashMap, FxHashSet, Solver,
    components::{AdtFlags, AdtId, DecId, DecKind, Ty, TyExt, Variant},
    errors::{LinearBranchMismatch, LinearDoubleUse, LinearLoopMove, LinearUnconsumed},
};
use miette::{NamedSource, SourceSpan};
use parse::{
    Access, Expr, ExprKind, FStringPart, Item, ItemKind, Literal, NodeId, Stmt, StmtKind,
    components::{Pat, PatKind},
    walk_stmts,
};
use shared::{Located, Location};
use std::sync::Arc;

#[derive(Clone, Debug)]
enum UseState {
    Live,
    Moved(Location),
}

#[derive(Clone, Debug)]
struct LinearBinding {
    name: String,
    decl_at: Location,
    scope_depth: usize,
    state: UseState,
}

#[derive(Clone, Debug, Default)]
struct FlowState {
    bindings: FxHashMap<DecId, LinearBinding>,
    /// Preserves source declaration order for deterministic diagnostics.
    order: Vec<DecId>,
}

impl FlowState {
    fn insert(&mut self, dec: DecId, name: String, decl_at: Location, scope_depth: usize) {
        if !self.bindings.contains_key(&dec) {
            self.order.push(dec);
        }
        self.bindings.insert(
            dec,
            LinearBinding {
                name,
                decl_at,
                scope_depth,
                state: UseState::Live,
            },
        );
    }

    fn get(&self, dec: DecId) -> Option<&LinearBinding> {
        self.bindings.get(&dec)
    }

    fn get_mut(&mut self, dec: DecId) -> Option<&mut LinearBinding> {
        self.bindings.get_mut(&dec)
    }

    fn live_bindings(&self) -> Vec<(DecId, String, Location)> {
        self.order
            .iter()
            .filter_map(|&dec| {
                let info = self.bindings.get(&dec)?;
                matches!(info.state, UseState::Live).then(|| (dec, info.name.clone(), info.decl_at))
            })
            .collect()
    }

    fn pop_scope(&mut self, scope_depth: usize) -> Vec<(String, Location)> {
        let mut unconsumed = Vec::new();
        let mut kept = Vec::with_capacity(self.order.len());
        for &dec in &self.order {
            let remove = self
                .bindings
                .get(&dec)
                .is_some_and(|info| info.scope_depth >= scope_depth);
            if remove {
                if let Some(info) = self.bindings.remove(&dec)
                    && matches!(info.state, UseState::Live)
                {
                    unconsumed.push((info.name, info.decl_at));
                }
            } else {
                kept.push(dec);
            }
        }
        self.order = kept;
        unconsumed
    }
}

/// Optional secondary span only when both locations live in the same file.
fn same_file_span(target: Location, other: Location) -> Option<SourceSpan> {
    (target.file_id == other.file_id).then(|| other.into())
}

/// Mark `AdtFlags::IS_LINEAR` on every `linear struct` / `linear enum` (`@linear`).
// r[impl lina.blood4.linear-types]
struct LinearAdtMarker<'a> {
    solver: &'a mut Solver,
    found_any: bool,
}

impl<'a> parse::Visitor for LinearAdtMarker<'a> {
    fn item(&mut self, item: &Item) {
        if !parse::linear::has_linear_attr(item.attrs()) {
            return;
        }
        let name_id = match item.kind() {
            ItemKind::Struct(s) => s.name.id,
            ItemKind::Enum(e) => e.head.id,
            _ => return,
        };
        if let Some(&dec) = self.solver.node_decs.get(&name_id)
            && let DecKind::Adt(aid) = self.solver.decs[dec].kind
        {
            self.solver.adts[aid].flags |= AdtFlags::IS_LINEAR;
            self.found_any = true;
        }
    }
}

/// Returns true when `ty` is a `grade = 1` linear type or transitively contains one.
// r[impl lina.blood4.linear-types]
pub(crate) fn is_linear_ty(solver: &Solver, ty: &Ty) -> bool {
    let mut visited = FxHashSet::default();
    is_linear_ty_inner(solver, ty, &mut visited)
}

fn is_linear_ty_inner(solver: &Solver, ty: &Ty, visited: &mut FxHashSet<AdtId>) -> bool {
    let norm = ty.clone().normalized(solver);
    match &norm {
        Ty::Graded(inner, grade) => grade.is_linear() || is_linear_ty_inner(solver, inner, visited),
        Ty::Tuple(members) => members
            .iter()
            .any(|m| is_linear_ty_inner(solver, m, visited)),
        Ty::Option(inner) | Ty::Result(inner) => is_linear_ty_inner(solver, inner, visited),
        Ty::Adt(aid, args) | Ty::Identity(aid, args) => {
            if solver.adts[*aid].flags.contains(AdtFlags::IS_LINEAR) {
                return true;
            }
            if args.iter().any(|a| is_linear_ty_inner(solver, a, visited)) {
                return true;
            }
            adt_contains_linear(solver, *aid, visited)
        }
        _ => false,
    }
}

fn adt_contains_linear(solver: &Solver, aid: AdtId, visited: &mut FxHashSet<AdtId>) -> bool {
    if !visited.insert(aid) {
        return false;
    }
    let adt = &solver.adts[aid];
    let found = adt.variants.values().any(|variant| match variant {
        Variant::Struct(sv) => sv
            .fields
            .values()
            .any(|f| is_linear_ty_inner(solver, &f.ty, visited)),
        Variant::Tuple(tv) => tv
            .members
            .iter()
            .any(|m| is_linear_ty_inner(solver, m, visited)),
    });
    visited.remove(&aid);
    found
}

/// Merged explicit `move` and `match move` node markers across all parsed ASTs.
struct CombinedLinearMeta {
    moves: FxHashSet<NodeId>,
    match_moves: FxHashSet<NodeId>,
}

impl CombinedLinearMeta {
    fn from_asts(asts: &[&parse::Ast]) -> Self {
        let mut moves = FxHashSet::default();
        let mut match_moves = FxHashSet::default();
        for ast in asts {
            let meta = ast.linear_meta();
            moves.extend(meta.move_exprs());
            match_moves.extend(meta.match_moves());
        }
        Self { moves, match_moves }
    }

    fn is_move(&self, id: NodeId) -> bool {
        self.moves.contains(&id)
    }

    fn is_match_move(&self, id: NodeId) -> bool {
        self.match_moves.contains(&id)
    }
}

struct LoopFrame {
    /// Bindings that already existed before entering the loop (or closure).
    outer_decs: FxHashSet<DecId>,
    /// Label describing why moving an outer binding is invalid here.
    is_closure: bool,
}

struct LinearChecker<'a> {
    solver: &'a Solver,
    meta: &'a CombinedLinearMeta,
    errors: Vec<crate::Error>,
    frames: Vec<LoopFrame>,
}

impl<'a> LinearChecker<'a> {
    fn new(solver: &'a Solver, meta: &'a CombinedLinearMeta) -> Self {
        Self {
            solver,
            meta,
            errors: Vec::new(),
            frames: Vec::new(),
        }
    }

    fn src(&self, at: Location) -> NamedSource<Arc<str>> {
        self.solver.src(at)
    }

    fn push_error(&mut self, err: crate::Error) {
        if self.errors.is_empty() {
            self.errors.push(err);
        }
    }

    fn dec_of_ident(&self, ident: &parse::Ident) -> Option<DecId> {
        self.solver.node_decs.get(&ident.id).copied()
    }

    fn node_is_linear(&self, id: NodeId) -> bool {
        let Some(&vid) = self.solver.node_to_vid.get(&id) else {
            return false;
        };
        is_linear_ty(self.solver, &Ty::Vid(vid))
    }

    fn dec_is_linear(&self, dec: DecId) -> bool {
        is_linear_ty(self.solver, &Ty::Vid(self.solver.decs[dec].vid))
    }

    fn is_borrow_call(expr: &Expr) -> Option<&Expr> {
        let ExprKind::Call(call) = expr.kind() else {
            return None;
        };
        let is_borrow = call
            .left
            .as_ident()
            .is_some_and(|i| i.lexeme == "__borrow_place");
        if is_borrow {
            call.arguments.first().map(|a| &a.value)
        } else {
            None
        }
    }

    /// Root identifier of a place expression (`x`, `x.f`, `x[i]`).
    fn root_place_ident(expr: &Expr) -> Option<&parse::Ident> {
        match expr.kind() {
            ExprKind::Ident(ident) => Some(ident),
            ExprKind::Grouping(g) => Self::root_place_ident(&g.inner),
            ExprKind::Access(Access::Dot { left, .. } | Access::Square { left, .. }) => {
                Self::root_place_ident(left)
            }
            _ => None,
        }
    }

    fn outer_frame_for(&self, dec: DecId) -> Option<&LoopFrame> {
        self.frames
            .iter()
            .rev()
            .find(|frame| frame.outer_decs.contains(&dec))
    }

    /// Verify a linear binding is still live without consuming it (`inout` borrow / scalar field read).
    // r[impl lina.blood4.consumption]
    fn check_borrow_ident(&mut self, ident: &parse::Ident, state: &FlowState) {
        let Some(dec) = self.dec_of_ident(ident) else {
            return;
        };
        let Some(binding) = state.get(dec) else {
            return;
        };
        if let UseState::Moved(prior) = binding.state {
            self.push_error(
                LinearDoubleUse {
                    src: self.src(ident.location),
                    at: ident.location.into(),
                    prior_move: same_file_span(ident.location, prior),
                    name: binding.name.clone(),
                }
                .into(),
            );
        }
    }

    /// Consume a linear binding (explicit `move`, consuming call, return, let-rebind, `match move`).
    // r[impl lina.blood4.consumption]
    fn consume_ident(&mut self, ident: &parse::Ident, at: Location, state: &mut FlowState) {
        let Some(dec) = self.dec_of_ident(ident) else {
            return;
        };
        let Some(binding) = state.get(dec) else {
            return;
        };
        let name = binding.name.clone();
        let decl_at = binding.decl_at;
        if let UseState::Moved(prior) = binding.state {
            self.push_error(
                LinearDoubleUse {
                    src: self.src(at),
                    at: at.into(),
                    prior_move: same_file_span(at, prior),
                    name,
                }
                .into(),
            );
            return;
        }
        if let Some(frame) = self.outer_frame_for(dec) {
            let context = if frame.is_closure {
                "inside a closure"
            } else {
                "inside a loop"
            };
            self.push_error(
                LinearLoopMove {
                    src: self.src(at),
                    at: at.into(),
                    declared_at: same_file_span(at, decl_at),
                    name,
                    context,
                }
                .into(),
            );
            return;
        }
        if let Some(entry) = state.get_mut(dec) {
            entry.state = UseState::Moved(at);
        }
    }

    fn report_unconsumed(&mut self, unconsumed: Vec<(String, Location)>, context: &str) {
        if let Some((name, decl_at)) = unconsumed.into_iter().next() {
            self.push_error(
                LinearUnconsumed {
                    src: self.src(decl_at),
                    at: decl_at.into(),
                    name,
                    context: context.to_owned(),
                }
                .into(),
            );
        }
    }

    fn bind_pat(&mut self, pat: &Pat, scope_depth: usize, state: &mut FlowState) {
        for leaf in pat.bound_leaves() {
            let PatKind::Ident(ident) = leaf.kind() else {
                continue;
            };
            if ident.lexeme == "_" {
                continue;
            }
            let Some(dec) = self.dec_of_ident(ident) else {
                continue;
            };
            // `inout` parameters are borrowed exclusively, not owned obligations.
            if self.solver.inout_decs.contains(&dec) {
                continue;
            }
            if self.dec_is_linear(dec) {
                state.insert(dec, ident.lexeme.clone(), ident.location, scope_depth);
            }
        }
    }

    /// Reconcile outer linear bindings after two non-diverging branches.
    fn merge_states(&mut self, outer_order: &[DecId], left: &mut FlowState, right: &FlowState) {
        for &dec in outer_order {
            let (Some(l_info), Some(r_info)) = (left.get(dec), right.get(dec)) else {
                continue;
            };
            match (&l_info.state, &r_info.state) {
                (UseState::Live, UseState::Live) | (UseState::Moved(_), UseState::Moved(_)) => {}
                (UseState::Moved(consumed), UseState::Live)
                | (UseState::Live, UseState::Moved(consumed)) => {
                    self.push_error(
                        LinearBranchMismatch {
                            src: self.src(l_info.decl_at),
                            at: l_info.decl_at.into(),
                            consumed_at: same_file_span(l_info.decl_at, *consumed),
                            name: l_info.name.clone(),
                        }
                        .into(),
                    );
                }
            }
        }
    }

    fn check_function(&mut self, function: &parse::item::Function) {
        let mut state = FlowState::default();
        for param in &function.parameters {
            self.bind_pat(&param.left, 0, &mut state);
        }
        let body_returns_linear = self.node_is_linear(function.body.id());
        let diverges = self.check_expr(&function.body, body_returns_linear, 0, &mut state);
        if !diverges {
            let unconsumed = state.pop_scope(0);
            self.report_unconsumed(unconsumed, &format!("`{}` returns", function.name.lexeme));
        }
    }

    fn check_top_level(&mut self, ast: &parse::Ast) {
        let mut state = FlowState::default();
        for stmt in ast.own_stmts() {
            if matches!(stmt.kind(), StmtKind::Item(_)) {
                continue;
            }
            if self.check_stmt(stmt, 0, &mut state) {
                break;
            }
        }
        let unconsumed = state.pop_scope(0);
        self.report_unconsumed(unconsumed, "the end of the module");
    }

    fn check_stmts(&mut self, stmts: &[Stmt], scope_depth: usize, state: &mut FlowState) -> bool {
        let mut diverges = false;
        for stmt in stmts {
            if diverges {
                break;
            }
            diverges = self.check_stmt(stmt, scope_depth, state);
        }
        diverges
    }

    fn check_stmt(&mut self, stmt: &Stmt, scope_depth: usize, state: &mut FlowState) -> bool {
        match stmt.kind() {
            StmtKind::Let(let_stmt) => {
                let rhs_is_linear = self.node_is_linear(let_stmt.right.id());
                if let Some(else_branch) = &let_stmt.else_branch {
                    let mut else_state = state.clone();
                    let rhs_div =
                        self.check_expr(&let_stmt.right, rhs_is_linear, scope_depth, state);
                    let else_div =
                        self.check_expr(else_branch, false, scope_depth + 1, &mut else_state);
                    let unconsumed = else_state.pop_scope(scope_depth + 1);
                    if !else_div {
                        self.report_unconsumed(unconsumed, "leaving the `else` branch");
                    }
                    if rhs_div {
                        return true;
                    }
                } else if self.check_expr(&let_stmt.right, rhs_is_linear, scope_depth, state) {
                    return true;
                }
                self.bind_pat(&let_stmt.left, scope_depth, state);
                false
            }
            StmtKind::Assignment(assign) => {
                let rhs_is_linear = self.node_is_linear(assign.right.id());
                if self.check_expr(&assign.right, rhs_is_linear, scope_depth, state) {
                    return true;
                }
                if let Some(ident) = assign.left.as_ident() {
                    if let Some(dec) = self.dec_of_ident(ident)
                        && let Some(entry) = state.get_mut(dec)
                    {
                        match entry.state {
                            UseState::Live => {
                                let name = entry.name.clone();
                                let decl_at = entry.decl_at;
                                self.push_error(
                                    LinearUnconsumed {
                                        src: self.src(ident.location),
                                        at: decl_at.into(),
                                        name,
                                        context: "overwriting this binding".to_owned(),
                                    }
                                    .into(),
                                );
                            }
                            UseState::Moved(_) => {
                                entry.state = UseState::Live;
                            }
                        }
                    }
                } else {
                    self.check_place_read(&assign.left, scope_depth, state);
                }
                false
            }
            StmtKind::Expr(expr) => {
                let consumes_self = self.meta.is_move(expr.id());
                let diverges = self.check_expr(expr, consumes_self, scope_depth, state);
                if !diverges && self.node_is_linear(expr.id()) {
                    self.push_error(
                        LinearUnconsumed {
                            src: self.src(expr.location()),
                            at: expr.location().into(),
                            name: "<value>".to_owned(),
                            context: "discarding this linear value".to_owned(),
                        }
                        .into(),
                    );
                }
                diverges
            }
            StmtKind::Item(_) => false,
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => false,
        }
    }

    fn check_place_read(&mut self, expr: &Expr, scope_depth: usize, state: &mut FlowState) {
        match expr.kind() {
            ExprKind::Ident(ident) => self.check_borrow_ident(ident, state),
            ExprKind::Grouping(g) => self.check_place_read(&g.inner, scope_depth, state),
            ExprKind::Access(Access::Dot { left, .. }) => {
                self.check_place_read(left, scope_depth, state);
            }
            ExprKind::Access(Access::Square { left, key, .. }) => {
                self.check_place_read(left, scope_depth, state);
                self.check_expr(key, false, scope_depth, state);
            }
            _ => {
                self.check_expr(expr, false, scope_depth, state);
            }
        }
    }

    fn check_expr(
        &mut self,
        expr: &Expr,
        consume: bool,
        scope_depth: usize,
        state: &mut FlowState,
    ) -> bool {
        let must_consume = consume || self.meta.is_move(expr.id());

        // Exclusive Hylo `inout` borrow (`&place`): verify liveness, do NOT consume.
        if let Some(place) = Self::is_borrow_call(expr) {
            self.check_place_read(place, scope_depth, state);
            return false;
        }

        match expr.kind() {
            ExprKind::Ident(ident) => {
                if must_consume {
                    self.consume_ident(ident, ident.location, state);
                } else {
                    self.check_borrow_ident(ident, state);
                }
                false
            }
            ExprKind::Grouping(g) => self.check_expr(&g.inner, must_consume, scope_depth, state),
            ExprKind::Block(block) => {
                let inner_depth = scope_depth + 1;
                let mut diverges = self.check_stmts(&block.body, inner_depth, state);
                if !diverges && let Some(tail) = &block.yielded_expr {
                    diverges = self.check_expr(tail, must_consume, inner_depth, state);
                }
                if !diverges {
                    let unconsumed = state.pop_scope(inner_depth);
                    self.report_unconsumed(unconsumed, "leaving this block");
                } else {
                    let _ = state.pop_scope(inner_depth);
                }
                diverges
            }
            ExprKind::Return(ret) => {
                if let Some(val) = &ret.value {
                    self.check_expr(val, true, scope_depth, state);
                }
                let live: Vec<(String, Location)> = state
                    .live_bindings()
                    .into_iter()
                    .map(|(_, name, loc)| (name, loc))
                    .collect();
                self.report_unconsumed(live, "early return");
                true
            }
            ExprKind::Raise(raise) => {
                self.check_expr(&raise.value, true, scope_depth, state);
                let live: Vec<(String, Location)> = state
                    .live_bindings()
                    .into_iter()
                    .map(|(_, name, loc)| (name, loc))
                    .collect();
                self.report_unconsumed(live, "raising an error");
                true
            }
            ExprKind::Break(brk) => {
                if let Some(val) = &brk.value {
                    self.check_expr(val, true, scope_depth, state);
                }
                if let Some(frame) = self.frames.last() {
                    let live: Vec<(String, Location)> = state
                        .live_bindings()
                        .into_iter()
                        .filter(|(dec, _, _)| !frame.outer_decs.contains(dec))
                        .map(|(_, name, loc)| (name, loc))
                        .collect();
                    self.report_unconsumed(live, "`break`");
                }
                true
            }
            ExprKind::Continue(_) => {
                if let Some(frame) = self.frames.last() {
                    let live: Vec<(String, Location)> = state
                        .live_bindings()
                        .into_iter()
                        .filter(|(dec, _, _)| !frame.outer_decs.contains(dec))
                        .map(|(_, name, loc)| (name, loc))
                        .collect();
                    self.report_unconsumed(live, "`continue`");
                }
                true
            }
            ExprKind::If(if_expr) => {
                let outer_order = state.order.clone();
                let cond_consumes = if_expr.binding.is_some();
                if self.check_expr(&if_expr.condition, cond_consumes, scope_depth, state) {
                    return true;
                }
                let mut then_state = state.clone();
                let mut else_state = state.clone();
                let then_depth = scope_depth + 1;
                if let Some(pat) = &if_expr.binding {
                    self.bind_pat(pat, then_depth, &mut then_state);
                }
                let then_div = self.check_expr(
                    &if_expr.main_body,
                    must_consume,
                    then_depth,
                    &mut then_state,
                );
                let then_unconsumed = then_state.pop_scope(then_depth);
                if !then_div {
                    self.report_unconsumed(then_unconsumed, "leaving the `if` branch");
                }
                let else_div = if let Some(else_expr) = &if_expr.else_expr {
                    let else_depth = scope_depth + 1;
                    let div = self.check_expr(else_expr, must_consume, else_depth, &mut else_state);
                    let else_unconsumed = else_state.pop_scope(else_depth);
                    if !div {
                        self.report_unconsumed(else_unconsumed, "leaving the `else` branch");
                    }
                    div
                } else {
                    false
                };
                match (then_div, else_div) {
                    (true, true) => true,
                    (true, false) => {
                        *state = else_state;
                        false
                    }
                    (false, true) => {
                        *state = then_state;
                        false
                    }
                    (false, false) => {
                        self.merge_states(&outer_order, &mut then_state, &else_state);
                        *state = then_state;
                        false
                    }
                }
            }
            ExprKind::Match(match_expr) => {
                // Explicit `match move` or matching a linear scrutinee moves ownership
                // into the match arms. Borrowing `match &x { ... }` is handled above.
                let is_match_move = self.meta.is_match_move(expr.id());
                let scrutinee_linear = self.node_is_linear(match_expr.identity.id());
                let scrutinee_consumes = is_match_move || scrutinee_linear;
                if self.check_expr(&match_expr.identity, scrutinee_consumes, scope_depth, state) {
                    return true;
                }
                let outer_order = state.order.clone();
                let mut merged: Option<FlowState> = None;
                for case in &match_expr.cases {
                    let mut arm_state = state.clone();
                    let arm_depth = scope_depth + 1;
                    self.bind_pat(case.pat(), arm_depth, &mut arm_state);
                    if let Some(guard) = case.guard() {
                        let _ = self.check_expr(guard, false, arm_depth, &mut arm_state);
                    }
                    let arm_div =
                        self.check_expr(case.body(), must_consume, arm_depth, &mut arm_state);
                    let arm_unconsumed = arm_state.pop_scope(arm_depth);
                    if !arm_div {
                        self.report_unconsumed(arm_unconsumed, "leaving this `match` arm");
                        if let Some(prev) = &mut merged {
                            self.merge_states(&outer_order, prev, &arm_state);
                        } else {
                            merged = Some(arm_state);
                        }
                    }
                }
                if let Some(next_state) = merged {
                    *state = next_state;
                    false
                } else {
                    match_expr.panic_terminator || !match_expr.cases.is_empty()
                }
            }
            ExprKind::Loop(lp) => {
                let outer_decs: FxHashSet<DecId> = state.bindings.keys().copied().collect();
                self.frames.push(LoopFrame {
                    outer_decs,
                    is_closure: false,
                });
                let body_depth = scope_depth + 1;
                let mut body_state = state.clone();
                let _ = self.check_expr(&lp.body, false, body_depth, &mut body_state);
                let unconsumed = body_state.pop_scope(body_depth);
                self.report_unconsumed(unconsumed, "the end of the loop iteration");
                self.frames.pop();
                false
            }
            ExprKind::While(wh) => {
                let outer_decs: FxHashSet<DecId> = state.bindings.keys().copied().collect();
                self.frames.push(LoopFrame {
                    outer_decs,
                    is_closure: false,
                });
                let body_depth = scope_depth + 1;
                let mut body_state = state.clone();
                let cond_consumes = wh.binding.is_some();
                let _ = self.check_expr(&wh.header, cond_consumes, body_depth, &mut body_state);
                if let Some(pat) = &wh.binding {
                    self.bind_pat(pat, body_depth, &mut body_state);
                }
                let _ = self.check_expr(&wh.body, false, body_depth, &mut body_state);
                let unconsumed = body_state.pop_scope(body_depth);
                self.report_unconsumed(unconsumed, "the end of the `while` iteration");
                self.frames.pop();
                false
            }
            ExprKind::For(for_expr) => {
                let _ = self.check_expr(&for_expr.iterator, false, scope_depth, state);
                let outer_decs: FxHashSet<DecId> = state.bindings.keys().copied().collect();
                self.frames.push(LoopFrame {
                    outer_decs,
                    is_closure: false,
                });
                let body_depth = scope_depth + 1;
                let mut body_state = state.clone();
                self.bind_pat(&for_expr.binding, body_depth, &mut body_state);
                let _ = self.check_expr(&for_expr.body, false, body_depth, &mut body_state);
                let unconsumed = body_state.pop_scope(body_depth);
                self.report_unconsumed(unconsumed, "the end of the `for` iteration");
                self.frames.pop();
                false
            }
            ExprKind::Call(call) => {
                // Method calls with `inout self` borrow the receiver without consuming it.
                // Method calls taking owned `self` on a linear receiver consume it.
                let is_inout_self = self.solver.self_place_mints.contains_key(&expr.id());
                if let ExprKind::Access(Access::Dot { left, .. }) = call.left.kind() {
                    if is_inout_self {
                        self.check_place_read(left, scope_depth, state);
                    } else if self.node_is_linear(left.id()) {
                        let _ = self.check_expr(left, true, scope_depth, state);
                    } else {
                        let _ = self.check_expr(left, false, scope_depth, state);
                    }
                } else {
                    let _ = self.check_expr(&call.left, false, scope_depth, state);
                }
                for arg in &call.arguments {
                    let arg_is_borrow = Self::is_borrow_call(&arg.value).is_some();
                    let arg_consumes = !arg_is_borrow
                        && (self.meta.is_move(arg.value.id())
                            || self.node_is_linear(arg.value.id()));
                    if self.check_expr(&arg.value, arg_consumes, scope_depth, state) {
                        return true;
                    }
                }
                false
            }
            ExprKind::Access(access) => match access {
                Access::Dot { left, .. } => {
                    if must_consume {
                        if let Some(root) = Self::root_place_ident(left) {
                            self.consume_ident(root, expr.location(), state);
                        } else {
                            let _ = self.check_expr(left, true, scope_depth, state);
                        }
                    } else {
                        self.check_place_read(left, scope_depth, state);
                    }
                    false
                }
                Access::Square { left, key, .. } => {
                    if must_consume {
                        if let Some(root) = Self::root_place_ident(left) {
                            self.consume_ident(root, expr.location(), state);
                        } else {
                            let _ = self.check_expr(left, true, scope_depth, state);
                        }
                    } else {
                        self.check_place_read(left, scope_depth, state);
                    }
                    self.check_expr(key, false, scope_depth, state)
                }
                Access::DoubleColon { left, .. } => {
                    self.check_expr(left, false, scope_depth, state)
                }
                Access::Identity { right } => {
                    if must_consume {
                        self.consume_ident(right, right.location, state);
                    } else {
                        self.check_borrow_ident(right, state);
                    }
                    false
                }
            },
            ExprKind::Literal(lit) => match lit {
                Literal::Struct(sl) => {
                    for (_, field_expr) in &sl.fields {
                        let f_consumes = self.meta.is_move(field_expr.id())
                            || self.node_is_linear(field_expr.id());
                        if self.check_expr(field_expr, f_consumes, scope_depth, state) {
                            return true;
                        }
                    }
                    if let Some(base) = &sl.base {
                        let b_consumes =
                            self.meta.is_move(base.id()) || self.node_is_linear(base.id());
                        return self.check_expr(base, b_consumes, scope_depth, state);
                    }
                    false
                }
                Literal::Record(fields) => {
                    for (_, field_expr) in fields {
                        let f_consumes = self.meta.is_move(field_expr.id())
                            || self.node_is_linear(field_expr.id());
                        if self.check_expr(field_expr, f_consumes, scope_depth, state) {
                            return true;
                        }
                    }
                    false
                }
                Literal::Tuple(elems) | Literal::Array(elems) => {
                    for elem in elems {
                        let e_consumes =
                            self.meta.is_move(elem.id()) || self.node_is_linear(elem.id());
                        if self.check_expr(elem, e_consumes, scope_depth, state) {
                            return true;
                        }
                    }
                    false
                }
                Literal::True
                | Literal::False
                | Literal::Null
                | Literal::Unit
                | Literal::String(_)
                | Literal::Int(_)
                | Literal::Float(_)
                | Literal::Hex(_) => false,
            },
            ExprKind::Closure(closure) => {
                let outer_decs: FxHashSet<DecId> = state.bindings.keys().copied().collect();
                self.frames.push(LoopFrame {
                    outer_decs,
                    is_closure: true,
                });
                let mut inner_state = state.clone();
                let inner_depth = scope_depth + 1;
                for param in &closure.parameters {
                    self.bind_pat(&param.left, inner_depth, &mut inner_state);
                }
                let returns_linear = self.node_is_linear(closure.body.id());
                let div =
                    self.check_expr(&closure.body, returns_linear, inner_depth, &mut inner_state);
                let unconsumed = inner_state.pop_scope(inner_depth);
                if !div {
                    self.report_unconsumed(unconsumed, "the closure returns");
                }
                self.frames.pop();
                false
            }
            ExprKind::Unary(u) => self.check_expr(&u.right, false, scope_depth, state),
            ExprKind::Evaluation(e) => {
                self.check_expr(&e.left, false, scope_depth, state)
                    || self.check_expr(&e.right, false, scope_depth, state)
            }
            ExprKind::Equality(e) => {
                self.check_expr(&e.left, false, scope_depth, state)
                    || self.check_expr(&e.right, false, scope_depth, state)
            }
            ExprKind::Logical(l) => {
                self.check_expr(&l.left, false, scope_depth, state)
                    || self.check_expr(&l.right, false, scope_depth, state)
            }
            ExprKind::In(i) => {
                self.check_expr(&i.left, false, scope_depth, state)
                    || self.check_expr(&i.right, false, scope_depth, state)
            }
            ExprKind::Is(i) => self.check_expr(&i.left, false, scope_depth, state),
            ExprKind::Range(r) => {
                self.check_expr(&r.start, false, scope_depth, state)
                    || self.check_expr(&r.end, false, scope_depth, state)
            }
            ExprKind::Coalescence(c) => {
                self.check_expr(&c.left, must_consume, scope_depth, state)
                    || self.check_expr(&c.right, must_consume, scope_depth, state)
            }
            ExprKind::Absolve(a) => {
                self.check_expr(&a.left, must_consume, scope_depth, state)
                    || self.check_expr(&a.handler, false, scope_depth, state)
            }
            ExprKind::Catch(c) => {
                self.check_expr(&c.body, must_consume, scope_depth, state)
                    || self.check_expr(&c.handler, must_consume, scope_depth, state)
            }
            ExprKind::Propagate(p) => self.check_expr(&p.expr, must_consume, scope_depth, state),
            ExprKind::Unwrap(u) => self.check_expr(&u.expr, must_consume, scope_depth, state),
            ExprKind::Collect(c) => self.check_expr(&c.value, true, scope_depth, state),
            ExprKind::Atom(a) => {
                for v in a.payload.values() {
                    let v_consumes = self.meta.is_move(v.id()) || self.node_is_linear(v.id());
                    if self.check_expr(v, v_consumes, scope_depth, state) {
                        return true;
                    }
                }
                false
            }
            ExprKind::FString(fs) => {
                for part in &fs.parts {
                    if let FStringPart::Expr(inner) = part
                        && self.check_expr(inner, false, scope_depth, state)
                    {
                        return true;
                    }
                }
                false
            }
            ExprKind::Poison(_) => false,
        }
    }
}

struct LinearItems<'a, 'b> {
    checker: &'b mut LinearChecker<'a>,
}

impl<'a, 'b> parse::Visitor for LinearItems<'a, 'b> {
    fn item(&mut self, item: &Item) {
        let ItemKind::Function(function) = item.kind() else {
            return;
        };
        self.checker.check_function(function);
    }
}

/// Run Blood #4 `grade = 1` linear resource checking after type unification,
/// grades, and exact grades.
// r[impl lina.blood4.linear-types] r[impl lina.blood4.consumption]
pub(crate) fn check(solver: &mut Solver, asts: &[&parse::Ast]) -> crate::Result<()> {
    let mut marker = LinearAdtMarker {
        solver,
        found_any: false,
    };
    for ast in asts {
        walk_stmts(ast.stmts(), &mut marker);
    }
    let has_linear_adt = marker.found_any
        || solver
            .adts
            .iter()
            .any(|(_, adt)| adt.flags.contains(AdtFlags::IS_LINEAR));
    if !has_linear_adt {
        return Ok(());
    }

    let meta = CombinedLinearMeta::from_asts(asts);
    let mut checker = LinearChecker::new(solver, &meta);
    for ast in asts {
        let mut items = LinearItems {
            checker: &mut checker,
        };
        walk_stmts(ast.stmts(), &mut items);
        checker.check_top_level(ast);
    }
    if let Some(error) = checker.errors.into_iter().next() {
        Err(error)
    } else {
        Ok(())
    }
}
