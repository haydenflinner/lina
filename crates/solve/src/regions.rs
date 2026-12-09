//! Value struct validation (`value struct` / `#[value] struct`) and static
//! region-escape checking (`region r { ... }`).
//!
//! 1. **Unboxed Value Structs**: marks `AdtFlags::IS_VALUE` on structs declared
//!    with `value struct` or `#[value]` and verifies every field is an unboxed
//!    scalar (`int`, `float`, `bool`, `dec`) with at most 4 fields so the runtime
//!    can store them inline inside `Val::InlineStruct` with zero GC allocation.
//! 2. **Scoped Region Arenas**: checks every lexical `region r { ... }` block so
//!    non-scalar, non-value instances allocated inside `r` cannot escape `r` via:
//!    - yielding from the region block,
//!    - returning from an enclosing function,
//!    - assigning to an outer binding, outer field, or outer index,
//!    - pushing/inserting into an outer collection, or
//!    - capturing in an escaping closure.
//!    Scalars and `value struct`s copy by value and may return freely out of any region.

use crate::{
    FxHashMap,
    components::{AdtFlags, DecId, Ty, TyExt},
};
use parse::{
    Access, Expr, ExprKind, FStringPart, Item, ItemKind, Literal, NodeId, Stmt, StmtKind,
    components::{Pat, PatKind},
    walk_stmts,
};
use shared::{Located, Location};

const MAX_VALUE_STRUCT_FIELDS: usize = 4;

fn is_inline_scalar_ty(solver: &crate::Solver, ty: &Ty) -> bool {
    let norm = ty.clone().normalized(solver);
    match norm.ungraded() {
        Ty::Unit | Ty::Never | Ty::Null | Ty::Bool | Ty::Int | Ty::Float => true,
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
        Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
            let adt = &solver.adts[*aid];
            adt.name == "dec" || adt.flags.contains(AdtFlags::IS_VALUE)
        }
        _ => false,
    }
}

/// Pass 1: find every `value struct` / `#[value] struct`, mark `AdtFlags::IS_VALUE`,
/// and validate that every field is an unboxed scalar (`<= 4` fields).
fn check_value_structs(solver: &mut crate::Solver, asts: &[&parse::Ast]) -> crate::Result<()> {
    struct ValueStructFinder {
        candidates: Vec<(NodeId, Location, String)>,
    }
    impl parse::Visitor for ValueStructFinder {
        fn item(&mut self, item: &Item) {
            let ItemKind::Struct(s) = item.kind() else {
                return;
            };
            if item.attrs().iter().any(|a| a.name.lexeme == "value") {
                self.candidates
                    .push((s.name.id, s.name.location, s.name.lexeme.clone()));
            }
        }
    }

    let mut finder = ValueStructFinder {
        candidates: Vec::new(),
    };
    for ast in asts {
        walk_stmts(ast.stmts(), &mut finder);
    }

    for (name_id, name_loc, name) in finder.candidates {
        let Some(&dec) = solver.node_decs.get(&name_id) else {
            continue;
        };
        let ty = Ty::Vid(solver.decs[dec].vid).normalized(solver);
        let Some(aid) = ty.as_adt().copied() else {
            continue;
        };
        let fields: Vec<(String, Ty, Location)> = match solver.adts[aid].try_as_struct() {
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
        };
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
                    ty: fty.to_string(),
                }
                .into());
            }
        }
        solver.adts[aid].flags |= AdtFlags::IS_VALUE;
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
            ExprKind::Ident(i) => self.dec_of(i),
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
                let Some(dec) = self.dec_of(ident) else {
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
        // A tuple-struct constructor called inside an active region allocates in that region!
        let is_ctor_call = self
            .solver
            .node_to_vid
            .get(&call.left.id())
            .map(|&v| Ty::Vid(v).normalized(self.solver))
            .is_some_and(|t| matches!(t, Ty::Fn(h) if h.is_ctor));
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
