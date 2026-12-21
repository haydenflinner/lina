//! Phase-2 quantitative usage-grade checker (Granule graded types + destructive moves).
//!
//! Grades live directly in [`shared::Ty::Graded`] and [`shared::FnParam::grade`]
//! (via `T use 1`, `T use 0..1`, `T use linear`, `T use affine`, or `@grade(x, "lo..hi")`).
//!
//! Semantics enforced:
//! - Interval semiring `(lo..hi)` over `N ∪ {∞}`: sequential composition adds,
//!   branches take the interval hull `(min lo, max hi)`, local closures scale by
//!   invocation count.
//! - Destructive moves across `let y = x`: binding a linear (`1..1`) or affine
//!   (`0..1`) value consumes `x` and transfers the grade onto `y`. Reusing `x`
//!   fails with a move/usage error; dropping a linear `y` unused fails at scope exit.
//! - Function boundaries: callee parameter grades scale argument consumption;
//!   functions returning `T use r` transfer that grade to the caller (discarding
//!   a linear return value fails at compile time).
//! - Structs containing graded fields inherit a graded discipline until moved or
//!   destructured (`let S { f } = s` or `match`).
//! - Control flow: `if`, `if let`, `let ... else`, `match`, `loop`/`while`/`for`,
//!   `break`/`continue`, and assignments to ungraded locals. Loops reject capturing
//!   outer finite-use bindings while allowing fresh per-iteration linear bindings.

use crate::{
    FxHashMap,
    components::{DecId, Ty, TyExt},
};
use miette::NamedSource;
use parse::{
    Access, Expr, ExprKind, FStringPart, Item, ItemKind, Literal, Stmt, StmtKind,
    components::{Pat, PatKind},
    walk_stmts,
};
use shared::{AdtId, GradeCount, Located, Location, UsageGrade};
use std::collections::HashSet;
use std::sync::Arc;

/// Observed usage interval `(lo, hi)` for each tracked binding.
#[derive(Clone, Debug, Default)]
struct Uses(FxHashMap<DecId, UsageGrade>);

impl Uses {
    fn empty() -> Self {
        Self(FxHashMap::default())
    }

    fn single(dec: DecId, grade: UsageGrade) -> Self {
        let mut out = Self::empty();
        if grade != UsageGrade::ZERO {
            out.0.insert(dec, grade);
        }
        out
    }

    fn one(dec: DecId) -> Self {
        Self::single(dec, UsageGrade::LINEAR)
    }

    fn get(&self, dec: DecId) -> UsageGrade {
        self.0.get(&dec).copied().unwrap_or(UsageGrade::ZERO)
    }

    fn add(&mut self, other: Self) {
        for (dec, count) in other.0 {
            let next = self.get(dec).add(count);
            if next == UsageGrade::ZERO {
                self.0.remove(&dec);
            } else {
                self.0.insert(dec, next);
            }
        }
    }

    /// Branch join over all bindings in either side: absent in one branch means `0..0`,
    /// so `(1..1) ⊔ (0..0) = 0..1` (properly catching linear drops in one arm).
    fn join_with(&mut self, other: &Self) {
        let mut keys: Vec<DecId> = self.0.keys().copied().collect();
        for &k in other.0.keys() {
            if !self.0.contains_key(&k) {
                keys.push(k);
            }
        }
        for dec in keys {
            let a = self.get(dec);
            let b = other.get(dec);
            let joined = a.join(b);
            if joined == UsageGrade::ZERO {
                self.0.remove(&dec);
            } else {
                self.0.insert(dec, joined);
            }
        }
    }

    fn is_empty(&self) -> bool {
        self.0.values().all(|u| *u == UsageGrade::ZERO)
    }

    fn remove(&mut self, dec: DecId) -> UsageGrade {
        self.0.remove(&dec).unwrap_or(UsageGrade::ZERO)
    }
}

#[derive(Clone, Debug)]
struct TrackedBinding {
    name: String,
    at: Location,
    budget: UsageGrade,
    budget_text: String,
    /// If moved in `let y = x`, remember the move target for clearer diagnostics.
    moved_at: Option<Location>,
}

/// Function-level grade signatures harvested across all ASTs (from both
/// `Ty::Graded` annotations and `@grade(param, "lo..hi")` attributes).
#[derive(Default)]
struct FnGradeTable {
    params: FxHashMap<DecId, Vec<Option<UsageGrade>>>,
    returns: FxHashMap<DecId, Option<UsageGrade>>,
}

/// Compute the effective usage grade of a type: an explicit outer `Ty::Graded`,
/// or an implicit aggregate grade when a struct contains graded fields.
fn ty_effective_grade(solver: &crate::Solver, ty: &Ty) -> Option<UsageGrade> {
    let mut visited = HashSet::new();
    ty_effective_grade_inner(solver, ty, &mut visited)
}

fn ty_effective_grade_inner(
    solver: &crate::Solver,
    ty: &Ty,
    visited: &mut HashSet<AdtId>,
) -> Option<UsageGrade> {
    let norm = ty.clone().normalized(solver);
    if let Some(g) = norm.usage_grade() {
        return g.is_restricted().then_some(g);
    }
    match &norm {
        Ty::Tuple(members) => {
            let mut acc: Option<UsageGrade> = None;
            for m in members {
                if let Some(g) = ty_effective_grade_inner(solver, m, visited) {
                    acc = Some(match acc {
                        Some(prev) => prev.combine_aggregate(g),
                        None => g,
                    });
                }
            }
            acc
        }
        Ty::Option(inner) => ty_effective_grade_inner(solver, inner, visited),
        Ty::Adt(aid, _) | Ty::Identity(aid, _) => adt_implicit_grade(solver, *aid, visited),
        _ => None,
    }
}

fn adt_implicit_grade(
    solver: &crate::Solver,
    aid: AdtId,
    visited: &mut HashSet<AdtId>,
) -> Option<UsageGrade> {
    if !visited.insert(aid) {
        return None;
    }
    let adt = &solver.adts[aid];
    let mut acc: Option<UsageGrade> = None;
    if let Some(s) = adt.try_as_struct() {
        for field in s.fields.values() {
            if let Some(g) = ty_effective_grade_inner(solver, &field.ty, visited) {
                acc = Some(match acc {
                    Some(prev) => prev.combine_aggregate(g),
                    None => g,
                });
            }
        }
    }
    visited.remove(&aid);
    acc
}

fn plain_ident(lexeme: &str) -> &str {
    lexeme
        .split_once('·')
        .map_or(lexeme, |(plain, _)| plain)
}

fn collect_attr_grades(
    function: &parse::item::Function,
    attrs: &[parse::Attribute],
) -> FxHashMap<usize, (UsageGrade, String)> {
    let mut out = FxHashMap::default();
    for attr in attrs {
        if attr.name.lexeme != "grade" {
            continue;
        }
        for pair in attr.args.chunks_exact(2) {
            let Some(budget) = UsageGrade::parse(&pair[1]) else {
                continue;
            };
            if let Some((idx, _)) = function.parameters.iter().enumerate().find(|(_, b)| {
                b.left
                    .as_ident()
                    .is_some_and(|i| plain_ident(&i.lexeme) == pair[0])
            }) {
                out.insert(idx, (budget, pair[1].clone()));
            }
        }
    }
    out
}

struct SignatureHarvester<'a> {
    solver: &'a crate::Solver,
    table: FnGradeTable,
}

impl<'a> parse::Visitor for SignatureHarvester<'a> {
    fn item(&mut self, item: &Item) {
        let ItemKind::Function(function) = item.kind() else {
            return;
        };
        let Some(fn_dec) = self.solver.node_decs.get(&function.name.id).copied() else {
            return;
        };
        let attr_grades = collect_attr_grades(function, item.attrs());
        let mut param_grades = Vec::with_capacity(function.parameters.len());
        let fn_ty = Ty::Vid(self.solver.decs[fn_dec].vid).normalized(self.solver);
        let header_params = match &fn_ty {
            Ty::Fn(h) => Some(&h.parameters),
            _ => None,
        };
        for (idx, param) in function.parameters.iter().enumerate() {
            let from_attr = attr_grades.get(&idx).map(|(g, _)| *g);
            let from_header = header_params
                .and_then(|ps| ps.get(idx))
                .and_then(|p| p.grade.or_else(|| ty_effective_grade(self.solver, &p.ty)));
            let from_dec = param
                .left
                .as_ident()
                .and_then(|i| self.solver.node_decs.get(&i.id).copied())
                .and_then(|d| {
                    let ty = Ty::Vid(self.solver.decs[d].vid).normalized(self.solver);
                    ty_effective_grade(self.solver, &ty)
                });
            param_grades.push(from_attr.or(from_header).or(from_dec));
        }
        let ret_grade = match &fn_ty {
            Ty::Fn(h) => ty_effective_grade(self.solver, &h.return_ty),
            _ => None,
        };
        if param_grades.iter().any(|g| g.is_some()) {
            self.table.params.insert(fn_dec, param_grades);
        }
        if ret_grade.is_some() {
            self.table.returns.insert(fn_dec, ret_grade);
        }
    }
}

struct ExactItems<'a> {
    solver: &'a crate::Solver,
    fn_grades: &'a FnGradeTable,
    errors: Vec<crate::Error>,
}

impl<'a> parse::Visitor for ExactItems<'a> {
    fn item(&mut self, item: &Item) {
        let ItemKind::Function(function) = item.kind() else {
            return;
        };
        self.check_function(function, item.attrs());
    }
}

impl<'a> ExactItems<'a> {
    fn src(&self, at: Location) -> NamedSource<Arc<str>> {
        self.solver.src(at)
    }

    fn check_function(&mut self, function: &parse::item::Function, attrs: &[parse::Attribute]) {
        let attr_grades = collect_attr_grades(function, attrs);
        let mut initial_tracked: FxHashMap<DecId, TrackedBinding> = FxHashMap::default();
        let mut param_order: Vec<DecId> = Vec::new();

        for (idx, binding) in function.parameters.iter().enumerate() {
            let Some(ident) = binding.left.as_ident() else {
                continue;
            };
            let Some(dec) = self.solver.node_decs.get(&ident.id).copied() else {
                continue;
            };
            let ty = Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver);
            let explicit = attr_grades.get(&idx).cloned().or_else(|| {
                ty_effective_grade(self.solver, &ty).map(|g| (g, g.text()))
            });
            if let Some((budget, budget_text)) = explicit {
                initial_tracked.insert(
                    dec,
                    TrackedBinding {
                        name: plain_ident(&ident.lexeme).to_string(),
                        at: ident.location,
                        budget,
                        budget_text,
                        moved_at: None,
                    },
                );
                param_order.push(dec);
            }
        }

        let has_any_graded_context = !initial_tracked.is_empty()
            || !self.fn_grades.params.is_empty()
            || !self.fn_grades.returns.is_empty()
            || function_mentions_graded(self.solver, function);
        if !has_any_graded_context {
            return;
        }

        let mut analyzer = Analyzer {
            solver: self.solver,
            fn_grades: self.fn_grades,
            tracked: initial_tracked,
            closures: FxHashMap::default(),
            loop_outer_stack: Vec::new(),
            errors: Vec::new(),
        };

        let uses = analyzer.expr(&function.body).uses;
        if let Some(err) = analyzer.errors.into_iter().next() {
            self.errors.push(err);
            return;
        }

        for dec in param_order {
            let info = &analyzer.tracked[&dec];
            let observed = uses.get(dec);
            if !observed.fits_in(info.budget) {
                self.errors.push(
                    crate::errors::ExactUseMismatch {
                        src: self.src(info.at),
                        at: info.at.into(),
                        name: info.name.clone(),
                        budget: info.budget_text.clone(),
                        observed: observed.text(),
                    }
                    .into(),
                );
            }
        }
    }
}

/// Quick check whether a function's return type or body bindings touch any graded type.
fn function_mentions_graded(solver: &crate::Solver, function: &parse::item::Function) -> bool {
    if let Some(&fn_dec) = solver.node_decs.get(&function.name.id) {
        let ty = Ty::Vid(solver.decs[fn_dec].vid).normalized(solver);
        if let Ty::Fn(h) = &ty
            && ty_effective_grade(solver, &h.return_ty).is_some()
        {
            return true;
        }
    }
    struct Finder<'a> {
        solver: &'a crate::Solver,
        found: bool,
    }
    impl<'a> parse::Visitor for Finder<'a> {
        fn stmt(&mut self, stmt: &Stmt) {
            if self.found {
                return;
            }
            if let StmtKind::Let(l) = stmt.kind() {
                if let Some(ann) = &l.annotation
                    && matches!(ann, parse::components::Annotation::Graded(..))
                {
                    self.found = true;
                    return;
                }
                if let Some(ident) = l.left.as_ident()
                    && let Some(&dec) = self.solver.node_decs.get(&ident.id)
                {
                    let ty = Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver);
                    if ty_effective_grade(self.solver, &ty).is_some() {
                        self.found = true;
                        return;
                    }
                }
            }
        }
        fn expr(&mut self, expr: &Expr) {
            if self.found {
                return;
            }
            if let Some(vid) = self.solver.node_to_vid.get(&expr.id()).copied() {
                let ty = Ty::Vid(vid).normalized(self.solver);
                if ty_effective_grade(self.solver, &ty).is_some() {
                    self.found = true;
                }
            }
        }
    }
    let mut finder = Finder {
        solver,
        found: false,
    };
    parse::walk_expr(&function.body, &mut finder);
    finder.found
}

/// Result of analyzing an expression: the observed uses of tracked bindings plus
/// the usage grade of the value produced by the expression (if graded).
#[derive(Clone, Debug)]
struct ExprResult {
    uses: Uses,
    /// Grade of the value produced by this expression (propagates through `let`,
    /// calls, struct construction, blocks, `if`, `match`).
    result_grade: Option<UsageGrade>,
    /// True if this expression always diverges (`return`, `break`, `continue`, `raise`).
    diverges: bool,
}

impl ExprResult {
    fn empty() -> Self {
        Self {
            uses: Uses::empty(),
            result_grade: None,
            diverges: false,
        }
    }

    fn with_uses(uses: Uses) -> Self {
        Self {
            uses,
            result_grade: None,
            diverges: false,
        }
    }
}

struct Analyzer<'a> {
    solver: &'a crate::Solver,
    fn_grades: &'a FnGradeTable,
    tracked: FxHashMap<DecId, TrackedBinding>,
    closures: FxHashMap<DecId, Uses>,
    /// For each enclosing loop, the set of outer tracked bindings with finite `hi`
    /// that must not be consumed inside the loop body.
    loop_outer_stack: Vec<HashSet<DecId>>,
    errors: Vec<crate::Error>,
}

impl<'a> Analyzer<'a> {
    fn src(&self, at: Location) -> NamedSource<Arc<str>> {
        self.solver.src(at)
    }

    fn dec_of(&self, ident: &parse::Ident) -> Option<DecId> {
        self.solver.node_decs.get(&ident.id).copied()
    }

    fn node_grade(&self, id: parse::NodeId) -> Option<UsageGrade> {
        let vid = self.solver.node_to_vid.get(&id).copied()?;
        let ty = Ty::Vid(vid).normalized(self.solver);
        ty_effective_grade(self.solver, &ty)
    }

    fn dec_grade(&self, dec: DecId) -> Option<UsageGrade> {
        if let Some(info) = self.tracked.get(&dec) {
            return Some(info.budget);
        }
        let ty = Ty::Vid(self.solver.decs[dec].vid).normalized(self.solver);
        ty_effective_grade(self.solver, &ty)
    }

    fn push_error(&mut self, err: crate::Error) {
        if self.errors.is_empty() {
            self.errors.push(err);
        }
    }

    fn unsupported(&mut self, at: Location, construct: &str, why: &str) -> ExprResult {
        self.push_error(
            crate::errors::ExactUseUnsupported {
                src: self.src(at),
                at: at.into(),
                construct: construct.to_string(),
                why: why.to_string(),
            }
            .into(),
        );
        ExprResult::empty()
    }

    fn check_loop_outer_capture(&mut self, dec: DecId, at: Location) {
        if self.loop_outer_stack.iter().any(|set| set.contains(&dec))
            && let Some(info) = self.tracked.get(&dec)
        {
            self.push_error(
                crate::errors::LinearLoopCapture {
                    src: self.src(at),
                    at: at.into(),
                    name: info.name.clone(),
                    grade: info.budget_text.clone(),
                }
                .into(),
            );
        }
    }

    fn ident_use(&mut self, ident: &parse::Ident) -> ExprResult {
        let Some(dec) = self.dec_of(ident) else {
            return ExprResult::empty();
        };
        if let Some(info) = self.tracked.get(&dec).cloned() {
            self.check_loop_outer_capture(dec, ident.location);
            return ExprResult {
                uses: Uses::one(dec),
                result_grade: Some(info.budget),
                diverges: false,
            };
        }
        if let Some(captures) = self.closures.get(&dec) {
            if captures.is_empty() {
                ExprResult::empty()
            } else {
                self.unsupported(
                    ident.location,
                    "an escaping closure",
                    "a closure capturing a graded parameter may only be invoked directly in this function; returning, storing, or passing it needs the boxed-type machinery of a later grade phase",
                )
            }
        } else {
            ExprResult {
                uses: Uses::empty(),
                result_grade: self.node_grade(ident.id),
                diverges: false,
            }
        }
    }

    fn closure_captures(&mut self, closure: &parse::Closure) -> Uses {
        self.expr(&closure.body).uses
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

    /// Collect all bindings introduced by a pattern that carry a usage grade
    /// (either inherited from a single-ident alias of `source_grade` or from
    /// each sub-pattern's solved type / struct field grade).
    fn bind_pattern(
        &mut self,
        pat: &Pat,
        source_grade: Option<UsageGrade>,
        scope_locals: &mut Vec<DecId>,
    ) {
        match pat.kind() {
            PatKind::Ident(ident) => {
                if ident.lexeme == "_" {
                    // Wildcard drops the value immediately: if it was linear (`lo >= 1`),
                    // dropping it via `let _ = linear_val` is a compile error!
                    if let Some(g) = source_grade
                        && g.lo > GradeCount::ZERO
                    {
                        self.push_error(
                            crate::errors::ExactUseMismatch {
                                src: self.src(ident.location),
                                at: ident.location.into(),
                                name: "_".into(),
                                budget: g.text(),
                                observed: "0".into(),
                            }
                            .into(),
                        );
                    }
                    return;
                }
                let Some(dec) = self.dec_of(ident) else {
                    return;
                };
                let declared_grade = self.dec_grade(dec);
                // If both source and explicit binding annotation exist, verify that
                // the new binding's discipline does not weaken a stricter source
                // (e.g. binding a `1..1` linear value into a `0..1` affine local
                // would allow silently dropping it).
                let final_grade = match (source_grade, declared_grade) {
                    (Some(src_g), Some(decl_g)) => {
                        if !decl_g.fits_in(src_g) {
                            self.push_error(
                                crate::errors::ExactUseMismatch {
                                    src: self.src(ident.location),
                                    at: ident.location.into(),
                                    name: plain_ident(&ident.lexeme).to_string(),
                                    budget: src_g.text(),
                                    observed: decl_g.text(),
                                }
                                .into(),
                            );
                        }
                        Some(decl_g)
                    }
                    (Some(g), None) | (None, Some(g)) => Some(g),
                    (None, None) => None,
                };
                if let Some(budget) = final_grade
                    && budget.is_restricted()
                {
                    self.tracked.insert(
                        dec,
                        TrackedBinding {
                            name: plain_ident(&ident.lexeme).to_string(),
                            at: ident.location,
                            budget,
                            budget_text: budget.text(),
                            moved_at: None,
                        },
                    );
                    scope_locals.push(dec);
                }
            }
            PatKind::Tuple(pats) | PatKind::TupleVariant(_, pats) => {
                for sub in pats {
                    self.bind_pattern(sub, None, scope_locals);
                }
            }
            PatKind::Struct(_, fields) => {
                for (_, sub) in fields {
                    self.bind_pattern(sub, None, scope_locals);
                }
            }
            PatKind::NullBind(inner) => {
                self.bind_pattern(inner, source_grade, scope_locals);
            }
            PatKind::Or(alts) => {
                if let Some(first) = alts.first() {
                    self.bind_pattern(first, source_grade, scope_locals);
                }
            }
            PatKind::Variant(_) | PatKind::Literal(_) | PatKind::Poison(_) => {}
        }
    }

    /// Check all tracked locals introduced in a scope at scope exit and remove them
    /// from the active usage map & tracked table.
    fn finish_scope(&mut self, scope_locals: Vec<DecId>, uses: &mut Uses) {
        for dec in scope_locals {
            let observed = uses.remove(dec);
            if let Some(info) = self.tracked.remove(&dec)
                && !observed.fits_in(info.budget)
            {
                self.push_error(
                    crate::errors::ExactUseMismatch {
                        src: self.src(info.at),
                        at: info.at.into(),
                        name: info.name,
                        budget: info.budget_text,
                        observed: observed.text(),
                    }
                    .into(),
                );
            }
        }
    }

    /// Check whether any binding in `uses` already exceeded a single-use move limit
    /// after being moved by a `let` alias, emitting `UseAfterMove` at `at`.
    fn note_move_reuse(&mut self, uses: &Uses, dec: DecId, at: Location) {
        if let Some(info) = self.tracked.get(&dec)
            && info.moved_at.is_some()
            && info.budget.is_single_use()
            && uses.get(dec).hi > info.budget.hi
        {
            self.push_error(
                crate::errors::UseAfterMove {
                    src: self.src(at),
                    at: at.into(),
                    name: info.name.clone(),
                    grade: info.budget_text.clone(),
                }
                .into(),
            );
        }
    }

    fn expr(&mut self, expr: &Expr) -> ExprResult {
        use ExprKind::*;
        if !self.errors.is_empty() {
            return ExprResult::empty();
        }
        match expr.kind() {
            Ident(ident) => self.ident_use(ident),
            Literal(literal) => self.literal(literal, expr.id()),
            Grouping(grouping) => self.expr(&grouping.inner),
            Unary(unary) => self.expr(&unary.right),
            Evaluation(evaluation) => {
                let mut out = self.expr(&evaluation.left).uses;
                out.add(self.expr(&evaluation.right).uses);
                ExprResult::with_uses(out)
            }
            Equality(equality) => {
                let mut out = self.expr(&equality.left).uses;
                out.add(self.expr(&equality.right).uses);
                ExprResult::with_uses(out)
            }
            In(i) => {
                let mut out = self.expr(&i.left).uses;
                out.add(self.expr(&i.right).uses);
                ExprResult::with_uses(out)
            }
            Is(i) => ExprResult::with_uses(self.expr(&i.left).uses),
            Logical(logical) => {
                let mut out = self.expr(&logical.left).uses;
                let mut right_branch = Uses::empty();
                let right = self.expr(&logical.right).uses;
                right_branch.join_with(&right);
                out.add(right_branch);
                ExprResult::with_uses(out)
            }
            Coalescence(coalescence) => {
                let left = self.expr(&coalescence.left);
                let right = self.expr(&coalescence.right);
                let mut out = left.uses;
                let mut rhs_opt = Uses::empty();
                rhs_opt.join_with(&right.uses);
                out.add(rhs_opt);
                ExprResult {
                    uses: out,
                    result_grade: left.result_grade.or(right.result_grade),
                    diverges: left.diverges,
                }
            }
            Range(range) => {
                let mut out = self.expr(&range.start).uses;
                out.add(self.expr(&range.end).uses);
                ExprResult::with_uses(out)
            }
            FString(fstring) => {
                let mut out = Uses::empty();
                for part in &fstring.parts {
                    if let FStringPart::Expr(part) = part {
                        out.add(self.expr(part).uses);
                    }
                }
                ExprResult::with_uses(out)
            }
            Access(access) => self.access(access, expr.id()),
            Call(call) => self.call(call, expr.id()),
            Block(block) => self.block(block),
            If(i) => self.if_expr(i),
            Match(mat) => self.match_expr(mat),
            Closure(closure) => {
                let captures = self.closure_captures(closure);
                if captures.is_empty() {
                    ExprResult::empty()
                } else {
                    self.unsupported(
                        expr.location(),
                        "an unbound closure",
                        "a capturing closure must be bound to a local name and invoked there, or invoked immediately; otherwise this phase cannot know its reuse grade",
                    )
                }
            }
            Collect(collect) => self.expr(&collect.value),
            Unwrap(unwrap) => {
                let mut r = self.expr(&unwrap.expr);
                if r.result_grade.is_none() {
                    r.result_grade = self.node_grade(expr.id());
                }
                r
            }
            Propagate(propagate) => {
                let mut r = self.expr(&propagate.expr);
                if r.result_grade.is_none() {
                    r.result_grade = self.node_grade(expr.id());
                }
                r
            }
            Return(ret) => {
                let mut r = ret
                    .value
                    .as_ref()
                    .map(|value| self.expr(value))
                    .unwrap_or_else(ExprResult::empty);
                r.diverges = true;
                r
            }
            Raise(raise) => {
                let mut r = self.expr(&raise.value);
                r.diverges = true;
                r
            }
            Break(brk) => {
                let mut r = brk
                    .value
                    .as_ref()
                    .map(|value| self.expr(value))
                    .unwrap_or_else(ExprResult::empty);
                r.diverges = true;
                r
            }
            Continue(_) => ExprResult {
                uses: Uses::empty(),
                result_grade: None,
                diverges: true,
            },
            Loop(l) => self.loop_expr(None, None, &l.body),
            While(w) => self.loop_expr(Some(&w.header), w.binding.as_ref(), &w.body),
            For(f) => self.for_expr(f),
            Atom(atom) => {
                let mut out = Uses::empty();
                for value in atom.payload.values() {
                    out.add(self.expr(value).uses);
                }
                ExprResult::with_uses(out)
            }
            Absolve(abs) => {
                let main = self.expr(&abs.left);
                let handler = self.expr(&abs.handler);
                let mut uses = main.uses;
                let mut h_opt = Uses::empty();
                h_opt.join_with(&handler.uses);
                uses.add(h_opt);
                ExprResult {
                    uses,
                    result_grade: main.result_grade.or(handler.result_grade),
                    diverges: false,
                }
            }
            Catch(catch) => {
                let main = self.expr(&catch.body);
                let handler = self.expr(&catch.handler);
                let mut uses = main.uses;
                let mut h_opt = Uses::empty();
                h_opt.join_with(&handler.uses);
                uses.add(h_opt);
                ExprResult {
                    uses,
                    result_grade: main.result_grade.or(handler.result_grade),
                    diverges: main.diverges && handler.diverges,
                }
            }
            Poison(_) => ExprResult::empty(),
        }
    }

    fn loop_expr(&mut self, cond: Option<&Expr>, binding: Option<&Pat>, body: &Expr) -> ExprResult {
        // Any outer tracked binding with finite upper bound (linear, affine, exact N)
        // cannot be consumed inside a dynamically repeating loop body.
        let outer_finite: HashSet<DecId> = self
            .tracked
            .iter()
            .filter(|(_, info)| !info.budget.hi.is_inf())
            .map(|(&dec, _)| dec)
            .collect();
        self.loop_outer_stack.push(outer_finite);
        let mut uses = Uses::empty();
        let mut body_locals = Vec::new();
        if let Some(cond) = cond {
            let cond_res = self.expr(cond);
            uses.add(cond_res.uses);
            if let Some(pat) = binding {
                self.bind_pattern(pat, cond_res.result_grade, &mut body_locals);
            }
        }
        let mut body_uses = self.expr(body).uses;
        self.finish_scope(body_locals, &mut body_uses);
        uses.add(body_uses);
        self.loop_outer_stack.pop();
        ExprResult::with_uses(uses)
    }

    fn for_expr(&mut self, f: &parse::For) -> ExprResult {
        // The iterator expression runs once BEFORE the loop begins, so consuming
        // a linear collection in `for x in xs` is valid!
        let mut uses = self.expr(&f.iterator).uses;
        let outer_finite: HashSet<DecId> = self
            .tracked
            .iter()
            .filter(|(_, info)| !info.budget.hi.is_inf())
            .map(|(&dec, _)| dec)
            .collect();
        self.loop_outer_stack.push(outer_finite);
        let mut body_locals = Vec::new();
        self.bind_pattern(&f.binding, None, &mut body_locals);
        let mut body_uses = self.expr(&f.body).uses;
        self.finish_scope(body_locals, &mut body_uses);
        self.loop_outer_stack.pop();
        uses.add(body_uses);
        ExprResult::with_uses(uses)
    }

    fn literal(&mut self, literal: &Literal, expr_id: parse::NodeId) -> ExprResult {
        let mut out = Uses::empty();
        match literal {
            Literal::Array(exprs) | Literal::Tuple(exprs) => {
                let mut tuple_grade: Option<UsageGrade> = None;
                for expr in exprs {
                    let r = self.expr(expr);
                    out.add(r.uses);
                    if let Some(g) = r.result_grade {
                        tuple_grade = Some(match tuple_grade {
                            Some(prev) => prev.combine_aggregate(g),
                            None => g,
                        });
                    }
                }
                return ExprResult {
                    uses: out,
                    result_grade: tuple_grade.or_else(|| self.node_grade(expr_id)),
                    diverges: false,
                };
            }
            Literal::Record(fields) => {
                for (_, value) in fields {
                    out.add(self.expr(value).uses);
                }
            }
            Literal::Struct(struc) => {
                out.add(self.expr(&struc.name).uses);
                let mut field_grade: Option<UsageGrade> = None;
                for (_, value) in &struc.fields {
                    let r = self.expr(value);
                    out.add(r.uses);
                    if let Some(g) = r.result_grade {
                        field_grade = Some(match field_grade {
                            Some(prev) => prev.combine_aggregate(g),
                            None => g,
                        });
                    }
                }
                if let Some(base) = &struc.base {
                    let r = self.expr(base);
                    out.add(r.uses);
                    if let Some(g) = r.result_grade {
                        field_grade = Some(match field_grade {
                            Some(prev) => prev.combine_aggregate(g),
                            None => g,
                        });
                    }
                }
                return ExprResult {
                    uses: out,
                    result_grade: self.node_grade(expr_id).or(field_grade),
                    diverges: false,
                };
            }
            _ => {}
        }
        ExprResult {
            uses: out,
            result_grade: self.node_grade(expr_id),
            diverges: false,
        }
    }

    fn access(&mut self, access: &Access, expr_id: parse::NodeId) -> ExprResult {
        let uses = match access {
            Access::Identity { .. } | Access::DoubleColon { .. } => Uses::empty(),
            Access::Dot { left, .. } => self.expr(left).uses,
            Access::Square { left, key, .. } => {
                let mut out = self.expr(left).uses;
                out.add(self.expr(key).uses);
                out
            }
        };
        ExprResult {
            uses,
            result_grade: self.node_grade(expr_id),
            diverges: false,
        }
    }

    fn call(&mut self, call: &parse::Call, expr_id: parse::NodeId) -> ExprResult {
        let mut callee_dec: Option<DecId> = None;
        let mut out = match call.left.kind() {
            ExprKind::Closure(closure) => self.closure_captures(closure),
            ExprKind::Ident(ident) => {
                callee_dec = self.dec_of(ident);
                if let Some(dec) = callee_dec
                    && let Some(captures) = self.closures.get(&dec).cloned()
                {
                    captures
                } else {
                    self.expr(&call.left).uses
                }
            }
            _ => self.expr(&call.left).uses,
        };
        let param_grades = callee_dec.and_then(|d| self.fn_grades.params.get(&d));
        for (idx, argument) in call.arguments.iter().enumerate() {
            let param_grade = param_grades.and_then(|pg| pg.get(idx)).copied().flatten();
            // If the callee parameter is explicitly graded `0` (`drop_like`), passing
            // a bare tracked binding consumes 0 uses. If graded `k`, scale its uses by `k`
            // (for `1` or `0..1`, that's a single move = 1 use).
            if let Some(pg) = param_grade
                && let Some(ident) = argument.value.as_ident()
                && let Some(dec) = self.dec_of(ident)
                && self.tracked.contains_key(&dec)
            {
                if pg.hi == GradeCount::ZERO {
                    continue;
                }
                self.check_loop_outer_capture(dec, ident.location);
                // Passing a single-use binding into a parameter that demands > 1 uses
                // (e.g. `copy2(x)` where `x: T use 1`) scales the demand so the budget
                // check rejects it!
                let demand = if pg.lo == pg.hi {
                    pg
                } else if pg.hi <= GradeCount::ONE {
                    UsageGrade::LINEAR
                } else {
                    pg
                };
                out.add(Uses::single(dec, demand));
                continue;
            }
            out.add(self.expr(&argument.value).uses);
        }
        let return_grade = callee_dec
            .and_then(|d| self.fn_grades.returns.get(&d).copied().flatten())
            .or_else(|| self.node_grade(expr_id));
        ExprResult {
            uses: out,
            result_grade: return_grade,
            diverges: false,
        }
    }

    fn if_expr(&mut self, i: &parse::If) -> ExprResult {
        let mut out = Uses::empty();
        let mut then_locals = Vec::new();

        // Handle `if let pat = cond { main_body } else { else_expr }`.
        let mut cond_grade = None;
        if i.binding.is_some() {
            let cond_res = self.expr(&i.condition);
            out.add(cond_res.uses);
            cond_grade = cond_res.result_grade;
        } else {
            out.add(self.expr(&i.condition).uses);
        }

        if let Some(pat) = &i.binding {
            self.bind_pattern(pat, cond_grade, &mut then_locals);
        }
        let mut then_res = self.expr(&i.main_body);
        self.finish_scope(then_locals, &mut then_res.uses);

        let else_res = match &i.else_expr {
            Some(else_expr) => self.expr(else_expr),
            None => ExprResult::empty(),
        };

        let mut branches = if then_res.diverges && !else_res.diverges {
            else_res.uses
        } else if else_res.diverges && !then_res.diverges {
            then_res.uses
        } else {
            let mut joined = then_res.uses;
            joined.join_with(&else_res.uses);
            joined
        };
        out.add(std::mem::replace(&mut branches, Uses::empty()));

        ExprResult {
            uses: out,
            result_grade: then_res.result_grade.or(else_res.result_grade),
            diverges: then_res.diverges && else_res.diverges,
        }
    }

    fn match_expr(&mut self, mat: &parse::Match) -> ExprResult {
        let bare_dec = mat
            .identity
            .as_ident()
            .and_then(|ident| self.dec_of(ident))
            .filter(|dec| self.tracked.contains_key(dec));
        let scrut_grade = if let Some(dec) = bare_dec {
            Some(self.tracked[&dec].budget)
        } else {
            None
        };
        let mut out = if bare_dec.is_some() {
            Uses::empty()
        } else {
            self.expr(&mat.identity).uses
        };
        let mut arms: Option<Uses> = None;
        let mut result_grade = None;
        let mut any_prior_inspects = false;
        for case in &mat.cases {
            let mut arm_uses = Uses::empty();
            let mut arm_locals = Vec::new();
            let inspects = Self::pat_inspects(case.pat());
            if let Some(dec) = bare_dec
                && (inspects || any_prior_inspects)
            {
                self.check_loop_outer_capture(dec, case.pat().location());
                arm_uses.add(Uses::one(dec));
            }
            any_prior_inspects |= inspects;
            // Bind pattern variables (struct fields, tuple elements, or ident alias).
            // For a bare ident pattern `x => body` matching a tracked scrutinee,
            // binding `x` already charged 1 use on `bare_dec` above (destructive move)
            // and transfers the grade to `x` inside the arm!
            let pat_source_grade = match case.pat().kind() {
                PatKind::Ident(ident) if ident.lexeme != "_" => scrut_grade,
                _ => None,
            };
            self.bind_pattern(case.pat(), pat_source_grade, &mut arm_locals);
            if let Some(guard) = case.guard() {
                arm_uses.add(self.expr(guard).uses);
            }
            let body_res = self.expr(case.body());
            arm_uses.add(body_res.uses);
            if result_grade.is_none() {
                result_grade = body_res.result_grade;
            }
            self.finish_scope(arm_locals, &mut arm_uses);
            match &mut arms {
                Some(existing) => existing.join_with(&arm_uses),
                None => arms = Some(arm_uses),
            }
        }
        if let Some(arms) = arms {
            out.add(arms);
        }
        ExprResult {
            uses: out,
            result_grade,
            diverges: false,
        }
    }

    fn block(&mut self, block: &parse::Block) -> ExprResult {
        let mut out = Uses::empty();
        let old_closures = self.closures.clone();
        let mut scope_locals = Vec::new();
        let mut diverged = false;

        for (idx, stmt) in block.body.iter().enumerate() {
            if !self.errors.is_empty() {
                break;
            }
            match stmt.kind() {
                StmtKind::Let(l) => {
                    if let ExprKind::Closure(closure) = l.right.kind()
                        && let Some(ident) = l.left.as_ident()
                        && let Some(dec) = self.dec_of(ident)
                    {
                        let captures = self.closure_captures(closure);
                        self.closures.insert(dec, captures);
                        continue;
                    }
                    // Track if RHS is a bare alias `let y = x;` of a tracked single-use binding.
                    let moved_from = l
                        .right
                        .as_ident()
                        .and_then(|ident| self.dec_of(ident))
                        .filter(|dec| self.tracked.contains_key(dec));

                    let rhs = self.expr(&l.right);
                    out.add(rhs.uses);

                    if let Some(src_dec) = moved_from {
                        // Mark `src_dec` as moved so a subsequent use reports UseAfterMove.
                        if let Some(info) = self.tracked.get_mut(&src_dec) {
                            if info.moved_at.is_some() && info.budget.is_single_use() {
                                self.note_move_reuse(&out, src_dec, l.right.location());
                            } else {
                                info.moved_at = Some(l.right.location());
                            }
                        }
                    }

                    if let Some(else_branch) = &l.else_branch {
                        // `let pat = rhs else { diverge };`: check the diverging else branch
                        // and join its pre-diverge usage with the rest of this block!
                        let else_res = self.expr(else_branch);
                        let mut rest_locals = Vec::new();
                        self.bind_pattern(&l.left, rhs.result_grade, &mut rest_locals);
                        let mut rest_uses = Uses::empty();
                        let mut rest_grade = None;
                        let mut rest_diverges = false;
                        for rem in &block.body[idx + 1..] {
                            let step = self.stmt_in_scope(rem, &mut rest_locals, &mut rest_uses);
                            if step {
                                rest_diverges = true;
                                break;
                            }
                        }
                        if !rest_diverges
                            && self.errors.is_empty()
                            && let Some(yielded) = &block.yielded_expr
                        {
                            let y = self.expr(yielded);
                            rest_uses.add(y.uses);
                            rest_grade = y.result_grade;
                            rest_diverges = y.diverges;
                        }
                        self.finish_scope(rest_locals, &mut rest_uses);
                        let mut joined = rest_uses;
                        joined.join_with(&else_res.uses);
                        out.add(joined);
                        self.finish_scope(scope_locals, &mut out);
                        self.closures = old_closures;
                        return ExprResult {
                            uses: out,
                            result_grade: rest_grade,
                            diverges: rest_diverges && else_res.diverges,
                        };
                    }

                    self.bind_pattern(&l.left, rhs.result_grade, &mut scope_locals);
                }
                _ => {
                    if self.stmt_in_scope(stmt, &mut scope_locals, &mut out) {
                        diverged = true;
                        break;
                    }
                }
            }
        }

        let mut result_grade = None;
        if !diverged
            && self.errors.is_empty()
            && let Some(yielded) = &block.yielded_expr
        {
            let yielded_ident = yielded
                .as_ident()
                .and_then(|i| self.dec_of(i).map(|d| (d, i.location)));
            let y = self.expr(yielded);
            out.add(y.uses);
            if let Some((dec, loc)) = yielded_ident {
                self.note_move_reuse(&out, dec, loc);
            }
            let moved_overused: Vec<(DecId, Location)> = self
                .tracked
                .iter()
                .filter(|(dec, info)| {
                    info.moved_at.is_some()
                        && info.budget.is_single_use()
                        && out.get(**dec).hi > info.budget.hi
                })
                .map(|(dec, _)| (*dec, yielded.location()))
                .collect();
            for (dec, loc) in moved_overused {
                self.note_move_reuse(&out, dec, loc);
            }
            result_grade = y.result_grade;
            diverged = y.diverges;
        }

        self.finish_scope(scope_locals, &mut out);
        self.closures = old_closures;
        ExprResult {
            uses: out,
            result_grade,
            diverges: diverged,
        }
    }

    fn stmt_in_scope(
        &mut self,
        stmt: &Stmt,
        _scope_locals: &mut Vec<DecId>,
        out: &mut Uses,
    ) -> bool {
        match stmt.kind() {
            StmtKind::Expr(expr) => {
                // Check for use-after-move on any tracked ident read inside this stmt.
                let bare_ident = expr
                    .as_ident()
                    .and_then(|i| self.dec_of(i).map(|d| (d, i.location)));
                let res = self.expr(expr);
                out.add(res.uses);
                if let Some((dec, loc)) = bare_ident {
                    self.note_move_reuse(out, dec, loc);
                }
                // Check if any already-moved binding was used inside `expr`.
                let moved_overused: Vec<(DecId, Location)> = self
                    .tracked
                    .iter()
                    .filter(|(dec, info)| {
                        info.moved_at.is_some()
                            && info.budget.is_single_use()
                            && out.get(**dec).hi > info.budget.hi
                    })
                    .map(|(dec, _)| (*dec, expr.location()))
                    .collect();
                for (dec, loc) in moved_overused {
                    self.note_move_reuse(out, dec, loc);
                }
                // Discarding a linear expression value (e.g. `mint();`) is an error!
                if !res.diverges
                    && let Some(g) = res.result_grade
                    && g.lo > GradeCount::ZERO
                    && !matches!(expr.kind(), ExprKind::Ident(_))
                {
                    self.push_error(
                        crate::errors::ExactUseMismatch {
                            src: self.src(expr.location()),
                            at: expr.location().into(),
                            name: "<value>".into(),
                            budget: g.text(),
                            observed: "0".into(),
                        }
                        .into(),
                    );
                }
                res.diverges
            }
            StmtKind::Assignment(assign) => {
                // Evaluate RHS first.
                let rhs = self.expr(&assign.right);
                out.add(rhs.uses);
                // If assigning directly to a tracked linear binding that has NOT yet
                // been consumed, report an error (overwriting would drop it!).
                if let Some(ident) = assign.left.as_ident()
                    && let Some(dec) = self.dec_of(ident)
                    && let Some(info) = self.tracked.get(&dec).cloned()
                {
                    let observed = out.get(dec);
                    if info.budget.lo > GradeCount::ZERO && observed.lo < info.budget.lo {
                        self.push_error(
                            crate::errors::ExactUseMismatch {
                                src: self.src(ident.location),
                                at: ident.location.into(),
                                name: info.name,
                                budget: info.budget_text,
                                observed: observed.text(),
                            }
                            .into(),
                        );
                    }
                } else if let ExprKind::Access(access) = assign.left.kind() {
                    // Mutating a field/index evaluates the index/receiver normally.
                    if let Access::Square { key, .. } = access {
                        out.add(self.expr(key).uses);
                    }
                }
                false
            }
            StmtKind::Let(_) => false,
            StmtKind::Item(_) | StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {
                false
            }
        }
    }
}

/// Run the phase-2 quantitative grade & destructive-move checker after name
/// resolution and type unification.
pub(crate) fn check(solver: &crate::Solver, asts: &[&parse::Ast]) -> crate::Result<()> {
    let mut harvester = SignatureHarvester {
        solver,
        table: FnGradeTable::default(),
    };
    for ast in asts {
        walk_stmts(ast.stmts(), &mut harvester);
    }
    let mut items = ExactItems {
        solver,
        fn_grades: &harvester.table,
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
