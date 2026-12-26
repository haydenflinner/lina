//! Microsecond Octagon / Difference-Logic abstract domain for trap elimination.
//!
//! Tracks relational integer constraints of the form:
//! - `lo <= x <= hi` (intervals)
//! - `x - y <= c` (difference bounds, e.g. `i < n` as `i - n <= -1`)
//! - `±x ± y <= c` (octagon constraints via doubled indices `2*i` = `+x`, `2*i+1` = `-x`)
//!
//! Matrix size is capped at [`MAX_VARS`] so worst-case strong closure takes
//! bounded polynomial time (microseconds per function, zero SMT/Z3 dependencies,
//! non-backtracking). Any variable beyond the cap or any overflow while combining
//! bounds degrades soundly to unknown (`CheckedOp::Checked`).
// r[impl lina.blood3.octagon]

use crate::{FxHashMap, FxHashSet, Result, Solver};
use parse::{
    Ast, Expr, ExprKind, Function, Item, ItemKind, Literal, NodeId, Stmt, StmtKind,
    components::{Pat, PatKind},
    expr::{Access, EqualityOp, EvaluationOp, LogicalOp, UnaryOp},
    stmt::AssignmentOp,
    visit::{Visitor, walk_expr, walk_pat},
};
use shared::{CheckedOp, Located, ProvedTrap, TrapKind};

/// Hard variable cap per function scope so closure stays strictly microsecond-bounded.
pub(crate) const MAX_VARS: usize = 24;

/// A bounded Difference-Bound Matrix over signed octagon variables.
/// Entry `m[u * stride + v] = Some(c)` encodes `v - u <= c` in the doubled space
/// where index `2*k` stands for `+x_k` and `2*k + 1` stands for `-x_k`.
#[derive(Clone, Debug)]
pub struct Octagon {
    names: FxHashMap<String, usize>,
    n: usize,
    m: Vec<Option<i64>>,
    stride: usize,
}

impl Default for Octagon {
    fn default() -> Self {
        Self::new()
    }
}

impl Octagon {
    pub fn new() -> Self {
        Self {
            names: FxHashMap::default(),
            n: 0,
            m: Vec::new(),
            stride: MAX_VARS * 2,
        }
    }

    fn ensure_matrix(&mut self) {
        if self.m.is_empty() {
            let stride = self.stride;
            let mut m = vec![None; stride * stride];
            for i in 0..stride {
                m[i * stride + i] = Some(0);
            }
            self.m = m;
        }
    }

    #[inline]
    fn idx(&self, u: usize, v: usize) -> usize {
        u * self.stride + v
    }

    #[inline]
    fn tighten(&mut self, u: usize, v: usize, c: i64) {
        self.ensure_matrix();
        let k = self.idx(u, v);
        match self.m[k] {
            Some(old) if old <= c => {}
            _ => self.m[k] = Some(c),
        }
    }

    /// Intern a variable name, returning `None` if [`MAX_VARS`] is reached.
    pub fn var(&mut self, name: &str) -> Option<usize> {
        if let Some(&id) = self.names.get(name) {
            return Some(id);
        }
        if self.n >= MAX_VARS {
            return None;
        }
        let id = self.n;
        self.n += 1;
        self.names.insert(name.to_string(), id);
        Some(id)
    }

    pub fn lookup(&self, name: &str) -> Option<usize> {
        self.names.get(name).copied()
    }

    /// Record `x >= lo` (encoded as `(-x) - (+x) <= -2*lo`, saturating safely).
    pub fn assume_ge(&mut self, x: usize, lo: i64) {
        if let Some(c) = lo.checked_mul(-2) {
            self.tighten(2 * x, 2 * x + 1, c);
        }
    }

    /// Record `x <= hi` (encoded as `(+x) - (-x) <= 2*hi`, saturating safely).
    pub fn assume_le_const(&mut self, x: usize, hi: i64) {
        if let Some(c) = hi.checked_mul(2) {
            self.tighten(2 * x + 1, 2 * x, c);
        }
    }

    /// Record `lo <= x <= hi`.
    pub fn assume_bound(&mut self, x: usize, lo: i64, hi: i64) {
        self.assume_ge(x, lo);
        self.assume_le_const(x, hi);
    }

    /// Record `x - y <= c` (and its dual `(-y) - (-x) <= c`).
    pub fn assume_diff_le(&mut self, x: usize, y: usize, c: i64) {
        self.tighten(2 * y, 2 * x, c);
        self.tighten(2 * x + 1, 2 * y + 1, c);
    }

    /// Record `x + y <= c` (encoded as `x - (-y) <= c` and dual `y - (-x) <= c`).
    pub fn assume_sum_le(&mut self, x: usize, y: usize, c: i64) {
        self.tighten(2 * y + 1, 2 * x, c);
        self.tighten(2 * x + 1, 2 * y, c);
    }

    /// Record `-x - y <= c` (i.e. `x + y >= -c`).
    pub fn assume_neg_sum_le(&mut self, x: usize, y: usize, c: i64) {
        self.tighten(2 * y, 2 * x + 1, c);
        self.tighten(2 * x, 2 * y + 1, c);
    }

    /// Floyd-Warshall + Miné strong closure over active doubled indices.
    /// Runs in bounded `O(n^3)` with `n <= 24` (microseconds).
    pub fn close(&mut self) {
        let dim = self.n * 2;
        if dim == 0 || self.m.is_empty() {
            return;
        }
        for k in 0..dim {
            for i in 0..dim {
                let Some(mik) = self.m[self.idx(i, k)] else {
                    continue;
                };
                for j in 0..dim {
                    let Some(mkj) = self.m[self.idx(k, j)] else {
                        continue;
                    };
                    if let Some(sum) = mik.checked_add(mkj) {
                        self.tighten(i, j, sum);
                    }
                }
            }
        }
        // Strong closure tightening via unary self-bounds.
        for i in 0..dim {
            let Some(bi) = self.m[self.idx(i, i ^ 1)] else {
                continue;
            };
            for j in 0..dim {
                let Some(bj) = self.m[self.idx(j ^ 1, j)] else {
                    continue;
                };
                if let Some(sum) = bi.checked_add(bj) {
                    self.tighten(i, j, sum / 2);
                }
            }
        }
    }

    /// True if constraints are contradictory (negative cycle on diagonal).
    pub fn is_unsat(&self) -> bool {
        if self.m.is_empty() {
            return false;
        }
        let dim = self.n * 2;
        for i in 0..dim {
            if let Some(d) = self.m[self.idx(i, i)]
                && d < 0
            {
                return true;
            }
        }
        false
    }

    /// Extract closed interval `(lo, hi)` for variable `x`.
    pub fn interval(&self, x: usize) -> (Option<i64>, Option<i64>) {
        if self.m.is_empty() {
            return (None, None);
        }
        let lo = self.m[self.idx(2 * x, 2 * x + 1)].map(|c| {
            // `-2*x <= c`  =>  `x >= ceil(-c / 2)`
            let neg = c.saturating_neg();
            if neg >= 0 { (neg + 1) / 2 } else { neg / 2 }
        });
        let hi = self.m[self.idx(2 * x + 1, 2 * x)].map(|c| {
            // `2*x <= c`  =>  `x <= floor(c / 2)`
            if c >= 0 { c / 2 } else { (c - 1) / 2 }
        });
        (lo, hi)
    }

    /// Proves `x - y <= c` from the closed DBM.
    pub fn proves_diff_le(&self, x: usize, y: usize, c: i64) -> bool {
        if self.m.is_empty() {
            return false;
        }
        self.m[self.idx(2 * y, 2 * x)].is_some_and(|bound| bound <= c)
    }

    /// Proves `x < y` (i.e. `x - y <= -1`).
    pub fn proves_lt(&self, x: usize, y: usize) -> bool {
        self.proves_diff_le(x, y, -1)
    }

    /// Soundly project out (forget) all constraints involving variable `x`.
    /// Closes the DBM first so transitive constraints among remaining variables
    /// are preserved before clearing `x`'s rows and columns.
    pub fn forget(&mut self, x: usize) {
        if self.m.is_empty() || x >= self.n {
            return;
        }
        self.close();
        let dim = self.n * 2;
        let stride = self.stride;
        let u0 = 2 * x;
        let u1 = 2 * x + 1;
        for i in 0..dim {
            self.m[u0 * stride + i] = None;
            self.m[u1 * stride + i] = None;
            self.m[i * stride + u0] = None;
            self.m[i * stride + u1] = None;
        }
        self.m[u0 * stride + u0] = Some(0);
        self.m[u1 * stride + u1] = Some(0);
    }

    /// Proves `x != 0` (`x > 0` or `x < 0`).
    pub fn proves_non_zero(&self, x: usize) -> bool {
        let (lo, hi) = self.interval(x);
        lo.is_some_and(|l| l > 0) || hi.is_some_and(|h| h < 0)
    }

    /// Proves signed 64-bit integer division or remainder (`a ~/ b`, `a ÷ b`,
    /// `a mod b`) cannot trap: the divisor is non-zero AND the checked overflow
    /// pair `(i64::MIN, -1)` is impossible (`b > 0`, `b <= -2`, or `a > i64::MIN`).
    pub fn proves_div_rem_safe(
        &self,
        lhs: Option<(Option<i64>, Option<i64>)>,
        rhs: Option<(Option<i64>, Option<i64>)>,
    ) -> bool {
        let Some((bl, bh)) = rhs else {
            return false;
        };
        if bl.is_some_and(|l| l > 0) || bh.is_some_and(|h| h < -1) {
            return true;
        }
        if bh.is_some_and(|h| h < 0) {
            return lhs.is_some_and(|(al, _)| al.is_some_and(|l| l > i64::MIN));
        }
        false
    }

    /// Proves array index `idx` is strictly within `0 <= idx < len`.
    pub fn proves_in_bounds(&self, idx: usize, len: usize) -> bool {
        let (lo, _) = self.interval(idx);
        lo.is_some_and(|l| l >= 0) && self.proves_lt(idx, len)
    }

    /// Proves signed 64-bit `a + b` cannot overflow.
    pub fn proves_add_safe(
        &self,
        (al, ah): (Option<i64>, Option<i64>),
        (bl, bh): (Option<i64>, Option<i64>),
    ) -> bool {
        let lo_ok = matches!((al, bl), (Some(a), Some(b)) if a.checked_add(b).is_some());
        let hi_ok = matches!((ah, bh), (Some(a), Some(b)) if a.checked_add(b).is_some());
        lo_ok && hi_ok
    }

    /// Proves signed 64-bit `a - b` cannot overflow.
    pub fn proves_sub_safe(
        &self,
        (al, ah): (Option<i64>, Option<i64>),
        (bl, bh): (Option<i64>, Option<i64>),
    ) -> bool {
        let lo_ok = matches!((al, bh), (Some(a), Some(b)) if a.checked_sub(b).is_some());
        let hi_ok = matches!((ah, bl), (Some(a), Some(b)) if a.checked_sub(b).is_some());
        lo_ok && hi_ok
    }

    /// Proves signed 64-bit `a * b` cannot overflow.
    pub fn proves_mul_safe(
        &self,
        (al, ah): (Option<i64>, Option<i64>),
        (bl, bh): (Option<i64>, Option<i64>),
    ) -> bool {
        let (Some(a0), Some(a1), Some(b0), Some(b1)) = (al, ah, bl, bh) else {
            return false;
        };
        a0.checked_mul(b0).is_some()
            && a0.checked_mul(b1).is_some()
            && a1.checked_mul(b0).is_some()
            && a1.checked_mul(b1).is_some()
    }

    /// Convenience check for `CheckedOp`.
    pub fn checked(proved: bool) -> CheckedOp {
        if proved {
            CheckedOp::Proved
        } else {
            CheckedOp::Checked
        }
    }
}

/// Run octagon / difference-logic proof discharge across all ASTs, recording
/// trap-free AST nodes in `solver.proved_ops` and human-readable span records
/// in `solver.proved_traps`.
// r[impl lina.blood3.octagon]
pub(crate) fn check(solver: &mut Solver, asts: &[&Ast]) -> Result<()> {
    let mut proved_ops: FxHashSet<NodeId> = FxHashSet::default();
    let mut proved_traps: Vec<ProvedTrap> = Vec::new();
    for ast in asts {
        for stmt in ast.stmts() {
            if let StmtKind::Item(item) = stmt.kind() {
                visit_item(solver, item, &mut proved_ops, &mut proved_traps);
            }
        }
    }
    solver.proved_ops = proved_ops;
    solver.proved_traps = proved_traps;
    Ok(())
}

fn visit_item(
    solver: &Solver,
    item: &Item,
    proved_ops: &mut FxHashSet<NodeId>,
    proved_traps: &mut Vec<ProvedTrap>,
) {
    match item.kind() {
        ItemKind::Function(f) => check_fn(solver, f, proved_ops, proved_traps),
        ItemKind::Impl(imp) => {
            for m in &imp.items {
                visit_item(solver, m, proved_ops, proved_traps);
            }
        }
        _ => {}
    }
}

fn check_fn(
    _solver: &Solver,
    f: &Function,
    proved_ops: &mut FxHashSet<NodeId>,
    proved_traps: &mut Vec<ProvedTrap>,
) {
    let mut oct = Octagon::new();
    for p in &f.parameters {
        if let Some(id) = p.left.as_ident() {
            let _ = oct.var(&id.lexeme);
        }
        for pred in &p.wheres {
            if let Some(id) = p.left.as_ident() {
                let lifted = crate::contracts::subst_it(pred, &id.lexeme);
                assume_expr(&lifted, true, &mut oct);
            }
        }
    }
    for w in &f.wheres {
        assume_expr(w, true, &mut oct);
    }
    oct.close();
    if oct.is_unsat() {
        return;
    }
    let mut ctx = ProverCtx {
        proved_ops,
        proved_traps,
    };
    ctx.expr(&f.body, &mut oct);
}

struct ProverCtx<'a> {
    proved_ops: &'a mut FxHashSet<NodeId>,
    proved_traps: &'a mut Vec<ProvedTrap>,
}

impl<'a> ProverCtx<'a> {
    fn record(&mut self, expr: &Expr, kind: TrapKind, reason: impl Into<String>) {
        if self.proved_ops.insert(expr.id()) {
            self.proved_traps.push(ProvedTrap {
                span: expr.location(),
                kind,
                reason: reason.into(),
            });
        }
    }

    fn stmt(&mut self, stmt: &Stmt, oct: &mut Octagon) {
        match stmt.kind() {
            StmtKind::Expr(e) => self.expr(e, oct),
            StmtKind::Let(l) => {
                self.expr(&l.right, oct);
                let rhs_iv = expr_interval(&l.right, oct);
                forget_pat(&l.left, oct);
                if let Some(id) = l.left.as_ident() {
                    if let Some((lo, hi)) = rhs_iv
                        && let Some(v) = oct.var(&id.lexeme)
                    {
                        if let Some(lo) = lo {
                            oct.assume_ge(v, lo);
                        }
                        if let Some(hi) = hi {
                            oct.assume_le_const(v, hi);
                        }
                        oct.close();
                    }
                }
                if let Some(el) = &l.else_branch {
                    self.expr(el, &mut oct.clone());
                }
            }
            StmtKind::Assignment(a) => {
                self.expr(&a.right, oct);
                let rhs_iv = if a.op == AssignmentOp::Identity {
                    expr_interval(&a.right, oct)
                } else {
                    None
                };
                if let Some(id) = a.left.as_ident() {
                    if let Some(v) = oct.lookup(&id.lexeme) {
                        oct.forget(v);
                    }
                    if let Some((lo, hi)) = rhs_iv
                        && let Some(v) = oct.var(&id.lexeme)
                    {
                        if let Some(lo) = lo {
                            oct.assume_ge(v, lo);
                        }
                        if let Some(hi) = hi {
                            oct.assume_le_const(v, hi);
                        }
                        oct.close();
                    }
                }
            }
            _ => {}
        }
    }

    fn expr(&mut self, expr: &Expr, oct: &mut Octagon) {
        match expr.kind() {
            ExprKind::Block(b) => {
                let mut scoped = oct.clone();
                for s in &b.body {
                    self.stmt(s, &mut scoped);
                }
                if let Some(tail) = &b.yielded_expr {
                    self.expr(tail, &mut scoped);
                }
                forget_assigned_in_expr(expr, oct);
            }
            ExprKind::If(i) => {
                self.expr(&i.condition, oct);
                let mut then_oct = oct.clone();
                assume_expr(&i.condition, true, &mut then_oct);
                then_oct.close();
                if !then_oct.is_unsat() {
                    self.expr(&i.main_body, &mut then_oct);
                }
                if let Some(el) = &i.else_expr {
                    let mut else_oct = oct.clone();
                    assume_expr(&i.condition, false, &mut else_oct);
                    else_oct.close();
                    if !else_oct.is_unsat() {
                        self.expr(el, &mut else_oct);
                    }
                }
                forget_assigned_in_expr(&i.main_body, oct);
                if let Some(el) = &i.else_expr {
                    forget_assigned_in_expr(el, oct);
                }
            }
            ExprKind::For(fo) => {
                self.expr(&fo.iterator, oct);
                let mut body_oct = oct.clone();
                forget_assigned_in_expr(&fo.body, &mut body_oct);
                forget_pat(&fo.binding, &mut body_oct);
                // For `for i in lo..hi` / `for i in 0..xs.len()`, seed exact loop-var bounds.
                if let Some(id) = fo.binding.as_ident()
                    && let ExprKind::Range(r) = fo.iterator.kind()
                    && let Some(iv) = body_oct.var(&id.lexeme)
                {
                    if let Some(lo) = const_i64(&r.start) {
                        body_oct.assume_ge(iv, lo);
                    } else if let Some(lv) = var_or_len(&r.start, &mut body_oct) {
                        body_oct.assume_diff_le(lv, iv, 0); // lo <= i  =>  lo - i <= 0
                    }
                    let strict = !r.inclusive;
                    if let Some(hi) = const_i64(&r.end) {
                        let bound = if strict { hi.saturating_sub(1) } else { hi };
                        body_oct.assume_le_const(iv, bound);
                    } else if let Some(hv) = var_or_len(&r.end, &mut body_oct) {
                        let c = if strict { -1 } else { 0 };
                        body_oct.assume_diff_le(iv, hv, c); // i - hi <= -1 (or 0)
                    }
                    body_oct.close();
                }
                self.expr(&fo.body, &mut body_oct);
                forget_assigned_in_expr(&fo.body, oct);
            }
            ExprKind::Access(Access::Square { left, key, .. }) => {
                self.expr(left, oct);
                self.expr(key, oct);
                if let Some(arr_name) = left.as_ident().map(|i| format!("{}.len", i.lexeme))
                    && let Some(len_v) = oct.lookup(&arr_name)
                    && let Some(idx_v) = key.as_ident().and_then(|i| oct.lookup(&i.lexeme))
                    && oct.proves_in_bounds(idx_v, len_v)
                {
                    self.record(
                        expr,
                        TrapKind::Bounds,
                        format!("octagon proved 0 <= {} < {arr_name}", key),
                    );
                }
            }
            ExprKind::Evaluation(ev) => {
                self.expr(&ev.left, oct);
                self.expr(&ev.right, oct);
                let l_iv = expr_interval(&ev.left, oct);
                let r_iv = expr_interval(&ev.right, oct);
                match ev.op {
                    EvaluationOp::Plus => {
                        if let (Some(a), Some(b)) = (l_iv, r_iv)
                            && oct.proves_add_safe(a, b)
                        {
                            self.record(expr, TrapKind::Overflow, "octagon proved `+` fits in i64");
                        }
                    }
                    EvaluationOp::Minus => {
                        if let (Some(a), Some(b)) = (l_iv, r_iv)
                            && oct.proves_sub_safe(a, b)
                        {
                            self.record(expr, TrapKind::Overflow, "octagon proved `-` fits in i64");
                        }
                    }
                    EvaluationOp::Multiply => {
                        if let (Some(a), Some(b)) = (l_iv, r_iv)
                            && oct.proves_mul_safe(a, b)
                        {
                            self.record(expr, TrapKind::Overflow, "octagon proved `*` fits in i64");
                        }
                    }
                    EvaluationOp::Modulo => {
                        if oct.proves_div_rem_safe(l_iv, r_iv) {
                            self.record(
                                expr,
                                TrapKind::ModByZero,
                                "octagon proved modulo divisor is non-zero and cannot overflow",
                            );
                        }
                    }
                    EvaluationOp::Div | EvaluationOp::Obelus => {
                        if oct.proves_div_rem_safe(l_iv, r_iv) {
                            self.record(
                                expr,
                                TrapKind::DivByZero,
                                "octagon proved divisor is non-zero and cannot overflow",
                            );
                        }
                    }
                    _ => {}
                }
            }
            ExprKind::Grouping(g) => self.expr(&g.inner, oct),
            ExprKind::Unary(u) => self.expr(&u.right, oct),
            ExprKind::Equality(e) => {
                self.expr(&e.left, oct);
                self.expr(&e.right, oct);
            }
            ExprKind::Logical(l) => {
                self.expr(&l.left, oct);
                self.expr(&l.right, oct);
            }
            ExprKind::Call(c) => {
                self.expr(&c.left, oct);
                for arg in &c.arguments {
                    self.expr(&arg.value, oct);
                }
            }
            ExprKind::Match(m) => {
                self.expr(&m.identity, oct);
                for case in &m.cases {
                    let mut arm_oct = oct.clone();
                    if let Some(g) = case.guard() {
                        self.expr(g, &mut arm_oct);
                        assume_expr(g, true, &mut arm_oct);
                        arm_oct.close();
                    }
                    self.expr(case.body(), &mut arm_oct);
                }
                forget_assigned_in_expr(expr, oct);
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.expr(v, oct);
                }
            }
            ExprKind::Raise(r) => self.expr(&r.value, oct),
            ExprKind::Unwrap(u) => self.expr(&u.expr, oct),
            ExprKind::Access(Access::Dot { left, .. }) => self.expr(left, oct),
            ExprKind::While(w) => {
                let mut body_oct = oct.clone();
                forget_assigned_in_expr(&w.header, &mut body_oct);
                forget_assigned_in_expr(&w.body, &mut body_oct);
                self.expr(&w.header, &mut body_oct);
                assume_expr(&w.header, true, &mut body_oct);
                body_oct.close();
                if !body_oct.is_unsat() {
                    self.expr(&w.body, &mut body_oct);
                }
                forget_assigned_in_expr(&w.header, oct);
                forget_assigned_in_expr(&w.body, oct);
            }
            ExprKind::Loop(_) | ExprKind::Closure(_) => {
                forget_assigned_in_expr(expr, oct);
            }
            _ => {}
        }
    }
}

fn forget_pat(pat: &Pat, oct: &mut Octagon) {
    struct PatForget<'a>(&'a mut Octagon);
    impl Visitor for PatForget<'_> {
        fn pat(&mut self, pat: &Pat) {
            if let PatKind::Ident(id) = pat.kind()
                && let Some(v) = self.0.lookup(&id.lexeme)
            {
                self.0.forget(v);
            }
        }
    }
    walk_pat(pat, &mut PatForget(oct));
}

fn forget_assigned_in_expr(expr: &Expr, oct: &mut Octagon) {
    struct AssignedForget<'a>(&'a mut Octagon);
    impl Visitor for AssignedForget<'_> {
        fn stmt(&mut self, stmt: &Stmt) {
            if let StmtKind::Assignment(a) = stmt.kind()
                && let Some(id) = a.left.as_ident()
                && let Some(v) = self.0.lookup(&id.lexeme)
            {
                self.0.forget(v);
            }
        }
    }
    walk_expr(expr, &mut AssignedForget(oct));
}

fn const_i64(expr: &Expr) -> Option<i64> {
    match expr.kind() {
        ExprKind::Literal(Literal::Int(n)) => Some(*n),
        ExprKind::Unary(u) if u.op == UnaryOp::Negative => {
            if let ExprKind::Literal(Literal::Int(n)) = u.right.kind() {
                n.checked_neg()
            } else {
                None
            }
        }
        ExprKind::Grouping(g) => const_i64(&g.inner),
        _ => None,
    }
}

fn var_or_len_name(expr: &Expr) -> Option<String> {
    match expr.kind() {
        ExprKind::Grouping(g) => var_or_len_name(&g.inner),
        ExprKind::Ident(id) => Some(id.lexeme.clone()),
        ExprKind::Access(Access::Dot { left, right, .. })
            if right.as_ident().is_some_and(|i| i.lexeme == "len") =>
        {
            Some(format!("{}.len", left.as_ident()?.lexeme))
        }
        ExprKind::Call(c) if c.arguments.is_empty() => {
            let ExprKind::Access(Access::Dot { left, right, .. }) = c.left.kind() else {
                return None;
            };
            if right.as_ident().is_some_and(|i| i.lexeme == "len") {
                Some(format!("{}.len", left.as_ident()?.lexeme))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn var_or_len(expr: &Expr, oct: &mut Octagon) -> Option<usize> {
    let name = var_or_len_name(expr)?;
    let is_len = name.ends_with(".len");
    let v = oct.var(&name)?;
    if is_len {
        oct.assume_ge(v, 0);
    }
    Some(v)
}

fn expr_interval(expr: &Expr, oct: &Octagon) -> Option<(Option<i64>, Option<i64>)> {
    if let Some(c) = const_i64(expr) {
        return Some((Some(c), Some(c)));
    }
    if let Some(name) = var_or_len_name(expr)
        && let Some(v) = oct.lookup(&name)
    {
        return Some(oct.interval(v));
    }
    None
}

fn invert_cmp(op: EqualityOp) -> EqualityOp {
    match op {
        EqualityOp::Equal => EqualityOp::NotEqual,
        EqualityOp::NotEqual => EqualityOp::Equal,
        EqualityOp::Less => EqualityOp::GreaterOrEqual,
        EqualityOp::LessOrEqual => EqualityOp::Greater,
        EqualityOp::Greater => EqualityOp::LessOrEqual,
        EqualityOp::GreaterOrEqual => EqualityOp::Less,
    }
}

fn assume_expr(cond: &Expr, truth: bool, oct: &mut Octagon) {
    match cond.kind() {
        ExprKind::Grouping(g) => assume_expr(&g.inner, truth, oct),
        ExprKind::Unary(u) if u.op == UnaryOp::Not => assume_expr(&u.right, !truth, oct),
        ExprKind::Logical(l) => match (l.op, truth) {
            (LogicalOp::And, true) => {
                assume_expr(&l.left, true, oct);
                assume_expr(&l.right, true, oct);
            }
            (LogicalOp::Or, false) => {
                assume_expr(&l.left, false, oct);
                assume_expr(&l.right, false, oct);
            }
            _ => {}
        },
        ExprKind::Equality(eq) => {
            let op = if truth { eq.op } else { invert_cmp(eq.op) };
            // `var op const`
            if let Some(k) = const_i64(&eq.right)
                && let Some(x) = var_or_len(&eq.left, oct)
            {
                match op {
                    EqualityOp::Equal => oct.assume_bound(x, k, k),
                    EqualityOp::Less => oct.assume_le_const(x, k.saturating_sub(1)),
                    EqualityOp::LessOrEqual => oct.assume_le_const(x, k),
                    EqualityOp::Greater => oct.assume_ge(x, k.saturating_add(1)),
                    EqualityOp::GreaterOrEqual => oct.assume_ge(x, k),
                    EqualityOp::NotEqual => {}
                }
                return;
            }
            // `const op var`
            if let Some(k) = const_i64(&eq.left)
                && let Some(x) = var_or_len(&eq.right, oct)
            {
                match op {
                    EqualityOp::Equal => oct.assume_bound(x, k, k),
                    EqualityOp::Greater => oct.assume_le_const(x, k.saturating_sub(1)),
                    EqualityOp::GreaterOrEqual => oct.assume_le_const(x, k),
                    EqualityOp::Less => oct.assume_ge(x, k.saturating_add(1)),
                    EqualityOp::LessOrEqual => oct.assume_ge(x, k),
                    EqualityOp::NotEqual => {}
                }
                return;
            }
            // `x op y` (relational difference bound)
            if let (Some(x), Some(y)) = (var_or_len(&eq.left, oct), var_or_len(&eq.right, oct)) {
                match op {
                    EqualityOp::Equal => {
                        oct.assume_diff_le(x, y, 0);
                        oct.assume_diff_le(y, x, 0);
                    }
                    EqualityOp::Less => oct.assume_diff_le(x, y, -1),
                    EqualityOp::LessOrEqual => oct.assume_diff_le(x, y, 0),
                    EqualityOp::Greater => oct.assume_diff_le(y, x, -1),
                    EqualityOp::GreaterOrEqual => oct.assume_diff_le(y, x, 0),
                    EqualityOp::NotEqual => {}
                }
            }
        }
        _ => {}
    }
}
