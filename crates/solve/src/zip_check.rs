//! Unified `.zip()` equal-length proof discharge and explicit `ZipPolicy` checking.
//!
//! Removes silent truncation from `.zip()` across lists (`[T]`), iterators (`Iter` /
//! pull `() -> T?`), `Stream<T>`, and `Posts<T>`:
//!
//! - When equal length is statically proved (via the bounded [`Octagon`] difference-logic
//!   domain, matching literal/range lengths, `where` refinements, branch/early-exit guards,
//!   or length-preserving combinator chains), 2-arg `xs.zip(ys)` and 3-arg `xs.zip(ys, f)`
//!   compile directly with zero extra policy parameter.
//! - Otherwise, callers must supply an explicit `ZipPolicy` (`ZipPolicy::Strict`,
//!   `ZipPolicy::Truncate`, or `ZipPolicy::Pad(left, right)`).
// r[impl lina.zip.no-silent-truncation]
// r[impl lina.zip.equal-length-proof]
// r[impl lina.zip.policy]

use crate::{FxHashMap, Octagon, Result, Solver};
use miette::{Diagnostic, NamedSource, SourceSpan};
use parse::{
    Ast, Expr, ExprKind, Function, Item, ItemKind, Literal, Stmt, StmtKind,
    expr::{Access, EqualityOp, LogicalOp, UnaryOp},
};
use shared::{CheckedOp, Located, Location, ProvedTrap, TrapKind, Ty};
use std::sync::Arc;
use thiserror::Error;

/// Explicit mismatch policy supplied to `.zip()` when equal length is not statically proved.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZipPolicyKind {
    Strict,
    Truncate,
    Pad,
}

/// Sequence family targeted by a `.zip()` call.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZipReceiverKind {
    List,
    Iterator,
    Stream,
    Posts,
}

impl ZipReceiverKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::List => "list",
            Self::Iterator => "iterator",
            Self::Stream => "Stream",
            Self::Posts => "Posts",
        }
    }
}

/// Proof outcome for one `.zip()` call site.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ZipLengthProof {
    pub receiver: ZipReceiverKind,
    pub status: CheckedOp,
    pub policy: Option<ZipPolicyKind>,
    pub reason: String,
    pub span: Location,
}

/// Compile-time diagnostic emitted when `.zip()` cannot prove equal lengths and no explicit
/// `ZipPolicy` was provided.
// r[impl lina.zip.diagnostic]
#[derive(Error, Debug, Diagnostic)]
#[error("cannot prove equal lengths for `{receiver}.zip(...)` without an explicit `ZipPolicy`")]
#[diagnostic(help(
    "either prove equal lengths (e.g. `where a.len() == b.len()`, `if a.len() == b.len() {{ ... }}`, \
     or length-preserving transforms) or pass an explicit policy: \
     `ZipPolicy::Strict`, `ZipPolicy::Truncate`, or `ZipPolicy::Pad(left_default, right_default)`"
))]
pub struct ZipLengthError {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub receiver: String,
    pub label: String,
}

/// Symbolic length representation used alongside [`Octagon`] difference logic.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LenExpr {
    /// Exact compile-time element count (array literals, constant ranges).
    Lit(i64),
    /// Named sequence base with constant additive offset (`xs` = 0, `xs.before()` = -1,
    /// `Δ⁻¹ c` = +1).
    Base { key: String, offset: i32 },
    /// Prefix-dropped sequence (`xs.slice(k)`), equal when both base length and `start` match.
    Sliced { base: String, start: i64 },
}

impl LenExpr {
    fn shifted(self, delta: i32) -> Option<Self> {
        match self {
            Self::Lit(n) => Some(Self::Lit(n.saturating_add(i64::from(delta)).max(0))),
            Self::Base { key, offset } => Some(Self::Base {
                key,
                offset: offset.checked_add(delta)?,
            }),
            Self::Sliced { .. } => None,
        }
    }

    fn key_for_octagon(&self) -> Option<String> {
        match self {
            Self::Base { key, offset: 0 } => Some(format!("{key}.len")),
            _ => None,
        }
    }
}

/// True when `oct` statically proves `left_len == right_len` (i.e. both `left - right <= 0`
/// and `right - left <= 0`, or identical singleton intervals).
// r[impl lina.zip.equal-length-proof]
pub fn prove_equal_length(oct: &Octagon, left_len: &str, right_len: &str) -> bool {
    if left_len == right_len {
        return true;
    }
    let (Some(lv), Some(rv)) = (oct.lookup(left_len), oct.lookup(right_len)) else {
        return false;
    };
    if oct.proves_diff_le(lv, rv, 0) && oct.proves_diff_le(rv, lv, 0) {
        return true;
    }
    matches!(
        (oct.interval(lv), oct.interval(rv)),
        ((Some(a), Some(b)), (Some(c), Some(d))) if a == b && c == d && a == c
    )
}

/// Recognize an inline `ZipPolicy::Strict`, `ZipPolicy::Truncate`, or `ZipPolicy::Pad(..)`
/// expression directly from its AST shape.
pub fn policy_kind_from_expr(expr: &Expr) -> Option<ZipPolicyKind> {
    match expr.kind() {
        ExprKind::Grouping(g) => policy_kind_from_expr(&g.inner),
        ExprKind::Access(Access::DoubleColon { left, right })
            if left.as_ident().is_some_and(|i| i.lexeme == "ZipPolicy") =>
        {
            match right.lexeme.as_str() {
                "Strict" => Some(ZipPolicyKind::Strict),
                "Truncate" => Some(ZipPolicyKind::Truncate),
                _ => None,
            }
        }
        ExprKind::Call(c) => match c.left.kind() {
            ExprKind::Access(Access::DoubleColon { left, right })
                if left.as_ident().is_some_and(|i| i.lexeme == "ZipPolicy")
                    && right.lexeme == "Pad" =>
            {
                Some(ZipPolicyKind::Pad)
            }
            _ => None,
        },
        _ => None,
    }
}

/// Returns true if `ty` is the std `ZipPolicy<A, B>` enum.
pub(crate) fn is_zip_policy_ty(solver: &Solver, ty: &Ty) -> bool {
    match ty {
        Ty::Adt(aid, _) | Ty::Identity(aid, _) => solver.adts[*aid].name == "ZipPolicy",
        _ => false,
    }
}

/// Run unified `.zip()` equal-length / explicit-policy checks across all ASTs.
pub(crate) fn check(solver: &mut Solver, asts: &[&Ast]) -> Result<()> {
    let mut proofs: Vec<ZipLengthProof> = Vec::new();
    for ast in asts {
        let mut top_env = ZipEnv::new();
        for stmt in ast.stmts() {
            match stmt.kind() {
                StmtKind::Item(item) => visit_item(solver, item, &mut proofs)?,
                _ => {
                    let mut ctx = ZipCtx {
                        solver,
                        proofs: &mut proofs,
                    };
                    ctx.stmt(stmt, &mut top_env)?;
                }
            }
        }
    }
    for proof in proofs {
        if proof.status == CheckedOp::Proved && proof.policy.is_none() {
            solver.proved_traps.push(ProvedTrap {
                span: proof.span,
                kind: TrapKind::Bounds,
                reason: proof.reason,
            });
        }
    }
    Ok(())
}

fn visit_item(solver: &Solver, item: &Item, proofs: &mut Vec<ZipLengthProof>) -> Result<()> {
    match item.kind() {
        ItemKind::Function(f) => check_fn(solver, f, proofs),
        ItemKind::Impl(imp) => {
            for m in &imp.items {
                visit_item(solver, m, proofs)?;
            }
            Ok(())
        }
        _ => Ok(()),
    }
}

#[derive(Clone)]
struct ZipEnv {
    oct: Octagon,
    lens: FxHashMap<String, LenExpr>,
}

impl ZipEnv {
    fn new() -> Self {
        Self {
            oct: Octagon::new(),
            lens: FxHashMap::default(),
        }
    }

    fn bind_len(&mut self, name: String, len: LenExpr) {
        if let LenExpr::Lit(n) = &len {
            if let Some(v) = self.oct.var(&format!("{name}.len")) {
                self.oct.assume_bound(v, *n, *n);
                self.oct.close();
            }
        } else if let Some(rhs_key) = len.key_for_octagon()
            && let (Some(lv), Some(rv)) =
                (self.oct.var(&format!("{name}.len")), self.oct.var(&rhs_key))
        {
            self.oct.assume_diff_le(lv, rv, 0);
            self.oct.assume_diff_le(rv, lv, 0);
            self.oct.close();
        }
        self.lens.insert(name, len);
    }

    fn len_of(&self, expr: &Expr) -> Option<LenExpr> {
        match expr.kind() {
            ExprKind::Grouping(g) => self.len_of(&g.inner),
            ExprKind::Unary(u) if u.op == UnaryOp::Negative => self.len_of(&u.right),
            ExprKind::Literal(Literal::Array(items)) => {
                i64::try_from(items.len()).ok().map(LenExpr::Lit)
            }
            ExprKind::Range(r) => match (const_i64(&r.start), const_i64(&r.end)) {
                (Some(lo), Some(hi)) => {
                    let span = if r.inclusive {
                        hi.saturating_sub(lo).saturating_add(1)
                    } else {
                        hi.saturating_sub(lo)
                    };
                    Some(LenExpr::Lit(span.max(0)))
                }
                (Some(0), None) if !r.inclusive => len_expr_from_target(&r.end),
                _ => None,
            },
            ExprKind::Ident(id) => self.lens.get(&id.lexeme).cloned().or_else(|| {
                Some(LenExpr::Base {
                    key: id.lexeme.clone(),
                    offset: 0,
                })
            }),
            ExprKind::Access(Access::Identity { right }) => {
                let key = format!("self.{}", right.lexeme);
                self.lens
                    .get(&key)
                    .cloned()
                    .or(Some(LenExpr::Base { key, offset: 0 }))
            }
            ExprKind::Access(Access::Dot { left, right, .. }) => {
                let base = expr_dotted_key(left)?;
                let field = right.as_ident()?.lexeme.as_str();
                let key = format!("{base}.{field}");
                self.lens
                    .get(&key)
                    .cloned()
                    .or(Some(LenExpr::Base { key, offset: 0 }))
            }
            ExprKind::Call(c) => self.len_of_call(c),
            _ => None,
        }
    }

    fn len_of_call(&self, call: &parse::Call) -> Option<LenExpr> {
        let ExprKind::Access(Access::Dot { left, right, .. }) = call.left.kind() else {
            return None;
        };
        let name = right.as_ident()?.lexeme.as_str();
        match name {
            "list" if call.arguments.is_empty() => {
                let base = expr_dotted_key(left)?;
                let at_key = format!("{base}.at");
                self.lens.get(&at_key).cloned().or(Some(LenExpr::Base {
                    key: at_key,
                    offset: 0,
                }))
            }
            "map" | "each" | "mapi" | "running" | "running_back" | "reversed" | "reverse"
            | "sorted" | "sorted_by" | "shuffled" | "integrate" | "integrate_from"
            | "differentiate_from" | "delay" | "delay_from" | "neg" | "iter" => self.len_of(left),
            "before" | "after" | "forward_difference" | "shift" | "differentiate" => {
                self.len_of(left)?.shifted(-1)
            }
            "sum_before" | "sum_before_from" => self.len_of(left)?.shifted(1),
            "slice" => {
                let start = call.arguments.first().and_then(|a| const_i64(&a.value))?;
                let base_key = match self.len_of(left)? {
                    LenExpr::Base { key, offset: 0 } => key,
                    LenExpr::Lit(n) => {
                        return Some(LenExpr::Lit(n.saturating_sub(start).max(0)));
                    }
                    _ => return None,
                };
                Some(LenExpr::Sliced {
                    base: base_key,
                    start,
                })
            }
            "zip" => {
                let rhs = call.arguments.first()?;
                let l_len = self.len_of(left)?;
                let r_len = self.len_of(&rhs.value)?;
                if self.proves_len_eq(&l_len, &r_len).is_some() {
                    Some(l_len)
                } else {
                    None
                }
            }
            _ => None,
        }
    }

    fn proves_len_eq(&self, left: &LenExpr, right: &LenExpr) -> Option<String> {
        if left == right {
            return Some(format!("structural length equality ({left:?})"));
        }
        match (left, right) {
            (
                LenExpr::Base {
                    key: lk,
                    offset: lo,
                },
                LenExpr::Base {
                    key: rk,
                    offset: ro,
                },
            ) if lo == ro => {
                let l_oct = format!("{lk}.len");
                let r_oct = format!("{rk}.len");
                if prove_equal_length(&self.oct, &l_oct, &r_oct) {
                    return Some(format!("octagon proved {l_oct} == {r_oct} (offset {lo:+})"));
                }
            }
            (
                LenExpr::Sliced {
                    base: lb,
                    start: ls,
                },
                LenExpr::Sliced {
                    base: rb,
                    start: rs,
                },
            ) if ls == rs => {
                let l_oct = format!("{lb}.len");
                let r_oct = format!("{rb}.len");
                if prove_equal_length(&self.oct, &l_oct, &r_oct) {
                    return Some(format!(
                        "octagon proved {l_oct} == {r_oct} after matching slice({ls})"
                    ));
                }
            }
            _ => {}
        }
        if let (Some(lk), Some(rk)) = (left.key_for_octagon(), right.key_for_octagon())
            && prove_equal_length(&self.oct, &lk, &rk)
        {
            return Some(format!("octagon proved {lk} == {rk}"));
        }
        None
    }
}

fn check_fn(solver: &Solver, f: &Function, proofs: &mut Vec<ZipLengthProof>) -> Result<()> {
    let mut env = ZipEnv::new();
    for p in &f.parameters {
        if let Some(id) = p.left.as_ident() {
            let _ = env.oct.var(&format!("{}.len", id.lexeme));
            for pred in &p.wheres {
                let lifted = crate::contracts::subst_it(pred, &id.lexeme);
                assume_len_expr(&lifted, true, &mut env.oct);
            }
        }
    }
    for w in &f.wheres {
        assume_len_expr(w, true, &mut env.oct);
    }
    env.oct.close();
    if env.oct.is_unsat() {
        return Ok(());
    }
    let mut ctx = ZipCtx { solver, proofs };
    ctx.expr(&f.body, &mut env)
}

struct ZipCtx<'a> {
    solver: &'a Solver,
    proofs: &'a mut Vec<ZipLengthProof>,
}

impl<'a> ZipCtx<'a> {
    fn stmt(&mut self, stmt: &Stmt, env: &mut ZipEnv) -> Result<()> {
        match stmt.kind() {
            StmtKind::Expr(e) => {
                self.expr(e, env)?;
                // Early-exit guard: `if a.len() != b.len() { panic(...); }`
                if let ExprKind::If(i) = e.kind()
                    && i.else_expr.is_none()
                    && expr_always_exits(&i.main_body)
                {
                    assume_len_expr(&i.condition, false, &mut env.oct);
                    env.oct.close();
                }
            }
            StmtKind::Let(l) => {
                self.expr(&l.right, env)?;
                if let Some(id) = l.left.as_ident() {
                    if let Some(len) = env.len_of(&l.right) {
                        env.bind_len(id.lexeme.clone(), len);
                    }
                    if let Some(c) = const_i64(&l.right)
                        && let Some(v) = env.oct.var(&id.lexeme)
                    {
                        env.oct.assume_bound(v, c, c);
                        env.oct.close();
                    }
                }
                if let Some(el) = &l.else_branch {
                    self.expr(el, &mut env.clone())?;
                }
            }
            StmtKind::Assignment(a) => {
                self.expr(&a.right, env)?;
                if let Some(id) = a.left.as_ident() {
                    env.lens.remove(&id.lexeme);
                }
            }
            StmtKind::Item(item) => visit_item(self.solver, item, self.proofs)?,
            _ => {}
        }
        Ok(())
    }

    fn expr(&mut self, expr: &Expr, env: &mut ZipEnv) -> Result<()> {
        match expr.kind() {
            ExprKind::Block(b) => {
                let mut scoped = env.clone();
                for s in &b.body {
                    self.stmt(s, &mut scoped)?;
                }
                if let Some(tail) = &b.yielded_expr {
                    self.expr(tail, &mut scoped)?;
                }
            }
            ExprKind::If(i) => {
                self.expr(&i.condition, env)?;
                let mut then_env = env.clone();
                assume_len_expr(&i.condition, true, &mut then_env.oct);
                then_env.oct.close();
                if !then_env.oct.is_unsat() {
                    self.expr(&i.main_body, &mut then_env)?;
                }
                if let Some(el) = &i.else_expr {
                    let mut else_env = env.clone();
                    assume_len_expr(&i.condition, false, &mut else_env.oct);
                    else_env.oct.close();
                    if !else_env.oct.is_unsat() {
                        self.expr(el, &mut else_env)?;
                    }
                }
            }
            ExprKind::For(fo) => {
                self.expr(&fo.iterator, env)?;
                let mut body_env = env.clone();
                self.expr(&fo.body, &mut body_env)?;
            }
            ExprKind::While(w) => {
                self.expr(&w.header, env)?;
                let mut body_env = env.clone();
                assume_len_expr(&w.header, true, &mut body_env.oct);
                body_env.oct.close();
                self.expr(&w.body, &mut body_env)?;
            }
            ExprKind::Call(c) => {
                self.expr(&c.left, env)?;
                for arg in &c.arguments {
                    self.expr(&arg.value, env)?;
                }
                self.check_call(expr.location(), c, env)?;
            }
            ExprKind::Match(m) => {
                self.expr(&m.identity, env)?;
                for case in &m.cases {
                    let mut arm_env = env.clone();
                    if let Some(g) = case.guard() {
                        self.expr(g, &mut arm_env)?;
                        assume_len_expr(g, true, &mut arm_env.oct);
                        arm_env.oct.close();
                    }
                    self.expr(case.body(), &mut arm_env)?;
                }
            }
            ExprKind::Grouping(g) => self.expr(&g.inner, env)?,
            ExprKind::Unary(u) => self.expr(&u.right, env)?,
            ExprKind::Equality(e) => {
                self.expr(&e.left, env)?;
                self.expr(&e.right, env)?;
            }
            ExprKind::Logical(l) => {
                self.expr(&l.left, env)?;
                self.expr(&l.right, env)?;
            }
            ExprKind::Evaluation(ev) => {
                self.expr(&ev.left, env)?;
                self.expr(&ev.right, env)?;
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.expr(v, env)?;
                }
            }
            ExprKind::Raise(r) => self.expr(&r.value, env)?,
            ExprKind::Unwrap(u) => self.expr(&u.expr, env)?,
            ExprKind::Access(Access::Dot { left, .. }) => self.expr(left, env)?,
            ExprKind::Access(Access::Square { left, key, .. }) => {
                self.expr(left, env)?;
                self.expr(key, env)?;
            }
            ExprKind::Closure(cl) => {
                let mut closure_env = env.clone();
                self.expr(&cl.body, &mut closure_env)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn check_call(&mut self, call_loc: Location, call: &parse::Call, env: &ZipEnv) -> Result<()> {
        let ExprKind::Access(Access::Dot { left, right, .. }) = call.left.kind() else {
            return Ok(());
        };
        let Some(name) = right.as_ident().map(|i| i.lexeme.as_str()) else {
            return Ok(());
        };
        if name != "zip" && name != "zip_with_policy" {
            return Ok(());
        }
        let Some(recv_kind) = receiver_kind(self.solver, left) else {
            return Ok(());
        };
        let Some(rhs) = call.arguments.first() else {
            return Ok(());
        };

        // Explicit policy argument (`ZipPolicy::Strict`, `ZipPolicy::Truncate`,
        // `ZipPolicy::Pad(a, b)`, or any binding typed `ZipPolicy<..>`).
        if let Some(last) = call.arguments.last()
            && call.arguments.len() >= 2
        {
            let policy_kind = policy_kind_from_expr(&last.value);
            let typed_policy = self
                .solver
                .node_ty(last.value.id())
                .is_some_and(|ty| is_zip_policy_ty(self.solver, &ty));
            if policy_kind.is_some() || typed_policy {
                let status = match policy_kind {
                    Some(ZipPolicyKind::Truncate | ZipPolicyKind::Pad) => CheckedOp::Proved,
                    _ => CheckedOp::Checked,
                };
                self.proofs.push(ZipLengthProof {
                    receiver: recv_kind,
                    status,
                    policy: policy_kind,
                    reason: format!("explicit ZipPolicy supplied for {}.zip", recv_kind.as_str()),
                    span: call_loc,
                });
                return Ok(());
            }
        }

        // Static equal-length proof check for policy-free `.zip(rhs)` / `.zip(rhs, f)`.
        if let (Some(l_len), Some(r_len)) = (env.len_of(left), env.len_of(&rhs.value))
            && let Some(reason) = env.proves_len_eq(&l_len, &r_len)
        {
            self.proofs.push(ZipLengthProof {
                receiver: recv_kind,
                status: CheckedOp::Proved,
                policy: None,
                reason,
                span: call_loc,
            });
            return Ok(());
        }

        Err(ZipLengthError {
            src: self.solver.src(call_loc),
            at: call_loc.into(),
            receiver: recv_kind.as_str().to_string(),
            label: "equal lengths could not be proved statically; silent truncation is forbidden"
                .to_string(),
        }
        .into())
    }
}

fn receiver_kind(solver: &Solver, left: &Expr) -> Option<ZipReceiverKind> {
    let ty = solver.node_ty(left.id())?;
    match ty {
        Ty::Array(..) => Some(ZipReceiverKind::List),
        Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
            if solver.prelude_adts.get("Stream") == Some(&aid) {
                Some(ZipReceiverKind::Stream)
            } else if solver.prelude_adts.get("Posts") == Some(&aid) {
                Some(ZipReceiverKind::Posts)
            } else if solver.walks_by_iter(&ty) {
                Some(ZipReceiverKind::Iterator)
            } else {
                None
            }
        }
        Ty::Fn(h) if h.parameters.is_empty() && matches!(h.return_ty.as_ref(), Ty::Option(_)) => {
            Some(ZipReceiverKind::Iterator)
        }
        other if solver.walks_by_iter(&other) => Some(ZipReceiverKind::Iterator),
        _ => None,
    }
}

fn expr_always_exits(expr: &Expr) -> bool {
    match expr.kind() {
        ExprKind::Return(_) | ExprKind::Raise(_) => true,
        ExprKind::Grouping(g) => expr_always_exits(&g.inner),
        ExprKind::Block(b) => {
            b.body.iter().any(|s| match s.kind() {
                StmtKind::Expr(e) => expr_always_exits(e),
                _ => false,
            }) || b
                .yielded_expr
                .as_ref()
                .is_some_and(|tail| expr_always_exits(tail))
        }
        ExprKind::Call(c) => c.left.as_ident().is_some_and(|id| id.lexeme == "panic"),
        _ => false,
    }
}

fn expr_dotted_key(expr: &Expr) -> Option<String> {
    match expr.kind() {
        ExprKind::Grouping(g) => expr_dotted_key(&g.inner),
        ExprKind::Ident(id) => Some(id.lexeme.clone()),
        ExprKind::Access(Access::Identity { right }) => Some(format!("self.{}", right.lexeme)),
        ExprKind::Access(Access::Dot { left, right, .. }) => {
            let base = expr_dotted_key(left)?;
            Some(format!("{base}.{}", right.as_ident()?.lexeme))
        }
        _ => None,
    }
}

fn len_expr_from_target(expr: &Expr) -> Option<LenExpr> {
    match expr.kind() {
        ExprKind::Grouping(g) => len_expr_from_target(&g.inner),
        ExprKind::Access(Access::Dot { left, right, .. })
            if right.as_ident().is_some_and(|i| i.lexeme == "len") =>
        {
            Some(LenExpr::Base {
                key: expr_dotted_key(left)?,
                offset: 0,
            })
        }
        ExprKind::Call(c) if c.arguments.is_empty() => {
            let ExprKind::Access(Access::Dot { left, right, .. }) = c.left.kind() else {
                return None;
            };
            if right.as_ident().is_some_and(|i| i.lexeme == "len") {
                Some(LenExpr::Base {
                    key: expr_dotted_key(left)?,
                    offset: 0,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

fn len_key(expr: &Expr) -> Option<String> {
    match expr.kind() {
        ExprKind::Grouping(g) => len_key(&g.inner),
        ExprKind::Ident(id) => Some(id.lexeme.clone()),
        ExprKind::Access(Access::Identity { right }) => Some(format!("self.{}", right.lexeme)),
        ExprKind::Access(Access::Dot { left, right, .. })
            if right.as_ident().is_some_and(|i| i.lexeme == "len") =>
        {
            Some(format!("{}.len", expr_dotted_key(left)?))
        }
        ExprKind::Call(c) if c.arguments.is_empty() => {
            let ExprKind::Access(Access::Dot { left, right, .. }) = c.left.kind() else {
                return None;
            };
            if right.as_ident().is_some_and(|i| i.lexeme == "len") {
                Some(format!("{}.len", expr_dotted_key(left)?))
            } else {
                None
            }
        }
        _ => None,
    }
}

fn intern_len(expr: &Expr, oct: &mut Octagon) -> Option<usize> {
    let key = len_key(expr)?;
    let is_len = key.ends_with(".len");
    let v = oct.var(&key)?;
    if is_len {
        oct.assume_ge(v, 0);
    }
    Some(v)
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

fn assume_len_expr(cond: &Expr, truth: bool, oct: &mut Octagon) {
    match cond.kind() {
        ExprKind::Grouping(g) => assume_len_expr(&g.inner, truth, oct),
        ExprKind::Unary(u) if u.op == UnaryOp::Not => assume_len_expr(&u.right, !truth, oct),
        ExprKind::Logical(l) => match (l.op, truth) {
            (LogicalOp::And, true) => {
                assume_len_expr(&l.left, true, oct);
                assume_len_expr(&l.right, true, oct);
            }
            (LogicalOp::Or, false) => {
                assume_len_expr(&l.left, false, oct);
                assume_len_expr(&l.right, false, oct);
            }
            _ => {}
        },
        ExprKind::Equality(eq) => {
            let op = if truth { eq.op } else { invert_cmp(eq.op) };
            if let Some(k) = const_i64(&eq.right)
                && let Some(x) = intern_len(&eq.left, oct)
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
            if let Some(k) = const_i64(&eq.left)
                && let Some(x) = intern_len(&eq.right, oct)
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
            if let (Some(x), Some(y)) = (intern_len(&eq.left, oct), intern_len(&eq.right, oct)) {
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
