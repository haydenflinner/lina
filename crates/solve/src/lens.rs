//! Known-length facts that live beside the type layer.
//!
//! `[T; n]` makes a length part of the type, but most array values are growable --
//! a literal like `[1, 2, 3]` types as plain `[int]` while still having a
//! statically knowable length. The functions here merge both sources so `where`
//! predicates and `[T; n]` contracts can be proven at compile time where
//! possible, and everything unproven falls back to entry/runtime checks.
//!
//! Only *immutable* facts count toward a compile-time answer: a declared
//! `[T; n]` can't change length, and a literal's shape is fixed at its own
//! node. Growable bindings deliberately stay out of scope -- `let xs = [1, 2]`
//! followed by `xs.push(3)` would leave a stale "2" on the binding's name, so
//! only the literal itself answers for its length.

use crate::FxHashMap;

use parse::{
    Argument, Expr, ExprKind, Literal, StmtKind,
    components::Binding,
    expr::{Access, EqualityOp, EvaluationOp, LogicalOp, UnaryOp},
};
use shared::{Located, Location};

use crate::{
    Result, Solver,
    components::{DecId, DecKind, FnParam, Ty, TyExt},
    errors::{ArrayLenMismatch, EnsuresViolation, WhereViolation},
    utils::reduce,
};

/// What a `where`-predicate ident maps to at a call site.
enum ArgRef<'a> {
    /// The caller's expression occupying that parameter slot.
    Expr(&'a Expr),
    /// The parameter's declared default, used when the caller passed nothing.
    Default(Literal),
}

impl Solver {
    /// The lengths this expr is proven to have, outermost-first (`[]` means nothing
    /// is known -- either a non-array or an array of unknown size). Facts come from
    /// the expr's own shape, an ident's declared dec type, or an access's left
    /// operand -- but never the expr's own node vid: fulfilling `expr` against
    /// `[T; n]` binds that vid to `Const(n)`, which would make the contract prove
    /// itself instead of checking the value.
    pub(crate) fn known_dims(&self, expr: &Expr) -> Vec<Option<usize>> {
        match expr.kind() {
            ExprKind::Ident(ident) => {
                let shape = self.shape_dims(expr);
                // the *dec's* vid, not this node's: it holds the declared type,
                // already concrete before any callsite unify could touch it
                let typed = self
                    .node_decs
                    .get(&ident.id)
                    .map(|&dec| Ty::Vid(self.decs[dec].vid).normalized(self).fixed_dims())
                    .unwrap_or_default();
                let depth = shape.len().max(typed.len());
                (0..depth)
                    .map(|i| {
                        shape
                            .get(i)
                            .copied()
                            .flatten()
                            .or_else(|| typed.get(i).copied().flatten())
                    })
                    .collect()
            }
            // `m[i]` yields a row whose dims are `m`'s tail; dot access yields a
            // field or method, not an array slice
            ExprKind::Access(Access::Square { left, .. }) => {
                let mut dims = self.known_dims(left);
                if !dims.is_empty() {
                    dims.remove(0);
                }
                dims
            }
            _ => self.shape_dims(expr),
        }
    }

    /// Lengths read off the expr's own shape -- array literals and groupings. A
    /// nested literal only proves inner dims when every element agrees on them:
    /// `[[1, 2], [3]]` knows its outer 2 but nothing inside.
    fn shape_dims(&self, expr: &Expr) -> Vec<Option<usize>> {
        match expr.kind() {
            ExprKind::Literal(Literal::Array(items)) => {
                let mut dims = vec![Some(items.len())];
                if let Some(first) = items.first() {
                    let inner = self.shape_dims(first);
                    if !inner.is_empty() && items.iter().all(|i| self.shape_dims(i) == inner) {
                        dims.extend(inner);
                    }
                }
                dims
            }
            ExprKind::Grouping(g) => self.shape_dims(&g.inner),
            _ => vec![],
        }
    }

    /// Runs right after `fulfill_ty`'s unify: unification admits an unknown length
    /// against a `Const` one (the runtime prologue re-checks it), so this is where
    /// a statically-known length either proves the contract or fails it outright.
    /// Anything left unproven is marked so emit wraps the value in a check.
    pub(crate) fn check_len_contract(&mut self, expr: &Expr, expected: &Ty) -> Result<()> {
        let want = expected.fixed_dims();
        if !want.iter().any(Option::is_some) {
            return Ok(());
        }
        let have = self.known_dims(expr);
        let mut needs_runtime = false;
        for (i, w) in want.iter().enumerate() {
            let Some(&want_n) = w.as_ref() else { continue };
            match have.get(i).copied().flatten() {
                Some(found) if found != want_n => {
                    let src = self.src(expr.location());
                    return Err(ArrayLenMismatch {
                        src,
                        at: expr.location().into(),
                        expected: expected.to_string(),
                        found: render_have(&have),
                    }
                    .into());
                }
                Some(_) => {}
                None => needs_runtime = true,
            }
        }
        if needs_runtime {
            self.len_checks.insert(expr.id(), want);
        }
        Ok(())
    }

    /// `f(args)` where `f` declares where-clauses: bind each param name to the
    /// caller's arg and try to prove the predicates. Provably false is a compile
    /// error; provably true or unknown both defer to the callee's entry check
    /// (true could elide it later, but entry checks are cheap and uniform).
    pub(crate) fn check_call_wheres(
        &mut self,
        fn_dec: DecId,
        params: &[FnParam],
        args_by_slot: &[(usize, &Argument)],
        receiver: Option<&Expr>,
        call_at: Location,
    ) -> Result<()> {
        let DecKind::Item {
            wheres, defaults, ..
        } = &self.decs[fn_dec].kind
        else {
            return Ok(());
        };
        if wheres.is_empty() {
            return Ok(());
        }
        let wheres = wheres.clone();
        let defaults = defaults.clone();
        let fn_name = self.decs[fn_dec].name.clone();

        // param name -> what the caller put in its slot (expr, literal default,
        // or nothing). `receiver` covers a method's leading `self` param.
        let mut env: FxHashMap<String, ArgRef> = FxHashMap::default();
        if let Some((param, recv)) = params.first().zip(receiver) {
            if let Some(name) = &param.name {
                env.insert(name.clone(), ArgRef::Expr(recv));
            }
        }
        for (slot, arg) in args_by_slot {
            if let Some(name) = &params[*slot].name {
                env.insert(name.clone(), ArgRef::Expr(&arg.value));
            }
        }
        for (i, param) in params.iter().enumerate() {
            let Some(name) = &param.name else { continue };
            if env.contains_key(name) {
                continue;
            }
            if let Some(Some(lit)) = defaults.get(i) {
                env.insert(name.clone(), ArgRef::Default(lit.clone()));
            }
        }

        for w in &wheres {
            if let Some(Literal::False) = self.eval_where(w, &env)? {
                return Err(WhereViolation {
                    src: self.src(call_at),
                    at: call_at.into(),
                    fn_name: fn_name.clone(),
                    predicate: w.to_string(),
                }
                .into());
            }
        }
        Ok(())
    }

    /// Const-folds a `where` predicate with call-site knowledge: params resolve
    /// through `env`, `xs.len()` reads `known_dims` of whatever fills `xs`, and
    /// everything else defers to ordinary const resolution. `Ok(None)` means
    /// "can't prove it" -- never an error on its own.
    fn eval_where(&self, expr: &Expr, env: &FxHashMap<String, ArgRef>) -> Result<Option<Literal>> {
        reduce(expr, &|e| self.where_leaf(e, env)).map_err(|e| e.into_diag(self))
    }

    /// The `resolve` half of [`eval_where`]: idents look up `env` then the const
    /// table, and a `recv.len()` call answers from the receiver's known dims.
    fn where_leaf(&self, e: &Expr, env: &FxHashMap<String, ArgRef>) -> Option<Literal> {
        match e.kind() {
            ExprKind::Ident(ident) => match env.get(&ident.lexeme) {
                Some(ArgRef::Expr(arg)) => self.reduce_const_expr(arg).ok().flatten(),
                Some(ArgRef::Default(lit)) => Some(lit.clone()),
                None => self
                    .node_decs
                    .get(&e.id())
                    .and_then(|&dec| self.decs[dec].kind.const_value().cloned()),
            },
            ExprKind::Call(call) if call.arguments.is_empty() => {
                let ExprKind::Access(Access::Dot {
                    left: recv, right, ..
                }) = call.left.kind()
                else {
                    return None;
                };
                if !right.as_ident().is_some_and(|i| i.lexeme == "len") {
                    return None;
                }
                let dims = match recv.as_ident().and_then(|i| env.get(&i.lexeme)) {
                    Some(ArgRef::Expr(arg)) => self.known_dims(arg),
                    _ => self.known_dims(recv),
                };
                dims.first()
                    .copied()
                    .flatten()
                    .map(|n| Literal::Int(n as i64))
            }
            _ => None,
        }
    }
}

/// `array length 4, 8` -- how a proven-dims vector reads inside diagnostics.
fn render_have(dims: &[Option<usize>]) -> String {
    let parts = dims
        .iter()
        .map(|d| d.map_or("?".into(), |n| n.to_string()))
        .collect::<Vec<_>>()
        .join(", ");
    format!("array length {parts}")
}

/// Array methods that change a collection's length -- rejected on `[T; n]`
/// receivers. In-place permutations (`sort`, `reverse`, `shuffle`) aren't listed:
/// they keep the pinned length intact.
pub(crate) const LEN_MUTATING: &[&str] = &["push", "pop", "extend", "remove"];

// ---- `ensures` postcondition static discharge (const-folding + linear intervals) ----
//
// Inspired by Vera (Alasdair Allan, https://veralang.dev/): static contract discharge
// proves decidable postconditions at solve time so proven checks cost zero at runtime,
// statically refutes provably-false postconditions with `EnsuresViolation`, and leaves
// indeterminate postconditions for `Arbitrary` property-testing + runtime trap fallback.

/// Closed integer interval `[lo, hi]` where `None` means unbounded (`-∞` / `+∞`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct IntInterval {
    lo: Option<i64>,
    hi: Option<i64>,
}

impl IntInterval {
    const ANY: Self = Self { lo: None, hi: None };
    const NON_NEG: Self = Self {
        lo: Some(0),
        hi: None,
    };

    fn point(v: i64) -> Self {
        Self {
            lo: Some(v),
            hi: Some(v),
        }
    }

    fn is_empty(self) -> bool {
        matches!((self.lo, self.hi), (Some(l), Some(h)) if l > h)
    }

    fn intersect(self, other: Self) -> Self {
        let lo = match (self.lo, other.lo) {
            (Some(a), Some(b)) => Some(a.max(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        let hi = match (self.hi, other.hi) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (Some(a), None) | (None, Some(a)) => Some(a),
            (None, None) => None,
        };
        Self { lo, hi }
    }

    fn join(self, other: Self) -> Self {
        if self.is_empty() {
            return other;
        }
        if other.is_empty() {
            return self;
        }
        let lo = match (self.lo, other.lo) {
            (Some(a), Some(b)) => Some(a.min(b)),
            _ => None,
        };
        let hi = match (self.hi, other.hi) {
            (Some(a), Some(b)) => Some(a.max(b)),
            _ => None,
        };
        Self { lo, hi }
    }

    fn neg(self) -> Self {
        Self {
            lo: self.hi.and_then(|h| h.checked_neg()),
            hi: self.lo.and_then(|l| l.checked_neg()),
        }
    }

    fn add(self, other: Self) -> Self {
        Self {
            lo: self.lo.zip(other.lo).and_then(|(a, b)| a.checked_add(b)),
            hi: self.hi.zip(other.hi).and_then(|(a, b)| a.checked_add(b)),
        }
    }

    fn sub(self, other: Self) -> Self {
        self.add(other.neg())
    }

    fn mul(self, other: Self) -> Self {
        match (self.lo, self.hi, other.lo, other.hi) {
            (Some(a), Some(b), Some(c), Some(d)) => {
                let prods = [
                    a.checked_mul(c),
                    a.checked_mul(d),
                    b.checked_mul(c),
                    b.checked_mul(d),
                ];
                if prods.iter().all(Option::is_some) {
                    let vals: Vec<i64> = prods.into_iter().flatten().collect();
                    Self {
                        lo: vals.iter().copied().min(),
                        hi: vals.iter().copied().max(),
                    }
                } else {
                    Self::ANY
                }
            }
            // Scaling a half-bounded interval by a non-negative constant preserves bound side.
            (lo, hi, Some(c), Some(d)) if c == d && c >= 0 => Self {
                lo: lo.and_then(|v| v.checked_mul(c)),
                hi: hi.and_then(|v| v.checked_mul(c)),
            },
            (Some(c), Some(d), lo, hi) if c == d && c >= 0 => Self {
                lo: lo.and_then(|v| v.checked_mul(c)),
                hi: hi.and_then(|v| v.checked_mul(c)),
            },
            // Scaling by a negative constant flips bounds.
            (lo, hi, Some(c), Some(d)) if c == d && c < 0 => Self {
                lo: hi.and_then(|v| v.checked_mul(c)),
                hi: lo.and_then(|v| v.checked_mul(c)),
            },
            (Some(c), Some(d), lo, hi) if c == d && c < 0 => Self {
                lo: hi.and_then(|v| v.checked_mul(c)),
                hi: lo.and_then(|v| v.checked_mul(c)),
            },
            // Squaring or multiplying two non-negative intervals stays non-negative.
            (Some(a), _, Some(c), _) if a >= 0 && c >= 0 => Self {
                lo: a.checked_mul(c),
                hi: None,
            },
            _ => Self::ANY,
        }
    }

    fn abs(self) -> Self {
        if let Some(l) = self.lo
            && l >= 0
        {
            return self;
        }
        if let Some(h) = self.hi
            && h <= 0
        {
            return self.neg();
        }
        let hi = match (self.lo, self.hi) {
            (Some(l), Some(h)) => l.checked_neg().map(|nl| nl.max(h)),
            _ => None,
        };
        Self { lo: Some(0), hi }
    }

    fn cmp(self, op: EqualityOp, rhs: Self) -> Option<bool> {
        match op {
            EqualityOp::Less => {
                if let (Some(ah), Some(bl)) = (self.hi, rhs.lo)
                    && ah < bl
                {
                    return Some(true);
                }
                if let (Some(al), Some(bh)) = (self.lo, rhs.hi)
                    && al >= bh
                {
                    return Some(false);
                }
                None
            }
            EqualityOp::LessOrEqual => {
                if let (Some(ah), Some(bl)) = (self.hi, rhs.lo)
                    && ah <= bl
                {
                    return Some(true);
                }
                if let (Some(al), Some(bh)) = (self.lo, rhs.hi)
                    && al > bh
                {
                    return Some(false);
                }
                None
            }
            EqualityOp::Greater => rhs.cmp(EqualityOp::Less, self),
            EqualityOp::GreaterOrEqual => rhs.cmp(EqualityOp::LessOrEqual, self),
            EqualityOp::Equal => {
                if let (Some(al), Some(ah), Some(bl), Some(bh)) =
                    (self.lo, self.hi, rhs.lo, rhs.hi)
                    && al == ah
                    && bl == bh
                {
                    return Some(al == bl);
                }
                if let (Some(ah), Some(bl)) = (self.hi, rhs.lo)
                    && ah < bl
                {
                    return Some(false);
                }
                if let (Some(bh), Some(al)) = (rhs.hi, self.lo)
                    && bh < al
                {
                    return Some(false);
                }
                None
            }
            EqualityOp::NotEqual => self.cmp(EqualityOp::Equal, rhs).map(|b| !b),
        }
    }

    fn render(self) -> String {
        match (self.lo, self.hi) {
            (Some(l), Some(h)) if l == h => format!("always {l}"),
            (Some(l), Some(h)) => format!("in [{l}, {h}]"),
            (Some(l), None) => format!("always >= {l}"),
            (None, Some(h)) => format!("always <= {h}"),
            (None, None) => "unbounded".to_string(),
        }
    }
}

/// Optional symbolic affine form `base + offset` (for relational postconditions like
/// `result > x`, `result == x + 1`, `result >= x`).
#[derive(Clone, Debug, PartialEq, Eq)]
struct Affine {
    base: String,
    offset: i64,
}

#[derive(Clone, Debug)]
struct AbstractVal {
    interval: IntInterval,
    affine: Option<Affine>,
}

impl AbstractVal {
    fn any() -> Self {
        Self {
            interval: IntInterval::ANY,
            affine: None,
        }
    }

    fn point(v: i64) -> Self {
        Self {
            interval: IntInterval::point(v),
            affine: None,
        }
    }

    fn join(&self, other: &Self) -> Self {
        let affine = match (&self.affine, &other.affine) {
            (Some(a), Some(b)) if a == b => Some(a.clone()),
            _ => None,
        };
        Self {
            interval: self.interval.join(other.interval),
            affine,
        }
    }
}

#[derive(Clone, Default)]
struct IntervalEnv {
    vars: FxHashMap<String, AbstractVal>,
    /// Tracks known `len` intervals for array/string bindings (always `>= 0`).
    lens: FxHashMap<String, IntInterval>,
}

impl IntervalEnv {
    fn refine_var(&mut self, name: &str, bound: IntInterval) {
        let entry = self
            .vars
            .entry(name.to_string())
            .or_insert_with(AbstractVal::any);
        entry.interval = entry.interval.intersect(bound);
    }

    fn refine_len(&mut self, name: &str, bound: IntInterval) {
        let entry = self
            .lens
            .entry(name.to_string())
            .or_insert(IntInterval::NON_NEG);
        *entry = entry.intersect(bound);
    }

    fn is_unreachable(&self) -> bool {
        self.vars.values().any(|v| v.interval.is_empty())
            || self.lens.values().any(|i| i.is_empty())
    }
}

impl Solver {
    /// Statically analyze `ensures` postconditions on a function using const-folding and
    /// linear-interval + affine-offset reasoning:
    /// - Provably true predicates are inserted into `self.discharged_ensures` (zero runtime cost).
    /// - Provably false predicates raise `EnsuresViolation` at compile time.
    /// - Indeterminate predicates stay for `Arbitrary` property checking and runtime trapping.
    // r[impl mimas.contract.ensures]
    pub(crate) fn check_fn_ensures(
        &mut self,
        fn_name: &str,
        parameters: &[Binding],
        wheres: &[Expr],
        ensures: &[Expr],
        body: &Expr,
    ) -> Result<()> {
        // 1. Seed parameter environment: each parameter starts unbounded with identity affine `p + 0`.
        let mut env = IntervalEnv::default();
        for b in parameters {
            if let Some(ident) = b.left.as_ident() {
                env.vars.insert(
                    ident.lexeme.clone(),
                    AbstractVal {
                        interval: IntInterval::ANY,
                        affine: Some(Affine {
                            base: ident.lexeme.clone(),
                            offset: 0,
                        }),
                    },
                );
            }
        }
        // Refine parameter intervals from `where` preconditions.
        for w in wheres {
            self.assume_constraint(w, true, &mut env);
        }
        // Contradictory `where` clauses make the function vacuously unreachable; do not falsely refute.
        if env.is_unreachable() {
            return Ok(());
        }

        // 2. Try direct const-folding of the body (handles constant-returning functions of any scalar type).
        let const_ret = self.reduce_const_expr(body).ok().flatten();

        // 3. Abstract-interpret the body for linear intervals and affine relations across all return paths.
        let mut returns: Vec<AbstractVal> = Vec::new();
        let mut body_env = env.clone();
        if let Some(tail_val) = self.eval_abstract(body, &mut body_env, &mut returns) {
            returns.push(tail_val);
        }
        let ret_val = returns
            .into_iter()
            .reduce(|a, b| a.join(&b))
            .unwrap_or_else(AbstractVal::any);

        // Bind `result` in the postcondition environment.
        let mut post_env = env;
        post_env.vars.insert("result".to_string(), ret_val.clone());

        for e in ensures {
            // 3a. Direct constant fold if the body folded to a literal (covers bool/str/float/int).
            if let Some(ref lit) = const_ret {
                if let Ok(Some(folded)) = reduce(e, &|leaf| match leaf.kind() {
                    ExprKind::Ident(id) if id.lexeme == "result" => Some(lit.clone()),
                    ExprKind::Ident(_) => self
                        .node_decs
                        .get(&leaf.id())
                        .and_then(|&dec| self.decs[dec].kind.const_value().cloned()),
                    _ => None,
                }) {
                    match folded {
                        Literal::True => {
                            self.discharged_ensures.insert(e.id());
                            continue;
                        }
                        Literal::False => {
                            return Err(EnsuresViolation {
                                src: self.src(e.location()),
                                at: e.location().into(),
                                fn_name: fn_name.to_string(),
                                predicate: e.to_string(),
                                detail: format!("body always evaluates to `{lit}`"),
                            }
                            .into());
                        }
                        _ => {}
                    }
                }
            }

            // 3b. Interval + affine reasoning.
            match self.eval_bool_abstract(e, &post_env) {
                Some(true) => {
                    self.discharged_ensures.insert(e.id());
                }
                Some(false) => {
                    let detail = format!("`result` is {}", ret_val.interval.render());
                    return Err(EnsuresViolation {
                        src: self.src(e.location()),
                        at: e.location().into(),
                        fn_name: fn_name.to_string(),
                        predicate: e.to_string(),
                        detail,
                    }
                    .into());
                }
                None => {}
            }
        }
        Ok(())
    }

    fn eval_abstract(
        &self,
        expr: &Expr,
        env: &mut IntervalEnv,
        returns: &mut Vec<AbstractVal>,
    ) -> Option<AbstractVal> {
        match expr.kind() {
            ExprKind::Literal(Literal::Int(v)) => Some(AbstractVal::point(*v)),
            ExprKind::Grouping(g) => self.eval_abstract(&g.inner, env, returns),
            ExprKind::Ident(ident) => {
                if let Some(v) = env.vars.get(&ident.lexeme) {
                    return Some(v.clone());
                }
                if let Some(&dec) = self.node_decs.get(&expr.id())
                    && let Some(Literal::Int(v)) = self.decs[dec].kind.const_value()
                {
                    return Some(AbstractVal::point(*v));
                }
                Some(AbstractVal::any())
            }
            ExprKind::Unary(u) => {
                let r = self.eval_abstract(&u.right, env, returns)?;
                match u.op {
                    UnaryOp::Negative => Some(AbstractVal {
                        interval: r.interval.neg(),
                        affine: None,
                    }),
                    UnaryOp::Positive => Some(AbstractVal {
                        interval: r.interval.abs(),
                        affine: None,
                    }),
                    _ => Some(AbstractVal::any()),
                }
            }
            ExprKind::Evaluation(e) => {
                let l = self.eval_abstract(&e.left, env, returns)?;
                let r = self.eval_abstract(&e.right, env, returns)?;
                match e.op {
                    EvaluationOp::Plus => {
                        let affine = match (&l.affine, r.interval.lo, r.interval.hi) {
                            (Some(a), Some(rl), Some(rh)) if rl == rh => {
                                a.offset.checked_add(rl).map(|offset| Affine {
                                    base: a.base.clone(),
                                    offset,
                                })
                            }
                            _ => match (l.interval.lo, l.interval.hi, &r.affine) {
                                (Some(ll), Some(lh), Some(a)) if ll == lh => {
                                    a.offset.checked_add(ll).map(|offset| Affine {
                                        base: a.base.clone(),
                                        offset,
                                    })
                                }
                                _ => None,
                            },
                        };
                        Some(AbstractVal {
                            interval: l.interval.add(r.interval),
                            affine,
                        })
                    }
                    EvaluationOp::Minus => {
                        let affine = match (&l.affine, r.interval.lo, r.interval.hi) {
                            (Some(a), Some(rl), Some(rh)) if rl == rh => {
                                a.offset.checked_sub(rl).map(|offset| Affine {
                                    base: a.base.clone(),
                                    offset,
                                })
                            }
                            _ => None,
                        };
                        Some(AbstractVal {
                            interval: l.interval.sub(r.interval),
                            affine,
                        })
                    }
                    EvaluationOp::Multiply => Some(AbstractVal {
                        interval: l.interval.mul(r.interval),
                        affine: None,
                    }),
                    _ => Some(AbstractVal::any()),
                }
            }
            ExprKind::Call(call) => {
                if let ExprKind::Access(Access::Dot { left, right, .. }) = call.left.kind()
                    && let Some(m) = right.as_ident()
                {
                    match m.lexeme.as_str() {
                        "len" if call.arguments.is_empty() => {
                            if let Some(id) = left.as_ident()
                                && let Some(&li) = env.lens.get(&id.lexeme)
                            {
                                return Some(AbstractVal {
                                    interval: li,
                                    affine: None,
                                });
                            }
                            return Some(AbstractVal {
                                interval: IntInterval::NON_NEG,
                                affine: None,
                            });
                        }
                        "abs" if call.arguments.is_empty() => {
                            let recv = self.eval_abstract(left, env, returns)?;
                            return Some(AbstractVal {
                                interval: recv.interval.abs(),
                                affine: None,
                            });
                        }
                        "clamp" if call.arguments.len() == 2 => {
                            let lo = self.eval_abstract(&call.arguments[0].value, env, returns)?;
                            let hi = self.eval_abstract(&call.arguments[1].value, env, returns)?;
                            return Some(AbstractVal {
                                interval: IntInterval {
                                    lo: lo.interval.lo,
                                    hi: hi.interval.hi,
                                },
                                affine: None,
                            });
                        }
                        _ => {}
                    }
                }
                Some(AbstractVal::any())
            }
            ExprKind::Block(block) => {
                let mut scoped = env.clone();
                for stmt in &block.body {
                    match stmt.kind() {
                        StmtKind::Let(let_stmt) if let_stmt.else_branch.is_none() => {
                            let val = self
                                .eval_abstract(&let_stmt.right, &mut scoped, returns)
                                .unwrap_or_else(AbstractVal::any);
                            if let Some(id) = let_stmt.left.as_ident() {
                                scoped.vars.insert(id.lexeme.clone(), val);
                            }
                        }
                        StmtKind::Expr(e) => {
                            if self.eval_abstract(e, &mut scoped, returns).is_none() {
                                // Unconditional early return in block
                                return None;
                            }
                        }
                        _ => {}
                    }
                }
                match &block.yielded_expr {
                    Some(tail) => self.eval_abstract(tail, &mut scoped, returns),
                    None => Some(AbstractVal::any()),
                }
            }
            ExprKind::If(if_expr) if if_expr.binding.is_none() => {
                let mut then_env = env.clone();
                self.assume_constraint(&if_expr.condition, true, &mut then_env);
                let then_val = if then_env.is_unreachable() {
                    None
                } else {
                    self.eval_abstract(&if_expr.main_body, &mut then_env, returns)
                };

                let else_val = match &if_expr.else_expr {
                    Some(el) => {
                        let mut else_env = env.clone();
                        self.assume_constraint(&if_expr.condition, false, &mut else_env);
                        if else_env.is_unreachable() {
                            None
                        } else {
                            self.eval_abstract(el, &mut else_env, returns)
                        }
                    }
                    None => Some(AbstractVal::any()),
                };

                match (then_val, else_val) {
                    (Some(a), Some(b)) => Some(a.join(&b)),
                    (Some(a), None) | (None, Some(a)) => Some(a),
                    (None, None) => None,
                }
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    let val = self
                        .eval_abstract(v, env, returns)
                        .unwrap_or_else(AbstractVal::any);
                    returns.push(val);
                }
                None
            }
            _ => Some(AbstractVal::any()),
        }
    }

    /// Refine `env` by assuming `cond` evaluates to `truth`.
    fn assume_constraint(&self, cond: &Expr, truth: bool, env: &mut IntervalEnv) {
        match cond.kind() {
            ExprKind::Grouping(g) => self.assume_constraint(&g.inner, truth, env),
            ExprKind::Unary(u) if u.op == UnaryOp::Not => {
                self.assume_constraint(&u.right, !truth, env);
            }
            ExprKind::Logical(l) => match (l.op, truth) {
                (LogicalOp::And, true) => {
                    self.assume_constraint(&l.left, true, env);
                    self.assume_constraint(&l.right, true, env);
                }
                (LogicalOp::Or, false) => {
                    self.assume_constraint(&l.left, false, env);
                    self.assume_constraint(&l.right, false, env);
                }
                _ => {}
            },
            ExprKind::Equality(eq) => {
                let op = if truth { eq.op } else { invert_eq_op(eq.op) };
                if let Some(k) = self.const_i64(&eq.right) {
                    if let Some(var) = eq.left.as_ident() {
                        if let Some(bound) = interval_for_cmp(op, k) {
                            env.refine_var(&var.lexeme, bound);
                        }
                    } else if let Some(var) = len_call_target(&eq.left) {
                        if let Some(bound) = interval_for_cmp(op, k) {
                            env.refine_len(var, bound);
                        }
                    }
                } else if let Some(k) = self.const_i64(&eq.left) {
                    let flipped = flip_eq_op(op);
                    if let Some(var) = eq.right.as_ident() {
                        if let Some(bound) = interval_for_cmp(flipped, k) {
                            env.refine_var(&var.lexeme, bound);
                        }
                    } else if let Some(var) = len_call_target(&eq.right) {
                        if let Some(bound) = interval_for_cmp(flipped, k) {
                            env.refine_len(var, bound);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn const_i64(&self, expr: &Expr) -> Option<i64> {
        match self.reduce_const_expr(expr).ok().flatten() {
            Some(Literal::Int(v)) => Some(v),
            _ => None,
        }
    }

    /// Evaluate a boolean predicate in `env`: `Some(true)` = provably true,
    /// `Some(false)` = provably false, `None` = indeterminate.
    fn eval_bool_abstract(&self, pred: &Expr, env: &IntervalEnv) -> Option<bool> {
        match pred.kind() {
            ExprKind::Literal(Literal::True) => Some(true),
            ExprKind::Literal(Literal::False) => Some(false),
            ExprKind::Grouping(g) => self.eval_bool_abstract(&g.inner, env),
            ExprKind::Unary(u) if u.op == UnaryOp::Not => {
                self.eval_bool_abstract(&u.right, env).map(|b| !b)
            }
            ExprKind::Logical(l) => {
                let a = self.eval_bool_abstract(&l.left, env);
                let b = self.eval_bool_abstract(&l.right, env);
                match l.op {
                    LogicalOp::And => match (a, b) {
                        (Some(true), Some(true)) => Some(true),
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        _ => None,
                    },
                    LogicalOp::Or => match (a, b) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    },
                }
            }
            ExprKind::Equality(eq) => {
                let mut dummy_env = env.clone();
                let mut dummy_rets = Vec::new();
                let l = self.eval_abstract(&eq.left, &mut dummy_env, &mut dummy_rets)?;
                let r = self.eval_abstract(&eq.right, &mut dummy_env, &mut dummy_rets)?;
                // 1. Symbolic affine check (`base + o1 <op> base + o2` reduces to `o1 <op> o2`).
                if let (Some(la), Some(ra)) = (&l.affine, &r.affine)
                    && la.base == ra.base
                {
                    return IntInterval::point(la.offset)
                        .cmp(eq.op, IntInterval::point(ra.offset));
                }
                // 2. Interval comparison check.
                l.interval.cmp(eq.op, r.interval)
            }
            _ => None,
        }
    }
}

fn invert_eq_op(op: EqualityOp) -> EqualityOp {
    match op {
        EqualityOp::Equal => EqualityOp::NotEqual,
        EqualityOp::NotEqual => EqualityOp::Equal,
        EqualityOp::Less => EqualityOp::GreaterOrEqual,
        EqualityOp::LessOrEqual => EqualityOp::Greater,
        EqualityOp::Greater => EqualityOp::LessOrEqual,
        EqualityOp::GreaterOrEqual => EqualityOp::Less,
    }
}

fn flip_eq_op(op: EqualityOp) -> EqualityOp {
    match op {
        EqualityOp::Equal => EqualityOp::Equal,
        EqualityOp::NotEqual => EqualityOp::NotEqual,
        EqualityOp::Less => EqualityOp::Greater,
        EqualityOp::LessOrEqual => EqualityOp::GreaterOrEqual,
        EqualityOp::Greater => EqualityOp::Less,
        EqualityOp::GreaterOrEqual => EqualityOp::LessOrEqual,
    }
}

fn interval_for_cmp(op: EqualityOp, k: i64) -> Option<IntInterval> {
    Some(match op {
        EqualityOp::Equal => IntInterval::point(k),
        EqualityOp::Less => IntInterval {
            lo: None,
            hi: Some(k.saturating_sub(1)),
        },
        EqualityOp::LessOrEqual => IntInterval {
            lo: None,
            hi: Some(k),
        },
        EqualityOp::Greater => IntInterval {
            lo: Some(k.saturating_add(1)),
            hi: None,
        },
        EqualityOp::GreaterOrEqual => IntInterval {
            lo: Some(k),
            hi: None,
        },
        EqualityOp::NotEqual => return None,
    })
}

fn len_call_target(expr: &Expr) -> Option<&str> {
    let ExprKind::Call(call) = expr.kind() else {
        return None;
    };
    if !call.arguments.is_empty() {
        return None;
    }
    let ExprKind::Access(Access::Dot { left, right, .. }) = call.left.kind() else {
        return None;
    };
    if right.as_ident().is_some_and(|i| i.lexeme == "len") {
        left.as_ident().map(|i| i.lexeme.as_str())
    } else {
        None
    }
}
