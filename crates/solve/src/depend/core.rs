//! Stratified dependent elaboration core with bounded Normalization by Evaluation (NbE)
//! and bidirectional type checking.
//!
//! Design mirrors the core/semantic split in `brendanzab/language-garden/elab-dependent`:
//! - Core terms use de Bruijn **indices** ([`Index`]); semantic values use de Bruijn **levels**
//!   ([`Level`]), avoiding capture-avoiding substitution bugs.
//! - Bidirectional elaboration separates `infer` (synthesize a type) from `check` (verify a term
//!   against an expected semantic type) and compares types by semantic conversion.
//! - **No `Type : Type`:** index sorts live strictly below `Type0`, and universes ascend strictly
//!   `Type0 : Type1 : ... : TypeN` up to [`MAX_UNIVERSE_LEVEL`].
//! - **Bounded termination:** evaluation, quotation, conversion, and unification all consume an
//!   explicit step budget and depth cap; exhausting either fails with [`NormError`] rather than
//!   diverging.
//! - **Explicit evidence:** [`Evidence::Dynamic`] never coerces silently to [`Evidence::Static`].
//!   Runtime-only indices must either be validated at runtime or remain dynamically typed.

use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::FxHashMap;
use super::dsu::{DsuCheckpoint, DsuRollbackError, RollbackDsu};

/// Default maximum reduction/comparison steps per elaboration query.
pub const DEFAULT_STEP_BUDGET: usize = 1024;
/// Default maximum recursion depth per evaluation/quotation/conversion call.
pub const DEFAULT_DEPTH_CAP: usize = 64;
/// Highest universe level permitted (strictly finite; avoids `Type : Type`).
pub const MAX_UNIVERSE_LEVEL: u8 = 4;

/// De Bruijn index: distance from a variable occurrence to its enclosing binder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Index(pub usize);

/// De Bruijn level: number of binders from the root of the context to the variable's binder.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Level(pub usize);

/// Unification metavariable identifier for bidirectional inference.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct MetaId(pub usize);

#[inline]
pub fn level_to_index(ctx_size: usize, level: Level) -> Index {
    debug_assert!(ctx_size > level.0, "de Bruijn level out of scope");
    Index(ctx_size - level.0 - 1)
}

/// Optional binder name hint (ignored for alpha-equivalence).
pub type Name = Option<String>;

/// Explicit provenance for an elaborated value index.
///
/// [`Evidence::Dynamic`] carries no static proof and never coerces implicitly to
/// [`Evidence::Static`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Evidence<T> {
    Static(T),
    Dynamic { reason: String },
}

impl<T> Evidence<T> {
    pub fn is_static(&self) -> bool {
        matches!(self, Self::Static(_))
    }

    pub fn as_static(&self) -> Option<&T> {
        match self {
            Self::Static(v) => Some(v),
            Self::Dynamic { .. } => None,
        }
    }

    pub fn map<U>(self, f: impl FnOnce(T) -> U) -> Evidence<U> {
        match self {
            Self::Static(v) => Evidence::Static(f(v)),
            Self::Dynamic { reason } => Evidence::Dynamic { reason },
        }
    }

    pub fn dynamic(reason: impl Into<String>) -> Self {
        Self::Dynamic {
            reason: reason.into(),
        }
    }
}

/// Pure, terminating value-index sorts living strictly below `Type0`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum IndexSort {
    Nat,
    Int,
    Bool,
    Sym,
    Seq(Box<IndexSort>),
    Tuple(Vec<IndexSort>),
    Record(Vec<(String, IndexSort)>),
    FiniteSet(Box<IndexSort>),
}

/// Stratified universes. `Index(_) : Type0`, and `Type(u) : Type(u + 1)`.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Universe {
    Index(IndexSort),
    Ty(u8),
}

impl Universe {
    /// Strict universe typing rule; returns `Err(NormError::TypeInTypeForbidden)` past
    /// [`MAX_UNIVERSE_LEVEL`].
    pub fn type_of(&self) -> Result<Universe, NormError> {
        match self {
            Self::Index(_) => Ok(Self::Ty(0)),
            Self::Ty(u) if *u < MAX_UNIVERSE_LEVEL => Ok(Self::Ty(u + 1)),
            Self::Ty(u) => Err(NormError::UniverseOverflow(*u)),
        }
    }
}

/// Pure terminating unary operations permitted inside index terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PureUnaryOp {
    Neg,
    Not,
    Len,
}

/// Pure terminating binary operations permitted inside index terms.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum PureBinaryOp {
    Add,
    Sub,
    Mul,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
    IndexAt,
}

/// Core language syntax (nameless de Bruijn indices).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum CoreTerm {
    Var(Index),
    Meta(MetaId),
    Let {
        name: Name,
        def_ty: Box<CoreTerm>,
        def: Box<CoreTerm>,
        body: Box<CoreTerm>,
    },
    Ann {
        tm: Box<CoreTerm>,
        ty: Box<CoreTerm>,
    },
    Sort(Universe),
    Pi {
        name: Name,
        param_ty: Box<CoreTerm>,
        body_ty: Box<CoreTerm>,
    },
    Lam {
        name: Name,
        body: Box<CoreTerm>,
    },
    App {
        head: Box<CoreTerm>,
        arg: Box<CoreTerm>,
    },
    Sigma {
        name: Name,
        fst_ty: Box<CoreTerm>,
        snd_ty: Box<CoreTerm>,
    },
    Pair {
        fst: Box<CoreTerm>,
        snd: Box<CoreTerm>,
    },
    Fst(Box<CoreTerm>),
    Snd(Box<CoreTerm>),
    /// Constrained value index `{ x : base | pred(x) }`.
    Refined {
        name: Name,
        base: Box<CoreTerm>,
        pred: Box<CoreTerm>,
    },
    IntLit(i64),
    BoolLit(bool),
    SymLit(String),
    SeqLit(Vec<CoreTerm>),
    RecordLit(Vec<(String, CoreTerm)>),
    Proj {
        base: Box<CoreTerm>,
        field: String,
    },
    Unary {
        op: PureUnaryOp,
        arg: Box<CoreTerm>,
    },
    Binary {
        op: PureBinaryOp,
        lhs: Box<CoreTerm>,
        rhs: Box<CoreTerm>,
    },
    If {
        cond: Box<CoreTerm>,
        then_tm: Box<CoreTerm>,
        else_tm: Box<CoreTerm>,
    },
}

/// Environment for semantic evaluation, mapping de Bruijn indices to values.
pub type Env = Vec<Val>;

/// Semantic closure capturing its definition-time environment.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Clos {
    pub env: Env,
    pub body: CoreTerm,
}

/// Semantic value in weak head normal form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Val {
    Neu(Neutral),
    Meta(MetaId),
    Sort(Universe),
    Pi {
        name: Name,
        param_ty: Box<Val>,
        body_ty: Clos,
    },
    Lam {
        name: Name,
        body: Clos,
    },
    Sigma {
        name: Name,
        fst_ty: Box<Val>,
        snd_ty: Clos,
    },
    Pair(Box<Val>, Box<Val>),
    Refined {
        name: Name,
        base: Box<Val>,
        pred: Clos,
    },
    Int(i64),
    Bool(bool),
    Sym(String),
    Seq(Vec<Val>),
    Record(Vec<(String, Val)>),
}

impl Val {
    pub fn rigid_var(level: Level) -> Self {
        Self::Neu(Neutral::Var(level))
    }

    pub fn sort_nat() -> Self {
        Self::Sort(Universe::Index(IndexSort::Nat))
    }

    pub fn sort_int() -> Self {
        Self::Sort(Universe::Index(IndexSort::Int))
    }

    pub fn sort_bool() -> Self {
        Self::Sort(Universe::Index(IndexSort::Bool))
    }

    pub fn sort_sym() -> Self {
        Self::Sort(Universe::Index(IndexSort::Sym))
    }

    pub fn sort_seq(elem: IndexSort) -> Self {
        Self::Sort(Universe::Index(IndexSort::Seq(Box::new(elem))))
    }

    pub fn sort_ty(level: u8) -> Self {
        Self::Sort(Universe::Ty(level))
    }
}

/// Stuck term whose head cannot reduce further in the current context.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Neutral {
    Var(Level),
    App(Box<Neutral>, Box<Val>),
    Fst(Box<Neutral>),
    Snd(Box<Neutral>),
    Proj(Box<Neutral>, String),
    Unary(PureUnaryOp, Box<Neutral>),
    Binary(PureBinaryOp, Box<Val>, Box<Val>),
    If(Box<Neutral>, Box<Val>, Box<Val>),
}

/// Explicit termination and purity limits for normalization.
#[derive(Clone, Copy, Debug)]
pub struct EvalLimits {
    pub max_steps: usize,
    pub max_depth: usize,
}

impl Default for EvalLimits {
    fn default() -> Self {
        Self {
            max_steps: DEFAULT_STEP_BUDGET,
            max_depth: DEFAULT_DEPTH_CAP,
        }
    }
}

/// Mutable step/depth counter threaded through NbE operations.
#[derive(Clone, Debug)]
pub struct EvalBudget {
    pub steps: usize,
    pub depth: usize,
    pub limits: EvalLimits,
}

impl EvalBudget {
    pub fn new(limits: EvalLimits) -> Self {
        Self {
            steps: 0,
            depth: 0,
            limits,
        }
    }

    #[inline]
    pub fn tick(&mut self) -> Result<(), NormError> {
        self.steps += 1;
        if self.steps > self.limits.max_steps {
            return Err(NormError::StepBudgetExceeded {
                limit: self.limits.max_steps,
            });
        }
        Ok(())
    }

    #[inline]
    pub fn enter(&mut self) -> Result<(), NormError> {
        self.tick()?;
        self.depth += 1;
        if self.depth > self.limits.max_depth {
            return Err(NormError::DepthExceeded {
                limit: self.limits.max_depth,
            });
        }
        Ok(())
    }

    #[inline]
    pub fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }
}

/// Failure during bounded pure normalization or universe checking.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NormError {
    StepBudgetExceeded { limit: usize },
    DepthExceeded { limit: usize },
    UnboundIndex(Index),
    InvalidApplication,
    InvalidProjection(String),
    InvalidOperand(&'static str),
    DivByZero,
    Overflow,
    UniverseOverflow(u8),
    TypeInTypeForbidden,
    ImpureTerm(String),
}

impl std::fmt::Display for NormError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::StepBudgetExceeded { limit } => {
                write!(f, "normalization exceeded step budget ({limit} steps)")
            }
            Self::DepthExceeded { limit } => {
                write!(f, "normalization exceeded recursion depth cap ({limit})")
            }
            Self::UnboundIndex(idx) => write!(f, "unbound de Bruijn index {}", idx.0),
            Self::InvalidApplication => write!(f, "cannot apply non-function term"),
            Self::InvalidProjection(field) => write!(f, "missing field `{field}` in record index"),
            Self::InvalidOperand(op) => write!(f, "invalid operand for pure operator `{op}`"),
            Self::DivByZero => write!(f, "division by zero during index normalization"),
            Self::Overflow => write!(f, "integer overflow during index normalization"),
            Self::UniverseOverflow(u) => {
                write!(
                    f,
                    "universe level Type{u} exceeds maximum stratified level Type{MAX_UNIVERSE_LEVEL}"
                )
            }
            Self::TypeInTypeForbidden => {
                write!(f, "`Type : Type` is forbidden; use a stratified index or universe level")
            }
            Self::ImpureTerm(why) => write!(f, "non-pure term in dependent index: {why}"),
        }
    }
}

static NEXT_META_TABLE_ID: AtomicU64 = AtomicU64::new(1);

/// Error returned by [`MetaTable::try_rollback`] or [`ElabCtx::try_rollback`] when a checkpoint
/// token belongs to a different instance (including clones) or was invalidated by an earlier
/// rollback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RollbackError {
    ForeignCheckpoint {
        kind: &'static str,
        expected_owner: u64,
        actual_owner: u64,
    },
    StaleCheckpoint {
        kind: &'static str,
        checkpoint_id: u64,
    },
}

impl std::fmt::Display for RollbackError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ForeignCheckpoint {
                kind,
                expected_owner,
                actual_owner,
            } => write!(
                f,
                "checkpoint belongs to a different {kind} (expected owner {expected_owner}, got {actual_owner})"
            ),
            Self::StaleCheckpoint {
                kind,
                checkpoint_id,
            } => write!(
                f,
                "stale or invalidated {kind} checkpoint token {checkpoint_id}"
            ),
        }
    }
}

impl std::error::Error for RollbackError {}

/// Snapshot marker for [`MetaTable::checkpoint`] / [`MetaTable::try_rollback`] /
/// [`MetaTable::rollback`].
///
/// Bound to the exact [`MetaTable`] instance that created it and tracked on its live checkpoint
/// stack so foreign and stale tokens are rejected without mutating state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MetaCheckpoint {
    table_id: u64,
    cp_id: u64,
    entries_len: usize,
    undo_len: usize,
}

/// Solved metavariable environment used by first-order unification.
///
/// Tracks a `(table_id, revision)` stamp and an undo trail so callers can roll back speculative
/// unification and detect when metavariable assignments invalidate cached equality classes.
#[derive(Debug)]
pub struct MetaTable {
    entries: Vec<Option<Val>>,
    undo: Vec<(usize, Option<Val>)>,
    table_id: u64,
    revision: u64,
    next_cp_id: u64,
    live_checkpoints: Vec<MetaCheckpoint>,
}

impl Default for MetaTable {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for MetaTable {
    fn clone(&self) -> Self {
        Self {
            entries: self.entries.clone(),
            undo: self.undo.clone(),
            table_id: NEXT_META_TABLE_ID.fetch_add(1, Ordering::Relaxed),
            revision: self.revision,
            next_cp_id: 1,
            live_checkpoints: Vec::new(),
        }
    }
}

impl MetaTable {
    pub fn new() -> Self {
        Self {
            entries: Vec::new(),
            undo: Vec::new(),
            table_id: NEXT_META_TABLE_ID.fetch_add(1, Ordering::Relaxed),
            revision: 0,
            next_cp_id: 1,
            live_checkpoints: Vec::new(),
        }
    }

    /// Monotonic stamp `(table_id, revision)` that changes whenever a metavariable is solved,
    /// overwritten, rolled back, or the table is replaced.
    #[inline]
    pub fn stamp(&self) -> (u64, u64) {
        (self.table_id, self.revision)
    }

    pub fn checkpoint(&mut self) -> MetaCheckpoint {
        let cp_id = self.next_cp_id;
        self.next_cp_id += 1;
        let cp = MetaCheckpoint {
            table_id: self.table_id,
            cp_id,
            entries_len: self.entries.len(),
            undo_len: self.undo.len(),
        };
        self.live_checkpoints.push(cp);
        cp
    }

    pub(crate) fn validate_checkpoint(&self, cp: MetaCheckpoint) -> Result<usize, RollbackError> {
        if cp.table_id != self.table_id {
            return Err(RollbackError::ForeignCheckpoint {
                kind: "MetaTable",
                expected_owner: self.table_id,
                actual_owner: cp.table_id,
            });
        }
        let idx = match self.live_checkpoints.last() {
            Some(last) if last.cp_id == cp.cp_id => self.live_checkpoints.len() - 1,
            _ => self
                .live_checkpoints
                .binary_search_by_key(&cp.cp_id, |entry| entry.cp_id)
                .map_err(|_| RollbackError::StaleCheckpoint {
                    kind: "MetaTable",
                    checkpoint_id: cp.cp_id,
                })?,
        };
        let live = self.live_checkpoints[idx];
        if live != cp || cp.entries_len > self.entries.len() || cp.undo_len > self.undo.len() {
            return Err(RollbackError::StaleCheckpoint {
                kind: "MetaTable",
                checkpoint_id: cp.cp_id,
            });
        }
        Ok(idx)
    }

    pub fn try_rollback(&mut self, cp: MetaCheckpoint) -> Result<(), RollbackError> {
        let idx = self.validate_checkpoint(cp)?;
        let mut changed = false;
        while self.undo.len() > cp.undo_len {
            let (entry_idx, prev) = self.undo.pop().expect("undo_len checked above");
            if let Some(slot) = self.entries.get_mut(entry_idx) {
                *slot = prev;
                changed = true;
            }
        }
        if self.entries.len() > cp.entries_len {
            self.entries.truncate(cp.entries_len);
            changed = true;
        }
        if changed {
            self.revision = self.revision.wrapping_add(1);
        }
        self.live_checkpoints.truncate(idx + 1);
        Ok(())
    }

    pub fn rollback(&mut self, cp: MetaCheckpoint) {
        self.try_rollback(cp)
            .unwrap_or_else(|err| panic!("invalid MetaTable rollback checkpoint: {err}"));
    }

    #[inline]
    pub(crate) fn discard_checkpoint(&mut self, cp: MetaCheckpoint) {
        if self.live_checkpoints.last().copied() == Some(cp) {
            self.live_checkpoints.pop();
        }
    }

    pub fn fresh(&mut self) -> MetaId {
        let id = MetaId(self.entries.len());
        self.entries.push(None);
        id
    }

    pub fn get(&self, id: MetaId) -> Option<&Val> {
        self.entries.get(id.0).and_then(Option::as_ref)
    }

    pub fn force(&self, mut val: Val) -> Val {
        let mut hops = 0;
        while let Val::Meta(id) = val {
            if hops > DEFAULT_DEPTH_CAP {
                break;
            }
            match self.get(id) {
                Some(next) => {
                    val = next.clone();
                    hops += 1;
                }
                None => break,
            }
        }
        val
    }

    pub fn solve(&mut self, id: MetaId, val: Val, budget: &mut EvalBudget) -> Result<(), UnifyError> {
        let forced = self.force(val);
        if let Val::Meta(other) = forced
            && other == id
        {
            return Ok(());
        }
        if occurs_in(id, &forced, self, budget)? {
            return Err(UnifyError::OccursCheck(id));
        }
        if let Some(slot) = self.entries.get_mut(id.0) {
            let prev = slot.replace(forced);
            self.undo.push((id.0, prev));
            self.revision = self.revision.wrapping_add(1);
            Ok(())
        } else {
            Err(UnifyError::UnknownMeta(id))
        }
    }
}

/// Occurs check preventing cyclic metavariable solutions.
fn occurs_in(
    target: MetaId,
    val: &Val,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<bool, NormError> {
    budget.enter()?;
    let res = match metas.force(val.clone()) {
        Val::Meta(id) => Ok(id == target),
        Val::Neu(neu) => occurs_in_neutral(target, &neu, metas, budget),
        Val::Sort(_) | Val::Int(_) | Val::Bool(_) | Val::Sym(_) => Ok(false),
        Val::Pair(a, b) => {
            Ok(occurs_in(target, &a, metas, budget)? || occurs_in(target, &b, metas, budget)?)
        }
        Val::Seq(xs) => {
            let mut found = false;
            for x in xs {
                if occurs_in(target, &x, metas, budget)? {
                    found = true;
                    break;
                }
            }
            Ok(found)
        }
        Val::Record(fs) => {
            let mut found = false;
            for (_, v) in fs {
                if occurs_in(target, &v, metas, budget)? {
                    found = true;
                    break;
                }
            }
            Ok(found)
        }
        Val::Pi { param_ty, .. } => occurs_in(target, &param_ty, metas, budget),
        Val::Sigma { fst_ty, .. } => occurs_in(target, &fst_ty, metas, budget),
        Val::Refined { base, .. } => occurs_in(target, &base, metas, budget),
        Val::Lam { .. } => Ok(false),
    };
    budget.leave();
    res
}

fn occurs_in_neutral(
    target: MetaId,
    neu: &Neutral,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<bool, NormError> {
    match neu {
        Neutral::Var(_) => Ok(false),
        Neutral::App(h, a) => {
            Ok(occurs_in_neutral(target, h, metas, budget)? || occurs_in(target, a, metas, budget)?)
        }
        Neutral::Fst(n) | Neutral::Snd(n) | Neutral::Proj(n, _) | Neutral::Unary(_, n) => {
            occurs_in_neutral(target, n, metas, budget)
        }
        Neutral::Binary(_, l, r) => {
            Ok(occurs_in(target, l, metas, budget)? || occurs_in(target, r, metas, budget)?)
        }
        Neutral::If(c, t, e) => Ok(occurs_in_neutral(target, c, metas, budget)?
            || occurs_in(target, t, metas, budget)?
            || occurs_in(target, e, metas, budget)?),
    }
}

/// Evaluate a core term into WHNF under a strict step/depth budget.
pub fn eval(
    env: &Env,
    tm: &CoreTerm,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<Val, NormError> {
    budget.enter()?;
    let res = match tm {
        CoreTerm::Var(idx) => {
            let pos = env
                .len()
                .checked_sub(idx.0 + 1)
                .ok_or(NormError::UnboundIndex(*idx))?;
            Ok(metas.force(env[pos].clone()))
        }
        CoreTerm::Meta(id) => Ok(metas.force(Val::Meta(*id))),
        CoreTerm::Let { def, body, .. } => {
            let def_val = eval(env, def, metas, budget)?;
            let mut next = env.clone();
            next.push(def_val);
            eval(&next, body, metas, budget)
        }
        CoreTerm::Ann { tm, .. } => eval(env, tm, metas, budget),
        CoreTerm::Sort(u) => Ok(Val::Sort(u.clone())),
        CoreTerm::Pi {
            name,
            param_ty,
            body_ty,
        } => Ok(Val::Pi {
            name: name.clone(),
            param_ty: Box::new(eval(env, param_ty, metas, budget)?),
            body_ty: Clos {
                env: env.clone(),
                body: (**body_ty).clone(),
            },
        }),
        CoreTerm::Lam { name, body } => Ok(Val::Lam {
            name: name.clone(),
            body: Clos {
                env: env.clone(),
                body: (**body).clone(),
            },
        }),
        CoreTerm::App { head, arg } => {
            let h = eval(env, head, metas, budget)?;
            let a = eval(env, arg, metas, budget)?;
            apply(h, a, metas, budget)
        }
        CoreTerm::Sigma {
            name,
            fst_ty,
            snd_ty,
        } => Ok(Val::Sigma {
            name: name.clone(),
            fst_ty: Box::new(eval(env, fst_ty, metas, budget)?),
            snd_ty: Clos {
                env: env.clone(),
                body: (**snd_ty).clone(),
            },
        }),
        CoreTerm::Pair { fst, snd } => Ok(Val::Pair(
            Box::new(eval(env, fst, metas, budget)?),
            Box::new(eval(env, snd, metas, budget)?),
        )),
        CoreTerm::Fst(inner) => {
            let v = eval(env, inner, metas, budget)?;
            fst(v)
        }
        CoreTerm::Snd(inner) => {
            let v = eval(env, inner, metas, budget)?;
            snd(v)
        }
        CoreTerm::Refined { name, base, pred } => Ok(Val::Refined {
            name: name.clone(),
            base: Box::new(eval(env, base, metas, budget)?),
            pred: Clos {
                env: env.clone(),
                body: (**pred).clone(),
            },
        }),
        CoreTerm::IntLit(n) => Ok(Val::Int(*n)),
        CoreTerm::BoolLit(b) => Ok(Val::Bool(*b)),
        CoreTerm::SymLit(s) => Ok(Val::Sym(s.clone())),
        CoreTerm::SeqLit(elems) => {
            let mut out = Vec::with_capacity(elems.len());
            for e in elems {
                out.push(eval(env, e, metas, budget)?);
            }
            Ok(Val::Seq(out))
        }
        CoreTerm::RecordLit(fields) => {
            let mut out = Vec::with_capacity(fields.len());
            for (k, v) in fields {
                out.push((k.clone(), eval(env, v, metas, budget)?));
            }
            Ok(Val::Record(out))
        }
        CoreTerm::Proj { base, field } => {
            let v = eval(env, base, metas, budget)?;
            proj(v, field)
        }
        CoreTerm::Unary { op, arg } => {
            let v = eval(env, arg, metas, budget)?;
            eval_unary(*op, v, budget)
        }
        CoreTerm::Binary { op, lhs, rhs } => {
            let l = eval(env, lhs, metas, budget)?;
            let r = eval(env, rhs, metas, budget)?;
            eval_binary(*op, l, r, metas, budget)
        }
        CoreTerm::If {
            cond,
            then_tm,
            else_tm,
        } => {
            let c = eval(env, cond, metas, budget)?;
            match c {
                Val::Bool(true) => eval(env, then_tm, metas, budget),
                Val::Bool(false) => eval(env, else_tm, metas, budget),
                Val::Neu(neu) => {
                    let t = eval(env, then_tm, metas, budget)?;
                    let e = eval(env, else_tm, metas, budget)?;
                    if is_convertible(env.len(), &t, &e, metas, budget)? {
                        Ok(t)
                    } else {
                        Ok(Val::Neu(Neutral::If(
                            Box::new(neu),
                            Box::new(t),
                            Box::new(e),
                        )))
                    }
                }
                _ => Err(NormError::InvalidOperand("if")),
            }
        }
    };
    budget.leave();
    res
}

/// Instantiate a semantic closure with an argument value.
pub fn inst_clos(
    clos: &Clos,
    arg: Val,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<Val, NormError> {
    let mut env = clos.env.clone();
    env.push(arg);
    eval(&env, &clos.body, metas, budget)
}

pub fn apply(
    head: Val,
    arg: Val,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<Val, NormError> {
    match metas.force(head) {
        Val::Lam { body, .. } => inst_clos(&body, arg, metas, budget),
        Val::Neu(neu) => Ok(Val::Neu(Neutral::App(Box::new(neu), Box::new(arg)))),
        _ => Err(NormError::InvalidApplication),
    }
}

pub fn fst(val: Val) -> Result<Val, NormError> {
    match val {
        Val::Pair(a, _) => Ok(*a),
        Val::Neu(neu) => Ok(Val::Neu(Neutral::Fst(Box::new(neu)))),
        _ => Err(NormError::InvalidProjection("0".into())),
    }
}

pub fn snd(val: Val) -> Result<Val, NormError> {
    match val {
        Val::Pair(_, b) => Ok(*b),
        Val::Neu(neu) => Ok(Val::Neu(Neutral::Snd(Box::new(neu)))),
        _ => Err(NormError::InvalidProjection("1".into())),
    }
}

pub fn proj(val: Val, field: &str) -> Result<Val, NormError> {
    match val {
        Val::Record(fields) => fields
            .into_iter()
            .find(|(k, _)| k == field)
            .map(|(_, v)| v)
            .ok_or_else(|| NormError::InvalidProjection(field.to_string())),
        Val::Neu(neu) => Ok(Val::Neu(Neutral::Proj(Box::new(neu), field.to_string()))),
        _ => Err(NormError::InvalidProjection(field.to_string())),
    }
}

/// Maximum distinct monomial terms kept during eager affine normalization.
const MAX_AFFINE_TERMS: usize = 32;
/// Maximum total factor degree in a normalized symbolic monomial (e.g. up to 16-D reshapes).
const MAX_MONOMIAL_DEGREE: usize = 16;
/// Hard ceiling on semantic AST nodes produced by a single non-affine binary fallback so chained
/// `s_{i} = s_{i-1} op s_{i-1}` expressions can never grow exponentially in time or memory.
const MAX_NORMALIZED_VAL_NODES: usize = 128;

fn eval_unary(op: PureUnaryOp, v: Val, budget: &mut EvalBudget) -> Result<Val, NormError> {
    budget.tick()?;
    match (op, v) {
        (PureUnaryOp::Neg, Val::Int(n)) => n.checked_neg().map(Val::Int).ok_or(NormError::Overflow),
        (PureUnaryOp::Neg, Val::Neu(neu)) => {
            let inner = Val::Neu(neu);
            if let Some(af) = to_affine_budgeted(&inner, budget)? {
                let mut zero = AffineForm::constant(0);
                match zero.add_assign(&af, -1) {
                    Ok(()) => {
                        if let Some(reified) = reify_affine(&zero) {
                            return Ok(reified);
                        }
                    }
                    Err(AffineErr::Overflow) => return Err(NormError::Overflow),
                    Err(AffineErr::TooComplex) => {}
                }
            }
            if !val_nodes_within(&inner, MAX_NORMALIZED_VAL_NODES.saturating_sub(1), budget)? {
                return Err(NormError::StepBudgetExceeded {
                    limit: budget.limits.max_steps,
                });
            }
            match inner {
                Val::Neu(n) => Ok(Val::Neu(Neutral::Unary(PureUnaryOp::Neg, Box::new(n)))),
                other => Ok(other),
            }
        }
        (PureUnaryOp::Not, Val::Bool(b)) => Ok(Val::Bool(!b)),
        (PureUnaryOp::Len, Val::Seq(xs)) => {
            i64::try_from(xs.len()).map(Val::Int).map_err(|_| NormError::Overflow)
        }
        (op, Val::Neu(neu)) => Ok(Val::Neu(Neutral::Unary(op, Box::new(neu)))),
        _ => Err(NormError::InvalidOperand("unary")),
    }
}

fn val_node_count_bounded(
    val: &Val,
    cap: usize,
    acc: &mut usize,
    budget: &mut EvalBudget,
) -> Result<bool, NormError> {
    budget.enter()?;
    *acc += 1;
    if *acc > cap {
        budget.leave();
        return Ok(false);
    }
    let ok = match val {
        Val::Neu(neu) => neutral_node_count_bounded(neu, cap, acc, budget)?,
        Val::Pair(left, right) => {
            val_node_count_bounded(left, cap, acc, budget)?
                && val_node_count_bounded(right, cap, acc, budget)?
        }
        Val::Seq(items) => {
            let mut within = true;
            for item in items {
                if !val_node_count_bounded(item, cap, acc, budget)? {
                    within = false;
                    break;
                }
            }
            within
        }
        Val::Record(fields) => {
            let mut within = true;
            for (_, field_val) in fields {
                if !val_node_count_bounded(field_val, cap, acc, budget)? {
                    within = false;
                    break;
                }
            }
            within
        }
        _ => true,
    };
    budget.leave();
    Ok(ok)
}

fn neutral_node_count_bounded(
    neu: &Neutral,
    cap: usize,
    acc: &mut usize,
    budget: &mut EvalBudget,
) -> Result<bool, NormError> {
    match neu {
        Neutral::Var(_) => Ok(true),
        Neutral::App(head, arg) => {
            if !neutral_node_count_bounded(head, cap, acc, budget)? {
                return Ok(false);
            }
            val_node_count_bounded(arg, cap, acc, budget)
        }
        Neutral::Fst(base)
        | Neutral::Snd(base)
        | Neutral::Proj(base, _)
        | Neutral::Unary(_, base) => neutral_node_count_bounded(base, cap, acc, budget),
        Neutral::Binary(_, left, right) => {
            if !val_node_count_bounded(left, cap, acc, budget)? {
                return Ok(false);
            }
            val_node_count_bounded(right, cap, acc, budget)
        }
        Neutral::If(cond, then_v, else_v) => {
            if !neutral_node_count_bounded(cond, cap, acc, budget)? {
                return Ok(false);
            }
            if !val_node_count_bounded(then_v, cap, acc, budget)? {
                return Ok(false);
            }
            val_node_count_bounded(else_v, cap, acc, budget)
        }
    }
}

fn val_nodes_within(val: &Val, cap: usize, budget: &mut EvalBudget) -> Result<bool, NormError> {
    let mut acc = 0usize;
    val_node_count_bounded(val, cap, &mut acc, budget)
}

/// Exact semantic node count for a value (used by bounded-growth regression tests).
pub fn val_node_count(val: &Val) -> usize {
    fn count_neu(neu: &Neutral) -> usize {
        match neu {
            Neutral::Var(_) => 1,
            Neutral::App(head, arg) => 1 + count_neu(head) + val_node_count(arg),
            Neutral::Fst(base)
            | Neutral::Snd(base)
            | Neutral::Proj(base, _)
            | Neutral::Unary(_, base) => 1 + count_neu(base),
            Neutral::Binary(_, left, right) => 1 + val_node_count(left) + val_node_count(right),
            Neutral::If(cond, then_v, else_v) => {
                1 + count_neu(cond) + val_node_count(then_v) + val_node_count(else_v)
            }
        }
    }
    match val {
        Val::Neu(neu) => count_neu(neu),
        Val::Pair(left, right) => 1 + val_node_count(left) + val_node_count(right),
        Val::Seq(items) => 1 + items.iter().map(val_node_count).sum::<usize>(),
        Val::Record(fields) => 1 + fields.iter().map(|(_, v)| val_node_count(v)).sum::<usize>(),
        _ => 1,
    }
}

fn make_bounded_binary(
    op: PureBinaryOp,
    lhs: Val,
    rhs: Val,
    budget: &mut EvalBudget,
) -> Result<Val, NormError> {
    let mut nodes = 1usize;
    if !val_node_count_bounded(&lhs, MAX_NORMALIZED_VAL_NODES, &mut nodes, budget)?
        || !val_node_count_bounded(&rhs, MAX_NORMALIZED_VAL_NODES, &mut nodes, budget)?
    {
        return Err(NormError::StepBudgetExceeded {
            limit: budget.limits.max_steps,
        });
    }
    Ok(Val::Neu(Neutral::Binary(op, Box::new(lhs), Box::new(rhs))))
}

pub fn eval_binary(
    op: PureBinaryOp,
    lhs: Val,
    rhs: Val,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<Val, NormError> {
    budget.tick()?;
    let lhs = metas.force(lhs);
    let rhs = metas.force(rhs);
    match op {
        PureBinaryOp::Add => match (lhs, rhs) {
            (Val::Int(a), Val::Int(b)) => a.checked_add(b).map(Val::Int).ok_or(NormError::Overflow),
            (Val::Int(0), r) => Ok(r),
            (l, Val::Int(0)) => Ok(l),
            (l, r) => {
                if let (Some(mut lhs_af), Some(rhs_af)) = (
                    to_affine_budgeted(&l, budget)?,
                    to_affine_budgeted(&r, budget)?,
                ) {
                    match lhs_af.add_assign(&rhs_af, 1) {
                        Ok(()) => {
                            if let Some(reified) = reify_affine(&lhs_af) {
                                return Ok(reified);
                            }
                        }
                        Err(AffineErr::Overflow) => return Err(NormError::Overflow),
                        Err(AffineErr::TooComplex) => {}
                    }
                }
                make_bounded_binary(op, l, r, budget)
            }
        },
        PureBinaryOp::Sub => match (lhs, rhs) {
            (Val::Int(a), Val::Int(b)) => a.checked_sub(b).map(Val::Int).ok_or(NormError::Overflow),
            (l, Val::Int(0)) => Ok(l),
            (l, r) => {
                if let (Some(mut lhs_af), Some(rhs_af)) = (
                    to_affine_budgeted(&l, budget)?,
                    to_affine_budgeted(&r, budget)?,
                ) {
                    match lhs_af.add_assign(&rhs_af, -1) {
                        Ok(()) => {
                            if let Some(reified) = reify_affine(&lhs_af) {
                                return Ok(reified);
                            }
                        }
                        Err(AffineErr::Overflow) => return Err(NormError::Overflow),
                        Err(AffineErr::TooComplex) => {}
                    }
                }
                make_bounded_binary(op, l, r, budget)
            }
        },
        PureBinaryOp::Mul => match (lhs, rhs) {
            (Val::Int(a), Val::Int(b)) => a.checked_mul(b).map(Val::Int).ok_or(NormError::Overflow),
            (Val::Int(0), _) | (_, Val::Int(0)) => Ok(Val::Int(0)),
            (Val::Int(1), r) => Ok(r),
            (l, Val::Int(1)) => Ok(l),
            (l, r) => {
                if let (Some(lhs_af), Some(rhs_af)) = (
                    to_affine_budgeted(&l, budget)?,
                    to_affine_budgeted(&r, budget)?,
                ) {
                    match lhs_af.mul(&rhs_af) {
                        Ok(prod) => {
                            if let Some(reified) = reify_affine(&prod) {
                                return Ok(reified);
                            }
                        }
                        Err(AffineErr::Overflow) => return Err(NormError::Overflow),
                        Err(AffineErr::TooComplex) => {}
                    }
                }
                make_bounded_binary(op, l, r, budget)
            }
        },
        PureBinaryOp::Eq => {
            if let Some(eq) = decide_eq(&lhs, &rhs, metas, budget)? {
                Ok(Val::Bool(eq))
            } else {
                make_bounded_binary(op, lhs, rhs, budget)
            }
        }
        PureBinaryOp::Ne => {
            if let Some(eq) = decide_eq(&lhs, &rhs, metas, budget)? {
                Ok(Val::Bool(!eq))
            } else {
                make_bounded_binary(op, lhs, rhs, budget)
            }
        }
        PureBinaryOp::Lt => match affine_diff_const_budgeted(&lhs, &rhs, budget)? {
            Some(d) => Ok(Val::Bool(d < 0)),
            None => make_bounded_binary(op, lhs, rhs, budget),
        },
        PureBinaryOp::Le => match affine_diff_const_budgeted(&lhs, &rhs, budget)? {
            Some(d) => Ok(Val::Bool(d <= 0)),
            None => make_bounded_binary(op, lhs, rhs, budget),
        },
        PureBinaryOp::Gt => match affine_diff_const_budgeted(&lhs, &rhs, budget)? {
            Some(d) => Ok(Val::Bool(d > 0)),
            None => make_bounded_binary(op, lhs, rhs, budget),
        },
        PureBinaryOp::Ge => match affine_diff_const_budgeted(&lhs, &rhs, budget)? {
            Some(d) => Ok(Val::Bool(d >= 0)),
            None => make_bounded_binary(op, lhs, rhs, budget),
        },
        PureBinaryOp::And => match (lhs, rhs) {
            (Val::Bool(false), _) | (_, Val::Bool(false)) => Ok(Val::Bool(false)),
            (Val::Bool(true), r) => Ok(r),
            (l, Val::Bool(true)) => Ok(l),
            (l, r) => make_bounded_binary(op, l, r, budget),
        },
        PureBinaryOp::Or => match (lhs, rhs) {
            (Val::Bool(true), _) | (_, Val::Bool(true)) => Ok(Val::Bool(true)),
            (Val::Bool(false), r) => Ok(r),
            (l, Val::Bool(false)) => Ok(l),
            (l, r) => make_bounded_binary(op, l, r, budget),
        },
        PureBinaryOp::IndexAt => match (lhs, rhs) {
            (Val::Seq(xs), Val::Int(i)) if i >= 0 && (i as usize) < xs.len() => {
                Ok(xs[i as usize].clone())
            }
            (l, r) => make_bounded_binary(op, l, r, budget),
        },
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum AffineErr {
    Overflow,
    TooComplex,
}

/// Structural, collision-free atom key for bounded algebraic normalization.
/// Distinct neutral forms (`Proj(v, "0")` vs `Fst(v)`, `Proj(v, "a.b")` vs `Proj(Proj(v, "a"), "b")`)
/// always occupy distinct enum variants and can never collide.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
enum AtomKey {
    Var(Level),
    Proj(Box<AtomKey>, String),
    Fst(Box<AtomKey>),
    Snd(Box<AtomKey>),
    Unary(PureUnaryOp, Box<AtomKey>),
    App(Box<AtomKey>, String),
    Binary(PureBinaryOp, String, String),
    If(Box<AtomKey>, String, String),
}

/// Canonical monomial key for bounded algebraic normalization of symbolic index expressions.
/// A monomial is a sorted list of symbolic factors so `m * k` and `k * m` share one key.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
struct Monomial(Vec<AtomKey>);

/// Affine linear combination `constant + sum_i coeff_i * monomial_i`, retaining each atom's
/// original [`Neutral`] so the simplified polynomial can be reified back into a compact [`Val`].
#[derive(Clone, Debug, PartialEq, Eq)]
struct AffineForm {
    constant: i64,
    terms: BTreeMap<Monomial, i64>,
    atoms: BTreeMap<AtomKey, Neutral>,
}

impl AffineForm {
    fn constant(c: i64) -> Self {
        Self {
            constant: c,
            terms: BTreeMap::new(),
            atoms: BTreeMap::new(),
        }
    }

    fn atom(key: AtomKey, neu: Neutral) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(Monomial(vec![key.clone()]), 1);
        let mut atoms = BTreeMap::new();
        atoms.insert(key, neu);
        Self {
            constant: 0,
            terms,
            atoms,
        }
    }

    fn merge_atoms(&mut self, other: &BTreeMap<AtomKey, Neutral>) {
        for (k, v) in other {
            self.atoms.entry(k.clone()).or_insert_with(|| v.clone());
        }
    }

    fn add_assign(&mut self, other: &Self, sign: i64) -> Result<(), AffineErr> {
        let scaled_c = other.constant.checked_mul(sign).ok_or(AffineErr::Overflow)?;
        self.constant = self.constant.checked_add(scaled_c).ok_or(AffineErr::Overflow)?;
        for (k, &v) in &other.terms {
            let scaled = v.checked_mul(sign).ok_or(AffineErr::Overflow)?;
            let next = self
                .terms
                .get(k)
                .copied()
                .unwrap_or(0)
                .checked_add(scaled)
                .ok_or(AffineErr::Overflow)?;
            if next == 0 {
                self.terms.remove(k);
            } else {
                if !self.terms.contains_key(k) && self.terms.len() >= MAX_AFFINE_TERMS {
                    return Err(AffineErr::TooComplex);
                }
                self.terms.insert(k.clone(), next);
            }
        }
        self.merge_atoms(&other.atoms);
        Ok(())
    }

    fn mul(&self, other: &Self) -> Result<Self, AffineErr> {
        // Keep products bounded so normalization cannot blow up on high-degree polynomials.
        if self.terms.len() > 8 || other.terms.len() > 8 {
            return Err(AffineErr::TooComplex);
        }
        let mut out = Self::constant(
            self.constant
                .checked_mul(other.constant)
                .ok_or(AffineErr::Overflow)?,
        );
        out.merge_atoms(&self.atoms);
        out.merge_atoms(&other.atoms);
        for (k, &v) in &other.terms {
            let scaled = v.checked_mul(self.constant).ok_or(AffineErr::Overflow)?;
            if scaled != 0 {
                let next = out
                    .terms
                    .get(k)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(scaled)
                    .ok_or(AffineErr::Overflow)?;
                if next == 0 {
                    out.terms.remove(k);
                } else {
                    if !out.terms.contains_key(k) && out.terms.len() >= MAX_AFFINE_TERMS {
                        return Err(AffineErr::TooComplex);
                    }
                    out.terms.insert(k.clone(), next);
                }
            }
        }
        for (k, &v) in &self.terms {
            let scaled = v.checked_mul(other.constant).ok_or(AffineErr::Overflow)?;
            if scaled != 0 {
                let next = out
                    .terms
                    .get(k)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(scaled)
                    .ok_or(AffineErr::Overflow)?;
                if next == 0 {
                    out.terms.remove(k);
                } else {
                    if !out.terms.contains_key(k) && out.terms.len() >= MAX_AFFINE_TERMS {
                        return Err(AffineErr::TooComplex);
                    }
                    out.terms.insert(k.clone(), next);
                }
            }
        }
        for (kl, &vl) in &self.terms {
            for (kr, &vr) in &other.terms {
                let mut factors = Vec::with_capacity(kl.0.len() + kr.0.len());
                factors.extend(kl.0.iter().cloned());
                factors.extend(kr.0.iter().cloned());
                if factors.len() > MAX_MONOMIAL_DEGREE {
                    return Err(AffineErr::TooComplex);
                }
                factors.sort();
                let key = Monomial(factors);
                let prod = vl.checked_mul(vr).ok_or(AffineErr::Overflow)?;
                let next = out
                    .terms
                    .get(&key)
                    .copied()
                    .unwrap_or(0)
                    .checked_add(prod)
                    .ok_or(AffineErr::Overflow)?;
                if next == 0 {
                    out.terms.remove(&key);
                } else {
                    if !out.terms.contains_key(&key) && out.terms.len() >= MAX_AFFINE_TERMS {
                        return Err(AffineErr::TooComplex);
                    }
                    out.terms.insert(key, next);
                }
            }
        }
        Ok(out)
    }
}

fn neutral_atom_key(neu: &Neutral, budget: &mut EvalBudget) -> Result<AtomKey, NormError> {
    budget.enter()?;
    let res = match neu {
        Neutral::Var(lvl) => Ok(AtomKey::Var(*lvl)),
        Neutral::Proj(base, field) => Ok(AtomKey::Proj(
            Box::new(neutral_atom_key(base, budget)?),
            field.clone(),
        )),
        Neutral::Fst(base) => Ok(AtomKey::Fst(Box::new(neutral_atom_key(base, budget)?))),
        Neutral::Snd(base) => Ok(AtomKey::Snd(Box::new(neutral_atom_key(base, budget)?))),
        Neutral::Unary(op, arg) => Ok(AtomKey::Unary(
            *op,
            Box::new(neutral_atom_key(arg, budget)?),
        )),
        Neutral::App(h, a) => Ok(AtomKey::App(
            Box::new(neutral_atom_key(h, budget)?),
            format!("{a:?}"),
        )),
        Neutral::Binary(op, l, r) => Ok(AtomKey::Binary(
            *op,
            format!("{l:?}"),
            format!("{r:?}"),
        )),
        Neutral::If(c, t, e) => Ok(AtomKey::If(
            Box::new(neutral_atom_key(c, budget)?),
            format!("{t:?}"),
            format!("{e:?}"),
        )),
    };
    budget.leave();
    res
}

fn to_affine_budgeted(
    val: &Val,
    budget: &mut EvalBudget,
) -> Result<Option<AffineForm>, NormError> {
    budget.enter()?;
    let res = match val {
        Val::Int(n) => Ok(Some(AffineForm::constant(*n))),
        Val::Neu(Neutral::Binary(PureBinaryOp::Add, l, r)) => {
            match (
                to_affine_budgeted(l, budget)?,
                to_affine_budgeted(r, budget)?,
            ) {
                (Some(mut lhs_af), Some(rhs_af)) => Ok(lhs_af.add_assign(&rhs_af, 1).ok().map(|()| lhs_af)),
                _ => Ok(None),
            }
        }
        Val::Neu(Neutral::Binary(PureBinaryOp::Sub, l, r)) => {
            match (
                to_affine_budgeted(l, budget)?,
                to_affine_budgeted(r, budget)?,
            ) {
                (Some(mut lhs_af), Some(rhs_af)) => Ok(lhs_af.add_assign(&rhs_af, -1).ok().map(|()| lhs_af)),
                _ => Ok(None),
            }
        }
        Val::Neu(Neutral::Binary(PureBinaryOp::Mul, l, r)) => {
            match (
                to_affine_budgeted(l, budget)?,
                to_affine_budgeted(r, budget)?,
            ) {
                (Some(lhs_af), Some(rhs_af)) => Ok(lhs_af.mul(&rhs_af).ok()),
                _ => Ok(None),
            }
        }
        Val::Neu(Neutral::Unary(PureUnaryOp::Neg, inner)) => {
            let inner_val = Val::Neu((**inner).clone());
            match to_affine_budgeted(&inner_val, budget)? {
                Some(b) => {
                    let mut a = AffineForm::constant(0);
                    Ok(a.add_assign(&b, -1).ok().map(|()| a))
                }
                None => Ok(None),
            }
        }
        Val::Neu(neu) => {
            let key = neutral_atom_key(neu, budget)?;
            Ok(Some(AffineForm::atom(key, neu.clone())))
        }
        _ => Ok(None),
    };
    budget.leave();
    res
}

fn reify_balanced(op: PureBinaryOp, mut items: Vec<Val>) -> Option<Val> {
    if items.is_empty() {
        return None;
    }
    while items.len() > 1 {
        let mut next = Vec::with_capacity(items.len().div_ceil(2));
        let mut iter = items.into_iter();
        while let Some(first) = iter.next() {
            if let Some(second) = iter.next() {
                next.push(Val::Neu(Neutral::Binary(
                    op,
                    Box::new(first),
                    Box::new(second),
                )));
            } else {
                next.push(first);
            }
        }
        items = next;
    }
    items.pop()
}

/// Reify a canonical [`AffineForm`] back into a compact, balanced [`Val`] so repeated additions
/// and multiplications stay O(number of distinct monomials) in size and O(log terms) in depth.
fn reify_affine(af: &AffineForm) -> Option<Val> {
    if af.terms.is_empty() {
        return Some(Val::Int(af.constant));
    }
    // Preserve readable `m + m` formatting for a single doubled variable (still 3 nodes, depth 2);
    // higher multiples (`4 * m`, `2^k * m`) fold directly into `Mul(coeff, m)`.
    if af.constant == 0
        && af.terms.len() == 1
        && let Some((mon, &coeff)) = af.terms.iter().next()
        && coeff == 2
        && mon.0.len() == 1
        && let Some(neu @ Neutral::Var(_)) = af.atoms.get(&mon.0[0])
    {
        let atom_val = Val::Neu(neu.clone());
        return Some(Val::Neu(Neutral::Binary(
            PureBinaryOp::Add,
            Box::new(atom_val.clone()),
            Box::new(atom_val),
        )));
    }
    let mut summands = Vec::with_capacity(af.terms.len() + usize::from(af.constant != 0));
    for (mon, &coeff) in &af.terms {
        let mut factors = Vec::with_capacity(mon.0.len());
        for atom_key in &mon.0 {
            factors.push(Val::Neu(af.atoms.get(atom_key)?.clone()));
        }
        let prod = reify_balanced(PureBinaryOp::Mul, factors)?;
        let term = if coeff == 1 {
            prod
        } else {
            Val::Neu(Neutral::Binary(
                PureBinaryOp::Mul,
                Box::new(Val::Int(coeff)),
                Box::new(prod),
            ))
        };
        summands.push(term);
    }
    if af.constant != 0 {
        summands.push(Val::Int(af.constant));
    }
    reify_balanced(PureBinaryOp::Add, summands)
}

/// Budgeted algebraic difference: returns `Ok(Some(k))` when `lhs - rhs` simplifies to `k`,
/// propagating [`NormError`] if depth or step limits are exceeded.
pub fn affine_diff_const_budgeted(
    lhs: &Val,
    rhs: &Val,
    budget: &mut EvalBudget,
) -> Result<Option<i64>, NormError> {
    let Some(mut diff) = to_affine_budgeted(lhs, budget)? else {
        return Ok(None);
    };
    let Some(rhs_af) = to_affine_budgeted(rhs, budget)? else {
        return Ok(None);
    };
    if diff.add_assign(&rhs_af, -1).is_err() {
        return Ok(None);
    }
    if diff.terms.is_empty() {
        Ok(Some(diff.constant))
    } else {
        Ok(None)
    }
}

/// Returns `Some(k)` when `lhs - rhs` simplifies algebraically to the constant `k`.
/// In particular, `Some(0)` proves `lhs == rhs`, and `Some(k)` with `k != 0` refutes it.
pub fn affine_diff_const(lhs: &Val, rhs: &Val) -> Option<i64> {
    let mut budget = EvalBudget::new(EvalLimits::default());
    affine_diff_const_budgeted(lhs, rhs, &mut budget).ok().flatten()
}

/// Decides semantic equality when statically decidable:
/// - `Ok(Some(true))`: proved equal
/// - `Ok(Some(false))`: proved unequal
/// - `Ok(None)`: undecidable statically (e.g., two distinct rigid symbols without constraints)
pub fn decide_eq(
    lhs: &Val,
    rhs: &Val,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<Option<bool>, NormError> {
    budget.enter()?;
    let res = (|| -> Result<Option<bool>, NormError> {
        let l = metas.force(lhs.clone());
        let r = metas.force(rhs.clone());
        if let Some(d) = affine_diff_const_budgeted(&l, &r, budget)? {
            return Ok(Some(d == 0));
        }
        match (&l, &r) {
            (Val::Int(a), Val::Int(b)) => Ok(Some(a == b)),
            (Val::Bool(a), Val::Bool(b)) => Ok(Some(a == b)),
            (Val::Sym(a), Val::Sym(b)) => Ok(Some(a == b)),
            (Val::Neu(Neutral::Var(a)), Val::Neu(Neutral::Var(b))) if a == b => Ok(Some(true)),
            (Val::Seq(xs), Val::Seq(ys)) => {
                if xs.len() != ys.len() {
                    return Ok(Some(false));
                }
                let mut all_proved = true;
                for (x, y) in xs.iter().zip(ys.iter()) {
                    match decide_eq(x, y, metas, budget)? {
                        Some(false) => return Ok(Some(false)),
                        Some(true) => {}
                        None => all_proved = false,
                    }
                }
                Ok(all_proved.then_some(true))
            }
            (Val::Record(xs), Val::Record(ys)) => {
                if xs.len() != ys.len() {
                    return Ok(Some(false));
                }
                let mut all_proved = true;
                for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                    if kx != ky {
                        return Ok(Some(false));
                    }
                    match decide_eq(vx, vy, metas, budget)? {
                        Some(false) => return Ok(Some(false)),
                        Some(true) => {}
                        None => all_proved = false,
                    }
                }
                Ok(all_proved.then_some(true))
            }
            _ => Ok(None),
        }
    })();
    budget.leave();
    res
}

/// Quote a semantic value back into normal-form core syntax at context size `size`.
pub fn quote(
    size: usize,
    val: &Val,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<CoreTerm, NormError> {
    budget.enter()?;
    let res = match metas.force(val.clone()) {
        Val::Meta(id) => Ok(CoreTerm::Meta(id)),
        Val::Neu(neu) => quote_neutral(size, &neu, metas, budget),
        Val::Sort(u) => Ok(CoreTerm::Sort(u)),
        Val::Pi {
            name,
            param_ty,
            body_ty,
        } => {
            let p = quote(size, &param_ty, metas, budget)?;
            let inst = inst_clos(&body_ty, Val::rigid_var(Level(size)), metas, budget)?;
            let b = quote(size + 1, &inst, metas, budget)?;
            Ok(CoreTerm::Pi {
                name,
                param_ty: Box::new(p),
                body_ty: Box::new(b),
            })
        }
        Val::Lam { name, body } => {
            let inst = inst_clos(&body, Val::rigid_var(Level(size)), metas, budget)?;
            let b = quote(size + 1, &inst, metas, budget)?;
            Ok(CoreTerm::Lam {
                name,
                body: Box::new(b),
            })
        }
        Val::Sigma {
            name,
            fst_ty,
            snd_ty,
        } => {
            let f = quote(size, &fst_ty, metas, budget)?;
            let inst = inst_clos(&snd_ty, Val::rigid_var(Level(size)), metas, budget)?;
            let s = quote(size + 1, &inst, metas, budget)?;
            Ok(CoreTerm::Sigma {
                name,
                fst_ty: Box::new(f),
                snd_ty: Box::new(s),
            })
        }
        Val::Pair(a, b) => Ok(CoreTerm::Pair {
            fst: Box::new(quote(size, &a, metas, budget)?),
            snd: Box::new(quote(size, &b, metas, budget)?),
        }),
        Val::Refined { name, base, pred } => {
            let b = quote(size, &base, metas, budget)?;
            let inst = inst_clos(&pred, Val::rigid_var(Level(size)), metas, budget)?;
            let p = quote(size + 1, &inst, metas, budget)?;
            Ok(CoreTerm::Refined {
                name,
                base: Box::new(b),
                pred: Box::new(p),
            })
        }
        Val::Int(n) => Ok(CoreTerm::IntLit(n)),
        Val::Bool(b) => Ok(CoreTerm::BoolLit(b)),
        Val::Sym(s) => Ok(CoreTerm::SymLit(s)),
        Val::Seq(xs) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(quote(size, &x, metas, budget)?);
            }
            Ok(CoreTerm::SeqLit(out))
        }
        Val::Record(fs) => {
            let mut out = Vec::with_capacity(fs.len());
            for (k, v) in fs {
                out.push((k, quote(size, &v, metas, budget)?));
            }
            Ok(CoreTerm::RecordLit(out))
        }
    };
    budget.leave();
    res
}

fn quote_neutral(
    size: usize,
    neu: &Neutral,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<CoreTerm, NormError> {
    match neu {
        Neutral::Var(lvl) => Ok(CoreTerm::Var(level_to_index(size, *lvl))),
        Neutral::App(h, a) => Ok(CoreTerm::App {
            head: Box::new(quote_neutral(size, h, metas, budget)?),
            arg: Box::new(quote(size, a, metas, budget)?),
        }),
        Neutral::Fst(n) => Ok(CoreTerm::Fst(Box::new(quote_neutral(size, n, metas, budget)?))),
        Neutral::Snd(n) => Ok(CoreTerm::Snd(Box::new(quote_neutral(size, n, metas, budget)?))),
        Neutral::Proj(n, f) => Ok(CoreTerm::Proj {
            base: Box::new(quote_neutral(size, n, metas, budget)?),
            field: f.clone(),
        }),
        Neutral::Unary(op, n) => Ok(CoreTerm::Unary {
            op: *op,
            arg: Box::new(quote_neutral(size, n, metas, budget)?),
        }),
        Neutral::Binary(op, l, r) => Ok(CoreTerm::Binary {
            op: *op,
            lhs: Box::new(quote(size, l, metas, budget)?),
            rhs: Box::new(quote(size, r, metas, budget)?),
        }),
        Neutral::If(c, t, e) => Ok(CoreTerm::If {
            cond: Box::new(quote_neutral(size, c, metas, budget)?),
            then_tm: Box::new(quote(size, t, metas, budget)?),
            else_tm: Box::new(quote(size, e, metas, budget)?),
        }),
    }
}

/// Normalize a core term under an environment and strict fuel/depth limits.
pub fn normalize(
    env: &Env,
    tm: &CoreTerm,
    metas: &MetaTable,
    limits: EvalLimits,
) -> Result<(CoreTerm, usize), NormError> {
    let mut budget = EvalBudget::new(limits);
    let val = eval(env, tm, metas, &mut budget)?;
    let nf = quote(env.len(), &val, metas, &mut budget)?;
    Ok((nf, budget.steps))
}

/// Semantic conversion checking (with function η-equivalence and affine index equivalence).
pub fn is_convertible(
    size: usize,
    v1: &Val,
    v2: &Val,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<bool, NormError> {
    budget.enter()?;
    let a = metas.force(v1.clone());
    let b = metas.force(v2.clone());
    let res = match affine_diff_const_budgeted(&a, &b, budget) {
        Err(e) => Err(e),
        Ok(Some(0)) => Ok(true),
        Ok(_) => match (a, b) {
            (Val::Meta(m1), Val::Meta(m2)) => Ok(m1 == m2),
            (Val::Sort(u1), Val::Sort(u2)) => Ok(u1 == u2),
            (Val::Int(n1), Val::Int(n2)) => Ok(n1 == n2),
            (Val::Bool(b1), Val::Bool(b2)) => Ok(b1 == b2),
            (Val::Sym(s1), Val::Sym(s2)) => Ok(s1 == s2),
            (Val::Neu(n1), Val::Neu(n2)) => is_convertible_neutral(size, &n1, &n2, metas, budget),
            (
                Val::Pi {
                    param_ty: p1,
                    body_ty: b1,
                    ..
                },
                Val::Pi {
                    param_ty: p2,
                    body_ty: b2,
                    ..
                },
            ) => {
                let x = Val::rigid_var(Level(size));
                Ok(is_convertible(size, &p1, &p2, metas, budget)?
                    && is_convertible(
                        size + 1,
                        &inst_clos(&b1, x.clone(), metas, budget)?,
                        &inst_clos(&b2, x, metas, budget)?,
                        metas,
                        budget,
                    )?)
            }
            (
                Val::Sigma {
                    fst_ty: f1,
                    snd_ty: s1,
                    ..
                },
                Val::Sigma {
                    fst_ty: f2,
                    snd_ty: s2,
                    ..
                },
            ) => {
                let x = Val::rigid_var(Level(size));
                Ok(is_convertible(size, &f1, &f2, metas, budget)?
                    && is_convertible(
                        size + 1,
                        &inst_clos(&s1, x.clone(), metas, budget)?,
                        &inst_clos(&s2, x, metas, budget)?,
                        metas,
                        budget,
                    )?)
            }
            (Val::Lam { body: b1, .. }, Val::Lam { body: b2, .. }) => {
                let x = Val::rigid_var(Level(size));
                is_convertible(
                    size + 1,
                    &inst_clos(&b1, x.clone(), metas, budget)?,
                    &inst_clos(&b2, x, metas, budget)?,
                    metas,
                    budget,
                )
            }
            // Eta-conversion for functions.
            (Val::Lam { body, .. }, other) | (other, Val::Lam { body, .. }) => {
                let x = Val::rigid_var(Level(size));
                let lhs = inst_clos(&body, x.clone(), metas, budget)?;
                let rhs = apply(other, x, metas, budget)?;
                is_convertible(size + 1, &lhs, &rhs, metas, budget)
            }
            (Val::Pair(a1, b1), Val::Pair(a2, b2)) => Ok(is_convertible(size, &a1, &a2, metas, budget)?
                && is_convertible(size, &b1, &b2, metas, budget)?),
            (
                Val::Refined {
                    base: b1,
                    pred: p1,
                    ..
                },
                Val::Refined {
                    base: b2,
                    pred: p2,
                    ..
                },
            ) => {
                let x = Val::rigid_var(Level(size));
                Ok(is_convertible(size, &b1, &b2, metas, budget)?
                    && is_convertible(
                        size + 1,
                        &inst_clos(&p1, x.clone(), metas, budget)?,
                        &inst_clos(&p2, x, metas, budget)?,
                        metas,
                        budget,
                    )?)
            }
            (Val::Seq(xs), Val::Seq(ys)) => {
                if xs.len() != ys.len() {
                    Ok(false)
                } else {
                    let mut ok = true;
                    for (x, y) in xs.iter().zip(ys.iter()) {
                        if !is_convertible(size, x, y, metas, budget)? {
                            ok = false;
                            break;
                        }
                    }
                    Ok(ok)
                }
            }
            (Val::Record(xs), Val::Record(ys)) => {
                if xs.len() != ys.len() {
                    Ok(false)
                } else {
                    let mut ok = true;
                    for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                        if kx != ky || !is_convertible(size, vx, vy, metas, budget)? {
                            ok = false;
                            break;
                        }
                    }
                    Ok(ok)
                }
            }
            _ => Ok(false),
        }
    };
    budget.leave();
    res
}

fn is_convertible_neutral(
    size: usize,
    n1: &Neutral,
    n2: &Neutral,
    metas: &MetaTable,
    budget: &mut EvalBudget,
) -> Result<bool, NormError> {
    match (n1, n2) {
        (Neutral::Var(l1), Neutral::Var(l2)) => Ok(l1 == l2),
        (Neutral::App(h1, a1), Neutral::App(h2, a2)) => Ok(is_convertible_neutral(
            size, h1, h2, metas, budget,
        )? && is_convertible(
            size, a1, a2, metas, budget,
        )?),
        (Neutral::Fst(a), Neutral::Fst(b)) | (Neutral::Snd(a), Neutral::Snd(b)) => {
            is_convertible_neutral(size, a, b, metas, budget)
        }
        (Neutral::Proj(a, fa), Neutral::Proj(b, fb)) => {
            Ok(fa == fb && is_convertible_neutral(size, a, b, metas, budget)?)
        }
        (Neutral::Unary(op1, a), Neutral::Unary(op2, b)) => {
            Ok(op1 == op2 && is_convertible_neutral(size, a, b, metas, budget)?)
        }
        (Neutral::Binary(op1, l1, r1), Neutral::Binary(op2, l2, r2)) => Ok(op1 == op2
            && is_convertible(size, l1, l2, metas, budget)?
            && is_convertible(size, r1, r2, metas, budget)?),
        (Neutral::If(c1, t1, e1), Neutral::If(c2, t2, e2)) => Ok(is_convertible_neutral(
            size, c1, c2, metas, budget,
        )? && is_convertible(
            size, t1, t2, metas, budget,
        )? && is_convertible(
            size, e1, e2, metas, budget,
        )?),
        _ => Ok(false),
    }
}

/// First-order unification error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum UnifyError {
    Mismatch { lhs: String, rhs: String },
    OccursCheck(MetaId),
    UnknownMeta(MetaId),
    Norm(NormError),
}

impl From<NormError> for UnifyError {
    fn from(e: NormError) -> Self {
        Self::Norm(e)
    }
}

/// First-order unification over semantic values with occurs check and affine normalization.
pub fn unify(
    size: usize,
    v1: &Val,
    v2: &Val,
    metas: &mut MetaTable,
    budget: &mut EvalBudget,
) -> Result<(), UnifyError> {
    budget.enter()?;
    let a = metas.force(v1.clone());
    let b = metas.force(v2.clone());
    let res = match (a, b) {
        (Val::Meta(id), other) | (other, Val::Meta(id)) => metas.solve(id, other, budget),
        (l, r) => match affine_diff_const_budgeted(&l, &r, budget) {
            Err(e) => Err(e.into()),
            Ok(Some(0)) => Ok(()),
            Ok(_) => match (l, r) {
                (Val::Seq(xs), Val::Seq(ys)) if xs.len() == ys.len() => {
                    for (x, y) in xs.iter().zip(ys.iter()) {
                        unify(size, x, y, metas, budget)?;
                    }
                    Ok(())
                }
                (Val::Pair(a1, b1), Val::Pair(a2, b2)) => {
                    unify(size, &a1, &a2, metas, budget)?;
                    unify(size, &b1, &b2, metas, budget)
                }
                (Val::Record(xs), Val::Record(ys)) if xs.len() == ys.len() => {
                    let mut ok = Ok(());
                    for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                        if kx != ky {
                            ok = Err(UnifyError::Mismatch {
                                lhs: kx.clone(),
                                rhs: ky.clone(),
                            });
                            break;
                        }
                        if let Err(e) = unify(size, vx, vy, metas, budget) {
                            ok = Err(e);
                            break;
                        }
                    }
                    ok
                }
                (l, r) => {
                    if is_convertible(size, &l, &r, metas, budget)? {
                        Ok(())
                    } else {
                        Err(UnifyError::Mismatch {
                            lhs: format_val(&l),
                            rhs: format_val(&r),
                        })
                    }
                }
            },
        },
    };
    budget.leave();
    res
}

/// Concise human-readable formatting for semantic values in diagnostics.
pub fn format_val(val: &Val) -> String {
    match val {
        Val::Int(n) => n.to_string(),
        Val::Bool(b) => b.to_string(),
        Val::Sym(s) => format!("\"{s}\""),
        Val::Seq(xs) => {
            let parts: Vec<String> = xs.iter().map(format_val).collect();
            format!("[{}]", parts.join(", "))
        }
        Val::Record(fs) => {
            let parts: Vec<String> = fs.iter().map(|(k, v)| format!("{k}: {}", format_val(v))).collect();
            format!("{{ {} }}", parts.join(", "))
        }
        Val::Pair(a, b) => format!("({}, {})", format_val(a), format_val(b)),
        Val::Meta(id) => format!("?{}", id.0),
        Val::Sort(Universe::Ty(u)) => format!("Type{u}"),
        Val::Sort(Universe::Index(s)) => format!("{s:?}"),
        Val::Neu(Neutral::Var(lvl)) => format!("${}", lvl.0),
        Val::Neu(Neutral::Binary(op, l, r)) => {
            let sym = match op {
                PureBinaryOp::Add => "+",
                PureBinaryOp::Sub => "-",
                PureBinaryOp::Mul => "*",
                PureBinaryOp::Eq => "==",
                PureBinaryOp::Ne => "!=",
                PureBinaryOp::Lt => "<",
                PureBinaryOp::Le => "<=",
                PureBinaryOp::Gt => ">",
                PureBinaryOp::Ge => ">=",
                PureBinaryOp::And => "&&",
                PureBinaryOp::Or => "||",
                PureBinaryOp::IndexAt => "[]",
            };
            format!("({} {sym} {})", format_val(l), format_val(r))
        }
        Val::Neu(n) => format!("{n:?}"),
        Val::Pi { name, .. } => format!("Π({}. ...)", name.as_deref().unwrap_or("_")),
        Val::Sigma { name, .. } => format!("Σ({}. ...)", name.as_deref().unwrap_or("_")),
        Val::Lam { name, .. } => format!("λ{}. ...", name.as_deref().unwrap_or("_")),
        Val::Refined { name, base, .. } => {
            format!("{{ {}: {} | ... }}", name.as_deref().unwrap_or("_"), format_val(base))
        }
    }
}

/// Surface syntax for the bidirectional dependent elaboration kernel.
#[derive(Clone, Debug)]
pub enum SurfTerm {
    Name(String),
    Let {
        name: Name,
        def_ty: Box<SurfTerm>,
        def: Box<SurfTerm>,
        body: Box<SurfTerm>,
    },
    Ann {
        tm: Box<SurfTerm>,
        ty: Box<SurfTerm>,
    },
    Sort(Universe),
    Pi {
        params: Vec<(Name, SurfTerm)>,
        body: Box<SurfTerm>,
    },
    Sigma {
        name: Name,
        fst_ty: Box<SurfTerm>,
        snd_ty: Box<SurfTerm>,
    },
    Lam {
        params: Vec<Name>,
        body: Box<SurfTerm>,
    },
    App {
        head: Box<SurfTerm>,
        args: Vec<SurfTerm>,
    },
    Pair {
        fst: Box<SurfTerm>,
        snd: Box<SurfTerm>,
    },
    Fst(Box<SurfTerm>),
    Snd(Box<SurfTerm>),
    Refined {
        name: Name,
        base: Box<SurfTerm>,
        pred: Box<SurfTerm>,
    },
    Int(i64),
    Bool(bool),
    Sym(String),
    Seq(Vec<SurfTerm>),
    Record(Vec<(String, SurfTerm)>),
    Proj {
        base: Box<SurfTerm>,
        field: String,
    },
    Unary {
        op: PureUnaryOp,
        arg: Box<SurfTerm>,
    },
    Binary {
        op: PureBinaryOp,
        lhs: Box<SurfTerm>,
        rhs: Box<SurfTerm>,
    },
    If {
        cond: Box<SurfTerm>,
        then_tm: Box<SurfTerm>,
        else_tm: Box<SurfTerm>,
    },
}

/// Error from bidirectional elaboration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElabError {
    UnboundName(String),
    AmbiguousLambda,
    TypeMismatch { expected: String, found: String },
    TooManyParams,
    UnexpectedArg,
    ExpectedSigma(String),
    RefinementViolated { pred: String },
    Norm(NormError),
    Unify(UnifyError),
}

impl From<NormError> for ElabError {
    fn from(e: NormError) -> Self {
        Self::Norm(e)
    }
}

impl From<UnifyError> for ElabError {
    fn from(e: UnifyError) -> Self {
        Self::Unify(e)
    }
}

// ── Scoped Rollback-DSU Equality Store ───────────────────────────────────────

/// Canonical scoped atom for symbolic expressions, pairing de Bruijn [`Level`] with its unique
/// binder generation id so popped/rebound levels never alias earlier scopes.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum CanonicalAtom {
    Var(Level, Option<u64>),
    Proj(Box<CanonicalAtom>, String),
    Fst(Box<CanonicalAtom>),
    Snd(Box<CanonicalAtom>),
    Unary(PureUnaryOp, Box<CanonicalAtom>),
    App(Box<CanonicalAtom>, Box<EqKey>),
    Binary(PureBinaryOp, Box<EqKey>, Box<EqKey>),
    If(Box<CanonicalAtom>, Box<EqKey>, Box<EqKey>),
}

/// Sorted product of symbolic factors (`m * k` and `k * m` share one monomial).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ScopedMonomial(Vec<CanonicalAtom>);

type ScopedAffineTerms = BTreeMap<ScopedMonomial, i64>;

/// Bounded affine linear combination over scoped atoms (`constant + sum_i coeff_i * monomial_i`).
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
struct ScopedAffine {
    constant: i64,
    terms: ScopedAffineTerms,
}

impl ScopedAffine {
    fn constant(c: i64) -> Self {
        Self {
            constant: c,
            terms: BTreeMap::new(),
        }
    }

    fn atom(atom: CanonicalAtom) -> Self {
        let mut terms = BTreeMap::new();
        terms.insert(ScopedMonomial(vec![atom]), 1);
        Self { constant: 0, terms }
    }

    fn add_assign(&mut self, other: &Self, sign: i64) -> Option<()> {
        let scaled_c = other.constant.checked_mul(sign)?;
        self.constant = self.constant.checked_add(scaled_c)?;
        for (k, &v) in &other.terms {
            let scaled = v.checked_mul(sign)?;
            let next = self.terms.get(k).copied().unwrap_or(0).checked_add(scaled)?;
            if next == 0 {
                self.terms.remove(k);
            } else {
                if !self.terms.contains_key(k) && self.terms.len() >= MAX_AFFINE_TERMS {
                    return None;
                }
                self.terms.insert(k.clone(), next);
            }
        }
        Some(())
    }

    fn mul(&self, other: &Self) -> Option<Self> {
        if self.terms.len() > 8 || other.terms.len() > 8 {
            return None;
        }
        let mut out = Self::constant(self.constant.checked_mul(other.constant)?);
        for (k, &v) in &other.terms {
            let scaled = v.checked_mul(self.constant)?;
            if scaled != 0 {
                let next = out.terms.get(k).copied().unwrap_or(0).checked_add(scaled)?;
                if next == 0 {
                    out.terms.remove(k);
                } else {
                    if !out.terms.contains_key(k) && out.terms.len() >= MAX_AFFINE_TERMS {
                        return None;
                    }
                    out.terms.insert(k.clone(), next);
                }
            }
        }
        for (k, &v) in &self.terms {
            let scaled = v.checked_mul(other.constant)?;
            if scaled != 0 {
                let next = out.terms.get(k).copied().unwrap_or(0).checked_add(scaled)?;
                if next == 0 {
                    out.terms.remove(k);
                } else {
                    if !out.terms.contains_key(k) && out.terms.len() >= MAX_AFFINE_TERMS {
                        return None;
                    }
                    out.terms.insert(k.clone(), next);
                }
            }
        }
        for (kl, &vl) in &self.terms {
            for (kr, &vr) in &other.terms {
                let mut factors = Vec::with_capacity(kl.0.len() + kr.0.len());
                factors.extend(kl.0.iter().cloned());
                factors.extend(kr.0.iter().cloned());
                if factors.len() > MAX_MONOMIAL_DEGREE {
                    return None;
                }
                factors.sort();
                let key = ScopedMonomial(factors);
                let prod = vl.checked_mul(vr)?;
                let next = out.terms.get(&key).copied().unwrap_or(0).checked_add(prod)?;
                if next == 0 {
                    out.terms.remove(&key);
                } else {
                    if !out.terms.contains_key(&key) && out.terms.len() >= MAX_AFFINE_TERMS {
                        return None;
                    }
                    out.terms.insert(key, next);
                }
            }
        }
        Some(out)
    }
}

/// Canonical equality key stored in the rollback DSU.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
enum EqKey {
    Int(i64),
    Bool(bool),
    Sym(String),
    Sort(Universe),
    Meta(MetaId),
    Affine(ScopedAffine),
    Seq(Vec<EqKey>),
    Pair(Box<EqKey>, Box<EqKey>),
    Record(Vec<(String, EqKey)>),
    Neutral(CanonicalAtom),
    Quoted(CoreTerm),
}

impl EqKey {
    /// Returns `true` iff two distinct values of this form are mathematically provably unequal.
    fn is_ground(&self) -> bool {
        match self {
            Self::Int(_) | Self::Bool(_) | Self::Sym(_) | Self::Sort(_) => true,
            Self::Seq(xs) => xs.iter().all(Self::is_ground),
            Self::Pair(a, b) => a.is_ground() && b.is_ground(),
            Self::Record(fs) => fs.iter().all(|(_, v)| v.is_ground()),
            Self::Meta(_) | Self::Affine(_) | Self::Neutral(_) | Self::Quoted(_) => false,
        }
    }
}

fn canonicalize_neutral_atom(
    neu: &Neutral,
    size: usize,
    metas: &MetaTable,
    binder_lookup: &impl Fn(Level) -> Option<u64>,
    budget: &mut EvalBudget,
) -> Result<CanonicalAtom, NormError> {
    budget.enter()?;
    let res = match neu {
        Neutral::Var(lvl) => Ok(CanonicalAtom::Var(*lvl, binder_lookup(*lvl))),
        Neutral::Proj(base, field) => Ok(CanonicalAtom::Proj(
            Box::new(canonicalize_neutral_atom(base, size, metas, binder_lookup, budget)?),
            field.clone(),
        )),
        Neutral::Fst(base) => Ok(CanonicalAtom::Fst(Box::new(canonicalize_neutral_atom(
            base,
            size,
            metas,
            binder_lookup,
            budget,
        )?))),
        Neutral::Snd(base) => Ok(CanonicalAtom::Snd(Box::new(canonicalize_neutral_atom(
            base,
            size,
            metas,
            binder_lookup,
            budget,
        )?))),
        Neutral::Unary(op, arg) => Ok(CanonicalAtom::Unary(
            *op,
            Box::new(canonicalize_neutral_atom(arg, size, metas, binder_lookup, budget)?),
        )),
        Neutral::App(h, a) => Ok(CanonicalAtom::App(
            Box::new(canonicalize_neutral_atom(h, size, metas, binder_lookup, budget)?),
            Box::new(canonicalize_val(a, size, metas, binder_lookup, budget)?),
        )),
        Neutral::Binary(op, l, r) => Ok(CanonicalAtom::Binary(
            *op,
            Box::new(canonicalize_val(l, size, metas, binder_lookup, budget)?),
            Box::new(canonicalize_val(r, size, metas, binder_lookup, budget)?),
        )),
        Neutral::If(c, t, e) => Ok(CanonicalAtom::If(
            Box::new(canonicalize_neutral_atom(c, size, metas, binder_lookup, budget)?),
            Box::new(canonicalize_val(t, size, metas, binder_lookup, budget)?),
            Box::new(canonicalize_val(e, size, metas, binder_lookup, budget)?),
        )),
    };
    budget.leave();
    res
}

fn to_scoped_affine(
    val: &Val,
    size: usize,
    metas: &MetaTable,
    binder_lookup: &impl Fn(Level) -> Option<u64>,
    budget: &mut EvalBudget,
) -> Result<Option<ScopedAffine>, NormError> {
    budget.enter()?;
    let forced = metas.force(val.clone());
    let res = match &forced {
        Val::Int(n) => Ok(Some(ScopedAffine::constant(*n))),
        Val::Neu(Neutral::Binary(PureBinaryOp::Add, l, r)) => {
            match (
                to_scoped_affine(l, size, metas, binder_lookup, budget)?,
                to_scoped_affine(r, size, metas, binder_lookup, budget)?,
            ) {
                (Some(mut a), Some(b)) => Ok(a.add_assign(&b, 1).map(|()| a)),
                _ => Ok(None),
            }
        }
        Val::Neu(Neutral::Binary(PureBinaryOp::Sub, l, r)) => {
            match (
                to_scoped_affine(l, size, metas, binder_lookup, budget)?,
                to_scoped_affine(r, size, metas, binder_lookup, budget)?,
            ) {
                (Some(mut a), Some(b)) => Ok(a.add_assign(&b, -1).map(|()| a)),
                _ => Ok(None),
            }
        }
        Val::Neu(Neutral::Binary(PureBinaryOp::Mul, l, r)) => {
            match (
                to_scoped_affine(l, size, metas, binder_lookup, budget)?,
                to_scoped_affine(r, size, metas, binder_lookup, budget)?,
            ) {
                (Some(a), Some(b)) => Ok(a.mul(&b)),
                _ => Ok(None),
            }
        }
        Val::Neu(Neutral::Unary(PureUnaryOp::Neg, inner)) => {
            let inner_val = Val::Neu((**inner).clone());
            match to_scoped_affine(&inner_val, size, metas, binder_lookup, budget)? {
                Some(b) => {
                    let mut a = ScopedAffine::constant(0);
                    Ok(a.add_assign(&b, -1).map(|()| a))
                }
                None => Ok(None),
            }
        }
        Val::Neu(neu) => {
            let atom = canonicalize_neutral_atom(neu, size, metas, binder_lookup, budget)?;
            Ok(Some(ScopedAffine::atom(atom)))
        }
        _ => Ok(None),
    };
    budget.leave();
    res
}

fn canonicalize_val(
    val: &Val,
    size: usize,
    metas: &MetaTable,
    binder_lookup: &impl Fn(Level) -> Option<u64>,
    budget: &mut EvalBudget,
) -> Result<EqKey, NormError> {
    budget.enter()?;
    let forced = metas.force(val.clone());
    let res = match &forced {
        Val::Int(n) => Ok(EqKey::Int(*n)),
        Val::Bool(b) => Ok(EqKey::Bool(*b)),
        Val::Sym(s) => Ok(EqKey::Sym(s.clone())),
        Val::Sort(u) => Ok(EqKey::Sort(u.clone())),
        Val::Meta(id) => Ok(EqKey::Meta(*id)),
        Val::Neu(neu) => {
            if let Some(af) = to_scoped_affine(&forced, size, metas, binder_lookup, budget)? {
                if af.terms.is_empty() {
                    Ok(EqKey::Int(af.constant))
                } else {
                    Ok(EqKey::Affine(af))
                }
            } else {
                Ok(EqKey::Neutral(canonicalize_neutral_atom(
                    neu,
                    size,
                    metas,
                    binder_lookup,
                    budget,
                )?))
            }
        }
        Val::Seq(xs) => {
            let mut out = Vec::with_capacity(xs.len());
            for x in xs {
                out.push(canonicalize_val(x, size, metas, binder_lookup, budget)?);
            }
            Ok(EqKey::Seq(out))
        }
        Val::Pair(a, b) => Ok(EqKey::Pair(
            Box::new(canonicalize_val(a, size, metas, binder_lookup, budget)?),
            Box::new(canonicalize_val(b, size, metas, binder_lookup, budget)?),
        )),
        Val::Record(fs) => {
            let mut out = Vec::with_capacity(fs.len());
            for (k, v) in fs {
                out.push((k.clone(), canonicalize_val(v, size, metas, binder_lookup, budget)?));
            }
            Ok(EqKey::Record(out))
        }
        Val::Pi { .. } | Val::Lam { .. } | Val::Sigma { .. } | Val::Refined { .. } => {
            Ok(EqKey::Quoted(quote(size, &forced, metas, budget)?))
        }
    };
    budget.leave();
    res
}

fn val_contains_meta(val: &Val, budget: &mut EvalBudget) -> Result<bool, NormError> {
    budget.enter()?;
    let res = match val {
        Val::Meta(_) => Ok(true),
        Val::Neu(neu) => neutral_contains_meta(neu, budget),
        Val::Sort(_) | Val::Int(_) | Val::Bool(_) | Val::Sym(_) => Ok(false),
        Val::Pair(a, b) => Ok(val_contains_meta(a, budget)? || val_contains_meta(b, budget)?),
        Val::Seq(xs) => {
            let mut found = false;
            for x in xs {
                if val_contains_meta(x, budget)? {
                    found = true;
                    break;
                }
            }
            Ok(found)
        }
        Val::Record(fs) => {
            let mut found = false;
            for (_, v) in fs {
                if val_contains_meta(v, budget)? {
                    found = true;
                    break;
                }
            }
            Ok(found)
        }
        Val::Pi { param_ty, body_ty, .. } => {
            if val_contains_meta(param_ty, budget)? {
                Ok(true)
            } else {
                clos_contains_meta(body_ty, budget)
            }
        }
        Val::Sigma { fst_ty, snd_ty, .. } => {
            if val_contains_meta(fst_ty, budget)? {
                Ok(true)
            } else {
                clos_contains_meta(snd_ty, budget)
            }
        }
        Val::Refined { base, pred, .. } => {
            if val_contains_meta(base, budget)? {
                Ok(true)
            } else {
                clos_contains_meta(pred, budget)
            }
        }
        Val::Lam { body, .. } => clos_contains_meta(body, budget),
    };
    budget.leave();
    res
}

fn clos_contains_meta(clos: &Clos, budget: &mut EvalBudget) -> Result<bool, NormError> {
    if env_contains_meta(&clos.env, budget)? {
        return Ok(true);
    }
    core_term_contains_meta(&clos.body, budget)
}

fn core_term_contains_meta(tm: &CoreTerm, budget: &mut EvalBudget) -> Result<bool, NormError> {
    budget.enter()?;
    let res = match tm {
        CoreTerm::Meta(_) => Ok(true),
        CoreTerm::Var(_)
        | CoreTerm::Sort(_)
        | CoreTerm::IntLit(_)
        | CoreTerm::BoolLit(_)
        | CoreTerm::SymLit(_) => Ok(false),
        CoreTerm::Let {
            def_ty, def, body, ..
        } => Ok(core_term_contains_meta(def_ty, budget)?
            || core_term_contains_meta(def, budget)?
            || core_term_contains_meta(body, budget)?),
        CoreTerm::Ann { tm, ty } => {
            Ok(core_term_contains_meta(tm, budget)? || core_term_contains_meta(ty, budget)?)
        }
        CoreTerm::Pi {
            param_ty, body_ty, ..
        } => Ok(core_term_contains_meta(param_ty, budget)?
            || core_term_contains_meta(body_ty, budget)?),
        CoreTerm::Lam { body, .. }
        | CoreTerm::Fst(body)
        | CoreTerm::Snd(body)
        | CoreTerm::Proj { base: body, .. }
        | CoreTerm::Unary { arg: body, .. } => core_term_contains_meta(body, budget),
        CoreTerm::App { head, arg } => {
            Ok(core_term_contains_meta(head, budget)? || core_term_contains_meta(arg, budget)?)
        }
        CoreTerm::Sigma { fst_ty, snd_ty, .. } => {
            Ok(core_term_contains_meta(fst_ty, budget)? || core_term_contains_meta(snd_ty, budget)?)
        }
        CoreTerm::Pair { fst, snd } => {
            Ok(core_term_contains_meta(fst, budget)? || core_term_contains_meta(snd, budget)?)
        }
        CoreTerm::Refined { base, pred, .. } => {
            Ok(core_term_contains_meta(base, budget)? || core_term_contains_meta(pred, budget)?)
        }
        CoreTerm::SeqLit(xs) => {
            let mut found = false;
            for x in xs {
                if core_term_contains_meta(x, budget)? {
                    found = true;
                    break;
                }
            }
            Ok(found)
        }
        CoreTerm::RecordLit(fs) => {
            let mut found = false;
            for (_, v) in fs {
                if core_term_contains_meta(v, budget)? {
                    found = true;
                    break;
                }
            }
            Ok(found)
        }
        CoreTerm::Binary { lhs, rhs, .. } => {
            Ok(core_term_contains_meta(lhs, budget)? || core_term_contains_meta(rhs, budget)?)
        }
        CoreTerm::If {
            cond,
            then_tm,
            else_tm,
        } => Ok(core_term_contains_meta(cond, budget)?
            || core_term_contains_meta(then_tm, budget)?
            || core_term_contains_meta(else_tm, budget)?),
    };
    budget.leave();
    res
}

fn env_contains_meta(env: &[Val], budget: &mut EvalBudget) -> Result<bool, NormError> {
    for v in env {
        if val_contains_meta(v, budget)? {
            return Ok(true);
        }
    }
    Ok(false)
}

fn neutral_contains_meta(neu: &Neutral, budget: &mut EvalBudget) -> Result<bool, NormError> {
    match neu {
        Neutral::Var(_) => Ok(false),
        Neutral::App(h, a) => {
            Ok(neutral_contains_meta(h, budget)? || val_contains_meta(a, budget)?)
        }
        Neutral::Fst(n) | Neutral::Snd(n) | Neutral::Proj(n, _) | Neutral::Unary(_, n) => {
            neutral_contains_meta(n, budget)
        }
        Neutral::Binary(_, l, r) => {
            Ok(val_contains_meta(l, budget)? || val_contains_meta(r, budget)?)
        }
        Neutral::If(c, t, e) => Ok(neutral_contains_meta(c, budget)?
            || val_contains_meta(t, budget)?
            || val_contains_meta(e, budget)?),
    }
}

fn collect_val_var_gens(
    val: &Val,
    binder_ids: &[u64],
    out: &mut Vec<(Level, Option<u64>)>,
    budget: &mut EvalBudget,
) -> Result<(), NormError> {
    budget.enter()?;
    let res = match val {
        Val::Neu(neu) => collect_neutral_var_gens(neu, binder_ids, out, budget),
        Val::Pair(a, b) => {
            collect_val_var_gens(a, binder_ids, out, budget)?;
            collect_val_var_gens(b, binder_ids, out, budget)
        }
        Val::Seq(xs) => {
            for x in xs {
                collect_val_var_gens(x, binder_ids, out, budget)?;
            }
            Ok(())
        }
        Val::Record(fs) => {
            for (_, v) in fs {
                collect_val_var_gens(v, binder_ids, out, budget)?;
            }
            Ok(())
        }
        _ => Ok(()),
    };
    budget.leave();
    res
}

fn collect_neutral_var_gens(
    neu: &Neutral,
    binder_ids: &[u64],
    out: &mut Vec<(Level, Option<u64>)>,
    budget: &mut EvalBudget,
) -> Result<(), NormError> {
    match neu {
        Neutral::Var(lvl) => {
            if !out.iter().any(|(l, _)| l == lvl) {
                out.push((*lvl, binder_ids.get(lvl.0).copied()));
            }
            Ok(())
        }
        Neutral::App(h, a) => {
            collect_neutral_var_gens(h, binder_ids, out, budget)?;
            collect_val_var_gens(a, binder_ids, out, budget)
        }
        Neutral::Fst(n) | Neutral::Snd(n) | Neutral::Proj(n, _) | Neutral::Unary(_, n) => {
            collect_neutral_var_gens(n, binder_ids, out, budget)
        }
        Neutral::Binary(_, l, r) => {
            collect_val_var_gens(l, binder_ids, out, budget)?;
            collect_val_var_gens(r, binder_ids, out, budget)
        }
        Neutral::If(c, t, e) => {
            collect_neutral_var_gens(c, binder_ids, out, budget)?;
            collect_val_var_gens(t, binder_ids, out, budget)?;
            collect_val_var_gens(e, binder_ids, out, budget)
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct EqStoreCheckpoint {
    dsu: DsuCheckpoint,
    node_count: usize,
    ground_undo_len: usize,
    affine_base_undo_len: usize,
    diseq_len: usize,
}

/// Scoped transitive equality store backed by [`RollbackDsu`] with ground-value and affine-offset
/// contradiction guards so contradictory assumptions are never promoted.
#[derive(Clone, Debug, Default)]
struct EqStore {
    dsu: RollbackDsu,
    key_to_id: FxHashMap<EqKey, usize>,
    id_to_key: Vec<EqKey>,
    /// Ground representative for each DSU root (if the equivalence class contains a ground value).
    root_ground: Vec<Option<EqKey>>,
    /// Undo log for `root_ground` updates when merging a ground root into a non-ground root.
    ground_undo: Vec<(usize, Option<EqKey>)>,
    /// Interned affine keys grouped by their symbolic `terms` (ignoring `constant`), used to detect
    /// provable offset disequalities such as `k` vs `k + 1`.
    affine_bases: FxHashMap<ScopedAffineTerms, Vec<(usize, i64)>>,
    /// LIFO log of `affine_bases` insertions for exact rollback.
    affine_base_undo: Vec<ScopedAffineTerms>,
    /// Pairs of interned nodes known to be provably unequal (same affine terms, distinct constant).
    diseq_pairs: Vec<(usize, usize)>,
}

impl EqStore {
    fn new() -> Self {
        Self::default()
    }

    fn checkpoint(&mut self) -> EqStoreCheckpoint {
        EqStoreCheckpoint {
            dsu: self.dsu.checkpoint(),
            node_count: self.id_to_key.len(),
            ground_undo_len: self.ground_undo.len(),
            affine_base_undo_len: self.affine_base_undo.len(),
            diseq_len: self.diseq_pairs.len(),
        }
    }

    fn validate_checkpoint(&self, cp: EqStoreCheckpoint) -> Result<(), DsuRollbackError> {
        self.dsu.validate_checkpoint(cp.dsu)?;
        if cp.node_count > self.id_to_key.len()
            || cp.ground_undo_len > self.ground_undo.len()
            || cp.affine_base_undo_len > self.affine_base_undo.len()
            || cp.diseq_len > self.diseq_pairs.len()
        {
            return Err(DsuRollbackError::StaleCheckpoint { checkpoint_id: 0 });
        }
        Ok(())
    }

    fn rollback(&mut self, cp: EqStoreCheckpoint) {
        self.dsu.rollback(cp.dsu);
        while self.ground_undo.len() > cp.ground_undo_len {
            let (root, prev) = self.ground_undo.pop().expect("ground_undo_len checked");
            self.root_ground[root] = prev;
        }
        self.root_ground.truncate(cp.node_count);
        while self.id_to_key.len() > cp.node_count {
            let key = self.id_to_key.pop().expect("node_count checked");
            self.key_to_id.remove(&key);
        }
        while self.affine_base_undo.len() > cp.affine_base_undo_len {
            let base = self
                .affine_base_undo
                .pop()
                .expect("affine_base_undo_len checked");
            if let Some(list) = self.affine_bases.get_mut(&base) {
                list.pop();
                if list.is_empty() {
                    self.affine_bases.remove(&base);
                }
            }
        }
        self.diseq_pairs.truncate(cp.diseq_len);
    }

    #[inline]
    fn discard_checkpoint(&mut self, cp: EqStoreCheckpoint) {
        self.dsu.discard_checkpoint(cp.dsu);
    }

    fn intern(&mut self, key: EqKey) -> usize {
        if let Some(&id) = self.key_to_id.get(&key) {
            return id;
        }
        let id = self.dsu.make_set();
        let ground = key.is_ground().then(|| key.clone());
        self.root_ground.push(ground);
        if let EqKey::Affine(ref af) = key {
            let entry = self.affine_bases.entry(af.terms.clone()).or_default();
            for &(other_id, other_c) in entry.iter() {
                if other_c != af.constant {
                    self.diseq_pairs.push((other_id, id));
                }
            }
            entry.push((id, af.constant));
            self.affine_base_undo.push(af.terms.clone());
        }
        self.key_to_id.insert(key.clone(), id);
        self.id_to_key.push(key);
        id
    }

    /// Record `k1 == k2` if consistent with existing ground and affine-offset constraints.
    ///
    /// Returns `false` (and rolls back any temporary interned nodes) if merging `k1` and `k2`
    /// would equate two provably distinct values (e.g. `2 == 3`, `k == k + 1`, or a transitive
    /// contradiction `a == 2 && a == b && b == 3`).
    fn assume_eq_keys(&mut self, k1: EqKey, k2: EqKey) -> bool {
        if k1 == k2 {
            return true;
        }
        if k1.is_ground() && k2.is_ground() {
            return false;
        }
        if let (EqKey::Affine(a1), EqKey::Affine(a2)) = (&k1, &k2)
            && a1.terms == a2.terms
            && a1.constant != a2.constant
        {
            return false;
        }

        let inner_cp = self.checkpoint();
        let id1 = self.intern(k1);
        let id2 = self.intern(k2);
        let r1 = self.dsu.find(id1);
        let r2 = self.dsu.find(id2);
        if r1 == r2 {
            self.discard_checkpoint(inner_cp);
            return true;
        }

        // Guard 1: distinct ground representatives cannot be merged.
        if let (Some(g1), Some(g2)) = (&self.root_ground[r1], &self.root_ground[r2])
            && g1 != g2
        {
            self.rollback(inner_cp);
            self.discard_checkpoint(inner_cp);
            return false;
        }

        // Guard 2: merging cannot connect any provably distinct affine-offset pair.
        for &(u, v) in &self.diseq_pairs {
            let ru = self.dsu.find(u);
            let rv = self.dsu.find(v);
            if (ru == r1 && rv == r2) || (ru == r2 && rv == r1) {
                self.rollback(inner_cp);
                self.discard_checkpoint(inner_cp);
                return false;
            }
        }

        if let Some((new_root, merged_child)) = self.dsu.union_with_roots(r1, r2)
            && self.root_ground[new_root].is_none()
            && let Some(g) = self.root_ground[merged_child].clone()
        {
            self.ground_undo.push((new_root, None));
            self.root_ground[new_root] = Some(g);
        }
        self.discard_checkpoint(inner_cp);
        true
    }

    fn query_eq_keys(
        &self,
        k1: &EqKey,
        k2: &EqKey,
        budget: &mut EvalBudget,
    ) -> Result<Option<bool>, NormError> {
        if k1 == k2 {
            return Ok(Some(true));
        }
        if k1.is_ground() && k2.is_ground() {
            return Ok(Some(false));
        }
        if let (EqKey::Affine(a1), EqKey::Affine(a2)) = (k1, k2)
            && a1.terms == a2.terms
            && a1.constant != a2.constant
        {
            return Ok(Some(false));
        }

        let r1 = self
            .key_to_id
            .get(k1)
            .copied()
            .map(|id| self.dsu.find_budgeted(id, budget))
            .transpose()?;
        let r2 = self
            .key_to_id
            .get(k2)
            .copied()
            .map(|id| self.dsu.find_budgeted(id, budget))
            .transpose()?;

        if let (Some(ra), Some(rb)) = (r1, r2)
            && ra == rb
        {
            return Ok(Some(true));
        }

        // Ground representative comparison (handles transitive `a == 2, b == 3 => a != b`).
        let g1 = r1
            .and_then(|r| self.root_ground[r].as_ref())
            .or_else(|| k1.is_ground().then_some(k1));
        let g2 = r2
            .and_then(|r| self.root_ground[r].as_ref())
            .or_else(|| k2.is_ground().then_some(k2));
        if let (Some(gv1), Some(gv2)) = (g1, g2) {
            return Ok(Some(gv1 == gv2));
        }

        // Affine-offset disequality when one side's class contains a sibling offset expression
        // (e.g. `a == k`, queried against `k + 1`).
        if let (Some(ra), EqKey::Affine(af2)) = (r1, k2)
            && let Some(siblings) = self.affine_bases.get(&af2.terms)
        {
            for &(other_id, other_c) in siblings {
                if other_c != af2.constant && self.dsu.find_budgeted(other_id, budget)? == ra {
                    return Ok(Some(false));
                }
            }
        }
        if let (Some(rb), EqKey::Affine(af1)) = (r2, k1)
            && let Some(siblings) = self.affine_bases.get(&af1.terms)
        {
            for &(other_id, other_c) in siblings {
                if other_c != af1.constant && self.dsu.find_budgeted(other_id, budget)? == rb {
                    return Ok(Some(false));
                }
            }
        }

        // Transitive affine-offset disequality across two classes (e.g. `a == k`, `b == k + 1`).
        if let (Some(ra), Some(rb)) = (r1, r2) {
            for &(u, v) in &self.diseq_pairs {
                let ru = self.dsu.find_budgeted(u, budget)?;
                let rv = self.dsu.find_budgeted(v, budget)?;
                if (ru == ra && rv == rb) || (ru == rb && rv == ra) {
                    return Ok(Some(false));
                }
            }
        }

        Ok(None)
    }

    /// Look up a single scoped atom's canonical DSU representative if it is known to equal a
    /// ground integer or another affine expression in `self`.
    fn canonical_atom_rep(
        &self,
        atom: &CanonicalAtom,
        budget: &mut EvalBudget,
    ) -> Result<Option<ScopedAffine>, NormError> {
        let key = EqKey::Affine(ScopedAffine::atom(atom.clone()));
        let Some(&id) = self.key_to_id.get(&key) else {
            return Ok(None);
        };
        let root = self.dsu.find_budgeted(id, budget)?;
        if let Some(EqKey::Int(n)) = &self.root_ground[root] {
            return Ok(Some(ScopedAffine::constant(*n)));
        }
        match &self.id_to_key[root] {
            EqKey::Int(n) => Ok(Some(ScopedAffine::constant(*n))),
            EqKey::Affine(af) => {
                if af.terms.keys().any(|m| m.0.contains(atom)) {
                    Ok(None)
                } else {
                    Ok(Some(af.clone()))
                }
            }
            _ => Ok(None),
        }
    }

    /// Substitute canonical DSU representatives into an `EqKey::Affine` (up to 2 bounded passes)
    /// so congruence across affine operations (`where a == b` => `a + 1 == b + 1`, `m * a == b * m`)
    /// is normalized without mutating the DSU.
    fn substitute_eq_key(
        &self,
        key: &EqKey,
        budget: &mut EvalBudget,
    ) -> Result<Option<EqKey>, NormError> {
        let EqKey::Affine(start) = key else {
            return Ok(None);
        };
        let mut cur = start.clone();
        let mut any_changed = false;
        for _ in 0..2 {
            let mut next = ScopedAffine::constant(cur.constant);
            let mut pass_changed = false;
            for (mon, &coeff) in &cur.terms {
                budget.tick()?;
                let mut term_af = ScopedAffine::constant(coeff);
                for atom in &mon.0 {
                    budget.tick()?;
                    if let Some(rep) = self.canonical_atom_rep(atom, budget)? {
                        pass_changed = true;
                        let Some(prod) = term_af.mul(&rep) else {
                            return Ok(None);
                        };
                        term_af = prod;
                    } else {
                        let Some(prod) = term_af.mul(&ScopedAffine::atom(atom.clone())) else {
                            return Ok(None);
                        };
                        term_af = prod;
                    }
                }
                if next.add_assign(&term_af, 1).is_none() {
                    return Ok(None);
                }
            }
            if !pass_changed {
                break;
            }
            any_changed = true;
            cur = next;
        }
        if !any_changed {
            return Ok(None);
        }
        if cur.terms.is_empty() {
            Ok(Some(EqKey::Int(cur.constant)))
        } else {
            Ok(Some(EqKey::Affine(cur)))
        }
    }
}

/// Recorded scoped equality assumption retained on a rollback trail for exact meta-invalidation
/// rebuilds. Non-meta facts store pre-canonicalized [`EqKey`]s; meta-bearing facts retain their
/// raw [`Val`]s plus captured binder generations.
#[derive(Clone, Debug)]
enum RecordedFact {
    Keys(EqKey, EqKey),
    WithMeta {
        lhs: Val,
        rhs: Val,
        env_size: usize,
        var_gens: Vec<(Level, Option<u64>)>,
    },
}

static NEXT_ELAB_CTX_ID: AtomicU64 = AtomicU64::new(1);

/// Opaque snapshot marker for O(1) checkpointing and O(delta) rollback of [`ElabCtx`].
///
/// Tracks context ownership, live checkpoint identity, and `eq_store_epoch` so:
/// - Foreign and stale checkpoints are rejected without mutating state.
/// - Rolling back across an intermediate [`EqStore`] meta rebuild safely rebuilds from the
///   truncated `fact_trail` rather than applying stale offsets onto a replaced store.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElabCheckpoint {
    ctx_id: u64,
    cp_id: u64,
    env_len: usize,
    meta_cp: MetaCheckpoint,
    eq_cp: EqStoreCheckpoint,
    eq_epoch: u64,
    fact_trail_len: usize,
    meta_fact_count: usize,
    eq_was_synced: bool,
}

#[cfg(test)]
mod rollback_tests;

/// Bidirectional elaboration context mirroring `elab-dependent`'s unzipped environments.
#[derive(Debug)]
pub struct ElabCtx {
    pub names: Vec<Name>,
    pub ty_env: Vec<Val>,
    pub tm_env: Env,
    pub metas: MetaTable,
    pub limits: EvalLimits,
    ctx_id: u64,
    next_cp_id: u64,
    live_checkpoints: Vec<ElabCheckpoint>,
    binder_ids: Vec<u64>,
    next_binder_id: u64,
    eq_store: EqStore,
    eq_store_epoch: u64,
    eq_store_dirty: bool,
    fact_trail: Vec<RecordedFact>,
    meta_fact_count: usize,
    eq_meta_stamp: (u64, u64),
}

impl Default for ElabCtx {
    fn default() -> Self {
        Self::new(EvalLimits::default())
    }
}

impl Clone for ElabCtx {
    fn clone(&self) -> Self {
        let metas = self.metas.clone();
        let eq_meta_stamp = if !self.eq_store_dirty && self.eq_meta_stamp == self.metas.stamp() {
            metas.stamp()
        } else {
            (0, 0)
        };
        Self {
            names: self.names.clone(),
            ty_env: self.ty_env.clone(),
            tm_env: self.tm_env.clone(),
            metas,
            limits: self.limits,
            ctx_id: NEXT_ELAB_CTX_ID.fetch_add(1, Ordering::Relaxed),
            next_cp_id: 1,
            live_checkpoints: Vec::new(),
            binder_ids: self.binder_ids.clone(),
            next_binder_id: self.next_binder_id,
            eq_store: self.eq_store.clone(),
            eq_store_epoch: self.eq_store_epoch,
            eq_store_dirty: self.eq_store_dirty,
            fact_trail: self.fact_trail.clone(),
            meta_fact_count: self.meta_fact_count,
            eq_meta_stamp,
        }
    }
}

impl ElabCtx {
    pub fn new(limits: EvalLimits) -> Self {
        let metas = MetaTable::new();
        let eq_meta_stamp = metas.stamp();
        Self {
            names: Vec::new(),
            ty_env: Vec::new(),
            tm_env: Vec::new(),
            metas,
            limits,
            ctx_id: NEXT_ELAB_CTX_ID.fetch_add(1, Ordering::Relaxed),
            next_cp_id: 1,
            live_checkpoints: Vec::new(),
            binder_ids: Vec::new(),
            next_binder_id: 1,
            eq_store: EqStore::new(),
            eq_store_epoch: 0,
            eq_store_dirty: false,
            fact_trail: Vec::new(),
            meta_fact_count: 0,
            eq_meta_stamp,
        }
    }

    pub fn size(&self) -> usize {
        self.tm_env.len()
    }

    pub fn push_param(&mut self, name: Name, ty: Val) -> Val {
        let var = Val::rigid_var(Level(self.size()));
        let binder_id = self.next_binder_id;
        self.next_binder_id += 1;
        self.names.push(name);
        self.ty_env.push(ty);
        self.tm_env.push(var.clone());
        self.binder_ids.push(binder_id);
        var
    }

    pub fn push_def(&mut self, name: Name, ty: Val, val: Val) {
        let binder_id = self.next_binder_id;
        self.next_binder_id += 1;
        self.names.push(name);
        self.ty_env.push(ty);
        self.tm_env.push(val);
        self.binder_ids.push(binder_id);
    }

    pub fn pop(&mut self) {
        self.names.pop();
        self.ty_env.pop();
        self.tm_env.pop();
        self.binder_ids.pop();
    }

    /// Capture an O(1) checkpoint of binders, metavariables, and the rollback-DSU equality store.
    pub fn checkpoint(&mut self) -> ElabCheckpoint {
        let cp_id = self.next_cp_id;
        self.next_cp_id += 1;
        let cp = ElabCheckpoint {
            ctx_id: self.ctx_id,
            cp_id,
            env_len: self.tm_env.len(),
            meta_cp: self.metas.checkpoint(),
            eq_cp: self.eq_store.checkpoint(),
            eq_epoch: self.eq_store_epoch,
            fact_trail_len: self.fact_trail.len(),
            meta_fact_count: self.meta_fact_count,
            eq_was_synced: !self.eq_store_dirty
                && (self.meta_fact_count == 0 || self.metas.stamp() == self.eq_meta_stamp),
        };
        self.live_checkpoints.push(cp);
        cp
    }

    /// Fallible rollback of binders, metavariables, and assumed equality classes to `cp`.
    ///
    /// Validates ownership and checkpoint liveness before any mutation. If an [`EqStore`] meta
    /// rebuild replaced the store since `cp` was captured, safely rebuilds from the truncated
    /// `fact_trail` rather than applying stale offsets onto the replaced store.
    pub fn try_rollback(&mut self, cp: ElabCheckpoint) -> Result<(), RollbackError> {
        if cp.ctx_id != self.ctx_id {
            return Err(RollbackError::ForeignCheckpoint {
                kind: "ElabCtx",
                expected_owner: self.ctx_id,
                actual_owner: cp.ctx_id,
            });
        }
        let idx = match self.live_checkpoints.last() {
            Some(last) if last.cp_id == cp.cp_id => self.live_checkpoints.len() - 1,
            _ => self
                .live_checkpoints
                .binary_search_by_key(&cp.cp_id, |entry| entry.cp_id)
                .map_err(|_| RollbackError::StaleCheckpoint {
                    kind: "ElabCtx",
                    checkpoint_id: cp.cp_id,
                })?,
        };
        let live = self.live_checkpoints[idx];
        if live != cp
            || cp.env_len > self.tm_env.len()
            || cp.fact_trail_len > self.fact_trail.len()
            || cp.meta_fact_count > self.meta_fact_count
        {
            return Err(RollbackError::StaleCheckpoint {
                kind: "ElabCtx",
                checkpoint_id: cp.cp_id,
            });
        }
        // Validate subordinate checkpoints before mutating any field so failed rollbacks are atomic.
        self.metas.validate_checkpoint(cp.meta_cp)?;
        let can_fast_rollback_eq = cp.eq_epoch == self.eq_store_epoch && !self.eq_store_dirty;
        if can_fast_rollback_eq && self.eq_store.validate_checkpoint(cp.eq_cp).is_err() {
            return Err(RollbackError::StaleCheckpoint {
                kind: "ElabCtx",
                checkpoint_id: cp.cp_id,
            });
        }

        self.names.truncate(cp.env_len);
        self.ty_env.truncate(cp.env_len);
        self.tm_env.truncate(cp.env_len);
        self.binder_ids.truncate(cp.env_len);
        self.metas.rollback(cp.meta_cp);
        self.fact_trail.truncate(cp.fact_trail_len);
        self.meta_fact_count = cp.meta_fact_count;

        if can_fast_rollback_eq {
            self.eq_store.rollback(cp.eq_cp);
            self.eq_meta_stamp = if cp.eq_was_synced {
                self.metas.stamp()
            } else {
                (0, 0)
            };
        } else {
            self.rebuild_eq_store_after_rollback();
        }

        self.live_checkpoints.truncate(idx + 1);
        Ok(())
    }

    /// Roll back binders, metavariables, and assumed equality classes to `cp`.
    ///
    /// Monotonic `next_binder_id` is intentionally never rewound so binders created in sibling
    /// scopes always receive distinct identities. Panics on foreign or stale checkpoints.
    pub fn rollback(&mut self, cp: ElabCheckpoint) {
        self.try_rollback(cp)
            .unwrap_or_else(|err| panic!("invalid ElabCtx rollback checkpoint: {err}"));
    }

    #[inline]
    fn discard_checkpoint(&mut self, cp: ElabCheckpoint) {
        if self.live_checkpoints.last().copied() == Some(cp) {
            self.live_checkpoints.pop();
            self.metas.discard_checkpoint(cp.meta_cp);
            if cp.eq_epoch == self.eq_store_epoch {
                self.eq_store.discard_checkpoint(cp.eq_cp);
            }
        }
    }

    /// Execute `f` inside a scoped checkpoint and unconditionally roll back on exit.
    pub fn with_scope<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let cp = self.checkpoint();
        let out = f(self);
        self.rollback(cp);
        self.discard_checkpoint(cp);
        out
    }

    /// Run a speculative check/elaboration step: commit on `Ok`, roll back completely on `Err`.
    pub fn try_speculate<T, E>(&mut self, f: impl FnOnce(&mut Self) -> Result<T, E>) -> Result<T, E> {
        let cp = self.checkpoint();
        match f(self) {
            Ok(v) => {
                self.discard_checkpoint(cp);
                Ok(v)
            }
            Err(e) => {
                self.rollback(cp);
                self.discard_checkpoint(cp);
                Err(e)
            }
        }
    }

    /// Number of scoped equality facts currently active in this context.
    pub fn assumed_fact_count(&self) -> usize {
        self.fact_trail.len()
    }

    #[inline]
    fn eq_store_needs_rebuild(&self) -> bool {
        self.eq_store_dirty || (self.meta_fact_count > 0 && self.metas.stamp() != self.eq_meta_stamp)
    }

    fn rebuild_eq_store_after_rollback(&mut self) {
        self.eq_store_epoch = self.eq_store_epoch.wrapping_add(1);
        if self.fact_trail.is_empty() {
            self.eq_store = EqStore::new();
            self.eq_meta_stamp = self.metas.stamp();
            self.eq_store_dirty = false;
            return;
        }
        let mut budget = EvalBudget::new(self.limits);
        match self.rebuild_eq_store(&mut budget) {
            Ok(rebuilt) => {
                self.eq_store = rebuilt;
                self.eq_meta_stamp = self.metas.stamp();
                self.eq_store_dirty = false;
            }
            Err(_) => {
                // Keep `fact_trail` authoritative; subsequent queries/assumptions will rebuild
                // under their active budget rather than trusting a stale store.
                self.eq_store = EqStore::new();
                self.eq_meta_stamp = (0, 0);
                self.eq_store_dirty = true;
            }
        }
    }

    fn sync_eq_store_for_metas(&mut self) -> bool {
        if !self.eq_store_needs_rebuild() {
            return true;
        }
        if self.fact_trail.is_empty() {
            self.eq_store = EqStore::new();
            self.eq_store_epoch = self.eq_store_epoch.wrapping_add(1);
            self.eq_meta_stamp = self.metas.stamp();
            self.eq_store_dirty = false;
            return true;
        }
        let mut budget = EvalBudget::new(self.limits);
        match self.rebuild_eq_store(&mut budget) {
            Ok(rebuilt) => {
                self.eq_store = rebuilt;
                self.eq_store_epoch = self.eq_store_epoch.wrapping_add(1);
                self.eq_meta_stamp = self.metas.stamp();
                self.eq_store_dirty = false;
                true
            }
            Err(_) => false,
        }
    }

    fn rebuild_eq_store(&self, budget: &mut EvalBudget) -> Result<EqStore, NormError> {
        let mut store = EqStore::new();
        for fact in &self.fact_trail {
            match fact {
                RecordedFact::Keys(k1, k2) => {
                    budget.tick()?;
                    let _ = store.assume_eq_keys(k1.clone(), k2.clone());
                }
                RecordedFact::WithMeta {
                    lhs,
                    rhs,
                    env_size,
                    var_gens,
                } => {
                    let lookup = |lvl: Level| {
                        var_gens
                            .iter()
                            .find(|(l, _)| *l == lvl)
                            .map(|(_, g)| *g)
                            .unwrap_or_else(|| self.binder_ids.get(lvl.0).copied())
                    };
                    let k1 = canonicalize_val(lhs, *env_size, &self.metas, &lookup, budget)?;
                    let k2 = canonicalize_val(rhs, *env_size, &self.metas, &lookup, budget)?;
                    let _ = store.assume_eq_keys(k1, k2);
                }
            }
        }
        Ok(store)
    }

    /// Assume `lhs == rhs` in the current scope using the rollback DSU.
    ///
    /// Contradictory assumptions (direct or transitive, ground or affine-offset) and assumptions
    /// that exceed the normalization budget are soundly ignored rather than promoted.
    pub fn assume_eq(&mut self, lhs: Val, rhs: Val) {
        let _ = self.try_assume_eq(lhs, rhs);
    }

    /// Like [`Self::assume_eq`], returning `true` iff the equality was consistent and accepted.
    pub fn try_assume_eq(&mut self, lhs: Val, rhs: Val) -> bool {
        if !self.sync_eq_store_for_metas() {
            return false;
        }
        let mut budget = EvalBudget::new(self.limits);
        let has_meta = match (
            val_contains_meta(&lhs, &mut budget),
            val_contains_meta(&rhs, &mut budget),
        ) {
            (Ok(a), Ok(b)) => a || b,
            _ => return false,
        };
        let binder_lookup = |lvl: Level| self.binder_ids.get(lvl.0).copied();
        let (Ok(k1), Ok(k2)) = (
            canonicalize_val(&lhs, self.size(), &self.metas, &binder_lookup, &mut budget),
            canonicalize_val(&rhs, self.size(), &self.metas, &binder_lookup, &mut budget),
        ) else {
            return false;
        };

        let var_gens = if has_meta {
            let mut gens = Vec::new();
            if collect_val_var_gens(&lhs, &self.binder_ids, &mut gens, &mut budget).is_err()
                || collect_val_var_gens(&rhs, &self.binder_ids, &mut gens, &mut budget).is_err()
            {
                return false;
            }
            Some(gens)
        } else {
            None
        };

        if !self.eq_store.assume_eq_keys(k1.clone(), k2.clone()) {
            return false;
        }

        if let Some(var_gens) = var_gens {
            self.fact_trail.push(RecordedFact::WithMeta {
                lhs,
                rhs,
                env_size: self.size(),
                var_gens,
            });
            self.meta_fact_count += 1;
            self.eq_meta_stamp = self.metas.stamp();
        } else if k1 != k2 {
            self.fact_trail.push(RecordedFact::Keys(k1, k2));
        }
        true
    }

    pub fn lookup(&self, name: &str) -> Option<(Index, &Val)> {
        for (rev_i, entry) in self.names.iter().rev().enumerate() {
            if entry.as_deref() == Some(name) {
                let pos = self.ty_env.len() - 1 - rev_i;
                return Some((Index(rev_i), &self.ty_env[pos]));
            }
        }
        None
    }

    pub fn lookup_val(&self, name: &str) -> Option<&Val> {
        for (rev_i, entry) in self.names.iter().rev().enumerate() {
            if entry.as_deref() == Some(name) {
                let pos = self.tm_env.len() - 1 - rev_i;
                return Some(&self.tm_env[pos]);
            }
        }
        None
    }

    pub fn eval_core(&self, tm: &CoreTerm) -> Result<Val, NormError> {
        let mut budget = EvalBudget::new(self.limits);
        eval(&self.tm_env, tm, &self.metas, &mut budget)
    }

    pub fn is_convertible(&self, a: &Val, b: &Val) -> Result<bool, NormError> {
        let mut budget = EvalBudget::new(self.limits);
        is_convertible(self.size(), a, b, &self.metas, &mut budget)
    }

    /// Check equality using NbE conversion, bounded affine algebra, and sound transitive closure
    /// over scoped `where`/`if` equality facts backed by [`RollbackDsu`].
    ///
    /// - Returns `Ok(Some(true))` when provably equal.
    /// - Returns `Ok(Some(false))` when provably unequal (never overridden by contradictory facts).
    /// - Returns `Ok(None)` when statically undecidable (never conflating unrelated unknowns).
    pub fn prove_eq(&self, a: &Val, b: &Val) -> Result<Option<bool>, NormError> {
        let mut budget = EvalBudget::new(self.limits);
        if is_convertible(self.size(), a, b, &self.metas, &mut budget)? {
            return Ok(Some(true));
        }
        if let Some(decided) = decide_eq(a, b, &self.metas, &mut budget)? {
            return Ok(Some(decided));
        }
        if self.fact_trail.is_empty() {
            return Ok(None);
        }
        let rebuilt;
        let store = if self.eq_store_needs_rebuild() {
            rebuilt = self.rebuild_eq_store(&mut budget)?;
            &rebuilt
        } else {
            &self.eq_store
        };
        self.prove_eq_with_store(a, b, store, &mut budget, true)
    }

    fn prove_eq_with_store(
        &self,
        a: &Val,
        b: &Val,
        store: &EqStore,
        budget: &mut EvalBudget,
        skip_direct_checks: bool,
    ) -> Result<Option<bool>, NormError> {
        budget.enter()?;
        let res = (|| -> Result<Option<bool>, NormError> {
            let fa = self.metas.force(a.clone());
            let fb = self.metas.force(b.clone());
            if !skip_direct_checks {
                if is_convertible(self.size(), &fa, &fb, &self.metas, budget)? {
                    return Ok(Some(true));
                }
                if let Some(decided) = decide_eq(&fa, &fb, &self.metas, budget)? {
                    return Ok(Some(decided));
                }
            }
            let binder_lookup = |lvl: Level| self.binder_ids.get(lvl.0).copied();
            let ka = canonicalize_val(&fa, self.size(), &self.metas, &binder_lookup, budget)?;
            let kb = canonicalize_val(&fb, self.size(), &self.metas, &binder_lookup, budget)?;
            if let Some(ans) = store.query_eq_keys(&ka, &kb, budget)? {
                return Ok(Some(ans));
            }
            // Substitute canonical DSU representatives into affine expressions (e.g. `where a == b`
            // discharges `a + 1 == b + 1` and `m * a == b * m`).
            let ka_sub = store.substitute_eq_key(&ka, budget)?;
            let kb_sub = store.substitute_eq_key(&kb, budget)?;
            if ka_sub.is_some() || kb_sub.is_some() {
                let lhs_key = ka_sub.as_ref().unwrap_or(&ka);
                let rhs_key = kb_sub.as_ref().unwrap_or(&kb);
                if let Some(ans) = store.query_eq_keys(lhs_key, rhs_key, budget)? {
                    return Ok(Some(ans));
                }
            }
            match (&fa, &fb) {
                (Val::Seq(xs), Val::Seq(ys)) => {
                    if xs.len() != ys.len() {
                        return Ok(Some(false));
                    }
                    let mut all_true = true;
                    for (x, y) in xs.iter().zip(ys.iter()) {
                        match self.prove_eq_with_store(x, y, store, budget, false)? {
                            Some(false) => return Ok(Some(false)),
                            Some(true) => {}
                            None => all_true = false,
                        }
                    }
                    Ok(all_true.then_some(true))
                }
                (Val::Pair(a1, b1), Val::Pair(a2, b2)) => {
                    let r1 = self.prove_eq_with_store(a1, a2, store, budget, false)?;
                    if r1 == Some(false) {
                        return Ok(Some(false));
                    }
                    let r2 = self.prove_eq_with_store(b1, b2, store, budget, false)?;
                    if r2 == Some(false) {
                        return Ok(Some(false));
                    }
                    Ok((r1 == Some(true) && r2 == Some(true)).then_some(true))
                }
                (Val::Record(xs), Val::Record(ys)) => {
                    if xs.len() != ys.len() {
                        return Ok(Some(false));
                    }
                    let mut all_true = true;
                    for ((kx, vx), (ky, vy)) in xs.iter().zip(ys.iter()) {
                        if kx != ky {
                            return Ok(Some(false));
                        }
                        match self.prove_eq_with_store(vx, vy, store, budget, false)? {
                            Some(false) => return Ok(Some(false)),
                            Some(true) => {}
                            None => all_true = false,
                        }
                    }
                    Ok(all_true.then_some(true))
                }
                _ => Ok(None),
            }
        })();
        budget.leave();
        res
    }

    /// Return the concrete integer `n` if `val` is statically known (directly, via affine
    /// simplification, or via active scoped `where`/`if` equalities) to equal `Val::Int(n)`.
    pub fn known_int(&self, val: &Val) -> Option<i64> {
        let forced = self.metas.force(val.clone());
        if let Val::Int(n) = forced {
            return Some(n);
        }
        let mut budget = EvalBudget::new(self.limits);
        if let Ok(Some(af)) = to_affine_budgeted(&forced, &mut budget)
            && af.terms.is_empty()
        {
            return Some(af.constant);
        }
        if self.fact_trail.is_empty() {
            return None;
        }
        let rebuilt;
        let store = if self.eq_store_needs_rebuild() {
            rebuilt = self.rebuild_eq_store(&mut budget).ok()?;
            &rebuilt
        } else {
            &self.eq_store
        };
        let binder_lookup = |lvl: Level| self.binder_ids.get(lvl.0).copied();
        let key = canonicalize_val(&forced, self.size(), &self.metas, &binder_lookup, &mut budget)
            .ok()?;
        if let EqKey::Int(n) = key {
            return Some(n);
        }
        if let Some(EqKey::Int(n)) = store.substitute_eq_key(&key, &mut budget).ok().flatten() {
            return Some(n);
        }
        if let Some(&id) = store.key_to_id.get(&key)
            && let Ok(root) = store.dsu.find_budgeted(id, &mut budget)
            && let Some(EqKey::Int(n)) = &store.root_ground[root]
        {
            return Some(*n);
        }
        None
    }

    /// Bidirectional **check** mode: verify `tm` against an expected semantic type `expected`.
    pub fn check(&mut self, tm: &SurfTerm, expected: &Val) -> Result<CoreTerm, ElabError> {
        let expected = self.metas.force(expected.clone());
        match tm {
            SurfTerm::Let {
                name,
                def_ty,
                def,
                body,
            } => {
                let def_ty_core = self.check_is_type(def_ty)?;
                let def_vty = self.eval_core(&def_ty_core)?;
                let def_core = self.check(def, &def_vty)?;
                let def_val = self.eval_core(&def_core)?;
                self.push_def(name.clone(), def_vty, def_val);
                let body_res = self.check(body, &expected);
                self.pop();
                Ok(CoreTerm::Let {
                    name: name.clone(),
                    def_ty: Box::new(def_ty_core),
                    def: Box::new(def_core),
                    body: Box::new(body_res?),
                })
            }
            SurfTerm::Lam { params, body } => {
                let mut cur_ty = expected;
                let mut pushed = 0;
                for p in params {
                    match cur_ty {
                        Val::Pi {
                            param_ty, body_ty, ..
                        } => {
                            let var = self.push_param(p.clone(), *param_ty);
                            pushed += 1;
                            let mut budget = EvalBudget::new(self.limits);
                            cur_ty = inst_clos(&body_ty, var, &self.metas, &mut budget)?;
                        }
                        _ => {
                            for _ in 0..pushed {
                                self.pop();
                            }
                            return Err(ElabError::TooManyParams);
                        }
                    }
                }
                let res = self.check(body, &cur_ty);
                for _ in 0..pushed {
                    self.pop();
                }
                let mut core = res?;
                for p in params.iter().rev() {
                    core = CoreTerm::Lam {
                        name: p.clone(),
                        body: Box::new(core),
                    };
                }
                Ok(core)
            }
            SurfTerm::Pair { fst, snd } => match expected {
                Val::Sigma { fst_ty, snd_ty, .. } => {
                    let fst_core = self.check(fst, &fst_ty)?;
                    let fst_val = self.eval_core(&fst_core)?;
                    let mut budget = EvalBudget::new(self.limits);
                    let snd_expected = inst_clos(&snd_ty, fst_val, &self.metas, &mut budget)?;
                    let snd_core = self.check(snd, &snd_expected)?;
                    Ok(CoreTerm::Pair {
                        fst: Box::new(fst_core),
                        snd: Box::new(snd_core),
                    })
                }
                other => Err(ElabError::ExpectedSigma(format_val(&other))),
            },
            _ => {
                // Check against a refinement type `{ x : base | pred(x) }`.
                if let Val::Refined { base, pred, .. } = &expected {
                    let core = self.check(tm, base)?;
                    let val = self.eval_core(&core)?;
                    let mut budget = EvalBudget::new(self.limits);
                    let check_val = inst_clos(pred, val, &self.metas, &mut budget)?;
                    return match check_val {
                        Val::Bool(true) => Ok(core),
                        Val::Bool(false) => Err(ElabError::RefinementViolated {
                            pred: format!("{:?}", pred.body),
                        }),
                        other => Err(ElabError::RefinementViolated {
                            pred: format!("unproved predicate: {}", format_val(&other)),
                        }),
                    };
                }

                // Fallback: infer and check conversion against `expected`.
                let (core, found) = self.infer(tm)?;
                let mut budget = EvalBudget::new(self.limits);
                if is_convertible(self.size(), &found, &expected, &self.metas, &mut budget)? {
                    Ok(core)
                } else {
                    Err(ElabError::TypeMismatch {
                        expected: format_val(&expected),
                        found: format_val(&found),
                    })
                }
            }
        }
    }

    /// Ensure `tm` elaborates to a valid universe/index type (never `Type : Type`).
    pub fn check_is_type(&mut self, tm: &SurfTerm) -> Result<CoreTerm, ElabError> {
        let (core, ty) = self.infer(tm)?;
        match self.metas.force(ty) {
            Val::Sort(Universe::Ty(_)) => Ok(core),
            other => Err(ElabError::TypeMismatch {
                expected: "a stratified type universe".into(),
                found: format_val(&other),
            }),
        }
    }

    /// Bidirectional **infer** mode: synthesize a core term and its semantic type.
    pub fn infer(&mut self, tm: &SurfTerm) -> Result<(CoreTerm, Val), ElabError> {
        match tm {
            SurfTerm::Name(name) => {
                if name == "Type" {
                    // Reject unstratified `Type : Type`; callers must specify a level.
                    return Err(ElabError::Norm(NormError::TypeInTypeForbidden));
                }
                let Some((idx, ty)) = self.lookup(name) else {
                    return Err(ElabError::UnboundName(name.clone()));
                };
                Ok((CoreTerm::Var(idx), ty.clone()))
            }
            SurfTerm::Sort(u) => {
                let ty = u.type_of()?;
                Ok((CoreTerm::Sort(u.clone()), Val::Sort(ty)))
            }
            SurfTerm::Ann { tm, ty } => {
                let ty_core = self.check_is_type(ty)?;
                let vty = self.eval_core(&ty_core)?;
                let tm_core = self.check(tm, &vty)?;
                Ok((
                    CoreTerm::Ann {
                        tm: Box::new(tm_core),
                        ty: Box::new(ty_core),
                    },
                    vty,
                ))
            }
            SurfTerm::Let {
                name,
                def_ty,
                def,
                body,
            } => {
                let def_ty_core = self.check_is_type(def_ty)?;
                let def_vty = self.eval_core(&def_ty_core)?;
                let def_core = self.check(def, &def_vty)?;
                let def_val = self.eval_core(&def_core)?;
                self.push_def(name.clone(), def_vty, def_val);
                let body_res = self.infer(body);
                self.pop();
                let (body_core, body_ty) = body_res?;
                Ok((
                    CoreTerm::Let {
                        name: name.clone(),
                        def_ty: Box::new(def_ty_core),
                        def: Box::new(def_core),
                        body: Box::new(body_core),
                    },
                    body_ty,
                ))
            }
            SurfTerm::Pi { params, body } => {
                let mut param_cores = Vec::with_capacity(params.len());
                let mut max_u = 0u8;
                for (name, pty) in params {
                    let (pcore, psort) = self.infer(pty)?;
                    let u = match self.metas.force(psort) {
                        Val::Sort(Universe::Ty(l)) => l,
                        other => {
                            return Err(ElabError::TypeMismatch {
                                expected: "universe".into(),
                                found: format_val(&other),
                            });
                        }
                    };
                    max_u = max_u.max(u);
                    let pvty = self.eval_core(&pcore)?;
                    self.push_param(name.clone(), pvty);
                    param_cores.push((name.clone(), pcore));
                }
                let body_res = self.infer(body);
                for _ in 0..params.len() {
                    self.pop();
                }
                let (mut core, bsort) = body_res?;
                let bu = match self.metas.force(bsort) {
                    Val::Sort(Universe::Ty(l)) => l,
                    other => {
                        return Err(ElabError::TypeMismatch {
                            expected: "universe".into(),
                            found: format_val(&other),
                        });
                    }
                };
                max_u = max_u.max(bu);
                for (name, pcore) in param_cores.into_iter().rev() {
                    core = CoreTerm::Pi {
                        name,
                        param_ty: Box::new(pcore),
                        body_ty: Box::new(core),
                    };
                }
                Ok((core, Val::sort_ty(max_u)))
            }
            SurfTerm::Sigma {
                name,
                fst_ty,
                snd_ty,
            } => {
                let (fc, fs) = self.infer(fst_ty)?;
                let fu = match self.metas.force(fs) {
                    Val::Sort(Universe::Ty(l)) => l,
                    other => {
                        return Err(ElabError::TypeMismatch {
                            expected: "universe".into(),
                            found: format_val(&other),
                        });
                    }
                };
                let fvty = self.eval_core(&fc)?;
                self.push_param(name.clone(), fvty);
                let snd_res = self.infer(snd_ty);
                self.pop();
                let (sc, ss) = snd_res?;
                let su = match self.metas.force(ss) {
                    Val::Sort(Universe::Ty(l)) => l,
                    other => {
                        return Err(ElabError::TypeMismatch {
                            expected: "universe".into(),
                            found: format_val(&other),
                        });
                    }
                };
                Ok((
                    CoreTerm::Sigma {
                        name: name.clone(),
                        fst_ty: Box::new(fc),
                        snd_ty: Box::new(sc),
                    },
                    Val::sort_ty(fu.max(su)),
                ))
            }
            SurfTerm::Lam { .. } => Err(ElabError::AmbiguousLambda),
            SurfTerm::App { head, args } => {
                let (mut hcore, mut hty) = self.infer(head)?;
                for arg in args {
                    match self.metas.force(hty) {
                        Val::Pi {
                            param_ty, body_ty, ..
                        } => {
                            let acore = self.check(arg, &param_ty)?;
                            let aval = self.eval_core(&acore)?;
                            let mut budget = EvalBudget::new(self.limits);
                            hty = inst_clos(&body_ty, aval, &self.metas, &mut budget)?;
                            hcore = CoreTerm::App {
                                head: Box::new(hcore),
                                arg: Box::new(acore),
                            };
                        }
                        _ => return Err(ElabError::UnexpectedArg),
                    }
                }
                Ok((hcore, hty))
            }
            SurfTerm::Pair { fst, snd } => {
                let (fc, fty) = self.infer(fst)?;
                let (sc, sty) = self.infer(snd)?;
                let sty_core = quote(self.size(), &sty, &self.metas, &mut EvalBudget::new(self.limits))?;
                Ok((
                    CoreTerm::Pair {
                        fst: Box::new(fc),
                        snd: Box::new(sc),
                    },
                    Val::Sigma {
                        name: None,
                        fst_ty: Box::new(fty),
                        snd_ty: Clos {
                            env: self.tm_env.clone(),
                            body: sty_core,
                        },
                    },
                ))
            }
            SurfTerm::Fst(inner) => {
                let (ic, ity) = self.infer(inner)?;
                match self.metas.force(ity) {
                    Val::Sigma { fst_ty, .. } => Ok((CoreTerm::Fst(Box::new(ic)), *fst_ty)),
                    other => Err(ElabError::ExpectedSigma(format_val(&other))),
                }
            }
            SurfTerm::Snd(inner) => {
                let (ic, ity) = self.infer(inner)?;
                match self.metas.force(ity) {
                    Val::Sigma { snd_ty, .. } => {
                        let fst_val = fst(self.eval_core(&ic)?)?;
                        let mut budget = EvalBudget::new(self.limits);
                        let res_ty = inst_clos(&snd_ty, fst_val, &self.metas, &mut budget)?;
                        Ok((CoreTerm::Snd(Box::new(ic)), res_ty))
                    }
                    other => Err(ElabError::ExpectedSigma(format_val(&other))),
                }
            }
            SurfTerm::Refined { name, base, pred } => {
                let base_core = self.check_is_type(base)?;
                let base_vty = self.eval_core(&base_core)?;
                self.push_param(name.clone(), base_vty);
                let pred_res = self.check(pred, &Val::sort_bool());
                self.pop();
                let pred_core = pred_res?;
                Ok((
                    CoreTerm::Refined {
                        name: name.clone(),
                        base: Box::new(base_core),
                        pred: Box::new(pred_core),
                    },
                    Val::sort_ty(0),
                ))
            }
            SurfTerm::Int(n) => Ok((CoreTerm::IntLit(*n), Val::sort_int())),
            SurfTerm::Bool(b) => Ok((CoreTerm::BoolLit(*b), Val::sort_bool())),
            SurfTerm::Sym(s) => Ok((CoreTerm::SymLit(s.clone()), Val::sort_sym())),
            SurfTerm::Seq(elems) => {
                let mut cores = Vec::with_capacity(elems.len());
                let mut elem_sort = IndexSort::Int;
                for (i, e) in elems.iter().enumerate() {
                    let (ec, ety) = self.infer(e)?;
                    if i == 0
                        && let Val::Sort(Universe::Index(s)) = ety
                    {
                        elem_sort = s;
                    }
                    cores.push(ec);
                }
                Ok((CoreTerm::SeqLit(cores), Val::sort_seq(elem_sort)))
            }
            SurfTerm::Record(fields) => {
                let mut cores = Vec::with_capacity(fields.len());
                let mut sorts = Vec::with_capacity(fields.len());
                for (k, v) in fields {
                    let (vc, vty) = self.infer(v)?;
                    let s = match vty {
                        Val::Sort(Universe::Index(ix)) => ix,
                        _ => IndexSort::Sym,
                    };
                    cores.push((k.clone(), vc));
                    sorts.push((k.clone(), s));
                }
                Ok((
                    CoreTerm::RecordLit(cores),
                    Val::Sort(Universe::Index(IndexSort::Record(sorts))),
                ))
            }
            SurfTerm::Proj { base, field } => {
                let (bc, bty) = self.infer(base)?;
                match bty {
                    Val::Sort(Universe::Index(IndexSort::Record(fields))) => {
                        let (_, fs) = fields
                            .into_iter()
                            .find(|(k, _)| k == field)
                            .ok_or_else(|| {
                                ElabError::Norm(NormError::InvalidProjection(field.clone()))
                            })?;
                        Ok((
                            CoreTerm::Proj {
                                base: Box::new(bc),
                                field: field.clone(),
                            },
                            Val::Sort(Universe::Index(fs)),
                        ))
                    }
                    other => Err(ElabError::TypeMismatch {
                        expected: "record index".into(),
                        found: format_val(&other),
                    }),
                }
            }
            SurfTerm::Unary { op, arg } => {
                let (ac, _) = self.infer(arg)?;
                let ret = match op {
                    PureUnaryOp::Neg | PureUnaryOp::Len => Val::sort_int(),
                    PureUnaryOp::Not => Val::sort_bool(),
                };
                Ok((
                    CoreTerm::Unary {
                        op: *op,
                        arg: Box::new(ac),
                    },
                    ret,
                ))
            }
            SurfTerm::Binary { op, lhs, rhs } => {
                let (lc, _) = self.infer(lhs)?;
                let (rc, _) = self.infer(rhs)?;
                let ret = match op {
                    PureBinaryOp::Add | PureBinaryOp::Sub | PureBinaryOp::Mul => Val::sort_int(),
                    PureBinaryOp::Eq
                    | PureBinaryOp::Ne
                    | PureBinaryOp::Lt
                    | PureBinaryOp::Le
                    | PureBinaryOp::Gt
                    | PureBinaryOp::Ge
                    | PureBinaryOp::And
                    | PureBinaryOp::Or => Val::sort_bool(),
                    PureBinaryOp::IndexAt => Val::sort_int(),
                };
                Ok((
                    CoreTerm::Binary {
                        op: *op,
                        lhs: Box::new(lc),
                        rhs: Box::new(rc),
                    },
                    ret,
                ))
            }
            SurfTerm::If {
                cond,
                then_tm,
                else_tm,
            } => {
                let cc = self.check(cond, &Val::sort_bool())?;
                let (tc, tty) = self.infer(then_tm)?;
                let ec = self.check(else_tm, &tty)?;
                Ok((
                    CoreTerm::If {
                        cond: Box::new(cc),
                        then_tm: Box::new(tc),
                        else_tm: Box::new(ec),
                    },
                    tty,
                ))
            }
        }
    }
}

/// Shared outcome for checking a constrained value index.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ConstraintStatus {
    Proved,
    Deferred { reason: String },
    Violated { message: String },
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn universe_is_stratified_and_rejects_type_in_type() {
        let idx = Universe::Index(IndexSort::Nat);
        let t0 = idx.type_of().unwrap();
        assert_eq!(t0, Universe::Ty(0));
        let t1 = t0.type_of().unwrap();
        assert_eq!(t1, Universe::Ty(1));
        assert_ne!(t0, t1);
        assert!(matches!(
            Universe::Ty(MAX_UNIVERSE_LEVEL).type_of(),
            Err(NormError::UniverseOverflow(_))
        ));

        let mut ctx = ElabCtx::default();
        assert!(matches!(
            ctx.infer(&SurfTerm::Name("Type".into())),
            Err(ElabError::Norm(NormError::TypeInTypeForbidden))
        ));
    }

    #[test]
    fn bidirectional_check_and_infer_identity_pi() {
        let mut ctx = ElabCtx::default();
        // Π(A : Type0) (x : A) -> A
        let id_ty_surf = SurfTerm::Pi {
            params: vec![(Some("A".into()), SurfTerm::Sort(Universe::Ty(0)))],
            body: Box::new(SurfTerm::Pi {
                params: vec![(Some("x".into()), SurfTerm::Name("A".into()))],
                body: Box::new(SurfTerm::Name("A".into())),
            }),
        };
        let id_ty_core = ctx.check_is_type(&id_ty_surf).unwrap();
        let id_vty = ctx.eval_core(&id_ty_core).unwrap();
        // Unannotated lambda requires checking mode (`infer` rejects it).
        let id_lam = SurfTerm::Lam {
            params: vec![Some("A".into()), Some("x".into())],
            body: Box::new(SurfTerm::Name("x".into())),
        };
        assert!(matches!(ctx.infer(&id_lam), Err(ElabError::AmbiguousLambda)));
        let _core = ctx.check(&id_lam, &id_vty).unwrap();

        // Applying `id` to `Int` and `42` normalizes cleanly.
        let app = SurfTerm::App {
            head: Box::new(SurfTerm::Ann {
                tm: Box::new(id_lam),
                ty: Box::new(id_ty_surf),
            }),
            args: vec![SurfTerm::Sort(Universe::Index(IndexSort::Int)), SurfTerm::Int(42)],
        };
        let (app_core, app_ty) = ctx.infer(&app).unwrap();
        let (nf, steps) = normalize(&ctx.tm_env, &app_core, &ctx.metas, EvalLimits::default()).unwrap();
        assert_eq!(nf, CoreTerm::IntLit(42));
        assert!(steps > 0);
        assert!(ctx.is_convertible(&app_ty, &Val::sort_int()).unwrap());
    }

    #[test]
    fn affine_symbolic_normalization_and_refutation() {
        let mut ctx = ElabCtx::default();
        let m = ctx.push_param(Some("m".into()), Val::sort_int());
        let n = ctx.push_param(Some("n".into()), Val::sort_int());
        let mut budget = EvalBudget::new(ctx.limits);
        // m + n == n + m
        let mn = eval_binary(PureBinaryOp::Add, m.clone(), n.clone(), &ctx.metas, &mut budget).unwrap();
        let nm = eval_binary(PureBinaryOp::Add, n.clone(), m.clone(), &ctx.metas, &mut budget).unwrap();
        assert_eq!(decide_eq(&mn, &nm, &ctx.metas, &mut budget).unwrap(), Some(true));
        // (m + n) - n == m
        let back = eval_binary(PureBinaryOp::Sub, mn, n, &ctx.metas, &mut budget).unwrap();
        assert_eq!(decide_eq(&back, &m, &ctx.metas, &mut budget).unwrap(), Some(true));
        // m != m + 1
        let m1 = eval_binary(PureBinaryOp::Add, m.clone(), Val::Int(1), &ctx.metas, &mut budget).unwrap();
        assert_eq!(decide_eq(&m, &m1, &ctx.metas, &mut budget).unwrap(), Some(false));
        // m * k == k * m
        let k = ctx.push_param(Some("k".into()), Val::sort_int());
        let mk = eval_binary(PureBinaryOp::Mul, m.clone(), k.clone(), &ctx.metas, &mut budget).unwrap();
        let km = eval_binary(PureBinaryOp::Mul, k, m, &ctx.metas, &mut budget).unwrap();
        assert_eq!(decide_eq(&mk, &km, &ctx.metas, &mut budget).unwrap(), Some(true));
    }

    #[test]
    fn normalization_enforces_step_and_depth_bounds() {
        // Construct a non-trivial nested term and run with a tiny budget.
        let mut tm = CoreTerm::IntLit(1);
        for _ in 0..20 {
            tm = CoreTerm::Binary {
                op: PureBinaryOp::Add,
                lhs: Box::new(tm),
                rhs: Box::new(CoreTerm::IntLit(1)),
            };
        }
        let metas = MetaTable::new();
        let err = normalize(
            &Env::new(),
            &tm,
            &metas,
            EvalLimits {
                max_steps: 5,
                max_depth: 64,
            },
        )
        .unwrap_err();
        assert!(matches!(err, NormError::StepBudgetExceeded { limit: 5 }));

        let err_depth = normalize(
            &Env::new(),
            &tm,
            &metas,
            EvalLimits {
                max_steps: 1000,
                max_depth: 4,
            },
        )
        .unwrap_err();
        assert!(matches!(err_depth, NormError::DepthExceeded { limit: 4 }));
    }

    #[test]
    fn unification_solves_metas_and_enforces_occurs_check() {
        let mut metas = MetaTable::new();
        let mut budget = EvalBudget::new(EvalLimits::default());
        let m0 = metas.fresh();
        let lhs = Val::Seq(vec![Val::Meta(m0), Val::Int(4)]);
        let rhs = Val::Seq(vec![Val::Int(3), Val::Int(4)]);
        unify(0, &lhs, &rhs, &mut metas, &mut budget).unwrap();
        assert_eq!(format_val(&metas.force(Val::Meta(m0))), "3");

        let m1 = metas.fresh();
        let cyclic = Val::Seq(vec![Val::Meta(m1)]);
        assert!(matches!(
            unify(0, &Val::Meta(m1), &cyclic, &mut metas, &mut budget),
            Err(UnifyError::OccursCheck(_))
        ));
    }

    #[test]
    fn dynamic_evidence_never_fabricates_static() {
        let dyn_ev: Evidence<i64> = Evidence::dynamic("runtime argument");
        assert!(!dyn_ev.is_static());
        assert_eq!(dyn_ev.as_static(), None);
        let static_ev: Evidence<i64> = Evidence::Static(8);
        assert!(static_ev.is_static());
        assert_eq!(static_ev.as_static(), Some(&8));
    }
}
