//! Typed bulk lowering for idiomatic lifted pure scalar arithmetic on numeric arrays
//! and pure numeric `for ... collect` comprehensions.
//!
//! Recognizes pure scalar kernels across Lina's four bulk lowering paths:
//! 1. Unary lifted calls and chained numeric `.map(...)` pipelines (`add1(xs)`, `f(g(xs))`,
//!    `xs.map(|x| x + 1)`).
//! 2. Binary lifted broadcast calls (`__broadcast_pair(a, b, f)` from `add(xs, ys)`,
//!    `mask_lo(xs, 63)`, `sub(10, xs)`), unwrapping synthetic `[scalar]` wrappers.
//! 3. Fused `lane_tree` expressions (`__axis_collect` / `__axis_into` from
//!    `half(plus(times(a, b), c))`, including leading gathers `a[ids]` and final-read reuse).
//! 4. Unconditional pure numeric `for ... collect` comprehensions (`for i in a..b collect e`,
//!    `for i in a..=b collect e`, `for i in n collect e`, `for x in xs collect e`, and
//!    `[e for x in xs]` list comprehensions), including pure indexed reads `arr[idx]` and
//!    `.len()` over outer arrays.
//!
//! Any function, comprehension, or expression with effects, `raise`, `panic`, contracts
//! (`where`/`ensures`), filters/early exits, captures of mutable/non-scalar state,
//! overloaded operators, or unsupported operations/types returns `None` and falls back to
//! the ordinary scalar lowering with zero IR emitted.

use super::{BinOp, Block, BlockId, Body, Constant, Inst, InstId, Ir, Local, Lower, OperandKind, UnaryOp};
use parse::{
    Access, AccessKind, Call, Closure, EqualityOp, EvaluationOp, Expr, ExprKind, For, ItemKind,
    Literal, LogicalOp, NodeId, Range, Stmt, StmtKind, UnaryOp as ParseUnaryOp,
    components::PatKind,
};
use shared::{Located, Location};
use solve::{
    ResolvedDeclKind,
    components::{DecId, Ty},
};
use std::borrow::Borrow;
use std::collections::{HashMap, HashSet};

/// Maximum virtual lane registers in one compiled [`BulkPlan`].
pub const MAX_BULK_REGS: usize = 64;
/// Maximum scalar lane steps in one compiled [`BulkPlan`].
pub const MAX_BULK_STEPS: usize = 256;
/// Maximum inlining depth for pure scalar helper calls inside a [`BulkPlan`].
const MAX_BULK_INLINE_DEPTH: usize = 8;

/// Unboxed scalar lane type supported inside a [`BulkPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkType {
    Int,
    Float,
    Bool,
}

impl BulkType {
    pub fn from_ty(ty: &Ty) -> Option<Self> {
        match ty {
            Ty::Int => Some(Self::Int),
            Ty::Float => Some(Self::Float),
            Ty::Bool => Some(Self::Bool),
            _ => None,
        }
    }

    pub const fn is_numeric(self) -> bool {
        matches!(self, Self::Int | Self::Float)
    }
}

/// Shape of one logical input to a [`BulkPlan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkInputKind {
    /// One runtime arg holding a scalar `Int`, `Float`, or `Bool`, broadcast to every lane.
    Scalar(BulkType),
    /// One runtime arg holding a 1D sequence of `BulkType` (length 1 or `out_len`).
    Array(BulkType),
    /// Two consecutive runtime args `(data: [BulkType], ids: [int])` for a leading gather
    /// `data[ids]`. Every index in `ids` is bounds-checked against `data.len()` before joining
    /// lengths (preserving `leading_gather_traps_before_empty_output`).
    Gather(BulkType),
    /// Two consecutive runtime args `(start: int, end: int)` for `for i in start..end`
    /// (`inclusive == false`) or `for i in start..=end` (`inclusive == true`).
    /// Computes `bound = if inclusive { end.checked_add(1)? } else { end }`, length
    /// `max(0, bound - start)`, and lane `k` loads `start + k` as `i64`.
    Range { inclusive: bool },
    /// One runtime arg `(n: int)` for `for i in n`. Length `max(0, n)`, lane `k` loads `k as i64`.
    Count,
    /// One runtime arg holding any 1D sequence `[T]` whose length drives output length
    /// when the loop binding is unused (`for _ in xs collect 0.0`).
    SeqLen,
    /// One runtime arg holding a 1D sequence of `BulkType` accessed via `BulkStep::IndexArray`
    /// and/or `BulkStep::ArrayLen`. Does not constrain `out_len`.
    IndexedArray(BulkType),
    /// One runtime arg holding any 1D sequence `[T]` accessed only via `BulkStep::ArrayLen`.
    /// Does not constrain `out_len`.
    RefLen,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkIntBin {
    Add,
    Sub,
    Mul,
    IDiv,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Nand,
    Nor,
    Shl,
    Shr,
    Min,
    Max,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkFloatBin {
    Add,
    Sub,
    Mul,
    Div,
    IDiv,
    Mod,
    Min,
    Max,
    Pow,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkBoolBin {
    And,
    Or,
    Xor,
    Nand,
    Nor,
    Eq,
    Ne,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkCmp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkIntUnary {
    Neg,
    /// Unary `+x` on `int` in Lina is checked `abs` (see `vm::val::unary`).
    Pos,
    BitNot,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum BulkFloatUnary {
    Neg,
    Abs,
    Sqrt,
    Floor,
    Ceil,
    Round,
    Sin,
    Cos,
    Tan,
    Exp,
    Ln,
}

/// One typed scalar lane instruction inside a [`BulkPlan`].
///
/// Jumps are strictly forward (`target > pc`), so execution per lane is bounded by
/// `steps.len()` and untaken branches never trigger arithmetic traps.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum BulkStep {
    LoadInput { dst: u16, input: u16 },
    /// Read a statically resolved scalar slot from the current record in driver 0.
    LoadField { dst: u16, slot: u32, ty: BulkType },
    IndexArray { dst: u16, input: u16, idx: u16 },
    ArrayLen { dst: u16, input: u16 },
    ConstInt { dst: u16, val: i64 },
    ConstFloat { dst: u16, bits: u64 },
    ConstBool { dst: u16, val: bool },
    IntBin { dst: u16, op: BulkIntBin, lhs: u16, rhs: u16 },
    IntDivFloat { dst: u16, lhs: u16, rhs: u16 },
    IntCmp { dst: u16, op: BulkCmp, lhs: u16, rhs: u16 },
    IntUnary { dst: u16, op: BulkIntUnary, src: u16 },
    FloatBin { dst: u16, op: BulkFloatBin, lhs: u16, rhs: u16, native: Option<api::NativeId> },
    FloatCmp { dst: u16, op: BulkCmp, lhs: u16, rhs: u16 },
    FloatUnary { dst: u16, op: BulkFloatUnary, src: u16, native: Option<api::NativeId> },
    BoolBin { dst: u16, op: BulkBoolBin, lhs: u16, rhs: u16 },
    BoolNot { dst: u16, src: u16 },
    IntToFloat { dst: u16, src: u16 },
    FloatToInt { dst: u16, src: u16 },
    JumpIfFalse { cond: u16, target: u16 },
    Jump { target: u16 },
    Move { dst: u16, src: u16 },
}

impl BulkStep {
    /// Whether this step can raise a per-lane runtime fault (checked integer
    /// arithmetic/overflow, div/mod by zero, invalid shift, or array bounds).
    pub const fn can_fault(&self) -> bool {
        match self {
            Self::IndexArray { .. } => true,
            Self::IntBin { op, .. } => matches!(
                op,
                BulkIntBin::Add
                    | BulkIntBin::Sub
                    | BulkIntBin::Mul
                    | BulkIntBin::IDiv
                    | BulkIntBin::Mod
                    | BulkIntBin::Shl
                    | BulkIntBin::Shr
            ),
            Self::IntUnary { op, .. } => matches!(op, BulkIntUnary::Neg | BulkIntUnary::Pos),
            _ => false,
        }
    }
}

/// One statically inlined user helper call frame along a [`BulkStep`]'s source
/// attribution chain.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BulkInlineFrame {
    /// Canonical display name of the inlined helper (matching `Vm::chunk_names`,
    /// e.g. `"inv"` or `"mod::inv"`).
    pub function: String,
    /// Source location of the call expression that entered this helper.
    pub call_loc: Location,
}

/// Exact source attribution for one potentially faulting [`BulkStep`] inside a
/// [`BulkPlan`].
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BulkStepSite {
    /// Index into [`BulkPlan::steps`] of the faulting step.
    pub step: u16,
    /// Source location of the expression that lowered to this step.
    pub loc: Location,
    /// Statically inlined call stack enclosing this step, outermost call first
    /// (innermost inlined helper last). Empty when the step originated directly
    /// in the enclosing body without passing through an inlined helper.
    pub inline_stack: Vec<BulkInlineFrame>,
}

/// Compiled bulk-execution kernel stored on [`crate::Program::bulk_plans`] and
/// executed by `OpCode::BulkEval` in O(1) VM dispatch ops.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct BulkPlan {
    pub inputs: Vec<BulkInputKind>,
    pub output: BulkType,
    /// Optional index into `inputs` naming a proven final-read unaliased array
    /// (`lina.array.final-read`) whose backing store may be reused in place.
    pub reuse_input: Option<u8>,
    pub num_regs: u16,
    pub result_reg: u16,
    pub steps: Vec<BulkStep>,
    pub has_branch: bool,
    /// Sorted (by `step`) source-attribution records for potentially faulting
    /// steps, used strictly on the cold fault path (`locate`) with zero
    /// hot-path overhead.
    pub step_sites: Vec<BulkStepSite>,
}

impl BulkPlan {
    /// Look up the source attribution record for faulting step `step`, if any.
    pub fn step_site(&self, step: u16) -> Option<&BulkStepSite> {
        let idx = self.step_sites.binary_search_by_key(&step, |s| s.step).ok()?;
        self.step_sites.get(idx)
    }

    /// Number of flat VM argument registers `Op::BulkEval` passes for this plan.
    pub fn runtime_arg_count(&self) -> usize {
        self.inputs
            .iter()
            .map(|k| match k {
                BulkInputKind::Scalar(_)
                | BulkInputKind::Array(_)
                | BulkInputKind::Count
                | BulkInputKind::SeqLen
                | BulkInputKind::IndexedArray(_)
                | BulkInputKind::RefLen => 1,
                BulkInputKind::Gather(_) | BulkInputKind::Range { .. } => 2,
            })
            .sum()
    }
}

/// Pre-scanned pure scalar user function eligible for bulk lowering.
#[derive(Clone)]
pub(crate) struct BulkScalarFn {
    pub name: String,
    pub params: Vec<(DecId, BulkType)>,
    pub ret: BulkType,
    pub body: Expr,
}

/// Collect canonical shortest display names for exported functions from the
/// resolved module tree, mirroring `Vm::load_program`'s `chunk_names` rule.
fn collect_exported_fn_names(
    module: &solve::ResolvedModule,
    prefix: &str,
    out: &mut HashMap<DecId, String>,
) {
    for (name, &dec) in &module.items {
        let full = if prefix.is_empty() {
            name.clone()
        } else {
            format!("{prefix}{name}")
        };
        match out.get(&dec) {
            Some(have) if (have.len(), have.as_str()) <= (full.len(), full.as_str()) => {}
            _ => {
                out.insert(dec, full);
            }
        }
    }
    for (name, sub) in &module.modules {
        let next = format!("{prefix}{name}::");
        collect_exported_fn_names(sub, &next, out);
    }
}

/// Pre-scan all eligible pure scalar functions in `stmts` before lowering bodies so
/// forward-declared functions can be bulk-lowered regardless of declaration order.
pub(crate) fn collect<S: Borrow<Stmt>>(ir: &mut Ir, stmts: &[S]) {
    if ir.debug {
        return;
    }
    let mut exported_names = HashMap::new();
    collect_exported_fn_names(&ir.resolutions.root, "", &mut exported_names);
    for stmt in stmts {
        collect_stmt(ir, stmt.borrow(), &exported_names);
    }
}

fn collect_stmt(ir: &mut Ir, stmt: &Stmt, exported_names: &HashMap<DecId, String>) {
    match stmt.kind() {
        StmtKind::Item(item) => match item.kind() {
            ItemKind::Function(f) => {
                register_fn(ir, item, f, exported_names);
                collect_expr(ir, &f.body, exported_names);
            }
            ItemKind::Tests(tests) => {
                for case in &tests.cases {
                    collect_expr(ir, &case.expr, exported_names);
                }
            }
            _ => {}
        },
        StmtKind::Expr(e) => collect_expr(ir, e, exported_names),
        StmtKind::Let(l) => {
            collect_expr(ir, &l.right, exported_names);
            if let Some(el) = &l.else_branch {
                collect_expr(ir, el, exported_names);
            }
        }
        _ => {}
    }
}

fn collect_expr(ir: &mut Ir, expr: &Expr, exported_names: &HashMap<DecId, String>) {
    match expr.kind() {
        ExprKind::Block(b) => {
            for s in &b.body {
                collect_stmt(ir, s, exported_names);
            }
            if let Some(y) = &b.yielded_expr {
                collect_expr(ir, y, exported_names);
            }
        }
        ExprKind::If(i) => {
            collect_expr(ir, &i.main_body, exported_names);
            if let Some(el) = &i.else_expr {
                collect_expr(ir, el, exported_names);
            }
        }
        ExprKind::Closure(c) => collect_expr(ir, &c.body, exported_names),
        _ => {}
    }
}

fn register_fn(
    ir: &mut Ir,
    item: &parse::Item,
    f: &parse::Function,
    exported_names: &HashMap<DecId, String>,
) {
    if super::is_generic_law(&f.name.lexeme)
        || f.role != parse::FnRole::Fn
        || !f.type_params.is_empty()
        || !f.wheres.is_empty()
        || !f.ensures.is_empty()
        || item.is_test()
        || !item.attrs().is_empty()
        || !(1..=8).contains(&f.parameters.len())
    {
        return;
    }
    let Some(dec) = ir.try_node_dec(item.id()) else {
        return;
    };
    if ir.resolutions.skipped_std_bodies.contains(&dec) {
        return;
    }
    if let Some(fx) = ir.resolutions.fn_effects.get(&dec)
        && !fx.contains(shared::Fx::UNAUDITED)
        && !fx.is_pure()
    {
        return;
    }
    let Ty::Fn(header) = &ir.resolutions.decs[dec].ty else {
        return;
    };
    if header.is_method
        || header.is_ctor
        || header.parameters.len() != f.parameters.len()
    {
        return;
    }
    let Some(ret) = BulkType::from_ty(&header.return_ty) else {
        return;
    };
    let mut params = Vec::with_capacity(f.parameters.len());
    for (binding, hparam) in f.parameters.iter().zip(&header.parameters) {
        if binding.optional
            || binding.rest
            || binding.right.is_some()
            || !binding.wheres.is_empty()
            || !matches!(binding.left.kind(), PatKind::Ident(_))
        {
            return;
        }
        let Some(pdec) = ir.try_node_dec(binding.left.id()) else {
            return;
        };
        if ir.resolutions.capture_cells.contains(&pdec) {
            return;
        }
        let Some(pty) = BulkType::from_ty(&hparam.ty) else {
            return;
        };
        params.push((pdec, pty));
    }
    if !body_structurally_pure(&f.body) {
        return;
    }
    let name = exported_names
        .get(&dec)
        .cloned()
        .unwrap_or_else(|| ir.resolutions.decs[dec].name.clone());
    ir.bulk_fns.insert(
        dec,
        BulkScalarFn {
            name,
            params,
            ret,
            body: f.body.clone(),
        },
    );
}

fn body_structurally_pure(expr: &Expr) -> bool {
    match expr.kind() {
        ExprKind::Literal(
            Literal::Int(_) | Literal::Hex(_) | Literal::Float(_) | Literal::True | Literal::False,
        )
        | ExprKind::Ident(_) => true,
        ExprKind::Grouping(g) => body_structurally_pure(&g.inner),
        ExprKind::Unary(u) => body_structurally_pure(&u.right),
        ExprKind::Evaluation(e) => {
            body_structurally_pure(&e.left) && body_structurally_pure(&e.right)
        }
        ExprKind::Equality(e) => {
            body_structurally_pure(&e.left) && body_structurally_pure(&e.right)
        }
        ExprKind::Logical(l) => {
            body_structurally_pure(&l.left) && body_structurally_pure(&l.right)
        }
        ExprKind::If(i) => {
            i.binding.is_none()
                && body_structurally_pure(&i.condition)
                && body_structurally_pure(&i.main_body)
                && i.else_expr.as_ref().is_some_and(body_structurally_pure)
        }
        ExprKind::Block(b) => {
            b.body.iter().all(|s| match s.kind() {
                StmtKind::Let(l) => {
                    l.else_branch.is_none()
                        && matches!(l.left.kind(), PatKind::Ident(_))
                        && body_structurally_pure(&l.right)
                }
                _ => false,
            }) && b.yielded_expr.as_ref().is_some_and(body_structurally_pure)
        }
        ExprKind::Call(c) => {
            c.arguments
                .iter()
                .all(|a| a.name.is_none() && body_structurally_pure(&a.value))
                && match c.left.kind() {
                    ExprKind::Ident(_) | ExprKind::Access(Access::DoubleColon { .. }) => true,
                    ExprKind::Access(Access::Dot {
                        left,
                        kind: AccessKind::Direct,
                        ..
                    }) => body_structurally_pure(left),
                    _ => false,
                }
        }
        _ => false,
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
enum AxisKey {
    Ident(DecId),
    AxisAt(DecId, DecId),
}

struct AxisContext {
    lane_param: DecId,
    arrays: HashMap<AxisKey, (u16, BulkType)>,
    gathers: HashMap<(DecId, AxisKey), (u16, BulkType)>,
}

struct BulkBuilder<'a> {
    ir: &'a Ir,
    inputs: Vec<BulkInputKind>,
    runtime_args: Vec<Expr>,
    steps: Vec<BulkStep>,
    step_sites: Vec<BulkStepSite>,
    inline_stack: Vec<BulkInlineFrame>,
    next_reg: u16,
    has_branch: bool,
    allow_outer_scalars: bool,
    /// Set whenever `lower_call` inlines a pure scalar user function from
    /// `ir.bulk_fns` into this bulk kernel.
    inlined_user_call: bool,
    outer_scalars: HashMap<DecId, (u16, BulkType)>,
    outer_arrays: HashMap<DecId, (u16, BulkType)>,
    outer_ref_lens: HashMap<DecId, u16>,
    /// Declarations introduced inside the bulk-lowered construct (loop bindings,
    /// closure parameters, axis `$lane`, inner `let`s). These must NEVER be lifted
    /// as outer scalar/array/length runtime arguments, even when absent from `env`
    /// (e.g. non-numeric `SeqLen` loop bindings).
    scoped_decs: HashSet<DecId>,
    record_driver: Option<DecId>,
    axis_ctx: Option<AxisContext>,
}

impl<'a> BulkBuilder<'a> {
    fn new(ir: &'a Ir, allow_outer_scalars: bool) -> Self {
        Self {
            ir,
            inputs: Vec::new(),
            runtime_args: Vec::new(),
            steps: Vec::new(),
            step_sites: Vec::new(),
            inline_stack: Vec::new(),
            next_reg: 0,
            has_branch: false,
            allow_outer_scalars,
            inlined_user_call: false,
            outer_scalars: HashMap::new(),
            outer_arrays: HashMap::new(),
            outer_ref_lens: HashMap::new(),
            scoped_decs: HashSet::new(),
            record_driver: None,
            axis_ctx: None,
        }
    }

    fn alloc_reg(&mut self) -> Option<u16> {
        if (self.next_reg as usize) >= MAX_BULK_REGS {
            return None;
        }
        let r = self.next_reg;
        self.next_reg += 1;
        Some(r)
    }

    fn push_step(&mut self, step: BulkStep) -> Option<u16> {
        if self.steps.len() >= MAX_BULK_STEPS {
            return None;
        }
        let idx = self.steps.len() as u16;
        self.steps.push(step);
        Some(idx)
    }

    fn push_step_at(&mut self, step: BulkStep, loc: Location) -> Option<u16> {
        let can_fault = step.can_fault();
        let idx = self.push_step(step)?;
        if can_fault {
            self.step_sites.push(BulkStepSite {
                step: idx,
                loc,
                inline_stack: self.inline_stack.clone(),
            });
        }
        Some(idx)
    }

    fn add_input(&mut self, kind: BulkInputKind, args: &[Expr]) -> Option<u16> {
        if self.inputs.len() >= 32 || self.runtime_args.len() + args.len() >= 250 {
            return None;
        }
        let idx = self.inputs.len() as u16;
        self.inputs.push(kind);
        self.runtime_args.extend(args.iter().cloned());
        Some(idx)
    }

    fn emit_load_input(&mut self, input: u16) -> Option<u16> {
        let dst = self.alloc_reg()?;
        self.push_step(BulkStep::LoadInput { dst, input })?;
        Some(dst)
    }

    fn emit_const_lit(&mut self, lit: &Literal) -> Option<(u16, BulkType)> {
        match lit {
            Literal::Int(val) => {
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::ConstInt { dst, val: *val })?;
                Some((dst, BulkType::Int))
            }
            Literal::Hex(h) => {
                let val = i64::from_str_radix(h, 16).ok()?;
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::ConstInt { dst, val })?;
                Some((dst, BulkType::Int))
            }
            Literal::Float(f) => {
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::ConstFloat {
                    dst,
                    bits: f.to_bits(),
                })?;
                Some((dst, BulkType::Float))
            }
            Literal::True => {
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::ConstBool { dst, val: true })?;
                Some((dst, BulkType::Bool))
            }
            Literal::False => {
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::ConstBool { dst, val: false })?;
                Some((dst, BulkType::Bool))
            }
            _ => None,
        }
    }

    fn promote_to_float(&mut self, reg: u16, ty: BulkType) -> Option<u16> {
        match ty {
            BulkType::Float => Some(reg),
            BulkType::Int => {
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::IntToFloat { dst, src: reg })?;
                Some(dst)
            }
            BulkType::Bool => None,
        }
    }

    fn get_or_add_outer_array(
        &mut self,
        expr: &Expr,
        env: &HashMap<DecId, (u16, BulkType)>,
    ) -> Option<(u16, BulkType)> {
        if !self.allow_outer_scalars || self.ir.resolutions.rewrites.contains_key(&expr.id()) {
            return None;
        }
        let ExprKind::Ident(_) = expr.kind() else {
            return None;
        };
        let dec = self.ir.try_node_dec(expr.id())?;
        if env.contains_key(&dec)
            || self.scoped_decs.contains(&dec)
            || self.ir.resolutions.capture_cells.contains(&dec)
        {
            return None;
        }
        if let Some(&pair) = self.outer_arrays.get(&dec) {
            return Some(pair);
        }
        if !matches!(
            self.ir.resolutions.decs[dec].kind,
            ResolvedDeclKind::Local | ResolvedDeclKind::Global
        ) {
            return None;
        }
        let Ty::Array(inner, _) = &self.ir.resolutions.decs[dec].ty else {
            return None;
        };
        let elem_ty = BulkType::from_ty(inner)?;
        let inp = self.add_input(
            BulkInputKind::IndexedArray(elem_ty),
            std::slice::from_ref(expr),
        )?;
        self.outer_arrays.insert(dec, (inp, elem_ty));
        Some((inp, elem_ty))
    }

    fn get_or_add_outer_len(
        &mut self,
        expr: &Expr,
        env: &HashMap<DecId, (u16, BulkType)>,
    ) -> Option<u16> {
        if !self.allow_outer_scalars || self.ir.resolutions.rewrites.contains_key(&expr.id()) {
            return None;
        }
        let ExprKind::Ident(_) = expr.kind() else {
            return None;
        };
        let dec = self.ir.try_node_dec(expr.id())?;
        if env.contains_key(&dec)
            || self.scoped_decs.contains(&dec)
            || self.ir.resolutions.capture_cells.contains(&dec)
        {
            return None;
        }
        if let Some(&(inp, _)) = self.outer_arrays.get(&dec) {
            return Some(inp);
        }
        if let Some(&inp) = self.outer_ref_lens.get(&dec) {
            return Some(inp);
        }
        if !matches!(
            self.ir.resolutions.decs[dec].kind,
            ResolvedDeclKind::Local | ResolvedDeclKind::Global
        ) {
            return None;
        }
        let Ty::Array(inner, _) = &self.ir.resolutions.decs[dec].ty else {
            return None;
        };
        if let Some(elem_ty) = BulkType::from_ty(inner) {
            let inp = self.add_input(
                BulkInputKind::IndexedArray(elem_ty),
                std::slice::from_ref(expr),
            )?;
            self.outer_arrays.insert(dec, (inp, elem_ty));
            return Some(inp);
        }
        let inp = self.add_input(BulkInputKind::RefLen, std::slice::from_ref(expr))?;
        self.outer_ref_lens.insert(dec, inp);
        Some(inp)
    }

    fn lower_expr(
        &mut self,
        expr: &Expr,
        env: &HashMap<DecId, (u16, BulkType)>,
        depth: usize,
        cur_loc: Location,
    ) -> Option<(u16, BulkType)> {
        if depth > MAX_BULK_INLINE_DEPTH || self.steps.len() >= MAX_BULK_STEPS {
            return None;
        }
        let ir = self.ir;
        let id = expr.id();
        let loc = if expr.location().is_synthetic() {
            cur_loc
        } else {
            expr.location()
        };
        if ir.resolutions.sign_negs.contains(&id)
            || ir.resolutions.dec_literals.contains(&id)
            || ir.resolutions.dec_scales.contains_key(&id)
            || ir.resolutions.index_from_end.contains(&id)
            || ir.resolutions.op_decs.contains_key(&id)
            || ir.resolutions.pact_ops.contains_key(&id)
            || ir.resolutions.flip_args.contains_key(&id)
        {
            return None;
        }
        if let Some(rewritten) = ir.resolutions.rewrites.get(&id) {
            return self.lower_expr(rewritten, env, depth + 1, loc);
        }
        match expr.kind() {
            ExprKind::Grouping(g) => self.lower_expr(&g.inner, env, depth, loc),
            ExprKind::Access(Access::Dot { left, right, kind: AccessKind::Direct })
                if matches!(left.kind(), ExprKind::Ident(_))
                    && self.record_driver.is_some()
                    && ir.try_node_dec(left.id()) == self.record_driver
                    && !ir.resolutions.union_field_accesses.contains_key(&id)
                    && !ir.resolutions.rewrites.contains_key(&left.id()) =>
            {
                let ExprKind::Ident(field) = right.kind() else { return None };
                let Ty::Adt(adt, _) = ir.resolutions.node_ty(&left.id())? else { return None };
                let pos = ir.resolutions.adts[*adt].fields.iter().position(|s| s == &field.lexeme)?;
                let slot = u32::try_from(pos).ok()?;
                let ty = BulkType::from_ty(ir.resolutions.node_ty(&id)?)?;
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::LoadField { dst, slot, ty })?;
                Some((dst, ty))
            }
            ExprKind::Literal(Literal::Int(val)) if ir.resolutions.int_as_float.contains(&id) => {
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::ConstFloat {
                    dst,
                    bits: (*val as f64).to_bits(),
                })?;
                Some((dst, BulkType::Float))
            }
            ExprKind::Literal(lit) => self.emit_const_lit(lit),
            ExprKind::Ident(_) => {
                let dec = ir.try_node_dec(id)?;
                if let Some(&pair) = env.get(&dec) {
                    return Some(pair);
                }
                if self.scoped_decs.contains(&dec) {
                    return None;
                }
                match &ir.resolutions.decs[dec].kind {
                    ResolvedDeclKind::Constant(lit) => self.emit_const_lit(lit),
                    ResolvedDeclKind::Local | ResolvedDeclKind::Global
                        if self.allow_outer_scalars
                            && !ir.resolutions.capture_cells.contains(&dec) =>
                    {
                        let ty = BulkType::from_ty(&ir.resolutions.decs[dec].ty)?;
                        let input = if let Some(&(inp, _)) = self.outer_scalars.get(&dec) {
                            inp
                        } else {
                            let inp = self.add_input(
                                BulkInputKind::Scalar(ty),
                                std::slice::from_ref(expr),
                            )?;
                            self.outer_scalars.insert(dec, (inp, ty));
                            inp
                        };
                        let dst = self.emit_load_input(input)?;
                        Some((dst, ty))
                    }
                    _ => None,
                }
            }
            ExprKind::Block(b) => {
                let mut local_env = env.clone();
                for stmt in &b.body {
                    let StmtKind::Let(l) = stmt.kind() else {
                        return None;
                    };
                    if l.else_branch.is_some() || !matches!(l.left.kind(), PatKind::Ident(_)) {
                        return None;
                    }
                    let dec = self.ir.try_node_dec(l.left.id())?;
                    if self.ir.resolutions.capture_cells.contains(&dec) {
                        return None;
                    }
                    self.scoped_decs.insert(dec);
                    let val = self.lower_expr(&l.right, &local_env, depth, loc)?;
                    local_env.insert(dec, val);
                }
                let yielded = b.yielded_expr.as_ref()?;
                self.lower_expr(yielded, &local_env, depth, loc)
            }
            ExprKind::Unary(u) => {
                let (src, ty) = self.lower_expr(&u.right, env, depth, loc)?;
                match (u.op, ty) {
                    (ParseUnaryOp::Negative, BulkType::Int) => {
                        let dst = self.alloc_reg()?;
                        self.push_step_at(
                            BulkStep::IntUnary {
                                dst,
                                op: BulkIntUnary::Neg,
                                src,
                            },
                            loc,
                        )?;
                        Some((dst, BulkType::Int))
                    }
                    (ParseUnaryOp::Positive, BulkType::Int) => {
                        let dst = self.alloc_reg()?;
                        self.push_step_at(
                            BulkStep::IntUnary {
                                dst,
                                op: BulkIntUnary::Pos,
                                src,
                            },
                            loc,
                        )?;
                        Some((dst, BulkType::Int))
                    }
                    (ParseUnaryOp::BitwiseNot, BulkType::Int) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::IntUnary {
                            dst,
                            op: BulkIntUnary::BitNot,
                            src,
                        })?;
                        Some((dst, BulkType::Int))
                    }
                    (ParseUnaryOp::Negative, BulkType::Float) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::FloatUnary {
                            dst,
                            op: BulkFloatUnary::Neg,
                            src,
                            native: None,
                        })?;
                        Some((dst, BulkType::Float))
                    }
                    (ParseUnaryOp::Positive, BulkType::Float) => Some((src, BulkType::Float)),
                    (ParseUnaryOp::Not, BulkType::Bool) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::BoolNot { dst, src })?;
                        Some((dst, BulkType::Bool))
                    }
                    _ => None,
                }
            }
            ExprKind::Evaluation(ev) => {
                let (lr, lt) = self.lower_expr(&ev.left, env, depth, loc)?;
                let (rr, rt) = self.lower_expr(&ev.right, env, depth, loc)?;
                match (lt, rt) {
                    (BulkType::Int, BulkType::Int) => {
                        if ev.op == EvaluationOp::Divide {
                            let dst = self.alloc_reg()?;
                            self.push_step(BulkStep::IntDivFloat {
                                dst,
                                lhs: lr,
                                rhs: rr,
                            })?;
                            return Some((dst, BulkType::Float));
                        }
                        let op = match ev.op {
                            EvaluationOp::Plus => BulkIntBin::Add,
                            EvaluationOp::Minus => BulkIntBin::Sub,
                            EvaluationOp::Multiply => BulkIntBin::Mul,
                            EvaluationOp::Div | EvaluationOp::Obelus => BulkIntBin::IDiv,
                            EvaluationOp::Modulo => BulkIntBin::Mod,
                            EvaluationOp::And => BulkIntBin::BitAnd,
                            EvaluationOp::Or => BulkIntBin::BitOr,
                            EvaluationOp::Xor => BulkIntBin::BitXor,
                            EvaluationOp::Nand => BulkIntBin::Nand,
                            EvaluationOp::Nor => BulkIntBin::Nor,
                            EvaluationOp::BitShiftLeft => BulkIntBin::Shl,
                            EvaluationOp::BitShiftRight => BulkIntBin::Shr,
                            _ => return None,
                        };
                        let dst = self.alloc_reg()?;
                        self.push_step_at(
                            BulkStep::IntBin {
                                dst,
                                op,
                                lhs: lr,
                                rhs: rr,
                            },
                            loc,
                        )?;
                        Some((dst, BulkType::Int))
                    }
                    (BulkType::Float, BulkType::Float)
                    | (BulkType::Float, BulkType::Int)
                    | (BulkType::Int, BulkType::Float) => {
                        let op = match ev.op {
                            EvaluationOp::Plus => BulkFloatBin::Add,
                            EvaluationOp::Minus => BulkFloatBin::Sub,
                            EvaluationOp::Multiply => BulkFloatBin::Mul,
                            EvaluationOp::Divide => BulkFloatBin::Div,
                            EvaluationOp::Div | EvaluationOp::Obelus => BulkFloatBin::IDiv,
                            EvaluationOp::Modulo => BulkFloatBin::Mod,
                            _ => return None,
                        };
                        let fl = self.promote_to_float(lr, lt)?;
                        let fr = self.promote_to_float(rr, rt)?;
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::FloatBin {
                            dst,
                            op,
                            lhs: fl,
                            rhs: fr,
                            native: None,
                        })?;
                        Some((dst, BulkType::Float))
                    }
                    (BulkType::Bool, BulkType::Bool) => {
                        let op = match ev.op {
                            EvaluationOp::And => BulkBoolBin::And,
                            EvaluationOp::Or => BulkBoolBin::Or,
                            EvaluationOp::Xor => BulkBoolBin::Xor,
                            EvaluationOp::Nand => BulkBoolBin::Nand,
                            EvaluationOp::Nor => BulkBoolBin::Nor,
                            _ => return None,
                        };
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::BoolBin {
                            dst,
                            op,
                            lhs: lr,
                            rhs: rr,
                        })?;
                        Some((dst, BulkType::Bool))
                    }
                    _ => None,
                }
            }
            ExprKind::Equality(eq) => {
                let (lr, lt) = self.lower_expr(&eq.left, env, depth, loc)?;
                let (rr, rt) = self.lower_expr(&eq.right, env, depth, loc)?;
                let cmp = match eq.op {
                    EqualityOp::Equal => BulkCmp::Eq,
                    EqualityOp::NotEqual => BulkCmp::Ne,
                    EqualityOp::Less => BulkCmp::Lt,
                    EqualityOp::LessOrEqual => BulkCmp::Le,
                    EqualityOp::Greater => BulkCmp::Gt,
                    EqualityOp::GreaterOrEqual => BulkCmp::Ge,
                };
                match (lt, rt) {
                    (BulkType::Int, BulkType::Int) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::IntCmp {
                            dst,
                            op: cmp,
                            lhs: lr,
                            rhs: rr,
                        })?;
                        Some((dst, BulkType::Bool))
                    }
                    (BulkType::Float, BulkType::Float)
                    | (BulkType::Float, BulkType::Int)
                    | (BulkType::Int, BulkType::Float) => {
                        let fl = self.promote_to_float(lr, lt)?;
                        let fr = self.promote_to_float(rr, rt)?;
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::FloatCmp {
                            dst,
                            op: cmp,
                            lhs: fl,
                            rhs: fr,
                        })?;
                        Some((dst, BulkType::Bool))
                    }
                    (BulkType::Bool, BulkType::Bool) => {
                        let op = match cmp {
                            BulkCmp::Eq => BulkBoolBin::Eq,
                            BulkCmp::Ne => BulkBoolBin::Ne,
                            _ => return None,
                        };
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::BoolBin {
                            dst,
                            op,
                            lhs: lr,
                            rhs: rr,
                        })?;
                        Some((dst, BulkType::Bool))
                    }
                    _ => None,
                }
            }
            ExprKind::Logical(log) => {
                self.has_branch = true;
                let (lr, lt) = self.lower_expr(&log.left, env, depth, loc)?;
                if lt != BulkType::Bool {
                    return None;
                }
                let out = self.alloc_reg()?;
                match log.op {
                    LogicalOp::And => {
                        let j_false = self.push_step(BulkStep::JumpIfFalse {
                            cond: lr,
                            target: 0,
                        })?;
                        let (rr, rt) = self.lower_expr(&log.right, env, depth, loc)?;
                        if rt != BulkType::Bool {
                            return None;
                        }
                        self.push_step(BulkStep::Move { dst: out, src: rr })?;
                        let j_end = self.push_step(BulkStep::Jump { target: 0 })?;
                        let false_pc = self.steps.len() as u16;
                        self.push_step(BulkStep::ConstBool {
                            dst: out,
                            val: false,
                        })?;
                        let end_pc = self.steps.len() as u16;
                        self.steps[j_false as usize] = BulkStep::JumpIfFalse {
                            cond: lr,
                            target: false_pc,
                        };
                        self.steps[j_end as usize] = BulkStep::Jump { target: end_pc };
                        Some((out, BulkType::Bool))
                    }
                    LogicalOp::Or => {
                        let j_rhs = self.push_step(BulkStep::JumpIfFalse {
                            cond: lr,
                            target: 0,
                        })?;
                        self.push_step(BulkStep::ConstBool {
                            dst: out,
                            val: true,
                        })?;
                        let j_end = self.push_step(BulkStep::Jump { target: 0 })?;
                        let rhs_pc = self.steps.len() as u16;
                        let (rr, rt) = self.lower_expr(&log.right, env, depth, loc)?;
                        if rt != BulkType::Bool {
                            return None;
                        }
                        self.push_step(BulkStep::Move { dst: out, src: rr })?;
                        let end_pc = self.steps.len() as u16;
                        self.steps[j_rhs as usize] = BulkStep::JumpIfFalse {
                            cond: lr,
                            target: rhs_pc,
                        };
                        self.steps[j_end as usize] = BulkStep::Jump { target: end_pc };
                        Some((out, BulkType::Bool))
                    }
                }
            }
            ExprKind::If(if_e) => {
                if if_e.binding.is_some() {
                    return None;
                }
                let else_e = if_e.else_expr.as_ref()?;
                self.has_branch = true;
                let (cond, cty) = self.lower_expr(&if_e.condition, env, depth, loc)?;
                if cty != BulkType::Bool {
                    return None;
                }
                let out = self.alloc_reg()?;
                let j_else = self.push_step(BulkStep::JumpIfFalse { cond, target: 0 })?;
                let (tr, tt) = self.lower_expr(&if_e.main_body, env, depth, loc)?;
                self.push_step(BulkStep::Move { dst: out, src: tr })?;
                let j_end = self.push_step(BulkStep::Jump { target: 0 })?;
                let else_pc = self.steps.len() as u16;
                let (er, et) = self.lower_expr(else_e, env, depth, loc)?;
                if tt != et {
                    return None;
                }
                self.push_step(BulkStep::Move { dst: out, src: er })?;
                let end_pc = self.steps.len() as u16;
                self.steps[j_else as usize] = BulkStep::JumpIfFalse {
                    cond,
                    target: else_pc,
                };
                self.steps[j_end as usize] = BulkStep::Jump { target: end_pc };
                Some((out, tt))
            }
            ExprKind::Access(Access::Square {
                left,
                key,
                kind: AccessKind::Direct,
            }) => {
                let matched = self.axis_ctx.as_ref().and_then(|axis| {
                    // Leading gather: `src[ids[$lane mod ids.len()]]`
                    if let ExprKind::Ident(_) = left.kind()
                        && let Some(src_dec) = ir.try_node_dec(left.id())
                        && let Some(ids_key) = match_axis_lane_read(ir, key, axis.lane_param)
                        && let Some(&pair) = axis.gathers.get(&(src_dec, ids_key))
                    {
                        return Some(pair);
                    }
                    // Direct 1D axis read: `arr[$lane mod arr.len()]`
                    if let Some(arr_key) = match_axis_lane_read(ir, expr, axis.lane_param)
                        && let Some(&pair) = axis.arrays.get(&arr_key)
                    {
                        return Some(pair);
                    }
                    None
                });
                if let Some((inp, ty)) = matched {
                    let dst = self.emit_load_input(inp)?;
                    return Some((dst, ty));
                }
                // Direct bounds-checked read from an outer local/global 1D numeric/bool array:
                // `arr[idx_expr]` where `idx_expr: int`.
                let (inp, elem_ty) = self.get_or_add_outer_array(left, env)?;
                let (idx_reg, idx_ty) = self.lower_expr(key, env, depth, loc)?;
                if idx_ty != BulkType::Int {
                    return None;
                }
                let dst = self.alloc_reg()?;
                self.push_step_at(
                    BulkStep::IndexArray {
                        dst,
                        input: inp,
                        idx: idx_reg,
                    },
                    loc,
                )?;
                Some((dst, elem_ty))
            }
            ExprKind::Call(call) => self.lower_call(id, call, env, depth, loc),
            _ => None,
        }
    }

    fn lower_call(
        &mut self,
        call_id: NodeId,
        call: &Call,
        env: &HashMap<DecId, (u16, BulkType)>,
        depth: usize,
        call_loc: Location,
    ) -> Option<(u16, BulkType)> {
        let ir = self.ir;
        if ir.resolutions.multi_calls.contains_key(&call_id)
            || ir.resolutions.inout_calls.contains(&call_id)
            || ir.resolutions.self_place_mints.contains_key(&call_id)
            || call.arguments.iter().any(|a| a.name.is_some())
        {
            return None;
        }
        // Built-in pure numeric scalar methods (`x.to_float()`, `x.to_int()`, `x.sqrt()`,
        // `x.abs()`, `x.floor()`, `x.ceil()`, `x.round()`, `x.min(y)`, `x.max(y)`).
        if let ExprKind::Access(Access::Dot {
            left,
            right: _,
            kind: AccessKind::Direct,
        }) = call.left.kind()
        {
            let dec = ir.try_node_dec(call.left.id())?;
            let ResolvedDeclKind::Item {
                native: Some(nid),
                takes_self: true,
                ..
            } = ir.resolutions.decs[dec].kind
            else {
                return None;
            };
            // Pure `.len()` on an outer local/global 1D array (`xs.len()`).
            if call.arguments.is_empty()
                && ir.intrinsics.get(&nid) == Some(&api::Intrinsic::Len)
                && let Some(inp) = self.get_or_add_outer_len(left, env)
            {
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::ArrayLen { dst, input: inp })?;
                return Some((dst, BulkType::Int));
            }
            let (recv, rty) = self.lower_expr(left, env, depth, call_loc)?;
            if let Some(&intrinsic) = ir.intrinsics.get(&nid) {
                if !call.arguments.is_empty() {
                    return None;
                }
                return match (intrinsic, rty) {
                    (api::Intrinsic::ToFloat, BulkType::Int) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::IntToFloat { dst, src: recv })?;
                        Some((dst, BulkType::Float))
                    }
                    (api::Intrinsic::ToInt, BulkType::Float) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::FloatToInt { dst, src: recv })?;
                        Some((dst, BulkType::Int))
                    }
                    (api::Intrinsic::Sqrt, BulkType::Float) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::FloatUnary {
                            dst,
                            op: BulkFloatUnary::Sqrt,
                            src: recv,
                            native: Some(nid),
                        })?;
                        Some((dst, BulkType::Float))
                    }
                    _ => None,
                };
            }
            let name = ir.resolutions.decs[dec].name.as_str();
            match (rty, name, call.arguments.as_slice()) {
                (BulkType::Int, "abs", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step_at(
                        BulkStep::IntUnary {
                            dst,
                            op: BulkIntUnary::Pos,
                            src: recv,
                        },
                        call_loc,
                    )?;
                    return Some((dst, BulkType::Int));
                }
                (BulkType::Float, "abs", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Abs,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "floor", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Floor,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "ceil", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Ceil,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "round", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Round,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "sin", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Sin,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "cos", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Cos,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "tan", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Tan,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "exp", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Exp,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "ln", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Ln,
                        src: recv,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "pow", [arg]) => {
                    let (ar, at) = self.lower_expr(&arg.value, env, depth, call_loc)?;
                    let fa = self.promote_to_float(ar, at)?;
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatBin {
                        dst,
                        op: BulkFloatBin::Pow,
                        lhs: recv,
                        rhs: fa,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "min" | "max", [arg]) => {
                    let (ar, at) = self.lower_expr(&arg.value, env, depth, call_loc)?;
                    let fa = self.promote_to_float(ar, at)?;
                    let op = if name == "min" {
                        BulkFloatBin::Min
                    } else {
                        BulkFloatBin::Max
                    };
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatBin {
                        dst,
                        op,
                        lhs: recv,
                        rhs: fa,
                        native: Some(nid),
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Int, "min" | "max", [arg]) => {
                    let (ar, at) = self.lower_expr(&arg.value, env, depth, call_loc)?;
                    if at != BulkType::Int {
                        return None;
                    }
                    let op = if name == "min" {
                        BulkIntBin::Min
                    } else {
                        BulkIntBin::Max
                    };
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::IntBin {
                        dst,
                        op,
                        lhs: recv,
                        rhs: ar,
                    })?;
                    return Some((dst, BulkType::Int));
                }
                _ => return None,
            }
        }

        // Pure scalar helper function call (direct Ident or module::fn path).
        if !matches!(
            call.left.kind(),
            ExprKind::Ident(_) | ExprKind::Access(Access::DoubleColon { .. })
        ) {
            return None;
        }
        let dec = ir.try_node_dec(call.left.id())?;
        let callee = ir.bulk_fns.get(&dec)?;
        if call.arguments.len() != callee.params.len() {
            return None;
        }
        self.inlined_user_call = true;
        let mut callee_env = HashMap::with_capacity(callee.params.len());
        for (arg, &(pdec, pty)) in call.arguments.iter().zip(&callee.params) {
            let (areg, aty) = self.lower_expr(&arg.value, env, depth, call_loc)?;
            if aty != pty {
                return None;
            }
            callee_env.insert(pdec, (areg, aty));
        }
        let saved_allow = self.allow_outer_scalars;
        let saved_axis = self.axis_ctx.take();
        // Inside a named top-level function body, only its own parameters, local lets,
        // and compile-time constants are in scope (never caller locals or axis indices).
        self.allow_outer_scalars = false;
        self.inline_stack.push(BulkInlineFrame {
            function: callee.name.clone(),
            call_loc,
        });
        let out = self.lower_expr(&callee.body, &callee_env, depth + 1, call_loc);
        self.inline_stack.pop();
        self.allow_outer_scalars = saved_allow;
        self.axis_ctx = saved_axis;
        let (rreg, rty) = out?;
        if rty != callee.ret {
            return None;
        }
        Some((rreg, rty))
    }

    fn lower_callback(
        &mut self,
        cb: &Expr,
        arg_regs: &[(u16, BulkType)],
        cur_loc: Location,
    ) -> Option<(u16, BulkType)> {
        let ir = self.ir;
        let cb_loc = if cb.location().is_synthetic() {
            cur_loc
        } else {
            cb.location()
        };
        let cb = ir.resolutions.rewrites.get(&cb.id()).unwrap_or(cb);
        let cb_loc = if cb.location().is_synthetic() {
            cb_loc
        } else {
            cb.location()
        };
        match cb.kind() {
            ExprKind::Closure(cl) => self.lower_closure(cl, arg_regs, cb_loc),
            ExprKind::Ident(_) | ExprKind::Access(Access::DoubleColon { .. }) => {
                let dec = ir.try_node_dec(cb.id())?;
                let callee = ir.bulk_fns.get(&dec)?;
                if callee.params.len() != arg_regs.len() {
                    return None;
                }
                let mut callee_env = HashMap::with_capacity(callee.params.len());
                for (&(pdec, pty), &(areg, aty)) in callee.params.iter().zip(arg_regs) {
                    if pty != aty {
                        return None;
                    }
                    callee_env.insert(pdec, (areg, aty));
                }
                let saved_allow = self.allow_outer_scalars;
                self.allow_outer_scalars = false;
                self.inline_stack.push(BulkInlineFrame {
                    function: callee.name.clone(),
                    call_loc: cb_loc,
                });
                let out = self.lower_expr(&callee.body, &callee_env, 1, cb_loc);
                self.inline_stack.pop();
                self.allow_outer_scalars = saved_allow;
                let (rreg, rty) = out?;
                if rty != callee.ret {
                    return None;
                }
                Some((rreg, rty))
            }
            _ => None,
        }
    }

    fn lower_closure(
        &mut self,
        cl: &Closure,
        arg_regs: &[(u16, BulkType)],
        cur_loc: Location,
    ) -> Option<(u16, BulkType)> {
        if cl.parameters.len() != arg_regs.len() {
            return None;
        }
        let mut env = HashMap::with_capacity(cl.parameters.len());
        for (binding, &(areg, aty)) in cl.parameters.iter().zip(arg_regs) {
            if binding.optional
                || binding.rest
                || binding.right.is_some()
                || !binding.wheres.is_empty()
                || !matches!(binding.left.kind(), PatKind::Ident(_))
            {
                return None;
            }
            let pdec = self.ir.try_node_dec(binding.left.id())?;
            if self.ir.resolutions.capture_cells.contains(&pdec) {
                return None;
            }
            self.scoped_decs.insert(pdec);
            env.insert(pdec, (areg, aty));
        }
        self.lower_expr(&cl.body, &env, 0, cur_loc)
    }

    fn lower_collect_body(
        &mut self,
        expr: &Expr,
        env: &HashMap<DecId, (u16, BulkType)>,
        cur_loc: Location,
    ) -> Option<(u16, BulkType)> {
        let ir = self.ir;
        let id = expr.id();
        let loc = if expr.location().is_synthetic() {
            cur_loc
        } else {
            expr.location()
        };
        if ir.resolutions.sign_negs.contains(&id)
            || ir.resolutions.dec_literals.contains(&id)
            || ir.resolutions.dec_scales.contains_key(&id)
            || ir.resolutions.index_from_end.contains(&id)
            || ir.resolutions.op_decs.contains_key(&id)
            || ir.resolutions.pact_ops.contains_key(&id)
            || ir.resolutions.flip_args.contains_key(&id)
        {
            return None;
        }
        if let Some(rewritten) = ir.resolutions.rewrites.get(&id) {
            return self.lower_collect_body(rewritten, env, loc);
        }
        match expr.kind() {
            ExprKind::Grouping(g) => self.lower_collect_body(&g.inner, env, loc),
            ExprKind::Collect(c) => self.lower_expr(&c.value, env, 0, loc),
            ExprKind::Block(b) => {
                let mut local_env = env.clone();
                let (lets, tail) = match &b.yielded_expr {
                    Some(y) => (b.body.as_slice(), y),
                    None => {
                        let (last, rest) = b.body.split_last()?;
                        let StmtKind::Expr(last_e) = last.kind() else {
                            return None;
                        };
                        (rest, last_e)
                    }
                };
                for stmt in lets {
                    let StmtKind::Let(l) = stmt.kind() else {
                        return None;
                    };
                    if l.else_branch.is_some() || !matches!(l.left.kind(), PatKind::Ident(_)) {
                        return None;
                    }
                    let dec = self.ir.try_node_dec(l.left.id())?;
                    if self.ir.resolutions.capture_cells.contains(&dec) {
                        return None;
                    }
                    self.scoped_decs.insert(dec);
                    let val = self.lower_expr(&l.right, &local_env, 0, loc)?;
                    local_env.insert(dec, val);
                }
                self.lower_collect_body(tail, &local_env, loc)
            }
            ExprKind::If(if_e) => {
                // Guarded/filtered `for ... if cond collect ...` (`else_expr.is_none()`) has
                // variable output length and falls back to scalar lowering so memory/op budgets
                // stay exact. Only unconditional two-sided `if c { collect a } else { collect b }`
                // is eligible here.
                if if_e.binding.is_some() {
                    return None;
                }
                let else_e = if_e.else_expr.as_ref()?;
                self.has_branch = true;
                let (cond, cty) = self.lower_expr(&if_e.condition, env, 0, loc)?;
                if cty != BulkType::Bool {
                    return None;
                }
                let out = self.alloc_reg()?;
                let j_else = self.push_step(BulkStep::JumpIfFalse { cond, target: 0 })?;
                let (tr, tt) = self.lower_collect_body(&if_e.main_body, env, loc)?;
                self.push_step(BulkStep::Move { dst: out, src: tr })?;
                let j_end = self.push_step(BulkStep::Jump { target: 0 })?;
                let else_pc = self.steps.len() as u16;
                let (er, et) = self.lower_collect_body(else_e, env, loc)?;
                if tt != et {
                    return None;
                }
                self.push_step(BulkStep::Move { dst: out, src: er })?;
                let end_pc = self.steps.len() as u16;
                self.steps[j_else as usize] = BulkStep::JumpIfFalse {
                    cond,
                    target: else_pc,
                };
                self.steps[j_end as usize] = BulkStep::Jump { target: end_pc };
                Some((out, tt))
            }
            _ => None,
        }
    }

    fn finish(self, result_reg: u16, output: BulkType, reuse_input: Option<u8>) -> (BulkPlan, Vec<Expr>) {
        (
            BulkPlan {
                inputs: self.inputs,
                output,
                reuse_input,
                num_regs: self.next_reg,
                result_reg,
                steps: self.steps,
                has_branch: self.has_branch,
                step_sites: self.step_sites,
            },
            self.runtime_args,
        )
    }
}

fn elem_bulk_type(ir: &Ir, expr: &Expr) -> Option<BulkType> {
    match ir.resolutions.node_ty(&expr.id())? {
        Ty::Array(inner, _) => BulkType::from_ty(inner),
        _ => None,
    }
}

fn emit_plan_with_args(
    ir: &mut Ir,
    plan: BulkPlan,
    runtime_args: Vec<Expr>,
) -> Option<(InstId, Vec<InstId>)> {
    let mut lowered_args = Vec::with_capacity(runtime_args.len());
    for arg in &runtime_args {
        lowered_args.push(arg.lower(ir)?);
    }
    let plan_id = ir.intern_bulk_plan(plan);
    let inst = ir.current().bulk_eval(plan_id, lowered_args.clone());
    Some((inst, lowered_args))
}

fn emit_plan(ir: &mut Ir, plan: BulkPlan, runtime_args: Vec<Expr>) -> Option<InstId> {
    emit_plan_with_args(ir, plan, runtime_args).map(|(inst, _)| inst)
}

/// Already-evaluated iterator values from `try_lower_bulk_for_collect` so a cold
/// step-debugger fallback loop reuses the exact runtime iterator without
/// re-evaluating side-effecting iterator expressions.
pub(crate) enum BulkForDriver {
    Range {
        start: InstId,
        end: InstId,
        inclusive: bool,
    },
    Count {
        bound: InstId,
    },
    Seq {
        seq: InstId,
    },
}

pub(crate) struct BulkForLowered {
    pub inst: InstId,
    pub inlined_user_call: bool,
    pub driver: BulkForDriver,
}

/// Intercept point 1: Unary lifted scalar calls (`add1(xs)`, `f(g(xs))`) and pure
/// numeric `.map(...)` chains (`xs.map(|x| x + 1)`).
pub(crate) fn try_lower_bulk_map(
    ir: &mut Ir,
    src_expr: &Expr,
    stage_cbs: &[&Expr],
    consumer_cb: &Expr,
    reuse: bool,
) -> Option<InstId> {
    if ir.debug {
        return None;
    }
    let src_ty = elem_bulk_type(ir, src_expr)?;
    if !src_ty.is_numeric() {
        return None;
    }
    let root_loc = ir.current_loc;
    let built = {
        let mut b = BulkBuilder::new(ir, true);
        let inp = b.add_input(BulkInputKind::Array(src_ty), std::slice::from_ref(src_expr))?;
        let mut cur = (b.emit_load_input(inp)?, src_ty);
        for cb in stage_cbs {
            cur = b.lower_callback(cb, &[cur], root_loc)?;
        }
        let (res_reg, out_ty) = b.lower_callback(consumer_cb, &[cur], root_loc)?;
        if !out_ty.is_numeric() {
            return None;
        }
        let reuse_input = (reuse && out_ty == src_ty).then_some(0u8);
        b.finish(res_reg, out_ty, reuse_input)
    };
    emit_plan(ir, built.0, built.1)
}

/// Intercept point 2: Binary lifted broadcast calls (`__broadcast_pair(a, b, f)`).
/// Unwraps a synthetic `[scalar]` singleton wrapper on either side (when the other side
/// stays an array) to eliminate the temporary singleton allocation.
pub(crate) fn try_lower_bulk_broadcast(
    ir: &mut Ir,
    call_id: NodeId,
    arg_a: &Expr,
    arg_b: &Expr,
    arg_f: &Expr,
) -> Option<InstId> {
    if ir.debug {
        return None;
    }
    let out_ty = match ir.resolutions.node_ty(&call_id)? {
        Ty::Array(inner, _) => BulkType::from_ty(inner)?,
        _ => return None,
    };
    if !out_ty.is_numeric() {
        return None;
    }
    let ta = elem_bulk_type(ir, arg_a)?;
    let tb = elem_bulk_type(ir, arg_b)?;
    if !ta.is_numeric() && !tb.is_numeric() {
        return None;
    }

    fn scalar_expr_bulk_type(ir: &Ir, expr: &Expr) -> Option<BulkType> {
        if ir.resolutions.dec_literals.contains(&expr.id()) {
            return None;
        }
        if let Some(ty) = ir.resolutions.node_ty(&expr.id()) {
            return BulkType::from_ty(ty);
        }
        match expr.kind() {
            ExprKind::Literal(Literal::Int(_))
                if ir.resolutions.int_as_float.contains(&expr.id()) =>
            {
                Some(BulkType::Float)
            }
            ExprKind::Literal(Literal::Int(_) | Literal::Hex(_)) => Some(BulkType::Int),
            ExprKind::Literal(Literal::Float(_)) => Some(BulkType::Float),
            ExprKind::Literal(Literal::True | Literal::False) => Some(BulkType::Bool),
            _ => None,
        }
    }

    fn unwrap_singleton<'a>(ir: &Ir, expr: &'a Expr, ty: BulkType) -> Option<&'a Expr> {
        if ir.resolutions.rewrites.contains_key(&expr.id()) {
            return None;
        }
        let ExprKind::Literal(Literal::Array(items)) = expr.kind() else {
            return None;
        };
        if items.len() != 1 {
            return None;
        }
        let item = &items[0];
        if ir.resolutions.rewrites.contains_key(&item.id()) {
            return None;
        }
        if scalar_expr_bulk_type(ir, item) == Some(ty) {
            Some(item)
        } else {
            None
        }
    }

    let scalar_a = unwrap_singleton(ir, arg_a, ta);
    let scalar_b = unwrap_singleton(ir, arg_b, tb);
    // Keep at least one Array input so `out_len` is always well-defined (e.g. `add([1], [2])`).
    let (kind_a, expr_a, kind_b, expr_b) = match (scalar_a, scalar_b) {
        (Some(sa), None) => (
            BulkInputKind::Scalar(ta),
            sa,
            BulkInputKind::Array(tb),
            arg_b,
        ),
        (None, Some(sb)) => (
            BulkInputKind::Array(ta),
            arg_a,
            BulkInputKind::Scalar(tb),
            sb,
        ),
        _ => (
            BulkInputKind::Array(ta),
            arg_a,
            BulkInputKind::Array(tb),
            arg_b,
        ),
    };

    let root_loc = ir.current_loc;
    let built = {
        let mut b = BulkBuilder::new(ir, true);
        let ia = b.add_input(kind_a, std::slice::from_ref(expr_a))?;
        let ib = b.add_input(kind_b, std::slice::from_ref(expr_b))?;
        let ra = b.emit_load_input(ia)?;
        let rb = b.emit_load_input(ib)?;
        let (res_reg, res_ty) = b.lower_callback(arg_f, &[(ra, ta), (rb, tb)], root_loc)?;
        if res_ty != out_ty {
            return None;
        }
        b.finish(res_reg, out_ty, None)
    };
    emit_plan(ir, built.0, built.1)
}

fn axis_key_of(ir: &Ir, expr: &Expr) -> Option<AxisKey> {
    match expr.kind() {
        ExprKind::Ident(_) => Some(AxisKey::Ident(ir.try_node_dec(expr.id())?)),
        ExprKind::Call(c)
            if c.left.as_ident().is_some_and(|n| n.lexeme == "__axis_at")
                && c.arguments.len() == 2
                && c.arguments.iter().all(|a| a.name.is_none())
                && matches!(c.arguments[0].value.kind(), ExprKind::Ident(_))
                && matches!(c.arguments[1].value.kind(), ExprKind::Ident(_)) =>
        {
            let base = ir.try_node_dec(c.arguments[0].value.id())?;
            let idx = ir.try_node_dec(c.arguments[1].value.id())?;
            Some(AxisKey::AxisAt(base, idx))
        }
        _ => None,
    }
}

/// Match `arr[$lane mod arr.len()]` emitted by `solve::lane_tree`.
fn match_axis_lane_read(ir: &Ir, expr: &Expr, lane_param: DecId) -> Option<AxisKey> {
    let ExprKind::Access(Access::Square {
        left,
        key,
        kind: AccessKind::Direct,
    }) = expr.kind()
    else {
        return None;
    };
    let arr_key = axis_key_of(ir, left)?;
    let ExprKind::Evaluation(ev) = key.kind() else {
        return None;
    };
    if ev.op != EvaluationOp::Modulo {
        return None;
    }
    if !matches!(ev.left.kind(), ExprKind::Ident(_))
        || ir.try_node_dec(ev.left.id()) != Some(lane_param)
    {
        return None;
    }
    let ExprKind::Call(len_call) = ev.right.kind() else {
        return None;
    };
    if !len_call.arguments.is_empty() {
        return None;
    }
    let ExprKind::Access(Access::Dot {
        left: len_recv,
        right: len_name,
        kind: AccessKind::Direct,
    }) = len_call.left.kind()
    else {
        return None;
    };
    if !len_name.as_ident().is_some_and(|i| i.lexeme == "len") {
        return None;
    }
    if axis_key_of(ir, len_recv)? != arr_key {
        return None;
    }
    Some(arr_key)
}

fn collect_axis_size(
    ir: &Ir,
    expr: &Expr,
    b: &mut BulkBuilder<'_>,
    arrays: &mut HashMap<AxisKey, (u16, BulkType)>,
    gathers: &mut HashMap<(DecId, AxisKey), (u16, BulkType)>,
) -> Option<()> {
    let ExprKind::Call(c) = expr.kind() else {
        return None;
    };
    let name = c.left.as_ident()?.lexeme.as_str();
    match (name, c.arguments.as_slice()) {
        ("__axis_join", [l, r]) if l.name.is_none() && r.name.is_none() => {
            collect_axis_size(ir, &l.value, b, arrays, gathers)?;
            collect_axis_size(ir, &r.value, b, arrays, gathers)
        }
        ("__axis_size", [arg]) if arg.name.is_none() => {
            let key = axis_key_of(ir, &arg.value)?;
            let ty = elem_bulk_type(ir, &arg.value)?;
            if !ty.is_numeric() {
                return None;
            }
            if !arrays.contains_key(&key) {
                let inp = b.add_input(
                    BulkInputKind::Array(ty),
                    std::slice::from_ref(&arg.value),
                )?;
                arrays.insert(key, (inp, ty));
            }
            Some(())
        }
        ("__axis_checked_size", [src, ids]) if src.name.is_none() && ids.name.is_none() => {
            if !matches!(src.value.kind(), ExprKind::Ident(_)) {
                return None;
            }
            let src_dec = ir.try_node_dec(src.value.id())?;
            let ids_key = axis_key_of(ir, &ids.value)?;
            let elem_ty = elem_bulk_type(ir, &src.value)?;
            let idx_ty = elem_bulk_type(ir, &ids.value)?;
            if !elem_ty.is_numeric() || idx_ty != BulkType::Int {
                return None;
            }
            if !gathers.contains_key(&(src_dec, ids_key)) {
                let inp = b.add_input(
                    BulkInputKind::Gather(elem_ty),
                    &[src.value.clone(), ids.value.clone()],
                )?;
                gathers.insert((src_dec, ids_key), (inp, elem_ty));
            }
            Some(())
        }
        _ => None,
    }
}

/// Intercept point 3: Fused `lane_tree` expressions (`__axis_collect` / `__axis_into`).
pub(crate) fn try_lower_bulk_axis(
    ir: &mut Ir,
    call_id: NodeId,
    dst_reuse: Option<(&Expr, bool)>,
    size_expr: &Expr,
    closure_expr: &Expr,
) -> Option<InstId> {
    if ir.debug {
        return None;
    }
    let out_ty = match ir.resolutions.node_ty(&call_id)? {
        Ty::Array(inner, _) => BulkType::from_ty(inner)?,
        _ => return None,
    };
    if !out_ty.is_numeric() {
        return None;
    }
    let ExprKind::Closure(cl) = closure_expr.kind() else {
        return None;
    };
    if cl.parameters.len() != 1 || !matches!(cl.parameters[0].left.kind(), PatKind::Ident(_)) {
        return None;
    }
    let lane_param = ir.try_node_dec(cl.parameters[0].left.id())?;

    let built = {
        let mut b = BulkBuilder::new(ir, true);
        let mut arrays = HashMap::new();
        let mut gathers = HashMap::new();
        collect_axis_size(ir, size_expr, &mut b, &mut arrays, &mut gathers)?;
        if b.inputs.is_empty() {
            return None;
        }
        let reuse_input = match dst_reuse {
            Some((dst_expr, true)) => {
                let key = axis_key_of(ir, dst_expr)?;
                arrays
                    .get(&key)
                    .and_then(|&(inp, ty)| (ty == out_ty).then_some(inp as u8))
            }
            _ => None,
        };
        b.scoped_decs.insert(lane_param);
        b.axis_ctx = Some(AxisContext {
            lane_param,
            arrays,
            gathers,
        });
        let empty_env = HashMap::new();
        let (res_reg, res_ty) = b.lower_expr(&cl.body, &empty_env, 0, ir.current_loc)?;
        if res_ty != out_ty {
            return None;
        }
        b.finish(res_reg, out_ty, reuse_input)
    };
    emit_plan(ir, built.0, built.1)
}

fn is_plain_int_expr(ir: &Ir, expr: &Expr) -> bool {
    let id = expr.id();
    if ir.resolutions.dec_literals.contains(&id)
        || ir.resolutions.int_as_float.contains(&id)
        || ir.resolutions.dec_scales.contains_key(&id)
    {
        return false;
    }
    match ir.resolutions.node_ty(&id) {
        Some(Ty::Int) => true,
        None => matches!(expr.kind(), ExprKind::Literal(Literal::Int(_) | Literal::Hex(_))),
        _ => false,
    }
}

fn expr_mentions_dec(ir: &Ir, expr: &Expr, target: DecId) -> bool {
    if let Some(rewritten) = ir.resolutions.rewrites.get(&expr.id()) {
        return expr_mentions_dec(ir, rewritten, target);
    }
    match expr.kind() {
        ExprKind::Ident(_) => ir.try_node_dec(expr.id()) == Some(target),
        ExprKind::Grouping(g) => expr_mentions_dec(ir, &g.inner, target),
        ExprKind::Collect(c) => expr_mentions_dec(ir, &c.value, target),
        ExprKind::Unary(u) => expr_mentions_dec(ir, &u.right, target),
        ExprKind::Evaluation(e) => {
            expr_mentions_dec(ir, &e.left, target) || expr_mentions_dec(ir, &e.right, target)
        }
        ExprKind::Equality(e) => {
            expr_mentions_dec(ir, &e.left, target) || expr_mentions_dec(ir, &e.right, target)
        }
        ExprKind::Logical(l) => {
            expr_mentions_dec(ir, &l.left, target) || expr_mentions_dec(ir, &l.right, target)
        }
        ExprKind::If(i) => {
            expr_mentions_dec(ir, &i.condition, target)
                || expr_mentions_dec(ir, &i.main_body, target)
                || i.else_expr
                    .as_ref()
                    .is_some_and(|e| expr_mentions_dec(ir, e, target))
        }
        ExprKind::Block(b) => {
            b.body.iter().any(|s| match s.kind() {
                StmtKind::Let(l) => expr_mentions_dec(ir, &l.right, target),
                StmtKind::Expr(e) => expr_mentions_dec(ir, e, target),
                _ => false,
            }) || b
                .yielded_expr
                .as_ref()
                .is_some_and(|y| expr_mentions_dec(ir, y, target))
        }
        ExprKind::Access(Access::Square { left, key, .. }) => {
            expr_mentions_dec(ir, left, target) || expr_mentions_dec(ir, key, target)
        }
        ExprKind::Access(Access::Dot { left, .. }) => expr_mentions_dec(ir, left, target),
        ExprKind::Call(c) => {
            expr_mentions_dec(ir, &c.left, target)
                || c.arguments
                    .iter()
                    .any(|a| expr_mentions_dec(ir, &a.value, target))
        }
        _ => false,
    }
}

/// Intercept point 4: Unconditional pure numeric `for ... collect` comprehensions
/// (`for i in a..b collect e`, `for i in a..=b collect e`, `for i in n collect e`,
/// `for x in xs collect e`, and `[e for x in xs]` list comprehensions).
///
/// Preserves exact Lina semantics:
/// - Evaluates iterator expression(s) (`start` then `end`, `n`, or `xs`) first, before
///   reading any outer locals/arrays, and checks `end + 1` overflow on `..=` ranges.
/// - Returns a fresh empty array on empty ranges/arrays without executing body expressions.
/// - Preserves checked integer arithmetic, div/mod by zero, shift bounds, array index bounds,
///   lazy short-circuiting/branching, and memory budgets (`check_alloc_n`).
/// - Never mutates or aliases an input array (`reuse_input = None`).
/// - Falls back to scalar lowering on filters, effects, raises, contracts, mutations,
///   generators/dicts/strings, destructuring patterns, or unsupported types/operations.
pub(crate) fn try_lower_bulk_for_collect(
    ir: &mut Ir,
    for_id: NodeId,
    for_expr: &For,
) -> Option<BulkForLowered> {
    if ir.debug {
        return None;
    }
    let out_ty = match ir.resolutions.node_ty(&for_id)? {
        Ty::Array(inner, _) => BulkType::from_ty(inner)?,
        _ => return None,
    };
    if !out_ty.is_numeric() {
        return None;
    }
    let PatKind::Ident(binding_ident) = for_expr.binding.kind() else {
        return None;
    };
    let binding_dec = ir.try_node_dec(for_expr.binding.id());
    match binding_dec {
        Some(dec) => {
            if ir.resolutions.capture_cells.contains(&dec) {
                return None;
            }
        }
        None => {
            if binding_ident.lexeme != "_" {
                return None;
            }
        }
    }

    let (plan, runtime_args, inlined_user_call) = {
        let mut b = BulkBuilder::new(ir, true);
        if let Some(dec) = binding_dec {
            b.scoped_decs.insert(dec);
        }
        let iter_expr = &for_expr.iterator;
        let elem_ty: Option<BulkType> = match iter_expr.kind() {
            ExprKind::Range(Range {
                start,
                end,
                inclusive,
            }) if !ir.resolutions.rewrites.contains_key(&iter_expr.id()) => {
                if !is_plain_int_expr(ir, start) || !is_plain_int_expr(ir, end) {
                    return None;
                }
                b.add_input(
                    BulkInputKind::Range {
                        inclusive: *inclusive,
                    },
                    &[start.clone(), end.clone()],
                )?;
                Some(BulkType::Int)
            }
            _ => {
                let iter_ty = ir.resolutions.node_ty(&iter_expr.id());
                let int_iter = match iter_expr.kind() {
                    ExprKind::Literal(Literal::Int(_))
                        if !ir.resolutions.dec_literals.contains(&iter_expr.id())
                            && !ir.resolutions.int_as_float.contains(&iter_expr.id()) =>
                    {
                        true
                    }
                    ExprKind::Literal(Literal::String(_)) => false,
                    _ => matches!(iter_ty, Some(Ty::Int)),
                };
                if int_iter {
                    b.add_input(BulkInputKind::Count, std::slice::from_ref(iter_expr))?;
                    Some(BulkType::Int)
                } else if let Some(Ty::Array(inner, _)) = iter_ty {
                    if let Some(et) = BulkType::from_ty(inner) {
                        let inp =
                            b.add_input(BulkInputKind::Array(et), std::slice::from_ref(iter_expr))?;
                        if matches!(iter_expr.kind(), ExprKind::Ident(_))
                            && !ir.resolutions.rewrites.contains_key(&iter_expr.id())
                            && let Some(dec) = ir.try_node_dec(iter_expr.id())
                            && !ir.resolutions.capture_cells.contains(&dec)
                            && matches!(
                                ir.resolutions.decs[dec].kind,
                                ResolvedDeclKind::Local | ResolvedDeclKind::Global
                            )
                        {
                            b.outer_arrays.insert(dec, (inp, et));
                        }
                        Some(et)
                    } else {
                        // Keep the original sequence as driver. Only direct field reads can
                        // consume its binding. Whole records fail the scoped_decs guard.
                        if matches!(inner.as_ref(), Ty::Adt(..)) {
                            b.record_driver = binding_dec;
                        } else if binding_dec.is_some_and(|dec| expr_mentions_dec(ir, &for_expr.body, dec)) {
                            return None;
                        }
                        let inp =
                            b.add_input(BulkInputKind::SeqLen, std::slice::from_ref(iter_expr))?;
                        if matches!(iter_expr.kind(), ExprKind::Ident(_))
                            && !ir.resolutions.rewrites.contains_key(&iter_expr.id())
                            && let Some(dec) = ir.try_node_dec(iter_expr.id())
                            && !ir.resolutions.capture_cells.contains(&dec)
                            && matches!(
                                ir.resolutions.decs[dec].kind,
                                ResolvedDeclKind::Local | ResolvedDeclKind::Global
                            )
                        {
                            b.outer_ref_lens.insert(dec, inp);
                        }
                        None
                    }
                } else {
                    return None;
                }
            }
        };

        let mut env = HashMap::new();
        if let (Some(dec), Some(et)) = (binding_dec, elem_ty)
            && expr_mentions_dec(ir, &for_expr.body, dec)
        {
            let r = b.emit_load_input(0)?;
            env.insert(dec, (r, et));
        }

        let (res_reg, res_ty) = b.lower_collect_body(&for_expr.body, &env, ir.current_loc)?;
        if res_ty != out_ty {
            return None;
        }
        let inlined_user_call = b.inlined_user_call;
        let (plan, runtime_args) = b.finish(res_reg, out_ty, None);
        (plan, runtime_args, inlined_user_call)
    };
    let driver_kind = plan.inputs[0];
    let (inst, lowered_args) = emit_plan_with_args(ir, plan, runtime_args)?;
    let driver = match driver_kind {
        BulkInputKind::Range { inclusive } => BulkForDriver::Range {
            start: lowered_args[0],
            end: lowered_args[1],
            inclusive,
        },
        BulkInputKind::Count => BulkForDriver::Count {
            bound: lowered_args[0],
        },
        BulkInputKind::Array(_) | BulkInputKind::SeqLen => BulkForDriver::Seq {
            seq: lowered_args[0],
        },
        _ => unreachable!("try_lower_bulk_for_collect always pushes Range/Count/Array/SeqLen at 0"),
    };
    Some(BulkForLowered {
        inst,
        inlined_user_call,
        driver,
    })
}

fn bulk_type_kind(ty: BulkType) -> OperandKind {
    match ty {
        BulkType::Int => OperandKind::Int,
        BulkType::Float => OperandKind::Float,
        BulkType::Bool => OperandKind::Bool,
    }
}

fn bulk_cmp_binop(op: BulkCmp) -> BinOp {
    match op {
        BulkCmp::Eq => BinOp::Identity,
        BulkCmp::Ne => BinOp::NotEqual,
        BulkCmp::Lt => BinOp::LessThan,
        BulkCmp::Le => BinOp::LessEqual,
        BulkCmp::Gt => BinOp::GreaterThan,
        BulkCmp::Ge => BinOp::GreaterEqual,
    }
}

/// Whether `plan` is a single-driver bulk plan (such as a `for ... collect` comprehension or
/// unary `.map`) whose lane steps can be expanded back to ordinary scalar `Body` IR for
/// backends (such as `wasmgen`) that do not execute `Inst::BulkEval` natively.
fn plan_expandable_to_scalar(plan: &BulkPlan) -> bool {
    if !plan.output.is_numeric() || plan.inputs.is_empty() {
        return false;
    }
    let driver_ok = matches!(
        plan.inputs[0],
        BulkInputKind::Range { .. }
            | BulkInputKind::Count
            | BulkInputKind::Array(_)
            | BulkInputKind::SeqLen
    );
    if !driver_ok {
        return false;
    }
    if !plan.inputs[1..].iter().all(|k| {
        matches!(
            k,
            BulkInputKind::Scalar(_) | BulkInputKind::IndexedArray(_) | BulkInputKind::RefLen
        )
    }) {
        return false;
    }
    for step in &plan.steps {
        match step {
            BulkStep::FloatUnary {
                op:
                    BulkFloatUnary::Floor
                    | BulkFloatUnary::Ceil
                    | BulkFloatUnary::Round
                    | BulkFloatUnary::Sin
                    | BulkFloatUnary::Cos
                    | BulkFloatUnary::Tan
                    | BulkFloatUnary::Exp
                    | BulkFloatUnary::Ln,
                native: None,
                ..
            } => return false,
            BulkStep::FloatBin {
                op: BulkFloatBin::Min | BulkFloatBin::Max | BulkFloatBin::Pow,
                native: None,
                ..
            } => return false,
            _ => {}
        }
    }
    true
}

/// Expand all single-driver `Inst::BulkEval` instructions in `body` back into ordinary
/// scalar `NewArray` + `ForNext` + `Push` IR blocks so backends without native `BulkEval`
/// (notably `wasmgen::wfull::emit_waffle_ir`) preserve full emission parity without
/// altering VM bytecode lowering.
///
/// Returns `None` when `body` contains no expandable `Inst::BulkEval` instructions.
pub fn expand_bulk_eval_body(body: &Body, bulk_plans: &[BulkPlan]) -> Option<Body> {
    let has_expandable = body.blocks.values().any(|blk| {
        blk.stream.iter().any(|&iid| {
            matches!(
                &body.instructions[iid],
                Inst::BulkEval { plan, .. }
                    if bulk_plans
                        .get(*plan as usize)
                        .is_some_and(plan_expandable_to_scalar)
            )
        })
    });
    if !has_expandable {
        return None;
    }

    let mut out = body.clone();
    // Strip VM step-debugger cold fallback blocks before expanding BulkEval for
    // AOT/Wasm backends: they never execute `Vm::debug_step` redirects, and
    // removing the dead cold blocks keeps `Phi` predecessors clean.
    if !out.step_fallbacks.is_empty() {
        out.step_fallbacks.clear();
        let mut reachable = HashSet::new();
        let mut work = vec![BlockId::ZERO];
        while let Some(b) = work.pop() {
            if !reachable.insert(b) {
                continue;
            }
            for &iid in &out.blocks[b].stream {
                match &out.instructions[iid] {
                    Inst::Jump { target }
                    | Inst::JumpIfFalse { target, .. }
                    | Inst::ForNext { target, .. } => work.push(*target),
                    Inst::Switch { table, default, .. } => {
                        work.extend(table.iter().copied());
                        work.push(*default);
                    }
                    _ => {}
                }
            }
        }
        for (bid, blk) in out.blocks.iter_mut() {
            if !reachable.contains(&bid) {
                blk.stream.clear();
            }
        }
        for (_, inst) in out.instructions.iter_mut() {
            if let Inst::Phi(branches) = inst {
                branches.retain(|(pred, _)| reachable.contains(pred));
            }
        }
    }
    loop {
        let mut found: Option<(BlockId, usize, InstId, u32, Vec<InstId>)> = None;
        'scan: for (bid, blk) in out.blocks.iter() {
            for (pos, &iid) in blk.stream.iter().enumerate() {
                if let Inst::BulkEval { plan, args } = &out.instructions[iid]
                    && bulk_plans
                        .get(*plan as usize)
                        .is_some_and(plan_expandable_to_scalar)
                {
                    found = Some((bid, pos, iid, *plan, args.clone()));
                    break 'scan;
                }
            }
        }
        let Some((bid, pos, bulk_iid, plan_idx, args)) = found else {
            break;
        };
        let plan = &bulk_plans[plan_idx as usize];
        expand_one_bulk_eval(&mut out, bid, pos, bulk_iid, plan, &args);
    }
    Some(out)
}

fn push_ir_inst(
    body: &mut Body,
    blk: BlockId,
    inst: Inst,
    loc: shared::Location,
    kind: Option<OperandKind>,
) -> InstId {
    let iid = body.instructions.push(inst);
    body.locs.push(loc);
    if let Some(k) = kind {
        body.kinds.insert(iid, k);
    }
    body.blocks[blk].stream.push(iid);
    iid
}

fn expand_one_bulk_eval(
    body: &mut Body,
    bid: BlockId,
    pos: usize,
    bulk_iid: InstId,
    plan: &BulkPlan,
    args: &[InstId],
) {
    let loc = body.locs[bulk_iid];
    // Split `bid` right after `bulk_iid`: `bid` becomes setup + NewArray, `cont_blk` keeps
    // everything after `bulk_iid` (including the original terminator).
    let tail: Vec<InstId> = body.blocks[bid].stream.split_off(pos + 1);
    let cont_blk = body.blocks.push(Block { stream: tail });

    // Any Phi in any block that listed `bid` as a predecessor now receives control from `cont_blk`.
    for (_, inst) in body.instructions.iter_mut() {
        if let Inst::Phi(entries) = inst {
            for (pred, _) in entries.iter_mut() {
                if *pred == bid {
                    *pred = cont_blk;
                }
            }
        }
    }

    // Rewrite `bulk_iid` in place to `Inst::NewArray` so all downstream users keep `bulk_iid`.
    body.instructions[bulk_iid] = Inst::NewArray;
    body.kinds.insert(bulk_iid, OperandKind::Generic);

    // Map each logical input index to its starting offset in `args`.
    let mut arg_offsets = Vec::with_capacity(plan.inputs.len());
    let mut cursor = 0usize;
    for kind in &plan.inputs {
        arg_offsets.push(cursor);
        cursor += match kind {
            BulkInputKind::Gather(_) | BulkInputKind::Range { .. } => 2,
            _ => 1,
        };
    }

    // Allocate synthetic locals for the loop index and each virtual lane register.
    let idx_local: Local = body.locals.push(DecId::DANGLING);
    let reg_locals: Vec<Local> = (0..plan.num_regs as usize)
        .map(|_| body.locals.push(DecId::DANGLING))
        .collect();

    // Derive each virtual register's static OperandKind so `GetLocal` carries exact types.
    let mut reg_kinds = vec![OperandKind::Int; plan.num_regs as usize];
    for step in &plan.steps {
        match *step {
            BulkStep::LoadInput { dst, input } => {
                let k = match plan.inputs[input as usize] {
                    BulkInputKind::Scalar(t) | BulkInputKind::Array(t) => bulk_type_kind(t),
                    BulkInputKind::Range { .. } | BulkInputKind::Count => OperandKind::Int,
                    _ => OperandKind::Generic,
                };
                reg_kinds[dst as usize] = k;
            }
            BulkStep::LoadField { dst, ty, .. } => reg_kinds[dst as usize] = bulk_type_kind(ty),
            BulkStep::IndexArray { dst, input, .. } => {
                let k = match plan.inputs[input as usize] {
                    BulkInputKind::IndexedArray(t) | BulkInputKind::Array(t) => bulk_type_kind(t),
                    _ => OperandKind::Generic,
                };
                reg_kinds[dst as usize] = k;
            }
            BulkStep::ArrayLen { dst, .. }
            | BulkStep::ConstInt { dst, .. }
            | BulkStep::IntBin { dst, .. }
            | BulkStep::IntUnary { dst, .. }
            | BulkStep::FloatToInt { dst, .. } => reg_kinds[dst as usize] = OperandKind::Int,
            BulkStep::ConstFloat { dst, .. }
            | BulkStep::IntDivFloat { dst, .. }
            | BulkStep::FloatBin { dst, .. }
            | BulkStep::FloatUnary { dst, .. }
            | BulkStep::IntToFloat { dst, .. } => reg_kinds[dst as usize] = OperandKind::Float,
            BulkStep::ConstBool { dst, .. }
            | BulkStep::IntCmp { dst, .. }
            | BulkStep::FloatCmp { dst, .. }
            | BulkStep::BoolBin { dst, .. }
            | BulkStep::BoolNot { dst, .. } => reg_kinds[dst as usize] = OperandKind::Bool,
            BulkStep::Move { dst, src } => reg_kinds[dst as usize] = reg_kinds[src as usize],
            BulkStep::JumpIfFalse { .. } | BulkStep::Jump { .. } => {}
        }
    }

    // Emit loop entry setup in `bid` matching `For::emit` semantics (including checked `end + 1`
    // overflow for inclusive `..=` ranges).
    let (start_iid, bound_iid) = match plan.inputs[0] {
        BulkInputKind::Range { inclusive: false } => (args[0], args[1]),
        BulkInputKind::Range { inclusive: true } => {
            let one = push_ir_inst(
                body,
                bid,
                Inst::Constant(Constant::Int(1)),
                loc,
                Some(OperandKind::Int),
            );
            let bound = push_ir_inst(
                body,
                bid,
                Inst::BinOp {
                    left: args[1],
                    op: BinOp::Add,
                    right: one,
                    kind: OperandKind::Int,
                },
                loc,
                Some(OperandKind::Int),
            );
            (args[0], bound)
        }
        BulkInputKind::Count => {
            let zero = push_ir_inst(
                body,
                bid,
                Inst::Constant(Constant::Int(0)),
                loc,
                Some(OperandKind::Int),
            );
            (zero, args[0])
        }
        BulkInputKind::Array(_) | BulkInputKind::SeqLen => {
            let zero = push_ir_inst(
                body,
                bid,
                Inst::Constant(Constant::Int(0)),
                loc,
                Some(OperandKind::Int),
            );
            let len = push_ir_inst(body, bid, Inst::Len(args[0]), loc, Some(OperandKind::Int));
            (zero, len)
        }
        _ => unreachable!("plan_expandable_to_scalar gated driver"),
    };

    push_ir_inst(body, bid, Inst::SetLocal(idx_local, start_iid), loc, None);
    let entered = push_ir_inst(
        body,
        bid,
        Inst::BinOp {
            left: start_iid,
            op: BinOp::LessThan,
            right: bound_iid,
            kind: OperandKind::Int,
        },
        loc,
        Some(OperandKind::Bool),
    );

    // Pre-create blocks for pc = 0 (loop header), every branch target / post-branch pc, and
    // pc = steps.len() (push + ForNext latch).
    let nsteps = plan.steps.len();
    let mut need_block = vec![false; nsteps + 1];
    need_block[0] = true;
    need_block[nsteps] = true;
    for (pc, step) in plan.steps.iter().enumerate() {
        match *step {
            BulkStep::JumpIfFalse { target, .. } => {
                need_block[target as usize] = true;
                if pc + 1 <= nsteps {
                    need_block[pc + 1] = true;
                }
            }
            BulkStep::Jump { target } => {
                need_block[target as usize] = true;
                if pc + 1 <= nsteps {
                    need_block[pc + 1] = true;
                }
            }
            _ => {}
        }
    }
    let mut pc_blocks: Vec<Option<BlockId>> = vec![None; nsteps + 1];
    for pc in 0..=nsteps {
        if need_block[pc] {
            pc_blocks[pc] = Some(body.blocks.push(Block { stream: Vec::new() }));
        }
    }
    let header_blk = pc_blocks[0].unwrap();
    let latch_blk = pc_blocks[nsteps].unwrap();

    push_ir_inst(
        body,
        bid,
        Inst::JumpIfFalse {
            condition: entered,
            target: cont_blk,
        },
        loc,
        None,
    );
    push_ir_inst(body, bid, Inst::Jump { target: header_blk }, loc, None);

    // Emit each BulkStep into its block.
    let mut cur_blk = header_blk;
    let mut terminated = false;
    for (pc, step) in plan.steps.iter().enumerate() {
        if pc > 0
            && let Some(next_blk) = pc_blocks[pc]
        {
            if !terminated {
                push_ir_inst(body, cur_blk, Inst::Jump { target: next_blk }, loc, None);
            }
            cur_blk = next_blk;
            terminated = false;
        }
        if terminated {
            continue;
        }
        let get_reg = |body: &mut Body, blk: BlockId, r: u16| -> InstId {
            push_ir_inst(
                body,
                blk,
                Inst::GetLocal(reg_locals[r as usize]),
                loc,
                Some(reg_kinds[r as usize]),
            )
        };
        let set_reg = |body: &mut Body, blk: BlockId, r: u16, val: InstId| {
            push_ir_inst(
                body,
                blk,
                Inst::SetLocal(reg_locals[r as usize], val),
                loc,
                None,
            );
        };
        match *step {
            BulkStep::LoadInput { dst, input } => {
                let inp_idx = input as usize;
                let val = match plan.inputs[inp_idx] {
                    BulkInputKind::Range { .. } | BulkInputKind::Count => push_ir_inst(
                        body,
                        cur_blk,
                        Inst::GetLocal(idx_local),
                        loc,
                        Some(OperandKind::Int),
                    ),
                    BulkInputKind::Array(elem_ty) => {
                        let i = push_ir_inst(
                            body,
                            cur_blk,
                            Inst::GetLocal(idx_local),
                            loc,
                            Some(OperandKind::Int),
                        );
                        push_ir_inst(
                            body,
                            cur_blk,
                            Inst::GetIndex {
                                set: args[arg_offsets[inp_idx]],
                                index: i,
                                kind: AccessKind::Direct,
                            },
                            loc,
                            Some(bulk_type_kind(elem_ty)),
                        )
                    }
                    BulkInputKind::Scalar(_) => args[arg_offsets[inp_idx]],
                    _ => unreachable!(),
                };
                set_reg(body, cur_blk, dst, val);
            }
            BulkStep::LoadField { dst, slot, ty } => {
                let index = push_ir_inst(body, cur_blk, Inst::GetLocal(idx_local), loc, Some(OperandKind::Int));
                let src = push_ir_inst(body, cur_blk, Inst::GetIndex {
                    set: args[0], index, kind: AccessKind::Direct,
                }, loc, Some(OperandKind::Generic));
                let value = push_ir_inst(body, cur_blk, Inst::GetField {
                    src, slot, kind: AccessKind::Direct,
                }, loc, Some(bulk_type_kind(ty)));
                set_reg(body, cur_blk, dst, value);
            }
            BulkStep::IndexArray { dst, input, idx } => {
                let inp_idx = input as usize;
                let iv = get_reg(body, cur_blk, idx);
                let elem_kind = reg_kinds[dst as usize];
                let val = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::GetIndex {
                        set: args[arg_offsets[inp_idx]],
                        index: iv,
                        kind: AccessKind::Direct,
                    },
                    loc,
                    Some(elem_kind),
                );
                set_reg(body, cur_blk, dst, val);
            }
            BulkStep::ArrayLen { dst, input } => {
                let val = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::Len(args[arg_offsets[input as usize]]),
                    loc,
                    Some(OperandKind::Int),
                );
                set_reg(body, cur_blk, dst, val);
            }
            BulkStep::ConstInt { dst, val } => {
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::Constant(Constant::Int(val)),
                    loc,
                    Some(OperandKind::Int),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::ConstFloat { dst, bits } => {
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::Constant(Constant::Float(f64::from_bits(bits))),
                    loc,
                    Some(OperandKind::Float),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::ConstBool { dst, val } => {
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::Constant(Constant::Bool(val)),
                    loc,
                    Some(OperandKind::Bool),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::IntBin { dst, op, lhs, rhs } => {
                let l = get_reg(body, cur_blk, lhs);
                let r = get_reg(body, cur_blk, rhs);
                match op {
                    BulkIntBin::Min | BulkIntBin::Max => {
                        let cmp_op = if op == BulkIntBin::Min {
                            BinOp::LessThan
                        } else {
                            BinOp::GreaterThan
                        };
                        let cond = push_ir_inst(
                            body,
                            cur_blk,
                            Inst::BinOp {
                                left: l,
                                op: cmp_op,
                                right: r,
                                kind: OperandKind::Int,
                            },
                            loc,
                            Some(OperandKind::Bool),
                        );
                        let then_blk = body.blocks.push(Block { stream: Vec::new() });
                        let else_blk = body.blocks.push(Block { stream: Vec::new() });
                        let join_blk = body.blocks.push(Block { stream: Vec::new() });
                        push_ir_inst(
                            body,
                            cur_blk,
                            Inst::JumpIfFalse {
                                condition: cond,
                                target: else_blk,
                            },
                            loc,
                            None,
                        );
                        push_ir_inst(body, cur_blk, Inst::Jump { target: then_blk }, loc, None);
                        set_reg(body, then_blk, dst, l);
                        push_ir_inst(body, then_blk, Inst::Jump { target: join_blk }, loc, None);
                        set_reg(body, else_blk, dst, r);
                        push_ir_inst(body, else_blk, Inst::Jump { target: join_blk }, loc, None);
                        cur_blk = join_blk;
                    }
                    BulkIntBin::Nand | BulkIntBin::Nor => {
                        let inner_op = if op == BulkIntBin::Nand {
                            BinOp::BitAnd
                        } else {
                            BinOp::BitOr
                        };
                        let t = push_ir_inst(
                            body,
                            cur_blk,
                            Inst::BinOp {
                                left: l,
                                op: inner_op,
                                right: r,
                                kind: OperandKind::Int,
                            },
                            loc,
                            Some(OperandKind::Int),
                        );
                        let v = push_ir_inst(
                            body,
                            cur_blk,
                            Inst::UnaryOp {
                                op: UnaryOp::BitwiseNot,
                                right: t,
                            },
                            loc,
                            Some(OperandKind::Int),
                        );
                        set_reg(body, cur_blk, dst, v);
                    }
                    _ => {
                        let bin_op = match op {
                            BulkIntBin::Add => BinOp::Add,
                            BulkIntBin::Sub => BinOp::Sub,
                            BulkIntBin::Mul => BinOp::Mult,
                            BulkIntBin::IDiv => BinOp::IDiv,
                            BulkIntBin::Mod => BinOp::Mod,
                            BulkIntBin::BitAnd => BinOp::BitAnd,
                            BulkIntBin::BitOr => BinOp::BitOr,
                            BulkIntBin::BitXor => BinOp::BitXor,
                            BulkIntBin::Shl => BinOp::BitShiftLeft,
                            BulkIntBin::Shr => BinOp::BitShiftRight,
                            BulkIntBin::Nand | BulkIntBin::Nor | BulkIntBin::Min | BulkIntBin::Max => {
                                unreachable!()
                            }
                        };
                        let v = push_ir_inst(
                            body,
                            cur_blk,
                            Inst::BinOp {
                                left: l,
                                op: bin_op,
                                right: r,
                                kind: OperandKind::Int,
                            },
                            loc,
                            Some(OperandKind::Int),
                        );
                        set_reg(body, cur_blk, dst, v);
                    }
                }
            }
            BulkStep::IntDivFloat { dst, lhs, rhs } => {
                let l = get_reg(body, cur_blk, lhs);
                let r = get_reg(body, cur_blk, rhs);
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::BinOp {
                        left: l,
                        op: BinOp::Div,
                        right: r,
                        kind: OperandKind::Int,
                    },
                    loc,
                    Some(OperandKind::Float),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::IntCmp { dst, op, lhs, rhs } => {
                let l = get_reg(body, cur_blk, lhs);
                let r = get_reg(body, cur_blk, rhs);
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::BinOp {
                        left: l,
                        op: bulk_cmp_binop(op),
                        right: r,
                        kind: OperandKind::Int,
                    },
                    loc,
                    Some(OperandKind::Bool),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::IntUnary { dst, op, src } => {
                let s = get_reg(body, cur_blk, src);
                let uop = match op {
                    BulkIntUnary::Neg => UnaryOp::Negative,
                    BulkIntUnary::Pos => UnaryOp::Positive,
                    BulkIntUnary::BitNot => UnaryOp::BitwiseNot,
                };
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::UnaryOp { op: uop, right: s },
                    loc,
                    Some(OperandKind::Int),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::FloatBin {
                dst,
                op,
                lhs,
                rhs,
                native,
            } => {
                let l = get_reg(body, cur_blk, lhs);
                let r = get_reg(body, cur_blk, rhs);
                let v = match op {
                    BulkFloatBin::Min | BulkFloatBin::Max | BulkFloatBin::Pow => push_ir_inst(
                        body,
                        cur_blk,
                        Inst::CallNative {
                            id: native.expect("plan_expandable_to_scalar checked native"),
                            args: vec![l, r],
                        },
                        loc,
                        Some(OperandKind::Float),
                    ),
                    _ => {
                        let bin_op = match op {
                            BulkFloatBin::Add => BinOp::Add,
                            BulkFloatBin::Sub => BinOp::Sub,
                            BulkFloatBin::Mul => BinOp::Mult,
                            BulkFloatBin::Div => BinOp::Div,
                            BulkFloatBin::IDiv => BinOp::IDiv,
                            BulkFloatBin::Mod => BinOp::Mod,
                            BulkFloatBin::Min | BulkFloatBin::Max | BulkFloatBin::Pow => {
                                unreachable!()
                            }
                        };
                        push_ir_inst(
                            body,
                            cur_blk,
                            Inst::BinOp {
                                left: l,
                                op: bin_op,
                                right: r,
                                kind: OperandKind::Float,
                            },
                            loc,
                            Some(OperandKind::Float),
                        )
                    }
                };
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::FloatCmp { dst, op, lhs, rhs } => {
                let l = get_reg(body, cur_blk, lhs);
                let r = get_reg(body, cur_blk, rhs);
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::BinOp {
                        left: l,
                        op: bulk_cmp_binop(op),
                        right: r,
                        kind: OperandKind::Float,
                    },
                    loc,
                    Some(OperandKind::Bool),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::FloatUnary {
                dst,
                op,
                src,
                native,
            } => {
                let s = get_reg(body, cur_blk, src);
                let v = match op {
                    BulkFloatUnary::Neg => push_ir_inst(
                        body,
                        cur_blk,
                        Inst::UnaryOp {
                            op: UnaryOp::Negative,
                            right: s,
                        },
                        loc,
                        Some(OperandKind::Float),
                    ),
                    BulkFloatUnary::Abs => push_ir_inst(
                        body,
                        cur_blk,
                        Inst::UnaryOp {
                            op: UnaryOp::FloatAbs,
                            right: s,
                        },
                        loc,
                        Some(OperandKind::Float),
                    ),
                    BulkFloatUnary::Sqrt => push_ir_inst(
                        body,
                        cur_blk,
                        Inst::Sqrt(s),
                        loc,
                        Some(OperandKind::Float),
                    ),
                    BulkFloatUnary::Floor
                    | BulkFloatUnary::Ceil
                    | BulkFloatUnary::Round
                    | BulkFloatUnary::Sin
                    | BulkFloatUnary::Cos
                    | BulkFloatUnary::Tan
                    | BulkFloatUnary::Exp
                    | BulkFloatUnary::Ln => push_ir_inst(
                        body,
                        cur_blk,
                        Inst::CallNative {
                            id: native.expect("plan_expandable_to_scalar checked native"),
                            args: vec![s],
                        },
                        loc,
                        Some(OperandKind::Float),
                    ),
                };
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::BoolBin { dst, op, lhs, rhs } => {
                let l = get_reg(body, cur_blk, lhs);
                let r = get_reg(body, cur_blk, rhs);
                let v = match op {
                    BulkBoolBin::Nand | BulkBoolBin::Nor => {
                        let inner_op = if op == BulkBoolBin::Nand {
                            BinOp::And
                        } else {
                            BinOp::Or
                        };
                        let t = push_ir_inst(
                            body,
                            cur_blk,
                            Inst::BinOp {
                                left: l,
                                op: inner_op,
                                right: r,
                                kind: OperandKind::Bool,
                            },
                            loc,
                            Some(OperandKind::Bool),
                        );
                        push_ir_inst(
                            body,
                            cur_blk,
                            Inst::UnaryOp {
                                op: UnaryOp::Not,
                                right: t,
                            },
                            loc,
                            Some(OperandKind::Bool),
                        )
                    }
                    _ => {
                        let bin_op = match op {
                            BulkBoolBin::And => BinOp::And,
                            BulkBoolBin::Or => BinOp::Or,
                            BulkBoolBin::Xor => BinOp::Xor,
                            BulkBoolBin::Eq => BinOp::Identity,
                            BulkBoolBin::Ne => BinOp::NotEqual,
                            BulkBoolBin::Nand | BulkBoolBin::Nor => unreachable!(),
                        };
                        push_ir_inst(
                            body,
                            cur_blk,
                            Inst::BinOp {
                                left: l,
                                op: bin_op,
                                right: r,
                                kind: OperandKind::Bool,
                            },
                            loc,
                            Some(OperandKind::Bool),
                        )
                    }
                };
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::BoolNot { dst, src } => {
                let s = get_reg(body, cur_blk, src);
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::UnaryOp {
                        op: UnaryOp::Not,
                        right: s,
                    },
                    loc,
                    Some(OperandKind::Bool),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::IntToFloat { dst, src } => {
                let s = get_reg(body, cur_blk, src);
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::ToFloat(s),
                    loc,
                    Some(OperandKind::Float),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::FloatToInt { dst, src } => {
                let s = get_reg(body, cur_blk, src);
                let v = push_ir_inst(
                    body,
                    cur_blk,
                    Inst::ToInt(s),
                    loc,
                    Some(OperandKind::Int),
                );
                set_reg(body, cur_blk, dst, v);
            }
            BulkStep::Move { dst, src } => {
                let s = get_reg(body, cur_blk, src);
                set_reg(body, cur_blk, dst, s);
            }
            BulkStep::JumpIfFalse { cond, target } => {
                let c = get_reg(body, cur_blk, cond);
                let false_blk = pc_blocks[target as usize].unwrap();
                let next_blk = pc_blocks[pc + 1].unwrap();
                push_ir_inst(
                    body,
                    cur_blk,
                    Inst::JumpIfFalse {
                        condition: c,
                        target: false_blk,
                    },
                    loc,
                    None,
                );
                push_ir_inst(body, cur_blk, Inst::Jump { target: next_blk }, loc, None);
                terminated = true;
            }
            BulkStep::Jump { target } => {
                let tgt = pc_blocks[target as usize].unwrap();
                push_ir_inst(body, cur_blk, Inst::Jump { target: tgt }, loc, None);
                terminated = true;
            }
        }
    }

    if !terminated {
        push_ir_inst(body, cur_blk, Inst::Jump { target: latch_blk }, loc, None);
    }

    // Push result and advance loop index in `latch_blk`.
    let res = push_ir_inst(
        body,
        latch_blk,
        Inst::GetLocal(reg_locals[plan.result_reg as usize]),
        loc,
        Some(bulk_type_kind(plan.output)),
    );
    push_ir_inst(
        body,
        latch_blk,
        Inst::Push {
            array: bulk_iid,
            value: res,
        },
        loc,
        None,
    );
    let i = push_ir_inst(
        body,
        latch_blk,
        Inst::GetLocal(idx_local),
        loc,
        Some(OperandKind::Int),
    );
    push_ir_inst(
        body,
        latch_blk,
        Inst::ForNext {
            idx: i,
            bound: bound_iid,
            target: header_blk,
        },
        loc,
        None,
    );
    push_ir_inst(body, latch_blk, Inst::Jump { target: cont_blk }, loc, None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared::Location;

    fn make_body_with_bulk(plan: BulkPlan, arg_consts: &[Constant]) -> (Body, Vec<BulkPlan>) {
        let mut body = Body::new();
        let entry = BlockId::ZERO;
        let loc = Location::default();
        let mut args = Vec::new();
        for c in arg_consts {
            let k = match c {
                Constant::Int(_) => OperandKind::Int,
                Constant::Float(_) => OperandKind::Float,
                Constant::Bool(_) => OperandKind::Bool,
                _ => OperandKind::Generic,
            };
            args.push(push_ir_inst(
                &mut body,
                entry,
                Inst::Constant(c.clone()),
                loc,
                Some(k),
            ));
        }
        let bulk = push_ir_inst(
            &mut body,
            entry,
            Inst::BulkEval { plan: 0, args },
            loc,
            Some(OperandKind::Generic),
        );
        push_ir_inst(&mut body, entry, Inst::Return(bulk), loc, None);
        (body, vec![plan])
    }

    #[test]
    fn expand_bulk_eval_rewrites_range_inclusive_and_branches() {
        // `for i in 0..=4 collect if i < 2 { i } else { i * 10 }`
        let plan = BulkPlan {
            inputs: vec![BulkInputKind::Range { inclusive: true }],
            output: BulkType::Int,
            reuse_input: None,
            num_regs: 5,
            result_reg: 4,
            has_branch: true,
            step_sites: Vec::new(),
            steps: vec![
                BulkStep::LoadInput { dst: 0, input: 0 },
                BulkStep::ConstInt { dst: 1, val: 2 },
                BulkStep::IntCmp {
                    dst: 2,
                    op: BulkCmp::Lt,
                    lhs: 0,
                    rhs: 1,
                },
                BulkStep::JumpIfFalse { cond: 2, target: 6 },
                BulkStep::Move { dst: 4, src: 0 },
                BulkStep::Jump { target: 8 },
                BulkStep::ConstInt { dst: 3, val: 10 },
                BulkStep::IntBin {
                    dst: 4,
                    op: BulkIntBin::Mul,
                    lhs: 0,
                    rhs: 3,
                },
            ],
        };
        let (body, plans) = make_body_with_bulk(plan, &[Constant::Int(0), Constant::Int(4)]);
        let expanded = expand_bulk_eval_body(&body, &plans).expect("should expand");
        assert!(
            !expanded
                .instructions
                .iter()
                .any(|(_, inst)| matches!(inst, Inst::BulkEval { .. })),
            "expanded body must have zero BulkEval"
        );
        assert!(
            expanded
                .instructions
                .iter()
                .any(|(_, inst)| matches!(inst, Inst::NewArray))
        );
        assert!(
            expanded
                .instructions
                .iter()
                .any(|(_, inst)| matches!(inst, Inst::Push { .. }))
        );
        assert!(
            expanded
                .instructions
                .iter()
                .any(|(_, inst)| matches!(inst, Inst::ForNext { .. }))
        );
        // Inclusive range must emit checked `end + 1` addition in the entry block.
        assert!(
            expanded.blocks[BlockId::ZERO].stream.iter().any(|&iid| matches!(
                expanded.instructions[iid],
                Inst::BinOp {
                    op: BinOp::Add,
                    kind: OperandKind::Int,
                    ..
                }
            )),
            "inclusive range must emit checked end + 1"
        );
        assert_eq!(expanded.instructions.len(), expanded.locs.len());
    }

    #[test]
    fn expand_bulk_eval_rewires_phi_predecessors_on_split() {
        let mut body = Body::new();
        let entry = BlockId::ZERO;
        let join = body.blocks.push(Block { stream: Vec::new() });
        let loc = Location::default();
        let n = push_ir_inst(
            &mut body,
            entry,
            Inst::Constant(Constant::Int(3)),
            loc,
            Some(OperandKind::Int),
        );
        let bulk = push_ir_inst(
            &mut body,
            entry,
            Inst::BulkEval {
                plan: 0,
                args: vec![n],
            },
            loc,
            Some(OperandKind::Generic),
        );
        push_ir_inst(&mut body, entry, Inst::Jump { target: join }, loc, None);
        let phi = push_ir_inst(
            &mut body,
            join,
            Inst::Phi(vec![(entry, bulk)]),
            loc,
            Some(OperandKind::Generic),
        );
        push_ir_inst(&mut body, join, Inst::Return(phi), loc, None);

        let plan = BulkPlan {
            inputs: vec![BulkInputKind::Count],
            output: BulkType::Int,
            reuse_input: None,
            num_regs: 1,
            result_reg: 0,
            has_branch: false,
            step_sites: Vec::new(),
            steps: vec![BulkStep::LoadInput { dst: 0, input: 0 }],
        };
        let expanded = expand_bulk_eval_body(&body, &[plan]).expect("should expand");
        let Inst::Phi(entries) = &expanded.instructions[phi] else {
            panic!("expected Phi");
        };
        assert_ne!(
            entries[0].0, entry,
            "Phi predecessor must be rewired from entry to continuation block"
        );
        assert!(
            expanded.blocks[entries[0].0]
                .stream
                .iter()
                .any(|&iid| matches!(expanded.instructions[iid], Inst::Jump { target } if target == join)),
            "rewired predecessor must be the block jumping to join"
        );
    }

    #[test]
    fn expand_bulk_eval_leaves_gather_and_multi_array_unexpanded() {
        let gather_plan = BulkPlan {
            inputs: vec![BulkInputKind::Gather(BulkType::Int)],
            output: BulkType::Int,
            reuse_input: None,
            num_regs: 1,
            result_reg: 0,
            has_branch: false,
            step_sites: Vec::new(),
            steps: vec![BulkStep::LoadInput { dst: 0, input: 0 }],
        };
        let (body, plans) =
            make_body_with_bulk(gather_plan, &[Constant::Null, Constant::Null]);
        assert!(expand_bulk_eval_body(&body, &plans).is_none());

        let broadcast_plan = BulkPlan {
            inputs: vec![
                BulkInputKind::Array(BulkType::Int),
                BulkInputKind::Array(BulkType::Int),
            ],
            output: BulkType::Int,
            reuse_input: None,
            num_regs: 3,
            result_reg: 2,
            has_branch: false,
            step_sites: Vec::new(),
            steps: vec![
                BulkStep::LoadInput { dst: 0, input: 0 },
                BulkStep::LoadInput { dst: 1, input: 1 },
                BulkStep::IntBin {
                    dst: 2,
                    op: BulkIntBin::Add,
                    lhs: 0,
                    rhs: 1,
                },
            ],
        };
        let (body2, plans2) =
            make_body_with_bulk(broadcast_plan, &[Constant::Null, Constant::Null]);
        assert!(expand_bulk_eval_body(&body2, &plans2).is_none());
    }

    #[test]
    fn expand_bulk_eval_strips_step_fallbacks_and_dead_phi_arms() {
        let mut body = Body::new();
        let entry = BlockId::ZERO;
        let join = body.blocks.push(Block { stream: Vec::new() });
        let cold = body.blocks.push(Block { stream: Vec::new() });
        let loc = Location::default();
        let n = push_ir_inst(
            &mut body,
            entry,
            Inst::Constant(Constant::Int(3)),
            loc,
            Some(OperandKind::Int),
        );
        let bulk = push_ir_inst(
            &mut body,
            entry,
            Inst::BulkEval {
                plan: 0,
                args: vec![n],
            },
            loc,
            Some(OperandKind::Generic),
        );
        push_ir_inst(&mut body, entry, Inst::Jump { target: join }, loc, None);

        let cold_arr = push_ir_inst(&mut body, cold, Inst::NewArray, loc, Some(OperandKind::Generic));
        push_ir_inst(&mut body, cold, Inst::Jump { target: join }, loc, None);
        body.step_fallbacks.push((bulk, cold));

        let phi = push_ir_inst(
            &mut body,
            join,
            Inst::Phi(vec![(entry, bulk), (cold, cold_arr)]),
            loc,
            Some(OperandKind::Generic),
        );
        push_ir_inst(&mut body, join, Inst::Return(phi), loc, None);

        let plan = BulkPlan {
            inputs: vec![BulkInputKind::Count],
            output: BulkType::Int,
            reuse_input: None,
            num_regs: 1,
            result_reg: 0,
            has_branch: false,
            step_sites: Vec::new(),
            steps: vec![BulkStep::LoadInput { dst: 0, input: 0 }],
        };
        let expanded = expand_bulk_eval_body(&body, &[plan]).expect("should expand");
        assert!(expanded.step_fallbacks.is_empty());
        assert!(expanded.blocks[cold].stream.is_empty());
        let Inst::Phi(entries) = &expanded.instructions[phi] else {
            panic!("expected Phi");
        };
        assert_eq!(entries.len(), 1, "dead cold phi arm must be stripped: {entries:?}");
        assert_ne!(entries[0].0, cold);
    }

    fn lower_bulk_plans(src: &str) -> Vec<BulkPlan> {
        let lexer = parse::lex::Lexer::new(src, 0, "test.lina".into());
        let ast = parse::Parser::new(lexer).try_into_ast().expect("parse");
        let mut solver = solve::Solver::new();
        solver.solve(&ast).expect("solve");
        let resolutions = solver.into();
        let mut ir = Ir::new(resolutions, Default::default());
        ir.lower(&ast.unpack());
        ir.bulk_plans
    }

    #[test]
    fn bulk_plan_step_sites_track_exact_inline_stack_and_keep_non_faulting_empty() {
        // Non-faulting helper (`keep_in`) produces zero step_sites.
        let keep_in_plans = lower_bulk_plans(
            "fn keep_in(x: int, lo: int, hi: int) -> int { if x < lo { lo } else if x > hi { hi } else { x } }\n\
             let ys = for x in -5..5 collect keep_in(x, 0, 10);\n",
        );
        assert_eq!(keep_in_plans.len(), 1);
        assert!(
            keep_in_plans[0].step_sites.is_empty(),
            "non-faulting keep_in must have empty step_sites, got: {:?}",
            keep_in_plans[0].step_sites
        );

        // Nested helpers (`wrap` -> `inv`) record exact outermost-to-innermost inline chain.
        let nested_src = "\
fn inv(x: int) -> int {
    10 div x
}
fn wrap(x: int) -> int {
    inv(x)
}
let ys = for i in 0..4 collect wrap(i);
";
        let nested_plans = lower_bulk_plans(nested_src);
        assert_eq!(nested_plans.len(), 1);
        assert_eq!(nested_plans[0].step_sites.len(), 1);
        let site = &nested_plans[0].step_sites[0];
        let names: Vec<&str> = site
            .inline_stack
            .iter()
            .map(|f| f.function.as_str())
            .collect();
        assert_eq!(names, vec!["wrap", "inv"]);
        assert_eq!(&nested_src[site.loc.span().start()..site.loc.span().end()], "10 div x");
        assert_eq!(
            &nested_src[site.inline_stack[0].call_loc.span().start()
                ..site.inline_stack[0].call_loc.span().end()],
            "wrap(i)"
        );
        assert_eq!(
            &nested_src[site.inline_stack[1].call_loc.span().start()
                ..site.inline_stack[1].call_loc.span().end()],
            "inv(x)"
        );

        // Faulting argument evaluated in caller before entering `safe` must NOT carry `safe` in inline_stack.
        let arg_fault_src = "\
fn safe(x: int) -> int { x }
let ys = for i in 0..4 collect safe(10 div i);
";
        let arg_plans = lower_bulk_plans(arg_fault_src);
        assert_eq!(arg_plans.len(), 1);
        assert_eq!(arg_plans[0].step_sites.len(), 1);
        assert!(
            arg_plans[0].step_sites[0].inline_stack.is_empty(),
            "caller argument fault must not attribute callee frame: {:?}",
            arg_plans[0].step_sites[0].inline_stack
        );

        // Two distinct call sites must not collapse into one interned plan with a stale call_loc.
        let two_sites_src = "\
fn inv(x: int) -> int { 10 div x }
let a = for i in 1..4 collect inv(i);
let b = for i in 0..4 collect inv(i);
";
        let two_plans = lower_bulk_plans(two_sites_src);
        assert_eq!(
            two_plans.len(),
            2,
            "distinct faulting helper call sites must not share one plan"
        );
        assert_ne!(
            two_plans[0].step_sites[0].inline_stack[0].call_loc,
            two_plans[1].step_sites[0].inline_stack[0].call_loc
        );
    }

    #[test]
    fn expand_bulk_eval_emits_explicit_float_abs_not_unary_positive() {
        // Explicit `BulkFloatUnary::Abs` must expand to `UnaryOp::FloatAbs`
        // (never `UnaryOp::Positive`, which is identity on floats, and never
        // `CallNative`, which would introduce a Wasm host import).
        let abs_plan = BulkPlan {
            inputs: vec![BulkInputKind::Array(BulkType::Float)],
            output: BulkType::Float,
            reuse_input: None,
            num_regs: 2,
            result_reg: 1,
            has_branch: false,
            steps: vec![
                BulkStep::LoadInput { dst: 0, input: 0 },
                BulkStep::FloatUnary {
                    dst: 1,
                    op: BulkFloatUnary::Abs,
                    src: 0,
                    native: None,
                },
            ],
            step_sites: vec![],
        };
        let (body, plans) = make_body_with_bulk(abs_plan, &[Constant::Null]);
        let expanded = expand_bulk_eval_body(&body, &plans).expect("should expand float abs");

        let mut float_abs_count = 0usize;
        let mut unary_pos_count = 0usize;
        let mut call_native_count = 0usize;
        for (_, blk) in expanded.blocks.iter() {
            for &iid in &blk.stream {
                match &expanded.instructions[iid] {
                    Inst::UnaryOp {
                        op: UnaryOp::FloatAbs,
                        ..
                    } => {
                        float_abs_count += 1;
                        assert_eq!(expanded.kinds.get(&iid), Some(&OperandKind::Float));
                    }
                    Inst::UnaryOp {
                        op: UnaryOp::Positive,
                        ..
                    } => unary_pos_count += 1,
                    Inst::CallNative { .. } => call_native_count += 1,
                    _ => {}
                }
            }
        }
        assert_eq!(float_abs_count, 1, "expected 1 explicit UnaryOp::FloatAbs");
        assert_eq!(unary_pos_count, 0, "must not overload UnaryOp::Positive for float abs");
        assert_eq!(call_native_count, 0, "must not introduce a host CallNative import");
    }
}
