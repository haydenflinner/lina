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

use super::{InstId, Ir, Lower};
use parse::{
    Access, AccessKind, Call, Closure, EqualityOp, EvaluationOp, Expr, ExprKind, For, ItemKind,
    Literal, LogicalOp, NodeId, Range, Stmt, StmtKind, UnaryOp as ParseUnaryOp,
    components::PatKind,
};
use solve::{
    ResolvedDeclKind,
    components::{DecId, Ty},
};
use std::borrow::Borrow;
use std::collections::HashMap;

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
    IndexArray { dst: u16, input: u16, idx: u16 },
    ArrayLen { dst: u16, input: u16 },
    ConstInt { dst: u16, val: i64 },
    ConstFloat { dst: u16, bits: u64 },
    ConstBool { dst: u16, val: bool },
    IntBin { dst: u16, op: BulkIntBin, lhs: u16, rhs: u16 },
    IntDivFloat { dst: u16, lhs: u16, rhs: u16 },
    IntCmp { dst: u16, op: BulkCmp, lhs: u16, rhs: u16 },
    IntUnary { dst: u16, op: BulkIntUnary, src: u16 },
    FloatBin { dst: u16, op: BulkFloatBin, lhs: u16, rhs: u16 },
    FloatCmp { dst: u16, op: BulkCmp, lhs: u16, rhs: u16 },
    FloatUnary { dst: u16, op: BulkFloatUnary, src: u16 },
    BoolBin { dst: u16, op: BulkBoolBin, lhs: u16, rhs: u16 },
    BoolNot { dst: u16, src: u16 },
    IntToFloat { dst: u16, src: u16 },
    FloatToInt { dst: u16, src: u16 },
    JumpIfFalse { cond: u16, target: u16 },
    Jump { target: u16 },
    Move { dst: u16, src: u16 },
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
}

impl BulkPlan {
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
    pub params: Vec<(DecId, BulkType)>,
    pub ret: BulkType,
    pub body: Expr,
}

/// Pre-scan all eligible pure scalar functions in `stmts` before lowering bodies so
/// forward-declared functions can be bulk-lowered regardless of declaration order.
pub(crate) fn collect<S: Borrow<Stmt>>(ir: &mut Ir, stmts: &[S]) {
    for stmt in stmts {
        collect_stmt(ir, stmt.borrow());
    }
}

fn collect_stmt(ir: &mut Ir, stmt: &Stmt) {
    match stmt.kind() {
        StmtKind::Item(item) => match item.kind() {
            ItemKind::Function(f) => {
                register_fn(ir, item, f);
                collect_expr(ir, &f.body);
            }
            ItemKind::Tests(tests) => {
                for case in &tests.cases {
                    collect_expr(ir, &case.expr);
                }
            }
            _ => {}
        },
        StmtKind::Expr(e) => collect_expr(ir, e),
        StmtKind::Let(l) => {
            collect_expr(ir, &l.right);
            if let Some(el) = &l.else_branch {
                collect_expr(ir, el);
            }
        }
        _ => {}
    }
}

fn collect_expr(ir: &mut Ir, expr: &Expr) {
    match expr.kind() {
        ExprKind::Block(b) => {
            for s in &b.body {
                collect_stmt(ir, s);
            }
            if let Some(y) = &b.yielded_expr {
                collect_expr(ir, y);
            }
        }
        ExprKind::If(i) => {
            collect_expr(ir, &i.main_body);
            if let Some(el) = &i.else_expr {
                collect_expr(ir, el);
            }
        }
        ExprKind::Closure(c) => collect_expr(ir, &c.body),
        _ => {}
    }
}

fn register_fn(ir: &mut Ir, item: &parse::Item, f: &parse::Function) {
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
    ir.bulk_fns.insert(
        dec,
        BulkScalarFn {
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
    next_reg: u16,
    has_branch: bool,
    allow_outer_scalars: bool,
    outer_scalars: HashMap<DecId, (u16, BulkType)>,
    outer_arrays: HashMap<DecId, (u16, BulkType)>,
    outer_ref_lens: HashMap<DecId, u16>,
    axis_ctx: Option<AxisContext>,
}

impl<'a> BulkBuilder<'a> {
    fn new(ir: &'a Ir, allow_outer_scalars: bool) -> Self {
        Self {
            ir,
            inputs: Vec::new(),
            runtime_args: Vec::new(),
            steps: Vec::new(),
            next_reg: 0,
            has_branch: false,
            allow_outer_scalars,
            outer_scalars: HashMap::new(),
            outer_arrays: HashMap::new(),
            outer_ref_lens: HashMap::new(),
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
        if !self.allow_outer_scalars {
            return None;
        }
        let ExprKind::Ident(_) = expr.kind() else {
            return None;
        };
        let dec = self.ir.try_node_dec(expr.id())?;
        if env.contains_key(&dec) || self.ir.resolutions.capture_cells.contains(&dec) {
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
        if !self.allow_outer_scalars {
            return None;
        }
        let ExprKind::Ident(_) = expr.kind() else {
            return None;
        };
        let dec = self.ir.try_node_dec(expr.id())?;
        if env.contains_key(&dec) || self.ir.resolutions.capture_cells.contains(&dec) {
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
    ) -> Option<(u16, BulkType)> {
        if depth > MAX_BULK_INLINE_DEPTH || self.steps.len() >= MAX_BULK_STEPS {
            return None;
        }
        let ir = self.ir;
        let id = expr.id();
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
            return self.lower_expr(rewritten, env, depth + 1);
        }
        match expr.kind() {
            ExprKind::Grouping(g) => self.lower_expr(&g.inner, env, depth),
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
                    let val = self.lower_expr(&l.right, &local_env, depth)?;
                    local_env.insert(dec, val);
                }
                let yielded = b.yielded_expr.as_ref()?;
                self.lower_expr(yielded, &local_env, depth)
            }
            ExprKind::Unary(u) => {
                let (src, ty) = self.lower_expr(&u.right, env, depth)?;
                match (u.op, ty) {
                    (ParseUnaryOp::Negative, BulkType::Int) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::IntUnary {
                            dst,
                            op: BulkIntUnary::Neg,
                            src,
                        })?;
                        Some((dst, BulkType::Int))
                    }
                    (ParseUnaryOp::Positive, BulkType::Int) => {
                        let dst = self.alloc_reg()?;
                        self.push_step(BulkStep::IntUnary {
                            dst,
                            op: BulkIntUnary::Pos,
                            src,
                        })?;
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
                let (lr, lt) = self.lower_expr(&ev.left, env, depth)?;
                let (rr, rt) = self.lower_expr(&ev.right, env, depth)?;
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
                        self.push_step(BulkStep::IntBin {
                            dst,
                            op,
                            lhs: lr,
                            rhs: rr,
                        })?;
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
                let (lr, lt) = self.lower_expr(&eq.left, env, depth)?;
                let (rr, rt) = self.lower_expr(&eq.right, env, depth)?;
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
                let (lr, lt) = self.lower_expr(&log.left, env, depth)?;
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
                        let (rr, rt) = self.lower_expr(&log.right, env, depth)?;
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
                        let (rr, rt) = self.lower_expr(&log.right, env, depth)?;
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
                let (cond, cty) = self.lower_expr(&if_e.condition, env, depth)?;
                if cty != BulkType::Bool {
                    return None;
                }
                let out = self.alloc_reg()?;
                let j_else = self.push_step(BulkStep::JumpIfFalse { cond, target: 0 })?;
                let (tr, tt) = self.lower_expr(&if_e.main_body, env, depth)?;
                self.push_step(BulkStep::Move { dst: out, src: tr })?;
                let j_end = self.push_step(BulkStep::Jump { target: 0 })?;
                let else_pc = self.steps.len() as u16;
                let (er, et) = self.lower_expr(else_e, env, depth)?;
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
                let (idx_reg, idx_ty) = self.lower_expr(key, env, depth)?;
                if idx_ty != BulkType::Int {
                    return None;
                }
                let dst = self.alloc_reg()?;
                self.push_step(BulkStep::IndexArray {
                    dst,
                    input: inp,
                    idx: idx_reg,
                })?;
                Some((dst, elem_ty))
            }
            ExprKind::Call(call) => self.lower_call(id, call, env, depth),
            _ => None,
        }
    }

    fn lower_call(
        &mut self,
        call_id: NodeId,
        call: &Call,
        env: &HashMap<DecId, (u16, BulkType)>,
        depth: usize,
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
            let (recv, rty) = self.lower_expr(left, env, depth)?;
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
                    self.push_step(BulkStep::IntUnary {
                        dst,
                        op: BulkIntUnary::Pos,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Int));
                }
                (BulkType::Float, "abs", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Abs,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "floor", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Floor,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "ceil", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Ceil,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "round", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Round,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "sin", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Sin,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "cos", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Cos,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "tan", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Tan,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "exp", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Exp,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "ln", []) => {
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatUnary {
                        dst,
                        op: BulkFloatUnary::Ln,
                        src: recv,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "pow", [arg]) => {
                    let (ar, at) = self.lower_expr(&arg.value, env, depth)?;
                    let fa = self.promote_to_float(ar, at)?;
                    let dst = self.alloc_reg()?;
                    self.push_step(BulkStep::FloatBin {
                        dst,
                        op: BulkFloatBin::Pow,
                        lhs: recv,
                        rhs: fa,
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Float, "min" | "max", [arg]) => {
                    let (ar, at) = self.lower_expr(&arg.value, env, depth)?;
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
                    })?;
                    return Some((dst, BulkType::Float));
                }
                (BulkType::Int, "min" | "max", [arg]) => {
                    let (ar, at) = self.lower_expr(&arg.value, env, depth)?;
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
        let mut callee_env = HashMap::with_capacity(callee.params.len());
        for (arg, &(pdec, pty)) in call.arguments.iter().zip(&callee.params) {
            let (areg, aty) = self.lower_expr(&arg.value, env, depth)?;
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
        let out = self.lower_expr(&callee.body, &callee_env, depth + 1);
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
    ) -> Option<(u16, BulkType)> {
        let ir = self.ir;
        let cb = ir.resolutions.rewrites.get(&cb.id()).unwrap_or(cb);
        match cb.kind() {
            ExprKind::Closure(cl) => self.lower_closure(cl, arg_regs),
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
                let out = self.lower_expr(&callee.body, &callee_env, 1);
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
            env.insert(pdec, (areg, aty));
        }
        self.lower_expr(&cl.body, &env, 0)
    }

    fn lower_collect_body(
        &mut self,
        expr: &Expr,
        env: &HashMap<DecId, (u16, BulkType)>,
    ) -> Option<(u16, BulkType)> {
        let ir = self.ir;
        let id = expr.id();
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
            return self.lower_collect_body(rewritten, env);
        }
        match expr.kind() {
            ExprKind::Grouping(g) => self.lower_collect_body(&g.inner, env),
            ExprKind::Collect(c) => self.lower_expr(&c.value, env, 0),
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
                    let val = self.lower_expr(&l.right, &local_env, 0)?;
                    local_env.insert(dec, val);
                }
                self.lower_collect_body(tail, &local_env)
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
                let (cond, cty) = self.lower_expr(&if_e.condition, env, 0)?;
                if cty != BulkType::Bool {
                    return None;
                }
                let out = self.alloc_reg()?;
                let j_else = self.push_step(BulkStep::JumpIfFalse { cond, target: 0 })?;
                let (tr, tt) = self.lower_collect_body(&if_e.main_body, env)?;
                self.push_step(BulkStep::Move { dst: out, src: tr })?;
                let j_end = self.push_step(BulkStep::Jump { target: 0 })?;
                let else_pc = self.steps.len() as u16;
                let (er, et) = self.lower_collect_body(else_e, env)?;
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

fn emit_plan(ir: &mut Ir, plan: BulkPlan, runtime_args: Vec<Expr>) -> Option<InstId> {
    let mut lowered_args = Vec::with_capacity(runtime_args.len());
    for arg in &runtime_args {
        lowered_args.push(arg.lower(ir)?);
    }
    let plan_id = ir.intern_bulk_plan(plan);
    Some(ir.current().bulk_eval(plan_id, lowered_args))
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
    let src_ty = elem_bulk_type(ir, src_expr)?;
    if !src_ty.is_numeric() {
        return None;
    }
    let built = {
        let mut b = BulkBuilder::new(ir, true);
        let inp = b.add_input(BulkInputKind::Array(src_ty), std::slice::from_ref(src_expr))?;
        let mut cur = (b.emit_load_input(inp)?, src_ty);
        for cb in stage_cbs {
            cur = b.lower_callback(cb, &[cur])?;
        }
        let (res_reg, out_ty) = b.lower_callback(consumer_cb, &[cur])?;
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

    let built = {
        let mut b = BulkBuilder::new(ir, true);
        let ia = b.add_input(kind_a, std::slice::from_ref(expr_a))?;
        let ib = b.add_input(kind_b, std::slice::from_ref(expr_b))?;
        let ra = b.emit_load_input(ia)?;
        let rb = b.emit_load_input(ib)?;
        let (res_reg, res_ty) = b.lower_callback(arg_f, &[(ra, ta), (rb, tb)])?;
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
        b.axis_ctx = Some(AxisContext {
            lane_param,
            arrays,
            gathers,
        });
        let empty_env = HashMap::new();
        let (res_reg, res_ty) = b.lower_expr(&cl.body, &empty_env, 0)?;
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
) -> Option<InstId> {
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

    let built = {
        let mut b = BulkBuilder::new(ir, true);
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
                        // Non-numeric `[T]` array: only eligible when the loop binding is unused.
                        b.add_input(BulkInputKind::SeqLen, std::slice::from_ref(iter_expr))?;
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

        let (res_reg, res_ty) = b.lower_collect_body(&for_expr.body, &env)?;
        if res_ty != out_ty {
            return None;
        }
        b.finish(res_reg, out_ty, None)
    };
    emit_plan(ir, built.0, built.1)
}
