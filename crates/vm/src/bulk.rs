//! Native O(1)-dispatch typed bulk execution for [`compile::BulkPlan`].
//!
//! Executes pure scalar arithmetic, bitwise, comparison, and lazy-branch kernels directly
//! over Lina's typed [`ArrayStore`] columns without per-element VM bytecode dispatch or
//! [`Val`] boxing, while preserving exact Lina semantics for integer overflow, division/modulo
//! by zero, shift bounds, broadcast lengths, leading gather bounds, memory budgets, and
//! final-read in-place storage reuse (`lina.array.final-read`).

use compile::{
    BulkBoolBin, BulkCmp, BulkFloatBin, BulkFloatUnary, BulkInputKind, BulkIntBin, BulkIntUnary,
    BulkPlan, BulkStep, BulkType, MAX_BULK_REGS,
};
use smallvec::SmallVec;
use std::cell::Ref;

use crate::{ArrayStore, Ctx, RtErr, RtResult, Val};

/// Error returned by [`exec`], separating faults outside any specific lane step
/// (range bound overflow, gather validation, length mismatch, allocation
/// budget) from faults raised by a specific `plan.steps[step]`.
pub enum BulkExecErr {
    Op(RtErr),
    Step { kind: RtErr, step: u16 },
}

impl From<RtErr> for BulkExecErr {
    #[inline(always)]
    fn from(err: RtErr) -> Self {
        Self::Op(err)
    }
}

pub type BulkExecResult<T> = std::result::Result<T, BulkExecErr>;

#[inline(always)]
fn eval_int_bin(op: BulkIntBin, a: i64, b: i64) -> RtResult<i64> {
    Ok(match op {
        BulkIntBin::Add => a.checked_add(b).ok_or(RtErr::IntegerOverflow)?,
        BulkIntBin::Sub => a.checked_sub(b).ok_or(RtErr::IntegerOverflow)?,
        BulkIntBin::Mul => a.checked_mul(b).ok_or(RtErr::IntegerOverflow)?,
        BulkIntBin::IDiv => {
            if b == 0 {
                return Err(RtErr::DivByZero);
            }
            a.checked_div(b).ok_or(RtErr::IntegerOverflow)?
        }
        BulkIntBin::Mod => {
            if b == 0 {
                return Err(RtErr::ModByZero);
            }
            a.checked_rem(b).ok_or(RtErr::IntegerOverflow)?
        }
        BulkIntBin::BitAnd => a & b,
        BulkIntBin::BitOr => a | b,
        BulkIntBin::BitXor => a ^ b,
        BulkIntBin::Nand => !(a & b),
        BulkIntBin::Nor => !(a | b),
        BulkIntBin::Shl => {
            let s: u32 = b.try_into().map_err(|_| RtErr::InvalidShift)?;
            a.checked_shl(s).ok_or(RtErr::InvalidShift)?
        }
        BulkIntBin::Shr => {
            let s: u32 = b.try_into().map_err(|_| RtErr::InvalidShift)?;
            a.checked_shr(s).ok_or(RtErr::InvalidShift)?
        }
        BulkIntBin::Min => a.min(b),
        BulkIntBin::Max => a.max(b),
    })
}

#[inline(always)]
fn eval_int_unary(op: BulkIntUnary, a: i64) -> RtResult<i64> {
    Ok(match op {
        BulkIntUnary::Neg => a.checked_neg().ok_or(RtErr::IntegerOverflow)?,
        BulkIntUnary::Pos => a.checked_abs().ok_or(RtErr::IntegerOverflow)?,
        BulkIntUnary::BitNot => !a,
    })
}

#[inline(always)]
fn eval_float_bin(op: BulkFloatBin, a: f64, b: f64) -> f64 {
    match op {
        BulkFloatBin::Add => a + b,
        BulkFloatBin::Sub => a - b,
        BulkFloatBin::Mul => a * b,
        BulkFloatBin::Div => a / b,
        BulkFloatBin::IDiv => (a / b).floor(),
        BulkFloatBin::Mod => a % b,
        BulkFloatBin::Min => a.min(b),
        BulkFloatBin::Max => a.max(b),
        BulkFloatBin::Pow => a.powf(b),
    }
}

#[inline(always)]
fn eval_float_unary(op: BulkFloatUnary, a: f64) -> f64 {
    match op {
        BulkFloatUnary::Neg => -a,
        BulkFloatUnary::Abs => a.abs(),
        BulkFloatUnary::Sqrt => a.sqrt(),
        BulkFloatUnary::Floor => a.floor(),
        BulkFloatUnary::Ceil => a.ceil(),
        BulkFloatUnary::Round => a.round(),
        BulkFloatUnary::Sin => a.sin(),
        BulkFloatUnary::Cos => a.cos(),
        BulkFloatUnary::Tan => a.tan(),
        BulkFloatUnary::Exp => a.exp(),
        BulkFloatUnary::Ln => a.ln(),
    }
}

#[inline(always)]
fn eval_bool_bin(op: BulkBoolBin, a: bool, b: bool) -> bool {
    match op {
        BulkBoolBin::And => a && b,
        BulkBoolBin::Or => a || b,
        BulkBoolBin::Xor => a ^ b,
        BulkBoolBin::Nand => !(a && b),
        BulkBoolBin::Nor => !(a || b),
        BulkBoolBin::Eq => a == b,
        BulkBoolBin::Ne => a != b,
    }
}

#[inline(always)]
fn eval_int_cmp(op: BulkCmp, a: i64, b: i64) -> bool {
    match op {
        BulkCmp::Eq => a == b,
        BulkCmp::Ne => a != b,
        BulkCmp::Lt => a < b,
        BulkCmp::Le => a <= b,
        BulkCmp::Gt => a > b,
        BulkCmp::Ge => a >= b,
    }
}

#[inline(always)]
fn eval_float_cmp(op: BulkCmp, a: f64, b: f64) -> bool {
    match op {
        BulkCmp::Eq => a == b,
        BulkCmp::Ne => a != b,
        BulkCmp::Lt => a < b,
        BulkCmp::Le => a <= b,
        BulkCmp::Gt => a > b,
        BulkCmp::Ge => a >= b,
    }
}

fn join_len(cur: Option<usize>, next: usize) -> RtResult<usize> {
    match cur {
        None => Ok(next),
        Some(a) => {
            if a != next && a != 1 && next != 1 {
                return Err(RtErr::Custom("incompatible array lengths".into()));
            }
            Ok(if a == 1 { next } else { a })
        }
    }
}

fn validate_gather_indices<'gc>(ids: Val<'gc>, data_len: usize) -> RtResult<usize> {
    let n = ids
        .seq_len()
        .ok_or_else(|| RtErr::Custom("bulk gather indices must be a list".into()))?;
    if let Val::IntArray(a) | Val::FloatArray(a) = ids {
        let s = a.0.borrow();
        match &*s {
            ArrayStore::Range(len) => {
                if *len > data_len {
                    return Err(RtErr::IndexOutOfBounds);
                }
                return Ok(*len);
            }
            ArrayStore::Ints(v) => {
                for &idx in v {
                    if idx < 0 || (idx as usize) >= data_len {
                        return Err(RtErr::IndexOutOfBounds);
                    }
                }
                return Ok(v.len());
            }
            ArrayStore::U8(v) => {
                for &idx in v {
                    if (idx as usize) >= data_len {
                        return Err(RtErr::IndexOutOfBounds);
                    }
                }
                return Ok(v.len());
            }
            ArrayStore::U16(v) => {
                for &idx in v {
                    if (idx as usize) >= data_len {
                        return Err(RtErr::IndexOutOfBounds);
                    }
                }
                return Ok(v.len());
            }
            ArrayStore::U32(v) => {
                for &idx in v {
                    if (idx as usize) >= data_len {
                        return Err(RtErr::IndexOutOfBounds);
                    }
                }
                return Ok(v.len());
            }
            ArrayStore::I32(v) => {
                for &idx in v {
                    if idx < 0 || (idx as usize) >= data_len {
                        return Err(RtErr::IndexOutOfBounds);
                    }
                }
                return Ok(v.len());
            }
            _ => {}
        }
    }
    for i in 0..n {
        match ids.seq_get(i) {
            Some(Val::Int(idx)) if idx >= 0 && (idx as usize) < data_len => {}
            _ => return Err(RtErr::IndexOutOfBounds),
        }
    }
    Ok(n)
}

#[inline(always)]
fn read_val_as_bits<'gc>(v: Val<'gc>, ty: BulkType) -> RtResult<u64> {
    match (ty, v) {
        (BulkType::Int, Val::Int(x)) => Ok(x as u64),
        (BulkType::Float, Val::Float(f)) => Ok(f.to_bits()),
        (BulkType::Float, Val::Int(i)) => Ok((i as f64).to_bits()),
        (BulkType::Bool, Val::Bool(b)) => Ok(u64::from(b)),
        _ => Err(RtErr::Custom(
            "bulk execution received incompatible runtime value type".into(),
        )),
    }
}

enum RawIntSlice<'a, 'gc> {
    Ints(&'a [i64]),
    U8(&'a [u8]),
    U16(&'a [u16]),
    U32(&'a [u32]),
    I32(&'a [i32]),
    Range,
    Store(&'a ArrayStore<'gc>),
    Slow(Val<'gc>),
}

impl<'a, 'gc> RawIntSlice<'a, 'gc> {
    fn from_ref(store: Option<&'a ArrayStore<'gc>>, val: Val<'gc>) -> Self {
        match store {
            Some(ArrayStore::Ints(v)) => Self::Ints(v),
            Some(ArrayStore::U8(v)) => Self::U8(v),
            Some(ArrayStore::U16(v)) => Self::U16(v),
            Some(ArrayStore::U32(v)) => Self::U32(v),
            Some(ArrayStore::I32(v)) => Self::I32(v),
            Some(ArrayStore::Range(_)) => Self::Range,
            Some(s @ ArrayStore::View(..)) => Self::Store(s),
            _ => Self::Slow(val),
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> RtResult<i64> {
        match self {
            Self::Ints(v) => Ok(v[i]),
            Self::U8(v) => Ok(i64::from(v[i])),
            Self::U16(v) => Ok(i64::from(v[i])),
            Self::U32(v) => Ok(i64::from(v[i])),
            Self::I32(v) => Ok(i64::from(v[i])),
            Self::Range => Ok(i as i64),
            Self::Store(s) => s
                .integer(i)
                .ok_or_else(|| RtErr::Custom("expected int element in bulk column".into())),
            Self::Slow(v) => match v.seq_get(i) {
                Some(Val::Int(x)) => Ok(x),
                _ => Err(RtErr::Custom("expected int element in bulk column".into())),
            },
        }
    }
}

enum RawFloatSlice<'a, 'gc> {
    Floats(&'a [f64]),
    F32(&'a [f32]),
    Store(&'a ArrayStore<'gc>),
    Slow(Val<'gc>),
}

impl<'a, 'gc> RawFloatSlice<'a, 'gc> {
    fn from_ref(store: Option<&'a ArrayStore<'gc>>, val: Val<'gc>) -> Self {
        match store {
            Some(ArrayStore::Floats(v)) => Self::Floats(v),
            Some(ArrayStore::F32(v)) => Self::F32(v),
            Some(s @ ArrayStore::View(..)) => Self::Store(s),
            _ => Self::Slow(val),
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> RtResult<f64> {
        match self {
            Self::Floats(v) => Ok(v[i]),
            Self::F32(v) => Ok(f64::from(v[i])),
            Self::Store(s) => s
                .real(i)
                .ok_or_else(|| RtErr::Custom("expected float element in bulk column".into())),
            Self::Slow(v) => match v.seq_get(i) {
                Some(Val::Float(x)) => Ok(x),
                Some(Val::Int(x)) => Ok(x as f64),
                _ => Err(RtErr::Custom("expected float element in bulk column".into())),
            },
        }
    }
}

enum RawBoolSlice<'a, 'gc> {
    Bits(&'a [u64]),
    Slow(Val<'gc>),
}

impl<'a, 'gc> RawBoolSlice<'a, 'gc> {
    fn from_ref(store: Option<&'a ArrayStore<'gc>>, val: Val<'gc>) -> Self {
        match store {
            Some(ArrayStore::Bits(words, _)) => Self::Bits(words),
            _ => Self::Slow(val),
        }
    }

    #[inline(always)]
    fn get(&self, i: usize) -> RtResult<bool> {
        match self {
            Self::Bits(words) => Ok((words[i >> 6] >> (i & 63)) & 1 != 0),
            Self::Slow(v) => match v.seq_get(i) {
                Some(Val::Bool(b)) => Ok(b),
                _ => Err(RtErr::Custom("expected bool element in bulk column".into())),
            },
        }
    }
}

enum BoundInput<'a, 'gc> {
    Scalar(u64),
    IntArray {
        slice: RawIntSlice<'a, 'gc>,
        len: usize,
        broadcast: bool,
    },
    FloatArray {
        slice: RawFloatSlice<'a, 'gc>,
        len: usize,
        broadcast: bool,
    },
    BoolArray {
        slice: RawBoolSlice<'a, 'gc>,
        len: usize,
        broadcast: bool,
    },
    GatherInt {
        data: RawIntSlice<'a, 'gc>,
        ids: RawIntSlice<'a, 'gc>,
        broadcast: bool,
    },
    GatherFloat {
        data: RawFloatSlice<'a, 'gc>,
        ids: RawIntSlice<'a, 'gc>,
        broadcast: bool,
    },
    Range {
        start: i64,
    },
    Count,
    SeqLen {
        ctx: Ctx<'gc>,
        rows: Val<'gc>,
        len: usize,
    },
    IndexedInt {
        slice: RawIntSlice<'a, 'gc>,
        len: usize,
    },
    IndexedFloat {
        slice: RawFloatSlice<'a, 'gc>,
        len: usize,
    },
    IndexedBool {
        slice: RawBoolSlice<'a, 'gc>,
        len: usize,
    },
}

impl<'a, 'gc> BoundInput<'a, 'gc> {
    #[inline(always)]
    fn load(&self, lane: usize) -> RtResult<u64> {
        match self {
            Self::Scalar(bits) => Ok(*bits),
            Self::IntArray {
                slice, broadcast, ..
            } => {
                let i = if *broadcast { 0 } else { lane };
                Ok(slice.get(i)? as u64)
            }
            Self::FloatArray {
                slice, broadcast, ..
            } => {
                let i = if *broadcast { 0 } else { lane };
                Ok(slice.get(i)?.to_bits())
            }
            Self::BoolArray {
                slice, broadcast, ..
            } => {
                let i = if *broadcast { 0 } else { lane };
                Ok(u64::from(slice.get(i)?))
            }
            Self::GatherInt {
                data,
                ids,
                broadcast,
            } => {
                let k = if *broadcast { 0 } else { lane };
                let idx = ids.get(k)? as usize;
                Ok(data.get(idx)? as u64)
            }
            Self::GatherFloat {
                data,
                ids,
                broadcast,
            } => {
                let k = if *broadcast { 0 } else { lane };
                let idx = ids.get(k)? as usize;
                Ok(data.get(idx)?.to_bits())
            }
            Self::Range { start } => Ok(start.wrapping_add(lane as i64) as u64),
            Self::Count => Ok(lane as u64),
            Self::SeqLen { .. }
            | Self::IndexedInt { .. }
            | Self::IndexedFloat { .. }
            | Self::IndexedBool { .. } => Err(RtErr::Custom(
                "bulk lane load on non-lane input".into(),
            )),
        }
    }

    #[inline(always)]
    fn index(&self, idx: i64) -> RtResult<u64> {
        match self {
            Self::IndexedInt { slice, len } | Self::IntArray { slice, len, .. } => {
                let u = usize::try_from(idx).map_err(|_| RtErr::IndexOutOfBounds)?;
                if u >= *len {
                    return Err(RtErr::IndexOutOfBounds);
                }
                Ok(slice.get(u)? as u64)
            }
            Self::IndexedFloat { slice, len } | Self::FloatArray { slice, len, .. } => {
                let u = usize::try_from(idx).map_err(|_| RtErr::IndexOutOfBounds)?;
                if u >= *len {
                    return Err(RtErr::IndexOutOfBounds);
                }
                Ok(slice.get(u)?.to_bits())
            }
            Self::IndexedBool { slice, len } | Self::BoolArray { slice, len, .. } => {
                let u = usize::try_from(idx).map_err(|_| RtErr::IndexOutOfBounds)?;
                if u >= *len {
                    return Err(RtErr::IndexOutOfBounds);
                }
                Ok(u64::from(slice.get(u)?))
            }
            _ => Err(RtErr::Custom("bulk index on non-array input".into())),
        }
    }

    #[inline(always)]
    fn array_len(&self) -> RtResult<i64> {
        match self {
            Self::IntArray { len, .. }
            | Self::FloatArray { len, .. }
            | Self::BoolArray { len, .. }
            | Self::IndexedInt { len, .. }
            | Self::IndexedFloat { len, .. }
            | Self::IndexedBool { len, .. }
            | Self::SeqLen { len, .. } => Ok(*len as i64),
            _ => Err(RtErr::Custom("bulk len on non-array input".into())),
        }
    }
}

fn try_fast_int_slice_op(
    plan: &BulkPlan,
    bound: &[BoundInput<'_, '_>],
    out_len: usize,
) -> Option<BulkExecResult<Vec<i64>>> {
    if plan.has_branch || plan.output != BulkType::Int {
        return None;
    }
    match plan.steps.as_slice() {
        // Constant fill: `for _ in 0..n collect c`
        [BulkStep::ConstInt { dst: r0, val }] if *r0 == plan.result_reg => {
            Some(Ok(vec![*val; out_len]))
        }
        // Identity copy / range materialization: `for x in xs collect x` or `for i in a..b collect i`
        [BulkStep::LoadInput { dst: r0, input: 0 }] if *r0 == plan.result_reg => {
            match bound.first()? {
                BoundInput::Range { start } => {
                    let s = *start;
                    Some(Ok((0..out_len).map(|k| s.wrapping_add(k as i64)).collect()))
                }
                BoundInput::Count => Some(Ok((0..out_len).map(|k| k as i64).collect())),
                BoundInput::IntArray {
                    slice,
                    broadcast: false,
                    ..
                } => Some(match slice {
                    RawIntSlice::Ints(v) => Ok(v.to_vec()),
                    RawIntSlice::U8(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
                    RawIntSlice::U16(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
                    RawIntSlice::U32(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
                    RawIntSlice::I32(v) => Ok(v.iter().map(|&x| i64::from(x)).collect()),
                    RawIntSlice::Range => Ok((0..out_len).map(|k| k as i64).collect()),
                    _ => (0..out_len)
                        .map(|k| slice.get(k).map_err(BulkExecErr::Op))
                        .collect(),
                }),
                _ => None,
            }
        }
        // Unary: `LoadInput(0); ConstInt(c); IntBin(op, r0, r1)`
        [
            BulkStep::LoadInput { dst: r0, input: 0 },
            BulkStep::ConstInt { dst: r1, val: c },
            BulkStep::IntBin {
                dst: r2,
                op,
                lhs,
                rhs,
            },
        ] if *r2 == plan.result_reg && ((*lhs == *r0 && *rhs == *r1) || (*lhs == *r1 && *rhs == *r0)) =>
        {
            let swapped = *lhs == *r1;
            let Some(BoundInput::IntArray {
                slice, broadcast, ..
            }) = bound.first()
            else {
                return None;
            };
            if *broadcast {
                return None;
            }
            let c = *c;
            let op = *op;
            Some(run_int_const_fast(slice, out_len, c, op, swapped, 2))
        }
        // Binary: `LoadInput(0); LoadInput(1); IntBin(op, r0, r1)`
        [
            BulkStep::LoadInput { dst: r0, input: 0 },
            BulkStep::LoadInput { dst: r1, input: 1 },
            BulkStep::IntBin {
                dst: r2,
                op,
                lhs,
                rhs,
            },
        ] if *r2 == plan.result_reg && *lhs == *r0 && *rhs == *r1 => {
            let op = *op;
            let (Some(b0), Some(b1)) = (bound.first(), bound.get(1)) else {
                return None;
            };
            match (b0, b1) {
                (
                    BoundInput::IntArray {
                        slice,
                        broadcast: false,
                        ..
                    },
                    BoundInput::Scalar(c),
                ) => Some(run_int_const_fast(slice, out_len, *c as i64, op, false, 2)),
                (
                    BoundInput::Scalar(c),
                    BoundInput::IntArray {
                        slice,
                        broadcast: false,
                        ..
                    },
                ) => Some(run_int_const_fast(slice, out_len, *c as i64, op, true, 2)),
                (
                    BoundInput::IntArray {
                        slice: a,
                        broadcast: false,
                        ..
                    },
                    BoundInput::IntArray {
                        slice: b,
                        broadcast: false,
                        ..
                    },
                ) => Some(run_int_pair_fast(a, b, out_len, op, 2)),
                _ => None,
            }
        }
        _ => None,
    }
}

fn run_int_const_fast(
    slice: &RawIntSlice<'_, '_>,
    n: usize,
    c: i64,
    op: BulkIntBin,
    swapped: bool,
    step: u16,
) -> BulkExecResult<Vec<i64>> {
    let mut out = Vec::with_capacity(n);
    macro_rules! loop_iter {
        ($iter:expr) => {
            if !swapped {
                for x in $iter {
                    out.push(
                        eval_int_bin(op, x, c)
                            .map_err(|kind| BulkExecErr::Step { kind, step })?,
                    );
                }
            } else {
                for x in $iter {
                    out.push(
                        eval_int_bin(op, c, x)
                            .map_err(|kind| BulkExecErr::Step { kind, step })?,
                    );
                }
            }
        };
    }
    match slice {
        RawIntSlice::Range => loop_iter!((0..n).map(|i| i as i64)),
        RawIntSlice::Ints(v) => loop_iter!(v.iter().copied()),
        RawIntSlice::U8(v) => loop_iter!(v.iter().map(|&x| i64::from(x))),
        RawIntSlice::U16(v) => loop_iter!(v.iter().map(|&x| i64::from(x))),
        RawIntSlice::U32(v) => loop_iter!(v.iter().map(|&x| i64::from(x))),
        RawIntSlice::I32(v) => loop_iter!(v.iter().map(|&x| i64::from(x))),
        _ => {
            for i in 0..n {
                let x = slice.get(i)?;
                let v = if !swapped {
                    eval_int_bin(op, x, c)
                } else {
                    eval_int_bin(op, c, x)
                }
                .map_err(|kind| BulkExecErr::Step { kind, step })?;
                out.push(v);
            }
        }
    }
    Ok(out)
}

fn run_int_pair_fast(
    a: &RawIntSlice<'_, '_>,
    b: &RawIntSlice<'_, '_>,
    n: usize,
    op: BulkIntBin,
    step: u16,
) -> BulkExecResult<Vec<i64>> {
    let mut out = Vec::with_capacity(n);
    match (a, b) {
        (RawIntSlice::Ints(va), RawIntSlice::Ints(vb)) => {
            for (&x, &y) in va.iter().zip(vb.iter()) {
                out.push(
                    eval_int_bin(op, x, y).map_err(|kind| BulkExecErr::Step { kind, step })?,
                );
            }
        }
        (RawIntSlice::Range, RawIntSlice::Range) => {
            for i in 0..n {
                let x = i as i64;
                out.push(
                    eval_int_bin(op, x, x).map_err(|kind| BulkExecErr::Step { kind, step })?,
                );
            }
        }
        _ => {
            for i in 0..n {
                out.push(
                    eval_int_bin(op, a.get(i)?, b.get(i)?)
                        .map_err(|kind| BulkExecErr::Step { kind, step })?,
                );
            }
        }
    }
    Ok(out)
}

fn try_fast_float_slice_op(
    plan: &BulkPlan,
    bound: &[BoundInput<'_, '_>],
    out_len: usize,
) -> Option<RtResult<Vec<f64>>> {
    if plan.has_branch || plan.output != BulkType::Float {
        return None;
    }
    match plan.steps.as_slice() {
        // Constant float fill: `for _ in 0..n collect 0.0`
        [BulkStep::ConstFloat { dst: r0, bits }] if *r0 == plan.result_reg => {
            Some(Ok(vec![f64::from_bits(*bits); out_len]))
        }
        // Identity float copy: `for v in xs collect v`
        [BulkStep::LoadInput { dst: r0, input: 0 }] if *r0 == plan.result_reg => {
            let Some(BoundInput::FloatArray {
                slice: RawFloatSlice::Floats(v),
                broadcast: false,
                ..
            }) = bound.first()
            else {
                return None;
            };
            Some(Ok(v.to_vec()))
        }
        [
            BulkStep::LoadInput { dst: r0, input: 0 },
            BulkStep::FloatUnary {
                dst: r1,
                op,
                src,
                ..
            },
        ] if *r1 == plan.result_reg && *src == *r0 => {
            let Some(BoundInput::FloatArray {
                slice: RawFloatSlice::Floats(v),
                broadcast: false,
                ..
            }) = bound.first()
            else {
                return None;
            };
            let op = *op;
            let mut out = Vec::with_capacity(out_len);
            for &x in *v {
                out.push(eval_float_unary(op, x));
            }
            Some(Ok(out))
        }
        [
            BulkStep::LoadInput { dst: r0, input: 0 },
            BulkStep::ConstFloat { dst: r1, bits },
            BulkStep::FloatBin {
                dst: r2,
                op,
                lhs,
                rhs,
                ..
            },
        ] if *r2 == plan.result_reg && ((*lhs == *r0 && *rhs == *r1) || (*lhs == *r1 && *rhs == *r0)) =>
        {
            let Some(BoundInput::FloatArray {
                slice: RawFloatSlice::Floats(v),
                broadcast: false,
                ..
            }) = bound.first()
            else {
                return None;
            };
            let c = f64::from_bits(*bits);
            let op = *op;
            let swapped = *lhs == *r1;
            let mut out = Vec::with_capacity(out_len);
            if !swapped {
                for &x in *v {
                    out.push(eval_float_bin(op, x, c));
                }
            } else {
                for &x in *v {
                    out.push(eval_float_bin(op, c, x));
                }
            }
            Some(Ok(out))
        }
        [
            BulkStep::LoadInput { dst: r0, input: 0 },
            BulkStep::LoadInput { dst: r1, input: 1 },
            BulkStep::FloatBin {
                dst: r2,
                op,
                lhs,
                rhs,
                ..
            },
        ] if *r2 == plan.result_reg && *lhs == *r0 && *rhs == *r1 => {
            let op = *op;
            let (Some(b0), Some(b1)) = (bound.first(), bound.get(1)) else {
                return None;
            };
            match (b0, b1) {
                (
                    BoundInput::FloatArray {
                        slice: RawFloatSlice::Floats(va),
                        broadcast: false,
                        ..
                    },
                    BoundInput::FloatArray {
                        slice: RawFloatSlice::Floats(vb),
                        broadcast: false,
                        ..
                    },
                ) => {
                    let mut out = Vec::with_capacity(out_len);
                    for (&x, &y) in va.iter().zip(vb.iter()) {
                        out.push(eval_float_bin(op, x, y));
                    }
                    Some(Ok(out))
                }
                (
                    BoundInput::FloatArray {
                        slice: RawFloatSlice::Floats(va),
                        broadcast: false,
                        ..
                    },
                    BoundInput::Scalar(cbits),
                ) => {
                    let c = f64::from_bits(*cbits);
                    let mut out = Vec::with_capacity(out_len);
                    for &x in *va {
                        out.push(eval_float_bin(op, x, c));
                    }
                    Some(Ok(out))
                }
                (
                    BoundInput::Scalar(cbits),
                    BoundInput::FloatArray {
                        slice: RawFloatSlice::Floats(vb),
                        broadcast: false,
                        ..
                    },
                ) => {
                    let c = f64::from_bits(*cbits);
                    let mut out = Vec::with_capacity(out_len);
                    for &y in *vb {
                        out.push(eval_float_bin(op, c, y));
                    }
                    Some(Ok(out))
                }
                _ => None,
            }
        }
        _ => None,
    }
}

#[inline(always)]
fn eval_lane(
    steps: &[BulkStep],
    result_reg: usize,
    bound: &[BoundInput<'_, '_>],
    lane: usize,
    regs: &mut [u64; MAX_BULK_REGS],
) -> BulkExecResult<u64> {
    let mut pc = 0usize;
    let n = steps.len();
    while pc < n {
        match &steps[pc] {
            BulkStep::LoadInput { dst, input } => {
                regs[*dst as usize] = bound[*input as usize].load(lane)?;
            }
            BulkStep::LoadField { dst, slot, ty } => {
                let Some(BoundInput::SeqLen { ctx, rows, .. }) = bound.first() else {
                    return Err(RtErr::Custom("missing record driver".into()).into());
                };
                let slot = *slot as usize;
                let v = match rows.seq_get(lane) {
                    Some(Val::Instance(i)) => i.0.borrow().fields[slot],
                    Some(Val::InlineStruct(s)) => s.get_field(slot),
                    Some(Val::RegionInstance(r)) => ctx.region_get_field(r, slot)?,
                    _ => return Err(RtErr::Custom("expected a record in bulk input".into()).into()),
                };
                regs[*dst as usize] = read_val_as_bits(v, *ty)?;
            }
            BulkStep::IndexArray { dst, input, idx } => {
                let i = regs[*idx as usize] as i64;
                regs[*dst as usize] = bound[*input as usize]
                    .index(i)
                    .map_err(|kind| BulkExecErr::Step {
                        kind,
                        step: pc as u16,
                    })?;
            }
            BulkStep::ArrayLen { dst, input } => {
                regs[*dst as usize] = bound[*input as usize].array_len()? as u64;
            }
            BulkStep::ConstInt { dst, val } => {
                regs[*dst as usize] = *val as u64;
            }
            BulkStep::ConstFloat { dst, bits } => {
                regs[*dst as usize] = *bits;
            }
            BulkStep::ConstBool { dst, val } => {
                regs[*dst as usize] = u64::from(*val);
            }
            BulkStep::IntBin { dst, op, lhs, rhs } => {
                let a = regs[*lhs as usize] as i64;
                let b = regs[*rhs as usize] as i64;
                regs[*dst as usize] = eval_int_bin(*op, a, b).map_err(|kind| BulkExecErr::Step {
                    kind,
                    step: pc as u16,
                })? as u64;
            }
            BulkStep::IntDivFloat { dst, lhs, rhs } => {
                let a = regs[*lhs as usize] as i64;
                let b = regs[*rhs as usize] as i64;
                regs[*dst as usize] = (a as f64 / b as f64).to_bits();
            }
            BulkStep::IntCmp { dst, op, lhs, rhs } => {
                let a = regs[*lhs as usize] as i64;
                let b = regs[*rhs as usize] as i64;
                regs[*dst as usize] = u64::from(eval_int_cmp(*op, a, b));
            }
            BulkStep::IntUnary { dst, op, src } => {
                let a = regs[*src as usize] as i64;
                regs[*dst as usize] = eval_int_unary(*op, a).map_err(|kind| BulkExecErr::Step {
                    kind,
                    step: pc as u16,
                })? as u64;
            }
            BulkStep::FloatBin {
                dst, op, lhs, rhs, ..
            } => {
                let a = f64::from_bits(regs[*lhs as usize]);
                let b = f64::from_bits(regs[*rhs as usize]);
                regs[*dst as usize] = eval_float_bin(*op, a, b).to_bits();
            }
            BulkStep::FloatCmp { dst, op, lhs, rhs } => {
                let a = f64::from_bits(regs[*lhs as usize]);
                let b = f64::from_bits(regs[*rhs as usize]);
                regs[*dst as usize] = u64::from(eval_float_cmp(*op, a, b));
            }
            BulkStep::FloatUnary { dst, op, src, .. } => {
                let a = f64::from_bits(regs[*src as usize]);
                regs[*dst as usize] = eval_float_unary(*op, a).to_bits();
            }
            BulkStep::BoolBin { dst, op, lhs, rhs } => {
                let a = regs[*lhs as usize] != 0;
                let b = regs[*rhs as usize] != 0;
                regs[*dst as usize] = u64::from(eval_bool_bin(*op, a, b));
            }
            BulkStep::BoolNot { dst, src } => {
                regs[*dst as usize] = u64::from(regs[*src as usize] == 0);
            }
            BulkStep::IntToFloat { dst, src } => {
                let a = regs[*src as usize] as i64;
                regs[*dst as usize] = (a as f64).to_bits();
            }
            BulkStep::FloatToInt { dst, src } => {
                let a = f64::from_bits(regs[*src as usize]);
                regs[*dst as usize] = (a as i64) as u64;
            }
            BulkStep::JumpIfFalse { cond, target } => {
                if regs[*cond as usize] == 0 {
                    pc = *target as usize;
                    continue;
                }
            }
            BulkStep::Jump { target } => {
                pc = *target as usize;
                continue;
            }
            BulkStep::Move { dst, src } => {
                regs[*dst as usize] = regs[*src as usize];
            }
        }
        pc += 1;
    }
    Ok(regs[result_reg])
}

/// Whether any step in `plan` can raise a per-lane runtime fault (checked integer
/// arithmetic/overflow, div/mod by zero, invalid shift, or array bounds).
fn plan_can_fault(plan: &BulkPlan) -> bool {
    plan.steps.iter().any(BulkStep::can_fault)
}

/// Bind all runtime inputs to zero-copy typed views for lane evaluation.
fn bind_inputs<'a, 'gc>(
    ctx: Ctx<'gc>,
    plan: &BulkPlan,
    args: &[Val<'gc>],
    arg_offsets: &[usize],
    input_lens: &[usize],
    store_refs: &'a [Option<Ref<'_, ArrayStore<'gc>>>],
) -> RtResult<SmallVec<[BoundInput<'a, 'gc>; 8]>> {
    let mut bound = SmallVec::<[BoundInput<'a, 'gc>; 8]>::with_capacity(plan.inputs.len());
    for (i, kind) in plan.inputs.iter().enumerate() {
        let pos = arg_offsets[i];
        let broadcast = input_lens[i] == 1;
        let b = match *kind {
            BulkInputKind::Scalar(ty) => BoundInput::Scalar(read_val_as_bits(args[pos], ty)?),
            BulkInputKind::Array(BulkType::Int) => BoundInput::IntArray {
                slice: RawIntSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                len: input_lens[i],
                broadcast,
            },
            BulkInputKind::Array(BulkType::Float) => BoundInput::FloatArray {
                slice: RawFloatSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                len: input_lens[i],
                broadcast,
            },
            BulkInputKind::Array(BulkType::Bool) => BoundInput::BoolArray {
                slice: RawBoolSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                len: input_lens[i],
                broadcast,
            },
            BulkInputKind::Gather(BulkType::Int) => BoundInput::GatherInt {
                data: RawIntSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                ids: RawIntSlice::from_ref(store_refs[pos + 1].as_deref(), args[pos + 1]),
                broadcast,
            },
            BulkInputKind::Gather(BulkType::Float) => BoundInput::GatherFloat {
                data: RawFloatSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                ids: RawIntSlice::from_ref(store_refs[pos + 1].as_deref(), args[pos + 1]),
                broadcast,
            },
            BulkInputKind::Gather(BulkType::Bool) => {
                return Err(RtErr::Custom(
                    "bool gather is not supported in bulk numeric execution".into(),
                ));
            }
            BulkInputKind::Range { .. } => {
                let Val::Int(start) = args[pos] else {
                    return Err(RtErr::Custom("bulk range start must be an integer".into()));
                };
                BoundInput::Range { start }
            }
            BulkInputKind::Count => BoundInput::Count,
            BulkInputKind::SeqLen | BulkInputKind::RefLen => BoundInput::SeqLen {
                ctx,
                rows: args[pos],
                len: input_lens[i],
            },
            BulkInputKind::IndexedArray(BulkType::Int) => BoundInput::IndexedInt {
                slice: RawIntSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                len: input_lens[i],
            },
            BulkInputKind::IndexedArray(BulkType::Float) => BoundInput::IndexedFloat {
                slice: RawFloatSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                len: input_lens[i],
            },
            BulkInputKind::IndexedArray(BulkType::Bool) => BoundInput::IndexedBool {
                slice: RawBoolSlice::from_ref(store_refs[pos].as_deref(), args[pos]),
                len: input_lens[i],
            },
        };
        bound.push(b);
    }
    Ok(bound)
}

/// Check whether the designated final-read input can safely be overwritten in place:
/// same length as output, typed `Seq`, not aliased by any other runtime argument, and
/// not currently borrowed/frozen.
fn reusable_arg<'gc>(
    ctx: Ctx<'gc>,
    plan: &BulkPlan,
    args: &[Val<'gc>],
    arg_offsets: &[usize],
    out_len: usize,
) -> Option<Val<'gc>> {
    let k = plan.reuse_input? as usize;
    if !matches!(plan.inputs.get(k), Some(BulkInputKind::Array(t)) if *t == plan.output) {
        return None;
    }
    let pos = *arg_offsets.get(k)?;
    let dst_val = args[pos];
    let (Val::IntArray(dst_seq) | Val::FloatArray(dst_seq)) = dst_val else {
        return None;
    };
    if dst_seq.0.borrow().len() != out_len {
        return None;
    }
    if dst_seq.0.try_borrow_mut(&ctx).is_err() {
        return None;
    }
    for (j, other) in args.iter().enumerate() {
        if j == pos {
            continue;
        }
        if let Val::IntArray(other_seq) | Val::FloatArray(other_seq) = *other
            && gc_arena::Gc::ptr_eq(dst_seq.0, other_seq.0)
        {
            return None;
        }
    }
    Some(dst_val)
}

/// Execute `plan` over `args` in one VM op.
pub fn exec<'gc>(ctx: Ctx<'gc>, plan: &BulkPlan, args: &[Val<'gc>]) -> BulkExecResult<Val<'gc>> {
    if args.len() != plan.runtime_arg_count() {
        return Err(RtErr::Custom(format!(
            "bulk plan expects {} arguments, got {}",
            plan.runtime_arg_count(),
            args.len()
        ))
        .into());
    }
    if (plan.num_regs as usize) > MAX_BULK_REGS || (plan.result_reg as usize) >= MAX_BULK_REGS {
        return Err(RtErr::Custom("bulk plan register count out of range".into()).into());
    }

    // 1. Record argument offsets, validate leading gather indices FIRST (preserving
    //    `leading_gather_traps_before_empty_output`), and join broadcast lengths.
    let mut arg_offsets = SmallVec::<[usize; 8]>::with_capacity(plan.inputs.len());
    let mut input_lens = SmallVec::<[usize; 8]>::with_capacity(plan.inputs.len());
    let mut out_len: Option<usize> = None;
    let mut cursor = 0usize;
    for kind in &plan.inputs {
        arg_offsets.push(cursor);
        match *kind {
            BulkInputKind::Scalar(_) => {
                input_lens.push(1);
                cursor += 1;
            }
            BulkInputKind::Array(_) => {
                let len = args[cursor]
                    .seq_len()
                    .ok_or_else(|| RtErr::Custom("bulk array input must be a list".into()))?;
                input_lens.push(len);
                out_len = Some(join_len(out_len, len)?);
                cursor += 1;
            }
            BulkInputKind::Gather(_) => {
                let data_len = args[cursor]
                    .seq_len()
                    .ok_or_else(|| RtErr::Custom("bulk gather source must be a list".into()))?;
                let ids_len = validate_gather_indices(args[cursor + 1], data_len)?;
                input_lens.push(ids_len);
                out_len = Some(join_len(out_len, ids_len)?);
                cursor += 2;
            }
            BulkInputKind::Range { inclusive } => {
                let (Val::Int(start), Val::Int(end)) = (args[cursor], args[cursor + 1]) else {
                    return Err(RtErr::Custom(
                        "bulk range bounds must be integers".into(),
                    )
                    .into());
                };
                let bound = if inclusive {
                    end.checked_add(1).ok_or(RtErr::IntegerOverflow)?
                } else {
                    end
                };
                let len = if start >= bound {
                    0
                } else {
                    usize::try_from((bound as i128 - start as i128) as u128).unwrap_or(usize::MAX)
                };
                input_lens.push(len);
                out_len = Some(join_len(out_len, len)?);
                cursor += 2;
            }
            BulkInputKind::Count => {
                let Val::Int(n) = args[cursor] else {
                    return Err(RtErr::Custom(
                        "bulk count bound must be an integer".into(),
                    )
                    .into());
                };
                let len = if n <= 0 { 0 } else { n as usize };
                input_lens.push(len);
                out_len = Some(join_len(out_len, len)?);
                cursor += 1;
            }
            BulkInputKind::SeqLen => {
                let len = args[cursor]
                    .seq_len()
                    .ok_or_else(|| RtErr::Custom("bulk sequence input must be a list".into()))?;
                input_lens.push(len);
                out_len = Some(join_len(out_len, len)?);
                cursor += 1;
            }
            BulkInputKind::IndexedArray(_) | BulkInputKind::RefLen => {
                let len = args[cursor]
                    .seq_len()
                    .ok_or_else(|| RtErr::Custom("bulk indexed array must be a list".into()))?;
                input_lens.push(len);
                cursor += 1;
            }
        }
    }

    let out_len = out_len.unwrap_or(1);
    let reuse_val = reusable_arg(ctx, plan, args, &arg_offsets, out_len);

    if out_len == 0 {
        if let Some(dst_val) = reuse_val {
            return Ok(dst_val);
        }
        return Ok(ctx.new_seq());
    }

    // 2. Enforce VM memory budget before allocating output storage, preserving first-fault
    //    vs allocation order: if the plan can fault on an early lane before a scalar loop would
    //    have reached the allocation limit, probe lanes up to the budget capacity (zero heap
    //    allocation, bounded at 131,072 lanes) so arithmetic/bounds traps win over `TooLarge`.
    if let Err(too_large) = ctx.check_alloc_n(out_len, 8) {
        if plan_can_fault(plan) {
            let max_elems = crate::mem::max_object_bytes(ctx.state().mem.limit.get()) / 8;
            let probe_cap = out_len.min(max_elems).min(131_072);
            let mut store_refs =
                SmallVec::<[Option<Ref<'_, ArrayStore<'gc>>>; 8]>::with_capacity(args.len());
            for arg in args {
                let borrowed = match arg {
                    Val::IntArray(a) | Val::FloatArray(a) => Some(a.0.borrow()),
                    _ => None,
                };
                store_refs.push(borrowed);
            }
            let bound = bind_inputs(ctx, plan, args, &arg_offsets, &input_lens, &store_refs)?;
            let mut regs = [0u64; MAX_BULK_REGS];
            let result_reg = plan.result_reg as usize;
            for lane in 0..probe_cap {
                eval_lane(&plan.steps, result_reg, &bound, lane, &mut regs)?;
            }
        }
        return Err(too_large.into());
    }

    // 3. Zero-allocation in-place float fast path when single-input reused `Store::Floats`.
    // Note: `new_seq()` gives every `[]` literal a `Val::IntArray` tag whose inner
    // `ArrayStore` becomes `Floats` on first float push, so accept either seq tag.
    if plan.output == BulkType::Float
        && plan.inputs.len() == 1
        && matches!(plan.inputs[0], BulkInputKind::Array(BulkType::Float))
        && let Some(dst_val @ (Val::FloatArray(dst_seq) | Val::IntArray(dst_seq))) = reuse_val
        && let Ok(mut dst_guard) = dst_seq.0.try_borrow_mut(&ctx)
        && let ArrayStore::Floats(ref mut v) = *dst_guard
    {
        let mut regs = [0u64; MAX_BULK_REGS];
        let result_reg = plan.result_reg as usize;
        for slot in v.iter_mut() {
            let single = [BoundInput::Scalar(slot.to_bits())];
            let bits = eval_lane(&plan.steps, result_reg, &single, 0, &mut regs)?;
            *slot = f64::from_bits(bits);
        }
        return Ok(dst_val);
    }

    // 4. Borrow every input's typed ArrayStore for the duration of the compute loop, then drop
    //    all shared borrows before writing back to any reused destination store.
    enum BulkOut {
        Ints(Vec<i64>),
        Floats(Vec<f64>),
    }

    let computed = {
        let mut store_refs = SmallVec::<[Option<Ref<'_, ArrayStore<'gc>>>; 8]>::with_capacity(args.len());
        for arg in args {
            let borrowed = match arg {
                Val::IntArray(a) | Val::FloatArray(a) => Some(a.0.borrow()),
                _ => None,
            };
            store_refs.push(borrowed);
        }

        let bound = bind_inputs(ctx, plan, args, &arg_offsets, &input_lens, &store_refs)?;

        match plan.output {
            BulkType::Int => {
                if let Some(res) = try_fast_int_slice_op(plan, &bound, out_len) {
                    BulkOut::Ints(res?)
                } else {
                    let mut out = Vec::with_capacity(out_len);
                    let mut regs = [0u64; MAX_BULK_REGS];
                    let result_reg = plan.result_reg as usize;
                    for lane in 0..out_len {
                        let bits = eval_lane(&plan.steps, result_reg, &bound, lane, &mut regs)?;
                        out.push(bits as i64);
                    }
                    BulkOut::Ints(out)
                }
            }
            BulkType::Float => {
                if let Some(res) = try_fast_float_slice_op(plan, &bound, out_len) {
                    BulkOut::Floats(res?)
                } else {
                    let mut out = Vec::with_capacity(out_len);
                    let mut regs = [0u64; MAX_BULK_REGS];
                    let result_reg = plan.result_reg as usize;
                    for lane in 0..out_len {
                        let bits = eval_lane(&plan.steps, result_reg, &bound, lane, &mut regs)?;
                        out.push(f64::from_bits(bits));
                    }
                    BulkOut::Floats(out)
                }
            }
            BulkType::Bool => {
                return Err(RtErr::Custom(
                    "bool output is not supported in bulk numeric execution".into(),
                )
                .into());
            }
        }
    };

    // 5. Commit output: reuse final-read destination Seq in place (0 new sequence stores)
    //    or wrap in a fresh typed IntArray / FloatArray.
    match computed {
        BulkOut::Ints(out) => {
            if let Some(dst_val @ (Val::IntArray(dst_seq) | Val::FloatArray(dst_seq))) = reuse_val
                && let Ok(mut dst) = dst_seq.0.try_borrow_mut(&ctx)
            {
                *dst = ArrayStore::integers(out);
                return Ok(dst_val);
            }
            Ok(Val::IntArray(ctx.new_int_array(out)))
        }
        BulkOut::Floats(out) => {
            if let Some(dst_val @ (Val::FloatArray(dst_seq) | Val::IntArray(dst_seq))) = reuse_val
                && let Ok(mut dst) = dst_seq.0.try_borrow_mut(&ctx)
            {
                *dst = ArrayStore::Floats(out);
                return Ok(dst_val);
            }
            Ok(Val::FloatArray(ctx.new_float_array(out)))
        }
    }
}
