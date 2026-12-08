//! `Percent` — a first-class ratio/proportion (`10%`, `x%`).
//!
//! Storing percentage points (`10%` holds `value = 10.0`) avoids IEEE-754 drift
//! on percentage-point sums (`10% + 20% == 30%` exactly) and preserves the
//! distinction between a ratio and an absolute measurement:
//! - `10% + 5% == 15%`, `100% - 20% == 80%`
//! - `10% * 50% == 5%`, `20% / 10% == 2.0`, `10% / 2 == 5%`
//! - `100 * 10% == 10.0`, `100usd * (100% + 10%) == 110usd`
//! - `100 ± 10%` and `let t = 10%; 100 ± t` both produce `90..110`
//! - `100 + 10%` and `50% < 4` are compile-time errors (no silent `100.1` or `0.5 < 4`).

use macros::{MimasStruct, native};
use vm::conversion::MimasType;
use vm::{BinOp, Ctx, RtErr, RtResult, UnaryOp, Val, api::Api};

use super::interval::Interval;

/// r[impl mimas.num.percent]
#[derive(Debug, Clone, Copy, MimasStruct)]
pub struct Percent {
    /// Percentage points: `10%` has `value == 10.0` (ratio `0.1`).
    pub value: f64,
}

impl Percent {
    pub fn ratio(self) -> f64 {
        self.value / 100.0
    }
}

pub(crate) mod pct {
    use super::*;

    fn to_f64(v: Val<'_>) -> Option<f64> {
        match v {
            Val::Float(f) => Some(f),
            Val::Int(i) => Some(i as f64),
            _ => None,
        }
    }

    /// `Percent::of(x)` — constructs a `Percent` from percentage points (`x%`).
    #[native]
    pub fn of<'gc>(_ctx: Ctx<'gc>, x: Val<'gc>) -> Result<Percent, RtErr> {
        match to_f64(x) {
            Some(v) => Ok(Percent { value: v }),
            None => Err(RtErr::InvalidArgument(
                "`Percent::of` takes an int or float".into(),
            )),
        }
    }

    /// `Percent::from_ratio(r)` — constructs a `Percent` from a bare ratio (`0.25` -> `25%`).
    #[native]
    pub fn from_ratio<'gc>(_ctx: Ctx<'gc>, r: Val<'gc>) -> Result<Percent, RtErr> {
        match to_f64(r) {
            Some(v) => Ok(Percent { value: v * 100.0 }),
            None => Err(RtErr::InvalidArgument(
                "`Percent::from_ratio` takes an int or float".into(),
            )),
        }
    }

    /// `p.ratio()` — explicit conversion to the dimensionless `float` ratio (`10%` -> `0.1`).
    #[native]
    pub fn ratio<'gc>(_ctx: Ctx<'gc>, p: Percent) -> f64 {
        p.ratio()
    }

    /// `p.abs()` — absolute percentage magnitude (`(-10%).abs() == 10%`).
    #[native]
    pub fn abs<'gc>(_ctx: Ctx<'gc>, p: Percent) -> Percent {
        Percent {
            value: p.value.abs(),
        }
    }

    /// `p.to_str()` — human-readable percentage string (`10%`, `12.5%`).
    #[native]
    pub fn to_str<'gc>(_ctx: Ctx<'gc>, p: Percent) -> String {
        let mut out = String::new();
        shared::units::shown_number_into(&mut out, p.value);
        out.push('%');
        out
    }

    pub fn bin<'gc>(ctx: Ctx<'gc>, a: Val<'gc>, b: Val<'gc>, op: BinOp) -> RtResult<Val<'gc>> {
        let pa = Percent::from_value(ctx, a).ok();
        let pb = Percent::from_value(ctx, b).ok();
        match (pa, pb) {
            (Some(x), Some(y)) => match op {
                BinOp::Add => Ok(Percent {
                    value: x.value + y.value,
                }
                .into_value(ctx)),
                BinOp::Sub => Ok(Percent {
                    value: x.value - y.value,
                }
                .into_value(ctx)),
                BinOp::Mult => Ok(Percent {
                    value: (x.value * y.value) / 100.0,
                }
                .into_value(ctx)),
                BinOp::Div => Ok(Val::Float(x.value / y.value)),
                BinOp::LessThan => Ok(Val::Bool(x.value < y.value)),
                BinOp::LessEqual => Ok(Val::Bool(x.value <= y.value)),
                BinOp::GreaterThan => Ok(Val::Bool(x.value > y.value)),
                BinOp::GreaterEqual => Ok(Val::Bool(x.value >= y.value)),
                _ => Err(RtErr::invalid_bin(a, op, b)),
            },
            (Some(p), None) => match op {
                BinOp::Mult => {
                    if let Some(n) = to_f64(b) {
                        Ok(Val::Float((p.value * n) / 100.0))
                    } else if let Ok(iv) = Interval::from_value(ctx, b) {
                        let lo = (iv.lo * p.value) / 100.0;
                        let mid = (iv.mid * p.value) / 100.0;
                        let hi = (iv.hi * p.value) / 100.0;
                        Ok(Interval {
                            lo: lo.min(hi),
                            mid,
                            hi: lo.max(hi),
                        }
                        .into_value(ctx))
                    } else {
                        Err(RtErr::invalid_bin(a, op, b))
                    }
                }
                BinOp::Div => {
                    if let Some(n) = to_f64(b) {
                        Ok(Percent {
                            value: p.value / n,
                        }
                        .into_value(ctx))
                    } else {
                        Err(RtErr::invalid_bin(a, op, b))
                    }
                }
                _ => Err(RtErr::invalid_bin(a, op, b)),
            },
            (None, Some(p)) => match op {
                BinOp::Mult => {
                    if let Some(n) = to_f64(a) {
                        Ok(Val::Float((n * p.value) / 100.0))
                    } else if let Ok(iv) = Interval::from_value(ctx, a) {
                        let lo = (iv.lo * p.value) / 100.0;
                        let mid = (iv.mid * p.value) / 100.0;
                        let hi = (iv.hi * p.value) / 100.0;
                        Ok(Interval {
                            lo: lo.min(hi),
                            mid,
                            hi: lo.max(hi),
                        }
                        .into_value(ctx))
                    } else {
                        Err(RtErr::invalid_bin(a, op, b))
                    }
                }
                _ => Err(RtErr::invalid_bin(a, op, b)),
            },
            (None, None) => Err(RtErr::invalid_bin(a, op, b)),
        }
    }

    pub fn un<'gc>(ctx: Ctx<'gc>, a: Val<'gc>, op: UnaryOp) -> RtResult<Val<'gc>> {
        let Ok(p) = Percent::from_value(ctx, a) else {
            return Err(RtErr::InvalidUnaryOperand);
        };
        match op {
            UnaryOp::Negative => Ok(Percent { value: -p.value }.into_value(ctx)),
            UnaryOp::Positive => Ok(p.into_value(ctx)),
            _ => Err(RtErr::InvalidUnaryOperand),
        }
    }
}

/// Register `Percent`, its constructors, methods and operators.
pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add_adt::<Percent>();
    api.add_assoc_of::<Percent, _, _>("of", pct::of);
    api.add_assoc_of::<Percent, _, _>("from_ratio", pct::from_ratio);
    api.add_method(pct::ratio);
    api.add_method(pct::abs);
    api.add_method(pct::to_str);
    api.add_bin_op::<Percent, _>(pct::bin);
    api.add_unary_op::<Percent, _>(pct::un);
}
