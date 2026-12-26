#![allow(non_snake_case)]

use parse::expr::{EqualityOp::*, EvaluationOp::*, Literal::*, UnaryOp::*, *};
use rustc_hash::FxHashMap;
use shared::{Located, Location};

use crate::{Error, Solver, errors};

/// Raw reduction error -- carries just the location of the offending expression. The actual
/// miette `Diagnostic` (with `NamedSource`) is materialized at the boundary by
/// [`ReduceError::into_diag`], so this module stays free of any source-attachment plumbing.
/// Callers that have proven no errors can fire (e.g. compile's IR lowering) just `.expect()`.
#[derive(Debug)]
pub enum ReduceError {
    InvalidHex(Location),
    DivideByZero(Location),
    InvalidShift(Location),
    Overflow(Location),
    NegativePow {
        location: Location,
        base: i64,
        exponent: i64,
    },
}

pub type ReduceResult<T> = std::result::Result<T, ReduceError>;

impl ReduceError {
    /// Look up the source through `solver` and produce a full miette diagnostic.
    pub fn into_diag(self, solver: &Solver) -> Error {
        match self {
            Self::InvalidHex(loc) => errors::InvalidHex {
                src: solver.src(loc),
                at: loc.into(),
            }
            .into(),
            Self::DivideByZero(loc) => errors::DivideByZero {
                src: solver.src(loc),
                at: loc.into(),
            }
            .into(),
            Self::InvalidShift(loc) => errors::InvalidShift {
                src: solver.src(loc),
                at: loc.into(),
            }
            .into(),
            Self::Overflow(loc) => errors::ConstOverflow {
                src: solver.src(loc),
                at: loc.into(),
            }
            .into(),
            Self::NegativePow {
                location,
                base,
                exponent,
            } => errors::NegativePow {
                src: solver.src(location),
                at: location.into(),
                base,
                exponent,
            }
            .into(),
        }
    }
}

/// Checked 64-bit signed integer exponentiation for `exp >= 0`.
/// Handles `-1`, `0`, `1` for any non-negative `i64` exponent without
/// spuriously truncating exponents above `u32::MAX`, and returns `None` on
/// signed 64-bit overflow (r[impl lina.int.checked]).
pub(crate) fn checked_int_pow(base: i64, exp: i64) -> Option<i64> {
    debug_assert!(exp >= 0);
    match (base, exp) {
        (_, 0) | (1, _) => Some(1),
        (0, _) => Some(0),
        (-1, e) => Some(if e & 1 == 0 { 1 } else { -1 }),
        (b, 1) => Some(b),
        (b, e) => u32::try_from(e).ok().and_then(|e| b.checked_pow(e)),
    }
}

/// Evaluates a signed integer literal (`2`, `-1`, `(-1)`, `-(1)`, `-0x1`,
/// `+(-1)`, `--1`) without consulting variables or binary operators. Returns
/// `None` for any non-literal expression or overflowing unary op.
pub(crate) fn signed_int_lit(e: &Expr) -> Option<i64> {
    match e.kind() {
        ExprKind::Literal(Literal::Int(n)) => Some(*n),
        ExprKind::Literal(Literal::Hex(s)) => {
            i64::from_str_radix(s.trim_start_matches("0x"), 16).ok()
        }
        ExprKind::Grouping(g) => signed_int_lit(&g.inner),
        ExprKind::Unary(Unary {
            op: UnaryOp::Negative,
            right,
        }) => signed_int_lit(right)?.checked_neg(),
        ExprKind::Unary(Unary {
            op: UnaryOp::Positive,
            right,
        }) => signed_int_lit(right)?.checked_abs(),
        _ => None,
    }
}

/// Constant-folds numeric `lhs ^ rhs` per `lina.op.pow.types` and
/// `lina.int.checked`. `allow_float_neg` is true only when `rhs` was a
/// negative integer literal (or already typed as `float`), never for a
/// variable, const identifier, or compound expression.
pub(crate) fn evaluate_pow(
    lhs: Literal,
    rhs: Literal,
    allow_float_neg: bool,
    location: Location,
) -> ReduceResult<Option<Literal>> {
    Ok(match (lhs, rhs) {
        (Int(a), Int(b)) => {
            if b < 0 {
                if allow_float_neg {
                    Some(Float((a as f64).powf(b as f64)))
                } else {
                    return Err(ReduceError::NegativePow {
                        location,
                        base: a,
                        exponent: b,
                    });
                }
            } else {
                Some(Int(
                    checked_int_pow(a, b).ok_or(ReduceError::Overflow(location))?,
                ))
            }
        }
        (Float(a), Float(b)) => Some(Float(a.powf(b))),
        (Int(a), Float(b)) => Some(Float((a as f64).powf(b))),
        (Float(a), Int(b)) => Some(Float(a.powf(b as f64))),
        _ => None,
    })
}

/// Constant-folds an expression. The single source of truth for reduction shape -- `resolve`
/// lets callers plug in their own meaning for `Ident` leaves (e.g. consult a const table).
/// Restricted to leaves and arithmetic-style composites (no `Block`/`If`) because that's all
/// const-position rhs's need; lifting that restriction means revisiting `is_const_expr` too.
pub fn reduce<F: Fn(&Expr) -> Option<Literal>>(
    expr: &Expr,
    resolve: &F,
) -> ReduceResult<Option<Literal>> {
    let lit = |e| reduce(e, resolve);
    match expr.kind() {
        ExprKind::Ident(_) => Ok(resolve(expr)),
        ExprKind::Literal(l) => reduce_literal(l, expr.location(), resolve),
        ExprKind::Grouping(g) => lit(&g.inner),
        ExprKind::Unary(u) => {
            let Some(right) = lit(&u.right)? else {
                return Ok(None);
            };
            Ok(match (&u.op, right) {
                (Not, True) => Some(False),
                (Not, False) => Some(True),
                (Positive, Int(v)) => Some(Int(
                    v.checked_abs()
                        .ok_or(ReduceError::Overflow(expr.location()))?,
                )),
                (Positive, Float(v)) => Some(Float(f64::abs(v))),
                (Negative, Int(v)) => Some(Int(
                    v.checked_neg()
                        .ok_or(ReduceError::Overflow(expr.location()))?,
                )),
                (Negative, Float(v)) => Some(Float(std::ops::Neg::neg(v))),
                (BitwiseNot, Int(v)) => Some(Int(std::ops::Not::not(v))),
                _ => None,
            })
        }
        ExprKind::Evaluation(e) => {
            let Some(l) = lit(&e.left)? else {
                return Ok(None);
            };
            let Some(r) = lit(&e.right)? else {
                return Ok(None);
            };
            if e.op == Pow {
                let negative_lit = signed_int_lit(&e.right).is_some_and(|n| n < 0);
                return evaluate_pow(l, r, negative_lit, expr.location());
            }
            evaluate(l, e.op, r, expr.location())
        }
        ExprKind::Equality(e) => {
            let Some(l) = lit(&e.left)? else {
                return Ok(None);
            };
            let Some(r) = lit(&e.right)? else {
                return Ok(None);
            };
            compare(l, e.op, r, resolve)
        }
        ExprKind::Logical(l) => {
            let Some(lhs) = lit(&l.left)? else {
                return Ok(None);
            };
            match (l.op, lhs) {
                (LogicalOp::And, False) => Ok(Some(False)),
                (LogicalOp::Or, True) => Ok(Some(True)),
                (LogicalOp::And, True) | (LogicalOp::Or, False) => match lit(&l.right)? {
                    Some(True) => Ok(Some(True)),
                    Some(False) => Ok(Some(False)),
                    _ => Ok(None),
                },
                _ => Ok(None),
            }
        }
        // anything without an arm above (calls like `xs.len()`, accesses, ...) still gets a
        // shot through `resolve` -- callers without an opinion answer `None` as before.
        _ => Ok(resolve(expr)),
    }
}

/// Reduce with no Ident-resolution context. Convenience wrapper for callers that don't have
/// a const table (tests, compile's IR lowering of already-vetted const arrays).
pub fn reduce_simple(expr: &Expr) -> ReduceResult<Option<Literal>> {
    reduce(expr, &|_| None)
}

fn reduce_literal<F: Fn(&Expr) -> Option<Literal>>(
    lit: &Literal,
    location: Location,
    resolve: &F,
) -> ReduceResult<Option<Literal>> {
    match lit {
        True | False | Null | Unit | String(_) | Int(_) | Float(_) => Ok(Some(lit.clone())),
        Hex(s) => Ok(Some(Int(i64::from_str_radix(
            s.trim_start_matches("0x"),
            16,
        )
        .map_err(|_| ReduceError::InvalidHex(location))?))),
        Array(a) | Tuple(a) => {
            for e in a.iter() {
                if reduce(e, resolve)?.is_none() {
                    return Ok(None);
                }
            }
            Ok(Some(lit.clone()))
        }
        // a bare `{ … }` folds like a dict: the literal is kept whole, and the
        // emitter makes it the struct its slot expects or a dict from the type
        // the checker gave it (r[impl lina.record.const])
        Record(fields) => {
            for (_, e) in fields.iter() {
                if reduce(e, resolve)?.is_none() {
                    return Ok(None);
                }
            }
            Ok(Some(lit.clone()))
        }
        Struct(s) => {
            for (_, e) in s.fields.iter() {
                if reduce(e, resolve)?.is_none() {
                    return Ok(None);
                }
            }
            if let Some(base) = &s.base
                && reduce(base, resolve)?.is_none()
            {
                return Ok(None);
            }
            Ok(Some(lit.clone()))
        }
    }
}

fn evaluate(
    lhs: Literal,
    op: EvaluationOp,
    rhs: Literal,
    location: Location,
) -> ReduceResult<Option<Literal>> {
    fn math_floats(
        a: f64,
        op: EvaluationOp,
        b: f64,
        location: Location,
    ) -> ReduceResult<Option<f64>> {
        Ok(match op {
            Plus => Some(a + b),
            Minus => Some(a - b),
            Divide => {
                if b == 0.0 {
                    Err(ReduceError::DivideByZero(location))?
                } else {
                    Some(a / b)
                }
            }
            Multiply => Some(a * b),
            _ => None,
        })
    }

    Ok(match (lhs, rhs) {
        (String(str_a), String(str_b)) => {
            let mut new_str = str_a;
            new_str.push_str(&str_b);
            Some(Literal::String(new_str))
        }

        (Int(a), Int(b)) => match op {
            Plus => Some(Int(
                a.checked_add(b).ok_or(ReduceError::Overflow(location))?,
            )),
            Minus => Some(Int(
                a.checked_sub(b).ok_or(ReduceError::Overflow(location))?,
            )),
            Divide => Some(Float(a as f64 / b as f64)),
            Multiply => Some(Int(
                a.checked_mul(b).ok_or(ReduceError::Overflow(location))?,
            )),
            Div | Obelus => {
                if b == 0 {
                    Err(ReduceError::DivideByZero(location))?
                } else {
                    Some(Int(a
                        .checked_div(b)
                        .ok_or(ReduceError::Overflow(location))?))
                }
            }
            Modulo => {
                if b == 0 {
                    Err(ReduceError::DivideByZero(location))?
                } else {
                    Some(Int(a
                        .checked_rem(b)
                        .ok_or(ReduceError::Overflow(location))?))
                }
            }
            And => Some(Int(a & b)),
            Or => Some(Int(a | b)),
            Xor => Some(Int(a ^ b)),
            Nand => Some(Int(!(a & b))),
            Nor => Some(Int(!(a | b))),
            BitShiftLeft => {
                let s: u32 = b.try_into().map_err(|_| ReduceError::InvalidShift(location))?;
                Some(Int(a
                    .checked_shl(s)
                    .ok_or(ReduceError::InvalidShift(location))?))
            }
            BitShiftRight => {
                let s: u32 = b.try_into().map_err(|_| ReduceError::InvalidShift(location))?;
                Some(Int(a
                    .checked_shr(s)
                    .ok_or(ReduceError::InvalidShift(location))?))
            }
            // a named operator has no built-in meaning on numbers: nothing to fold
            Wedge | Vee | Dot | Cross | Compose | Tensor | Odot | Intersect | Union | Ominus
            | Uplus | Boxplus | Boxminus | Approx | Pow => None,
        },

        (Float(float_a), Float(float_b)) => math_floats(float_a, op, float_b, location)?.map(Float),
        (Int(int), Float(float)) => math_floats(int as f64, op, float, location)?.map(Float),
        (Float(float), Int(int)) => math_floats(float, op, int as f64, location)?.map(Float),

        _ => None,
    })
}

#[derive(Debug, Clone, PartialEq, Eq, Hash)]
enum ReduceFieldKey {
    Ident(std::string::String),
    Int(usize),
}

fn flatten_struct_fields<F: Fn(&Expr) -> Option<Literal>>(
    s: &parse::StructLiteral,
    resolve: &F,
) -> ReduceResult<Option<FxHashMap<ReduceFieldKey, Literal>>> {
    let mut out = if let Some(base) = &s.base {
        let Some(Literal::Struct(base_s)) = reduce(base, resolve)? else {
            return Ok(None);
        };
        if base_s.name != s.name {
            return Ok(None);
        }
        let Some(base_fields) = flatten_struct_fields(&base_s, resolve)? else {
            return Ok(None);
        };
        base_fields
    } else {
        FxHashMap::default()
    };
    for (key, expr) in &s.fields {
        let Some(val) = reduce(expr, resolve)? else {
            return Ok(None);
        };
        let fk = match key {
            parse::FieldKey::Ident(i) => ReduceFieldKey::Ident(i.lexeme.clone()),
            parse::FieldKey::Int(n) => ReduceFieldKey::Int(*n),
        };
        out.insert(fk, val);
    }
    Ok(Some(out))
}

/// Structural literal equality aligned with runtime `Val::eq`:
/// - Named struct fields and record/dict keys compare order-independently
///   (with `..base` struct updates flattened and last-write-wins on duplicate
///   record keys).
/// - Numeric equality preserves exact `i64` comparison, IEEE-754 float
///   comparison (`-0.0 == 0.0`, `NaN != NaN`), and `int`/`float` cross-equality
///   `(a as f64) == b`, including inside nested composites.
/// - Distinct runtime kinds (`Array` vs `Tuple`, `Struct` vs `Record`,
///   `Bool` vs `Int`, `Null` vs `Unit`, distinct struct names) compare unequal.
fn literal_eq<F: Fn(&Expr) -> Option<Literal>>(
    lhs: &Literal,
    rhs: &Literal,
    resolve: &F,
) -> ReduceResult<Option<bool>> {
    match (lhs, rhs) {
        (True, True) | (False, False) => Ok(Some(true)),
        (True, False) | (False, True) => Ok(Some(false)),
        (Null, Null) | (Unit, Unit) => Ok(Some(true)),
        (String(a), String(b)) => Ok(Some(a == b)),
        (Int(a), Int(b)) => Ok(Some(a == b)),
        (Float(a), Float(b)) => Ok(Some(a == b)),
        (Int(a), Float(b)) | (Float(b), Int(a)) => Ok(Some((*a as f64) == *b)),
        (Array(a), Array(b)) | (Tuple(a), Tuple(b)) => {
            if a.len() != b.len() {
                return Ok(Some(false));
            }
            for (ea, eb) in a.iter().zip(b.iter()) {
                let Some(la) = reduce(ea, resolve)? else {
                    return Ok(None);
                };
                let Some(lb) = reduce(eb, resolve)? else {
                    return Ok(None);
                };
                match literal_eq(&la, &lb, resolve)? {
                    Some(true) => {}
                    other => return Ok(other),
                }
            }
            Ok(Some(true))
        }
        (Record(a), Record(b)) => {
            let mut map_a: FxHashMap<&str, Literal> = FxHashMap::default();
            for (k, e) in a {
                let Some(v) = reduce(e, resolve)? else {
                    return Ok(None);
                };
                map_a.insert(&k.lexeme, v);
            }
            let mut map_b: FxHashMap<&str, Literal> = FxHashMap::default();
            for (k, e) in b {
                let Some(v) = reduce(e, resolve)? else {
                    return Ok(None);
                };
                map_b.insert(&k.lexeme, v);
            }
            if map_a.len() != map_b.len() {
                return Ok(Some(false));
            }
            for (k, va) in &map_a {
                let Some(vb) = map_b.get(k) else {
                    return Ok(Some(false));
                };
                match literal_eq(va, vb, resolve)? {
                    Some(true) => {}
                    other => return Ok(other),
                }
            }
            Ok(Some(true))
        }
        (Struct(a), Struct(b)) => {
            if a.name != b.name {
                return Ok(Some(false));
            }
            let Some(fields_a) = flatten_struct_fields(a, resolve)? else {
                return Ok(None);
            };
            let Some(fields_b) = flatten_struct_fields(b, resolve)? else {
                return Ok(None);
            };
            if fields_a.len() != fields_b.len() {
                return Ok(Some(false));
            }
            for (k, va) in &fields_a {
                let Some(vb) = fields_b.get(k) else {
                    return Ok(Some(false));
                };
                match literal_eq(va, vb, resolve)? {
                    Some(true) => {}
                    other => return Ok(other),
                }
            }
            Ok(Some(true))
        }
        _ => Ok(Some(false)),
    }
}

fn compare<F: Fn(&Expr) -> Option<Literal>>(
    lhs: Literal,
    op: EqualityOp,
    rhs: Literal,
    resolve: &F,
) -> ReduceResult<Option<Literal>> {
    fn ordered<T: PartialOrd>(a: T, op: EqualityOp, b: T) -> Literal {
        match op {
            Greater if a > b => True,
            Greater => False,
            GreaterOrEqual if a >= b => True,
            GreaterOrEqual => False,
            Less if a < b => True,
            Less => False,
            LessOrEqual if a <= b => True,
            LessOrEqual => False,
            _ => unreachable!(),
        }
    }

    match op {
        Equal => Ok(literal_eq(&lhs, &rhs, resolve)?.map(|eq| if eq { True } else { False })),
        NotEqual => Ok(literal_eq(&lhs, &rhs, resolve)?.map(|eq| if eq { False } else { True })),
        _ => {
            let (lhs, rhs) = match (lhs, rhs) {
                (Int(int), Float(float)) => (Float(int as f64), Float(float)),
                (Float(float), Int(int)) => (Float(float), Float(int as f64)),
                other => other,
            };
            Ok(match (lhs, rhs) {
                (Int(a), Int(b)) => Some(ordered(a, op, b)),
                (Float(a), Float(b)) => Some(ordered(a, op, b)),
                (String(a), String(b)) => Some(ordered(a, op, b)),
                _ => None,
            })
        }
    }
}
