use api::Intrinsic;
use macros::native;
use shared::{Literal, Ty};
use vm::{Ctx, RtErr, Val, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add_method(abs);
    api.add_method(min);
    api.add_method(max);
    api.add_method(clamp);
    api.add_method(pow);
    api.add_method(wrap);
    api.add_method(checked_add);
    api.add_method(checked_mul);
    api.add_method(to_str);
    api.add_method(to);
    let id = api.add_method(to_float);
    api.mark_intrinsic(id, Intrinsic::ToFloat);
    api.add_assoc(Ty::Int, random);
    api.add_glyph_method(Ty::Int, "random", "🎲");
    api.assoc_constant(
        Ty::Int,
        "MAX",
        Ty::Int,
        Literal::Int(i64::MAX),
        "The largest int, `9223372036854775807` -- a running minimum over ints can start here.",
    );
    api.assoc_constant(
        Ty::Int,
        "MIN",
        Ty::Int,
        Literal::Int(i64::MIN),
        "The smallest int, `-9223372036854775808`.",
    );
}

fn floored_wrap_i64(n: i64, m: i64) -> Result<i64, RtErr> {
    if m == 0 {
        return Err(RtErr::InvalidArgument(format!(
            "{n}.wrap(0): there is no range to wrap into"
        )));
    }
    // `i64::MIN % -1` overflows in Rust because the signed quotient (`2^63`)
    // does not fit in `i64`, even though the exact floored remainder is `0`
    // (`-2^63 = (-1) * 2^63 + 0`).
    let Some(r) = n.checked_rem(m) else {
        return Ok(0);
    };
    Ok(if r != 0 && (r < 0) != (m < 0) { r + m } else { r })
}

#[native]
#[effects()]
/// The number wrapped into `0..n` (floored modulo): `(-1).wrap(4)` is 3, where
/// `-1 mod 4` keeps the sign and is -1. A negative `n` wraps into `n+1..=0`.
///
/// ```lina
/// let a = (-1).wrap(4);  // 3
/// let b = 9.wrap(4);     // 1
/// ```
/// r[impl lina.op.wrap]
fn wrap<'gc>(n: i64, m: i64) -> Result<i64, RtErr> {
    floored_wrap_i64(n, m)
}

// r[impl lina.int.checked]
#[native]
#[effects()]
/// Returns the absolute value.
///
/// ```lina
/// let a = (-7).abs(); // 7
/// ```
fn abs<'gc>(n: i64) -> Result<i64, RtErr> {
    n.checked_abs().ok_or(RtErr::IntegerOverflow)
}

#[native]
#[effects()]
/// Returns the smaller of the number and `other`.
///
/// ```lina
/// let a = 3.min(8); // 3
/// ```
fn min<'gc>(a: i64, b: i64) -> i64 {
    a.min(b)
}

#[native]
#[effects()]
/// Returns the larger of the number and `other`.
///
/// ```lina
/// let a = 3.max(8);        // 8
/// let hp = (5 - 9).max(0); // 0
/// ```
fn max<'gc>(a: i64, b: i64) -> i64 {
    a.max(b)
}

#[native]
#[effects()]
/// Returns the number raised to the power `exponent`, an int. The exponent must not be
/// negative (`2.pow(-1)` is a half: write `2.0.pow(-1.0)`), and a power outside signed
/// 64-bit integer range is an overflow error rather than a wrapped number or float.
///
/// ```lina
/// let a = 2.pow(10); // 1024
/// let b = 7.pow(0);  // 1
/// let c = (-3).pow(3); // -27
/// ```
// r[impl lina.op.pow.types] r[impl lina.int.checked]
fn pow<'gc>(n: i64, exponent: i64) -> Result<i64, RtErr> {
    if exponent < 0 {
        return Err(RtErr::InvalidArgument(format!(
            "pow needs an exponent of 0 or more, got {exponent}; a negative power is a float (`{n}.0.pow({exponent}.0)`)"
        )));
    }
    let result = match (n, exponent) {
        (_, 0) | (1, _) => Some(1),
        (0, _) => Some(0),
        (-1, e) => Some(if e & 1 == 0 { 1 } else { -1 }),
        (b, 1) => Some(b),
        (b, e) => u32::try_from(e).ok().and_then(|e| b.checked_pow(e)),
    };
    result.ok_or(RtErr::IntegerOverflow)
}

#[native]
#[effects()]
/// Returns the number moved into the range from `low` to `high`, inclusive. A number already in
/// the range comes back unchanged.
///
/// ```lina
/// let a = 15.clamp(0, 10);   // 10
/// let b = (-3).clamp(0, 10); // 0
/// let c = 4.clamp(0, 10);    // 4
/// ```
fn clamp<'gc>(n: i64, lo: i64, hi: i64) -> Result<i64, RtErr> {
    if lo > hi {
        return Err(RtErr::InvalidArgument("clamp requires lo <= hi".into()));
    }
    Ok(n.clamp(lo, hi))
}

#[native]
#[effects()]
/// Checked 64-bit integer addition: returns the sum, or `null` on signed
/// 64-bit overflow instead of trapping or wrapping.
///
/// ```lina
/// let ok = 10.checked_add(32);      // 42
/// let ov = int::MAX.checked_add(1); // null
/// ```
/// r[impl lina.int.checked]
fn checked_add<'gc>(a: i64, b: i64) -> Option<i64> {
    a.checked_add(b)
}

#[native]
#[effects()]
/// Checked 64-bit integer multiplication: returns the product, or `null` on
/// signed 64-bit overflow instead of trapping or wrapping.
///
/// ```lina
/// let ok = 6.checked_mul(7);        // 42
/// let ov = int::MAX.checked_mul(2); // null
/// ```
/// r[impl lina.int.checked]
fn checked_mul<'gc>(a: i64, b: i64) -> Option<i64> {
    a.checked_mul(b)
}

#[native]
#[effects()]
/// Returns the number written out in base 10, with a leading `-` if it's negative. An f-string
/// does the same inside a larger string.
///
/// ```lina
/// let a = (-42).to_str(); // "-42"
/// let b = f"{7} lives";   // "7 lives"
/// ```
fn to_str<'gc>(n: i64) -> String {
    n.to_string()
}

#[native]
#[effects(rng)]
/// Returns a random `int` that is at least `0` and less than `len`. That makes
/// `int::random(xs.len())` a random index into `xs`.
///
/// `len` must be greater than `0`.
///
/// ```lina
/// let roll = int::random(6) + 1; // 1 to 6
/// ```
fn random<'gc>(ctx: Ctx<'gc>, len: i64) -> Result<i64, RtErr> {
    if len <= 0 {
        return Err(RtErr::InvalidArgument("random requires len > 0".into()));
    }
    // one unit draw scaled — the same shape `mrt::random_int` produces,
    // so seeded interpreter and native streams stay in lockstep
    Ok(((super::rng::unit(ctx, "int::random")? * len as f64) as i64).clamp(0, len - 1))
}

#[native]
#[effects()]
/// Returns the number as a `float`. Arithmetic that mixes `int` and `float` converts on its own,
/// but passing an `int` where a `float` is expected doesn't, and needs this first:
///
/// ```lina
/// fn half(x: float) -> float {
///     x / 2.0
/// }
///
/// let n = 3;
/// let a = half(n.to_float());  // 1.5
/// let b = n.to_float().sqrt(); // 1.7320508075688772
/// ```
fn to_float<'gc>(v: i64) -> f64 {
    v as f64
}

/// `q.to("g")` on an int -- an int-valued quantity (`5.5kg.to_int()`) reads back in any
/// unit of the same kind, exactly like float's `to`, and `q.to(1g)` divides by the
/// quantity's scale without the string. The compiler checks the unit measures the same
/// thing; at runtime only the name has to be a unit. A computed unit string can fail,
/// so the sig is honest `float!`; literal units are proven at solve time and keep a
/// plain `float` return (see `frame_method_call`).
#[native]
#[effects()]
fn to<'gc>(n: i64, unit: Val<'gc>) -> Raisable<f64> {
    match unit {
        Val::Float(u) => Raisable::Ok(n as f64 / u),
        Val::Int(u) => Raisable::Ok(n as f64 / u as f64),
        Val::Str(u) => match shared::units::parse(u.as_str()) {
            Some((_, scale)) => Raisable::Ok(n as f64 / scale),
            None => Raisable::Raised(format!("`{}` isn't a unit", u.as_str())),
        },
        _ => Raisable::Raised("`to` needs a unit name or a quantity".into()),
    }
}

/// Same literal-unit proof as `float::to`'s -- the join keys on Rust path, so each `to`
/// registers its own validator (see `float.rs` for the contract).
fn valid_unit(args: &[shared::Literal]) -> Result<(), vm::api::LitFault> {
    match args.first() {
        Some(shared::Literal::Str(u)) if shared::units::parse(u).is_none() => {
            Err(vm::api::LitFault::from(format!("`{u}` isn't a unit")).arg(0))
        }
        _ => Ok(()),
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::to"),
        validate: valid_unit,
    }
}

#[cfg(test)]
mod tests {
    use super::floored_wrap_i64;
    use vm::RtErr;

    /// Independent wide (`i128`) oracle for signed floored modulo:
    /// computes `q = floor(n / m)` and `r = n - m * q` in exact `i128`
    /// arithmetic and verifies the defining floored-modulo axioms.
    fn i128_floored_wrap(n: i64, m: i64) -> i64 {
        assert_ne!(m, 0);
        let n128 = i128::from(n);
        let m128 = i128::from(m);
        let q_trunc = n128 / m128;
        let r_trunc = n128 - m128 * q_trunc;
        let q_floor = if r_trunc != 0 && ((n128 < 0) != (m128 < 0)) {
            q_trunc - 1
        } else {
            q_trunc
        };
        let r = n128 - m128 * q_floor;
        assert_eq!(m128 * q_floor + r, n128);
        if m128 > 0 {
            assert!(0 <= r && r < m128, "out of [0, {m128}): {r}");
        } else {
            assert!(m128 < r && r <= 0, "out of ({m128}, 0]: {r}");
        }
        i64::try_from(r).expect("signed floored remainder of i64 operands fits in i64")
    }

    // r[verify lina.op.wrap]
    #[test]
    fn floored_wrap_i64_matches_wide_i128_oracle_and_axioms() {
        let samples: &[i64] = &[
            i64::MIN,
            i64::MIN + 1,
            i64::MIN + 2,
            i64::MIN + 3,
            i64::MIN / 2,
            -1_000_000_007,
            -100,
            -9,
            -8,
            -7,
            -5,
            -4,
            -3,
            -2,
            -1,
            0,
            1,
            2,
            3,
            4,
            5,
            7,
            8,
            9,
            100,
            1_000_000_007,
            i64::MAX / 2,
            i64::MAX - 2,
            i64::MAX - 1,
            i64::MAX,
        ];

        for &n in samples {
            match floored_wrap_i64(n, 0) {
                Err(RtErr::InvalidArgument(msg)) => {
                    assert_eq!(msg, format!("{n}.wrap(0): there is no range to wrap into"));
                }
                other => panic!("expected InvalidArgument for ({n}).wrap(0), got {other:?}"),
            }

            for &m in samples {
                if m == 0 {
                    continue;
                }
                let expected = i128_floored_wrap(n, m);
                let got = floored_wrap_i64(n, m)
                    .unwrap_or_else(|e| panic!("unexpected error for ({n}).wrap({m}): {e:?}"));
                assert_eq!(got, expected, "mismatch for ({n}).wrap({m})");

                // Congruence in exact i128 arithmetic.
                assert_eq!(
                    (i128::from(n) - i128::from(got)) % i128::from(m),
                    0,
                    "congruence failed for ({n}).wrap({m}) = {got}"
                );
                // Range invariant: [0, m) when m > 0, (m, 0] when m < 0.
                if m > 0 {
                    assert!(0 <= got && got < m, "range failed for ({n}).wrap({m}) = {got}");
                } else {
                    assert!(m < got && got <= 0, "range failed for ({n}).wrap({m}) = {got}");
                }
                // Idempotence.
                assert_eq!(
                    floored_wrap_i64(got, m).unwrap(),
                    got,
                    "idempotence failed for ({n}).wrap({m}) = {got}"
                );
                // Periodicity under +/- m when the shifted dividend fits in i64.
                if let Some(n_plus) = n.checked_add(m) {
                    assert_eq!(
                        floored_wrap_i64(n_plus, m).unwrap(),
                        got,
                        "periodicity (+m) failed for n={n}, m={m}"
                    );
                }
                if let Some(n_minus) = n.checked_sub(m) {
                    assert_eq!(
                        floored_wrap_i64(n_minus, m).unwrap(),
                        got,
                        "periodicity (-m) failed for n={n}, m={m}"
                    );
                }
                // Simultaneous negation symmetry: (-n).wrap(-m) == -(n.wrap(m)).
                if let (Some(neg_n), Some(neg_m)) = (n.checked_neg(), m.checked_neg()) {
                    assert_eq!(
                        floored_wrap_i64(neg_n, neg_m).unwrap(),
                        -got,
                        "negation symmetry failed for n={n}, m={m}"
                    );
                }
            }
        }
    }

    // r[verify lina.op.wrap]
    #[test]
    fn floored_wrap_i64_extreme_spots() {
        assert_eq!(floored_wrap_i64(i64::MIN, -1).unwrap(), 0);
        assert_eq!(floored_wrap_i64(i64::MIN, 1).unwrap(), 0);
        assert_eq!(floored_wrap_i64(i64::MIN, -2).unwrap(), 0);
        assert_eq!(floored_wrap_i64(i64::MIN, 2).unwrap(), 0);
        assert_eq!(floored_wrap_i64(i64::MIN, -3).unwrap(), -2);
        assert_eq!(floored_wrap_i64(i64::MIN, 3).unwrap(), 1);
        assert_eq!(floored_wrap_i64(i64::MIN, -5).unwrap(), -3);
        assert_eq!(floored_wrap_i64(i64::MIN, 5).unwrap(), 2);
        assert_eq!(floored_wrap_i64(i64::MIN, i64::MIN).unwrap(), 0);
        assert_eq!(floored_wrap_i64(i64::MIN, i64::MIN + 1).unwrap(), -1);
        assert_eq!(floored_wrap_i64(i64::MIN, i64::MAX).unwrap(), i64::MAX - 1);
        assert_eq!(floored_wrap_i64(i64::MIN + 1, -1).unwrap(), 0);
        assert_eq!(floored_wrap_i64(i64::MIN + 1, i64::MIN).unwrap(), i64::MIN + 1);
        assert_eq!(floored_wrap_i64(i64::MIN + 1, i64::MAX).unwrap(), 0);
        assert_eq!(floored_wrap_i64(1, i64::MIN).unwrap(), i64::MIN + 1);
        assert_eq!(floored_wrap_i64(-1, i64::MIN).unwrap(), -1);
        assert_eq!(floored_wrap_i64(i64::MAX, i64::MIN).unwrap(), -1);
        assert_eq!(floored_wrap_i64(i64::MAX, -1).unwrap(), 0);
        assert_eq!(floored_wrap_i64(0, -1).unwrap(), 0);
        assert_eq!(floored_wrap_i64(0, i64::MIN).unwrap(), 0);
        assert_eq!(floored_wrap_i64(0, i64::MAX).unwrap(), 0);
    }
}
