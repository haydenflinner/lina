// r[impl lina.std.bits]
//! `std::bits` — exact two's-complement `u64` wrapping arithmetic, unsigned shifts/rotates,
//! bit scans, `u128` wide/carry helpers, and IEEE-754 raw float bitcasts.
//!
//! All functions operate on Lina's 64-bit `int` interpreted as raw 64-bit lanes (`u64` / `i64`),
//! and are registered as pure, zero-I/O `#[native]` functions so VM, Cranelift JIT (`jit`),
//! Pliron (`plgen`), bytecode (`bcgen`), and Waffle WASM (`wasmgen`) all execute the exact same
//! semantics via `CallNative`.

use macros::{LinaStruct, native};
use vm::api::Api;

/// A 128-bit unsigned integer split into low and high 64-bit halves (`lo` = bits 0..64,
/// `hi` = bits 64..128; for `add_carry`/`sub_borrow`, `hi` is the 0/1 carry or borrow flag).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaStruct)]
pub struct U128 {
    pub lo: i64,
    pub hi: i64,
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::bits");
    m.add_adt::<U128>();
    // u64 wrapping arithmetic
    m.add(wrapping_add);
    m.add(wrapping_sub);
    m.add(wrapping_mul);
    m.add(wrapping_neg);
    // unsigned shifts, rotates, bit counts, and permutations
    m.add(ushr);
    m.add(shl);
    m.add(rotl);
    m.add(rotr);
    m.add(ctz);
    m.add(clz);
    m.add(popcnt);
    m.add(bswap);
    m.add(bit_reverse);
    // u128 wide / carry / borrow helpers
    m.add(mul_wide_lo);
    m.add(mul_wide_hi);
    m.add(mul_wide);
    m.add(add_carry);
    m.add(sub_borrow);
    // IEEE-754 raw float bitcasts
    m.add(f64_to_bits);
    m.add(f64_from_bits);
    m.add(f32_to_bits);
    m.add(f32_from_bits);
}

mod ops {
    use super::U128;

    #[inline]
    fn shift_amount(shift: i64) -> u32 {
        (shift as u64 & 63) as u32
    }

    pub(super) fn wrapping_add(a: i64, b: i64) -> i64 {
        a.wrapping_add(b)
    }

    pub(super) fn wrapping_sub(a: i64, b: i64) -> i64 {
        a.wrapping_sub(b)
    }

    pub(super) fn wrapping_mul(a: i64, b: i64) -> i64 {
        a.wrapping_mul(b)
    }

    pub(super) fn wrapping_neg(a: i64) -> i64 {
        a.wrapping_neg()
    }

    pub(super) fn ushr(a: i64, shift: i64) -> i64 {
        ((a as u64) >> shift_amount(shift)) as i64
    }

    pub(super) fn shl(a: i64, shift: i64) -> i64 {
        ((a as u64) << shift_amount(shift)) as i64
    }

    pub(super) fn rotl(a: i64, shift: i64) -> i64 {
        (a as u64).rotate_left(shift_amount(shift)) as i64
    }

    pub(super) fn rotr(a: i64, shift: i64) -> i64 {
        (a as u64).rotate_right(shift_amount(shift)) as i64
    }

    pub(super) fn ctz(a: i64) -> i64 {
        (a as u64).trailing_zeros() as i64
    }

    pub(super) fn clz(a: i64) -> i64 {
        (a as u64).leading_zeros() as i64
    }

    pub(super) fn popcnt(a: i64) -> i64 {
        (a as u64).count_ones() as i64
    }

    pub(super) fn bswap(a: i64) -> i64 {
        (a as u64).swap_bytes() as i64
    }

    pub(super) fn bit_reverse(a: i64) -> i64 {
        (a as u64).reverse_bits() as i64
    }

    pub(super) fn mul_wide_lo(a: i64, b: i64) -> i64 {
        ((a as u64 as u128) * (b as u64 as u128)) as u64 as i64
    }

    pub(super) fn mul_wide_hi(a: i64, b: i64) -> i64 {
        (((a as u64 as u128) * (b as u64 as u128)) >> 64) as u64 as i64
    }

    pub(super) fn mul_wide(a: i64, b: i64) -> U128 {
        let prod = (a as u64 as u128) * (b as u64 as u128);
        U128 {
            lo: prod as u64 as i64,
            hi: (prod >> 64) as u64 as i64,
        }
    }

    pub(super) fn add_carry(a: i64, b: i64, carry: i64) -> U128 {
        let c = u128::from(carry != 0);
        let total = (a as u64 as u128) + (b as u64 as u128) + c;
        U128 {
            lo: total as u64 as i64,
            hi: (total >> 64) as u64 as i64,
        }
    }

    pub(super) fn sub_borrow(a: i64, b: i64, borrow: i64) -> U128 {
        let bw = u64::from(borrow != 0);
        let (d1, bw1) = (a as u64).overflowing_sub(b as u64);
        let (d2, bw2) = d1.overflowing_sub(bw);
        U128 {
            lo: d2 as i64,
            hi: i64::from(bw1 || bw2),
        }
    }

    pub(super) fn f64_to_bits(x: f64) -> i64 {
        x.to_bits() as i64
    }

    pub(super) fn f64_from_bits(bits: i64) -> f64 {
        f64::from_bits(bits as u64)
    }

    pub(super) fn f32_to_bits(x: f64) -> i64 {
        (x as f32).to_bits() as u64 as i64
    }

    pub(super) fn f32_from_bits(bits: i64) -> f64 {
        f32::from_bits(bits as u64 as u32) as f64
    }
}

/// Two's-complement wrapping addition (`a.wrapping_add(b)`).
#[native]
#[effects()]
fn wrapping_add(a: i64, b: i64) -> i64 {
    ops::wrapping_add(a, b)
}

/// Two's-complement wrapping subtraction (`a.wrapping_sub(b)`).
#[native]
#[effects()]
fn wrapping_sub(a: i64, b: i64) -> i64 {
    ops::wrapping_sub(a, b)
}

/// Two's-complement wrapping multiplication (`a.wrapping_mul(b)`).
#[native]
#[effects()]
fn wrapping_mul(a: i64, b: i64) -> i64 {
    ops::wrapping_mul(a, b)
}

/// Two's-complement wrapping negation (`i64::MIN` wraps to `i64::MIN`).
#[native]
#[effects()]
fn wrapping_neg(a: i64) -> i64 {
    ops::wrapping_neg(a)
}

/// Unsigned logical right shift with shift amount masked to `0..64`.
#[native]
#[effects()]
fn ushr(a: i64, shift: i64) -> i64 {
    ops::ushr(a, shift)
}

/// Wrapping left shift with shift amount masked to `0..64`.
#[native]
#[effects()]
fn shl(a: i64, shift: i64) -> i64 {
    ops::shl(a, shift)
}

/// 64-bit rotate left with shift amount masked to `0..64`.
#[native]
#[effects()]
fn rotl(a: i64, shift: i64) -> i64 {
    ops::rotl(a, shift)
}

/// 64-bit rotate right with shift amount masked to `0..64`.
#[native]
#[effects()]
fn rotr(a: i64, shift: i64) -> i64 {
    ops::rotr(a, shift)
}

/// Count trailing zero bits (`ctz(0) == 64`).
#[native]
#[effects()]
fn ctz(a: i64) -> i64 {
    ops::ctz(a)
}

/// Count leading zero bits (`clz(0) == 64`).
#[native]
#[effects()]
fn clz(a: i64) -> i64 {
    ops::clz(a)
}

/// Population count: number of set 1-bits (`popcnt(-1) == 64`).
#[native]
#[effects()]
fn popcnt(a: i64) -> i64 {
    ops::popcnt(a)
}

/// Reverse the byte order of a 64-bit integer.
#[native]
#[effects()]
fn bswap(a: i64) -> i64 {
    ops::bswap(a)
}

/// Reverse the bit order of a 64-bit integer.
#[native]
#[effects()]
fn bit_reverse(a: i64) -> i64 {
    ops::bit_reverse(a)
}

/// Low 64 bits of unsigned 64x64 -> 128 multiplication.
#[native]
#[effects()]
fn mul_wide_lo(a: i64, b: i64) -> i64 {
    ops::mul_wide_lo(a, b)
}

/// High 64 bits of unsigned 64x64 -> 128 multiplication.
#[native]
#[effects()]
fn mul_wide_hi(a: i64, b: i64) -> i64 {
    ops::mul_wide_hi(a, b)
}

/// Full unsigned 64x64 -> 128 multiplication returning `U128 { lo, hi }`.
#[native]
#[effects()]
fn mul_wide(a: i64, b: i64) -> U128 {
    ops::mul_wide(a, b)
}

/// Unsigned 64-bit add with carry-in (any nonzero `carry` counts as `1`).
/// Returns `U128 { lo: sum, hi: carry_out }`.
#[native]
#[effects()]
fn add_carry(a: i64, b: i64, carry: i64) -> U128 {
    ops::add_carry(a, b, carry)
}

/// Unsigned 64-bit subtract with borrow-in (any nonzero `borrow` counts as `1`).
/// Returns `U128 { lo: diff, hi: borrow_out }`.
#[native]
#[effects()]
fn sub_borrow(a: i64, b: i64, borrow: i64) -> U128 {
    ops::sub_borrow(a, b, borrow)
}

/// Reinterpret an IEEE-754 `f64` as its raw 64-bit representation.
#[native]
#[effects()]
fn f64_to_bits(x: f64) -> i64 {
    ops::f64_to_bits(x)
}

/// Reinterpret a raw 64-bit integer as an IEEE-754 `f64`.
#[native]
#[effects()]
fn f64_from_bits(bits: i64) -> f64 {
    ops::f64_from_bits(bits)
}

/// Convert `x` to IEEE-754 `f32` and return its raw 32-bit pattern zero-extended to `int`.
#[native]
#[effects()]
fn f32_to_bits(x: f64) -> i64 {
    ops::f32_to_bits(x)
}

/// Reinterpret the low 32 bits of `bits` as an IEEE-754 `f32`, widened to `f64`.
#[native]
#[effects()]
fn f32_from_bits(bits: i64) -> f64 {
    ops::f32_from_bits(bits)
}

#[cfg(test)]
mod tests {
    use super::U128;
    use super::ops::*;

    #[test]
    fn wrapping_arithmetic_edge_cases() {
        assert_eq!(wrapping_add(i64::MAX, 1), i64::MIN);
        assert_eq!(wrapping_sub(i64::MIN, 1), i64::MAX);
        assert_eq!(wrapping_neg(i64::MIN), i64::MIN);
        assert_eq!(wrapping_neg(0), 0);
        assert_eq!(wrapping_mul(i64::MIN, -1), i64::MIN);
        assert_eq!(wrapping_mul(i64::MAX, 2), -2);
    }

    #[test]
    fn shifts_rotates_counts_and_permutations() {
        assert_eq!(ushr(-1, 1), i64::MAX);
        assert_eq!(ushr(-1, 63), 1);
        assert_eq!(ushr(-1, 64), -1);
        assert_eq!(shl(1, 63), i64::MIN);
        assert_eq!(shl(1, 64), 1);
        assert_eq!(rotl(1, 0), 1);
        assert_eq!(rotl(1, 64), 1);
        assert_eq!(rotl(1, 63), i64::MIN);
        assert_eq!(rotr(1, 0), 1);
        assert_eq!(rotr(1, 64), 1);
        assert_eq!(rotr(1, 1), i64::MIN);
        assert_eq!(ctz(0), 64);
        assert_eq!(clz(0), 64);
        assert_eq!(ctz(i64::MIN), 63);
        assert_eq!(clz(i64::MIN), 0);
        assert_eq!(popcnt(0), 0);
        assert_eq!(popcnt(-1), 64);
        assert_eq!(
            bswap(0x0123_4567_89AB_CDEF),
            0xEFCD_AB89_6745_2301u64 as i64
        );
        assert_eq!(bit_reverse(1), i64::MIN);
        assert_eq!(
            bit_reverse(bit_reverse(0x0F0F_3333_5555_1234)),
            0x0F0F_3333_5555_1234
        );
    }

    #[test]
    fn wide_mul_carry_and_borrow() {
        assert_eq!(mul_wide_lo(-1, -1), 1);
        assert_eq!(mul_wide_hi(-1, -1), -2);
        assert_eq!(mul_wide(-1, -1), U128 { lo: 1, hi: -2 });
        assert_eq!(add_carry(-1, 1, 0), U128 { lo: 0, hi: 1 });
        assert_eq!(add_carry(-1, -1, 1), U128 { lo: -1, hi: 1 });
        assert_eq!(add_carry(10, 20, 1), U128 { lo: 31, hi: 0 });
        assert_eq!(sub_borrow(0, 1, 0), U128 { lo: -1, hi: 1 });
        assert_eq!(sub_borrow(0, 0, 1), U128 { lo: -1, hi: 1 });
        assert_eq!(sub_borrow(5, 3, 1), U128 { lo: 1, hi: 0 });
        assert_eq!(sub_borrow(5, 5, 1), U128 { lo: -1, hi: 1 });
    }

    #[test]
    fn ieee754_bitcasts_special_values() {
        assert_eq!(f64_to_bits(0.0), 0);
        assert_eq!(f64_to_bits(-0.0), i64::MIN);
        assert_eq!(f64_to_bits(f64::INFINITY), 0x7FF0_0000_0000_0000);
        assert_eq!(
            f64_to_bits(f64::NEG_INFINITY),
            0xFFF0_0000_0000_0000u64 as i64
        );
        assert!(f64_from_bits(0x7FF8_0000_0000_0001).is_nan());
        assert_eq!(
            f64_to_bits(f64_from_bits(0x7FF8_0000_0000_0042)),
            0x7FF8_0000_0000_0042
        );
        assert_eq!(f64_from_bits(i64::MIN).to_bits(), (-0.0f64).to_bits());

        assert_eq!(f32_to_bits(0.0), 0);
        assert_eq!(f32_to_bits(-0.0), 0x8000_0000);
        assert_eq!(f32_to_bits(f64::INFINITY), 0x7F80_0000);
        assert_eq!(f32_to_bits(f64::NEG_INFINITY), 0xFF80_0000);
        assert!(f32_from_bits(0x7FC0_0001).is_nan());
        assert_eq!(f32_from_bits(0x3F80_0000), 1.0);
    }
}
