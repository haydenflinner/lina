//! `std::bytes` — an immutable buffer of raw bytes, `Bytes`.
//!
//! A `str` holds UTF-8 text only. File contents, HTTP bodies, process pipes and wire formats
//! hold any byte, so they travel as `Bytes`. Every function here makes a new buffer; none
//! changes its argument. The common verbs are also methods: `b.len()`, `b.slice(0, 4)`,
//! `b.find(needle)`, `b.to_hex()`.
//!
//! Offsets and lengths count bytes. The fixed-width readers (`read_u32_le` and the rest)
//! raise when the value does not fit inside the buffer, so a short or corrupt frame fails at
//! the read instead of returning garbage.

use macros::native;
use vm::{
    Bytes, Ctx, RtErr,
    api::Api,
    conversion::{BytesTy, Raisable},
};

use super::crypto::{decode_base64_bytes, decode_hex_bytes, encode_base64_bytes, to_hex as hex_of};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    // before any `add` below: parameter and return types resolve `Bytes` eagerly
    api.add_adt::<BytesTy>();
    {
        let mut m = api.module("std::bytes");
        m.add(from_utf8);
        m.add(to_utf8);
        m.add(to_utf8_lossy);
        m.add(from_list);
        m.add(to_list);
        m.add(zeros);
        m.add(len);
        m.add(get);
        m.add(slice);
        m.add(concat);
        m.add(join);
        m.add(find);
        m.add(starts_with);
        m.add(ends_with);
        m.add(patch);
        m.add(to_hex);
        m.add(from_hex);
        m.add(to_base64);
        m.add(from_base64);
        m.add(read_u16_le);
        m.add(read_u16_be);
        m.add(read_u32_le);
        m.add(read_u32_be);
        m.add(read_i32_le);
        m.add(read_u64_le);
        m.add(read_u64_be);
        m.add(read_i64_le);
        m.add(read_f32_le);
        m.add(read_f64_le);
        m.add(write_u32_le);
        m.add(u16_le);
        m.add(u32_le);
        m.add(u32_be);
        m.add(u64_le);
        m.add(u64_be);
        m.add(i64_le);
        m.add(f32_le);
        m.add(f64_le);
        m.add(view_offset);
        m.add(view_len);
        m.add(backing_len);
        m.add(shares_backing);
        m.add(bit_has_bits);
        m.add(bit_eq_int);
        m.add(bit_eq_utf8);
        m.add(bit_is_utf8);
        m.add(bit_is_utf8_rest);
        m.add(bit_extract_int);
        m.add(bit_extract_float);
        m.add(bit_extract_utf8);
        m.add(bit_extract_utf8_rest);
        m.add(bit_extract_bytes);
        m.add(bit_extract_rest);
        m.add(bit_read_int);
        m.add(bit_read_float);
        m.add(bit_read_utf8);
        m.add(bit_pack_int);
        m.add(bit_pack_int_checked);
        m.add(bit_pack_float);
        m.add(bit_pack_float_checked);
        m.add(bit_pack_utf8);
        m.add(bit_pack_bytes);
        m.add(bit_build);
        m.add(bit_append_int);
        m.add(bit_append_bytes);
    }
    api.add_method(to_utf8);
    api.add_method(to_utf8_lossy);
    api.add_method(to_list);
    api.add_method(len);
    api.add_method(view_offset);
    api.add_method(view_len);
    api.add_method(backing_len);
    api.add_method(shares_backing);
    api.add_method(get);
    api.add_method(index);
    api.add_method(slice);
    api.add_method(concat);
    api.add_method(find);
    api.add_method(starts_with);
    api.add_method(ends_with);
    api.add_method(patch);
    api.add_method(to_hex);
    api.add_method(to_base64);
    api.add_method(read_u16_le);
    api.add_method(read_u16_be);
    api.add_method(read_u32_le);
    api.add_method(read_u32_be);
    api.add_method(read_i32_le);
    api.add_method(read_u64_le);
    api.add_method(read_u64_be);
    api.add_method(read_i64_le);
    api.add_method(read_f32_le);
    api.add_method(read_f64_le);
    api.add_method(write_u32_le);
}

fn new<'gc>(ctx: Ctx<'gc>, v: impl Into<Box<[u8]>>) -> Bytes<'gc> {
    ctx.new_bytes(v)
}

/// `[start, end)` clamped to `0..=len`; an empty range when `start >= end`.
fn clamp_range(len: usize, start: i64, end: i64) -> (usize, usize) {
    let lo = start.clamp(0, len as i64) as usize;
    let hi = end.clamp(0, len as i64) as usize;
    (lo, hi.max(lo))
}

/// The `N` bytes at `off`, or why they are not there.
fn field<const N: usize>(b: &[u8], off: i64, what: &str) -> Result<[u8; N], String> {
    if off < 0 || (off as u128) + (N as u128) > b.len() as u128 {
        return Err(format!(
            "bytes::{what}: offset {off} + {N} is outside a buffer of {} bytes",
            b.len()
        ));
    }
    let o = off as usize;
    Ok(b[o..o + N].try_into().expect("length checked"))
}

/// The UTF-8 bytes of `text`.
///
/// ```lina
/// use std::bytes;
///
/// let b = bytes::from_utf8("héllo");
/// b.len(); // 6: "é" is two bytes
/// ```
#[native]
fn from_utf8<'gc>(ctx: Ctx<'gc>, text: &str) -> Bytes<'gc> {
    new(ctx, text.as_bytes())
}

/// The bytes of `b` read as UTF-8 text. Raises when they are not valid UTF-8; use
/// [`to_utf8_lossy`](#to_utf8_lossy) to replace bad sequences instead.
///
/// ```lina
/// use std::bytes;
///
/// let s = bytes::from_utf8("ok").to_utf8()!;
/// let bad = bytes::from_list([255])!.to_utf8() absolve |_| "not utf-8";
/// ```
#[native]
fn to_utf8<'gc>(b: Bytes<'gc>) -> Raisable<String> {
    std::str::from_utf8(b.as_slice())
        .map(str::to_string)
        .map_err(|e| format!("bytes::to_utf8: invalid UTF-8: {e}"))
        .into()
}

/// The bytes of `b` read as UTF-8 text, with each invalid sequence replaced by `U+FFFD`.
#[native]
fn to_utf8_lossy<'gc>(b: Bytes<'gc>) -> String {
    String::from_utf8_lossy(b.as_slice()).into_owned()
}

/// A buffer of the bytes in `xs`. Raises when a value is outside `0..=255`.
///
/// ```lina
/// use std::bytes;
///
/// let soi = bytes::from_list([0xFF, 0xD8])!;
/// ```
#[native]
fn from_list<'gc>(ctx: Ctx<'gc>, xs: Vec<i64>) -> Raisable<Bytes<'gc>> {
    let mut out = Vec::with_capacity(xs.len());
    for (i, x) in xs.iter().enumerate() {
        match u8::try_from(*x) {
            Ok(v) => out.push(v),
            Err(_) => {
                return Raisable::Raised(format!(
                    "bytes::from_list: item {i} is {x}, outside 0..=255"
                ));
            }
        }
    }
    Raisable::Ok(new(ctx, out))
}

/// The bytes of `b` as a list of ints in `0..=255`.
#[native]
fn to_list<'gc>(b: Bytes<'gc>) -> Vec<i64> {
    b.as_slice().iter().map(|&x| i64::from(x)).collect()
}

/// A buffer of `n` zero bytes, for padding (`n` below zero counts as zero).
#[native]
fn zeros<'gc>(ctx: Ctx<'gc>, n: i64) -> Bytes<'gc> {
    new(ctx, vec![0u8; n.max(0) as usize])
}

/// The number of bytes in `b`.
#[native]
fn len<'gc>(b: Bytes<'gc>) -> i64 {
    b.as_slice().len() as i64
}

/// The byte at index `i`, as an int in `0..=255`. Raises when `i` is outside the buffer.
#[native]
fn get<'gc>(b: Bytes<'gc>, i: i64) -> Raisable<i64> {
    let s = b.as_slice();
    if i < 0 || i as u64 >= s.len() as u64 {
        return Raisable::Raised(format!(
            "bytes::get: index {i} is outside a buffer of {} bytes",
            s.len()
        ));
    }
    Raisable::Ok(i64::from(s[i as usize]))
}

// r[impl lina.bytes.index]
/// `b[i]`: the byte at index `i`, as an int in `0..=255`. An index outside the buffer is a
/// run-time error, the same as `xs[i]` on a list. `b.get(i)` raises instead, so a handler can
/// recover.
///
/// ```lina
/// use std::bytes;
///
/// let b = bytes::from_list([80, 65, 82])!;
/// let first = b[0]; // 80
/// ```
#[native]
fn index<'gc>(b: Bytes<'gc>, i: i64) -> Result<i64, RtErr> {
    let s = b.as_slice();
    usize::try_from(i)
        .ok()
        .and_then(|i| s.get(i))
        .map(|&v| i64::from(v))
        .ok_or(RtErr::IndexOutOfBounds)
}

/// The bytes from `start` up to (not including) `end`. Both ends clamp to the buffer, and a
/// range with `start >= end` is empty, the same as JavaScript's `subarray`.
///
/// ```lina
/// use std::bytes;
///
/// let b = bytes::from_utf8("PAR1....PAR1");
/// let magic = b.slice(0, 4).to_utf8()!; // "PAR1"
/// ```
#[native]
fn slice<'gc>(ctx: Ctx<'gc>, b: Bytes<'gc>, start: i64, end: i64) -> Bytes<'gc> {
    let s = b.as_slice();
    let (lo, hi) = clamp_range(s.len(), start, end);
    if lo == 0 && hi == s.len() {
        return b;
    }
    b.view(ctx, lo, hi)
}

/// The bytes of `a` followed by the bytes of `b`.
#[native]
fn concat<'gc>(ctx: Ctx<'gc>, a: Bytes<'gc>, b: Bytes<'gc>) -> Bytes<'gc> {
    let (x, y) = (a.as_slice(), b.as_slice());
    let mut out = Vec::with_capacity(x.len() + y.len());
    out.extend_from_slice(x);
    out.extend_from_slice(y);
    new(ctx, out)
}

/// All of `parts` end to end, in one copy. Build a frame from many pieces with this, not with a
/// chain of [`concat`](#concat) calls.
///
/// ```lina
/// use std::bytes;
///
/// let frame = bytes::join([bytes::u32_le(0xFFFFFFFF)!, bytes::u32_le(0)!]);
/// frame.len(); // 8
/// ```
#[native]
fn join<'gc>(ctx: Ctx<'gc>, parts: Vec<Bytes<'gc>>) -> Bytes<'gc> {
    let total = parts.iter().map(|p| p.as_slice().len()).sum();
    let mut out = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p.as_slice());
    }
    new(ctx, out)
}

/// The index of the first `needle` in `haystack` at or after `from` (default `0`), or `-1` when
/// there is none. An empty needle is found at `from`.
///
/// ```lina
/// use std::bytes;
///
/// let jpeg = bytes::from_list([0, 0xFF, 0xD8, 1, 2, 0xFF, 0xD9])!;
/// let soi = jpeg.find(bytes::from_list([0xFF, 0xD8])!);              // 1
/// let eoi = jpeg.find(bytes::from_list([0xFF, 0xD9])!, soi + 2);     // 5
/// ```
#[native]
fn find<'gc>(haystack: Bytes<'gc>, needle: Bytes<'gc>, from: Option<i64>) -> i64 {
    let (h, n) = (haystack.as_slice(), needle.as_slice());
    let start = from.unwrap_or(0).clamp(0, h.len() as i64) as usize;
    if n.is_empty() {
        return start as i64;
    }
    if n.len() > h.len() - start {
        return -1;
    }
    let first = n[0];
    let last_start = h.len() - n.len();
    let mut i = start;
    while i <= last_start {
        match h[i..=last_start].iter().position(|&x| x == first) {
            None => return -1,
            Some(p) => {
                i += p;
                if &h[i..i + n.len()] == n {
                    return i as i64;
                }
                i += 1;
            }
        }
    }
    -1
}

/// `true` when `b` begins with `prefix`.
#[native]
fn starts_with<'gc>(b: Bytes<'gc>, prefix: Bytes<'gc>) -> bool {
    b.as_slice().starts_with(prefix.as_slice())
}

/// `true` when `b` ends with `suffix`.
#[native]
fn ends_with<'gc>(b: Bytes<'gc>, suffix: Bytes<'gc>) -> bool {
    b.as_slice().ends_with(suffix.as_slice())
}

/// A copy of `b` with the bytes of `data` written over it from offset `off`. Raises when `data`
/// does not fit inside `b`.
#[native]
fn patch<'gc>(ctx: Ctx<'gc>, b: Bytes<'gc>, off: i64, data: Bytes<'gc>) -> Raisable<Bytes<'gc>> {
    let (s, d) = (b.as_slice(), data.as_slice());
    if off < 0 || off as u128 + d.len() as u128 > s.len() as u128 {
        return Raisable::Raised(format!(
            "bytes::patch: {} bytes at offset {off} do not fit a buffer of {} bytes",
            d.len(),
            s.len()
        ));
    }
    let mut out = s.to_vec();
    out[off as usize..off as usize + d.len()].copy_from_slice(d);
    Raisable::Ok(new(ctx, out))
}

/// The bytes of `b` as lowercase hexadecimal, two digits a byte.
///
/// ```lina
/// use std::bytes;
///
/// let hex = bytes::to_hex(bytes::from_list([0, 255, 0xD8])!); // "00ffd8"
/// ```
#[native]
fn to_hex<'gc>(b: Bytes<'gc>) -> String {
    hex_of(b.as_slice())
}

/// The bytes that the hexadecimal text `hex` spells (either case). Raises on an odd length or a
/// character that is not a hex digit.
#[native]
fn from_hex<'gc>(ctx: Ctx<'gc>, hex: &str) -> Raisable<Bytes<'gc>> {
    decode_hex_bytes(hex)
        .map(|v| new(ctx, v))
        .map_err(|e| format!("bytes::from_hex: {e}"))
        .into()
}

/// The bytes of `b` as standard RFC 4648 base64 with `=` padding. Lossless for any byte.
#[native]
fn to_base64<'gc>(b: Bytes<'gc>) -> String {
    encode_base64_bytes(b.as_slice())
}

/// The bytes that the standard base64 text `b64` encodes (whitespace is ignored). Raises on
/// malformed base64.
///
/// ```lina
/// use std::bytes;
///
/// let b = bytes::from_base64("AAEC/w==")!; // 00 01 02 ff
/// b.to_base64(); // "AAEC/w=="
/// ```
#[native]
fn from_base64<'gc>(ctx: Ctx<'gc>, b64: &str) -> Raisable<Bytes<'gc>> {
    decode_base64_bytes(b64)
        .map(|v| new(ctx, v))
        .map_err(|e| format!("bytes::from_base64: {e}"))
        .into()
}

/// The unsigned 16-bit little-endian int at byte offset `off`.
#[native]
fn read_u16_le<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<2>(b.as_slice(), off, "read_u16_le").map(|x| i64::from(u16::from_le_bytes(x))).into()
}

/// The unsigned 16-bit big-endian int at byte offset `off`.
#[native]
fn read_u16_be<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<2>(b.as_slice(), off, "read_u16_be").map(|x| i64::from(u16::from_be_bytes(x))).into()
}

/// The unsigned 32-bit little-endian int at byte offset `off`.
///
/// ```lina
/// use std::bytes;
///
/// let n = bytes::from_list([0x78, 0x56, 0x34, 0x12])!.read_u32_le(0)!; // 0x12345678
/// ```
#[native]
fn read_u32_le<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<4>(b.as_slice(), off, "read_u32_le").map(|x| i64::from(u32::from_le_bytes(x))).into()
}

/// The unsigned 32-bit big-endian int at byte offset `off`.
#[native]
fn read_u32_be<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<4>(b.as_slice(), off, "read_u32_be").map(|x| i64::from(u32::from_be_bytes(x))).into()
}

/// The signed 32-bit little-endian int at byte offset `off`.
#[native]
fn read_i32_le<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<4>(b.as_slice(), off, "read_i32_le").map(|x| i64::from(i32::from_le_bytes(x))).into()
}

/// The 64-bit little-endian int at byte offset `off`. Lina ints are signed 64-bit, so a value
/// at or above `2^63` reads as negative (the same bits).
#[native]
fn read_u64_le<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<8>(b.as_slice(), off, "read_u64_le").map(|x| u64::from_le_bytes(x) as i64).into()
}

/// The 64-bit big-endian int at byte offset `off` (see [`read_u64_le`](#read_u64_le) for the
/// sign).
#[native]
fn read_u64_be<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<8>(b.as_slice(), off, "read_u64_be").map(|x| u64::from_be_bytes(x) as i64).into()
}

/// The signed 64-bit little-endian int at byte offset `off`.
#[native]
fn read_i64_le<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<i64> {
    field::<8>(b.as_slice(), off, "read_i64_le").map(|x| i64::from_le_bytes(x)).into()
}

/// The 32-bit little-endian IEEE float at byte offset `off`, widened to a `float`.
#[native]
fn read_f32_le<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<f64> {
    field::<4>(b.as_slice(), off, "read_f32_le")
        .map(|x| f64::from(f32::from_le_bytes(x)))
        .into()
}

/// The 64-bit little-endian IEEE float at byte offset `off`.
#[native]
fn read_f64_le<'gc>(b: Bytes<'gc>, off: i64) -> Raisable<f64> {
    field::<8>(b.as_slice(), off, "read_f64_le")
        .map(f64::from_le_bytes)
        .into()
}

fn u32_of(v: i64, what: &str) -> Result<u32, String> {
    u32::try_from(v).map_err(|_| format!("bytes::{what}: {v} is outside 0..=4294967295"))
}

/// A copy of `b` with the unsigned 32-bit little-endian int `v` written at offset `off`. Raises
/// when `v` does not fit 32 bits or the four bytes fall outside `b`.
///
/// ```lina
/// use std::bytes;
///
/// let header = bytes::write_u32_le(bytes::zeros(8), 4, 120)!;
/// header.read_u32_le(4)!; // 120
/// ```
#[native]
fn write_u32_le<'gc>(ctx: Ctx<'gc>, b: Bytes<'gc>, off: i64, v: i64) -> Raisable<Bytes<'gc>> {
    let inner = || -> Result<Bytes<'gc>, String> {
        let v = u32_of(v, "write_u32_le")?;
        field::<4>(b.as_slice(), off, "write_u32_le")?;
        let mut out = b.as_slice().to_vec();
        out[off as usize..off as usize + 4].copy_from_slice(&v.to_le_bytes());
        Ok(new(ctx, out))
    };
    inner().into()
}

/// The 2 little-endian bytes of the unsigned 16-bit int `v`. Raises outside `0..=65535`.
#[native]
fn u16_le<'gc>(ctx: Ctx<'gc>, v: i64) -> Raisable<Bytes<'gc>> {
    u16::try_from(v)
        .map(|x| new(ctx, x.to_le_bytes().as_slice()))
        .map_err(|_| format!("bytes::u16_le: {v} is outside 0..=65535"))
        .into()
}

/// The 4 little-endian bytes of the unsigned 32-bit int `v`. Raises when `v` does not fit.
#[native]
fn u32_le<'gc>(ctx: Ctx<'gc>, v: i64) -> Raisable<Bytes<'gc>> {
    u32_of(v, "u32_le")
        .map(|x| new(ctx, x.to_le_bytes().as_slice()))
        .into()
}

/// The 4 big-endian bytes of the unsigned 32-bit int `v`. Raises when `v` does not fit.
#[native]
fn u32_be<'gc>(ctx: Ctx<'gc>, v: i64) -> Raisable<Bytes<'gc>> {
    u32_of(v, "u32_be")
        .map(|x| new(ctx, x.to_be_bytes().as_slice()))
        .into()
}

/// The 8 little-endian bytes of `v` read as unsigned (a negative `v` gives its two's-complement
/// bits, the inverse of [`read_u64_le`](#read_u64_le)).
#[native]
fn u64_le<'gc>(ctx: Ctx<'gc>, v: i64) -> Bytes<'gc> {
    new(ctx, (v as u64).to_le_bytes().as_slice())
}

/// The 8 big-endian bytes of `v` read as unsigned.
#[native]
fn u64_be<'gc>(ctx: Ctx<'gc>, v: i64) -> Bytes<'gc> {
    new(ctx, (v as u64).to_be_bytes().as_slice())
}

/// The 8 little-endian bytes of the signed 64-bit int `v`.
#[native]
fn i64_le<'gc>(ctx: Ctx<'gc>, v: i64) -> Bytes<'gc> {
    new(ctx, v.to_le_bytes().as_slice())
}

/// The 4 little-endian bytes of `v` narrowed to a 32-bit IEEE float.
#[native]
fn f32_le<'gc>(ctx: Ctx<'gc>, v: f64) -> Bytes<'gc> {
    new(ctx, (v as f32).to_le_bytes().as_slice())
}

/// The 8 little-endian bytes of the 64-bit IEEE float `v`.
///
/// ```lina
/// use std::bytes;
///
/// let back = bytes::f64_le(748.5).read_f64_le(0)!; // 748.5
/// ```
#[native]
fn f64_le<'gc>(ctx: Ctx<'gc>, v: f64) -> Bytes<'gc> {
    new(ctx, v.to_le_bytes().as_slice())
}

// --- Zero-copy sub-slice inspection (r[impl lina.bitsyntax.slice]) ---------

/// Byte offset of this `Bytes` view within its backing allocation.
#[native]
fn view_offset<'gc>(b: Bytes<'gc>) -> i64 {
    b.offset() as i64
}

/// Byte length of this `Bytes` view (alias for `len`).
#[native]
fn view_len<'gc>(b: Bytes<'gc>) -> i64 {
    b.len() as i64
}

/// Total byte length of the backing immutable allocation shared by sub-slices.
#[native]
fn backing_len<'gc>(b: Bytes<'gc>) -> i64 {
    b.backing_len() as i64
}

/// `true` when `a` and `b` are zero-copy views over the exact same backing buffer.
#[native]
fn shares_backing<'gc>(a: Bytes<'gc>, b: Bytes<'gc>) -> bool {
    a.shares_backing(b)
}

// --- Bit-syntax helpers (r[impl lina.bitsyntax.match]) ---------------------

fn has_bits_slice(s: &[u8], bit_off: i64, need_bits: i64) -> bool {
    if bit_off < 0 || need_bits < 0 {
        return false;
    }
    let total = (s.len() as u128) * 8;
    (bit_off as u128) + (need_bits as u128) <= total
}

fn read_bits_raw(
    s: &[u8],
    bit_off: i64,
    width: i64,
    big_endian: bool,
    signed: bool,
) -> Option<i64> {
    if !(1..=64).contains(&width) || !has_bits_slice(s, bit_off, width) {
        return None;
    }
    let off = bit_off as usize;
    let w = width as usize;
    let mut raw: u64 = 0;
    if off % 8 == 0 && w % 8 == 0 {
        let byte_off = off / 8;
        let nbytes = w / 8;
        if big_endian {
            for i in 0..nbytes {
                raw = (raw << 8) | u64::from(s[byte_off + i]);
            }
        } else {
            for i in 0..nbytes {
                raw |= u64::from(s[byte_off + i]) << (i * 8);
            }
        }
    } else if big_endian {
        for i in 0..w {
            let pos = off + i;
            let bit = (s[pos / 8] >> (7 - (pos % 8))) & 1;
            raw = (raw << 1) | u64::from(bit);
        }
    } else {
        for i in 0..w {
            let pos = off + i;
            let bit = (s[pos / 8] >> (pos % 8)) & 1;
            raw |= u64::from(bit) << i;
        }
    }
    if signed && w < 64 {
        let sh = 64 - (w as u32);
        Some(((raw << sh) as i64) >> sh)
    } else {
        Some(raw as i64)
    }
}

fn write_bits_into(buf: &mut Vec<u8>, bit_off: usize, val: i64, width: usize, big_endian: bool) {
    let need_bytes = (bit_off + width).div_ceil(8);
    if buf.len() < need_bytes {
        buf.resize(need_bytes, 0);
    }
    let raw = val as u64;
    if bit_off % 8 == 0 && width % 8 == 0 {
        let byte_off = bit_off / 8;
        let nbytes = width / 8;
        if big_endian {
            for i in 0..nbytes {
                buf[byte_off + i] = ((raw >> ((nbytes - 1 - i) * 8)) & 0xFF) as u8;
            }
        } else {
            for i in 0..nbytes {
                buf[byte_off + i] = ((raw >> (i * 8)) & 0xFF) as u8;
            }
        }
        return;
    }
    if big_endian {
        for i in 0..width {
            let bit = ((raw >> (width - 1 - i)) & 1) as u8;
            let pos = bit_off + i;
            let mask = 1u8 << (7 - (pos % 8));
            if bit != 0 {
                buf[pos / 8] |= mask;
            } else {
                buf[pos / 8] &= !mask;
            }
        }
    } else {
        for i in 0..width {
            let bit = ((raw >> i) & 1) as u8;
            let pos = bit_off + i;
            let mask = 1u8 << (pos % 8);
            if bit != 0 {
                buf[pos / 8] |= mask;
            } else {
                buf[pos / 8] &= !mask;
            }
        }
    }
}

fn read_float_raw(s: &[u8], bit_off: i64, width: i64, big_endian: bool) -> Option<f64> {
    if width == 32 {
        let bits = read_bits_raw(s, bit_off, 32, big_endian, false)? as u32;
        Some(f64::from(f32::from_bits(bits)))
    } else if width == 64 {
        let bits = read_bits_raw(s, bit_off, 64, big_endian, false)? as u64;
        Some(f64::from_bits(bits))
    } else {
        None
    }
}

/// `true` when `b` holds at least `need_bits` bits starting at `bit_off`.
#[native]
fn bit_has_bits<'gc>(b: Bytes<'gc>, bit_off: i64, need_bits: i64) -> bool {
    has_bits_slice(b.as_slice(), bit_off, need_bits)
}

/// `true` when the `width`-bit integer at `bit_off` equals `expected`.
#[native]
fn bit_eq_int<'gc>(
    b: Bytes<'gc>,
    bit_off: i64,
    width: i64,
    big_endian: bool,
    signed: bool,
    expected: i64,
) -> bool {
    read_bits_raw(b.as_slice(), bit_off, width, big_endian, signed) == Some(expected)
}

/// `true` when `b` matches the UTF-8 bytes of `expected` at byte-aligned `bit_off`.
#[native]
fn bit_eq_utf8<'gc>(b: Bytes<'gc>, bit_off: i64, expected: &str) -> bool {
    if bit_off < 0 || bit_off % 8 != 0 {
        return false;
    }
    let off = (bit_off / 8) as usize;
    let needle = expected.as_bytes();
    let s = b.as_slice();
    off.checked_add(needle.len())
        .is_some_and(|end| end <= s.len() && &s[off..end] == needle)
}

/// `true` when `byte_len` bytes at byte-aligned `bit_off` are valid UTF-8.
#[native]
fn bit_is_utf8<'gc>(b: Bytes<'gc>, bit_off: i64, byte_len: i64) -> bool {
    if bit_off < 0 || byte_len < 0 || bit_off % 8 != 0 {
        return false;
    }
    let off = (bit_off / 8) as usize;
    let s = b.as_slice();
    off.checked_add(byte_len as usize)
        .is_some_and(|end| end <= s.len() && std::str::from_utf8(&s[off..end]).is_ok())
}

/// `true` when the remaining tail at byte-aligned `bit_off` is valid UTF-8.
#[native]
fn bit_is_utf8_rest<'gc>(b: Bytes<'gc>, bit_off: i64) -> bool {
    if bit_off < 0 || bit_off % 8 != 0 {
        return false;
    }
    let off = (bit_off / 8) as usize;
    let s = b.as_slice();
    off <= s.len() && std::str::from_utf8(&s[off..]).is_ok()
}

/// Extract an integer segment (guarded callers check `bit_has_bits` first).
#[native]
fn bit_extract_int<'gc>(
    b: Bytes<'gc>,
    bit_off: i64,
    width: i64,
    big_endian: bool,
    signed: bool,
) -> i64 {
    read_bits_raw(b.as_slice(), bit_off, width, big_endian, signed).unwrap_or(0)
}

/// Extract a 32-bit or 64-bit IEEE float segment (guarded callers check `bit_has_bits` first).
#[native]
fn bit_extract_float<'gc>(b: Bytes<'gc>, bit_off: i64, width: i64, big_endian: bool) -> f64 {
    read_float_raw(b.as_slice(), bit_off, width, big_endian).unwrap_or(0.0)
}

/// Extract a fixed-length UTF-8 segment (guarded callers check `bit_is_utf8` first).
#[native]
fn bit_extract_utf8<'gc>(b: Bytes<'gc>, bit_off: i64, byte_len: i64) -> String {
    if bit_off < 0 || byte_len < 0 || bit_off % 8 != 0 {
        return String::new();
    }
    let off = (bit_off / 8) as usize;
    let s = b.as_slice();
    off.checked_add(byte_len as usize)
        .filter(|&end| end <= s.len())
        .and_then(|end| std::str::from_utf8(&s[off..end]).ok())
        .map(str::to_string)
        .unwrap_or_default()
}

/// Extract the trailing UTF-8 segment (guarded callers check `bit_is_utf8_rest` first).
#[native]
fn bit_extract_utf8_rest<'gc>(b: Bytes<'gc>, bit_off: i64) -> String {
    if bit_off < 0 || bit_off % 8 != 0 {
        return String::new();
    }
    let off = (bit_off / 8) as usize;
    let s = b.as_slice();
    if off > s.len() {
        return String::new();
    }
    std::str::from_utf8(&s[off..])
        .map(str::to_string)
        .unwrap_or_default()
}

/// Extract a zero-copy `Bytes` sub-slice of `byte_len` bytes at `bit_off`.
#[native]
fn bit_extract_bytes<'gc>(ctx: Ctx<'gc>, b: Bytes<'gc>, bit_off: i64, byte_len: i64) -> Bytes<'gc> {
    if bit_off < 0 || byte_len < 0 || bit_off % 8 != 0 {
        return new(ctx, Vec::new());
    }
    let lo = (bit_off / 8) as usize;
    let Some(hi) = lo.checked_add(byte_len as usize) else {
        return new(ctx, Vec::new());
    };
    if hi > b.len() {
        return new(ctx, Vec::new());
    }
    b.view(ctx, lo, hi)
}

/// Extract the remaining trailing bytes as a zero-copy `Bytes` sub-slice.
#[native]
fn bit_extract_rest<'gc>(ctx: Ctx<'gc>, b: Bytes<'gc>, bit_off: i64) -> Bytes<'gc> {
    if bit_off < 0 || bit_off % 8 != 0 {
        return new(ctx, Vec::new());
    }
    let lo = (bit_off / 8) as usize;
    let total = b.len();
    if lo >= total {
        return new(ctx, Vec::new());
    }
    b.view(ctx, lo, total)
}

/// Checked raising reader for an arbitrary `1..=64`-bit integer segment.
#[native]
fn bit_read_int<'gc>(
    b: Bytes<'gc>,
    bit_off: i64,
    width: i64,
    big_endian: bool,
    signed: bool,
) -> Raisable<i64> {
    if !(1..=64).contains(&width) {
        return Raisable::Raised(format!(
            "bytes::bit_read_int: invalid width {width} (expected 1..=64)"
        ));
    }
    read_bits_raw(b.as_slice(), bit_off, width, big_endian, signed)
        .ok_or_else(|| {
            format!(
                "bytes::bit_read_int: {width} bits at offset {bit_off} exceed buffer of {} bytes",
                b.len()
            )
        })
        .into()
}

/// Checked raising reader for a 32-bit or 64-bit IEEE float segment.
#[native]
fn bit_read_float<'gc>(b: Bytes<'gc>, bit_off: i64, width: i64, big_endian: bool) -> Raisable<f64> {
    if width != 32 && width != 64 {
        return Raisable::Raised(format!(
            "bytes::bit_read_float: invalid width {width} (expected 32 or 64)"
        ));
    }
    read_float_raw(b.as_slice(), bit_off, width, big_endian)
        .ok_or_else(|| {
            format!(
                "bytes::bit_read_float: {width} bits at offset {bit_off} exceed buffer of {} bytes",
                b.len()
            )
        })
        .into()
}

/// Checked raising reader for a UTF-8 segment at byte-aligned `bit_off`.
#[native]
fn bit_read_utf8<'gc>(b: Bytes<'gc>, bit_off: i64, byte_len: i64) -> Raisable<String> {
    if bit_off < 0 || byte_len < 0 || bit_off % 8 != 0 {
        return Raisable::Raised(format!(
            "bytes::bit_read_utf8: unaligned or negative range (bit_off={bit_off}, len={byte_len})"
        ));
    }
    let off = (bit_off / 8) as usize;
    let s = b.as_slice();
    let Some(end) = off.checked_add(byte_len as usize) else {
        return Raisable::Raised("bytes::bit_read_utf8: range overflow".into());
    };
    if end > s.len() {
        return Raisable::Raised(format!(
            "bytes::bit_read_utf8: {byte_len} bytes at offset {off} exceed buffer of {} bytes",
            s.len()
        ));
    }
    std::str::from_utf8(&s[off..end])
        .map(str::to_string)
        .map_err(|e| format!("bytes::bit_read_utf8: invalid UTF-8: {e}"))
        .into()
}

/// Pack a byte-aligned `8..=64`-bit integer into `Bytes` (runtime error on invalid width).
#[native]
fn bit_pack_int<'gc>(
    ctx: Ctx<'gc>,
    val: i64,
    width: i64,
    big_endian: bool,
    _signed: bool,
) -> Result<Bytes<'gc>, RtErr> {
    if !(1..=64).contains(&width) {
        return Err(RtErr::InvalidArgument(format!(
            "bit_pack_int: invalid width {width} (expected 1..=64)"
        )));
    }
    let mut out = Vec::new();
    write_bits_into(&mut out, 0, val, width as usize, big_endian);
    Ok(new(ctx, out))
}

/// Checked raising packer for an arbitrary `1..=64`-bit integer segment.
#[native]
fn bit_pack_int_checked<'gc>(
    ctx: Ctx<'gc>,
    val: i64,
    width: i64,
    big_endian: bool,
    _signed: bool,
) -> Raisable<Bytes<'gc>> {
    if !(1..=64).contains(&width) {
        return Raisable::Raised(format!(
            "bytes::bit_pack_int_checked: invalid width {width} (expected 1..=64)"
        ));
    }
    let mut out = Vec::new();
    write_bits_into(&mut out, 0, val, width as usize, big_endian);
    Raisable::Ok(new(ctx, out))
}

/// Pack a 32-bit or 64-bit IEEE float into `Bytes` (runtime error on invalid width).
#[native]
fn bit_pack_float<'gc>(
    ctx: Ctx<'gc>,
    val: f64,
    width: i64,
    big_endian: bool,
) -> Result<Bytes<'gc>, RtErr> {
    let mut out = Vec::new();
    match width {
        32 => write_bits_into(&mut out, 0, i64::from((val as f32).to_bits()), 32, big_endian),
        64 => write_bits_into(&mut out, 0, val.to_bits() as i64, 64, big_endian),
        _ => {
            return Err(RtErr::InvalidArgument(format!(
                "bit_pack_float: invalid width {width} (expected 32 or 64)"
            )));
        }
    }
    Ok(new(ctx, out))
}

/// Checked raising packer for a 32-bit or 64-bit IEEE float segment.
#[native]
fn bit_pack_float_checked<'gc>(
    ctx: Ctx<'gc>,
    val: f64,
    width: i64,
    big_endian: bool,
) -> Raisable<Bytes<'gc>> {
    let mut out = Vec::new();
    match width {
        32 => write_bits_into(&mut out, 0, i64::from((val as f32).to_bits()), 32, big_endian),
        64 => write_bits_into(&mut out, 0, val.to_bits() as i64, 64, big_endian),
        _ => {
            return Raisable::Raised(format!(
                "bytes::bit_pack_float_checked: invalid width {width} (expected 32 or 64)"
            ));
        }
    }
    Raisable::Ok(new(ctx, out))
}

/// Pack UTF-8 text bytes for bit-syntax construction.
#[native]
fn bit_pack_utf8<'gc>(ctx: Ctx<'gc>, text: &str) -> Bytes<'gc> {
    new(ctx, text.as_bytes())
}

/// Pack a `Bytes` segment; `expected_len >= 0` enforces exact byte length.
#[native]
fn bit_pack_bytes<'gc>(
    ctx: Ctx<'gc>,
    b: Bytes<'gc>,
    expected_len: i64,
) -> Result<Bytes<'gc>, RtErr> {
    if expected_len >= 0 && b.len() != expected_len as usize {
        return Err(RtErr::InvalidArgument(format!(
            "bit_pack_bytes: expected {expected_len} bytes, got {}",
            b.len()
        )));
    }
    let _ = ctx;
    Ok(b)
}

/// Concatenate pre-packed byte-aligned segments in one allocation.
#[native]
fn bit_build<'gc>(ctx: Ctx<'gc>, parts: Vec<Bytes<'gc>>) -> Bytes<'gc> {
    let total = parts.iter().map(Bytes::len).sum();
    let mut out = Vec::with_capacity(total);
    for p in &parts {
        out.extend_from_slice(p.as_slice());
    }
    new(ctx, out)
}

/// Append `width` bits of `val` onto `acc` at `bit_off` (supports sub-byte construction).
#[native]
fn bit_append_int<'gc>(
    ctx: Ctx<'gc>,
    acc: Bytes<'gc>,
    bit_off: i64,
    val: i64,
    width: i64,
    big_endian: bool,
) -> Result<Bytes<'gc>, RtErr> {
    if bit_off < 0 || !(1..=64).contains(&width) {
        return Err(RtErr::InvalidArgument(format!(
            "bit_append_int: invalid bit_off={bit_off} or width={width} (expected width 1..=64)"
        )));
    }
    let mut out = acc.as_slice().to_vec();
    write_bits_into(&mut out, bit_off as usize, val, width as usize, big_endian);
    Ok(new(ctx, out))
}

/// Append raw bytes of `chunk` onto `acc` starting at `bit_off`.
#[native]
fn bit_append_bytes<'gc>(
    ctx: Ctx<'gc>,
    acc: Bytes<'gc>,
    bit_off: i64,
    chunk: Bytes<'gc>,
) -> Result<Bytes<'gc>, RtErr> {
    if bit_off < 0 {
        return Err(RtErr::InvalidArgument(format!(
            "bit_append_bytes: negative bit offset {bit_off}"
        )));
    }
    let off = bit_off as usize;
    let src = acc.as_slice();
    let add = chunk.as_slice();
    if off % 8 == 0 && off / 8 == src.len() {
        let mut out = Vec::with_capacity(src.len() + add.len());
        out.extend_from_slice(src);
        out.extend_from_slice(add);
        return Ok(new(ctx, out));
    }
    let mut out = src.to_vec();
    for (i, &byte) in add.iter().enumerate() {
        write_bits_into(&mut out, off + i * 8, i64::from(byte), 8, true);
    }
    Ok(new(ctx, out))
}

