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
    }
    api.add_method(to_utf8);
    api.add_method(to_utf8_lossy);
    api.add_method(to_list);
    api.add_method(len);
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

