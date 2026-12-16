//! Exact decimal strings and UUIDs. The two UUID encodings carry the same bits.
use macros::{LinaStruct, native};
use rand::RngExt;
use std::sync::Mutex;
use vm::{api::Api, conversion::Raisable};

#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct Uuid(String);

#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct Decimal(String);

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut std = api.module("std");
    std.add_adt::<Uuid>();
    std.add_adt::<Decimal>();
    api.add_assoc_of::<Uuid, _, _>("parse", parse_uuid);
    api.add_assoc_of::<Uuid, _, _>("v4", v4);
    api.add_assoc_of::<Uuid, _, _>("v7", v7);
    api.add_assoc_of::<Uuid, _, _>("from_ulid", from_ulid);
    api.add_assoc_of::<Decimal, _, _>("parse", parse_decimal);
    api.add_method_named("to_ulid", to_ulid);
    api.add_method_named("uuid_text", uuid_text);
    api.add_method_named("decimal_text", decimal_text);
    api.add_method_named("fixed", fixed);
}

fn uuid(bits: u128) -> Uuid {
    let s = format!("{bits:032x}");
    Uuid(format!(
        "{}-{}-{}-{}-{}",
        &s[..8],
        &s[8..12],
        &s[12..16],
        &s[16..20],
        &s[20..]
    ))
}

#[native]
fn parse_uuid(s: &str) -> Raisable<Uuid> {
    let ok = s.len() == 36
        && s.bytes().enumerate().all(|(i, b)| {
            if matches!(i, 8 | 13 | 18 | 23) {
                b == b'-'
            } else {
                b.is_ascii_hexdigit()
            }
        });
    ok.then(|| Uuid(s.to_ascii_lowercase()))
        .ok_or("Expected a hyphenated UUID")
        .into()
}

#[native]
fn uuid_text(id: Uuid) -> String {
    id.0
}

#[native]
#[effects(io)]
fn v4() -> Uuid {
    uuid((rand::rng().random::<u128>() & !(0xf000u128 << 64 | 3 << 62)) | (4 << 76) | (2 << 62))
}

#[native]
#[effects(io)]
fn v7() -> Uuid {
    // A logical millisecond advances on counter overflow or stays ahead of a clock rollback.
    static LAST: Mutex<u64> = Mutex::new(0);
    let mut last = LAST.lock().unwrap();
    *last = (*last + 1).max((jiff::Timestamp::now().as_millisecond() as u64) << 12);
    let tick = *last as u128;
    uuid(
        (tick >> 12) << 80
            | (7 << 76)
            | ((tick & 4095) << 64)
            | (2 << 62)
            | (rand::rng().random::<u64>() >> 2) as u128,
    )
}

const ALPHABET: &[u8] = b"0123456789ABCDEFGHJKMNPQRSTVWXYZ";

#[native]
fn to_ulid(id: Uuid) -> String {
    let Ok(n) = u128::from_str_radix(&id.0.replace('-', ""), 16) else {
        return String::new();
    };
    (0..26)
        .rev()
        .map(|i| ALPHABET[((n >> (5 * i)) & 31) as usize] as char)
        .collect()
}

#[native]
fn from_ulid(s: &str) -> Raisable<Uuid> {
    let n = s.bytes().try_fold(0u128, |acc, b| {
        let digit = ALPHABET.iter().position(|&c| c == b.to_ascii_uppercase())?;
        Some(acc.checked_mul(32)? + digit as u128)
    });
    n.filter(|_| s.len() == 26)
        .map(uuid)
        .ok_or("Expected a 128-bit ULID")
        .into()
}

fn decimal(s: &str) -> Result<Decimal, &'static str> {
    let unsigned = s.strip_prefix('-').unwrap_or(s);
    let (whole, frac) = unsigned.split_once('.').unwrap_or((unsigned, ""));
    if whole.is_empty()
        || unsigned.ends_with('.')
        || !whole
            .bytes()
            .chain(frac.bytes())
            .all(|b| b.is_ascii_digit())
    {
        return Err("Expected a decimal without an exponent");
    }
    let sign = if s.starts_with('-') && unsigned.bytes().any(|b| b > b'0') {
        "-"
    } else {
        ""
    };
    let digits = whole.trim_start_matches('0');
    Ok(Decimal(format!(
        "{sign}{}{}",
        if digits.is_empty() { "0" } else { digits },
        &unsigned[whole.len()..]
    )))
}

#[native]
fn parse_decimal(s: &str) -> Raisable<Decimal> {
    decimal(s).into()
}

#[native]
fn decimal_text(value: Decimal) -> String {
    value.0
}

#[native]
fn fixed(value: Decimal, precision: i64, scale: i64) -> Raisable<String> {
    let s = value.0;
    let (whole, frac) = s.split_once('.').unwrap_or((&s, ""));
    let digits = whole.trim_start_matches('-').trim_start_matches('0').len() as i64;
    if !(1..=65).contains(&precision)
        || !(0..=precision.min(30)).contains(&scale)
        || digits > precision - scale
        || frac.len() as i64 > scale
    {
        return Err::<String, _>("Decimal exceeds precision or scale").into();
    }
    Ok::<_, &str>(if scale == 0 {
        s
    } else {
        format!("{whole}.{frac:0<width$}", width = scale as usize)
    })
    .into()
}
