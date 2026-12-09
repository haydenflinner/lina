use macros::native;
use sha2::{Digest, Sha256};
use vm::{api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::crypto");
    m.add(sha256);
    m.add(hmac_sha256);
    m.add(hex_encode);
    m.add(hex_decode);
    m.add(base64_encode);
    m.add(base64_decode);
    m.add(constant_time_eq);
}

pub(crate) fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(crate) fn decode_hex_bytes(hex: &str) -> Result<Vec<u8>, String> {
    let s = hex.trim();
    if s.len() % 2 != 0 {
        return Err(format!("hex_decode: odd length {}", s.len()));
    }
    let mut bytes = Vec::with_capacity(s.len() / 2);
    let raw = s.as_bytes();
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("hex_decode: invalid hex byte {:?}", c as char)),
        }
    };
    for i in (0..raw.len()).step_by(2) {
        bytes.push((val(raw[i])? << 4) | val(raw[i + 1])?);
    }
    Ok(bytes)
}

pub(crate) fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    to_hex(&digest)
}

/// SHA-256 digest of the UTF-8 bytes of `text`, returned as 64 lowercase hex characters.
#[native]
fn sha256<'gc>(text: &str) -> String {
    sha256_bytes_hex(text.as_bytes())
}

/// RFC 2104 HMAC-SHA-256 of `msg` keyed by `key`, returned as 64 lowercase hex characters.
#[native]
fn hmac_sha256<'gc>(key: &str, msg: &str) -> String {
    const BLOCK: usize = 64;
    let key_bytes = key.as_bytes();
    let mut k = [0u8; BLOCK];
    if key_bytes.len() > BLOCK {
        let h = Sha256::digest(key_bytes);
        k[..32].copy_from_slice(&h);
    } else {
        k[..key_bytes.len()].copy_from_slice(key_bytes);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg.as_bytes());
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    to_hex(&outer.finalize())
}

/// Encodes the UTF-8 bytes of `text` as lowercase hexadecimal.
#[native]
fn hex_encode<'gc>(text: &str) -> String {
    to_hex(text.as_bytes())
}

/// Decodes a hexadecimal string back into UTF-8 text. Raises on odd length, non-hex characters,
/// or invalid UTF-8.
#[native]
fn hex_decode<'gc>(hex: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let bytes = decode_hex_bytes(hex)?;
        String::from_utf8(bytes).map_err(|e| format!("hex_decode: invalid utf-8: {e}"))
    };
    inner().into()
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn encode_base64_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Encodes the UTF-8 bytes of `text` using standard RFC 4648 base64 with `=` padding.
#[native]
fn base64_encode<'gc>(text: &str) -> String {
    encode_base64_bytes(text.as_bytes())
}

pub(crate) fn decode_base64_bytes(b64: &str) -> Result<Vec<u8>, String> {
    let mut clean = Vec::with_capacity(b64.len());
    for &b in b64.as_bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    if clean.len() % 4 != 0 {
        return Err(format!(
            "base64_decode: length {} not a multiple of 4",
            clean.len()
        ));
    }
    let dec = |c: u8| -> Result<u8, String> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("base64_decode: invalid char {:?}", c as char)),
        }
    };
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks(4) {
        let a = dec(chunk[0])?;
        let b = dec(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = dec(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = dec(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err("base64_decode: malformed padding".into());
        }
    }
    Ok(out)
}

/// Decodes standard RFC 4648 base64 into UTF-8 text. Raises on malformed input or invalid UTF-8.
#[native]
fn base64_decode<'gc>(b64: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let out = decode_base64_bytes(b64)?;
        String::from_utf8(out).map_err(|e| format!("base64_decode: invalid utf-8: {e}"))
    };
    inner().into()
}

/// Constant-time comparison of two strings (returns `false` when lengths differ).
#[native]
fn constant_time_eq<'gc>(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..ab.len() {
        diff |= ab[i] ^ bb[i];
    }
    diff == 0
}
