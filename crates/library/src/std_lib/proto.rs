//! Zero-dependency protobuf wire-format decoder (`std::proto`).
//!
//! Decodes raw binary protobuf wire payloads (varint, fixed64, length-delimited
//! bytes/UTF-8/nested messages, fixed32, and packed repeated varints) without
//! needing `.proto` schemas — ideal for inspecting SQLite BLOB columns such as
//! Antigravity `conversations/*.db` `gen_metadata`.

use macros::{MimasStruct, native};
use vm::{api::Api, conversion::Raisable};

use super::crypto::{decode_base64_bytes, decode_hex_bytes, encode_base64_bytes};

/// A single decoded protobuf wire field.
#[derive(Debug, Clone, PartialEq, MimasStruct)]
pub struct ProtoField {
    pub field: i64,
    pub wire_type: i64,
    pub kind: String,
    pub int_val: Option<i64>,
    pub float_val: Option<f64>,
    pub text: Option<String>,
    pub bytes_b64: Option<String>,
    pub packed_varints: Option<Vec<i64>>,
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::proto");
    m.add_adt::<ProtoField>();
    m.add(decode_wire);
    m.add(decode_wire_hex);
    m.add(decode_packed_varints);
}

fn read_varint(buf: &[u8], pos: &mut usize) -> Result<u64, String> {
    let mut out: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        if *pos >= buf.len() {
            return Err("proto: truncated varint".into());
        }
        let b = buf[*pos];
        *pos += 1;
        out |= ((b & 0x7f) as u64) << shift;
        if b & 0x80 == 0 {
            return Ok(out);
        }
        shift += 7;
        if shift >= 64 {
            return Err("proto: varint overflow (>10 bytes)".into());
        }
    }
}

fn try_decode_packed(slice: &[u8]) -> Option<Vec<i64>> {
    if slice.is_empty() {
        return None;
    }
    let mut pos = 0;
    let mut vals = Vec::new();
    while pos < slice.len() {
        let v = read_varint(slice, &mut pos).ok()?;
        vals.push(v as i64);
    }
    Some(vals)
}

fn try_utf8_text(slice: &[u8]) -> Option<String> {
    let s = std::str::from_utf8(slice).ok()?;
    if s.chars()
        .all(|c| !c.is_control() || matches!(c, '\t' | '\n' | '\r'))
    {
        Some(s.to_string())
    } else {
        None
    }
}

fn decode_wire_bytes(buf: &[u8]) -> Result<Vec<ProtoField>, String> {
    let mut pos = 0;
    let mut fields = Vec::new();
    while pos < buf.len() {
        let tag = read_varint(buf, &mut pos)?;
        let field = (tag >> 3) as i64;
        let wire_type = (tag & 0x07) as i64;
        if field <= 0 {
            return Err(format!("proto: invalid field number {field} at byte {pos}"));
        }
        match wire_type {
            0 => {
                let v = read_varint(buf, &mut pos)?;
                fields.push(ProtoField {
                    field,
                    wire_type,
                    kind: "varint".into(),
                    int_val: Some(v as i64),
                    float_val: None,
                    text: None,
                    bytes_b64: None,
                    packed_varints: None,
                });
            }
            1 => {
                if pos + 8 > buf.len() {
                    return Err("proto: truncated fixed64".into());
                }
                let arr: [u8; 8] = buf[pos..pos + 8].try_into().unwrap();
                pos += 8;
                fields.push(ProtoField {
                    field,
                    wire_type,
                    kind: "fixed64".into(),
                    int_val: Some(i64::from_le_bytes(arr)),
                    float_val: Some(f64::from_le_bytes(arr)),
                    text: None,
                    bytes_b64: None,
                    packed_varints: None,
                });
            }
            2 => {
                let len = read_varint(buf, &mut pos)? as usize;
                if pos + len > buf.len() {
                    return Err(format!(
                        "proto: truncated length-delimited field {field} (need {len}B, have {}B)",
                        buf.len() - pos
                    ));
                }
                let slice = &buf[pos..pos + len];
                pos += len;
                fields.push(ProtoField {
                    field,
                    wire_type,
                    kind: "bytes".into(),
                    int_val: None,
                    float_val: None,
                    text: try_utf8_text(slice),
                    bytes_b64: Some(encode_base64_bytes(slice)),
                    packed_varints: try_decode_packed(slice),
                });
            }
            5 => {
                if pos + 4 > buf.len() {
                    return Err("proto: truncated fixed32".into());
                }
                let arr: [u8; 4] = buf[pos..pos + 4].try_into().unwrap();
                pos += 4;
                fields.push(ProtoField {
                    field,
                    wire_type,
                    kind: "fixed32".into(),
                    int_val: Some(u32::from_le_bytes(arr) as i64),
                    float_val: Some(f32::from_le_bytes(arr) as f64),
                    text: None,
                    bytes_b64: None,
                    packed_varints: None,
                });
            }
            other => {
                return Err(format!(
                    "proto: unsupported wire type {other} on field {field}"
                ));
            }
        }
    }
    Ok(fields)
}

/// Decodes a base64-encoded protobuf wire-format message into structured `ProtoField` entries.
#[native]
fn decode_wire(b64: &str) -> Raisable<Vec<ProtoField>> {
    let inner = || -> Result<Vec<ProtoField>, String> {
        let bytes = decode_base64_bytes(b64)
            .map_err(|e| format!("proto::decode_wire: invalid base64: {e}"))?;
        decode_wire_bytes(&bytes)
    };
    inner().into()
}

/// Decodes a hex-encoded protobuf wire-format message into structured `ProtoField` entries.
#[native]
fn decode_wire_hex(hex: &str) -> Raisable<Vec<ProtoField>> {
    let inner = || -> Result<Vec<ProtoField>, String> {
        let bytes = decode_hex_bytes(hex)
            .map_err(|e| format!("proto::decode_wire_hex: invalid hex: {e}"))?;
        decode_wire_bytes(&bytes)
    };
    inner().into()
}

/// Decodes a base64-encoded packed repeated varint buffer into `[int]`.
#[native]
fn decode_packed_varints(b64: &str) -> Raisable<Vec<i64>> {
    let inner = || -> Result<Vec<i64>, String> {
        let bytes = decode_base64_bytes(b64)
            .map_err(|e| format!("proto::decode_packed_varints: invalid base64: {e}"))?;
        let mut pos = 0;
        let mut vals = Vec::new();
        while pos < bytes.len() {
            vals.push(read_varint(&bytes, &mut pos)? as i64);
        }
        Ok(vals)
    };
    inner().into()
}
