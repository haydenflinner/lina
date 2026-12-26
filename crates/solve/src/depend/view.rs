//! Static view derivation from external schemas and layouts for unchanged, unannotated structs.
//!
//! Supports both existing `std::zc` layouts (`"capnp_rel"` and `"arrow_col"`), verifies struct
//! field count/names/types/nullability without modifying the user's struct, tracks zero-copy
//! borrowing provenance, and validates accessors (`get_*`, `sum_*`, `find_int`, `is_null`) while
//! keeping dynamic bytes/schemas explicitly fallible.

use super::core::{Evidence, Val};
use crate::{
    FxHashMap, Solver,
    components::{AdtId, Ty, TyExt},
};
use shared::ParamId;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ZcLayoutKind {
    CapnpRel,
    ArrowCol,
}

impl ZcLayoutKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::CapnpRel => "capnp_rel",
            Self::ArrowCol => "arrow_col",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "capnp_rel" => Ok(Self::CapnpRel),
            "arrow_col" => Ok(Self::ArrowCol),
            other => Err(format!(
                "unknown zero-copy layout `{other}`; expected `\"capnp_rel\"` or `\"arrow_col\"`"
            )),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum ZcFieldKind {
    Bool,
    Int,
    Float,
    Str,
    Bytes,
}

impl ZcFieldKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Float => "float",
            Self::Str => "str",
            Self::Bytes => "bytes",
        }
    }

    pub fn parse(raw: &str) -> Result<Self, String> {
        match raw {
            "bool" => Ok(Self::Bool),
            "int" => Ok(Self::Int),
            "float" => Ok(Self::Float),
            "str" => Ok(Self::Str),
            "bytes" => Ok(Self::Bytes),
            other => Err(format!(
                "unknown zero-copy field type `{other}`; expected `bool`, `int`, `float`, `str`, or `bytes`"
            )),
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ZcField {
    pub name: String,
    pub ty: ZcFieldKind,
    pub nullable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ZcSchemaInfo {
    pub name: String,
    pub version: i64,
    pub fields: Vec<ZcField>,
}

impl ZcSchemaInfo {
    /// Encode this schema into a semantic core [`Val`] record so it participates in shared
    /// dependent elaboration and conversion checking.
    pub fn to_core_val(&self) -> Val {
        let fields = self
            .fields
            .iter()
            .map(|f| {
                Val::Record(vec![
                    ("name".into(), Val::Sym(f.name.clone())),
                    ("type".into(), Val::Sym(f.ty.as_str().into())),
                    ("nullable".into(), Val::Bool(f.nullable)),
                ])
            })
            .collect();
        Val::Record(vec![
            ("name".into(), Val::Sym(self.name.clone())),
            ("version".into(), Val::Int(self.version)),
            ("fields".into(), Val::Seq(fields)),
        ])
    }

    pub fn find_field(&self, name: &str) -> Option<&ZcField> {
        self.fields.iter().find(|f| f.name == name)
    }

    pub fn field_names_display(&self) -> String {
        self.fields
            .iter()
            .map(|f| format!("{}: {}{}", f.name, f.ty.as_str(), if f.nullable { "?" } else { "" }))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Static knowledge carried on a `std::zc` buffer or view.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct ZcViewInfo {
    pub schema: Evidence<ZcSchemaInfo>,
    pub layout: Evidence<ZcLayoutKind>,
    pub evolved: bool,
    pub borrowed: bool,
    /// Dynamic input bytes ALWAYS require runtime validation (`open_bytes` stays `ZcView!`).
    pub requires_runtime_byte_check: bool,
}

/// Validate a schema's structural invariants (non-empty name/fields, no duplicate names).
pub(crate) fn validate_schema(schema: &ZcSchemaInfo) -> Result<(), String> {
    if schema.name.is_empty() {
        return Err("zero-copy schema `name` must be non-empty".to_string());
    }
    if schema.version < 0 || schema.version > u32::MAX as i64 {
        return Err(format!(
            "zero-copy schema version `{}` is out of u32 range",
            schema.version
        ));
    }
    if schema.fields.is_empty() {
        return Err(format!(
            "zero-copy schema `{}` must declare at least one field",
            schema.name
        ));
    }
    let mut seen = Vec::with_capacity(schema.fields.len());
    for f in &schema.fields {
        if f.name.is_empty() {
            return Err(format!(
                "zero-copy schema `{}` has an empty field name",
                schema.name
            ));
        }
        if seen.contains(&f.name.as_str()) {
            return Err(format!(
                "zero-copy schema `{}` declares duplicate field `{}`",
                schema.name, f.name
            ));
        }
        seen.push(f.name.as_str());
    }
    Ok(())
}

fn subst_ty_params(ty: &Ty, map: &FxHashMap<ParamId, Ty>) -> Ty {
    if map.is_empty() {
        return ty.clone();
    }
    match ty {
        Ty::Param(pid) => map.get(pid).cloned().unwrap_or_else(|| Ty::Param(*pid)),
        Ty::Array(inner, len) => Ty::Array(Box::new(subst_ty_params(inner, map)), *len),
        Ty::Dict(k, v) => Ty::Dict(
            Box::new(subst_ty_params(k, map)),
            Box::new(subst_ty_params(v, map)),
        ),
        Ty::Tuple(ts) => Ty::Tuple(ts.iter().map(|t| subst_ty_params(t, map)).collect()),
        Ty::Union(ts) => Ty::Union(ts.iter().map(|t| subst_ty_params(t, map)).collect()),
        Ty::Adt(id, args) => Ty::Adt(*id, args.iter().map(|t| subst_ty_params(t, map)).collect()),
        Ty::Identity(id, args) => {
            Ty::Identity(*id, args.iter().map(|t| subst_ty_params(t, map)).collect())
        }
        Ty::Alias(id, args) => {
            Ty::Alias(*id, args.iter().map(|t| subst_ty_params(t, map)).collect())
        }
        Ty::App(head, args) => Ty::App(
            Box::new(subst_ty_params(head, map)),
            args.iter().map(|t| subst_ty_params(t, map)).collect(),
        ),
        Ty::Option(inner) => Ty::Option(Box::new(subst_ty_params(inner, map))),
        Ty::Result(inner) => Ty::Result(Box::new(subst_ty_params(inner, map))),
        Ty::Graded(inner, grade) => Ty::Graded(Box::new(subst_ty_params(inner, map)), *grade),
        other => other.clone(),
    }
}

/// Check an unchanged, unannotated Lina struct against an external [`ZcSchemaInfo`].
/// Mirrors the runtime encoding contract in `crates/library/src/std_lib/zc.rs`.
pub(crate) fn check_struct_matches_schema(
    solver: &Solver,
    adt_id: AdtId,
    schema: &ZcSchemaInfo,
) -> Result<(), String> {
    check_struct_matches_schema_with_args(solver, adt_id, &[], schema)
}

/// Like [`check_struct_matches_schema`], instantiating generic struct type parameters from
/// `type_args` so generic structs (e.g. `Wrap<int>`) match external schemas cleanly.
pub(crate) fn check_struct_matches_schema_with_args(
    solver: &Solver,
    adt_id: AdtId,
    type_args: &[Ty],
    schema: &ZcSchemaInfo,
) -> Result<(), String> {
    let adt = &solver.adts[adt_id];
    let Some(sv) = adt.try_as_struct() else {
        return Err(format!(
            "`{}` is not a named-field struct matching external schema `{}`",
            adt.name, schema.name
        ));
    };
    if sv.fields.len() != schema.fields.len() {
        return Err(format!(
            "struct `{}` has {} field(s), but external schema `{}` expects {} ({})",
            adt.name,
            sv.fields.len(),
            schema.name,
            schema.fields.len(),
            schema.field_names_display()
        ));
    }
    let param_map: FxHashMap<ParamId, Ty> = adt
        .type_params
        .iter()
        .map(|(_, pid)| *pid)
        .zip(type_args.iter().map(|arg| arg.clone().normalized(solver)))
        .collect();
    for (idx, ((fname, field), spec)) in sv.fields.iter().zip(schema.fields.iter()).enumerate() {
        if fname != &spec.name {
            return Err(format!(
                "struct `{}` field {idx} is named `{fname}`, but external schema `{}` expects `{}`",
                adt.name, schema.name, spec.name
            ));
        }
        let raw_ty = subst_ty_params(&field.ty, &param_map).normalized(solver);
        let (inner_ty, is_opt) = match raw_ty.ungraded() {
            Ty::Option(inner) => (inner.ungraded().clone(), true),
            other => (other.clone(), false),
        };
        if is_opt && !spec.nullable {
            return Err(format!(
                "struct `{}` field `{fname}` is optional (`{raw_ty}`), but schema `{}` marks it non-nullable",
                adt.name, schema.name
            ));
        }
        let ok = match (spec.ty, &inner_ty) {
            (ZcFieldKind::Bool, Ty::Bool) => true,
            (ZcFieldKind::Int, Ty::Int) => true,
            // Runtime `extract_cell` widens `int` into `float` columns.
            (ZcFieldKind::Float, Ty::Float | Ty::Int) => true,
            (ZcFieldKind::Str, Ty::Str) => true,
            (ZcFieldKind::Bytes, Ty::Adt(id, _) | Ty::Identity(id, _))
                if solver.adts[*id].name == "Bytes" =>
            {
                true
            }
            // Unresolved inference variables defer rather than falsely rejecting.
            (_, Ty::Vid(_) | Ty::Any) => true,
            _ => false,
        };
        if !ok {
            return Err(format!(
                "struct `{}` field `{fname}` has type `{inner_ty}`, but schema `{}` expects `{}`",
                adt.name,
                schema.name,
                spec.ty.as_str()
            ));
        }
    }
    Ok(())
}

/// Check a borrowed view accessor against a statically derived [`ZcViewInfo`].
pub(crate) fn check_view_accessor(
    view: &ZcViewInfo,
    method: &str,
    col_name: &str,
) -> Result<(), String> {
    let Evidence::Static(schema) = &view.schema else {
        return Ok(());
    };
    let Some(field) = schema.find_field(col_name) else {
        return Err(format!(
            "zero-copy view of schema `{}` has no field `{col_name}` (available: {})",
            schema.name,
            schema.field_names_display()
        ));
    };
    let want: Option<&[ZcFieldKind]> = match method {
        "is_null" => None,
        "get_bool" => Some(&[ZcFieldKind::Bool]),
        "get_int" | "sum_int" | "find_int" => Some(&[ZcFieldKind::Int]),
        "get_float" | "sum_float" => Some(&[ZcFieldKind::Float]),
        "get_str" | "get_str_bytes" => Some(&[ZcFieldKind::Str]),
        "get_bytes" => Some(&[ZcFieldKind::Bytes, ZcFieldKind::Str]),
        _ => return Ok(()),
    };
    if let Some(allowed) = want
        && !allowed.contains(&field.ty)
    {
        let expected = allowed
            .iter()
            .map(|k| k.as_str())
            .collect::<Vec<_>>()
            .join(" | ");
        return Err(format!(
            "`{method}(\"{col_name}\")` expects field type `{expected}`, but `{}.{col_name}` is `{}`",
            schema.name,
            field.ty.as_str()
        ));
    }
    Ok(())
}

/// Reject schema evolution on layouts that do not support it (`"arrow_col"`).
pub(crate) fn check_evolved_layout(layout: &Evidence<ZcLayoutKind>) -> Result<(), String> {
    if let Evidence::Static(ZcLayoutKind::ArrowCol) = layout {
        return Err(
            "schema evolution (`open_bytes_evolved`) is only supported on layout `\"capnp_rel\"`, not `\"arrow_col\"`"
                .to_string(),
        );
    }
    Ok(())
}

/// Verify schema compatibility when opening a buffer produced by a statically known `encode_rows`.
/// - Exact open (`open_bytes` / `open_bytes_strict`): name, version, and all fields must match.
/// - Evolved open (`open_bytes_evolved`): shared prefix fields must match in name and type.
pub(crate) fn check_open_schema_compat(
    encoded: &Evidence<ZcSchemaInfo>,
    opened: &Evidence<ZcSchemaInfo>,
    evolved: bool,
) -> Result<(), String> {
    let (Evidence::Static(enc), Evidence::Static(open)) = (encoded, opened) else {
        return Ok(());
    };
    if !evolved {
        if enc != open {
            return Err(format!(
                "zero-copy schema mismatch: buffer was encoded with `{}` (v{}), opened with `{}` (v{})",
                enc.name, enc.version, open.name, open.version
            ));
        }
        return Ok(());
    }
    let common = enc.fields.len().min(open.fields.len());
    for idx in 0..common {
        let ef = &enc.fields[idx];
        let of = &open.fields[idx];
        if ef.name != of.name || ef.ty != of.ty {
            return Err(format!(
                "zero-copy schema evolution mismatch at field {idx}: buffer encoded `{}: {}`, reader expects `{}: {}`",
                ef.name,
                ef.ty.as_str(),
                of.name,
                of.ty.as_str()
            ));
        }
    }
    Ok(())
}

/// Minimal zero-dependency JSON parser matching `zc::schema_json`'s exact contract.
pub(crate) fn parse_schema_json(src: &str) -> Result<ZcSchemaInfo, String> {
    let mut p = JsonParser {
        bytes: src.as_bytes(),
        pos: 0,
    };
    let val = p.parse_value()?;
    p.skip_ws();
    if p.pos != p.bytes.len() {
        return Err("trailing characters in zero-copy schema JSON".to_string());
    }
    let obj = val
        .as_obj()
        .ok_or_else(|| "zero-copy schema JSON must be an object".to_string())?;
    let name = obj
        .iter()
        .find(|(k, _)| k == "name")
        .and_then(|(_, v)| v.as_str())
        .ok_or_else(|| "zero-copy schema JSON missing string `name`".to_string())?
        .to_string();
    let version = obj
        .iter()
        .find(|(k, _)| k == "version")
        .and_then(|(_, v)| v.as_int())
        .ok_or_else(|| "zero-copy schema JSON missing integer `version`".to_string())?;
    let fields_arr = obj
        .iter()
        .find(|(k, _)| k == "fields")
        .and_then(|(_, v)| v.as_arr())
        .ok_or_else(|| "zero-copy schema JSON missing array `fields`".to_string())?;
    let mut fields = Vec::with_capacity(fields_arr.len());
    for (i, item) in fields_arr.iter().enumerate() {
        let fobj = item
            .as_obj()
            .ok_or_else(|| format!("zero-copy schema JSON field {i} must be an object"))?;
        let fname = fobj
            .iter()
            .find(|(k, _)| k == "name")
            .and_then(|(_, v)| v.as_str())
            .ok_or_else(|| format!("zero-copy schema JSON field {i} missing `name`"))?
            .to_string();
        let fty = fobj
            .iter()
            .find(|(k, _)| k == "type")
            .and_then(|(_, v)| v.as_str())
            .ok_or_else(|| format!("zero-copy schema JSON field {i} missing `type`"))?;
        let nullable = match fobj.iter().find(|(k, _)| k == "nullable") {
            Some((_, JVal::Bool(b))) => *b,
            Some(_) => {
                return Err(format!(
                    "zero-copy schema JSON field {i} `nullable` must be a boolean"
                ));
            }
            None => false,
        };
        fields.push(ZcField {
            name: fname,
            ty: ZcFieldKind::parse(fty)?,
            nullable,
        });
    }
    let info = ZcSchemaInfo {
        name,
        version,
        fields,
    };
    validate_schema(&info)?;
    Ok(info)
}

enum JVal {
    Obj(Vec<(String, JVal)>),
    Arr(Vec<JVal>),
    Str(String),
    Int(i64),
    Float(#[allow(dead_code)] f64),
    Bool(bool),
    Null,
}

impl JVal {
    fn as_obj(&self) -> Option<&[(String, JVal)]> {
        match self {
            Self::Obj(v) => Some(v),
            _ => None,
        }
    }
    fn as_arr(&self) -> Option<&[JVal]> {
        match self {
            Self::Arr(v) => Some(v),
            _ => None,
        }
    }
    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s),
            _ => None,
        }
    }
    fn as_int(&self) -> Option<i64> {
        match self {
            Self::Int(n) => Some(*n),
            _ => None,
        }
    }
}

struct JsonParser<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> JsonParser<'a> {
    fn skip_ws(&mut self) {
        while let Some(&b) = self.bytes.get(self.pos) {
            if matches!(b, b' ' | b'\t' | b'\r' | b'\n') {
                self.pos += 1;
            } else {
                break;
            }
        }
    }

    fn peek(&self) -> Option<u8> {
        self.bytes.get(self.pos).copied()
    }

    fn expect(&mut self, ch: u8) -> Result<(), String> {
        self.skip_ws();
        if self.peek() == Some(ch) {
            self.pos += 1;
            Ok(())
        } else {
            Err(format!("invalid schema JSON: expected `{}` at byte {}", ch as char, self.pos))
        }
    }

    fn parse_value(&mut self) -> Result<JVal, String> {
        self.skip_ws();
        match self.peek() {
            Some(b'{') => self.parse_obj(),
            Some(b'[') => self.parse_arr(),
            Some(b'"') => self.parse_str().map(JVal::Str),
            Some(b't') => self.expect_word(b"true", JVal::Bool(true)),
            Some(b'f') => self.expect_word(b"false", JVal::Bool(false)),
            Some(b'n') => self.expect_word(b"null", JVal::Null),
            Some(b'-' | b'0'..=b'9') => self.parse_number(),
            _ => Err(format!("invalid schema JSON at byte {}", self.pos)),
        }
    }

    fn expect_word(&mut self, word: &[u8], out: JVal) -> Result<JVal, String> {
        if self.bytes.get(self.pos..self.pos + word.len()) == Some(word) {
            self.pos += word.len();
            Ok(out)
        } else {
            Err(format!("invalid schema JSON token at byte {}", self.pos))
        }
    }

    fn parse_hex4(&mut self) -> Result<u16, String> {
        let slice = self
            .bytes
            .get(self.pos..self.pos + 4)
            .ok_or_else(|| "truncated `\\u` escape in schema JSON".to_string())?;
        let hex = std::str::from_utf8(slice)
            .map_err(|_| "invalid `\\u` escape in schema JSON".to_string())?;
        let val = u16::from_str_radix(hex, 16)
            .map_err(|_| format!("invalid hex escape `\\u{hex}` in schema JSON"))?;
        self.pos += 4;
        Ok(val)
    }

    fn parse_str(&mut self) -> Result<String, String> {
        self.expect(b'"')?;
        let mut out = String::new();
        while let Some(&b) = self.bytes.get(self.pos) {
            self.pos += 1;
            match b {
                b'"' => return Ok(out),
                0x00..=0x1f => {
                    return Err("unescaped control character in schema JSON string".to_string());
                }
                b'\\' => {
                    let esc = *self
                        .bytes
                        .get(self.pos)
                        .ok_or_else(|| "unterminated escape in schema JSON".to_string())?;
                    self.pos += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let code = self.parse_hex4()?;
                            if (0xD800..=0xDBFF).contains(&code) {
                                if self.bytes.get(self.pos..self.pos + 2) != Some(b"\\u") {
                                    return Err(
                                        "unpaired high surrogate in schema JSON string".to_string(),
                                    );
                                }
                                self.pos += 2;
                                let low = self.parse_hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&low) {
                                    return Err(
                                        "invalid low surrogate in schema JSON string".to_string(),
                                    );
                                }
                                let cp = 0x10000
                                    + (((code as u32 - 0xD800) << 10) | (low as u32 - 0xDC00));
                                let ch = char::from_u32(cp)
                                    .ok_or_else(|| "invalid Unicode scalar in schema JSON".to_string())?;
                                out.push(ch);
                            } else if (0xDC00..=0xDFFF).contains(&code) {
                                return Err(
                                    "unexpected low surrogate in schema JSON string".to_string(),
                                );
                            } else {
                                let ch = char::from_u32(code as u32)
                                    .ok_or_else(|| "invalid Unicode scalar in schema JSON".to_string())?;
                                out.push(ch);
                            }
                        }
                        _ => return Err("unsupported escape in schema JSON".to_string()),
                    }
                }
                _ => {
                    let slice = &self.bytes[self.pos - 1..];
                    let ch = std::str::from_utf8(slice)
                        .ok()
                        .and_then(|s| s.chars().next())
                        .ok_or_else(|| "invalid UTF-8 in schema JSON".to_string())?;
                    self.pos += ch.len_utf8() - 1;
                    out.push(ch);
                }
            }
        }
        Err("unterminated string in schema JSON".to_string())
    }

    fn parse_number(&mut self) -> Result<JVal, String> {
        let start = self.pos;
        if self.peek() == Some(b'-') {
            self.pos += 1;
        }
        match self.peek() {
            Some(b'0') => {
                self.pos += 1;
            }
            Some(b'1'..=b'9') => {
                self.pos += 1;
                while let Some(b'0'..=b'9') = self.peek() {
                    self.pos += 1;
                }
            }
            _ => return Err(format!("invalid number in schema JSON at byte {}", self.pos)),
        }
        let mut is_float = false;
        if self.peek() == Some(b'.') {
            is_float = true;
            self.pos += 1;
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!(
                    "expected digit after decimal point in schema JSON at byte {}",
                    self.pos
                ));
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        if matches!(self.peek(), Some(b'e' | b'E')) {
            is_float = true;
            self.pos += 1;
            if matches!(self.peek(), Some(b'+' | b'-')) {
                self.pos += 1;
            }
            if !matches!(self.peek(), Some(b'0'..=b'9')) {
                return Err(format!(
                    "expected digit in exponent in schema JSON at byte {}",
                    self.pos
                ));
            }
            while let Some(b'0'..=b'9') = self.peek() {
                self.pos += 1;
            }
        }
        let raw = std::str::from_utf8(&self.bytes[start..self.pos])
            .map_err(|_| "invalid number in schema JSON".to_string())?;
        if !is_float {
            if let Ok(n) = raw.parse::<i64>() {
                return Ok(JVal::Int(n));
            }
        }
        let f = raw
            .parse::<f64>()
            .map_err(|_| format!("invalid number `{raw}` in schema JSON"))?;
        if !f.is_finite() {
            return Err(format!("non-finite number `{raw}` in schema JSON"));
        }
        Ok(JVal::Float(f))
    }

    fn parse_arr(&mut self) -> Result<JVal, String> {
        self.expect(b'[')?;
        let mut items = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b']') {
            self.pos += 1;
            return Ok(JVal::Arr(items));
        }
        loop {
            items.push(self.parse_value()?);
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b']') => {
                    self.pos += 1;
                    return Ok(JVal::Arr(items));
                }
                _ => return Err("expected `,` or `]` in schema JSON".to_string()),
            }
        }
    }

    fn parse_obj(&mut self) -> Result<JVal, String> {
        self.expect(b'{')?;
        let mut entries = Vec::new();
        self.skip_ws();
        if self.peek() == Some(b'}') {
            self.pos += 1;
            return Ok(JVal::Obj(entries));
        }
        loop {
            let key = self.parse_str()?;
            self.expect(b':')?;
            let val = self.parse_value()?;
            entries.push((key, val));
            self.skip_ws();
            match self.peek() {
                Some(b',') => self.pos += 1,
                Some(b'}') => {
                    self.pos += 1;
                    return Ok(JVal::Obj(entries));
                }
                _ => return Err("expected `,` or `}` in schema JSON".to_string()),
            }
        }
    }
}
