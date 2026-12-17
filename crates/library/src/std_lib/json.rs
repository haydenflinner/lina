//! `std::json`: JSON text from and to typed Lina values.
//!
//! `parse::from_json`/`to_json` stay the dynamic route through `parse::Value`. This module is
//! the typed one: `json::encode(v)` writes any struct, enum, list, dict, option or scalar, and
//! `json::decode(raw)` reads straight into the type the call site expects
//! (`let h: Hero = json::decode(raw)?`). The compiler passes that type to `decode` as a shape
//! descriptor (see [`Shape`]), so the native knows which struct to build without guessing.
//!
//! Field names keep their Lina spelling. On decode, a missing field is `null` when its type is
//! an option and an error otherwise; a field the struct does not declare is ignored. A unit enum
//! variant is the string `"Name"`; a variant with a payload is `{"Name": payload}`, the payload
//! an object for named fields, a single value for one positional field, else an array.
// r[impl lina.std.json]

use macros::native;
use vm::{
    Ctx, DictMap, Fields, Val,
    anon,
    api::Api,
    conversion::{LinaType, Raisable},
};

use super::parse::Value;

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::json");
    m.add(quote);
    let encode_id = m.add(encode);
    let decode_id = m.add(decode);
    drop(m);
    api.mark_intrinsic(decode_id, api::Intrinsic::JsonDecode);
    api.mark_intrinsic(encode_id, api::Intrinsic::JsonEncode);
}

/// `s` as a JSON string literal, quotes included. Escapes `"` and `\`, writes `\b`, `\f`,
/// `\n`, `\r` and `\t` by name, and every other control character below U+0020 as `\u00XX`,
/// so the result is always valid JSON (RFC 8259 section 7).
///
/// ```lina
/// use std::json;
/// let body = "{\"note\":" + json::quote("tab\there") + "}";
/// ```
#[native]
fn quote(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    quote_into(s, &mut out);
    out
}

pub(crate) fn quote_into(s: &str, out: &mut String) {
    out.push('"');
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\u{8}' => out.push_str("\\b"),
            '\u{c}' => out.push_str("\\f"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
}

/// `v` as compact JSON text. Structs become objects keyed by field name, lists and tuples
/// arrays, dicts objects (a non-string key is written as its text), `null` stays `null`, and a
/// `NaN` or infinite float, which JSON cannot hold, becomes `null`. Raises on a function value.
///
/// ```lina
/// use std::json;
/// struct Req { op: str, hp: int }
/// let body = json::encode(Req { op: "heal", hp: 3 })!; // {"op":"heal","hp":3}
/// ```
#[native]
fn encode<'gc>(ctx: Ctx<'gc>, v: anon::T<'gc>) -> Raisable<String> {
    let mut out = String::new();
    encode_into(ctx, v.0, &mut out, 0, usize::MAX).map(|()| out).into()
}

const MAX_DEPTH: usize = 512;

pub(super) fn variant_name(ctx: Ctx, sid: u32) -> String {
    let names = ctx.state().struct_names.borrow();
    let full = names.get(sid as usize).cloned().unwrap_or_default();
    full.rsplit("::").next().unwrap_or(&full).to_string()
}

fn is_variant(ctx: Ctx, sid: u32) -> bool {
    ctx.state()
        .variant_ordinals
        .borrow()
        .get(sid as usize)
        .is_some_and(Option::is_some)
}

pub(super) fn field_names(ctx: Ctx, sid: u32) -> Vec<String> {
    ctx.state()
        .field_names
        .borrow()
        .get(sid as usize)
        .cloned()
        .unwrap_or_default()
}

fn positional(names: &[String]) -> bool {
    names.iter().all(|n| n.is_empty() || n.chars().all(|c| c.is_ascii_digit()))
}

/// Preserve exact decimal spelling and let non-JSON values remain printable.
pub(crate) fn output_value<'gc>(ctx: Ctx<'gc>, v: Val<'gc>) -> String {
    let mut out = String::new();
    if matches!(v, Val::Float(f) if !f.is_finite()) || encode_into(ctx, v, &mut out, 0, usize::MAX).is_err() {
        out.clear();
        quote_into(&ctx.to_string(v).unwrap_or_else(|_| "<unprintable>".into()), &mut out);
    }
    out
}

pub(super) fn encode_into<'gc>(ctx: Ctx<'gc>, v: Val<'gc>, out: &mut String, depth: usize, limit: usize) -> Result<(), String> {
    if out.len() > limit { return Err("JSON output limit reached".into()); }
    if depth > MAX_DEPTH {
        return Err("json::encode: value nests too deeply (a cycle?)".into());
    }
    let instance = |sid: u32, fields: Vec<Val<'gc>>, out: &mut String| -> Result<(), String> {
        let names = field_names(ctx, sid);
        let write_obj = |out: &mut String| -> Result<(), String> {
            out.push('{');
            for (i, (name, f)) in names.iter().zip(&fields).enumerate() {
                if i > 0 {
                    out.push(',');
                }
                quote_into(name, out);
                out.push(':');
                encode_into(ctx, *f, out, depth + 1, limit)?;
            }
            out.push('}');
            Ok(())
        };
        if !is_variant(ctx, sid) {
            return write_obj(out);
        }
        let name = variant_name(ctx, sid);
        if fields.is_empty() {
            quote_into(&name, out);
            return Ok(());
        }
        out.push('{');
        quote_into(&name, out);
        out.push(':');
        if !positional(&names) {
            write_obj(out)?;
        } else if fields.len() == 1 {
            encode_into(ctx, fields[0], out, depth + 1, limit)?;
        } else {
            out.push('[');
            for (i, f) in fields.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                encode_into(ctx, *f, out, depth + 1, limit)?;
            }
            out.push(']');
        }
        out.push('}');
        Ok(())
    };
    match v {
        Val::Null => out.push_str("null"),
        Val::Bool(b) => out.push_str(if b { "true" } else { "false" }),
        Val::Int(i) => out.push_str(&i.to_string()),
        Val::Float(f) => match serde_json::Number::from_f64(f) {
            Some(n) => out.push_str(&n.to_string()),
            None => out.push_str("null"),
        },
        Val::Dec(d) => out.push_str(&d.to_string()),
        Val::Str(s) => quote_into(s.as_str(), out),
        Val::Array(_) | Val::IntArray(_) | Val::FloatArray(_) => {
            out.push('[');
            for i in 0..v.seq_len().unwrap_or(0) {
                if i > 0 {
                    out.push(',');
                }
                encode_into(ctx, v.seq_get(i).unwrap_or(Val::Null), out, depth + 1, limit)?;
            }
            out.push(']');
        }
        Val::Dict(d) => {
            let entries: Vec<(Val<'gc>, Val<'gc>)> =
                d.0.borrow().iter().map(|(k, v)| (*k, *v)).collect();
            out.push('{');
            for (i, (k, val)) in entries.into_iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                match k {
                    Val::Str(s) => quote_into(s.as_str(), out),
                    k => quote_into(&vm::key_label(&k), out),
                }
                out.push(':');
                encode_into(ctx, val, out, depth + 1, limit)?;
            }
            out.push('}');
        }
        Val::Instance(inst) => {
            let (sid, fields) = {
                let data = inst.0.borrow();
                (data.struct_id, data.fields.iter().copied().collect::<Vec<_>>())
            };
            instance(sid, fields, out)?;
        }
        Val::InlineStruct(s) => {
            let fields = (0..s.len()).map(|i| s.get_field(i)).collect();
            instance(s.struct_id(), fields, out)?;
        }
        Val::Raised(_) => return Err("json::encode: cannot write a raised value".into()),
        Val::Fn(_) | Val::Closure(_) => return Err("json::encode: cannot write a function".into()),
        _ => return Err("json::encode: this value has no JSON form".into()),
    }
    Ok(())
}

/// Reads JSON text `raw` into the type the call site expects:
/// `let h: Hero = json::decode(raw)?;`. Raises on text that is not JSON, on a value of the
/// wrong kind (a string where an `int` goes), and on a missing field whose type is not an
/// option. Unknown fields are ignored. `shape` is filled in by the compiler; leave it out.
///
/// ```lina
/// use std::json;
/// struct Hero { name: str, hp: int, title: str? }
/// let h: Hero = json::decode("{\"name\":\"ada\",\"hp\":30}")!;
/// // h.title is null
/// ```
#[native]
fn decode<'gc>(ctx: Ctx<'gc>, raw: &str, shape: Option<&str>) -> Raisable<anon::T<'gc>> {
    let inner = || -> Result<Val<'gc>, String> {
        let json: serde_json::Value =
            serde_json::from_str(raw).map_err(|e| format!("json::decode: {e}"))?;
        let shape = Shape::parse(shape.unwrap_or("a"))?;
        shape.build(ctx, &shape.top, &json, &mut Vec::new())
    };
    inner().map(anon::Anon).into()
}

// ── shape descriptors ─────────────────────────────────────────────────────

/// The target type of a `json::decode` call, written by the compiler (`ir/json_shape.rs`):
///
/// ```text
/// desc := ty (';' def)*
/// ty   := 'n' unit | 'b' bool | 'i' int | 'f' float | 's' str | 'v' parse::Value | 'a' any
///       | '?' ty | '[' ty | '{' ty ty (key, value) | '(' ty,* ')' | '@' N (the N-th def)
/// def  := 'S' id '(' ty,* ')'               a struct: runtime id, member types in order
///       | 'E' '(' id '(' ty,* ')' ,* ')'    an enum: each variant's layout id and members
/// ```
///
/// Defs make recursive types finite: `struct Node { next: Node? }` is `@0;S7(?@0)`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Ty {
    Unit,
    Bool,
    Int,
    Float,
    Str,
    Value,
    Any,
    Opt(Box<Ty>),
    List(Box<Ty>),
    Dict(Box<Ty>, Box<Ty>),
    Tuple(Vec<Ty>),
    Def(usize),
}

#[derive(Debug, Clone, PartialEq)]
pub(crate) enum Def {
    Struct(u32, Vec<Ty>),
    Enum(Vec<(u32, Vec<Ty>)>),
}

pub(crate) struct Shape {
    pub(super) top: Ty,
    pub(super) defs: Vec<Def>,
}

struct Cursor<'s> {
    s: &'s [u8],
    i: usize,
}

impl Cursor<'_> {
    fn peek(&self) -> Option<u8> {
        self.s.get(self.i).copied()
    }
    fn eat(&mut self, c: u8) -> Result<(), String> {
        if self.peek() == Some(c) {
            self.i += 1;
            Ok(())
        } else {
            Err(format!("json::decode: bad shape at {} (want {:?})", self.i, c as char))
        }
    }
    fn num(&mut self) -> Result<usize, String> {
        let start = self.i;
        while self.peek().is_some_and(|c| c.is_ascii_digit()) {
            self.i += 1;
        }
        std::str::from_utf8(&self.s[start..self.i])
            .ok()
            .and_then(|t| t.parse().ok())
            .ok_or_else(|| format!("json::decode: bad shape number at {start}"))
    }
    fn ty(&mut self) -> Result<Ty, String> {
        let c = self.peek().ok_or("json::decode: shape ended early")?;
        self.i += 1;
        Ok(match c {
            b'n' => Ty::Unit,
            b'b' => Ty::Bool,
            b'i' => Ty::Int,
            b'f' => Ty::Float,
            b's' => Ty::Str,
            b'v' => Ty::Value,
            b'a' => Ty::Any,
            b'?' => Ty::Opt(Box::new(self.ty()?)),
            b'[' => Ty::List(Box::new(self.ty()?)),
            b'{' => {
                let k = self.ty()?;
                Ty::Dict(Box::new(k), Box::new(self.ty()?))
            }
            b'(' => Ty::Tuple(self.list()?),
            b'@' => Ty::Def(self.num()?),
            c => return Err(format!("json::decode: bad shape letter {:?}", c as char)),
        })
    }
    /// `ty,ty,…)` after an opening paren.
    fn list(&mut self) -> Result<Vec<Ty>, String> {
        let mut out = Vec::new();
        if self.peek() == Some(b')') {
            self.i += 1;
            return Ok(out);
        }
        loop {
            out.push(self.ty()?);
            match self.peek() {
                Some(b',') => self.i += 1,
                Some(b')') => {
                    self.i += 1;
                    return Ok(out);
                }
                _ => return Err(format!("json::decode: bad shape list at {}", self.i)),
            }
        }
    }
    fn def(&mut self) -> Result<Def, String> {
        match self.peek() {
            Some(b'S') => {
                self.i += 1;
                let id = self.num()? as u32;
                self.eat(b'(')?;
                Ok(Def::Struct(id, self.list()?))
            }
            Some(b'E') => {
                self.i += 1;
                self.eat(b'(')?;
                let mut vs = Vec::new();
                if self.peek() == Some(b')') {
                    self.i += 1;
                    return Ok(Def::Enum(vs));
                }
                loop {
                    let id = self.num()? as u32;
                    self.eat(b'(')?;
                    vs.push((id, self.list()?));
                    match self.peek() {
                        Some(b',') => self.i += 1,
                        Some(b')') => {
                            self.i += 1;
                            return Ok(Def::Enum(vs));
                        }
                        _ => return Err(format!("json::decode: bad enum shape at {}", self.i)),
                    }
                }
            }
            _ => Err(format!("json::decode: bad shape def at {}", self.i)),
        }
    }
}

impl Shape {
    pub(crate) fn parse(text: &str) -> Result<Shape, String> {
        let mut c = Cursor { s: text.as_bytes(), i: 0 };
        let top = c.ty()?;
        let mut defs = Vec::new();
        while c.peek() == Some(b';') {
            c.i += 1;
            defs.push(c.def()?);
        }
        if c.i != text.len() {
            return Err(format!("json::decode: trailing shape text at {}", c.i));
        }
        Ok(Shape { top, defs })
    }

    pub(super) fn build<'gc>(
        &self,
        ctx: Ctx<'gc>,
        ty: &Ty,
        j: &serde_json::Value,
        path: &mut Vec<String>,
    ) -> Result<Val<'gc>, String> {
        use serde_json::Value as J;
        let at = |path: &Vec<String>| {
            if path.is_empty() { "the top".to_string() } else { path.join("") }
        };
        let want = |what: &str, path: &Vec<String>| {
            let got = match j {
                J::Null => "null",
                J::Bool(_) => "a bool",
                J::Number(_) => "a number",
                J::String(_) => "a string",
                J::Array(_) => "an array",
                J::Object(_) => "an object",
            };
            format!("json::decode: expected {what} at {}, found {got}", at(path))
        };
        Ok(match ty {
            Ty::Unit => Val::Null,
            Ty::Any => dynamic(ctx, j),
            Ty::Value => Value::from(j.clone()).into_value(ctx),
            Ty::Opt(inner) => {
                if j.is_null() {
                    Val::Null
                } else {
                    self.build(ctx, inner, j, path)?
                }
            }
            Ty::Bool => Val::Bool(j.as_bool().ok_or_else(|| want("a bool", path))?),
            Ty::Int => match j {
                J::Number(n) if n.as_i64().is_some() => Val::Int(n.as_i64().unwrap()),
                J::Number(n) if n.as_f64().is_some_and(|f| f.fract() == 0.0 && f.abs() < 9.2e18) => {
                    Val::Int(n.as_f64().unwrap() as i64)
                }
                _ => return Err(want("an int", path)),
            },
            Ty::Float => Val::Float(j.as_f64().ok_or_else(|| want("a number", path))?),
            Ty::Str => Val::Str(ctx.intern(j.as_str().ok_or_else(|| want("a string", path))?)),
            Ty::List(inner) => {
                let items = j.as_array().ok_or_else(|| want("an array", path))?;
                let mut out = Vec::with_capacity(items.len());
                for (i, item) in items.iter().enumerate() {
                    path.push(format!("[{i}]"));
                    out.push(self.build(ctx, inner, item, path)?);
                    path.pop();
                }
                Val::Array(ctx.new_array(out))
            }
            Ty::Tuple(tys) => {
                let items = j.as_array().ok_or_else(|| want("an array", path))?;
                if items.len() != tys.len() {
                    return Err(format!(
                        "json::decode: expected {} items at {}, found {}",
                        tys.len(),
                        at(path),
                        items.len()
                    ));
                }
                let mut out = Vec::with_capacity(items.len());
                for (i, (t, item)) in tys.iter().zip(items).enumerate() {
                    path.push(format!("[{i}]"));
                    out.push(self.build(ctx, t, item, path)?);
                    path.pop();
                }
                Val::Array(ctx.new_array(out))
            }
            Ty::Dict(k, v) => {
                let obj = j.as_object().ok_or_else(|| want("an object", path))?;
                let mut map = DictMap::new();
                for (key, item) in obj {
                    let kv = match k.as_ref() {
                        Ty::Int => Val::Int(key.parse().map_err(|_| {
                            format!("json::decode: key {key:?} at {} is not an int", at(path))
                        })?),
                        _ => Val::Str(ctx.intern(key)),
                    };
                    path.push(format!(".{key}"));
                    let val = self.build(ctx, v, item, path)?;
                    path.pop();
                    map.insert_key(kv, val);
                }
                Val::Dict(ctx.new_dict(map))
            }
            Ty::Def(n) => match self.defs.get(*n).ok_or("json::decode: bad shape def index")? {
                Def::Struct(sid, tys) => {
                    let obj = j.as_object().ok_or_else(|| want("an object", path))?;
                    self.fields(ctx, *sid, tys, obj, path)?
                }
                Def::Enum(variants) => self.variant(ctx, variants, j, path)?,
            },
        })
    }

    /// An instance of `sid` with its members read from `obj` by name.
    fn fields<'gc>(
        &self,
        ctx: Ctx<'gc>,
        sid: u32,
        tys: &[Ty],
        obj: &serde_json::Map<String, serde_json::Value>,
        path: &mut Vec<String>,
    ) -> Result<Val<'gc>, String> {
        let names = field_names(ctx, sid);
        let mut vals = Vec::with_capacity(tys.len());
        for (name, t) in names.iter().zip(tys) {
            path.push(format!(".{name}"));
            let v = match obj.get(name) {
                Some(item) => self.build(ctx, t, item, path)?,
                None if matches!(t, Ty::Opt(_) | Ty::Unit | Ty::Any) => Val::Null,
                None => {
                    let at = path.join("");
                    return Err(format!("json::decode: missing field {at}"));
                }
            };
            path.pop();
            vals.push(v);
        }
        Ok(Val::Instance(ctx.new_instance(sid, Fields::new(vals))))
    }

    fn variant<'gc>(
        &self,
        ctx: Ctx<'gc>,
        variants: &[(u32, Vec<Ty>)],
        j: &serde_json::Value,
        path: &mut Vec<String>,
    ) -> Result<Val<'gc>, String> {
        let (name, payload) = match j {
            serde_json::Value::String(s) => (s.as_str(), None),
            serde_json::Value::Object(o) if o.len() == 1 => {
                let (k, v) = o.iter().next().unwrap();
                (k.as_str(), Some(v))
            }
            _ => {
                return Err(format!(
                    "json::decode: expected a variant name or {{\"Name\": payload}} at {}",
                    if path.is_empty() { "the top".into() } else { path.join("") }
                ));
            }
        };
        let Some((sid, tys)) = variants.iter().find(|(sid, _)| variant_name(ctx, *sid) == name)
        else {
            let known: Vec<String> = variants.iter().map(|(s, _)| variant_name(ctx, *s)).collect();
            return Err(format!(
                "json::decode: no variant {name:?} (expected one of {})",
                known.join(", ")
            ));
        };
        path.push(format!(".{name}"));
        let out = match (payload, tys.len()) {
            (None, 0) => Val::Instance(ctx.new_instance(*sid, Fields::new(vec![]))),
            (None, _) => return Err(format!("json::decode: variant {name} needs a payload")),
            (Some(p), _) if !positional(&field_names(ctx, *sid)) => {
                let obj = p.as_object().ok_or_else(|| {
                    format!("json::decode: variant {name} wants an object payload")
                })?;
                self.fields(ctx, *sid, tys, obj, path)?
            }
            (Some(p), 1) => {
                let v = self.build(ctx, &tys[0], p, path)?;
                Val::Instance(ctx.new_instance(*sid, Fields::new(vec![v])))
            }
            (Some(p), _) => {
                let items = p.as_array().filter(|a| a.len() == tys.len()).ok_or_else(|| {
                    format!("json::decode: variant {name} wants an array of {}", tys.len())
                })?;
                let mut vals = Vec::with_capacity(items.len());
                for (t, item) in tys.iter().zip(items) {
                    vals.push(self.build(ctx, t, item, path)?);
                }
                Val::Instance(ctx.new_instance(*sid, Fields::new(vals)))
            }
        };
        path.pop();
        Ok(out)
    }
}

/// A JSON value with no target type: objects become `{str: …}` dicts, whole numbers ints.
fn dynamic<'gc>(ctx: Ctx<'gc>, j: &serde_json::Value) -> Val<'gc> {
    use serde_json::Value as J;
    match j {
        J::Null => Val::Null,
        J::Bool(b) => Val::Bool(*b),
        J::Number(n) => n.as_i64().map_or_else(|| Val::Float(n.as_f64().unwrap_or(f64::NAN)), Val::Int),
        J::String(s) => Val::Str(ctx.intern(s)),
        J::Array(a) => Val::Array(ctx.new_array(a.iter().map(|x| dynamic(ctx, x)).collect())),
        J::Object(o) => {
            let mut map = DictMap::new();
            for (k, v) in o {
                map.insert(ctx.intern(k), dynamic(ctx, v));
            }
            Val::Dict(ctx.new_dict(map))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shapes_parse() {
        let s = Shape::parse("@0;S7(s,i,?@0)").unwrap();
        assert_eq!(s.top, Ty::Def(0));
        assert_eq!(s.defs, vec![Def::Struct(7, vec![Ty::Str, Ty::Int, Ty::Opt(Box::new(Ty::Def(0)))])]);
        let s = Shape::parse("[(i,{sf)").unwrap();
        assert_eq!(
            s.top,
            Ty::List(Box::new(Ty::Tuple(vec![
                Ty::Int,
                Ty::Dict(Box::new(Ty::Str), Box::new(Ty::Float))
            ])))
        );
        assert!(Shape::parse("@0;E(3(),4(f,f))").is_ok());
        assert!(Shape::parse("[").is_err());
        assert!(Shape::parse("ix").is_err());
    }

    #[test]
    fn quote_escapes_every_control_character() {
        let mut out = String::new();
        quote_into("a\"b\\c\u{8}\u{c}\n\r\t\u{1b}\u{0}", &mut out);
        assert_eq!(out, r#""a\"b\\c\b\f\n\r\t\u001b\u0000""#);
        let back: String = serde_json::from_str(&out).unwrap();
        assert_eq!(back, "a\"b\\c\u{8}\u{c}\n\r\t\u{1b}\u{0}");
    }
}
