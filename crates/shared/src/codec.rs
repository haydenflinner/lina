//! Target-independent, bounds-checked little-endian binary codec for
//! build-time immutable compiler images.
//!
//! Zero external dependencies and zero `unsafe`. Every `usize` encodes as
//! `u64`, and every decode returns `Result<_, CodecError>` so corrupt or
//! truncated images fall back cleanly instead of panicking.

use std::fmt;

use crate::{
    AdtId, AliasId, Fx, GradeCount, Len, Literal, Location, Pact, PactId, ParamId,
    ProvedTrap, Span, TrapKind, Ty, UsageGrade, Vid,
    ty::{FnHeader, FnParam},
    units::{Dim, DimTree, Shape, Shown},
};
use indexmap::IndexMap;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CodecError(pub String);

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for CodecError {}

pub type CodecResult<T> = Result<T, CodecError>;

pub struct Writer {
    buf: Vec<u8>,
}

impl Writer {
    pub fn new() -> Self {
        Self { buf: Vec::new() }
    }

    pub fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }

    pub fn into_bytes(self) -> Vec<u8> {
        self.buf
    }

    pub fn len(&self) -> usize {
        self.buf.len()
    }

    pub fn is_empty(&self) -> bool {
        self.buf.is_empty()
    }

    pub fn raw(&mut self, bytes: &[u8]) {
        self.buf.extend_from_slice(bytes);
    }

    pub fn u8(&mut self, v: u8) {
        self.buf.push(v);
    }

    pub fn bool(&mut self, v: bool) {
        self.u8(u8::from(v));
    }

    pub fn i8(&mut self, v: i8) {
        self.u8(v as u8);
    }

    pub fn u32(&mut self, v: u32) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn u64(&mut self, v: u64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn i64(&mut self, v: i64) {
        self.buf.extend_from_slice(&v.to_le_bytes());
    }

    pub fn f64(&mut self, v: f64) {
        self.u64(v.to_bits());
    }

    pub fn usize(&mut self, v: usize) {
        self.u64(v as u64);
    }

    pub fn str(&mut self, s: &str) {
        self.u32(s.len().try_into().expect("string exceeds u32::MAX"));
        self.raw(s.as_bytes());
    }

    pub fn opt<T>(&mut self, v: &Option<T>, f: impl FnOnce(&mut Self, &T)) {
        match v {
            None => self.u8(0),
            Some(inner) => {
                self.u8(1);
                f(self, inner);
            }
        }
    }

    pub fn slice<T>(&mut self, items: &[T], mut f: impl FnMut(&mut Self, &T)) {
        self.u32(items.len().try_into().expect("slice exceeds u32::MAX"));
        for item in items {
            f(self, item);
        }
    }

    pub fn dim(&mut self, d: Dim) {
        let mut non_zero = 0u8;
        for &b in &d.0 {
            if b != 0 {
                non_zero += 1;
            }
        }
        self.u8(non_zero);
        for (i, &b) in d.0.iter().enumerate() {
            if b != 0 {
                self.u8(i as u8);
                self.i8(b);
            }
        }
    }

    pub fn dim_tree(&mut self, t: &DimTree) {
        match t {
            DimTree::Q(d) => {
                self.u8(0);
                self.dim(*d);
            }
            DimTree::Arr(inner) => {
                self.u8(1);
                self.dim_tree(inner);
            }
            DimTree::Tup(parts) => {
                self.u8(2);
                self.slice(parts, |w, p| w.dim_tree(p));
            }
        }
    }

    pub fn shown(&mut self, s: &Shown) {
        self.str(&s.name);
        self.f64(s.scale);
        self.bool(s.list);
    }

    pub fn shape(&mut self, s: &Shape) {
        match s {
            Shape::Plain => self.u8(0),
            Shape::Q(d) => {
                self.u8(1);
                self.dim(*d);
            }
            Shape::List(inner) => {
                self.u8(2);
                self.shape(inner);
            }
            Shape::Tuple(items) => {
                self.u8(3);
                self.slice(items, |w, it| w.shape(it));
            }
            Shape::Dict(inner) => {
                self.u8(4);
                self.shape(inner);
            }
        }
    }

    pub fn fx(&mut self, fx: Fx) {
        self.u8(fx.bits());
    }

    pub fn grade_count(&mut self, g: GradeCount) {
        match g {
            GradeCount::N(n) => {
                self.u8(0);
                self.u64(n);
            }
            GradeCount::Inf => self.u8(1),
        }
    }

    pub fn usage_grade(&mut self, g: UsageGrade) {
        self.grade_count(g.lo);
        self.grade_count(g.hi);
    }

    pub fn span(&mut self, s: Span) {
        self.usize(s.start);
        self.usize(s.end);
    }

    pub fn location(&mut self, l: Location) {
        self.usize(l.file_id);
        self.span(l.span);
    }

    pub fn literal(&mut self, l: &Literal) {
        match l {
            Literal::Null => self.u8(0),
            Literal::Bool(b) => {
                self.u8(1);
                self.bool(*b);
            }
            Literal::Int(n) => {
                self.u8(2);
                self.i64(*n);
            }
            Literal::Float(f) => {
                self.u8(3);
                self.f64(*f);
            }
            Literal::Str(s) => {
                self.u8(4);
                self.str(s);
            }
        }
    }

    pub fn adt_id(&mut self, id: AdtId) {
        self.u32(u32::from(id));
    }

    pub fn pact_id(&mut self, id: PactId) {
        self.u32(u32::from(id));
    }

    pub fn param_id(&mut self, id: ParamId) {
        self.u32(u32::from(id));
    }

    pub fn alias_id(&mut self, id: AliasId) {
        self.u32(u32::from(id));
    }

    pub fn vid(&mut self, id: Vid) {
        self.u32(u32::from(id));
    }

    pub fn len_spec(&mut self, l: Len) {
        match l {
            Len::Unknown => self.u8(0),
            Len::Const(n) => {
                self.u8(1);
                self.usize(n);
            }
        }
    }

    pub fn fn_param(&mut self, p: &FnParam) {
        self.opt(&p.name, |w, n| w.str(n));
        self.ty(&p.ty);
        self.bool(p.has_default);
        self.opt(&p.grade, |w, g| w.usage_grade(*g));
    }

    pub fn fn_header(&mut self, h: &FnHeader) {
        self.slice(&h.parameters, |w, p| w.fn_param(p));
        self.ty(&h.return_ty);
        self.bool(h.is_method);
        self.bool(h.is_ctor);
    }

    pub fn ty(&mut self, ty: &Ty) {
        match ty {
            Ty::Unit => self.u8(0),
            Ty::Never => self.u8(1),
            Ty::Null => self.u8(2),
            Ty::Bool => self.u8(3),
            Ty::Int => self.u8(4),
            Ty::Float => self.u8(5),
            Ty::Str => self.u8(6),
            Ty::Any => self.u8(7),
            Ty::Vid(v) => {
                self.u8(8);
                self.vid(*v);
            }
            Ty::Anon(n) => {
                self.u8(9);
                self.u32(*n);
            }
            Ty::Param(p) => {
                self.u8(10);
                self.param_id(*p);
            }
            Ty::Array(inner, len) => {
                self.u8(11);
                self.ty(inner);
                self.len_spec(*len);
            }
            Ty::Dict(k, v) => {
                self.u8(12);
                self.ty(k);
                self.ty(v);
            }
            Ty::Tuple(ts) => {
                self.u8(13);
                self.slice(ts, |w, t| w.ty(t));
            }
            Ty::Fn(h) => {
                self.u8(14);
                self.fn_header(h);
            }
            Ty::Adt(id, args) => {
                self.u8(15);
                self.adt_id(*id);
                self.slice(args, |w, t| w.ty(t));
            }
            Ty::Option(inner) => {
                self.u8(16);
                self.ty(inner);
            }
            Ty::Result(inner) => {
                self.u8(17);
                self.ty(inner);
            }
            Ty::Identity(id, args) => {
                self.u8(18);
                self.adt_id(*id);
                self.slice(args, |w, t| w.ty(t));
            }
            Ty::Pacts(ps) => {
                self.u8(19);
                self.slice(ps, |w, p| w.pact_id(*p));
            }
            Ty::Union(ts) => {
                self.u8(20);
                self.slice(ts, |w, t| w.ty(t));
            }
            Ty::Alias(id, args) => {
                self.u8(21);
                self.alias_id(*id);
                self.slice(args, |w, t| w.ty(t));
            }
            Ty::Skolem(p) => {
                self.u8(22);
                self.pact_id(*p);
            }
            Ty::App(head, args) => {
                self.u8(23);
                self.ty(head);
                self.slice(args, |w, t| w.ty(t));
            }
            Ty::Graded(inner, g) => {
                self.u8(24);
                self.ty(inner);
                self.usage_grade(*g);
            }
        }
    }

    pub fn pact(&mut self, p: &Pact) {
        self.str(&p.name);
        self.slice(&p.requires, |w, id| w.pact_id(*id));
        self.usize(p.self_arity);
        self.u32(p.functions.len().try_into().expect("functions exceeds u32::MAX"));
        for (k, (h, assoc)) in &p.functions {
            self.str(k);
            self.fn_header(h);
            self.opt(assoc, |w, t| w.ty(t));
        }
        self.u32(p.constants.len().try_into().expect("constants exceeds u32::MAX"));
        for (k, t) in &p.constants {
            self.str(k);
            self.ty(t);
        }
    }

    pub fn proved_trap(&mut self, t: &ProvedTrap) {
        let tag = match t.kind {
            TrapKind::Bounds => 0,
            TrapKind::Overflow => 1,
            TrapKind::DivByZero => 2,
            TrapKind::ModByZero => 3,
        };
        self.u8(tag);
        self.location(t.span);
        self.str(&t.reason);
    }
}

impl Default for Writer {
    fn default() -> Self {
        Self::new()
    }
}

pub struct Reader<'a> {
    bytes: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    pub fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }

    pub fn remaining(&self) -> usize {
        self.bytes.len().saturating_sub(self.pos)
    }

    pub fn pos(&self) -> usize {
        self.pos
    }

    pub fn take(&mut self, n: usize) -> CodecResult<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| CodecError("codec offset overflow".into()))?;
        if end > self.bytes.len() {
            return Err(CodecError(format!(
                "unexpected EOF: need {n} bytes at {}, have {}",
                self.pos,
                self.bytes.len()
            )));
        }
        let s = &self.bytes[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    pub fn u8(&mut self) -> CodecResult<u8> {
        Ok(self.take(1)?[0])
    }

    pub fn bool(&mut self) -> CodecResult<bool> {
        match self.u8()? {
            0 => Ok(false),
            1 => Ok(true),
            b => Err(CodecError(format!("invalid bool byte {b}"))),
        }
    }

    pub fn i8(&mut self) -> CodecResult<i8> {
        Ok(self.u8()? as i8)
    }

    pub fn u32(&mut self) -> CodecResult<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().unwrap();
        Ok(u32::from_le_bytes(b))
    }

    pub fn u64(&mut self) -> CodecResult<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(u64::from_le_bytes(b))
    }

    pub fn i64(&mut self) -> CodecResult<i64> {
        let b: [u8; 8] = self.take(8)?.try_into().unwrap();
        Ok(i64::from_le_bytes(b))
    }

    pub fn f64(&mut self) -> CodecResult<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    pub fn usize(&mut self) -> CodecResult<usize> {
        let v = self.u64()?;
        usize::try_from(v).map_err(|_| CodecError(format!("usize overflow: {v}")))
    }

    pub fn str_ref(&mut self) -> CodecResult<&'a str> {
        let n = self.u32()? as usize;
        let bytes = self.take(n)?;
        std::str::from_utf8(bytes).map_err(|e| CodecError(format!("invalid UTF-8: {e}")))
    }

    pub fn string(&mut self) -> CodecResult<String> {
        Ok(self.str_ref()?.to_owned())
    }

    pub fn opt<T>(&mut self, f: impl FnOnce(&mut Self) -> CodecResult<T>) -> CodecResult<Option<T>> {
        match self.u8()? {
            0 => Ok(None),
            1 => Ok(Some(f(self)?)),
            b => Err(CodecError(format!("invalid Option tag {b}"))),
        }
    }

    pub fn vec<T>(&mut self, mut f: impl FnMut(&mut Self) -> CodecResult<T>) -> CodecResult<Vec<T>> {
        let n = self.u32()? as usize;
        // Guard against bogus huge allocations from corrupt inputs.
        if n > self.remaining().saturating_add(16) && n > 1_000_000 {
            return Err(CodecError(format!("implausible vec len {n}")));
        }
        let mut out = Vec::with_capacity(n.min(self.remaining() + 1));
        for _ in 0..n {
            out.push(f(self)?);
        }
        Ok(out)
    }

    pub fn dim(&mut self) -> CodecResult<Dim> {
        let count = self.u8()? as usize;
        let mut out = [0i8; crate::units::N];
        for _ in 0..count {
            let idx = self.u8()? as usize;
            if idx >= crate::units::N {
                return Err(CodecError(format!("invalid Dim slot {idx}")));
            }
            out[idx] = self.i8()?;
        }
        Ok(Dim(out))
    }

    pub fn dim_tree(&mut self) -> CodecResult<DimTree> {
        match self.u8()? {
            0 => Ok(DimTree::Q(self.dim()?)),
            1 => Ok(DimTree::Arr(Box::new(self.dim_tree()?))),
            2 => Ok(DimTree::Tup(self.vec(|r| r.dim_tree())?)),
            t => Err(CodecError(format!("invalid DimTree tag {t}"))),
        }
    }

    pub fn shown(&mut self) -> CodecResult<Shown> {
        Ok(Shown {
            name: self.string()?,
            scale: self.f64()?,
            list: self.bool()?,
        })
    }

    pub fn shape(&mut self) -> CodecResult<Shape> {
        match self.u8()? {
            0 => Ok(Shape::Plain),
            1 => Ok(Shape::Q(self.dim()?)),
            2 => Ok(Shape::List(Box::new(self.shape()?))),
            3 => Ok(Shape::Tuple(self.vec(|r| r.shape())?)),
            4 => Ok(Shape::Dict(Box::new(self.shape()?))),
            t => Err(CodecError(format!("invalid Shape tag {t}"))),
        }
    }

    pub fn fx(&mut self) -> CodecResult<Fx> {
        Ok(Fx::from_bits_truncate(self.u8()?))
    }

    pub fn grade_count(&mut self) -> CodecResult<GradeCount> {
        match self.u8()? {
            0 => Ok(GradeCount::N(self.u64()?)),
            1 => Ok(GradeCount::Inf),
            t => Err(CodecError(format!("invalid GradeCount tag {t}"))),
        }
    }

    pub fn usage_grade(&mut self) -> CodecResult<UsageGrade> {
        Ok(UsageGrade {
            lo: self.grade_count()?,
            hi: self.grade_count()?,
        })
    }

    pub fn span(&mut self) -> CodecResult<Span> {
        Ok(Span::new(self.usize()?, self.usize()?))
    }

    pub fn location(&mut self) -> CodecResult<Location> {
        Ok(Location::new(self.usize()?, self.span()?))
    }

    pub fn literal(&mut self) -> CodecResult<Literal> {
        match self.u8()? {
            0 => Ok(Literal::Null),
            1 => Ok(Literal::Bool(self.bool()?)),
            2 => Ok(Literal::Int(self.i64()?)),
            3 => Ok(Literal::Float(self.f64()?)),
            4 => Ok(Literal::Str(self.string()?)),
            t => Err(CodecError(format!("invalid Literal tag {t}"))),
        }
    }

    pub fn adt_id(&mut self) -> CodecResult<AdtId> {
        Ok(AdtId::from(self.u32()?))
    }

    pub fn pact_id(&mut self) -> CodecResult<PactId> {
        Ok(PactId::from(self.u32()?))
    }

    pub fn param_id(&mut self) -> CodecResult<ParamId> {
        Ok(ParamId::from(self.u32()?))
    }

    pub fn alias_id(&mut self) -> CodecResult<AliasId> {
        Ok(AliasId::from(self.u32()?))
    }

    pub fn vid(&mut self) -> CodecResult<Vid> {
        Ok(Vid::from(self.u32()?))
    }

    pub fn len_spec(&mut self) -> CodecResult<Len> {
        match self.u8()? {
            0 => Ok(Len::Unknown),
            1 => Ok(Len::Const(self.usize()?)),
            t => Err(CodecError(format!("invalid Len tag {t}"))),
        }
    }

    pub fn fn_param(&mut self) -> CodecResult<FnParam> {
        Ok(FnParam {
            name: self.opt(|r| r.string())?,
            ty: self.ty()?,
            has_default: self.bool()?,
            grade: self.opt(|r| r.usage_grade())?,
        })
    }

    pub fn fn_header(&mut self) -> CodecResult<FnHeader> {
        Ok(FnHeader {
            parameters: self.vec(|r| r.fn_param())?,
            return_ty: Box::new(self.ty()?),
            is_method: self.bool()?,
            is_ctor: self.bool()?,
        })
    }

    pub fn ty(&mut self) -> CodecResult<Ty> {
        match self.u8()? {
            0 => Ok(Ty::Unit),
            1 => Ok(Ty::Never),
            2 => Ok(Ty::Null),
            3 => Ok(Ty::Bool),
            4 => Ok(Ty::Int),
            5 => Ok(Ty::Float),
            6 => Ok(Ty::Str),
            7 => Ok(Ty::Any),
            8 => Ok(Ty::Vid(self.vid()?)),
            9 => Ok(Ty::Anon(self.u32()?)),
            10 => Ok(Ty::Param(self.param_id()?)),
            11 => Ok(Ty::Array(Box::new(self.ty()?), self.len_spec()?)),
            12 => Ok(Ty::Dict(Box::new(self.ty()?), Box::new(self.ty()?))),
            13 => Ok(Ty::Tuple(self.vec(|r| r.ty())?)),
            14 => Ok(Ty::Fn(self.fn_header()?)),
            15 => Ok(Ty::Adt(self.adt_id()?, self.vec(|r| r.ty())?)),
            16 => Ok(Ty::Option(Box::new(self.ty()?))),
            17 => Ok(Ty::Result(Box::new(self.ty()?))),
            18 => Ok(Ty::Identity(self.adt_id()?, self.vec(|r| r.ty())?)),
            19 => Ok(Ty::Pacts(self.vec(|r| r.pact_id())?)),
            20 => Ok(Ty::Union(self.vec(|r| r.ty())?)),
            21 => Ok(Ty::Alias(self.alias_id()?, self.vec(|r| r.ty())?)),
            22 => Ok(Ty::Skolem(self.pact_id()?)),
            23 => Ok(Ty::App(Box::new(self.ty()?), self.vec(|r| r.ty())?)),
            24 => Ok(Ty::Graded(Box::new(self.ty()?), self.usage_grade()?)),
            t => Err(CodecError(format!("invalid Ty tag {t}"))),
        }
    }

    pub fn pact(&mut self) -> CodecResult<Pact> {
        let name = self.string()?;
        let requires = self.vec(|r| r.pact_id())?;
        let self_arity = self.usize()?;
        let fn_len = self.u32()? as usize;
        let mut functions = IndexMap::with_capacity(fn_len.min(self.remaining() + 1));
        for _ in 0..fn_len {
            let k = self.string()?;
            let h = self.fn_header()?;
            let assoc = self.opt(|r| r.ty())?;
            functions.insert(k, (h, assoc));
        }
        let c_len = self.u32()? as usize;
        let mut constants = IndexMap::with_capacity(c_len.min(self.remaining() + 1));
        for _ in 0..c_len {
            let k = self.string()?;
            let t = self.ty()?;
            constants.insert(k, t);
        }
        Ok(Pact {
            name,
            requires,
            self_arity,
            functions,
            constants,
        })
    }

    pub fn proved_trap(&mut self) -> CodecResult<ProvedTrap> {
        let kind = match self.u8()? {
            0 => TrapKind::Bounds,
            1 => TrapKind::Overflow,
            2 => TrapKind::DivByZero,
            3 => TrapKind::ModByZero,
            t => return Err(CodecError(format!("invalid TrapKind tag {t}"))),
        };
        Ok(ProvedTrap {
            span: self.location()?,
            kind,
            reason: self.string()?,
        })
    }
}

// ============================================================================
// Shared Embedded Artifact Envelope (`LINAEAV1`)
//
// Used by BOTH the compiler's read-only stdlib image (`ArtifactKind::StdlibImage`)
// and user-facing typed build-time transformations (`ArtifactKind::TypedValue`).
// Zero absolute paths, zero timestamps, deterministic across clean roots.
// ============================================================================

/// Shared magic + schema version for all embedded Lina artifacts.
pub const ARTIFACT_MAGIC: &[u8; 8] = b"LINAEAV1";

/// Deterministic, target-independent 128-bit content hash (two independent
/// 64-bit mixing lanes over raw bytes plus length).
pub fn hash_bytes_128(bytes: &[u8]) -> [u64; 2] {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().unwrap());
        h1 ^= w;
        h1 = h1.wrapping_mul(0x9e3779b97f4a7c15);
        h1 = h1.rotate_left(27);
        h2 ^= w.wrapping_add(0x517cc1b727220a95);
        h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9);
        h2 = h2.rotate_left(31);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(tail);
        h1 ^= w;
        h1 = h1.wrapping_mul(0x9e3779b97f4a7c15);
        h2 ^= w.wrapping_add(rem.len() as u64);
        h2 = h2.wrapping_mul(0xbf58476d1ce4e5b9);
    }
    let len = bytes.len() as u64;
    h1 ^= len;
    h2 ^= len.rotate_left(17);
    let mix = |mut x: u64| {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    };
    [mix(h1), mix(h2)]
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArtifactKind {
    StdlibImage = 1,
    TypedValue = 2,
}

impl ArtifactKind {
    fn from_u8(b: u8) -> CodecResult<Self> {
        match b {
            1 => Ok(Self::StdlibImage),
            2 => Ok(Self::TypedValue),
            other => Err(CodecError(format!("invalid ArtifactKind tag {other}"))),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::StdlibImage => "stdlib_image",
            Self::TypedValue => "typed_value",
        }
    }
}

/// One declared build-time input recorded by logical name (never absolute path).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactInput {
    pub name: String,
    pub len: u64,
    pub hash: [u64; 2],
}

/// Common validated header for every `LINAEAV1` embedded artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArtifactHeader {
    pub kind: ArtifactKind,
    pub build_fingerprint: u64,
    pub features_mask: u64,
    pub schema_hash: [u64; 2],
    pub code_hash: [u64; 2],
    pub inputs: Vec<ArtifactInput>,
}

/// Encode `header` and `payload` into a deterministic `LINAEAV1` byte envelope.
/// Inputs are sorted by logical name so declaration order cannot perturb bytes.
pub fn encode_envelope(header: &ArtifactHeader, payload: &[u8]) -> Vec<u8> {
    let mut w = Writer::with_capacity(payload.len() + 256);
    w.raw(ARTIFACT_MAGIC);
    w.u8(header.kind as u8);
    w.u64(header.build_fingerprint);
    w.u64(header.features_mask);
    w.u64(header.schema_hash[0]);
    w.u64(header.schema_hash[1]);
    w.u64(header.code_hash[0]);
    w.u64(header.code_hash[1]);
    let mut sorted: Vec<&ArtifactInput> = header.inputs.iter().collect();
    sorted.sort_by(|a, b| a.name.cmp(&b.name));
    w.slice(&sorted, |w, inp| {
        w.str(&inp.name);
        w.u64(inp.len);
        w.u64(inp.hash[0]);
        w.u64(inp.hash[1]);
    });
    let payload_hash = hash_bytes_128(payload);
    w.u64(payload.len() as u64);
    w.u64(payload_hash[0]);
    w.u64(payload_hash[1]);
    w.raw(payload);
    w.into_bytes()
}

/// Decode and integrity-check a `LINAEAV1` envelope, returning `(header, payload)`.
pub fn decode_envelope(bytes: &[u8]) -> CodecResult<(ArtifactHeader, &[u8])> {
    let mut r = Reader::new(bytes);
    let magic = r.take(ARTIFACT_MAGIC.len())?;
    if magic != ARTIFACT_MAGIC {
        return Err(CodecError("bad artifact envelope magic".into()));
    }
    let kind = ArtifactKind::from_u8(r.u8()?)?;
    let build_fingerprint = r.u64()?;
    let features_mask = r.u64()?;
    let schema_hash = [r.u64()?, r.u64()?];
    let code_hash = [r.u64()?, r.u64()?];
    let inputs = r.vec(|r| {
        Ok(ArtifactInput {
            name: r.string()?,
            len: r.u64()?,
            hash: [r.u64()?, r.u64()?],
        })
    })?;
    let payload_len = r.u64()? as usize;
    let want_hash = [r.u64()?, r.u64()?];
    if r.remaining() != payload_len {
        return Err(CodecError(format!(
            "artifact payload length mismatch: header={payload_len} actual={}",
            r.remaining()
        )));
    }
    let payload = r.take(payload_len)?;
    let got_hash = hash_bytes_128(payload);
    if got_hash != want_hash {
        return Err(CodecError("artifact payload integrity hash mismatch".into()));
    }
    Ok((
        ArtifactHeader {
            kind,
            build_fingerprint,
            features_mask,
            schema_hash,
            code_hash,
            inputs,
        },
        payload,
    ))
}

/// Canonical, target-independent typed value embedded inside a
/// `ArtifactKind::TypedValue` payload alongside its Lina type schema.
#[derive(Debug, Clone, PartialEq)]
pub enum EmbeddedValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    List(Vec<EmbeddedValue>),
    Tuple(Vec<EmbeddedValue>),
    Dict(Vec<(EmbeddedValue, EmbeddedValue)>),
    Struct {
        name: String,
        fields: Vec<(String, EmbeddedValue)>,
    },
}

impl EmbeddedValue {
    /// Encode deterministically (canonical `-0.0` -> `+0.0`, rejects `NaN`,
    /// sorts dict entries by encoded key bytes and struct fields by name).
    pub fn encode(&self, w: &mut Writer) -> CodecResult<()> {
        match self {
            Self::Null => w.u8(0),
            Self::Bool(b) => {
                w.u8(1);
                w.bool(*b);
            }
            Self::Int(n) => {
                w.u8(2);
                w.i64(*n);
            }
            Self::Float(f) => {
                if f.is_nan() {
                    return Err(CodecError("NaN cannot be embedded deterministically".into()));
                }
                let canon = if *f == 0.0 { 0.0 } else { *f };
                w.u8(3);
                w.f64(canon);
            }
            Self::Str(s) => {
                w.u8(4);
                w.str(s);
            }
            Self::List(items) => {
                w.u8(5);
                w.u32(items.len().try_into().map_err(|_| CodecError("list too large".into()))?);
                for it in items {
                    it.encode(w)?;
                }
            }
            Self::Tuple(items) => {
                w.u8(6);
                w.u32(items.len().try_into().map_err(|_| CodecError("tuple too large".into()))?);
                for it in items {
                    it.encode(w)?;
                }
            }
            Self::Dict(entries) => {
                w.u8(7);
                let mut encoded: Vec<(Vec<u8>, Vec<u8>)> = Vec::with_capacity(entries.len());
                for (k, v) in entries {
                    let mut kw = Writer::new();
                    k.encode(&mut kw)?;
                    let mut vw = Writer::new();
                    v.encode(&mut vw)?;
                    encoded.push((kw.into_bytes(), vw.into_bytes()));
                }
                encoded.sort_by(|a, b| a.0.cmp(&b.0));
                w.u32(
                    encoded
                        .len()
                        .try_into()
                        .map_err(|_| CodecError("dict too large".into()))?,
                );
                for (kb, vb) in encoded {
                    w.raw(&kb);
                    w.raw(&vb);
                }
            }
            Self::Struct { name, fields } => {
                w.u8(8);
                w.str(name);
                let mut sorted: Vec<&(String, EmbeddedValue)> = fields.iter().collect();
                sorted.sort_by(|a, b| a.0.cmp(&b.0));
                w.u32(
                    sorted
                        .len()
                        .try_into()
                        .map_err(|_| CodecError("struct too many fields".into()))?,
                );
                for (fname, fval) in sorted {
                    w.str(fname);
                    fval.encode(w)?;
                }
            }
        }
        Ok(())
    }

    pub fn decode(r: &mut Reader<'_>) -> CodecResult<Self> {
        match r.u8()? {
            0 => Ok(Self::Null),
            1 => Ok(Self::Bool(r.bool()?)),
            2 => Ok(Self::Int(r.i64()?)),
            3 => {
                let f = r.f64()?;
                if f.is_nan() {
                    return Err(CodecError("embedded float is NaN".into()));
                }
                Ok(Self::Float(f))
            }
            4 => Ok(Self::Str(r.string()?)),
            5 => Ok(Self::List(r.vec(Self::decode)?)),
            6 => Ok(Self::Tuple(r.vec(Self::decode)?)),
            7 => Ok(Self::Dict(r.vec(|r| Ok((Self::decode(r)?, Self::decode(r)?)))?)),
            8 => Ok(Self::Struct {
                name: r.string()?,
                fields: r.vec(|r| Ok((r.string()?, Self::decode(r)?)))?,
            }),
            tag => Err(CodecError(format!("invalid EmbeddedValue tag {tag}"))),
        }
    }
}

/// Complete typed value payload stored inside an `ArtifactKind::TypedValue` envelope.
#[derive(Debug, Clone, PartialEq)]
pub struct TypedArtifactPayload {
    /// Canonical Lina type spelling of `value` (e.g. `{int}`, `[int]`, `(str, int)`).
    pub schema: String,
    /// Optional logical names of the declared inputs consumed (sorted).
    pub value: EmbeddedValue,
}

impl TypedArtifactPayload {
    pub fn encode(&self) -> CodecResult<Vec<u8>> {
        let mut w = Writer::new();
        w.str(&self.schema);
        self.value.encode(&mut w)?;
        Ok(w.into_bytes())
    }

    pub fn decode(bytes: &[u8]) -> CodecResult<Self> {
        let mut r = Reader::new(bytes);
        let schema = r.string()?;
        let value = EmbeddedValue::decode(&mut r)?;
        if r.remaining() != 0 {
            return Err(CodecError(format!(
                "trailing bytes in typed artifact payload: {}",
                r.remaining()
            )));
        }
        Ok(Self { schema, value })
    }
}
