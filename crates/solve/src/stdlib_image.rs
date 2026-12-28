//! Read-only build-time stdlib compiler image (`LINASI01`).
//!
//! Captures the canonical output of `Prepared::new` (parsed-declaration metadata,
//! hoisted types/pacts/callables, solved eager stdlib facts, lookup tables,
//! `LazyStdIndex`, and precomputed `StdResolutions`) in a target-independent,
//! bounds-checked binary image with zero `unsafe`.
//!
//! At runtime the image is validated against `(build_fingerprint, features_mask,
//! prelude_hash, library_fingerprint, source (name, len, hash128))`. Any mismatch,
//! decode error, or `LINA_STDLIB_IMAGE=0` falls back cleanly to canonical
//! `Prepared::new`.
//!
//! Function-pointer / static-ref fields on `NativeBinding` (`validate`, `src`)
//! are never serialized as raw addresses; they are reattached safely from the
//! runtime `Library<()>` by matching `NativeId`.

use std::sync::Arc;

mod full;

// The second code-hash word was zero before the full-library tables.
const IMAGE_LAYOUT: u64 = 1;

use api::{Library, NativeId};
use parse::NodeId;
use shared::{
    AdtId, IdVec, PactId, ParamId,
    codec::{
        ArtifactHeader, ArtifactInput, ArtifactKind, CodecError, CodecResult, Reader, Writer,
        decode_envelope, encode_envelope, hash_bytes_128,
    },
    units::CustomUnits,
};

use crate::{
    FxHashMap, FxHashSet, FxIndexMap, FxIndexSet, LinkScope, NameAlias, OpDispatch, PactOp,
    Prepared, Propagation, ResolvedAdt, ResolvedDecl, ResolvedDeclKind, Solver,
    atoms::{AtomState, Shape as AtomShape},
    components::{
        Adt, AdtFlags, Dec, DecId, DecKind, Field, Rib, RibKind, Ribs, StructVariant, TupleVariant,
        Variant, Vis,
    },
    contracts::FnContract,
    grades::{Use, UseInfo},
    lazy_std::LazyStdIndex,
    pact_params::{PactParam, TyKey},
    solver::{GuardSeg, NativeBinding, NativeFnSig, ResolvedUse, Shared, UserFnGrades},
};

/// Legacy alias kept for reference; all artifacts use [`shared::codec::ARTIFACT_MAGIC`].
pub const MAGIC: &[u8; 8] = shared::codec::ARTIFACT_MAGIC;

/// Feature bitmask flags so feature toggles always invalidate the image.
pub const FEAT_DATAFRAME: u64 = 1 << 0;
pub const FEAT_DARKLY: u64 = 1 << 1;
pub const FEAT_XLSX: u64 = 1 << 2;
pub const FEAT_PARQUET: u64 = 1 << 3;
pub const FEAT_TENSOR: u64 = 1 << 4;
pub const FEAT_HTTP: u64 = 1 << 5;
pub const FEAT_SQLITE: u64 = 1 << 6;
pub const FEAT_ARCHIVE: u64 = 1 << 7;
pub const FEAT_LOGGING: u64 = 1 << 8;

/// Whether runtime loading of the build-time stdlib compiler image is enabled.
pub fn enabled() -> bool {
    !matches!(
        std::env::var("LINA_STDLIB_IMAGE"),
        Ok(v) if v == "0" || v.is_empty()
    )
}

/// Zero-copy lazy reader for `StdResolutions.base_decs` stored inside the
/// existing `LINAEAV1` stdlib image envelope as a `shared::zc::RawVarlenCol`.
/// No new outer container format is introduced.
///
/// Validates the monotonic offset table once on open with zero `ResolvedDecl`,
/// `Ty`, or `String` allocations; individual rows are decoded lazily on first
/// access and cached in `OnceLock<Box<ResolvedDecl>>` (zero `unsafe`).
pub struct ZcBaseDecs {
    region: Arc<dyn shared::zc::ByteRegion>,
    col: shared::zc::RawVarlenCol,
    live_src: FxHashMap<NativeId, api::NativeSrc>,
    cache: Box<[std::sync::OnceLock<Box<ResolvedDecl>>]>,
    stats: shared::zc::AccessStats,
}

impl ZcBaseDecs {
    pub fn len(&self) -> usize {
        self.col.count
    }

    pub fn is_empty(&self) -> bool {
        self.col.count == 0
    }

    pub fn backing_kind(&self) -> shared::zc::BackingKind {
        self.region.kind()
    }

    pub fn stats(&self) -> shared::zc::AccessSnapshot {
        self.stats.snapshot()
    }

    /// Borrow a single `ResolvedDecl`, decoding lazily on first access.
    pub fn get(&self, idx: usize) -> Option<&ResolvedDecl> {
        let slot = self.cache.get(idx)?;
        let boxed = slot.get_or_init(|| {
            let slice = self
                .col
                .get(self.region.as_bytes(), idx)
                .expect("validated LINAEAV1 base_decs slice");
            self.stats.record_decode();
            self.stats.record_copy(slice.len());
            let mut r = Reader::new(slice);
            let decl = r_resolved_decl(&mut r, &self.live_src)
                .expect("validated LINAEAV1 base_decs entry");
            Box::new(decl)
        });
        self.stats.record_borrow();
        Some(boxed)
    }

    pub fn iter(&self) -> impl Iterator<Item = (DecId, &ResolvedDecl)> {
        (0..self.col.count).map(|i| (DecId::from(i as u32), self.get(i).expect("in bounds")))
    }
}

/// Precomputed immutable stdlib resolution tables shared across user compiles.
/// Reused only when `std_substitutions_dirty()` is false and no stdlib ADT or
/// pact was modified by user code (checked by comparing `Arc::as_ptr` addresses
/// stored as `usize`).
pub struct StdResolutions {
    pub base_decs_len: usize,
    pub base_adts_len: usize,
    pub base_pacts_len: usize,
    pub base_pact_impls_len: usize,
    pub base_adts_addr: usize,
    pub base_pacts_addr: usize,
    pub base_pact_impls_addr: usize,
    pub base_pact_members_addr: usize,
    pub base_dec_to_native_addr: usize,
    pub base_module_items_addr: usize,
    pub base_root_modules_addr: usize,
    pub base_decs: IdVec<DecId, ResolvedDecl>,
    /// Zero-copy columnar `base_decs` view borrowing directly from the `LINAEAV1`
    /// stdlib image (`.rodata` static slice on normal CLI startup). `None` on
    /// canonical `Prepared::new` fallback.
    pub base_decs_zc: Option<Arc<ZcBaseDecs>>,
    pub base_adts: IdVec<AdtId, ResolvedAdt>,
    pub pact_names: IdVec<PactId, String>,
    pub module_paths: FxHashMap<AdtId, Vec<String>>,
    pub cell_adt: Option<AdtId>,
    pub contract_native: Option<NativeId>,
    pub ensures_native: Option<NativeId>,
    pub cleanup_reg_decs: Vec<DecId>,
    pub cleanup_mark_native: Option<NativeId>,
    pub cleanup_take_native: Option<NativeId>,
    pub scatter_add_native: Option<NativeId>,
    pub echo_native: Option<NativeId>,
    pub in_unit_native: Option<NativeId>,
    pub shown_as_native: Option<NativeId>,
    pub shown_native: Option<NativeId>,
    pub freeze_native: Option<NativeId>,
    pub panic_native: Option<NativeId>,
}

// --- Minimal clean ID / map helpers ---

fn w_dec(w: &mut Writer, id: DecId) {
    w.u32(u32::from(id));
}
fn r_dec(r: &mut Reader<'_>) -> CodecResult<DecId> {
    Ok(DecId::from(r.u32()?))
}
fn w_node(w: &mut Writer, id: NodeId) {
    w.u64(id.index());
}
fn r_node(r: &mut Reader<'_>) -> CodecResult<NodeId> {
    Ok(NodeId::from_raw(r.u64()?))
}
fn w_native(w: &mut Writer, id: NativeId) {
    w.u32(u32::from(id));
}
fn r_native(r: &mut Reader<'_>) -> CodecResult<NativeId> {
    Ok(NativeId::from(r.u32()?))
}

fn w_vis(w: &mut Writer, v: Vis) {
    w.u8(match v {
        Vis::Private => 0,
        Vis::Public => 1,
    });
}
fn r_vis(r: &mut Reader<'_>) -> CodecResult<Vis> {
    match r.u8()? {
        0 => Ok(Vis::Private),
        1 => Ok(Vis::Public),
        b => Err(CodecError(format!("invalid Vis {b}"))),
    }
}

fn w_parse_lit(w: &mut Writer, lit: &parse::Literal) -> Result<(), String> {
    match lit {
        parse::Literal::True => w.u8(0),
        parse::Literal::False => w.u8(1),
        parse::Literal::Null => w.u8(2),
        parse::Literal::Unit => w.u8(3),
        parse::Literal::String(s) => {
            w.u8(4);
            w.str(s);
        }
        parse::Literal::Int(n) => {
            w.u8(5);
            w.i64(*n);
        }
        parse::Literal::Float(f) => {
            w.u8(6);
            w.f64(*f);
        }
        parse::Literal::Hex(h) => {
            w.u8(7);
            w.str(h);
        }
        parse::Literal::Array(xs) if xs.is_empty() => w.u8(8),
        parse::Literal::Tuple(xs) if xs.is_empty() => w.u8(9),
        parse::Literal::Record(xs) if xs.is_empty() => w.u8(10),
        other => {
            return Err(format!(
                "unsupported compound parse::Literal in stdlib image: {other}"
            ));
        }
    }
    Ok(())
}

fn r_parse_lit(r: &mut Reader<'_>) -> CodecResult<parse::Literal> {
    match r.u8()? {
        0 => Ok(parse::Literal::True),
        1 => Ok(parse::Literal::False),
        2 => Ok(parse::Literal::Null),
        3 => Ok(parse::Literal::Unit),
        4 => Ok(parse::Literal::String(r.string()?)),
        5 => Ok(parse::Literal::Int(r.i64()?)),
        6 => Ok(parse::Literal::Float(r.f64()?)),
        7 => Ok(parse::Literal::Hex(r.string()?)),
        8 => Ok(parse::Literal::Array(Vec::new())),
        9 => Ok(parse::Literal::Tuple(Vec::new())),
        10 => Ok(parse::Literal::Record(Vec::new())),
        b => Err(CodecError(format!("invalid parse::Literal tag {b}"))),
    }
}

fn w_dec_kind(w: &mut Writer, kind: &DecKind, label: &str) -> Result<(), String> {
    match kind {
        DecKind::Local => w.u8(0),
        DecKind::Global => w.u8(1),
        DecKind::Item {
            defaults,
            wheres,
            ensures,
        } => {
            if !wheres.is_empty() || !ensures.is_empty() {
                return Err(format!(
                    "stdlib item `{label}` has non-empty wheres/ensures"
                ));
            }
            w.u8(2);
            w.u32(defaults.len() as u32);
            for d in defaults {
                match d {
                    None => w.u8(0),
                    Some(lit) => {
                        w.u8(1);
                        w_parse_lit(w, lit)?;
                    }
                }
            }
        }
        DecKind::Constant(opt) => {
            w.u8(3);
            match opt {
                None => w.u8(0),
                Some(lit) => {
                    w.u8(1);
                    w_parse_lit(w, lit)?;
                }
            }
        }
        DecKind::Variant { parent, layout } => {
            w.u8(4);
            w.adt_id(*parent);
            w.adt_id(*layout);
        }
        DecKind::Adt(a) => {
            w.u8(5);
            w.adt_id(*a);
        }
        DecKind::TypeAlias(a) => {
            w.u8(6);
            w.alias_id(*a);
        }
        DecKind::Pact(p) => {
            w.u8(7);
            w.pact_id(*p);
        }
        DecKind::LoopVar => w.u8(8),
    }
    Ok(())
}

fn r_dec_kind(r: &mut Reader<'_>) -> CodecResult<DecKind> {
    match r.u8()? {
        0 => Ok(DecKind::Local),
        1 => Ok(DecKind::Global),
        2 => {
            let defaults = r.vec(|r| r.opt(r_parse_lit))?;
            Ok(DecKind::Item {
                defaults,
                wheres: Vec::new(),
                ensures: Vec::new(),
            })
        }
        3 => Ok(DecKind::Constant(r.opt(r_parse_lit)?)),
        4 => Ok(DecKind::Variant {
            parent: r.adt_id()?,
            layout: r.adt_id()?,
        }),
        5 => Ok(DecKind::Adt(r.adt_id()?)),
        6 => Ok(DecKind::TypeAlias(r.alias_id()?)),
        7 => Ok(DecKind::Pact(r.pact_id()?)),
        8 => Ok(DecKind::LoopVar),
        b => Err(CodecError(format!("invalid DecKind tag {b}"))),
    }
}

fn w_field(w: &mut Writer, f: &Field) {
    w.ty(&f.ty);
    w.bool(f.constant);
    w.location(f.declaration_location);
    w_dec(w, f.dec);
}

fn r_field(r: &mut Reader<'_>) -> CodecResult<Field> {
    Ok(Field {
        ty: r.ty()?,
        constant: r.bool()?,
        declaration_location: r.location()?,
        dec: r_dec(r)?,
    })
}

fn w_variant(w: &mut Writer, v: &Variant) {
    match v {
        Variant::Tuple(tv) => {
            w.u8(0);
            w.slice(&tv.members, |w, t| w.ty(t));
            w.opt(&tv.layout, |w, a| w.adt_id(*a));
            w.opt(&tv.dec, |w, d| w_dec(w, *d));
            w.opt(&tv.location, |w, l| w.location(*l));
        }
        Variant::Struct(sv) => {
            w.u8(1);
            w.u32(sv.fields.len() as u32);
            for (k, f) in sv.fields.iter() {
                w.str(k);
                w_field(w, f);
            }
            w.opt(&sv.layout, |w, a| w.adt_id(*a));
            w.opt(&sv.dec, |w, d| w_dec(w, *d));
            w.opt(&sv.location, |w, l| w.location(*l));
        }
    }
}

fn r_variant(r: &mut Reader<'_>) -> CodecResult<Variant> {
    match r.u8()? {
        0 => Ok(Variant::Tuple(TupleVariant {
            members: r.vec(|r| r.ty())?,
            layout: r.opt(|r| r.adt_id())?,
            dec: r.opt(r_dec)?,
            location: r.opt(|r| r.location())?,
        })),
        1 => {
            let n = r.u32()? as usize;
            let mut fields = FxIndexMap::default();
            fields.reserve(n.min(r.remaining() + 1));
            for _ in 0..n {
                fields.insert(r.string()?, r_field(r)?);
            }
            Ok(Variant::Struct(StructVariant {
                fields: crate::components::Fields(fields),
                layout: r.opt(|r| r.adt_id())?,
                dec: r.opt(r_dec)?,
                location: r.opt(|r| r.location())?,
            }))
        }
        b => Err(CodecError(format!("invalid Variant tag {b}"))),
    }
}

fn w_adt(w: &mut Writer, adt: &Adt) {
    w.str(&adt.name);
    w.slice(&adt.type_params, |w, (n, p)| {
        w.str(n);
        w.param_id(*p);
    });
    w.u32(adt.variants.len() as u32);
    for (k, v) in &adt.variants {
        w.str(k);
        w_variant(w, v);
    }
    w_fxhashmap(w, &adt.impls, |w, k| w.str(k), w_field);
    w_fxhashmap(
        w,
        &adt.native_overloads,
        |w, k| w.str(k),
        |w, fs| w.slice(fs, w_field),
    );
    w_fxhashmap(
        w,
        &adt.overloads,
        |w, k| w.str(k),
        |w, fs| w.slice(fs, w_field),
    );
    w.opt(&adt.enum_of, |w, a| w.adt_id(*a));
    w.u32(adt.flags.bits());
}

fn r_adt(r: &mut Reader<'_>) -> CodecResult<Adt> {
    let name = r.string()?;
    let type_params = r.vec(|r| Ok((r.string()?, r.param_id()?)))?;
    let vlen = r.u32()? as usize;
    let mut variants = FxIndexMap::default();
    variants.reserve(vlen.min(r.remaining() + 1));
    for _ in 0..vlen {
        variants.insert(r.string()?, r_variant(r)?);
    }
    let impls = r_fxhashmap(r, |r| r.string(), r_field)?;
    let native_overloads = r_fxhashmap(r, |r| r.string(), |r| r.vec(r_field))?;
    let overloads = r_fxhashmap(r, |r| r.string(), |r| r.vec(r_field))?;
    let enum_of = r.opt(|r| r.adt_id())?;
    let flags = AdtFlags::from_bits_truncate(r.u32()?);
    Ok(Adt {
        name,
        type_params,
        variants,
        impls,
        native_overloads,
        overloads,
        enum_of,
        flags,
    })
}

fn w_fxhashmap<K, V>(
    w: &mut Writer,
    map: &FxHashMap<K, V>,
    mut wk: impl FnMut(&mut Writer, &K),
    mut wv: impl FnMut(&mut Writer, &V),
) {
    w.u32(map.len() as u32);
    for (k, v) in map {
        wk(w, k);
        wv(w, v);
    }
}

fn r_fxhashmap<K: Eq + std::hash::Hash, V>(
    r: &mut Reader<'_>,
    mut rk: impl FnMut(&mut Reader<'_>) -> CodecResult<K>,
    mut rv: impl FnMut(&mut Reader<'_>) -> CodecResult<V>,
) -> CodecResult<FxHashMap<K, V>> {
    let n = r.u32()? as usize;
    let mut out = FxHashMap::default();
    out.reserve(n.min(r.remaining() + 1));
    for _ in 0..n {
        let k = rk(r)?;
        let v = rv(r)?;
        out.insert(k, v);
    }
    Ok(out)
}

fn w_fxhashset<T>(w: &mut Writer, set: &FxHashSet<T>, mut wt: impl FnMut(&mut Writer, &T)) {
    w.u32(set.len() as u32);
    for v in set {
        wt(w, v);
    }
}

fn r_fxhashset<T: Eq + std::hash::Hash>(
    r: &mut Reader<'_>,
    mut rt: impl FnMut(&mut Reader<'_>) -> CodecResult<T>,
) -> CodecResult<FxHashSet<T>> {
    let n = r.u32()? as usize;
    let mut out = FxHashSet::default();
    out.reserve(n.min(r.remaining() + 1));
    for _ in 0..n {
        out.insert(rt(r)?);
    }
    Ok(out)
}

fn w_fxindexmap<K, V>(
    w: &mut Writer,
    map: &FxIndexMap<K, V>,
    mut wk: impl FnMut(&mut Writer, &K),
    mut wv: impl FnMut(&mut Writer, &V),
) {
    w.u32(map.len() as u32);
    for (k, v) in map {
        wk(w, k);
        wv(w, v);
    }
}

fn r_fxindexmap<K: Eq + std::hash::Hash, V>(
    r: &mut Reader<'_>,
    mut rk: impl FnMut(&mut Reader<'_>) -> CodecResult<K>,
    mut rv: impl FnMut(&mut Reader<'_>) -> CodecResult<V>,
) -> CodecResult<FxIndexMap<K, V>> {
    let n = r.u32()? as usize;
    let mut out = FxIndexMap::default();
    out.reserve(n.min(r.remaining() + 1));
    for _ in 0..n {
        let k = rk(r)?;
        let v = rv(r)?;
        out.insert(k, v);
    }
    Ok(out)
}

fn w_ty_key(w: &mut Writer, k: &TyKey) {
    match k {
        TyKey::Unit => w.u8(0),
        TyKey::Never => w.u8(1),
        TyKey::Null => w.u8(2),
        TyKey::Bool => w.u8(3),
        TyKey::Int => w.u8(4),
        TyKey::Float => w.u8(5),
        TyKey::Str => w.u8(6),
        TyKey::Any => w.u8(7),
        TyKey::Vid(v) => {
            w.u8(8);
            w.u32(*v);
        }
        TyKey::Anon(n) => {
            w.u8(9);
            w.u32(*n);
        }
        TyKey::Param(p) => {
            w.u8(10);
            w.u32(*p);
        }
        TyKey::Array(inner, len) => {
            w.u8(11);
            w_ty_key(w, inner);
            w.opt(len, |w, n| w.usize(*n));
        }
        TyKey::Dict(a, b) => {
            w.u8(12);
            w_ty_key(w, a);
            w_ty_key(w, b);
        }
        TyKey::Tuple(ts) => {
            w.u8(13);
            w.slice(ts, w_ty_key);
        }
        TyKey::Fn {
            params,
            ret,
            is_method,
        } => {
            w.u8(14);
            w.slice(params, w_ty_key);
            w_ty_key(w, ret);
            w.bool(*is_method);
        }
        TyKey::Adt(id, args) => {
            w.u8(15);
            w.u32(*id);
            w.slice(args, w_ty_key);
        }
        TyKey::Option(inner) => {
            w.u8(16);
            w_ty_key(w, inner);
        }
        TyKey::Result(inner) => {
            w.u8(17);
            w_ty_key(w, inner);
        }
        TyKey::Pacts(ps) => {
            w.u8(18);
            w.slice(ps, |w, p| w.u32(*p));
        }
        TyKey::Union(ts) => {
            w.u8(19);
            w.slice(ts, w_ty_key);
        }
        TyKey::Alias(id, args) => {
            w.u8(20);
            w.u32(*id);
            w.slice(args, w_ty_key);
        }
        TyKey::Skolem(p) => {
            w.u8(21);
            w.u32(*p);
        }
        TyKey::App(h, args) => {
            w.u8(22);
            w_ty_key(w, h);
            w.slice(args, w_ty_key);
        }
        TyKey::Graded(inner, lo, hi) => {
            w.u8(23);
            w_ty_key(w, inner);
            w.grade_count(*lo);
            w.grade_count(*hi);
        }
    }
}

fn r_ty_key(r: &mut Reader<'_>) -> CodecResult<TyKey> {
    match r.u8()? {
        0 => Ok(TyKey::Unit),
        1 => Ok(TyKey::Never),
        2 => Ok(TyKey::Null),
        3 => Ok(TyKey::Bool),
        4 => Ok(TyKey::Int),
        5 => Ok(TyKey::Float),
        6 => Ok(TyKey::Str),
        7 => Ok(TyKey::Any),
        8 => Ok(TyKey::Vid(r.u32()?)),
        9 => Ok(TyKey::Anon(r.u32()?)),
        10 => Ok(TyKey::Param(r.u32()?)),
        11 => Ok(TyKey::Array(Box::new(r_ty_key(r)?), r.opt(|r| r.usize())?)),
        12 => Ok(TyKey::Dict(Box::new(r_ty_key(r)?), Box::new(r_ty_key(r)?))),
        13 => Ok(TyKey::Tuple(r.vec(r_ty_key)?)),
        14 => Ok(TyKey::Fn {
            params: r.vec(r_ty_key)?,
            ret: Box::new(r_ty_key(r)?),
            is_method: r.bool()?,
        }),
        15 => Ok(TyKey::Adt(r.u32()?, r.vec(r_ty_key)?)),
        16 => Ok(TyKey::Option(Box::new(r_ty_key(r)?))),
        17 => Ok(TyKey::Result(Box::new(r_ty_key(r)?))),
        18 => Ok(TyKey::Pacts(r.vec(|r| r.u32())?)),
        19 => Ok(TyKey::Union(r.vec(r_ty_key)?)),
        20 => Ok(TyKey::Alias(r.u32()?, r.vec(r_ty_key)?)),
        21 => Ok(TyKey::Skolem(r.u32()?)),
        22 => Ok(TyKey::App(Box::new(r_ty_key(r)?), r.vec(r_ty_key)?)),
        23 => Ok(TyKey::Graded(
            Box::new(r_ty_key(r)?),
            r.grade_count()?,
            r.grade_count()?,
        )),
        b => Err(CodecError(format!("invalid TyKey tag {b}"))),
    }
}

fn w_link_scope(w: &mut Writer, s: &LinkScope) {
    match s {
        LinkScope::Free(a) => {
            w.u8(0);
            w.adt_id(*a);
        }
        LinkScope::Type(a) => {
            w.u8(1);
            w.adt_id(*a);
        }
    }
}

fn r_link_scope(r: &mut Reader<'_>) -> CodecResult<LinkScope> {
    match r.u8()? {
        0 => Ok(LinkScope::Free(r.adt_id()?)),
        1 => Ok(LinkScope::Type(r.adt_id()?)),
        b => Err(CodecError(format!("invalid LinkScope tag {b}"))),
    }
}

fn w_name_alias(w: &mut Writer, a: &NameAlias) {
    w.str(&a.spelling);
    w.str(&a.canonical);
    w.opt(&a.target, |w, d| w_dec(w, *d));
    w.bool(a.is_glyph);
    w.location(a.location);
}

fn r_name_alias(r: &mut Reader<'_>) -> CodecResult<NameAlias> {
    Ok(NameAlias {
        spelling: r.string()?,
        canonical: r.string()?,
        target: r.opt(r_dec)?,
        is_glyph: r.bool()?,
        location: r.location()?,
    })
}

fn w_native_sig(w: &mut Writer, sig: &NativeFnSig) {
    w.slice(&sig.params, |w, p| w.opt(p, |w, t| w.ty(t)));
    w.slice(&sig.param_dims, |w, p| w.opt(p, |w, d| w.dim_tree(d)));
    w.opt(&sig.return_ty, |w, t| w.ty(t));
    w.opt(&sig.return_dim, |w, d| w.dim_tree(d));
    w.opt(&sig.recv, |w, t| w.ty(t));
    w.opt(&sig.effects, |w, f| w.fx(*f));
    w.slice(&sig.consumes, |w, &b| w.bool(b));
    w.bool(sig.consumes_recv);
    w.bool(sig.must_use);
    w.opt(&sig.ctor, |w, v| w.slice(v, |w, &b| w.u8(b)));
}

fn r_native_sig(r: &mut Reader<'_>) -> CodecResult<NativeFnSig> {
    Ok(NativeFnSig {
        params: r.vec(|r| r.opt(|r| r.ty()))?,
        param_dims: r.vec(|r| r.opt(|r| r.dim_tree()))?,
        return_ty: r.opt(|r| r.ty())?,
        return_dim: r.opt(|r| r.dim_tree())?,
        recv: r.opt(|r| r.ty())?,
        effects: r.opt(|r| r.fx())?,
        consumes: r.vec(|r| r.bool())?,
        consumes_recv: r.bool()?,
        must_use: r.bool()?,
        ctor: r.opt(|r| r.vec(|r| r.u8()))?,
    })
}

fn w_guard_seg(w: &mut Writer, seg: &GuardSeg) {
    match seg {
        GuardSeg::Field(s) => {
            w.u8(0);
            w.str(s);
        }
        GuardSeg::Index => w.u8(1),
    }
}

fn r_guard_seg(r: &mut Reader<'_>) -> CodecResult<GuardSeg> {
    match r.u8()? {
        0 => Ok(GuardSeg::Field(r.string()?)),
        1 => Ok(GuardSeg::Index),
        b => Err(CodecError(format!("invalid GuardSeg tag {b}"))),
    }
}

fn w_use(w: &mut Writer, u: Use) {
    w.u8(match u {
        Use::Never => 0,
        Use::Once => 1,
        Use::Many => 2,
    });
}

fn r_use(r: &mut Reader<'_>) -> CodecResult<Use> {
    match r.u8()? {
        0 => Ok(Use::Never),
        1 => Ok(Use::Once),
        2 => Ok(Use::Many),
        b => Err(CodecError(format!("invalid Use tag {b}"))),
    }
}

fn w_rib(w: &mut Writer, rib: &Rib) {
    match rib.kind {
        RibKind::Module(a) => {
            w.u8(0);
            w.adt_id(a);
        }
        RibKind::Import => w.u8(1),
        RibKind::Block => w.u8(2),
        RibKind::Script => w.u8(3),
        RibKind::Function => w.u8(4),
        RibKind::Closure(n) => {
            w.u8(5);
            w_node(w, n);
        }
        RibKind::Impl(a) => {
            w.u8(6);
            w.adt_id(a);
        }
    }
    w_fxhashmap(w, &rib.table, |w, k| w.str(k), |w, &d| w_dec(w, d));
    w_fxhashmap(
        w,
        &rib.history,
        |w, k| w.str(k),
        |w, vs| {
            w.slice(vs, |w, (l, d)| {
                w.location(*l);
                w_dec(w, *d);
            })
        },
    );
    w_fxhashmap(w, &rib.script_at, |w, k| w.str(k), |w, &l| w.location(l));
    w_fxhashmap(
        w,
        &rib.import_at,
        |w, k| w.str(k),
        |w, vs| {
            w.slice(vs, |w, (origin, d)| {
                w.opt(origin, |w, o| {
                    w.u64(o.file as u64);
                    w.str(&o.region);
                    w.u64(o.order.0 as u64);
                    w.u64(o.order.1 as u64);
                });
                w_dec(w, *d);
            })
        },
    );
}

fn r_rib(r: &mut Reader<'_>) -> CodecResult<Rib> {
    let kind = match r.u8()? {
        0 => RibKind::Module(r.adt_id()?),
        1 => RibKind::Import,
        2 => RibKind::Block,
        3 => RibKind::Script,
        4 => RibKind::Function,
        5 => RibKind::Closure(r_node(r)?),
        6 => RibKind::Impl(r.adt_id()?),
        b => return Err(CodecError(format!("invalid RibKind tag {b}"))),
    };
    let table = r_fxhashmap(r, |r| r.string(), r_dec)?;
    let history = r_fxhashmap(
        r,
        |r| r.string(),
        |r| r.vec(|r| Ok((r.location()?, r_dec(r)?))),
    )?;
    let script_at = r_fxhashmap(r, |r| r.string(), |r| r.location())?;
    let import_at = r_fxhashmap(
        r,
        |r| r.string(),
        |r| {
            r.vec(|r| {
                let origin = r.opt(|r| {
                    Ok(crate::components::Origin {
                        file: r.u64()? as shared::FileId,
                        region: r.string()?,
                        order: (r.u64()? as usize, r.u64()? as usize),
                    })
                })?;
                let d = r_dec(r)?;
                Ok((origin, d))
            })
        },
    )?;
    Ok(Rib {
        table,
        history,
        script_at,
        import_at,
        kind,
    })
}

fn w_ribs(w: &mut Writer, ribs: &Ribs) {
    w.slice(&ribs.inner, w_rib);
}

fn r_ribs(r: &mut Reader<'_>) -> CodecResult<Ribs> {
    Ok(Ribs {
        inner: r.vec(r_rib)?,
    })
}

fn w_lazy_std_compact(w: &mut Writer, idx: &LazyStdIndex) {
    w_fxhashmap(
        w,
        &idx.adt_implicit_methods,
        |w, &a| w.adt_id(a),
        |w, ds| w.slice(ds, |w, &d| w_dec(w, d)),
    );
    w_fxhashmap(
        w,
        &idx.pact_methods,
        |w, (p, n)| {
            w.pact_id(*p);
            w.str(n);
        },
        |w, ds| w.slice(ds, |w, &d| w_dec(w, d)),
    );
    w_fxhashmap(
        w,
        &idx.member_dec_to_pact,
        |w, &d| w_dec(w, d),
        |w, (p, n)| {
            w.pact_id(*p);
            w.str(n);
        },
    );
    w.usize(idx.base_op_decs_len);
    w.usize(idx.base_multi_calls_len);
    w.usize(idx.base_pact_ops_len);
}

fn r_lazy_std_compact(r: &mut Reader<'_>) -> CodecResult<LazyStdIndex> {
    let adt_implicit_methods = r_fxhashmap(r, |r| r.adt_id(), |r| r.vec(r_dec))?;
    let pact_methods = r_fxhashmap(r, |r| Ok((r.pact_id()?, r.string()?)), |r| r.vec(r_dec))?;
    let member_dec_to_pact = r_fxhashmap(r, r_dec, |r| Ok((r.pact_id()?, r.string()?)))?;
    let base_op_decs_len = r.usize()?;
    let base_multi_calls_len = r.usize()?;
    let base_pact_ops_len = r.usize()?;
    Ok(LazyStdIndex {
        file_ribs: FxHashMap::default(),
        entries: FxHashMap::default(),
        item_ids: FxHashSet::default(),
        stub_sources: Vec::new(),
        adt_implicit_methods,
        pact_methods,
        member_dec_to_pact,
        arb_methods: Vec::new(),
        // `node_decs` base entries are omitted on the fast image path, so user
        // entries start at index 0.
        base_node_decs_len: 0,
        base_op_decs_len,
        base_multi_calls_len,
        base_pact_ops_len,
        eager_std_refs: Vec::new(),
        eager_body_deps: FxHashMap::default(),
        eager_pact_ops: Vec::new(),
        eager_std_bodies: FxHashSet::default(),
    })
}

fn w_op_dispatch(w: &mut Writer, op: &OpDispatch) {
    w_dec(w, op.dec);
    w.bool(op.swap);
}

fn r_op_dispatch(r: &mut Reader<'_>) -> CodecResult<OpDispatch> {
    Ok(OpDispatch {
        dec: r_dec(r)?,
        swap: r.bool()?,
    })
}

fn w_propagation(w: &mut Writer, p: &Propagation) {
    match p {
        Propagation::ReturnNull => w.u8(0),
        Propagation::Reraise => w.u8(1),
        Propagation::RaiseNull(s) => {
            w.u8(2);
            w.str(s);
        }
    }
}

fn r_propagation(r: &mut Reader<'_>) -> CodecResult<Propagation> {
    match r.u8()? {
        0 => Ok(Propagation::ReturnNull),
        1 => Ok(Propagation::Reraise),
        2 => Ok(Propagation::RaiseNull(r.string()?)),
        b => Err(CodecError(format!("invalid Propagation tag {b}"))),
    }
}

fn w_pact_op(w: &mut Writer, op: &PactOp) {
    w.slice(&op.pids, |w, &p| w.pact_id(p));
    w.str(&op.method);
    w.bool(op.swap);
}

fn r_pact_op(r: &mut Reader<'_>) -> CodecResult<PactOp> {
    Ok(PactOp {
        pids: r.vec(|r| r.pact_id())?,
        method: r.string()?,
        swap: r.bool()?,
    })
}

fn w_resolved_use(w: &mut Writer, u: &ResolvedUse) {
    match u {
        ResolvedUse::Named(pairs) => {
            w.u8(0);
            w.slice(pairs, |w, (n, d)| {
                w.str(n);
                w_dec(w, *d);
            });
        }
        ResolvedUse::Glob(a) => {
            w.u8(1);
            w.adt_id(*a);
        }
    }
}

fn r_resolved_use(r: &mut Reader<'_>) -> CodecResult<ResolvedUse> {
    match r.u8()? {
        0 => Ok(ResolvedUse::Named(
            r.vec(|r| Ok((r.string()?, r_dec(r)?)))?,
        )),
        1 => Ok(ResolvedUse::Glob(r.adt_id()?)),
        b => Err(CodecError(format!("invalid ResolvedUse tag {b}"))),
    }
}

fn track_max_node(max: &mut u64, id: NodeId) {
    if id.index() > *max {
        *max = id.index();
    }
}

/// Encode a canonical `Prepared` state produced by `Prepared::new` into a
/// target-independent `LINASI01` byte image.
pub fn encode_prepared(
    prepared: &Prepared,
    build_fingerprint: u64,
    features_mask: u64,
) -> Result<Vec<u8>, String> {
    // Some eagerly lowered functions call deferred helpers (for instance
    // zset::tally_table reaches Tally::items). Even an empty program resolves
    // those helpers' local declarations. Freeze that work into the image.
    let mut eager;
    let solver = if prepared.solver_ref().lazy_std.eager_std_refs.is_empty() {
        prepared.solver_ref()
    } else {
        let loaded = prepared.solve([]);
        if !loaded.errors.is_empty() || !loaded.warnings.is_empty() {
            return Err(format!("stdlib image preparation: {:?} {:?}", loaded.errors, loaded.warnings));
        }
        eager = loaded.solver;
        eager.freeze_checkpoint();
        eager.lazy_std.base_op_decs_len = eager.op_decs.len();
        eager.lazy_std.base_multi_calls_len = eager.multi_calls.len();
        eager.lazy_std.base_pact_ops_len = eager.pact_ops.len();
        &eager
    };
    // Guard against any unsupported populated solver tables so we never drop state silently.
    let mut blockers = Vec::new();
    macro_rules! check_empty {
        ($field:expr, $name:expr) => {
            if !$field.is_empty() {
                blockers.push(format!("{} ({})", $name, $field.len()));
            }
        };
    }
    check_empty!(solver.pow_to_floats, "pow_to_floats");
    check_empty!(solver.self_place_mints, "self_place_mints");
    check_empty!(solver.flip_args, "flip_args");
    check_empty!(solver.computed_consts, "computed_consts");
    // Note: `const_items` holds shipped non-native functions; any user `const`
    // that reaches a non-native shipped dec triggers `needs_shipped_asts` ->
    // canonical fallback.
    check_empty!(solver.multis, "multis");
    check_empty!(solver.type_aliases, "type_aliases");
    check_empty!(solver.pending_bounds, "pending_bounds");
    check_empty!(solver.pending_defaults, "pending_defaults");
    check_empty!(solver.pending_pact_requires, "pending_pact_requires");
    check_empty!(solver.pending_vias, "pending_vias");
    check_empty!(solver.bound_obligations, "bound_obligations");
    check_empty!(solver.warnings, "warnings");
    check_empty!(solver.place_sources, "place_sources");
    check_empty!(solver.binding_borrow_cells, "binding_borrow_cells");
    check_empty!(solver.expected_closures, "expected_closures");
    check_empty!(solver.group_schemas, "group_schemas");
    check_empty!(solver.group_decs, "group_decs");
    check_empty!(solver.fn_writes_asks, "fn_writes_asks");
    check_empty!(solver.producer_roots, "producer_roots");
    check_empty!(solver.deferred_inout, "deferred_inout");
    check_empty!(solver.alias_uses, "alias_uses");
    check_empty!(solver.probe_log, "probe_log");
    if !blockers.is_empty() {
        return Err(format!("non-empty unsupported tables: {}", blockers.join(", ")));
    }

    // Track the highest NodeId referenced anywhere in the image.
    let mut max_node_id: u64 = 0;
    for (n, _) in solver.node_to_vid.iter() {
        track_max_node(&mut max_node_id, *n);
    }
    for n in solver.node_decs.keys() {
        track_max_node(&mut max_node_id, *n);
    }
    for n in solver.lazy_std.item_ids.iter() {
        track_max_node(&mut max_node_id, *n);
    }
    for n in solver.resolved_uses.keys() {
        track_max_node(&mut max_node_id, *n);
    }
    for n in solver.op_decs.keys() {
        track_max_node(&mut max_node_id, *n);
    }
    for n in solver.propagates.keys() {
        track_max_node(&mut max_node_id, *n);
    }
    for n in solver.pact_ops.keys() {
        track_max_node(&mut max_node_id, *n);
    }
    for (_, adt) in solver.adts.iter() {
        for (_, pid) in &adt.type_params {
            let v = u32::from(*pid) as u64;
            if v > max_node_id {
                max_node_id = v;
            }
        }
    }
    for pid in solver.param_bounds.keys() {
        let v = u32::from(*pid) as u64;
        if v > max_node_id {
            max_node_id = v;
        }
    }
    for pid in solver.assoc_params.keys() {
        let v = u32::from(*pid) as u64;
        if v > max_node_id {
            max_node_id = v;
        }
    }

    // Rewritten expressions can contain fresh nodes absent from node_to_vid.
    let mut extra = Writer::new();
    full::write(&mut extra, solver, &mut max_node_id)?;
    let mut w = Writer::with_capacity(256 * 1024);
    w.u64(max_node_id);
    // Record canonical `NativeId` count so `callable_only` runtime installs
    // can validate exact slot parity without hashing 790 `ApiEntry` structs.
    let max_native_count = solver
        .dec_to_native
        .values()
        .map(|b| b.id.index() + 1)
        .max()
        .unwrap_or(0);
    w.usize(max_native_count);

    // Sources verification manifest
    let shipped = prepared.shipped_ref();
    let inputs: Vec<ArtifactInput> = shipped
        .iter()
        .map(|(name, text)| ArtifactInput {
            name: name.clone(),
            len: text.len() as u64,
            hash: hash_bytes_128(text.as_bytes()),
        })
        .collect();
    let prelude_hash = hash_bytes_128(parse::PRELUDE_SRC.as_bytes());
    let header = ArtifactHeader {
        kind: ArtifactKind::StdlibImage,
        build_fingerprint,
        features_mask,
        schema_hash: prelude_hash,
        code_hash: [prepared.fingerprint(), IMAGE_LAYOUT],
        inputs,
    };

    // Shadows + uses flag + CustomUnits
    let shadows = prepared.shipped_shadows_ref();
    w.slice(shadows, |w, s| {
        w.bool(s[0]);
        w.bool(s[1]);
        w.bool(s[2]);
    });
    w.bool(prepared.shipped_has_uses());
    prepared.units_ref().encode(&mut w);

    // Core Solver tables
    let mut sec_sizes: Vec<(&'static str, usize)> = Vec::new();
    let mut mark_at = w.len();
    let mut mark = |name: &'static str, len: usize| {
        sec_sizes.push((name, len - mark_at));
        mark_at = len;
    };
    mark("header_units", w.len());
    w.u32(solver.decs.len() as u32);
    for (_, dec) in solver.decs.iter() {
        w.str(&dec.name);
        w.location(dec.location);
        w_dec_kind(&mut w, &dec.kind, &dec.name)?;
        w.vid(dec.vid);
        w_vis(&mut w, dec.vis);
        w.adt_id(dec.module);
    }
    mark("decs", w.len());
    w.u32(solver.adts.len() as u32);
    for (_, adt) in solver.adts.iter() {
        w_adt(&mut w, adt);
    }
    mark("adts", w.len());
    w.u32(solver.pacts.len() as u32);
    for (_, pact) in solver.pacts.iter() {
        w.pact(pact);
    }
    w_fxhashset(&mut w, &solver.pact_impls, |w, (p, a)| {
        w.pact_id(*p);
        w.adt_id(*a);
    });
    w_fxhashmap(
        &mut w,
        &solver.pact_members,
        |w, (p, n)| {
            w.pact_id(*p);
            w.str(n);
        },
        |w, &d| w_dec(w, d),
    );
    w_fxhashmap(&mut w, &solver.built_in_holes, |w, &n| w_node(w, n), |w, &a| w.adt_id(a));
    mark("pacts", w.len());

    // Checkpoints: vids, pruned sparse subs (ONLY `Vid`s transitively reachable
    // from stdlib declarations, ADTs, pacts, native sigs, and hints — skipping
    // thousands of dead internal expression vids from solved stdlib bodies!).
    w.usize(solver.vid_len());
    let subs_base = solver.subs_base();
    let mut live_vids: FxHashSet<usize> = FxHashSet::default();
    let mut vid_queue: Vec<usize> = Vec::new();
    let mark_vid = |idx: usize, seen: &mut FxHashSet<usize>, q: &mut Vec<usize>| {
        if idx < subs_base.len() && seen.insert(idx) {
            q.push(idx);
        }
    };
    fn walk_ty_vids(ty: &shared::Ty, limit: usize, seen: &mut FxHashSet<usize>, q: &mut Vec<usize>) {
        use shared::Ty;
        match ty {
            Ty::Vid(v) => {
                let idx = v.index();
                if idx < limit && seen.insert(idx) {
                    q.push(idx);
                }
            }
            Ty::Array(a, _) | Ty::Option(a) | Ty::Result(a) | Ty::Graded(a, _) => {
                walk_ty_vids(a, limit, seen, q);
            }
            Ty::Dict(k, v) => {
                walk_ty_vids(k, limit, seen, q);
                walk_ty_vids(v, limit, seen, q);
            }
            Ty::Tuple(ts) | Ty::Union(ts) | Ty::Adt(_, ts) | Ty::Identity(_, ts) | Ty::Alias(_, ts) => {
                for t in ts {
                    walk_ty_vids(t, limit, seen, q);
                }
            }
            Ty::App(h, args) => {
                walk_ty_vids(h, limit, seen, q);
                for a in args {
                    walk_ty_vids(a, limit, seen, q);
                }
            }
            Ty::Fn(h) => {
                for p in &h.parameters {
                    walk_ty_vids(&p.ty, limit, seen, q);
                }
                walk_ty_vids(&h.return_ty, limit, seen, q);
            }
            _ => {}
        }
    }
    let limit = subs_base.len();
    for (_, dec) in solver.decs.iter() {
        mark_vid(dec.vid.index(), &mut live_vids, &mut vid_queue);
    }
    for (_, adt) in solver.adts.iter() {
        for v in adt.variants.values() {
            match v {
                Variant::Tuple(tv) => {
                    for m in &tv.members {
                        walk_ty_vids(m, limit, &mut live_vids, &mut vid_queue);
                    }
                }
                Variant::Struct(sv) => {
                    for f in sv.fields.values() {
                        walk_ty_vids(&f.ty, limit, &mut live_vids, &mut vid_queue);
                    }
                }
            }
        }
        for f in adt.impls.values() {
            walk_ty_vids(&f.ty, limit, &mut live_vids, &mut vid_queue);
        }
        for fs in adt.native_overloads.values() {
            for f in fs {
                walk_ty_vids(&f.ty, limit, &mut live_vids, &mut vid_queue);
            }
        }
        for fs in adt.overloads.values() {
            for f in fs {
                walk_ty_vids(&f.ty, limit, &mut live_vids, &mut vid_queue);
            }
        }
    }
    for (_, pact) in solver.pacts.iter() {
        for (h, assoc) in pact.functions.values() {
            for p in &h.parameters {
                walk_ty_vids(&p.ty, limit, &mut live_vids, &mut vid_queue);
            }
            walk_ty_vids(&h.return_ty, limit, &mut live_vids, &mut vid_queue);
            if let Some(a) = assoc {
                walk_ty_vids(a, limit, &mut live_vids, &mut vid_queue);
            }
        }
        for t in pact.constants.values() {
            walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
        }
    }
    for nb in solver.dec_to_native.values() {
        for p in nb.sig.params.iter().flatten() {
            walk_ty_vids(p, limit, &mut live_vids, &mut vid_queue);
        }
        if let Some(r) = &nb.sig.return_ty {
            walk_ty_vids(r, limit, &mut live_vids, &mut vid_queue);
        }
        if let Some(rv) = &nb.sig.recv {
            walk_ty_vids(rv, limit, &mut live_vids, &mut vid_queue);
        }
    }
    for ps in solver.pact_params.values() {
        for pp in ps {
            if let Some(d) = &pp.default {
                walk_ty_vids(d, limit, &mut live_vids, &mut vid_queue);
            }
        }
    }
    for (_, args) in solver.inst_of.values() {
        for a in args {
            walk_ty_vids(a, limit, &mut live_vids, &mut vid_queue);
        }
    }
    for vs in solver.bound_assoc.values() {
        for (_, t) in vs {
            walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
        }
    }
    for vs in solver.require_assoc.values() {
        for (_, t) in vs {
            walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
        }
    }
    for t in solver.assoc_bindings.values() {
        walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
    }
    for t in solver.impl_shapes.values() {
        walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
    }
    for t in solver.constructor_hints.values() {
        walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
    }
    for t in solver.record_hints.values() {
        walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
    }
    for t in solver.pat_type_tests.values() {
        walk_ty_vids(t, limit, &mut live_vids, &mut vid_queue);
    }
    for frame in solver.frame_schemas.values().chain(solver.frame_decs.values()) {
        for ty in frame.cols.values().filter_map(|c| c.ty.as_ref()) {
            walk_ty_vids(ty, limit, &mut live_vids, &mut vid_queue);
        }
    }
    for narrow in solver.is_narrows.values() {
        walk_ty_vids(&narrow.positive, limit, &mut live_vids, &mut vid_queue);
        walk_ty_vids(&narrow.negative, limit, &mut live_vids, &mut vid_queue);
    }
    while let Some(idx) = vid_queue.pop() {
        if let Some(ty) = &subs_base[idx] {
            walk_ty_vids(ty, limit, &mut live_vids, &mut vid_queue);
        }
    }
    let mut populated_subs: Vec<(u32, &shared::Ty)> = live_vids
        .into_iter()
        .filter_map(|i| subs_base[i].as_ref().map(|t| (i as u32, t)))
        .collect();
    populated_subs.sort_unstable_by_key(|(i, _)| *i);
    w.usize(subs_base.len());
    w.slice(&populated_subs, |w, (i, t)| {
        w.u32(*i);
        w.ty(t);
    });
    mark("subs_pruned", w.len());

    // Node/op/call lookup tables
    // Base `node_decs` holds only shipped-AST node ids; image solves keep
    // `node_decs` strictly user-only (offset 0).
    mark("node_decs_omitted", w.len());
    w_fxhashset(&mut w, &solver.raw_places, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.synth_removal, |w, &n| w_node(w, n));
    w_fxindexmap(&mut w, &solver.op_decs, |w, &n| w_node(w, n), w_op_dispatch);
    w_fxindexmap(&mut w, &solver.propagates, |w, &n| w_node(w, n), w_propagation);
    w_fxindexmap(&mut w, &solver.pact_ops, |w, &n| w_node(w, n), w_pact_op);

    // Params, pacts, assoc, vias
    w_fxhashmap(
        &mut w,
        &solver.param_bounds,
        |w, &p| w.param_id(p),
        |w, ps| w.slice(ps, |w, &pid| w.pact_id(pid)),
    );
    w_fxhashmap(
        &mut w,
        &solver.impl_param_of,
        |w, &p| w.param_id(p),
        |w, &(a, i, ap)| {
            w.adt_id(a);
            w.usize(i);
            w.param_id(ap);
        },
    );
    w_fxhashmap(
        &mut w,
        &solver.impl_param_overrides,
        |w, &a| w.param_id(a),
        |w, &b| w.param_id(b),
    );
    w_fxhashset(&mut w, &solver.impl_generic_params, |w, &p| w.param_id(p));
    w_fxhashmap(&mut w, &solver.param_arities, |w, &p| w.param_id(p), |w, &n| w.usize(n));
    w_fxhashmap(
        &mut w,
        &solver.pact_groups,
        |w, (p, s)| {
            w.pact_id(*p);
            w.str(s);
        },
        |w, vs| w.slice(vs, |w, s| w.str(s)),
    );
    w_fxhashmap(
        &mut w,
        &solver.impl_member,
        |w, &d| w_dec(w, d),
        |w, ds| w.slice(ds, |w, &x| w_dec(w, x)),
    );
    w_fxhashmap(
        &mut w,
        &solver.pact_params,
        |w, &p| w.pact_id(p),
        |w, ps| {
            w.slice(ps, |w, pp| {
                w.str(&pp.name);
                w.param_id(pp.stand_in);
                w.opt(&pp.default, |w, t| w.ty(t));
            })
        },
    );
    w_fxhashmap(
        &mut w,
        &solver.pact_insts,
        |w, (p, ks)| {
            w.pact_id(*p);
            w.slice(ks, w_ty_key);
        },
        |w, &id| w.pact_id(id),
    );
    w_fxhashset(&mut w, &solver.caret_pows, |w, &n| w_node(w, n));
    w_fxhashmap(
        &mut w,
        &solver.inst_alias,
        |w, &(a, b)| {
            w.pact_id(a);
            w.adt_id(b);
        },
        |w, &c| w.pact_id(c),
    );
    w_fxhashmap(
        &mut w,
        &solver.inst_of,
        |w, &p| w.pact_id(p),
        |w, (base, args)| {
            w.pact_id(*base);
            w.slice(args, |w, t| w.ty(t));
        },
    );
    w_fxhashmap(
        &mut w,
        &solver.bound_assoc,
        |w, &(pr, pc)| {
            w.param_id(pr);
            w.pact_id(pc);
        },
        |w, vs| {
            w.slice(vs, |w, (s, t)| {
                w.str(s);
                w.ty(t);
            })
        },
    );
    w_fxhashmap(
        &mut w,
        &solver.require_assoc,
        |w, &(a, b)| {
            w.pact_id(a);
            w.pact_id(b);
        },
        |w, vs| {
            w.slice(vs, |w, (s, t)| {
                w.str(s);
                w.ty(t);
            })
        },
    );
    w.slice(&solver.pending_required, |w, &(a, p, l)| {
        w.adt_id(a);
        w.pact_id(p);
        w.location(l);
    });
    w_fxhashset(&mut w, &solver.via_covered, |w, (a, p, s)| {
        w.adt_id(*a);
        w.pact_id(*p);
        w.str(s);
    });

    // Name links
    w_fxhashmap(&mut w, &solver.name_links, |w, (sc, k)| {
        w_link_scope(w, sc);
        w.str(k);
    }, w_name_alias);
    w_fxhashmap(&mut w, &solver.dec_glyphs, |w, &d| w_dec(w, d), |w, s| w.str(s));
    w_fxhashmap(
        &mut w,
        &solver.dec_aliases,
        |w, &d| w_dec(w, d),
        |w, vs| w.slice(vs, |w, s| w.str(s)),
    );

    // Closures, borrows, assoc
    w_fxindexmap(
        &mut w,
        &solver.closure_captures,
        |w, &n| w_node(w, n),
        |w, set| {
            w.u32(set.len() as u32);
            for &d in set {
                w_dec(w, d);
            }
        },
    );
    w_fxhashset(&mut w, &solver.run_once_closures, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.assigned_locals, |w, &d| w_dec(w, d));
    w_fxhashset(&mut w, &solver.lent_locals, |w, &d| w_dec(w, d));
    w_fxhashset(&mut w, &solver.plain_default_calls, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.for_ranges, |w, &n| w_node(w, n));
    w_fxhashmap(
        &mut w,
        &solver.assoc_params,
        |w, &p| w.param_id(p),
        |w, (pc, s)| {
            w.pact_id(*pc);
            w.str(s);
        },
    );
    w_fxhashmap(
        &mut w,
        &solver.assoc_bindings,
        |w, (p, a, s)| {
            w.pact_id(*p);
            w.adt_id(*a);
            w.str(s);
        },
        |w, t| w.ty(t),
    );
    w_fxhashmap(
        &mut w,
        &solver.assoc_of_param,
        |w, &(a, b)| {
            w.param_id(a);
            w.param_id(b);
        },
        |w, &c| w.param_id(c),
    );
    w_fxhashmap(
        &mut w,
        &solver.assoc_owner,
        |w, &a| w.param_id(a),
        |w, &(b, c)| {
            w.param_id(b);
            w.param_id(c);
        },
    );
    w_fxhashset(&mut w, &solver.member_params, |w, &p| w.param_id(p));
    w_fxhashmap(
        &mut w,
        &solver.impl_shapes,
        |w, &(p, a)| {
            w.pact_id(p);
            w.adt_id(a);
        },
        |w, t| w.ty(t),
    );
    w_fxhashmap(
        &mut w,
        &solver.pact_assoc,
        |w, &p| w.pact_id(p),
        |w, vs| w.slice(vs, |w, s| w.str(s)),
    );
    w_fxhashmap(&mut w, &solver.member_pact, |w, &d| w_dec(w, d), |w, &p| w.pact_id(p));
    w_fxhashmap(
        &mut w,
        &solver.ambiguous_members,
        |w, (a, s)| {
            w.adt_id(*a);
            w.str(s);
        },
        |w, ps| w.slice(ps, |w, &p| w.pact_id(p)),
    );
    w_fxhashset(&mut w, &solver.inout_params, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.inout_decs, |w, &d| w_dec(w, d));
    w_fxhashset(&mut w, &solver.inout_calls, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.allowed_borrows, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.implicit_self_borrows, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.kept_borrows, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.element_borrows, |w, &n| w_node(w, n));
    w_fxindexmap(
        &mut w,
        &solver.binding_borrows,
        |w, &n| w_node(w, n),
        |w, &(a, b)| {
            w_dec(w, a);
            w_dec(w, b);
        },
    );
    w_fxindexmap(
        &mut w,
        &solver.inout_writebacks,
        |w, &n| w_node(w, n),
        |w, vs| {
            w.slice(vs, |w, &(a, b)| {
                w_dec(w, a);
                w_dec(w, b);
            })
        },
    );

    // Library + module tables + native bindings (without raw pointers!)
    w_fxhashmap(&mut w, &solver.library, |w, s| w.str(s), |w, &a| w.adt_id(a));
    w_fxindexmap(&mut w, &solver.root_modules, |w, s| w.str(s), |w, &a| w.adt_id(a));
    w_fxindexmap(
        &mut w,
        &solver.module_items,
        |w, &a| w.adt_id(a),
        |w, m| w_fxindexmap(w, m, |w, s| w.str(s), |w, &d| w_dec(w, d)),
    );
    // Omit `doc` strings from the fast image; reflection (`std::meta`, `sig!`,
    // `fns!`, `graph!`, ...) triggers canonical `Prepared::new` fallback.
    w_fxhashmap(
        &mut w,
        &solver.dec_to_native,
        |w, &d| w_dec(w, d),
        |w, nb| {
            w_native(w, nb.id);
            w_native_sig(w, &nb.sig);
            w.bool(nb.takes_self);
            w.bool(nb.mutates_recv);
        },
    );
    mark("dec_to_native", w.len());

    // Units, dims, atoms, grades, contracts
    w_fxhashmap(&mut w, &solver.ast_quantities, |w, &n| w_node(w, n), |w, &d| w.dim(d));
    w_fxhashset(&mut w, &solver.exact_literals, |w, &n| w_node(w, n));
    w_fxhashmap(&mut w, &solver.region_blocks, |w, &n| w_node(w, n), |w, s| w.str(s));
    w_fxhashmap(&mut w, &solver.ast_quantity_units, |w, &n| w_node(w, n), |w, s| w.str(s));
    w_fxhashmap(
        &mut w,
        &solver.unit_consts,
        |w, s| w.str(s),
        |w, &(d, dim)| {
            w_dec(w, d);
            w.dim(dim);
        },
    );
    w.slice(&solver.const_dims, |w, &(d, dim)| {
        w_dec(w, d);
        w.dim(dim);
    });
    w_fxindexmap(&mut w, &solver.node_dims, |w, &n| w_node(w, n), |w, &d| w.dim(d));
    w_fxindexmap(&mut w, &solver.want_dims, |w, &n| w_node(w, n), |w, &d| w.dim(d));
    w_fxindexmap(&mut w, &solver.print_dims, |w, &l| w.location(l), |w, &d| w.dim(d));
    w_fxindexmap(&mut w, &solver.echo_units, |w, &l| w.location(l), |w, s| w.shown(s));
    w_fxindexmap(&mut w, &solver.print_shapes, |w, &l| w.location(l), |w, s| w.shape(s));
    w_fxhashmap(&mut w, &solver.hole_shapes, |w, &n| w_node(w, n), |w, s| w.shape(s));
    w_fxindexmap(&mut w, &solver.shown_units, |w, &d| w.dim(d), |w, s| w.shown(s));
    w_fxhashmap(&mut w, &solver.check_units, |w, &n| w_node(w, n), |w, s| w.shown(s));
    w_fxhashmap(&mut w, &solver.check_texts, |w, &n| w_node(w, n), |w, s| w.str(s));
    w_fxhashmap(&mut w, &solver.dec_scales, |w, &n| w_node(w, n), |w, &f| w.f64(f));
    w_fxhashset(&mut w, &solver.sign_negs, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.index_from_end, |w, &n| w_node(w, n));
    w.opt(&solver.atoms.adt, |w, &a| w.adt_id(a));
    w_fxindexmap(&mut w, &solver.atoms.layouts, |w, &n| w_node(w, n), |w, &a| w.adt_id(a));
    w_fxhashmap(
        &mut w,
        &solver.atoms.shapes,
        |w, s| w.str(s),
        |w, (sh, l, relied)| {
            match sh {
                AtomShape::Unit => w.u8(0),
                AtomShape::Tuple(n) => {
                    w.u8(1);
                    w.usize(*n);
                }
                AtomShape::Struct(fs) => {
                    w.u8(2);
                    w.slice(fs, |w, s| w.str(s));
                }
            }
            w.location(*l);
            w.bool(*relied);
        },
    );
    w_fxindexmap(&mut w, &solver.atoms.made, |w, s| w.str(s), |w, &l| w.location(l));
    w.slice(&solver.atoms.arms, |w, (s, l)| {
        w.str(s);
        w.location(*l);
    });
    w_fxhashset(&mut w, &solver.atoms.matches, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.int_as_float, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.widened, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.dec_literals, |w, &n| w_node(w, n));
    w_fxhashmap(&mut w, &solver.dec_texts, |w, &n| w_node(w, n), |w, s| w.str(s));
    w_fxhashmap(
        &mut w,
        &solver.ctor_slots,
        |w, &n| w_node(w, n),
        |w, vs| w.slice(vs, |w, &i| w.usize(i)),
    );
    w_fxhashmap(
        &mut w,
        &solver.ctor_names,
        |w, &n| w_node(w, n),
        |w, vs| w.slice(vs, |w, s| w.str(s)),
    );
    w_fxhashmap(
        &mut w,
        &solver.union_field_accesses,
        |w, &n| w_node(w, n),
        |w, vs| {
            w.slice(vs, |w, &(a, s)| {
                w.adt_id(a);
                w.u32(s);
            })
        },
    );
    w_fxhashmap(&mut w, &solver.union_method_calls, |w, &n| w_node(w, n), w_pact_op);
    w_fxhashmap(
        &mut w,
        &solver.union_inherent_calls,
        |w, &n| w_node(w, n),
        |w, vs| {
            w.slice(vs, |w, &(a, d)| {
                w.adt_id(a);
                w_dec(w, d);
            })
        },
    );
    w.slice(&solver.field_hints, |w, (l, s)| {
        w.location(*l);
        w.str(s);
    });
    w_fxhashmap(
        &mut w,
        &solver.field_dims,
        |w, (a, b)| {
            w.str(a);
            w.str(b);
        },
        |w, &d| w.dim(d),
    );
    w_fxhashmap(
        &mut w,
        &solver.member_units,
        |w, (a, b)| {
            w.str(a);
            w.str(b);
        },
        |w, &d| w.dim(d),
    );
    w_fxhashmap(
        &mut w,
        &solver.member_shapes,
        |w, (a, b)| {
            w.str(a);
            w.str(b);
        },
        |w, s| w.shape(s),
    );
    w_fxhashmap(
        &mut w,
        &solver.member_tags,
        |w, (a, b)| {
            w.adt_id(*a);
            w.str(b);
        },
        |w, tags| {
            w.slice(tags, |w, (t, args)| {
                w.str(t);
                w.slice(args, |w, s| w.str(s));
            })
        },
    );
    w_fxindexmap(
        &mut w,
        &solver.len_checks,
        |w, &n| w_node(w, n),
        |w, vs| w.slice(vs, |w, o| w.opt(o, |w, &x| w.usize(x))),
    );
    w_fxhashmap(&mut w, &solver.ensures_result_decs, |w, &n| w_node(w, n), |w, &d| w_dec(w, d));
    w_fxhashset(&mut w, &solver.discharged_ensures, |w, &n| w_node(w, n));
    w_fxhashset(&mut w, &solver.proved_ops, |w, &n| w_node(w, n));
    w.slice(&solver.proved_traps, |w, t| w.proved_trap(t));
    w_fxindexmap(&mut w, &solver.default_ctors, |w, &n| w_node(w, n), |w, &a| w.adt_id(a));
    w_fxindexmap(&mut w, &solver.multi_calls, |w, &n| w_node(w, n), |w, &d| w_dec(w, d));
    w_fxindexmap(&mut w, &solver.dec_uses, |w, &d| w_dec(w, d), |w, u| {
        w_use(w, u.reads);
        w_use(w, u.writes);
    });
    w_fxindexmap(&mut w, &solver.fn_effects, |w, &d| w_dec(w, d), |w, &f| w.fx(f));
    w_fxhashset(&mut w, &solver.lane_arithmetic, |w, &d| w_dec(w, d));
    w.slice(&solver.page_needs, |w, (s, l, f)| {
        w.str(s);
        w.location(*l);
        w.fx(*f);
    });
    w_fxhashmap(&mut w, &solver.file_regions, |w, &fid| w.usize(fid), |w, s| w.str(s));
    w_fxhashmap(&mut w, &solver.bare_module_uses, |w, s| w.str(s), |w, &a| w.adt_id(a));
    w_fxhashmap(&mut w, &solver.resolved_uses, |w, &n| w_node(w, n), w_resolved_use);
    w_fxhashset(&mut w, &solver.prelude_types, |w, s| w.str(s));
    w_fxhashmap(&mut w, &solver.prelude_adts, |w, s| w.str(s), |w, &a| w.adt_id(a));
    w.usize(solver.declare_floor);
    w_ribs(&mut w, &solver.ribs);
    w_fxhashmap(&mut w, &solver.user_fn_grades, |w, &d| w_dec(w, d), |w, g| {
        w.slice(&g.consumes, |w, &b| w.bool(b));
        w.bool(g.is_method);
        w.bool(g.must_use);
    });
    w_fxhashmap(&mut w, &solver.fn_contracts, |w, &d| w_dec(w, d), |w, c| {
        w.bool(c.never_panics);
        w.bool(c.total);
        w.bool(c.no_alloc);
    });
    w_fxhashmap(&mut w, &solver.fn_writes, |w, &d| w_dec(w, d), |w, ws| {
        w.slice(ws, |w, (pos, segs)| {
            w.u32(*pos);
            w.slice(segs, w_guard_seg);
        })
    });
    w_fxhashmap(&mut w, &solver.is_tests, |w, &n| w_node(w, n), |w, vs| {
        w.slice(vs, |w, &a| w.adt_id(a))
    });
    w_fxhashmap(&mut w, &solver.alias_decs, |w, &d| w_dec(w, d), |w, &a| w.alias_id(a));
    mark("misc_dims_grades", w.len());
    // Compact `lazy_std` reachability metadata only (omitting the 17 full
    // `file_ribs` copies, since reaching any shipped body triggers canonical fallback).
    w_lazy_std_compact(&mut w, &solver.lazy_std);
    mark("lazy_std_compact", w.len());

    // Register param names table (for Display in diagnostics!)
    let mut param_names: Vec<(u32, String)> = Vec::new();
    let mut seen_params = FxHashSet::default();
    let mut push_param = |pid: ParamId, name: &str| {
        let raw = u32::from(pid);
        if seen_params.insert(raw) && !name.is_empty() {
            param_names.push((raw, name.to_string()));
        }
    };
    for (_, adt) in solver.adts.iter() {
        for (name, pid) in &adt.type_params {
            push_param(*pid, name);
        }
    }
    for ps in solver.pact_params.values() {
        for pp in ps {
            push_param(pp.stand_in, &pp.name);
        }
    }
    for (pid, (_, name)) in &solver.assoc_params {
        push_param(*pid, name);
    }
    w.slice(&param_names, |w, (raw, name)| {
        w.u32(*raw);
        w.str(name);
    });

    // Additional tables present after solving stdlib declarations
    // (`field_annotations` omitted: user `const`s trigger canonical fallback;
    // `script_segments` omitted: only used for canonical shipped audit).
    w_fxindexmap(&mut w, &solver.script_effects, |w, s| w.str(s), |w, &f| w.fx(f));
    w_fxhashmap(&mut w, &solver.constructor_hints, |w, &n| w_node(w, n), |w, t| w.ty(t));
    w_fxhashmap(&mut w, &solver.record_hints, |w, &n| w_node(w, n), |w, t| w.ty(t));
    w_fxhashmap(&mut w, &solver.pat_type_tests, |w, &n| w_node(w, n), |w, t| w.ty(t));
    w_fxhashmap(
        &mut w,
        &solver.alias_roots,
        |w, &d| w_dec(w, d),
        |w, rs| {
            w.slice(rs, |w, (rd, segs)| {
                w_dec(w, *rd);
                w.slice(segs, w_guard_seg);
            })
        },
    );

    w.raw(&extra.into_bytes());
    // Match expand_laws' name lookup without parsing the whole library for
    // every user-defined impl. Keep the slow path for all matching pacts.
    let shipped_asts = prepared.ensure_shipped_asts();
    let law_pacts: Vec<_> = shipped_asts.iter().flat_map(|ast| ast.stmts()).filter_map(|stmt| {
        let parse::StmtKind::Item(item) = stmt.kind() else { return None };
        let parse::ItemKind::Pact(pact) = item.kind() else { return None };
        (!pact.laws.is_empty()).then_some(pact.name.lexeme.as_str())
    }).collect();
    w.slice(&law_pacts, |w, name| w.str(name));
    // Precompute immutable StdResolutions so `Resolutions::from` overlays only user items.
    w_std_resolutions(&mut w, solver);
    mark("std_resolutions", w.len());
    if std::env::var_os("LINA_SOLVE_TIMING").is_some() {
        for (name, sz) in sec_sizes {
            eprintln!("STDLIB_IMAGE_SEC {name}: {sz} bytes");
        }
    }

    let payload = w.into_bytes();
    Ok(encode_envelope(&header, &payload))
}

fn w_resolved_decl_kind(w: &mut Writer, k: &ResolvedDeclKind) -> Result<(), String> {
    match k {
        ResolvedDeclKind::TypeAlias => w.u8(0),
        ResolvedDeclKind::Local => w.u8(1),
        ResolvedDeclKind::Global => w.u8(2),
        ResolvedDeclKind::Item {
            defaults,
            native,
            takes_self,
            ..
        } => {
            w.u8(3);
            w.u32(defaults.len() as u32);
            for d in defaults {
                match d {
                    None => w.u8(0),
                    Some(lit) => {
                        w.u8(1);
                        w_parse_lit(w, lit)?;
                    }
                }
            }
            w.opt(native, |w, &n| w_native(w, n));
            w.bool(*takes_self);
        }
        ResolvedDeclKind::Constant(lit) => {
            w.u8(4);
            w_parse_lit(w, lit)?;
        }
        ResolvedDeclKind::Variant { parent, layout } => {
            w.u8(5);
            w.adt_id(*parent);
            w.adt_id(*layout);
        }
        ResolvedDeclKind::Adt(a) => {
            w.u8(6);
            w.adt_id(*a);
        }
        ResolvedDeclKind::Pact(p) => {
            w.u8(7);
            w.pact_id(*p);
        }
    }
    Ok(())
}

fn r_resolved_decl_kind(
    r: &mut Reader<'_>,
    live_src: &FxHashMap<NativeId, api::NativeSrc>,
) -> CodecResult<ResolvedDeclKind> {
    match r.u8()? {
        0 => Ok(ResolvedDeclKind::TypeAlias),
        1 => Ok(ResolvedDeclKind::Local),
        2 => Ok(ResolvedDeclKind::Global),
        3 => {
            let defaults = r.vec(|r| r.opt(r_parse_lit))?;
            let native = r.opt(r_native)?;
            let takes_self = r.bool()?;
            let src = native.and_then(|id| live_src.get(&id).copied());
            Ok(ResolvedDeclKind::Item {
                defaults,
                native,
                takes_self,
                src,
                doc: None,
            })
        }
        4 => Ok(ResolvedDeclKind::Constant(r_parse_lit(r)?)),
        5 => Ok(ResolvedDeclKind::Variant {
            parent: r.adt_id()?,
            layout: r.adt_id()?,
        }),
        6 => Ok(ResolvedDeclKind::Adt(r.adt_id()?)),
        7 => Ok(ResolvedDeclKind::Pact(r.pact_id()?)),
        b => Err(CodecError(format!("invalid ResolvedDeclKind tag {b}"))),
    }
}

fn r_resolved_decl(
    r: &mut Reader<'_>,
    live_src: &FxHashMap<NativeId, api::NativeSrc>,
) -> CodecResult<ResolvedDecl> {
    Ok(ResolvedDecl {
        name: r.string()?,
        ty: r.ty()?,
        kind: r_resolved_decl_kind(r, live_src)?,
        vis: r_vis(r)?,
        location: r.location()?,
        module: r.adt_id()?,
        owner: r.opt(|r| r.adt_id())?,
        implements: r.opt(r_dec)?,
    })
}

fn w_std_resolutions(w: &mut Writer, solver: &Solver) {
    let base = crate::resolutions::build_std_resolutions_snapshot(solver);
    w.usize(base.base_decs_len);
    w.usize(base.base_adts_len);
    w.usize(base.base_pacts_len);
    w.usize(base.base_pact_impls_len);
    // Encode `base_decs` as a zero-copy `shared::zc::RawVarlenCol` directly
    // inside the existing `LINAEAV1` payload (no new outer container format).
    let mut row_blobs: Vec<Vec<u8>> = Vec::with_capacity(base.base_decs.len());
    for (_, d) in base.base_decs.iter() {
        let mut rw = Writer::new();
        rw.str(&d.name);
        rw.ty(&d.ty);
        w_resolved_decl_kind(&mut rw, &d.kind).expect("stdlib resolved decl kind encodable");
        w_vis(&mut rw, d.vis);
        rw.location(d.location);
        rw.adt_id(d.module);
        rw.opt(&d.owner, |rw, &a| rw.adt_id(a));
        rw.opt(&d.implements, |rw, &x| w_dec(rw, x));
        row_blobs.push(rw.into_bytes());
    }
    let refs: Vec<&[u8]> = row_blobs.iter().map(Vec::as_slice).collect();
    let col_bytes = shared::zc::RawVarlenCol::encode(&refs);
    w.u32(col_bytes.len().try_into().expect("base_decs_zc exceeds u32"));
    while w.len() % 8 != 0 {
        w.u8(0);
    }
    w.raw(&col_bytes);
    w.u32(base.base_adts.len() as u32);
    for (_, a) in base.base_adts.iter() {
        w.str(&a.name);
        w.adt_id(a.module);
        w.slice(&a.fields, |w, s| w.str(s));
        w.slice(&a.member_tys, |w, t| w.ty(t));
        w.slice(&a.member_tags, |w, tags| {
            w.slice(tags, |w, (t, args)| {
                w.str(t);
                w.slice(args, |w, s| w.str(s));
            })
        });
        w.slice(&a.member_dims, |w, o| w.opt(o, |w, &d| w.dim(d)));
        w.slice(&a.member_shapes, |w, o| w.opt(o, |w, s| w.shape(s)));
        w.slice(&a.type_params, |w, &p| w.param_id(p));
        w.slice(&a.implements, |w, &p| w.pact_id(p));
        w_fxindexmap(w, &a.methods, |w, s| w.str(s), |w, &d| w_dec(w, d));
        w.slice(&a.dispatch_ids, |w, &id| w.adt_id(id));
        w.bool(a.is_value);
    }
    w.u32(base.pact_names.len() as u32);
    for (_, n) in base.pact_names.iter() {
        w.str(n);
    }
    w_fxhashmap(
        w,
        &base.module_paths,
        |w, &a| w.adt_id(a),
        |w, vs| w.slice(vs, |w, s| w.str(s)),
    );
    w.opt(&base.cell_adt, |w, &a| w.adt_id(a));
    w.opt(&base.contract_native, |w, &n| w_native(w, n));
    w.opt(&base.ensures_native, |w, &n| w_native(w, n));
    w.slice(&base.cleanup_reg_decs, |w, &d| w_dec(w, d));
    w.opt(&base.cleanup_mark_native, |w, &n| w_native(w, n));
    w.opt(&base.cleanup_take_native, |w, &n| w_native(w, n));
    w.opt(&base.scatter_add_native, |w, &n| w_native(w, n));
    w.opt(&base.echo_native, |w, &n| w_native(w, n));
    w.opt(&base.in_unit_native, |w, &n| w_native(w, n));
    w.opt(&base.shown_as_native, |w, &n| w_native(w, n));
    w.opt(&base.shown_native, |w, &n| w_native(w, n));
    w.opt(&base.freeze_native, |w, &n| w_native(w, n));
    w.opt(&base.panic_native, |w, &n| w_native(w, n));
}

fn r_std_resolutions(
    r: &mut Reader<'_>,
    solver: &Solver,
    static_payload: Option<&'static [u8]>,
) -> CodecResult<StdResolutions> {
    let mut live_src: FxHashMap<NativeId, api::NativeSrc> = FxHashMap::default();
    for nb in solver.dec_to_native.values() {
        if let Some(src) = nb.src {
            live_src.insert(nb.id, src);
        }
    }
    let base_decs_len = r.usize()?;
    let base_adts_len = r.usize()?;
    let base_pacts_len = r.usize()?;
    let base_pact_impls_len = r.usize()?;
    let col_len = r.u32()? as usize;
    while r.pos() % 8 != 0 {
        let _ = r.u8()?;
    }
    let col_pos = r.pos();
    let col_slice = r.take(col_len)?;
    let (region, base_off): (Arc<dyn shared::zc::ByteRegion>, usize) = match static_payload {
        Some(sp) => (Arc::new(sp), col_pos),
        None => (Arc::new(col_slice.to_vec().into_boxed_slice()), 0),
    };
    let col = shared::zc::RawVarlenCol::validate(region.as_bytes(), base_off, col_len)
        .map_err(|e| CodecError(e.to_string()))?;
    let mut cache_vec = Vec::with_capacity(col.count);
    cache_vec.resize_with(col.count, std::sync::OnceLock::new);
    let base_decs_zc = Some(Arc::new(ZcBaseDecs {
        region,
        col,
        live_src,
        cache: cache_vec.into_boxed_slice(),
        stats: shared::zc::AccessStats::default(),
    }));
    let alen = r.u32()? as usize;
    let mut adts = Vec::with_capacity(alen);
    for _ in 0..alen {
        adts.push(ResolvedAdt {
            name: r.string()?,
            module: r.adt_id()?,
            fields: r.vec(|r| r.string())?,
            member_tys: r.vec(|r| r.ty())?,
            member_tags: r.vec(|r| r.vec(|r| Ok((r.string()?, r.vec(|r| r.string())?))))?,
            member_dims: r.vec(|r| r.opt(|r| r.dim()))?,
            member_shapes: r.vec(|r| r.opt(|r| r.shape()))?,
            type_params: r.vec(|r| r.param_id())?,
            implements: r.vec(|r| r.pact_id())?,
            methods: r_fxindexmap(r, |r| r.string(), r_dec)?,
            dispatch_ids: r.vec(|r| r.adt_id())?,
            is_value: r.bool()?,
        });
    }
    let plen = r.u32()? as usize;
    let mut pact_names = Vec::with_capacity(plen);
    for _ in 0..plen {
        pact_names.push(r.string()?);
    }
    let module_paths = r_fxhashmap(r, |r| r.adt_id(), |r| r.vec(|r| r.string()))?;
    Ok(StdResolutions {
        base_decs_len,
        base_adts_len,
        base_pacts_len,
        base_pact_impls_len,
        base_adts_addr: solver.adts.as_ptr() as usize,
        base_pacts_addr: solver.pacts.as_ptr() as usize,
        base_pact_impls_addr: solver.pact_impls.as_ptr() as usize,
        base_pact_members_addr: solver.pact_members.as_ptr() as usize,
        base_dec_to_native_addr: solver.dec_to_native.as_ptr() as usize,
        base_module_items_addr: solver.module_items.as_ptr() as usize,
        base_root_modules_addr: solver.root_modules.as_ptr() as usize,
        base_decs: IdVec::new(),
        base_decs_zc,
        base_adts: IdVec::from(adts),
        pact_names: IdVec::from(pact_names),
        module_paths,
        cell_adt: r.opt(|r| r.adt_id())?,
        contract_native: r.opt(r_native)?,
        ensures_native: r.opt(r_native)?,
        cleanup_reg_decs: r.vec(r_dec)?,
        cleanup_mark_native: r.opt(r_native)?,
        cleanup_take_native: r.opt(r_native)?,
        scatter_add_native: r.opt(r_native)?,
        echo_native: r.opt(r_native)?,
        in_unit_native: r.opt(r_native)?,
        shown_as_native: r.opt(r_native)?,
        shown_native: r.opt(r_native)?,
        freeze_native: r.opt(r_native)?,
        panic_native: r.opt(r_native)?,
    })
}

/// Validate and decode a `LINAEAV1` image from a `'static` slice (zero copy
/// for the embedded zero-copy `base_decs` table in `.rodata`).
pub fn decode_prepared_static(
    bytes: &'static [u8],
    library: &Library<()>,
    shipped: Vec<(String, String)>,
    expected_build_fingerprint: u64,
    expected_features_mask: u64,
) -> Result<Prepared, String> {
    decode_prepared_inner(
        bytes,
        Some(bytes),
        library,
        shipped,
        expected_build_fingerprint,
        expected_features_mask,
    )
}

/// Validate and decode a `LINAEAV1` image into a ready-to-use `Prepared` state.
/// Returns `Err(reason)` on any version, feature, source, fingerprint, or codec
/// mismatch so the caller can fall back cleanly to canonical `Prepared::new`.
pub fn decode_prepared(
    bytes: &[u8],
    library: &Library<()>,
    shipped: Vec<(String, String)>,
    expected_build_fingerprint: u64,
    expected_features_mask: u64,
) -> Result<Prepared, String> {
    decode_prepared_inner(
        bytes,
        None,
        library,
        shipped,
        expected_build_fingerprint,
        expected_features_mask,
    )
}

fn decode_prepared_inner(
    bytes: &[u8],
    static_bytes: Option<&'static [u8]>,
    library: &Library<()>,
    shipped: Vec<(String, String)>,
    expected_build_fingerprint: u64,
    expected_features_mask: u64,
) -> Result<Prepared, String> {
    let (header, payload) = decode_envelope(bytes).map_err(|e| e.to_string())?;
    let static_payload: Option<&'static [u8]> = static_bytes.and_then(|sb| {
        let base = sb.as_ptr() as usize;
        let p = payload.as_ptr() as usize;
        let off = p.checked_sub(base)?;
        let end = off.checked_add(payload.len())?;
        sb.get(off..end)
    });
    if header.kind != ArtifactKind::StdlibImage {
        return Err(format!("unexpected artifact kind: {}", header.kind.as_str()));
    }
    if header.build_fingerprint != expected_build_fingerprint {
        return Err(format!(
            "build fingerprint mismatch: image={:#x} runtime={expected_build_fingerprint:#x}",
            header.build_fingerprint
        ));
    }
    if header.features_mask != expected_features_mask {
        return Err(format!(
            "feature mask mismatch: image={:#x} runtime={expected_features_mask:#x}",
            header.features_mask
        ));
    }
    let want_prelude = hash_bytes_128(parse::PRELUDE_SRC.as_bytes());
    if header.schema_hash != want_prelude {
        return Err("prelude hash mismatch".into());
    }
    if header.code_hash[1] != IMAGE_LAYOUT {
        return Err("unsupported stdlib image layout".into());
    }
    let lib_fp = header.code_hash[0];
    let mut r = Reader::new(payload);
    let max_node_id = r.u64().map_err(|e| e.to_string())?;
    let img_min_natives = r.usize().map_err(|e| e.to_string())?;
    let want_lib_fp = if library.is_callable_only() {
        if library.native_count() < img_min_natives {
            return Err(format!(
                "callable-only native count too small: runtime={} image_min={img_min_natives}",
                library.native_count()
            ));
        }
        lib_fp
    } else {
        let fp = library.fingerprint();
        if lib_fp != fp {
            return Err(format!(
                "library fingerprint mismatch: image={lib_fp:#x} runtime={fp:#x}"
            ));
        }
        fp
    };

    // Verify every shipped source matches exact (name, len, hash128) in the envelope.
    if header.inputs.len() != shipped.len() {
        return Err(format!(
            "source count mismatch: image={} runtime={}",
            header.inputs.len(),
            shipped.len()
        ));
    }
    let mut expected_inputs: FxHashMap<&str, (u64, [u64; 2])> = FxHashMap::default();
    for inp in &header.inputs {
        expected_inputs.insert(inp.name.as_str(), (inp.len, inp.hash));
    }
    for (name, text) in &shipped {
        let Some(&(img_len, img_hash)) = expected_inputs.get(name.as_str()) else {
            return Err(format!("missing source manifest entry for {name}"));
        };
        let got = hash_bytes_128(text.as_bytes());
        if img_len != text.len() as u64 || img_hash != got {
            return Err(format!("source mismatch for {name}"));
        }
    }

    let shipped_shadows: Vec<[bool; 3]> = r
        .vec(|r| Ok([r.bool()?, r.bool()?, r.bool()?]))
        .map_err(|e| e.to_string())?;
    let shipped_has_uses = r.bool().map_err(|e| e.to_string())?;
    let units = Arc::new(CustomUnits::decode(&mut r).map_err(|e| e.to_string())?);
    let rc_units = std::rc::Rc::new((*units).clone());
    shared::units::install(&rc_units);

    // Core Solver tables
    let mut solver = Solver::new();
    let dec_count = r.u32().map_err(|e| e.to_string())? as usize;
    let mut decs = Vec::with_capacity(dec_count);
    for _ in 0..dec_count {
        decs.push(Dec {
            name: r.string().map_err(|e| e.to_string())?,
            location: r.location().map_err(|e| e.to_string())?,
            kind: r_dec_kind(&mut r).map_err(|e| e.to_string())?,
            vid: r.vid().map_err(|e| e.to_string())?,
            vis: r_vis(&mut r).map_err(|e| e.to_string())?,
            module: r.adt_id().map_err(|e| e.to_string())?,
        });
    }
    solver.decs = IdVec::from(decs);

    let adt_count = r.u32().map_err(|e| e.to_string())? as usize;
    let mut adts = Vec::with_capacity(adt_count);
    for _ in 0..adt_count {
        adts.push(r_adt(&mut r).map_err(|e| e.to_string())?);
    }
    solver.adts = Shared::new(IdVec::from(adts));

    let pact_count = r.u32().map_err(|e| e.to_string())? as usize;
    let mut pacts = Vec::with_capacity(pact_count);
    for _ in 0..pact_count {
        pacts.push(r.pact().map_err(|e| e.to_string())?);
    }
    solver.pacts = Shared::new(IdVec::from(pacts));

    solver.pact_impls = Shared::new(
        r_fxhashset(&mut r, |r| Ok((r.pact_id()?, r.adt_id()?))).map_err(|e| e.to_string())?,
    );
    solver.pact_members = Shared::new(
        r_fxhashmap(&mut r, |r| Ok((r.pact_id()?, r.string()?)), r_dec)
            .map_err(|e| e.to_string())?,
    );
    solver.built_in_holes = r_fxhashmap(&mut r, r_node, |r| r.adt_id()).map_err(|e| e.to_string())?;

    let vids_len = r.usize().map_err(|e| e.to_string())?;
    solver.set_vids_len(vids_len);
    let subs_len = r.usize().map_err(|e| e.to_string())?;
    let mut subs_base: Vec<Option<shared::Ty>> = vec![None; subs_len];
    let pop_count = r.u32().map_err(|e| e.to_string())? as usize;
    for _ in 0..pop_count {
        let idx = r.u32().map_err(|e| e.to_string())? as usize;
        let ty = r.ty().map_err(|e| e.to_string())?;
        if idx < subs_base.len() {
            subs_base[idx] = Some(ty);
        }
    }
    solver.set_subs_base(Arc::new(subs_base));
    solver.raw_places = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.synth_removal = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.op_decs = r_fxindexmap(&mut r, r_node, r_op_dispatch).map_err(|e| e.to_string())?;
    solver.propagates = r_fxindexmap(&mut r, r_node, r_propagation).map_err(|e| e.to_string())?;
    solver.pact_ops = r_fxindexmap(&mut r, r_node, r_pact_op).map_err(|e| e.to_string())?;

    solver.param_bounds = r_fxhashmap(&mut r, |r| r.param_id(), |r| r.vec(|r| r.pact_id()))
        .map_err(|e| e.to_string())?;
    solver.impl_param_of = r_fxhashmap(
        &mut r,
        |r| r.param_id(),
        |r| Ok((r.adt_id()?, r.usize()?, r.param_id()?)),
    )
    .map_err(|e| e.to_string())?;
    solver.impl_param_overrides = r_fxhashmap(&mut r, |r| r.param_id(), |r| r.param_id())
        .map_err(|e| e.to_string())?;
    solver.impl_generic_params = r_fxhashset(&mut r, |r| r.param_id()).map_err(|e| e.to_string())?;
    solver.param_arities = r_fxhashmap(&mut r, |r| r.param_id(), |r| r.usize())
        .map_err(|e| e.to_string())?;
    solver.pact_groups = r_fxhashmap(
        &mut r,
        |r| Ok((r.pact_id()?, r.string()?)),
        |r| r.vec(|r| r.string()),
    )
    .map_err(|e| e.to_string())?;
    solver.impl_member = r_fxhashmap(&mut r, r_dec, |r| r.vec(r_dec)).map_err(|e| e.to_string())?;
    solver.pact_params = r_fxhashmap(
        &mut r,
        |r| r.pact_id(),
        |r| {
            r.vec(|r| {
                Ok(PactParam {
                    name: r.string()?,
                    stand_in: r.param_id()?,
                    default: r.opt(|r| r.ty())?,
                })
            })
        },
    )
    .map_err(|e| e.to_string())?;
    solver.pact_insts = r_fxhashmap(
        &mut r,
        |r| Ok((r.pact_id()?, r.vec(r_ty_key)?)),
        |r| r.pact_id(),
    )
    .map_err(|e| e.to_string())?;
    solver.caret_pows = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.inst_alias = r_fxhashmap(
        &mut r,
        |r| Ok((r.pact_id()?, r.adt_id()?)),
        |r| r.pact_id(),
    )
    .map_err(|e| e.to_string())?;
    solver.inst_of = r_fxhashmap(
        &mut r,
        |r| r.pact_id(),
        |r| Ok((r.pact_id()?, r.vec(|r| r.ty())?)),
    )
    .map_err(|e| e.to_string())?;
    solver.bound_assoc = r_fxhashmap(
        &mut r,
        |r| Ok((r.param_id()?, r.pact_id()?)),
        |r| r.vec(|r| Ok((r.string()?, r.ty()?))),
    )
    .map_err(|e| e.to_string())?;
    solver.require_assoc = r_fxhashmap(
        &mut r,
        |r| Ok((r.pact_id()?, r.pact_id()?)),
        |r| r.vec(|r| Ok((r.string()?, r.ty()?))),
    )
    .map_err(|e| e.to_string())?;
    solver.pending_required = r
        .vec(|r| Ok((r.adt_id()?, r.pact_id()?, r.location()?)))
        .map_err(|e| e.to_string())?;
    solver.via_covered = r_fxhashset(&mut r, |r| Ok((r.adt_id()?, r.pact_id()?, r.string()?)))
        .map_err(|e| e.to_string())?;

    solver.name_links = r_fxhashmap(
        &mut r,
        |r| Ok((r_link_scope(r)?, r.string()?)),
        r_name_alias,
    )
    .map_err(|e| e.to_string())?;
    solver.dec_glyphs = r_fxhashmap(&mut r, r_dec, |r| r.string()).map_err(|e| e.to_string())?;
    solver.dec_aliases =
        r_fxhashmap(&mut r, r_dec, |r| r.vec(|r| r.string())).map_err(|e| e.to_string())?;

    solver.closure_captures = r_fxindexmap(
        &mut r,
        r_node,
        |r| {
            let n = r.u32()? as usize;
            let mut s = FxIndexSet::default();
            s.reserve(n.min(r.remaining() + 1));
            for _ in 0..n {
                s.insert(r_dec(r)?);
            }
            Ok(s)
        },
    )
    .map_err(|e| e.to_string())?;
    solver.run_once_closures = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.assigned_locals = r_fxhashset(&mut r, r_dec).map_err(|e| e.to_string())?;
    solver.lent_locals = r_fxhashset(&mut r, r_dec).map_err(|e| e.to_string())?;
    solver.plain_default_calls = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.for_ranges = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.assoc_params = r_fxhashmap(
        &mut r,
        |r| r.param_id(),
        |r| Ok((r.pact_id()?, r.string()?)),
    )
    .map_err(|e| e.to_string())?;
    solver.assoc_bindings = r_fxhashmap(
        &mut r,
        |r| Ok((r.pact_id()?, r.adt_id()?, r.string()?)),
        |r| r.ty(),
    )
    .map_err(|e| e.to_string())?;
    solver.assoc_of_param = r_fxhashmap(
        &mut r,
        |r| Ok((r.param_id()?, r.param_id()?)),
        |r| r.param_id(),
    )
    .map_err(|e| e.to_string())?;
    solver.assoc_owner = r_fxhashmap(
        &mut r,
        |r| r.param_id(),
        |r| Ok((r.param_id()?, r.param_id()?)),
    )
    .map_err(|e| e.to_string())?;
    solver.member_params = r_fxhashset(&mut r, |r| r.param_id()).map_err(|e| e.to_string())?;
    solver.impl_shapes = r_fxhashmap(
        &mut r,
        |r| Ok((r.pact_id()?, r.adt_id()?)),
        |r| r.ty(),
    )
    .map_err(|e| e.to_string())?;
    solver.pact_assoc = r_fxhashmap(&mut r, |r| r.pact_id(), |r| r.vec(|r| r.string()))
        .map_err(|e| e.to_string())?;
    solver.member_pact = r_fxhashmap(&mut r, r_dec, |r| r.pact_id()).map_err(|e| e.to_string())?;
    solver.ambiguous_members = r_fxhashmap(
        &mut r,
        |r| Ok((r.adt_id()?, r.string()?)),
        |r| r.vec(|r| r.pact_id()),
    )
    .map_err(|e| e.to_string())?;
    solver.inout_params = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.inout_decs = r_fxhashset(&mut r, r_dec).map_err(|e| e.to_string())?;
    solver.inout_calls = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.allowed_borrows = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.implicit_self_borrows = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.kept_borrows = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.element_borrows = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.binding_borrows =
        r_fxindexmap(&mut r, r_node, |r| Ok((r_dec(r)?, r_dec(r)?))).map_err(|e| e.to_string())?;
    solver.inout_writebacks = r_fxindexmap(
        &mut r,
        r_node,
        |r| r.vec(|r| Ok((r_dec(r)?, r_dec(r)?))),
    )
    .map_err(|e| e.to_string())?;

    solver.library =
        Shared::new(r_fxhashmap(&mut r, |r| r.string(), |r| r.adt_id()).map_err(|e| e.to_string())?);
    solver.root_modules =
        Shared::new(r_fxindexmap(&mut r, |r| r.string(), |r| r.adt_id()).map_err(|e| e.to_string())?);
    solver.module_items = Shared::new(
        r_fxindexmap(
            &mut r,
            |r| r.adt_id(),
            |r| r_fxindexmap(r, |r| r.string(), r_dec),
        )
        .map_err(|e| e.to_string())?,
    );

    // Reattach `validate` and `src` safely from the live runtime `Library<()>`.
    let mut live_meta: FxHashMap<NativeId, (Option<api::LitValidator>, Option<api::NativeSrc>)> =
        FxHashMap::default();
    if library.is_callable_only() {
        for (&nid, &v) in library.callable_validators() {
            live_meta.insert(nid, (Some(v), None));
        }
    } else {
        for (nid, entry) in library.natives() {
            let pair = match entry {
                api::ApiEntry::Function(f) => (f.validate, f.src),
                api::ApiEntry::Method(m) => (m.validate, m.src),
                api::ApiEntry::Constant(_) => (None, None),
            };
            if pair.0.is_some() || pair.1.is_some() {
                live_meta.insert(nid, pair);
            }
        }
    }
    let d2n = r_fxhashmap(&mut r, r_dec, |r| {
        let id = r_native(r)?;
        let sig = r_native_sig(r)?;
        let takes_self = r.bool()?;
        let mutates_recv = r.bool()?;
        let (validate, src) = live_meta.get(&id).copied().unwrap_or((None, None));
        Ok(NativeBinding {
            id,
            sig,
            takes_self,
            mutates_recv,
            validate,
            src,
            doc: String::new(),
        })
    })
    .map_err(|e| e.to_string())?;
    solver.dec_to_native = Shared::new(d2n);

    solver.ast_quantities = r_fxhashmap(&mut r, r_node, |r| r.dim()).map_err(|e| e.to_string())?;
    solver.exact_literals = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.region_blocks = r_fxhashmap(&mut r, r_node, |r| r.string()).map_err(|e| e.to_string())?;
    solver.ast_quantity_units =
        r_fxhashmap(&mut r, r_node, |r| r.string()).map_err(|e| e.to_string())?;
    solver.unit_consts =
        r_fxhashmap(&mut r, |r| r.string(), |r| Ok((r_dec(r)?, r.dim()?)))
            .map_err(|e| e.to_string())?;
    solver.const_dims = r
        .vec(|r| Ok((r_dec(r)?, r.dim()?)))
        .map_err(|e| e.to_string())?;
    solver.node_dims = r_fxindexmap(&mut r, r_node, |r| r.dim()).map_err(|e| e.to_string())?;
    solver.want_dims = r_fxindexmap(&mut r, r_node, |r| r.dim()).map_err(|e| e.to_string())?;
    solver.print_dims =
        r_fxindexmap(&mut r, |r| r.location(), |r| r.dim()).map_err(|e| e.to_string())?;
    solver.echo_units =
        r_fxindexmap(&mut r, |r| r.location(), |r| r.shown()).map_err(|e| e.to_string())?;
    solver.print_shapes =
        r_fxindexmap(&mut r, |r| r.location(), |r| r.shape()).map_err(|e| e.to_string())?;
    solver.hole_shapes = r_fxhashmap(&mut r, r_node, |r| r.shape()).map_err(|e| e.to_string())?;
    solver.shown_units =
        r_fxindexmap(&mut r, |r| r.dim(), |r| r.shown()).map_err(|e| e.to_string())?;
    solver.check_units = r_fxhashmap(&mut r, r_node, |r| r.shown()).map_err(|e| e.to_string())?;
    solver.check_texts = r_fxhashmap(&mut r, r_node, |r| r.string()).map_err(|e| e.to_string())?;
    solver.dec_scales = r_fxhashmap(&mut r, r_node, |r| r.f64()).map_err(|e| e.to_string())?;
    solver.sign_negs = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.index_from_end = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;

    let atom_adt = r.opt(|r| r.adt_id()).map_err(|e| e.to_string())?;
    let atom_layouts = r_fxindexmap(&mut r, r_node, |r| r.adt_id()).map_err(|e| e.to_string())?;
    let atom_shapes = r_fxhashmap(
        &mut r,
        |r| r.string(),
        |r| {
            let sh = match r.u8()? {
                0 => AtomShape::Unit,
                1 => AtomShape::Tuple(r.usize()?),
                2 => AtomShape::Struct(r.vec(|r| r.string())?),
                b => return Err(CodecError(format!("invalid AtomShape tag {b}"))),
            };
            Ok((sh, r.location()?, r.bool()?))
        },
    )
    .map_err(|e| e.to_string())?;
    let atom_made =
        r_fxindexmap(&mut r, |r| r.string(), |r| r.location()).map_err(|e| e.to_string())?;
    let atom_arms = r
        .vec(|r| Ok((r.string()?, r.location()?)))
        .map_err(|e| e.to_string())?;
    let atom_matches = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.atoms = AtomState {
        adt: atom_adt,
        layouts: atom_layouts,
        shapes: atom_shapes,
        made: atom_made,
        arms: atom_arms,
        matches: atom_matches,
    };

    solver.int_as_float = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.widened = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.dec_literals = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.dec_texts = r_fxhashmap(&mut r, r_node, |r| r.string()).map_err(|e| e.to_string())?;
    solver.ctor_slots = r_fxhashmap(&mut r, r_node, |r| r.vec(|r| r.usize())).map_err(|e| e.to_string())?;
    solver.ctor_names = r_fxhashmap(&mut r, r_node, |r| r.vec(|r| r.string())).map_err(|e| e.to_string())?;
    solver.union_field_accesses = r_fxhashmap(
        &mut r,
        r_node,
        |r| r.vec(|r| Ok((r.adt_id()?, r.u32()?))),
    )
    .map_err(|e| e.to_string())?;
    solver.union_method_calls = r_fxhashmap(&mut r, r_node, r_pact_op).map_err(|e| e.to_string())?;
    solver.union_inherent_calls = r_fxhashmap(
        &mut r,
        r_node,
        |r| r.vec(|r| Ok((r.adt_id()?, r_dec(r)?))),
    )
    .map_err(|e| e.to_string())?;
    solver.field_hints = r
        .vec(|r| Ok((r.location()?, r.string()?)))
        .map_err(|e| e.to_string())?;
    solver.field_dims =
        r_fxhashmap(&mut r, |r| Ok((r.string()?, r.string()?)), |r| r.dim())
            .map_err(|e| e.to_string())?;
    solver.member_units =
        r_fxhashmap(&mut r, |r| Ok((r.string()?, r.string()?)), |r| r.dim())
            .map_err(|e| e.to_string())?;
    solver.member_shapes =
        r_fxhashmap(&mut r, |r| Ok((r.string()?, r.string()?)), |r| r.shape())
            .map_err(|e| e.to_string())?;
    solver.member_tags = r_fxhashmap(
        &mut r,
        |r| Ok((r.adt_id()?, r.string()?)),
        |r| r.vec(|r| Ok((r.string()?, r.vec(|r| r.string())?))),
    )
    .map_err(|e| e.to_string())?;
    solver.len_checks = r_fxindexmap(
        &mut r,
        r_node,
        |r| r.vec(|r| r.opt(|r| r.usize())),
    )
    .map_err(|e| e.to_string())?;
    solver.ensures_result_decs = r_fxhashmap(&mut r, r_node, r_dec).map_err(|e| e.to_string())?;
    solver.discharged_ensures = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.proved_ops = r_fxhashset(&mut r, r_node).map_err(|e| e.to_string())?;
    solver.proved_traps = r.vec(|r| r.proved_trap()).map_err(|e| e.to_string())?;
    solver.default_ctors =
        r_fxindexmap(&mut r, r_node, |r| r.adt_id()).map_err(|e| e.to_string())?;
    solver.multi_calls = r_fxindexmap(&mut r, r_node, r_dec).map_err(|e| e.to_string())?;
    solver.dec_uses = r_fxindexmap(&mut r, r_dec, |r| {
        Ok(UseInfo {
            reads: r_use(r)?,
            writes: r_use(r)?,
        })
    })
    .map_err(|e| e.to_string())?;
    solver.fn_effects = r_fxindexmap(&mut r, r_dec, |r| r.fx()).map_err(|e| e.to_string())?;
    solver.lane_arithmetic = r_fxhashset(&mut r, r_dec).map_err(|e| e.to_string())?;
    solver.page_needs = r
        .vec(|r| Ok((r.string()?, r.location()?, r.fx()?)))
        .map_err(|e| e.to_string())?;
    solver.file_regions =
        r_fxhashmap(&mut r, |r| r.usize(), |r| r.string()).map_err(|e| e.to_string())?;
    solver.bare_module_uses =
        r_fxhashmap(&mut r, |r| r.string(), |r| r.adt_id()).map_err(|e| e.to_string())?;
    solver.resolved_uses =
        r_fxhashmap(&mut r, r_node, r_resolved_use).map_err(|e| e.to_string())?;
    solver.prelude_types = r_fxhashset(&mut r, |r| r.string()).map_err(|e| e.to_string())?;
    solver.prelude_adts =
        r_fxhashmap(&mut r, |r| r.string(), |r| r.adt_id()).map_err(|e| e.to_string())?;
    solver.declare_floor = r.usize().map_err(|e| e.to_string())?;
    solver.ribs = r_ribs(&mut r).map_err(|e| e.to_string())?;
    solver.user_fn_grades = r_fxhashmap(&mut r, r_dec, |r| {
        Ok(UserFnGrades {
            consumes: r.vec(|r| r.bool())?,
            is_method: r.bool()?,
            must_use: r.bool()?,
        })
    })
    .map_err(|e| e.to_string())?;
    solver.fn_contracts = r_fxhashmap(&mut r, r_dec, |r| {
        Ok(FnContract {
            never_panics: r.bool()?,
            total: r.bool()?,
            no_alloc: r.bool()?,
        })
    })
    .map_err(|e| e.to_string())?;
    solver.fn_writes = r_fxhashmap(
        &mut r,
        r_dec,
        |r| r.vec(|r| Ok((r.u32()?, r.vec(r_guard_seg)?))),
    )
    .map_err(|e| e.to_string())?;
    solver.is_tests =
        r_fxhashmap(&mut r, r_node, |r| r.vec(|r| r.adt_id())).map_err(|e| e.to_string())?;
    solver.alias_decs = r_fxhashmap(&mut r, r_dec, |r| r.alias_id()).map_err(|e| e.to_string())?;

    let lazy = r_lazy_std_compact(&mut r).map_err(|e| e.to_string())?;
    solver.lazy_std = Shared::new(lazy);

    // Populate thread-local display names for diagnostics.
    let param_names: Vec<(u32, String)> = r
        .vec(|r| Ok((r.u32()?, r.string()?)))
        .map_err(|e| e.to_string())?;
    solver.script_effects =
        r_fxindexmap(&mut r, |r| r.string(), |r| r.fx()).map_err(|e| e.to_string())?;
    solver.constructor_hints =
        r_fxhashmap(&mut r, r_node, |r| r.ty()).map_err(|e| e.to_string())?;
    solver.record_hints =
        r_fxhashmap(&mut r, r_node, |r| r.ty()).map_err(|e| e.to_string())?;
    solver.pat_type_tests =
        r_fxhashmap(&mut r, r_node, |r| r.ty()).map_err(|e| e.to_string())?;
    solver.alias_roots = r_fxhashmap(
        &mut r,
        r_dec,
        |r| r.vec(|r| Ok((r_dec(r)?, r.vec(r_guard_seg)?))),
    )
    .map_err(|e| e.to_string())?;
    full::read(&mut r, &mut solver).map_err(|e| e.to_string())?;
    let law_pacts = r.vec(|r| r.string()).map_err(|e| e.to_string())?;
    let std_res = r_std_resolutions(&mut r, &solver, static_payload).map_err(|e| e.to_string())?;
    if r.remaining() != 0 {
        return Err(format!("trailing bytes in stdlib image: {}", r.remaining()));
    }
    for (aid, adt) in solver.adts.iter() {
        shared::name_adt(aid.index(), &adt.name);
    }
    for (pid, pact) in solver.pacts.iter() {
        shared::name_pact(pid.index(), &pact.name);
    }
    for (raw, name) in param_names {
        shared::name_param(raw as usize, &name);
    }

    // Advance process-global NodeId counter so user/dynamic nodes never collide.
    NodeId::advance_above(max_node_id);

    solver.from_stdlib_image = true;
    solver.std_resolutions = Some(Arc::new(std_res));
    solver.library_fingerprint = Some(want_lib_fp);
    let mut sources = std::collections::HashMap::with_capacity(shipped.len() + 1);
    for (i, (name, text)) in shipped.iter().enumerate() {
        sources.insert(
            crate::SHIPPED_FILE_BASE + i,
            miette::NamedSource::new(name.as_str(), Arc::from(text.as_str())),
        );
    }
    sources.insert(
        shared::PRELUDE_FILE,
        miette::NamedSource::new("prelude.mim", Arc::from(parse::PRELUDE_SRC)),
    );
    solver.set_sources(sources.clone());

    Ok(Prepared::from_image_parts(
        solver,
        shipped,
        shipped_shadows,
        shipped_has_uses,
        sources,
        rc_units,
        want_lib_fp,
        law_pacts,
    ))
}
