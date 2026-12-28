//! `std::zc` — typed zero-copy storage with external schemas, use-site layout
//! selection, borrowed read-only views, OS file maps, and two-process
//! single-writer / immutable-reader snapshot stores.
//!
//! # Key design rules
//!
//! - **No `@archive` or required annotations on structs.** User structs stay
//!   ordinary declarations; external [`ZcSchema`] values describe field names,
//!   types, and nullability separately, and the wire layout (`"capnp_rel"` or
//!   `"arrow_col"`) is chosen at the use site.
//! - **Storage vs. views vs. formats.** Raw buffers stay first-class (`Bytes`
//!   backed by owned, static, shared, or read-only `mmap` storage). Views
//!   borrow directly from immutable backing storage (`get_int`, `get_float`,
//!   `get_str_bytes`, `sum_int`, `sum_float`) and report explicit
//!   [`ZcStats`] distinguishing borrowed reads from copied/materialized reads.
//! - **Safe publication & retirement.** Multi-process stores enforce a single
//!   writer via exclusive `flock`, map reader payloads `PROT_READ | MAP_SHARED`,
//!   and pin snapshot slots so writers cannot recycle a generation while any
//!   `ZcView` or derived `Bytes` subview still references it.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

use macros::{LinaStruct, native};
use shared::zc::{
    ByteRegion, CellValue, FieldSpec, FieldType, Layout, OpenOptions as ZcOpenOptions,
    OwnedTableView, Schema, encode_table,
};
use vm::conversion::Raisable;
use vm::{Bytes, Ctx, Val, api::Api};

use super::zc_shm::{MappedFile, SharedReader, SharedWriter};

/// External schema handle (decoupled from Lina struct definitions).
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct ZcSchema {
    pub id: i64,
}

/// Borrowed zero-copy read-only view handle over immutable backing storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct ZcView {
    pub id: i64,
}

/// Single-writer handle for a multi-process shared snapshot store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct ZcWriter {
    pub id: i64,
}

/// Read-only consumer handle for a multi-process shared snapshot store.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct ZcReader {
    pub id: i64,
}

/// Pinned immutable snapshot acquired from a [`ZcReader`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct ZcSnapshot {
    pub view_id: i64,
    pub generation: i64,
    pub slot: i64,
}

/// Access telemetry distinguishing direct borrows from copies/materialization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct ZcStats {
    pub borrowed_reads: i64,
    pub decoded_reads: i64,
    pub copied_bytes: i64,
    pub validation_checks: i64,
    pub materialized_rows: i64,
}

/// Per-VM ownership table for zero-copy schemas, views, writers, and readers.
/// Automatically drops/unmaps/unlocks every handle when the VM shuts down.
#[derive(Default)]
pub(crate) struct ZcTable {
    next_id: Cell<i64>,
    schemas: RefCell<HashMap<i64, Arc<Schema>>>,
    views: RefCell<HashMap<i64, Arc<OwnedTableView>>>,
    writers: RefCell<HashMap<i64, SharedWriter>>,
    readers: RefCell<HashMap<i64, SharedReader>>,
}

impl ZcTable {
    fn alloc_id(&self) -> i64 {
        let id = self.next_id.get() + 1;
        self.next_id.set(id);
        id
    }

    fn insert_schema(&self, s: Schema) -> ZcSchema {
        let id = self.alloc_id();
        self.schemas.borrow_mut().insert(id, Arc::new(s));
        ZcSchema { id }
    }

    fn get_schema(&self, id: i64) -> Result<Arc<Schema>, String> {
        self.schemas
            .borrow()
            .get(&id)
            .cloned()
            .ok_or_else(|| format!("zc: unknown or closed schema handle {id}"))
    }

    fn insert_view(&self, v: OwnedTableView) -> ZcView {
        let id = self.alloc_id();
        self.views.borrow_mut().insert(id, Arc::new(v));
        ZcView { id }
    }

    fn get_view(&self, id: i64) -> Result<Arc<OwnedTableView>, String> {
        self.views
            .borrow()
            .get(&id)
            .cloned()
            .ok_or_else(|| format!("zc: unknown or closed view handle {id}"))
    }

    fn remove_view(&self, id: i64) {
        self.views.borrow_mut().remove(&id);
    }

    fn insert_writer(&self, w: SharedWriter) -> ZcWriter {
        let id = self.alloc_id();
        self.writers.borrow_mut().insert(id, w);
        ZcWriter { id }
    }

    fn remove_writer(&self, id: i64) {
        self.writers.borrow_mut().remove(&id);
    }

    fn insert_reader(&self, r: SharedReader) -> ZcReader {
        let id = self.alloc_id();
        self.readers.borrow_mut().insert(id, r);
        ZcReader { id }
    }

    fn remove_reader(&self, id: i64) {
        self.readers.borrow_mut().remove(&id);
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut m = api.module("std::zc");
        m.add_adt::<ZcSchema>();
        m.add_adt::<ZcView>();
        m.add_adt::<ZcWriter>();
        m.add_adt::<ZcReader>();
        m.add_adt::<ZcSnapshot>();
        m.add_adt::<ZcStats>();
        m.add(schema);
        m.add(schema_json);
        m.add(encode_rows);
        m.add(open_bytes);
        m.add(open_bytes_strict);
        m.add(open_bytes_evolved);
        m.add(open_file);
        m.add(open_file_shared);
        m.add(writer_open);
        m.add(reader_open);
        m.add(bytes_backing_kind);
        m.add(bytes_shares_backing);
    }

    // ZcSchema methods
    api.add_method_named("name", schema_name);
    api.add_method_named("version", schema_version);
    api.add_method_named("hash_hex", schema_hash_hex);
    api.add_method_named("field_count", schema_field_count);
    api.add_method_named("field_names", schema_field_names);
    api.add_method_named("to_json", schema_to_json);

    // ZcView methods
    api.add_method_named("row_count", view_row_count);
    api.add_method_named("layout", view_layout);
    api.add_method_named("backing_kind", view_backing_kind);
    api.add_method_named("schema_version", view_schema_version);
    api.add_method_named("bytes_len", view_bytes_len);
    api.add_method_named("writer_field_count", view_writer_field_count);
    api.add_method_named("shares_backing", view_shares_backing);
    api.add_method_named("is_null", view_is_null);
    api.add_method_named("get_bool", view_get_bool);
    api.add_method_named("get_int", view_get_int);
    api.add_method_named("get_float", view_get_float);
    api.add_method_named("get_str", view_get_str);
    api.add_method_named("get_str_bytes", view_get_str_bytes);
    api.add_method_named("get_bytes", view_get_bytes);
    api.add_method_named("sum_int", view_sum_int);
    api.add_method_named("sum_float", view_sum_float);
    api.add_method_named("find_int", view_find_int);
    api.add_method_named("materialize_row", view_materialize_row);
    api.add_method_named("stats", view_stats);
    api.add_method_named("close", view_close);

    // ZcWriter methods
    api.add_method_named("publish", writer_publish);
    api.add_method_named("active_generation", writer_active_generation);
    api.add_method_named("slot_state", writer_slot_state);
    api.add_method_named("close", writer_close);

    // ZcReader methods
    api.add_method_named("snapshot", reader_snapshot);
    api.add_method_named("close", reader_close);

    // ZcSnapshot methods
    api.add_method_named("view", snapshot_view);
    api.add_method_named("generation", snapshot_generation);
    api.add_method_named("slot", snapshot_slot);
    api.add_method_named("close", snapshot_close);
}

fn parse_opt_layout(layout: &str) -> Result<Option<Layout>, String> {
    if layout.is_empty() {
        Ok(None)
    } else {
        Layout::from_name(layout).map(Some).map_err(|e| e.to_string())
    }
}

fn bytes_to_region(buf: Bytes<'_>) -> Arc<dyn ByteRegion> {
    if let Some(region) = buf.share_region() {
        region
    } else {
        // Owned `Box<[u8]>` cannot share without moving into an `Arc<[u8]>`;
        // copy once into an immutable `Arc<[u8]>` on open — subsequent reads
        // borrow with zero copies.
        Arc::new(buf.as_slice().to_vec().into_boxed_slice())
    }
}

fn extract_cell(val: Val<'_>, spec: &FieldSpec, row_idx: usize) -> Result<CellValue, String> {
    match val {
        Val::Null => {
            if spec.nullable {
                Ok(CellValue::Null)
            } else {
                Err(format!(
                    "zc::encode_rows row {row_idx} field `{}` is null but not nullable",
                    spec.name
                ))
            }
        }
        Val::Bool(b) if spec.ty == FieldType::Bool => Ok(CellValue::Bool(b)),
        Val::Int(i) if spec.ty == FieldType::Int => Ok(CellValue::Int(i)),
        Val::Float(f) if spec.ty == FieldType::Float => Ok(CellValue::Float(f)),
        Val::Int(i) if spec.ty == FieldType::Float => Ok(CellValue::Float(i as f64)),
        Val::Str(s) if spec.ty == FieldType::Str => Ok(CellValue::Str(s.as_str().to_owned())),
        Val::Bytes(b) if spec.ty == FieldType::Bytes => Ok(CellValue::Bytes(b.as_slice().to_vec())),
        other => Err(format!(
            "zc::encode_rows row {row_idx} field `{}` expected {:?}, got {other:?}",
            spec.name, spec.ty
        )),
    }
}

/// Build an external zero-copy schema separately from any struct definition.
/// Each field entry is `(name, type_name, nullable)` where `type_name` is one of
/// `"bool"`, `"int"`, `"float"`, `"str"`, `"bytes"`.
#[native]
#[effects()]
fn schema<'gc>(
    ctx: Ctx<'gc>,
    name: &str,
    version: i64,
    fields: Vec<(String, String, bool)>,
) -> Raisable<ZcSchema> {
    let inner = || -> Result<ZcSchema, String> {
        let ver = u32::try_from(version)
            .map_err(|_| format!("zc::schema: version {version} out of u32 range"))?;
        let mut specs = Vec::with_capacity(fields.len());
        for (fname, fty, nullable) in fields {
            let ty = FieldType::from_name(&fty).map_err(|e| e.to_string())?;
            specs.push(FieldSpec::new(fname, ty, nullable));
        }
        let s = Schema::new(name, ver, specs).map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_schema(s))
    };
    inner().into()
}

/// Parse an external schema from a JSON object:
/// `{"name": "Tick", "version": 1, "fields": [{"name": "seq", "type": "int", "nullable": false}]}`.
#[native]
#[effects()]
fn schema_json<'gc>(ctx: Ctx<'gc>, json: &str) -> Raisable<ZcSchema> {
    let inner = || -> Result<ZcSchema, String> {
        let v: serde_json::Value =
            serde_json::from_str(json).map_err(|e| format!("zc::schema_json: {e}"))?;
        let name = v
            .get("name")
            .and_then(|x| x.as_str())
            .ok_or("zc::schema_json: missing string `name`")?;
        let ver_u64 = v
            .get("version")
            .and_then(|x| x.as_u64())
            .ok_or("zc::schema_json: missing integer `version`")?;
        let ver = u32::try_from(ver_u64).map_err(|_| "zc::schema_json: version overflow")?;
        let arr = v
            .get("fields")
            .and_then(|x| x.as_array())
            .ok_or("zc::schema_json: missing array `fields`")?;
        let mut specs = Vec::with_capacity(arr.len());
        for (i, f) in arr.iter().enumerate() {
            let fname = f
                .get("name")
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("zc::schema_json: field {i} missing `name`"))?;
            let fty = f
                .get("type")
                .and_then(|x| x.as_str())
                .ok_or_else(|| format!("zc::schema_json: field {i} missing `type`"))?;
            let nullable = f
                .get("nullable")
                .and_then(|x| x.as_bool())
                .unwrap_or(false);
            let ty = FieldType::from_name(fty).map_err(|e| e.to_string())?;
            specs.push(FieldSpec::new(fname, ty, nullable));
        }
        let s = Schema::new(name, ver, specs).map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_schema(s))
    };
    inner().into()
}

/// Encode ordinary Lina rows (unchanged struct instances, dicts keyed by field
/// name, or positional lists) into the layout chosen at the use site:
/// `"capnp_rel"` or `"arrow_col"`.
#[native]
#[effects()]
fn encode_rows<'gc>(
    ctx: Ctx<'gc>,
    schema: ZcSchema,
    layout: &str,
    rows: Vec<Val<'gc>>,
    checksum: Option<bool>,
) -> Raisable<Bytes<'gc>> {
    let inner = || -> Result<Bytes<'gc>, String> {
        let s = ctx.fixture::<ZcTable>().get_schema(schema.id)?;
        let lay = Layout::from_name(layout).map_err(|e| e.to_string())?;
        let mut encoded_rows = Vec::with_capacity(rows.len());
        for (r, rv) in rows.iter().enumerate() {
            let cells = match *rv {
                Val::Instance(inst) => {
                    let borrow = inst.0.borrow();
                    if borrow.fields.len() != s.fields.len() {
                        return Err(format!(
                            "zc::encode_rows row {r}: struct has {} fields, schema `{}` expects {}",
                            borrow.fields.len(),
                            s.name,
                            s.fields.len()
                        ));
                    }
                    borrow
                        .fields
                        .iter()
                        .zip(&s.fields)
                        .map(|(&fv, spec)| extract_cell(fv, spec, r))
                        .collect::<Result<Vec<_>, _>>()?
                }
                Val::InlineStruct(st) => {
                    let fields = st.to_vals();
                    if fields.len() != s.fields.len() {
                        return Err(format!(
                            "zc::encode_rows row {r}: struct has {} fields, schema `{}` expects {}",
                            fields.len(),
                            s.name,
                            s.fields.len()
                        ));
                    }
                    fields
                        .iter()
                        .zip(&s.fields)
                        .map(|(&fv, spec)| extract_cell(fv, spec, r))
                        .collect::<Result<Vec<_>, _>>()?
                }
                Val::Array(arr) => {
                    let borrow = arr.0.borrow();
                    if borrow.len() != s.fields.len() {
                        return Err(format!(
                            "zc::encode_rows row {r}: list has {} items, schema `{}` expects {}",
                            borrow.len(),
                            s.name,
                            s.fields.len()
                        ));
                    }
                    borrow
                        .iter()
                        .zip(&s.fields)
                        .map(|(&fv, spec)| extract_cell(fv, spec, r))
                        .collect::<Result<Vec<_>, _>>()?
                }
                Val::Dict(dict) => {
                    let borrow = dict.0.borrow();
                    let mut out = Vec::with_capacity(s.fields.len());
                    for spec in &s.fields {
                        let key = ctx.intern(&spec.name);
                        let found = borrow.get(&key).copied();
                        let val = found.unwrap_or(Val::Null);
                        out.push(extract_cell(val, spec, r)?);
                    }
                    out
                }
                other => {
                    return Err(format!(
                        "zc::encode_rows row {r}: expected struct instance, list, or dict, got {other:?}"
                    ));
                }
            };
            encoded_rows.push(cells);
        }
        let bytes = encode_table(&s, lay, &encoded_rows, checksum.unwrap_or(true))
            .map_err(|e| e.to_string())?;
        // Store in `Arc<[u8]>` so opening a zero-copy view directly shares this backing!
        Ok(ctx.new_bytes_shared(Arc::from(bytes.into_boxed_slice())))
    };
    inner().into()
}

/// Open a validated zero-copy view directly over immutable `Bytes` (zero payload copy
/// for `Shared`, `Static`, and `Mapped` backings).
#[native]
#[effects()]
fn open_bytes<'gc>(
    ctx: Ctx<'gc>,
    buf: Bytes<'gc>,
    schema: ZcSchema,
    layout: Option<String>,
) -> Raisable<ZcView> {
    let inner = || -> Result<ZcView, String> {
        let s = ctx.fixture::<ZcTable>().get_schema(schema.id)?;
        let lay = parse_opt_layout(layout.as_deref().unwrap_or(""))?;
        let offset = buf.offset();
        let len = buf.len();
        let region = if buf.share_region().is_some() {
            bytes_to_region(buf)
        } else {
            Arc::new(buf.as_slice().to_vec().into_boxed_slice())
        };
        let sub_off = if buf.share_region().is_some() { offset } else { 0 };
        let view = OwnedTableView::open_subrange(
            region,
            sub_off,
            len,
            &s,
            lay,
            ZcOpenOptions::default(),
            None,
        )
        .map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_view(view))
    };
    inner().into()
}

/// Open a strictly validated view (requires 8-byte base pointer alignment, rejects NaN,
/// verifies checksum when present).
#[native]
#[effects()]
fn open_bytes_strict<'gc>(
    ctx: Ctx<'gc>,
    buf: Bytes<'gc>,
    schema: ZcSchema,
    layout: Option<String>,
) -> Raisable<ZcView> {
    let inner = || -> Result<ZcView, String> {
        let s = ctx.fixture::<ZcTable>().get_schema(schema.id)?;
        let lay = parse_opt_layout(layout.as_deref().unwrap_or(""))?;
        let offset = buf.offset();
        let len = buf.len();
        let has_shared = buf.share_region().is_some();
        let region = bytes_to_region(buf);
        let sub_off = if has_shared { offset } else { 0 };
        let view = OwnedTableView::open_subrange(
            region,
            sub_off,
            len,
            &s,
            lay,
            ZcOpenOptions::strict(),
            None,
        )
        .map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_view(view))
    };
    inner().into()
}

/// Open a `capnp_rel` view allowing forward/backward schema evolution (matching prefix).
#[native]
#[effects()]
fn open_bytes_evolved<'gc>(
    ctx: Ctx<'gc>,
    buf: Bytes<'gc>,
    schema: ZcSchema,
) -> Raisable<ZcView> {
    let inner = || -> Result<ZcView, String> {
        let s = ctx.fixture::<ZcTable>().get_schema(schema.id)?;
        let offset = buf.offset();
        let len = buf.len();
        let has_shared = buf.share_region().is_some();
        let region = bytes_to_region(buf);
        let sub_off = if has_shared { offset } else { 0 };
        let opts = ZcOpenOptions {
            allow_schema_evolution: true,
            ..Default::default()
        };
        let view = OwnedTableView::open_subrange(
            region,
            sub_off,
            len,
            &s,
            Some(Layout::CapnpRel),
            opts,
            None,
        )
        .map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_view(view))
    };
    inner().into()
}

/// Map a file read-only (`PROT_READ | MAP_PRIVATE` copy-on-write snapshot) and open a
/// validated zero-copy view without copying file contents into the Rust heap.
#[native]
#[effects(io)]
fn open_file<'gc>(
    ctx: Ctx<'gc>,
    path: &str,
    schema: ZcSchema,
    layout: Option<String>,
) -> Raisable<ZcView> {
    let inner = || -> Result<ZcView, String> {
        let s = ctx.fixture::<ZcTable>().get_schema(schema.id)?;
        let lay = parse_opt_layout(layout.as_deref().unwrap_or(""))?;
        let mapped = MappedFile::open_readonly(Path::new(path), true).map_err(|e| e.to_string())?;
        let region: Arc<dyn ByteRegion> = Arc::new(mapped);
        let view = OwnedTableView::open(region, &s, lay, ZcOpenOptions::default())
            .map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_view(view))
    };
    inner().into()
}

/// Map an immutable file with `PROT_READ | MAP_SHARED`. Refuses files that still
/// have write permission bits set (`NotImmutable`), enforcing safe immutable reads.
#[native]
#[effects(io)]
fn open_file_shared<'gc>(
    ctx: Ctx<'gc>,
    path: &str,
    schema: ZcSchema,
    layout: Option<String>,
) -> Raisable<ZcView> {
    let inner = || -> Result<ZcView, String> {
        let s = ctx.fixture::<ZcTable>().get_schema(schema.id)?;
        let lay = parse_opt_layout(layout.as_deref().unwrap_or(""))?;
        let mapped = MappedFile::open_readonly(Path::new(path), false).map_err(|e| e.to_string())?;
        let region: Arc<dyn ByteRegion> = Arc::new(mapped);
        let view = OwnedTableView::open(region, &s, lay, ZcOpenOptions::default())
            .map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_view(view))
    };
    inner().into()
}

/// Open or create a single-writer shared snapshot store directory.
#[native]
#[effects(io)]
fn writer_open<'gc>(
    ctx: Ctx<'gc>,
    dir: &str,
    slot_count: i64,
    slot_capacity: i64,
) -> Raisable<ZcWriter> {
    let inner = || -> Result<ZcWriter, String> {
        let slots = usize::try_from(slot_count).map_err(|_| "slot_count must be non-negative")?;
        let cap =
            usize::try_from(slot_capacity).map_err(|_| "slot_capacity must be non-negative")?;
        let w = SharedWriter::create_or_open(Path::new(dir), slots, cap)
            .map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_writer(w))
    };
    inner().into()
}

/// Open a read-only consumer handle on a shared snapshot store directory.
#[native]
#[effects(io)]
fn reader_open<'gc>(ctx: Ctx<'gc>, dir: &str) -> Raisable<ZcReader> {
    let inner = || -> Result<ZcReader, String> {
        let r = SharedReader::open(Path::new(dir)).map_err(|e| e.to_string())?;
        Ok(ctx.fixture::<ZcTable>().insert_reader(r))
    };
    inner().into()
}

/// Where the raw bytes behind `buf` live (`"owned"`, `"static"`, `"shared"`, or `"mapped"`).
#[native]
#[effects()]
fn bytes_backing_kind<'gc>(buf: Bytes<'gc>) -> String {
    buf.backing_kind().as_str().to_owned()
}

/// Whether two `Bytes` values share the exact same underlying storage backing.
#[native]
#[effects()]
fn bytes_shares_backing<'gc>(a: Bytes<'gc>, b: Bytes<'gc>) -> bool {
    a.shares_backing(b)
}

// --- ZcSchema methods ---

#[native]
#[effects()]
fn schema_name<'gc>(ctx: Ctx<'gc>, s: ZcSchema) -> Raisable<String> {
    ctx.fixture::<ZcTable>()
        .get_schema(s.id)
        .map(|sc| sc.name.clone())
        .into()
}

#[native]
#[effects()]
fn schema_version<'gc>(ctx: Ctx<'gc>, s: ZcSchema) -> Raisable<i64> {
    ctx.fixture::<ZcTable>()
        .get_schema(s.id)
        .map(|sc| sc.version as i64)
        .into()
}

#[native]
#[effects()]
fn schema_hash_hex<'gc>(ctx: Ctx<'gc>, s: ZcSchema) -> Raisable<String> {
    ctx.fixture::<ZcTable>()
        .get_schema(s.id)
        .map(|sc| {
            let h = sc.hash();
            format!("{:016x}{:016x}", h[0], h[1])
        })
        .into()
}

#[native]
#[effects()]
fn schema_field_count<'gc>(ctx: Ctx<'gc>, s: ZcSchema) -> Raisable<i64> {
    ctx.fixture::<ZcTable>()
        .get_schema(s.id)
        .map(|sc| sc.fields.len() as i64)
        .into()
}

#[native]
#[effects()]
fn schema_field_names<'gc>(ctx: Ctx<'gc>, s: ZcSchema) -> Raisable<Vec<String>> {
    ctx.fixture::<ZcTable>()
        .get_schema(s.id)
        .map(|sc| sc.fields.iter().map(|f| f.name.clone()).collect())
        .into()
}

#[native]
#[effects()]
fn schema_to_json<'gc>(ctx: Ctx<'gc>, s: ZcSchema) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let sc = ctx.fixture::<ZcTable>().get_schema(s.id)?;
        let fields: Vec<serde_json::Value> = sc
            .fields
            .iter()
            .map(|f| {
                serde_json::json!({
                    "name": f.name,
                    "type": f.ty.as_str(),
                    "nullable": f.nullable,
                })
            })
            .collect();
        Ok(serde_json::json!({
            "name": sc.name,
            "version": sc.version,
            "fields": fields,
        })
        .to_string())
    };
    inner().into()
}

// --- ZcView methods ---

#[native]
#[effects()]
fn view_row_count<'gc>(ctx: Ctx<'gc>, v: ZcView) -> Raisable<i64> {
    ctx.fixture::<ZcTable>()
        .get_view(v.id)
        .map(|ov| ov.view().row_count() as i64)
        .into()
}

#[native]
#[effects()]
fn view_layout<'gc>(ctx: Ctx<'gc>, v: ZcView) -> Raisable<String> {
    ctx.fixture::<ZcTable>()
        .get_view(v.id)
        .map(|ov| ov.view().layout().as_str().to_owned())
        .into()
}

#[native]
#[effects()]
fn view_backing_kind<'gc>(ctx: Ctx<'gc>, v: ZcView) -> Raisable<String> {
    ctx.fixture::<ZcTable>()
        .get_view(v.id)
        .map(|ov| ov.backing_kind().as_str().to_owned())
        .into()
}

#[native]
#[effects()]
fn view_schema_version<'gc>(ctx: Ctx<'gc>, v: ZcView) -> Raisable<i64> {
    ctx.fixture::<ZcTable>()
        .get_view(v.id)
        .map(|ov| ov.plan().schema_version() as i64)
        .into()
}

#[native]
#[effects()]
fn view_bytes_len<'gc>(ctx: Ctx<'gc>, v: ZcView) -> Raisable<i64> {
    ctx.fixture::<ZcTable>()
        .get_view(v.id)
        .map(|ov| ov.slice_len() as i64)
        .into()
}

#[native]
#[effects()]
fn view_writer_field_count<'gc>(ctx: Ctx<'gc>, v: ZcView) -> Raisable<i64> {
    ctx.fixture::<ZcTable>()
        .get_view(v.id)
        .map(|ov| ov.view().writer_field_count() as i64)
        .into()
}

#[native]
#[effects()]
fn view_shares_backing<'gc>(ctx: Ctx<'gc>, a: ZcView, b: ZcView) -> Raisable<bool> {
    let inner = || -> Result<bool, String> {
        let t = ctx.fixture::<ZcTable>();
        let va = t.get_view(a.id)?;
        let vb = t.get_view(b.id)?;
        Ok(va.shares_backing(&vb))
    };
    inner().into()
}

#[native]
#[effects()]
fn view_is_null<'gc>(ctx: Ctx<'gc>, v: ZcView, row: i64, column: &str) -> Raisable<bool> {
    let inner = || -> Result<bool, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        tv.is_null(r, c).map_err(|e| e.to_string())
    };
    inner().into()
}

#[native]
#[effects()]
fn view_get_bool<'gc>(ctx: Ctx<'gc>, v: ZcView, row: i64, column: &str) -> Raisable<Option<bool>> {
    let inner = || -> Result<Option<bool>, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        tv.get_bool(r, c).map_err(|e| e.to_string())
    };
    inner().into()
}

#[native]
#[effects()]
fn view_get_int<'gc>(ctx: Ctx<'gc>, v: ZcView, row: i64, column: &str) -> Raisable<Option<i64>> {
    let inner = || -> Result<Option<i64>, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        tv.get_int(r, c).map_err(|e| e.to_string())
    };
    inner().into()
}

#[native]
#[effects()]
fn view_get_float<'gc>(ctx: Ctx<'gc>, v: ZcView, row: i64, column: &str) -> Raisable<Option<f64>> {
    let inner = || -> Result<Option<f64>, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        tv.get_float(r, c).map_err(|e| e.to_string())
    };
    inner().into()
}

/// Materialize a single UTF-8 string cell on demand (`AccessMode::Decoded`).
/// Prefer `get_str_bytes` when you want zero-copy slicing sharing the backing region.
#[native]
#[effects()]
fn view_get_str<'gc>(ctx: Ctx<'gc>, v: ZcView, row: i64, column: &str) -> Raisable<Option<String>> {
    let inner = || -> Result<Option<String>, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        let out = tv.get_str(r, c).map_err(|e| e.to_string())?.map(|s| {
            ov.stats().record_decode();
            ov.stats().record_copy(s.len());
            s.to_owned()
        });
        Ok(out)
    };
    inner().into()
}

/// Zero-copy borrowed UTF-8 bytes subview sharing the view's exact backing region
/// (including `SlotGuard` pin on shared-memory snapshots!).
#[native]
#[effects()]
fn view_get_str_bytes<'gc>(
    ctx: Ctx<'gc>,
    v: ZcView,
    row: i64,
    column: &str,
) -> Raisable<Option<Bytes<'gc>>> {
    let inner = || -> Result<Option<Bytes<'gc>>, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        if tv.schema().fields[c].ty != FieldType::Str {
            return Err(format!("zc: field `{column}` is not str"));
        }
        let Some((off, len)) = tv.get_varlen_range(r, c).map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        let abs_off = ov.slice_offset() + off;
        let whole = ctx.new_bytes_region(Arc::clone(ov.region()));
        Ok(Some(whole.view(ctx, abs_off, abs_off + len)))
    };
    inner().into()
}

/// Zero-copy borrowed raw bytes subview sharing the view's exact backing region.
#[native]
#[effects()]
fn view_get_bytes<'gc>(
    ctx: Ctx<'gc>,
    v: ZcView,
    row: i64,
    column: &str,
) -> Raisable<Option<Bytes<'gc>>> {
    let inner = || -> Result<Option<Bytes<'gc>>, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        let Some((off, len)) = tv.get_varlen_range(r, c).map_err(|e| e.to_string())? else {
            return Ok(None);
        };
        let abs_off = ov.slice_offset() + off;
        let whole = ctx.new_bytes_region(Arc::clone(ov.region()));
        Ok(Some(whole.view(ctx, abs_off, abs_off + len)))
    };
    inner().into()
}

#[native]
#[effects()]
fn view_sum_int<'gc>(ctx: Ctx<'gc>, v: ZcView, column: &str) -> Raisable<i64> {
    let inner = || -> Result<i64, String> {
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        tv.sum_int(c).map_err(|e| e.to_string())
    };
    inner().into()
}

#[native]
#[effects()]
fn view_sum_float<'gc>(ctx: Ctx<'gc>, v: ZcView, column: &str) -> Raisable<f64> {
    let inner = || -> Result<f64, String> {
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        tv.sum_float(c).map_err(|e| e.to_string())
    };
    inner().into()
}

#[native]
#[effects()]
fn view_find_int<'gc>(ctx: Ctx<'gc>, v: ZcView, column: &str, target: i64) -> Raisable<Option<i64>> {
    let inner = || -> Result<Option<i64>, String> {
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let tv = ov.view();
        let c = tv.col_index(column).map_err(|e| e.to_string())?;
        tv.find_int(c, target)
            .map(|o| o.map(|i| i as i64))
            .map_err(|e| e.to_string())
    };
    inner().into()
}

/// Explicitly materialize one owned row as a list (`AccessMode::Copied`).
#[native]
#[effects()]
fn view_materialize_row<'gc>(ctx: Ctx<'gc>, v: ZcView, row: i64) -> Raisable<Vec<Val<'gc>>> {
    let inner = || -> Result<Vec<Val<'gc>>, String> {
        let r = usize::try_from(row).map_err(|_| "row must be non-negative")?;
        let ov = ctx.fixture::<ZcTable>().get_view(v.id)?;
        let cells = ov.view().materialize_row(r).map_err(|e| e.to_string())?;
        let out = cells
            .into_iter()
            .map(|c| match c {
                CellValue::Null => Val::Null,
                CellValue::Bool(b) => Val::Bool(b),
                CellValue::Int(i) => Val::Int(i),
                CellValue::Float(f) => Val::Float(f),
                CellValue::Str(s) => Val::Str(ctx.intern(&s)),
                CellValue::Bytes(b) => Val::Bytes(ctx.new_bytes(b)),
            })
            .collect();
        Ok(out)
    };
    inner().into()
}

#[native]
#[effects()]
fn view_stats<'gc>(ctx: Ctx<'gc>, v: ZcView) -> Raisable<ZcStats> {
    ctx.fixture::<ZcTable>()
        .get_view(v.id)
        .map(|ov| {
            let s = ov.stats().snapshot();
            ZcStats {
                borrowed_reads: s.borrowed_reads as i64,
                decoded_reads: s.decoded_reads as i64,
                copied_bytes: s.copied_bytes as i64,
                validation_checks: s.validation_checks as i64,
                materialized_rows: s.materialized_rows as i64,
            }
        })
        .into()
}

#[native]
#[effects()]
fn view_close<'gc>(ctx: Ctx<'gc>, v: ZcView) {
    ctx.fixture::<ZcTable>().remove_view(v.id);
}

// --- ZcWriter methods ---

#[native]
#[effects(io)]
fn writer_publish<'gc>(ctx: Ctx<'gc>, w: ZcWriter, payload: Bytes<'gc>) -> Raisable<i64> {
    let inner = || -> Result<i64, String> {
        let t = ctx.fixture::<ZcTable>();
        let mut map = t.writers.borrow_mut();
        let writer = map
            .get_mut(&w.id)
            .ok_or_else(|| format!("zc: unknown or closed writer handle {}", w.id))?;
        let (_, generation) = writer
            .publish(payload.as_slice())
            .map_err(|e| e.to_string())?;
        Ok(generation as i64)
    };
    inner().into()
}

#[native]
#[effects(io)]
fn writer_active_generation<'gc>(ctx: Ctx<'gc>, w: ZcWriter) -> Raisable<Option<i64>> {
    let inner = || -> Result<Option<i64>, String> {
        let t = ctx.fixture::<ZcTable>();
        let map = t.writers.borrow();
        let writer = map
            .get(&w.id)
            .ok_or_else(|| format!("zc: unknown or closed writer handle {}", w.id))?;
        writer
            .active_generation()
            .map(|o| o.map(|g| g as i64))
            .map_err(|e| e.to_string())
    };
    inner().into()
}

#[native]
#[effects(io)]
fn writer_slot_state<'gc>(ctx: Ctx<'gc>, w: ZcWriter, slot: i64) -> Raisable<(i64, i64, i64)> {
    let inner = || -> Result<(i64, i64, i64), String> {
        let s = usize::try_from(slot).map_err(|_| "slot must be non-negative")?;
        let t = ctx.fixture::<ZcTable>();
        let map = t.writers.borrow();
        let writer = map
            .get(&w.id)
            .ok_or_else(|| format!("zc: unknown or closed writer handle {}", w.id))?;
        let (generation, state, readers) = writer.slot_state(s).map_err(|e| e.to_string())?;
        Ok((generation as i64, state as i64, readers as i64))
    };
    inner().into()
}

#[native]
#[effects(io)]
fn writer_close<'gc>(ctx: Ctx<'gc>, w: ZcWriter) {
    ctx.fixture::<ZcTable>().remove_writer(w.id);
}

// --- ZcReader / ZcSnapshot methods ---

#[native]
#[effects(io)]
fn reader_snapshot<'gc>(
    ctx: Ctx<'gc>,
    r: ZcReader,
    schema: ZcSchema,
    layout: Option<String>,
) -> Raisable<ZcSnapshot> {
    let inner = || -> Result<ZcSnapshot, String> {
        let t = ctx.fixture::<ZcTable>();
        let sc = t.get_schema(schema.id)?;
        let lay = parse_opt_layout(layout.as_deref().unwrap_or(""))?;
        let (generation, slot, view) = {
            let map = t.readers.borrow();
            let reader = map
                .get(&r.id)
                .ok_or_else(|| format!("zc: unknown or closed reader handle {}", r.id))?;
            reader
                .acquire_snapshot(&sc, lay, ZcOpenOptions::default())
                .map_err(|e| e.to_string())?
        };
        let v = t.insert_view(view);
        Ok(ZcSnapshot {
            view_id: v.id,
            generation: generation as i64,
            slot: slot as i64,
        })
    };
    inner().into()
}

#[native]
#[effects(io)]
fn reader_close<'gc>(ctx: Ctx<'gc>, r: ZcReader) {
    ctx.fixture::<ZcTable>().remove_reader(r.id);
}

#[native]
#[effects()]
fn snapshot_view<'gc>(_ctx: Ctx<'gc>, snap: ZcSnapshot) -> ZcView {
    ZcView { id: snap.view_id }
}

#[native]
#[effects()]
fn snapshot_generation<'gc>(_ctx: Ctx<'gc>, snap: ZcSnapshot) -> i64 {
    snap.generation
}

#[native]
#[effects()]
fn snapshot_slot<'gc>(_ctx: Ctx<'gc>, snap: ZcSnapshot) -> i64 {
    snap.slot
}

#[native]
#[effects()]
fn snapshot_close<'gc>(ctx: Ctx<'gc>, snap: ZcSnapshot) {
    ctx.fixture::<ZcTable>().remove_view(snap.view_id);
}
