//! Flat `std::Sqlite` — first-class, WAL-safe native SQLite access in Mimas.
//!
//! Preserves everything SQLite excels at without forcing files through a DataFrame
//! or external ORM: B-tree point lookups, FTS5 full-text search, JSON1, R-Tree,
//! recursive CTEs, window functions, schema-as-data introspection, WAL-safe
//! concurrent reads, raw BLOBs, and `sqlite3_deserialize` from in-memory bytes.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use macros::{LinaEnum, LinaStruct, native};
use rusqlite::{
    Connection, MAIN_DB, OpenFlags, ToSql, types::Value as RusqliteValue, types::ValueRef,
};
use vm::conversion::{LinaType, Raisable};
use vm::{Ctx, Val, api::Api};

use super::crypto::{decode_base64_bytes, encode_base64_bytes, to_hex};
use super::path::Path;

/// A handle to an open SQLite database (`std::Sqlite`).
///
/// Construct with `Sqlite::open(path)` (WAL-safe read-only), `Sqlite::open_rw(path)`
/// (explicit read-write opt-in), `Sqlite::memory()` (in-memory database), or
/// `Sqlite::from_bytes(b64)` (read-only in-memory deserialization via `sqlite3_deserialize`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct Sqlite {
    pub id: i64,
}

/// A dynamically typed SQLite cell or bind value (`std::sqlite::SqlValue`).
///
/// BLOB payloads carry standard RFC 4648 base64 so raw bytes pass losslessly
/// through Mimas strings into `std::proto::decode_wire`, `std::archive`, or
/// `Sqlite::from_bytes`.
#[derive(Debug, Clone, PartialEq, LinaEnum)]
pub enum SqlValue {
    Null,
    Int(i64),
    Float(f64),
    Text(String),
    Blob(String),
}

/// Metadata for a table, view, index, or trigger from `sqlite_master`.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct TableInfo {
    pub name: String,
    pub kind: String,
    pub sql: String,
}

/// Column metadata from `PRAGMA table_info(table)`.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct ColumnInfo {
    pub cid: i64,
    pub name: String,
    pub col_type: String,
    pub notnull: bool,
    pub dflt: Option<String>,
    pub pk: i64,
}

/// Index metadata from `PRAGMA index_list(table)` + `PRAGMA index_info(idx)`.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct IndexInfo {
    pub seq: i64,
    pub name: String,
    pub unique: bool,
    pub origin: String,
    pub partial: bool,
    pub columns: Vec<String>,
}

/// Foreign-key metadata from `PRAGMA foreign_key_list(table)`.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct ForeignKeyInfo {
    pub id: i64,
    pub seq: i64,
    pub table: String,
    pub from: String,
    pub to: String,
    pub on_update: String,
    pub on_delete: String,
}

struct SqliteEntry {
    conn: Connection,
    read_only: bool,
    path: String,
}

#[derive(Default)]
pub(crate) struct SqliteTable {
    next_id: Cell<i64>,
    conns: RefCell<HashMap<i64, SqliteEntry>>,
}

impl SqliteTable {
    fn insert(&self, conn: Connection, read_only: bool, path: String) -> Sqlite {
        let id = self.next_id.get() + 1;
        self.next_id.set(id);
        self.conns.borrow_mut().insert(
            id,
            SqliteEntry {
                conn,
                read_only,
                path,
            },
        );
        Sqlite { id }
    }

    fn with_conn<R>(
        &self,
        id: i64,
        f: impl FnOnce(&SqliteEntry) -> Result<R, String>,
    ) -> Result<R, String> {
        let map = self.conns.borrow();
        let entry = map
            .get(&id)
            .ok_or_else(|| format!("sqlite: handle {id} is closed"))?;
        f(entry)
    }

    fn with_conn_mut<R>(
        &self,
        id: i64,
        f: impl FnOnce(&mut SqliteEntry) -> Result<R, String>,
    ) -> Result<R, String> {
        let mut map = self.conns.borrow_mut();
        let entry = map
            .get_mut(&id)
            .ok_or_else(|| format!("sqlite: handle {id} is closed"))?;
        f(entry)
    }

    fn remove(&self, id: i64) {
        self.conns.borrow_mut().remove(&id);
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut std_mod = api.module("std");
        std_mod.add_adt::<Sqlite>();
    }
    {
        let mut m = api.module("std::sqlite");
        m.add_adt::<SqlValue>();
        m.add_adt::<TableInfo>();
        m.add_adt::<ColumnInfo>();
        m.add_adt::<IndexInfo>();
        m.add_adt::<ForeignKeyInfo>();
    }

    // Static constructors on flat `std::Sqlite`
    #[cfg(feature = "dataframe")]
    {
        api.add(__rel_frame);
        api.library.add_source("<std::rel>", include_str!("../rel.lina"));
    }
    api.add_assoc_of::<Sqlite, _, _>("open", sqlite_open);
    api.add_assoc_of::<Sqlite, _, _>("open_rw", sqlite_open_rw);
    api.add_assoc_of::<Sqlite, _, _>("memory", sqlite_memory);
    api.add_assoc_of::<Sqlite, _, _>("from_bytes", sqlite_from_bytes);

    // Schema-as-data introspection methods on `Sqlite`
    api.add_method_named("tables", sqlite_tables);
    api.add_method_named("schema", sqlite_schema);
    api.add_method_named("indexes", sqlite_indexes);
    api.add_method_named("foreign_keys", sqlite_foreign_keys);

    // Query & execution methods on `Sqlite`
    api.add_method_named("query", sqlite_query);
    api.add_method_named("query_one", sqlite_query_one);
    api.add_method_named("scalar", sqlite_scalar);
    api.add_method_named("exec", sqlite_exec);
    api.add_method_named("exec_batch", sqlite_exec_batch);

    // Serialization & handle metadata methods on `Sqlite`
    api.add_method_named("to_bytes", sqlite_to_bytes);
    api.add_method_named("is_read_only", sqlite_is_read_only);
    api.add_method_named("path", sqlite_path);
    api.add_method_named("close", sqlite_close);

    // Ergonomic accessors on `SqlValue`
    api.add_method_named("as_int", sqlval_as_int);
    api.add_method_named("as_float", sqlval_as_float);
    api.add_method_named("as_str", sqlval_as_str);
    api.add_method_named("as_blob", sqlval_as_blob);
    api.add_method_named("as_hex", sqlval_as_hex);
    api.add_method_named("blob_len", sqlval_blob_len);
    api.add_method_named("is_null", sqlval_is_null);
    api.add_method_named("int_or", sqlval_int_or);
    api.add_method_named("float_or", sqlval_float_or);
    api.add_method_named("str_or", sqlval_str_or);
    api.add_method_named("blob_or", sqlval_blob_or);
    api.add_method_named("to_string", sqlval_to_string);
}

fn extract_path<'gc>(ctx: Ctx<'gc>, v: Val<'gc>, fn_name: &str) -> Result<String, String> {
    if let Ok(p) = Path::from_value(ctx, v) {
        return Ok(p.0);
    }
    if let Some(s) = v.as_str() {
        return Ok(s.as_str().to_string());
    }
    Err(format!("{fn_name} expects a Path or str"))
}

fn quote_ident(name: &str) -> String {
    format!("\"{}\"", name.replace('"', "\"\""))
}

fn value_ref_to_sql_value(v: ValueRef<'_>) -> SqlValue {
    match v {
        ValueRef::Null => SqlValue::Null,
        ValueRef::Integer(i) => SqlValue::Int(i),
        ValueRef::Real(f) => SqlValue::Float(f),
        ValueRef::Text(bytes) => SqlValue::Text(String::from_utf8_lossy(bytes).into_owned()),
        ValueRef::Blob(bytes) => SqlValue::Blob(encode_base64_bytes(bytes)),
    }
}

// SQLite changes a bound NaN to NULL before it evaluates CHECK constraints.
fn finite_parameter(value: f64) -> Result<RusqliteValue, String> {
    if value.is_finite() {
        Ok(RusqliteValue::Real(value))
    } else {
        Err("SQLite requires a finite float parameter".into())
    }
}

fn mimas_val_to_rusqlite<'gc>(ctx: Ctx<'gc>, v: Val<'gc>) -> Result<RusqliteValue, String> {
    match v {
        Val::Null => Ok(RusqliteValue::Null),
        Val::Bool(b) => Ok(RusqliteValue::Integer(if b { 1 } else { 0 })),
        Val::Int(i) => Ok(RusqliteValue::Integer(i)),
        Val::Float(f) => finite_parameter(f),
        Val::Str(s) => Ok(RusqliteValue::Text(s.as_str().to_string())),
        other => {
            if let Ok(sv) = SqlValue::from_value(ctx, other) {
                return match sv {
                    SqlValue::Null => Ok(RusqliteValue::Null),
                    SqlValue::Int(i) => Ok(RusqliteValue::Integer(i)),
                    SqlValue::Float(f) => finite_parameter(f),
                    SqlValue::Text(s) => Ok(RusqliteValue::Text(s)),
                    SqlValue::Blob(b64) => Ok(RusqliteValue::Blob(decode_base64_bytes(&b64)?)),
                };
            }
            if let Ok(p) = Path::from_value(ctx, other) {
                return Ok(RusqliteValue::Text(p.0));
            }
            Err(format!(
                "sqlite: unsupported SQL parameter value (expected int, float, str, bool, null, Path, or SqlValue)"
            ))
        }
    }
}

enum BoundParams {
    Positional(Vec<RusqliteValue>),
    Named(Vec<(String, RusqliteValue)>),
}

fn extract_params<'gc>(
    ctx: Ctx<'gc>,
    params: Option<vm::anon::T<'gc>>,
) -> Result<BoundParams, String> {
    let Some(raw) = params else {
        return Ok(BoundParams::Positional(Vec::new()));
    };
    let v = raw.0;
    if v == Val::Null {
        return Ok(BoundParams::Positional(Vec::new()));
    }
    if v.is_seq() {
        let arr = v
            .as_untyped_array(ctx)
            .ok_or_else(|| "sqlite: failed to read parameter sequence".to_string())?;
        let items: Vec<Val<'gc>> = arr.0.borrow().iter().copied().collect();
        let mut out = Vec::with_capacity(items.len());
        for item in items {
            out.push(mimas_val_to_rusqlite(ctx, item)?);
        }
        return Ok(BoundParams::Positional(out));
    }
    if let Some(dict) = v.as_dict() {
        let entries: Vec<(Val<'gc>, Val<'gc>)> =
            dict.0.borrow().iter().map(|(&k, &v)| (k, v)).collect();
        let mut out = Vec::with_capacity(entries.len());
        for (k, val) in entries {
            let key_str = k
                .as_str()
                .ok_or_else(|| "sqlite: named parameter dict keys must be strings".to_string())?;
            let key = key_str.as_str();
            let param_name = if key.starts_with(':') || key.starts_with('@') || key.starts_with('$')
            {
                key.to_string()
            } else {
                format!(":{key}")
            };
            out.push((param_name, mimas_val_to_rusqlite(ctx, val)?));
        }
        return Ok(BoundParams::Named(out));
    }
    Err("sqlite: params must be a list, tuple, dict, or null".into())
}

fn run_query_rows(
    conn: &Connection,
    sql: &str,
    bound: &BoundParams,
) -> Result<Vec<HashMap<String, SqlValue>>, String> {
    let mut stmt = conn
        .prepare(sql)
        .map_err(|e| format!("sqlite prepare error: {e}"))?;
    let col_names: Vec<String> = stmt
        .column_names()
        .into_iter()
        .map(str::to_string)
        .collect();
    let map_row = |row: &rusqlite::Row<'_>| -> rusqlite::Result<HashMap<String, SqlValue>> {
        let mut rec = HashMap::with_capacity(col_names.len());
        for (i, name) in col_names.iter().enumerate() {
            let val = value_ref_to_sql_value(row.get_ref(i)?);
            rec.insert(name.clone(), val);
        }
        Ok(rec)
    };
    let mut out = Vec::new();
    match bound {
        BoundParams::Positional(vals) => {
            let rows = stmt
                .query_map(rusqlite::params_from_iter(vals.iter()), map_row)
                .map_err(|e| format!("sqlite query error: {e}"))?;
            for r in rows {
                out.push(r.map_err(|e| format!("sqlite row error: {e}"))?);
            }
        }
        BoundParams::Named(pairs) => {
            let refs: Vec<(&str, &dyn ToSql)> = pairs
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn ToSql))
                .collect();
            let rows = stmt
                .query_map(refs.as_slice(), map_row)
                .map_err(|e| format!("sqlite query error: {e}"))?;
            for r in rows {
                out.push(r.map_err(|e| format!("sqlite row error: {e}"))?);
            }
        }
    }
    Ok(out)
}

fn run_scalar(conn: &Connection, sql: &str, bound: &BoundParams) -> Result<SqlValue, String> {
    let mut stmt = conn
        .prepare(sql)
        .map_err(|e| format!("sqlite prepare error: {e}"))?;
    let map_first = |row: &rusqlite::Row<'_>| -> rusqlite::Result<SqlValue> {
        Ok(value_ref_to_sql_value(row.get_ref(0)?))
    };
    let res = match bound {
        BoundParams::Positional(vals) => {
            let mut rows = stmt
                .query_map(rusqlite::params_from_iter(vals.iter()), map_first)
                .map_err(|e| format!("sqlite scalar error: {e}"))?;
            match rows.next() {
                Some(Ok(v)) => v,
                Some(Err(e)) => return Err(format!("sqlite scalar row error: {e}")),
                None => SqlValue::Null,
            }
        }
        BoundParams::Named(pairs) => {
            let refs: Vec<(&str, &dyn ToSql)> = pairs
                .iter()
                .map(|(k, v)| (k.as_str(), v as &dyn ToSql))
                .collect();
            let mut rows = stmt
                .query_map(refs.as_slice(), map_first)
                .map_err(|e| format!("sqlite scalar error: {e}"))?;
            match rows.next() {
                Some(Ok(v)) => v,
                Some(Err(e)) => return Err(format!("sqlite scalar row error: {e}")),
                None => SqlValue::Null,
            }
        }
    };
    Ok(res)
}

// ── Static constructors on `std::Sqlite` ──────────────────────────────────────

/// Opens a SQLite database file in WAL-safe read-only mode (`SQLITE_OPEN_READ_ONLY`,
/// `PRAGMA query_only = ON`, `PRAGMA busy_timeout = 2000`, `PRAGMA trusted_schema = OFF`).
/// Accepts a `Path` or `str`. Write attempts via `.exec` or SQL DML are hard-denied.
#[native]
#[effects(io)]
fn sqlite_open<'gc>(ctx: Ctx<'gc>, path: Val<'gc>) -> Raisable<Sqlite> {
    let inner = || -> Result<Sqlite, String> {
        let p = extract_path(ctx, path, "Sqlite::open")?;
        let flags = OpenFlags::SQLITE_OPEN_READ_ONLY | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&p, flags)
            .map_err(|e| format!("Sqlite::open({p:?}): {e}"))?;
        conn.execute_batch(
            "PRAGMA query_only = ON; PRAGMA busy_timeout = 2000; PRAGMA trusted_schema = OFF; PRAGMA foreign_keys = ON;",
        )
        .map_err(|e| format!("Sqlite::open({p:?}) pragma setup: {e}"))?;
        Ok(ctx.fixture::<SqliteTable>().insert(conn, true, p))
    };
    inner().into()
}

/// Opens (or creates) a SQLite database file in read-write mode (`PRAGMA busy_timeout = 2000`,
/// `PRAGMA trusted_schema = OFF`, `PRAGMA foreign_keys = ON`). Accepts a `Path` or `str`.
#[native]
#[effects(io)]
fn sqlite_open_rw<'gc>(ctx: Ctx<'gc>, path: Val<'gc>) -> Raisable<Sqlite> {
    let inner = || -> Result<Sqlite, String> {
        let p = extract_path(ctx, path, "Sqlite::open_rw")?;
        let flags = OpenFlags::SQLITE_OPEN_READ_WRITE
            | OpenFlags::SQLITE_OPEN_CREATE
            | OpenFlags::SQLITE_OPEN_NO_MUTEX;
        let conn = Connection::open_with_flags(&p, flags)
            .map_err(|e| format!("Sqlite::open_rw({p:?}): {e}"))?;
        conn.execute_batch(
            "PRAGMA busy_timeout = 2000; PRAGMA trusted_schema = OFF; PRAGMA foreign_keys = ON;",
        )
        .map_err(|e| format!("Sqlite::open_rw({p:?}) pragma setup: {e}"))?;
        Ok(ctx.fixture::<SqliteTable>().insert(conn, false, p))
    };
    inner().into()
}

/// Opens a fresh in-memory SQLite database (writable, with FTS5, JSON1, R-Tree, and CTEs).
#[native]
fn sqlite_memory<'gc>(ctx: Ctx<'gc>) -> Raisable<Sqlite> {
    let inner = || -> Result<Sqlite, String> {
        let conn = Connection::open_in_memory().map_err(|e| format!("Sqlite::memory(): {e}"))?;
        conn.execute_batch("PRAGMA trusted_schema = OFF; PRAGMA foreign_keys = ON;")
            .map_err(|e| format!("Sqlite::memory() pragma setup: {e}"))?;
        Ok(ctx
            .fixture::<SqliteTable>()
            .insert(conn, false, ":memory:".into()))
    };
    inner().into()
}

/// Deserializes a base64-encoded SQLite database file directly into a read-only in-memory
/// connection using `sqlite3_deserialize` — ideal for `.apkg` / zipped SQLite blobs.
#[native]
fn sqlite_from_bytes<'gc>(ctx: Ctx<'gc>, b64: &str) -> Raisable<Sqlite> {
    let inner = || -> Result<Sqlite, String> {
        let bytes = decode_base64_bytes(b64)
            .map_err(|e| format!("Sqlite::from_bytes: invalid base64: {e}"))?;
        if bytes.is_empty() {
            return Err("Sqlite::from_bytes: empty database buffer".into());
        }
        let mut conn = Connection::open_in_memory()
            .map_err(|e| format!("Sqlite::from_bytes: open_in_memory: {e}"))?;
        conn.deserialize_read_exact(MAIN_DB, &bytes[..], bytes.len(), true)
            .map_err(|e| format!("Sqlite::from_bytes: deserialize failed: {e}"))?;
        conn.execute_batch(
            "PRAGMA query_only = ON; PRAGMA trusted_schema = OFF; PRAGMA foreign_keys = ON;",
        )
        .map_err(|e| format!("Sqlite::from_bytes: pragma setup: {e}"))?;
        Ok(ctx
            .fixture::<SqliteTable>()
            .insert(conn, true, ":bytes:".into()))
    };
    inner().into()
}

// ── Schema-as-data introspection ──────────────────────────────────────────────

/// Lists user tables and views from `sqlite_master` (`name`, `kind`, `sql`), ordered by name.
#[native]
fn sqlite_tables<'gc>(ctx: Ctx<'gc>, db: Sqlite) -> Raisable<Vec<TableInfo>> {
    ctx.fixture::<SqliteTable>()
        .with_conn(db.id, |entry| {
            let mut stmt = entry
                .conn
                .prepare(
                    "SELECT name, type, COALESCE(sql, '') \
                     FROM sqlite_master \
                     WHERE type IN ('table', 'view') AND name NOT LIKE 'sqlite_%' \
                     ORDER BY name",
                )
                .map_err(|e| format!("sqlite tables: {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(TableInfo {
                        name: row.get(0)?,
                        kind: row.get(1)?,
                        sql: row.get(2)?,
                    })
                })
                .map_err(|e| format!("sqlite tables query: {e}"))?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r.map_err(|e| format!("sqlite tables row: {e}"))?);
            }
            Ok(out)
        })
        .into()
}

/// Returns column metadata (`PRAGMA table_info`) for `table`.
#[native]
fn sqlite_schema<'gc>(ctx: Ctx<'gc>, db: Sqlite, table: &str) -> Raisable<Vec<ColumnInfo>> {
    ctx.fixture::<SqliteTable>()
        .with_conn(db.id, |entry| {
            let sql = format!("PRAGMA table_info({})", quote_ident(table));
            let mut stmt = entry
                .conn
                .prepare(&sql)
                .map_err(|e| format!("sqlite schema({table:?}): {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    let notnull_int: i64 = row.get(3)?;
                    Ok(ColumnInfo {
                        cid: row.get(0)?,
                        name: row.get(1)?,
                        col_type: row.get(2)?,
                        notnull: notnull_int != 0,
                        dflt: row.get(4)?,
                        pk: row.get(5)?,
                    })
                })
                .map_err(|e| format!("sqlite schema({table:?}) query: {e}"))?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r.map_err(|e| format!("sqlite schema({table:?}) row: {e}"))?);
            }
            Ok(out)
        })
        .into()
}

/// Returns index metadata (`PRAGMA index_list` + `PRAGMA index_info`) for `table`.
#[native]
fn sqlite_indexes<'gc>(ctx: Ctx<'gc>, db: Sqlite, table: &str) -> Raisable<Vec<IndexInfo>> {
    ctx.fixture::<SqliteTable>()
        .with_conn(db.id, |entry| {
            let sql = format!("PRAGMA index_list({})", quote_ident(table));
            let mut stmt = entry
                .conn
                .prepare(&sql)
                .map_err(|e| format!("sqlite indexes({table:?}): {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    let unique_int: i64 = row.get(2)?;
                    let partial_int: i64 = row.get(4)?;
                    Ok((
                        row.get::<_, i64>(0)?,
                        row.get::<_, String>(1)?,
                        unique_int != 0,
                        row.get::<_, String>(3)?,
                        partial_int != 0,
                    ))
                })
                .map_err(|e| format!("sqlite indexes({table:?}) query: {e}"))?;
            let mut out = Vec::new();
            for r in rows {
                let (seq, name, unique, origin, partial) =
                    r.map_err(|e| format!("sqlite indexes({table:?}) row: {e}"))?;
                let info_sql = format!("PRAGMA index_info({})", quote_ident(&name));
                let mut info_stmt = entry
                    .conn
                    .prepare(&info_sql)
                    .map_err(|e| format!("sqlite index_info({name:?}): {e}"))?;
                let col_rows = info_stmt
                    .query_map([], |r| r.get::<_, Option<String>>(2))
                    .map_err(|e| format!("sqlite index_info({name:?}) query: {e}"))?;
                let mut columns = Vec::new();
                for c in col_rows {
                    let col = c.map_err(|e| format!("sqlite index_info({name:?}) row: {e}"))?;
                    columns.push(col.unwrap_or_else(|| "<expr>".into()));
                }
                out.push(IndexInfo {
                    seq,
                    name,
                    unique,
                    origin,
                    partial,
                    columns,
                });
            }
            Ok(out)
        })
        .into()
}

/// Returns foreign-key metadata (`PRAGMA foreign_key_list`) for `table`.
#[native]
fn sqlite_foreign_keys<'gc>(
    ctx: Ctx<'gc>,
    db: Sqlite,
    table: &str,
) -> Raisable<Vec<ForeignKeyInfo>> {
    ctx.fixture::<SqliteTable>()
        .with_conn(db.id, |entry| {
            let sql = format!("PRAGMA foreign_key_list({})", quote_ident(table));
            let mut stmt = entry
                .conn
                .prepare(&sql)
                .map_err(|e| format!("sqlite foreign_keys({table:?}): {e}"))?;
            let rows = stmt
                .query_map([], |row| {
                    Ok(ForeignKeyInfo {
                        id: row.get(0)?,
                        seq: row.get(1)?,
                        table: row.get(2)?,
                        from: row.get(3)?,
                        to: row.get::<_, Option<String>>(4)?.unwrap_or_default(),
                        on_update: row.get(5)?,
                        on_delete: row.get(6)?,
                    })
                })
                .map_err(|e| format!("sqlite foreign_keys({table:?}) query: {e}"))?;
            let mut out = Vec::new();
            for r in rows {
                out.push(r.map_err(|e| format!("sqlite foreign_keys({table:?}) row: {e}"))?);
            }
            Ok(out)
        })
        .into()
}

// Preserve column order and types even for an empty grouped result. A table
// literal cannot infer a dtype from an empty array.
#[cfg(feature = "dataframe")]
#[native]
fn __rel_frame<'gc>(
    ctx: Ctx<'gc>,
    rows: Vec<HashMap<String, SqlValue>>,
    key: &str,
    metrics: Vec<String>,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::{Column, DataFrame};
    let build = || -> Result<_, String> {
        let keys = rows.iter().map(|row| match row.get(key) {
            Some(SqlValue::Text(s)) => Ok(s.as_str()),
            _ => Err(format!("expected text group key {key}")),
        }).collect::<Result<Vec<_>, _>>()?;
        let mut columns = vec![Column::new(key.into(), keys)];
        for name in metrics {
            let values = rows.iter().map(|row| match row.get(&name) {
                Some(SqlValue::Int(n)) => Ok(*n),
                _ => Err(format!("expected integer aggregate {name}")),
            }).collect::<Result<Vec<_>, _>>()?;
            columns.push(Column::new(name.into(), values));
        }
        DataFrame::new_infer_height(columns)
            .map(|df| ctx.new_dataframe(df))
            .map_err(|e| e.to_string())
    };
    build().into()
}

// ── Query & execution methods ─────────────────────────────────────────────────

/// Executes a parameterized SQL query and returns all rows as `{col: SqlValue}` dicts.
/// `params` is optional and accepts a list, heterogeneous tuple, named dict, or `null`.
#[native]
fn sqlite_query<'gc>(
    ctx: Ctx<'gc>,
    db: Sqlite,
    sql: &str,
    params: Option<vm::anon::T<'gc>>,
) -> Raisable<Vec<HashMap<String, SqlValue>>> {
    let inner = || -> Result<Vec<HashMap<String, SqlValue>>, String> {
        let bound = extract_params(ctx, params)?;
        ctx.fixture::<SqliteTable>()
            .with_conn(db.id, |entry| run_query_rows(&entry.conn, sql, &bound))
    };
    inner().into()
}

/// Executes a parameterized SQL query and returns the first row as `{col: SqlValue}`, or `null`.
#[native]
fn sqlite_query_one<'gc>(
    ctx: Ctx<'gc>,
    db: Sqlite,
    sql: &str,
    params: Option<vm::anon::T<'gc>>,
) -> Raisable<Option<HashMap<String, SqlValue>>> {
    let inner = || -> Result<Option<HashMap<String, SqlValue>>, String> {
        let bound = extract_params(ctx, params)?;
        let rows = ctx
            .fixture::<SqliteTable>()
            .with_conn(db.id, |entry| run_query_rows(&entry.conn, sql, &bound))?;
        Ok(rows.into_iter().next())
    };
    inner().into()
}

/// Executes a parameterized SQL query and returns the first column of the first row
/// (or `SqlValue::Null` when no rows match).
#[native]
fn sqlite_scalar<'gc>(
    ctx: Ctx<'gc>,
    db: Sqlite,
    sql: &str,
    params: Option<vm::anon::T<'gc>>,
) -> Raisable<SqlValue> {
    let inner = || -> Result<SqlValue, String> {
        let bound = extract_params(ctx, params)?;
        ctx.fixture::<SqliteTable>()
            .with_conn(db.id, |entry| run_scalar(&entry.conn, sql, &bound))
    };
    inner().into()
}

/// Executes a parameterized DDL/DML statement and returns the number of changed rows.
/// Hard-denied on read-only handles opened via `Sqlite::open` or `Sqlite::from_bytes`.
#[native]
fn sqlite_exec<'gc>(
    ctx: Ctx<'gc>,
    db: Sqlite,
    sql: &str,
    params: Option<vm::anon::T<'gc>>,
) -> Raisable<i64> {
    let inner = || -> Result<i64, String> {
        let bound = extract_params(ctx, params)?;
        ctx.fixture::<SqliteTable>().with_conn(db.id, |entry| {
            if entry.read_only {
                return Err(
                    "sqlite: exec denied on read-only connection (use Sqlite::open_rw or Sqlite::memory)"
                        .into(),
                );
            }
            let changed = match &bound {
                BoundParams::Positional(vals) => entry
                    .conn
                    .execute(sql, rusqlite::params_from_iter(vals.iter()))
                    .map_err(|e| format!("sqlite exec error: {e}"))?,
                BoundParams::Named(pairs) => {
                    let refs: Vec<(&str, &dyn ToSql)> = pairs
                        .iter()
                        .map(|(k, v)| (k.as_str(), v as &dyn ToSql))
                        .collect();
                    entry
                        .conn
                        .execute(sql, refs.as_slice())
                        .map_err(|e| format!("sqlite exec error: {e}"))?
                }
            };
            Ok(changed as i64)
        })
    };
    inner().into()
}

/// Executes one or more semicolon-separated SQL statements (e.g. schema DDL).
/// Hard-denied on read-only handles opened via `Sqlite::open` or `Sqlite::from_bytes`.
#[native]
fn sqlite_exec_batch<'gc>(ctx: Ctx<'gc>, db: Sqlite, sql: &str) -> Raisable<()> {
    ctx.fixture::<SqliteTable>()
        .with_conn(db.id, |entry| {
            if entry.read_only {
                return Err(
                    "sqlite: exec_batch denied on read-only connection (use Sqlite::open_rw or Sqlite::memory)"
                        .into(),
                );
            }
            entry
                .conn
                .execute_batch(sql)
                .map_err(|e| format!("sqlite exec_batch error: {e}"))
        })
        .into()
}

// ── Serialization & metadata ──────────────────────────────────────────────────

/// Serializes the main SQLite database into a base64-encoded byte buffer via `sqlite3_serialize`.
#[native]
fn sqlite_to_bytes<'gc>(ctx: Ctx<'gc>, db: Sqlite) -> Raisable<String> {
    ctx.fixture::<SqliteTable>()
        .with_conn_mut(db.id, |entry| {
            let data = entry
                .conn
                .serialize(MAIN_DB)
                .map_err(|e| format!("sqlite to_bytes error: {e}"))?;
            Ok(encode_base64_bytes(&data))
        })
        .into()
}

/// Returns `true` if this handle was opened read-only (`Sqlite::open` or `Sqlite::from_bytes`).
#[native]
fn sqlite_is_read_only<'gc>(ctx: Ctx<'gc>, db: Sqlite) -> bool {
    ctx.fixture::<SqliteTable>()
        .with_conn(db.id, |e| Ok(e.read_only))
        .unwrap_or(true)
}

/// Returns the path string (`":memory:"` or `":bytes:"` for in-memory handles).
#[native]
fn sqlite_path<'gc>(ctx: Ctx<'gc>, db: Sqlite) -> String {
    ctx.fixture::<SqliteTable>()
        .with_conn(db.id, |e| Ok(e.path.clone()))
        .unwrap_or_else(|_| "<closed>".into())
}

/// Closes the SQLite handle and releases its underlying connection.
#[native]
fn sqlite_close<'gc>(ctx: Ctx<'gc>, db: Sqlite) {
    ctx.fixture::<SqliteTable>().remove(db.id);
}

// ── SqlValue ergonomic methods ────────────────────────────────────────────────

#[native]
fn sqlval_as_int(v: SqlValue) -> Option<i64> {
    match v {
        SqlValue::Int(i) => Some(i),
        _ => None,
    }
}

#[native]
fn sqlval_as_float(v: SqlValue) -> Option<f64> {
    match v {
        SqlValue::Float(f) => Some(f),
        SqlValue::Int(i) => Some(i as f64),
        _ => None,
    }
}

#[native]
fn sqlval_as_str(v: SqlValue) -> Option<String> {
    match v {
        SqlValue::Text(s) => Some(s),
        _ => None,
    }
}

/// Returns the base64 payload of a `SqlValue::Blob`, or `null` for other variants.
#[native]
fn sqlval_as_blob(v: SqlValue) -> Option<String> {
    match v {
        SqlValue::Blob(b64) => Some(b64),
        _ => None,
    }
}

/// Returns the lowercase hex encoding of a `SqlValue::Blob`, or `null` for other variants.
#[native]
fn sqlval_as_hex(v: SqlValue) -> Option<String> {
    match v {
        SqlValue::Blob(b64) => decode_base64_bytes(&b64).ok().map(|b| to_hex(&b)),
        _ => None,
    }
}

/// Returns the raw byte length of a `SqlValue::Blob`, or `null` for other variants.
#[native]
fn sqlval_blob_len(v: SqlValue) -> Option<i64> {
    match v {
        SqlValue::Blob(b64) => decode_base64_bytes(&b64).ok().map(|b| b.len() as i64),
        _ => None,
    }
}

#[native]
fn sqlval_is_null(v: SqlValue) -> bool {
    matches!(v, SqlValue::Null)
}

#[native]
fn sqlval_int_or(v: SqlValue, default: i64) -> i64 {
    match v {
        SqlValue::Int(i) => i,
        SqlValue::Float(f) => f as i64,
        _ => default,
    }
}

#[native]
fn sqlval_float_or(v: SqlValue, default: f64) -> f64 {
    match v {
        SqlValue::Float(f) => f,
        SqlValue::Int(i) => i as f64,
        _ => default,
    }
}

#[native]
fn sqlval_str_or(v: SqlValue, default: &str) -> String {
    match v {
        SqlValue::Text(s) => s,
        _ => default.to_string(),
    }
}

#[native]
fn sqlval_blob_or(v: SqlValue, default: &str) -> String {
    match v {
        SqlValue::Blob(b64) => b64,
        _ => default.to_string(),
    }
}

#[native]
fn sqlval_to_string(v: SqlValue) -> String {
    match v {
        SqlValue::Null => "null".into(),
        SqlValue::Int(i) => i.to_string(),
        SqlValue::Float(f) => f.to_string(),
        SqlValue::Text(s) => s,
        SqlValue::Blob(b64) => {
            let n = decode_base64_bytes(&b64).map(|b| b.len()).unwrap_or(0);
            format!("<blob:{n}B>")
        }
    }
}
