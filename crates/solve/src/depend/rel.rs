//! Relational output schema inference and static checking for `query rel` across
//! both `DataFrame` (Polars) and `Sqlite` backends.
//!
//! Preserves parameter binding, mandatory `Scoped.scope` predicates, identifier validation,
//! and enum allowlist decoding. Runtime-only column choices remain [`Evidence::Dynamic`] and
//! continue to require runtime validation in `std::rel`.

use std::collections::BTreeMap;
use std::rc::Rc;

use parse::{
    Access, Ast, Call, Expr, ExprKind, Function, Item, ItemKind, Literal, NodeId, Stmt, StmtKind,
    components::{Pat, PatKind},
};
use shared::Ty;

use crate::{
    FxHashMap, FxHashSet, Solver,
    components::{DecId, DecKind, TyExt},
};

use super::core::{Evidence, Val};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum RelColKind {
    Int,
    Float,
    Str,
    Bool,
    Unknown,
}

impl RelColKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Int => "int",
            Self::Float => "float",
            Self::Str => "str",
            Self::Bool => "bool",
            Self::Unknown => "unknown",
        }
    }

    pub fn from_ty(ty: &Ty) -> Self {
        match ty.ungraded() {
            Ty::Int => Self::Int,
            Ty::Float => Self::Float,
            Ty::Str => Self::Str,
            Ty::Bool => Self::Bool,
            _ => Self::Unknown,
        }
    }

    pub fn to_ty(self) -> Option<Ty> {
        match self {
            Self::Int => Some(Ty::Int),
            Self::Float => Some(Ty::Float),
            Self::Str => Some(Ty::Str),
            Self::Bool => Some(Ty::Bool),
            Self::Unknown => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RelSchema {
    pub cols: BTreeMap<String, RelColKind>,
    pub closed: bool,
}

impl RelSchema {
    pub fn from_frame_schema(fs: &crate::frames::FrameSchema) -> Self {
        let mut cols = BTreeMap::new();
        for (name, col) in &fs.cols {
            let kind = col
                .ty
                .as_ref()
                .map(RelColKind::from_ty)
                .unwrap_or(RelColKind::Unknown);
            cols.insert(name.clone(), kind);
        }
        Self {
            cols,
            closed: fs.closed,
        }
    }

    pub fn to_core_val(&self) -> Val {
        let entries = self
            .cols
            .iter()
            .map(|(k, v)| Val::Record(vec![("name".into(), Val::Sym(k.clone())), ("type".into(), Val::Sym(v.as_str().into()))]))
            .collect();
        Val::Record(vec![("cols".into(), Val::Seq(entries)), ("closed".into(), Val::Bool(self.closed))])
    }

    pub fn col_names(&self) -> String {
        self.cols
            .iter()
            .map(|(k, v)| format!("{k}: {}", v.as_str()))
            .collect::<Vec<_>>()
            .join(", ")
    }
}

/// Exact identifier rule matching `crates/library/src/rel.lina`: `[A-Za-z_][A-Za-z0-9_]*`.
pub(crate) fn is_valid_rel_ident(name: &str) -> bool {
    let mut chars = name.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    if !(first.is_ascii_alphabetic() || first == '_') {
        return false;
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// Infer the closed output schema of a `query rel` block from its syntactic alias and metrics.
/// Shared by both `frames.rs` (for instant `rows.pull(...)` refinement) and `depend`.
pub(crate) fn infer_rel_output_schema(
    label: &str,
    metrics: &[(String, String, String)],
) -> crate::frames::FrameSchema {
    let mut cols = crate::FxIndexMap::default();
    cols.insert(
        label.to_string(),
        crate::frames::FrameCol {
            ty: Some(Ty::Str),
            dim: None,
        },
    );
    for (name, _, _) in metrics {
        cols.insert(
            name.clone(),
            crate::frames::FrameCol {
                ty: Some(Ty::Int),
                dim: None,
            },
        );
    }
    crate::frames::FrameSchema { cols, closed: true }
}

/// Checked variant used by `frames.rs` before stamping a closed output schema onto a
/// `std::rel::__rel_query` call: validates identifiers, aggregate operations, non-empty
/// metric list, and case-insensitive uniqueness of output column names.
pub(crate) fn infer_rel_output_schema_checked(
    label: &str,
    metrics: &[(String, String, String)],
) -> Option<crate::frames::FrameSchema> {
    if !is_valid_rel_ident(label) || metrics.is_empty() {
        return None;
    }
    let mut seen_lower = vec![label.to_ascii_lowercase()];
    for (name, op, column) in metrics {
        if !is_valid_rel_ident(name)
            || !is_valid_rel_ident(column)
            || !matches!(op.as_str(), "sum" | "min" | "max")
        {
            return None;
        }
        let lower = name.to_ascii_lowercase();
        if seen_lower.contains(&lower) {
            return None;
        }
        seen_lower.push(lower);
    }
    Some(infer_rel_output_schema(label, metrics))
}

/// A single statically known predicate descriptor from `std::rel::Predicate`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RelPredicateInfo {
    pub columns: Evidence<Vec<String>>,
    pub expected_kind: RelColKind,
}

/// Inputs to elaborate one `query rel { ... }` call.
#[derive(Clone, Debug)]
pub(crate) struct RelQueryPlan {
    pub table_name: Evidence<String>,
    pub source_schema: Evidence<RelSchema>,
    pub filters: Vec<RelPredicateInfo>,
    /// Static single column name or finite allowlist set (e.g. from a pure enum `match`).
    pub key_columns: Evidence<Vec<String>>,
    pub label: String,
    pub metrics: Vec<(String, String, String)>,
    pub order: Vec<String>,
    pub has_dynamic_order: bool,
}

/// Outcome of elaborating a `query rel` plan.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct RelOutputInfo {
    pub schema: RelSchema,
    pub requires_runtime_check: bool,
}

/// Validate a `query rel` plan across both Polars and SQLite backends.
/// Never fabricates static evidence for dynamic columns or untrusted schemas.
pub(crate) fn check_rel_query(plan: &RelQueryPlan) -> Result<RelOutputInfo, String> {
    if !is_valid_rel_ident(&plan.label) {
        return Err(format!("invalid query group label identifier `{}`", plan.label));
    }
    if plan.metrics.is_empty() {
        return Err("grouped relational query must declare at least one aggregate metric".to_string());
    }
    if let Evidence::Static(table) = &plan.table_name
        && table != "<frame>"
        && !is_valid_rel_ident(table)
    {
        return Err(format!("invalid query table identifier `{table}`"));
    }

    let mut outputs = vec![plan.label.clone()];
    let mut seen_lower = vec![plan.label.to_ascii_lowercase()];
    let mut out_cols = BTreeMap::new();
    out_cols.insert(plan.label.clone(), RelColKind::Str);

    let mut requires_runtime_check = false;

    for (name, op, column) in &plan.metrics {
        if !is_valid_rel_ident(name) {
            return Err(format!("invalid query aggregate name `{name}`"));
        }
        if !is_valid_rel_ident(column) {
            return Err(format!("invalid query aggregate source column `{column}`"));
        }
        if !matches!(op.as_str(), "sum" | "min" | "max") {
            return Err(format!(
                "unsupported relational aggregate `{op}` (expected `sum`, `min`, or `max`)"
            ));
        }
        if let Evidence::Static(keys) = &plan.key_columns
            && keys.iter().any(|k| k == name)
        {
            return Err(format!(
                "aggregate column `{name}` collides with group key column `{name}`"
            ));
        }
        let lower = name.to_ascii_lowercase();
        if seen_lower.contains(&lower) {
            return Err(format!("duplicate query output column `{name}`"));
        }
        outputs.push(name.clone());
        seen_lower.push(lower);
        out_cols.insert(name.clone(), RelColKind::Int);
    }

    if plan.has_dynamic_order {
        requires_runtime_check = true;
    } else {
        for sort_col in &plan.order {
            if !outputs.contains(sort_col) {
                return Err(format!(
                    "unknown sort column `{sort_col}` in `query rel` (available: {})",
                    outputs.join(", ")
                ));
            }
        }
    }

    // Check group key allowlist / literal against source schema when both are static.
    match &plan.key_columns {
        Evidence::Static(keys) => {
            for k in keys {
                if !is_valid_rel_ident(k) {
                    return Err(format!("invalid query group key identifier `{k}`"));
                }
            }
            if let Evidence::Static(src) = &plan.source_schema {
                for k in keys {
                    match src.cols.get(k) {
                        Some(RelColKind::Str | RelColKind::Unknown) => {}
                        Some(other) => {
                            return Err(format!(
                                "query group key `{k}` must be `str`, found `{}`",
                                other.as_str()
                            ));
                        }
                        None if src.closed => {
                            return Err(format!(
                                "query group key `{k}` is missing from source schema ({})",
                                src.col_names()
                            ));
                        }
                        None => requires_runtime_check = true,
                    }
                }
            } else {
                requires_runtime_check = true;
            }
        }
        Evidence::Dynamic { .. } => {
            requires_runtime_check = true;
        }
    }

    // Check aggregate source columns against static source schema.
    if let Evidence::Static(src) = &plan.source_schema {
        for (_, op, column) in &plan.metrics {
            match src.cols.get(column) {
                Some(RelColKind::Int | RelColKind::Unknown) => {}
                Some(other) => {
                    return Err(format!(
                        "query aggregate `{op}({column})` requires an `int` column, found `{}`",
                        other.as_str()
                    ));
                }
                None if src.closed => {
                    return Err(format!(
                        "query aggregate column `{column}` is missing from source schema ({})",
                        src.col_names()
                    ));
                }
                None => requires_runtime_check = true,
            }
        }
    } else {
        requires_runtime_check = true;
    }

    // Check scope and filter predicate columns against static source schema.
    for pred in &plan.filters {
        match &pred.columns {
            Evidence::Static(cols) => {
                for c in cols {
                    if !is_valid_rel_ident(c) {
                        return Err(format!("invalid query predicate column identifier `{c}`"));
                    }
                }
                if let Evidence::Static(src) = &plan.source_schema {
                    for c in cols {
                        match src.cols.get(c) {
                            Some(actual)
                                if *actual == RelColKind::Unknown
                                    || pred.expected_kind == RelColKind::Unknown
                                    || *actual == pred.expected_kind => {}
                            Some(actual) => {
                                return Err(format!(
                                    "query predicate on `{c}` expects `{}`, found `{}`",
                                    pred.expected_kind.as_str(),
                                    actual.as_str()
                                ));
                            }
                            None if src.closed => {
                                return Err(format!(
                                    "query predicate column `{c}` is missing from source schema ({})",
                                    src.col_names()
                                ));
                            }
                            None => requires_runtime_check = true,
                        }
                    }
                } else {
                    requires_runtime_check = true;
                }
            }
            Evidence::Dynamic { .. } => {
                requires_runtime_check = true;
            }
        }
    }

    Ok(RelOutputInfo {
        schema: RelSchema {
            cols: out_cols,
            closed: true,
        },
        requires_runtime_check,
    })
}

/// Ordered schema-mutating effect extracted from static SQLite DDL statements.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum SqlDdlEffect {
    CreateTable {
        name: String,
        schema: RelSchema,
        if_not_exists: bool,
    },
    InvalidateTable(String),
    InvalidateAll,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum SqlTok {
    Word(String),
    QuotedIdent(String),
    StringLit,
    LParen,
    RParen,
    Comma,
    Dot,
    Other,
}

impl SqlTok {
    fn is_word(&self, kw: &str) -> bool {
        matches!(self, Self::Word(w) if w.eq_ignore_ascii_case(kw))
    }

    fn as_ident(&self) -> Option<&str> {
        match self {
            Self::Word(s) | Self::QuotedIdent(s) if !s.is_empty() => Some(s.as_str()),
            _ => None,
        }
    }
}

/// Tokenize SQLite SQL into semicolon-separated statements, skipping `--` and `/* ... */`
/// comments and respecting single-quoted strings (`''`), double-quoted (`""`), bracketed
/// (`[...]`), and backtick (`` `` ``) identifiers so literals/comments never spoof DDL or
/// prematurely close `CREATE TABLE (...)`.
fn lex_sql_statements(sql: &str) -> Vec<Vec<SqlTok>> {
    let bytes = sql.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut stmts: Vec<Vec<SqlTok>> = Vec::new();
    let mut cur: Vec<SqlTok> = Vec::new();

    while i < len {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        // Line comment: `-- ... \n`
        if b == b'-' && bytes.get(i + 1) == Some(&b'-') {
            i += 2;
            while i < len && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Block comment: `/* ... */`
        if b == b'/' && bytes.get(i + 1) == Some(&b'*') {
            i += 2;
            while i + 1 < len && !(bytes[i] == b'*' && bytes[i + 1] == b'/') {
                i += 1;
            }
            i = (i + 2).min(len);
            continue;
        }
        // Single-quoted string literal (including `''` escapes)
        if b == b'\'' {
            i += 1;
            while i < len {
                if bytes[i] == b'\'' {
                    if bytes.get(i + 1) == Some(&b'\'') {
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            cur.push(SqlTok::StringLit);
            continue;
        }
        // Quoted identifiers: `"..."`, `` `...` ``, `[...]`
        if matches!(b, b'"' | b'`' | b'[') {
            let close = if b == b'[' { b']' } else { b };
            i += 1;
            let mut name = String::new();
            let mut closed = false;
            while i < len {
                if bytes[i] == close {
                    if close != b']' && bytes.get(i + 1) == Some(&close) {
                        name.push(close as char);
                        i += 2;
                    } else {
                        i += 1;
                        closed = true;
                        break;
                    }
                } else {
                    let ch = sql[i..].chars().next().unwrap();
                    name.push(ch);
                    i += ch.len_utf8();
                }
            }
            if closed {
                cur.push(SqlTok::QuotedIdent(name));
            } else {
                cur.push(SqlTok::Other);
            }
            continue;
        }
        // Blob literal `X'...'` / `x'...'`
        if matches!(b, b'x' | b'X') && bytes.get(i + 1) == Some(&b'\'') {
            i += 2;
            while i < len {
                if bytes[i] == b'\'' {
                    if bytes.get(i + 1) == Some(&b'\'') {
                        i += 2;
                    } else {
                        i += 1;
                        break;
                    }
                } else {
                    i += 1;
                }
            }
            cur.push(SqlTok::StringLit);
            continue;
        }
        // Unquoted identifier / keyword
        if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            i += 1;
            while i < len && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            cur.push(SqlTok::Word(sql[start..i].to_string()));
            continue;
        }
        match b {
            b';' => {
                if !cur.is_empty() {
                    stmts.push(std::mem::take(&mut cur));
                }
            }
            b'(' => cur.push(SqlTok::LParen),
            b')' => cur.push(SqlTok::RParen),
            b',' => cur.push(SqlTok::Comma),
            b'.' => cur.push(SqlTok::Dot),
            _ => cur.push(SqlTok::Other),
        }
        i += 1;
    }
    if !cur.is_empty() {
        stmts.push(cur);
    }
    stmts
}

fn read_qualified_table_name(toks: &[SqlTok], pos: usize) -> Option<(String, usize)> {
    let first = toks.get(pos)?.as_ident()?;
    if matches!(toks.get(pos + 1), Some(SqlTok::Dot))
        && let Some(second) = toks.get(pos + 2).and_then(SqlTok::as_ident)
    {
        return Some((second.to_string(), pos + 3));
    }
    Some((first.to_string(), pos + 1))
}

fn find_matching_rparen_tok(toks: &[SqlTok], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, tok) in toks.iter().enumerate().skip(open) {
        match tok {
            SqlTok::LParen => depth += 1,
            SqlTok::RParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 {
                    return Some(idx);
                }
            }
            _ => {}
        }
    }
    None
}

fn split_top_level_comma_toks(toks: &[SqlTok]) -> Vec<&[SqlTok]> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (idx, tok) in toks.iter().enumerate() {
        match tok {
            SqlTok::LParen => depth += 1,
            SqlTok::RParen => depth = depth.saturating_sub(1),
            SqlTok::Comma if depth == 0 => {
                parts.push(&toks[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(&toks[start..]);
    parts
}

fn is_sql_col_constraint_kw(word: &str) -> bool {
    matches!(
        word.to_ascii_uppercase().as_str(),
        "CONSTRAINT"
            | "PRIMARY"
            | "NOT"
            | "NULL"
            | "UNIQUE"
            | "CHECK"
            | "DEFAULT"
            | "COLLATE"
            | "REFERENCES"
            | "GENERATED"
            | "AS"
            | "AUTO_INCREMENT"
            | "AUTOINCREMENT"
    )
}

fn is_sql_table_constraint_start(toks: &[SqlTok]) -> bool {
    let Some(first) = toks.first() else {
        return true;
    };
    first.is_word("PRIMARY")
        || first.is_word("FOREIGN")
        || first.is_word("UNIQUE")
        || first.is_word("CHECK")
        || first.is_word("CONSTRAINT")
}

/// Classify a SQLite column type token sequence (before column constraints) without
/// substring false positives such as matching `POINT` as `Int`.
fn classify_sqlite_col_type(toks: &[SqlTok]) -> RelColKind {
    let mut words: Vec<String> = Vec::new();
    let mut i = 0usize;
    while i < toks.len() {
        match &toks[i] {
            SqlTok::LParen => {
                // Skip length/precision specifier like `VARCHAR(255)` or `DECIMAL(10, 2)`.
                if let Some(end) = find_matching_rparen_tok(toks, i) {
                    i = end + 1;
                    continue;
                }
                break;
            }
            SqlTok::Word(w) => {
                if is_sql_col_constraint_kw(w) {
                    break;
                }
                words.push(w.to_ascii_uppercase());
            }
            _ => break,
        }
        i += 1;
    }
    if words.is_empty() {
        return RelColKind::Unknown;
    }
    let joined = words.join(" ");
    match joined.as_str() {
        "INT"
        | "INTEGER"
        | "TINYINT"
        | "SMALLINT"
        | "MEDIUMINT"
        | "BIGINT"
        | "INT2"
        | "INT8"
        | "UNSIGNED BIG INT"
        | "UNSIGNED INT"
        | "UNSIGNED INTEGER"
        | "SIGNED INT"
        | "SIGNED INTEGER" => RelColKind::Int,
        "TEXT"
        | "CLOB"
        | "CHAR"
        | "CHARACTER"
        | "VARCHAR"
        | "NCHAR"
        | "NVARCHAR"
        | "VARYING CHARACTER"
        | "CHARACTER VARYING"
        | "NATIVE CHARACTER"
        | "STR"
        | "STRING" => RelColKind::Str,
        "REAL" | "FLOAT" | "DOUBLE" | "DOUBLE PRECISION" => RelColKind::Float,
        "BOOL" | "BOOLEAN" => RelColKind::Bool,
        _ => RelColKind::Unknown,
    }
}

/// Parse ordered DDL effects (`CREATE TABLE`, `DROP TABLE`, `ALTER TABLE`, `CREATE/DROP VIEW`,
/// `ATTACH`/`DETACH`, `PRAGMA writable_schema`) from a static SQLite SQL string.
pub(crate) fn parse_sqlite_ddl_effects(sql: &str) -> Vec<SqlDdlEffect> {
    let mut effects = Vec::new();
    for toks in lex_sql_statements(sql) {
        if toks.is_empty() {
            continue;
        }
        if toks[0].is_word("ATTACH") || toks[0].is_word("DETACH") {
            effects.push(SqlDdlEffect::InvalidateAll);
            continue;
        }
        if toks[0].is_word("PRAGMA")
            && toks.get(1).is_some_and(|t| t.is_word("WRITABLE_SCHEMA"))
        {
            effects.push(SqlDdlEffect::InvalidateAll);
            continue;
        }
        if toks[0].is_word("CREATE") {
            let mut pos = 1usize;
            if toks
                .get(pos)
                .is_some_and(|t| t.is_word("TEMP") || t.is_word("TEMPORARY"))
            {
                pos += 1;
            }
            if toks.get(pos).is_some_and(|t| t.is_word("TABLE")) {
                pos += 1;
                let mut if_not_exists = false;
                if toks.get(pos).is_some_and(|t| t.is_word("IF"))
                    && toks.get(pos + 1).is_some_and(|t| t.is_word("NOT"))
                    && toks.get(pos + 2).is_some_and(|t| t.is_word("EXISTS"))
                {
                    if_not_exists = true;
                    pos += 3;
                }
                let Some((table_name, after_name)) = read_qualified_table_name(&toks, pos) else {
                    continue;
                };
                if matches!(toks.get(after_name), Some(SqlTok::LParen)) {
                    let Some(end_paren) = find_matching_rparen_tok(&toks, after_name) else {
                        // Unclosed/malformed DDL must invalidate rather than fabricate a truncated schema.
                        effects.push(SqlDdlEffect::InvalidateTable(table_name));
                        continue;
                    };
                    let body = &toks[after_name + 1..end_paren];
                    let mut cols = BTreeMap::new();
                    for item in split_top_level_comma_toks(body) {
                        if item.is_empty() || is_sql_table_constraint_start(item) {
                            continue;
                        }
                        let Some(cname) = item[0].as_ident() else {
                            continue;
                        };
                        let kind = classify_sqlite_col_type(&item[1..]);
                        cols.insert(cname.to_string(), kind);
                    }
                    if cols.is_empty() {
                        effects.push(SqlDdlEffect::InvalidateTable(table_name));
                    } else {
                        effects.push(SqlDdlEffect::CreateTable {
                            name: table_name,
                            schema: RelSchema { cols, closed: true },
                            if_not_exists,
                        });
                    }
                } else {
                    // e.g. `CREATE TABLE sales AS SELECT ...`
                    effects.push(SqlDdlEffect::InvalidateTable(table_name));
                }
            } else if toks.get(pos).is_some_and(|t| t.is_word("VIEW")) {
                pos += 1;
                if toks.get(pos).is_some_and(|t| t.is_word("IF"))
                    && toks.get(pos + 1).is_some_and(|t| t.is_word("NOT"))
                    && toks.get(pos + 2).is_some_and(|t| t.is_word("EXISTS"))
                {
                    pos += 3;
                }
                if let Some((view_name, _)) = read_qualified_table_name(&toks, pos) {
                    effects.push(SqlDdlEffect::InvalidateTable(view_name));
                }
            }
            continue;
        }
        if toks[0].is_word("DROP") {
            let mut pos = 1usize;
            if toks
                .get(pos)
                .is_some_and(|t| t.is_word("TABLE") || t.is_word("VIEW"))
            {
                pos += 1;
                if toks.get(pos).is_some_and(|t| t.is_word("IF"))
                    && toks.get(pos + 1).is_some_and(|t| t.is_word("EXISTS"))
                {
                    pos += 2;
                }
                if let Some((name, _)) = read_qualified_table_name(&toks, pos) {
                    effects.push(SqlDdlEffect::InvalidateTable(name));
                }
            }
            continue;
        }
        if toks[0].is_word("ALTER") && toks.get(1).is_some_and(|t| t.is_word("TABLE")) {
            if let Some((table_name, after_name)) = read_qualified_table_name(&toks, 2) {
                effects.push(SqlDdlEffect::InvalidateTable(table_name));
                // `ALTER TABLE old RENAME TO new` invalidates both old and new table names.
                if toks.get(after_name).is_some_and(|t| t.is_word("RENAME"))
                    && toks.get(after_name + 1).is_some_and(|t| t.is_word("TO"))
                    && let Some((new_name, _)) = read_qualified_table_name(&toks, after_name + 2)
                {
                    effects.push(SqlDdlEffect::InvalidateTable(new_name));
                }
            }
        }
    }
    effects
}

/// Extract static table schemas from SQLite `CREATE TABLE` statements inside string literals.
pub(crate) fn parse_sqlite_create_tables(sql: &str) -> Vec<(String, RelSchema)> {
    let mut out = Vec::new();
    for eff in parse_sqlite_ddl_effects(sql) {
        if let SqlDdlEffect::CreateTable { name, schema, .. } = eff {
            out.push((name, schema));
        }
    }
    out
}

// ── Scoped & alias-aware SQLite table state for DependPass ───────────────────

/// Identity of an underlying SQLite connection handle. Aliases (`let db2 = db`) share
/// the same `SqlConnId` so DDL through any alias invalidates or updates the connection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct SqlConnId(usize);

/// May-alias set of SQLite connections reachable through an expression or binding.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub(crate) struct SqlConnSet {
    pub conns: Vec<SqlConnId>,
    pub unknown: bool,
}

impl SqlConnSet {
    fn exact(id: SqlConnId) -> Self {
        Self {
            conns: vec![id],
            unknown: false,
        }
    }

    fn unknown_conn() -> Self {
        Self {
            conns: Vec::new(),
            unknown: true,
        }
    }

    fn is_empty(&self) -> bool {
        self.conns.is_empty() && !self.unknown
    }

    fn as_single_known(&self) -> Option<SqlConnId> {
        if !self.unknown && self.conns.len() == 1 {
            Some(self.conns[0])
        } else {
            None
        }
    }

    fn union_with(&mut self, other: &Self) {
        self.unknown |= other.unknown;
        for &c in &other.conns {
            if !self.conns.contains(&c) {
                self.conns.push(c);
            }
        }
    }
}

/// SQLite methods whose first argument is a SQL string executed against the connection.
/// `query`, `query_one`, and `scalar` prepare and step the statement at runtime, which also
/// executes SQLite DDL (`CREATE TABLE`, `DROP TABLE`, `ALTER TABLE`, `ATTACH`, etc.).
pub(crate) fn is_sqlite_sql_method(method: &str) -> bool {
    matches!(method, "exec" | "exec_batch" | "query" | "query_one" | "scalar")
}

/// Recorded SQLite invalidation effect performed inside a function or closure body so
/// calling it later invalidates affected outer connections while defining it never leaks.
#[derive(Clone, Debug, PartialEq, Eq)]
enum SqlFnEffect {
    InvalidateTable(SqlConnId, String),
    InvalidateConn(SqlConnId),
    InvalidateTableAll(String),
    InvalidateEverything,
}

/// Pre-indexed SQLite schema invalidation effect for a function or `impl` method, keyed by
/// `DecId` so forward-defined free functions and methods invalidate outer handles before their
/// bodies are visited in top-down order.
#[derive(Clone, Debug, PartialEq, Eq)]
enum StaticSqlFnEffect {
    /// Direct SQLite DDL on a specific table (lowercased) via outer binding `DecId`.
    InvalidateDecTable(DecId, String),
    /// Direct dynamic SQLite DDL / `ATTACH` via outer binding `DecId`.
    InvalidateDecConn(DecId),
    /// Outer binding passed to an arbitrary call/method; invalidates only if tracked in `dec_conns`.
    InvalidateDecIfTracked(DecId),
    /// Outer closure binding invoked inside the function; applies its recorded closure SQL effects.
    CallClosureDec(DecId),
    /// SQLite DDL on a specific table (lowercased) via an untracked/field/local-alias receiver.
    InvalidateTableAll(String),
    /// Dynamic SQLite DDL or untracked SQLite handle escape.
    InvalidateEverything,
}

#[derive(Clone, Debug, Default)]
pub(crate) struct SqlTableState {
    next_conn_id: usize,
    /// Known static table schemas per connection (table names normalized to ASCII lowercase).
    tables: FxHashMap<SqlConnId, FxHashMap<String, RelSchema>>,
    /// Tables on a connection whose state became unknown (dropped/altered/branch-diverged),
    /// so `CREATE TABLE IF NOT EXISTS` does not fabricate a schema over an unknown table.
    unknown_tables: FxHashMap<SqlConnId, FxHashSet<String>>,
    /// Connections that may contain pre-existing or unknown tables (`Sqlite::open`, dynamic SQL).
    any_unknown: FxHashSet<SqlConnId>,
    /// May-alias SQLite connections bound to each `DecId`.
    dec_conns: FxHashMap<DecId, SqlConnSet>,
    /// May-alias SQLite connections produced by expression nodes (`Sqlite::memory()`, `if`, etc.).
    node_conns: FxHashMap<NodeId, SqlConnSet>,
    /// Live `(SqlConnSet, table_name)` provenance for `Relation::Database(db, t)` / `Scoped`.
    rel_db_nodes: FxHashMap<NodeId, (SqlConnSet, String)>,
    rel_db_decs: FxHashMap<DecId, (SqlConnSet, String)>,
    /// Outer SQLite invalidations performed by function/closure bodies visited so far.
    fn_effects: FxHashMap<DecId, Vec<SqlFnEffect>>,
    /// Pre-indexed transitive SQLite effects for all functions/methods across ASTs (including forward decls).
    static_fn_effects: Rc<FxHashMap<DecId, Vec<StaticSqlFnEffect>>>,
    closure_nodes: FxHashMap<NodeId, Vec<SqlFnEffect>>,
    closure_decs: FxHashMap<DecId, Vec<SqlFnEffect>>,
    active_fn_effects: Vec<Vec<SqlFnEffect>>,
}

impl SqlTableState {
    fn alloc_conn(&mut self, preexisting: bool) -> SqlConnId {
        let id = SqlConnId(self.next_conn_id);
        self.next_conn_id += 1;
        if preexisting {
            self.any_unknown.insert(id);
        }
        id
    }

    fn push_active_effect(&mut self, eff: SqlFnEffect) {
        if let Some(frame) = self.active_fn_effects.last_mut()
            && !frame.contains(&eff)
        {
            frame.push(eff);
        }
    }

    fn dec_of_expr(expr: &Expr, solver: &Solver) -> Option<DecId> {
        if let Some(&d) = solver.node_decs.get(&expr.id()) {
            return Some(d);
        }
        if let Some(ident) = expr.as_ident() {
            return solver.node_decs.get(&ident.id).copied();
        }
        None
    }

    fn is_sqlite_ty(expr: &Expr, solver: &Solver) -> bool {
        let raw = solver
            .node_ty(expr.id())
            .or_else(|| expr.as_ident().and_then(|id| solver.node_ty(id.id)))
            .or_else(|| {
                let dec = Self::dec_of_expr(expr, solver)?;
                Some(Ty::Vid(solver.decs[dec].vid).normalized(solver))
            });
        let Some(ty) = raw else {
            return false;
        };
        let inner = match ty.ungraded() {
            Ty::Result(r) => r.ungraded(),
            Ty::Option(o) => o.ungraded(),
            other => other,
        };
        matches!(inner, Ty::Adt(id, _) | Ty::Identity(id, _) if solver.adts[*id].name == "Sqlite")
    }

    fn is_sqlite_dec(dec: DecId, solver: &Solver) -> bool {
        let ty = Ty::Vid(solver.decs[dec].vid).normalized(solver);
        let inner = match ty.ungraded() {
            Ty::Result(r) => r.ungraded(),
            Ty::Option(o) => o.ungraded(),
            other => other,
        };
        matches!(inner, Ty::Adt(id, _) | Ty::Identity(id, _) if solver.adts[*id].name == "Sqlite")
    }

    fn dec_may_contain_sqlite(dec: DecId, solver: &Solver) -> bool {
        let ty = Ty::Vid(solver.decs[dec].vid).normalized(solver);
        !matches!(
            ty.ungraded(),
            Ty::Int | Ty::Float | Ty::Str | Ty::Bool | Ty::Unit
        )
    }

    fn callable_expr_dec(expr: &Expr, solver: &Solver) -> Option<DecId> {
        if let Some(&d) = solver.node_decs.get(&expr.id()) {
            return Some(d);
        }
        match expr.kind() {
            ExprKind::Ident(ident) => solver.node_decs.get(&ident.id).copied(),
            ExprKind::Access(Access::Dot { right, .. }) => right
                .as_ident()
                .and_then(|i| solver.node_decs.get(&i.id).copied()),
            ExprKind::Access(Access::DoubleColon { right, .. }) => {
                solver.node_decs.get(&right.id).copied()
            }
            _ => None,
        }
    }

    fn call_callee_dec(call: &Call, solver: &Solver) -> Option<DecId> {
        Self::callable_expr_dec(&call.left, solver)
    }

    fn static_sql_str(expr: &Expr, solver: &Solver) -> Option<String> {
        match expr.kind() {
            ExprKind::Literal(Literal::String(s)) => Some(s.clone()),
            ExprKind::Grouping(g) => Self::static_sql_str(&g.inner, solver),
            ExprKind::Ident(id) => {
                let dec = solver
                    .node_decs
                    .get(&expr.id())
                    .or_else(|| solver.node_decs.get(&id.id))?;
                if let Some(Literal::String(s)) = solver.decs[*dec].kind.const_value() {
                    return Some(s.clone());
                }
                None
            }
            _ => None,
        }
    }

    fn is_sqlite_ctor_expr(expr: &Expr) -> bool {
        match expr.kind() {
            ExprKind::Grouping(g) => Self::is_sqlite_ctor_expr(&g.inner),
            ExprKind::Propagate(p) => Self::is_sqlite_ctor_expr(&p.expr),
            ExprKind::Unwrap(u) => Self::is_sqlite_ctor_expr(&u.expr),
            ExprKind::Call(call) => {
                if let ExprKind::Access(Access::DoubleColon { left, right }) = call.left.kind() {
                    let path = left.to_string();
                    (path == "Sqlite" || path.ends_with("::Sqlite"))
                        && matches!(
                            right.lexeme.as_str(),
                            "memory" | "open" | "open_rw" | "from_bytes"
                        )
                } else {
                    false
                }
            }
            _ => false,
        }
    }

    /// Pre-index SQLite DDL effects for every function and `impl` method across all ASTs and
    /// compute their transitive call-graph closure so forward-defined callees invalidate
    /// outer SQLite schemas before their definitions are visited top-down.
    pub(crate) fn index_asts(&mut self, asts: &[&Ast], solver: &Solver) {
        let mut indexer = SqlAstIndexer {
            solver,
            fn_direct_effects: FxHashMap::default(),
            fn_direct_calls: FxHashMap::default(),
        };
        for ast in asts {
            for stmt in ast.stmts() {
                indexer.index_top_stmt(stmt);
            }
        }
        let mut closure = indexer.fn_direct_effects;
        let mut changed = true;
        while changed {
            changed = false;
            for (&caller, callees) in &indexer.fn_direct_calls {
                let mut additions = Vec::new();
                for &callee in callees {
                    if let Some(callee_effs) = closure.get(&callee) {
                        let existing = closure.get(&caller);
                        for eff in callee_effs {
                            if !existing.is_some_and(|list| list.contains(eff))
                                && !additions.contains(eff)
                            {
                                additions.push(eff.clone());
                            }
                        }
                    }
                }
                if !additions.is_empty() {
                    closure.entry(caller).or_default().extend(additions);
                    changed = true;
                }
            }
        }
        self.static_fn_effects = Rc::new(closure);
    }

    /// Record a freshly constructed SQLite handle (`Sqlite::memory`, `open`, `open_rw`, `from_bytes`).
    pub(crate) fn record_sqlite_ctor(&mut self, node_id: NodeId, ctor_name: &str) {
        let preexisting = ctor_name != "memory";
        let conn = self.alloc_conn(preexisting);
        self.node_conns.insert(node_id, SqlConnSet::exact(conn));
    }

    /// Bind a function/closure `Sqlite` parameter to a fresh local connection so DDL on
    /// the parameter stays local to that parameter rather than globally invalidating unrelated DBs.
    pub(crate) fn bind_sqlite_param(&mut self, dec: DecId) {
        let conn = self.alloc_conn(true);
        self.dec_conns.insert(dec, SqlConnSet::exact(conn));
    }

    pub(crate) fn bind_params_sqlite(
        &mut self,
        params: &[parse::components::Binding],
        solver: &Solver,
    ) {
        for param in params {
            let Some(ident) = param.left.as_ident() else {
                continue;
            };
            let dec = solver
                .node_decs
                .get(&param.left.id())
                .or_else(|| solver.node_decs.get(&ident.id))
                .copied();
            if let Some(dec) = dec {
                let ty = Ty::Vid(solver.decs[dec].vid).normalized(solver);
                let inner = match ty.ungraded() {
                    Ty::Result(r) => r.ungraded(),
                    Ty::Option(o) => o.ungraded(),
                    other => other,
                };
                if matches!(inner, Ty::Adt(id, _) | Ty::Identity(id, _) if solver.adts[*id].name == "Sqlite") {
                    self.bind_sqlite_param(dec);
                }
            }
        }
    }

    /// Resolve the direct SQLite connection set of an expression (unwrapping grouping/try/unwrap).
    pub(crate) fn expr_conns(&self, expr: &Expr, solver: &Solver) -> SqlConnSet {
        match expr.kind() {
            ExprKind::Grouping(g) => self.expr_conns(&g.inner, solver),
            ExprKind::Propagate(p) => self.expr_conns(&p.expr, solver),
            ExprKind::Unwrap(u) => self.expr_conns(&u.expr, solver),
            ExprKind::Absolve(a) => {
                let mut out = self.expr_conns(&a.left, solver);
                out.union_with(&self.expr_conns(&a.handler, solver));
                out
            }
            ExprKind::Catch(c) => {
                let mut out = self.expr_conns(&c.body, solver);
                out.union_with(&self.expr_conns(&c.handler, solver));
                out
            }
            ExprKind::Ident(_) => {
                if let Some(dec) = Self::dec_of_expr(expr, solver)
                    && let Some(cs) = self.dec_conns.get(&dec)
                {
                    return cs.clone();
                }
                if Self::is_sqlite_ty(expr, solver) {
                    SqlConnSet::unknown_conn()
                } else {
                    SqlConnSet::default()
                }
            }
            _ => {
                if let Some(cs) = self.node_conns.get(&expr.id()) {
                    return cs.clone();
                }
                if Self::is_sqlite_ty(expr, solver) {
                    SqlConnSet::unknown_conn()
                } else {
                    SqlConnSet::default()
                }
            }
        }
    }

    /// Collect all SQLite connections reachable anywhere inside an expression (including
    /// containers such as `Source::Database(db)`, `[db]`, `(db, 1)`, `Box { conn = db }`).
    fn collect_expr_conns(&self, expr: &Expr, solver: &Solver, out: &mut SqlConnSet) {
        let direct = self.expr_conns(expr, solver);
        out.union_with(&direct);
        match expr.kind() {
            ExprKind::Grouping(g) => self.collect_expr_conns(&g.inner, solver, out),
            ExprKind::Propagate(p) => self.collect_expr_conns(&p.expr, solver, out),
            ExprKind::Unwrap(u) => self.collect_expr_conns(&u.expr, solver, out),
            ExprKind::Absolve(a) => {
                self.collect_expr_conns(&a.left, solver, out);
                self.collect_expr_conns(&a.handler, solver, out);
            }
            ExprKind::Catch(c) => {
                self.collect_expr_conns(&c.body, solver, out);
                self.collect_expr_conns(&c.handler, solver, out);
            }
            ExprKind::Literal(Literal::Array(elems) | Literal::Tuple(elems)) => {
                for e in elems {
                    self.collect_expr_conns(e, solver, out);
                }
            }
            ExprKind::Literal(Literal::Record(fields)) => {
                for (_, e) in fields {
                    self.collect_expr_conns(e, solver, out);
                }
            }
            ExprKind::Literal(Literal::Struct(sl)) => {
                for (_, e) in &sl.fields {
                    self.collect_expr_conns(e, solver, out);
                }
                if let Some(base) = &sl.base {
                    self.collect_expr_conns(base, solver, out);
                }
            }
            ExprKind::Call(call) => {
                // Propagate wrapped connections inside enum variant constructors like `Source::Database(db)`.
                if let Some(dec) = Self::dec_of_expr(&call.left, solver)
                    && matches!(solver.decs[dec].kind, DecKind::Variant { .. })
                {
                    for arg in &call.arguments {
                        self.collect_expr_conns(&arg.value, solver, out);
                    }
                }
            }
            _ => {}
        }
    }

    fn expr_rel_db_source(&self, expr: &Expr, solver: &Solver) -> Option<(SqlConnSet, String)> {
        match expr.kind() {
            ExprKind::Grouping(g) => self.expr_rel_db_source(&g.inner, solver),
            ExprKind::Propagate(p) => self.expr_rel_db_source(&p.expr, solver),
            ExprKind::Unwrap(u) => self.expr_rel_db_source(&u.expr, solver),
            ExprKind::Ident(_) => {
                let dec = Self::dec_of_expr(expr, solver)?;
                self.rel_db_decs.get(&dec).cloned()
            }
            _ => self.rel_db_nodes.get(&expr.id()).cloned(),
        }
    }

    fn expr_closure_effects(&self, expr: &Expr, solver: &Solver) -> Option<Vec<SqlFnEffect>> {
        match expr.kind() {
            ExprKind::Grouping(g) => self.expr_closure_effects(&g.inner, solver),
            ExprKind::Ident(_) => {
                let dec = Self::dec_of_expr(expr, solver)?;
                self.closure_decs.get(&dec).cloned()
            }
            _ => self.closure_nodes.get(&expr.id()).cloned(),
        }
    }

    /// Propagate SQLite connection aliases, live `Relation::Database` provenance, and
    /// closure SQL effects onto a `let`/`const` pattern binding.
    pub(crate) fn bind_pat(&mut self, pat: &Pat, rhs: &Expr, solver: &Solver) {
        match pat.kind() {
            PatKind::Ident(ident) => {
                let Some(&dec) = solver
                    .node_decs
                    .get(&pat.id())
                    .or_else(|| solver.node_decs.get(&ident.id))
                else {
                    return;
                };
                let mut conns = SqlConnSet::default();
                self.collect_expr_conns(rhs, solver, &mut conns);
                if !conns.is_empty() {
                    self.dec_conns.insert(dec, conns);
                }
                if let Some(src) = self.expr_rel_db_source(rhs, solver) {
                    self.rel_db_decs.insert(dec, src);
                }
                if let Some(effs) = self.expr_closure_effects(rhs, solver) {
                    self.closure_decs.insert(dec, effs);
                }
            }
            PatKind::NullBind(inner) => self.bind_pat(inner, rhs, solver),
            _ => {}
        }
    }

    /// Rebind a mutable target on assignment without destroying tables on the previously
    /// aliased connection.
    pub(crate) fn on_assign(&mut self, lhs: &Expr, rhs: &Expr, solver: &Solver) {
        let Some(dec) = Self::dec_of_expr(lhs, solver) else {
            return;
        };
        let mut conns = SqlConnSet::default();
        self.collect_expr_conns(rhs, solver, &mut conns);
        if conns.is_empty() {
            self.dec_conns.remove(&dec);
        } else {
            self.dec_conns.insert(dec, conns);
        }
        if let Some(src) = self.expr_rel_db_source(rhs, solver) {
            self.rel_db_decs.insert(dec, src);
        } else {
            self.rel_db_decs.remove(&dec);
        }
        if let Some(effs) = self.expr_closure_effects(rhs, solver) {
            self.closure_decs.insert(dec, effs);
        } else {
            self.closure_decs.remove(&dec);
        }
    }

    /// Clear binding-level SQL aliases when a binding is invalidated by mutation.
    pub(crate) fn unbind_dec(&mut self, dec: DecId) {
        self.dec_conns.remove(&dec);
        self.rel_db_decs.remove(&dec);
        self.closure_decs.remove(&dec);
    }

    pub(crate) fn propagate_node(&mut self, target: NodeId, inner: &Expr, solver: &Solver) {
        let mut conns = SqlConnSet::default();
        self.collect_expr_conns(inner, solver, &mut conns);
        if !conns.is_empty() {
            self.node_conns.insert(target, conns);
        }
        if let Some(src) = self.expr_rel_db_source(inner, solver) {
            self.rel_db_nodes.insert(target, src);
        }
        if let Some(effs) = self.expr_closure_effects(inner, solver) {
            self.closure_nodes.insert(target, effs);
        }
    }

    pub(crate) fn join_node_conns(&mut self, target: NodeId, exprs: &[&Expr], solver: &Solver) {
        let mut joined = SqlConnSet::default();
        for e in exprs {
            self.collect_expr_conns(e, solver, &mut joined);
        }
        if !joined.is_empty() {
            self.node_conns.insert(target, joined);
        }
    }

    /// Enter a function body: save the outer state, clear outer static table assumptions
    /// (since outer DBs may be altered before the function is called), and start recording
    /// outer SQL mutations performed inside this function.
    pub(crate) fn enter_function(&mut self) -> Self {
        let saved = self.clone();
        self.tables.clear();
        self.active_fn_effects.push(Vec::new());
        saved
    }

    /// Exit a function body: restore the outer SQL table state so uncalled functions never
    /// leak schema changes, while preserving newly allocated conn IDs and recording any
    /// outer SQL invalidations under `fn_dec` for future call sites.
    pub(crate) fn exit_function(&mut self, mut saved: Self, fn_dec: Option<DecId>) {
        let recorded = self.active_fn_effects.pop().unwrap_or_default();
        saved.next_conn_id = saved.next_conn_id.max(self.next_conn_id);
        for (k, v) in &self.fn_effects {
            saved.fn_effects.insert(*k, v.clone());
        }
        if let Some(dec) = fn_dec
            && !recorded.is_empty()
        {
            saved.fn_effects.insert(dec, recorded);
        }
        *self = saved;
    }

    pub(crate) fn enter_closure(&mut self) -> Self {
        self.enter_function()
    }

    pub(crate) fn exit_closure(&mut self, mut saved: Self, closure_id: NodeId) {
        let recorded = self.active_fn_effects.pop().unwrap_or_default();
        saved.next_conn_id = saved.next_conn_id.max(self.next_conn_id);
        for (k, v) in &self.fn_effects {
            saved.fn_effects.insert(*k, v.clone());
        }
        if !recorded.is_empty() {
            saved.closure_nodes.insert(closure_id, recorded);
        }
        *self = saved;
    }

    /// Restore SQLite state after checking a diverging branch (such as `let ... else { ... }`)
    /// so DDL on the diverging path never leaks onto the fallthrough path, while preserving
    /// any outer function effects recorded for callers of the enclosing function.
    pub(crate) fn restore_diverging_branch(&mut self, mut saved: Self) {
        saved.next_conn_id = saved.next_conn_id.max(self.next_conn_id);
        for (k, v) in &self.fn_effects {
            let entry = saved.fn_effects.entry(*k).or_default();
            for eff in v {
                if !entry.contains(eff) {
                    entry.push(eff.clone());
                }
            }
        }
        for (depth, frame) in self.active_fn_effects.iter().enumerate() {
            if let Some(dst) = saved.active_fn_effects.get_mut(depth) {
                for eff in frame {
                    if !dst.contains(eff) {
                        dst.push(eff.clone());
                    }
                }
            }
        }
        *self = saved;
    }

    /// Sound dataflow join across control-flow branches:
    /// - `tables`: intersection (keep `(conn, table)` only when every branch agrees on `RelSchema`)
    /// - `dec_conns`: union (may-alias across branches)
    /// - `unknown_tables` / `any_unknown`: union (plus any table dropped by intersection)
    pub(crate) fn join_branches(branches: &[Self]) -> Self {
        let Some(first) = branches.first() else {
            return Self::default();
        };
        if branches.len() == 1 {
            return first.clone();
        }
        let mut out = Self::default();
        out.next_conn_id = branches.iter().map(|b| b.next_conn_id).max().unwrap_or(0);
        out.static_fn_effects = first.static_fn_effects.clone();

        // 1. Intersect static tables.
        for (&conn, first_tbls) in &first.tables {
            for (tname, schema) in first_tbls {
                let agrees = branches[1..]
                    .iter()
                    .all(|b| b.tables.get(&conn).and_then(|m| m.get(tname)) == Some(schema));
                if agrees {
                    out.tables
                        .entry(conn)
                        .or_default()
                        .insert(tname.clone(), schema.clone());
                }
            }
        }

        // 2. Union unknown sets + mark any diverged/branch-only table as unknown.
        for b in branches {
            for &c in &b.any_unknown {
                out.any_unknown.insert(c);
            }
            for (&c, tbls) in &b.unknown_tables {
                let entry = out.unknown_tables.entry(c).or_default();
                for t in tbls {
                    entry.insert(t.clone());
                }
            }
            for (&c, tbls) in &b.tables {
                for t in tbls.keys() {
                    if !out.tables.get(&c).is_some_and(|m| m.contains_key(t)) {
                        out.unknown_tables.entry(c).or_default().insert(t.clone());
                    }
                }
            }
        }

        // 3. Union may-alias binding connections.
        for b in branches {
            for (&dec, cs) in &b.dec_conns {
                out.dec_conns.entry(dec).or_default().union_with(cs);
            }
            for (&nid, cs) in &b.node_conns {
                out.node_conns.entry(nid).or_default().union_with(cs);
            }
            for (&dec, effs) in &b.fn_effects {
                let entry = out.fn_effects.entry(dec).or_default();
                for eff in effs {
                    if !entry.contains(eff) {
                        entry.push(eff.clone());
                    }
                }
            }
            for (&nid, effs) in &b.closure_nodes {
                let entry = out.closure_nodes.entry(nid).or_default();
                for eff in effs {
                    if !entry.contains(eff) {
                        entry.push(eff.clone());
                    }
                }
            }
            for (&dec, effs) in &b.closure_decs {
                let entry = out.closure_decs.entry(dec).or_default();
                for eff in effs {
                    if !entry.contains(eff) {
                        entry.push(eff.clone());
                    }
                }
            }
        }

        // 4. Preserve `rel_db_decs` when all branches containing a binding agree on the table name.
        for (&dec, (first_cs, first_tbl)) in &first.rel_db_decs {
            let mut cs = first_cs.clone();
            let mut same_table = true;
            for b in &branches[1..] {
                match b.rel_db_decs.get(&dec) {
                    Some((other_cs, other_tbl)) if other_tbl == first_tbl => {
                        cs.union_with(other_cs);
                    }
                    _ => {
                        same_table = false;
                        break;
                    }
                }
            }
            if same_table {
                out.rel_db_decs.insert(dec, (cs, first_tbl.clone()));
            }
        }

        // 5. Merge active function effect stacks across branches.
        let stack_len = branches
            .iter()
            .map(|b| b.active_fn_effects.len())
            .max()
            .unwrap_or(0);
        out.active_fn_effects = vec![Vec::new(); stack_len];
        for b in branches {
            for (depth, frame) in b.active_fn_effects.iter().enumerate() {
                for eff in frame {
                    if !out.active_fn_effects[depth].contains(eff) {
                        out.active_fn_effects[depth].push(eff.clone());
                    }
                }
            }
        }

        out
    }

    fn invalidate_table_on_conn(&mut self, conn: SqlConnId, table_lower: &str) {
        if let Some(tbls) = self.tables.get_mut(&conn) {
            tbls.remove(table_lower);
        }
        self.unknown_tables
            .entry(conn)
            .or_default()
            .insert(table_lower.to_string());
        self.push_active_effect(SqlFnEffect::InvalidateTable(conn, table_lower.to_string()));
    }

    fn invalidate_conn(&mut self, conn: SqlConnId) {
        self.tables.remove(&conn);
        self.any_unknown.insert(conn);
        self.push_active_effect(SqlFnEffect::InvalidateConn(conn));
    }

    fn invalidate_table_all(&mut self, table_lower: &str) {
        let conns: Vec<SqlConnId> = self.tables.keys().copied().collect();
        for conn in conns {
            if let Some(tbls) = self.tables.get_mut(&conn) {
                tbls.remove(table_lower);
            }
            self.unknown_tables
                .entry(conn)
                .or_default()
                .insert(table_lower.to_string());
        }
        self.push_active_effect(SqlFnEffect::InvalidateTableAll(table_lower.to_string()));
    }

    fn invalidate_everything(&mut self) {
        let conns: Vec<SqlConnId> = self.tables.keys().copied().collect();
        self.tables.clear();
        for conn in conns {
            self.any_unknown.insert(conn);
        }
        self.push_active_effect(SqlFnEffect::InvalidateEverything);
    }

    fn apply_fn_effect(&mut self, eff: &SqlFnEffect) {
        match eff {
            SqlFnEffect::InvalidateTable(conn, tbl) => self.invalidate_table_on_conn(*conn, tbl),
            SqlFnEffect::InvalidateConn(conn) => self.invalidate_conn(*conn),
            SqlFnEffect::InvalidateTableAll(tbl) => self.invalidate_table_all(tbl),
            SqlFnEffect::InvalidateEverything => self.invalidate_everything(),
        }
    }

    fn apply_static_fn_effect(&mut self, eff: &StaticSqlFnEffect) {
        match eff {
            StaticSqlFnEffect::InvalidateDecTable(dec, tbl) => {
                if let Some(cs) = self.dec_conns.get(dec).cloned() {
                    if cs.unknown || cs.is_empty() {
                        self.invalidate_table_all(tbl);
                    } else {
                        for &conn in &cs.conns {
                            self.invalidate_table_on_conn(conn, tbl);
                        }
                    }
                } else {
                    self.invalidate_table_all(tbl);
                }
            }
            StaticSqlFnEffect::InvalidateDecConn(dec) => {
                if let Some(cs) = self.dec_conns.get(dec).cloned() {
                    if cs.unknown || cs.is_empty() {
                        self.invalidate_everything();
                    } else {
                        self.invalidate_conns(&cs);
                    }
                } else {
                    self.invalidate_everything();
                }
            }
            StaticSqlFnEffect::InvalidateDecIfTracked(dec) => {
                if let Some(cs) = self.dec_conns.get(dec).cloned() {
                    self.invalidate_conns(&cs);
                }
            }
            StaticSqlFnEffect::CallClosureDec(dec) => {
                if let Some(effs) = self.closure_decs.get(dec).cloned() {
                    for e in &effs {
                        self.apply_fn_effect(e);
                    }
                }
            }
            StaticSqlFnEffect::InvalidateTableAll(tbl) => self.invalidate_table_all(tbl),
            StaticSqlFnEffect::InvalidateEverything => self.invalidate_everything(),
        }
    }

    fn invalidate_conns(&mut self, target: &SqlConnSet) {
        if target.unknown {
            self.invalidate_everything();
            return;
        }
        for &conn in &target.conns {
            self.invalidate_conn(conn);
        }
    }

    /// Apply a SQLite SQL-executing call (`exec`, `exec_batch`, `query`, `query_one`, `scalar`)
    /// onto the receiver's connection set. Static SQL strings apply ordered DDL effects
    /// (`CREATE`/`DROP`/`ALTER`/`VIEW`/`ATTACH`), leaving read-only `SELECT` queries intact;
    /// dynamic SQL strings conservatively invalidate all tables on the target connection(s).
    pub(crate) fn apply_sqlite_method(
        &mut self,
        recv: &Expr,
        method: &str,
        sql_opt: Option<&str>,
        solver: &Solver,
    ) {
        if !is_sqlite_sql_method(method) {
            return;
        }
        let mut target = self.expr_conns(recv, solver);
        // If `recv` is a fresh binding that was not created via `Sqlite::memory()` (e.g. a
        // stubbed constructor in unit tests), bind a fresh `SqlConnId` so straight-line DDL works.
        if target.is_empty()
            && let Some(dec) = Self::dec_of_expr(recv, solver)
        {
            let conn = self.alloc_conn(false);
            let cs = SqlConnSet::exact(conn);
            self.dec_conns.insert(dec, cs.clone());
            target = cs;
        }

        let Some(sql) = sql_opt else {
            // Dynamic SQL string may DROP/ALTER any table on this connection.
            if target.is_empty() || target.unknown {
                self.invalidate_everything();
            } else {
                self.invalidate_conns(&target);
            }
            return;
        };

        let multi_stmt = method != "exec_batch" && lex_sql_statements(sql).len() > 1;
        let effects: Vec<SqlDdlEffect> = if multi_stmt {
            parse_sqlite_ddl_effects(sql)
                .into_iter()
                .map(|eff| match eff {
                    SqlDdlEffect::CreateTable { name, .. } => SqlDdlEffect::InvalidateTable(name),
                    other => other,
                })
                .collect()
        } else {
            parse_sqlite_ddl_effects(sql)
        };
        if effects.is_empty() {
            return;
        }

        if let Some(conn) = target.as_single_known() {
            for eff in effects {
                match eff {
                    SqlDdlEffect::CreateTable {
                        name,
                        schema,
                        if_not_exists,
                    } => {
                        let key = name.to_ascii_lowercase();
                        let already_known =
                            self.tables.get(&conn).is_some_and(|m| m.contains_key(&key));
                        let may_exist_unknown = self.any_unknown.contains(&conn)
                            || self
                                .unknown_tables
                                .get(&conn)
                                .is_some_and(|s| s.contains(&key));
                        if if_not_exists && (already_known || may_exist_unknown) {
                            // `CREATE TABLE IF NOT EXISTS` does not overwrite an existing table.
                            self.push_active_effect(SqlFnEffect::InvalidateTable(conn, key));
                            continue;
                        }
                        self.tables.entry(conn).or_default().insert(key.clone(), schema);
                        if let Some(unk) = self.unknown_tables.get_mut(&conn) {
                            unk.remove(&key);
                        }
                        self.push_active_effect(SqlFnEffect::InvalidateTable(conn, key));
                    }
                    SqlDdlEffect::InvalidateTable(name) => {
                        self.invalidate_table_on_conn(conn, &name.to_ascii_lowercase());
                    }
                    SqlDdlEffect::InvalidateAll => {
                        self.invalidate_conn(conn);
                    }
                }
            }
        } else if !target.unknown && !target.conns.is_empty() {
            for eff in effects {
                match eff {
                    SqlDdlEffect::CreateTable { name, .. }
                    | SqlDdlEffect::InvalidateTable(name) => {
                        let key = name.to_ascii_lowercase();
                        for &conn in &target.conns {
                            self.invalidate_table_on_conn(conn, &key);
                        }
                    }
                    SqlDdlEffect::InvalidateAll => {
                        for &conn in &target.conns {
                            self.invalidate_conn(conn);
                        }
                    }
                }
            }
        } else {
            // Untracked/escaped receiver (`arr[0].exec_batch(...)`): conservatively invalidate.
            for eff in effects {
                match eff {
                    SqlDdlEffect::CreateTable { name, .. }
                    | SqlDdlEffect::InvalidateTable(name) => {
                        self.invalidate_table_all(&name.to_ascii_lowercase());
                    }
                    SqlDdlEffect::InvalidateAll => {
                        self.invalidate_everything();
                    }
                }
            }
        }
    }

    /// Handle a non-`Sqlite`-method / non-`Relation::Database` call:
    /// - Enum variant constructors propagate contained `SqlConnSet`s without invalidating.
    /// - Calls to functions/methods/closures with recorded or pre-indexed outer SQL effects
    ///   apply those invalidations.
    /// - Calls passing a `Sqlite` handle (as an argument or dot-method receiver, directly or
    ///   wrapped) invalidate that handle's tables.
    pub(crate) fn on_call(&mut self, call_expr: &Expr, call: &Call, solver: &Solver) {
        if let Some(dec) = Self::call_callee_dec(call, solver) {
            if matches!(solver.decs[dec].kind, DecKind::Variant { .. }) {
                let mut wrapped = SqlConnSet::default();
                for arg in &call.arguments {
                    self.collect_expr_conns(&arg.value, solver, &mut wrapped);
                }
                if !wrapped.is_empty() {
                    self.node_conns.insert(call_expr.id(), wrapped);
                }
                return;
            }
            if let Some(effs) = self.fn_effects.get(&dec).cloned() {
                for eff in &effs {
                    self.apply_fn_effect(eff);
                }
            }
            if let Some(effs) = self.static_fn_effects.get(&dec).cloned() {
                for eff in &effs {
                    self.apply_static_fn_effect(eff);
                }
            }
            if let Some(effs) = self.closure_decs.get(&dec).cloned() {
                for eff in &effs {
                    self.apply_fn_effect(eff);
                }
            }
        }
        if let Some(effs) = self.closure_nodes.get(&call.left.id()).cloned() {
            for eff in &effs {
                self.apply_fn_effect(eff);
            }
        }
        // Invalidate any SQLite connection passed to an arbitrary function/method call
        // (including dot-method receivers like `repo.migrate()`), and also apply effects
        // of any SQL-mutating closure passed as an argument or receiver.
        let mut arg_conns = SqlConnSet::default();
        let mut cb_effects = Vec::new();
        if let ExprKind::Access(Access::Dot { left: recv, .. }) = call.left.kind()
            && !Self::is_sqlite_ty(recv, solver)
        {
            self.collect_expr_conns(recv, solver, &mut arg_conns);
            if let Some(effs) = self.expr_closure_effects(recv, solver) {
                cb_effects.extend(effs);
            }
        }
        for arg in &call.arguments {
            self.collect_expr_conns(&arg.value, solver, &mut arg_conns);
            if let Some(effs) = self.expr_closure_effects(&arg.value, solver) {
                cb_effects.extend(effs);
            }
        }
        if !arg_conns.is_empty() {
            self.invalidate_conns(&arg_conns);
        }
        for eff in &cb_effects {
            self.apply_fn_effect(eff);
        }
    }

    /// Apply recorded or pre-indexed outer SQLite effects when a non-inline callable
    /// expression (named function, forward-defined function, or stored closure variable)
    /// is invoked implicitly — e.g. as the handler of `expr absolve handler`.
    pub(crate) fn on_callable_expr(&mut self, mut callee: &Expr, solver: &Solver) {
        while let ExprKind::Grouping(g) = callee.kind() {
            callee = &g.inner;
        }
        if let Some(dec) = Self::callable_expr_dec(callee, solver) {
            if matches!(solver.decs[dec].kind, DecKind::Variant { .. }) {
                return;
            }
            if let Some(effs) = self.fn_effects.get(&dec).cloned() {
                for eff in &effs {
                    self.apply_fn_effect(eff);
                }
            }
            if let Some(effs) = self.static_fn_effects.get(&dec).cloned() {
                for eff in &effs {
                    self.apply_static_fn_effect(eff);
                }
            }
            if let Some(effs) = self.closure_decs.get(&dec).cloned() {
                for eff in &effs {
                    self.apply_fn_effect(eff);
                }
            }
        }
        if let Some(effs) = self.closure_nodes.get(&callee.id()).cloned() {
            for eff in &effs {
                self.apply_fn_effect(eff);
            }
        }
    }

    /// Pre-invalidate SQLite tables mutated anywhere inside a loop body before checking the
    /// loop body so iteration 2+ cannot rely on pre-loop static SQLite schemas.
    pub(crate) fn pre_invalidate_loop(&mut self, body: &Expr, solver: &Solver) {
        self.scan_loop_expr(body, solver);
    }

    fn scan_loop_stmt(&mut self, stmt: &Stmt, solver: &Solver) {
        match stmt.kind() {
            StmtKind::Let(l) => {
                self.scan_loop_expr(&l.right, solver);
                if let Some(el) = &l.else_branch {
                    self.scan_loop_expr(el, solver);
                }
            }
            StmtKind::Assignment(a) => {
                self.scan_loop_expr(&a.left, solver);
                self.scan_loop_expr(&a.right, solver);
            }
            StmtKind::Expr(e) => self.scan_loop_expr(e, solver),
            StmtKind::Item(item) => {
                if let ItemKind::Const(c) = item.kind() {
                    self.scan_loop_expr(&c.right, solver);
                }
            }
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }

    fn scan_loop_expr(&mut self, expr: &Expr, solver: &Solver) {
        match expr.kind() {
            ExprKind::Grouping(g) => self.scan_loop_expr(&g.inner, solver),
            ExprKind::Propagate(p) => self.scan_loop_expr(&p.expr, solver),
            ExprKind::Unwrap(u) => self.scan_loop_expr(&u.expr, solver),
            ExprKind::Absolve(a) => {
                self.scan_loop_expr(&a.left, solver);
                let mut handler = &a.handler;
                while let ExprKind::Grouping(g) = handler.kind() {
                    handler = &g.inner;
                }
                if let ExprKind::Closure(cl) = handler.kind() {
                    self.scan_loop_expr(&cl.body, solver);
                } else {
                    self.scan_loop_expr(&a.handler, solver);
                    self.on_callable_expr(handler, solver);
                }
            }
            ExprKind::Catch(c) => {
                self.scan_loop_expr(&c.body, solver);
                self.scan_loop_expr(&c.handler, solver);
            }
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.scan_loop_stmt(s, solver);
                }
                if let Some(y) = &b.yielded_expr {
                    self.scan_loop_expr(y, solver);
                }
            }
            ExprKind::If(i) => {
                self.scan_loop_expr(&i.condition, solver);
                self.scan_loop_expr(&i.main_body, solver);
                if let Some(el) = &i.else_expr {
                    self.scan_loop_expr(el, solver);
                }
            }
            ExprKind::Match(m) => {
                self.scan_loop_expr(&m.identity, solver);
                for c in &m.cases {
                    if let Some(g) = c.guard() {
                        self.scan_loop_expr(g, solver);
                    }
                    self.scan_loop_expr(c.body(), solver);
                }
            }
            ExprKind::For(f) => {
                self.scan_loop_expr(&f.iterator, solver);
                self.scan_loop_expr(&f.body, solver);
            }
            ExprKind::While(w) => {
                self.scan_loop_expr(&w.header, solver);
                self.scan_loop_expr(&w.body, solver);
            }
            ExprKind::Loop(l) => self.scan_loop_expr(&l.body, solver),
            ExprKind::Call(call) => {
                for arg in &call.arguments {
                    self.scan_loop_expr(&arg.value, solver);
                }
                match call.left.kind() {
                    ExprKind::Access(Access::Dot {
                        left: recv, right, ..
                    }) => {
                        self.scan_loop_expr(recv, solver);
                        if let Some(method) = right.as_ident().map(|i| i.lexeme.as_str())
                            && is_sqlite_sql_method(method)
                            && Self::is_sqlite_ty(recv, solver)
                        {
                            let target = self.expr_conns(recv, solver);
                            let sql_lit = call
                                .arguments
                                .first()
                                .and_then(|a| Self::static_sql_str(&a.value, solver));
                            if let Some(sql) = sql_lit {
                                for eff in parse_sqlite_ddl_effects(&sql) {
                                    match eff {
                                        SqlDdlEffect::CreateTable { name, .. }
                                        | SqlDdlEffect::InvalidateTable(name) => {
                                            let key = name.to_ascii_lowercase();
                                            if target.unknown || target.is_empty() {
                                                self.invalidate_table_all(&key);
                                            } else {
                                                for &c in &target.conns {
                                                    self.invalidate_table_on_conn(c, &key);
                                                }
                                            }
                                        }
                                        SqlDdlEffect::InvalidateAll => {
                                            if target.unknown || target.is_empty() {
                                                self.invalidate_everything();
                                            } else {
                                                self.invalidate_conns(&target);
                                            }
                                        }
                                    }
                                }
                            } else if target.unknown || target.is_empty() {
                                self.invalidate_everything();
                            } else {
                                self.invalidate_conns(&target);
                            }
                        } else if !Self::is_sqlite_ty(recv, solver) {
                            self.on_call(expr, call, solver);
                        }
                    }
                    ExprKind::Access(Access::DoubleColon { left, right }) => {
                        let path = left.to_string();
                        let rname = right.lexeme.as_str();
                        if path != "Relation"
                            && !path.ends_with("::Relation")
                            && path != "Predicate"
                            && !path.ends_with("::Predicate")
                            && path != "Sqlite"
                            && !path.ends_with("::Sqlite")
                            && rname != "__rel_query"
                            && rname != "__rel_metric"
                        {
                            self.on_call(expr, call, solver);
                        }
                    }
                    ExprKind::Ident(callee) => {
                        if callee.lexeme != "__rel_query" && callee.lexeme != "__rel_metric" {
                            self.on_call(expr, call, solver);
                        }
                    }
                    _ => self.on_call(expr, call, solver),
                }
            }
            ExprKind::Evaluation(ev) => {
                self.scan_loop_expr(&ev.left, solver);
                self.scan_loop_expr(&ev.right, solver);
            }
            ExprKind::Equality(eq) => {
                self.scan_loop_expr(&eq.left, solver);
                self.scan_loop_expr(&eq.right, solver);
            }
            ExprKind::Logical(l) => {
                self.scan_loop_expr(&l.left, solver);
                self.scan_loop_expr(&l.right, solver);
            }
            ExprKind::Unary(u) => self.scan_loop_expr(&u.right, solver),
            ExprKind::Access(Access::Dot { left, .. }) => self.scan_loop_expr(left, solver),
            ExprKind::Access(Access::Square { left, key, .. }) => {
                self.scan_loop_expr(left, solver);
                self.scan_loop_expr(key, solver);
            }
            ExprKind::Literal(Literal::Array(es) | Literal::Tuple(es)) => {
                for e in es {
                    self.scan_loop_expr(e, solver);
                }
            }
            ExprKind::Literal(Literal::Record(fs)) => {
                for (_, e) in fs {
                    self.scan_loop_expr(e, solver);
                }
            }
            ExprKind::Literal(Literal::Struct(sl)) => {
                for (_, e) in &sl.fields {
                    self.scan_loop_expr(e, solver);
                }
                if let Some(base) = &sl.base {
                    self.scan_loop_expr(base, solver);
                }
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.scan_loop_expr(v, solver);
                }
            }
            ExprKind::Raise(r) => self.scan_loop_expr(&r.value, solver),
            ExprKind::Collect(c) => self.scan_loop_expr(&c.value, solver),
            ExprKind::Coalescence(c) => {
                self.scan_loop_expr(&c.left, solver);
                self.scan_loop_expr(&c.right, solver);
            }
            ExprKind::Range(r) => {
                self.scan_loop_expr(&r.start, solver);
                self.scan_loop_expr(&r.end, solver);
            }
            ExprKind::In(i) => {
                self.scan_loop_expr(&i.left, solver);
                self.scan_loop_expr(&i.right, solver);
            }
            ExprKind::Is(i) => self.scan_loop_expr(&i.left, solver),
            ExprKind::FString(fs) => {
                for p in &fs.parts {
                    if let parse::FStringPart::Expr(e) = p {
                        self.scan_loop_expr(e, solver);
                    }
                }
            }
            // Do not execute nested closure bodies during loop pre-scan.
            ExprKind::Closure(_)
            | ExprKind::Ident(_)
            | ExprKind::Literal(_)
            | ExprKind::Access(_)
            | ExprKind::Atom(_)
            | ExprKind::Break(_)
            | ExprKind::Continue(_)
            | ExprKind::Poison(_) => {}
        }
    }

    fn lookup_table_on_conns(&self, target: &SqlConnSet, table_name: &str) -> Option<RelSchema> {
        if target.unknown || target.conns.is_empty() {
            return None;
        }
        let key = table_name.to_ascii_lowercase();
        let first = self.tables.get(&target.conns[0])?.get(&key)?;
        for c in &target.conns[1..] {
            if self.tables.get(c).and_then(|m| m.get(&key)) != Some(first) {
                return None;
            }
        }
        Some(first.clone())
    }

    /// Record live SQLite provenance on a `Relation::Database(db, table)` node and return its
    /// current static schema if every aliased connection agrees on it.
    pub(crate) fn record_and_lookup_relation_db(
        &mut self,
        call_node: NodeId,
        db_expr: &Expr,
        table_name: &str,
        solver: &Solver,
    ) -> Option<RelSchema> {
        let conns = self.expr_conns(db_expr, solver);
        self.rel_db_nodes
            .insert(call_node, (conns.clone(), table_name.to_string()));
        self.lookup_table_on_conns(&conns, table_name)
    }

    /// Propagate live SQLite provenance from `Scoped.source` onto the `Scoped { ... }` literal.
    pub(crate) fn propagate_scoped_source(
        &mut self,
        scoped_node: NodeId,
        source_expr: &Expr,
        solver: &Solver,
    ) {
        if let Some(src) = self.expr_rel_db_source(source_expr, solver) {
            self.rel_db_nodes.insert(scoped_node, src);
        }
    }

    /// Re-verify a `Scoped` expression backed by `Relation::Database` against the CURRENT
    /// `SqlTableState` at `query rel` time so DDL executed after `let s = Scoped { ... }`
    /// invalidates `s` too.
    pub(crate) fn lookup_live_scoped_db_schema(
        &self,
        scoped_expr: &Expr,
        solver: &Solver,
    ) -> Option<Evidence<RelSchema>> {
        let (conns, table_name) = self.expr_rel_db_source(scoped_expr, solver)?;
        Some(match self.lookup_table_on_conns(&conns, &table_name) {
            Some(schema) => Evidence::Static(schema),
            None => Evidence::dynamic("invalidated or unknown SQLite table schema"),
        })
    }
}

#[derive(Default)]
struct SqlFnLocalInfo {
    locals: FxHashSet<DecId>,
    /// Direct `Sqlite`-typed parameters of the function (never reassigned or escaped to non-Sqlite calls).
    param_dbs: FxHashSet<DecId>,
    /// Locals initialized directly from a `Sqlite::*` constructor (never reassigned or escaped).
    fresh_local_dbs: FxHashSet<DecId>,
    /// Non-reassigned locals that alias one or more outer bindings.
    local_outer_aliases: FxHashMap<DecId, Vec<DecId>>,
    /// Locals reassigned or potentially mutated via call arguments inside the function body.
    reassigned: FxHashSet<DecId>,
}

struct SqlAstIndexer<'a> {
    solver: &'a Solver,
    fn_direct_effects: FxHashMap<DecId, Vec<StaticSqlFnEffect>>,
    fn_direct_calls: FxHashMap<DecId, Vec<DecId>>,
}

impl<'a> SqlAstIndexer<'a> {
    fn push_effect(&mut self, fn_dec: DecId, eff: StaticSqlFnEffect) {
        let list = self.fn_direct_effects.entry(fn_dec).or_default();
        if !list.contains(&eff) {
            list.push(eff);
        }
    }

    fn push_call(&mut self, caller: DecId, callee: DecId) {
        let list = self.fn_direct_calls.entry(caller).or_default();
        if !list.contains(&callee) {
            list.push(callee);
        }
    }

    fn collect_pat_decs(&self, pat: &Pat, out: &mut FxHashSet<DecId>) {
        match pat.kind() {
            PatKind::Ident(ident) => {
                if let Some(&dec) = self
                    .solver
                    .node_decs
                    .get(&pat.id())
                    .or_else(|| self.solver.node_decs.get(&ident.id))
                {
                    out.insert(dec);
                }
            }
            PatKind::NullBind(inner) => self.collect_pat_decs(inner, out),
            PatKind::Tuple(pats) | PatKind::TupleVariant(_, pats) | PatKind::Or(pats) => {
                for p in pats {
                    self.collect_pat_decs(p, out);
                }
            }
            PatKind::Struct(_, fields) => {
                for p in fields.values() {
                    self.collect_pat_decs(p, out);
                }
            }
            _ => {}
        }
    }

    fn pat_single_dec(&self, pat: &Pat) -> Option<DecId> {
        match pat.kind() {
            PatKind::Ident(ident) => self
                .solver
                .node_decs
                .get(&pat.id())
                .or_else(|| self.solver.node_decs.get(&ident.id))
                .copied(),
            PatKind::NullBind(inner) => self.pat_single_dec(inner),
            _ => None,
        }
    }

    fn expr_single_dec(&self, expr: &Expr) -> Option<DecId> {
        match expr.kind() {
            ExprKind::Grouping(g) => self.expr_single_dec(&g.inner),
            ExprKind::Propagate(p) => self.expr_single_dec(&p.expr),
            ExprKind::Unwrap(u) => self.expr_single_dec(&u.expr),
            ExprKind::Ident(_) => SqlTableState::dec_of_expr(expr, self.solver),
            _ => None,
        }
    }

    fn root_dec_of_place(&self, expr: &Expr) -> Option<DecId> {
        match expr.kind() {
            ExprKind::Grouping(g) => self.root_dec_of_place(&g.inner),
            ExprKind::Propagate(p) => self.root_dec_of_place(&p.expr),
            ExprKind::Unwrap(u) => self.root_dec_of_place(&u.expr),
            ExprKind::Access(Access::Dot { left, .. } | Access::Square { left, .. }) => {
                self.root_dec_of_place(left)
            }
            _ => SqlTableState::dec_of_expr(expr, self.solver),
        }
    }

    fn is_non_mutating_rel_or_sqlite_call(&self, call: &Call) -> bool {
        if let Some(dec) = SqlTableState::call_callee_dec(call, self.solver)
            && matches!(self.solver.decs[dec].kind, DecKind::Variant { .. })
        {
            return true;
        }
        match call.left.kind() {
            ExprKind::Access(Access::DoubleColon { left, right }) => {
                let path = left.to_string();
                let rname = right.lexeme.as_str();
                path == "Sqlite"
                    || path.ends_with("::Sqlite")
                    || path == "Relation"
                    || path.ends_with("::Relation")
                    || path == "Predicate"
                    || path.ends_with("::Predicate")
                    || rname == "__rel_query"
                    || rname == "__rel_metric"
            }
            ExprKind::Ident(callee) => {
                matches!(callee.lexeme.as_str(), "__rel_query" | "__rel_metric")
            }
            _ => false,
        }
    }

    fn index_top_stmt(&mut self, stmt: &Stmt) {
        match stmt.kind() {
            StmtKind::Item(item) => self.index_item(item),
            StmtKind::Let(l) => {
                self.index_top_expr(&l.right);
                if let Some(el) = &l.else_branch {
                    self.index_top_expr(el);
                }
            }
            StmtKind::Assignment(a) => {
                self.index_top_expr(&a.left);
                self.index_top_expr(&a.right);
            }
            StmtKind::Expr(e) => self.index_top_expr(e),
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }

    fn index_top_expr(&mut self, expr: &Expr) {
        match expr.kind() {
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.index_top_stmt(s);
                }
                if let Some(y) = &b.yielded_expr {
                    self.index_top_expr(y);
                }
            }
            ExprKind::If(i) => {
                self.index_top_expr(&i.condition);
                self.index_top_expr(&i.main_body);
                if let Some(el) = &i.else_expr {
                    self.index_top_expr(el);
                }
            }
            ExprKind::Match(m) => {
                self.index_top_expr(&m.identity);
                for c in &m.cases {
                    if let Some(g) = c.guard() {
                        self.index_top_expr(g);
                    }
                    self.index_top_expr(c.body());
                }
            }
            ExprKind::Closure(cl) => self.index_top_expr(&cl.body),
            ExprKind::For(f) => {
                self.index_top_expr(&f.iterator);
                self.index_top_expr(&f.body);
            }
            ExprKind::While(w) => {
                self.index_top_expr(&w.header);
                self.index_top_expr(&w.body);
            }
            ExprKind::Loop(l) => self.index_top_expr(&l.body),
            ExprKind::Grouping(g) => self.index_top_expr(&g.inner),
            ExprKind::Propagate(p) => self.index_top_expr(&p.expr),
            ExprKind::Unwrap(u) => self.index_top_expr(&u.expr),
            ExprKind::Absolve(a) => {
                self.index_top_expr(&a.left);
                self.index_top_expr(&a.handler);
            }
            ExprKind::Catch(c) => {
                self.index_top_expr(&c.body);
                self.index_top_expr(&c.handler);
            }
            ExprKind::Call(call) => {
                self.index_top_expr(&call.left);
                for arg in &call.arguments {
                    self.index_top_expr(&arg.value);
                }
            }
            _ => {}
        }
    }

    fn index_item(&mut self, item: &Item) {
        match item.kind() {
            ItemKind::Function(func) => {
                let dec = self
                    .solver
                    .node_decs
                    .get(&item.id())
                    .or_else(|| self.solver.node_decs.get(&func.name.id))
                    .copied();
                self.index_function(func, dec);
            }
            ItemKind::Impl(imp) => {
                for sub in &imp.items {
                    self.index_item(sub);
                }
            }
            ItemKind::Const(con) => self.index_top_expr(&con.right),
            _ => {}
        }
    }

    fn index_function(&mut self, func: &Function, fn_dec: Option<DecId>) {
        let mut info = SqlFnLocalInfo::default();
        for p in &func.parameters {
            self.collect_pat_decs(&p.left, &mut info.locals);
            if let Some(dec) = self.pat_single_dec(&p.left)
                && SqlTableState::is_sqlite_dec(dec, self.solver)
            {
                info.param_dbs.insert(dec);
            }
        }
        self.collect_fn_locals_expr(&func.body, &mut info);
        for &d in &info.reassigned {
            info.param_dbs.remove(&d);
            info.fresh_local_dbs.remove(&d);
        }
        if let Some(dec) = fn_dec {
            self.scan_fn_expr(&func.body, dec, &mut info);
        } else {
            self.index_top_expr(&func.body);
        }
    }

    fn collect_fn_locals_stmt(&self, stmt: &Stmt, info: &mut SqlFnLocalInfo) {
        match stmt.kind() {
            StmtKind::Let(l) => {
                self.collect_pat_decs(&l.left, &mut info.locals);
                if let Some(dec) = self.pat_single_dec(&l.left)
                    && SqlTableState::is_sqlite_ctor_expr(&l.right)
                {
                    info.fresh_local_dbs.insert(dec);
                }
                self.collect_fn_locals_expr(&l.right, info);
                if let Some(el) = &l.else_branch {
                    self.collect_fn_locals_expr(el, info);
                }
            }
            StmtKind::Assignment(a) => {
                if let Some(d) = self.root_dec_of_place(&a.left) {
                    info.reassigned.insert(d);
                }
                self.collect_fn_locals_expr(&a.left, info);
                self.collect_fn_locals_expr(&a.right, info);
            }
            StmtKind::Expr(e) => self.collect_fn_locals_expr(e, info),
            // Nested items have their own scopes; indexed independently in `scan_fn_stmt`.
            StmtKind::Item(_) | StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }

    fn collect_fn_locals_expr(&self, expr: &Expr, info: &mut SqlFnLocalInfo) {
        match expr.kind() {
            ExprKind::Grouping(g) => self.collect_fn_locals_expr(&g.inner, info),
            ExprKind::Propagate(p) => self.collect_fn_locals_expr(&p.expr, info),
            ExprKind::Unwrap(u) => self.collect_fn_locals_expr(&u.expr, info),
            ExprKind::Absolve(a) => {
                self.collect_fn_locals_expr(&a.left, info);
                self.collect_fn_locals_expr(&a.handler, info);
            }
            ExprKind::Catch(c) => {
                self.collect_fn_locals_expr(&c.body, info);
                self.collect_fn_locals_expr(&c.handler, info);
            }
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.collect_fn_locals_stmt(s, info);
                }
                if let Some(y) = &b.yielded_expr {
                    self.collect_fn_locals_expr(y, info);
                }
            }
            ExprKind::If(i) => {
                self.collect_fn_locals_expr(&i.condition, info);
                self.collect_fn_locals_expr(&i.main_body, info);
                if let Some(el) = &i.else_expr {
                    self.collect_fn_locals_expr(el, info);
                }
            }
            ExprKind::Match(m) => {
                self.collect_fn_locals_expr(&m.identity, info);
                for c in &m.cases {
                    self.collect_pat_decs(c.pat(), &mut info.locals);
                    if let Some(g) = c.guard() {
                        self.collect_fn_locals_expr(g, info);
                    }
                    self.collect_fn_locals_expr(c.body(), info);
                }
            }
            ExprKind::Call(call) => {
                self.collect_fn_locals_expr(&call.left, info);
                for arg in &call.arguments {
                    self.collect_fn_locals_expr(&arg.value, info);
                }
                let is_sqlite_dot = matches!(
                    call.left.kind(),
                    ExprKind::Access(Access::Dot { left: recv, .. })
                        if SqlTableState::is_sqlite_ty(recv, self.solver)
                );
                if !is_sqlite_dot && !self.is_non_mutating_rel_or_sqlite_call(call) {
                    // Passing a local SQLite variable to an arbitrary call (including `&tmp` inout)
                    // may rebind or alias it; never assume it stays a fresh unaliased local.
                    for arg in &call.arguments {
                        if let Some(d) = self.root_dec_of_place(&arg.value)
                            && SqlTableState::is_sqlite_dec(d, self.solver)
                        {
                            info.reassigned.insert(d);
                        }
                    }
                }
            }
            ExprKind::Evaluation(ev) => {
                self.collect_fn_locals_expr(&ev.left, info);
                self.collect_fn_locals_expr(&ev.right, info);
            }
            ExprKind::Equality(eq) => {
                self.collect_fn_locals_expr(&eq.left, info);
                self.collect_fn_locals_expr(&eq.right, info);
            }
            ExprKind::Logical(l) => {
                self.collect_fn_locals_expr(&l.left, info);
                self.collect_fn_locals_expr(&l.right, info);
            }
            ExprKind::Unary(u) => self.collect_fn_locals_expr(&u.right, info),
            ExprKind::Access(acc) => match acc {
                Access::Dot { left, .. } => self.collect_fn_locals_expr(left, info),
                Access::Square { left, key, .. } => {
                    self.collect_fn_locals_expr(left, info);
                    self.collect_fn_locals_expr(key, info);
                }
                Access::DoubleColon { .. } | Access::Identity { .. } => {}
            },
            ExprKind::Closure(cl) => {
                for p in &cl.parameters {
                    self.collect_pat_decs(&p.left, &mut info.locals);
                }
                self.collect_fn_locals_expr(&cl.body, info);
            }
            ExprKind::For(f) => {
                self.collect_fn_locals_expr(&f.iterator, info);
                self.collect_pat_decs(&f.binding, &mut info.locals);
                self.collect_fn_locals_expr(&f.body, info);
            }
            ExprKind::While(w) => {
                self.collect_fn_locals_expr(&w.header, info);
                self.collect_fn_locals_expr(&w.body, info);
            }
            ExprKind::Loop(l) => self.collect_fn_locals_expr(&l.body, info),
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.collect_fn_locals_expr(v, info);
                }
            }
            ExprKind::Raise(r) => self.collect_fn_locals_expr(&r.value, info),
            ExprKind::Collect(c) => self.collect_fn_locals_expr(&c.value, info),
            ExprKind::Coalescence(c) => {
                self.collect_fn_locals_expr(&c.left, info);
                self.collect_fn_locals_expr(&c.right, info);
            }
            ExprKind::Range(r) => {
                self.collect_fn_locals_expr(&r.start, info);
                self.collect_fn_locals_expr(&r.end, info);
            }
            ExprKind::In(i) => {
                self.collect_fn_locals_expr(&i.left, info);
                self.collect_fn_locals_expr(&i.right, info);
            }
            ExprKind::Is(i) => self.collect_fn_locals_expr(&i.left, info),
            ExprKind::FString(fs) => {
                for p in &fs.parts {
                    if let parse::FStringPart::Expr(e) = p {
                        self.collect_fn_locals_expr(e, info);
                    }
                }
            }
            ExprKind::Literal(lit) => match lit {
                Literal::Array(es) | Literal::Tuple(es) => {
                    for e in es {
                        self.collect_fn_locals_expr(e, info);
                    }
                }
                Literal::Record(fs) => {
                    for (_, e) in fs {
                        self.collect_fn_locals_expr(e, info);
                    }
                }
                Literal::Struct(sl) => {
                    for (_, e) in &sl.fields {
                        self.collect_fn_locals_expr(e, info);
                    }
                    if let Some(base) = &sl.base {
                        self.collect_fn_locals_expr(base, info);
                    }
                }
                _ => {}
            },
            ExprKind::Ident(_)
            | ExprKind::Atom(_)
            | ExprKind::Break(_)
            | ExprKind::Continue(_)
            | ExprKind::Poison(_) => {}
        }
    }

    fn collect_expr_outer_decs(
        &self,
        expr: &Expr,
        info: &SqlFnLocalInfo,
        out: &mut Vec<DecId>,
    ) {
        match expr.kind() {
            ExprKind::Grouping(g) => self.collect_expr_outer_decs(&g.inner, info, out),
            ExprKind::Propagate(p) => self.collect_expr_outer_decs(&p.expr, info, out),
            ExprKind::Unwrap(u) => self.collect_expr_outer_decs(&u.expr, info, out),
            ExprKind::Absolve(a) => {
                self.collect_expr_outer_decs(&a.left, info, out);
                self.collect_expr_outer_decs(&a.handler, info, out);
            }
            ExprKind::Catch(c) => {
                self.collect_expr_outer_decs(&c.body, info, out);
                self.collect_expr_outer_decs(&c.handler, info, out);
            }
            ExprKind::Ident(_) => {
                if let Some(d) = SqlTableState::dec_of_expr(expr, self.solver) {
                    if !info.locals.contains(&d) {
                        if !out.contains(&d) {
                            out.push(d);
                        }
                    } else if let Some(aliases) = info.local_outer_aliases.get(&d) {
                        for &od in aliases {
                            if !out.contains(&od) {
                                out.push(od);
                            }
                        }
                    }
                }
            }
            ExprKind::Access(Access::Dot { left, .. } | Access::Square { left, .. }) => {
                self.collect_expr_outer_decs(left, info, out);
            }
            ExprKind::Literal(Literal::Array(es) | Literal::Tuple(es)) => {
                for e in es {
                    self.collect_expr_outer_decs(e, info, out);
                }
            }
            ExprKind::Literal(Literal::Record(fs)) => {
                for (_, e) in fs {
                    self.collect_expr_outer_decs(e, info, out);
                }
            }
            ExprKind::Literal(Literal::Struct(sl)) => {
                for (_, e) in &sl.fields {
                    self.collect_expr_outer_decs(e, info, out);
                }
                if let Some(base) = &sl.base {
                    self.collect_expr_outer_decs(base, info, out);
                }
            }
            ExprKind::Call(call) => {
                if let Some(dec) = SqlTableState::call_callee_dec(call, self.solver)
                    && matches!(self.solver.decs[dec].kind, DecKind::Variant { .. })
                {
                    for arg in &call.arguments {
                        self.collect_expr_outer_decs(&arg.value, info, out);
                    }
                }
            }
            _ => {}
        }
    }

    fn record_escaped_arg(&mut self, fn_dec: DecId, expr: &Expr, info: &SqlFnLocalInfo) {
        if SqlTableState::is_sqlite_ctor_expr(expr) {
            return;
        }
        if let Some(d) = self.expr_single_dec(expr)
            && (info.fresh_local_dbs.contains(&d) || info.param_dbs.contains(&d))
        {
            return;
        }
        let mut outer_decs = Vec::new();
        self.collect_expr_outer_decs(expr, info, &mut outer_decs);
        for d in &outer_decs {
            if SqlTableState::dec_may_contain_sqlite(*d, self.solver) {
                self.push_effect(fn_dec, StaticSqlFnEffect::InvalidateDecIfTracked(*d));
            }
        }
        if outer_decs.is_empty() && SqlTableState::is_sqlite_ty(expr, self.solver) {
            self.push_effect(fn_dec, StaticSqlFnEffect::InvalidateEverything);
        }
    }

    fn scan_fn_stmt(&mut self, stmt: &Stmt, fn_dec: DecId, info: &mut SqlFnLocalInfo) {
        match stmt.kind() {
            StmtKind::Let(l) => {
                self.scan_fn_expr(&l.right, fn_dec, info);
                if let Some(el) = &l.else_branch {
                    self.scan_fn_expr(el, fn_dec, info);
                }
                if let Some(dec) = self.pat_single_dec(&l.left)
                    && !info.reassigned.contains(&dec)
                {
                    if let Some(src_dec) = self.expr_single_dec(&l.right) {
                        if info.fresh_local_dbs.contains(&src_dec) {
                            info.fresh_local_dbs.insert(dec);
                        } else if info.param_dbs.contains(&src_dec) {
                            info.param_dbs.insert(dec);
                        }
                    }
                    let mut outer_decs = Vec::new();
                    self.collect_expr_outer_decs(&l.right, info, &mut outer_decs);
                    if !outer_decs.is_empty() {
                        info.local_outer_aliases.insert(dec, outer_decs);
                    }
                }
            }
            StmtKind::Assignment(a) => {
                self.scan_fn_expr(&a.left, fn_dec, info);
                self.scan_fn_expr(&a.right, fn_dec, info);
            }
            StmtKind::Expr(e) => self.scan_fn_expr(e, fn_dec, info),
            StmtKind::Item(item) => self.index_item(item),
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => {}
        }
    }

    fn scan_fn_expr(&mut self, expr: &Expr, fn_dec: DecId, info: &mut SqlFnLocalInfo) {
        match expr.kind() {
            ExprKind::Grouping(g) => self.scan_fn_expr(&g.inner, fn_dec, info),
            ExprKind::Propagate(p) => self.scan_fn_expr(&p.expr, fn_dec, info),
            ExprKind::Unwrap(u) => self.scan_fn_expr(&u.expr, fn_dec, info),
            ExprKind::Absolve(a) => {
                self.scan_fn_expr(&a.left, fn_dec, info);
                self.scan_fn_expr(&a.handler, fn_dec, info);
                let mut handler = &a.handler;
                while let ExprKind::Grouping(g) = handler.kind() {
                    handler = &g.inner;
                }
                if !matches!(handler.kind(), ExprKind::Closure(_))
                    && let Some(callee) = SqlTableState::callable_expr_dec(handler, self.solver)
                {
                    if matches!(self.solver.decs[callee].kind, DecKind::Item { .. }) {
                        self.push_call(fn_dec, callee);
                    } else if !info.locals.contains(&callee) {
                        self.push_effect(fn_dec, StaticSqlFnEffect::CallClosureDec(callee));
                    }
                }
            }
            ExprKind::Catch(c) => {
                self.scan_fn_expr(&c.body, fn_dec, info);
                self.scan_fn_expr(&c.handler, fn_dec, info);
            }
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.scan_fn_stmt(s, fn_dec, info);
                }
                if let Some(y) = &b.yielded_expr {
                    self.scan_fn_expr(y, fn_dec, info);
                }
            }
            ExprKind::If(i) => {
                self.scan_fn_expr(&i.condition, fn_dec, info);
                self.scan_fn_expr(&i.main_body, fn_dec, info);
                if let Some(el) = &i.else_expr {
                    self.scan_fn_expr(el, fn_dec, info);
                }
            }
            ExprKind::Match(m) => {
                self.scan_fn_expr(&m.identity, fn_dec, info);
                for c in &m.cases {
                    if let Some(g) = c.guard() {
                        self.scan_fn_expr(g, fn_dec, info);
                    }
                    self.scan_fn_expr(c.body(), fn_dec, info);
                }
            }
            ExprKind::Call(call) => {
                self.scan_fn_expr(&call.left, fn_dec, info);
                for arg in &call.arguments {
                    self.scan_fn_expr(&arg.value, fn_dec, info);
                }

                // 1. Direct `Sqlite` method call (`db.exec_batch(...)`, `db.query(...)`, etc.).
                if let ExprKind::Access(Access::Dot {
                    left: recv, right, ..
                }) = call.left.kind()
                    && SqlTableState::is_sqlite_ty(recv, self.solver)
                {
                    if let Some(method) = right.as_ident().map(|i| i.lexeme.as_str())
                        && is_sqlite_sql_method(method)
                    {
                        if let Some(d) = self.expr_single_dec(recv)
                            && (info.fresh_local_dbs.contains(&d) || info.param_dbs.contains(&d))
                        {
                            return;
                        }
                        let mut outer_targets = Vec::new();
                        if let Some(d) = self.root_dec_of_place(recv) {
                            if !info.locals.contains(&d) {
                                outer_targets.push(d);
                            } else if let Some(aliases) = info.local_outer_aliases.get(&d) {
                                outer_targets.extend(aliases.iter().copied());
                            }
                        }
                        let sql_opt = call
                            .arguments
                            .first()
                            .and_then(|a| SqlTableState::static_sql_str(&a.value, self.solver));
                        if let Some(sql) = sql_opt {
                            for eff in parse_sqlite_ddl_effects(&sql) {
                                match eff {
                                    SqlDdlEffect::CreateTable { name, .. }
                                    | SqlDdlEffect::InvalidateTable(name) => {
                                        let key = name.to_ascii_lowercase();
                                        if outer_targets.is_empty() {
                                            self.push_effect(
                                                fn_dec,
                                                StaticSqlFnEffect::InvalidateTableAll(key),
                                            );
                                        } else {
                                            for &d in &outer_targets {
                                                self.push_effect(
                                                    fn_dec,
                                                    StaticSqlFnEffect::InvalidateDecTable(
                                                        d,
                                                        key.clone(),
                                                    ),
                                                );
                                            }
                                        }
                                    }
                                    SqlDdlEffect::InvalidateAll => {
                                        if outer_targets.is_empty() {
                                            self.push_effect(
                                                fn_dec,
                                                StaticSqlFnEffect::InvalidateEverything,
                                            );
                                        } else {
                                            for &d in &outer_targets {
                                                self.push_effect(
                                                    fn_dec,
                                                    StaticSqlFnEffect::InvalidateDecConn(d),
                                                );
                                            }
                                        }
                                    }
                                }
                            }
                        } else if outer_targets.is_empty() {
                            self.push_effect(fn_dec, StaticSqlFnEffect::InvalidateEverything);
                        } else {
                            for &d in &outer_targets {
                                self.push_effect(fn_dec, StaticSqlFnEffect::InvalidateDecConn(d));
                            }
                        }
                    }
                    return;
                }

                // 2. Skip pure constructors / relational query builtins.
                if self.is_non_mutating_rel_or_sqlite_call(call) {
                    return;
                }

                // 3. Record call-graph edge (including forward free fns & `impl` methods)
                //    or outer closure invocation.
                if let Some(callee) = SqlTableState::call_callee_dec(call, self.solver) {
                    if matches!(self.solver.decs[callee].kind, DecKind::Item { .. }) {
                        self.push_call(fn_dec, callee);
                    } else if !info.locals.contains(&callee) {
                        self.push_effect(fn_dec, StaticSqlFnEffect::CallClosureDec(callee));
                    }
                }

                // 4. Record outer SQLite handles escaping via dot-method receiver or arguments.
                if let ExprKind::Access(Access::Dot { left: recv, .. }) = call.left.kind() {
                    self.record_escaped_arg(fn_dec, recv, info);
                }
                for arg in &call.arguments {
                    self.record_escaped_arg(fn_dec, &arg.value, info);
                }
            }
            ExprKind::Evaluation(ev) => {
                self.scan_fn_expr(&ev.left, fn_dec, info);
                self.scan_fn_expr(&ev.right, fn_dec, info);
            }
            ExprKind::Equality(eq) => {
                self.scan_fn_expr(&eq.left, fn_dec, info);
                self.scan_fn_expr(&eq.right, fn_dec, info);
            }
            ExprKind::Logical(l) => {
                self.scan_fn_expr(&l.left, fn_dec, info);
                self.scan_fn_expr(&l.right, fn_dec, info);
            }
            ExprKind::Unary(u) => self.scan_fn_expr(&u.right, fn_dec, info),
            ExprKind::Access(acc) => match acc {
                Access::Dot { left, .. } => self.scan_fn_expr(left, fn_dec, info),
                Access::Square { left, key, .. } => {
                    self.scan_fn_expr(left, fn_dec, info);
                    self.scan_fn_expr(key, fn_dec, info);
                }
                Access::DoubleColon { .. } | Access::Identity { .. } => {}
            },
            ExprKind::Closure(cl) => self.scan_fn_expr(&cl.body, fn_dec, info),
            ExprKind::For(f) => {
                self.scan_fn_expr(&f.iterator, fn_dec, info);
                self.scan_fn_expr(&f.body, fn_dec, info);
            }
            ExprKind::While(w) => {
                self.scan_fn_expr(&w.header, fn_dec, info);
                self.scan_fn_expr(&w.body, fn_dec, info);
            }
            ExprKind::Loop(l) => self.scan_fn_expr(&l.body, fn_dec, info),
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.scan_fn_expr(v, fn_dec, info);
                }
            }
            ExprKind::Raise(r) => self.scan_fn_expr(&r.value, fn_dec, info),
            ExprKind::Collect(c) => self.scan_fn_expr(&c.value, fn_dec, info),
            ExprKind::Coalescence(c) => {
                self.scan_fn_expr(&c.left, fn_dec, info);
                self.scan_fn_expr(&c.right, fn_dec, info);
            }
            ExprKind::Range(r) => {
                self.scan_fn_expr(&r.start, fn_dec, info);
                self.scan_fn_expr(&r.end, fn_dec, info);
            }
            ExprKind::In(i) => {
                self.scan_fn_expr(&i.left, fn_dec, info);
                self.scan_fn_expr(&i.right, fn_dec, info);
            }
            ExprKind::Is(i) => self.scan_fn_expr(&i.left, fn_dec, info),
            ExprKind::FString(fs) => {
                for p in &fs.parts {
                    if let parse::FStringPart::Expr(e) = p {
                        self.scan_fn_expr(e, fn_dec, info);
                    }
                }
            }
            ExprKind::Literal(lit) => match lit {
                Literal::Array(es) | Literal::Tuple(es) => {
                    for e in es {
                        self.scan_fn_expr(e, fn_dec, info);
                    }
                }
                Literal::Record(fs) => {
                    for (_, e) in fs {
                        self.scan_fn_expr(e, fn_dec, info);
                    }
                }
                Literal::Struct(sl) => {
                    for (_, e) in &sl.fields {
                        self.scan_fn_expr(e, fn_dec, info);
                    }
                    if let Some(base) = &sl.base {
                        self.scan_fn_expr(base, fn_dec, info);
                    }
                }
                _ => {}
            },
            ExprKind::Ident(_)
            | ExprKind::Atom(_)
            | ExprKind::Break(_)
            | ExprKind::Continue(_)
            | ExprKind::Poison(_) => {}
        }
    }
}

#[cfg(test)]
#[path = "rel_repair_702_tests.rs"]
mod rel_repair_702_tests;

#[cfg(test)]
#[path = "rel_repair_725_tests.rs"]
mod rel_repair_725_tests;
