//! Relational output schema inference and static checking for `query rel` across
//! both `DataFrame` (Polars) and `Sqlite` backends.
//!
//! Preserves parameter binding, mandatory `Scoped.scope` predicates, identifier validation,
//! and enum allowlist decoding. Runtime-only column choices remain [`Evidence::Dynamic`] and
//! continue to require runtime validation in `std::rel`.

use std::collections::BTreeMap;

use shared::Ty;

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

/// Extract static table schemas from SQLite `CREATE TABLE` statements inside string literals.
pub(crate) fn parse_sqlite_create_tables(sql: &str) -> Vec<(String, RelSchema)> {
    let mut out = Vec::new();
    let bytes = sql.as_bytes();
    let upper = sql.to_ascii_uppercase();
    let mut search_from = 0usize;
    while let Some(rel_pos) = upper[search_from..].find("CREATE TABLE") {
        let mut i = search_from + rel_pos + "CREATE TABLE".len();
        search_from = i;
        i = skip_ws(bytes, i);
        // Optional `IF NOT EXISTS`
        if upper[i..].starts_with("IF NOT EXISTS") {
            i = skip_ws(bytes, i + "IF NOT EXISTS".len());
        }
        let (table_name, next_i) = read_sql_ident(sql, i);
        if table_name.is_empty() {
            continue;
        }
        i = skip_ws(bytes, next_i);
        if bytes.get(i) != Some(&b'(') {
            continue;
        }
        let Some(end_paren) = find_matching_paren(bytes, i) else {
            continue;
        };
        let body = &sql[i + 1..end_paren];
        let mut cols = BTreeMap::new();
        for item in split_top_level_commas(body) {
            let trimmed = item.trim();
            if trimmed.is_empty() {
                continue;
            }
            let head_up = trimmed.to_ascii_uppercase();
            if head_up.starts_with("PRIMARY KEY")
                || head_up.starts_with("FOREIGN KEY")
                || head_up.starts_with("UNIQUE")
                || head_up.starts_with("CHECK")
                || head_up.starts_with("CONSTRAINT")
            {
                continue;
            }
            let (cname, after_name) = read_sql_ident(trimmed, 0);
            if cname.is_empty() {
                continue;
            }
            let rest = trimmed[after_name..].trim().to_ascii_uppercase();
            let first_ty = rest.split_whitespace().next().unwrap_or("");
            let kind = if first_ty.contains("INT") {
                RelColKind::Int
            } else if first_ty.contains("TEXT")
                || first_ty.contains("CHAR")
                || first_ty.contains("CLOB")
                || first_ty == "STR"
            {
                RelColKind::Str
            } else if first_ty.contains("REAL")
                || first_ty.contains("FLOA")
                || first_ty.contains("DOUB")
            {
                RelColKind::Float
            } else if first_ty.contains("BOOL") {
                RelColKind::Bool
            } else {
                RelColKind::Unknown
            };
            cols.insert(cname, kind);
        }
        if !cols.is_empty() {
            out.push((
                table_name,
                RelSchema {
                    cols,
                    closed: true,
                },
            ));
        }
        search_from = end_paren + 1;
    }
    out
}

fn skip_ws(bytes: &[u8], mut i: usize) -> usize {
    while let Some(&b) = bytes.get(i) {
        if b.is_ascii_whitespace() {
            i += 1;
        } else {
            break;
        }
    }
    i
}

fn read_sql_ident(s: &str, start: usize) -> (String, usize) {
    let bytes = s.as_bytes();
    let i = skip_ws(bytes, start);
    let Some(&first) = bytes.get(i) else {
        return (String::new(), i);
    };
    if matches!(first, b'[' | b'"' | b'`') {
        let close = if first == b'[' { b']' } else { first };
        let mut j = i + 1;
        while let Some(&b) = bytes.get(j) {
            if b == close {
                return (s[i + 1..j].to_string(), j + 1);
            }
            j += 1;
        }
        return (String::new(), i);
    }
    let mut j = i;
    while let Some(&b) = bytes.get(j) {
        if b.is_ascii_alphanumeric() || b == b'_' {
            j += 1;
        } else {
            break;
        }
    }
    (s[i..j].to_string(), j)
}

fn find_matching_paren(bytes: &[u8], open: usize) -> Option<usize> {
    let mut depth = 0usize;
    for (idx, &b) in bytes.iter().enumerate().skip(open) {
        match b {
            b'(' => depth += 1,
            b')' => {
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

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut depth = 0usize;
    for (idx, b) in s.bytes().enumerate() {
        match b {
            b'(' => depth += 1,
            b')' => depth = depth.saturating_sub(1),
            b',' if depth == 0 => {
                parts.push(&s[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    parts.push(&s[start..]);
    parts
}
