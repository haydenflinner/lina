//! Metadata and attribute validators for Gleam #4 language features:
//! - `opaque struct` / `opaque enum` (`@opaque`) declarations
//! - Unified `@external(native|js|wasm, "module", "symbol")` declarations
//!
//! Lowering keeps `Struct`, `Enum`, and `Function` AST shapes stable so all
//! downstream passes and backends remain unchanged.

use crate::{Attribute, NodeId};

/// Source site of a transparent pipeline `echo` expression (`x |> echo |> f`).
// r[impl lina.gleam4.pipeline-echo]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EchoSite {
    pub id: NodeId,
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub expr_text: String,
}

/// Side table of transparent pipeline `echo` sites recorded during parsing.
// r[impl lina.gleam4.pipeline-echo]
// r[impl lina.gleam4.deny-echo]
#[derive(Debug, Clone, Default)]
pub struct EchoMeta {
    sites: Vec<EchoSite>,
}

impl EchoMeta {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn record(&mut self, site: EchoSite) {
        self.sites.push(site);
    }

    pub fn sites(&self) -> &[EchoSite] {
        &self.sites
    }

    pub fn is_empty(&self) -> bool {
        self.sites.is_empty()
    }

    pub fn len(&self) -> usize {
        self.sites.len()
    }

    pub fn extend(&mut self, other: Self) {
        self.sites.extend(other.sites);
    }
}

/// Computes 1-based `(line, col)` for a byte offset inside `src`.
pub fn line_col_of(src: &str, byte_offset: usize) -> (usize, usize) {
    let clamped = byte_offset.min(src.len());
    let mut line = 1usize;
    let mut col = 1usize;
    for (idx, ch) in src.char_indices() {
        if idx >= clamped {
            break;
        }
        if ch == '\n' {
            line += 1;
            col = 1;
        } else {
            col += 1;
        }
    }
    (line, col)
}

/// Item attribute synthesized for `opaque struct` and `opaque enum`.
// r[impl lina.gleam4.opaque-types]
pub const OPAQUE_ATTR: &str = "opaque";

/// Attribute name for unified cross-target external declarations.
// r[impl lina.gleam4.external-targets]
pub const EXTERNAL_ATTR: &str = "external";

/// Returns true when an item carries the `opaque` modifier (`opaque struct`,
/// `opaque enum`, `struct S @opaque`, or `enum E @opaque`).
// r[impl lina.gleam4.opaque-types]
pub fn has_opaque_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| a.name.lexeme == OPAQUE_ATTR)
}

/// Supported target names for `@external(target, "module", "symbol")`.
// r[impl lina.gleam4.external-targets]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ExternalTarget {
    Native,
    Js,
    Wasm,
}

impl ExternalTarget {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "native" => Some(Self::Native),
            "js" => Some(Self::Js),
            "wasm" => Some(Self::Wasm),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Native => "native",
            Self::Js => "js",
            Self::Wasm => "wasm",
        }
    }
}

/// Validated `@external(native|js|wasm, "module", "symbol")` declaration.
// r[impl lina.gleam4.external-targets]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExternalDecl {
    pub target: ExternalTarget,
    pub module: String,
    pub symbol: String,
}

/// Validates an `@external` attribute.
///
/// Accepts either:
/// - bare `@external` (kept compatible with existing trust-audit markers), returning `Ok(None)`
/// - `@external(native|js|wasm, "module", "symbol")`, returning `Ok(Some(decl))`
///
/// Returns `Err((msg, label))` for invalid target names, wrong arity, or empty names.
// r[impl lina.gleam4.external-targets]
pub fn parse_external_attr(attr: &Attribute) -> Result<Option<ExternalDecl>, (String, String)> {
    if attr.args.is_empty() {
        return Ok(None);
    }
    if attr.args.len() != 3 {
        return Err((
            format!(
                "`@external` expects 0 arguments or 3 arguments `(target, \"module\", \"symbol\")`, got {}",
                attr.args.len()
            ),
            "write `@external(native|js|wasm, \"module\", \"symbol\")`".into(),
        ));
    }
    let Some(target) = ExternalTarget::parse(&attr.args[0]) else {
        return Err((
            format!(
                "unknown `@external` target `{}` — expected `native`, `js`, or `wasm`",
                attr.args[0]
            ),
            "use `native`, `js`, or `wasm`".into(),
        ));
    };
    let module = attr.args[1].trim();
    let symbol = attr.args[2].trim();
    if module.is_empty() || symbol.is_empty() {
        return Err((
            "`@external` module and symbol names must be non-empty".into(),
            "write `@external(native|js|wasm, \"module\", \"symbol\")`".into(),
        ));
    }
    Ok(Some(ExternalDecl {
        target,
        module: module.to_string(),
        symbol: symbol.to_string(),
    }))
}
