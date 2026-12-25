//! Build-time precomputed index of parser-derived declarations, shadow sets,
//! prelude reachability, and deferred body byte spans for bundled stdlib files.
//!
//! No parallel grammar and no serialized solver state: every entry is produced
//! by the canonical [`Lexer`] and [`Parser`] at build time, stored in a
//! target-independent little-endian binary format, verified at runtime against
//! the exact source `(name, len, hash128)`, and falls back transparently to a
//! full runtime parse on any mismatch, unsupported construct, or when
//! `LINA_BUILT_DECLS=0`.

use std::sync::Arc;

use hashbrown::HashMap;
use miette::NamedSource;
use shared::{FileId, Located, units::Dim};

use crate::{
    Ast, Expr, ExprKind, FnRole, Item, ItemKind, Parser, StmtKind,
    components::PatKind,
    gleam4::EchoMeta,
    lex::{Lexer, shadowed_words},
    linear::LinearMeta,
    visit::{Visitor, walk_expr},
};

/// File magic + schema version. Bump whenever the binary layout or indexing
/// invariants change.
pub const MAGIC: &[u8; 8] = b"LINABD03";

/// Whether build-time declaration/body-span indexing is enabled at runtime.
pub fn enabled() -> bool {
    !matches!(
        std::env::var("LINA_BUILT_DECLS"),
        Ok(v) if v == "0" || v.is_empty()
    )
}

/// Deterministic, target-independent 128-bit content hash (two independent
/// 64-bit word-chunked mixing lanes over the raw bytes plus length).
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
    // SplitMix64 avalanche on both lanes.
    let mix = |mut x: u64| {
        x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
        x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
        x ^ (x >> 31)
    };
    [mix(h1), mix(h2)]
}

/// Verified byte range of one deferred `{ ... }` function/method body inside a
/// bundled stdlib source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct StubBodySpan {
    /// Byte offset of the opening `{`.
    pub byte_start: u32,
    /// Exclusive byte offset right after the closing `}`.
    pub byte_end: u32,
    /// Index in `ast.own_stmts()`.
    pub stmt_index: u32,
    /// Index in `impl.items` when inside an `impl` block; `None` for free fns.
    pub impl_item_index: Option<u32>,
    /// Declared function/method name, cross-checked when stubbing/materializing.
    pub item_name: String,
}

/// Precomputed metadata for one bundled source file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct BuiltFileIndex {
    pub name: String,
    pub source_len: u32,
    pub source_hash: [u64; 2],
    pub own_shadow: [bool; 3],
    pub uses: Vec<String>,
    /// Prelude item names referenced anywhere in the full file (including
    /// inside deferred bodies), so a stubbed parse rides the exact same
    /// prelude items as a full parse.
    pub prelude_names: Vec<String>,
    /// Whether the file passed all safety checks for skipping deferred bodies
    /// at runtime (pure declarations, no `unit`/`infix`/`notation`/`macro`/
    /// reflection macros, zero parse errors).
    pub stub_safe: bool,
    /// Sorted, non-overlapping deferred `{ ... }` body spans.
    pub stub_bodies: Vec<StubBodySpan>,
}

impl BuiltFileIndex {
    /// Verify this entry matches the runtime `(name, text)`.
    pub fn matches(&self, name: &str, text: &str) -> bool {
        self.name == name
            && self.source_len as usize == text.len()
            && self.source_hash == hash_bytes_128(text.as_bytes())
    }
}

/// Collection of precomputed file indices emitted by `build.rs`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct BuiltDeclIndex {
    /// Hash of build-time compiler/target/feature metadata for diagnostics &
    /// invalidation checks.
    pub build_fingerprint: u64,
    // Verify `prelude.lina` hash matches if present so a stale blob can never
    // silently ride mismatched prelude reachability names.
    pub prelude_hash: [u64; 2],
    pub files: Vec<BuiltFileIndex>,
}

impl BuiltDeclIndex {
    pub fn find(&self, name: &str, text: &str) -> Option<&BuiltFileIndex> {
        self.files.iter().find(|f| f.matches(name, text))
    }

    pub fn encode(&self) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&self.build_fingerprint.to_le_bytes());
        out.extend_from_slice(&self.prelude_hash[0].to_le_bytes());
        out.extend_from_slice(&self.prelude_hash[1].to_le_bytes());
        out.extend_from_slice(&(self.files.len() as u32).to_le_bytes());
        for f in &self.files {
            write_str(&mut out, &f.name);
            out.extend_from_slice(&f.source_len.to_le_bytes());
            out.extend_from_slice(&f.source_hash[0].to_le_bytes());
            out.extend_from_slice(&f.source_hash[1].to_le_bytes());
            let shadow_bits =
                u8::from(f.own_shadow[0]) | (u8::from(f.own_shadow[1]) << 1) | (u8::from(f.own_shadow[2]) << 2);
            out.push(shadow_bits);
            out.push(u8::from(f.stub_safe));
            out.extend_from_slice(&(f.uses.len() as u32).to_le_bytes());
            for u in &f.uses {
                write_str(&mut out, u);
            }
            out.extend_from_slice(&(f.prelude_names.len() as u32).to_le_bytes());
            for p in &f.prelude_names {
                write_str(&mut out, p);
            }
            out.extend_from_slice(&(f.stub_bodies.len() as u32).to_le_bytes());
            for b in &f.stub_bodies {
                out.extend_from_slice(&b.byte_start.to_le_bytes());
                out.extend_from_slice(&b.byte_end.to_le_bytes());
                out.extend_from_slice(&b.stmt_index.to_le_bytes());
                match b.impl_item_index {
                    None => out.push(0),
                    Some(idx) => {
                        out.push(1);
                        out.extend_from_slice(&idx.to_le_bytes());
                    }
                }
                write_str(&mut out, &b.item_name);
            }
        }
        out
    }

    pub fn decode(bytes: &[u8]) -> Option<Self> {
        let mut r = Reader(bytes);
        let magic = r.take(8)?;
        if magic != MAGIC {
            return None;
        }
        let build_fingerprint = r.u64()?;
        let p0 = r.u64()?;
        let p1 = r.u64()?;
        let prelude_hash = [p0, p1];
        let n_files = r.u32()? as usize;
        let mut files = Vec::with_capacity(n_files.min(256));
        for _ in 0..n_files {
            let name = r.str()?;
            let source_len = r.u32()?;
            let h0 = r.u64()?;
            let h1 = r.u64()?;
            let shadow_bits = r.u8()?;
            if shadow_bits > 0b111 {
                return None;
            }
            let own_shadow = [
                shadow_bits & 1 != 0,
                shadow_bits & 2 != 0,
                shadow_bits & 4 != 0,
            ];
            let stub_safe_byte = r.u8()?;
            if stub_safe_byte > 1 {
                return None;
            }
            let stub_safe = stub_safe_byte == 1;
            let n_uses = r.u32()? as usize;
            let mut uses = Vec::with_capacity(n_uses.min(256));
            for _ in 0..n_uses {
                uses.push(r.str()?);
            }
            let n_pre = r.u32()? as usize;
            let mut prelude_names = Vec::with_capacity(n_pre.min(256));
            for _ in 0..n_pre {
                prelude_names.push(r.str()?);
            }
            let n_bodies = r.u32()? as usize;
            let mut stub_bodies = Vec::with_capacity(n_bodies.min(4096));
            let mut prev_end = 0u32;
            for _ in 0..n_bodies {
                let byte_start = r.u32()?;
                let byte_end = r.u32()?;
                let stmt_index = r.u32()?;
                let impl_item_index = match r.u8()? {
                    0 => None,
                    1 => Some(r.u32()?),
                    _ => return None,
                };
                let item_name = r.str()?;
                if byte_start < prev_end || byte_end <= byte_start + 1 || byte_end > source_len {
                    return None;
                }
                prev_end = byte_end;
                stub_bodies.push(StubBodySpan {
                    byte_start,
                    byte_end,
                    stmt_index,
                    impl_item_index,
                    item_name,
                });
            }
            files.push(BuiltFileIndex {
                name,
                source_len,
                source_hash: [h0, h1],
                own_shadow,
                uses,
                prelude_names,
                stub_safe,
                stub_bodies,
            });
        }
        if !r.0.is_empty() {
            return None;
        }
        Some(Self {
            build_fingerprint,
            prelude_hash,
            files,
        })
    }
}

fn write_str(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u32).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        if self.0.len() < n {
            return None;
        }
        let (head, tail) = self.0.split_at(n);
        self.0 = tail;
        Some(head)
    }
    fn u8(&mut self) -> Option<u8> {
        Some(self.take(1)?[0])
    }
    fn u32(&mut self) -> Option<u32> {
        let b: [u8; 4] = self.take(4)?.try_into().ok()?;
        Some(u32::from_le_bytes(b))
    }
    fn u64(&mut self) -> Option<u64> {
        let b: [u8; 8] = self.take(8)?.try_into().ok()?;
        Some(u64::from_le_bytes(b))
    }
    fn str(&mut self) -> Option<String> {
        let n = self.u32()? as usize;
        let b = self.take(n)?;
        std::str::from_utf8(b).ok().map(str::to_owned)
    }
}

/// Checks for any whole-file syntax/macro features that make skipping body
/// tokens unsafe (units, infix glyphs, template notations, macros, reflection
/// macros, or pact effect `with` handlers).
fn source_allows_stubbing(text: &str) -> bool {
    let bytes = text.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        // Skip line comments.
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
            i += 2;
            while i < bytes.len() && bytes[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        // Skip block comments.
        if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
            let mut depth = 1;
            i += 2;
            while i < bytes.len() && depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
            }
            continue;
        }
        if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
            let start = i;
            i += 1;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            let word = &text[start..i];
            let followed_by_bang = bytes.get(i) == Some(&b'!');
            if matches!(word, "unit" | "infix" | "notation" | "macro") {
                return false;
            }
            if word.starts_with("__lit_") {
                return false;
            }
            if followed_by_bang
                && matches!(
                    word,
                    "sig" | "fns" | "fields" | "variants" | "graph" | "for_fields" | "assert"
                )
            {
                return false;
            }
            continue;
        }
        i += 1;
    }
    true
}

fn ast_is_lazy_safe(ast: &Ast) -> bool {
    ast.own_stmts().iter().all(|stmt| match stmt.kind() {
        StmtKind::Module(_) => true,
        StmtKind::Item(item) => matches!(
            item.kind(),
            ItemKind::Struct(_)
                | ItemKind::Enum(_)
                | ItemKind::TypeAlias(_)
                | ItemKind::Pact(_)
                | ItemKind::Impl(_)
                | ItemKind::Function(_)
                | ItemKind::Use(_)
        ),
        _ => false,
    })
}

struct BodySafetyScan {
    safe: bool,
}

impl Visitor for BodySafetyScan {
    fn expr(&mut self, expr: &Expr) {
        if !self.safe {
            return;
        }
        match expr.kind() {
            ExprKind::Ident(id) => {
                if matches!(
                    id.lexeme.as_str(),
                    "__generator" | "__accessor_yield" | "__check_miss"
                ) {
                    self.safe = false;
                }
            }
            _ => {}
        }
    }
}

fn fn_is_stub_eligible(item: &Item, f: &crate::Function, text: &str) -> Option<(u32, u32)> {
    if f.role != FnRole::Fn {
        return None;
    }
    if f.return_type.is_none() || !f.ensures.is_empty() || item.is_test() {
        return None;
    }
    if item
        .attrs()
        .iter()
        .any(|a| matches!(a.name.lexeme.as_str(), "refines" | "needs"))
    {
        return None;
    }
    // Pattern parameters synthesize a `let` prologue into `f.body`.
    if !f.parameters
        .iter()
        .all(|p| matches!(p.left.kind(), PatKind::Ident(_)))
    {
        return None;
    }
    // Only stub plain `{ ... }` block bodies.
    if !matches!(f.body.kind(), ExprKind::Block(_)) {
        return None;
    }
    let mut scan = BodySafetyScan { safe: true };
    walk_expr(&f.body, &mut scan);
    if !scan.safe {
        return None;
    }
    let span = f.body.location().span;
    let start = span.start();
    let end = span.end();
    if end <= start + 2 || end > text.len() {
        return None;
    }
    let bytes = text.as_bytes();
    if bytes[start] != b'{' || bytes[end - 1] != b'}' {
        return None;
    }
    Some((u32::try_from(start).ok()?, u32::try_from(end).ok()?))
}

/// Build an index entry for one bundled source using the canonical [`Lexer`]
/// and [`Parser`].
pub fn index_source(name: &str, text: &str, file_id: FileId) -> BuiltFileIndex {
    let source_len = u32::try_from(text.len()).expect("bundled source exceeds u32 bytes");
    let source_hash = hash_bytes_128(text.as_bytes());
    let own_shadow = shadowed_words(text);
    let uses = crate::lex::file_uses(text);

    // Clear ambient parser tables so indexing each file is deterministic and
    // order-independent.
    shared::units::clear();
    crate::clear_macros();
    let lexer = Lexer::new(text, file_id, name.to_string());
    let (ast, errors, prelude_names) = Parser::new_extending(lexer).into_ast_with_prelude_names();

    let stub_safe = errors.is_empty()
        && own_shadow == [false; 3]
        && source_allows_stubbing(text)
        && ast_is_lazy_safe(&ast);

    let mut stub_bodies = Vec::new();
    if stub_safe {
        for (stmt_idx, stmt) in ast.own_stmts().iter().enumerate() {
            let StmtKind::Item(item) = stmt.kind() else {
                continue;
            };
            match item.kind() {
                ItemKind::Function(f) => {
                    if let Some((byte_start, byte_end)) = fn_is_stub_eligible(item, f, text) {
                        stub_bodies.push(StubBodySpan {
                            byte_start,
                            byte_end,
                            stmt_index: stmt_idx as u32,
                            impl_item_index: None,
                            item_name: f.name.lexeme.clone(),
                        });
                    }
                }
                ItemKind::Impl(imp) => {
                    let has_const = imp
                        .items
                        .iter()
                        .any(|it| matches!(it.kind(), ItemKind::Const(_)));
                    if has_const {
                        continue;
                    }
                    for (mi, inner) in imp.items.iter().enumerate() {
                        if let ItemKind::Function(f) = inner.kind()
                            && let Some((byte_start, byte_end)) =
                                fn_is_stub_eligible(inner, f, text)
                        {
                            stub_bodies.push(StubBodySpan {
                                byte_start,
                                byte_end,
                                stmt_index: stmt_idx as u32,
                                impl_item_index: Some(mi as u32),
                                item_name: f.name.lexeme.clone(),
                            });
                        }
                    }
                }
                _ => {}
            }
        }
        stub_bodies.sort_by_key(|b| b.byte_start);
        // Verify strictly non-overlapping spans; otherwise mark unsafe and clear.
        let non_overlapping = stub_bodies
            .windows(2)
            .all(|w| w[0].byte_end <= w[1].byte_start);
        if !non_overlapping {
            stub_bodies.clear();
        }
    }

    BuiltFileIndex {
        name: name.to_string(),
        source_len,
        source_hash,
        own_shadow,
        uses,
        prelude_names,
        stub_safe,
        stub_bodies,
    }
}

/// Node-level metadata produced when parsing a single deferred body slice on
/// demand, ready to merge into an `Ast`.
pub struct ParsedBodySliceMeta {
    pub quantities: HashMap<crate::NodeId, Dim>,
    pub quantity_units: HashMap<crate::NodeId, String>,
    pub exact_literals: std::collections::HashSet<crate::NodeId>,
    pub directions: HashMap<crate::NodeId, Dim>,
    pub region_blocks: HashMap<crate::NodeId, String>,
    pub linear_meta: LinearMeta,
    pub echo_meta: EchoMeta,
}

/// Result of parsing a single deferred `{ ... }` body slice on demand.
pub struct ParsedBodySlice {
    pub expr: Expr,
    pub errors: Vec<shared::Error>,
    pub quantities: HashMap<crate::NodeId, Dim>,
    pub quantity_units: HashMap<crate::NodeId, String>,
    pub exact_literals: std::collections::HashSet<crate::NodeId>,
    pub directions: HashMap<crate::NodeId, Dim>,
    pub region_blocks: HashMap<crate::NodeId, String>,
    pub linear_meta: LinearMeta,
    pub echo_meta: EchoMeta,
}

/// Parse one file with deferred bodies skipped using a verified
/// [`BuiltFileIndex`]. Falls back cleanly to a full canonical parse if the
/// index cannot safely apply.
pub fn parse_file_with_built_index(
    text: &str,
    file_id: FileId,
    file_name: &str,
    inherited: [bool; 3],
    index: &BuiltFileIndex,
) -> (Ast, Vec<shared::Error>, bool) {
    if !index.stub_safe
        || !index.matches(file_name, text)
        || inherited != [false; 3]
        || index.stub_bodies.is_empty()
    {
        let lexer = Lexer::new(text, file_id, file_name.to_string()).with_inherited(inherited);
        let (ast, errors) = Parser::new_extending(lexer).into_ast();
        return (ast, errors, false);
    }
    let ranges: Vec<(usize, usize)> = index
        .stub_bodies
        .iter()
        .map(|b| (b.byte_start as usize, b.byte_end as usize))
        .collect();
    let src = NamedSource::new(file_name, Arc::<str>::from(text));
    let (ast, errors) = Parser::parse_with_skip_ranges(
        text,
        src,
        file_id,
        file_name,
        inherited,
        &ranges,
        &index.prelude_names,
    );
    (ast, errors, true)
}

/// Parse a single deferred `{ ... }` function/method body slice on demand,
/// keeping exact whole-file byte offsets and `NamedSource` for diagnostics.
pub fn parse_body_slice(
    text: &str,
    span: &StubBodySpan,
    file_id: FileId,
    file_name: &str,
    inherited: [bool; 3],
) -> ParsedBodySlice {
    let start = span.byte_start as usize;
    let end = span.byte_end as usize;
    let slice = &text[start..end];
    let src = NamedSource::new(file_name, Arc::<str>::from(text));
    Parser::parse_body_slice_inner(slice, start, src, file_id, file_name, inherited, &span.item_name)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hash_bytes_128_is_deterministic_and_sensitive() {
        let a = hash_bytes_128(b"fn add(x: int, y: int) -> int { x + y }");
        let b = hash_bytes_128(b"fn add(x: int, y: int) -> int { x + y }");
        let c = hash_bytes_128(b"fn add(x: int, y: int) -> int { x - y }");
        let d = hash_bytes_128(b"fn add(x: int, y: int) -> int { x + y } ");
        assert_eq!(a, b);
        assert_ne!(a, c);
        assert_ne!(a, d);
    }

    #[test]
    fn encode_decode_roundtrip_and_corruption_rejected() {
        let sample = BuiltDeclIndex {
            build_fingerprint: 0x0123_4567_89ab_cdef,
            prelude_hash: hash_bytes_128(b"prelude"),
            files: vec![BuiltFileIndex {
                name: "<std::sample>".to_string(),
                source_len: 100,
                source_hash: hash_bytes_128(b"sample"),
                own_shadow: [true, false, true],
                uses: vec!["./other.lina".to_string()],
                prelude_names: vec!["quot_rem".to_string()],
                stub_safe: true,
                stub_bodies: vec![
                    StubBodySpan {
                        byte_start: 10,
                        byte_end: 40,
                        stmt_index: 0,
                        impl_item_index: None,
                        item_name: "foo".to_string(),
                    },
                    StubBodySpan {
                        byte_start: 40,
                        byte_end: 99,
                        stmt_index: 1,
                        impl_item_index: Some(2),
                        item_name: "bar".to_string(),
                    },
                ],
            }],
        };
        let bytes = sample.encode();
        assert_eq!(BuiltDeclIndex::decode(&bytes), Some(sample));

        // Wrong magic
        let mut bad = bytes.clone();
        bad[0] ^= 0xff;
        assert_eq!(BuiltDeclIndex::decode(&bad), None);

        // Truncated
        assert_eq!(BuiltDeclIndex::decode(&bytes[..bytes.len() - 1]), None);

        // Trailing garbage
        let mut extra = bytes.clone();
        extra.push(0);
        assert_eq!(BuiltDeclIndex::decode(&extra), None);

        // Overlapping body spans rejected
        let overlap = BuiltDeclIndex {
            build_fingerprint: 0,
            prelude_hash: [0, 0],
            files: vec![BuiltFileIndex {
                name: "<bad>".to_string(),
                source_len: 100,
                source_hash: [0, 0],
                own_shadow: [false; 3],
                uses: vec![],
                prelude_names: vec![],
                stub_safe: true,
                stub_bodies: vec![
                    StubBodySpan {
                        byte_start: 10,
                        byte_end: 50,
                        stmt_index: 0,
                        impl_item_index: None,
                        item_name: "a".to_string(),
                    },
                    StubBodySpan {
                        byte_start: 49,
                        byte_end: 80,
                        stmt_index: 1,
                        impl_item_index: None,
                        item_name: "b".to_string(),
                    },
                ],
            }],
        };
        assert_eq!(BuiltDeclIndex::decode(&overlap.encode()), None);

        // Out-of-bounds body span rejected
        let oob = BuiltDeclIndex {
            build_fingerprint: 0,
            prelude_hash: [0, 0],
            files: vec![BuiltFileIndex {
                name: "<oob>".to_string(),
                source_len: 20,
                source_hash: [0, 0],
                own_shadow: [false; 3],
                uses: vec![],
                prelude_names: vec![],
                stub_safe: true,
                stub_bodies: vec![StubBodySpan {
                    byte_start: 10,
                    byte_end: 21,
                    stmt_index: 0,
                    impl_item_index: None,
                    item_name: "a".to_string(),
                }],
            }],
        };
        assert_eq!(BuiltDeclIndex::decode(&oob.encode()), None);
    }
}
