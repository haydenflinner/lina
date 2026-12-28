use crate::{components::*, errors::*, *};
use chompy::{
    lex::{Lex, Tok, Token},
    utils::Located as _,
};
use hashbrown::HashMap;
use lex::{Lexer, TokKind, interp_end};
use miette::NamedSource;
use shared::{FileId, Located, Location, Span, units::Dim};
use std::{cell::Cell, sync::Arc};

mod datalog;
mod html;
mod field_attrs;
pub(crate) mod macros;
pub mod pact_fx;
mod gleam4;
mod paths_literals;
mod reflect;
mod style;
mod subscripts;
/// Forgets every declared macro, and every declaration the reflection
/// macros answer for: a new program starts with none.
pub fn clear_macros() {
    macros::clear();
    reflect::clear();
    GLYPHS.with(|g| g.borrow_mut().clear());
}

/// Look at a module before dependency order is known. Its declarations
/// enter the program only when the host parses the ordered sources.
pub fn inspect_module(name: &str, src: &str) -> (Ast, Vec<shared::Error>) {
    let units = shared::units::snapshot();
    let macros = macros::snapshot();
    let glyphs = glyph_snapshot();
    let decls = reflect::snapshot();
    let parsed = Parser::new(Lexer::new(src, 0, name.to_owned())).into_ast();
    shared::units::install(&units);
    macros::install(macros);
    install_glyphs(glyphs);
    reflect::install(decls);
    parsed
}

thread_local! {
    /// A page's own infix glyphs, `infix ⊛ = combine;`: glyph → function
    /// name. Like the unit table, a pre-pass fills it before the parse, so
    /// a use above the declaration reads (r[impl lina.op.glyph-decl]).
    static GLYPHS: std::cell::RefCell<HashMap<String, String>> = std::cell::RefCell::new(HashMap::new());
}

thread_local! {
    /// On inside [`keep_spreads`]: a list literal's `...xs` stays the
    /// `__spread(xs)` call tsgen ejects as `...xs`.
    static KEEP_SPREADS: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}

/// Runs `f` with list spreads kept as written: `[a, ...xs]` parses to a
/// list literal holding a `__spread(xs)` call, the shape tsgen ejects as
/// `[a, ...xs]`. Outside it (the VM's parse) the parser lowers the literal
/// to list concatenation (r[impl lina.list.spread]).
pub fn keep_spreads<T>(f: impl FnOnce() -> T) -> T {
    let before = KEEP_SPREADS.with(|k| k.replace(true));
    let out = f();
    KEEP_SPREADS.with(|k| k.set(before));
    out
}

/// The function a page-declared infix glyph names, if `glyph` is one.
fn user_glyph(glyph: &str) -> Option<String> {
    GLYPHS.with(|g| g.borrow().get(glyph).cloned())
}

fn glyph_snapshot() -> HashMap<String, String> {
    GLYPHS.with(|g| g.borrow().clone())
}

fn install_glyphs(map: HashMap<String, String>) {
    GLYPHS.with(|g| *g.borrow_mut() = map);
}

/// Registers each top-level `infix GLYPH = name;` of a source. A glyph the
/// lexer knows (an operator token) is not a page's to take.
fn declare_glyphs(tokens: &[Tok<TokKind<'_>>]) {
    let toks: Vec<&Tok<TokKind>> = tokens.iter().filter(|t| !t.kind().is_comment()).collect();
    for w in toks.windows(4) {
        if let [TokKind::Ident("infix"), TokKind::Invalid(g), TokKind::Equal, TokKind::Ident(f)] =
            [w[0].kind(), w[1].kind(), w[2].kind(), w[3].kind()]
        {
            GLYPHS.with(|t| t.borrow_mut().insert(g.to_string(), f.to_string()));
        }
    }
}

/// The `//# page: NAME` marks of `source` as `(byte start, name)`, the same
/// scan `Ast::page_marks` makes. Empty when there is no named mark.
fn page_regions(source: &str) -> Vec<(usize, String)> {
    if !source.contains(crate::lex::PAGE_MARK) {
        return Vec::new();
    }
    let mut marks = vec![(0, String::new())];
    let mut at = 0;
    let mut in_island = false;
    for line in source.split_inclusive('\n') {
        if !crate::lex::line_in_island(line, &mut in_island)
            && let Some(name) = line.strip_prefix(crate::lex::PAGE_MARK)
        {
            marks.push((at, name.trim_end().to_string()));
        }
        at += line.len();
    }
    if marks.iter().all(|(_, n)| n.is_empty()) {
        return Vec::new();
    }
    marks
}

/// One cached parse of the invariant foreign prefix of a spliced page.
/// The text itself is part of the key: reuse is exact-input reuse, not a
/// hash equality assumption.
#[derive(Clone)]
struct PrefixParse {
    content_hash: [u8; 16],
    text: Arc<str>,
    file_id: FileId,
    inherited: [bool; 3],
    ast: Ast,
    token_use: Vec<String>,
    units: std::rc::Rc<shared::units::CustomUnits>,
    macros: std::collections::HashMap<String, std::rc::Rc<macros::MacroDef>>,
    glyphs: HashMap<String, String>,
    decls: reflect::Decls,
    check_names: std::collections::HashSet<String>,
}

/// One cached parsed `//# page: <kit>` segment of a foreign prefix.
/// Preserves its exact parsed `NodeId`s and post-region ambient tables so
/// editing one kit re-parses only the changed and downstream regions.
#[derive(Clone)]
struct RegionParse {
    region_name: String,
    offset: usize,
    content_hash: [u8; 16],
    ambient_hash: [u8; 16],
    file_id: FileId,
    inherited: [bool; 3],
    text: Arc<str>,
    ast: Ast,
    token_use: Vec<String>,
    units: std::rc::Rc<shared::units::CustomUnits>,
    macros: std::collections::HashMap<String, std::rc::Rc<macros::MacroDef>>,
    glyphs: HashMap<String, String>,
    decls: reflect::Decls,
    check_names: std::collections::HashSet<String>,
}

thread_local! {
    static PREFIX_PARSE_CACHE: std::cell::RefCell<Vec<PrefixParse>> =
        std::cell::RefCell::new(Vec::new());
    static REGION_PARSE_CACHE: std::cell::RefCell<Vec<RegionParse>> =
        std::cell::RefCell::new(Vec::new());
    static INCREMENTAL_PARSE_STATS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// `(prefix_hits, region_hits)` recorded by incremental parsing on this thread.
pub fn incremental_parse_stats() -> (u64, u64) {
    INCREMENTAL_PARSE_STATS.get()
}

fn content_hash_128(text: &str) -> [u8; 16] {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &b in text.as_bytes() {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= (b as u64).wrapping_add(0x9e);
        h2 = h2.wrapping_mul(0x100000001b3).rotate_left(7);
    }
    let len = text.len() as u64;
    h1 ^= len;
    h1 = h1.wrapping_mul(0x100000001b3);
    h2 ^= len.rotate_left(13);
    h2 = h2.wrapping_mul(0x100000001b3);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h1.to_le_bytes());
    out[8..].copy_from_slice(&h2.to_le_bytes());
    out
}

fn mix_ambient_hash(prev: [u8; 16], region_name: &str, content_hash: [u8; 16]) -> [u8; 16] {
    let mut buf = String::with_capacity(region_name.len() + 48);
    for b in prev {
        buf.push(char::from(b'a' + (b & 0x0f)));
        buf.push(char::from(b'a' + (b >> 4)));
    }
    buf.push('\0');
    buf.push_str(region_name);
    buf.push('\0');
    for b in content_hash {
        buf.push(char::from(b'a' + (b & 0x0f)));
        buf.push(char::from(b'a' + (b >> 4)));
    }
    content_hash_128(&buf)
}

/// Parse one file of a program with the program's ambient tables intact.
/// Browser page compiles splice their `use` includes ahead of the page's own
/// text under `//# page:` marks. Those includes are byte-for-byte stable
/// across ordinary card edits and never move in the concat, so their parse
/// can ride a process-local exact-content cache while the own suffix parses
/// fresh. Anything order- or whole-file-sensitive falls back to the ordinary
/// whole-file parse.
pub fn parse_file_extending(
    text: &str,
    file_id: FileId,
    file_name: &str,
    inherited: [bool; 3],
) -> (Ast, Vec<shared::Error>) {
    if !matches!(std::env::var("LINA_INCREMENTAL_PARSE").or_else(|_| std::env::var("MIMAS_INCREMENTAL_PARSE")), Ok(v) if v == "0" || v.is_empty())
        && let Some(split) = incremental_own_split(text)
        && split > 1024
        && split < text.len()
        && file_id == 0
        && incremental_safe(text, &text[..split])
        && let Some(parsed) = parse_incremental_concat(text, split, file_id, file_name, inherited)
    {
        return parsed;
    }
    parse_file_whole(text, file_id, file_name, inherited)
}

/// Like [`parse_file_extending`], also treating `known_regions` (sibling
/// bare-included files) as valid `region::name` qualifiers without changing
/// [`Parser::region_at`] for byte offsets inside this file.
pub fn parse_file_extending_with_regions(
    text: &str,
    file_id: FileId,
    file_name: &str,
    inherited: [bool; 3],
    known_regions: &[String],
) -> (Ast, Vec<shared::Error>) {
    if known_regions.is_empty() {
        return parse_file_extending(text, file_id, file_name, inherited);
    }
    let lexer = Lexer::new(text, file_id, file_name.to_string()).with_inherited(inherited);
    let mut parser = Parser::new_extending(lexer);
    parser.known_regions = known_regions.to_vec();
    parser.into_ast()
}

fn parse_file_whole(
    text: &str,
    file_id: FileId,
    file_name: &str,
    inherited: [bool; 3],
) -> (Ast, Vec<shared::Error>) {
    let lexer = Lexer::new(text, file_id, file_name.to_string()).with_inherited(inherited);
    Parser::new_extending(lexer).into_ast()
}

/// End of the first unnamed page mark, when no named page follows it.
/// Includes precede that mark in run order; a named mark after it is an
/// embed, whose bytes can move under an edit, so that shape falls back.
fn incremental_own_split(source: &str) -> Option<usize> {
    let mut at = 0;
    let mut in_island = false;
    let mut split = None;
    let mut named_after = false;
    for line in source.split_inclusive('\n') {
        let end = at + line.len();
        if !crate::lex::line_in_island(line, &mut in_island)
            && let Some(name) = line.strip_prefix(crate::lex::PAGE_MARK)
        {
            if name.trim().is_empty() {
                if split.is_none() {
                    split = Some(end);
                }
            } else if split.is_some() {
                named_after = true;
            }
        }
        at = end;
    }
    if named_after { None } else { split }
}

/// Scan code lines (skipping prose fences/islands, line/block comments, and
/// plain string literals) for a compile-time reflection macro (`ident!`).
fn has_code_reflection_macro(source: &str) -> bool {
    let mut in_island = false;
    let mut block_depth: usize = 0;
    for line in source.split_inclusive('\n') {
        if crate::lex::line_in_island(line, &mut in_island) {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if block_depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    block_depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
                break;
            }
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                block_depth = 1;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                // Skip string literal. For f-strings (`f"..."`) we only skip
                // outside `{...}` interpolation spans so macros in holes still trip.
                let is_interp = i > 0
                    && matches!(bytes[i - 1], b'f' | b't')
                    && (i < 2 || !(bytes[i - 2].is_ascii_alphanumeric() || bytes[i - 2] == b'_'));
                i += 1;
                let mut hole_depth: usize = 0;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if is_interp {
                        if bytes[i] == b'{' {
                            if bytes.get(i + 1) == Some(&b'{') {
                                i += 2;
                                continue;
                            }
                            hole_depth += 1;
                            i += 1;
                            continue;
                        }
                        if bytes[i] == b'}' && hole_depth > 0 {
                            hole_depth -= 1;
                            i += 1;
                            continue;
                        }
                        if hole_depth > 0 && (bytes[i].is_ascii_alphabetic() || bytes[i] == b'_') {
                            let start = i;
                            i += 1;
                            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                                i += 1;
                            }
                            if bytes.get(i) == Some(&b'!') {
                                let word = &line[start..i];
                                if matches!(word, "sig" | "fns" | "fields" | "variants" | "graph" | "for_fields") {
                                    return true;
                                }
                            }
                            continue;
                        }
                    }
                    if bytes[i] == b'"' && hole_depth == 0 {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                if bytes.get(i) == Some(&b'!') {
                    let word = &line[start..i];
                    if matches!(word, "sig" | "fns" | "fields" | "variants" | "graph" | "for_fields") {
                        return true;
                    }
                }
                continue;
            }
            i += 1;
        }
    }
    false
}

/// Whole-file parser states the split path does not yet reproduce exactly:
/// unit/glyph pre-scans, macro expansion, reflection reparsing, and operator
///-word shadowing. Custom checks in the prefix are refused too: their minted
/// names are set-based rather than seeded like the local desugar counters.
fn incremental_safe(source: &str, prefix: &str) -> bool {
    // Reflection in the prefix is whole-file-sensitive: a fresh parse can
    // answer it with declarations below in the suffix. Reflection in the
    // suffix is ordered the other way -- the cached prefix's declaration
    // table is restored before the suffix parses, and its below-looking
    // reparse only has to cover the suffix itself.
    if has_code_reflection_macro(prefix) {
        return false;
    }
    // `module @;` embeds the file name stem into the AST; refuse so prefix
    // caches remain file-name-independent across manifest ("page") and
    // compile ("<compile>") callers.
    if prefix.lines().any(|l| l.trim_start().starts_with("module @")) {
        return false;
    }
    // An operator-word shadow is a declaration, not merely the two words in
    // order anywhere in prose: `fn and(` at line start.
    let shadow_decl = |line: &str| {
        let line = line.trim_start();
        line.strip_prefix("fn").is_some_and(|rest| {
            rest.chars().next().is_some_and(|c| c.is_whitespace())
                && matches!(rest.trim_start().split(|c: char| !c.is_alphanumeric() && c != '_').next(), Some("and" | "or" | "not"))
        })
    };
    if source.lines().any(shadow_decl) {
        return false;
    }
    // Unit and glyph declarations are lex-time pre-scans in a whole-file
    // parse. The cached prefix can reproduce the state it leaves behind
    // (units/macros/glyphs all snapshot below), but a declaration in the
    // suffix would have been visible while the prefix lexed. Refuse that
    // order-dependent shape.
    let suffix_words = words_outside_comments(&source[prefix.len()..]);
    if suffix_words.iter().any(|w| matches!(*w, "unit" | "infix")) {
        return false;
    }
    true
}

/// Identifier words in source order with prose islands, line/block comments,
/// and plain string literals removed.
fn words_outside_comments(source: &str) -> Vec<&str> {
    let mut out = Vec::new();
    let mut in_island = false;
    let mut block_depth: usize = 0;
    for line in source.split_inclusive('\n') {
        if crate::lex::line_in_island(line, &mut in_island) {
            continue;
        }
        let bytes = line.as_bytes();
        let mut i = 0;
        while i < bytes.len() {
            if block_depth > 0 {
                if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                    block_depth += 1;
                    i += 2;
                } else if bytes[i] == b'*' && bytes.get(i + 1) == Some(&b'/') {
                    block_depth -= 1;
                    i += 2;
                } else {
                    i += 1;
                }
                continue;
            }
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'/') {
                break;
            }
            if bytes[i] == b'/' && bytes.get(i + 1) == Some(&b'*') {
                block_depth = 1;
                i += 2;
                continue;
            }
            if bytes[i] == b'"' {
                i += 1;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 2;
                        continue;
                    }
                    if bytes[i] == b'"' {
                        i += 1;
                        break;
                    }
                    i += 1;
                }
                continue;
            }
            if bytes[i].is_ascii_alphabetic() || bytes[i] == b'_' {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(&line[start..i]);
            } else {
                i += 1;
            }
        }
    }
    out
}

/// Split a foreign prefix into contiguous `(region_name, start, end)` segments
/// along `//# page: <name>` markers (ignoring prose islands).
fn split_prefix_regions(prefix: &str) -> Vec<(String, usize, usize)> {
    let mut regions: Vec<(String, usize, usize)> = Vec::new();
    let mut cur_name = String::new();
    let mut cur_start = 0usize;
    let mut at = 0usize;
    let mut in_island = false;
    for line in prefix.split_inclusive('\n') {
        if !crate::lex::line_in_island(line, &mut in_island)
            && let Some(name) = line.strip_prefix(crate::lex::PAGE_MARK)
        {
            if at > cur_start {
                regions.push((cur_name.clone(), cur_start, at));
            }
            cur_name = name.trim().to_string();
            cur_start = at;
        }
        at += line.len();
    }
    if at > cur_start {
        regions.push((cur_name, cur_start, at));
    }
    regions
}

fn parse_incremental_part(
    source: &str,
    src: &NamedSource<Arc<str>>,
    slice: &str,
    offset: usize,
    file_id: FileId,
    file_name: &str,
    inherited: [bool; 3],
    desugar_seed: u32,
    check_names: std::collections::HashSet<String>,
) -> (Ast, Vec<shared::Error>, Vec<String>, std::collections::HashSet<String>) {
    let lexer = Lexer::new(slice, file_id, file_name.to_string())
        .with_inherited(inherited)
        .with_template_notations(crate::lex::scan_template_notations(source))
        .with_offset(offset);
    let mut parser = Parser::with_src(lexer, src.clone());
    // The slices are lexed separately, but region spelling is a property of
    // the whole splice: `region::name` in the own text can name an include.
    parser.regions = page_regions(source);
    // Internal desugared names only have to be unique. Seeding the suffix
    // high keeps them disjoint from the prefix without depending on parse
    // order; cache-on/cache-off byte equality decides whether any visible
    // artifact may observe the numbering (none should).
    parser.assert_id = desugar_seed;
    parser.with_id = desugar_seed;
    parser.check_names = check_names;
    let token_use = prelude_token_use(&parser.tokens);
    let (ast, errors, check_names) = parser.into_ast_inner(false);
    (ast, errors, token_use, check_names)
}

fn parse_incremental_concat(
    source: &str,
    split: usize,
    file_id: FileId,
    file_name: &str,
    inherited: [bool; 3],
) -> Option<(Ast, Vec<shared::Error>)> {
    let prefix_text = &source[..split];
    let prefix_hash = content_hash_128(prefix_text);
    let src = NamedSource::new(file_name, Arc::<str>::from(source));
    let cached = PREFIX_PARSE_CACHE.with(|cache| {
        let entries = cache.borrow();
        let entry = entries.iter().find(|entry| {
            entry.content_hash == prefix_hash
                && entry.file_id == file_id
                && entry.inherited == inherited
                && entry.text.as_ref() == prefix_text
        })?;
        let timing = std::env::var_os("LINA_PARSE_TIMING").or_else(|| std::env::var_os("MIMAS_PARSE_TIMING")).is_some();
        let start = timing.then(std::time::Instant::now);
        let cloned = (
            entry.ast.clone(),
            entry.token_use.clone(),
            entry.units.clone(),
            entry.macros.clone(),
            entry.glyphs.clone(),
            entry.decls.clone(),
            entry.check_names.clone(),
        );
        if let Some(start) = start {
            eprintln!("PARSE incremental clone: {:?}", start.elapsed());
        }
        Some(cloned)
    });
    let (prefix_ast, prefix_token_use, prefix_check_names) = if let Some(entry) = cached {
        let (ph, rh) = INCREMENTAL_PARSE_STATS.get();
        INCREMENTAL_PARSE_STATS.set((ph + 1, rh));
        if std::env::var_os("LINA_PARSE_TIMING").or_else(|| std::env::var_os("MIMAS_PARSE_TIMING")).is_some() {
            eprintln!("PARSE incremental prefix hit ({} bytes)", split);
        }
        let (ast, token_use, units, macro_map, glyphs, decls, check_names) = entry;
        shared::units::install(&units);
        macros::install(macro_map);
        install_glyphs(glyphs);
        reflect::install(decls);
        (ast, token_use, check_names)
    } else {
        if std::env::var_os("LINA_PARSE_TIMING").or_else(|| std::env::var_os("MIMAS_PARSE_TIMING")).is_some() {
            eprintln!("PARSE incremental prefix miss ({} bytes)", split);
        }
        let base_units = shared::units::snapshot();
        let base_macros = macros::snapshot();
        let base_glyphs = glyph_snapshot();
        let base_decls = reflect::snapshot();
        let regions = split_prefix_regions(prefix_text);
        let mut assembled_ast: Option<Ast> = None;
        let mut assembled_token_use: Vec<String> = Vec::new();
        let mut check_names: std::collections::HashSet<String> = Default::default();
        let mut ambient_hash = [0u8; 16];
        for (region_idx, (region_name, start, end)) in regions.iter().enumerate() {
            let slice = &prefix_text[*start..*end];
            let reg_hash = content_hash_128(slice);
            let reg_hit = REGION_PARSE_CACHE.with(|cache| {
                let entries = cache.borrow();
                let entry = entries.iter().find(|e| {
                    e.content_hash == reg_hash
                        && e.ambient_hash == ambient_hash
                        && e.offset == *start
                        && e.file_id == file_id
                        && e.inherited == inherited
                        && e.region_name == *region_name
                        && e.text.as_ref() == slice
                })?;
                Some((
                    entry.ast.clone(),
                    entry.token_use.clone(),
                    entry.units.clone(),
                    entry.macros.clone(),
                    entry.glyphs.clone(),
                    entry.decls.clone(),
                    entry.check_names.clone(),
                ))
            });
            let (reg_ast, reg_token_use, next_checks) = if let Some(hit) = reg_hit {
                let (ph, rh) = INCREMENTAL_PARSE_STATS.get();
                INCREMENTAL_PARSE_STATS.set((ph, rh + 1));
                let (ast, token_use, units, macro_map, glyphs, decls, cnames) = hit;
                shared::units::install(&units);
                macros::install(macro_map);
                install_glyphs(glyphs);
                reflect::install(decls);
                (ast, token_use, cnames)
            } else {
                // Deterministic per-region desugar seed keeps minted names
                // disjoint across regions without depending on parse order.
                let seed = ((region_idx as u32) + 1) << 16;
                let (ast, errors, token_use, cnames) = parse_incremental_part(
                    source,
                    &src,
                    slice,
                    *start,
                    file_id,
                    file_name,
                    inherited,
                    seed,
                    check_names.clone(),
                );
                if !errors.is_empty() {
                    shared::units::install(&base_units);
                    macros::install(base_macros);
                    install_glyphs(base_glyphs);
                    reflect::install(base_decls);
                    return None;
                }
                REGION_PARSE_CACHE.with(|cache| {
                    let mut cache = cache.borrow_mut();
                    cache.push(RegionParse {
                        region_name: region_name.clone(),
                        offset: *start,
                        content_hash: reg_hash,
                        ambient_hash,
                        file_id,
                        inherited,
                        text: Arc::from(slice),
                        ast: ast.clone(),
                        token_use: token_use.clone(),
                        units: shared::units::snapshot(),
                        macros: macros::snapshot(),
                        glyphs: glyph_snapshot(),
                        decls: reflect::snapshot(),
                        check_names: cnames.clone(),
                    });
                    if cache.len() > 64 {
                        cache.remove(0);
                    }
                });
                (ast, token_use, cnames)
            };
            ambient_hash = mix_ambient_hash(ambient_hash, region_name, reg_hash);
            assembled_token_use.extend(reg_token_use);
            check_names = next_checks;
            assembled_ast = Some(match assembled_ast {
                None => reg_ast,
                Some(prev) => Ast::concatenate(file_name.to_string(), src.clone(), prev, reg_ast),
            });
        }
        let Some(ast) = assembled_ast else {
            return None;
        };
        PREFIX_PARSE_CACHE.with(|cache| {
            let mut cache = cache.borrow_mut();
            cache.push(PrefixParse {
                content_hash: prefix_hash,
                text: Arc::from(prefix_text),
                file_id,
                inherited,
                ast: ast.clone(),
                token_use: assembled_token_use.clone(),
                units: shared::units::snapshot(),
                macros: macros::snapshot(),
                glyphs: glyph_snapshot(),
                decls: reflect::snapshot(),
                check_names: check_names.clone(),
            });
            if cache.len() > 8 {
                cache.remove(0);
            }
        });
        (ast, assembled_token_use, check_names)
    };
    let (suffix_ast, suffix_errors, suffix_token_use, _) = parse_incremental_part(
        source,
        &src,
        &source[split..],
        split,
        file_id,
        file_name,
        inherited,
        1 << 24,
        prefix_check_names,
    );
    if !suffix_errors.is_empty() {
        return None;
    }
    let mut merged = Ast::concatenate(file_name.to_string(), src, prefix_ast, suffix_ast);
    let mut token_use = prefix_token_use;
    token_use.extend(suffix_token_use);
    let kept = prelude_for_use(merged.stmts(), &token_use, file_id);
    merged.ride_prelude(kept);
    Some((merged, Vec::new()))
}

/// Recursively descends mimas source, incrementally returning various
/// statements and expressions.
/// What `x y` — an expression followed by an atom on the same line —
/// parses as. `Apply` is the language rule: `x y` is `x(y)`, and
/// `f (x)` already meant exactly that. `Off` is for regions where
/// whitespace already means "next item" (`table {}` cells today; a
/// space-separated row or a `2 x`-as-multiply mode would be another).
#[derive(Clone, Copy, PartialEq, Eq)]
enum Juxta {
    /// `x y` parses as `x(y)` -- a same-line atom after an expr applies.
    Apply,
    /// Adjacency never applies -- the next token is the *next thing*:
    /// `if`/`while`/`for` heads, `table` cells, `query` verbs.
    Off,
    /// Inside a sequence (`[…]`, `f(…)`, `{…}`): adjacency ends the
    /// element, so commas are optional. Application needs `(…)` --
    /// `[f x]` is `[f, x]`; `[f(x)]` applies.
    Comma,
}

pub struct Parser<'s> {
    /// Always ends with an `Eof`.
    tokens: Vec<Tok<TokKind<'s>>>,
    /// Pact effects: the prescan's `fn … needs { Pact }` signatures and the
    /// handler scopes open at the cursor (`pact_fx`).
    pact_fx: pact_fx::PactFx,
    /// Each doc comment, keyed by the index of the token after it.
    docs: HashMap<usize, &'s str>,
    /// Index of the next token in `tokens`.
    pub(crate) next: usize,
    /// Spent by looking at the next token and refilled by taking it. Running out means the
    /// parser is stuck.
    fuel: Cell<u32>,
    /// All errors the parser encounterse along its descent.
    errors: Vec<shared::Error>,
    /// The token the last error was reported at. Anything else that goes wrong there is
    /// fallout, and isn't reported.
    last_error: Option<usize>,
    /// The lexer already reported why the input ends where it does.
    cut_short: bool,
    /// The file id of this parser's source.
    file_id: FileId,
    /// The file name of the this parser's source. Todo: do we really need this _and_ the id?
    file_name: String,
    src: NamedSource<Arc<str>>,
    /// Off inside a condition, where a `{` opens the body.
    struct_literals: bool,
    /// What `x y` — an expression followed by an atom on the same line —
    /// parses as. `Apply` is the language rule: `x y` is `x(y)`. `Off`
    /// keeps whitespace as a separator, which is what `table {}` cells
    /// already mean — and what a juxtaposed argument parses under, so
    /// `f x y` stays `(f x) y` rather than `f (x y)`.
    juxta: Juxta,
    /// Inside a `(...)` group (call args, tuples, `@tests` lists), where an infix operator
    /// may bind across a newline.
    group_depth: usize,
    /// Whether a line-leading `+`/`-` may continue the expression just parsed: only in a
    /// statement's own expression, never in a header, an arm or a block of its own, where
    /// such a line is the next thing (`if c\n-1 else 2`, `1 => a\n-1 => b`).
    sign_continues: bool,
    generator_type: Option<Annotation>,
    /// Whether the innermost generator body's `yield`s hand out places
    /// (`yield &e`) or values (`yield e`): `None` until its first `yield`
    /// picks, and a later `yield` of the other kind is a compile error.
    generator_place: Option<bool>,
    accessor_yield: bool,
    /// On while a closure's `|…|` parameter annotation parses: a top-level `|`
    /// there closes the list, so a union type needs its own parentheses
    /// (r[impl lina.union.syntax]).
    no_union: bool,
    /// Set while a stream glyph's operand parses: a `from` there starts
    /// the glyph's starting post (`∫ c from p`), not an argument.
    stream_from: bool,
    /// Monotonic counter for `__assert_left_N` / `__assert_right_N` names minted by `assert!`
    /// rewriting, so nested asserts don't collide.
    assert_id: u32,
    /// Monotonic counter for `__with_N` names minted by the `with` desugar,
    /// so nested regions don't collide.
    with_id: u32,
    /// Check names already minted in this parse, so two `check`s with the
    /// same source text (`check pll_wild()` twice) don't mint the same test
    /// dec -- a per-line set let the second one shadow the first, which the
    /// duplicate-fn rule then names as a redeclare.
    check_names: std::collections::HashSet<String>,
    /// Guards a match arm's range patterns (`0..3 =>`) owe it: each range
    /// binds a fresh name, and its bounds check joins the arm's guard.
    pub(crate) range_guards: Vec<Expr>,
    /// On while a match arm's pattern parses, the one place a range
    /// pattern may stand.
    range_pats: bool,
    /// How many `{ … }` blocks enclose the cursor. A `check` at depth 0 is a
    /// top-level check; deeper, it runs where it stands (`block_check`).
    block_depth: usize,
    /// The names of the `fn`s whose bodies enclose the cursor, innermost
    /// last: a block check's failure says which one it was in.
    fn_names: Vec<String>,
    /// Set while a block check's assert rewrite runs: the check's entry
    /// name and its enclosing `fn`. The failure branch then records the
    /// miss (`__check_miss`) instead of panicking.
    soft_check: Option<(String, String)>,
    depth: usize,
    /// The dimension of each unit-suffixed literal (`25kW`), by the literal's node.
    quantities: HashMap<NodeId, shared::units::Dim>,
    /// `#1.10`: number literals marked exact, read as `dec`.
    exact_literals: std::collections::HashSet<NodeId>,
    /// The unit text as written for each literal in `quantities` (`5ft` -> `"ft"`).
    quantity_units: HashMap<NodeId, String>,
    /// The axis a direction suffix tagged an expression with (`50.0px↑`), by
    /// the wrapper node -- see `direction_suffix`.
    directions: HashMap<NodeId, shared::units::Dim>,
    /// Scoped arena blocks (`region r { ... }`), keyed by the block `Expr`'s `NodeId`.
    region_blocks: HashMap<NodeId, String>,
    /// Blood #4 explicit `move` and `match move` markers.
    linear_meta: crate::linear::LinearMeta,
    /// Gleam #4 transparent pipeline `echo` sites.
    echo_meta: crate::gleam4::EchoMeta,
    /// The source's per-page shadow table (`Lexer::shadow_table`) — an
    /// f-string interpolation sublexer takes its page's set.
    shadow: Vec<(usize, [bool; 3])>,
    /// Tags declared with `notation <tag>(<p>: Template)` so nested
    /// interpolations inside `html"…{html"…"}…"` keep the same tag set.
    template_notations: std::collections::HashSet<String>,
    /// Top-level statements a declaration synthesized alongside itself
    /// (`opp`'s `impl Opp`), emitted right after it.
    pending: Vec<Stmt>,
    /// Attributes on functions that are not the parser's own (`@machine`):
    /// marks for `fns!` to read. One that no `fns!` call reads by the end
    /// of the source is an unknown attribute (`reflect::unread_marks`).
    pending_marks: Vec<(String, Location)>,
    ref_keys: HashMap<usize, String>,
    key_checks: Vec<(Ident, String)>,
    /// A top-level parse keeps its source so it can run a second pass when
    /// a reflection call must see a declaration below it.
    rerun: Option<reflect::Rerun<'s>>,
    /// Pattern parameters of the `fn` signature being read, each with the
    /// synthetic parameter that carries it (`mimas.fn.pattern-param`).
    param_prologue: Vec<(Pat, Ident)>,
    /// Whether `a..b` after an expression reads as a range value; off for a
    /// slice's index, whose brackets read the `..` themselves.
    range_values: bool,
    /// `x: int = 0` in the struct body being read: each field's default, for
    /// the `__dflt_S_x` fn the struct desugars it to (`mimas.struct.field-default`).
    field_defaults: Vec<(String, Annotation, Expr, usize)>,
    /// The enum being read: each variant's field defaults.
    variant_defaults: Vec<(String, Vec<(String, Annotation, Expr, usize)>)>,
    /// The `//# page: NAME` regions of a spliced source, `(byte start,
    /// name)`; empty for a source without marks and for a sub-parse.
    regions: Vec<(usize, String)>,
    /// Additional region names from sibling bare-included files, accepted as
    /// `region::name` qualifiers without changing `region_at` inside this file.
    known_regions: Vec<String>,
    /// One entry per token in `tokens`: how the token sits against the one
    /// before it, and which macro expansion wrote it. The parser asks this,
    /// not the spans, whether two tokens touch or a line breaks between
    /// them. A spliced macro expansion has spans from the call site.
    meta: Vec<TokMeta>,
    /// Macro hygiene and expansion state (`parser/macros.rs`).
    hygiene: macros::Hygiene,
    /// On while a query `join` reads its table, so a spaced `(` ends it:
    /// `join links (node == src)` is the table `links` and a key pairing,
    /// not a call of `links`.
    spaced_paren_ends: bool,
    /// Inside a `query z` block: a column named `w` is the weight column
    /// (`shared::weights::WEIGHT_COL`), see [`Self::q_name`].
    q_zset: bool,
}

/// How a token sits in the stream (see [`Parser::meta`]).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(crate) struct TokMeta {
    /// It starts exactly where the token before it ends.
    pub(crate) glued: bool,
    /// A line break comes between it and the token before it.
    pub(crate) newline: bool,
    /// The macro expansion whose template wrote it. 0 is source text,
    /// including a fragment the call site passed in.
    pub(crate) mark: u32,
}

/// The [`TokMeta`] of each token, read from the text between neighbours.
/// `offset` is where `source` starts in the spans (an f-string
/// interpolation lexes a slice).
fn token_meta(source: &str, offset: usize, tokens: &[Tok<TokKind<'_>>]) -> Vec<TokMeta> {
    let mut meta = Vec::with_capacity(tokens.len());
    let mut prev_end: Option<usize> = None;
    for tok in tokens {
        let start = tok.span().start();
        let entry = match prev_end {
            None => TokMeta {
                glued: true,
                newline: false,
                mark: 0,
            },
            Some(end) => {
                let gap = source
                    .get(end.saturating_sub(offset)..start.saturating_sub(offset))
                    .unwrap_or_default();
                TokMeta {
                    glued: end == start,
                    newline: gap.contains('\n'),
                    mark: 0,
                }
            }
        };
        meta.push(entry);
        prev_end = Some(tok.span().end());
    }
    meta
}

/// Whether the `class`/`record` at index `i` reads as a `struct` decl:
/// an ident on the same line, then `{`, a same-line `(`/`;`, or a
/// balanced generic `<…>` a `{`/`(`/`;` follows — so `record x` calls,
/// `record(x)` applies and `record x < 3` compares. Comments in `kind`'s
/// view are skipped (`mimas fmt` keeps them in its stream; the parser's
/// is already clean). `kind(j)` answers the kind at `j` or `None` past
/// the end; `newline_before(j)` whether a line breaks before `j` — the
/// parser answers from [`Parser::meta`], fmt from its line table. One
/// scan, both consumers: fmt rewrites an alias to `struct` exactly
/// where a decl parses (r[impl lina.struct.alias]).
pub fn alias_decl_at<'s>(
    kind: impl Fn(usize) -> Option<TokKind<'s>>,
    newline_before: impl Fn(usize) -> bool,
    i: usize,
) -> bool {
    let fwd = |j: usize| {
        let mut j = j + 1;
        while kind(j).is_some_and(|k| k.is_comment()) {
            j += 1;
        }
        kind(j).map(|_| j)
    };
    let Some(name) = fwd(i) else { return false };
    if newline_before(name) || !matches!(kind(name), Some(TokKind::Ident(_))) {
        return false;
    }
    let Some(shape) = fwd(name) else { return false };
    match kind(shape) {
        Some(TokKind::LeftBrace) => true,
        Some(TokKind::LeftParenthesis | TokKind::SemiColon) => !newline_before(shape),
        Some(TokKind::Less) => {
            let mut depth = 0usize;
            let mut j = shape;
            loop {
                match kind(j) {
                    Some(TokKind::Less) => depth += 1,
                    Some(TokKind::Greater) => depth = depth.saturating_sub(1),
                    Some(TokKind::DoubleRightCaret) => depth = depth.saturating_sub(2),
                    None => return false,
                    _ => {}
                }
                if depth == 0
                    && matches!(
                        kind(j),
                        Some(TokKind::Greater | TokKind::DoubleRightCaret)
                    )
                {
                    return matches!(
                        fwd(j).and_then(&kind),
                        Some(TokKind::LeftBrace | TokKind::LeftParenthesis | TokKind::SemiColon)
                    );
                }
                match fwd(j) {
                    Some(next) => j = next,
                    None => return false,
                }
            }
        }
        _ => false,
    }
}

// Basic features
impl<'s> Parser<'s> {
    /// Creates a new parser.
    pub fn new(lexer: Lexer<'s>) -> Self {
        let src = NamedSource::new(lexer.file_name(), Arc::<str>::from(lexer.source()));
        // A fresh source is a fresh unit scope — `unit` decls never leak
        // between standalone parses.
        shared::units::clear();
        // and so is its macro table, and the declarations it can reflect on
        clear_macros();
        Self::with_src(lexer, src)
    }

    /// Like [`Self::new`], but keeps the ambient unit table — the files of
    /// one program parse through this so their `unit` decls accumulate.
    /// `load_files` clears once before the loop.
    pub fn new_extending(lexer: Lexer<'s>) -> Self {
        let src = NamedSource::new(lexer.file_name(), Arc::<str>::from(lexer.source()));
        Self::with_src(lexer, src)
    }

    /// Creates a parser whose diagnostics render against `src` rather than the lexer's own
    /// source (the lexer is on a slice of it).
    fn with_src(lexer: Lexer<'s>, src: NamedSource<Arc<str>>) -> Self {
        Self::with_src_at(lexer, src, None)
    }

    /// Like [`Self::with_src`]. With `relocate`, every token and lexer error
    /// takes that location instead of its own: a macro template's f-string
    /// has no place in the file, so its interpolation reports at the call.
    fn with_src_at(
        mut lexer: Lexer<'s>,
        src: NamedSource<Arc<str>>,
        relocate: Option<Location>,
    ) -> Self {
        let timing = std::env::var_os("LINA_PARSE_TIMING").or_else(|| std::env::var_os("MIMAS_PARSE_TIMING")).is_some();
        let lex_start = timing.then(std::time::Instant::now);
        let source_len = lexer.source().len();
        let file_name = lexer.file_name().to_string();
        let mut tokens: Vec<_> = lexer.by_ref().collect();
        // `unit` decls teach the lexer new suffixes — `18.0tile` only reads
        // as a quantity once `tile` is registered — so the token list gets
        // scanned for decls and the source relexed when a new name appears.
        // Top-level sources only: an f-string interpolation's sublexer
        // (offset > 0) inherits the file's table.
        if lexer.offset() == 0 {
            declare_glyphs(&tokens);
        }
        if lexer.offset() == 0 && declare_units(lexer.source(), &tokens) {
            let tpl_tags = lexer.template_notations().clone();
            lexer = Lexer::new(
                lexer.source(),
                lexer.file_id(),
                lexer.file_name().to_string(),
            )
            .with_shadow_table(lexer.shadow_table().to_vec())
            .with_template_notations(tpl_tags);
            tokens = lexer.by_ref().collect();
        }
        tokens.push(Tok::new(TokKind::Eof, lexer.end()));

        // Remove the comments from the stream, keep them for later
        let docs = tokens
            .iter()
            .enumerate()
            .filter(|(_, tok)| tok.kind().is_comment())
            .enumerate()
            .filter_map(|(removed, (og_index, tok))| match tok.kind() {
                // once the comments are out, the token after this one is at `og_index - removed`
                TokKind::DocComment(text) => Some((og_index - removed, text)),
                _ => None,
            })
            .collect();
        tokens.retain(|tok| !tok.kind().is_comment());
        let meta = token_meta(lexer.source(), lexer.offset(), &tokens);
        if let Some(at) = relocate {
            for tok in &mut tokens {
                tok.location = at.into();
            }
        }

        if let Some(start) = lex_start {
            eprintln!(
                "PARSE lex {file_name} ({source_len} bytes): {:?}",
                start.elapsed()
            );
        }
        let errors = lexer
            .take_errors()
            .into_iter()
            .map(|(diag, location)| {
                let err = LexError {
                    src: src.clone(),
                    diag,
                    at: relocate.unwrap_or_else(|| Location::from(location)).into(),
                };
                err.into()
            })
            .collect();
        let fx_table = pact_fx::PactFx::scan(&tokens);
        Self {
            tokens,
            pact_fx: fx_table,
            docs,
            next: 0,
            fuel: Cell::new(FUEL),
            errors,
            last_error: None,
            cut_short: lexer.cut_short(),
            shadow: lexer.shadow_table().to_vec(),
            template_notations: lexer.template_notations().clone(),
            pending: Vec::new(),
            pending_marks: Vec::new(),
            ref_keys: HashMap::new(),
            key_checks: Vec::new(),
            param_prologue: Vec::new(),
            range_values: true,
            field_defaults: Vec::new(),
            variant_defaults: Vec::new(),
            regions: if lexer.offset() == 0 && relocate.is_none() {
                page_regions(lexer.source())
            } else {
                Vec::new()
            },
            known_regions: Vec::new(),
            rerun: (lexer.offset() == 0 && relocate.is_none()).then(|| reflect::Rerun {
                source: lexer.source(),
                file_id: lexer.file_id(),
                file_name: lexer.file_name().to_string(),
                shadow: lexer.shadow_table().to_vec(),
                start: None,
            }),
            file_id: lexer.file_id(),
            file_name: lexer.file_name().into(),
            src,
            struct_literals: true,
            juxta: Juxta::Apply,
            group_depth: 0,
            sign_continues: true,
            generator_type: None,
            generator_place: None,
            accessor_yield: false,
            no_union: false,
            stream_from: false,
            assert_id: 0,
            with_id: 0,
            check_names: Default::default(),
            range_guards: Vec::new(),
            range_pats: false,
            block_depth: 0,
            fn_names: Vec::new(),
            soft_check: None,
            depth: 0,
            quantities: HashMap::new(),
            exact_literals: Default::default(),
            directions: HashMap::new(),
            region_blocks: HashMap::new(),
            linear_meta: crate::linear::LinearMeta::new(),
            echo_meta: crate::gleam4::EchoMeta::new(),
            quantity_units: HashMap::new(),
            meta,
            hygiene: macros::Hygiene::default(),
            spaced_paren_ends: false,
            q_zset: false,
        }
    }

    /// Parses the whole source into an Ast, along with every error found. Anything that failed
    /// to parse is left in the Ast as [Poison], which later stages treat as unreachable, so only
    /// pass the Ast on when the errors are empty.
    pub fn into_ast(self) -> (Ast, Vec<shared::Error>) {
        let (ast, errors, _) = self.into_ast_inner(true);
        (ast, errors)
    }

    /// Parses the whole source into an `Ast`, returning also the prelude item
    /// names referenced anywhere in the token stream (used by `built_decls`
    /// so stubbed parses ride the exact same prelude items).
    pub(crate) fn into_ast_with_prelude_names(
        self,
    ) -> (Ast, Vec<shared::Error>, Vec<String>) {
        let prelude_names = prelude_token_use(&self.tokens);
        let (ast, errors, _) = self.into_ast_inner(true);
        (ast, errors, prelude_names)
    }

    /// Parse `text` skipping the interior of each sorted, non-overlapping
    /// `(byte_start, byte_end)` `{ ... }` body range. Every token outside
    /// those ranges retains its exact byte span, line/col, doc comment, and
    /// `TokMeta`.
    pub(crate) fn parse_with_skip_ranges(
        text: &'s str,
        src: NamedSource<Arc<str>>,
        file_id: FileId,
        file_name: &str,
        inherited: [bool; 3],
        skip_ranges: &[(usize, usize)],
        prelude_names: &[String],
    ) -> (Ast, Vec<shared::Error>) {
        let timing = std::env::var_os("LINA_PARSE_TIMING")
            .or_else(|| std::env::var_os("MIMAS_PARSE_TIMING"))
            .is_some();
        let lex_start = timing.then(std::time::Instant::now);

        let skipped_bytes: usize = skip_ranges.iter().map(|(s, e)| e.saturating_sub(*s + 2)).sum();
        let est_tokens = text.len().saturating_sub(skipped_bytes) / 6 + 4;
        let mut tokens: Vec<Tok<TokKind<'s>>> = Vec::with_capacity(est_tokens);
        let mut docs: HashMap<usize, &'s str> = HashMap::new();
        let mut meta: Vec<TokMeta> = Vec::with_capacity(est_tokens);

        // Single canonical lexer with verified empty shadow/notation metadata
        // (`stub_safe` guarantees `own_shadow == [false; 3]`, `inherited == [false; 3]`,
        // and no `notation` / `__lit_` declarations anywhere in the file).
        let mut lexer = Lexer::new_with_metadata(
            text,
            file_id,
            file_name.to_string(),
            Vec::new(),
            std::collections::HashSet::new(),
        );
        let mut skip_idx = 0usize;
        let mut prev_end: Option<usize> = None;
        let mut after_skip = false;
        let mut pending_newline = false;
        let bytes = text.as_bytes();

        while let Some((tok, saw_nl)) = lexer.next_with_newline() {
            if tok.kind().is_comment() {
                if let TokKind::DocComment(doc) = tok.kind() {
                    docs.insert(tokens.len(), doc);
                }
                pending_newline |= saw_nl || bytes[tok.span().start()..tok.span().end()].contains(&b'\n');
                continue;
            }
            let start = tok.span().start();
            let end = tok.span().end();
            let entry = if after_skip {
                after_skip = false;
                TokMeta {
                    glued: false,
                    newline: false,
                    mark: 0,
                }
            } else {
                match prev_end {
                    None => TokMeta {
                        glued: true,
                        newline: false,
                        mark: 0,
                    },
                    Some(pe) => TokMeta {
                        glued: pe == start,
                        newline: pending_newline || saw_nl,
                        mark: 0,
                    },
                }
            };
            pending_newline = false;
            prev_end = Some(end);
            let is_skipped_open = tok.kind() == TokKind::LeftBrace
                && skip_idx < skip_ranges.len()
                && start == skip_ranges[skip_idx].0;
            tokens.push(tok);
            meta.push(entry);
            if is_skipped_open {
                let body_end = skip_ranges[skip_idx].1;
                skip_idx += 1;
                // Jump straight to the closing `}` at `body_end - 1`.
                lexer.jump_to(body_end - 1);
                prev_end = None;
                after_skip = true;
            }
        }

        let lex_errors: Vec<shared::Error> = lexer
            .take_errors()
            .into_iter()
            .map(|(diag, location)| {
                LexError {
                    src: src.clone(),
                    diag,
                    at: Location::from(location).into(),
                }
                .into()
            })
            .collect();

        let eof_loc = Location::new(file_id, Span::new(text.len(), text.len()));
        tokens.push(Tok::new(TokKind::Eof, eof_loc.into()));
        meta.push(TokMeta {
            glued: false,
            newline: false,
            mark: 0,
        });

        if let Some(start) = lex_start {
            eprintln!(
                "PARSE lex_skip {file_name} ({} bytes, {} skipped): {:?}",
                text.len(),
                skip_ranges.len(),
                start.elapsed()
            );
        }

        let fx_table = pact_fx::PactFx::scan(&tokens);
        let parser = Self {
            tokens,
            pact_fx: fx_table,
            docs,
            next: 0,
            fuel: Cell::new(u32::MAX),
            errors: lex_errors,
            last_error: None,
            cut_short: false,
            known_regions: Vec::new(),
            rerun: None,
            file_id,
            file_name: file_name.to_string(),
            src,
            struct_literals: true,
            juxta: Juxta::Apply,
            group_depth: 0,
            sign_continues: true,
            generator_type: None,
            generator_place: None,
            accessor_yield: false,
            no_union: false,
            stream_from: false,
            assert_id: 0,
            with_id: 0,
            check_names: Default::default(),
            range_guards: Vec::new(),
            range_pats: false,
            block_depth: 0,
            fn_names: Vec::new(),
            soft_check: None,
            depth: 0,
            quantities: HashMap::new(),
            exact_literals: Default::default(),
            directions: HashMap::new(),
            region_blocks: HashMap::new(),
            linear_meta: crate::linear::LinearMeta::new(),
            echo_meta: crate::gleam4::EchoMeta::new(),
            quantity_units: HashMap::new(),
            meta,
            hygiene: macros::Hygiene::default(),
            spaced_paren_ends: false,
            q_zset: false,
            shadow: inherited
                .iter()
                .any(|&b| b)
                .then_some(vec![(0, inherited)])
                .unwrap_or_default(),
            template_notations: Default::default(),
            pending: Vec::new(),
            pending_marks: Vec::new(),
            ref_keys: HashMap::new(),
            key_checks: Vec::new(),
            param_prologue: Vec::new(),
            range_values: true,
            field_defaults: Vec::new(),
            variant_defaults: Vec::new(),
            regions: Vec::new(),
        };
        let (ast, errors, _) = parser.into_ast_inner_with_prelude(true, Some(prelude_names));
        (ast, errors)
    }

    /// Parse a single deferred `{ ... }` body slice on demand, preserving
    /// exact whole-file byte offsets and `NamedSource`.
    pub(crate) fn parse_body_slice_inner(
        slice: &'s str,
        offset: usize,
        src: NamedSource<Arc<str>>,
        file_id: FileId,
        file_name: &str,
        inherited: [bool; 3],
        fn_name: &str,
    ) -> crate::built_decls::ParsedBodySlice {
        let lexer = Lexer::new(slice, file_id, file_name.to_string())
            .with_inherited(inherited)
            .with_offset(offset);
        let mut parser = Parser::with_src(lexer, src);
        parser.rerun = None;
        parser.fn_names.push(fn_name.to_string());
        let expr = parser.block();
        if !parser.at(TokKind::Eof) {
            parser.error_here(Misdirection {
                src: parser.src(),
                at: parser.next_location().into(),
                msg: "unexpected trailing tokens in deferred stdlib body".into(),
                label: "expected end of function body".into(),
            });
        }
        crate::built_decls::ParsedBodySlice {
            expr,
            errors: parser.errors,
            quantities: parser.quantities,
            quantity_units: parser.quantity_units,
            exact_literals: parser.exact_literals,
            directions: parser.directions,
            region_blocks: parser.region_blocks,
            linear_meta: parser.linear_meta,
            echo_meta: parser.echo_meta,
        }
    }

    fn into_ast_inner(
        self,
        prelude: bool,
    ) -> (Ast, Vec<shared::Error>, std::collections::HashSet<String>) {
        self.into_ast_inner_with_prelude(prelude, None)
    }

    fn into_ast_inner_with_prelude(
        mut self,
        prelude: bool,
        precomputed_prelude_use: Option<&[String]>,
    ) -> (Ast, Vec<shared::Error>, std::collections::HashSet<String>) {
        if let Some(rerun) = &mut self.rerun {
            reflect::begin_first_pass(rerun);
        }
        let timing = std::env::var_os("LINA_PARSE_TIMING").or_else(|| std::env::var_os("MIMAS_PARSE_TIMING")).is_some();
        let parse_start = timing.then(std::time::Instant::now);
        let file_name = self.file_name.clone();
        let source_len = self.src.inner().len();
        let mut statements = vec![];
        while !self.at(TokKind::Eof) {
            if let Some(err) = self.line_start_plusminus() {
                self.reject_stmt(err);
            } else if self.peek().starts_stmt() {
                statements.push(self.stmt());
                statements.append(&mut self.pending);
            } else {
                self.reject_stmt(self.stray_stmt_token());
            }
        }
        if let Some(start) = parse_start {
            eprintln!(
                "PARSE statements {file_name} ({source_len} bytes): {:?}",
                start.elapsed()
            );
        }
        // a reflection call that must see below itself: run the file again
        // with this pass's declarations ahead. r[impl lina.reflect.below]
        if let Some(rerun) = self.rerun.take()
            && reflect::finish_first_pass()
            && let Some(start) = rerun.start
        {
            reflect::begin_second_pass(start);
            let lexer = Lexer::new(rerun.source, rerun.file_id, rerun.file_name)
                .with_shadow_table(rerun.shadow);
            let mut second = Parser::with_src(lexer, self.src.clone());
            second.rerun = None;
            let out = second.into_ast_inner(prelude);
            reflect::end_second_pass();
            return out;
        }
        self.unread_marks();
        // the prelude rides ahead of the file, but only the items the file
        // reaches: an unused `compose` costs a solve and a body per file
        // (r[impl lina.prelude.shake])
        let prelude_start = timing.then(std::time::Instant::now);
        let prelude_len = if prelude {
            let kept = match precomputed_prelude_use {
                Some(names) => prelude_for_use(&statements, names, self.file_id),
                None => prelude_for(&statements, &self.tokens, self.file_id),
            };
            let n = kept.len();
            statements.splice(0..0, kept);
            n
        } else {
            0
        };
        if let Some(start) = prelude_start {
            eprintln!("PARSE prelude {file_name}: {:?}", start.elapsed());
        }
        let finish_start = timing.then(std::time::Instant::now);
        // the lexer's errors went in first
        self.errors.sort_by_cached_key(|err| {
            let label = err.labels().and_then(|mut labels| labels.next());
            label.map_or(0, |label| label.offset())
        });
        let docs = self
            .docs
            .iter()
            .map(|(&at, doc)| {
                // a `/** … */` block doc loses its frame first; then each
                // line loses its margin — `*`s for a block, `/`s for a
                // `///` run, so `/// * bullet` keeps its markdown bullet
                let (body, block) = match doc.strip_prefix("/*") {
                    Some(rest) => {
                        let body = rest.strip_prefix('*').unwrap_or(rest);
                        (body.strip_suffix("*/").unwrap_or(body), true)
                    }
                    None => (*doc, false),
                };
                let mut out = String::with_capacity(body.len());
                for (i, line) in body.lines().enumerate() {
                    if i > 0 {
                        out.push('\n');
                    }
                    let line = line.trim_start();
                    let line = if block {
                        line.trim_start_matches('*')
                    } else {
                        line.trim_start_matches('/')
                    };
                    out.push_str(line.strip_prefix(' ').unwrap_or(line).trim_end());
                }
                (self.tokens[at].span().start(), out)
            })
            .collect();
        if let Some(start) = finish_start {
            eprintln!("PARSE finish {file_name}: {:?}", start.elapsed());
        }
        (
            Ast::new(
                self.file_name,
                self.src,
                statements,
                prelude_len,
                docs,
                self.quantities,
                self.quantity_units,
                self.exact_literals,
                self.directions,
                self.region_blocks,
            )
            .with_linear_meta(self.linear_meta)
            .with_echo_meta(self.echo_meta),
            self.errors,
            self.check_names,
        )
    }

    /// The Ast, if the source parsed cleanly. What most callers want -- see [Self::into_ast]
    /// for the errors themselves.
    pub fn try_into_ast(self) -> std::result::Result<Ast, Vec<shared::Error>> {
        let (ast, errors) = self.into_ast();
        if errors.is_empty() {
            Ok(ast)
        } else {
            Err(errors)
        }
    }

    /// Every error found so far. Check this after [Self::expr], which returns poison instead
    /// of failing.
    pub fn errors(&self) -> &[shared::Error] {
        &self.errors
    }

    /// Runs `body` one level deeper into the grammar, or gives up with `None` when that's too
    /// deep (the stack would overflow long before the input ran out). Every cycle in the
    /// grammar has to pass through a call to this.
    fn nested<T>(&mut self, body: impl FnOnce(&mut Self) -> T) -> Option<T> {
        const MAX_DEPTH: usize = 100;
        if self.depth >= MAX_DEPTH {
            self.error(NestingTooDeep {
                src: self.src(),
                at: self.next_location().into(),
            });
            // the rest of the statement would only land us back here
            self.skip();
            self.skip_stmt();
            return None;
        }
        self.depth += 1;
        let parsed = body(self);
        self.depth -= 1;
        Some(parsed)
    }

    /// Runs `body` with the group depth bumped -- the inside of a `(...)`-delimited list,
    /// where an infix operator may attach across a newline.
    fn in_group<T>(&mut self, body: impl FnOnce(&mut Self) -> T) -> T {
        self.with_group_depth(self.group_depth + 1, body)
    }

    /// Runs `body` at the given group depth, then puts it back. A `{` block resets to 0:
    /// statements inside must not inherit infix-across-newline permission from the parens
    /// the block sits in -- `({ c = a\n-b })` would otherwise still parse as `c = a - b`.
    fn with_group_depth<T>(&mut self, depth: usize, body: impl FnOnce(&mut Self) -> T) -> T {
        let saved = self.group_depth;
        let saved_sign = std::mem::replace(&mut self.sign_continues, false);
        self.group_depth = depth;
        let parsed = body(self);
        self.group_depth = saved;
        self.sign_continues = saved_sign;
        parsed
    }

    /// Runs `body` with `x y` resolved the given way, then puts it back.
    /// `Off` is what whitespace-separated regions (`table {}` cells) and
    /// a juxtaposed argument itself parse under — `f x y` is `(f x) y`,
    /// left-associative, never `f (x y)`.
    fn with_juxta<T>(&mut self, mode: Juxta, body: impl FnOnce(&mut Self) -> T) -> T {
        let saved = std::mem::replace(&mut self.juxta, mode);
        let parsed = body(self);
        self.juxta = saved;
        parsed
    }

    /// Whether an infix operator at the peek position may bind to the expression we just
    /// finished. A newline before the operator ends the expression (the semicolon-insertion
    /// rule), so `a\n+ b` is not addition; `a +\n b` still is, because the operator itself is
    /// on the same line as `a`. A `(...)` group opts back into newline-crossing.
    /// `binary_ops` also permits a leading logical OR after a left operand.
    fn infix_binds(&self) -> bool {
        self.group_depth > 0 || !self.at_line_start()
    }

    /// Whether an infix operator at the peek position continues the expression we just
    /// finished: wherever `infix_binds` allows it, and also at a line start when the
    /// operator could not open a statement there anyway. `a\n&& b` is `a && b`, since no
    /// statement starts with `&&`; a `+`/`-` continues only after a token that can end an
    /// expression (the line it would otherwise open is refused, `mimas.line.plusminus`), so
    /// `x = if c { 1 } else { 2 }\n-y` keeps its unary statement. A token that opens a
    /// statement (`|`, `&`, `!`, an operator word such as `xor`) never continues: the line
    /// it starts is a statement of its own, as before.
    // r[impl lina.line.infix]
    fn infix_continues(&self) -> bool {
        self.infix_binds()
            || match self.peek() {
                TokKind::Plus | TokKind::Minus => self.sign_continues && self.after_expr_end(),
                kind => !kind.starts_stmt(),
            }
    }

    /// Whether the token just taken can close an expression.
    fn after_expr_end(&self) -> bool {
        self.next > 0 && self.tokens[self.next - 1].kind().ends_expr()
    }

    /// Runs `body` with struct literals allowed or not, then puts that back as it was. A
    /// condition turns them off, and any brackets inside it turn them back on (nothing in
    /// there can be mistaken for the body).
    fn struct_literals<T>(&mut self, allowed: bool, body: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.struct_literals, allowed);
        let parsed = body(self);
        self.struct_literals = outer;
        parsed
    }

    fn with_sign_continues<T>(&mut self, on: bool, body: impl FnOnce(&mut Self) -> T) -> T {
        let outer = std::mem::replace(&mut self.sign_continues, on);
        let parsed = body(self);
        self.sign_continues = outer;
        parsed
    }

    /// Clone the per-file `NamedSource` for embedding in a diagnostic. Cheap (Arc + String).
    pub(crate) fn src(&self) -> NamedSource<Arc<str>> {
        self.src.clone()
    }

    /// Creates a new expression.
    fn new_expr(&self, expr: impl Into<ExprKind>, start: usize) -> Expr {
        Expr::new(expr.into(), self.location(start))
    }

    /// Creates a new statement.
    fn new_stmt(&self, stmt: impl Into<StmtKind>, start: usize) -> Stmt {
        Stmt::new(stmt.into(), NodeId::new(), self.location(start))
    }

    /// Creates a new pattern.
    fn new_pat(&self, pat: PatKind, start: usize) -> Pat {
        Pat::new(pat, self.location(start))
    }

    /// Creates a poison expression covering whatever was consumed since `start`.
    fn poison_expr(&self, start: usize) -> Expr {
        self.new_expr(Poison, start)
    }

    /// Creates a [Location] from the given position up until our current position (empty at the
    /// cursor if nothing was consumed since `start`).
    pub(crate) fn location(&self, start: usize) -> Location {
        let end = self.cursor();
        Location::new(self.file_id, Span::new(start.min(end), end))
    }
}

// Recursive descent (mimas grammar)
impl<'s> Parser<'s> {
    pub(crate) fn stmt(&mut self) -> Stmt {
        let start = self.next_start();
        match self.node() {
            BlockElement::Stmt(stmt) => stmt,
            BlockElement::MaybeYield(expr) => self.expr_stmt(expr, start),
        }
    }

    /// Routes the next token to the right parse function and reports back what kind of thing came
    /// out: a fully-formed statement, or a bare expression whose role (yielded value vs expression
    /// statement) the caller decides. Assignments finish here as `Stmt`; only true bare exprs
    /// surface as `MaybeYield`.
    fn node(&mut self) -> BlockElement {
        self.with_sign_continues(true, Self::node_inner)
    }

    fn node_inner(&mut self) -> BlockElement {
        // a macro declaration holds no statement: read past it to the next one
        if self.macro_intro() {
            let start = self.next_start();
            while self.macro_intro() {
                self.macro_decl();
            }
            if !self.peek().starts_stmt() {
                return BlockElement::Stmt(self.empty_stmt(start));
            }
        }
        if self.stmt_macro_call() {
            return self.stmt_macro();
        }
        let start = self.next_start();
        match self.peek() {
            TokKind::Let => BlockElement::Stmt(self.let_stmt()),
            TokKind::Pub if self.nth(1) == TokKind::Ident("subscript") => {
                self.advance();
                let mut items = self.accessor_items(false, true).into_iter();
                let Some(item) = items.next() else { return BlockElement::Stmt(self.empty_stmt(start)); };
                for item in items { let stmt = self.new_stmt(item, start); self.pending.push(stmt); }
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            TokKind::Ident("subscript") if self.accessor_intro() => {
                let mut items = self.accessor_items(false, false).into_iter();
                let Some(item) = items.next() else { return BlockElement::Stmt(self.empty_stmt(start)); };
                for item in items { let stmt = self.new_stmt(item, start); self.pending.push(stmt); }
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            TokKind::Ident("yield") if self.accessor_yield => {
                self.advance();
                let target = self.expr();
                let call = self.generator_call("__accessor_yield", vec![target], start);
                let stmt = self.new_stmt(StmtKind::Expr(call), start);
                self.end_stmt(stmt.location());
                BlockElement::Stmt(stmt)
            }
            // r[impl lina.generator.decl]
            TokKind::Ident("subscript") if self.notation_intro() => {
                let item = self.generator_subscript_item(start, false);
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            TokKind::Ident("yield")
                if self.generator_type.is_some() && self.nth(1).starts_expr() =>
            {
                self.advance();
                let mut value = self.expr();
                while let ExprKind::Grouping(g) = value.kind() {
                    value = g.inner.clone();
                }
                // `yield &e` hands out the place `e` names instead of its
                // value: the `&` mints a place descriptor (`__yield_place`
                // is `__borrow_place` minus `remove`), so a `for` over the
                // iterator binds the slot itself.
                // r[impl lina.generator.place]
                let place = matches!(value.kind(), ExprKind::Call(c) if c
                    .left
                    .as_ident()
                    .is_some_and(|i| i.lexeme == "__borrow_place"));
                match self.generator_place {
                    None => self.generator_place = Some(place),
                    Some(p) if p != place => {
                        let (this, that) = if place {
                            ("`yield &place`", "`yield value`")
                        } else {
                            ("`yield value`", "`yield &place`")
                        };
                        self.error_here(Misdirection {
                            src: self.src(),
                            at: self.location(start).into(),
                            msg: format!("a generator can't mix {this} and {that}").into(),
                            label: "every `yield` decides the pull type — pick one kind".into(),
                        });
                    }
                    _ => {}
                }
                let annotation = if place {
                    self.generator_type.clone().map(|element| {
                        Annotation::Applied(
                            vec![self.ident_at("__Place", start)],
                            vec![element],
                        )
                    })
                } else {
                    self.generator_type.clone()
                };
                let value = if place {
                    let ExprKind::Call(c) = value.into_kind() else {
                        unreachable!("a place yield's value is the `&` call")
                    };
                    let values = c
                        .arguments
                        .into_iter()
                        .map(|a| a.value)
                        .collect();
                    self.generator_call("__yield_place", values, start)
                } else {
                    value
                };
                let name = self.ident_at("__yield_value", start);
                let bind = self.new_stmt(
                    Let {
                        left: name.clone().into(),
                        annotation,
                        right: value,
                        else_branch: None,
                    },
                    start,
                );
                let value = self.new_expr(name, start);
                let call = self.generator_call("__generator_yield", vec![value], start);
                let emit = self.new_stmt(StmtKind::Expr(call), start);
                self.end_stmt(self.location(start));
                BlockElement::Stmt(self.new_stmt(
                    StmtKind::Expr(self.new_expr(
                        Block {
                            body: vec![bind, emit],
                            yielded_expr: None,
                        },
                        start,
                    )),
                    start,
                ))
            }

            TokKind::Module => BlockElement::Stmt(self.module_stmt()),
            // `check <expr>` (or peer glyph `✅ <expr>`) -- the literate spelling of a `@tests`
            // case. Contextual: only opens a check when a same-line expr follows.
            // r[impl check.line]
            TokKind::Ident("check" | "✅") if self.check_intro() && self.block_depth > 0 => {
                BlockElement::Stmt(self.block_check(start))
            }
            TokKind::Ident("check" | "✅") if self.check_intro() => {
                let item = Item::new(self.check_block().into(), self.location(start), false);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `axis flow (out, in);` names an axis and its two direction
            // words. Contextual like `unit`.
            TokKind::Ident("axis") if self.unit_intro() => {
                BlockElement::Stmt(self.axis_stmt(start))
            }
            // `unit tile` declares a base dimension; `unit league = 3mi`
            // a scale of known units. Contextual like `check`: `unit(x)`,
            // `unit = 4`, `unit.foo` stay expressions.
            TokKind::Ident("unit") if self.unit_intro() => {
                BlockElement::Stmt(self.unit_stmt(start))
            }
            // `needs { doc, net }` declares the page's effect authority.
            // Top-level only: inside a block `needs {x}` stays an apply.
            TokKind::Ident("needs") if self.needs_intro() => {
                BlockElement::Stmt(self.needs_stmt(start))
            }
            // `opp Sky { Sun, Moon }` declares a dichotomy. Contextual: `opp`
            // is a name anywhere a type name and `{` don't follow it.
            TokKind::Ident("opp") if self.opp_intro() => BlockElement::Stmt(self.opp_stmt(start)),
            // r[impl lina.notation.user]
            // `notation chords(s: str) -> Chords { … }` -- the page's own tagged
            // literal: `chords"…"` lowers to `__lit_chords("…")`, and this is
            // that fn under its working name. Contextual like `opp`: a name
            // and a `(` after the word.
            TokKind::Ident("notation") if self.notation_intro() => {
                self.advance();
                let f = self.function_with(Some("__lit_"));
                let item = Item::new(f.into(), self.location(start), false);
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `space Politics { econ: Dial, power: Dial }` -- axes taken together
            TokKind::Ident("space") if self.opp_intro() => {
                BlockElement::Stmt(self.space_stmt(start))
            }
            // `props { title: str, count: int = 3, msg?: str }` — top-level
            // Svelte component props block (zero-attribute shorthand for
            // `struct Props @svelte(props) { ... }`).
            TokKind::Ident("props")
                if self.depth == 0 && self.nth(1) == TokKind::LeftBrace =>
            {
                let item = self.nested(|p| p.props_item(start)).unwrap_or_else(|| {
                    Item::new(Poison.into(), self.location(start), false)
                });
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `effect { ... }` — top-level reactive side-effect block
            // (zero-attribute shorthand for `$effect(() => { ... })`).
            TokKind::Ident("effect")
                if self.depth == 0 && self.nth(1) == TokKind::LeftBrace =>
            {
                self.advance(); // `effect`
                let body = self.block();
                let clo = self.new_expr(
                    Closure {
                        parameters: vec![],
                        body,
                        return_type: None,
                    },
                    start,
                );
                let call = self.generator_call("__svelte_effect", vec![clo], start);
                let stmt = self.new_stmt(StmtKind::Expr(call), start);
                self.eat(TokKind::SemiColon);
                BlockElement::Stmt(stmt)
            }
            // `async fn f(...) { … }` — contextual async function (also works
            // under `pub async fn` and inside `impl`/`struct` via `item()`).
            TokKind::Ident("async") if self.nth(1) == TokKind::Fn => {
                let item = self.item();
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `value struct Name { … }` — contextual unboxed value struct (also
            // works under `pub value struct` and `@value struct`).
            TokKind::Ident("value") if self.nth(1) == TokKind::Struct => {
                let item = self.item();
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `linear struct Name { … }` / `linear enum Name { … }` —
            // contextual grade = 1 linear resource declarations.
            // r[impl lina.blood4.linear-types]
            TokKind::Ident("linear") if matches!(self.nth(1), TokKind::Struct | TokKind::Enum) => {
                let item = self.item();
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `opaque struct Name { … }` / `opaque enum Name { … }` —
            // contextual module-enforced opaque declarations.
            // r[impl lina.gleam4.opaque-types]
            TokKind::Ident("opaque") if matches!(self.nth(1), TokKind::Struct | TokKind::Enum) => {
                let item = self.item();
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `machine Name { ... }` — bounded state-machine model declaration.
            TokKind::Ident("machine") if self.machine_intro() => {
                let item = self.item();
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `law refines(fast_fn, ref_fn)` — differential equivalence law.
            TokKind::Ident("law") if self.refines_intro() => {
                let item = self.item();
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `multi fn f(a, b) { … }` declares a multiple-dispatch generic:
            // its own body is the fallback every unmatched call reaches.
            // Contextual like `notation`: only `multi fn` reads this way.
            TokKind::Ident("multi") if self.nth(1) == TokKind::Fn => {
                self.advance();
                let mut f = self.function();
                f.role = FnRole::Multi;
                if f.is_method() {
                    self.error_here(Misdirection {
                        src: self.src(),
                        at: self.next_location().into(),
                        msg: "a `multi fn` takes no `self` -- it's a free generic, not an impl method".into(),
                        label: "drop `self`".into(),
                    });
                }
                if self.depth > 0 {
                    self.error(Misdirection {
                        src: self.src(),
                        at: self.location(start).into(),
                        msg: "`multi fn` decls are top-level only".into(),
                        label: "declare the generic at the top of the file".into(),
                    });
                }
                let item = Item::new(f.into(), self.location(start), false);
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `method f(a: V::Num, b: V::Num) { … }` adds an arm to the `multi
            // fn` named `f`. Contextual like `notation`: a name and a `(`.
            TokKind::Ident("method") if self.method_intro() => {
                self.advance();
                // `Some("")` parses `name(params) -> ret { body }` without a
                // `fn` token -- same trick `notation` uses, with an empty prefix
                let mut f = self.function_with(Some(""));
                f.role = FnRole::Method;
                if f.is_method() {
                    self.error_here(Misdirection {
                        src: self.src(),
                        at: self.next_location().into(),
                        msg: "a `method` takes no `self` -- annotate dispatch types on the ordinary params".into(),
                        label: "drop `self`".into(),
                    });
                }
                if self.depth > 0 {
                    self.error(Misdirection {
                        src: self.src(),
                        at: self.location(start).into(),
                        msg: "`method` decls are top-level only".into(),
                        label: "declare the method at the top of the file".into(),
                    });
                }
                let item = Item::new(f.into(), self.location(start), false);
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `infix ⊛ = combine;` -- a page's own glyph operator; the
            // pre-pass registered it, so the statement itself is spent
            // (r[impl lina.op.glyph-decl])
            TokKind::Ident("infix")
                if matches!(self.nth(1), TokKind::Invalid(_))
                    && self.nth(2) == TokKind::Equal
                    && matches!(self.nth(3), TokKind::Ident(_)) =>
            {
                for _ in 0..4 {
                    self.advance();
                }
                self.eat(TokKind::SemiColon);
                BlockElement::Stmt(self.empty_stmt(start))
            }
            // `type Vehicle = Car | Truck;`: a type alias, contextual like
            // `record` (r[impl lina.union.alias])
            TokKind::Ident("type") if self.type_alias_intro(0) => {
                let item = self.item();
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `class V {…}`/`record V {…}` — `struct` under a softer
            // word; `mimas fmt` writes it back `struct`. Contextual:
            // `record x` calls and `record x < y` stay expressions.
            TokKind::Ident("class" | "record") if self.struct_alias_intro() => {
                let first = self.next;
                let item = self.item();
                self.record_decl(&item, first);
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            // `embed "page";` -- contextual: only a quoted name right
            // after the word makes it a host include, so `embed(x)` and
            // `let embed = 1` stay ordinary code.
            // r[impl lina.use.page.embed]
            TokKind::Ident("embed") if self.embed_intro() => {
                let first = self.next;
                let item = self.item();
                self.record_decl(&item, first);
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            kind if kind.starts_item() || (kind == TokKind::At && self.nth(1) == TokKind::Ident("tests")) => {
                let first = self.next;
                let item = self.item();
                self.record_decl(&item, first);
                self.end_item(&item);
                BlockElement::Stmt(self.new_stmt(item, start))
            }
            _ => {
                let expr = self.expr();

                // `^=` went the way of `^` — retired spelling, teach `⊕=`
                // and recover as if it were written.
                if self.at(TokKind::CaretEqual) {
                    self.error_here(Misdirection {
                        src: self.src(),
                        at: self.next_location().into(),
                        msg: "xor-assign is `x ⊕= y` — `^` is the power, as in `x^2`"
                            .into(),
                        label: "write `⊕=` here".into(),
                    });
                }
                // TODO: assignment does not belong here... I think
                let operator: AssignmentOp = if self.at(TokKind::CaretEqual) {
                    AssignmentOp::XorEqual
                } else {
                    let Ok(operator) = self.peek().try_into() else {
                        return BlockElement::MaybeYield(expr);
                    };
                    operator
                };
                // `c\n= a` is not an assignment: a newline after the target ends the
                // expression, so the `=` belongs to whatever statement starts there.
                if !self.infix_binds() {
                    return BlockElement::MaybeYield(expr);
                }
                let left = if matches!(
                    expr.kind(),
                    ExprKind::Access(_) | ExprKind::Ident(_) | ExprKind::Poison(_)
                ) {
                    expr
                } else {
                    self.error(InvalidAssignmentTarget {
                        src: self.src(),
                        at: expr.location().into(),
                    });
                    Expr::new(Poison.into(), expr.location())
                };
                self.advance();
                let assignment = Assignment::new(left, operator, self.expr());
                let stmt = self.new_stmt(assignment, start);
                self.end_stmt(stmt.location());
                BlockElement::Stmt(stmt)
            }
        }
    }

    fn item(&mut self) -> Item {
        fn inner(parser: &mut Parser, attrs: &mut Vec<Attribute>, public: bool) -> ItemKind {
            match parser.peek() {
                TokKind::Fn => parser.tagged_function(None, attrs).into(),
                TokKind::Struct => parser.struct_decl(attrs).into(),
                // `pub class V {…}`/`@attr record V {…}` — the bare
                // forms dispatch from `node()`; the wrapped forms reach
                // the same decl through here.
                TokKind::Ident("class" | "record") if parser.struct_alias_intro() => {
                    parser.struct_decl(attrs).into()
                }
                TokKind::Pact => parser.pact_decl().into(),
                TokKind::Ident("type") if parser.type_alias_intro(0) => {
                    parser.type_alias_decl(attrs).into()
                }
                TokKind::Enum => {
                    let start = parser.next_start();
                    parser.enum_decl(start, attrs, public).into()
                }
                TokKind::Impl => parser.impl_decl(attrs).into(),
                TokKind::Const => parser.const_decl(attrs).into(),
                TokKind::Use => parser.use_decl().map_or(Poison.into(), Into::into),
                TokKind::Ident("embed") if parser.embed_intro() => parser.embed_decl().into(),
                TokKind::Ident("machine") if parser.machine_intro() => {
                    parser.machine_decl().into()
                }
                TokKind::Ident("law") if parser.refines_intro() => {
                    parser.refines_decl().into()
                }
                _ => {
                    parser.expected("item");
                    Poison.into()
                }
            }
        }
        let start = self.next_start();
        let mut attrs = if self.at(TokKind::At) && self.nth(1) == TokKind::Ident("tests") {
            vec![self.attribute()]
        } else {
            vec![]
        };
        let public = self.eat(TokKind::Pub);
        if self.at(TokKind::Ident("async")) && self.nth(1) == TokKind::Fn {
            let async_loc = self.next_location();
            self.advance();
            attrs.push(Attribute {
                name: Ident::new("ts", async_loc),
                args: vec!["async".to_string()],
            });
        }
        if self.at(TokKind::Ident("value")) && self.nth(1) == TokKind::Struct {
            let value_loc = self.next_location();
            self.advance();
            attrs.push(Attribute {
                name: Ident::new("value", value_loc),
                args: vec![],
            });
        }
        // r[impl lina.blood4.linear-types]
        if self.at(TokKind::Ident("linear"))
            && matches!(self.nth(1), TokKind::Struct | TokKind::Enum)
        {
            let linear_loc = self.next_location();
            self.advance();
            attrs.push(Attribute {
                name: Ident::new(crate::linear::LINEAR_ATTR, linear_loc),
                args: vec![],
            });
        }
        // r[impl lina.gleam4.opaque-types]
        if self.at(TokKind::Ident("opaque"))
            && matches!(self.nth(1), TokKind::Struct | TokKind::Enum)
        {
            let opaque_loc = self.next_location();
            self.advance();
            attrs.push(Attribute {
                name: Ident::new(crate::gleam4::OPAQUE_ATTR, opaque_loc),
                args: vec![],
            });
        }
        let has_tests = attrs.iter().any(|a| a.name.lexeme == "tests");
        if has_tests {
            if public {
                self.error(TestsNotPublic {
                    src: self.src(),
                    at: self.location(start).into(),
                });
            }
            if !self.at(TokKind::LeftSquare) {
                self.error_here(TestsNeedsList {
                    src: self.src(),
                    at: self.next_location().into(),
                });
            }
        }

        let kind = if has_tests {
            self.tests_list().into()
        } else if self.at(TokKind::Ident("subscript")) {
            // `@attr subscript …` — a subscript only reaches `item`
            // carrying attributes, which `with_attrs` lands on the fn (or
            // accessor fns) it lowers to. `@scans` marks the generator
            // for the loop-call lint (`mimas.lint.loop-call`).
            self.nested(|p| p.subscript_item(public, start))
                .unwrap_or(Poison.into())
        } else {
            self.nested(|p| inner(p, &mut attrs, public))
                .unwrap_or(Poison.into())
        };

        self.validate_attrs(&attrs, &kind, true);
        Item::new(kind, self.location(start), public).with_attrs(attrs)
    }


    /// `@name`, or `@name(arg, …)` with arguments a mark carries to
    /// `FnSig.marks`. An argument is an identifier (including hyphenated
    /// `kebab-case` names such as `state-space-desk`), a `key:val` pair,
    /// a string, a number (`-` allowed) or `true`/`false`.
    // r[impl lina.reflect.mark-args]
    // r[impl lina.attr.kebab-case]
    fn attribute(&mut self) -> Attribute {
        self.bump(TokKind::At);
        let name = self.require_ident();
        let mut args = vec![];
        if matches!(name.lexeme.as_str(), "index" | "unique") && self.at(TokKind::LeftParenthesis) {
            args.push(self.selectors());
        } else if name.lexeme == "foreign_key" {
            self.expect(TokKind::LeftParenthesis);
            args.push(self.selectors());
            self.expect(TokKind::Arrow);
            let target = self.require_ident();
            args.push(target.lexeme.clone());
            let key = self.selectors();
            self.key_checks.push((target, key.clone()));
            args.push(key);
            if self.eat(TokKind::Comma) {
                self.expect(TokKind::Ident("on_delete"));
                self.expect(TokKind::Colon);
                args.push(self.require_ident().lexeme);
            }
            self.expect(TokKind::RightParenthesis);
        } else if self.eat(TokKind::LeftParenthesis) {
            while !self.at(TokKind::RightParenthesis) && !self.at(TokKind::Eof) {
                let Some(mut arg) = self.attribute_atom() else {
                    break;
                };
                if self.eat(TokKind::Colon) {
                    let Some(val) = self.attribute_atom() else {
                        break;
                    };
                    arg.push(':');
                    arg.push_str(&val);
                }
                args.push(arg);
                if !self.eat(TokKind::Comma) {
                    break;
                }
            }
            self.expect(TokKind::RightParenthesis);
        }
        Attribute { name, args }
    }

    fn attribute_atom(&mut self) -> Option<String> {
        let neg = self.eat(TokKind::Minus);
        let mut can_kebab = false;
        let mut arg = match self.peek() {
            TokKind::Int(n) if neg => format!("-{n}"),
            TokKind::Float(x) if neg => format!("-{x}"),
            _ if neg => {
                self.error(self.unexpected_token());
                return None;
            }
            TokKind::Ident(id) => {
                can_kebab = true;
                id.to_string()
            }
            // `@consumes(self)`: the receiver is a valid contract
            // name even though it is a keyword in expression position.
            TokKind::SelfKeyword => {
                can_kebab = true;
                "self".to_string()
            }
            TokKind::String(s) => crate::lex::unescape_str(s, &['"']),
            TokKind::Int(n) => n.to_string(),
            TokKind::Float(x) => x.to_string(),
            TokKind::True => {
                can_kebab = true;
                "true".to_string()
            }
            TokKind::False => {
                can_kebab = true;
                "false".to_string()
            }
            _ => {
                self.error(self.unexpected_token());
                return None;
            }
        };
        self.advance();
        if can_kebab {
            while self.at(TokKind::Minus)
                && self.glued()
                && self.next + 1 < self.tokens.len()
                && self.meta_at(1).glued
            {
                let seg = match self.nth(1) {
                    TokKind::Ident(id) => id.to_string(),
                    TokKind::Int(n) => n.to_string(),
                    tok => match tok.keyword_ident() {
                        Some(kw) => kw.to_string(),
                        None => break,
                    },
                };
                self.bump(TokKind::Minus);
                self.advance();
                arg.push('-');
                arg.push_str(&seg);
            }
        }
        Some(arg)
    }

    fn selectors(&mut self) -> String {
        self.expect(TokKind::LeftParenthesis);
        let mut names = vec![];
        loop {
            self.expect(TokKind::Dot);
            let field = self.require_field_name();
            if names.contains(&field.lexeme) { self.error(self.unexpected_token()); }
            names.push(field.lexeme);
            if !self.eat(TokKind::Comma) { break; }
        }
        self.expect(TokKind::RightParenthesis);
        names.join(",")
    }

    fn tags(&mut self) -> Vec<Attribute> {
        let mut attrs = vec![];
        while self.at(TokKind::At) && !self.at_path_literal() {
            attrs.push(self.attribute());
        }
        attrs
    }

    fn validate_attrs(&mut self, attrs: &[Attribute], kind: &ItemKind, allow_test: bool) {
        let mut seen_test = false;
        let mut seen_tests = false;
        let mut seen_consumes = false;
        let mut seen_must_use = false;
        let mut seen_never_panics = false;
        let mut seen_total = false;
        let mut seen_grade = false;
        let mut seen_tag = false;
        let mut seen_glyph = false;
        let mut seen_aliases: std::collections::HashSet<String> = std::collections::HashSet::new();
        for attr in attrs {
            if !attr.args.is_empty()
                && matches!(
                    attr.name.lexeme.as_str(),
                    "test" | "tests" | "scans" | "must_use" | "never_panics" | "total" | "value"
                )
            {
                self.error(AttributeTakesNoArguments {
                    src: self.src(),
                    at: attr.name.location.into(),
                    name: attr.name.lexeme.clone(),
                });
            }
            match attr.name.lexeme.as_str() {
                // `@grade(param, "1..1", …)` is the phase-one exact-use
                // annotation: explicit, local, and intentionally separate
                // from the lifecycle contract `@consumes`.
                // r[impl grade.phase1]
                "grade" => {
                    if seen_grade {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_grade = true;
                    let bad = |p: &mut Self, msg: &str, label: &str| {
                        p.error(Misdirection {
                            src: p.src(),
                            at: attr.name.location.into(),
                            msg: msg.to_string(),
                            label: label.to_string(),
                        });
                    };
                    let ItemKind::Function(f) = kind else {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                        continue;
                    };
                    if f.role == FnRole::Method {
                        bad(
                            self,
                            "`@grade` is implemented only for ordinary local functions",
                            "annotate the function item, not one `method` arm",
                        );
                        continue;
                    }
                    if attr.args.is_empty() || attr.args.len() % 2 != 0 {
                        bad(
                            self,
                            "`@grade` takes parameter/usage pairs",
                            "write `@grade(x, \"1..1\")`",
                        );
                        continue;
                    }
                    let valid_grade = |text: &str| {
                        let atom = |a: &str| a == "∞" || a.parse::<u64>().is_ok();
                        if atom(text) {
                            return true;
                        }
                        let Some((lo, hi)) = text.split_once("..") else {
                            return false;
                        };
                        if !atom(lo) || !atom(hi) {
                            return false;
                        }
                        match (lo.parse::<u64>(), hi.parse::<u64>()) {
                            (Ok(lo), Ok(hi)) => lo <= hi,
                            _ => true,
                        }
                    };
                    let mut seen_params = std::collections::HashSet::new();
                    for pair in attr.args.chunks_exact(2) {
                        let (param, grade) = (&pair[0], &pair[1]);
                        if !seen_params.insert(param) {
                            bad(
                                self,
                                "`@grade` annotates a parameter once",
                                "remove the duplicate parameter entry",
                            );
                            continue;
                        }
                        let names_match = f.parameters.iter().any(|b| {
                            b.left.as_ident().is_some_and(|i| {
                                i.lexeme
                                    .split_once('·')
                                    .map_or(i.lexeme.as_str(), |(plain, _)| plain)
                                    == param
                            })
                        });
                        if !names_match {
                            bad(
                                self,
                                "`@grade` names one of the function's own parameters",
                                "choose a parameter from this signature",
                            );
                        }
                        if !valid_grade(grade) {
                            bad(
                                self,
                                "a usage grade is a natural number, `∞`, or an interval `lo..hi`",
                                "write grades like `0`, `1..1`, `0..1`, or `0..∞`",
                            );
                        }
                    }
                }
                // `@consumes(param, …)` is a resource contract on a user
                // fn. The checker reads it from the hoisted signature; it is
                // not a reflection mark.
                // r[impl lina.consumes.user-fn]
                "consumes" => {
                    if seen_consumes {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_consumes = true;
                    let bad = |p: &mut Self, msg: &str, label: &str| {
                        p.error(Misdirection {
                            src: p.src(),
                            at: attr.name.location.into(),
                            msg: msg.to_string(),
                            label: label.to_string(),
                        });
                    };
                    let ItemKind::Function(f) = kind else {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                        continue;
                    };
                    if f.role == FnRole::Method {
                        bad(
                            self,
                            "`@consumes` belongs on the `multi fn` it dispatches through",
                            "annotate the generic, not one `method` arm",
                        );
                        continue;
                    }
                    if attr.args.is_empty() {
                        bad(
                            self,
                            "`@consumes` names the parameters a call consumes",
                            "write `@consumes(name)` with at least one parameter",
                        );
                        continue;
                    }
                    let mut seen_args = std::collections::HashSet::new();
                    for arg in &attr.args {
                        if !seen_args.insert(arg) {
                            bad(
                                self,
                                "`@consumes` names a parameter once",
                                "remove the duplicate name",
                            );
                            continue;
                        }
                        let names_match = f.parameters.iter().any(|b| {
                            b.left.as_ident().is_some_and(|i| {
                                i.lexeme
                                    .split_once('·')
                                    .map_or(i.lexeme.as_str(), |(plain, _)| plain)
                                    == arg
                            })
                        });
                        if !names_match {
                            bad(
                                self,
                                "`@consumes` names a parameter of this function",
                                "write `@consumes(param)` using a name from the signature",
                            );
                        }
                    }
                }
                // `@must_use` mirrors the native annotation: a bare call
                // statement discarding the result warns.
                // r[impl lina.consumes.user-must-use]
                "must_use" => {
                    if seen_must_use {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_must_use = true;
                    if !matches!(kind, ItemKind::Function(_)) {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                }
                // `@never_panics` / `@total` contract ladder tags unified with `needs { ... }`.
                // r[impl lina.contracts.ladder]
                "never_panics" => {
                    if seen_never_panics {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_never_panics = true;
                    if !matches!(kind, ItemKind::Function(_)) {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                }
                "total" => {
                    if seen_total {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_total = true;
                    if !matches!(kind, ItemKind::Function(_)) {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                }
                "value" => {
                    if !matches!(kind, ItemKind::Struct(_)) {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@value` only applies to `struct` declarations".into(),
                            label: "write `value struct Name { ... }` or `struct Name @value { ... }`".into(),
                        });
                    }
                }
                // r[impl lina.blood4.linear-types]
                "linear" => {
                    if !matches!(kind, ItemKind::Struct(_) | ItemKind::Enum(_)) {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@linear` only applies to `struct` or `enum` declarations".into(),
                            label: "write `linear struct Name { ... }` or `linear enum Name { ... }`".into(),
                        });
                    }
                }
                // r[impl lina.gleam4.opaque-types]
                "opaque" => {
                    if !matches!(kind, ItemKind::Struct(_) | ItemKind::Enum(_)) {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@opaque` only applies to `struct` or `enum` declarations".into(),
                            label: "write `opaque struct Name { ... }` or `opaque enum Name { ... }`".into(),
                        });
                    }
                }
                // r[impl lina.gleam4.external-targets]
                "external" => {
                    if !matches!(kind, ItemKind::Function(_)) {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    } else if let Err((msg, label)) = crate::gleam4::parse_external_attr(attr) {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg,
                            label,
                        });
                    }
                }
                "test" => {
                    if seen_test {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_test = true;
                    match kind {
                        ItemKind::Function(f) if allow_test => {
                            if f.is_method() {
                                self.error(TestOnMethod {
                                    src: self.src(),
                                    at: attr.name.location.into(),
                                });
                            }
                            if !f.parameters.is_empty() {
                                self.error(TestTakesParameters {
                                    src: self.src(),
                                    at: attr.name.location.into(),
                                });
                            }
                        }
                        ItemKind::Function(_) => self.error(TestOnMethod {
                            src: self.src(),
                            at: attr.name.location.into(),
                        }),
                        _ => self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        }),
                    }
                }
                "tests" => {
                    if seen_tests {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_tests = true;
                    match kind {
                        ItemKind::Tests(_) if allow_test => {}
                        ItemKind::Tests(_) => self.error(TestOnMethod {
                            src: self.src(),
                            at: attr.name.location.into(),
                        }),
                        _ => self.error(TestsNeedsList {
                            src: self.src(),
                            at: attr.name.location.into(),
                        }),
                    }
                }
                // `@skip_law(name, "why")` on a pact impl: that law is not
                // checked for this impl, and the reason says why
                // (r[impl lina.pact.law.skip])
                "skip_law" => {
                    let is_pact_impl = matches!(kind, ItemKind::Impl(i) if i.pact.is_some());
                    let reason_ok = attr.args.len() == 2 && !attr.args[1].trim().is_empty();
                    if !is_pact_impl || !reason_ok {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@skip_law` names one law of the impl's pact and says why".into(),
                            label: "write `@skip_law(commutative, \"why this impl breaks it\")` on a pact impl".into(),
                        });
                    }
                }
                // `@scans` — the fn walks its input collections on
                // purpose: the loop-call lint trusts calls to it and
                // looped calls inside it (`mimas.lint.loop-call`).
                "scans" => {
                    if !matches!(kind, ItemKind::Function(_)) {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                }
                // `@ts(...)` and `@svelte(...)` — target hints read by
                // `tsgen` when ejecting Lina to TypeScript or Svelte 5; no-ops
                // in the Lina VM so the same `.lina` source passes `check`
                // directly without a second dialect.
                "ts" | "svelte" => {}
                "tag" if matches!(kind, ItemKind::Struct(_)) => {
                    if seen_tag {
                        self.error(DuplicateAttribute {
                            src: self.src(), at: attr.name.location.into(), name: attr.name.lexeme.clone(),
                        });
                    }
                    if !attr.args.is_empty() {
                        self.error(AttributeTakesNoArguments {
                            src: self.src(), at: attr.name.location.into(), name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_tag = true;
                }
                "index" | "unique" | "foreign_key" if matches!(kind, ItemKind::Struct(_)) => {
                    let ItemKind::Struct(s) = kind else { unreachable!() };
                    let local = attr.args.first().map(String::as_str).unwrap_or("");
                    if !local.split(',').all(|n| s.fields.iter().any(|f| matches!(&f.name, FieldKey::Ident(i) if i.lexeme == n)))
                        || (attr.name.lexeme == "foreign_key" && (local.split(',').count() != attr.args[2].split(',').count()
                            || attr.args.get(3).is_some_and(|s| !matches!(s.as_str(), "cascade" | "restrict" | "set_null")))) {
                        self.error(Misdirection { src: self.src(), at: attr.name.location.into(),
                            msg: "invalid key declaration".into(), label: "check field names, arity and delete action".into() });
                    }
                }
                "card" if matches!(kind, ItemKind::Struct(_) | ItemKind::Impl(_)) && attr.args.len() <= 1 => {}
                "with" | "without" | "changed" | "added"
                    if matches!(kind, ItemKind::Function(_)) && attr.args.len() == 1 => {}
                // `@refines(ref_fn)` marks a function for differential
                // equivalence checking against a reference implementation.
                // r[impl lina.refines.law]
                "refines" => {
                    if !matches!(kind, ItemKind::Function(_)) {
                        self.error(AttributeNotOnFunction {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    } else if attr.args.len() != 1 || attr.args[0].trim().is_empty() {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@refines` takes exactly one reference function name".into(),
                            label: "write `@refines(ref_fn)`".into(),
                        });
                    }
                }
                "alias" => {
                    if !matches!(
                        kind,
                        ItemKind::Function(_)
                            | ItemKind::Const(_)
                            | ItemKind::Struct(_)
                            | ItemKind::Enum(_)
                            | ItemKind::Pact(_)
                    ) {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@alias` applies to declarations (`fn`, `const`, `struct`, `enum`, `pact`)".into(),
                            label: "move `@alias(\"...\")` onto a declaration".into(),
                        });
                    } else if attr.args.len() != 1 || attr.args[0].trim().is_empty() {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@alias` takes a single non-empty name string".into(),
                            label: "write `@alias(\"old_name\")`".into(),
                        });
                    } else {
                        let norm = crate::lex::normalize_vs16(&attr.args[0]).into_owned();
                        if !seen_aliases.insert(norm) {
                            self.error(DuplicateAttribute {
                                src: self.src(),
                                at: attr.name.location.into(),
                                name: attr.name.lexeme.clone(),
                            });
                        }
                    }
                }
                "glyph" => {
                    if seen_glyph {
                        self.error(DuplicateAttribute {
                            src: self.src(),
                            at: attr.name.location.into(),
                            name: attr.name.lexeme.clone(),
                        });
                    }
                    seen_glyph = true;
                    if !matches!(
                        kind,
                        ItemKind::Function(_)
                            | ItemKind::Const(_)
                            | ItemKind::Struct(_)
                            | ItemKind::Enum(_)
                            | ItemKind::Pact(_)
                    ) {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@glyph` applies to declarations (`fn`, `const`, `struct`, `enum`, `pact`)".into(),
                            label: "move `@glyph(\"...\")` onto a declaration".into(),
                        });
                    } else if attr.args.len() != 1 {
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: "`@glyph` takes exactly one symbol or emoji string".into(),
                            label: "write `@glyph(\"🏃\")`".into(),
                        });
                    } else if !crate::lex::is_glyph_spelling(&attr.args[0]) {
                        let suggested = attr.args[0].clone();
                        self.error(Misdirection {
                            src: self.src(),
                            at: attr.name.location.into(),
                            msg: format!(
                                "`@glyph(\"{suggested}\")` rejects plain ASCII word spellings"
                            ),
                            label: format!("use `@alias(\"{suggested}\")` for word spellings"),
                        });
                    }
                }
                // `needs { … }` in a fn signature tail lands here: its
                // names, for the solver's per-fn effect check
                // (r[impl lina.fx.fn-needs])
                "needs" if matches!(kind, ItemKind::Function(_)) => {}
                // A mark on a function or a method, for `fns!(name)` to
                // read. It is judged at the end of the source: a mark
                // nothing reads is an unknown attribute.
                _ if allow_test && matches!(kind, ItemKind::Function(_)) => {
                    self.pending_marks
                        .push((attr.name.lexeme.clone(), attr.name.location));
                }
                _ => self.error(UnknownAttribute {
                    src: self.src(),
                    at: attr.name.location.into(),
                    name: attr.name.lexeme.clone(),
                }),
            }
        }
    }

    /// `@tests [ expr, expr, ... ]` -- each expression is a check the inspector runs.
    fn tests_list(&mut self) -> Tests {
        self.expect(TokKind::LeftSquare);
        self.in_group(|p| {
            if p.at(TokKind::RightSquare) {
                p.error(TestsEmpty {
                    src: p.src(),
                    at: p.next_location().into(),
                });
            }
            let mut cases = vec![];
            loop {
                let inner = p.expr();
                let source = p.source_of(&inner);
                let name = unique_test_name(&mut p.check_names, source);
                let location = inner.location();
                cases.push(TestCase {
                    id: NodeId::new(),
                    name: Ident::new(name, location),
                    expr: inner,
                });
                if !p.eat(TokKind::Comma) {
                    p.expect(TokKind::RightSquare);
                    break;
                }
                if p.eat(TokKind::RightSquare) {
                    break;
                }
            }
            Tests::new(cases)
        })
    }

    /// One-token lookahead for the contextual `check` keyword. `check` opens a check
    /// when something follows *on the same line* — tokens that could instead continue
    /// `check` as an ordinary expression don't qualify: `check(x)` is a call,
    /// `check - 1` a subtraction, `check == y` an equality. A next-line token is
    /// never taken — `check` alone on a line is an identifier, so `check\n    f()`
    /// doesn't steal the following statement. (A same-line `:`/`{` also routes here;
    /// the retired list forms get a pointed error, not a silent parse.)
    // r[impl check.contextual]
    fn check_intro(&self) -> bool {
        let after = self.meta_at(1);
        if after.newline {
            return false;
        }
        match self.nth(1) {
            TokKind::Colon | TokKind::LeftBrace => true,
            TokKind::Ident(_)
            | TokKind::FString(_)
            | TokKind::TString(_)
            | TokKind::Tagged(..)
            | TokKind::TaggedTemplate(..)
            | TokKind::Bang
            | TokKind::NotWord
            | TokKind::Match
            | TokKind::If => true,
            // `check self.x >= 0` in a method body
            TokKind::SelfKeyword => true,
            // `check ∑ xs == 6` -- a prefix reduction opens one like a name does
            TokKind::Sum | TokKind::Prod | TokKind::Inf | TokKind::Sup => true,
            // `check ∫ zs == …`, `check ‖z‖ == 3`
            TokKind::StreamOp(_) | TokKind::Norm => true,
            TokKind::RightArrow | TokKind::LeftArrow | TokKind::UpArrow | TokKind::DownArrow
            | TokKind::CircledDot | TokKind::CircledTimes
            | TokKind::Rewind | TokKind::FastForward => true,
            // `check (a * b).same(c)`, `check [1 2] == xs`, `check -x < 0`:
            // a gap after the word opens a check, as it does before a name;
            // `check(x)` and `check[i]` touching the word stay a call and
            // an index
            TokKind::LeftParenthesis
            | TokKind::LeftSquare
            | TokKind::Minus => !after.glued,
            kind => Literal::try_from(kind).is_ok(),
        }
    }

    /// Inside a pact, `check` opens a law when an expression follows on the
    /// same line -- a closure (`check |x| …`), or anything else, which
    /// `pact_law` then explains.
    fn law_intro(&self) -> bool {
        !self.meta_at(1).newline
            && (matches!(self.nth(1), TokKind::Pipe | TokKind::DoublePipe)
                // `check associative |a, b, c| …`: a named law
                // (r[impl lina.pact.law.named])
                || (matches!(self.nth(1), TokKind::Ident(_))
                    && matches!(self.nth(2), TokKind::Pipe | TokKind::DoublePipe))
                || self.check_intro())
    }

    /// One-token lookahead for the contextual `needs` keyword: `needs {`
    /// at top level opens the page's effect-authority declaration. Inside
    /// a block `needs` stays an ordinary name — `needs {x}` applies it.
    fn needs_intro(&self) -> bool {
        self.depth == 0
            && matches!(self.nth(1), TokKind::LeftBrace)
            && !self.meta_at(1).newline
    }

    /// `needs { doc, net, … };` — the page's declared effect authority, the
    /// same names `granting {…}` writes (`Fx::named` validates). `needs {}`
    /// declares the page pure. The grades pass checks the page's inferred
    /// `Fx` against this set at solve and bounds `granting` clauses by it.
    // r[impl lina.fx.needs]
    fn needs_stmt(&mut self, start: usize) -> Stmt {
        self.advance(); // `needs`
        self.bump(TokKind::LeftBrace);
        let names = self.list(TokKind::RightBrace, TokKind::is_ident, Self::fx_path);
        for name in &names {
            if shared::Fx::named(&name.lexeme).is_none() && !pact_fx::is_pact_name(&name.lexeme) {
                self.error(Expected {
                    src: self.src(),
                    at: name.location.into(),
                    what: "an effect name (`doc`, `net`, `rng`, `yield`, `io`, `time`, `inference`, `any`, `unaudited`) or a pact (`Fs`)",
                });
            }
        }
        let stmt = self.new_stmt(Needs::new(names), start);
        self.end_stmt(stmt.location());
        stmt
    }

    /// One-token lookahead for the contextual `with` keyword: `with <name> =`
    /// on one line opens a scoped effect region (`with rng = 7 { … }`); a
    /// newline or any other shape (`with(x)`, `with = 4`, `with` alone) keeps
    /// `with` an ordinary expression.
    // r[impl lina.fx.with]
    fn with_intro(&self) -> bool {
        if self.meta_at(1).newline || !self.nth(1).is_ident() {
            return false;
        }
        // a pact may be a path: `with k::Clock = …`, `with std::io::Fs = …`
        let mut k = 2;
        while self.nth(k) == TokKind::DoubleColon && self.nth(k + 1).is_ident() {
            k += 2;
        }
        self.nth(k) == TokKind::Equal && !self.meta_at(k).newline
    }

    /// `with rng = <spec> { … }` — installs the spec's state on the `rng`
    /// fixture for the body's dynamic extent and restores the enclosing one
    /// after. Desugars at parse to ordinary calls, so no new syntax node
    /// reaches solve or codegen:
    ///
    /// ```lina
    /// { __fx_rng_push(<spec>); let __with_N = { … }; __fx_rng_pop(); __with_N }
    /// ```
    ///
    /// The `#[effects(rng)]` push/pop keep `rng` in the caller's inferred set —
    /// a handler channels the authority, it doesn't launder it. The fixture's
    /// scope stack restores across a hard fault, but an exit that skips the
    /// pop *without* unwinding a frame — `return`, `raise`, `?`, `break`,
    /// `continue` — is refused here: a scoped region a jump can escape
    /// silently isn't scoped.
    // r[impl lina.fx.with]
    fn with_expr(&mut self, start: usize) -> Expr {
        self.advance(); // `with`
        // `with Fs = MemFs::new(), Clock = FixedClock { t = 1700 } { … }`:
        // comma-separated bindings, the first outermost
        // (r[impl lina.fx.with-discharge])
        let mut binds: Vec<(Ident, Expr)> = vec![];
        loop {
            let name = self.fx_path();
            self.expect(TokKind::Equal);
            // like a loop head: `{` after the spec opens the body, never a literal
            let spec = self.with_juxta(Juxta::Off, |p| p.struct_literals(false, Self::expr));
            binds.push((name, spec));
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        if !self.at(TokKind::LeftBrace) {
            let shown = binds
                .last()
                .map_or(String::new(), |(n, _)| n.lexeme.clone());
            self.error_here(Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: format!("`with {shown} = <spec>` wants a `{{` body"),
                label: "the scoped region goes here".into(),
            });
            return self.poison_expr(start);
        }
        let pacts: Vec<String> = binds
            .iter()
            .filter(|(n, _)| pact_fx::is_pact_name(&n.lexeme))
            .map(|(n, _)| n.lexeme.clone())
            .collect();
        self.pact_fx_enter_with(pacts);
        let body = self.block();
        self.pact_fx_leave();
        let mut restores = false;
        for (name, _) in &binds {
            match shared::Fx::named(&name.lexeme) {
                Some(fx) if fx == shared::Fx::RNG || fx == shared::Fx::INFERENCE => restores = true,
                Some(_) => self.error(Misdirection {
                    src: self.src(),
                    at: name.location.into(),
                    msg: format!(
                        "`with` can't install `{}` yet — only `rng`, `inference` and pacts have scoped state",
                        name.lexeme
                    ),
                    label: "`with rng = …`, `with inference = …` or `with Fs = …` are the working spellings".into(),
                }),
                None if pact_fx::is_pact_name(&name.lexeme) => {}
                None => self.error(Misdirection {
                    src: self.src(),
                    at: name.location.into(),
                    msg: format!(
                        "`{}` isn't an effect — `with` installs `rng`, `inference`, or a pact handler (`Fs`)",
                        name.lexeme
                    ),
                    label: "the effect the `with` installs".into(),
                }),
            }
        }
        // a pact handler is a plain local, restored by scope on every exit:
        // only a pushed fixture state can be skipped by a jump
        if restores && let Some((at, exit)) = with_region_escape(&body) {
            self.error(Misdirection {
                src: self.src(),
                at: at.into(),
                msg: format!(
                    "`{exit}` can't leave a `with` region — the handler's restore would be skipped"
                ),
                label: format!("handle it inside, or restructure so the `{exit}` sits outside"),
            });
        }
        let mut out = body;
        for (name, spec) in binds.into_iter().rev() {
            out = if pact_fx::is_pact_name(&name.lexeme) {
                self.with_pact_desugar(&name, spec, out, start)
            } else {
                self.with_desugar(&name.lexeme, spec, out, start)
            };
        }
        out
    }

    /// `{ __fx_<fx>_push(spec); let __with_N = body; __fx_<fx>_pop(); __with_N }`
    /// — see [`Self::with_expr`].
    fn with_desugar(&mut self, fx: &str, spec: Expr, body: Expr, start: usize) -> Expr {
        self.with_id += 1;
        let temp = self.ident_at(format!("__with_{}", self.with_id), start);
        let call = |p: &Self, name: &str, args: Vec<Expr>| {
            p.new_expr(
                Call::new(
                    p.new_expr(p.ident_at(name.to_string(), start), start),
                    args.into_iter()
                        .map(|value| Argument { name: None, value })
                        .collect(),
                ),
                start,
            )
        };
        let push = self.new_stmt(
            StmtKind::Expr(call(self, &format!("__fx_{fx}_push"), vec![spec])),
            start,
        );
        let bind = self.synthetic_let(temp.clone(), body, start);
        let pop = self.new_stmt(
            StmtKind::Expr(call(self, &format!("__fx_{fx}_pop"), vec![])),
            start,
        );
        self.new_expr(
            Block {
                body: vec![push, bind, pop],
                yielded_expr: Some(self.new_expr(temp, start)),
            },
            start,
        )
    }

    /// One-token lookahead for the contextual `unit` keyword: `unit` opens
    /// a declaration when a plain name follows on the same line — `unit(x)`,
    /// `unit = 4`, `unit.foo`, and `unit` alone stay ordinary expressions.
    fn unit_intro(&self) -> bool {
        if self.meta_at(1).newline {
            return false;
        }
        matches!(self.nth(1), TokKind::Ident(_))
    }

    /// `unit tile;` claims a new base dimension; `unit league = 3mi;` a
    /// scale of known units. The pre-parse scan already registered the
    /// name so `18tile` could lex as a quantity — this reports bad specs
    /// and name collisions for real.
    fn unit_stmt(&mut self, start: usize) -> Stmt {
        let kw = self.advance(); // `unit`
        if self.depth > 0 {
            self.error(Misdirection {
                src: self.src(),
                at: Location::from(kw.location()).into(),
                msg: "`unit` decls are top-level only".into(),
                label: "declare units at the top of the file".into(),
            });
        }
        let name = self.require_ident();
        let name_loc: Location = name.location;
        if !valid_unit_name(&name.lexeme) {
            self.error(Misdirection {
                src: self.src(),
                at: name_loc.into(),
                msg: format!("`{}` can't be a unit", name.lexeme),
                label: "unit names are one word — letters, digits, `_`".into(),
            });
        }
        // `unit node: int;` -- an integer unit: `3node` is the int 3, and a
        // `node` never meets another unit (r[impl lina.unit.int-decl])
        let mut int = false;
        if self.at(TokKind::Colon) && !self.at_line_start() {
            self.advance();
            if matches!(self.peek(), TokKind::TyKw(lex::TyKw::Int)) {
                self.advance();
                int = true;
            } else {
                self.error_here(Misdirection {
                    src: self.src(),
                    at: self.next_location().into(),
                    msg: format!("`unit {}:` takes `int`", name.lexeme),
                    label: "a unit counts in floats unless it says `: int`, as in `unit node: int;`"
                        .into(),
                });
                // skip the bad kind so the decl still ends where it should
                if !self.at_line_start() && !self.at(TokKind::SemiColon) && !self.at(TokKind::Eof) {
                    self.advance();
                }
            }
        }
        let mut spec_text = None;
        if int && self.at(TokKind::Equal) && !self.at_line_start() {
            self.error_here(Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: format!("`unit {}: int` is a unit of its own", name.lexeme),
                label: "drop `= …`: a scaled unit takes its kind from the unit it scales".into(),
            });
            while !self.at_line_start() && !self.at(TokKind::SemiColon) && !self.at(TokKind::Eof) {
                self.advance();
            }
        } else if int {
            if let Err(msg) = shared::units::declare_int(&name.lexeme) {
                self.error(Misdirection {
                    src: self.src(),
                    at: name_loc.into(),
                    msg,
                    label: name.lexeme.clone(),
                });
            }
        } else if self.at(TokKind::Equal) && !self.at_line_start() {
            self.advance();
            let rhs_start = self.next_start();
            let mut rhs = vec![];
            while !self.at_line_start() && self.peek().is_unit_spec() {
                rhs.push(self.advance().kind());
            }
            spec_text = Some(
                self.src
                    .inner()
                    .get(rhs_start..self.cursor())
                    .unwrap_or_default()
                    .trim()
                    .to_string(),
            );
            match unit_spec(&rhs) {
                Some(spec) => {
                    if let Err(msg) = shared::units::declare(&name.lexeme, Some(spec)) {
                        self.error(Misdirection {
                            src: self.src(),
                            at: name_loc.into(),
                            msg,
                            label: name.lexeme.clone(),
                        });
                    }
                }
                None => self.error(Misdirection {
                    src: self.src(),
                    at: self.location(rhs_start).into(),
                    msg: format!(
                        "`{}` isn't a quantity",
                        spec_text.clone().unwrap_or_default()
                    ),
                    label: "a number and unit names — `3mi`, `1852 m/h`, `12`".into(),
                }),
            }
        } else if let Err(msg) = shared::units::declare(&name.lexeme, None) {
            self.error(Misdirection {
                src: self.src(),
                at: name_loc.into(),
                msg,
                label: name.lexeme.clone(),
            });
        }
        let stmt = self.new_stmt(Unit::new(name, spec_text, int), start);
        self.end_stmt(stmt.location());
        stmt
    }

    /// `axis NAME (NEG, POS);` -- an axis and its direction words, negative end
    /// first. The pre-parse scan already registered it so `recv 5usd` parses
    /// anywhere in the file; this reports a bad declaration for real.
    fn axis_stmt(&mut self, start: usize) -> Stmt {
        let kw = self.advance(); // `axis`
        if self.depth > 0 {
            self.error(Misdirection {
                src: self.src(),
                at: Location::from(kw.location()).into(),
                msg: "`axis` decls are top-level only".into(),
                label: "declare axes at the top of the file".into(),
            });
        }
        let name = self.require_ident();
        let name_loc: Location = name.location;
        let mut words = None;
        if self.eat(TokKind::LeftParenthesis) {
            let neg = self.direction_ident();
            self.expect(TokKind::Comma);
            let pos = self.direction_ident();
            self.expect(TokKind::RightParenthesis);
            words = Some((neg, pos));
        } else {
            self.error_here(Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: format!("`axis {}` needs its two directions", name.lexeme),
                label: "write `(negative, positive)` here, as in `axis y (up, down)`".into(),
            });
        }
        let spec = words.as_ref().map(|(n, p)| format!("({}, {})", n.lexeme, p.lexeme));
        if let Some((neg, pos)) = &words
            && let Err(msg) = shared::units::declare_axis(&name.lexeme, &neg.lexeme, &pos.lexeme)
        {
            self.error(Misdirection {
                src: self.src(),
                at: name_loc.into(),
                msg,
                label: name.lexeme.clone(),
            });
        }
        let stmt = self.new_stmt(Unit::new(name, spec, false), start);
        self.end_stmt(stmt.location());
        stmt
    }

    /// A `check` is one line: `check <expr>` — `check f(2) == 3` — becoming one
    /// [TestCase] in a [Tests] item, so `Vm::run_tests` sees it exactly like a
    /// `@tests` entry. `,`/`;` chain more checks on the same line. The
    /// expression may be a block: `check { let a = 2; a * 3 } == 6`.
    fn check_block(&mut self) -> Tests {
        self.advance();
        let mut cases = vec![self.check_case()];
        // `,`/`;` chain more checks on the same line.
        while self.eat(TokKind::Comma) || self.eat(TokKind::SemiColon) {
            if !self.check_chains() {
                break;
            }
            cases.push(self.check_case());
        }
        Tests { cases, top_check: true }
    }

    // r[impl check.block]
    /// `check <expr>` inside a block (a `fn` body, a loop, an `if`, a
    /// `@test` fn): an assertion that runs where it stands, with the
    /// block's locals in scope. A failure records itself (`__check_miss`)
    /// and the run goes on. Each check also gets an entry in the run's
    /// check list under its source text, as a top-level check does, whose
    /// body reads the record back (`__check_verdict`); the entry rides
    /// out to the top level through `pending`, after the statement that
    /// holds the block.
    fn block_check(&mut self, start: usize) -> Stmt {
        self.advance();
        let within = self.fn_names.last().cloned().unwrap_or_default();
        let mut body = vec![];
        let mut entries = vec![];
        loop {
            let expr =
                if self.at(TokKind::LeftBrace) { self.null_coalecence() } else { self.expr() };
            let source = self.source_of(&expr);
            let name = unique_test_name(&mut self.check_names, source);
            let location = expr.location();
            let at = expr.span().start();
            self.soft_check = Some((name.clone(), within.clone()));
            let asserted = self.rewrite_assert(at, expr);
            self.soft_check = None;
            // r[impl check.block.unreached] the run reached this check
            let hit = self.internal_call("__check_hit", vec![self.str_lit(&name, at)], at);
            // A child with run_checks=false must skip the expression
            // itself, including any side effects of its operands.
            let assertion = self.new_stmt(StmtKind::Expr(asserted), at);
            let guarded = self.assert_if_block(at, vec![], hit, vec![assertion]);
            body.push(self.new_stmt(StmtKind::Expr(guarded), at));
            let verdict = self.internal_call("__check_verdict", vec![self.str_lit(&name, at)], at);
            let entry = self.new_expr(
                Block {
                    body: vec![],
                    yielded_expr: Some(verdict),
                },
                at,
            );
            entries.push(TestCase {
                id: NodeId::new(),
                name: Ident::new(name, location),
                expr: entry,
            });
            // in a block `;` ends the statement, as after any other: only
            // `,` chains another check
            if !self.eat(TokKind::Comma) || !self.check_chains() {
                break;
            }
        }
        let item = Item::new(Tests::new(entries).into(), self.location(start), false);
        let entry = self.new_stmt(item, start);
        self.pending.push(entry);
        self.end_stmt(self.location(start));
        let block = self.new_expr(
            Block {
                body,
                yielded_expr: None,
            },
            start,
        );
        self.new_stmt(StmtKind::Expr(block), start)
    }

    /// A call of a compiler-internal native by name (`__check_miss`).
    fn internal_call(&self, name: &str, args: Vec<Expr>, start: usize) -> Expr {
        self.new_expr(
            Call::new(
                self.new_expr(self.ident_at(name, start), start),
                args.into_iter().map(|value| Argument { name: None, value }).collect(),
            ),
            start,
        )
    }

    /// A string literal the compiler wrote, at `start`.
    fn str_lit(&self, text: &str, start: usize) -> Expr {
        self.new_expr(Literal::String(text.to_string()), start)
    }

    /// One check: the `expr`, wrapped in `assert`'s operand-reporting rewrite.
    fn check_case(&mut self) -> TestCase {
        // a check is always an expression: a block that opens it can take
        // an operator after it (`check { let a = 2; a * 3 } == 6`), where a
        // statement-start block ends the expression
        let expr = if self.at(TokKind::LeftBrace) { self.null_coalecence() } else { self.expr() };
        let source = self.source_of(&expr);
        let name = unique_test_name(&mut self.check_names, source);
        let location = expr.location();
        // `check` gets `assert`'s operand rewrite: a failed `check x == 40`
        // panics "assertion failed: 39 == 40" -- the got value, not just
        // the check's expected text.
        let start = expr.span().start();
        let asserted = self.rewrite_assert(start, expr);
        let body = self.new_expr(
            Block {
                body: vec![self.new_stmt(StmtKind::Expr(asserted), start)],
                yielded_expr: Some(self.new_expr(Literal::True, start)),
            },
            start,
        );
        TestCase {
            id: NodeId::new(),
            name: Ident::new(name, location),
            expr: body,
        }
    }

    /// Whether a `,`/`;` on a `check` line chains another check — the next token
    /// must sit on the same line and be able to open one.
    fn check_chains(&mut self) -> bool {
        if self.at(TokKind::Eof) {
            return false;
        }
        !self.at_line_start() && self.peek().starts_expr()
    }

    /// The source text an expr was parsed from, for a check's display name.
    fn source_of(&self, expr: &Expr) -> String {
        let span = expr.span();
        self.src
            .inner()
            .get(span.start()..span.end())
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map_or_else(|| expr.to_string(), str::to_string)
    }

    fn use_decl(&mut self) -> Option<Use> {
        self.bump(TokKind::Use);

        // detailed error, mostly as a humorous nod to rustc
        if self.at(TokKind::Star) {
            self.reject(UseAllModules {
                src: self.src(),
                at: self.next_location().into(),
            });
            return None;
        }

        // `use "page-name";`, `use "./mod"::Item;`, `use "./mod"::{A, B as C};`,
        // `use "./Comp.svelte" as Comp;`, `use "./mod"::* as ns;`
        if let TokKind::String(lit) = self.peek() {
            self.advance();
            // r[impl lina.use.page]
            let name = lit.trim_matches('"').to_string();
            let imports = if self.eat(TokKind::DoubleColon) {
                match self.peek() {
                    TokKind::LeftBrace => {
                        self.bump(TokKind::LeftBrace);
                        let mut items = Vec::new();
                        while !self.at(TokKind::RightBrace) && !self.at(TokKind::Eof) {
                            let orig = self.require_ident();
                            let alias = if self.peek() == TokKind::Ident("as") {
                                self.advance();
                                Some(self.require_ident())
                            } else {
                                None
                            };
                            items.push((orig, alias));
                            if !self.eat(TokKind::Comma) {
                                break;
                            }
                        }
                        self.expect(TokKind::RightBrace);
                        Some(HostImports::Named(items))
                    }
                    TokKind::Star => {
                        self.bump(TokKind::Star);
                        if self.peek() == TokKind::Ident("as") {
                            self.advance();
                        } else {
                            self.expected("`as <name>`");
                        }
                        Some(HostImports::Namespace(self.require_ident()))
                    }
                    TokKind::Ident(_) => {
                        let orig = self.require_ident();
                        let alias = if !self.at_line_start() && self.peek() == TokKind::Ident("as") {
                            self.advance();
                            Some(self.require_ident())
                        } else {
                            None
                        };
                        Some(HostImports::Named(vec![(orig, alias)]))
                    }
                    _ => {
                        self.expected("import name, `{ ... }`, or `* as name`");
                        None
                    }
                }
            } else if !self.at_line_start() && self.peek() == TokKind::Ident("as") {
                self.advance();
                Some(HostImports::Default(self.require_ident()))
            } else {
                None
            };
            // r[impl lina.use.page.granting]
            let grants = self.granting_clause();
            return Some(Use::Host(HostUse { name, grants, embed: false, imports }));
        }

        let mut path = vec![self.require_ident()];
        while self.eat(TokKind::DoubleColon) {
            match self.peek() {
                TokKind::Ident(_) => path.push(self.require_ident()),
                TokKind::Star => {
                    self.bump(TokKind::Star);
                    return Some(Use::All(path));
                }
                TokKind::LeftBrace => {
                    self.bump(TokKind::LeftBrace);
                    let items =
                        self.list(TokKind::RightBrace, TokKind::is_ident, Self::require_ident);
                    return Some(Use::Multi(path, items));
                }
                _ => {
                    self.expected("import");
                    return None;
                }
            }
        }
        // the path ran out, so its last segment is the import
        let item = path.pop()?;
        Some(Use::Singular(path, item))
    }

    /// Whether the next tokens open an `embed "page"` line: the word
    /// `embed` with a quoted name right after it on the same line.
    fn embed_intro(&self) -> bool {
        self.peek() == TokKind::Ident("embed")
            && matches!(self.nth(1), TokKind::String(_))
            && !self.meta_at(1).newline
    }

    /// `embed "page-name" [granting { … }];` -- a host include of the
    /// page's whole content at this spot (`mimas.use.page.embed`). The
    /// name and the clause read as a `use` line's do.
    // r[impl lina.use.page.embed]
    fn embed_decl(&mut self) -> Use {
        self.advance(); // `embed`
        let TokKind::String(lit) = self.peek() else {
            unreachable!("embed_intro saw a quoted name")
        };
        self.advance();
        let name = lit.trim_matches('"').to_string();
        // r[impl include.embed.grant] the clause rides the same
        // `HostUse` a `use` line makes, so the grant check bounds the
        // embedded page's region as it bounds an import's
        let grants = self.granting_clause();
        Use::Host(HostUse { name, grants, embed: true, imports: None })
    }

    /// The `granting { doc, net, … }` clause a host `use` may carry on
    /// the same line — `None` when no spaced `granting` word follows the
    /// quoted name. `granting {}` grants nothing: it asserts the
    /// include is pure.
    // r[impl lina.use.page.granting]
    fn granting_clause(&mut self) -> Option<Vec<Ident>> {
        if self.at_line_start() || self.glued() {
            return None;
        }
        let TokKind::Ident(word) = self.peek() else {
            return None;
        };
        if word != "granting" {
            return None;
        }
        self.advance();
        if !self.at(TokKind::LeftBrace) {
            self.expected("a `{ … }` grant set");
            return Some(vec![]);
        }
        self.bump(TokKind::LeftBrace);
        let grants = self.list(TokKind::RightBrace, TokKind::is_ident, Self::fx_path);
        // r[impl lina.fx.grant-pact] a pact name grants its handler
        for grant in &grants {
            if shared::Fx::named(&grant.lexeme).is_none() && !pact_fx::is_pact_name(&grant.lexeme) {
                self.error(Expected {
                    src: self.src(),
                    at: grant.location.into(),
                    what: "an effect name (`doc`, `net`, `rng`, `yield`, `io`, `time`, `inference`, `any`, `unaudited`) or a pact (`Clock`)",
                });
            }
        }
        Some(grants)
    }

    fn module_stmt(&mut self) -> Stmt {
        let start = self.next_start();
        self.bump(TokKind::Module);

        // We either are given an ident or an @, which maps to the file name. The lexer's name
        // can be a full path (that's what diagnostics render), so take the stem here.
        let module = if self.eat(TokKind::At) {
            let stem = std::path::Path::new(&self.file_name)
                .file_stem()
                .and_then(|s| s.to_str())
                .unwrap_or(&self.file_name)
                .to_string();
            Module::new(Ident::new(stem, self.location(start)))
        } else {
            // `module a::b;` -- nested path, flattened into one `::`-joined name (the solver
            // splits it back out through ensure_module_path)
            let mut ident = self.require_ident();
            while self.eat(TokKind::DoubleColon) {
                let segment = self.require_ident();
                ident.lexeme = format!("{}::{}", ident.lexeme, segment.lexeme);
            }
            ident.location = self.location(start);
            Module::new(ident)
        };

        let stmt = self.new_stmt(module, start);
        self.end_stmt(stmt.location());
        stmt
    }

    fn let_stmt(&mut self) -> Stmt {
        let start = self.next_start();
        self.bump(TokKind::Let);
        // `let mut x = ...` -- a Rust habit. Every `let` is already reassignable, so teach
        // that and recover as if `mut` weren't there. (`let mut = 1` still binds `mut`.)
        if matches!(self.peek(), TokKind::Ident("mut")) && self.nth(1).starts_pattern() {
            self.error(Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: "mimas has no `mut` -- every `let` binding is reassignable".into(),
                label: "drop `mut`: write `let x = ...`".into(),
            });
            self.advance();
        }
        let left = self.pattern();
        let annotation = self.eat(TokKind::Colon).then(|| self.annotation());
        self.expect(TokKind::Equal);
        let right = self.expr();
        let else_branch = self.eat(TokKind::Else).then(|| self.expr());
        let stmt = self.new_stmt(
            Let {
                left,
                annotation,
                right,
                else_branch,
            },
            start,
        );
        self.end_stmt(stmt.location());
        stmt
    }

    fn const_decl(&mut self, attrs: &mut Vec<Attribute>) -> Const {
        self.bump(TokKind::Const);
        let left = self.pattern();
        let annotation = self.eat(TokKind::Colon).then(|| self.annotation());
        attrs.extend(self.tags());
        self.expect(TokKind::Equal);
        let right = self.expr();
        Const {
            left,
            annotation,
            right,
        }
    }

    /// Parses one expression. Anything that fails to parse comes back as [Poison], with its
    /// error in [Self::errors]. See [Self::into_ast] for what that means for the caller.
    pub fn expr(&mut self) -> Expr {
        let mut expr = self.block_body();
        expr = self.chain_after_block(expr);
        // `a..b` / `a..=b` is a range value wherever an expression goes; a
        // slice's brackets read their own `..` (r[impl lina.range.value])
        if self.range_values
            && (self.at(TokKind::DoubleDot) || self.at(TokKind::DoubleDotEqual))
            && self.infix_binds()
            && self.nth(1).starts_expr()
        {
            let inclusive = self.at(TokKind::DoubleDotEqual);
            self.advance();
            let start = expr.span().start();
            let end = self.block_body();
            let end = self.chain_after_block(end);
            expr = self.new_expr(Range::new(expr, end, inclusive), start);
        }
        self.parse_pipeline(expr)
    }

    /// The expression dispatch without chaining a trailing block. Control-flow *bodies* parse
    /// through here so postfix after the body (`if c {...} else {...}.foo()`) attaches to the whole
    /// construct, not the inner block; `expr` wraps this with `chain_after_block`.
    fn block_body(&mut self) -> Expr {
        fn inner(parser: &mut Parser) -> Expr {
            match parser.peek() {
                TokKind::Pipe | TokKind::DoublePipe => parser.closure(),
                TokKind::Loop => parser.loop_expr(),
                TokKind::While => parser.while_expr(),
                TokKind::For => parser.for_in(),
                TokKind::If => parser.if_expr(),
                TokKind::Match => parser.match_expr(),
                TokKind::Try => parser.try_expr(),
                TokKind::LeftBrace if parser.record_start() => parser.record_literal(),
                TokKind::LeftBrace if parser.keyed_dict_start() => parser.keyed_dict_literal(),
                TokKind::LeftBrace => parser.block(),
                TokKind::Return => parser.return_expr(),
                TokKind::Raise => parser.raise_expr(),
                TokKind::Break => parser.break_stmt(),
                TokKind::Collect => parser.collect(),
                TokKind::Continue => parser.continue_expr(),

                // No keyword expressions found, so start recursive descent
                _ => parser.null_coalecence(),
            }
        }
        let start = self.next_start();
        if !self.peek().starts_expr() {
            self.expected("expression");
            return self.poison_expr(start);
        }
        self.nested(inner)
            .unwrap_or_else(|| self.poison_expr(start))
    }

    /// An optional `<T, U>` type parameter list after a declaration name. The `<` is
    /// unambiguous here: nothing else can follow the name in decl position.
    /// Each param may carry pact bounds: `<T: Draw, U: Draw + Vary>`.
    fn type_params(&mut self) -> Vec<TypeParam> {
        if !self.eat(TokKind::Less) {
            return vec![];
        }
        self.list(TokKind::Greater, TokKind::is_ident, |p| {
            let name = p.require_ident();
            let arity = if p.eat(TokKind::Less) {
                let slots = p.list(
                    TokKind::Greater,
                    |k| matches!(k, TokKind::Ident("_")),
                    |p| p.require_ident(),
                );
                slots.len()
            } else {
                0
            };
            let mut bounds = vec![];
            if p.eat(TokKind::Colon) {
                bounds.push(p.bound());
                while p.eat(TokKind::Plus) {
                    bounds.push(p.bound());
                }
            }
            TypeParam::with_arity(name, arity, bounds)
        })
    }

    /// One pact bound: `Draw`, `Mul<float>`, `Add<Out = T>`, `Add<int, Out = int>`.
    /// Inside the `<>`, `Name = T` pins an associated type and anything else is
    /// an argument for the pact's next type parameter (r[impl lina.pact.params]
    /// r[impl lina.pact.assoc-bound]).
    fn bound(&mut self) -> Bound {
        // a pact of a module: `T: k::Clock`, `T: std::io::Fs`. The name keeps
        // its `::` segments in one lexeme; the solver resolves the path.
        let mut name = self.require_ident();
        while self.at(TokKind::DoubleColon) && self.nth(1).is_ident() {
            self.advance();
            let part = self.require_ident();
            name.lexeme.push_str("::");
            name.lexeme.push_str(&part.lexeme);
            name.location.span.end = part.location.span.end;
        }
        let mut bound = Bound::from(name);
        if self.eat(TokKind::Less) {
            let items = self.list(TokKind::Greater, TokKind::starts_annotation, |p| {
                if matches!(p.peek(), TokKind::Ident(_)) && p.nth(1) == TokKind::Equal {
                    let n = p.require_ident();
                    p.bump(TokKind::Equal);
                    Err((n, p.annotation()))
                } else {
                    Ok(p.annotation())
                }
            });
            for item in items {
                match item {
                    Ok(a) => bound.args.push(a),
                    Err(pin) => bound.assoc.push(pin),
                }
            }
        }
        bound
    }

    /// The span covering a `<...>` list already parsed, for rejecting it in positions that
    /// don't take generics.
    /// `impl Box<T>`: the error says to write `impl Box` (r[impl lina.impl.bare-name]).
    fn reject_impl_params(&mut self, name: &Ident, params: &[TypeParam]) {
        if let (Some(first), Some(last)) = (params.first(), params.last()) {
            self.error(ImplTypeParams {
                src: self.src(),
                at: first.location.span.until(last.location.span).into(),
                name: name.lexeme.clone(),
                params: params.iter().map(|p| p.name.lexeme.as_str()).collect::<Vec<_>>().join(", "),
            });
        }
    }

    // r[impl lina.struct.alias]
    /// `struct V {…}` — and its `class`/`record` spellings, which
    /// [Parser::struct_alias_intro] dispatched on. `struct_decl` eats
    /// whichever word opened it.
    fn struct_decl(&mut self, attrs: &mut Vec<Attribute>) -> Struct {
        let start = self.next_start();
        self.advance();
        let name = self.require_ident();
        let type_params = self.type_params();
        attrs.extend(self.tags());
        let outer_defaults = std::mem::take(&mut self.field_defaults);
        let mut items = vec![];
        let mut fields = if self.eat(TokKind::SemiColon) {
            vec![]
        } else if self.eat(TokKind::LeftParenthesis) {
            let mut index = 0;
            let fields = self.list(
                TokKind::RightParenthesis,
                |kind| kind == TokKind::Pub || kind.starts_annotation(),
                |p| {
                    let start = p.next_start();
                    let public = p.eat(TokKind::Pub);
                    let annotation = p.annotation();
                    index += 1;
                    StructField {
                        attrs: Default::default(),
                        name: FieldKey::Int(index - 1),
                        annotation,
                        public,
                        location: p.location(start),
                        wheres: vec![],
                    }
                },
            );
            // `struct V(int) { fn … }` — a brace after positional fields
            // holds members only; a `name: type` there is misdirection.
            if self.at(TokKind::LeftBrace) {
                let (named, members) = self.struct_members();
                if let Some(field) = named.first() {
                    self.error(Misdirection {
                        src: self.src(),
                        at: field.location.into(),
                        msg: "a positional struct's fields go in the parens".into(),
                        label: "the `{…}` after `(…)` holds methods".into(),
                    });
                }
                items = members;
            }
            fields
        } else if self.at(TokKind::LeftBrace) {
            let (fields, members) = self.struct_members();
            items = members;
            fields
        } else {
            self.expect(TokKind::LeftBrace);
            vec![]
        };
        if attrs.iter().any(|a| a.name.lexeme == "tag") {
            for field in &mut fields {
                field.attrs.struct_tag = true;
            }
        }
        // r[impl lina.struct.field-default]
        // Each field default becomes a function for literals that omit it.
        let defaults = std::mem::replace(&mut self.field_defaults, outer_defaults);
        self.emit_field_defaults(&name.lexeme, defaults);
        // r[impl lina.struct.members]
        // members in the braces attach the way an `impl` would: the decl
        // stays a shape, and its items land as a synthesized `impl V {…}`
        // after it — the same desugar an enum's glyph impl takes. A nested
        // decl can't (its `impl` would drop to the top level where the name
        // isn't declared), so it reports instead.
        if !items.is_empty() {
            if self.depth == 1 {
                let at = self.location(start);
                let imp = Impl::new(
                    Ident::new(name.lexeme.clone(), name.location),
                    None,
                    None,
                    items,
                );
                self.record_impl_members(&imp);
                self.pending
                    .push(self.new_stmt(Item::new(imp.into(), at, false), start));
            } else {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(start).into(),
                    msg: "a nested struct's methods go in an `impl`".into(),
                    label: "move the members to `impl Name { … }`".into(),
                });
            }
        }
        Struct {
            name,
            type_params,
            fields,
        }
    }

    /// A `{…}` body on a `struct`: `name: type` fields and `fn`/`const`/
    /// `subscript` members interleaved — the members attach through the
    /// `impl` the caller synthesizes. Fields keep their `,` separation; a
    /// member ends itself the way it does in an `impl` block, and a `,`
    /// after it is tolerated.
    // r[impl lina.struct.members]
    fn struct_members(&mut self) -> (Vec<StructField>, Vec<Item>) {
        let mut fields = vec![];
        let mut items = vec![];
        if !self.expect(TokKind::LeftBrace) {
            return (fields, items);
        }
        while !self.eat(TokKind::RightBrace) {
            let at = self.next;
            let kind = if self.at(TokKind::Pub) {
                self.nth(1)
            } else {
                self.peek()
            };
            let is_field = if self.at(TokKind::Pub) {
                self.nth(2) == TokKind::Colon
            } else {
                self.nth(1) == TokKind::Colon
            };
            match kind {
                _ if is_field => {
                    fields.push(self.named_field());
                    if !self.eat(TokKind::Comma) && !self.at(TokKind::RightBrace) && !self.at_line_start() {
                        self.expect(TokKind::Comma);
                    }
                }
                TokKind::Ident("async")
                    if (self.at(TokKind::Pub) && self.nth(2) == TokKind::Fn)
                        || (!self.at(TokKind::Pub) && self.nth(1) == TokKind::Fn) =>
                {
                    let item = self.item();
                    self.end_item(&item);
                    items.push(item);
                }
                k if matches!(k, TokKind::Const | TokKind::Fn)
                    || (k == TokKind::At && self.nth(1) == TokKind::Ident("tests")) => {
                    let item = self.item();
                    for attr in item.attrs() {
                        // r[impl check.test.impl] `@test` may sit on a
                        // self-less member — `validate_attrs` already judged
                        // it — but a `@tests` list is not an impl member
                        // at all.
                        if matches!(attr.name.lexeme.as_str(), "tests") {
                            self.error(TestOnMethod {
                                src: self.src(),
                                at: attr.name.location.into(),
                            });
                        }
                    }
                    self.end_item(&item);
                    items.push(item);
                }
                TokKind::Ident("subscript") if !self.subscript_is_field() => {
                    let public = self.eat(TokKind::Pub);
                    if self.accessor_intro() {
                        items.extend(self.accessor_items(true, public));
                    } else {
                        items.push(self.member_generator_item(public));
                    }
                }
                TokKind::Eof => {
                    self.expect(TokKind::RightBrace);
                    break;
                }
                _ => {
                    fields.push(self.named_field());
                    if !self.eat(TokKind::Comma) && !self.at(TokKind::RightBrace) && !self.at_line_start() {
                        self.expect(TokKind::Comma);
                    }
                }
            }
            self.eat(TokKind::Comma);
            // a member that consumed nothing can't loop forever
            if self.next == at {
                self.error(self.unexpected_token());
                self.advance();
            }
        }
        (fields, items)
    }

    /// `subscript: T` in a struct body is a field named `subscript`, not
    /// an accessor — `subscript name(…)` and the `{get,set}` form stay
    /// members.
    fn subscript_is_field(&self) -> bool {
        if self.at(TokKind::Pub) {
            self.nth(2) == TokKind::Colon
        } else {
            self.nth(1) == TokKind::Colon
        }
    }

    /// `props { name: Type, count: int = 3, msg?: str }` — component props
    /// declaration, lowering to `struct Props @svelte(props) { ... }` with
    /// automatic `@ts(optional, field)` for `field?: T` and `__dflt_Props_*`
    /// for `= default`.
    fn props_item(&mut self, start: usize) -> Item {
        let kw_loc = self.next_location();
        self.advance(); // `props`
        let outer_defaults = std::mem::take(&mut self.field_defaults);
        let mut fields = vec![];
        let mut attrs = vec![Attribute {
            name: Ident::new("svelte", kw_loc),
            args: vec!["props".to_string()],
        }];
        if self.expect(TokKind::LeftBrace) {
            while !self.eat(TokKind::RightBrace) && !self.at(TokKind::Eof) {
                let f_start = self.next_start();
                let public = self.eat(TokKind::Pub);
                let name = self.require_field_name();
                let is_opt = self.eat(TokKind::Hook);
                self.expect(TokKind::Colon);
                let annotation = self.annotation();
                if self.eat(TokKind::Equal) {
                    let value = self.expr();
                    self.field_defaults
                        .push((name.lexeme.clone(), annotation.clone(), value, f_start));
                }
                if is_opt {
                    attrs.push(Attribute {
                        name: Ident::new("ts", name.location),
                        args: vec!["optional".to_string(), name.lexeme.clone()],
                    });
                }
                fields.push(StructField {
                    attrs: Default::default(),
                    name: FieldKey::Ident(name),
                    annotation,
                    public,
                    location: self.location(f_start),
                    wheres: vec![],
                });
                if !self.eat(TokKind::Comma) && !self.at(TokKind::RightBrace) {
                    self.expect(TokKind::Comma);
                }
            }
        }
        let defaults = std::mem::replace(&mut self.field_defaults, outer_defaults);
        self.emit_field_defaults("Props", defaults);
        let st = Struct {
            name: Ident::new("Props", kw_loc),
            type_params: vec![],
            fields,
        };
        Item::new(st.into(), self.location(start), false).with_attrs(attrs)
    }

    /// A `name: Type` field, `pub` or not. Contextual keywords are accepted
    /// as field names before `:` (`type: str`, `match: bool`).
    fn named_field(&mut self) -> StructField {
        let start = self.next_start();
        let mut default = None;
        let public = self.eat(TokKind::Pub);
        let name = self.require_field_name();
        self.expect(TokKind::Colon);
        let type_start = self.next;
        let annotation = self.annotation();
        // Type-level field refinement: `port: int where 1 <= it <= 65535`
        // r[impl lina.blood3.refinements]
        let wheres = self.refinement_clause(false);
        let mut reference = None;
        // `x: int = 0` -- a default a literal may leave the field to
        // r[impl lina.struct.field-default]
        if self.eat(TokKind::Equal) {
            let value = self.expr();
            // Reflect constants without evaluating the generated default function.
            default = match value.kind() {
                ExprKind::Literal(Literal::Int(i)) => Some(FieldLiteral::Int(*i)),
                ExprKind::Literal(Literal::Float(x)) => Some(FieldLiteral::Float(*x)),
                ExprKind::Literal(Literal::String(s)) => Some(FieldLiteral::Text(s.clone())),
                ExprKind::Literal(Literal::True) => Some(FieldLiteral::Bool(true)),
                ExprKind::Literal(Literal::False) => Some(FieldLiteral::Bool(false)),
                ExprKind::Unary(u) if matches!(u.op, UnaryOp::Negative) => match u.right.kind() {
                    ExprKind::Literal(Literal::Int(i)) => i.checked_neg().map(FieldLiteral::Int),
                    ExprKind::Literal(Literal::Float(x)) => Some(FieldLiteral::Float(-x)),
                    _ => None,
                },
                _ => None,
            };
            self.field_defaults
                .push((name.lexeme.clone(), annotation.clone(), value, start));
        }
        let (mut attrs, checked) = self.field_attrs();
        if let Some(table) = annotation.to_string().trim_end_matches('?').strip_prefix("Ref<").and_then(|s| s.strip_suffix('>')) {
            reference = Some((table.to_owned(), self.ref_keys.remove(&(type_start + 1)).unwrap_or_default()));
        }
        attrs.references = reference;
        attrs.default = default;
        if !wheres.is_empty() {
            attrs.refinement = wheres
                .iter()
                .map(|w| w.to_string())
                .collect::<Vec<_>>()
                .join(" && ");
        }
        self.validate_field_attrs(&attrs, checked.as_deref(), &name, &annotation);
        StructField {
            attrs,
            name: FieldKey::Ident(name),
            annotation,
            public,
            location: self.location(start),
            wheres,
        }
    }

    fn pact_decl(&mut self) -> Pact {
        self.bump(TokKind::Pact);
        let pact_name = self.require_ident();
        // `pact Add<Rhs = Self>`: the pact's own type parameters, each with an
        // optional default that may name `Self` or an earlier parameter
        // (r[impl lina.pact.params]).
        // `pact Functor<_>` / `pact Bifunctor<_, _>`: a higher-kinded pact whose
        // `Self` is a type constructor of arity N (`Self<A>`).
        let mut params = vec![];
        let mut self_arity = 0;
        if self.eat(TokKind::Less) {
            if matches!(self.peek(), TokKind::Ident("_")) {
                let slots = self.list(
                    TokKind::Greater,
                    |k| matches!(k, TokKind::Ident("_")),
                    |p| p.require_ident(),
                );
                self_arity = slots.len();
            } else {
                params = self.list(TokKind::Greater, TokKind::is_ident, |p| {
                    let name = p.require_ident();
                    let default = p.eat(TokKind::Equal).then(|| p.annotation());
                    (name, default)
                });
            }
        }
        // `pact A: B + C` -- A requires B and C: every implementer of A must
        // also implement them, and their members are reachable through an
        // `A` bound. Same `+` spelling as a param bound.
        // r[impl lina.pact.requires]
        let mut requires = vec![];
        if self.eat(TokKind::Colon) {
            requires.push(self.bound());
            while self.eat(TokKind::Plus) {
                requires.push(self.bound());
            }
        }
        let mut items = vec![];
        let mut laws = vec![];
        if !self.expect(TokKind::LeftBrace) {
            let mut pact = Pact::new(pact_name, requires, items);
            pact.params = params;
            pact.self_arity = self_arity;
            return pact;
        }
        while !self.eat(TokKind::RightBrace) {
            let start = self.next_start();
            match self.peek() {
                TokKind::Pub => self.reject(InvalidPubMarker {
                    src: self.src(),
                    at: self.next_location().into(),
                }),
                TokKind::Const => {
                    self.bump(TokKind::Const);
                    let name = self.require_ident();
                    let annotation = if self.eat(TokKind::Colon) {
                        self.annotation()
                    } else {
                        self.error(PactConstAnnotationRequired {
                            src: self.src(),
                            at: self.next_location().into(),
                        });
                        Annotation::Poison(Poison)
                    };
                    self.end_stmt(self.location(start));
                    items.push(PactItem::Const {
                        name,
                        annotation,
                        location: self.location(start),
                    });
                }
                // `type Item;`: an associated type each impl fixes
                // (r[impl lina.pact.assoc-type])
                TokKind::Ident("type") if matches!(self.nth(1), TokKind::Ident(_)) => {
                    self.advance();
                    let name = self.require_ident();
                    self.end_stmt(self.location(start));
                    items.push(PactItem::Type {
                        name,
                        location: self.location(start),
                    });
                }
                TokKind::Fn => {
                    // a member may take type parameters of its own
                    // (r[impl lina.pact.member-generic])
                    let (name, generics, parameters, return_type) = self.function_sig(false, None);
                    // optional default body -- `{ ... }` after the sig. when present, the trailing
                    // `;` is dropped (block-terminated, like normal fns).
                    let default = self.at(TokKind::LeftBrace).then(|| self.block());
                    if default.is_some() {
                        self.eat(TokKind::SemiColon);
                    } else {
                        self.end_stmt(self.location(start));
                    }
                    items.push(PactItem::Fn {
                        name,
                        generics,
                        parameters,
                        return_type,
                        default,
                        location: self.location(start),
                    });
                }
                // r[impl lina.pact.law]
                TokKind::Ident("check" | "✅") if self.law_intro() => {
                    self.advance();
                    let assoc: Vec<Ident> = items
                        .iter()
                        .filter_map(|i| match i {
                            PactItem::Type { name, .. } => Some(name.clone()),
                            _ => None,
                        })
                        .collect();
                    if let Some(law) = self.pact_law(&pact_name, &assoc, laws.len(), start) {
                        laws.push(law);
                    }
                    self.eat(TokKind::SemiColon);
                }
                TokKind::Eof => {
                    self.expect(TokKind::RightBrace);
                    break;
                }
                _ => self.reject_stmt(InvalidPactItem {
                    src: self.src(),
                    at: self.next_location().into(),
                }),
            }
        }
        let mut pact = Pact::new(pact_name, requires, items);
        pact.laws = laws;
        pact.params = params;
        pact.self_arity = self_arity;
        pact
    }

    /// A pact's `check |x, y| body` law, after the `check`: lowered to the
    /// top-level `fn __law_<Pact>_<i><__Law: Pact>(x: __Law, y: __Law) -> bool
    /// { body }` (queued in `pending`), so the body is checked once, against
    /// the pact, and runs on any one implementer's values.
    fn pact_law(
        &mut self,
        pact: &Ident,
        assoc: &[Ident],
        index: usize,
        start: usize,
    ) -> Option<Law> {
        let name = if matches!(self.peek(), TokKind::Ident(_))
            && matches!(self.nth(1), TokKind::Pipe | TokKind::DoublePipe)
        {
            Some(self.require_ident().lexeme)
        } else {
            None
        };
        let expr = self.expr();
        let text = self.source_of(&expr);
        let ExprKind::Closure(closure) = expr.kind() else {
            self.error(Misdirection {
                src: self.src(),
                at: expr.location().into(),
                msg: "a pact's `check` is a law over the pact's values".into(),
                label: "write it as a closure, one parameter per value: `check |x| x.turned(↻).turned(↺) == x`"
                    .into(),
            });
            return None;
        };
        let closure = closure.clone();
        // each impl's copy compares with `__law_eq`: `==` that lets two
        // floats differ by rounding (r[impl lina.pact.law.float])
        let body = self.law_body(&closure.body);
        let at = self.location(start);
        let mut params = vec![];
        let mut bindings = vec![];
        for b in closure.parameters {
            let PatKind::Ident(name) = b.left.kind() else {
                self.error(Misdirection {
                    src: self.src(),
                    at: b.left.location().into(),
                    msg: "a law's parameters are plain names".into(),
                    label: "each one stands for a value of the implementing type".into(),
                });
                return None;
            };
            if b.annotation.is_some() {
                self.error(Misdirection {
                    src: self.src(),
                    at: b.left.location().into(),
                    msg: "a law's parameters take no type".into(),
                    label: format!("each one is a `{}` -- a value of the implementing type", pact.lexeme),
                });
            }
            params.push(name.lexeme.clone());
            let mut binding = Binding::new(name.clone());
            binding.annotation = Some(Annotation::Ty(Ident::new("__Law", at)));
            bindings.push(binding);
        }
        if params.is_empty() {
            self.error(Misdirection {
                src: self.src(),
                at: expr.location().into(),
                msg: "a law needs at least one value to talk about".into(),
                label: "name it: `check |x| …`".into(),
            });
            return None;
        }
        let fn_name = format!("__law_{}_{index}", pact.lexeme);
        // generic over one implementer, so a law may pass one value to
        // another's method (`a.merge(b)` takes a `Self`)
        let func = Function {
            name: Ident::new(fn_name.clone(), at),
            role: FnRole::Fn,
            // a law speaks of the closed case: each associated type is the
            // implementing type (`Add`'s `Out`), so `(a + b) + c` types
            // (r[impl lina.pact.law.assoc])
            type_params: vec![TypeParam::new(Ident::new("__Law", at), vec![{
                let mut b = Bound::from(Ident::new(pact.lexeme.clone(), at));
                b.assoc = assoc
                    .iter()
                    .map(|n| (n.clone(), Annotation::Ty(Ident::new("__Law", at))))
                    .collect();
                b
            }])],
            parameters: bindings,
            wheres: vec![],
            ensures: vec![],
            return_type: Some(Annotation::Kw(lex::TyKw::Bool)),
            body: closure.body,
        };
        self.pending
            .push(self.new_stmt(Item::new(func.into(), at, false), start));
        Some(Law {
            name,
            text,
            body,
            params,
            fn_name,
            location: expr.location(),
        })
    }

    /// A law's body as source for its per-impl check, each `==` and `!=`
    /// reached through `&&`, `||`, parentheses and a block's value written
    /// as `__law_eq`, so float fields compare within rounding.
    fn law_body(&self, e: &Expr) -> String {
        match e.kind() {
            ExprKind::Equality(Equality {
                left,
                op: op @ (EqualityOp::Equal | EqualityOp::NotEqual),
                right,
            }) => {
                let not = if *op == EqualityOp::NotEqual { "!" } else { "" };
                format!("{not}__law_eq({}, {})", self.source_of(left), self.source_of(right))
            }
            ExprKind::Logical(Logical { left, op, right }) => {
                format!("({}) {op} ({})", self.law_body(left), self.law_body(right))
            }
            ExprKind::Grouping(g) => format!("({})", self.law_body(&g.inner)),
            ExprKind::Block(b) if b.body.is_empty() && b.yielded_expr.is_some() => {
                format!("{{ {} }}", self.law_body(b.yielded_expr.as_ref().unwrap()))
            }
            _ => self.source_of(e),
        }
    }

    fn enum_decl(&mut self, start: usize, attrs: &mut Vec<Attribute>, public: bool) -> Enum {
        self.bump(TokKind::Enum);
        let head = self.require_ident();
        let type_params = self.type_params();
        attrs.extend(self.tags());
        let outer_variants = std::mem::take(&mut self.variant_defaults);
        let (members, glyphs) = if self.expect(TokKind::LeftBrace) {
            self.enum_members()
        } else {
            (vec![], vec![])
        };
        // a variant field's default, `V { b: float = 1.0 }`, as a struct
        // field's (r[impl lina.enum.field-default])
        for (variant, defaults) in std::mem::replace(&mut self.variant_defaults, outer_variants) {
            self.emit_field_defaults(&format!("{}_{variant}", head.lexeme), defaults);
        }
        // r[impl lina.enum.glyph]
        // `enum Suit { Spades "♠", … }`: every plain variant carries a glyph,
        // or none does -- an inherent `fn glyph(self) -> str` is synthesized
        let given = glyphs.iter().filter(|g| g.is_some()).count();
        if given > 0 {
            let all_plain = members
                .iter()
                .all(|(_, m)| matches!(m, Member::Struct(f) if f.is_empty()));
            if given != members.len() || !all_plain {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(start).into(),
                    msg: "an enum's glyphs cover every plain variant or none".into(),
                    label: "give each variant a glyph: `enum Suit { Spades \"♠\", Hearts \"♥\" }`"
                        .into(),
                });
            } else if self.depth == 1 {
                // `item()` parses its body one level under `nested`, so a
                // top-level enum sees depth 1; a nested one keeps no impl
                let arms: Vec<(Ident, String)> = members
                    .iter()
                    .zip(&glyphs)
                    .map(|((n, _), g)| (n.clone(), g.clone().unwrap()))
                    .collect();
                let at = self.location(start);
                let item = self.glyph_fn(&head, &arms, start, public);
                let imp = Impl::new(Ident::new(head.lexeme.clone(), at), None, None, vec![item]);
                self.pending
                    .push(self.new_stmt(Item::new(imp.into(), at, false), start));
            }
        }
        Enum {
            head,
            type_params,
            members,
        }
    }

    /// `fn glyph(self) -> str { match self { T::A => "…", … } }` for the
    /// synthesized impl of an `opp` or `enum` whose variants carry glyphs.
    fn glyph_fn(
        &self,
        head: &Ident,
        arms: &[(Ident, String)],
        start: usize,
        public: bool,
    ) -> Item {
        let at = self.location(start);
        let id = |name: &str| Ident::new(name, at);
        let cases = arms
            .iter()
            .map(|(from, text)| {
                MatchCase::new(
                    Pat::new(
                        PatKind::Variant(Box::new(self.opp_path(head, from, start))),
                        at,
                    ),
                    None,
                    self.new_expr(Literal::String(text.clone()), start),
                )
            })
            .collect();
        let pick = Match::new(self.new_expr(id("self"), start), cases, false);
        let body = self.new_expr(
            Block {
                body: vec![],
                yielded_expr: Some(self.new_expr(pick, start)),
            },
            start,
        );
        Item::new(
            Function {
                name: id("glyph"),
                role: FnRole::Fn,
                type_params: vec![],
                parameters: vec![Binding::new(id("self"))],
                wheres: vec![],
                ensures: vec![],
                return_type: Some(Annotation::Kw(lex::TyKw::Str)),
                body,
            }
            .into(),
            at,
            public,
        )
    }

    /// An enum's `{ … }` members, after the `{`, plus the glyph string a
    /// plain variant may carry (`Spades "♠"`), parallel to the members.
    /// Each field default of a struct, or of an enum variant (`owner` is
    /// `S`, or `E_V`), becomes `fn __dflt_<owner>_<field>() -> T { value }`;
    /// a literal that leaves the field out calls it (the solver fills it in).
    /// r[impl lina.struct.field-default]
    /// r[impl lina.enum.field-default]
    fn emit_field_defaults(&mut self, owner: &str, defaults: Vec<(String, Annotation, Expr, usize)>) {
        for (field, annotation, value, at) in defaults {
            if self.depth != 1 {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(at).into(),
                    msg: "a nested declaration's fields take no default".into(),
                    label: "declare it at the top of the file".into(),
                });
                continue;
            }
            let loc = self.location(at);
            let body = Expr::new(
                ExprKind::Block(Block {
                    body: vec![],
                    yielded_expr: Some(value),
                }),
                loc,
            );
            let f = Function {
                name: Ident::new(format!("__dflt_{owner}_{field}"), loc),
                role: FnRole::Fn,
                type_params: vec![],
                parameters: vec![],
                wheres: vec![],
                ensures: vec![],
                return_type: Some(annotation),
                body,
            };
            let item = Item::new(f.into(), loc, false);
            self.pending.push(self.new_stmt(item, at));
        }
    }

    fn enum_members(&mut self) -> (Vec<(Ident, Member)>, Vec<Option<String>>) {
        let mut glyphs = Vec::new();
        let members = self.list(TokKind::RightBrace, TokKind::is_ident, |p| {
            let name = p.require_ident();
            let glyph = match p.peek() {
                TokKind::String(s) => {
                    p.advance();
                    Some(crate::lex::unescape_str(s, &['"']))
                }
                _ => None,
            };
            glyphs.push(glyph);
            let member = if p.eat(TokKind::LeftParenthesis) {
                Member::Tuple(p.list(
                    TokKind::RightParenthesis,
                    TokKind::starts_annotation,
                    Self::annotation,
                ))
            } else if p.eat(TokKind::LeftBrace) {
                let outer = std::mem::take(&mut p.field_defaults);
                let fields = p.list(TokKind::RightBrace, TokKind::is_ident, |p| StructField {
                    public: true,
                    ..p.named_field()
                });
                let mine = std::mem::replace(&mut p.field_defaults, outer);
                if !mine.is_empty() {
                    p.variant_defaults.push((name.lexeme.clone(), mine));
                }
                Member::Struct(fields)
            } else {
                Member::Struct(vec![])
            };
            (name, member)
        });
        (members, glyphs)
    }

    /// `notation name(` — a name and a paren after the word.
    fn notation_intro(&self) -> bool {
        matches!(self.nth(1), TokKind::Ident(_)) && matches!(self.nth(2), TokKind::LeftParenthesis)
    }

    /// `subscript name(params) -> T { …yield… }` — a named generator: it
    /// lowers to a `fn name` whose body is the `__generator` call wrapping
    /// the closure. The caller ends the item.
    fn generator_subscript_item(&mut self, start: usize, public: bool) -> Item {
        self.advance();
        let (name, type_params, parameters, element) = self.function_sig(true, Some(""));
        let element = element.unwrap_or_else(|| {
            self.expected("a yielded type after `->`");
            Annotation::Unit
        });
        if matches!(element, Annotation::Unit | Annotation::Option(_)) {
            self.error_here(Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: "a generator must yield a non-null value".into(),
                label: "wrap optional values in a struct so null can mark exhaustion".into(),
            });
        }
        let (wheres, ensures) = self.contract_clauses();
        let tags = self.tags();
        let saved = self.generator_type.replace(element.clone());
        let saved_place = self.generator_place.take();
        let body = self.block();
        let place = self.generator_place == Some(true);
        self.generator_type = saved;
        self.generator_place = saved_place;
        // a body whose `yield`s were `yield &e` produces a `() -> __Place<T>?`
        // pull iterator -- each pull hands out one element place.
        // r[impl lina.generator.place]
        let element = if place {
            Annotation::Applied(vec![self.ident_at("__Place", start)], vec![element])
        } else {
            element
        };
        let mut parameter = Binding::new(self.ident_at("__generator_type", start));
        parameter.annotation = Some(element.clone());
        let closure = self.new_expr(
            Closure {
                parameters: vec![parameter],
                body,
                return_type: Some(Annotation::Unit),
            },
            start,
        );
        let body = self.generator_call("__generator", vec![closure], start);
        let f = Function {
            name,
            role: FnRole::Fn,
            type_params,
            parameters,
            wheres,
            ensures,
            return_type: Some(Annotation::Function(
                vec![],
                Box::new(Annotation::Option(Box::new(element))),
            )),
            body,
        };
        Item::new(f.into(), self.location(start), public).with_attrs(tags)
    }

    /// A `subscript` reached through `item` — the leading attributes
    /// `item` collected belong on the item it lowers to. An accessor
    /// lowers to several fns (one per arm): the first carries the attrs,
    /// the rest are pushed back as pending items.
    fn subscript_item(&mut self, public: bool, start: usize) -> ItemKind {
        if self.accessor_intro() {
            let mut items = self.accessor_items(false, public).into_iter();
            let Some(first) = items.next() else { return Poison.into() };
            for extra in items {
                let stmt = self.new_stmt(extra, start);
                self.pending.push(stmt);
            }
            first.into_kind()
        } else if self.notation_intro() {
            self.generator_subscript_item(start, public).into_kind()
        } else {
            self.expected("an accessor or generator subscript");
            Poison.into()
        }
    }

    /// `method name(` — the same shape `notation` opens on: the word, a name,
    /// a `(`. `method` stays a name everywhere else.
    fn method_intro(&self) -> bool {
        self.notation_intro()
    }

    /// `opp Name {` — a type name and a brace after the word.
    fn opp_intro(&self) -> bool {
        matches!(self.nth(1), TokKind::Ident(_)) && matches!(self.nth(2), TokKind::LeftBrace)
    }

    /// `class V {`/`record V {` — `struct` under a softer word; `mimas
    /// fmt` writes it back `struct`. Contextual like `opp`, gated a
    /// shape tighter since `record` is a plausible call name: the word,
    /// a name on its line, then `{`, a same-line `(`/`;`, or a generic
    /// `<…>` the `{`/`(`/`;` of a decl follows — so `record x` calls,
    /// `record(x)` applications, and `record x < y` comparisons stay
    /// expressions.
    // r[impl lina.struct.alias]
    /// `type Name =` or `type Name<` at `j` tokens ahead: a type alias, not a
    /// use of a name `type`.
    fn type_alias_intro(&self, j: usize) -> bool {
        self.nth(j) == TokKind::Ident("type")
            && matches!(self.nth(j + 1), TokKind::Ident(_))
            && matches!(self.nth(j + 2), TokKind::Equal | TokKind::Less | TokKind::At)
    }

    /// `type Name<T> = T | #Missing;` (r[impl lina.union.alias]).
    fn type_alias_decl(&mut self, attrs: &mut Vec<Attribute>) -> TypeAlias {
        let kw = self.advance(); // `type`
        // `item()` itself is one grammar level deep; a real block is deeper.
        if self.depth != 1 {
            self.error(Misdirection {
                src: self.src(),
                at: Location::from(kw.location()).into(),
                msg: "a `type` alias is declared at the top level only".into(),
                label: "move it out of this block".into(),
            });
        }
        let name = self.require_ident();
        let type_params = self.type_params();
        attrs.extend(self.tags());
        self.expect(TokKind::Equal);
        let annotation = self.annotation();
        // Type-level alias refinement: `type Port = int where 1 <= it <= 65535`
        // r[impl lina.blood3.refinements]
        let wheres = self.refinement_clause(true);
        self.eat(TokKind::SemiColon);
        TypeAlias {
            name,
            type_params,
            annotation,
            wheres,
        }
    }

    fn struct_alias_intro(&self) -> bool {
        alias_decl_at(
            |j| self.tokens.get(self.next + j).map(|t| t.kind()),
            |j| self.meta_at(j).newline,
            0,
        )
    }

    /// `opp Sky { Sun, Moon }` — a dichotomy, as basic as an enum: two ends
    /// and a flip. It is the enum of its two ends plus a synthesized `impl
    /// Opp for Sky` (the pact every program has) whose `inv` swaps
    /// them, so `!Sky::Sun == Sky::Moon` and `involutive`-style code over
    /// `Opp` takes it. `bool` is the first opp. Top-level only.
    // r[impl lina.opp.decl]
    fn opp_stmt(&mut self, start: usize) -> Stmt {
        let kw = self.advance(); // `opp`
        if self.depth > 0 {
            self.error(Misdirection {
                src: self.src(),
                at: Location::from(kw.location()).into(),
                msg: "`opp` decls are top-level only".into(),
                label: "declare the pair at the top of the file".into(),
            });
        }
        let head = self.require_ident();
        // r[impl lina.opp.glyph]
        // each end is a plain name, optionally followed by the one-character
        // glyph its pictures draw with: `opp Sky { Sun "☀", Moon "☾" }`
        let ends: Vec<(Ident, Option<String>)> = if self.expect(TokKind::LeftBrace) {
            self.list(TokKind::RightBrace, TokKind::is_ident, |p| {
                let name = p.require_ident();
                let glyph = match p.peek() {
                    TokKind::String(s) => {
                        p.advance();
                        Some(crate::lex::unescape_str(s, &['"']))
                    }
                    _ => None,
                };
                (name, glyph)
            })
        } else {
            vec![]
        };
        let pair = ends.len() == 2;
        if !pair {
            self.error(Misdirection {
                src: self.src(),
                at: self.location(start).into(),
                msg: "an `opp` has exactly two ends".into(),
                label: "two plain names, opposite each other: `opp Sky { Sun, Moon }`".into(),
            });
        }
        let glyphs = match ends.as_slice() {
            [(_, Some(a)), (_, Some(b))] => Some((a.clone(), b.clone())),
            [(_, Some(_)), (_, None)] | [(_, None), (_, Some(_))] => {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(start).into(),
                    msg: "an `opp`'s glyphs come in a pair".into(),
                    label: "give both ends a glyph or neither: `opp Sky { Sun \"☀\", Moon \"☾\" }`"
                        .into(),
                });
                None
            }
            _ => None,
        };
        if pair && self.depth == 0 {
            let imp = self.opp_impl(&head, &ends[0].0, &ends[1].0, glyphs, start);
            self.pending.push(imp);
        }
        let members: Vec<(Ident, Member)> = ends
            .into_iter()
            .map(|(name, _)| (name, Member::Struct(vec![])))
            .collect();
        let item = Item::new(
            Enum {
                head,
                type_params: vec![],
                members,
            }
            .into(),
            self.location(start),
            false,
        );
        self.new_stmt(item, start)
    }

    /// `impl Opp for T { fn inv(self) -> T { match self { T::A => T::B,
    /// T::B => T::A } } }`, every node located at the `opp` declaration --
    /// plus `fn glyph(self) { match self { T::A => "…", T::B => "…" } }`
    /// when the ends carry glyphs (else the pact's default, `""`, stands).
    fn opp_impl(
        &self,
        head: &Ident,
        a: &Ident,
        b: &Ident,
        glyphs: Option<(String, String)>,
        start: usize,
    ) -> Stmt {
        let at = self.location(start);
        let id = |name: &str| Ident::new(name, at);
        let case = |from: &Ident, to: &Ident| {
            MatchCase::new(
                Pat::new(
                    PatKind::Variant(Box::new(self.opp_path(head, from, start))),
                    at,
                ),
                None,
                self.opp_path(head, to, start),
            )
        };
        let flip = Match::new(
            self.new_expr(id("self"), start),
            vec![case(a, b), case(b, a)],
            false,
        );
        let body = self.new_expr(
            Block {
                body: vec![],
                yielded_expr: Some(self.new_expr(flip, start)),
            },
            start,
        );
        let inv = Function {
            name: id("inv"),
            role: FnRole::Fn,
            type_params: vec![],
            parameters: vec![Binding::new(id("self"))],
            wheres: vec![],
            ensures: vec![],
            return_type: Some(Annotation::Ty(id(&head.lexeme))),
            body,
        };
        let mut items = vec![Item::new(inv.into(), at, false)];
        if let Some((ga, gb)) = glyphs {
            items.push(self.glyph_fn(head, &[(a.clone(), ga), (b.clone(), gb)], start, false));
        }
        let imp = Impl::new(id(&head.lexeme), Some(id("Opp")), None, items);
        self.new_stmt(Item::new(imp.into(), at, false), start)
    }

    /// `space Politics { econ: Dial, power: Dial }` -- axes taken together. It is
    /// the struct of its fields plus a synthesized `impl Opp` that flips every
    /// field (`Politics { econ = self.econ.inv(), … }`), so a space is an axis
    /// itself and spaces nest. The struct carries `#[space]`: the solver checks
    /// every field is an axis -- a type implementing `Opp`: an opp, `bool`, a
    /// number (flip is negation), a `Dial`, another space. Top-level only.
    // r[impl lina.space.decl]
    fn space_stmt(&mut self, start: usize) -> Stmt {
        let kw = self.advance(); // `space`
        if self.depth > 0 {
            self.error(Misdirection {
                src: self.src(),
                at: Location::from(kw.location()).into(),
                msg: "`space` decls are top-level only".into(),
                label: "declare the space at the top of the file".into(),
            });
        }
        let name = self.require_ident();
        let fields = if self.expect(TokKind::LeftBrace) {
            self.list(
                TokKind::RightBrace,
                |kind| kind == TokKind::Pub || kind.is_ident(),
                Self::named_field,
            )
        } else {
            vec![]
        };
        if fields.is_empty() {
            self.error(Misdirection {
                src: self.src(),
                at: self.location(start).into(),
                msg: "a `space` needs at least one axis".into(),
                label: "name its axes: `space Compass { ns: Dial, ew: Dial }`".into(),
            });
        } else if self.depth == 0 {
            let imp = self.space_impl(&name, &fields, start);
            self.pending.push(imp);
        }
        let at = self.location(start);
        let item = Item::new(
            Struct {
                name: name.clone(),
                type_params: vec![],
                fields,
            }
            .into(),
            at,
            false,
        )
        .with_attrs(vec![Attribute {
            name: Ident::new("space", at),
            args: vec![],
        }]);
        self.new_stmt(item, start)
    }

    /// `impl Opp for S { fn inv(self) -> S { S { f = self.f.inv(), … } } }`, every
    /// node located at the `space` declaration.
    fn space_impl(&self, name: &Ident, fields: &[StructField], start: usize) -> Stmt {
        let at = self.location(start);
        let id = |n: &str| Ident::new(n, at);
        let dot = |left: Expr, right: &str| {
            self.new_expr(
                Access::Dot {
                    left,
                    right: self.new_expr(id(right), start),
                    kind: AccessKind::Direct,
                },
                start,
            )
        };
        let flipped: Vec<(FieldKey, Expr)> = fields
            .iter()
            .filter_map(|f| match &f.name {
                FieldKey::Ident(field) => {
                    let value = dot(self.new_expr(id("self"), start), &field.lexeme);
                    let call = self.new_expr(Call::new(dot(value, "inv"), vec![]), start);
                    Some((FieldKey::Ident(id(&field.lexeme)), call))
                }
                FieldKey::Int(_) => None,
            })
            .collect();
        let literal = self.new_expr(
            Literal::Struct(StructLiteral {
                name: self.new_expr(id(&name.lexeme), start),
                fields: flipped,
                base: None,
            }),
            start,
        );
        let body = self.new_expr(
            Block {
                body: vec![],
                yielded_expr: Some(literal),
            },
            start,
        );
        let inv = Function {
            name: id("inv"),
            role: FnRole::Fn,
            type_params: vec![],
            parameters: vec![Binding::new(id("self"))],
            wheres: vec![],
            ensures: vec![],
            return_type: Some(Annotation::Ty(id(&name.lexeme))),
            body,
        };
        let imp = Impl::new(
            id(&name.lexeme),
            Some(id("Opp")),
            None,
            vec![Item::new(inv.into(), at, false)],
        );
        self.new_stmt(Item::new(imp.into(), at, false), start)
    }

    /// `T::V` as an expression, located at `start`'s declaration.
    fn opp_path(&self, head: &Ident, member: &Ident, start: usize) -> Expr {
        let at = self.location(start);
        self.new_expr(
            Access::DoubleColon {
                left: self.new_expr(Ident::new(head.lexeme.clone(), at), start),
                right: Ident::new(member.lexeme.clone(), at),
            },
            start,
        )
    }

    fn impl_decl(&mut self, attrs: &mut Vec<Attribute>) -> Impl {
        self.bump(TokKind::Impl);
        // `impl<T: AbelianGroup> Mul<Stream<T>> for int`: parameters of the
        // impl itself, which its pact arguments and target may name
        // (r[impl lina.impl.generic])
        let impl_generics = if self.at(TokKind::Less) { self.type_params() } else { vec![] };
        // `impl int { … }`: one rule for every built-in, an inherent impl
        // is accepted as it is on `DataFrame` or `Vec2` (C11)
        // r[impl lina.impl.builtin-inherent]
        let first = match self.peek() {
            TokKind::TyKw(ty) => {
                let at = self.next_location();
                self.advance();
                Ident::new(ty.to_string(), at)
            }
            _ => self.require_ident(),
        };
        let mut first = first;
        while self.eat(TokKind::DoubleColon) {
            let part = self.require_ident();
            first.lexeme.push_str("::");
            first.lexeme.push_str(&part.lexeme);
            first.location.span.end = part.location.span.end;
        }
        // `impl Foo<T>` would mean specializing one instantiation -- not supported. `impl Foo`
        // on a generic type implements all of them at once, with the adt's params in scope.
        // `impl Foo<T: Bound>` bounds the type's own parameter; a param with
        // no bound would be a specialization, which stays refused
        // (r[impl lina.generic.impl-bound])
        // `impl Mul<float> for Vec2`: arguments for the pact's own type
        // parameters (r[impl lina.pact.params]). A `<` that opens `T: Bound`
        // is the bounded form below.
        let mut pact_args = vec![];
        let generics = if self.at(TokKind::Less)
            && !(matches!(self.nth(1), TokKind::Ident(_)) && self.nth(2) == TokKind::Colon)
        {
            let args_start = self.next_start();
            self.bump(TokKind::Less);
            pact_args = self.list(TokKind::Greater, TokKind::starts_annotation, |p| p.annotation());
            if !self.at(TokKind::For) && !pact_args.is_empty() {
                self.error(ImplTypeParams {
                    src: self.src(),
                    at: self.location(args_start).into(),
                    name: first.lexeme.clone(),
                    params: pact_args.iter().map(|a| a.to_string()).collect::<Vec<_>>().join(", "),
                });
            }
            vec![]
        } else {
            self.type_params()
        };
        let mut bounds = vec![];
        if !generics.is_empty() && generics.iter().all(|g| !g.bounds.is_empty()) {
            bounds = generics;
        } else {
            self.reject_impl_params(&first, &generics);
        }
        let mut target_params = vec![];
        // `impl Foo {}` (inherent) vs `impl Pact for Foo {}` (pact impl). After the first ident,
        // a `for` token disambiguates -- first becomes the pact, second becomes the target.
        let mut shape = None;
        let (pact, target) = if self.eat(TokKind::For) {
            // a pact may be implemented for a primitive (`impl Opp for bool`)
            let target = match self.peek() {
                // `impl Iter for [T]` / `{K: V}`: a built-in shape whose
                // parameters the impl names (r[impl lina.impl.builtin-shape])
                // a `{` is a shape only as `{K: V}`: `impl P for {}` is a
                // missing target before the body
                TokKind::LeftSquare | TokKind::LeftBrace
                    if self.peek() == TokKind::LeftSquare
                        || (matches!(self.nth(1), TokKind::Ident(_))
                            && self.nth(2) == TokKind::Colon) =>
                {
                    let at = self.next_location();
                    let ann = self.annotation();
                    let param = |a: &Annotation| match a {
                        Annotation::Ty(i) => Some(TypeParam::new(i.clone(), vec![])),
                        _ => None,
                    };
                    let (name, params) = match &ann {
                        Annotation::Array(inner, dims) if dims.is_empty() => {
                            ("array", param(inner).into_iter().collect::<Vec<_>>())
                        }
                        Annotation::Map(k, v, _) => {
                            ("dict", [param(k), param(v)].into_iter().flatten().collect())
                        }
                        _ => ("array", vec![]),
                    };
                    let want = if name == "array" { 1 } else { 2 };
                    if params.len() != want {
                        self.error(Expected {
                            src: self.src(),
                            at: at.into(),
                            what: "a built-in shape that names its parameters, `[T]` or `{K: V}`",
                        });
                    }
                    shape = Some((ann, params));
                    Ident::new(name.to_string(), at)
                }
                TokKind::TyKw(ty) => {
                    let at = self.next_location();
                    self.advance();
                    Ident::new(ty.to_string(), at)
                }
                _ => self.require_ident(),
            };
            let generics = self.type_params();
            if !generics.is_empty() && generics.iter().all(|g| !g.bounds.is_empty()) {
                bounds = generics;
            } else if !generics.is_empty() && generics.iter().all(|g| g.bounds.is_empty()) {
                // `impl Add<T> for Stream<T>`: the target's own parameters,
                // restated so the pact's arguments can name them; the checker
                // holds them to the declared names (r[impl lina.pact.params])
                target_params = generics.into_iter().map(|g| g.name).collect();
            } else {
                self.reject_impl_params(&target, &generics);
            }
            (Some(first), target)
        } else {
            (None, first)
        };
        // `impl X for T via Y` -- the impl forwards members it doesn't write
        // to `T`'s `Y` impl of the same name. `via` is
        // contextual: an impl target could itself be named `via`, so it's
        // only read when it sits right after the target of a pact impl.
        // r[impl lina.impl.via]
        let via = if pact.is_some() && self.at(TokKind::Ident("via")) {
            self.advance();
            Some(self.require_ident())
        } else {
            None
        };
        let mut items = vec![];
        attrs.extend(self.tags());
        let mut assoc = vec![];
        // a via impl may carry no braces at all
        if via.is_some() && !self.at(TokKind::LeftBrace) {
            return { let mut imp = Impl::new(target, pact, via, items); imp.bounds = bounds; imp.assoc = assoc; imp.shape = shape; imp.pact_args = pact_args; imp.target_params = target_params; imp.generics = impl_generics; imp };
        }
        if !self.expect(TokKind::LeftBrace) {
            return { let mut imp = Impl::new(target, pact, via, items); imp.bounds = bounds; imp.assoc = assoc; imp.shape = shape; imp.pact_args = pact_args; imp.target_params = target_params; imp.generics = impl_generics; imp };
        }
        while !self.eat(TokKind::RightBrace) {
            let kind = if self.at(TokKind::Pub) {
                self.nth(1)
            } else {
                self.peek()
            };
            match kind {
                // `type Item = Card;`: the impl fixes a pact's associated
                // type (r[impl lina.pact.assoc-type])
                TokKind::Ident("type")
                    if matches!(self.nth(1), TokKind::Ident(_)) && self.nth(2) == TokKind::Equal =>
                {
                    self.advance();
                    let name = self.require_ident();
                    self.expect(TokKind::Equal);
                    let ann = self.annotation();
                    self.eat(TokKind::SemiColon);
                    assoc.push((name, ann));
                }
                TokKind::Ident("subscript") => {
                    let public = self.eat(TokKind::Pub);
                    if self.accessor_intro() {
                        items.extend(self.accessor_items(true, public));
                    } else {
                        // a named member subscript with a plain body is a
                        // value generator over the receiver, the way a plain
                        // free body is: `s.live` gives a `() -> T?` pull.
                        items.push(self.member_generator_item(public));
                    }
                }
                // `@scans` may sit on a method: `item` reads the
                // attributes and `validate_attrs` judges them.
                // r[impl check.test.impl] `@test` is fine on a self-less
                // member — it runs as `Type::name`; a `@tests` list is
                // not a member.
                k if matches!(k, TokKind::Const | TokKind::Fn)
                    || (k == TokKind::At && self.nth(1) == TokKind::Ident("tests")) => {
                    let item = self.item();
                    for attr in item.attrs() {
                        if matches!(attr.name.lexeme.as_str(), "tests") {
                            self.error(TestOnMethod {
                                src: self.src(),
                                at: attr.name.location.into(),
                            });
                        }
                    }
                    self.end_item(&item);
                    items.push(item);
                }
                TokKind::Ident("async")
                    if (self.at(TokKind::Pub) && self.nth(2) == TokKind::Fn)
                        || (!self.at(TokKind::Pub) && self.nth(1) == TokKind::Fn) =>
                {
                    let item = self.item();
                    self.end_item(&item);
                    items.push(item);
                }
                TokKind::Eof => {
                    self.expect(TokKind::RightBrace);
                    break;
                }
                _ => self.reject_stmt(InvalidImplItem {
                    src: self.src(),
                    at: self.next_location().into(),
                }),
            }
        }
        { let mut imp = Impl::new(target, pact, via, items); imp.bounds = bounds; imp.assoc = assoc; imp.shape = shape; imp.pact_args = pact_args; imp.target_params = target_params; imp.generics = impl_generics; imp }
    }

    /// A function up to its body. A pact's signatures don't get `defaults`. Returns the
    /// name, any `<T, U>` type parameters, the value parameters, and the return annotation.
    fn function_sig(
        &mut self,
        defaults: bool,
        prefix: Option<&str>,
    ) -> (Ident, Vec<TypeParam>, Vec<Binding>, Option<Annotation>) {
        if prefix.is_none() {
            self.bump(TokKind::Fn);
        }
        let mut name = if self.peek().keyword_ident().is_some()
            && matches!(self.nth(1), TokKind::LeftParenthesis | TokKind::Less)
        {
            self.require_field_name()
        } else {
            self.require_ident()
        };
        if let Some(prefix) = prefix {
            name = Ident::new(format!("{prefix}{}", name.lexeme), name.location);
        }
        let type_params = self.type_params();
        let parameters = if self.expect(TokKind::LeftParenthesis) {
            let mut first = true;
            self.list(
                TokKind::RightParenthesis,
                |kind| {
                    kind == TokKind::SelfKeyword
                        || kind == TokKind::TripleDot
                        || kind.is_ident()
                        || kind == TokKind::LeftParenthesis
                },
                |p| {
                    // only the first parameter can be the receiver
                    let receiver = std::mem::replace(&mut first, false);
                    // `...rest: [T]` — rest parameter
                    if p.eat(TokKind::TripleDot) {
                        let mut binding = p.binding();
                    // Type-level parameter refinement: `p: int where 1 <= it <= 65535`
                    // r[impl lina.blood3.refinements]
                    if binding.annotation.is_some() {
                        binding.wheres = p.refinement_clause(false);
                    }
                        binding.rest = true;
                        return binding;
                    }
                    // `fn f((a, b): (int, int))`: a pattern parameter is a
                    // synthetic `__argN` and a `let` prologue in the body, as a
                    // closure's is. r[impl lina.fn.pattern-param]
                    if p.at(TokKind::LeftParenthesis) {
                        let pat = p.match_pat_atom();
                        let n = p.param_prologue.len() + 1;
                        let tmp = Ident::new(format!("__arg{n}"), pat.location());
                        let mut binding = Binding::new(tmp.clone());
                        binding.annotation = p.eat(TokKind::Colon).then(|| p.annotation());
                        p.param_prologue.push((pat, tmp));
                        return binding;
                    }
                    // `fn f(inout self)` -- the receiver lent like a `&` arg, so
                    // `self = next` inside writes back the caller's slot. The
                    // parser sugar-expands it to `self: inout Self`.
                    // r[impl lina.inout.self]
                    let inout = receiver
                        && p.at(TokKind::Ident("inout"))
                        && p.nth(1) == TokKind::SelfKeyword;
                    if receiver && (p.at(TokKind::SelfKeyword) || inout) {
                        let start = p.next_location();
                        let kw = inout.then(|| p.require_ident());
                        p.bump(TokKind::SelfKeyword);
                        let mut binding = Binding::new(Ident::new("self", start));
                        binding.annotation = if let Some(kw) = kw {
                            let self_ty = Ident::new("Self".to_string(), kw.location);
                            Some(Annotation::Inout(
                                kw,
                                Box::new(Annotation::Ty(self_ty)),
                            ))
                        } else if p.eat(TokKind::Colon) {
                            Some(p.annotation())
                        } else {
                            None
                        };
                        return binding;
                    }
                    let mut binding = p.binding();
                    // Type-level parameter refinement: `p: int where 1 <= it <= 65535`
                    // r[impl lina.blood3.refinements]
                    if binding.annotation.is_some() {
                        binding.wheres = p.refinement_clause(false);
                    }
                    // a type that failed to parse (`f: fn(int) -> bool`) leaves its
                    // tail: skip it to the next `,` so a `(` there does not read
                    // as a pattern parameter
                    if matches!(binding.annotation, Some(Annotation::Poison(_))) {
                        while !matches!(
                            p.peek(),
                            TokKind::Comma | TokKind::RightParenthesis | TokKind::Eof
                        ) {
                            match p.closer_of(p.next) {
                                Some(close) if p.at(TokKind::LeftParenthesis) => p.next = close + 1,
                                _ => {
                                    p.advance();
                                }
                            }
                        }
                    }
                    binding.right = p.eat(TokKind::Equal).then(|| p.expr());
                    if let Some(default) = binding.right.as_ref().filter(|_| !defaults) {
                        p.error(PactSigDefaultParam {
                            src: p.src(),
                            at: default.location().into(),
                        });
                    }
                    binding
                },
            )
        } else {
            vec![]
        };
        let return_type = self.eat(TokKind::Arrow).then(|| self.annotation());

        (name, type_params, parameters, return_type)
    }

    /// A parameter's name, optional `?` marker (`x?: T`), and maybe its type.
    pub(crate) fn binding(&mut self) -> Binding {
        let name = self.require_ident();
        let optional = self.eat(TokKind::Hook);
        let mut binding = Binding::new(self.hygiene_bind(name));
        binding.optional = optional;
        binding.annotation = self.eat(TokKind::Colon).then(|| self.annotation());
        binding
    }

    /// `...xs` inside a list literal: the `__spread(xs)` call it parses to.
    fn is_spread(e: &Expr) -> bool {
        matches!(e.kind(), ExprKind::Call(c)
            if c.arguments.len() == 1
                && matches!(c.left.kind(), ExprKind::Ident(i) if i.lexeme == "__spread"))
    }

    /// `[a, ...xs, ...ys, b]` as list concatenation, `[a] + xs + ys + [b]`:
    /// runs of plain items stay list literals and each spread joins as its
    /// list. A literal that opens with a spread copies it first
    /// (`[...xs, b]` is `xs.copy() + [b]`), so the result never aliases
    /// `xs` and `[] + xs` (which pushes `xs` as one item) never appears.
    // r[impl lina.list.spread]
    fn lower_spreads(&mut self, elements: Vec<Expr>, start: usize) -> Expr {
        let mut parts: Vec<Expr> = Vec::new();
        let mut run: Vec<Expr> = Vec::new();
        for e in elements {
            if Self::is_spread(&e) {
                if !run.is_empty() {
                    let lit = self.new_expr(Literal::Array(std::mem::take(&mut run)), start);
                    parts.push(lit);
                }
                let ExprKind::Call(c) = e.kind() else { unreachable!() };
                let inner = c.arguments[0].value.clone();
                if parts.is_empty() {
                    parts.push(self.method_call(inner, "copy", start));
                } else {
                    parts.push(inner);
                }
            } else {
                run.push(e);
            }
        }
        if !run.is_empty() {
            let lit = self.new_expr(Literal::Array(run), start);
            parts.push(lit);
        }
        let mut parts = parts.into_iter();
        let mut acc = parts.next().expect("a spread literal has a part");
        for p in parts {
            acc = self.new_expr(Evaluation::new(acc, EvaluationOp::Plus, p), start);
        }
        self.new_expr(Grouping::new(acc), start)
    }

    fn generator_call(&self, name: &str, values: Vec<Expr>, start: usize) -> Expr {
        self.new_expr(
            Call::new(
                self.new_expr(self.ident_at(name, start), start),
                values
                    .into_iter()
                    .map(|value| Argument { name: None, value })
                    .collect(),
            ),
            start,
        )
    }

    fn function(&mut self) -> Function {
        self.function_with(None)
    }

    /// A `fn` item -- or, with `prefix`, the same shape after a contextual
    /// keyword already consumed, its name prefixed (`notation x` is
    /// `fn __lit_x`).
    fn function_with(&mut self, prefix: Option<&str>) -> Function {
        self.tagged_function(prefix, &mut vec![])
    }

    fn tagged_function(&mut self, prefix: Option<&str>, attrs: &mut Vec<Attribute>) -> Function {
        let generator = self.generator_type.take();
        let place = self.generator_place.take();
        let f = self.ordinary_function_with(prefix, attrs);
        self.generator_type = generator;
        self.generator_place = place;
        f
    }

    fn ordinary_function_with(&mut self, prefix: Option<&str>, attrs: &mut Vec<Attribute>) -> Function {
        let start = self.next_start();
        let outer = std::mem::take(&mut self.param_prologue);
        let (name, mut type_params, mut parameters, return_type) = self.function_sig(true, prefix);
        let prologue = std::mem::replace(&mut self.param_prologue, outer);
        // `needs { Fs, net }` may sit before or after `where`/`ensures`
        // (r[impl lina.fx.fn-needs])
        let mut needs = self.fn_needs_clause();
        let (wheres, ensures) = self.contract_clauses();
        if needs.is_none() {
            needs = self.fn_needs_clause();
        }
        let pacts = match &needs {
            Some(names) => self.add_evidence(names, &mut type_params, &mut parameters),
            None => vec![],
        };
        if let Some(names) = &needs {
            attrs.push(Attribute {
                name: Ident::new("needs", name.location),
                args: names.iter().map(|n| n.lexeme.clone()).collect(),
            });
        }
        attrs.extend(self.tags());
        let body = if self.at(TokKind::LeftBrace) {
            let shown = match prefix {
                Some(p) => name.lexeme.strip_prefix(p).unwrap_or(&name.lexeme).to_string(),
                None => name.lexeme.clone(),
            };
            self.fn_names.push(shown);
            self.pact_fx_enter_fn(pacts, needs.is_some());
            let body = self.block();
            self.pact_fx_leave();
            self.fn_names.pop();
            body
        } else {
            self.error_here(MissingFunctionBody {
                src: self.src(),
                at: self.location(start).into(),
            });
            self.poison_expr(self.cursor())
        };
        while self.at(TokKind::At) && self.nth(1) == TokKind::Ident("refines") {
            attrs.push(self.attribute());
        }

        // r[impl lina.fn.pattern-param]
        let body = if prologue.is_empty() {
            body
        } else {
            let lets = prologue
                .into_iter()
                .map(|(pat, tmp)| {
                    let loc = pat.location();
                    Stmt::new(
                        Let {
                            left: pat,
                            annotation: None,
                            right: Expr::new(ExprKind::Ident(Ident::new(tmp.lexeme, loc)), loc),
                            else_branch: None,
                        }
                        .into(),
                        NodeId::new(),
                        loc,
                    )
                })
                .collect();
            let at = body.location();
            Expr::new(
                ExprKind::Block(Block {
                    body: lets,
                    yielded_expr: Some(body),
                }),
                at,
            )
        };
        Function {
            name,
            role: FnRole::Fn,
            type_params,
            parameters,
            wheres,
            ensures,
            return_type,
            body,
        }
    }

    /// Optional `where` (precondition) and `ensures` (postcondition) clauses on a `fn`
    /// declaration, accepted in either order before `{`:
    /// `fn f(x: int) -> int where x > 0 ensures result >= x { ... }`.
    /// Both words stay ordinary identifiers outside this signature-tail position.
    // r[impl lina.contract.where] r[impl lina.contract.ensures]
    pub(super) fn contract_clauses(&mut self) -> (Vec<Expr>, Vec<Expr>) {
        let mut wheres = vec![];
        let mut ensures = vec![];
        loop {
            if self.at(TokKind::Ident("where")) {
                wheres.extend(self.predicate_clause("where predicate"));
            } else if self.at(TokKind::Ident("ensures")) {
                ensures.extend(self.predicate_clause("ensures predicate"));
            } else {
                break;
            }
        }
        (wheres, ensures)
    }

    /// Parses one `where` or `ensures` keyword followed by a comma-separated run of bool
    /// predicates (`fn f(xs: [int]) where xs.len() > 2 ensures result >= 0 { ... }`).
    fn predicate_clause(&mut self, what: &'static str) -> Vec<Expr> {
        self.advance();
        let mut preds = vec![];
        loop {
            // a `{` where a predicate should be is the function's body arriving early
            if self.at(TokKind::LeftBrace) || !self.peek().starts_expr() {
                self.expected(what);
                break;
            }
            // `where xs { }` / `ensures result > 0 { }` -- like an `if` condition, a bare
            // `{` is the body, not a struct literal tail on the predicate, and `Juxta::Off`
            // keeps `where x > 0 ensures ...` from reading `0 ensures` as juxtaposition.
            preds.push(self.with_juxta(Juxta::Off, |p| p.struct_literals(false, Self::expr)));
            if !self.eat(TokKind::Comma) {
                break;
            }
        }
        preds
    }

    /// Parses a type-level `where` refinement clause (`where 1 <= it <= 65535`,
    /// `where it.len > 0`). Desugars chained comparisons (`lo <= x <= hi`) into
    /// `(lo <= x) && (x <= hi)`. Comma separation is disabled inside struct field
    /// and parameter lists so `,` continues to delimit siblings.
    // r[impl lina.blood3.refinements]
    fn refinement_clause(&mut self, allow_commas: bool) -> Vec<Expr> {
        if !self.at(TokKind::Ident("where")) {
            return vec![];
        }
        self.advance();
        let mut preds = vec![];
        loop {
            if self.at(TokKind::LeftBrace) || !self.peek().starts_expr() {
                self.expected("refinement predicate");
                break;
            }
            let expr = self.with_juxta(Juxta::Off, |p| p.struct_literals(false, Self::expr));
            preds.push(Self::desugar_chained_cmp(expr));
            if !allow_commas || !self.eat(TokKind::Comma) {
                break;
            }
        }
        preds
    }

    fn desugar_chained_cmp(expr: Expr) -> Expr {
        let loc = expr.location();
        match expr.kind().clone() {
            ExprKind::Logical(l) => Expr::new(
                ExprKind::Logical(Logical::new(
                    Self::desugar_chained_cmp(l.left),
                    l.op,
                    Self::desugar_chained_cmp(l.right),
                )),
                loc,
            ),
            ExprKind::Equality(eq) => match eq.left.kind().clone() {
                ExprKind::Equality(inner) => {
                    let mid = inner.right.clone();
                    let lhs = Self::desugar_chained_cmp(eq.left);
                    let rhs = Expr::new(ExprKind::Equality(Equality::new(mid, eq.op, eq.right)), loc);
                    Expr::new(ExprKind::Logical(Logical::new(lhs, LogicalOp::And, rhs)), loc)
                }
                _ => expr,
            },
            _ => expr,
        }
    }

    fn closure(&mut self) -> Expr {
        let generator = self.generator_type.take();
        let place = self.generator_place.take();
        let closure = self.ordinary_closure();
        self.generator_type = generator;
        self.generator_place = place;
        closure
    }

    fn ordinary_closure(&mut self) -> Expr {
        let start = self.next_start();
        if self.eat(TokKind::DoublePipe) {
            let return_type = self.eat(TokKind::Arrow).then(|| self.closure_return());
            let body = self.expr();
            return self.new_expr(
                Closure {
                    parameters: vec![],
                    body,
                    return_type,
                },
                start,
            );
        }
        self.bump(TokKind::Pipe);
        // A parameter may be a pattern, as `let (i, r) = p` and
        // `for (i, r) in` already allow. `|(i, r)| body` desugars to a
        // synthetic `__pN` parameter plus a `let (i, r) = __pN` prologue,
        // so lowering only ever sees ident parameters. The param parses
        // one pattern atom: a top-level `|` is the closing delimiter, so
        // an or-pattern param needs its own parens (`|(A | B)|`).
        // r[impl lina.closure.pattern-param]
        let params = self.list(
            TokKind::Pipe,
            |k| matches!(k, TokKind::Ident(_) | TokKind::LeftParenthesis | TokKind::TripleDot),
            |p| {
                let rest = p.eat(TokKind::TripleDot);
                let (pat, optional) = if p.at(TokKind::LeftParenthesis) {
                    (p.match_pat_atom(), false)
                } else {
                    let id = p.require_ident();
                    let opt = !rest && p.eat(TokKind::Hook);
                    (Pat::new(PatKind::Ident(id.clone()), id.location), opt)
                };
                let annotation = p.eat(TokKind::Colon).then(|| {
                    p.no_union = true;
                    let ann = p.annotation();
                    p.no_union = false;
                    ann
                });
                let default = if !rest && p.eat(TokKind::Equal) {
                    Some(p.expr())
                } else {
                    None
                };
                (pat, annotation, default, optional, rest)
            },
        );
        let return_type = self.eat(TokKind::Arrow).then(|| self.closure_return());
        let mut body = self.expr();
        let mut parameters = vec![];
        let mut prologue = vec![];
        for (i, (pat, annotation, right, optional, rest)) in params.into_iter().enumerate() {
            if pat.as_ident().is_some() {
                parameters.push(Binding { left: pat, right, annotation, optional, rest, wheres: vec![] });
                continue;
            }
            let tmp = self.ident_at(format!("__p{}", i + 1), start);
            parameters.push(Binding {
                left: Pat::new(PatKind::Ident(tmp.clone()), pat.location()),
                right,
                annotation,
                optional,
                rest,
                wheres: vec![],
            });
            let loc = pat.location();
            prologue.push(Stmt::new(
                Let {
                    left: pat,
                    annotation: None,
                    right: self.new_expr(tmp, start),
                    else_branch: None,
                }
                .into(),
                NodeId::new(),
                loc,
            ));
        }
        if !prologue.is_empty() {
            body = self.new_expr(
                Block {
                    body: prologue,
                    yielded_expr: Some(body),
                },
                start,
            );
        }
        self.new_expr(
            Closure {
                parameters,
                body,
                return_type,
            },
            start,
        )
    }

    /// A closure's `-> T`: the body follows bare and may open with `|`, so a
    /// union return type needs parentheses (r[impl lina.union.syntax]).
    fn closure_return(&mut self) -> Annotation {
        self.no_union = true;
        let ann = self.annotation();
        self.no_union = false;
        ann
    }

    fn break_stmt(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Break);
        let expr = self.optional_expr();
        self.new_expr(Break::new(expr), start)
    }

    fn collect(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Collect);
        let expr = self.expr();
        self.new_expr(Collect::new(expr), start)
    }

    fn continue_expr(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Continue);
        self.new_expr(ExprKind::Continue(Continue), start)
    }

    fn return_expr(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Return);
        let expr = self.optional_expr();
        self.new_expr(Return::new(expr), start)
    }

    fn raise_expr(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Raise);
        let value = self.expr();
        self.new_expr(Raise::new(value), start)
    }

    fn loop_expr(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Loop);
        let body = self.block_body();
        self.new_expr(Loop::new(body), start)
    }

    fn while_expr(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::While);
        let (binding, header) = self.condition();
        let body = self.block_body();
        self.new_expr(
            While {
                header,
                body,
                binding,
            },
            start,
        )
    }

    fn for_in(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::For);

        let binding = self.pattern();
        self.expect(TokKind::In);
        let iterator = self.iter_target();
        let body = self.block_body();
        self.new_expr(For::new(binding, iterator, body), start)
    }

    /// The `for x in <this>` — an expr plus an optional `..`/`..=` range
    /// tail, with juxtaposition disarmed (`for x in xs y` -- `y` is the
    /// body, not `xs(y)`) and struct literals off (`for x in P {` --
    /// `{` opens the body, not `P`'s fields). Shared by `for` loops and
    /// the clauses of a `[e for x in xs]` comprehension.
    fn iter_target(&mut self) -> Expr {
        self.with_sign_continues(false, |p| p.iter_target_inner())
    }

    fn iter_target_inner(&mut self) -> Expr {
        self.with_juxta(Juxta::Off, |p| {
            p.struct_literals(false, |p| {
                let iterator = p.expr();
                let inclusive = p.at(TokKind::DoubleDotEqual);
                if !p.infix_binds() || (!inclusive && !p.at(TokKind::DoubleDot)) {
                    return iterator;
                }
                p.advance();
                let start = iterator.span().start();
                let end = p.expr();
                p.new_expr(Range::new(iterator, end, inclusive), start)
            })
        })
    }

    // r[impl lina.array.comprehension]
    /// The `for x in xs …` tail of a `[head for x in xs]` comprehension
    /// — the head expr is already parsed. Clauses apply in order, each
    /// `for` nesting a loop and each `if` guarding what follows. The
    /// desugar rides `collect`: `[e for x in xs if p]` is
    /// `for x in xs { if p { collect e } }`; a second `for` collects
    /// the inner loop's list and flattens one level per extra clause —
    /// `for x in a { collect (for y in b { collect e }) }.flatten()`,
    /// which is Python's nesting order.
    ///
    /// `start` is the opening `[` — the loop the comprehension becomes
    /// spans the whole bracket, not just its head, so a `check` named
    /// by its expression's snippet reads `[e for x in xs].all(..)` and
    /// a hover on `for` lights the bracket. The caller re-spans the
    /// node once the `]` is eaten.
    fn list_comprehension(
        &mut self,
        mut head: Expr,
        start: usize,
        head_tok: usize,
        head_clean: bool,
    ) -> Expr {
        enum Clause {
            For(Pat, Expr),
            If(Option<Pat>, Expr),
        }
        let bound_before = self.hygiene.bound.len();
        let mut clauses = vec![];
        loop {
            if self.eat(TokKind::For) {
                let binding = self.pattern();
                self.expect(TokKind::In);
                clauses.push(Clause::For(binding, self.iter_target()));
            } else if self.eat(TokKind::If) {
                let (binding, condition) = self.condition();
                clauses.push(Clause::If(binding, condition));
            } else {
                break;
            }
        }
        // r[impl lina.macro.hygiene]
        // In `[head for x in xs]`, `head` was parsed before `for x` bound `x`.
        // Inside a macro template, `hygiene_bind` records the clause bindings
        // while parsing `clauses`, so `head` saw them unrenamed while the loop
        // renamed them to `x·N`. Re-parse `head` once with those bindings in
        // scope (zero cost outside macro templates, where `bound` never grows).
        if head_clean && self.hygiene.bound.len() > bound_before {
            let end = self.next;
            self.next = head_tok;
            head = self.struct_literals(true, Self::expr);
            self.next = end;
        }
        if !self.at(TokKind::RightSquare) {
            // `[e for x in xs, y]` — clauses end the bracket; report
            // and let the caller's sequence recover the rest.
            self.expected("]");
        }
        let hloc = head.location();
        let mut body = Expr::new(Collect::new(head).into(), hloc);
        // `emits` — the folded body's leaf `collect`s into the
        // enclosing loop. A `for` clause consumes the emitter as its
        // own body, or — once a `for` has wrapped it — `collect`s the
        // produced list (threaded under `if`s by `collect_at_leaf`).
        let mut emits = true;
        let mut depth = 0usize;
        for clause in clauses.into_iter().rev() {
            body = match clause {
                Clause::For(binding, iterator) => {
                    if !emits {
                        body = self.collect_at_leaf(body);
                    }
                    emits = false;
                    depth += 1;
                    self.new_expr(For::new(binding, iterator, body), start)
                }
                Clause::If(binding, condition) => self.new_expr(
                    If {
                        condition,
                        main_body: body,
                        else_expr: None,
                        binding,
                    },
                    start,
                ),
            };
        }
        // each `for` past the first wrapped a produced list — flatten
        // it back out, one `.flatten()` per extra clause.
        for _ in 1..depth {
            let at = body.location();
            let dot = Expr::new(
                Access::Dot {
                    left: body,
                    right: Expr::new(Ident::new("flatten", at).into(), at),
                    kind: AccessKind::Direct,
                }
                .into(),
                at,
            );
            body = Expr::new(Call::new(dot, vec![]).into(), at);
        }
        body
    }

    /// `collect <body>` with the `collect` pushed to the leaf of any
    /// `if` chain — `for x if p` collects the produced list only when
    /// `p` holds, never an `Option`.
    fn collect_at_leaf(&mut self, body: Expr) -> Expr {
        let at = body.location();
        match body.into_kind() {
            ExprKind::If(mut if_) => {
                if_.main_body = self.collect_at_leaf(if_.main_body);
                Expr::new(if_.into(), at)
            }
            kind => Expr::new(Collect::new(Expr::new(kind, at)).into(), at),
        }
    }

    fn if_expr(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::If);
        let (binding, condition) = self.condition();
        let main_body = self.block_body();
        let else_expr = self.eat(TokKind::Else).then(|| self.block_body());
        self.new_expr(
            If {
                condition,
                main_body,
                else_expr,
                binding,
            },
            start,
        )
    }

    /// What an `if` or a `while` tests, along with the pattern when it's a `let` binding.
    fn condition(&mut self) -> (Option<Pat>, Expr) {
        let binding = self.eat(TokKind::Let).then(|| {
            let binding = self.pattern();
            self.expect(TokKind::Equal);
            binding
        });
        // what follows the condition is the body, never an argument —
        // `if c "heads" else "tails"` can't read `"heads"` as `c("heads")`
        let condition = self.with_sign_continues(false, |p| {
            p.with_juxta(Juxta::Off, |p| p.struct_literals(false, Self::expr))
        });

        // a trailing `= 5` means the user reached for another language's syntax --
        // catch it before the body parse swallows the token. the rest of the condition gets
        // taken too (so the body still parses) and the whole thing is poison
        let (msg, label) = match self.peek() {
            TokKind::Equal if binding.is_none() => {
                ("invalid assignment in a condition", "did you mean `==`?")
            }
            _ => return (binding, condition),
        };
        self.reject(Misdirection {
            src: self.src(),
            at: self.next_location().into(),
            msg: msg.into(),
            label: label.into(),
        });
        self.struct_literals(false, Self::expr);
        (binding, self.poison_expr(condition.span().start()))
    }

    /// After a `match` head: a `{ name = value` right where the arms should start is a struct
    /// literal that needs parentheses (`match (P { a = 1 }) { .. }`) -- a bare `P { .. }` there
    /// would be ambiguous with the arms' own `{`, as in Rust. (Only for `match`: an `if`/`while`
    /// body may legitimately begin `name = value`.)
    fn head_struct_literal_hint(&mut self, from: Option<usize>) {
        if self.at(TokKind::LeftBrace)
            && matches!(self.nth(1), TokKind::Ident(_))
            && self.nth(2) == TokKind::Equal
        {
            self.error(Misdirection {
                src: self.src(),
                // from the keyword when we have it, so this reads before the
                // statement-level errors the stray braces set off
                at: from
                    .map_or_else(|| self.next_location(), |f| self.location(f))
                    .into(),
                msg: "struct literals need parentheses here".into(),
                label: "wrap the struct literal in `( )`; a `{` here starts the body".into(),
            });
        }
    }

    fn match_expr(&mut self) -> Expr {
        self.with_sign_continues(false, Self::match_inner)
    }

    fn match_inner(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Match);
        // `match move expr { ... }`: contextual consuming match for linear values.
        // Guard against `match move { ... }` where `move` is a local binding name.
        // r[impl lina.blood4.consumption]
        let is_match_move = self.peek() == TokKind::Ident("move")
            && self.nth(1).starts_expr()
            && !matches!(self.nth(1), TokKind::LeftBrace)
            && !self.meta_at(1).newline;
        if is_match_move {
            self.advance();
        }
        let expr = self.struct_literals(false, Self::expr);
        self.head_struct_literal_hint(Some(start));
        let mut panic_terminator = false;
        let members = if self.expect(TokKind::LeftBrace) {
            self.sequence(
                TokKind::RightBrace,
                |kind| kind == TokKind::Bang || kind.starts_pattern(),
                |p| {
                    if p.eat(TokKind::Bang) {
                        panic_terminator = true;
                        p.eat(TokKind::Comma);
                        // nothing comes after the `!`
                        if !p.at(TokKind::RightBrace) {
                            p.expect(TokKind::RightBrace);
                        }
                        return None;
                    }
                    if p.at(TokKind::DoubleLeftCaret) {
                        let arm_start = p.next_start();
                        return Some(p.bit_match_arm(arm_start));
                    }
                    p.range_guards.clear();
                    p.range_pats = true;
                    let pattern = p.pattern();
                    p.range_pats = false;
                    let user_guard = p.eat(TokKind::If).then(|| p.expr());
                    // r[impl lina.match.range] a range pattern's bounds check
                    // runs before the arm's own guard
                    let mut guards = std::mem::take(&mut p.range_guards);
                    guards.extend(user_guard);
                    let guard = guards.into_iter().reduce(|a, b| {
                        let at = a.span().start();
                        p.new_expr(Logical::new(a, LogicalOp::And, b), at)
                    });
                    p.expect(TokKind::FatArrow);
                    let body_is_block = p.at(TokKind::LeftBrace);
                    let body = p.expr();
                    // block-bodied arms can omit the trailing comma
                    if !p.eat(TokKind::Comma) && !body_is_block && !p.at(TokKind::RightBrace) {
                        p.expect(TokKind::Comma);
                    }
                    Some(MatchCase::new(pattern, guard, body))
                },
            )
        } else {
            vec![]
        };
        let members = members.into_iter().flatten().collect();
        let match_expr = self.new_expr(Match::new(expr, members, panic_terminator), start);
        if is_match_move {
            self.linear_meta.insert_match_move(match_expr.id());
        }
        match_expr
    }

    fn null_coalecence(&mut self) -> Expr {
        let start = self.next_start();
        let mut expr = self.binary(0);
        loop {
            if !self.infix_continues() {
                return expr;
            }
            expr = if self.eat(TokKind::DoubleHook) {
                // `a ?? b ?? c` stays right-nested: the second `??` is
                // inside the fallback's own expr
                let value = self.expr();
                self.new_expr(Coalescence::new(expr, value), start)
            } else if self.eat(TokKind::Absolve) {
                let handler = self.expr();
                self.new_expr(Absolve::new(expr, handler), start)
            } else if self.eat(TokKind::Catch) {
                let (binding, handler) = self.parse_catch_handler();
                self.new_expr(Catch::new(false, expr, binding, handler), start)
            } else {
                return expr;
            };
            // A block-ended trailer hands the chain back to `binary_ops`, so an
            // infix after the `}` binds the trailer's value, not the handler:
            // `f() absolve |e| { d } == v` is `(f() absolve |e| { d }) == v`.
            expr = self.binary_ops(expr, 0, start);
        }
    }

    /// `try { ... } catch [|e|] handler` — inline error boundary where `?` and
    /// `raise` inside the block jump straight to `handler` in the enclosing frame.
    fn try_expr(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::Try);
        let body = self.block();
        self.expect(TokKind::Catch);
        let (binding, handler) = self.parse_catch_handler();
        self.new_expr(Catch::new(true, body, binding, handler), start)
    }

    /// Parse `[|e|] handler` after a `catch` token (`|_|` discards the error).
    fn parse_catch_handler(&mut self) -> (Option<Ident>, Expr) {
        let binding = if self.eat(TokKind::Pipe) {
            let ident = if self.eat(TokKind::Ident("_")) {
                None
            } else {
                Some(self.require_ident())
            };
            self.expect(TokKind::Pipe);
            ident
        } else {
            None
        };
        let handler = self.expr();
        (binding, handler)
    }

    /// Precedence climbing over the binary operators. `min_power` is the loosest operator this
    /// call may take; anything looser belongs to the caller.
    fn binary(&mut self, min_power: u8) -> Expr {
        let start = self.next_start();
        let left = self.unary();
        self.binary_ops(left, min_power, start)
    }

    /// The infix loop of `binary`, split out so a `??`/`absolve` trailer can hand
    /// its result back to the chain once its handler ends.
    fn binary_ops(&mut self, mut left: Expr, min_power: u8, start: usize) -> Expr {
        // only looser operators can follow an `in`, which doesn't chain
        let mut max_power = u8::MAX;
        loop {
            // A `%` reaching here is infix modulo — spaced `a % b` or glued
            // `a%b`, the same `mod` the word spells, so it takes `mod`'s
            // power: `a * b % c` is `(a * b) mod c` and `a % b % c` chains
            // left. Postfix `x%` hugs its operand and already folded as
            // `Percent::of(x)` in `chain_accesses`.
            if self.at(TokKind::Percent)
                && self.infix_continues()
                && (min_power..max_power).contains(&7)
            {
                self.advance();
                let right = self.binary(8);
                left = self.op_expr(BinaryOp::Eval(EvaluationOp::Modulo), left, right, start);
                continue;
            }
            // `a rem b` spells today's `mod` (the remainder keeps the left side's
            // sign) on purpose; `mod` with a left side that may be negative warns,
            // `rem` does not. Same power as `mod` (r[impl lina.op.rem])
            if matches!(self.peek(), TokKind::Ident("rem"))
                && self.infix_continues()
                && (min_power..max_power).contains(&7)
            {
                self.advance();
                let right = self.binary(8);
                left = self.op_expr(BinaryOp::Eval(EvaluationOp::Modulo), left, right, start);
                continue;
            }
            // in a comma-optional sequence a `-` glued to a number opens
            // the next element: `[0 -1]` is `[0, -1]`, while `a - 1`
            // and `a -x` keep the infix read
            if self.juxta == Juxta::Comma && self.glued_minus() {
                break;
            }
            // a page's own glyph, `infix ⊛ = combine;`: `a ⊛ b` is
            // `combine(a, b)`, binding like `*` (r[impl lina.op.glyph-decl])
            if let TokKind::Invalid(g) = self.peek()
                && self.infix_continues()
                && (min_power..max_power).contains(&7)
                && let Some(f) = user_glyph(g)
            {
                let at = self.next_location();
                self.advance();
                let right = self.binary(8);
                let callee = self.new_expr(Ident::new(f, at), start);
                left = self.new_expr(
                    Call::new(
                        callee,
                        vec![
                            Argument { name: None, value: left },
                            Argument { name: None, value: right },
                        ],
                    ),
                    start,
                );
                continue;
            }
            // `v is Bike`: a type test, binding like `==` (r[impl lina.union.is])
            if self.at(TokKind::Ident("is"))
                && self.infix_binds()
                && self.nth(1).starts_annotation()
                && (min_power..max_power).contains(&2)
            {
                self.advance();
                let ty = self.annotation();
                left = self.new_expr(Is::new(left, ty), start);
                continue;
            }
            // Gleam #4 glued `|>` pipeline operator belongs to `parse_pipeline`,
            // never bitwise OR (`|`).
            if self.is_pipeline_op() {
                break;
            }
            let Some((op, power)) = BinaryOp::of(self.peek()) else {
                break;
            };
            // r[impl lina.stmt.double-pipe]
            // After a left operand, `||` continues the expression across a newline.
            // Where a new expression is expected, prefix `||` still opens a closure,
            // and so does a line that starts `|| {` or `|| ->`: a closure body or
            // its return type, never the right side of an OR (`let i = 0` then
            // `|| { 1 }` is a statement of its own).
            let continues = self.infix_continues()
                || (self.at(TokKind::DoublePipe)
                    && !matches!(self.nth(1), TokKind::LeftBrace | TokKind::Arrow));
            if !(min_power..max_power).contains(&power) || !continues {
                break;
            }
            self.advance();
            let right = self.binary(power + 1);
            if matches!(op, BinaryOp::In(_)) {
                max_power = power;
            }
            left = self.op_expr(op, left, right, start);
        }
        left
    }

    /// Builds the expr `left op right`, `op` as [`BinaryOp::of`] classified it.
    fn op_expr(&mut self, op: BinaryOp, left: Expr, right: Expr, start: usize) -> Expr {
        match op {
            BinaryOp::Logical(op) => self.new_expr(Logical::new(left, op, right), start),
            BinaryOp::Equality(op) => self.new_expr(Equality::new(left, op, right), start),
            BinaryOp::In(condition) => self.new_expr(In::new(left, right, condition), start),
            BinaryOp::Eval(op) => self.new_expr(Evaluation::new(left, op, right), start),
            BinaryOp::PlusMinus => self.plus_minus(left, right, start),
            // r[impl lina.query.zset.join-op]
            // `a ⋈ b` is `a.natural_join(b)`: the natural join of two Z-sets
            // (or of two streams, step by step). `join(df, other, on, how)` was
            // taken by `std::polars`, so the method has a name of its own.
            BinaryOp::Join => {
                let at = self.location(start);
                let callee = self.new_expr(
                    Access::Dot {
                        left,
                        right: self.new_expr(Ident::new("natural_join", at), start),
                        kind: AccessKind::Direct,
                    },
                    start,
                );
                self.new_expr(Call::new(callee, vec![Argument { name: None, value: right }]), start)
            }
        }
    }

    /// `x ± y` desugars uniformly to `Interval::tol(x, y)`. Whether the
    /// tolerance is relative (`Percent`) or absolute (a number/quantity) is
    /// decided purely by `y`'s type, so `100 ± 10%`, `100 ± (10%)`, and
    /// `let t = 10%; 100 ± t` are completely identical.
    /// r[impl lina.interval.literal]
    fn plus_minus(&mut self, left: Expr, right: Expr, start: usize) -> Expr {
        let interval = self.new_expr(Ident::synthetic("Interval"), start);
        let path = self.new_expr(
            Access::DoubleColon {
                left: interval,
                right: Ident::synthetic("tol"),
            },
            start,
        );
        self.new_expr(
            Call::new(
                path,
                vec![
                    Argument {
                        name: None,
                        value: left,
                    },
                    Argument {
                        name: None,
                        value: right,
                    },
                ],
            ),
            start,
        )
    }

    fn unary(&mut self) -> Expr {
        let start = self.next_start();
        if self.eat(TokKind::Ampersand) {
            let place = self.unary();
            return self.generator_call("__borrow_place", vec![place], start);
        }
        // `move expr` — contextual prefix explicit move for linear values.
        // Guarded against `move(args)` so existing bare function calls named
        // `move` keep parsing unchanged.
        // r[impl lina.blood4.consumption]
        if self.peek() == TokKind::Ident("move")
            && self.nth(1).starts_expr()
            && !self.meta_at(1).newline
            && self.nth(1) != TokKind::LeftParenthesis
        {
            self.advance();
            let operand = self
                .nested(Self::unary)
                .unwrap_or_else(|| self.poison_expr(self.cursor()));
            self.linear_meta.insert_move(operand.id());
            return operand;
        }
        // `await expr` — contextual prefix await, binding like unary minus so
        // `await foo.bar()` awaits the call and `(await foo()).bar()` chains.
        if self.peek() == TokKind::Ident("await")
            && self.nth(1).starts_expr()
            && !self.meta_at(1).newline
        {
            self.advance();
            let operand = self
                .nested(Self::unary)
                .unwrap_or_else(|| self.poison_expr(self.cursor()));
            return self.generator_call("__await", vec![operand], start);
        }

        // `∑ xs` -- a reduction is the big form of its operator, and desugars to
        // the method it names on the operand: `∑` `.sum()`, `∏` `.product()`,
        // `⨅` `.inf()` (meet: all/min), `⨆` `.sup()` (join: any/max). It binds
        // like a unary minus, so `∑ xs.map(f)` reduces the mapped list and
        // `⨆⨅ (m == p)` nests. A direction after the glyph reduces a tensor
        // along it: `∑→ m` is `m.sum_dim(1)` (each row to one number), `∑↓ m`
        // is `m.sum_dim(0)`.
        if let Some(method) = reduce_method(self.peek()) {
            self.advance();
            let along = match self.peek() {
                TokKind::RightArrow => Some(1),
                TokKind::DownArrow => Some(0),
                _ => None,
            };
            if along.is_some() {
                self.advance();
            }
            // `⨆ for ln in LINES { … collect … }`: a keyword expression is the whole
            // operand; anything else binds like a unary minus does
            let operand = if matches!(
                self.peek(),
                TokKind::For
                    | TokKind::If
                    | TokKind::Match
                    | TokKind::Try
                    | TokKind::Loop
                    | TokKind::While
                    | TokKind::LeftBrace
            ) {
                self.expr()
            } else {
                self.nested(Self::unary)
                    .unwrap_or_else(|| self.poison_expr(self.cursor()))
            };
            let at = self.location(start);
            let (name, args) = match along {
                Some(dim) => (
                    format!("{method}_dim"),
                    vec![Argument {
                        name: None,
                        value: self.new_expr(ExprKind::Literal(Literal::Int(dim)), start),
                    }],
                ),
                None => (method.to_string(), vec![]),
            };
            let callee = self.new_expr(
                Access::Dot {
                    left: operand,
                    right: self.new_expr(Ident::new(&name, at), start),
                    kind: AccessKind::Direct,
                },
                start,
            );
            return self.new_expr(Call::new(callee, args), start);
        }
        // r[impl lina.query.zset.stream-ops]
        // `∫ s`, `∇ s`, `Δ s`, `z⁻¹ s`: a prefix stream operator calls the
        // stream method its glyph names (`lex::STREAM_OPS`) and binds like a
        // unary minus, so `∫ s.map(q)` integrates the mapped stream. With no
        // operand after it (`Δ⁻¹ ∘ Δ`, `(∇)`, the end of a line) the glyph is
        // that method as a function value, `__stream_integrate`.
        if let TokKind::StreamOp(glyph) = self.peek() {
            let method = crate::lex::stream_op_method(glyph).unwrap_or("integrate");
            self.advance();
            let at = self.location(start);
            if !self.peek().starts_expr() || !self.infix_binds() {
                // the generic `__stream_<method>` of `library/src/group.mim`,
                // so the function takes a stream of any group
                // r[impl lina.group.stream]
                return self.new_expr(Ident::new(format!("__stream_{method}"), at), start);
            }
            let saved = std::mem::replace(&mut self.stream_from, true);
            let operand = self
                .nested(Self::unary)
                .unwrap_or_else(|| self.poison_expr(self.cursor()));
            self.stream_from = saved;
            // r[impl lina.group.affine.from]
            // `∫ c from p`, `Δ⁻¹ c from p`, `∇ s from p`, `z⁻¹ s from p`: the
            // value before step 0, which is the zero when no `from` names
            // it. A stream of posts has no zero, so there it is required.
            if self.peek() == TokKind::Ident("from") && !self.at_line_start() {
                let from_at = self.next_location();
                self.advance();
                let first = self
                    .nested(Self::unary)
                    .unwrap_or_else(|| self.poison_expr(self.cursor()));
                if method == "forward_difference" {
                    self.error(Misdirection {
                        src: self.src(),
                        at: from_at.into(),
                        msg: "`Δ s` reads no step before the first, so it takes no `from`".into(),
                        label: "`from` names the start of `∫`, `Δ⁻¹`, `∇` or `z⁻¹`".into(),
                    });
                }
                let at = self.location(start);
                let callee = self.new_expr(
                    Access::Dot {
                        left: operand,
                        right: self.new_expr(Ident::new(format!("{method}_from"), at), start),
                        kind: AccessKind::Direct,
                    },
                    start,
                );
                let arg = Argument { name: None, value: first };
                return self.new_expr(Call::new(callee, vec![arg]), start);
            }
            return self.method_call(operand, method, start);
        }
        // `↑ x` — the old prefix spelling. Directions follow their
        // operand now (`x↑`), so a direction glyph here is a mistake to
        // name, not a form to parse.
        if matches!(
            self.peek(),
            TokKind::RightArrow
                | TokKind::LeftArrow
                | TokKind::UpArrow
                | TokKind::DownArrow
                | TokKind::CircledDot
                | TokKind::CircledTimes
                | TokKind::Rewind
                | TokKind::FastForward
        ) {
            self.error(Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: "a direction follows its operand".into(),
                label: "write `x↑`, not `↑x`".into(),
            });
            self.advance();
            return self
                .nested(Self::unary)
                .unwrap_or_else(|| self.poison_expr(self.cursor()));
        }
        let operator = if self.at(TokKind::NotWord) {
            UnaryOp::Not
        } else if let Ok(op) = self.peek().try_into() {
            op
        } else {
            let base = self.fstring();
            return self.power(base, start);
        };
        self.advance();
        // `----...` recurses here without passing back through `expr`
        let right = self
            .nested(Self::unary)
            .unwrap_or_else(|| self.poison_expr(self.cursor()));
        self.new_expr(Unary::new(operator, right), start)
    }

    /// `base ^ e`: the power binds tighter than a unary minus and than `*`,
    /// and groups to the right, so `-x^2` is `-(x^2)` and `2^3^2` is `2^9`.
    /// The exponent is a unary operand, so `2^-1` reads. r[impl lina.op.pow]
    fn power(&mut self, base: Expr, start: usize) -> Expr {
        if !self.at(TokKind::Caret) || !self.infix_continues() {
            return base;
        }
        self.advance();
        let exp = self
            .nested(Self::unary)
            .unwrap_or_else(|| self.poison_expr(self.cursor()));
        self.new_expr(Evaluation::new(base, EvaluationOp::Pow, exp), start)
    }

    fn fstring(&mut self) -> Expr {
        /// Parses the expression inside a `{...}`. It gets a parser of its own, on the
        /// interpolation's slice of the real source.
        fn interpolation<'s>(
            outer: &mut Parser<'s>,
            body: &'s str,
            offset: usize,
            template: Option<(Location, u32)>,
        ) -> Expr {
            let lexer = Lexer::new(body, outer.file_id, outer.file_name.clone())
                .with_shadowed(crate::lex::shadow_at(&outer.shadow, offset))
                .with_template_notations(outer.template_notations.clone());
            let relocate = template.map(|(at, _)| at);
            let mut parser = Parser::with_src_at(lexer.with_offset(offset), outer.src(), relocate);
            // nested f-strings would otherwise restart the depth guard
            parser.depth = outer.depth;
            // a hole sees the handlers in scope: `f"{Clock::now()}"` inside
            // a `needs { Clock }` fn (r[impl lina.fx.pact-effect])
            parser.pact_fx = outer.pact_fx.clone();
            // r[impl lina.macro.hygiene]
            // a macro template's f-string names the template's own locals
            if let Some((_, mark)) = template {
                parser.adopt_template(&outer.hygiene, mark);
            }
            let expr = parser.expr();
            if !parser.at(TokKind::Eof) {
                parser.error(parser.unexpected_token());
            }
            outer.errors.extend(parser.errors);
            // units written inside the interpolation belong to the whole file's ast
            outer.quantities.extend(parser.quantities);
            outer.quantity_units.extend(parser.quantity_units);
            outer.directions.extend(parser.directions);
            expr
        }
        // `{` and `}` join the quote-chars so chompy's unescape resolves `\{` -> `{` and
        // `\}` -> `}` (the brace-escape form, sibling to `{{`/`}}`).
        fn unescape(literal: &str) -> FStringPart {
            FStringPart::Literal(crate::lex::unescape_str(literal, &['"', '{', '}']))
        }

        let start = self.next_start();
        if let TokKind::Tagged(tag, body) = self.peek() {
            // r[impl lina.str.tagged]
            // `tag"…"` lowers to `__lit_tag("…")`: a prelude native the host
            // registers per tag (`pat`, `keys`, …), so the literal is checked at
            // compile time by that native's validator and typed by its return.
            // The string argument keeps the quoted span, so a validator's fault
            // lands inside the literal; the callee spans the whole literal.
            let (tag, body) = (tag.to_string(), body.to_string());
            self.advance();
            let end = self.cursor();
            let quote = start + tag.len();
            let callee = self.new_expr(
                Ident::new(
                    format!("__lit_{tag}"),
                    Location::new(self.file_id, Span::new(start, quote)),
                ),
                start,
            );
            let value = Expr::new(
                ExprKind::Literal(Literal::String(crate::lex::unescape_str(&body, &['"']))),
                Location::new(self.file_id, Span::new(quote, end)),
            );
            let expr = self.new_expr(
                Call::new(callee, vec![Argument { name: None, value }]),
                start,
            );
            return self.chain_accesses(expr);
        }
        if matches!(self.peek(), TokKind::TString(_) | TokKind::TaggedTemplate(..)) {
            // r[impl lina.str.template]
            // `t"a {x} b {y} c"` lowers to:
            //   `Template::of("a ").hole("x", x, " b ").hole("y", y, " c")`
            // `tag"a {x} b"` (when `notation tag(t: Template)`) lowers to:
            //   `__lit_tag(Template::of("a ").hole("x", x, " b "))`
            // Each `.hole` takes its own generic `T`, so holes of different
            // types coexist cleanly and nothing stringifies until rendered.
            let (tag_opt, content) = match self.peek() {
                TokKind::TString(c) => (None, c),
                TokKind::TaggedTemplate(tag, c) => (Some(tag.to_string()), c),
                _ => unreachable!(),
            };
            let template =
                (self.meta_at(0).mark != 0).then(|| (self.next_location(), self.meta_at(0).mark));
            self.advance();
            let content_start = match &tag_opt {
                Some(t) => start + t.len() + 1,
                None => start + 2,
            };

            let mut head: Option<String> = None;
            let mut holes: Vec<(String, Expr, String)> = vec![];
            let mut literal = String::new();
            let mut at = 0;
            while let Some(c) = content[at..].chars().next() {
                at += c.len_utf8();
                let rest = &content[at..];
                match c {
                    '\\' => {
                        literal.push(c);
                        if let Some(escaped) = rest.chars().next() {
                            literal.push(escaped);
                            at += escaped.len_utf8();
                        }
                    }
                    '{' | '}' if rest.starts_with(c) => {
                        literal.push(c);
                        at += 1;
                    }
                    '{' => {
                        let chunk = crate::lex::unescape_str(&literal, &['"', '{', '}']);
                        literal.clear();
                        if head.is_none() {
                            head = Some(chunk);
                        } else if let Some(last) = holes.last_mut() {
                            last.2 = chunk;
                        }
                        let Some(end) = interp_end(rest) else {
                            let open = content_start + at - 1;
                            let at_loc = template.map_or_else(
                                || Location::new(self.file_id, Span::new(open, open + 1)),
                                |(at, _)| at,
                            );
                            self.error(UnterminatedFStringExpr {
                                src: self.src(),
                                at: at_loc.into(),
                            });
                            break;
                        };
                        let raw_expr = rest[..end].trim().to_string();
                        let expr =
                            interpolation(self, &rest[..end], content_start + at, template);
                        holes.push((raw_expr, expr, String::new()));
                        at += end + 1;
                    }
                    _ => literal.push(c),
                }
            }
            let tail = crate::lex::unescape_str(&literal, &['"', '{', '}']);
            let head_str = match head {
                Some(h) => {
                    if let Some(last) = holes.last_mut() {
                        last.2 = tail;
                    }
                    h
                }
                None => tail,
            };

            let tpl_ident = self.new_expr(Ident::new("Template", self.location(start)), start);
            let of_ident = Ident::new("of", self.location(start));
            let of_callee = self.new_expr(
                Access::DoubleColon {
                    left: tpl_ident,
                    right: of_ident,
                },
                start,
            );
            let head_arg = self.new_expr(Literal::String(head_str), start);
            let mut acc = self.new_expr(
                Call::new(
                    of_callee,
                    vec![Argument {
                        name: None,
                        value: head_arg,
                    }],
                ),
                start,
            );
            for (expr_src, val_expr, after_str) in holes {
                let hole_ident =
                    self.new_expr(Ident::new("hole", self.location(start)), start);
                let dot = self.new_expr(
                    Access::Dot {
                        left: acc,
                        right: hole_ident,
                        kind: AccessKind::Direct,
                    },
                    start,
                );
                let expr_arg = self.new_expr(Literal::String(expr_src), start);
                let after_arg = self.new_expr(Literal::String(after_str), start);
                acc = self.new_expr(
                    Call::new(
                        dot,
                        vec![
                            Argument {
                                name: None,
                                value: expr_arg,
                            },
                            Argument {
                                name: None,
                                value: val_expr,
                            },
                            Argument {
                                name: None,
                                value: after_arg,
                            },
                        ],
                    ),
                    start,
                );
            }
            if let Some(tag) = tag_opt {
                let quote = start + tag.len();
                let callee = self.new_expr(
                    Ident::new(
                        format!("__lit_{tag}"),
                        Location::new(self.file_id, Span::new(start, quote)),
                    ),
                    start,
                );
                acc = self.new_expr(
                    Call::new(callee, vec![Argument { name: None, value: acc }]),
                    start,
                );
            }
            return self.chain_accesses(acc);
        }
        let TokKind::FString(content) = self.peek() else {
            return self.literal();
        };
        // an f-string a macro template wrote has no text in this file
        let template =
            (self.meta_at(0).mark != 0).then(|| (self.next_location(), self.meta_at(0).mark));
        self.advance();
        // the token covers `f"..."`, so the content begins two bytes in
        let content_start = start + 2;

        let mut parts = vec![];
        let mut literal = String::new();
        let mut at = 0;
        while let Some(c) = content[at..].chars().next() {
            at += c.len_utf8();
            let rest = &content[at..];
            match c {
                '\\' => {
                    literal.push(c);
                    if let Some(escaped) = rest.chars().next() {
                        literal.push(escaped);
                        at += escaped.len_utf8();
                    }
                }
                // `{{` and `}}` are a literal `{` and `}`
                '{' | '}' if rest.starts_with(c) => {
                    literal.push(c);
                    at += 1;
                }
                '{' => {
                    if !literal.is_empty() {
                        parts.push(unescape(&literal));
                        literal.clear();
                    }
                    let Some(end) = interp_end(rest) else {
                        let open = content_start + at - 1;
                        let at = template.map_or_else(
                            || Location::new(self.file_id, Span::new(open, open + 1)),
                            |(at, _)| at,
                        );
                        self.error(UnterminatedFStringExpr {
                            src: self.src(),
                            at: at.into(),
                        });
                        break;
                    };
                    let body = &rest[..end];
                    // `{x:.2}`, `{n:>6}`, `{n:,}`: a trailing format spec lowers the hole to
                    // `__fmt_spec(x, ".2")` (r[impl lina.fstring.spec])
                    let expr = match crate::fstring_spec_colon(body) {
                        Some(colon) => {
                            let value =
                                interpolation(self, &body[..colon], content_start + at, template);
                            let loc = value.location();
                            let spec = Expr::new(
                                ExprKind::Literal(Literal::String(body[colon + 1..].to_string())),
                                loc,
                            );
                            let callee = Expr::new(
                                ExprKind::Ident(Ident::new("__fmt_spec", loc)),
                                loc,
                            );
                            Expr::new(
                                ExprKind::Call(Call {
                                    left: callee,
                                    arguments: vec![
                                        Argument { name: None, value },
                                        Argument { name: None, value: spec },
                                    ],
                                }),
                                loc,
                            )
                        }
                        None => interpolation(self, body, content_start + at, template),
                    };
                    parts.push(FStringPart::Expr(expr));
                    at += end + 1;
                }
                _ => literal.push(c),
            }
        }
        if !literal.is_empty() {
            parts.push(unescape(&literal));
        }

        let expr = self.new_expr(FString::new(parts), start);
        self.chain_accesses(expr)
    }

    fn literal(&mut self) -> Expr {
        let start = self.next_start();
        if let Ok(literal) = Literal::try_from(self.peek()) {
            let dim = match self.peek() {
                TokKind::Quantity(_, unit) => {
                    shared::units::parse(unit).map(|(dim, _)| (dim, unit))
                }
                _ => None,
            };
            self.advance();
            let expr = self.new_expr(literal, start);
            if let Some((dim, unit)) = dim {
                self.quantities.insert(expr.id(), dim);
                self.quantity_units.insert(expr.id(), unit.to_string());
            }

            // todo: this might allow "hello"() or true[]" etc. only dot accesses are okay on lits"
            self.chain_accesses(expr)
        } else if self.eat(TokKind::LeftSquare) {
            // `[e for x in xs]` — a comprehension desugars to the
            // `for`/`collect` loop; anything else is a plain literal.
            let mut comp = false;
            let mut first = true;
            let elements = self.with_juxta(Juxta::Comma, |p| {
                p.list(
                    TokKind::RightSquare,
                    |k| k.starts_expr() || k == TokKind::TripleDot,
                    |p| {
                        if p.eat(TokKind::TripleDot) {
                            first = false;
                            let sp_start = p.next_start();
                            let inner = p.struct_literals(true, Self::expr);
                            return p.generator_call("__spread", vec![inner], sp_start);
                        }
                        let head_tok = p.next;
                        let head_errs = p.errors.len();
                        let mut element = p.struct_literals(true, Self::expr);
                        if first && p.at(TokKind::For) {
                            comp = true;
                            let head_clean = p.errors.len() == head_errs;
                            element = p.list_comprehension(element, start, head_tok, head_clean);
                        }
                        first = false;
                        element
                    },
                )
            });
            let expr = if comp {
                // the For node `list_comprehension` built — later
                // elements, if any, already drew their own errors.
                // Re-spanned now that the `]` is behind the cursor.
                let comp = elements.into_iter().next().unwrap();
                self.new_expr(comp.into_kind(), start)
            } else if !KEEP_SPREADS.with(std::cell::Cell::get)
                && elements.iter().any(Self::is_spread)
            {
                self.lower_spreads(elements, start)
            } else {
                self.new_expr(Literal::Array(elements), start)
            };
            self.chain_accesses(expr)
        } else if self.struct_literals
            && self.peek() == TokKind::Ident("table")
            && self.nth(1) == TokKind::LeftBrace
        {
            let expr = self.table_literal();
            self.chain_accesses(expr)
        } else if self.struct_literals
            && self.peek() == TokKind::Ident("zset")
            && self.nth(1) == TokKind::LeftBrace
        {
            // r[impl lina.query.zset.literal]
            let expr = self.with_juxta(Juxta::Off, |p| p.table_cells_as(true));
            self.chain_accesses(expr)
        } else if self.struct_literals
            && self.peek() == TokKind::Ident("query")
            && (self.nth(1) == TokKind::LeftBrace
                || (matches!(self.nth(1), TokKind::Ident("z" | "rel"))
                    && self.nth(2) == TokKind::LeftBrace))
        {
            let expr = self.query_literal();
            self.chain_accesses(expr)
        } else if self.struct_literals
            && self.peek() == TokKind::Ident("datalog")
            && self.nth(1) == TokKind::LeftBrace
        {
            let expr = self.datalog_literal();
            self.chain_accesses(expr)
        } else if self.struct_literals
            && self.peek() == TokKind::Ident("html")
            && self.nth(1) == TokKind::LeftBrace
        {
            let expr = self.html_literal();
            self.chain_accesses(expr)
        } else if self.struct_literals
            && self.peek() == TokKind::Ident("style")
            && self.nth(1) == TokKind::LeftBrace
        {
            let expr = self.style_literal();
            self.chain_accesses(expr)
        } else if self.struct_literals
            && self.peek() == TokKind::Ident("data")
            && matches!(self.nth(1), TokKind::String(_))
            && !self.meta_at(1).newline
        {
            // `data "name-or-url"` — an external data source (see data_source)
            let expr = self.data_source();
            self.chain_accesses(expr)
        } else if self.peek() == TokKind::Ident("with") && self.with_intro() {
            // `with rng = <spec> { … }` — a scoped effect state for the
            // body's extent; `with` stays a name everywhere else
            // r[impl lina.fx.with]
            let expr = self.with_expr(start);
            self.chain_accesses(expr)
        } else if self.at(TokKind::Dollar) {
            // `$expr` — a `query { }` splice: `expr` is a value from the
            // surrounding scope, not a column. Emitted as `__q_splice(expr)`;
            // `q_lower` unwraps the marker untouched. Outside a query the call
            // reaches the `__q_splice` native, which explains the escape only
            // applies inside a query.
            self.advance();
            let inner = self
                .nested(Self::unary)
                .unwrap_or_else(|| self.poison_expr(start));
            let callee = self.new_expr(Ident::new("__q_splice", self.location(start)), start);
            self.new_expr(
                Call::new(
                    callee,
                    vec![Argument {
                        name: None,
                        value: inner,
                    }],
                ),
                start,
            )
        } else {
            let name = self.supreme();
            if !self.struct_literals || !self.eat(TokKind::LeftBrace) {
                return name;
            }
            // r[impl lina.struct.update]
            // fields, then optionally `..base` last: every field not listed
            // is read from `base`, a value of the same struct type
            let mut fields = Vec::new();
            let mut base = None;
            loop {
                if self.at(TokKind::RightBrace) {
                    break;
                }
                if self.at(TokKind::DoubleDot) {
                    let at = self.next_start();
                    self.advance();
                    base = Some(self.expr());
                    let base_at = self.location(at);
                    self.eat(TokKind::Comma);
                    // `B { ..b, up = false }`: the spread closes the literal.
                    // Say so, and read the fields after it so the rest checks.
                    if self.peek().is_ident() {
                        self.error(StructBaseNotLast {
                            src: self.src(),
                            at: base_at.into(),
                        });
                        continue;
                    }
                    break;
                }
                if !self.peek().is_ident() {
                    self.expected("a field name or `..base`");
                    break;
                }
                let field = self.require_ident();
                // r[impl lina.struct.shorthand]
                // shorthand: `Foo { x }` is `Foo { x = x }`
                let value = if self.at(TokKind::Comma) || self.at(TokKind::RightBrace) {
                    let local = self.hygiene_use(field.clone());
                    self.new_expr(local, field.location.span().start())
                } else {
                    // r[impl lina.record.separator] `x: 1` or `x = 1`
                    if !self.eat(TokKind::Colon) {
                        self.expect(TokKind::Equal);
                    }
                    self.expr()
                };
                fields.push((FieldKey::Ident(field), value));
                if !self.eat(TokKind::Comma) {
                    break;
                }
            }
            self.expect(TokKind::RightBrace);
            let expr = self.new_expr(Literal::Struct(StructLiteral { name, fields, base }), start);
            self.chain_accesses(expr)
        }
    }

    /// `data "name-or-url"` -- an external data source: a page's `data`
    /// card by name, or a URL the host fetches. Lowers to `__data("…")`;
    /// the host binds the name at runtime and hands the checker its column
    /// schema, so `pull`/`query` code over the result checks by name (see
    /// docs/type-providers.md). `data("name")`, the host's untyped
    /// accessor, is unaffected -- the form needs a bare string.
    fn data_source(&mut self) -> Expr {
        let start = self.next_start();
        self.advance(); // `data`
        let str_start = self.next_start();
        let TokKind::String(raw) = self.peek() else {
            self.expected("a data source name or url (a quoted string)");
            return self.poison_expr(start);
        };
        let name = crate::lex::unescape_str(raw, &['"']);
        self.advance();
        let value = self.new_expr(Literal::String(name), str_start);
        let callee = self.new_expr(Ident::new("__data", self.location(start)), start);
        self.new_expr(
            Call::new(
                callee,
                vec![Argument {
                    name: None,
                    value,
                }],
            ),
            start,
        )
    }

    /// `table { name age \n "Denmark" 25 \n … }` -- a table literal. The first line names the
    /// columns (identifiers or strings); each later line is one row, its cells separated by
    /// whitespace/tabs (commas are optional). A cell is one unary expression, so wrap anything
    /// bigger in parentheses. It lowers to `__table_col(… __table_col(__table_new(), "a", [..]) …)`
    /// -- one call per column, so columns of different types need no shared element type.
    fn table_literal(&mut self) -> Expr {
        // Cells are whitespace-separated — `1 2` is two cells, not
        // `1(2)` — so juxtaposition stays a separator inside `table {}`.
        self.with_juxta(Juxta::Off, Self::table_cells)
    }

    fn table_cells(&mut self) -> Expr {
        self.table_cells_as(false)
    }

    /// The cells of `table { … }`, or of `zset { … }` when `zset`: the same
    /// body, lifted as `query z { table { … } }` lifts it. A `zset` names a
    /// `w` column, and its cells are the counts, so a float weight is an
    /// error (r[impl lina.query.zset.literal]).
    fn table_cells_as(&mut self, zset: bool) -> Expr {
        let start = self.next_start();
        self.advance(); // `table` or `zset`
        self.bump(TokKind::LeftBrace);
        let here = self.location(start);

        let mut names: Vec<String> = vec![];
        let mut first = true;
        while !self.at(TokKind::RightBrace)
            && !self.at(TokKind::Eof)
            && (first || !self.at_line_start())
        {
            first = false;
            let cell = self.unary();
            match cell.kind() {
                ExprKind::Ident(id) => names.push(id.lexeme.clone()),
                ExprKind::Literal(Literal::String(s)) => names.push(s.clone()),
                _ => self.error(Misdirection {
                    src: self.src(),
                    at: cell.location().into(),
                    msg: "a table's first line names its columns".into(),
                    label: "use a plain name or a \"string\" here".into(),
                }),
            }
            self.eat(TokKind::Comma);
        }

        let mut rows: Vec<Vec<Expr>> = vec![];
        while !self.at(TokKind::RightBrace) && !self.at(TokKind::Eof) {
            let mut row = vec![];
            let mut first = true;
            while !self.at(TokKind::RightBrace)
                && !self.at(TokKind::Eof)
                && (first || !self.at_line_start())
            {
                first = false;
                if !self.peek().starts_expr() {
                    self.expected("a table cell");
                    self.advance();
                    continue;
                }
                row.push(self.unary());
                self.eat(TokKind::Comma);
            }
            if !row.is_empty() {
                if row.len() != names.len() {
                    let at = row[0].location();
                    self.error(Misdirection {
                        src: self.src(),
                        at: at.into(),
                        msg: format!(
                            "this row has {} cells but the table names {} columns",
                            row.len(),
                            names.len()
                        ),
                        label: "every row needs one cell per column".into(),
                    });
                }
                rows.push(row);
            }
        }
        self.expect(TokKind::RightBrace);

        if zset {
            self.zset_weights(&names, &rows, here);
        }

        // build the column-by-column call chain
        let ident = |p: &Self, name: &str| p.new_expr(Ident::new(name.to_string(), here), start);
        let arg = |value: Expr| Argument { name: None, value };
        let mut table = {
            let callee = ident(self, "__table_new");
            self.new_expr(Call::new(callee, vec![]), start)
        };
        for (j, name) in names.iter().enumerate() {
            let cells: Vec<Expr> = rows.iter().filter_map(|r| r.get(j).cloned()).collect();
            let column = self.new_expr(Literal::Array(cells), start);
            let title = self.new_expr(Literal::String(name.clone()), start);
            let callee = ident(self, "__table_col");
            table = self.new_expr(
                Call::new(callee, vec![arg(table), arg(title), arg(column)]),
                start,
            );
        }
        if zset {
            // the lift `query z { table { … } }` writes: the user `w` becomes
            // the weights, and equal rows merge
            let lifted = self.q_call("__z_in", vec![table], start);
            return self.q_call("__z_cons", vec![lifted], start);
        }
        table
    }

    /// A `zset { … }` names a `w` column of counts: one is required, and a
    /// float in it is an error that names the plain lift for real weights.
    fn zset_weights(&mut self, names: &[String], rows: &[Vec<Expr>], here: Location) {
        let Some(j) = names.iter().position(|n| n == shared::weights::USER_W) else {
            self.error(Misdirection {
                src: self.src(),
                at: here.into(),
                msg: "a `zset` needs a `w` column: its rows' counts".into(),
                label: "name a `w` column on the first line".into(),
            });
            return;
        };
        for row in rows {
            let Some(cell) = row.get(j) else { continue };
            let float = match cell.kind() {
                ExprKind::Literal(Literal::Float(_)) => true,
                ExprKind::Unary(u) => {
                    matches!(u.right.kind(), ExprKind::Literal(Literal::Float(_)))
                }
                _ => false,
            };
            if float {
                self.error(Misdirection {
                    src: self.src(),
                    at: cell.location().into(),
                    msg: "a Z-set's weights are counts, so `w` holds whole numbers".into(),
                    label: "write an int here; for real weights, lift a table: `query z { table { … } }`".into(),
                });
            }
        }
    }

    // ---- `query { … }` ----------------------------------------------------------------------
    // A PRQL-flavored block over a table:
    //
    //     query {
    //         events()
    //         filter delivery == "email" && numtix > 2
    //         derive cost = numtix * 25
    //         group delivery { aggregate { tickets = sum(numtix), orders = count() } }
    //         sort -tickets
    //         take 5
    //     }
    //
    // The first line is an ordinary expression (optionally `from <expr>`) that yields the
    // table; each later line is a verb. Inside a verb's expressions a bare name is a *column*,
    // `&&`/`||` combine column tests, `if c { a } else { b }` is a conditional column, and a few
    // functions (`sum`, `mean`, `count`, `to_lower`, `contains`, …) apply to columns. To reach a
    // value from the surrounding scope -- a `let` or a parameter -- write it `$name`d: the `$`
    // splice evaluates its expression outside the column namespace (see `q_lower`).
    // It lowers to one `__q_*` native call per verb (see `library::std_lib::dataframe`).
    //
    // `query z { … }` takes the same verbs, but its frames are Z-sets: each row has an
    // integer weight in a `w` column (see `library::zset`). The source and each joined
    // table enter through `__z_in` (weight 1 per row unless they have an int `w`); `filter`,
    // `derive` and `rename` lower as above and the weight rides along; `select` keeps
    // `w`; `join` multiplies weights (`__z_join`); `group` consolidates, rewrites each
    // aggregate to read the weights (`z_weigh_agg`) and weighs each output row 1; `distinct`
    // is `__z_distinct`; `sort` and `take` consolidate first (`__z_cons`), and so does the
    // block's result.
    // r[impl lina.query.zset]
    fn query_literal(&mut self) -> Expr {
        let start = self.next_start();
        self.advance(); // `query`
        if self.eat(TokKind::Ident("rel")) {
            self.bump(TokKind::LeftBrace);
            return self.with_juxta(Juxta::Off, |p| p.rel_query(start));
        }
        let zset = self.peek() == TokKind::Ident("z");
        if zset {
            self.advance();
        }
        self.bump(TokKind::LeftBrace);
        // every verb's operands are whitespace-separated -- `join fees
        // delivery` must not read `fees(delivery)`; the block runs with
        // juxtaposition disarmed, like `table` cells
        self.with_juxta(Juxta::Off, |p| p.query_body(start, zset))
    }

    // A portable grouped query has a fixed phase order. Keep the operands as
    // data until std::rel has validated the whole plan for either backend.
    fn rel_query(&mut self, start: usize) -> Expr {
        self.eat(TokKind::Ident("from"));
        let source = self.struct_literals(true, Self::expr);
        let mut filters = vec![];
        while self.eat(TokKind::Ident("filter")) {
            self.expect(TokKind::Dollar);
            filters.push(self.struct_literals(true, Self::expr));
        }
        self.expect(TokKind::Ident("group"));
        let alias = self.require_ident().lexeme;
        self.expect(TokKind::Equal);
        let key = if self.eat(TokKind::Dollar) {
            // The opening brace belongs to the group, even for a bare variable.
            self.struct_literals(false, Self::expr)
        } else {
            let name = self.require_ident().lexeme;
            self.new_expr(Literal::String(name), start)
        };
        self.expect(TokKind::LeftBrace);
        self.expect(TokKind::Ident("aggregate"));
        self.expect(TokKind::LeftBrace);
        let mut metrics = vec![];
        loop {
            let at = self.next_start();
            let name = self.require_ident().lexeme;
            self.expect(TokKind::Equal);
            let op = self.require_ident().lexeme;
            if !matches!(op.as_str(), "sum" | "min" | "max") {
                self.expected("sum, min or max in a relational query");
            }
            self.expect(TokKind::LeftParenthesis);
            let column = self.require_ident().lexeme;
            self.expect(TokKind::RightParenthesis);
            let args = [name, op, column]
                .into_iter()
                .map(|s| self.new_expr(Literal::String(s), at))
                .collect();
            metrics.push(self.q_call("__rel_metric", args, at));
            if !self.eat(TokKind::Comma) || self.at(TokKind::RightBrace) {
                break;
            }
        }
        self.expect(TokKind::RightBrace);
        self.expect(TokKind::RightBrace);
        let mut order = vec![];
        let mut directions = vec![];
        if self.eat(TokKind::Ident("sort")) {
            for (name, desc) in self.q_names(true) {
                order.push(name);
                directions
                    .push(self.new_expr(if desc { Literal::True } else { Literal::False }, start));
            }
            if order.is_empty() {
                self.expected("a sort column");
            }
        }
        self.expect(TokKind::RightBrace);
        self.q_call(
            "__rel_query",
            vec![
                source,
                self.new_expr(Literal::Array(filters), start),
                key,
                self.new_expr(Literal::String(alias), start),
                self.new_expr(Literal::Array(metrics), start),
                self.q_str_list(order, start),
                self.new_expr(Literal::Array(directions), start),
            ],
            start,
        )
    }

    fn query_body(&mut self, start: usize, zset: bool) -> Expr {
        let outer = std::mem::replace(&mut self.q_zset, zset);
        let out = self.query_steps(start, zset);
        self.q_zset = outer;
        out
    }

    /// The column a query names `n`: inside `query z`, `w` is the weight
    /// column, which no page can name itself. Elsewhere a name is itself.
    /// r[impl lina.query.zset.kinds]
    fn q_name(&self, n: &str) -> String {
        if self.q_zset && n == shared::weights::USER_W {
            shared::weights::WEIGHT_COL.to_string()
        } else {
            n.to_string()
        }
    }

    fn query_steps(&mut self, start: usize, zset: bool) -> Expr {
        if self.peek() == TokKind::Ident("from") {
            self.advance();
        }
        let mut table = self.struct_literals(true, Self::expr);
        if zset {
            table = self.q_call("__z_in", vec![table], start);
        }
        // `sort` and `take` see a consolidated Z-set: each distinct row once
        let cons = |p: &Self, t: Expr, at: usize| {
            if zset {
                p.q_call("__z_cons", vec![t], at)
            } else {
                t
            }
        };

        while !self.at(TokKind::RightBrace) && !self.at(TokKind::Eof) {
            let verb_start = self.next_start();
            let TokKind::Ident(verb) = self.peek() else {
                self.expected("a query verb (filter, derive, select, sort, take, group, aggregate, rename, distinct, join)");
                self.advance();
                continue;
            };
            self.advance();
            table = match verb {
                "filter" => {
                    let cond = self.q_column_expr();
                    self.q_call("__q_filter", vec![table, cond], verb_start)
                }
                "derive" => {
                    let cols = self.q_named_columns();
                    let list = self.new_expr(Literal::Array(cols), verb_start);
                    self.q_call("__q_mutate", vec![table, list], verb_start)
                }
                "select" => {
                    let mut names: Vec<String> =
                        self.q_names(false).into_iter().map(|(n, _)| n).collect();
                    // a Z-set keeps its weights through a projection
                    let w = shared::weights::WEIGHT_COL;
                    if zset && !names.iter().any(|n| n == w) {
                        names.push(w.into());
                    }
                    let list = self.q_str_list(names, verb_start);
                    self.q_call("__q_select", vec![table, list], verb_start)
                }
                "sort" => {
                    let names = self.q_names(true);
                    let cols =
                        self.q_str_list(names.iter().map(|(n, _)| n.clone()).collect(), verb_start);
                    let dirs = names
                        .iter()
                        .map(|(_, desc)| {
                            self.new_expr(
                                if *desc { Literal::True } else { Literal::False },
                                verb_start,
                            )
                        })
                        .collect();
                    let dirs = self.new_expr(Literal::Array(dirs), verb_start);
                    let table = cons(self, table, verb_start);
                    self.q_call("__q_sort", vec![table, cols, dirs], verb_start)
                }
                "take" => {
                    let n = self.expr();
                    let table = cons(self, table, verb_start);
                    self.q_call("__q_take", vec![table, n], verb_start)
                }
                "distinct" => {
                    let (names, keep) = self.q_distinct_keys();
                    let list = self.q_str_list(names, verb_start);
                    let keep = self.new_expr(Literal::String(keep.into()), verb_start);
                    let native = if zset { "__z_distinct" } else { "__q_distinct" };
                    self.q_call(native, vec![table, list, keep], verb_start)
                }
                "rename" => {
                    let names = self.q_names(false);
                    if names.len() != 2 {
                        self.error(Misdirection {
                            src: self.src(),
                            at: self.location(verb_start).into(),
                            msg: "rename takes an old name and a new name".into(),
                            label: "`rename old new`".into(),
                        });
                        table
                    } else {
                        let a = self.new_expr(Literal::String(names[0].0.clone()), verb_start);
                        let b = self.new_expr(Literal::String(names[1].0.clone()), verb_start);
                        self.q_call("__q_rename", vec![table, a, b], verb_start)
                    }
                }
                "group" => {
                    let names = self.q_names_until_brace();
                    let list = self.q_str_list(names, verb_start);
                    // the aggregates read the weights of the consolidated rows
                    let table = if zset {
                        self.q_call("__z_cons", vec![table], verb_start)
                    } else {
                        table
                    };
                    let grouped = self.q_call("__q_group", vec![table, list], verb_start);
                    self.expect(TokKind::LeftBrace);
                    if self.peek() == TokKind::Ident("aggregate") {
                        self.advance();
                    } else {
                        self.expected("`aggregate { … }` inside `group`");
                    }
                    let mut aggs = self.q_named_columns();
                    if zset {
                        aggs = aggs.iter().map(|a| self.z_weigh_agg(a)).collect();
                    }
                    self.expect(TokKind::RightBrace);
                    let list = self.new_expr(Literal::Array(aggs), verb_start);
                    let agg = self.q_call("__q_agg", vec![grouped, list], verb_start);
                    if zset {
                        // each group is one row of weight 1
                        self.q_call("__z_in", vec![agg], verb_start)
                    } else {
                        agg
                    }
                }
                "join" => {
                    // `join other key [key…] ["kind"]`, or PRQL's
                    // `join other (a == x && b == y) ["kind"]` for keys the two
                    // sides name differently
                    // r[impl lina.query.join-on]
                    let saved = std::mem::replace(&mut self.spaced_paren_ends, true);
                    let other = self.unary();
                    self.spaced_paren_ends = saved;
                    let mut keys = vec![];
                    let mut right_keys: Option<Vec<String>> = None;
                    let mut kind = "inner".to_string();
                    while !self.at_line_start()
                        && !self.at(TokKind::RightBrace)
                        && !self.at(TokKind::Eof)
                    {
                        match self.peek() {
                            TokKind::LeftParenthesis if keys.is_empty() && right_keys.is_none() => {
                                let at = self.next_start();
                                self.advance();
                                let cond = self.in_group(Self::expr);
                                self.expect(TokKind::RightParenthesis);
                                let mut pairs = vec![];
                                if Self::q_join_pairs(&cond, &mut pairs) {
                                    let (l, r): (Vec<String>, Vec<String>) = pairs
                                        .into_iter()
                                        .map(|(a, b)| (self.q_name(&a), self.q_name(&b)))
                                        .unzip();
                                    keys = l;
                                    right_keys = Some(r);
                                } else {
                                    self.error(Misdirection {
                                        src: self.src(),
                                        at: self.location(at).into(),
                                        msg: "a join condition pairs a left column with a right one".into(),
                                        label: "write `(left == right)`, and join more pairs with `&&`".into(),
                                    });
                                }
                            }
                            TokKind::Ident(n) if right_keys.is_none() => {
                                keys.push(self.q_name(n));
                                self.advance();
                            }
                            // after `(a == x)` no key can follow, so a verb
                            // starts the next step on the same line
                            TokKind::Ident(v) if Self::Q_VERBS.contains(&v) => break,
                            TokKind::String(s) => {
                                kind = s.trim_matches('"').to_string();
                                self.advance();
                            }
                            _ => {
                                self.expected("a join key");
                                self.advance();
                            }
                        }
                    }
                    let keys = self.q_str_list(keys, verb_start);
                    let kind = self.new_expr(Literal::String(kind), verb_start);
                    let other =
                        if zset { self.q_call("__z_in", vec![other], verb_start) } else { other };
                    match (right_keys, zset) {
                        (Some(r), _) => {
                            let r = self.q_str_list(r, verb_start);
                            let native = if zset { "__z_join_on" } else { "__q_join_on" };
                            self.q_call(native, vec![table, other, keys, r, kind], verb_start)
                        }
                        (None, true) => {
                            self.q_call("__z_join", vec![table, other, keys, kind], verb_start)
                        }
                        (None, false) => {
                            self.q_call("__q_join", vec![table, other, keys, kind], verb_start)
                        }
                    }
                }
                // PRQL's `aggregate { … }` with no `group`: one row over the
                // whole table, the same as `group { aggregate { … } }`
                // r[impl lina.query.aggregate-verb]
                "aggregate" => {
                    let empty = self.q_str_list(vec![], verb_start);
                    let table = if zset {
                        self.q_call("__z_cons", vec![table], verb_start)
                    } else {
                        table
                    };
                    let grouped = self.q_call("__q_group", vec![table, empty], verb_start);
                    let mut aggs = self.q_named_columns();
                    if zset {
                        aggs = aggs.iter().map(|a| self.z_weigh_agg(a)).collect();
                    }
                    let list = self.new_expr(Literal::Array(aggs), verb_start);
                    let agg = self.q_call("__q_agg", vec![grouped, list], verb_start);
                    if zset { self.q_call("__z_in", vec![agg], verb_start) } else { agg }
                }
                _ => {
                    self.error(Misdirection {
                        src: self.src(),
                        at: self.location(verb_start).into(),
                        msg: format!("`{verb}` isn't a query verb"),
                        label: "try filter, derive, select, sort, take, group, aggregate, rename, distinct or join".into(),
                    });
                    // skip the rest of this line
                    while !self.at_line_start()
                        && !self.at(TokKind::RightBrace)
                        && !self.at(TokKind::Eof)
                    {
                        self.advance();
                    }
                    table
                }
            };
        }
        self.expect(TokKind::RightBrace);
        // keep the whole block's span on the result for error labels
        if zset {
            return self.q_call("__z_cons", vec![table], start);
        }
        table
    }

    /// A `query z` aggregate, rewritten to read the row weights in `w` instead of
    /// counting rows: `count()` is the sum of `w`, `sum(x)` the sum of `x * w`,
    /// `count(x)` the sum of `w` over the rows where `x` is not null, and `mean(x)`
    /// the sum of `x * w` over the sum of `w`. A negative weight counts against the
    /// total, so a delta Z-set aggregates to the change in the total. `median(x)` is
    /// the weighted median, `__z_median` (`library::zset::weighted_median`). The other
    /// aggregates (`min`, `max`, `unweighted_median`, `first`, `last`, `n_unique`) read
    /// only the rows of positive weight, through the `__z_positive` filter
    /// (`library::zset::POSITIVE`). `e` is already lowered by `q_lower`.
    // r[impl lina.query.zset.aggregate]
    // r[impl lina.query.zset.aggregate.other]
    // r[impl lina.query.zset.aggregate.median]
    fn z_weigh_agg(&self, e: &Expr) -> Expr {
        let start = e.span().start();
        let w = || {
            let name =
                self.new_expr(Literal::String(shared::weights::WEIGHT_COL.into()), start);
            self.q_call("__q_col", vec![name], start)
        };
        let text = |s: &str| self.new_expr(Literal::String(s.into()), start);
        let null = || self.new_expr(Literal::Null, start);
        let apply = |x: Expr, f: &str| self.q_call("__q_apply", vec![x, text(f), null()], start);
        let times_w = |x: Expr| {
            let x = self.new_expr(Grouping::new(x), start);
            self.new_expr(Evaluation::new(x, EvaluationOp::Multiply, w()), start)
        };
        match e.kind() {
            ExprKind::Grouping(g) => {
                self.new_expr(Grouping::new(self.z_weigh_agg(&g.inner)), start)
            }
            ExprKind::Evaluation(ev) => self.new_expr(
                Evaluation::new(
                    self.z_weigh_agg(&ev.left),
                    ev.op,
                    self.z_weigh_agg(&ev.right),
                ),
                start,
            ),
            ExprKind::Equality(eq) => self.new_expr(
                Equality::new(
                    self.z_weigh_agg(&eq.left),
                    eq.op,
                    self.z_weigh_agg(&eq.right),
                ),
                start,
            ),
            ExprKind::Unary(u) => {
                self.new_expr(Unary::new(u.op, self.z_weigh_agg(&u.right)), start)
            }
            ExprKind::Call(c) => {
                let arg = |n: usize| c.arguments.get(n).map(|a| a.value.clone());
                match c.left.as_ident().map(|i| i.lexeme.as_str()) {
                    Some("__q_named") => {
                        let mut args: Vec<Expr> =
                            c.arguments.iter().map(|a| a.value.clone()).collect();
                        if let Some(v) = args.first_mut() {
                            *v = self.z_weigh_agg(v);
                        }
                        self.q_call("__q_named", args, start)
                    }
                    Some("__q_n") => apply(w(), "sum"),
                    Some("__q_apply") => {
                        let f = match arg(1).as_ref().map(|f| f.kind()) {
                            Some(ExprKind::Literal(Literal::String(f))) => f.clone(),
                            _ => return e.clone(),
                        };
                        let Some(x) = arg(0) else {
                            return e.clone();
                        };
                        match f.as_str() {
                            "sum" => apply(times_w(x), "sum"),
                            "count" => {
                                let present = apply(x, "is_not_null");
                                let zero = self.new_expr(Literal::Int(0), start);
                                let ws = self.q_call("__q_when", vec![present, w(), zero], start);
                                apply(ws, "sum")
                            }
                            "mean" | "average" => {
                                let total = apply(apply(times_w(x), "sum"), "cast_float");
                                self.new_expr(
                                    Evaluation::new(total, EvaluationOp::Divide, apply(w(), "sum")),
                                    start,
                                )
                            }
                            "median" => {
                                self.q_call("__q_apply", vec![x, text("__z_median"), null()], start)
                            }
                            "min" | "max" | "unweighted_median" | "first" | "last"
                            | "n_unique" => {
                                let rest: Vec<Expr> = c
                                    .arguments
                                    .iter()
                                    .skip(2)
                                    .map(|a| a.value.clone())
                                    .collect();
                                let mut args = vec![apply(x, "__z_positive"), text(&f)];
                                args.extend(rest);
                                self.q_call("__q_apply", args, start)
                            }
                            _ => e.clone(),
                        }
                    }
                    _ => e.clone(),
                }
            }
            _ => e.clone(),
        }
    }

    /// The query verbs. A `derive` on one line ends at one of these when no
    /// `=` follows it, so `derive r = 1.0 / 3.0 select node r` is two steps.
    const Q_VERBS: [&'static str; 10] = [
        "filter", "derive", "select", "sort", "take", "group", "aggregate", "rename", "distinct",
        "join",
    ];

    /// The `(a == x && b == y)` of a `join`: each `==` pairs a left column
    /// with a right one. False when the condition is anything else.
    fn q_join_pairs(e: &Expr, out: &mut Vec<(String, String)>) -> bool {
        match e.kind() {
            ExprKind::Grouping(g) => Self::q_join_pairs(&g.inner, out),
            ExprKind::Logical(l) if matches!(l.op, LogicalOp::And) => {
                Self::q_join_pairs(&l.left, out) && Self::q_join_pairs(&l.right, out)
            }
            ExprKind::Equality(eq) if matches!(eq.op, EqualityOp::Equal) => {
                match (eq.left.as_ident(), eq.right.as_ident()) {
                    (Some(a), Some(b)) => {
                        out.push((a.lexeme.clone(), b.lexeme.clone()));
                        true
                    }
                    _ => false,
                }
            }
            _ => false,
        }
    }

    fn q_call(&self, name: &str, args: Vec<Expr>, start: usize) -> Expr {
        let callee = self.new_expr(Ident::new(name.to_string(), self.location(start)), start);
        let args = args
            .into_iter()
            .map(|value| Argument { name: None, value })
            .collect();
        self.new_expr(Call::new(callee, args), start)
    }

    fn q_str_list(&self, names: Vec<String>, start: usize) -> Expr {
        let items = names
            .into_iter()
            .map(|n| self.new_expr(Literal::String(n), start))
            .collect();
        self.new_expr(Literal::Array(items), start)
    }

    /// A verb's column expression: parsed as normal Mimas, then its bare names become columns.
    fn q_column_expr(&mut self) -> Expr {
        let e = self.struct_literals(true, Self::expr);
        self.q_lower(&e)
    }

    /// Names (identifiers or strings) up to the end of the line; with `desc`, `-name` is
    /// descending. Returns `(name, descending)`.
    fn q_names(&mut self, desc: bool) -> Vec<(String, bool)> {
        let mut out = vec![];
        while !self.at_line_start() && !self.at(TokKind::RightBrace) && !self.at(TokKind::Eof) {
            let mut down = false;
            if desc && self.eat(TokKind::Minus) {
                down = true;
            }
            match self.peek() {
                TokKind::Ident(n) => {
                    out.push((self.q_name(n), down));
                    self.advance();
                }
                TokKind::String(s) => {
                    out.push((self.q_name(s.trim_matches('"')), down));
                    self.advance();
                }
                _ => {
                    self.expected("a column name");
                    self.advance();
                }
            }
            self.eat(TokKind::Comma);
        }
        out
    }

    /// The `distinct` verb's key names and its keep policy: `distinct item last`
    /// keeps the last row of each `item`. A last bare word `first`, `last` or
    /// `any` after at least one key is the policy, and the default is `first`.
    /// Quote a key column named like a policy: `distinct item "last"`.
    /// r[impl lina.query.zset.coalesce]
    fn q_distinct_keys(&mut self) -> (Vec<String>, &'static str) {
        let mut out: Vec<(String, bool)> = vec![];
        while !self.at_line_start() && !self.at(TokKind::RightBrace) && !self.at(TokKind::Eof) {
            match self.peek() {
                TokKind::Ident(n) => {
                    out.push((n.to_string(), true));
                    self.advance();
                }
                TokKind::String(s) => {
                    out.push((s.trim_matches('"').to_string(), false));
                    self.advance();
                }
                _ => {
                    self.expected("a column name, or `first`, `last` or `any`");
                    self.advance();
                }
            }
            self.eat(TokKind::Comma);
        }
        let mut keep = "first";
        if out.len() >= 2 {
            if let Some((word, true)) = out.last() {
                if let Some(k) = ["first", "last", "any"].into_iter().find(|k| k == word) {
                    keep = k;
                    out.pop();
                }
            }
        }
        (out.into_iter().map(|(n, _)| self.q_name(&n)).collect(), keep)
    }

    /// Names up to a `{` (the `group` verb's keys).
    fn q_names_until_brace(&mut self) -> Vec<String> {
        let mut out = vec![];
        while !self.at(TokKind::LeftBrace) && !self.at(TokKind::Eof) && !self.at_line_start() {
            match self.peek() {
                TokKind::Ident(n) => {
                    out.push(self.q_name(n));
                    self.advance();
                }
                TokKind::String(s) => {
                    out.push(self.q_name(s.trim_matches('"')));
                    self.advance();
                }
                _ => {
                    self.expected("a column name");
                    self.advance();
                }
            }
            self.eat(TokKind::Comma);
        }
        out
    }

    /// `name = expr` on one line, or `{ name = expr, name = expr }`: each becomes a
    /// `__q_named(expr, "name")` call.
    fn q_named_columns(&mut self) -> Vec<Expr> {
        let braced = self.eat(TokKind::LeftBrace);
        let mut out = vec![];
        loop {
            if braced && (self.at(TokKind::RightBrace) || self.at(TokKind::Eof)) {
                break;
            }
            let start = self.next_start();
            let TokKind::Ident(name) = self.peek() else {
                self.expected("a column name");
                break;
            };
            self.advance();
            self.expect(TokKind::Equal);
            let value = self.q_column_expr();
            let title = self.new_expr(Literal::String(self.q_name(name)), start);
            out.push(self.q_call("__q_named", vec![value, title], start));
            self.eat(TokKind::Comma);
            if !braced
                && (self.at_line_start() || self.at(TokKind::RightBrace) || self.at(TokKind::Eof))
            {
                break;
            }
            // r[impl lina.query.verb-ends-derive]
            // a verb with no `=` after it starts the next step on the same line
            if !braced
                && matches!(self.peek(), TokKind::Ident(v) if Self::Q_VERBS.contains(&v))
                && self.nth(1) != TokKind::Equal
            {
                break;
            }
        }
        if braced {
            self.expect(TokKind::RightBrace);
        }
        out
    }

    /// Rewrites an expression so bare names mean columns: names -> `__q_col("x")`, `&&`/`||` ->
    /// `&`/`|` (column tests don't short-circuit), `if c { a } else { b }` -> `__q_when`, and the
    /// column functions -> `__q_apply(col, "fn", extra)`. Literals and operators carry over, and
    /// `$expr` splices pass through untouched -- the escape back to the surrounding scope.
    fn q_lower(&self, e: &Expr) -> Expr {
        let start = e.span().start();
        match e.kind() {
            ExprKind::Ident(id) => {
                let name = self.new_expr(Literal::String(self.q_name(&id.lexeme)), start);
                self.q_call("__q_col", vec![name], start)
            }
            ExprKind::Grouping(g) => self.new_expr(Grouping::new(self.q_lower(&g.inner)), start),
            ExprKind::Evaluation(ev) => self.new_expr(
                Evaluation::new(self.q_lower(&ev.left), ev.op, self.q_lower(&ev.right)),
                start,
            ),
            ExprKind::Equality(eq) => self.new_expr(
                Equality::new(self.q_lower(&eq.left), eq.op, self.q_lower(&eq.right)),
                start,
            ),
            ExprKind::Logical(l) => {
                let op = match l.op {
                    LogicalOp::And => EvaluationOp::And,
                    LogicalOp::Or => EvaluationOp::Or,
                };
                self.new_expr(
                    Evaluation::new(self.q_lower(&l.left), op, self.q_lower(&l.right)),
                    start,
                )
            }
            ExprKind::Unary(u) => self.new_expr(Unary::new(u.op, self.q_lower(&u.right)), start),
            ExprKind::If(i) => {
                let tail = |b: &Expr| match b.kind() {
                    ExprKind::Block(blk) if blk.body.is_empty() => blk.yielded_expr.clone(),
                    _ => Some(b.clone()),
                };
                match (tail(&i.main_body), i.else_expr.as_ref().and_then(tail)) {
                    (Some(a), Some(b)) => self.q_call(
                        "__q_when",
                        vec![
                            self.q_lower(&i.condition),
                            self.q_lower(&a),
                            self.q_lower(&b),
                        ],
                        start,
                    ),
                    _ => e.clone(),
                }
            }
            ExprKind::Call(c) => {
                // `$expr` — the splice marker from `literal`: emit the inside
                // untouched so it evaluates as an ordinary value in scope.
                if c.left.as_ident().is_some_and(|i| i.lexeme == "__q_splice") {
                    return c
                        .arguments
                        .first()
                        .map_or_else(|| e.clone(), |a| a.value.clone());
                }
                let args: Vec<Expr> = c.arguments.iter().map(|a| self.q_lower(&a.value)).collect();
                match c.left.as_ident().map(|i| i.lexeme.as_str()) {
                    Some("count") if args.is_empty() => self.q_call("__q_n", vec![], start),
                    Some(
                        f @ ("sum" | "mean" | "average" | "median" | "unweighted_median"
                        | "min" | "max" | "count" | "n_unique" | "first" | "last" | "is_null"
                        | "is_not_null"
                        | "to_upper" | "to_lower" | "len" | "contains" | "starts_with"
                        | "ends_with" | "fill_null" | "is_in" | "eq" | "neq" | "cast_int"
                        | "cast_float" | "cast_str" | "lag" | "lead" | "difference" | "abs"
                        | "floor" | "ceil" | "round" | "to_datetime" | "epoch_ms" | "strftime"
                        | "truncate" | "year" | "month" | "day" | "hour" | "minute" | "second"
                        | "weekday" | "ordinal_day" | "days_in_month" | "date" | "month_start"
                        | "month_end" | "list_len" | "list_get" | "list_first" | "list_last"
                        | "list_sum" | "list_mean" | "explode"),
                    ) if !args.is_empty() => {
                        let mut it = args.into_iter();
                        let first = it.next().unwrap();
                        let name = self.new_expr(Literal::String(f.to_string()), start);
                        // a second argument lowers like the first — `is_in(discount, $codes)`
                        let extra = match c.arguments.get(1) {
                            Some(a) => self.q_lower(&a.value),
                            None => self.new_expr(Literal::Null, start),
                        };
                        self.q_call("__q_apply", vec![first, name, extra], start)
                    }
                    _ => e.clone(),
                }
            }
            _ => e.clone(),
        }
    }

    fn supreme(&mut self) -> Expr {
        let expr = self.primary();
        self.chain_accesses(expr)
    }

    /// An expression with no postfix on it yet. [Self::chain_accesses] adds those.
    pub(crate) fn primary(&mut self) -> Expr {
        let start = self.next_start();
        // `int::random` etc. -- synthesize an Ident at the expr head so the regular library map
        // lookup handles it. TyKw is only legal here in `TyKw ::` shape.
        if let TokKind::TyKw(ty) = self.peek() {
            self.advance();
            if !self.at(TokKind::DoubleColon) {
                self.expect(TokKind::DoubleColon);
            }
            return self.new_expr(Ident::new(ty.to_string(), self.location(start)), start);
        }
        // `#EmptyList`: an atom, a name no declaration introduces
        // (r[impl lina.atom.literal])
        if self.at_atom() {
            return self.atom_expr();
        }
        // `#1.10`: an exact decimal, a `dec` wherever it stands. The `#`
        // hugs the number, as Scheme's `#e0.3` does (r[impl lina.dec.exact-literal])
        if self.at_exact_literal() {
            self.advance();
            let lit = self.literal();
            if matches!(lit.kind(), ExprKind::Literal(Literal::Int(_) | Literal::Float(_))) {
                self.exact_literals.insert(lit.id());
            }
            return lit;
        }
        // A keyword expression is an operand too: `a + if c { 1 } else { 0 }`
        // reads the `if` as the right side, like `let x = if …` already does.
        // What follows keeps the caller's power — `a * if…+ b` stays
        // `a * (if…) + b` because the construct's own parse ends at its `}`.
        // r[impl lina.expr.operand-kw]
        match self.peek() {
            TokKind::Ident("async") if matches!(self.nth(1), TokKind::Pipe | TokKind::DoublePipe) => {
                self.advance();
                let clo = self.closure();
                return self.generator_call("__async", vec![clo], start);
            }
            TokKind::Ident("region")
                if matches!(self.nth(1), TokKind::Ident(_))
                    && self.nth(2) == TokKind::LeftBrace =>
            {
                self.advance(); // `region`
                let name = self.require_ident();
                let block = self.block();
                self.region_blocks.insert(block.id(), name.lexeme);
                return block;
            }
            TokKind::Pipe | TokKind::DoublePipe => return self.closure(),
            TokKind::Loop => return self.loop_expr(),
            TokKind::While => return self.while_expr(),
            TokKind::For => return self.for_in(),
            TokKind::If => return self.if_expr(),
            TokKind::Match => return self.match_expr(),
            TokKind::Try => return self.try_expr(),
            TokKind::Return => return self.return_expr(),
            TokKind::Raise => return self.raise_expr(),
            TokKind::Break => return self.break_stmt(),
            TokKind::Collect => return self.collect(),
            TokKind::Continue => return self.continue_expr(),
            _ => {}
        }
        // Leading `.a.b` field-path selector lambda: `.user.name` -> `|__fp_N| __fp_N.user.name`
        // r[impl lina.cinch5.field-paths]
        if self.starts_field_path() {
            return self.parse_field_path();
        }
        // `@owner/page` — a page path value, `@` glued to its owner and
        // each `/` glued both sides (`x @ a / b` with the slash spaced
        // stays direction-suffix plus a divide).
        // r[impl lina.path-literal]
        if self.at_path_literal() {
            return self.path_literal();
        }
        // r[impl lina.query.zset.notation]
        // `‖z‖` is `z.size()`: the bars group like parentheses
        if self.eat(TokKind::Norm) {
            let inner = self.in_group(|p| p.with_juxta(Juxta::Apply, Self::expr));
            self.expect(TokKind::Norm);
            let inner = self.new_expr(Grouping::new(inner), start);
            return self.method_call(inner, "size", start);
        }
        if self.at(TokKind::DoubleLeftCaret) {
            return self.bit_construct_expr();
        }
        self.parentheticals()
    }

    /// `recv.name()`: the call a piece of notation stands for (`∫ s`, `z⁺`, `‖z‖`).
    fn method_call(&mut self, recv: Expr, name: &str, start: usize) -> Expr {
        let at = self.location(start);
        let callee = self.new_expr(
            Access::Dot {
                left: recv,
                right: self.new_expr(Ident::new(name, at), start),
                kind: AccessKind::Direct,
            },
            start,
        );
        self.new_expr(Call::new(callee, vec![]), start)
    }

    /// `name(args…)`: the call a piece of notation stands for (`q^Δ`).
    fn free_call(&mut self, name: &str, args: Vec<Expr>, start: usize) -> Expr {
        let f = self.new_expr(Ident::synthetic(name), start);
        let args = args.into_iter().map(|value| Argument { name: None, value }).collect();
        self.new_expr(Call::new(f, args), start)
    }

    /// Chains any trailing access expressions (`.field`, `[key]`, `::member`,
    /// `()` calls, `!` unwraps, bare `?` postfix) onto an already-parsed expression.
    pub(crate) fn chain_accesses(&mut self, expr: Expr) -> Expr {
        // postfix on a failed expression only ever earns a second error for the same mistake
        if matches!(expr.kind(), ExprKind::Poison(_)) {
            return expr;
        }
        let mut expr = expr;
        loop {
            // `(` / `[` / `!` opening a line start the next expression (`!x` is a prefix not), the same newline rule
            // `infix_binds` applies to operators -- so `2 * 6 is 12` followed by a line
            // `(3 + 4) * 5 is 35` is two checks, not a call on `12`. Inside a group the
            // newline doesn't matter.
            let fresh_line = self.group_depth == 0 && self.at_line_start();
            expr = match self.peek() {
                TokKind::LeftParenthesis | TokKind::LeftSquare | TokKind::Bang if fresh_line => {
                    break expr;
                }
                TokKind::LeftParenthesis if self.spaced_paren_ends && !self.glued() => break expr,
                TokKind::LeftParenthesis => self.call(expr),
                // A typed lookup passes a type witness as its last argument.
                // Keep spaced comparisons and unrelated member names untouched.
                TokKind::Less if self.glued() && self.typed_lookup(&expr) => {
                    let start = expr.span().start();
                    self.advance();
                    let types = self.list(TokKind::Greater, TokKind::starts_annotation, |p| p.annotation());
                    let ty = if types.len() == 1 { types.into_iter().next().unwrap() }
                        else { Annotation::Tuple(types) };
                    let mut binding = Binding::new(self.ident_at("__lookup_value", start));
                    binding.annotation = Some(ty);
                    let witness = self.new_expr(Closure {
                        parameters: vec![binding],
                        body: self.new_expr(self.ident_at("__lookup_value", start), start),
                        return_type: None,
                    }, start);
                    let call = self.call(expr);
                    let ExprKind::Call(mut c) = call.into_kind() else { return self.poison_expr(start) };
                    c.arguments.push(Argument { name: None, value: witness });
                    self.new_expr(c, start)
                }
                // r[impl lina.query.zset.notation]
                // `z⁺`, `z⁻`: the positive and negative parts, glued after
                // the operand and tighter than any other operator
                TokKind::SupPlus | TokKind::SupMinus | TokKind::SupT if self.glued() => {
                    let at = expr.span().start();
                    let name = if self.at(TokKind::SupPlus) {
                        "added"
                    } else if self.at(TokKind::SupMinus) {
                        "removed"
                    } else {
                        "t"
                    };
                    self.advance();
                    self.method_call(expr, name, at)
                }
                // r[impl lina.query.zset.incremental]
                // `q^Δ` is `incremental(q)`
                TokKind::Incremental => {
                    let at = expr.span().start();
                    self.advance();
                    self.free_call("incremental", vec![expr], at)
                }
                TokKind::LeftSquare | TokKind::HookLeftSquare => self.square_access(expr),
                TokKind::DoubleColon => self.colon_access(expr),
                TokKind::Dot | TokKind::HookDot => self.dot_access(expr),
                // `s with { a.b.c = v }` — deep functional record update.
                // r[impl lina.cinch5.deep-update]
                TokKind::Ident("with") if self.is_deep_update_start() => {
                    self.parse_deep_update(expr)
                }
                // postfix `!` hugs its operand like `x%` — a spaced `!`
                // is *not* an unwrap, it's the next thing: `[!a !b]` is
                // `[!a, !b]` (the `!` starts a fresh element), and
                // `f !x` errors at the statement boundary rather than
                // silently meaning `(f!)(x)`. The `x !`-reads-unwrap
                // spelling is `x!`.
                // r[impl lina.macro.call]
                TokKind::Bang if self.expr_macro_call(&expr) => self.expr_macro(expr),
                TokKind::Bang
                    if self.glued() && expr.as_ident().is_some_and(|i| i.lexeme == "assert") =>
                {
                    self.assert_or_unwrap(expr)
                }
                TokKind::Bang if self.glued() => self.unwrap(expr),
                // `?` hugs like `!`: `x?` propagates, a spaced `?` starts
                // nothing (`?` opens no expression), so `f ?x` errors
                // rather than silently reading `(f?)(x)`.
                TokKind::Hook if self.glued() => self.propagate(expr),
                // `x%` hugs its operand and builds a first-class `Percent` ratio
                // (`Percent::of(x)`), never demoting silently to a bare float.
                // A glued `%` with an operand hugging its right (`2%8`) stays for
                // `binary`, which reads it as `mod`; spaced `a % b` is `mod` too.
                // r[impl lina.num.percent]
                TokKind::Percent
                    if self.glued() && !self.percent_is_infix() =>
                {
                    let at = expr.span().start();
                    self.advance();
                    let pct_ty = self.new_expr(Ident::synthetic("Percent"), at);
                    let path = self.new_expr(
                        Access::DoubleColon {
                            left: pct_ty,
                            right: Ident::synthetic("of"),
                        },
                        at,
                    );
                    self.new_expr(
                        Call::new(
                            path,
                            vec![Argument {
                                name: None,
                                value: expr,
                            }],
                        ),
                        at,
                    )
                }
                // `x↑` — a direction follows its operand and folds the
                // sign in: `v↑` is `+v` along y (up is the positive end)
                // or `-v` in a page that renamed the axis. `x@down` is
                // the word spelling; `x@y` an axis tag without a sign.
                TokKind::RightArrow
                | TokKind::LeftArrow
                | TokKind::UpArrow
                | TokKind::DownArrow
                | TokKind::CircledDot
                | TokKind::CircledTimes
                | TokKind::Rewind
                | TokKind::FastForward
                    if !fresh_line =>
                {
                    self.direction_suffix(expr)
                }
                // `x @up` is the direction word; `x @a/b` — a *spaced*
                // `@`, the path form hugs only itself — is x applied to
                // a path literal. `x@a/b` (glued) stays direction+divide.
                TokKind::At if !fresh_line && !self.starts_field_attr() && !self.spaced_path_ahead() => self.at_suffix(expr),
                // `x y` — juxtaposition applies: `f x` is `f(x)`, the same
                // call `f (x)` already was. Same-line only (the `(`/`[`/`!`
                // rule), atoms only (`f - x` stays subtraction), and never
                // inside a whitespace-separated region like `table {}`.
                tok if !fresh_line
                    && self.juxta == Juxta::Apply
                    && !(self.stream_from && tok == TokKind::Ident("from"))
                    && (tok.starts_juxta_arg()
                        || (tok == TokKind::At && self.spaced_path_ahead()))
                    // `1 b => 2`: an atom right before `=>` is the next
                    // match arm's pattern (a missing `,`), not an argument
                    && self.nth(1) != TokKind::FatArrow
                    && !expr
                        .as_ident()
                        .is_some_and(|i| lex::is_operator_word(&i.lexeme)) =>
                {
                    self.juxta_apply(expr)
                }
                _ => break expr,
            }
        }
    }

    /// `x y` — `x` applied to the atom that follows: `f x` is `f(x)`.
    /// The argument is a unary atom (a name with its own postfix chain,
    /// a literal, a group) parsed with juxtaposition off, so `f x y` is
    /// `(f x) y`.
    fn juxta_apply(&mut self, left: Expr) -> Expr {
        let start = left.span().start();
        let arg = self.with_juxta(Juxta::Off, Self::unary);
        let arg = Argument {
            name: None,
            value: arg,
        };
        self.new_expr(Call::new(left, vec![arg]), start)
    }

    /// `x↑` — a direction glyph after its operand: a *convention claim*,
    /// not a negation. `50↓` is +50 measured down-positive; the checker
    /// inserts a `neg` only where the value meets the opposite
    /// convention. The no-op `+` wrapper carries the signed axis to the
    /// dimension checker.
    fn direction_suffix(&mut self, operand: Expr) -> Expr {
        let start = operand.span().start();
        let tok = self.advance();
        let word = match tok.kind() {
            TokKind::RightArrow => "→",
            TokKind::LeftArrow => "←",
            TokKind::UpArrow => "↑",
            TokKind::DownArrow => "↓",
            TokKind::CircledDot => "⊙",
            TokKind::CircledTimes => "⊗",
            TokKind::Rewind => "⏪",
            TokKind::FastForward => "⏩",
            _ => unreachable!(),
        };
        // the builtin glyphs always resolve — `direction` only fails
        // on words, and a glyph's word is builtin
        let Some((axis, _)) = shared::units::direction(word) else {
            unreachable!()
        };
        let wrapped = self.new_expr(Unary::new(UnaryOp::Positive, operand), start);
        self.directions.insert(wrapped.id(), axis);
        wrapped
    }

    /// `5usd@in`, `x@y` — a named direction or axis after its
    /// operand. A direction word claims its end's convention like the
    /// glyph; an axis name tags without claiming an end. `@word` is
    /// for directions with no glyph (`in`, `inward`): a word that
    /// has one spells it — `x↑`, not `x@up`.
    fn at_suffix(&mut self, operand: Expr) -> Expr {
        let start = operand.span().start();
        self.advance(); // `@`
        let name = self.direction_ident();
        // r[impl lina.unit.direction.postfix]
        if let Some((axis, _)) = shared::units::direction(&name.lexeme) {
            if let Some(glyph) = shared::units::builtin_direction_glyph(&name.lexeme) {
                self.error(Misdirection {
                    src: self.src(),
                    at: self.location(start).into(),
                    msg: format!("`{}` is a direction, and it has a glyph", name.lexeme),
                    label: format!(
                        "write `{glyph}` after the value, not `@{name}`",
                        name = name.lexeme
                    ),
                });
            }
            let wrapped = self.new_expr(Unary::new(UnaryOp::Positive, operand), start);
            self.directions.insert(wrapped.id(), axis);
            return wrapped;
        }
        if let Some(axis) = shared::units::axis_lookup(&name.lexeme) {
            let wrapped = self.new_expr(Unary::new(UnaryOp::Positive, operand), start);
            self.directions.insert(wrapped.id(), axis);
            return wrapped;
        }
        self.error(Misdirection {
            src: self.src(),
            at: self.location(start).into(),
            msg: format!("`@{}` is neither an axis nor a direction", name.lexeme),
            label: "an `axis` decl names its two directions: `axis y (down, up)`".into(),
        });
        operand
    }

    /// `@owner/page` ahead, with space before the `@` — the operand's
    /// argument, not its suffix. `x@a/b` (the `@` hugging `x`) is the
    /// direction spelling and stays direction+divide.
    // r[impl lina.path-literal]
    fn spaced_path_ahead(&self) -> bool {
        !self.glued() && self.at_path_literal()
    }

    /// `@owner/page` ahead? The whole form hugs: `@` touches its
    /// owner and each `/` touches both sides. `x @ a / b` — a slash
    /// with space before it — stays direction-suffix plus a divide.
    // r[impl lina.path-literal]
    fn at_path_literal(&self) -> bool {
        self.peek() == TokKind::At
            && matches!(self.nth(1), TokKind::Ident(_))
            && self.meta_at(1).glued
            && self.nth(2) == TokKind::Slash
            && self.meta_at(2).glued
            && matches!(self.nth(3), TokKind::Ident(_))
            && self.meta_at(3).glued
    }

    /// `@owner/page` — a page path: a str of its own text, so a page
    /// name an op takes (`goto "@owner/page"`) writes without quotes.
    /// More `/name` segments keep hugging (`@a/b/c`); a bare `@owner`
    /// is not a path and stays the "expected expression" it was.
    // r[impl lina.path-literal]
    fn path_literal(&mut self) -> Expr {
        let start = self.next_start();
        self.advance(); // `@`
        let owner = self.require_ident();
        let mut path = format!("@{}", owner.lexeme);
        while self.peek() == TokKind::Slash
            && self.glued()
            && matches!(self.nth(1), TokKind::Ident(_))
            && self.meta_at(1).glued
        {
            self.advance(); // `/`
            path.push('/');
            path.push_str(&self.require_ident().lexeme);
        }
        self.new_expr(Literal::String(path), start)
    }

    /// Postfix chaining for block expressions. `(` and `[` directly after a block are ambiguous
    /// with a following statement (`if c {}` newline `[x]`), so they need parens; `.`/`::`/`!`/`?`
    /// can't start a statement, so once one attaches we hand off to the full `chain_accesses`.
    fn chain_after_block(&mut self, expr: Expr) -> Expr {
        match self.peek() {
            TokKind::Dot
            | TokKind::HookDot
            | TokKind::DoubleColon
            | TokKind::Bang
            | TokKind::Hook => self.chain_accesses(expr),
            _ => expr,
        }
    }

    fn unwrap(&mut self, left: Expr) -> Expr {
        let start = left.span().start();
        self.bump(TokKind::Bang);
        self.new_expr(Unwrap { expr: left }, start)
    }

    /// `expr?` — `expr`'s value, or the enclosing function hands back its
    /// null or its raise (`mimas.propagate`).
    fn propagate(&mut self, left: Expr) -> Expr {
        let start = left.span().start();
        self.bump(TokKind::Hook);
        self.new_expr(Propagate { expr: left }, start)
    }

    /// `assert!(expr)` rewrites to an `if`/`panic` block. Bare `assert!` (no following `(`) is
    /// still unwrap of a binding named `assert`.
    fn assert_or_unwrap(&mut self, assert_ident: Expr) -> Expr {
        let start = assert_ident.span().start();
        self.bump(TokKind::Bang);
        if !self.at(TokKind::LeftParenthesis) {
            return self.new_expr(Unwrap { expr: assert_ident }, start);
        }
        self.bump(TokKind::LeftParenthesis);
        let inner = self.in_group(|p| {
            if p.at(TokKind::RightParenthesis) {
                p.error(AssertArity {
                    src: p.src(),
                    at: p.next_location().into(),
                });
                return p.poison_expr(p.next_start());
            }
            let expr = p.expr();
            if p.eat(TokKind::Comma) && !p.at(TokKind::RightParenthesis) {
                p.error(AssertArity {
                    src: p.src(),
                    at: p.next_location().into(),
                });
            }
            p.expect(TokKind::RightParenthesis);
            expr
        });
        self.rewrite_assert(start, inner)
    }

    fn rewrite_assert(&mut self, start: usize, inner: Expr) -> Expr {
        match Self::skip_groups(&inner).kind().clone() {
            ExprKind::Equality(eq) => {
                let op_text = eq.op.to_string();
                self.rewrite_assert_cmp(start, eq.left, eq.right, eq.op.invert(), op_text)
            }
            ExprKind::In(inn) => {
                let op_text = if inn.condition { "in" } else { "!in" };
                self.rewrite_assert_in(start, inn.left, inn.right, !inn.condition, op_text)
            }
            // `check a ≈ b` reports both sides, as `==` does (r[impl lina.op.approx])
            ExprKind::Evaluation(ev) if ev.op == EvaluationOp::Approx => {
                self.rewrite_assert_approx(start, ev.left, ev.right)
            }
            // r[impl check.report.call]
            ExprKind::Call(call) => self.rewrite_assert_call(start, call, false),
            ExprKind::Unary(u) if u.op == UnaryOp::Not => {
                match Self::skip_groups(&u.right).kind().clone() {
                    ExprKind::Call(call) => self.rewrite_assert_call(start, call, true),
                    _ => self.rewrite_assert_bool(start, inner),
                }
            }
            _ => self.rewrite_assert_bool(start, inner),
        }
    }

    /// A predicate call: each argument is evaluated once into a temp so a
    /// failure can say what the call saw — `is_root_of(2.0, 1.414…) is false`
    /// rather than the source text alone. Literals and closures stay inline
    /// (a closure's parameter types come from the call) and print as written.
    fn rewrite_assert_call(&mut self, start: usize, call: Call, negated: bool) -> Expr {
        let callee = self.source_of(&call.left);
        let mut lets = Vec::new();
        let mut args = Vec::new();
        let mut parts = vec![FStringPart::Literal(format!("assertion failed: {callee}("))];
        for (i, arg) in call.arguments.into_iter().enumerate() {
            if i > 0 {
                parts.push(FStringPart::Literal(", ".into()));
            }
            if let Some(name) = &arg.name {
                parts.push(FStringPart::Literal(format!("{name} = ")));
            }
            let value = match arg.value.kind() {
                ExprKind::Literal(_) | ExprKind::Closure(_) => {
                    parts.push(FStringPart::Literal(self.source_of(&arg.value)));
                    arg.value
                }
                ExprKind::Ident(_) => {
                    parts.push(FStringPart::Expr(arg.value.clone()));
                    arg.value
                }
                _ => {
                    self.assert_id += 1;
                    let ident = self.ident_at(format!("__assert_arg_{}", self.assert_id), start);
                    lets.push(self.synthetic_let(ident.clone(), arg.value, start));
                    let use_site = self.new_expr(ident, start);
                    parts.push(FStringPart::Expr(use_site.clone()));
                    use_site
                }
            };
            args.push(Argument {
                name: arg.name,
                value,
            });
        }
        parts.push(FStringPart::Literal(
            if negated { ") is true" } else { ") is false" }.into(),
        ));
        // the values the call saw, in argument order — what the host
        // opens when this check fails. A closure sits out: its parameter
        // types come from the call itself, so a bare `__check_operand`
        // can't type it, and an opaque `fn` tree adds nothing over the
        // source text the message already shows.
        let witnesses = args
            .iter()
            .filter(|arg| !matches!(arg.value.kind(), ExprKind::Closure(_)))
            .map(|arg| arg.value.clone())
            .collect();
        let rebuilt = self.new_expr(Call::new(call.left, args), start);
        let condition = if negated {
            rebuilt
        } else {
            self.new_expr(Unary::new(UnaryOp::Not, rebuilt), start)
        };
        let message = self.new_expr(FString::new(parts), start);
        self.assert_lets_if(start, lets, condition, message, witnesses)
    }

    fn skip_groups(mut expr: &Expr) -> &Expr {
        while let ExprKind::Grouping(grouping) = expr.kind() {
            expr = &grouping.inner;
        }
        expr
    }

    fn rewrite_assert_cmp(
        &mut self,
        start: usize,
        left: Expr,
        right: Expr,
        inverted: EqualityOp,
        op_text: String,
    ) -> Expr {
        let (left_ident, right_ident) = self.next_assert_temps(start);
        let (left_expr, left_let) = self.assert_operand(left, left_ident, start);
        let (right_expr, right_let) = self.assert_operand(right, right_ident, start);
        let condition = self.new_expr(
            Equality::new(left_expr.clone(), inverted, right_expr.clone()),
            start,
        );
        let message =
            self.assert_pair_message(left_expr.clone(), right_expr.clone(), &op_text, start);
        self.assert_lets_if(
            start,
            [left_let, right_let].into_iter().flatten().collect(),
            condition,
            message,
            vec![left_expr, right_expr],
        )
    }

    /// `check a ≈ b`: each side evaluated once, and a failure says both
    /// values, `assertion failed: 21.77 ≈ 30.0`.
    fn rewrite_assert_approx(&mut self, start: usize, left: Expr, right: Expr) -> Expr {
        // `check a ≈ b ± tol`: the interval `b ± tol` holds `a` (its `rapprox`), and a
        // failure says how far off `a` was:
        // `assertion failed: 1.0 ≈ 1.1 ± 1e-6 (off by 0.1)` (r[impl lina.check.approx-tol])
        if let ExprKind::Call(call) = right.kind()
            && let ExprKind::Access(Access::DoubleColon { left: head, right: name }) = call.left.kind()
            && matches!(head.kind(), ExprKind::Ident(i) if i.lexeme == "Interval")
            && name.lexeme == "tol"
            && call.arguments.len() == 2
        {
            let mid = call.arguments[0].value.clone();
            let tol = call.arguments[1].value.clone();
            let tol_text = self.source_of(&tol);
            let (left_ident, mid_ident) = self.next_assert_temps(start);
            let (left_expr, left_let) = self.assert_operand(left, left_ident, start);
            let (mid_expr, mid_let) = self.assert_operand(mid, mid_ident, start);
            let interval = self.plus_minus(mid_expr.clone(), tol, start);
            let close = self.new_expr(Evaluation::new(left_expr.clone(), EvaluationOp::Approx, interval), start);
            let condition = self.new_expr(Unary::new(UnaryOp::Not, close), start);
            let diff = self.new_expr(Evaluation::new(left_expr.clone(), EvaluationOp::Minus, mid_expr.clone()), start);
            let diff = self.new_expr(Grouping::new(diff), start);
            let abs = self.new_expr(
                Access::Dot { left: diff, right: self.new_expr(Ident::synthetic("abs"), start), kind: AccessKind::Direct },
                start,
            );
            let off = self.new_expr(Call::new(abs, vec![]), start);
            let message = self.new_expr(
                FString::new(vec![
                    FStringPart::Literal("assertion failed: ".into()),
                    FStringPart::Expr(left_expr.clone()),
                    FStringPart::Literal(" ≈ ".into()),
                    FStringPart::Expr(mid_expr.clone()),
                    FStringPart::Literal(format!(" ± {tol_text} (off by ")),
                    FStringPart::Expr(off),
                    FStringPart::Literal(")".into()),
                ]),
                start,
            );
            return self.assert_lets_if(
                start,
                [left_let, mid_let].into_iter().flatten().collect(),
                condition,
                message,
                vec![left_expr, mid_expr],
            );
        }
        let (left_ident, right_ident) = self.next_assert_temps(start);
        let (left_expr, left_let) = self.assert_operand(left, left_ident, start);
        let (right_expr, right_let) = self.assert_operand(right, right_ident, start);
        let close = self.new_expr(
            Evaluation::new(left_expr.clone(), EvaluationOp::Approx, right_expr.clone()),
            start,
        );
        let condition = self.new_expr(Unary::new(UnaryOp::Not, close), start);
        let message = self.assert_pair_message(left_expr.clone(), right_expr.clone(), "≈", start);
        self.assert_lets_if(
            start,
            [left_let, right_let].into_iter().flatten().collect(),
            condition,
            message,
            vec![left_expr, right_expr],
        )
    }

    /// The use-site operand for an assert pair: literals don't need the
    /// evaluate-once temp (and `let __n = null` would trip the bare-null
    /// lint), so they inline; anything else gets `let __tmp = expr`.
    fn assert_operand(&mut self, expr: Expr, ident: Ident, start: usize) -> (Expr, Option<Stmt>) {
        if matches!(expr.kind(), ExprKind::Literal(_)) {
            return (expr, None);
        }
        (
            self.new_expr(ident.clone(), start),
            Some(self.synthetic_let(ident, expr, start)),
        )
    }

    fn rewrite_assert_in(
        &mut self,
        start: usize,
        left: Expr,
        right: Expr,
        fail_when: bool,
        op_text: &str,
    ) -> Expr {
        let (left_ident, right_ident) = self.next_assert_temps(start);
        let (left_expr, left_let) = self.assert_operand(left, left_ident, start);
        let (right_expr, right_let) = self.assert_operand(right, right_ident, start);
        let condition = self.new_expr(
            In::new(left_expr.clone(), right_expr.clone(), fail_when),
            start,
        );
        let message = self.assert_pair_message(left_expr.clone(), right_expr.clone(), op_text, start);
        self.assert_lets_if(
            start,
            [left_let, right_let].into_iter().flatten().collect(),
            condition,
            message,
            vec![left_expr, right_expr],
        )
    }

    /// The fallback `check <expr>`: the checked value itself is what a
    /// failure should open, so it goes through `assert_operand` like a
    /// comparison side — evaluated once into a temp, then both the
    /// condition and the witness read the temp. An ident or literal
    /// needs no temp: reading it again costs nothing.
    fn rewrite_assert_bool(&mut self, start: usize, inner: Expr) -> Expr {
        let snippet = self.source_of(&inner);
        let (value, value_let) = match inner.kind() {
            ExprKind::Literal(_) | ExprKind::Ident(_) => (inner, None),
            _ => {
                self.assert_id += 1;
                let ident = self.ident_at(format!("__assert_arg_{}", self.assert_id), start);
                self.assert_operand(inner, ident, start)
            }
        };
        let condition = self.new_expr(Unary::new(UnaryOp::Not, value.clone()), start);
        let message = self.new_expr(
            Literal::String(format!("assertion failed: {snippet}")),
            start,
        );
        self.assert_lets_if(
            start,
            value_let.into_iter().collect(),
            condition,
            message,
            vec![value],
        )
    }

    fn next_assert_temps(&mut self, start: usize) -> (Ident, Ident) {
        self.assert_id += 1;
        let n = self.assert_id;
        (
            self.ident_at(format!("__assert_left_{n}"), start),
            self.ident_at(format!("__assert_right_{n}"), start),
        )
    }

    fn ident_at(&self, name: impl Into<String>, start: usize) -> Ident {
        Ident::new(name, self.location(start))
    }

    /// `let __assert_* = value` gets the operand's own span, not the whole
    /// check's: a failed check's tape (r[impl check.tape] in emit) records
    /// each operand let at the statement's location, so the strip names the
    /// subexpression that produced the value.
    fn synthetic_let(&self, name: Ident, value: Expr, start: usize) -> Stmt {
        let loc = value.location();
        Stmt::new(
            Let {
                left: Pat::new(PatKind::Ident(name), self.location(start)),
                annotation: None,
                right: value,
                else_branch: None,
            }
            .into(),
            NodeId::new(),
            loc,
        )
    }

    fn assert_pair_message(&self, left: Expr, right: Expr, op: &str, start: usize) -> Expr {
        self.new_expr(
            FString::new(vec![
                FStringPart::Literal("assertion failed: ".into()),
                FStringPart::Expr(left),
                FStringPart::Literal(format!(" {op} ")),
                FStringPart::Expr(right),
            ]),
            start,
        )
    }

    /// The assert desugar's tail: `body` (the operand lets), then
    /// `if (condition) { __check_operand(w0); __check_operand(w1); …;
    /// panic(message) }`. `witnesses` are the operand values the message
    /// names — the use-site exprs, temps or inlined literals, so nothing
    /// with an effect runs twice. One call each, not one `[…]` list:
    /// each keeps its operand's own type where a list would force them
    /// to share one. `__check_operand` hands them to the host before
    /// `panic` unwinds: a failed check keeps its operands as inspectable
    /// trees, not just inside the message's text.
    fn assert_lets_if(
        &self,
        start: usize,
        body: Vec<Stmt>,
        condition: Expr,
        message: Expr,
        witnesses: Vec<Expr>,
    ) -> Expr {
        let mut then = Vec::with_capacity(witnesses.len() + 1);
        // a block check records its failure and the run goes on: no
        // operands (they would ride onto whatever check runs next) and no
        // panic (r[impl check.block])
        if let Some((name, within)) = self.soft_check.clone() {
            let args = vec![self.str_lit(&name, start), self.str_lit(&within, start), message];
            let miss = self.internal_call("__check_miss", args, start);
            then.push(self.new_stmt(StmtKind::Expr(miss), start));
            return self.assert_if_block(start, body, condition, then);
        }
        for witness in witnesses {
            let record = self.new_expr(
                Call::new(
                    self.new_expr(self.ident_at("__check_operand", start), start),
                    vec![Argument {
                        name: None,
                        value: witness,
                    }],
                ),
                start,
            );
            then.push(self.new_stmt(StmtKind::Expr(record), start));
        }
        let panic_call = self.new_expr(
            Call::new(
                self.new_expr(self.ident_at("panic", start), start),
                vec![Argument {
                    name: None,
                    value: message,
                }],
            ),
            start,
        );
        then.push(self.new_stmt(StmtKind::Expr(panic_call), start));
        self.assert_if_block(start, body, condition, then)
    }

    /// `{ <body>; if <condition> { <then> } }`, the tail of every assert rewrite.
    fn assert_if_block(&self, start: usize, mut body: Vec<Stmt>, condition: Expr, then: Vec<Stmt>) -> Expr {
        let then_body = self.new_expr(
            Block {
                body: then,
                yielded_expr: None,
            },
            start,
        );
        let iff = self.new_expr(
            If {
                condition,
                main_body: then_body,
                else_expr: None,
                binding: None,
            },
            start,
        );
        body.push(self.new_stmt(StmtKind::Expr(iff), start));
        self.new_expr(
            Block {
                body,
                yielded_expr: None,
            },
            start,
        )
    }

    fn typed_lookup(&self, left: &Expr) -> bool {
        let name = match left.kind() {
            ExprKind::Access(Access::DoubleColon { right, .. }) => right.lexeme.as_str(),
            ExprKind::Access(Access::Dot { right, .. }) => match right.as_ident() {
                Some(id) => id.lexeme.as_str(),
                None => return false,
            },
            _ => return false,
        };
        if !matches!(name, "res" | "query" | "events" | "table" | "column" | "remove") { return false }
        let mut depth = 1;
        for i in 1..=64 {
            match self.nth(i) {
                TokKind::Less => depth += 1,
                TokKind::Greater => depth -= 1,
                TokKind::DoubleRightCaret => depth -= 2,
                TokKind::Ident(_) | TokKind::Comma | TokKind::DoubleColon => {}
                _ => return false,
            }
            if depth <= 0 { return depth == 0 && self.nth(i+1) == TokKind::LeftParenthesis }
        }
        false
    }

    // r[impl lina.apl.op-as-fn]
    /// Binary operators accepted in operator-as-fn position (`(+)`,
    /// `xs.running(+)`, `xs.zip(ys, -)`).
    fn op_as_fn_tok(kind: TokKind<'_>) -> bool {
        matches!(
            kind,
            TokKind::Plus
                | TokKind::Minus
                | TokKind::Star
                | TokKind::Slash
                | TokKind::Percent
                | TokKind::DoubleAmpersand
                | TokKind::DoublePipe
                | TokKind::DoubleEqual
                | TokKind::BangEqual
                | TokKind::Less
                | TokKind::LessEqual
                | TokKind::Greater
                | TokKind::GreaterEqual
        )
    }

    /// Desugar an operator-as-fn token into a synthetic 2-arg closure
    /// `|__op_a, __op_b| __op_a <op> __op_b`. Zero new IR opcodes or backend
    /// changes required.
    fn make_op_closure(&mut self, tok: TokKind<'s>, start: usize) -> Expr {
        let a_ident = self.ident_at("__op_a", start);
        let b_ident = self.ident_at("__op_b", start);
        let left = self.new_expr(a_ident.clone(), start);
        let right = self.new_expr(b_ident.clone(), start);
        let op = match tok {
            TokKind::Plus => BinaryOp::Eval(EvaluationOp::Plus),
            TokKind::Minus => BinaryOp::Eval(EvaluationOp::Minus),
            TokKind::Star => BinaryOp::Eval(EvaluationOp::Multiply),
            TokKind::Slash => BinaryOp::Eval(EvaluationOp::Divide),
            TokKind::Percent => BinaryOp::Eval(EvaluationOp::Modulo),
            TokKind::DoubleAmpersand => BinaryOp::Logical(LogicalOp::And),
            TokKind::DoublePipe => BinaryOp::Logical(LogicalOp::Or),
            TokKind::DoubleEqual => BinaryOp::Equality(EqualityOp::Equal),
            TokKind::BangEqual => BinaryOp::Equality(EqualityOp::NotEqual),
            TokKind::Less => BinaryOp::Equality(EqualityOp::Less),
            TokKind::LessEqual => BinaryOp::Equality(EqualityOp::LessOrEqual),
            TokKind::Greater => BinaryOp::Equality(EqualityOp::Greater),
            TokKind::GreaterEqual => BinaryOp::Equality(EqualityOp::GreaterOrEqual),
            _ => unreachable!("guarded by op_as_fn_tok"),
        };
        let body = self.op_expr(op, left, right, start);
        self.new_expr(
            Closure {
                parameters: vec![Binding::new(a_ident), Binding::new(b_ident)],
                body,
                return_type: None,
            },
            start,
        )
    }

    fn call(&mut self, left: Expr) -> Expr {
        let start = left.span().start();
        // `f_(x)` isn't a call anyone means to write -- `name_(…)` only
        // exists as destructure sugar in patterns, so treat it as a mistake.
        let tail = match left.kind() {
            ExprKind::Ident(id) => Some(id),
            ExprKind::Access(Access::DoubleColon { right, .. }) => Some(right),
            ExprKind::Access(Access::Dot { right, .. }) => match right.kind() {
                ExprKind::Ident(id) => Some(id),
                _ => None,
            },
            _ => None,
        };
        if let Some(id) = tail {
            if id.lexeme.len() > 1 && id.lexeme.ends_with('_') {
                self.error(Misdirection {
                    src: self.src(),
                    at: left.location().into(),
                    msg: format!(
                        "`{}(…)` reads as prefix destructuring, which only exists in pattern position",
                        id.lexeme
                    ),
                    label: format!(
                        "calling a `{}` name isn't valid -- rename it to drop the trailing `_`",
                        id.lexeme
                    ),
                });
            }
        }
        self.bump(TokKind::LeftParenthesis);
        let mut named = false;
        let arguments = self.in_group(|p| {
            p.with_juxta(Juxta::Comma, |p| {
                p.list(
                    TokKind::RightParenthesis,
                    |k| k.starts_expr() || k == TokKind::TripleDot || Self::op_as_fn_tok(k),
                    |p| {
                        if p.eat(TokKind::TripleDot) {
                            let sp_start = p.next_start();
                            let inner = p.struct_literals(true, Self::expr);
                            return Argument {
                                name: None,
                                value: p.generator_call("__spread", vec![inner], sp_start),
                            };
                        }
                        if Self::op_as_fn_tok(p.peek())
                            && matches!(p.nth(1), TokKind::Comma | TokKind::RightParenthesis)
                        {
                            let op_start = p.next_start();
                            let op = p.peek();
                            p.advance();
                            return Argument {
                                name: None,
                                value: p.make_op_closure(op, op_start),
                            };
                        }
                        let value = p.struct_literals(true, Self::expr);
                    if !p.at(TokKind::Equal) {
                        if named {
                            p.error(NamedBeforePositional {
                                src: p.src(),
                                at: value.location().into(),
                            });
                        }
                        return Argument { name: None, value };
                    }
                    named = true;
                    let name = match value.kind() {
                        // a parameter's name, never a template's renamed local
                        ExprKind::Ident(ident) => Some(macros::unhygienic(ident)),
                        _ => {
                            p.error(p.unexpected_token());
                            None
                        }
                    };
                    p.bump(TokKind::Equal);
                    let value = if Self::op_as_fn_tok(p.peek())
                        && matches!(p.nth(1), TokKind::Comma | TokKind::RightParenthesis)
                    {
                        let op_start = p.next_start();
                        let op = p.peek();
                        p.advance();
                        p.make_op_closure(op, op_start)
                    } else {
                        p.expr()
                    };
                    Argument { name, value }
                })
            })
        });
        // r[impl lina.fx.pact-effect]
        let (left, arguments) = self.pact_fx_call(left, arguments);
        self.new_expr(Call::new(left, arguments), start)
    }

    fn dot_access(&mut self, left: Expr) -> Expr {
        let start = left.span().start();
        let kind = AccessKind::try_from(self.advance().kind()).expect("dispatched on a dot");
        // JS-style optional index `a?.[i]` and optional call `a?.(args)`
        if kind == AccessKind::Option && self.at(TokKind::LeftSquare) {
            self.bump(TokKind::LeftSquare);
            let outer = std::mem::replace(&mut self.range_values, false);
            let key = self.struct_literals(true, Self::expr);
            self.range_values = outer;
            self.expect(TokKind::RightSquare);
            return self.new_expr(Access::Square { left, key, kind: AccessKind::Option }, start);
        }
        if kind == AccessKind::Option && self.at(TokKind::LeftParenthesis) {
            let call = self.call(left);
            if let ExprKind::Call(c) = call.into_kind() {
                let mut args = vec![Argument { name: None, value: c.left }];
                args.extend(c.arguments);
                let callee = self.new_expr(self.ident_at("__opt_call", start), start);
                return self.new_expr(Call::new(callee, args), start);
            }
            return self.poison_expr(start);
        }
        // `v.in(px)`, `v.in(px↕)`: a plain number lifted into a unit, the inverse of
        // `q.to(1px)`. It is `v * 1px`, spelled so the lift reads as one
        // (r[impl lina.unit.in])
        if kind == AccessKind::Direct && self.at(TokKind::In) && matches!(self.nth(1), TokKind::LeftParenthesis) {
            self.advance();
            self.advance();
            let unit_start = self.next_start();
            while !self.at(TokKind::RightParenthesis) && !self.at(TokKind::Eof) {
                self.advance();
            }
            let unit_end = self.next_start();
            self.expect(TokKind::RightParenthesis);
            let text = self.src.inner().get(unit_start..unit_end).map(str::trim).unwrap_or("").to_string();
            let Some((dim, scale)) = shared::units::parse(&text) else {
                self.error_here(UnknownUnit { src: self.src(), at: self.location(unit_start).into(), unit: text });
                return self.poison_expr(start);
            };
            let one = if dim.is_integer() && scale.fract() == 0.0 { Literal::Int(scale as i64) } else { Literal::Float(scale) };
            let one = self.new_expr(one, unit_start);
            self.quantities.insert(one.id(), dim);
            self.quantity_units.insert(one.id(), text);
            return self.new_expr(Evaluation::new(left, EvaluationOp::Multiply, one), start);
        }
        // the member spans just its own token, not back to the start of the receiver
        let member_start = self.next_start();
        let right = match self.peek() {
            TokKind::Ident(_) => {
                let ident = self.require_ident();
                self.new_expr(ident, member_start)
            }
            tok if tok.keyword_ident().is_some() && !self.at_line_start() => {
                let ident = self.require_field_name();
                self.new_expr(ident, member_start)
            }
            // take the int token directly -- `parser.literal()` would chain further accesses,
            // which would steal a trailing `.foo()` from the *outer* dot (`a.0.pairs()` would
            // misparse as `a . (0.pairs())`). The outer chain_accesses loop owns chaining.
            TokKind::Int(index) => {
                self.advance();
                self.new_expr(Literal::Int(index), member_start)
            }
            _ => {
                self.error_here(InvalidDotAccess {
                    src: self.src(),
                    at: self.location(start).into(),
                });
                self.poison_expr(start)
            }
        };
        self.new_expr(Access::Dot { left, right, kind }, start)
    }

    fn colon_access(&mut self, left: Expr) -> Expr {
        let start = left.span().start();
        self.bump(TokKind::DoubleColon);
        let right = self.require_member_name();
        // `kit_a::rect`: a region of this spliced source qualifies the name,
        // which the solver reads as "`rect` of region `kit-a`".
        // r[impl lina.region.qualified]
        if let ExprKind::Ident(region) = left.kind()
            && self.is_region(&region.lexeme)
        {
            let name = format!("{}::{}", region.lexeme, right.lexeme);
            return self.new_expr(Ident::new(name, self.location(start)), start);
        }
        self.new_expr(Access::DoubleColon { left, right }, start)
    }

    /// Whether `name` spells a named region of this source (`man_kit` for
    /// `//# page: man-kit`) or a sibling bare-included file region.
    fn is_region(&self, name: &str) -> bool {
        self.regions
            .iter()
            .any(|(_, r)| !r.is_empty() && r.replace('-', "_") == name)
            || self
                .known_regions
                .iter()
                .any(|r| !r.is_empty() && r.replace('-', "_") == name)
    }

    /// The region a byte offset of this source falls in (`""` for the
    /// page's own text).
    pub(super) fn region_at(&self, at: usize) -> String {
        self.regions
            .iter()
            .rev()
            .find(|(s, _)| *s <= at)
            .map(|(_, n)| n.clone())
            .unwrap_or_default()
    }

    fn square_access(&mut self, left: Expr) -> Expr {
        let start = left.span().start();
        let kind = AccessKind::try_from(self.advance().kind()).expect("dispatched on a square");
        // Empty lower bound. Leave :: alone so qualified names still parse.
        if kind == AccessKind::Direct && (self.at(TokKind::DoubleDot) || self.at(TokKind::DoubleDotEqual) || self.at(TokKind::Colon)) {
            let inclusive = self.at(TokKind::DoubleDotEqual);
            self.advance();
            if !inclusive && self.eat(TokKind::RightSquare) {
                let zero = self.new_expr(Literal::Int(0), start);
                return self.slice_call(left, zero, None, false, start);
            }
            let end = self.struct_literals(true, Self::expr);
            self.expect(TokKind::RightSquare);
            let zero = self.new_expr(Literal::Int(0), start);
            return self.slice_call(left, zero, Some(end), inclusive, start);
        }
        let outer = std::mem::replace(&mut self.range_values, false);
        let key = self.struct_literals(true, Self::expr);
        self.range_values = outer;
        // `xs[a..b]`, `xs[a..=b]`, `xs[a..]` and half-open colon aliases.
        if kind == AccessKind::Direct && (self.at(TokKind::DoubleDot) || self.at(TokKind::DoubleDotEqual) || self.at(TokKind::Colon)) {
            let inclusive = self.at(TokKind::DoubleDotEqual);
            self.advance();
            let end = if self.at(TokKind::RightSquare) {
                None
            } else {
                Some(self.struct_literals(true, Self::expr))
            };
            self.expect(TokKind::RightSquare);
            return self.slice_call(left, key, end, inclusive, start);
        }
        let key = if self.eat(TokKind::Comma) {
            let mut keys = vec![key];
            while !self.at(TokKind::RightSquare) && !self.at(TokKind::Eof) {
                keys.push(self.struct_literals(true, Self::expr));
                if !self.eat(TokKind::Comma) { break; }
            }
            self.new_expr(Literal::Tuple(keys), start)
        } else { key };
        self.expect(TokKind::RightSquare);
        self.new_expr(Access::Square { left, key, kind }, start)
    }

    /// A slice as the method it means: `xs[a..b]` is `xs.slice(a, b)`,
    /// `xs[a..=b]` is `xs.slice(a, b + 1)`, and `xs[a..]` is
    /// `xs.slice_from(a)`. `xs` is evaluated once. r[impl lina.slice]
    fn slice_call(&self, left: Expr, from: Expr, end: Option<Expr>, inclusive: bool, start: usize) -> Expr {
        let at = self.location(start);
        let method = |name: &str| Ident::new(name, at);
        let arg = |value: Expr| Argument { name: None, value };
        let (name, args) = match end {
            None => ("slice_from", vec![arg(from)]),
            Some(end) => {
                let end = if inclusive {
                    let one = self.new_expr(Literal::Int(1), start);
                    self.new_expr(Evaluation::new(end, EvaluationOp::Plus, one), start)
                } else {
                    end
                };
                ("slice", vec![arg(from), arg(end)])
            }
        };
        let callee = self.new_expr(
            Access::Dot { left, right: self.new_expr(method(name), start), kind: AccessKind::Direct },
            start,
        );
        self.new_expr(Call::new(callee, args), start)
    }

    fn parentheticals(&mut self) -> Expr {
        let start = self.next_start();
        if !self.eat(TokKind::LeftParenthesis) {
            return if self.record_start() {
                self.record_literal()
            } else if self.keyed_dict_start() {
                self.keyed_dict_literal()
            } else {
                self.block()
            };
        }
        // `(...)` is a fresh expression boundary: modes disarmed by an
        // enclosing head (`if`, `for .. in`, `table`) re-arm inside
        self.in_group(|p| {
            p.with_juxta(Juxta::Apply, |p| {
                if p.eat(TokKind::RightParenthesis) {
                    return p.new_expr(Literal::Unit, start);
                }
                if Self::op_as_fn_tok(p.peek()) && p.nth(1) == TokKind::RightParenthesis {
                    let op_start = p.next_start();
                    let op = p.peek();
                    p.advance();
                    p.expect(TokKind::RightParenthesis);
                    return p.make_op_closure(op, op_start);
                }
                let first = p.struct_literals(true, Self::expr);
                if !p.eat(TokKind::Comma) {
                    p.expect(TokKind::RightParenthesis);
                    return p.new_expr(Grouping::new(first), start);
                }
                let mut members = vec![first];
                members.extend(
                    p.list(TokKind::RightParenthesis, TokKind::starts_expr, |p| {
                        p.struct_literals(true, Self::expr)
                    }),
                );
                p.new_expr(Literal::Tuple(members), start)
            })
        })
    }

    /// At a `{` in expression position: does a bare-brace literal open here rather
    /// than a block? `{ name: …` and `{ "key": …` always do (no statement starts
    /// with a name and one colon), `{ a, b }` does (a comma never follows a block's
    /// first statement), and `{ name = …, …` does once a comma follows the first
    /// value on its line — a lone `{ x = 1 }` stays the block that assigns `x`.
    /// r[impl lina.record.literal] r[impl lina.record.separator]
    fn record_start(&self) -> bool {
        if self.peek() != TokKind::LeftBrace {
            return false;
        }
        // `{:}`: the empty dict
        if self.nth(1) == TokKind::Colon && self.nth(2) == TokKind::RightBrace {
            return true;
        }
        // `{ ...base, ... }`: spread opens a record literal
        if self.nth(1) == TokKind::TripleDot {
            return true;
        }
        let key = self.nth(1);
        let named = key.is_ident();
        let kw_key = key.keyword_ident().is_some();
        if !named && !kw_key && !matches!(key, TokKind::String(_)) {
            return false;
        }
        match self.nth(2) {
            TokKind::Colon => true,
            TokKind::Comma => named,
            TokKind::Equal if named => {
                // scan the first value at bracket depth 0: a comma on its line
                // makes it an entry; `;`, `}` or a line break first, a block
                let mut depth = 0i32;
                let mut i = self.next + 3;
                while i < self.tokens.len() {
                    let tok = &self.tokens[i];
                    if depth == 0 && self.meta[i].newline {
                        return false;
                    }
                    match tok.kind() {
                        TokKind::LeftParenthesis | TokKind::LeftSquare | TokKind::LeftBrace => depth += 1,
                        TokKind::RightParenthesis | TokKind::RightSquare => depth -= 1,
                        TokKind::RightBrace => {
                            if depth == 0 {
                                return false;
                            }
                            depth -= 1
                        }
                        TokKind::Comma if depth == 0 => return true,
                        TokKind::SemiColon | TokKind::Eof if depth == 0 => return false,
                        _ => {}
                    }
                    i += 1;
                }
                false
            }
            _ => false,
        }
    }

    /// At a `{` in expression position: does a dict literal whose keys are
    /// values open here (`{1: "a"}`, `{C::R: 1}`, `{(0, 1): "b"}`)? The first
    /// key starts with a number, a `-`, a `(`, a `#` atom, or a name that a
    /// `::`, `{`, `(`, `.` or `[` follows, and a `:` follows the key at
    /// bracket depth 0 on its line. No statement continues with a `:`, so a
    /// block never reads this way. A bare name key (`{x: 1}`) stays a record
    /// field, the string `"x"`.
    /// r[impl lina.dict.key.literal]
    fn keyed_dict_start(&self) -> bool {
        if self.peek() != TokKind::LeftBrace {
            return false;
        }
        let opens = match self.nth(1) {
            TokKind::Int(_) | TokKind::Float(_) | TokKind::Minus | TokKind::LeftParenthesis => true,
            TokKind::Hash => true,
            // `C::R`, a struct literal `P { x: 1 }`, a call `f(1)`, `a.b`, `xs[0]`
            k if k.is_ident() => matches!(
                self.nth(2),
                TokKind::DoubleColon
                    | TokKind::LeftBrace
                    | TokKind::LeftParenthesis
                    | TokKind::Dot
                    | TokKind::LeftSquare
            ),
            _ => false,
        };
        if !opens {
            return false;
        }
        let mut depth = 0i32;
        let mut i = self.next + 1;
        while i < self.tokens.len() {
            if depth == 0 && i > self.next + 1 && self.meta[i].newline {
                return false;
            }
            match self.tokens[i].kind() {
                TokKind::LeftParenthesis | TokKind::LeftSquare | TokKind::LeftBrace => depth += 1,
                TokKind::RightParenthesis | TokKind::RightSquare => depth -= 1,
                TokKind::RightBrace => {
                    if depth == 0 {
                        return false;
                    }
                    depth -= 1
                }
                TokKind::Colon if depth == 0 => return true,
                TokKind::Comma | TokKind::SemiColon | TokKind::Equal | TokKind::Eof
                    if depth == 0 =>
                {
                    return false
                }
                _ => {}
            }
            i += 1;
        }
        false
    }

    /// `{1: "a", 2: "b"}` — a dict literal whose keys are values, any key type
    /// `mimas.dict.key` allows. It lowers to the empty dict filled in order,
    /// `{ let d = {:}; d[1] = "a"; d[2] = "b"; d }`, so the key and value
    /// types come from the entries as an assignment's do.
    /// r[impl lina.dict.key.literal]
    fn keyed_dict_literal(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::LeftBrace);
        self.with_id += 1;
        let name = format!("__dict_{}", self.with_id);
        let empty = self.new_expr(Literal::Record(vec![]), start);
        let mut body = vec![self.synthetic_let(self.ident_at(&name, start), empty, start)];
        self.with_juxta(Juxta::Comma, |p| {
            p.in_group(|p| loop {
                if p.eat(TokKind::RightBrace) {
                    break;
                }
                if p.at(TokKind::Eof) {
                    p.expect(TokKind::RightBrace);
                    break;
                }
                let at = p.next_start();
                let key = p.struct_literals(true, Self::expr);
                p.expect(TokKind::Colon);
                let value = p.struct_literals(true, Self::expr);
                let target = p.new_expr(p.ident_at(&name, at), at);
                let slot = p.new_expr(
                    Access::Square {
                        left: target,
                        key,
                        kind: AccessKind::Direct,
                    },
                    at,
                );
                body.push(p.new_stmt(Assignment::new(slot, AssignmentOp::Identity, value), at));
                if !p.eat(TokKind::Comma) {
                    p.expect(TokKind::RightBrace);
                    break;
                }
            })
        });
        let yielded = self.new_expr(self.ident_at(&name, start), start);
        let expr = self.new_expr(
            Block {
                body,
                yielded_expr: Some(yielded),
            },
            start,
        );
        self.chain_accesses(expr)
    }

    /// `{ a: 1, b = 2, c, "d e": 3 }` — entries take `:` or `=`, a bare name is
    /// shorthand for `name: name`, a quoted key is text. Commas are optional
    /// between entries. r[impl lina.record.literal]
    fn record_literal(&mut self) -> Expr {
        let start = self.next_start();
        self.bump(TokKind::LeftBrace);
        // r[impl lina.dict.empty-literal]
        // `{:}` is the empty dict, the shape Python and Swift give it (`{}`
        // is an empty block here); its value type comes from where it goes
        if self.at(TokKind::Colon) && self.nth(1) == TokKind::RightBrace {
            self.advance();
            self.advance();
            let expr = self.new_expr(Literal::Record(vec![]), start);
            return self.chain_accesses(expr);
        }
        let mut spread_idx = 0usize;
        let elements = self.with_juxta(Juxta::Comma, |p| {
            p.list(
                TokKind::RightBrace,
                |k| {
                    k.is_ident()
                        || k.keyword_ident().is_some()
                        || matches!(k, TokKind::String(_) | TokKind::TripleDot)
                },
                |p| {
                    let location = p.next_location();
                    if p.eat(TokKind::TripleDot) {
                        let sp_start = p.next_start();
                        let inner = p.struct_literals(true, Self::expr);
                        let key = Ident::new(format!("__spread_{spread_idx}"), location);
                        spread_idx += 1;
                        return (key, p.generator_call("__spread", vec![inner], sp_start));
                    }
                    let key = match p.peek() {
                        TokKind::String(_) => {
                            let lit = Literal::try_from(p.peek()).ok();
                            p.advance();
                            match lit {
                                Some(Literal::String(text)) => Ident::new(&text, location),
                                _ => Ident::new("", location),
                            }
                        }
                        tok if tok.keyword_ident().is_some() => p.require_field_name(),
                        _ => p.require_ident(),
                    };
                    if p.at(TokKind::Comma) || p.at(TokKind::RightBrace) {
                        // shorthand: `{ qty, price }` is `{ qty: qty, price: price }`
                        let local = p.hygiene_use(key.clone());
                        let value = p.new_expr(local, key.location.span().start());
                        return (key, value);
                    }
                    if !p.eat(TokKind::Colon) {
                        p.expect(TokKind::Equal);
                    }
                    (key, p.struct_literals(true, Self::expr))
                },
            )
        });
        let expr = self.new_expr(Literal::Record(elements), start);
        self.chain_accesses(expr)
    }

    pub(crate) fn block(&mut self) -> Expr {
        let start = self.next_start();
        if !self.eat(TokKind::LeftBrace) {
            return self.ident();
        }
        let mut body: Vec<Stmt> = vec![];
        self.block_depth += 1;
        // A block is a fresh statement list. Even when the block sits inside `(...)`,
        // statements inside must not inherit infix-across-newline permission -- otherwise
        // `({ c = a\n-b })` would still parse as `c = a - b`.
        let yielded_expr = self.with_group_depth(0, |p| {
            loop {
                if p.eat(TokKind::RightBrace) {
                    break None;
                }
                if p.at(TokKind::Eof) {
                    p.expect(TokKind::RightBrace);
                    break None;
                }
                if let Some(err) = p.line_start_plusminus() {
                    p.reject_stmt(err);
                    continue;
                }
                if !p.peek().starts_stmt() {
                    p.reject_stmt(p.stray_stmt_token());
                    continue;
                }
                let node_start = p.next_start();
                if p.is_with_continuation_stmt() {
                    break Some(p.parse_with_continuation_tail(node_start));
                }
                if p.is_with_flat_scope_stmt() {
                    break Some(p.parse_with_flat_scope_tail(node_start));
                }
                match p.node() {
                    BlockElement::Stmt(stmt) => body.push(stmt),
                    // last node in the block -- this is the yield, not a new stmt
                    BlockElement::MaybeYield(expr) if p.eat(TokKind::RightBrace) => {
                        break Some(expr);
                    }
                    BlockElement::MaybeYield(expr) => body.push(p.expr_stmt(expr, node_start)),
                }
            }
        });
        self.block_depth -= 1;
        self.new_expr(Block { body, yielded_expr }, start)
    }

    /// The bottom of the descent. Anything that isn't an identifier by now isn't an expression.
    fn ident(&mut self) -> Expr {
        let start = self.next_start();
        match self.peek() {
            // we're just gonna hijack this guy...
            TokKind::SelfKeyword => {
                let lexeme = self.advance().to_string();
                self.new_expr(Ident::new(lexeme, self.location(start)), start)
            }
            TokKind::Ident(_) => {
                let ident = self.require_ident();
                let ident = self.hygiene_use(ident);
                self.new_expr(ident, start)
            }
            _ => {
                self.expected("expression");
                self.poison_expr(start)
            }
        }
    }
}

// General/helpers
impl<'s> Parser<'s> {
    /// Turns a bare expression into a statement, which has to end like one.
    fn expr_stmt(&mut self, expr: Expr, start: usize) -> Stmt {
        // Expr's that end with blocks do not need semicolons.
        let semicolon_optional = matches!(
            expr.kind(),
            ExprKind::If(_)
                | ExprKind::Match(_)
                | ExprKind::For(_)
                | ExprKind::Block(_)
                | ExprKind::Loop(_)
                | ExprKind::While(_)
                | ExprKind::Break(_)
                | ExprKind::Continue(_)
                | ExprKind::Collect(_)
                | ExprKind::Return(_)
                | ExprKind::Raise(_),
        ) || matches!(
            expr.kind(),
            ExprKind::Catch(c)
                if matches!(
                    c.handler.kind(),
                    ExprKind::Block(_)
                        | ExprKind::If(_)
                        | ExprKind::Match(_)
                        | ExprKind::For(_)
                        | ExprKind::While(_)
                        | ExprKind::Loop(_)
                        | ExprKind::Catch(_)
                )
        );

        // a keyword from another language (the `elif` in `if a {} elif b {}`) parses as a
        // statement of its own, so the next token is no help in spotting it
        if let ExprKind::Ident(ident) = expr.kind()
            && let Some((msg, label)) = foreign_spelling(&ident.lexeme)
            && !self.at(TokKind::SemiColon)
        {
            self.error(Misdirection {
                src: self.src(),
                at: ident.location.into(),
                msg: msg.into(),
                label: label.into(),
            });
        }

        let stmt = self.new_stmt(StmtKind::Expr(expr), start);
        if semicolon_optional || self.at(TokKind::Eof) {
            // The end of input ends an expression statement (Go's rule):
            // a file — or a page's last card — may close on a bare
            // expression, whose value a host echoes. A `let` or an
            // assignment still wants its `;`.
            // r[impl lina.stmt.trailing]
            self.eat(TokKind::SemiColon);
        } else {
            self.end_stmt(stmt.location());
        }
        stmt
    }

    /// Ends an item the way its kind does: a `const` or a `use` needs its `;`, and the rest
    /// may have one.
    fn end_item(&mut self, item: &Item) {
        if matches!(item.kind(), ItemKind::Const(_) | ItemKind::Use(_)) {
            self.end_stmt(item.location());
        } else {
            self.eat(TokKind::SemiColon);
        }
    }

    /// Ends a statement on its `;` -- or on the newline itself (semicolon insertion, Go's
    /// rule: a newline where the grammar wants a `;` counts as one), or right before the
    /// block's closing `}` (Go's other rule, and Rust's: `{ i += 1 }` needs no `;`). The `}`
    /// is left for the block, which then has no yielded value -- the same as if the `;` were
    /// written. When something the statement couldn't use is in the way, the rest of the
    /// line goes with it.
    fn end_stmt(&mut self, stmt: Location) {
        if self.eat(TokKind::SemiColon) || self.at_line_start() || self.at(TokKind::RightBrace) {
            return;
        }
        let stray = !self.peek().ends_stmt() && !self.at_line_start();
        if let TokKind::Ident(name) = self.peek()
            && let Some((msg, label)) = foreign_spelling(name)
        {
            self.error(Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: msg.into(),
                label: label.into(),
            });
        } else if stray {
            self.error(self.unexpected_token());
        } else {
            self.error(MissingSemiColon {
                src: self.src(),
                at: stmt.into(),
            });
        }
        if stray {
            self.skip_stmt();
            self.eat(TokKind::SemiColon);
        }
    }

    /// The value of a `return` or a `break`, when there is one.
    fn optional_expr(&mut self) -> Option<Expr> {
        self.peek().starts_expr().then(|| self.expr())
    }

    pub(crate) fn annotation(&mut self) -> Annotation {
        fn inner(parser: &mut Parser) -> Annotation {
            // `x: inout T` -- a parameter's call convention. Parsed anywhere a
            // type can appear; the checker owns rejecting it off a parameter.
            if parser.at(TokKind::Ident("inout")) {
                let kw = parser.require_ident();
                return Annotation::Inout(kw, Box::new(inner(parser)));
            }
            let atom = parser.annotation_atom();

            if parser.at(TokKind::Plus) {
                let Annotation::Ty(first) = atom else {
                    parser.reject(NonPactInBound {
                        src: parser.src(),
                        at: parser.next_location().into(),
                    });
                    return Annotation::Poison(Poison);
                };
                let mut idents = vec![first];
                while parser.eat(TokKind::Plus) {
                    idents.push(parser.require_ident());
                }
                if parser.at(TokKind::Hook) || parser.at(TokKind::Bang) {
                    parser.reject(PactBoundConstraint {
                        src: parser.src(),
                        at: parser.next_location().into(),
                    });
                }
                return Annotation::Bounds(idents);
            }

            let mut annotation = atom;
            loop {
                if parser.eat(TokKind::Hook) {
                    annotation = Annotation::Option(Box::new(annotation));
                } else if parser.eat(TokKind::Bang) {
                    annotation = Annotation::Result(Box::new(annotation));
                } else if parser.at(TokKind::DoubleHook) {
                    // `T??` lexes as one DoubleHook (the coalesce operator), so without this
                    // arm it dies on a generic "expected token"
                    parser.error(DoubledOption {
                        src: parser.src(),
                        at: parser.next_location().into(),
                    });
                    parser.bump(TokKind::DoubleHook);
                    annotation = Annotation::Option(Box::new(annotation));
                } else {
                    break;
                }
            }
            if parser.at(TokKind::Plus) {
                parser.reject(PactBoundConstraint {
                    src: parser.src(),
                    at: parser.next_location().into(),
                });
            }
            annotation
        }
        // `A - B - C | D`: `-` binds tighter than `|`, and both are looser
        // than a postfix `?`/`!` (r[impl lina.union.syntax])
        fn diff(parser: &mut Parser) -> Annotation {
            let mut left = inner(parser);
            while parser.at(TokKind::Minus) && parser.nth(1).starts_annotation() {
                parser.bump(TokKind::Minus);
                let right = inner(parser);
                left = Annotation::Difference(Box::new(left), Box::new(right));
            }
            left
        }
        fn union(parser: &mut Parser, allow: bool) -> Annotation {
            let first = diff(parser);
            if !allow || !parser.at(TokKind::Pipe) || !parser.nth(1).starts_annotation() {
                return first;
            }
            let mut members = vec![first];
            while parser.at(TokKind::Pipe) && parser.nth(1).starts_annotation() {
                parser.bump(TokKind::Pipe);
                members.push(diff(parser));
            }
            Annotation::Union(members)
        }
        // `fn(int) -> bool`, `Fn(int)`, `impl Fn`: the function-type
        // habits from other languages -- Mimas writes `(params) -> ret`
        // bare, and `fn` belongs to declarations.
        // r[impl lina.fn.type-spelling]
        let fn_type_habit = self.at(TokKind::Fn)
            || self.at(TokKind::Impl)
            || (self.at(TokKind::Ident("Fn")) && self.nth(1) == TokKind::LeftParenthesis);
        if fn_type_habit || !self.peek().starts_annotation() {
            if fn_type_habit {
                self.reject(Misdirection {
                    src: self.src(),
                    at: self.next_location().into(),
                    msg: "a function type is written `(int) -> bool`".into(),
                    label: "`fn` is for declaring functions".into(),
                });
            } else {
                self.expected("type");
            }
            return Annotation::Poison(Poison);
        }
        // a closure parameter's own annotation stops at `|`; anything nested
        // in brackets inside it may take a union again (`ungrouped`)
        let allow = !self.no_union;
        let base = self
            .nested(|p| union(p, allow))
            .unwrap_or(Annotation::Poison(Poison));
        if self.eat(TokKind::Use) {
            let loc = self.next_location();
            let grade = self.parse_grade_spec();
            Annotation::Graded(Box::new(base), grade, loc)
        } else {
            base
        }
    }

    /// Parse the grade spec after `use` in a graded type annotation:
    /// `0`, `1`, `2`, `0..1`, `1..1`, `1..∞`, `0..∞`, `1..inf`, `linear`, `affine`,
    /// `relevant`, `unrestricted`.
    fn parse_grade_spec(&mut self) -> String {
        let parse_atom = |p: &mut Parser| -> Option<String> {
            match p.peek() {
                TokKind::Int(n) => {
                    p.advance();
                    Some(n.to_string())
                }
                TokKind::Ident(s) => {
                    let s = s.to_string();
                    p.advance();
                    Some(s)
                }
                _ => None,
            }
        };
        let Some(first) = parse_atom(self) else {
            self.expected("usage grade (e.g. `1`, `0..1`, `linear`, `affine`)");
            return String::new();
        };
        if self.eat(TokKind::DoubleDot) {
            let Some(second) = parse_atom(self) else {
                self.expected("upper usage grade (e.g. `1`, `∞`, `inf`)");
                return format!("{first}..");
            };
            format!("{first}..{second}")
        } else {
            first
        }
    }

    /// Runs `f` with unions allowed again: inside brackets a `|` cannot be a
    /// closure's closing delimiter.
    fn ungrouped<T>(&mut self, f: impl FnOnce(&mut Self) -> T) -> T {
        let saved = std::mem::replace(&mut self.no_union, false);
        let out = f(self);
        self.no_union = saved;
        out
    }

    fn annotation_atom(&mut self) -> Annotation {
        match self.peek() {
            // `r: ↓`: an index position along an axis, counted from the edge
            // the arrow leaves (r[impl lina.index.arrow])
            TokKind::UpArrow
            | TokKind::DownArrow
            | TokKind::LeftArrow
            | TokKind::RightArrow
            | TokKind::UpDownArrow
            | TokKind::LeftRightArrow => {
                let tok = self.advance();
                let glyph = tok.kind().to_string();
                Annotation::Ty(Ident::new(glyph, Location::from(tok.location())))
            }
            TokKind::Ident(_) => {
                let mut segments = vec![self.require_ident()];
                while self.eat(TokKind::DoubleColon) {
                    segments.push(self.require_ident());
                }
                match segments.len() {
                    // `m^2` arrives inside the ident's lexeme now, so a
                    // `^n` tail on a lone segment means quantity too.
                    1 if matches!(self.peek(), TokKind::Slash | TokKind::Star | TokKind::Caret)
                        || segments[0].lexeme.rsplit_once('^').is_some_and(|(_, t)| {
                            !t.is_empty() && t.chars().all(|c| c.is_ascii_digit())
                        }) =>
                    {
                        self.quantity_annotation(segments.remove(0))
                    }
                    // `List<T>`, `mod::Pair<A, B>`, or `Interval<kW>` (a unit arg -- the
                    // checker knows whether the head is generic or takes a unit)
                    _ if self.at(TokKind::Less) => {
                        let open = self.next;
                        self.bump(TokKind::Less);
                        if segments.len() == 1 && segments[0].lexeme == "Ref" && self.nth(1) == TokKind::Comma {
                            let target = self.require_ident();
                            self.expect(TokKind::Comma);
                            let key = if self.at(TokKind::LeftParenthesis) {
                                self.selectors()
                            } else {
                                self.expect(TokKind::Dot);
                                self.require_field_name().lexeme
                            };
                            self.expect(TokKind::Greater);
                            self.key_checks.push((target.clone(), key.clone()));
                            self.ref_keys.insert(open, key);
                            return Annotation::Applied(segments, vec![Annotation::Ty(target)]);
                        }
                        let args = self.ungrouped(|p| {
                            p.list(TokKind::Greater, TokKind::starts_annotation, |p| {
                                p.annotation()
                            })
                        });
                        Annotation::Applied(segments, args)
                    }
                    // `px↕`, `usd@flow`, `wpx↓`: a lone unit followed by its axis
                    1 if (self.at(TokKind::At) && self.glued()) || matches!(
                        self.peek(),
                        TokKind::LeftRightArrow
                            | TokKind::UpDownArrow
                            | TokKind::RightArrow
                            | TokKind::LeftArrow
                            | TokKind::UpArrow
                            | TokKind::DownArrow
                            | TokKind::CircledDot
                            | TokKind::CircledTimes
                            | TokKind::Rewind
                            | TokKind::FastForward
                    ) =>
                    {
                        self.quantity_annotation(segments.remove(0))
                    }
                    1 => Annotation::Ty(segments.remove(0)),
                    _ => Annotation::Path(segments),
                }
            }
            TokKind::TyKw(tykw) => {
                self.advance();
                Annotation::Kw(tykw)
            }
            // `T | null` writes the null half explicitly; the checker
            // normalizes it to `T?`.
            TokKind::Null => {
                let at = self.next_location();
                self.advance();
                Annotation::Ty(crate::Ident::new("null", at))
            }
            // `#In`: an atom's type (r[impl lina.union.atoms])
            TokKind::Hash => Annotation::Atom(self.atom_name()),
            TokKind::LeftParenthesis => self.paren_annotation(),
            TokKind::LeftSquare => {
                self.bump(TokKind::LeftSquare);
                let inner = self.ungrouped(Self::annotation);
                // `[T; n]` pins an exact length, and `[T; m, n]` nests: the first dim
                // is the outermost (`[f32; 4, 8]` is 4 rows of `[f32; 8]`).
                let mut dims = vec![];
                if self.eat(TokKind::SemiColon) {
                    loop {
                        match self.peek() {
                            TokKind::Int(n) => {
                                self.advance();
                                dims.push(usize::try_from(n).unwrap_or(usize::MAX));
                            }
                            _ => {
                                self.expected("array size");
                                break;
                            }
                        }
                        if !self.eat(TokKind::Comma) {
                            break;
                        }
                    }
                }
                self.expect(TokKind::RightSquare);
                Annotation::Array(Box::new(inner), dims)
            }
            // r[impl lina.dict.type] `{float}` is the dict type
            // r[impl lina.dict.key.type] `{(int, int): bool}` keys by a value type
            TokKind::LeftBrace => {
                self.advance();
                let at = self.next_location();
                let inner = self.ungrouped(Self::annotation);
                if self.eat(TokKind::Colon) {
                    let value = self.ungrouped(Self::annotation);
                    self.expect(TokKind::RightBrace);
                    return Annotation::Map(Box::new(inner), Box::new(value), at);
                }
                self.expect(TokKind::RightBrace);
                Annotation::Dictionary(Box::new(inner))
            }
            _ => {
                self.expected("type");
                Annotation::Poison(Poison)
            }
        }
    }

    /// The rest of a compound unit type (`usd/kWh`, `m/s^2`, `W*h`) after its first name: signed
    /// exponents, `/` flipping the next term.
    fn quantity_annotation(&mut self, first: Ident) -> Annotation {
        let mut parts = vec![self.unit_name_exp(first)];
        loop {
            let sign = match self.peek() {
                TokKind::Star => 1,
                TokKind::Slash => -1,
                _ => break,
            };
            self.advance();
            let unit = self.require_ident();
            let (unit, exp) = self.unit_name_exp(unit);
            parts.push((unit, sign * exp));
        }
        // a trailing axis: `px/s↕`, `wpx↓`, `index@flow` -- an axis or
        // direction glyph is a unit name to `units::lookup`, and `@name`
        // the same for a declared axis or direction
        match self.peek() {
            TokKind::LeftRightArrow
            | TokKind::UpDownArrow
            | TokKind::RightArrow
            | TokKind::LeftArrow
            | TokKind::UpArrow
            | TokKind::DownArrow
            | TokKind::CircledDot
            | TokKind::CircledTimes
            | TokKind::Rewind
            | TokKind::FastForward => {
                let tok = self.advance();
                let glyph = match tok.kind() {
                    TokKind::LeftRightArrow => "↔",
                    TokKind::UpDownArrow => "↕",
                    TokKind::RightArrow => "→",
                    TokKind::LeftArrow => "←",
                    TokKind::UpArrow => "↑",
                    TokKind::DownArrow => "↓",
                    TokKind::CircledDot => "⊙",
                    TokKind::CircledTimes => "⊗",
                    TokKind::Rewind => "⏪",
                    TokKind::FastForward => "⏩",
                    _ => unreachable!(),
                };
                parts.push((Ident::new(glyph, Location::from(tok.location())), 1));
            }
            TokKind::At => {
                let at = self.advance();
                let name = self.direction_ident();
                parts.push((Ident::new(format!("@{}", name.lexeme), Location::from(at.location())), 1));
            }
            _ => {}
        }
        Annotation::Quantity(parts)
    }

    /// A unit name and its exponent. `s^2` lexes as one ident now (`^`
    /// joins a name like `_` does), so a `^n` tail splits off the lexeme;
    /// `s^-2` or spaced `s ^ 2` still come through as a Caret token.
    fn unit_name_exp(&mut self, unit: Ident) -> (Ident, i8) {
        let Some(caret) = unit.lexeme.rfind('^') else {
            let exp = self.unit_exponent();
            return (unit, exp);
        };
        let tail = &unit.lexeme[caret + 1..];
        // `x^foo` stays one name — only a digits tail is an exponent.
        match tail.parse::<i8>() {
            Ok(n) if !tail.is_empty() => (Ident::new(&unit.lexeme[..caret], unit.location), n),
            _ => {
                let exp = self.unit_exponent();
                (unit, exp)
            }
        }
    }

    /// An optional `^n` (or `^-n`) after a unit name.
    fn unit_exponent(&mut self) -> i8 {
        if !self.eat(TokKind::Caret) {
            return 1;
        }
        let neg = self.eat(TokKind::Minus);
        match self.peek() {
            TokKind::Int(n) if n <= i8::MAX as i64 => {
                self.advance();
                if neg { -(n as i8) } else { n as i8 }
            }
            _ => {
                self.expected("exponent");
                1
            }
        }
    }

    /// Everything that opens with a `(`: unit, a tuple, a function, or a parenthesized bound.
    fn paren_annotation(&mut self) -> Annotation {
        let open = self.next_location();
        self.bump(TokKind::LeftParenthesis);
        let mut members = vec![];
        let mut tuple = false;
        let saved = std::mem::replace(&mut self.no_union, false);
        if !self.eat(TokKind::RightParenthesis) {
            members.push(self.annotation());
            tuple = self.eat(TokKind::Comma);
            if tuple {
                members.extend(self.list(
                    TokKind::RightParenthesis,
                    TokKind::starts_annotation,
                    Self::annotation,
                ));
            } else {
                self.expect(TokKind::RightParenthesis);
            }
        }
        self.no_union = saved;

        if self.eat(TokKind::Arrow) {
            return Annotation::Function(members, Box::new(self.annotation()));
        }
        if tuple {
            return Annotation::Tuple(members);
        }
        match members.pop() {
            None => Annotation::Unit,
            // no use complaining about the parens when what's inside them didn't parse
            Some(inner @ (Annotation::Bounds(_) | Annotation::Poison(_))) => inner,
            // `(Car | Truck)?`, `|v: (Car | Truck)|`: the parentheses group a union
            Some(inner @ (Annotation::Union(_) | Annotation::Difference(..))) => inner,
            // `((int) -> int)?`: the parentheses group a function type so a
            // postfix `?`/`!` takes the whole function (r[impl lina.call.optional-fn])
            Some(inner @ Annotation::Function(..))
                if matches!(self.peek(), TokKind::Hook | TokKind::Bang) =>
            {
                inner
            }
            Some(single) => {
                self.error(SingleTypeParens {
                    src: self.src(),
                    at: open.into(),
                });
                single
            }
        }
    }

    /// Parses `element`s up to `closer` (whose opener is already taken), with a `,` between
    /// them and maybe one after the last.
    fn list<T>(
        &mut self,
        closer: TokKind<'s>,
        starts: impl Fn(TokKind<'s>) -> bool,
        mut element: impl FnMut(&mut Self) -> T,
    ) -> Vec<T> {
        self.sequence(closer, &starts, |p| {
            let parsed = element(p);
            // a missing `,` right before another element is reported, and the list carries on --
            // unless the sequence is comma-optional (`Juxta::Comma`), where it just separates
            if !p.eat(TokKind::Comma) && starts(p.peek()) && p.juxta != Juxta::Comma {
                p.expect(TokKind::Comma);
            }
            parsed
        })
    }

    /// Parses `element`s up to `closer`. An element begins on a token `starts` accepts, and has
    /// to take it. Anything else is reported and skipped through the next `,`. A token that
    /// something further out is waiting for ends the sequence early.
    fn sequence<T>(
        &mut self,
        closer: TokKind<'s>,
        starts: impl Fn(TokKind<'s>) -> bool,
        mut element: impl FnMut(&mut Self) -> T,
    ) -> Vec<T> {
        let mut elements = vec![];
        loop {
            // `Outer<Inner<T>>` lexes its tail as one `>>`: a list closed by `>`
            // takes the first half and leaves a `>` for the list around it
            if closer == TokKind::Greater && self.at(TokKind::DoubleRightCaret) {
                self.split_double_caret();
            }
            if self.eat(closer) {
                break;
            }
            let kind = self.peek();
            if starts(kind) {
                let at = self.next;
                elements.push(element(self));
                // A `starts`-accepted token the element left behind
                // feeds the next iteration forever (`#[` inside call
                // args was one: `Hash` starts an expr for the `#1.10`
                // literal but `@name` parses nothing). Report it and
                // step past.
                if self.next == at {
                    self.error(self.unexpected_token());
                    self.skip();
                }
            } else if kind.ends_list() {
                self.expect(closer);
                break;
            } else {
                self.error(self.unexpected_token());
                while !self.at(TokKind::Comma) && !self.peek().is_boundary() {
                    self.skip();
                }
                self.eat(TokKind::Comma);
            }
        }
        elements
    }

    /// Reports that `what` was expected where the next token is. The token is skipped, unless
    /// something further out is waiting for it.
    fn expected(&mut self, what: &'static str) {
        self.error_here(Expected {
            src: self.src(),
            at: self.next_location().into(),
            what,
        });
        if !self.peek().is_anchor() {
            self.skip();
        }
    }

    /// Reports the next token with `err`, then skips it and the rest of its statement.
    fn reject_stmt(&mut self, err: impl Into<shared::Error>) {
        self.reject(err);
        self.skip_stmt();
        self.eat(TokKind::SemiColon);
    }

    /// Reports the next token with `err`, then skips it.
    fn reject(&mut self, err: impl Into<shared::Error>) {
        self.error_here(err);
        self.skip();
    }

    /// Skips what's left of a statement that stopped making sense, up to its `;` or the end of
    /// its line.
    fn skip_stmt(&mut self) {
        while !self.peek().ends_stmt() && !self.at_line_start() {
            self.skip();
        }
    }

    /// Skips the next token, along with everything up to its matching closer if it opens a
    /// group. A closer of the wrong kind stops the skip (it belongs to something further out).
    /// Whatever goes wrong where the skip ends is fallout.
    fn skip(&mut self) {
        let mut open: Vec<TokKind<'s>> = vec![];
        loop {
            let kind = self.peek();
            let mismatched = kind.is_closer() && open.last().is_some_and(|open| *open != kind);
            if kind == TokKind::Eof || mismatched {
                break;
            }
            self.advance();
            match kind {
                TokKind::LeftParenthesis => open.push(TokKind::RightParenthesis),
                TokKind::LeftSquare | TokKind::HookLeftSquare => open.push(TokKind::RightSquare),
                TokKind::LeftBrace => open.push(TokKind::RightBrace),
                kind if kind.is_closer() => {
                    open.pop();
                }
                _ => {}
            }
            if open.is_empty() {
                break;
            }
        }
        self.last_error = Some(self.next);
    }

    /// Creates the error for a token that doesn't belong where it is.
    fn unexpected_token(&self) -> UnexpectedToken {
        UnexpectedToken {
            src: self.src(),
            at: self.next_location().into(),
            tok: self.peek().to_string(),
        }
    }

    /// The error for a token that can't lead a statement. A line-start
    /// infix normally continues the expression above (`infix_continues`);
    /// one that reaches here had nothing to continue — the first line, or
    /// after a declaration or a `}`-ended statement — so the message names
    /// the two repairs.
    // r[impl lina.line.infix]
    fn stray_stmt_token(&self) -> shared::Error {
        let kind = self.peek();
        let infix = BinaryOp::of(kind).is_some()
            || matches!(
                kind,
                TokKind::Percent
                    | TokKind::DoubleHook
                    | TokKind::Absolve
                    | TokKind::Catch
                    | TokKind::Caret
            );
        if infix && self.at_line_start() {
            return Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: format!(
                    "`{kind}` is an infix operator with no expression above it to continue; \
                     move it next to its left operand or wrap the expression in parens"
                ),
                label: "the line above ends no expression this can continue".into(),
            }
            .into();
        }
        self.unexpected_token().into()
    }

    /// The error for a `+`/`-` opening a line at statement depth right
    /// after a token that can close an expression, which no expression
    /// took as its continuation (`infix_continues` makes `a\n+ b` one sum).
    /// Reading it as unary would silently drop the line above, so it is
    /// refused like any stray infix; a `+`/`-` after `;`, `{`, `}` or a
    /// keyword stays a unary statement.
    // r[impl lina.line.plusminus]
    fn line_start_plusminus(&self) -> Option<shared::Error> {
        if self.group_depth != 0
            || !self.at_line_start()
            || !matches!(self.peek(), TokKind::Plus | TokKind::Minus)
            || self.next == 0
            || !self.tokens[self.next - 1].kind().ends_expr()
        {
            return None;
        }
        let kind = self.peek();
        Some(
            Misdirection {
                src: self.src(),
                at: self.next_location().into(),
                msg: format!(
                    "`{kind}` is an infix operator with no expression above it to continue; \
                     move it next to its left operand or wrap the expression in parens"
                ),
                label: "the line above ends no expression this can continue".into(),
            }
            .into(),
        )
    }

    /// Records an error about the next token, or the end of input if that's where we are.
    fn error_here(&mut self, err: impl Into<shared::Error>) {
        if self.at(TokKind::Eof) {
            self.error(UnexpectedEnd {
                src: self.src(),
                at: self.location(self.cursor()).into(),
            });
        } else {
            self.error(err);
        }
    }

    /// Records an error, unless one was already reported at this token.
    pub(crate) fn error(&mut self, err: impl Into<shared::Error>) {
        let explained = self.cut_short && self.at(TokKind::Eof);
        if self.last_error != Some(self.next) && !explained {
            self.errors.push(err.into());
        }
        self.last_error = Some(self.next);
    }
}

// Patterns
impl<'s> Parser<'s> {
    fn pattern(&mut self) -> Pat {
        fn inner(parser: &mut Parser) -> Pat {
            let first = parser.match_pat_atom();
            if !parser.at(TokKind::Pipe) {
                return first;
            }
            let location = first.location();
            let ranges = parser.range_guards.len();
            let mut alts = vec![first];
            while parser.eat(TokKind::Pipe) {
                alts.push(parser.match_pat_atom());
            }
            // each range binds its own name, which `|` cannot join
            if parser.range_guards.len() > ranges {
                parser.error(RangePatternInOr {
                    src: parser.src(),
                    at: location.into(),
                });
            }
            Pat::new(PatKind::Or(alts), location)
        }
        let start = self.next_start();
        if !self.peek().starts_pattern() {
            self.expected("pattern");
            return self.new_pat(PatKind::Poison(Poison), start);
        }
        self.nested(inner)
            .map(|pat| desugar_prefix_pat(&pat, ""))
            .unwrap_or_else(|| self.new_pat(PatKind::Poison(Poison), start))
    }

    /// After a number in a pattern: `lo..hi` (or `lo..=hi`) makes a range
    /// pattern, else the literal stands alone. A range binds a fresh name
    /// and owes the arm the guard `lo <= x && x < hi`. Only a match arm
    /// takes one. r[impl lina.match.range]
    fn range_tail(&mut self, lo: Literal, start: usize) -> Pat {
        let inclusive = self.at(TokKind::DoubleDotEqual);
        if !inclusive && !self.at(TokKind::DoubleDot) {
            return self.new_pat(PatKind::Literal(lo), start);
        }
        self.advance();
        let neg = self.eat(TokKind::Minus);
        let hi = match (self.peek(), neg) {
            (TokKind::Int(i), false) => Literal::Int(i),
            (TokKind::Int(i), true) => Literal::Int(-i),
            (TokKind::Float(f), false) => Literal::Float(f),
            (TokKind::Float(f), true) => Literal::Float(-f),
            _ => {
                self.expected("number");
                return self.new_pat(PatKind::Poison(Poison), start);
            }
        };
        self.advance();
        if !self.range_pats {
            self.error(RangePatternPlace {
                src: self.src(),
                at: self.location(start).into(),
            });
            return self.new_pat(PatKind::Poison(Poison), start);
        }
        self.assert_id += 1;
        let name = self.ident_at(format!("__range_{}", self.assert_id), start);
        let x = || self.new_expr(name.clone(), start);
        let low = self.new_expr(
            Equality::new(x(), EqualityOp::GreaterOrEqual, self.new_expr(lo, start)),
            start,
        );
        let op = if inclusive { EqualityOp::LessOrEqual } else { EqualityOp::Less };
        let high = self.new_expr(Equality::new(x(), op, self.new_expr(hi, start)), start);
        let both = self.new_expr(Logical::new(low, LogicalOp::And, high), start);
        self.range_guards.push(both);
        self.new_pat(PatKind::Ident(name), start)
    }

    fn match_pat_atom(&mut self) -> Pat {
        let start = self.next_start();
        let base = self.match_pat_base();
        if self.eat(TokKind::Hook) {
            return self.new_pat(PatKind::NullBind(Box::new(base)), start);
        }
        base
    }

    fn match_pat_base(&mut self) -> Pat {
        let start = self.next_start();
        let kind = self.peek();
        match kind {
            TokKind::LeftParenthesis => {
                self.bump(TokKind::LeftParenthesis);
                let members = self.list(
                    TokKind::RightParenthesis,
                    TokKind::starts_pattern,
                    Self::pattern,
                );
                self.new_pat(PatKind::Tuple(members), start)
            }
            TokKind::Minus => {
                self.bump(TokKind::Minus);
                let literal = match self.peek() {
                    TokKind::Int(i) => Literal::Int(-i),
                    TokKind::Float(f) => Literal::Float(-f),
                    _ => {
                        self.expected("number");
                        return self.new_pat(PatKind::Poison(Poison), start);
                    }
                };
                self.advance();
                self.range_tail(literal, start)
            }
            // `str =>`: on a union scrutinee a type word tests that member
            // (r[impl lina.union.match]); elsewhere the checker refuses it
            TokKind::TyKw(kw) => {
                let at = self.next_location();
                self.advance();
                self.new_pat(PatKind::Ident(Ident::new(kw.to_string(), at)), start)
            }
            TokKind::Ident(_) | TokKind::Hash => {
                // `#Name`: an atom arm, the payload in the same shapes a
                // variant's (r[impl lina.atom.pattern])
                let atom = kind == TokKind::Hash;
                let (first, mut head_expr) = if atom {
                    let name = self.atom_name();
                    let head = self.new_expr(Atom::new(name.clone(), AtomPayload::None), start);
                    (name, head)
                } else {
                    // walk path: ident (:: ident)*
                    let first = self.require_ident();
                    let head = self.new_expr(first.clone(), start);
                    (first, head)
                };
                let mut is_path = atom;
                while !atom && self.eat(TokKind::DoubleColon) {
                    let right = self.require_member_name();
                    let left = head_expr;
                    head_expr = self.new_expr(Access::DoubleColon { left, right }, start);
                    is_path = true;
                }

                match self.peek() {
                    // `Foo(...)` tuple-variant (`Name_(…)` becomes prefix
                    // sugar in `pattern()`'s desugar pass)
                    TokKind::LeftParenthesis => {
                        self.bump(TokKind::LeftParenthesis);
                        let pats = self.list(
                            TokKind::RightParenthesis,
                            TokKind::starts_pattern,
                            Self::pattern,
                        );
                        self.new_pat(PatKind::TupleVariant(Box::new(head_expr), pats), start)
                    }
                    // `Foo { ... }` struct
                    TokKind::LeftBrace => {
                        self.bump(TokKind::LeftBrace);
                        // a trailing `..` says the rest of the fields are
                        // deliberately unnamed -- a struct pattern already
                        // matches any field it doesn't mention, so it binds
                        // nothing; it just reads as the omission it is
                        let starts = |k: TokKind<'s>| k.is_ident() || k == TokKind::DoubleDot;
                        let fields = self.list(TokKind::RightBrace, starts, |p| {
                            if p.eat(TokKind::DoubleDot) {
                                return None;
                            }
                            let name = p.require_ident();
                            // r[impl lina.struct.pattern-eq]
                            // `P { x = a }` and the literal's `P { x: a }`
                            // both rename the field `x` to `a`
                            let sub = if p.eat(TokKind::Equal) || p.eat(TokKind::Colon) {
                                p.pattern()
                            } else {
                                // r[impl lina.struct.shorthand]
                                // shorthand: `Foo { x }` is `Foo { x = x }`
                                Pat::from(p.hygiene_bind(name.clone()))
                            };
                            Some((name.lexeme, sub))
                        });
                        let fields = fields.into_iter().flatten().collect();
                        self.new_pat(PatKind::Struct(Box::new(head_expr), fields), start)
                    }
                    // bare path -- `Foo::Bar` with no payload
                    _ if is_path => self.new_pat(PatKind::Variant(Box::new(head_expr)), start),
                    // in an arm, a bare capitalized name is a variant of the
                    // scrutinee's enum, never a binding (r[impl lina.enum.bare])
                    _ if self.range_pats
                        && first.lexeme.starts_with(|c: char| c.is_uppercase()) =>
                    {
                        self.new_pat(PatKind::Variant(Box::new(head_expr)), start)
                    }
                    // bare identifier -- binding/wildcard
                    _ => {
                        let first = self.hygiene_bind(first);
                        self.new_pat(PatKind::Ident(first), start)
                    }
                }
            }
            _ => match Literal::try_from(kind) {
                Ok(literal) => {
                    self.advance();
                    self.range_tail(literal, start)
                }
                Err(()) => {
                    self.expected("pattern");
                    self.new_pat(PatKind::Poison(Poison), start)
                }
            },
        }
    }
}

// Lexing tools
impl<'s> Parser<'s> {
    /// Returns the next tok as an Identifier, or poison (after reporting) if it isn't one.
    pub(crate) fn require_ident(&mut self) -> Ident {
        let location = self.next_location();
        if let TokKind::Ident(lexeme) = self.peek() {
            let mark = self.meta_at(0).mark;
            self.advance();
            let ident = Ident::new(lexeme, location);
            if mark != 0 {
                self.hygiene.marks.insert(ident.id, mark);
            }
            return ident;
        }
        self.expected("identifier");
        // `Ident` is a plain struct with nowhere to put a variant, so its poison is a lexeme no
        // real identifier can have
        Ident::new(POISON, self.location(self.next_start()))
    }

    /// A direction word where the grammar expects one: `in` the keyword
    /// still reads as the word `in` — after `@` or inside `axis (…)` it
    /// can't open a `for` loop or a membership test. (`∈` shares the
    /// token; only the two-byte `in` qualifies.)
    fn direction_ident(&mut self) -> Ident {
        let tok = self.tokens[self.next];
        if tok.kind() == TokKind::In && tok.span().end() - tok.span().start() == 2 {
            let mark = self.meta_at(0).mark;
            let location = self.next_location();
            self.advance();
            let ident = Ident::new("in", location);
            if mark != 0 {
                self.hygiene.marks.insert(ident.id, mark);
            }
            return ident;
        }
        self.require_ident()
    }

    // field/member-access position (right of `.`, record/struct field keys,
    // impl method names): accepts identifiers and contextual word keywords.
    fn require_field_name(&mut self) -> Ident {
        let location = self.next_location();
        if let Some(kw) = self.peek().keyword_ident() {
            self.advance();
            return Ident::new(kw.to_string(), location);
        }
        self.require_ident()
    }

    // member-access position (right of `::`): also accepts type keywords as plain names so
    // namespaces like `std::random::int` work without colliding with the type system.
    fn require_member_name(&mut self) -> Ident {
        let location = self.next_location();
        if let TokKind::TyKw(kw) = self.peek() {
            self.advance();
            return Ident::new(kw.to_string(), location);
        }
        self.require_ident()
    }

    /// A grammar-mandated token the user must supply next (separator/opener/closer). If it's
    /// absent the span sits at the end of the last consumed token, where it belongs -- not on the
    /// stray one. Nothing is consumed when it's missing.
    pub(crate) fn expect(&mut self, kind: TokKind<'s>) -> bool {
        let found = self.eat(kind);
        if !found {
            self.error_here(ExpectedToken {
                src: self.src(),
                at: self.location(self.cursor()).into(),
                expected: kind.to_string(),
            });
        }
        found
    }

    /// Takes the next token if it's a `kind`, and returns whether it was.
    pub(crate) fn eat(&mut self, kind: TokKind<'s>) -> bool {
        let found = self.at(kind);
        if found {
            self.advance();
        }
        found
    }

    /// The `>>` ahead becomes two `>` tokens (same location: a `>` only ever
    /// errors as "expected `>`", never by its own span).
    fn split_double_caret(&mut self) {
        debug_assert!(self.at(TokKind::DoubleRightCaret));
        let location = self.tokens[self.next].location;
        self.tokens[self.next] = Tok::new(TokKind::Greater, location);
        self.tokens
            .insert(self.next, Tok::new(TokKind::Greater, location));
        let first = self.meta[self.next];
        self.meta.insert(self.next, first);
        self.meta[self.next + 1] = TokMeta {
            glued: true,
            newline: false,
            ..first
        };
        // Everything after the split sits one token later. A doc comment
        // is kept by the index of the token it hangs on (`docs`), and so
        // is the last error: both move with their tokens, as a macro's
        // splice moves them.
        let at = self.next;
        self.docs = std::mem::take(&mut self.docs)
            .into_iter()
            .map(|(i, doc)| (if i > at { i + 1 } else { i }, doc))
            .collect();
        if let Some(e) = self.last_error
            && e > at
        {
            self.last_error = Some(e + 1);
        }
    }

    /// Takes a token the grammar already dispatched on.
    fn bump(&mut self, kind: TokKind<'s>) {
        debug_assert!(self.at(kind), "dispatched on {kind}");
        self.advance();
    }

    /// Takes the next token. The `Eof` stays put.
    pub(crate) fn advance(&mut self) -> Tok<TokKind<'s>> {
        let tok = self.tokens[self.next];
        if tok.kind() != TokKind::Eof {
            self.next += 1;
            self.fuel.set(FUEL);
        }
        tok
    }

    /// Returns if the next token is a `kind`.
    pub(crate) fn at(&self, kind: TokKind<'s>) -> bool {
        self.peek() == kind
    }

    /// Kind of the next token.
    pub(crate) fn peek(&self) -> TokKind<'s> {
        self.nth(0)
    }

    /// Kind of the token `n` past the next one.
    pub(crate) fn nth(&self, n: usize) -> TokKind<'s> {
        let fuel = self.fuel.get();
        assert!(
            fuel > 0,
            "the parser is stuck at byte {}",
            self.next_start()
        );
        self.fuel.set(fuel - 1);
        let last = self.tokens.len() - 1;
        self.tokens[(self.next + n).min(last)].kind()
    }

    /// Location of the next token.
    pub(crate) fn next_location(&self) -> Location {
        self.tokens[self.next].location().into()
    }

    /// Start byte of the next token.
    pub(crate) fn next_start(&self) -> usize {
        self.tokens[self.next].span().start()
    }

    /// Whether the next token is the first on its line.
    fn at_line_start(&self) -> bool {
        self.meta_at(0).newline
    }

    /// Whether the next token touches the last one taken, as `x!` and `50%` do.
    fn glued(&self) -> bool {
        self.meta_at(0).glued
    }

    /// The [`TokMeta`] of the token `n` past the next one.
    fn meta_at(&self, n: usize) -> TokMeta {
        self.meta[(self.next + n).min(self.meta.len() - 1)]
    }

    /// `#EmptyList`: a `#` glued to a name opens an atom, not an
    /// section comment (`# `) (r[impl lina.atom.literal]).
    fn at_atom(&self) -> bool {
        self.peek() == TokKind::Hash
            && matches!(self.nth(1), TokKind::Ident(_))
            && self.next + 1 < self.tokens.len()
            && self.meta_at(1).glued
    }

    /// The `#Name` head of an atom, its ident located over the `#` too.
    fn atom_name(&mut self) -> Ident {
        let start = self.next_start();
        self.bump(TokKind::Hash);
        let name = self.require_ident();
        Ident {
            location: self.location(start),
            ..name
        }
    }

    /// `#EmptyList`, `#EmptyList("the list was empty")`, `#ParseError(line: 3)`.
    /// The payload's `(` hugs the name; its entries are all positional or
    /// all named, a name taking `:` or `=` like a record entry
    /// (r[impl lina.atom.payload]).
    fn atom_expr(&mut self) -> Expr {
        let start = self.next_start();
        let name = self.atom_name();
        let mut payload = AtomPayload::None;
        if self.at(TokKind::LeftParenthesis) && self.glued() {
            self.advance();
            let open = self.next_location();
            let entries = self.list(TokKind::RightParenthesis, TokKind::starts_expr, |p| {
                let named = matches!(p.peek(), TokKind::Ident(_))
                    && matches!(p.nth(1), TokKind::Colon | TokKind::Equal);
                if named {
                    let key = p.require_ident();
                    p.advance();
                    (Some(key), p.expr())
                } else {
                    (None, p.expr())
                }
            });
            let named = entries.iter().filter(|(k, _)| k.is_some()).count();
            if named > 0 && named < entries.len() {
                self.error(Misdirection {
                    src: self.src(),
                    at: open.into(),
                    msg: "an atom's payload is all positional or all named".into(),
                    label: "name every entry, or none".into(),
                });
            }
            payload = if entries.is_empty() {
                AtomPayload::None
            } else if named == entries.len() {
                AtomPayload::Named(entries.into_iter().map(|(k, v)| (k.unwrap(), v)).collect())
            } else {
                AtomPayload::Positional(entries.into_iter().map(|(_, v)| v).collect())
            };
        }
        self.new_expr(Atom::new(name, payload), start)
    }

    /// `#1.10`: a `#` glued to a number opens an exact literal, not an
    /// attribute (r[impl lina.dec.exact-literal]).
    fn at_exact_literal(&self) -> bool {
        self.peek() == TokKind::Hash
            && matches!(self.nth(1), TokKind::Int(_) | TokKind::Float(_) | TokKind::Quantity(..))
            && self.next + 1 < self.tokens.len()
            && self.meta_at(1).glued
    }

    /// Whether a `%` glued to the operand before it reads as infix `mod`
    /// rather than postfix percent. That takes an operand hugging the
    /// `%` on the right too (`2%8`, `x%y`, `n%(i+1)`) — a postfix can't
    /// have an operand hanging off it. Anything else (`50% < 4`, `x%`,
    /// `x% y`, `x%-1`) keeps the percent read; the spaced-on-the-left
    /// spellings go to `binary` regardless.
    fn percent_is_infix(&self) -> bool {
        self.next + 1 < self.tokens.len()
            && self.meta_at(1).glued
            && self.nth(1).starts_juxta_arg()
    }

    /// In a comma-optional sequence, a `-` glued to a numeric literal
    /// starts the next element: `[0 -1]` is `[0, -1]`. A `-` spaced on
    /// the right (`a - 1`) or glued on the left (`a -x`, `a-1`) keeps
    /// the infix read.
    fn glued_minus(&self) -> bool {
        if self.peek() != TokKind::Minus {
            return false;
        }
        let glued_right = self.next + 1 < self.tokens.len() && self.meta_at(1).glued;
        glued_right
            && matches!(
                self.nth(1),
                TokKind::Int(_) | TokKind::Float(_) | TokKind::Quantity(..)
            )
            && !self.glued()
    }

    /// End byte of the last token taken.
    fn cursor(&self) -> usize {
        match self.next.checked_sub(1) {
            Some(last) => self.tokens[last].span().end(),
            None => self.next_start(),
        }
    }
}

/// How many times the parser can look at a token before it has to take it. Nearly everything
/// stays in the dozens. The exception is backing out of the depth guard, where each of the 100
/// levels looks at whatever stopped it about a dozen times on its way out.
const FUEL: u32 = 4096;

/// Operators and keywords from other languages, with what to say about them.
/// The prelude — the stdlib written in Mimas, parsed ahead of every file.
/// Its statements type-check and compile with the file's own, so anything
/// the parser desugars to can live here as ordinary Mimas.
/// The prelude's source, kept here so a program's `sources` map can name
/// it back — a span on a prelude statement indexes this text, not the
/// file the statements rode into.
pub const PRELUDE_SRC: &str = include_str!("prelude.lina");

/// r[impl lina.prelude]
pub(crate) fn prelude_stmts(file_id: FileId) -> Vec<Stmt> {
    const SRC: &str = PRELUDE_SRC;
    thread_local! {
        static PARSED: std::cell::RefCell<std::collections::HashMap<FileId, Vec<Stmt>>> =
            std::cell::RefCell::new(std::collections::HashMap::new());
    }
    PARSED.with(|parsed| {
        if let Some(stmts) = parsed.borrow().get(&file_id) {
            return stmts.clone();
        }
        // The prelude rides ahead of the file's own statements but is not one
        // of them. `Parser::new` clears the ambient tables — units, macros,
        // reflected decls — and the parse registers `quot_rem` into them,
        // both right for a fresh standalone scope and wrong here: the tables
        // already hold what the file's `declare_units` pre-pass and earlier
        // files declared. Snapshot them around the ride so an earlier part
        // reaches a later parse and `fns!()` stays the program's alone.
        let units = shared::units::snapshot();
        let macs = macros::snapshot();
        let decls = reflect::snapshot();
        let glyphs = GLYPHS.with(|g| g.borrow().clone());
        let (ast, errors, _) =
            Parser::new(Lexer::new(SRC, shared::PRELUDE_FILE, "prelude".into()))
                .into_ast_inner(false);
        shared::units::install(&units);
        macros::install(macs);
        reflect::install(decls);
        GLYPHS.with(|g| *g.borrow_mut() = glyphs);
        debug_assert!(errors.is_empty(), "the prelude must parse: {errors:?}");
        let stmts = ast.unpack();
        // One parse per file id keeps prelude node ids stable across
        // compiles without aliasing two files of one program. Frozen solve
        // artifacts rely on that identity just as they rely on the
        // incremental foreign-prefix parse's ids.
        parsed.borrow_mut().insert(file_id, stmts.clone());
        stmts
    })
}

/// The names of the prelude's items, in order, and for each the prelude
/// names its own body reaches. Read once: the prelude is fixed text.
fn prelude_index() -> &'static [(String, Vec<String>)] {
    static INDEX: std::sync::OnceLock<Vec<(String, Vec<String>)>> = std::sync::OnceLock::new();
    INDEX.get_or_init(|| {
        let stmts = prelude_stmts(usize::MAX);
        let names: Vec<(String, Vec<String>)> = stmts
            .iter()
            .map(|s| (prelude_item_name(s).to_string(), Vec::new()))
            .collect();
        stmts
            .iter()
            .zip(&names)
            .map(|(stmt, (name, _))| {
                let mut reach = Reach::new(&names);
                crate::visit::walk_stmt(stmt, &mut reach);
                (name.clone(), reach.found.into_iter().filter(|n| n != name).collect())
            })
            .collect()
    })
}

/// A prelude statement's name. Every prelude statement is a named fn: one
/// that is not could never be shaken away, so the prelude refuses it.
fn prelude_item_name(stmt: &Stmt) -> &str {
    match stmt.kind() {
        StmtKind::Item(item) => match item.kind() {
            ItemKind::Function(f) => f.name.lexeme.as_str(),
            _ => panic!("prelude.mim holds only fns, found {item:?}"),
        },
        _ => panic!("prelude.mim holds only fns, found {stmt:?}"),
    }
}

/// Collects which of `names` an AST names: as an identifier anywhere (a
/// call, a method name, a shadowing `fn`, an f-string hole, a parser
/// desugar like `÷`'s `quot_rem`), or through the one operator the solver
/// resolves to a prelude fn by name, `f ∘ g`'s `compose`.
struct Reach<'n> {
    index: &'n [(String, Vec<String>)],
    found: Vec<String>,
}

impl<'n> Reach<'n> {
    fn new(index: &'n [(String, Vec<String>)]) -> Self {
        Self { index, found: vec![] }
    }

    fn note(&mut self, name: &str) {
        if self.index.iter().any(|(n, _)| n == name) && !self.found.iter().any(|n| n == name) {
            self.found.push(name.to_string());
        }
    }
}

impl crate::visit::Visitor for Reach<'_> {
    fn ident(&mut self, ident: &Ident) {
        self.note(&ident.lexeme);
    }

    fn expr(&mut self, expr: &Expr) {
        if let ExprKind::Evaluation(ev) = expr.kind()
            && matches!(ev.op, EvaluationOp::Compose)
        {
            self.note("__op_compose");
        }
    }
}

/// The prelude statements a file reaches, in prelude order: each item the
/// file's statements or tokens name, and each item those reach in turn.
/// The token scan backs up the walk: a macro expansion lands in the token
/// stream, so a name the walk might miss still keeps its item. Nothing is
/// parsed when the file reaches no item at all.
// r[impl lina.prelude.shake]
fn prelude_token_use(tokens: &[Tok<TokKind<'_>>]) -> Vec<String> {
    let index = prelude_index();
    let mut reach = Reach::new(index);
    for tok in tokens {
        match tok.kind() {
            TokKind::Ident(name) => reach.note(name),
            TokKind::Compose => reach.note("__op_compose"),
            _ => {}
        }
    }
    reach.found
}

fn prelude_for_use(statements: &[Stmt], token_use: &[String], file_id: FileId) -> Vec<Stmt> {
    let index = prelude_index();
    let mut reach = Reach::new(index);
    crate::visit::walk_stmts(statements, &mut reach);
    for name in token_use {
        reach.note(name);
    }
    let mut keep = reach.found;
    let mut i = 0;
    while i < keep.len() {
        if let Some((_, deps)) = index.iter().find(|(n, _)| *n == keep[i]) {
            for d in deps {
                if !keep.contains(d) {
                    keep.push(d.clone());
                }
            }
        }
        i += 1;
    }
    if keep.is_empty() {
        return vec![];
    }
    prelude_stmts(file_id).into_iter().filter(|s| keep.iter().any(|k| k == prelude_item_name(s))).collect()
}

fn prelude_for(statements: &[Stmt], tokens: &[Tok<TokKind<'_>>], file_id: FileId) -> Vec<Stmt> {
    prelude_for_use(statements, &prelude_token_use(tokens), file_id)
}

fn foreign_spelling(name: &str) -> Option<(&'static str, &'static str)> {
    match name {
        "elif" => Some(("unknown keyword `elif`", "mimas spells this `else if`")),
        "as" => Some((
            "mimas has no `as` casts",
            "convert with a method instead, e.g. `.to_float()`",
        )),
        _ => None,
    }
}

/// Whether a name can follow a number — what `scan_suffix` will ever read.
/// `foo-bar` lexes `foo`, `bar`, and `-` separately, so it can never be a
/// suffix; ASCII letters, digits, `_`, starting with a letter.
fn valid_unit_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(c) if c.is_ascii_alphabetic() => {}
        _ => return false,
    }
    chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

/// A direction word in a decl or `@` position: an identifier, or the
/// two-byte `in` — `∈` shares `TokKind::In` (3 bytes) and stays
/// membership-only.
fn direction_word<'a>(tok: &'a Tok<TokKind<'a>>) -> Option<&'a str> {
    match tok.kind() {
        TokKind::Ident(w) => Some(w),
        TokKind::In if tok.span().end() - tok.span().start() == 2 => Some("in"),
        _ => None,
    }
}

/// The token scan that registers `unit` decls before the real lex — the
/// lexer needs custom names in the table to read `18tile` as a quantity.
/// Walks the probe tokens, finds `unit <name> [= spec]` at statement
/// position, evaluates the spec, and declares. Returns whether the table
/// gained a new name — that's what calls for a relex.
fn declare_units(source: &str, tokens: &[Tok<TokKind<'_>>]) -> bool {
    let toks: Vec<&Tok<TokKind>> = tokens.iter().filter(|t| !t.kind().is_comment()).collect();
    // (name, spec tokens, `: int`) at each top-level `unit` decl site; `None`
    // for a bare `unit name;`.
    let mut sites: Vec<(&str, Option<Vec<TokKind>>, bool)> = vec![];
    let mut fresh_axes = false;
    let mut i = 0;
    let mut depth = 0usize;
    while i + 1 < toks.len() {
        match toks[i].kind() {
            TokKind::LeftBrace
            | TokKind::LeftParenthesis
            | TokKind::LeftSquare
            | TokKind::HookLeftSquare => depth += 1,
            TokKind::RightBrace | TokKind::RightParenthesis | TokKind::RightSquare => {
                depth = depth.saturating_sub(1)
            }
            _ => {}
        }
        let stmt_pos = i == 0
            || matches!(toks[i - 1].kind(), TokKind::SemiColon)
            || source[toks[i - 1].span().end()..toks[i].span().start()].contains('\n');
        // `axis NAME (NEG, POS)` registers its words here too, so a direction
        // written above its declaration still parses as one
        if depth == 0
            && stmt_pos
            && matches!(toks[i].kind(), TokKind::Ident("axis"))
            && i + 6 < toks.len()
            && matches!(toks[i + 2].kind(), TokKind::LeftParenthesis)
            && matches!(toks[i + 4].kind(), TokKind::Comma)
            && matches!(toks[i + 6].kind(), TokKind::RightParenthesis)
            && let TokKind::Ident(name) = toks[i + 1].kind()
            && let Some(neg) = direction_word(toks[i + 3])
            && let Some(pos) = direction_word(toks[i + 5])
            && !source[toks[i].span().end()..toks[i + 1].span().start()].contains('\n')
        {
            fresh_axes |= shared::units::axis_lookup(name).is_none();
            let _ = shared::units::declare_axis(name, neg, pos);
        }
        let is_decl = depth == 0
            && stmt_pos
            && matches!(toks[i].kind(), TokKind::Ident("unit"))
            && matches!(toks[i + 1].kind(), TokKind::Ident(_))
            && !source[toks[i].span().end()..toks[i + 1].span().start()].contains('\n');
        if !is_decl {
            i += 1;
            continue;
        }
        let TokKind::Ident(name) = toks[i + 1].kind() else {
            unreachable!()
        };
        i += 2;
        // `unit node: int;` claims an integer base
        let int = i + 1 < toks.len()
            && matches!(toks[i].kind(), TokKind::Colon)
            && matches!(toks[i + 1].kind(), TokKind::TyKw(lex::TyKw::Int))
            && !source[toks[i - 1].span().end()..toks[i + 1].span().start()].contains('\n');
        if int {
            i += 2;
        }
        let mut spec = None;
        if i < toks.len()
            && matches!(toks[i].kind(), TokKind::Equal)
            && !source[toks[i - 1].span().end()..toks[i].span().start()].contains('\n')
        {
            i += 1;
            let mut rhs = vec![];
            while i < toks.len()
                && toks[i].kind().is_unit_spec()
                && !source[toks[i - 1].span().end()..toks[i].span().start()].contains('\n')
            {
                rhs.push(toks[i].kind());
                i += 1;
            }
            spec = Some(rhs);
        }
        if valid_unit_name(name) {
            sites.push((name, spec, int));
        }
    }
    // Base decls first so a spec can name a `unit` declared after it
    // (`unit speed = 1tile/s; unit tile;` resolves); spec'd decls retry to
    // a fixpoint so `unit a = 2tile; unit b = 2a;` works in either order.
    // Whatever never evaluates stays undeclared — the stmt parser reports
    // the bad spec.
    let mut fresh = false;
    let mut pending = vec![];
    for (name, spec, int) in sites {
        match spec {
            None => {
                fresh |= shared::units::lookup(name).is_none();
                let _ = if int {
                    shared::units::declare_int(name)
                } else {
                    shared::units::declare(name, None)
                };
            }
            Some(rhs) => pending.push((name, rhs)),
        }
    }
    while !pending.is_empty() {
        let mut progress = false;
        pending.retain(|(name, rhs)| match unit_spec(rhs) {
            Some(spec) => {
                fresh |= shared::units::lookup(name).is_none();
                let _ = shared::units::declare(name, Some(spec));
                progress = true;
                false
            }
            None => true,
        });
        if !progress {
            break;
        }
    }
    fresh || fresh_axes
}

/// One factor of a unit spec: a unit name (bare ident or a quantity
/// token's suffix) contributes its dim and scale; a bare number is a
/// dimensionless scale.
fn unit_factor(tok: TokKind<'_>, num: &mut f64, dim: &mut Dim) -> Option<()> {
    match tok {
        TokKind::Quantity(v, u) => {
            // the suffix is a full unit expression — `1tile/s` lexes as
            // one token whose unit text is "tile/s"
            let (d, s) = shared::units::parse(u)?;
            *num *= v * s;
            *dim = dim.mul(d);
        }
        TokKind::Ident(u) => {
            let (d, s) = shared::units::lookup(u)?;
            *num *= s;
            *dim = dim.mul(d);
        }
        TokKind::Int(v) => *num *= v as f64,
        TokKind::Float(v) => *num *= v,
        _ => return None,
    }
    Some(())
}

/// Evaluates a `unit` decl's spec tokens into (dim, scale): a leading
/// number, then unit-name factors under `*`, `/`, and `^n`. `None` when
/// the tokens aren't a quantity — the stmt reports the diagnostic.
fn unit_spec(toks: &[TokKind<'_>]) -> Option<(Dim, f64)> {
    let mut num = match toks.first().copied()? {
        TokKind::Int(v) => v as f64,
        TokKind::Float(v) => v,
        TokKind::Quantity(v, u) => {
            let (d, s) = shared::units::parse(u)?;
            let mut num = v * s;
            let mut dim = d;
            spec_tail(&toks[1..], &mut num, &mut dim)?;
            return Some((dim, num));
        }
        _ => return None,
    };
    let mut dim = Dim::NONE;
    spec_tail(&toks[1..], &mut num, &mut dim)?;
    Some((dim, num))
}

/// The `op factor` chain after the leading number of a unit spec.
fn spec_tail(toks: &[TokKind<'_>], num: &mut f64, dim: &mut Dim) -> Option<()> {
    let mut i = 0;
    let mut divide = false;
    while i < toks.len() {
        match toks[i] {
            TokKind::Star => {
                divide = false;
                i += 1;
            }
            TokKind::Slash => {
                divide = true;
                i += 1;
            }
            TokKind::Minus | TokKind::Caret => return None,
            _ => {
                let mut f_num = 1.0;
                let mut f_dim = Dim::NONE;
                unit_factor(toks[i], &mut f_num, &mut f_dim)?;
                i += 1;
                if matches!(toks.get(i), Some(TokKind::Caret)) {
                    i += 1;
                    let neg = matches!(toks.get(i), Some(TokKind::Minus));
                    if neg {
                        i += 1;
                    }
                    let Some(TokKind::Int(v)) = toks.get(i).copied() else {
                        return None;
                    };
                    let exp = v.clamp(i8::MIN.into(), i8::MAX.into()) as i8;
                    let exp = if neg { exp.wrapping_neg() } else { exp };
                    f_dim = f_dim.powi(exp);
                    f_num = f_num.powi(exp.into());
                    i += 1;
                }
                if divide {
                    *num /= f_num;
                    *dim = dim.div(f_dim);
                } else {
                    *num *= f_num;
                    *dim = dim.mul(f_dim);
                }
                divide = false;
            }
        }
    }
    Some(())
}

/// What `node()` parsed: either a fully-formed stmt, or a bare expression whose role
/// (block-trailing yield vs expression statement) is decided by the caller. Assignments
/// commit to `Stmt` inside `node()` so they never surface as `MaybeYield`.
enum BlockElement {
    Stmt(Stmt),
    MaybeYield(Expr),
}

/// A binary operator, paired with how tightly it binds (loosest is 1).
enum BinaryOp {
    Logical(LogicalOp),
    Equality(EqualityOp),
    /// `in` when true, `!in` when false.
    In(bool),
    Eval(EvaluationOp),
    /// `±` — binds like `+`/`-`; desugars to an `Interval::` constructor call.
    PlusMinus,
    /// `⋈` — binds like `*`; desugars to `a.natural_join(b)`.
    Join,
}

impl BinaryOp {
    /// Returns the operator `kind` is, if it is one.
    fn of(kind: TokKind) -> Option<(Self, u8)> {
        if kind == TokKind::PlusMinus {
            return Some((Self::PlusMinus, 6));
        }
        // r[impl lina.query.zset.join-op]
        if kind == TokKind::Bowtie {
            return Some((Self::Join, 7));
        }
        if let Ok(op) = LogicalOp::try_from(kind) {
            return Some((Self::Logical(op), 1));
        }
        if let Ok(op) = EqualityOp::try_from(kind) {
            return Some((Self::Equality(op), 2));
        }
        // `in` doesn't chain — `binary` caps `max_power` after taking one
        if matches!(kind, TokKind::In | TokKind::NotIn) {
            return Some((Self::In(kind == TokKind::In), 3));
        }
        // `a div b` — contextual word spelling of `÷` (integer division),
        // parallel to `mod`: still an ordinary name in `let div = 1`.
        if kind == TokKind::Ident("div") {
            return Some((Self::Eval(EvaluationOp::Obelus), 7));
        }
        // `a xor b` — the word spellings of `⊕`/`⍲`/`⍱`, contextual like
        // `mod`: ordinary names everywhere else.
        let word_op = match kind {
            TokKind::Ident("xor") => Some(EvaluationOp::Xor),
            TokKind::Ident("nand") => Some(EvaluationOp::Nand),
            TokKind::Ident("nor") => Some(EvaluationOp::Nor),
            _ => None,
        };
        if let Some(op) = word_op {
            return Some((Self::Eval(op), 4));
        }
        let op = EvaluationOp::try_from(kind).ok()?;
        // `^` binds tighter than any infix: `Parser::unary` takes it
        if op == EvaluationOp::Pow {
            return None;
        }
        // `a ≈ b` compares, so it binds like `==` (r[impl lina.op.approx])
        if op == EvaluationOp::Approx {
            return Some((Self::Eval(op), 2));
        }
        let power = if op.is_binary() {
            4
        } else if op.is_bit_shift() {
            5
        } else if op.is_additive() || op.is_named_additive() {
            6
        } else {
            // the multiplicative ops (and the named ones that bind like
            // `*`: `∧ ⋅ × ∘ ⊠ ∩`), which bind tightest
            7
        };
        Some((Self::Eval(op), power))
    }
}

/// The method a prefix reduction glyph names, if `kind` is one.
fn reduce_method(kind: TokKind<'_>) -> Option<&'static str> {
    Some(match kind {
        TokKind::Sum => "sum",
        TokKind::Prod => "product",
        TokKind::Inf => "inf",
        TokKind::Sup => "sup",
        _ => return None,
    })
}

/// Makes a test name unique within its list by appending ` #n`.
fn unique_test_name(seen: &mut std::collections::HashSet<String>, name: String) -> String {
    if seen.insert(name.clone()) {
        return name;
    }
    let mut n = 2;
    loop {
        let candidate = format!("{name} #{n}");
        if seen.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

/// `FIELD_(X, Y, W, H)` desugars to `(FIELD_X, FIELD_Y, FIELD_W, FIELD_H)`: a
/// `_`-tailed `name(..)` pattern binds `name`-prefixed leaves, and nested
/// `name_(..)` nodes compose (`A_(X, B_(Y))` binds `A_X` and `A_B_Y`). Applied
/// at `pattern()`'s exit, so every pattern position gets it -- `const`,
/// `let`, `match`, `for`, `if let`/`while let`. (In expression position `f_(x)`
/// is a call on a `_`-tailed name, which `call()` rejects as a mistake.)
fn desugar_prefix_pat(pat: &Pat, prefix: &str) -> Pat {
    let kind = match pat.kind() {
        PatKind::Ident(id) if !prefix.is_empty() && id.lexeme != "_" => {
            let mut id = id.clone();
            id.lexeme = format!("{prefix}{id}");
            PatKind::Ident(id)
        }
        PatKind::Tuple(pats) => {
            PatKind::Tuple(pats.iter().map(|p| desugar_prefix_pat(p, prefix)).collect())
        }
        PatKind::TupleVariant(head, pats) => {
            // only `Name_(…)` is sugar -- a real path head (`A::B(..)`) or a
            // plain `Name(..)` variant pattern is left for the solver to reject
            let ExprKind::Ident(head) = head.kind() else {
                return pat.clone();
            };
            if head.lexeme.len() <= 1 || !head.lexeme.ends_with('_') {
                return pat.clone();
            }
            let prefix = format!("{prefix}{head}");
            PatKind::Tuple(
                pats.iter()
                    .map(|p| desugar_prefix_pat(p, &prefix))
                    .collect(),
            )
        }
        PatKind::NullBind(inner) => PatKind::NullBind(Box::new(desugar_prefix_pat(inner, prefix))),
        PatKind::Or(pats) => {
            PatKind::Or(pats.iter().map(|p| desugar_prefix_pat(p, prefix)).collect())
        }
        PatKind::Struct(head, fields) => PatKind::Struct(
            head.clone(),
            fields
                .iter()
                .map(|(k, v)| (k.clone(), desugar_prefix_pat(v, prefix)))
                .collect(),
        ),
        _ => return pat.clone(),
    };
    Pat::new(kind, pat.location())
}

/// The first `return`/`raise`/`?`/`break`/`continue` in a `with` region's
/// body that would leave the region without running the desugared restore.
/// These are structured exits — the frame returns early or the loop jumps;
/// neither unwinds the Vm, so the `__fx_*_pop` at the region's tail never
/// runs and the installed state leaks to the caller. Loops and closures
/// inside the body bind their own exits, so only exits aimed *past* the
/// `with` count. (A hard fault is different: it unwinds, and the fixture's
/// `reconcile` heals the scope at the truncation boundary.)
// r[impl lina.fx.with.exits]
fn with_region_escape(body: &Expr) -> Option<(Location, &'static str)> {
    let ExprKind::Block(block) = body.kind() else {
        return None;
    };
    block
        .body
        .iter()
        .find_map(|stmt| with_stmt_escape(stmt, false, false))
        .or_else(|| {
            block
                .yielded_expr
                .as_ref()
                .and_then(|expr| with_expr_escape(expr, false, false))
        })
}

fn with_stmt_escape(stmt: &Stmt, in_loop: bool, in_fn: bool) -> Option<(Location, &'static str)> {
    match stmt.kind() {
        StmtKind::Let(l) => with_pat_escape(&l.left, in_loop, in_fn)
            .or_else(|| with_expr_escape(&l.right, in_loop, in_fn))
            .or_else(|| {
                l.else_branch
                    .as_ref()
                    .and_then(|e| with_expr_escape(e, in_loop, in_fn))
            }),
        StmtKind::Assignment(a) => with_expr_escape(&a.left, in_loop, in_fn)
            .or_else(|| with_expr_escape(&a.right, in_loop, in_fn)),
        StmtKind::Expr(e) => with_expr_escape(e, in_loop, in_fn),
        // a nested item (`fn`, `check`, `const`, …) binds its own exits
        StmtKind::Item(_) | StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => None,
    }
}

fn with_expr_escape(expr: &Expr, in_loop: bool, in_fn: bool) -> Option<(Location, &'static str)> {
    let scan = |e: &Expr| with_expr_escape(e, in_loop, in_fn);
    let scan_opt = |e: &Option<Expr>| e.as_ref().and_then(|e| scan(e));
    match expr.kind() {
        // exits aimed past the region — the desugared pop never runs
        ExprKind::Call(c) if !in_fn && matches!(c.left.kind(),
            ExprKind::Ident(i) if i.lexeme == "__generator_yield") => Some((expr.location(), "yield")),
        ExprKind::Return(_) if !in_fn => Some((expr.location(), "return")),
        ExprKind::Raise(_) if !in_fn => Some((expr.location(), "raise")),
        ExprKind::Propagate(_) if !in_fn => Some((expr.location(), "`?`")),
        ExprKind::Break(_) if !(in_loop || in_fn) => Some((expr.location(), "break")),
        ExprKind::Continue(_) if !(in_loop || in_fn) => Some((expr.location(), "continue")),
        // exits that stay inside — bound, but their payloads still get scanned
        ExprKind::Return(r) => scan_opt(&r.value),
        ExprKind::Raise(r) => scan(&r.value),
        ExprKind::Propagate(p) => scan(&p.expr),
        ExprKind::Break(b) => scan_opt(&b.value),
        ExprKind::Continue(_) | ExprKind::Ident(_) | ExprKind::Poison(_) => None,
        ExprKind::Atom(a) => a.payload.values().into_iter().find_map(scan),
        // a closure binds its own exits — a `return`/`?` inside one leaves
        // the closure, not this region; parameter defaults likewise
        ExprKind::Closure(c) => c
            .parameters
            .iter()
            .filter_map(|b| b.right.as_ref())
            .find_map(|e| with_expr_escape(e, false, true))
            .or_else(|| with_expr_escape(&c.body, false, true)),
        ExprKind::For(f) => with_pat_escape(&f.binding, in_loop, in_fn)
            .or_else(|| scan(&f.iterator))
            .or_else(|| with_expr_escape(&f.body, true, in_fn)),
        ExprKind::While(w) => w
            .binding
            .as_ref()
            .and_then(|b| with_pat_escape(b, in_loop, in_fn))
            .or_else(|| scan(&w.header))
            .or_else(|| with_expr_escape(&w.body, true, in_fn)),
        ExprKind::Loop(l) => with_expr_escape(&l.body, true, in_fn),
        ExprKind::Collect(c) => scan(&c.value),
        ExprKind::Block(b) => b
            .body
            .iter()
            .find_map(|s| with_stmt_escape(s, in_loop, in_fn))
            .or_else(|| scan_opt(&b.yielded_expr)),
        ExprKind::If(i) => i
            .binding
            .as_ref()
            .and_then(|b| with_pat_escape(b, in_loop, in_fn))
            .or_else(|| scan(&i.condition))
            .or_else(|| scan(&i.main_body))
            .or_else(|| scan_opt(&i.else_expr)),
        ExprKind::Match(m) => scan(&m.identity).or_else(|| {
            m.cases.iter().find_map(|case| {
                with_pat_escape(case.pat(), in_loop, in_fn)
                    .or_else(|| case.guard().and_then(|g| scan(g)))
                    .or_else(|| scan(case.body()))
            })
        }),
        ExprKind::Absolve(a) => scan(&a.left).or_else(|| scan(&a.handler)),
        ExprKind::Catch(c) => scan(&c.body).or_else(|| scan(&c.handler)),
        ExprKind::Call(c) => scan(&c.left).or_else(|| {
            c.arguments.iter().find_map(|a| scan(&a.value))
        }),
        ExprKind::Access(a) => match a {
            Access::Dot { left, right, .. } => scan(left).or_else(|| scan(right)),
            Access::DoubleColon { left, .. } => scan(left),
            Access::Square { left, key, .. } => scan(left).or_else(|| scan(key)),
            Access::Identity { .. } => None,
        },
        ExprKind::Equality(e) => scan(&e.left).or_else(|| scan(&e.right)),
        ExprKind::Evaluation(e) => scan(&e.left).or_else(|| scan(&e.right)),
        ExprKind::Logical(e) => scan(&e.left).or_else(|| scan(&e.right)),
        ExprKind::Coalescence(e) => scan(&e.left).or_else(|| scan(&e.right)),
        ExprKind::In(e) => scan(&e.left).or_else(|| scan(&e.right)),
        ExprKind::Is(e) => scan(&e.left),
        ExprKind::FString(f) => f.parts.iter().find_map(|p| match p {
            FStringPart::Expr(e) => scan(e),
            _ => None,
        }),
        ExprKind::Grouping(g) => scan(&g.inner),
        ExprKind::Literal(l) => match l {
            Literal::Array(exprs) | Literal::Tuple(exprs) => {
                exprs.iter().find_map(|e| scan(e))
            }
            Literal::Record(fields) => fields.iter().find_map(|(_, v)| scan(v)),
            Literal::Struct(s) => scan(&s.name)
                .or_else(|| s.fields.iter().find_map(|(_, v)| scan(v)))
                .or_else(|| scan_opt(&s.base)),
            _ => None,
        },
        ExprKind::Range(r) => scan(&r.start).or_else(|| scan(&r.end)),
        ExprKind::Unary(u) => scan(&u.right),
        ExprKind::Unwrap(u) => scan(&u.expr),
    }
}

fn with_pat_escape(pat: &Pat, in_loop: bool, in_fn: bool) -> Option<(Location, &'static str)> {
    match pat.kind() {
        PatKind::Tuple(pats) | PatKind::Or(pats) => pats
            .iter()
            .find_map(|p| with_pat_escape(p, in_loop, in_fn)),
        PatKind::Struct(head, fields) => {
            with_expr_escape(head, in_loop, in_fn).or_else(|| {
                fields
                    .values()
                    .find_map(|p| with_pat_escape(p, in_loop, in_fn))
            })
        }
        PatKind::TupleVariant(head, pats) => {
            with_expr_escape(head, in_loop, in_fn).or_else(|| {
                pats.iter()
                    .find_map(|p| with_pat_escape(p, in_loop, in_fn))
            })
        }
        PatKind::Variant(head) => with_expr_escape(head, in_loop, in_fn),
        PatKind::NullBind(inner) => with_pat_escape(inner, in_loop, in_fn),
        PatKind::Ident(_) | PatKind::Literal(_) | PatKind::Poison(_) => None,
    }
}

#[cfg(test)]
mod incremental_parse_tests {
    use super::*;

    fn big_kit(name: &str, body_extra: &str) -> String {
        let mut s = format!("//# page: {name}\n");
        for i in 0..45 {
            s.push_str(&format!("fn {name}_helper_{i}(x: int) -> int {{ x + {i} }}\n"));
        }
        s.push_str(body_extra);
        s
    }

    #[test]
    fn doc_comment_fields_bang_hits_incremental_parse_cache() {
        let kit = big_kit(
            "form_data_kit",
            "/// Reads `fields!(Book)` from a data card.\n\
             /* block comment with fns!(on) and sig!(Tip) */\n\
             const DOC_NOTE: str = \"fields!(Book) inside a string\"\n",
        );
        let src1 = format!("{kit}//# page: \nfn own_val() -> int {{ 208 }}\n");
        let src2 = format!("{kit}//# page: \nfn own_val() -> int {{ 216 }}\n");
        let split = incremental_own_split(&src1).expect("split");
        assert!(
            incremental_safe(&src1, &src1[..split]),
            "doc comment / string / block comment fields! must not disable incremental parse"
        );
        let (ast1, errs1) = parse_file_extending(&src1, 0, "page", [false; 3]);
        assert!(errs1.is_empty(), "{errs1:?}");
        let (before_prefix_hits, _) = incremental_parse_stats();
        let (ast2, errs2) = parse_file_extending(&src2, 0, "<compile>", [false; 3]);
        assert!(errs2.is_empty(), "{errs2:?}");
        let (after_prefix_hits, _) = incremental_parse_stats();
        assert!(
            after_prefix_hits > before_prefix_hits,
            "second parse across different file_name must hit PREFIX_PARSE_CACHE ({before_prefix_hits} -> {after_prefix_hits})"
        );
        assert_eq!(ast1.own_stmts().len(), ast2.own_stmts().len());
    }

    #[test]
    fn real_code_reflection_macro_in_prefix_still_refuses() {
        let kit = big_kit(
            "reflect_kit",
            "fn count_fields() -> int { fields!(Book).len() }\n",
        );
        let src = format!("{kit}//# page: \nfn own_val() -> int {{ 1 }}\n");
        let split = incremental_own_split(&src).expect("split");
        assert!(
            !incremental_safe(&src, &src[..split]),
            "real code fields!(Book) in prefix must refuse incremental parse"
        );
    }

    #[test]
    fn per_region_cache_reuses_unchanged_kit_when_later_kit_changes() {
        let kit_a = big_kit("kit_alpha", "fn alpha_mark() -> int { 10 }\n");
        let kit_b1 = big_kit("kit_beta", "fn beta_mark() -> int { 20 }\n");
        let kit_b2 = big_kit("kit_beta", "fn beta_mark() -> int { 21 }\n");
        let src1 = format!("{kit_a}{kit_b1}//# page: \nfn own_val() -> int {{ 1 }}\n");
        let src2 = format!("{kit_a}{kit_b2}//# page: \nfn own_val() -> int {{ 1 }}\n");
        let (_, errs1) = parse_file_extending(&src1, 0, "page", [false; 3]);
        assert!(errs1.is_empty(), "{errs1:?}");
        let (_, before_region_hits) = incremental_parse_stats();
        let (_, errs2) = parse_file_extending(&src2, 0, "page", [false; 3]);
        assert!(errs2.is_empty(), "{errs2:?}");
        let (_, after_region_hits) = incremental_parse_stats();
        assert!(
            after_region_hits > before_region_hits,
            "editing kit_beta must reuse cached kit_alpha from REGION_PARSE_CACHE ({before_region_hits} -> {after_region_hits})"
        );
    }
}

