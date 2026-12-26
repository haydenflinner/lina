use std::collections::HashSet;

use chompy::{
    define_error,
    diagnostics::{Builder, DiagBox, Result as ChompyResult},
    lex::{CharStream, InvalidHex, Lex, Tok, UnterminatedString},
    utils::*,
};

use crate::lex::{STREAM_OPS, TokKind, TyKw};

/// Lexing error for a `/*` that never meets its `*/`.
pub struct UnterminatedBlockComment(pub Location);
define_error!(
    UnterminatedBlockComment {
        fn build(&self, builder: Builder) -> Builder {
            builder.label(self.0.primary("this block comment was never closed with `*/`"))
        }

        fn location(&self) -> Location {
            self.0
        }
    }
);

/// Lexing error for a ```` ``` ```` prose island that never meets its
/// closing fence — it would otherwise eat the rest of the file.
pub struct UnterminatedProseIsland(pub Location);
define_error!(
    UnterminatedProseIsland {
        fn build(&self, builder: Builder) -> Builder {
            builder.label(self.0.primary("this prose island was never closed with ```"))
        }

        fn location(&self) -> Location {
            self.0
        }
    }
);

/// Lexing error for a whole number too big to hold.
pub struct IntegerOutOfRange(pub Location);
define_error!(
    IntegerOutOfRange {
        fn build(&self, builder: Builder) -> Builder {
            builder.label(self.0.primary("this number doesn't fit in an int"))
        }

        fn location(&self) -> Location {
            self.0
        }
    }
);

#[derive(Debug)]
pub struct Lexer<'s> {
    source: &'s str,
    char_stream: CharStream<'s>,
    /// Byte offset of `char_stream` inside `source` (0 unless jumped or synced
    /// from the byte-level fast path).
    base: usize,
    /// Byte cursor used by the ASCII fast path in `next()` / `next_with_newline()`.
    fast_pos: usize,
    file_id: FileId,
    file_name: String,
    offset: usize,
    errors: Vec<(DiagBox, Location)>,
    cut_short: bool,
    /// Which operator words lex as names, by byte offset: `(start, [and,
    /// or, not])` per page of a spliced source (`shadow_table`), the last
    /// entry at or before a token's start applies.
    shadow: Vec<(usize, [bool; 3])>,
    /// Tag names declared with `notation <tag>(<param>: Template)` (or
    /// `fn __lit_<tag>(<param>: Template)`): those tagged literals lex with
    /// f-string interpolation rules and pass a `Template` to `__lit_<tag>`.
    template_notations: HashSet<String>,
}

/// Unescape a Mimas string literal body, supporting standard escapes (`\n`,
/// `\r`, `\t`, `\0`, `\\`, `quote_chars`), 2-digit hex escapes (`\xHH`), and
/// braced Unicode scalar escapes (`\u{H..H}`). Unknown escapes stay verbatim,
/// matching `chompy::utils::unescape`.
pub fn unescape_str(raw: &str, quote_chars: &[char]) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut chars = raw.chars().peekable();
    while let Some(c) = chars.next() {
        if c != '\\' {
            out.push(c);
            continue;
        }
        let Some(&next) = chars.peek() else {
            out.push('\\');
            break;
        };
        match next {
            '\\' => {
                chars.next();
                out.push('\\');
            }
            'n' => {
                chars.next();
                out.push('\n');
            }
            'r' => {
                chars.next();
                out.push('\r');
            }
            't' => {
                chars.next();
                out.push('\t');
            }
            '0' => {
                chars.next();
                out.push('\0');
            }
            q if quote_chars.contains(&q) => {
                chars.next();
                out.push(q);
            }
            'x' => {
                let mut probe = chars.clone();
                probe.next(); // 'x'
                let h1 = probe.next();
                let h2 = probe.next();
                if let (Some(a), Some(b)) = (h1, h2)
                    && let (Some(da), Some(db)) = (a.to_digit(16), b.to_digit(16))
                {
                    chars.next();
                    chars.next();
                    chars.next();
                    out.push(((da << 4) | db) as u8 as char);
                } else {
                    out.push('\\');
                    out.push(chars.next().unwrap());
                }
            }
            'u' => {
                let mut probe = chars.clone();
                probe.next(); // 'u'
                if probe.next() == Some('{') {
                    let mut val: u32 = 0;
                    let mut count = 0usize;
                    let mut closed = false;
                    while let Some(ch) = probe.next() {
                        if ch == '}' {
                            closed = true;
                            break;
                        }
                        if let Some(d) = ch.to_digit(16)
                            && count < 6
                        {
                            val = (val << 4) | d;
                            count += 1;
                        } else {
                            break;
                        }
                    }
                    if closed
                        && count > 0
                        && let Some(uc) = char::from_u32(val)
                    {
                        chars = probe;
                        out.push(uc);
                        continue;
                    }
                }
                out.push('\\');
                out.push(chars.next().unwrap());
            }
            other => {
                chars.next();
                out.push('\\');
                out.push(other);
            }
        }
    }
    out
}

/// The operator words a source may take back as names, with the symbol
/// each one spells: `and` `&&`, `or` `||`, `not` `!`.
pub const SHADOWABLE_WORDS: [(&str, &str); 3] = [("and", "&&"), ("or", "||"), ("not", "!")];

/// `Some(symbol)` when `name` is an operator word a fn may shadow.
pub fn shadowable_word_symbol(name: &str) -> Option<&'static str> {
    SHADOWABLE_WORDS
        .iter()
        .find(|(w, _)| *w == name)
        .map(|(_, s)| *s)
}

/// Which operator words `source` declares as fns -- a line-level scan for
/// `fn and` / `fn or` / `fn not` (optionally `pub`), comments skipped. A
/// page that writes its own `not` (a nand2tetris gate, a DSL) gets the
/// name in its own text and in the pages that `use` it, and a warning
/// says so -- never in the pages *it* uses, which were written without it.
pub fn shadowed_words(source: &str) -> [bool; 3] {
    let mut out = [false; 3];
    shadowed_words_into(source, &mut out);
    out
}

/// The line a host's splice writes where each page's text begins:
/// `//# page: game-kit`. A comment to everything else; to the lexer it
/// bounds a page, so shadowing stays per page in one spliced source.
pub const PAGE_MARK: &str = "//# page: ";

/// Per-page shadow sets for a program's pages (`(name, text)`): a page's
/// set is its own `fn and`/`or`/`not` declarations plus the sets of the
/// pages it `use "…"`s, transitively -- a declaration reaches downstream
/// (its users), never upstream (its dependencies).
pub fn shadow_sets(pages: &[(&str, &str)]) -> Vec<[bool; 3]> {
    fn set_of(
        i: usize,
        pages: &[(&str, &str)],
        memo: &mut [Option<[bool; 3]>],
        busy: &mut [bool],
    ) -> [bool; 3] {
        if let Some(s) = memo[i] {
            return s;
        }
        if busy[i] {
            return shadowed_words(pages[i].1); // a `use` cycle: own decls only
        }
        busy[i] = true;
        let mut out = shadowed_words(pages[i].1);
        for name in uses(pages[i].1) {
            if let Some(j) = import_index(pages, pages[i].0, &name) {
                let dep = set_of(j, pages, memo, busy);
                for k in 0..3 {
                    out[k] |= dep[k];
                }
            }
        }
        busy[i] = false;
        memo[i] = Some(out);
        out
    }
    let mut memo = vec![None; pages.len()];
    let mut busy = vec![false; pages.len()];
    (0..pages.len())
        .map(|i| set_of(i, pages, &mut memo, &mut busy))
        .collect()
}

fn import_index(files: &[(&str, &str)], parent: &str, spec: &str) -> Option<usize> {
    let path = crate::imports::child_name(parent, spec);
    let stem = crate::imports::page_stem(&path);
    files.iter().position(|(name, _)| {
        crate::imports::page_stem(name).trim_start_matches('/').eq_ignore_ascii_case(stem)
    }).or_else(|| {
        let leaf = crate::imports::page_stem(spec);
        files.iter().position(|(name, _)| {
            let name = crate::imports::page_stem(name);
            name.eq_ignore_ascii_case(leaf) || name.strip_suffix(leaf).is_some_and(|s| s.ends_with('/'))
        })
    })
}

/// The `use "…"` names `text` includes, lowercased.
pub fn file_uses(text: &str) -> Vec<String> {
    uses(text)
}

/// The `use "…"` names `text` includes, lowercased.
fn uses(text: &str) -> Vec<String> {
    let mut in_island = false;
    text.lines()
        .filter(|l| !line_in_island(l, &mut in_island))
        .filter_map(|l| {
            let rest = l.trim().strip_prefix("use")?;
            if !rest.starts_with([' ', '\t']) {
                return None;
            }
            let q = rest.trim_start().strip_prefix('"')?;
            Some(q.split_once('"')?.0.trim().to_lowercase())
        })
        .collect()
}

/// What each file of a multi-file program inherits from the files it
/// `use`s (their own declarations, transitively) -- ORed into the file's own
/// per-page table (`Lexer::with_inherited`), never replacing it, so a
/// spliced file's page marks still bound its own pages.
pub fn inherited_shadow(files: &[(&str, &str)]) -> Vec<[bool; 3]> {
    let sets = shadow_sets(files);
    files
        .iter()
        .map(|(parent, text)| {
            let mut out = [false; 3];
            for name in uses(text) {
                if let Some(j) = import_index(files, parent, &name) {
                    for k in 0..3 {
                        out[k] |= sets[j][k];
                    }
                }
            }
            out
        })
        .collect()
}

/// Like [`inherited_shadow`], but reuses precomputed shadow sets for the
/// trailing `shipped` files whenever no shipped file `use`s a `user` file.
/// Falls back to scanning the combined slice if a shipped file imports a user
/// file name (which cannot happen for the bundled standard library).
pub fn inherited_shadow_with_shipped(
    user: &[(&str, &str)],
    shipped: &[(&str, &str)],
    shipped_sets: &[[bool; 3]],
) -> Vec<[bool; 3]> {
    if shipped_sets.len() != shipped.len() {
        let all: Vec<(&str, &str)> = user.iter().copied().chain(shipped.iter().copied()).collect();
        return inherited_shadow(&all);
    }
    let user_touches_shipped = shipped.iter().any(|(parent, text)| {
        uses(text)
            .iter()
            .any(|name| import_index(user, parent, name).is_some())
    });
    if user_touches_shipped {
        let all: Vec<(&str, &str)> = user.iter().copied().chain(shipped.iter().copied()).collect();
        return inherited_shadow(&all);
    }
    let user_sets = shadow_sets(user);
    let mut out = Vec::with_capacity(user.len());
    for (parent, text) in user {
        let mut s = [false; 3];
        for name in uses(text) {
            if let Some(j) = import_index(user, parent, &name) {
                for k in 0..3 {
                    s[k] |= user_sets[j][k];
                }
            } else if let Some(j) = import_index(shipped, parent, &name) {
                for k in 0..3 {
                    s[k] |= shipped_sets[j][k];
                }
            }
        }
        out.push(s);
    }
    out
}

/// Compute `(inherited, shadow_sets)` using precomputed `(own_shadow, uses)`
/// entries from `built_decls`, avoiding scanning shipped source bytes.
pub fn shadows_from_precomputed(
    names: &[&str],
    own_shadows: &[[bool; 3]],
    file_uses: &[&[String]],
) -> (Vec<[bool; 3]>, Vec<[bool; 3]>) {
    let n = names.len();
    let name_pairs: Vec<(&str, &str)> = names.iter().map(|&n| (n, "")).collect();
    fn set_of(
        i: usize,
        name_pairs: &[(&str, &str)],
        own_shadows: &[[bool; 3]],
        file_uses: &[&[String]],
        memo: &mut [Option<[bool; 3]>],
        busy: &mut [bool],
    ) -> [bool; 3] {
        if let Some(s) = memo[i] {
            return s;
        }
        if busy[i] {
            return own_shadows[i];
        }
        busy[i] = true;
        let mut out = own_shadows[i];
        for u in file_uses[i] {
            if let Some(j) = import_index(name_pairs, name_pairs[i].0, u) {
                let dep = set_of(j, name_pairs, own_shadows, file_uses, memo, busy);
                for k in 0..3 {
                    out[k] |= dep[k];
                }
            }
        }
        busy[i] = false;
        memo[i] = Some(out);
        out
    }
    let mut memo = vec![None; n];
    let mut busy = vec![false; n];
    let sets: Vec<[bool; 3]> = (0..n)
        .map(|i| set_of(i, &name_pairs, own_shadows, file_uses, &mut memo, &mut busy))
        .collect();
    let inherited: Vec<[bool; 3]> = (0..n)
        .map(|i| {
            let mut out = [false; 3];
            for u in file_uses[i] {
                if let Some(j) = import_index(&name_pairs, name_pairs[i].0, u) {
                    for k in 0..3 {
                        out[k] |= sets[j][k];
                    }
                }
            }
            out
        })
        .collect();
    (inherited, sets)
}

/// Fast path for [`inherited_shadow_with_shipped`] when no shipped file has
/// any `use "..."` directive (verified by `built_decls`).
pub fn inherited_shadow_with_closed_shipped(
    user: &[(&str, &str)],
    shipped_names: &[&str],
    shipped_sets: &[[bool; 3]],
) -> Vec<[bool; 3]> {
    let user_sets = shadow_sets(user);
    let shipped_pairs: Vec<(&str, &str)> = shipped_names.iter().map(|&n| (n, "")).collect();
    let mut out = Vec::with_capacity(user.len());
    for (parent, text) in user {
        let mut s = [false; 3];
        for name in uses(text) {
            if let Some(j) = import_index(user, parent, &name) {
                for k in 0..3 {
                    s[k] |= user_sets[j][k];
                }
            } else if let Some(j) = import_index(&shipped_pairs, parent, &name) {
                for k in 0..3 {
                    s[k] |= shipped_sets[j][k];
                }
            }
        }
        out.push(s);
    }
    out
}

/// `source` split at its `PAGE_MARK` lines into pages, each with its
/// shadow set (`shadow_sets`), as `(byte start, set)`. A source without
/// marks is one page.
// r[impl lina.op.shadow]
/// Pre-scan `source` (outside prose islands and line comments) for
/// `notation <name>(<param>: Template` or `fn __lit_<name>(<param>: Template`
/// declarations so `name"…{expr}…"` lexes with interpolation rules while plain
/// `str` notations (`re"{" + re"}"`, `pat"…"`) stay completely raw.
pub fn scan_template_notations(source: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    if !source.contains("Template") {
        return out;
    }
    let is_ident = |c: char| c.is_ascii_alphanumeric() || c == '_';
    let mut in_island = false;
    for line in source.split_inclusive('\n') {
        if line_in_island(line, &mut in_island) {
            continue;
        }
        let code = line.split("//").next().unwrap_or(line).trim_start();
        let code = code.strip_prefix("pub ").map(str::trim_start).unwrap_or(code);
        let rest = if let Some(r) = code.strip_prefix("notation") {
            if !r.starts_with(char::is_whitespace) {
                continue;
            }
            r.trim_start()
        } else if let Some(r) = code.strip_prefix("fn") {
            if !r.starts_with(char::is_whitespace) {
                continue;
            }
            let r = r.trim_start();
            let Some(after) = r.strip_prefix("__lit_") else {
                continue;
            };
            after
        } else {
            continue;
        };
        let name_end = rest.find(|c: char| !is_ident(c)).unwrap_or(rest.len());
        if name_end == 0 {
            continue;
        }
        let tag = &rest[..name_end];
        let after_name = rest[name_end..].trim_start();
        let Some(after_lp) = after_name.strip_prefix('(') else {
            continue;
        };
        let after_lp = after_lp.trim_start();
        let param_end = after_lp
            .find(|c: char| !is_ident(c))
            .unwrap_or(after_lp.len());
        if param_end == 0 {
            continue;
        }
        let after_param = after_lp[param_end..].trim_start();
        let Some(after_colon) = after_param.strip_prefix(':') else {
            continue;
        };
        let ty = after_colon.trim_start();
        let Some(after_ty) = ty.strip_prefix("Template") else {
            continue;
        };
        if after_ty.is_empty() || !after_ty.starts_with(is_ident) {
            out.insert(tag.to_string());
        }
    }
    out
}

pub fn shadow_table(source: &str) -> Vec<(usize, [bool; 3])> {
    if !source.contains(PAGE_MARK) && !source.contains("fn ") {
        return vec![(0, [false; 3])];
    }
    let mut starts: Vec<(usize, &str)> = vec![(0, "")];
    let mut at = 0;
    let mut in_island = false;
    for line in source.split_inclusive('\n') {
        // a `//# page:` inside a prose island is island text, not a mark
        if !line_in_island(line, &mut in_island)
            && let Some(name) = line.strip_prefix(PAGE_MARK)
        {
            starts.push((at, name.trim()));
        }
        at += line.len();
    }
    let pages: Vec<(&str, &str)> = starts
        .iter()
        .enumerate()
        .map(|(k, &(s, name))| {
            let end = starts.get(k + 1).map_or(source.len(), |n| n.0);
            (name, &source[s..end])
        })
        .collect();
    starts
        .iter()
        .map(|s| s.0)
        .zip(shadow_sets(&pages))
        .collect()
}

/// The set of the last table entry starting at or before `pos`.
pub fn shadow_at(table: &[(usize, [bool; 3])], pos: usize) -> [bool; 3] {
    table
        .iter()
        .rev()
        .find(|(s, _)| *s <= pos)
        .map_or([false; 3], |(_, set)| *set)
}

fn shadowed_words_into(source: &str, out: &mut [bool; 3]) {
    if !source.contains("fn ") {
        return;
    }
    let mut in_island = false;
    for line in source.lines() {
        if line_in_island(line, &mut in_island) {
            continue;
        }
        let t = line.trim_start();
        if t.starts_with("//") {
            continue;
        }
        let mut rest = t;
        while let Some(i) = rest.find("fn ") {
            let before_ok = i == 0
                || !rest[..i]
                    .chars()
                    .next_back()
                    .is_some_and(|c| c.is_alphanumeric() || c == '_');
            let after = rest[i + 3..].trim_start();
            if before_ok {
                for (k, (w, _)) in SHADOWABLE_WORDS.iter().enumerate() {
                    if let Some(tail) = after.strip_prefix(w)
                        && !tail.starts_with(|c: char| c.is_alphanumeric() || c == '_')
                    {
                        out[k] = true;
                    }
                }
            }
            rest = &rest[i + 3..];
        }
    }
}

impl<'s> Lexer<'s> {
    #[inline]
    fn cur_pos(&self) -> usize {
        self.base + self.char_stream.position()
    }

    #[inline]
    fn sync_stream(&mut self, pos: usize) {
        if self.cur_pos() != pos {
            self.base = pos;
            self.char_stream = CharStream::new(&self.source[pos..]);
        }
    }

    /// A number directly followed by a unit (`25kW`, `0.14usd/kWh`) is a quantity: consume the
    /// suffix and say so. Anything else after a number is left for the parser, as before.
    fn with_unit(&mut self, plain: TokKind<'s>, value: f64) -> TokKind<'s> {
        let source = self.source;
        let pos = self.cur_pos();
        let rest = &source[pos..];
        if let Some(len) = shared::units::scan_suffix(rest) {
            let unit = &rest[..len];
            for c in unit.chars() {
                self.match_chomp(c);
            }
            return TokKind::Quantity(value, unit);
        }
        // `3_i` — the subscript-index suffix. The number scan already
        // took the `_` as a digit separator, so it sits just before
        // `rest`: reattach it as the unit iff the tail parses as one.
        if pos > 0
            && source.as_bytes()[pos - 1] == b'_'
            && rest.starts_with(|c: char| c.is_ascii_alphabetic())
        {
            let ilen = rest
                .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
                .unwrap_or(rest.len());
            let candidate = &source[pos - 1..pos + ilen];
            if shared::units::parse(candidate).is_some() {
                for c in candidate[1..].chars() {
                    self.match_chomp(c);
                }
                return TokKind::Quantity(value, candidate);
            }
        }
        plain
    }

    /// An `e[+-]?digits` exponent riding on a mantissa, chomped only when it's really
    /// there. chompy's own scan advances twice per exponent digit, which drops a char each
    /// time and can swallow what follows the number (`1.5e2+1` came out as `1.5`), so the
    /// exponent is done here instead. `_` separates exponent digits like anywhere else, and
    /// an `e` that isn't followed by `digits` (or `sign + digits`) is simply left alone --
    /// `1.5else` is `1.5` then the identifier `else`. Returns `None` when no exponent was
    /// consumed, so the caller knows whether to keep an `Int` or mint a `Float`.
    ///
    /// The value is the whole literal's text parsed in one go, not the
    /// mantissa times `10^exp`: that product rounds twice, so
    /// `1.7976931348623157e308` (`float::MAX` as it prints) overflowed to
    /// infinity and `1e-7` could miss the nearest double by a bit. A
    /// float's text has to read back as the float that printed it.
    // r[impl lina.num.text]
    fn with_exponent(&mut self, start: usize, mantissa: f64) -> Option<f64> {
        let source = self.source;
        let stream = &mut self.char_stream;
        if !stream.match_peek('e') {
            return None;
        }
        stream.match_peek_with(|c: char| c == '+' || c == '-');
        while stream.match_peek_with(|c: char| c.is_ascii_digit() || c == '_') {}
        // `e`, an optional sign, then the digits -- `i32` takes the sign itself
        let exp = stream.inspect_peeks()[1..].replace('_', "").parse::<i32>();
        match exp {
            Ok(exp) => {
                stream.chomp_peeks();
                let end = self.base + stream.position();
                let text = source[start..end].replace('_', "");
                Some(text.parse::<f64>().unwrap_or(mantissa * 10f64.powi(exp)))
            }
            Err(_) => {
                stream.reset_peeks();
                None
            }
        }
    }

    /// Creates a new Lexer, taking a string of mimas source.
    pub fn new(source: &'s str, file_id: FileId, file_name: String) -> Self {
        Self {
            source,
            char_stream: CharStream::new(source),
            base: 0,
            fast_pos: 0,
            file_id,
            file_name,
            offset: 0,
            errors: vec![],
            cut_short: false,
            shadow: shadow_table(source),
            template_notations: scan_template_notations(source),
        }
    }

    /// Creates a new Lexer reusing caller-verified shadow and template-notation
    /// metadata (used by `parse_with_skip_ranges` to avoid redundant full-file
    /// scans).
    pub(crate) fn new_with_metadata(
        source: &'s str,
        file_id: FileId,
        file_name: String,
        shadow: Vec<(usize, [bool; 3])>,
        template_notations: HashSet<String>,
    ) -> Self {
        Self {
            source,
            char_stream: CharStream::new(source),
            base: 0,
            fast_pos: 0,
            file_id,
            file_name,
            offset: 0,
            errors: vec![],
            cut_short: false,
            shadow,
            template_notations,
        }
    }

    /// Lex the next token using the byte-level ASCII fast path, falling back
    /// to canonical `self.lex()` for any non-trivial or non-ASCII construct.
    /// Returns `(token, saw_newline_before)`.
    #[inline]
    pub(crate) fn next_with_newline(&mut self) -> Option<(Tok<TokKind<'s>>, bool)> {
        let bytes = self.source.as_bytes();
        let mut pos = self.fast_pos;
        let ws_start = pos;
        let mut saw_newline = false;
        while pos < bytes.len() {
            match bytes[pos] {
                b' ' | b'\t' | b'\r' => pos += 1,
                b'\n' => {
                    saw_newline = true;
                    pos += 1;
                }
                _ => break,
            }
        }
        if pos >= bytes.len() {
            self.fast_pos = pos;
            return None;
        }
        let start = pos;
        let b = bytes[start];
        let fast: Option<(TokKind<'s>, usize)> = match b {
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let mut i = start + 1;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                let next_ok = match bytes.get(i).copied() {
                    None => true,
                    Some(nb) => nb < 0x80 && nb != b'-' && nb != b'^' && nb != b'"',
                };
                if !next_ok {
                    None
                } else {
                    let ident = &self.source[start..i];
                    let kind = match ident {
                        "self" => TokKind::SelfKeyword,
                        "let" => TokKind::Let,
                        "return" => TokKind::Return,
                        "raise" => TokKind::Raise,
                        "absolve" => TokKind::Absolve,
                        "catch" => TokKind::Catch,
                        "try" => TokKind::Try,
                        "if" => TokKind::If,
                        "else" => TokKind::Else,
                        "null" => TokKind::Null,
                        "struct" => TokKind::Struct,
                        "pact" => TokKind::Pact,
                        "impl" => TokKind::Impl,
                        "const" => TokKind::Const,
                        "pub" => TokKind::Pub,
                        "module" => TokKind::Module,
                        "break" => TokKind::Break,
                        "collect" => TokKind::Collect,
                        "fn" => TokKind::Fn,
                        "true" => TokKind::True,
                        "false" => TokKind::False,
                        "for" => TokKind::For,
                        "in" => TokKind::In,
                        "match" => TokKind::Match,
                        "continue" => TokKind::Continue,
                        "enum" => TokKind::Enum,
                        "loop" => TokKind::Loop,
                        "while" => TokKind::While,
                        "use" => TokKind::Use,
                        "and" if self.shadow.is_empty() || !self.shadowed_at(start)[0] => {
                            TokKind::DoubleAmpersand
                        }
                        "or" if self.shadow.is_empty() || !self.shadowed_at(start)[1] => {
                            TokKind::DoublePipe
                        }
                        "not" if self.shadow.is_empty() || !self.shadowed_at(start)[2] => {
                            TokKind::NotWord
                        }
                        "int" => TokKind::TyKw(TyKw::Int),
                        "float" => TokKind::TyKw(TyKw::Float),
                        "str" => TokKind::TyKw(TyKw::Str),
                        "bool" => TokKind::TyKw(TyKw::Bool),
                        _ => TokKind::Ident(ident),
                    };
                    Some((kind, i))
                }
            }
            b'0'..=b'9' => {
                let mut i = start + 1;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let next_ok = match bytes.get(i).copied() {
                    None => true,
                    Some(nb) => {
                        nb < 0x80
                            && !matches!(
                                nb,
                                b'.' | b'e' | b'E' | b'_' | b',' | b'a'..=b'z' | b'A'..=b'Z'
                            )
                    }
                };
                if next_ok {
                    match self.source[start..i].parse::<i64>() {
                        Ok(n) => Some((TokKind::Int(n), i)),
                        Err(_) => None,
                    }
                } else {
                    None
                }
            }
            b'/' => match bytes.get(start + 1).copied() {
                Some(b'/') => {
                    let kind = line_comment_kind_bytes(
                        bytes.get(start + 2).copied(),
                        bytes.get(start + 3).copied(),
                    );
                    let mut i = start + 2;
                    loop {
                        while i < bytes.len() && bytes[i] != b'\n' && bytes[i] != b'\r' {
                            i += 1;
                        }
                        let mut p = i;
                        if bytes.get(p) == Some(&b'\r') {
                            p += 1;
                        }
                        if bytes.get(p) == Some(&b'\n') {
                            p += 1;
                        }
                        while matches!(bytes.get(p), Some(b' ' | b'\t')) {
                            p += 1;
                        }
                        if bytes.get(p) == Some(&b'/')
                            && bytes.get(p + 1) == Some(&b'/')
                            && line_comment_kind_bytes(
                                bytes.get(p + 2).copied(),
                                bytes.get(p + 3).copied(),
                            ) == kind
                        {
                            i = p + 2;
                        } else {
                            break;
                        }
                    }
                    let text = &self.source[start..i];
                    let tk = match kind {
                        CommentKind::Plain => TokKind::Comment(text),
                        CommentKind::OuterDoc => TokKind::DocComment(text),
                        CommentKind::InnerDoc => TokKind::InnerDocComment(text),
                        CommentKind::Literal => TokKind::LiteralComment(text),
                    };
                    Some((tk, i))
                }
                Some(b'*') => {
                    let kind = block_comment_kind_bytes(
                        bytes.get(start + 2).copied(),
                        bytes.get(start + 3).copied(),
                    );
                    let mut i = start + 2;
                    let mut depth = 1usize;
                    let mut prev = 0u8;
                    while depth > 0 && i < bytes.len() {
                        let c = bytes[i];
                        i += 1;
                        if prev == b'/' && c == b'*' {
                            depth += 1;
                            prev = 0;
                        } else if prev == b'*' && c == b'/' {
                            depth -= 1;
                            prev = 0;
                        } else {
                            prev = c;
                        }
                    }
                    if depth == 0 {
                        let text = &self.source[start..i];
                        let tk = match kind {
                            CommentKind::Plain => TokKind::Comment(text),
                            CommentKind::OuterDoc => TokKind::DocComment(text),
                            CommentKind::InnerDoc => TokKind::InnerDocComment(text),
                            CommentKind::Literal => TokKind::LiteralComment(text),
                        };
                        Some((tk, i))
                    } else {
                        None
                    }
                }
                Some(b'=') => Some((TokKind::SlashEqual, start + 2)),
                _ => Some((TokKind::Slash, start + 1)),
            },
            b'"' => {
                if bytes.get(start + 1) == Some(&b'"') && bytes.get(start + 2) == Some(&b'"') {
                    None
                } else {
                    let mut i = start + 1;
                    while i < bytes.len() && bytes[i] != b'"' && bytes[i] != b'\\' {
                        i += 1;
                    }
                    if i < bytes.len() && bytes[i] == b'"' {
                        Some((TokKind::String(&self.source[start + 1..i]), i + 1))
                    } else {
                        None
                    }
                }
            }
            b',' => Some((TokKind::Comma, start + 1)),
            b';' => Some((TokKind::SemiColon, start + 1)),
            b'(' => Some((TokKind::LeftParenthesis, start + 1)),
            b')' => Some((TokKind::RightParenthesis, start + 1)),
            b'{' => Some((TokKind::LeftBrace, start + 1)),
            b'}' => Some((TokKind::RightBrace, start + 1)),
            b'[' => Some((TokKind::LeftSquare, start + 1)),
            b']' => Some((TokKind::RightSquare, start + 1)),
            b'@' => Some((TokKind::At, start + 1)),
            b'$' => Some((TokKind::Dollar, start + 1)),
            b'.' if bytes.get(start + 1) != Some(&b'.') => Some((TokKind::Dot, start + 1)),
            b':' => match bytes.get(start + 1) {
                Some(b':') => Some((TokKind::DoubleColon, start + 2)),
                _ => Some((TokKind::Colon, start + 1)),
            },
            b'=' => match bytes.get(start + 1) {
                Some(b'=') => Some((TokKind::DoubleEqual, start + 2)),
                Some(b'>') => Some((TokKind::FatArrow, start + 2)),
                _ => Some((TokKind::Equal, start + 1)),
            },
            b'-' => match bytes.get(start + 1) {
                Some(b'=') => Some((TokKind::MinusEqual, start + 2)),
                Some(b'>') => Some((TokKind::Arrow, start + 2)),
                _ => Some((TokKind::Minus, start + 1)),
            },
            b'+' => match bytes.get(start + 1) {
                Some(b'=') => Some((TokKind::PlusEqual, start + 2)),
                _ => Some((TokKind::Plus, start + 1)),
            },
            b'*' => match bytes.get(start + 1) {
                Some(b'=') => Some((TokKind::StarEqual, start + 2)),
                _ => Some((TokKind::Star, start + 1)),
            },
            b'<' => match bytes.get(start + 1) {
                Some(b'=') => Some((TokKind::LessEqual, start + 2)),
                Some(b'<') => Some((TokKind::DoubleLeftCaret, start + 2)),
                _ => Some((TokKind::Less, start + 1)),
            },
            b'>' => match bytes.get(start + 1) {
                Some(b'=') => Some((TokKind::GreaterEqual, start + 2)),
                Some(b'>') => Some((TokKind::DoubleRightCaret, start + 2)),
                _ => Some((TokKind::Greater, start + 1)),
            },
            b'&' => match bytes.get(start + 1) {
                Some(b'&') => Some((TokKind::DoubleAmpersand, start + 2)),
                Some(b'=') => Some((TokKind::AmpersandEqual, start + 2)),
                _ => Some((TokKind::Ampersand, start + 1)),
            },
            b'|' => match bytes.get(start + 1) {
                Some(b'|') => Some((TokKind::DoublePipe, start + 2)),
                Some(b'=') => Some((TokKind::PipeEqual, start + 2)),
                _ => Some((TokKind::Pipe, start + 1)),
            },
            b'%' => match bytes.get(start + 1) {
                Some(b'=') => Some((TokKind::PercentEqual, start + 2)),
                _ => Some((TokKind::Percent, start + 1)),
            },
            b'?' => match bytes.get(start + 1) {
                Some(b'?') if bytes.get(start + 2) == Some(&b'=') => {
                    Some((TokKind::DoubleHookEqual, start + 3))
                }
                Some(b'?') => Some((TokKind::DoubleHook, start + 2)),
                Some(b'.') => Some((TokKind::HookDot, start + 2)),
                Some(b'[') => Some((TokKind::HookLeftSquare, start + 2)),
                _ => Some((TokKind::Hook, start + 1)),
            },
            b'!' => match bytes.get(start + 1).copied() {
                Some(b'=') => Some((TokKind::BangEqual, start + 2)),
                Some(b'i') => None,
                _ => Some((TokKind::Bang, start + 1)),
            },
            b'^' => match bytes.get(start + 1).copied() {
                Some(b'=') => Some((TokKind::CaretEqual, start + 2)),
                Some(nb) if nb >= 0x80 => None,
                _ => Some((TokKind::Caret, start + 1)),
            },
            b'~' => match bytes.get(start + 1).copied() {
                Some(b'/') if bytes.get(start + 2) == Some(&b'=') => {
                    Some((TokKind::TildeSlashEqual, start + 3))
                }
                Some(b'/') => Some((TokKind::TildeSlash, start + 2)),
                Some(b'=') => Some((TokKind::Approx, start + 2)),
                _ => Some((TokKind::Tilde, start + 1)),
            },
            _ => None,
        };
        if let Some((kind, end)) = fast {
            self.fast_pos = end;
            let loc = self.location(start, end);
            return Some((Tok::new(kind, loc), saw_newline));
        }
        self.sync_stream(start);
        let tok = self.lex().ok().flatten();
        let end = self.cur_pos();
        self.fast_pos = end;
        if let Some(ref t) = tok {
            let tok_start = t.span().start() - self.offset;
            if tok_start > start {
                saw_newline |= bytes[ws_start..tok_start].contains(&b'\n');
            }
        }
        tok.map(|t| (t, saw_newline))
    }

    /// Jump the single lexer cursor to `pos` (a byte offset into `self.source`).
    #[inline]
    pub(crate) fn jump_to(&mut self, pos: usize) {
        self.fast_pos = pos;
        self.base = pos;
        self.char_stream = CharStream::new(&self.source[pos..]);
    }

    /// Override or extend the set of `Template`-taking notation tags (for
    /// interpolation sublexers and incremental slices).
    pub fn with_template_notations(mut self, mut tags: HashSet<String>) -> Self {
        tags.extend(self.template_notations);
        self.template_notations = tags;
        self
    }

    pub(crate) fn template_notations(&self) -> &HashSet<String> {
        &self.template_notations
    }

    /// Lex with one shadow set throughout: a file of a multi-file program
    /// (`load_files` computes it with `shadow_sets`), or an f-string
    /// interpolation's slice (its page's set).
    pub fn with_shadowed(mut self, shadowed: [bool; 3]) -> Self {
        self.shadow = vec![(0, shadowed)];
        self
    }

    /// OR `inherited` (what the files this one `use`s declare) into every page of this
    /// lexer's own table.
    pub fn with_inherited(mut self, inherited: [bool; 3]) -> Self {
        for (_, set) in &mut self.shadow {
            for k in 0..3 {
                set[k] |= inherited[k];
            }
        }
        self
    }

    /// Keep another lexer's whole table (a relex of the same source).
    pub(crate) fn with_shadow_table(mut self, table: Vec<(usize, [bool; 3])>) -> Self {
        self.shadow = table;
        self
    }

    pub(crate) fn shadow_table(&self) -> &[(usize, [bool; 3])] {
        &self.shadow
    }

    /// The shadow set in force at byte `pos` of this lexer's source.
    pub(crate) fn shadowed_at(&self, pos: usize) -> [bool; 3] {
        shadow_at(&self.shadow, pos)
    }

    /// Shifts every location the lexer produces by `offset`. For lexing a slice of a larger
    /// source (an f-string's interpolation) with spans that still point into the whole thing.
    pub(crate) fn with_offset(mut self, offset: usize) -> Self {
        self.offset = offset;
        self
    }

    /// Nonzero when this lexer is on a slice of a bigger source (an
    /// f-string interpolation) — `unit` decls are top-level only.
    pub(crate) fn offset(&self) -> usize {
        self.offset
    }

    pub(crate) fn file_name(&self) -> &str {
        &self.file_name
    }

    /// Takes the errors found since the last call, each with where it happened.
    pub fn take_errors(&mut self) -> Vec<(DiagBox, Location)> {
        std::mem::take(&mut self.errors)
    }

    /// Whether a string or comment that never closed took the rest of the source with it.
    pub(crate) fn cut_short(&self) -> bool {
        self.cut_short
    }

    /// Where the source ends.
    pub(crate) fn end(&self) -> Location {
        self.location(self.source.len(), self.source.len())
    }

    /// `start..end` of our own source, as a location in the whole thing.
    fn location(&self, start: usize, end: usize) -> Location {
        Location::new(
            self.file_id,
            Span::new(self.offset + start, self.offset + end),
        )
    }

    /// Reports whatever `start..body` opened as never closed. Only the opener is marked (the
    /// rest of the file would be otherwise).
    fn unterminated(&mut self, start: usize, body: usize, diag: impl FnOnce(Location) -> DiagBox) {
        let location = self.location(start, body);
        self.errors.push((diag(location), location));
        self.cut_short = true;
    }

    /// Lexes a `0x...` hexadecimal integer literal. An underscore between hex
    /// digits is a visual separator (`0x7fff_ffff_ffff_ffff`). Missing digits
    /// (`0x`, `0x_`) or misplaced separators (`0x_ff`, `0xff_`, `0xff__ff`)
    /// record `InvalidHex` across the consumed run and recover with `Hex("")`.
    // r[impl lina.int.range]
    fn lex_hex(&mut self, start: usize) -> Option<TokKind<'s>> {
        if !self.source[start..].starts_with("0x") {
            return None;
        }
        self.char_stream.chomp();
        self.char_stream.chomp();
        let digits_start = self.cur_pos();
        while self
            .char_stream
            .match_chomp_with(|c| c.is_ascii_hexdigit() || c == '_')
        {}
        let end = self.cur_pos();
        let raw = &self.source[digits_start..end];
        let valid = !raw.is_empty()
            && !raw.starts_with('_')
            && !raw.ends_with('_')
            && !raw.contains("__");
        if valid {
            Some(TokKind::Hex(raw))
        } else {
            let location = self.location(start, end);
            self.errors.push((InvalidHex(location).into(), location));
            Some(TokKind::Hex(""))
        }
    }

    /// Chomps the string or f-string opened at `start`. `body` is everything after the opening
    /// quote, and `end` is where in it the closing quote is (when there is one). Returns what's
    /// between the quotes.
    fn construct_quoted(&mut self, start: usize, body: &'s str, end: Option<usize>) -> &'s str {
        let body_start = self.source.len() - body.len();
        match end {
            Some(end) => {
                let close = body_start + end + 1;
                while self.cur_pos() < close {
                    self.char_stream.chomp();
                }
                &body[..end]
            }
            None => {
                self.unterminated(start, body_start, |location| {
                    UnterminatedString(location).into()
                });
                while self.cur_pos() < self.source.len() {
                    self.char_stream.chomp();
                }
                body
            }
        }
    }

    /// Chomps the `"""`-delimited docstring opened at `start`; `body` is everything after the
    /// opener. Inside a docstring a lone `"` is just a character and nothing escapes the closer,
    /// so the first `"""` ends it — same split Python's tokenizer makes.
    fn construct_docstring(&mut self, start: usize, body: &'s str) -> &'s str {
        let body_start = self.source.len() - body.len();
        match body.find("\"\"\"") {
            Some(end) => {
                let close = body_start + end + 3;
                while self.cur_pos() < close {
                    self.char_stream.chomp();
                }
                &body[..end]
            }
            None => {
                self.unterminated(start, body_start, |location| {
                    UnterminatedString(location).into()
                });
                while self.cur_pos() < self.source.len() {
                    self.char_stream.chomp();
                }
                body
            }
        }
    }

    /// Chomps the rest of the block comment whose `/*` is at `start`. Nests like Rust's, so
    /// commenting out a region that already contains a block comment closes at the right `*/`.
    /// Returns the whole comment.
    fn construct_block_comment(&mut self, start: usize) -> &'s str {
        // `prev` is cleared after each delimiter so a shared slash can't count twice --
        // `/*/` must not open-and-close, matching rustc.
        let mut depth = 1usize;
        let mut prev = None;
        while depth > 0 {
            let Some(c) = self.char_stream.chomp() else {
                self.unterminated(start, start + 2, |location| {
                    UnterminatedBlockComment(location).into()
                });
                break;
            };
            match (prev, c) {
                (Some('/'), '*') => {
                    depth += 1;
                    prev = None;
                }
                (Some('*'), '/') => {
                    depth -= 1;
                    prev = None;
                }
                _ => prev = Some(c),
            }
        }
        &self.source[start..self.cur_pos()]
    }

    /// Whether `start` is the first non-blank char of its line — where a
    /// ```` ``` ```` opens a prose island. Mid-line it stays an invalid
    /// char, so `a ``` b` never reads as prose.
    fn at_line_start(&self, start: usize) -> bool {
        self.source[..start]
            .rsplit('\n')
            .next()
            .is_some_and(|tail| tail.trim().is_empty())
    }

    /// Chomps the ```` ``` ````-fenced prose island opened at `start`:
    /// the opening line and every line after it, verbatim — no per-line
    /// prefix, nothing inside is lexed — up to and including the first
    /// line whose whole content is ```` ``` ````. A longer fence or a
    /// ```` ``` ```` with text beside it is just island text. An island
    /// that never closes runs to end of input and reports on the opener.
    /// Returns the whole island, fences included.
    // r[impl lina.prose.island]
    fn construct_prose_island(&mut self, start: usize) -> &'s str {
        let mut at = start;
        let mut close = None;
        loop {
            let rest = &self.source[at..];
            let (line, next) = match rest.find('\n') {
                Some(i) => (&rest[..i], at + i + 1),
                None => (rest, self.source.len()),
            };
            if at != start && line.trim() == "```" {
                close = Some(at + line.len());
                break;
            }
            if next == self.source.len() {
                break;
            }
            at = next;
        }
        let end = match close {
            Some(end) => end,
            None => {
                self.unterminated(start, start + "```".len(), |location| {
                    UnterminatedProseIsland(location).into()
                });
                self.source.len()
            }
        };
        while self.cur_pos() < end {
            self.char_stream.chomp();
        }
        &self.source[start..self.cur_pos()]
    }
}

impl<'s> Iterator for Lexer<'s> {
    type Item = Tok<TokKind<'s>>;

    fn next(&mut self) -> Option<Self::Item> {
        self.next_with_newline().map(|(tok, _)| tok)
    }
}

impl<'s> Lex<'s, Tok<TokKind<'s>>, TokKind<'s>> for Lexer<'s> {
    fn source(&self) -> &'s str {
        self.source
    }

    fn file_id(&self) -> FileId {
        self.file_id
    }

    fn char_stream(&mut self) -> &mut CharStream<'s> {
        &mut self.char_stream
    }

    /// Overrides `Lex`'s default (alphanumeric-or-`_` only) to also allow internal `-`s, kebab-
    /// case style (`my-var`) -- but only when the `-` sits directly between two identifier chars
    /// with no whitespace on either side. `-` next to whitespace (`foo - bar`, `foo- bar`, `foo
    /// -bar`) is never absorbed here, so it's left for the ordinary `Minus` token exactly as
    /// before -- which is what actually disambiguates `foo-bar` (one identifier) from `foo - bar`
    /// (subtraction): write the operator with spaces, or it reads as part of the name.
    ///
    /// A leading `-`/`^` (nothing consumed yet) is never treated as a continuation, whatever
    /// follows it -- `can_extend` guards that, so a bare `-foo` still lexes as `Minus` then
    /// `Ident(foo)`, same as before. A `-`/`^` not immediately followed by an identifier char
    /// (`foo-)`, `foo- `, `x^ 2`, `foo--bar`) rolls back to just after the last committed
    /// segment via `reset_peeks`, leaving the operator itself untouched for the next `lex()`
    /// call. `^` joins a name the same way `foo-bar`'s `-` does: `x^2` is one ident, which the
    /// editor typesets raised; `x ^ 2` spaced still lexes `Caret` (the parser's misdirection
    /// points at `⊕`/`xor`/`.pow`).
    fn construct_ident(&mut self) -> Option<&'s str> {
        let is_continue =
            |c: char| (c.is_alphanumeric() && c != 'ᵀ') || c == '_' || is_symbol_ident(c);
        let src = self.source;
        let base = self.base;
        let stream = self.char_stream();
        let start = base + stream.position();
        loop {
            while stream.match_peek_with(is_continue) {}
            stream.chomp_peeks();
            let can_extend = base + stream.position() > start;
            // `q^Δ` is `q` then the incremental-version postfix, not one name:
            // a `^Δ` that ends the name stays out of it
            // r[impl lina.query.zset.incremental]
            let at = base + stream.position();
            if can_extend && ends_incremental(&src[at..]) {
                stream.reset_peeks();
                break;
            }
            // `^` is the power operator, never part of a name: `x^2` is
            // `x ^ 2` (r[impl lina.op.pow] r[impl lina.ident.symbols])
            if can_extend
                && stream.match_peek_with(|c: char| c == '-')
                && stream.match_peek_with(is_continue)
            {
                continue;
            }
            stream.reset_peeks();
            break;
        }
        let end = base + stream.position();
        (end > start).then(|| &src[start..end])
    }

    fn lex(&mut self) -> ChompyResult<Option<Tok<TokKind<'s>>>> {
        // whitespace in one go -- massive amounts of whitespace can cause enormously deep stacks
        while self.char_stream.match_chomp_with(|c| c.is_whitespace()) {}
        let start = self.cur_pos();
        let rest = &self.source[start..];
        let kind = if let Some(hex) = self.lex_hex(start) {
            hex
        } else if let Some((len, text, is_float)) = grouped_number(rest).filter(|_| {
            // a run that failed the leading-group rule (`0,128,255`) splits
            // whole: a number right after `digit,` never starts a group
            let before = self.source[..start].as_bytes();
            !(before.last() == Some(&b',')
                && before.len() >= 2
                && before[before.len() - 2].is_ascii_digit())
        }) {
            // `1,000,000`, `1,234.50`: commas group thousands (r[impl lina.num.groups])
            for _ in 0..len {
                self.char_stream.match_chomp_with(|_| true);
            }
            if is_float {
                let float = text.parse::<f64>().unwrap_or(f64::NAN);
                self.with_unit(TokKind::Float(float), float)
            } else {
                match text.parse::<i64>() {
                    Ok(int) => self.with_unit(TokKind::Int(int), int as f64),
                    Err(_) => {
                        let location = self.location(start, self.cur_pos());
                        self.errors.push((IntegerOutOfRange(location).into(), location));
                        TokKind::Int(0)
                    }
                }
            }
        } else if let Some(mantissa) = self.construct_float(true, false) {
            let float = self.with_exponent(start, mantissa).unwrap_or(mantissa);
            self.with_unit(TokKind::Float(float), float)
        } else if rest.starts_with(|c: char| c.is_ascii_digit()) {
            match self.construct_integer(true) {
                // r[impl lina.num.exponent]
                // `1e-6`, `2e3`: an exponent on an int mantissa makes a float;
                // `1e` or `1else` is an int then whatever follows, as before
                Some(int) => match self.with_exponent(start, int as f64) {
                    Some(float) => self.with_unit(TokKind::Float(float), float),
                    None => self.with_unit(TokKind::Int(int), int as f64),
                },
                // on a digit, the only way for that to fail is a number too big to hold
                None => {
                    let location = self.location(start, self.cur_pos());
                    self.errors
                        .push((IntegerOutOfRange(location).into(), location));
                    TokKind::Int(0)
                }
            }
        } else if let Some(body) = rest.strip_prefix("\"\"\"") {
            // `"""…"""` — the Python-flavored docstring: a str literal
            // that may span lines and whose unassigned statement form
            // is documentation; the editor typesets it.
            TokKind::String(self.construct_docstring(start, body))
        } else if let Some(body) = rest.strip_prefix("f\"") {
            TokKind::FString(self.construct_quoted(start, body, fstring_end(body)))
        } else if let Some(body) = rest.strip_prefix("t\"") {
            // r[impl lina.str.template]
            TokKind::TString(self.construct_quoted(start, body, fstring_end(body)))
        } else if let Some(body) = rest.strip_prefix('"') {
            TokKind::String(self.construct_quoted(start, body, string_end(body)))
        } else if rest.starts_with("```") && self.at_line_start(start) {
            // a line whose content opens with ``` starts a prose island:
            // the lines up to its closing ``` are swallowed verbatim
            TokKind::ProseIsland(self.construct_prose_island(start))
        } else if let Some(glyph) = stream_glyph(rest) {
            // r[impl lina.query.zset.stream-ops]
            // `∫ s`, `∇ s`, `Δ s`, `z⁻¹ s`: a prefix stream operator (see `STREAM_OPS`)
            for _ in glyph.chars() {
                self.char_stream.match_chomp_with(|_| true);
            }
            TokKind::StreamOp(glyph)
        } else if let Some(ident) = self.construct_ident() {
            let kind = match ident {
                "self" => TokKind::SelfKeyword,
                "let" => TokKind::Let,
                "return" => TokKind::Return,
                "raise" => TokKind::Raise,
                "absolve" => TokKind::Absolve,
                "catch" => TokKind::Catch,
                "try" => TokKind::Try,
                "if" => TokKind::If,
                "else" => TokKind::Else,
                "null" => TokKind::Null,
                "struct" => TokKind::Struct,
                "pact" => TokKind::Pact,
                "impl" => TokKind::Impl,
                "const" => TokKind::Const,
                "pub" => TokKind::Pub,
                "module" => TokKind::Module,
                "break" => TokKind::Break,
                "collect" => TokKind::Collect,
                "fn" => TokKind::Fn,
                "true" => TokKind::True,
                "false" => TokKind::False,
                "for" => TokKind::For,
                "in" => TokKind::In,
                "match" => TokKind::Match,
                "continue" => TokKind::Continue,
                "enum" => TokKind::Enum,
                "loop" => TokKind::Loop,
                "while" => TokKind::While,
                "use" => TokKind::Use,
                // the word forms of the logical operators — the same tokens
                // as the symbols (C++'s alternative tokens). Source canonically
                // spells `&&`/`||`/`!`; the editor can show and accept the
                // words (a per-person option, apart from the code style).
                // A source that declares `fn and`/`fn or`/`fn not` takes the
                // word back as a name (see `shadowed_words`).
                "and" if !self.shadowed_at(start)[0] => TokKind::DoubleAmpersand,
                "or" if !self.shadowed_at(start)[1] => TokKind::DoublePipe,
                "not" if !self.shadowed_at(start)[2] => TokKind::NotWord,
                "int" => TokKind::TyKw(TyKw::Int),
                "float" => TokKind::TyKw(TyKw::Float),
                "str" => TokKind::TyKw(TyKw::Str),
                "bool" => TokKind::TyKw(TyKw::Bool),
                "" => TokKind::TyKw(TyKw::Bool),

                lexeme => TokKind::Ident(lexeme),
            };
            // r[impl lina.str.tagged]
            // `tag"…"` -- a name glued to a string (no blank between) is a
            // tagged literal: `pat"bd sd"`, `keys"right@5 up@2"`. Keywords
            // never tag (`f"…"` was taken above as the f-string).
            match kind {
                TokKind::Ident(tag)
                    if self.source[self.cur_pos()..].starts_with('"') =>
                {
                    self.match_chomp('"');
                    let body = &self.source[self.cur_pos()..];
                    if self.template_notations.contains(tag) {
                        TokKind::TaggedTemplate(
                            tag,
                            self.construct_quoted(start, body, fstring_end(body)),
                        )
                    } else {
                        TokKind::Tagged(tag, self.construct_quoted(start, body, string_end(body)))
                    }
                }
                kind => kind,
            }
        } else {
            let Some(chr) = self.chomp() else {
                return Ok(None);
            };
            match chr {
                '.' => {
                    if self.match_chomp('.') {
                        if self.match_chomp('.') {
                            TokKind::TripleDot
                        } else if self.match_chomp('=') {
                            TokKind::DoubleDotEqual
                        } else {
                            TokKind::DoubleDot
                        }
                    } else {
                        TokKind::Dot
                    }
                }
                ',' => TokKind::Comma,
                ';' => TokKind::SemiColon,
                '(' => TokKind::LeftParenthesis,
                ')' => TokKind::RightParenthesis,
                '{' => TokKind::LeftBrace,
                '}' => TokKind::RightBrace,
                '[' => TokKind::LeftSquare,
                ']' => TokKind::RightSquare,
                '@' => TokKind::At,
                '#' => {
                    // A run of hashes + whitespace is a section-header
                    // comment — the markdown habit in code, `## ` for a
                    // sub-heading. `#[` keeps lexing as an attribute,
                    // `//#` pragmas already matched inside `//`, and
                    // `#name` stays Hash for whatever syntax claims it.
                    let rest = &self.source[self.cur_pos()..];
                    let extra = rest.chars().take_while(|c| *c == '#').count();
                    let after = rest.chars().nth(extra);
                    if matches!(after, Some(' ') | Some('\t') | Some('\n') | Some('\r') | None) {
                        let stream = &mut self.char_stream;
                        while stream.match_chomp_with(|c| c == '#') {}
                        while stream.match_chomp_with(|c| c != '\n' && c != '\r') {}
                        TokKind::Comment(&self.source[start..self.cur_pos()])
                    } else {
                        TokKind::Hash
                    }
                }
                '$' => TokKind::Dollar,
                '=' => {
                    if self.match_chomp('=') {
                        TokKind::DoubleEqual
                    } else if self.match_chomp('>') {
                        TokKind::FatArrow
                    } else {
                        TokKind::Equal
                    }
                }
                '-' => {
                    if self.match_chomp('=') {
                        TokKind::MinusEqual
                    } else if self.match_chomp('>') {
                        TokKind::Arrow
                    } else {
                        TokKind::Minus
                    }
                }
                '+' => {
                    if self.match_chomp('=') {
                        TokKind::PlusEqual
                    } else {
                        TokKind::Plus
                    }
                }
                '*' => {
                    if self.match_chomp('=') {
                        TokKind::StarEqual
                    } else {
                        TokKind::Star
                    }
                }
                '<' => {
                    if self.match_chomp('=') {
                        TokKind::LessEqual
                    } else if self.match_chomp('<') {
                        TokKind::DoubleLeftCaret
                    } else {
                        TokKind::Less
                    }
                }
                '>' => {
                    if self.match_chomp('=') {
                        TokKind::GreaterEqual
                    } else if self.match_chomp('>') {
                        TokKind::DoubleRightCaret
                    } else {
                        TokKind::Greater
                    }
                }
                '&' => {
                    if self.match_chomp('&') {
                        TokKind::DoubleAmpersand
                    } else if self.match_chomp('=') {
                        TokKind::AmpersandEqual
                    } else {
                        TokKind::Ampersand
                    }
                }
                '|' => {
                    if self.match_chomp('|') {
                        TokKind::DoublePipe
                    } else if self.match_chomp('=') {
                        TokKind::PipeEqual
                    } else {
                        TokKind::Pipe
                    }
                }
                ':' => {
                    if self.match_chomp(':') {
                        TokKind::DoubleColon
                    } else {
                        TokKind::Colon
                    }
                }
                '~' => {
                    if self.match_chomp('/') {
                        if self.match_chomp('=') {
                            TokKind::TildeSlashEqual
                        } else {
                            TokKind::TildeSlash
                        }
                    } else if self.match_chomp('=') {
                        // `~=`, the typed spelling of `≈`
                        TokKind::Approx
                    } else {
                        TokKind::Tilde
                    }
                }
                '%' => {
                    if self.match_chomp('=') {
                        TokKind::PercentEqual
                    } else {
                        TokKind::Percent
                    }
                }
                '±' => TokKind::PlusMinus,
                // `÷` — integer division: `a ÷ b` is `a ~/ b`, the quotient
                // `/` can't give on `index` (remainder is `a % b`).
                '÷' => TokKind::Obelus,
                '?' => {
                    if self.match_chomp('?') {
                        if self.match_chomp('=') {
                            TokKind::DoubleHookEqual
                        } else {
                            TokKind::DoubleHook
                        }
                    } else if self.match_chomp('.') {
                        TokKind::HookDot
                    } else if self.match_chomp('[') {
                        TokKind::HookLeftSquare
                    } else {
                        TokKind::Hook
                    }
                }
                // `(f ∘ g)^Δ`: the incremental-version postfix after a closer
                '^' if ends_incremental(&self.source[start..]) => {
                    self.match_chomp('Δ');
                    TokKind::Incremental
                }
                '^' => {
                    if self.match_chomp('=') {
                        TokKind::CaretEqual
                    } else {
                        TokKind::Caret
                    }
                }
                // `⊕`/`⊻` both spell xor; `⊕=`/`⊻=` its assignment. They share
                // the one token each so the AST always prints `⊕`/`⊕=`.
                '⊕' | '⊻' => {
                    if self.match_chomp('=') {
                        TokKind::CircledPlusEqual
                    } else {
                        TokKind::CircledPlus
                    }
                }
                // `⍲`/`⍱` — APL's nand/nor glyphs; `a nand b`/`a nor b` are
                // the word spellings. No assignment forms.
                '⍲' => TokKind::Nand,
                '⍱' => TokKind::Nor,
                // r[impl lina.op.glyphs]
                // the named operators (see `TokKind::Wedge`): symbols the
                // lexer knows and only a method gives meaning to —
                // `∧`/`∨` stay wedge/vee (they are not `&&`/`||` spellings;
                // bool logic keeps `and`/`or`/`&&`/`||`)
                '∧' => TokKind::Wedge,
                '∨' => TokKind::Vee,
                '⋅' | '·' => TokKind::DotOp,
                '×' => TokKind::Cross,
                '∘' => TokKind::Compose,
                '⊠' => TokKind::Tensor,
                '⊞' => TokKind::SqPlus,
                '⊟' => TokKind::SqMinus,
                '⊡' => TokKind::SqDot,
                '⊗' => TokKind::CircledTimes,
                '∩' => TokKind::Intersect,
                '∪' => TokKind::Union,
                '⊖' => TokKind::Ominus,
                '⊎' => TokKind::Uplus,
                // r[impl lina.query.zset.notation]
                // the Z-set notation: `z⁺`, `z⁻`, `‖z‖`, `a ⋈ b`
                '⁺' => TokKind::SupPlus,
                '⁻' => TokKind::SupMinus,
                'ᵀ' => TokKind::SupT,
                '‖' => TokKind::Norm,
                '⋈' => TokKind::Bowtie,
                // r[impl lina.op.approx]
                '≈' => TokKind::Approx,
                // r[impl lina.op.cmp-glyphs]
                // the comparison and membership glyphs are the ASCII tokens:
                // the AST prints `!=`, `<=`, `>=`, `in`, `!in`
                '≠' => TokKind::BangEqual,
                '≤' => TokKind::LessEqual,
                '≥' => TokKind::GreaterEqual,
                '∈' => TokKind::In,
                '∉' => TokKind::NotIn,
                '¬' => TokKind::NotWord,
                // the big operators: prefix reductions (see `Parser::unary`)
                '∑' => TokKind::Sum,
                '∏' => TokKind::Prod,
                '⨅' => TokKind::Inf,
                '⨆' => TokKind::Sup,
                '→' => TokKind::RightArrow,
                '←' => TokKind::LeftArrow,
                '↑' => TokKind::UpArrow,
                '↓' => TokKind::DownArrow,
                '↔' => TokKind::LeftRightArrow,
                '↕' => TokKind::UpDownArrow,
                '⊙' => TokKind::CircledDot,
                '⏪' => TokKind::Rewind,
                '⏩' => TokKind::FastForward,
                '!' => {
                    // `!in` is the operator only when the `in` ends there: `!inside` is `!`
                    // `inside`
                    let rest = &self.source()[self.base + self.char_stream().peek_position()..];
                    let not_in = rest.starts_with("in")
                        && !rest[2..].starts_with(|c: char| c.is_alphanumeric() || c == '_');
                    if self.match_chomp('=') {
                        TokKind::BangEqual
                    } else if not_in && self.chomp_pattern("in") {
                        TokKind::NotIn
                    } else {
                        TokKind::Bang
                    }
                }
                '/' => {
                    if self.match_chomp('/') {
                        // `//`, `///` doc, `//!` inner doc, `////` literal
                        let mut chars = self.source[self.cur_pos()..].chars();
                        let kind = line_comment_kind(chars.next(), chars.next());
                        let stream = &mut self.char_stream;
                        loop {
                            while stream.match_chomp_with(|c| c != '\n' && c != '\r') {}
                            // carry on into the next line if it's the same kind of comment
                            stream.match_peek('\r');
                            stream.match_peek('\n');
                            stream.peek_while(|c| c == ' ' || c == '\t');
                            if stream.match_peek('/')
                                && stream.match_peek('/')
                                && line_comment_kind(stream.peek_move(), stream.peek_move()) == kind
                            {
                                stream.chomp_peeks();
                            } else {
                                stream.reset_peeks();
                                break;
                            }
                        }
                        let text = &self.source[start..self.cur_pos()];
                        match kind {
                            CommentKind::Plain => TokKind::Comment(text),
                            CommentKind::OuterDoc => TokKind::DocComment(text),
                            CommentKind::InnerDoc => TokKind::InnerDocComment(text),
                            CommentKind::Literal => TokKind::LiteralComment(text),
                        }
                    } else if self.match_chomp('*') {
                        // `/*`, `/**` doc, `/*!` inner doc, `/***` literal
                        let mut chars = self.source[self.cur_pos()..].chars();
                        let kind = block_comment_kind(chars.next(), chars.next());
                        let text = self.construct_block_comment(start);
                        match kind {
                            CommentKind::Plain => TokKind::Comment(text),
                            CommentKind::OuterDoc => TokKind::DocComment(text),
                            CommentKind::InnerDoc => TokKind::InnerDocComment(text),
                            CommentKind::Literal => TokKind::LiteralComment(text),
                        }
                    } else if self.match_chomp('=') {
                        TokKind::SlashEqual
                    } else {
                        TokKind::Slash
                    }
                }
                _ => TokKind::Invalid(&self.source[start..self.cur_pos()]),
            }
        };

        let location = self.location(start, self.cur_pos());
        Ok(Some(Tok::new(kind, location)))
    }
}

// r[impl lina.ident.symbols]
/// Symbols a name may be made of besides letters, digits and `_`: the
/// arrows, geometric shapes, miscellaneous symbols, dingbats and emoji
/// blocks, plus the variation selector and joiner emoji sequences need --
/// so `opp Sky { ☀, ☾ }` and `let 🌙 = 1` lex as names. The operator
/// symbols stay operators: `±` (Latin-1), `⊕`/`⊻` (Mathematical
/// Operators) and `⍲`/`⍱` (the APL slice of Miscellaneous Technical,
/// cut out of that block below) are not in any of these ranges.
/// Whether `rest` opens with `^Δ` and no name character follows the `Δ`:
/// the incremental-version postfix (`q^Δ`), which a name never swallows.
/// `x^Δt` stays one name.
fn ends_incremental(rest: &str) -> bool {
    rest.strip_prefix("^Δ").is_some_and(|after| {
        !after.starts_with(|c: char| c.is_alphanumeric() || c == '_' || is_symbol_ident(c))
    })
}

/// The prefix stream glyph `rest` opens with, if any (see `STREAM_OPS`). A
/// glyph that starts like a name (`z⁻¹`) counts only when no name character
/// follows it, so `z⁻¹x` is not the operator.
fn stream_glyph(rest: &str) -> Option<&'static str> {
    let name_char = |c: char| c.is_alphanumeric() || c == '_' || is_symbol_ident(c);
    STREAM_OPS.iter().map(|(g, _)| *g).find(|g| {
        let Some(after) = rest.strip_prefix(g) else {
            return false;
        };
        !g.starts_with(name_char) || !after.starts_with(name_char)
    })
}

pub fn is_symbol_ident(c: char) -> bool {
    // the direction and axis glyphs are operators, not name parts —
    // `px↕` is `px` then `↕`, and a name must not swallow a direction
    // (`x→` is `x` then `→`). Every other arrow stays a name char:
    // `↻` `⇄` `⤡` are the moves' names.
    if matches!(c, '→' | '←' | '↑' | '↓' | '↔' | '↕' | '⏪' | '⏩') {
        return false;
    }
    matches!(
        c as u32,
        0x2139                 // information source: ℹ / ℹ️
            | 0x2190..=0x21FF  // arrows: ↑ ↗ ⇤ ⇥
            | 0x2300..=0x236F  // misc technical: ⌂ ⏮ ⏭ (below the APL run)
            | 0x2380..=0x23FF  // misc technical, above it
            | 0x25A0..=0x25FF  // geometric shapes: ● ◆ ▲
            | 0x2600..=0x27BF  // misc symbols + dingbats: ☀ ☾ ★ ➕ ➖ ✅
            | 0x27F0..=0x27FF  // supplemental arrows-A: ⟲ ⟳
            | 0x2900..=0x297F  // supplemental arrows-B: ⤡ ⤢ (the moves' transpose)
            | 0x2B00..=0x2BFF  // misc symbols and arrows: ⬤ ⬆ ⬇
            | 0x1F000..=0x1FAFF // emoji: 🌞 🌙 😀 🏃‍➡️
            | 0xFE0F           // variation selector-16
            | 0x200D           // zero-width joiner
    )
}

/// Strip optional Unicode variation selector-16 (`U+FE0F`) so emoji spellings
/// with and without presentation selector match identically (e.g. `🗜`/`🗜️`,
/// `👁`/`👁️`, `ℹ`/`ℹ️`, `🏃‍➡`/`🏃‍➡️`). Preserves ZWJ (`U+200D`) so `🏃‍➡️`
/// remains strictly distinct from `🏃`.
pub fn normalize_vs16(s: &str) -> std::borrow::Cow<'_, str> {
    if s.contains('\u{FE0F}') {
        std::borrow::Cow::Owned(s.chars().filter(|&c| c != '\u{FE0F}').collect())
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

/// Return `true` when `s` is a valid `@glyph("...")` spelling: non-empty,
/// without whitespace, and not pure ASCII (emoji, Greek, or math symbol).
pub fn is_glyph_spelling(s: &str) -> bool {
    let norm = normalize_vs16(s);
    !norm.is_empty() && !norm.chars().any(char::is_whitespace) && !norm.is_ascii()
}

/// The comment family a `//` or `/*` opener belongs to. `///` and
/// `/**` document the next item (outer), `//!` and `/*!` the enclosing
/// scope (inner); the forms that outnumber the doc marks — `////` (four
/// slashes up) and `/***` (three stars up) — are literal comments:
/// "commented out harder", usually dead code, so the editor keeps them
/// in mono. Everything else is a plain comment.
// r[impl lina.comment.doc]
// r[impl lina.comment.literal]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CommentKind {
    Plain,
    OuterDoc,
    InnerDoc,
    Literal,
}

/// Which comment a `//` opens, by the two chars that could follow it.
fn line_comment_kind(first: Option<char>, second: Option<char>) -> CommentKind {
    match (first, second) {
        (Some('!'), _) => CommentKind::InnerDoc,
        (Some('/'), Some('/')) => CommentKind::Literal,
        (Some('/'), _) => CommentKind::OuterDoc,
        _ => CommentKind::Plain,
    }
}

/// Which comment a `//` opens, by the two bytes that could follow it.
#[inline]
fn line_comment_kind_bytes(first: Option<u8>, second: Option<u8>) -> CommentKind {
    match (first, second) {
        (Some(b'!'), _) => CommentKind::InnerDoc,
        (Some(b'/'), Some(b'/')) => CommentKind::Literal,
        (Some(b'/'), _) => CommentKind::OuterDoc,
        _ => CommentKind::Plain,
    }
}

/// Which comment a `/*` opens, by the two chars that could follow it.
/// `/**/` reads as the empty block — the `/` closes it before the doc
/// rule sees the star — and `/***/` is `/***` then `*/`, a literal.
fn block_comment_kind(first: Option<char>, second: Option<char>) -> CommentKind {
    match (first, second) {
        (Some('!'), _) => CommentKind::InnerDoc,
        (Some('*'), Some('/')) => CommentKind::Plain,
        (Some('*'), Some('*')) => CommentKind::Literal,
        (Some('*'), _) => CommentKind::OuterDoc,
        _ => CommentKind::Plain,
    }
}

/// Which comment a `/*` opens, by the two bytes that could follow it.
#[inline]
fn block_comment_kind_bytes(first: Option<u8>, second: Option<u8>) -> CommentKind {
    match (first, second) {
        (Some(b'!'), _) => CommentKind::InnerDoc,
        (Some(b'*'), Some(b'/')) => CommentKind::Plain,
        (Some(b'*'), Some(b'*')) => CommentKind::Literal,
        (Some(b'*'), _) => CommentKind::OuterDoc,
        _ => CommentKind::Plain,
    }
}

/// Whether a raw source line sits inside a ```` ``` ```` prose island —
/// true on the fence lines and on every line they hold, false on real
/// code. `in_island` carries the state across a whole-file scan: a line
/// whose content opens with ```` ``` ```` enters one, and once inside
/// only a line whose whole content is ```` ``` ```` leaves. The same
/// boundary the lexer swallows on, so line scans (`use`, `fn and`,
/// `//# page:`) never read island text as code.
// r[impl lina.prose.island]
pub fn line_in_island(line: &str, in_island: &mut bool) -> bool {
    if *in_island {
        if line.trim() == "```" {
            *in_island = false;
        }
        true
    } else {
        *in_island = line.trim_start().starts_with("```");
        *in_island
    }
}

/// Where the string whose body is the start of `text` has its closing quote.
fn string_end(text: &str) -> Option<usize> {
    let mut chars = text.char_indices();
    while let Some((at, c)) = chars.next() {
        match c {
            '\\' => {
                chars.next();
            }
            '"' => return Some(at),
            _ => {}
        }
    }
    None
}

/// Where the f-string whose body is the start of `text` has its closing quote. A `"` inside an
/// interpolation (`f"{m["k"]}"`) opens a nested string rather than closing the f-string.
fn fstring_end(text: &str) -> Option<usize> {
    let mut at = 0;
    loop {
        let rest = &text[at..];
        let mut chars = rest.chars();
        match chars.next()? {
            '"' => return Some(at),
            '\\' => at += 1 + chars.next().map_or(0, char::len_utf8),
            '{' if rest.starts_with("{{") => at += 2,
            '{' => match interp_end(&rest[1..]) {
                Some(end) => at += 1 + end + 1,
                // an interpolation that never closes holds no strings, so the next unescaped quote is ours
                None => return string_end(rest).map(|quote| at + quote),
            },
            c => at += c.len_utf8(),
        }
    }
}

/// Where the `}` closing an f-string interpolation is, given the text right after its `{`.
/// Braces nest, and one inside a nested string doesn't count.
pub(crate) fn interp_end(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut at = 0;
    loop {
        let c = text[at..].chars().next()?;
        at += c.len_utf8();
        match c {
            '}' if depth == 0 => return Some(at - 1),
            '}' => depth -= 1,
            '{' => depth += 1,
            '"' => {
                at += string_end(&text[at..])? + 1;
            }
            _ => {}
        }
    }
}

/// A number with thousands grouped by commas at the start of `rest`:
/// digits, then one or more `,ddd` (a comma and exactly three digits, not
/// followed by another digit), then an optional fraction and exponent. The
/// answer is its length in bytes, its text without the commas, and whether
/// it is a float. `None` when there is no comma group, so `[1, 2]` and
/// `f(a,b)` lex as before; `f(1,234)` is the one number 1234.
// r[impl lina.num.groups]
fn grouped_number(rest: &str) -> Option<(usize, String, bool)> {
    let b = rest.as_bytes();
    let digit = |i: usize| i < b.len() && b[i].is_ascii_digit();
    let mut i = 0;
    while digit(i) || (i > 0 && i < b.len() && b[i] == b'_') {
        i += 1;
    }
    if i == 0 {
        return None;
    }
    // only well-formed thousands notation groups (r[impl lina.num.groups]):
    // the leading group has 1-3 digits and no leading `0`, so `0,128`,
    // `0,100` and `1234,567` never group
    if i > 3 || b[0] == b'0' || b[..i].contains(&b'_') {
        return None;
    }
    let mut groups = 0;
    while i < b.len() && b[i] == b',' && digit(i + 1) && digit(i + 2) && digit(i + 3) && !digit(i + 4) {
        i += 4;
        groups += 1;
    }
    if groups == 0 {
        return None;
    }
    // a trailing group that isn't three digits (`255,128,0`, `1,234,5`)
    // shows the run is a list of numbers: no part of it groups
    if i < b.len() && b[i] == b',' && digit(i + 1) {
        return None;
    }
    let mut is_float = false;
    if i < b.len() && b[i] == b'.' && digit(i + 1) {
        is_float = true;
        i += 1;
        while digit(i) || (i < b.len() && b[i] == b'_') {
            i += 1;
        }
    }
    if i < b.len() && (b[i] == b'e' || b[i] == b'E') {
        let mut j = i + 1;
        if j < b.len() && (b[j] == b'+' || b[j] == b'-') {
            j += 1;
        }
        if digit(j) {
            while digit(j) {
                j += 1;
            }
            is_float = true;
            i = j;
        }
    }
    let text: String = rest[..i].chars().filter(|c| *c != ',' && *c != '_').collect();
    Some((i, text, is_float))
}

#[cfg(test)]
mod fast_path_tests {
    use super::*;
    use crate::Parser;
    use chompy::lex::Token;

    fn collect_canonical(
        src: &str,
        shadowed: [bool; 3],
    ) -> (Vec<(TokKind<'_>, Span)>, Vec<Span>) {
        let mut lx = Lexer::new(src, 0, "t".into()).with_shadowed(shadowed);
        let mut out = Vec::new();
        while let Ok(Some(tok)) = lx.lex() {
            out.push((tok.kind(), tok.span()));
        }
        let errs = lx.take_errors().into_iter().map(|(_, loc)| loc.span()).collect();
        (out, errs)
    }

    fn collect_fast(
        src: &str,
        shadowed: [bool; 3],
    ) -> (Vec<(TokKind<'_>, Span, bool)>, Vec<Span>) {
        let mut lx = Lexer::new(src, 0, "t".into()).with_shadowed(shadowed);
        let mut out = Vec::new();
        while let Some((tok, nl)) = lx.next_with_newline() {
            out.push((tok.kind(), tok.span(), nl));
        }
        let errs = lx.take_errors().into_iter().map(|(_, loc)| loc.span()).collect();
        (out, errs)
    }

    #[test]
    fn fast_path_matches_canonical_lexer_and_newlines() {
        let sample = r#"
/// outer doc
/// * bullet
fn foo(a: int, b: str = "hello") -> int {
    let my-var = 1_000 + 1,234 + 0xFF + 0x7fff_ffff_ffff_ffff + 0xAb_Cd_Ef + 1.5e2+1 + 10px + 0;
    let s = f"hi {a} {b}";
    let t = t"tpl {a}";
    let p = pat"bd sd";
    let d = """multi
line "quote" doc""";
    let u = a != b && !in xs && !inside && x^2 && q^Δ && xᵀ && z⁻¹;
    let c = a/*c*/b;
    let r = 0..10;
    let r2 = 0..=10;
    let r3 = ...rest;
    let o = x?.y ??= z?[0] ~= w ~/= 2;
    // plain comment
    // continued plain
    //! inner doc
    //// literal comment
    /* outer /* nested */ block */
    /** block doc */
    # heading comment
    #[attr]
    let bad = 99999999999999999999999999;
    and or not
}
"#;
        for shadowed in [[false, false, false], [true, true, true], [true, false, true]] {
            let (canon, cerrs) = collect_canonical(sample, shadowed);
            let (fast, ferrs) = collect_fast(sample, shadowed);
            assert_eq!(ferrs, cerrs, "error count mismatch for shadowed={shadowed:?}");
            assert_eq!(fast.len(), canon.len(), "token count mismatch for shadowed={shadowed:?}");
            for (i, ((fk, fsp, fnl), (ck, csp))) in fast.iter().zip(&canon).enumerate() {
                assert_eq!(fk, ck, "kind mismatch at token {i} (shadowed={shadowed:?})");
                assert_eq!(fsp, csp, "span mismatch at token {i} (shadowed={shadowed:?})");
                if i > 0 {
                    let prev_end = canon[i - 1].1.end();
                    let expect_nl = sample[prev_end..csp.start()].as_bytes().contains(&b'\n');
                    assert_eq!(*fnl, expect_nl, "newline mismatch before token {i}: {fk:?}");
                }
            }
        }
    }

    #[test]
    fn fast_path_unterminated_block_comment_and_string_preserve_errors() {
        for bad in [
            "let x = 1; /* never closed",
            "let s = \"unterminated",
            "let b = /* a /* b */",
            "let h1 = 0x;",
            "let h2 = 0x_;",
            "let h3 = 0x_ff;",
            "let h4 = 0xff_;",
            "let h5 = 0xff__ff;",
            "let h6 = 0xff_z;",
        ] {
            let (canon, cerrs) = collect_canonical(bad, [false; 3]);
            let (fast, ferrs) = collect_fast(bad, [false; 3]);
            assert_eq!(ferrs, cerrs, "err spans mismatch on {bad:?}");
            assert_eq!(ferrs.len(), 1, "expected 1 error on {bad:?}");
            let fast_stripped: Vec<_> = fast.into_iter().map(|(k, s, _)| (k, s)).collect();
            assert_eq!(fast_stripped, canon, "tokens mismatch on {bad:?}");
        }
    }

    #[test]
    fn skip_cursor_preserves_docs_and_comment_glued_meta() {
        let src = "/// Doc line 1\n/// * bullet\npub fn f(x: int) -> int { x + 1 }\n\npub fn g() -> int { let a = 1/*c*/; a }\n";
        let open_f = src.find('{').unwrap();
        let close_f = src[open_f..].find('}').unwrap() + open_f + 1;
        let skip = vec![(open_f, close_f)];
        let named = miette::NamedSource::new("t.lina", std::sync::Arc::<str>::from(src));
        let (ast, errs) = Parser::parse_with_skip_ranges(src, named, 0, "t.lina", [false; 3], &skip, &[]);
        assert!(errs.is_empty(), "{errs:?}");
        let fn_f_start = src.find("pub fn f").unwrap();
        assert_eq!(ast.docs_for(fn_f_start), Some("Doc line 1\n* bullet"));
        assert_eq!(ast.own_stmts().len(), 2);
    }
}
