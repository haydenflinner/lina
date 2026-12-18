//! Alpha-normalized structural fingerprints.
//!
//! A body fingerprint must not change when an edit only renames a local
//! binding. The pass renames a name only when it can prove each use of the
//! name is a variable that a `let` or `for` in the same body binds. If there
//! is any doubt, the name stays as written. A missed rename costs one
//! recheck. A wrong rename would reuse a stale result.
//!
//! Parameter names stay as written: named arguments make them part of the
//! signature. Member names after `.` and `::` stay as written: they are not
//! variables.

// r[impl lina.capillary.alpha-id]
use super::{Fingerprint, digest};
use parse::{
    Expr, ExprKind, Stmt, StmtKind, Visitor,
    components::PatKind,
    lex::{Lexer, TokKind},
};
use shared::Located;
use std::collections::{BTreeMap as Map, BTreeSet as Set};

/// A local binding and the byte range where it is live. `to` is `None` for a
/// `let`: it is live until its block closes.
#[derive(Clone, Debug)]
struct Site {
    name: String,
    at: usize,
    from: usize,
    to: Option<usize>,
}

#[derive(Default)]
struct Sites(Vec<Site>);

impl Visitor for Sites {
    fn stmt(&mut self, stmt: &Stmt) {
        if let StmtKind::Let(binding) = stmt.kind()
            && let PatKind::Ident(ident) = binding.left.kind()
        {
            self.0.push(Site {
                name: ident.lexeme.clone(),
                at: ident.location.span.start,
                from: stmt.location().span.end,
                to: None,
            });
        }
    }

    fn expr(&mut self, expr: &Expr) {
        if let ExprKind::For(each) = expr.kind()
            && let PatKind::Ident(ident) = each.binding.kind()
        {
            let body = each.body.location().span;
            self.0.push(Site {
                name: ident.lexeme.clone(),
                at: ident.location.span.start,
                from: body.start,
                to: Some(body.end),
            });
        }
    }
}

struct Token<'s> {
    kind: TokKind<'s>,
    start: usize,
    end: usize,
}

fn lex(code: &str) -> Option<Vec<Token<'_>>> {
    let mut lexer = Lexer::new(code, 0, "query".into());
    let mut out = Vec::new();
    for token in &mut lexer {
        if !token.kind.is_comment() {
            let span = token.location.span();
            out.push(Token {
                kind: token.kind,
                start: span.start(),
                end: span.end(),
            });
        }
    }
    lexer.take_errors().is_empty().then_some(out)
}

/// The fingerprint of a token stream. A line break can end a statement, so
/// a gap that holds a line break adds a marker. `rename` gives the slot of
/// each renamed token.
fn fold(code: &str, tokens: &[Token<'_>], rename: &Map<usize, usize>) -> Fingerprint {
    let mut hash = blake3::Hasher::new();
    hash.update(b"alpha-v1\0");
    let mut previous = None;
    for (i, token) in tokens.iter().enumerate() {
        if let Some(end) = previous
            && code
                .get(end..token.start)
                .is_some_and(|gap| gap.contains('\n'))
        {
            hash.update(b"\n");
        }
        previous = Some(token.end);
        match rename.get(&i) {
            Some(slot) => hash.update(format!("Local({slot})\0").as_bytes()),
            None => hash.update(format!("{:?}\0", token.kind).as_bytes()),
        };
    }
    *hash.finalize().as_bytes()
}

fn text_of<'s>(kind: &TokKind<'s>) -> Vec<&'s str> {
    match *kind {
        TokKind::String(s) | TokKind::FString(s) | TokKind::TString(s) => vec![s],
        TokKind::TaggedTemplate(tag, s) => vec![tag, s],
        _ => Vec::new(),
    }
}

/// The alpha-normalized fingerprint of a function body. `base` is the byte
/// offset of `code` in the parsed file. `params` are the parameter names.
/// `None` when the body does not lex: the caller then hashes the raw tokens.
pub(super) fn body(
    code: &str,
    base: usize,
    body: &Expr,
    params: &Set<String>,
) -> Option<Fingerprint> {
    let tokens = lex(code)?;
    let mut sites = Sites::default();
    parse::walk_expr(body, &mut sites);
    let mut sites: Vec<Site> = sites
        .0
        .into_iter()
        .filter_map(|site| {
            Some(Site {
                at: site.at.checked_sub(base)?,
                from: site.from.checked_sub(base)?,
                to: match site.to {
                    Some(to) => Some(to.checked_sub(base)?),
                    None => None,
                },
                name: site.name,
            })
        })
        .collect();
    // A `let` is live until the innermost block around it closes.
    let mut open = Vec::new();
    let mut blocks = Vec::new();
    for token in &tokens {
        match token.kind {
            TokKind::LeftBrace => open.push(token.start),
            TokKind::RightBrace => {
                if let Some(start) = open.pop() {
                    blocks.push((start, token.end));
                }
            }
            _ => {}
        }
    }
    for site in &mut sites {
        if site.to.is_none() {
            let inner = blocks
                .iter()
                .filter(|(start, end)| *start < site.at && site.at < *end)
                .max_by_key(|(start, _)| *start);
            site.to = Some(inner.map_or(code.len(), |(_, end)| *end));
        }
    }
    let mut candidates: Set<&str> = sites.iter().map(|s| s.name.as_str()).collect();
    candidates.retain(|name| !params.contains(*name));
    for token in &tokens {
        for text in text_of(&token.kind) {
            candidates.retain(|name| !text.contains(*name));
        }
    }
    let binders: Set<usize> = sites.iter().map(|s| s.at).collect();
    let mut brackets = Vec::new();
    let mut members = Set::new();
    for (i, token) in tokens.iter().enumerate() {
        match token.kind {
            TokKind::LeftBrace | TokKind::LeftParenthesis | TokKind::LeftSquare => {
                brackets.push(token.kind);
                continue;
            }
            TokKind::RightBrace | TokKind::RightParenthesis | TokKind::RightSquare => {
                brackets.pop();
                continue;
            }
            _ => {}
        }
        let TokKind::Ident(name) = token.kind else {
            continue;
        };
        if !candidates.contains(name) || binders.contains(&token.start) {
            continue;
        }
        let prev = i.checked_sub(1).map(|p| tokens[p].kind);
        let next = tokens.get(i + 1).map(|t| t.kind);
        if matches!(
            prev,
            Some(TokKind::Dot | TokKind::DoubleColon | TokKind::HookDot)
        ) {
            members.insert(i);
            continue;
        }
        let after_open_or_comma = matches!(
            prev,
            Some(TokKind::LeftBrace | TokKind::LeftParenthesis | TokKind::Comma)
        );
        let field = match brackets.last() {
            Some(TokKind::LeftBrace) => {
                after_open_or_comma
                    && matches!(
                        next,
                        Some(TokKind::Comma | TokKind::RightBrace | TokKind::Equal)
                    )
            }
            Some(TokKind::LeftParenthesis) => {
                after_open_or_comma && matches!(next, Some(TokKind::Equal))
            }
            _ => false,
        };
        let live = sites
            .iter()
            .any(|s| s.name == name && s.from <= token.start && Some(token.start) < s.to);
        let typed = matches!(prev, Some(TokKind::Colon))
            || matches!(next, Some(TokKind::Colon | TokKind::DoubleColon));
        if field || typed || !live {
            candidates.remove(name);
        }
    }
    let mut slots = Map::new();
    let mut rename = Map::new();
    for (i, token) in tokens.iter().enumerate() {
        if let TokKind::Ident(name) = token.kind
            && candidates.contains(name)
            && !members.contains(&i)
        {
            let next = slots.len();
            rename.insert(i, *slots.entry(name).or_insert(next));
        }
    }
    Some(fold(code, &tokens, &rename))
}

/// The fingerprint of a function header without its own name. The item key
/// holds the name, so a rename keeps the structural ID.
pub(super) fn signature(header: &str) -> Fingerprint {
    let Some(tokens) = lex(header) else {
        return digest(header);
    };
    let mut rename = Map::new();
    if let Some(at) = tokens.iter().position(|t| matches!(t.kind, TokKind::Fn))
        && let Some(name) = tokens.get(at + 1)
        && matches!(name.kind, TokKind::Ident(_))
    {
        rename.insert(at + 1, usize::MAX);
    }
    fold(header, &tokens, &rename)
}

/// Every identifier the text mentions, with members and paths. This is a
/// superset of the definitions that the text can reach by name.
pub(super) fn mentions(code: &str) -> Set<String> {
    let mut out = Set::new();
    let mut lexer = Lexer::new(code, 0, "query".into());
    for token in &mut lexer {
        if let TokKind::Ident(name) = token.kind {
            out.insert(name.to_owned());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use parse::ItemKind;

    /// The body fingerprint of the first function in `src`.
    fn fp(src: &str) -> Option<Fingerprint> {
        let (ast, _) = parse::inspect_module("alpha", src);
        for stmt in ast.own_stmts() {
            if let StmtKind::Item(item) = stmt.kind()
                && let ItemKind::Function(f) = item.kind()
            {
                let start = f.body.location().span.start;
                let end = item.location().span.end;
                return body(&src[start..end], start, &f.body, &Set::new());
            }
        }
        None
    }

    // r[verify lina.capillary.alpha-id]
    #[test]
    fn local_renames_share_a_fingerprint() {
        let a = fp("fn f(n: int) -> int {\n    let x = n + 1\n    x * x\n}");
        let b = fp("fn f(n: int) -> int {\n  let y = n + 1 // y\n  y * y\n}");
        assert!(a.is_some());
        assert_eq!(a, b);
        let c = fp("fn f(n: int) -> int {\n    let y = n + 2\n    y * y\n}");
        assert_ne!(a, c);
        let each = fp("fn f(xs: [int]) -> int {\n    for x in xs { print(x) }\n    0\n}");
        let other = fp("fn f(xs: [int]) -> int {\n    for v in xs { print(v) }\n    0\n}");
        assert_eq!(each, other);
    }

    #[test]
    fn members_stay_as_written() {
        let a = fp("fn f(p: P) -> int {\n    let x = p.x\n    x\n}");
        let b = fp("fn f(p: P) -> int {\n    let y = p.x\n    y\n}");
        let c = fp("fn f(p: P) -> int {\n    let y = p.y\n    y\n}");
        assert_eq!(a, b);
        assert_ne!(a, c);
    }

    #[test]
    fn free_or_ambiguous_names_are_not_renamed() {
        // The right side reads a name from outside the body.
        let a = fp("fn f() -> int {\n    let x = x + 1\n    x\n}");
        let b = fp("fn f() -> int {\n    let y = y + 1\n    y\n}");
        assert_ne!(a, b);
        // A use before the binding.
        let a = fp("fn f() -> int {\n    let a = x\n    let x = 1\n    a + x\n}");
        let b = fp("fn f() -> int {\n    let a = y\n    let y = 1\n    a + y\n}");
        assert_ne!(a, b);
        // A use after the block of the binding closes.
        let a = fp("fn f() -> int {\n    if true { let x = 1 }\n    x\n}");
        let b = fp("fn f() -> int {\n    if true { let y = 1 }\n    y\n}");
        assert_ne!(a, b);
        // A field name.
        let a = fp("fn f() -> P {\n    let x = 1\n    P { x = x }\n}");
        let b = fp("fn f() -> P {\n    let y = 1\n    P { y = y }\n}");
        assert_ne!(a, b);
        let a = fp("fn f() -> P {\n    let x = 1\n    P { x }\n}");
        let b = fp("fn f() -> P {\n    let y = 1\n    P { y }\n}");
        assert_ne!(a, b);
        // A name inside a string can be an interpolation.
        let a = fp("fn f() -> str {\n    let x = 1\n    f\"{x}\"\n}");
        let b = fp("fn f() -> str {\n    let y = 1\n    f\"{x}\"\n}");
        assert_ne!(a, b);
    }

    #[test]
    fn signatures_ignore_the_own_name_only() {
        let a = signature("fn step(n: int) -> int ");
        assert_eq!(a, signature("fn stride(n: int) -> int "));
        assert_ne!(a, signature("fn step(m: int) -> int "));
        assert_ne!(a, signature("fn step(n: int) -> float "));
    }
}
