use crate::{Expr, ExprKind, IntoExpr};
use itertools::Itertools;

#[derive(Debug, PartialEq, Clone)]
pub struct FString {
    pub parts: Vec<FStringPart>,
}

impl FString {
    pub(crate) fn new(parts: Vec<FStringPart>) -> Self {
        Self { parts }
    }
}

#[derive(Debug, PartialEq, Clone)]
pub enum FStringPart {
    Literal(String),
    Expr(Expr),
}

impl From<FString> for ExprKind {
    fn from(f_string: FString) -> Self {
        Self::FString(f_string)
    }
}

impl IntoExpr for FString {}

#[mutants::skip]
impl std::fmt::Display for FString {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(&format!(
            "f\"{}\"",
            self.parts
                .iter()
                .map(|part| match part {
                    FStringPart::Literal(s) => s.clone(),
                    FStringPart::Expr(expr) => format!("{{{expr}}}"),
                })
                .join("")
        ))
    }
}

/// The byte index of the `:` that starts a format spec in an f-string hole (`x:.2`,
/// `n:>6`, `v:x`), or `None` when the hole has none. The colon must sit outside brackets
/// and strings, must not be half of `::`, and what follows must read as a spec (see
/// [`valid_fstring_spec`]), so `{a::b}`, `{f(x: 1)}` and `{P { x: 1 }}` stay plain holes.
// r[impl lina.fstring.spec]
pub fn fstring_spec_colon(body: &str) -> Option<usize> {
    let chars: Vec<(usize, char)> = body.char_indices().collect();
    let mut depth = 0i32;
    let mut in_str = false;
    let mut last = None;
    let mut i = 0;
    while i < chars.len() {
        let (at, c) = chars[i];
        if in_str {
            if c == '\\' {
                i += 2;
                continue;
            }
            if c == '"' {
                in_str = false;
            }
            i += 1;
            continue;
        }
        match c {
            '"' => in_str = true,
            '(' | '[' | '{' => depth += 1,
            ')' | ']' | '}' => depth -= 1,
            ':' if depth == 0 => {
                let prev = i > 0 && chars[i - 1].1 == ':';
                let next = chars.get(i + 1).is_some_and(|(_, c)| *c == ':');
                if !prev && !next {
                    last = Some(at);
                }
            }
            _ => {}
        }
        i += 1;
    }
    let at = last?;
    (!body[..at].trim().is_empty() && valid_fstring_spec(&body[at + 1..])).then_some(at)
}

/// Whether `spec` reads as a format spec: `[[fill]align][+][0][width][,][.precision][type]`,
/// with align one of `<`, `>`, `^` and type one of `x`, `X`, `b`, `o`, `e`, `f`, `%`.
pub fn valid_fstring_spec(spec: &str) -> bool {
    let cs: Vec<char> = spec.chars().collect();
    if cs.is_empty() {
        return false;
    }
    let mut i = 0;
    let align = |c: char| matches!(c, '<' | '>' | '^');
    if cs.len() >= 2 && align(cs[1]) {
        i = 2;
    } else if align(cs[0]) {
        i = 1;
    }
    if cs.get(i) == Some(&'+') {
        i += 1;
    }
    while cs.get(i).is_some_and(char::is_ascii_digit) {
        i += 1;
    }
    if cs.get(i) == Some(&',') {
        i += 1;
    }
    if cs.get(i) == Some(&'.') {
        i += 1;
        let start = i;
        while cs.get(i).is_some_and(char::is_ascii_digit) {
            i += 1;
        }
        if i == start {
            return false;
        }
    }
    if cs.get(i).is_some_and(|c| matches!(c, 'x' | 'X' | 'b' | 'o' | 'e' | 'f' | '%')) {
        i += 1;
    }
    i == cs.len()
}
