//! Format specs: what `f"{x:.2}"` and `f"{n:>6,}"` lower to (`__fmt_spec(x, ".2")`), and
//! `fmt::spec(v, spec)` for a spec chosen at run time. The grammar is a subset of Python's:
//! `[[fill]align][+][0][width][,][.precision][type]`.
// r[impl lina.fstring.spec]

use macros::native;
use vm::{Ctx, RtErr, Val, anon, api::Api};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add(__fmt_spec);
    let mut m = api.module("std::fmt");
    m.add(spec);
}

/// One parsed spec.
#[derive(Debug, Default, PartialEq)]
pub(crate) struct Spec {
    fill: Option<char>,
    align: Option<char>,
    plus: bool,
    zero: bool,
    width: usize,
    group: bool,
    precision: Option<usize>,
    kind: Option<char>,
}

impl Spec {
    pub(crate) fn parse(text: &str) -> Option<Spec> {
        let cs: Vec<char> = text.chars().collect();
        let mut s = Spec::default();
        let mut i = 0;
        let is_align = |c: char| matches!(c, '<' | '>' | '^');
        if cs.len() >= 2 && is_align(cs[1]) {
            s.fill = Some(cs[0]);
            s.align = Some(cs[1]);
            i = 2;
        } else if cs.first().copied().is_some_and(is_align) {
            s.align = Some(cs[0]);
            i = 1;
        }
        if cs.get(i) == Some(&'+') {
            s.plus = true;
            i += 1;
        }
        if cs.get(i) == Some(&'0') {
            s.zero = true;
            i += 1;
        }
        let start = i;
        while cs.get(i).is_some_and(char::is_ascii_digit) {
            i += 1;
        }
        if i > start {
            s.width = cs[start..i].iter().collect::<String>().parse().ok()?;
        }
        if cs.get(i) == Some(&',') {
            s.group = true;
            i += 1;
        }
        if cs.get(i) == Some(&'.') {
            i += 1;
            let start = i;
            while cs.get(i).is_some_and(char::is_ascii_digit) {
                i += 1;
            }
            if i == start {
                return None;
            }
            s.precision = cs[start..i].iter().collect::<String>().parse().ok();
        }
        if let Some(&c) = cs.get(i)
            && matches!(c, 'x' | 'X' | 'b' | 'o' | 'e' | 'f' | '%')
        {
            s.kind = Some(c);
            i += 1;
        }
        (i == cs.len()).then_some(s)
    }

    /// `text` padded to the width: numbers align right by default, text left; a `0` flag
    /// pads a number with zeros after its sign.
    fn pad(&self, text: String, numeric: bool) -> String {
        let len = text.chars().count();
        if len >= self.width {
            return text;
        }
        let gap = self.width - len;
        if self.zero && numeric && self.align.is_none() {
            let (sign, digits) = match text.strip_prefix(['-', '+']) {
                Some(rest) => (&text[..1], rest),
                None => ("", text.as_str()),
            };
            return format!("{sign}{}{digits}", "0".repeat(gap));
        }
        let fill = self.fill.unwrap_or(' ').to_string();
        match self.align.unwrap_or(if numeric { '>' } else { '<' }) {
            '<' => format!("{text}{}", fill.repeat(gap)),
            '^' => format!("{}{text}{}", fill.repeat(gap / 2), fill.repeat(gap - gap / 2)),
            _ => format!("{}{text}", fill.repeat(gap)),
        }
    }
}

/// Digits with a `,` between each group of three: `1234567` → `1,234,567`.
fn group3(digits: &str) -> String {
    let n = digits.len();
    let mut out = String::with_capacity(n + n / 3);
    for (i, c) in digits.chars().enumerate() {
        if i > 0 && (n - i) % 3 == 0 {
            out.push(',');
        }
        out.push(c);
    }
    out
}

/// A number's text with its whole part grouped by thousands.
fn grouped(text: &str) -> String {
    let (sign, rest) = match text.strip_prefix('-') {
        Some(r) => ("-", r),
        None => ("", text),
    };
    let (whole, frac) = match rest.find(['.', 'e']) {
        Some(i) => (&rest[..i], &rest[i..]),
        None => (rest, ""),
    };
    if !whole.chars().all(|c| c.is_ascii_digit()) {
        return text.to_string();
    }
    format!("{sign}{}{frac}", group3(whole))
}

pub(crate) fn apply<'gc>(ctx: Ctx<'gc>, v: Val<'gc>, spec: &Spec) -> Result<String, RtErr> {
    let float = |f: f64| -> String {
        let mut t = match (spec.kind, spec.precision) {
            (Some('e'), p) => format!("{:.*e}", p.unwrap_or(6), f),
            (Some('%'), p) => format!("{:.*}%", p.unwrap_or(0), f * 100.0),
            (_, Some(p)) => format!("{f:.p$}"),
            (Some('f'), None) => format!("{f:.6}"),
            _ => {
                let mut tmp = String::new();
                let _ = ctx.render_text_into(&mut tmp, Val::Float(f));
                tmp
            }
        };
        if spec.group {
            t = grouped(&t);
        }
        t
    };
    let (text, numeric) = match v {
        Val::Int(n) => {
            let t = match spec.kind {
                Some('x') => format!("{n:x}"),
                Some('X') => format!("{n:X}"),
                Some('b') => format!("{n:b}"),
                Some('o') => format!("{n:o}"),
                Some('e' | 'f' | '%') => float(n as f64),
                _ if spec.precision.is_some() => float(n as f64),
                _ if spec.group => grouped(&n.to_string()),
                _ => n.to_string(),
            };
            (t, true)
        }
        Val::Float(f) => (float(f), true),
        Val::Str(s) => {
            let t: String = match spec.precision {
                Some(p) => s.as_str().chars().take(p).collect(),
                None => s.as_str().to_string(),
            };
            (t, false)
        }
        other => {
            let mut t = String::new();
            ctx.render_text_into(&mut t, other)?;
            (t, false)
        }
    };
    let text = if spec.plus && numeric && !text.starts_with('-') { format!("+{text}") } else { text };
    Ok(spec.pad(text, numeric))
}

/// What `f"{v:spec}"` writes for `v`. The parser checked `spec` already.
#[native]
fn __fmt_spec<'gc>(ctx: Ctx<'gc>, v: anon::T<'gc>, spec: &str) -> Result<String, RtErr> {
    match Spec::parse(spec) {
        Some(s) => apply(ctx, v.0, &s),
        None => {
            let mut t = String::new();
            ctx.render_text_into(&mut t, v.0)?;
            Ok(t)
        }
    }
}

/// `v` written by a format spec chosen at run time, the same spec an f-string hole takes:
/// `fmt::spec(3.14159, ".2")` is `"3.14"`, `fmt::spec(1234567, ",")` is `"1,234,567"`,
/// `fmt::spec(42, "06")` is `"000042"`. An unreadable spec writes `v` plain.
///
/// ```lina
/// use std::fmt;
/// let s = fmt::spec(255, "x"); // "ff"
/// ```
#[native]
fn spec<'gc>(ctx: Ctx<'gc>, v: anon::T<'gc>, spec: &str) -> Result<String, RtErr> {
    __fmt_spec(ctx, v, spec)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn specs_parse() {
        assert!(Spec::parse(".2").is_some());
        assert!(Spec::parse(">6").is_some());
        assert!(Spec::parse("*^10,.3f").is_some());
        assert!(Spec::parse("06").is_some());
        assert!(Spec::parse(".").is_none());
        assert!(Spec::parse("zz").is_none());
    }

    #[test]
    fn grouping() {
        assert_eq!(grouped("1234567"), "1,234,567");
        assert_eq!(grouped("-1234.5"), "-1,234.5");
        assert_eq!(grouped("12"), "12");
    }
}
