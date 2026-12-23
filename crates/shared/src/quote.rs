//! The VM's quoted render of a str: Rust's `{:?}` (`Val::Str` rendered
//! with `quote`, as a raise payload or a nested str prints). A lane that
//! cannot call Rust's formatter (wasm, TypeScript) prints the same text
//! from this table.
//!
//! Each char prints in one of three ways. `\0`, `\t`, `\n`, `\r`, `"` and
//! `\` print as a backslash and a letter ([`named`]). A char in
//! [`asis_ranges`] prints as it is. Every other char prints as `\u{…}`,
//! its code point in lowercase hex. The class of a char does not depend
//! on the chars around it.

use std::sync::OnceLock;

/// The letter after the backslash for a char that `{:?}` prints as a
/// backslash and a letter, else `None`.
pub fn named(c: char) -> Option<char> {
    match c {
        '\0' => Some('0'),
        '\t' => Some('t'),
        '\n' => Some('n'),
        '\r' => Some('r'),
        '"' => Some('"'),
        '\\' => Some('\\'),
        _ => None,
    }
}

/// The inclusive code point ranges that `{:?}` prints as they are,
/// sorted and apart. Read from the std of this build, so the table
/// follows the Unicode version of the formatter the VM uses.
pub fn asis_ranges() -> &'static [(u32, u32)] {
    static RANGES: OnceLock<Vec<(u32, u32)>> = OnceLock::new();
    RANGES.get_or_init(|| {
        let mut out: Vec<(u32, u32)> = Vec::new();
        for c in (0..=0x10FFFFu32).filter_map(char::from_u32) {
            // `char::escape_debug` escapes `'` where a str does not, and
            // agrees with a str's `{:?}` on every other char
            let mut e = c.escape_debug();
            let asis = c == '\'' || (e.next() == Some(c) && e.next().is_none());
            if !asis || named(c).is_some() {
                continue;
            }
            let cp = c as u32;
            match out.last_mut() {
                Some(last) if last.1 + 1 == cp => last.1 = cp,
                _ => out.push((cp, cp)),
            }
        }
        out
    })
}

/// Whether `{:?}` prints `c` as it is.
pub fn is_asis(c: char) -> bool {
    let cp = c as u32;
    asis_ranges()
        .binary_search_by(|&(lo, hi)| {
            if hi < cp {
                std::cmp::Ordering::Less
            } else if lo > cp {
                std::cmp::Ordering::Greater
            } else {
                std::cmp::Ordering::Equal
            }
        })
        .is_ok()
}

/// `s` quoted from the table, as `format!("{s:?}")` gives it.
pub fn quoted(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for c in s.chars() {
        if let Some(l) = named(c) {
            out.push('\\');
            out.push(l);
        } else if is_asis(c) {
            out.push(c);
        } else {
            out.push_str(&format!("\\u{{{:x}}}", c as u32));
        }
    }
    out.push('"');
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The table gives Rust's `{:?}` for every char, alone and next to
    /// other chars (a combining mark after a letter is escaped too).
    #[test]
    fn the_table_quotes_every_char_as_rust_does() {
        for c in (0..=0x10FFFFu32).filter_map(char::from_u32) {
            let s = c.to_string();
            assert_eq!(quoted(&s), format!("{s:?}"), "U+{:04X}", c as u32);
        }
        for s in ["e\u{301}", "\u{301}x", "a\"b\\c\td\ne\r\0", "é ü 日本 😀", "\u{ad}\u{a0}\u{1b}\u{7f}\u{85}", "'", ""] {
            assert_eq!(quoted(s), format!("{s:?}"), "{s:?}");
        }
    }
}
