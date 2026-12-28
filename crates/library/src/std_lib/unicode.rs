//! `std::unicode`: terminal Unicode display width, grapheme segmentation, and
//! ANSI/control log-line sanitization (`unicode-width` + `unicode-segmentation`).

use macros::native;
use unicode_segmentation::UnicodeSegmentation;
use unicode_width::{UnicodeWidthChar, UnicodeWidthStr};
use vm::{Str, api::Api};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut m = api.module("std::unicode");
        m.add(char_width);
        m.add(display_width);
        m.add(graphemes);
        m.add(is_control);
        m.add(sanitize_log_line);
        m.add(sanitized_width);
        m.add(codepoint_at);
        m.add(from_codepoint);
    }
    let nid = api.add_method_named("display_width", display_width);
    api.mark_pure_leaf(nid);
    let nid = api.add_method_named("graphemes", graphemes);
    api.mark_pure_leaf(nid);
}

/// Terminal column width of a single Unicode scalar value (`0`, `1`, or `2`).
#[native]
#[effects()]
fn char_width<'gc>(cp: i64) -> i64 {
    let Ok(u) = u32::try_from(cp) else {
        return 0;
    };
    char::from_u32(u)
        .and_then(|c| c.width())
        .unwrap_or(0) as i64
}

/// Terminal display width of `s` across East Asian wide chars and combining marks.
#[native]
#[effects()]
fn display_width<'gc>(s: Str<'gc>) -> i64 {
    UnicodeWidthStr::width(s.as_str()) as i64
}

/// Extended grapheme clusters of `s` (handles ZWJ emoji and combining sequences).
#[native]
#[effects()]
fn graphemes<'gc>(s: Str<'gc>) -> Vec<String> {
    UnicodeSegmentation::graphemes(s.as_str(), true)
        .map(str::to_string)
        .collect()
}

/// True when `cp` is a Unicode control character (C0/C1/DEL).
#[native]
#[effects()]
fn is_control<'gc>(cp: i64) -> bool {
    u32::try_from(cp)
        .ok()
        .and_then(char::from_u32)
        .is_some_and(char::is_control)
}

/// Return the Unicode scalar value at byte offset `byte_idx`, or `null` if out of bounds
/// or not a UTF-8 char boundary.
#[native]
#[effects()]
fn codepoint_at<'gc>(s: Str<'gc>, byte_idx: i64) -> Option<i64> {
    if byte_idx < 0 {
        return None;
    }
    let idx = byte_idx as usize;
    let raw = s.as_str();
    if idx >= raw.len() || !raw.is_char_boundary(idx) {
        return None;
    }
    raw[idx..].chars().next().map(|c| i64::from(u32::from(c)))
}

/// Strip ANSI CSI/OSC/DCS/APC/ESC escape sequences and C0/C1 control characters
/// from an untrusted log line while expanding tabs to `tab_width` column stops.
fn walk_sanitized<F: FnMut(char)>(input: &str, tab_width: usize, mut emit: F) {
    let bytes = input.as_bytes();
    let len = bytes.len();
    let mut i = 0usize;
    let mut col = 0usize;
    let tab = tab_width.max(1);

    while i < len {
        let b = bytes[i];
        if b == 0x1b {
            // ESC sequence: strip CSI (`[`), OSC (`]`), DCS (`P`), APC (`_`), PM (`^`), SOS (`X`), or 2-byte ESC.
            i += 1;
            if i >= len {
                break;
            }
            match bytes[i] {
                b'[' => {
                    i += 1;
                    while i < len {
                        let c = bytes[i];
                        i += 1;
                        if (0x40..=0x7e).contains(&c) {
                            break;
                        }
                    }
                }
                b']' | b'P' | b'_' | b'^' | b'X' => {
                    i += 1;
                    while i < len {
                        if bytes[i] == 0x07 {
                            i += 1;
                            break;
                        }
                        if bytes[i] == 0x1b && i + 1 < len && bytes[i + 1] == b'\\' {
                            i += 2;
                            break;
                        }
                        i += 1;
                    }
                }
                _ => {
                    i += 1;
                }
            }
            continue;
        }
        if b == b'\t' {
            let spaces = tab - (col % tab);
            for _ in 0..spaces {
                emit(' ');
                col += 1;
            }
            i += 1;
            continue;
        }
        if b < 0x20 || b == 0x7f {
            i += 1;
            continue;
        }
        let ch = input[i..].chars().next().unwrap_or('\u{fffd}');
        i += ch.len_utf8();
        if ch.is_control() {
            continue;
        }
        emit(ch);
        col += ch.width().unwrap_or(0);
    }
}

/// Sanitize a log line for terminal display: strips ANSI escape sequences and
/// C0/C1 control codes and expands tabs to `tab_width` column stops.
#[native]
#[effects()]
fn sanitize_log_line<'gc>(s: Str<'gc>, tab_width: i64) -> String {
    let raw = s.as_str();
    let mut out = String::with_capacity(raw.len());
    walk_sanitized(raw, tab_width.clamp(1, 32) as usize, |ch| out.push(ch));
    out
}

/// Return a single-character string for Unicode scalar `cp` (empty string if invalid).
#[native]
#[effects()]
fn from_codepoint<'gc>(cp: i64) -> String {
    u32::try_from(cp)
        .ok()
        .and_then(char::from_u32)
        .map_or_else(String::new, |c| c.to_string())
}

/// Terminal column width of `s` after stripping ANSI escapes/controls and expanding tabs.
/// Performs zero heap allocation.
#[native]
#[effects()]
fn sanitized_width<'gc>(s: Str<'gc>, tab_width: i64) -> i64 {
    let mut col = 0i64;
    walk_sanitized(s.as_str(), tab_width.clamp(1, 32) as usize, |ch| {
        col += ch.width().unwrap_or(0) as i64;
    });
    col
}
