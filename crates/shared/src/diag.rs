//! Structured agent-first JSON diagnostics for Mimas.
//!
//! Inspired by Vera (Alasdair Allan, https://veralang.dev/), where compiler
//! diagnostics are first-class structured records so coding agents and tools
//! can parse errors without scraping ANSI text, trace each failure to its
//! formal specification rule (`#r(...)` in `spec/chapters/*.lit`), understand
//! the language rationale, and apply concrete `suggested_fix` edits.

use miette::{Diagnostic, Severity};

/// Exact source span in a Mimas file (0-based byte offset/len + 1-based line/col).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SpanJson {
    pub file: String,
    pub offset: usize,
    pub len: usize,
    pub line: usize,
    pub col: usize,
    pub end_line: usize,
    pub end_col: usize,
}

/// A concrete machine-applicable edit suggestion attached to a diagnostic.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SuggestedFix {
    pub description: String,
    pub replacement: String,
    pub span: Option<SpanJson>,
}

/// One structured diagnostic record emitted by `--json` / `--format json`.
///
/// Schema: `{ code, severity, span, message, rationale, spec_ref, suggested_fix }`.
// r[impl mimas.diag.json]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AgentDiagnostic {
    pub code: String,
    pub severity: String,
    pub span: Option<SpanJson>,
    pub message: String,
    pub rationale: String,
    pub spec_ref: Option<String>,
    pub suggested_fix: Option<SuggestedFix>,
}

/// Top-level JSON envelope emitted by `mimas check --json` / `--format json`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiagnosticReport {
    pub ok: bool,
    pub error_count: usize,
    pub warning_count: usize,
    pub lines_parsed: usize,
    pub diagnostics: Vec<AgentDiagnostic>,
}

/// Compute 1-based `(line, col)` (UTF-8 char column) for a byte `offset` in `src`.
pub fn offset_to_line_col(src: &str, offset: usize) -> (usize, usize) {
    let clamped = offset.min(src.len());
    // Clamp down to a UTF-8 char boundary if needed.
    let mut boundary = clamped;
    while boundary > 0 && !src.is_char_boundary(boundary) {
        boundary -= 1;
    }
    let prefix = &src[..boundary];
    let line = prefix.bytes().filter(|&b| b == b'\n').count() + 1;
    let line_start = prefix.rfind('\n').map_or(0, |i| i + 1);
    let col = src[line_start..boundary].chars().count() + 1;
    (line, col)
}

/// Build a [`SpanJson`] from a file name, source text, byte offset, and byte length.
pub fn make_span(file: impl Into<String>, src: &str, offset: usize, len: usize) -> SpanJson {
    let (line, col) = offset_to_line_col(src, offset);
    let (end_line, end_col) = offset_to_line_col(src, offset.saturating_add(len));
    SpanJson {
        file: file.into(),
        offset,
        len,
        line,
        col,
        end_line,
        end_col,
    }
}

/// Extract primary [`SpanJson`] from any [`miette::Diagnostic`] via its `labels()` and `source_code()`.
pub fn span_from_miette(diag: &dyn Diagnostic) -> Option<SpanJson> {
    let label = diag.labels()?.next()?;
    let offset = label.offset();
    let len = label.len();
    if let Some(src) = diag.source_code()
        && let Ok(contents) = src.read_span(&miette::SourceSpan::new(offset.into(), len), 0, 0)
    {
        let file = contents.name().unwrap_or("<input>").to_string();
        // `contents.line()` and `contents.column()` are 0-based.
        let line = contents.line() + 1;
        let col = contents.column() + 1;
        let span_text = std::str::from_utf8(contents.data()).unwrap_or("");
        let (end_line, end_col) = if span_text.is_empty() {
            (line, col)
        } else {
            let newlines = span_text.bytes().filter(|&b| b == b'\n').count();
            if newlines == 0 {
                (line, col + span_text.chars().count())
            } else {
                let tail = span_text.rsplit('\n').next().unwrap_or("");
                (line + newlines, tail.chars().count() + 1)
            }
        };
        return Some(SpanJson {
            file,
            offset,
            len,
            line,
            col,
            end_line,
            end_col,
        });
    }
    Some(SpanJson {
        file: "<input>".to_string(),
        offset,
        len,
        line: 0,
        col: 0,
        end_line: 0,
        end_col: 0,
    })
}

/// Map a [`miette::Severity`] to the lowercase JSON severity string.
pub fn severity_str(sev: Option<Severity>) -> &'static str {
    match sev {
        Some(Severity::Warning) => "warning",
        Some(Severity::Advice) => "advice",
        Some(Severity::Error) | None => "error",
    }
}

/// Escape a string as a JSON string literal (including surrounding quotes).
pub fn json_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\u{08}' => out.push_str("\\b"),
            '\u{0C}' => out.push_str("\\f"),
            c if (c as u32) < 0x20 => {
                use std::fmt::Write;
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

impl SpanJson {
    pub fn to_json(&self) -> String {
        format!(
            "{{\"file\":{},\"offset\":{},\"len\":{},\"line\":{},\"col\":{},\"end_line\":{},\"end_col\":{}}}",
            json_string(&self.file),
            self.offset,
            self.len,
            self.line,
            self.col,
            self.end_line,
            self.end_col
        )
    }
}

impl SuggestedFix {
    pub fn to_json(&self) -> String {
        let span = match &self.span {
            Some(s) => s.to_json(),
            None => "null".to_string(),
        };
        format!(
            "{{\"description\":{},\"replacement\":{},\"span\":{}}}",
            json_string(&self.description),
            json_string(&self.replacement),
            span
        )
    }
}

impl AgentDiagnostic {
    pub fn to_json(&self) -> String {
        let span = match &self.span {
            Some(s) => s.to_json(),
            None => "null".to_string(),
        };
        let spec_ref = match &self.spec_ref {
            Some(r) => json_string(r),
            None => "null".to_string(),
        };
        let suggested_fix = match &self.suggested_fix {
            Some(f) => f.to_json(),
            None => "null".to_string(),
        };
        format!(
            "{{\"code\":{},\"severity\":{},\"span\":{},\"message\":{},\"rationale\":{},\"spec_ref\":{},\"suggested_fix\":{}}}",
            json_string(&self.code),
            json_string(&self.severity),
            span,
            json_string(&self.message),
            json_string(&self.rationale),
            spec_ref,
            suggested_fix
        )
    }
}

impl DiagnosticReport {
    pub fn to_json(&self) -> String {
        let items: Vec<String> = self.diagnostics.iter().map(|d| d.to_json()).collect();
        format!(
            "{{\"ok\":{},\"error_count\":{},\"warning_count\":{},\"lines_parsed\":{},\"diagnostics\":[{}]}}",
            self.ok,
            self.error_count,
            self.warning_count,
            self.lines_parsed,
            items.join(",")
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn line_col_counts_lines_and_utf8_chars() {
        let src = "let a = 1;\nlet π = 3.14;\n";
        assert_eq!(offset_to_line_col(src, 0), (1, 1));
        assert_eq!(offset_to_line_col(src, 11), (2, 1));
        // `let π` -> `let ` is 4 bytes, `π` is 2 bytes
        let eq_offset = src.find("= 3.14").unwrap();
        assert_eq!(offset_to_line_col(src, eq_offset), (2, 7));
    }

    #[test]
    fn agent_diagnostic_json_has_all_required_fields() {
        let span = make_span("test.mim", "let x = 1\n", 9, 0);
        let diag = AgentDiagnostic {
            code: "E0101".into(),
            severity: "error".into(),
            span: Some(span.clone()),
            message: "missing semicolon".into(),
            rationale: "Statements in Mimas end with `;` so expression tails stay unambiguous.".into(),
            spec_ref: Some("mimas.block.semicolon".into()),
            suggested_fix: Some(SuggestedFix {
                description: "insert `;` at the end of the statement".into(),
                replacement: ";".into(),
                span: Some(span),
            }),
        };
        let json = diag.to_json();
        for key in [
            "\"code\":\"E0101\"",
            "\"severity\":\"error\"",
            "\"span\":{",
            "\"message\":\"missing semicolon\"",
            "\"rationale\":",
            "\"spec_ref\":\"mimas.block.semicolon\"",
            "\"suggested_fix\":{",
            "\"replacement\":\";\"",
        ] {
            assert!(json.contains(key), "missing {key} in {json}");
        }
    }
}
