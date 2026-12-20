//! `--deny-echo` CI guard for `lina check`.
//!
//! Scans `.lina` files (and `.memex` `lina` fences) for transparent pipeline
//! `echo` trace taps (`x |> echo |> f`) recorded in `Ast::echo_meta()` and
//! rejects them with deterministic text or `--json` diagnostics.
//!
//! r[impl lina.gleam4.deny-echo]

use crate::meta::sources;
use parse::{Parser, lex::Lexer};
use serde_json::json;
use std::path::Path;

/// One pipeline `echo` finding reported by `--deny-echo`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EchoFinding {
    pub file: String,
    pub line: usize,
    pub col: usize,
    pub expr_text: String,
}

/// Extracts `lina` fenced blocks from a `.memex` file while keeping line numbers.
fn extract_lina_fences(memex: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;
    for line in memex.lines() {
        let trimmed = line.trim();
        if !in_fence {
            if trimmed == "```lina" {
                in_fence = true;
            }
            out.push('\n');
        } else if trimmed == "```" {
            in_fence = false;
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Scans in-memory `(file, source)` pairs for pipeline `echo` sites.
pub fn scan_sources(items: &[(String, String)]) -> Vec<EchoFinding> {
    let mut findings = Vec::new();
    for (file, source) in items {
        let (ast, _) = Parser::new(Lexer::new(source, 0, file.clone())).into_ast();
        for site in ast.echo_meta().sites() {
            findings.push(EchoFinding {
                file: site.file.clone(),
                line: site.line,
                col: site.col,
                expr_text: site.expr_text.clone(),
            });
        }
    }
    findings
}

fn shown(name: &str) -> String {
    let base = std::env::current_dir()
        .ok()
        .and_then(|dir| dir.canonicalize().ok())
        .map(|dir| format!("{}/", dir.to_string_lossy()));
    match base {
        Some(base) => name
            .strip_prefix(&base)
            .map_or_else(|| name.to_owned(), str::to_owned),
        None => name.to_owned(),
    }
}

fn usage(json: bool, message: &str) -> i32 {
    if json {
        println!("{}", json!({"ok": false, "error": message}));
    } else {
        eprintln!("{message}");
    }
    2
}

/// `--deny-echo`: returns `Some(exit_code)` when a pipeline `echo` is found or
/// input cannot be read, or `None` when clean.
// r[impl lina.gleam4.deny-echo]
pub fn deny_echo(path: &Path, json: bool) -> Option<i32> {
    let files = match sources(&[path.to_path_buf()], true) {
        Ok(files) => files,
        Err(message) => return Some(usage(json, &message)),
    };
    let mut loaded = Vec::with_capacity(files.len());
    for file in files {
        let text = match std::fs::read_to_string(&file) {
            Ok(t) => t,
            Err(e) => return Some(usage(json, &format!("{}: {e}", file.display()))),
        };
        let source = if file.extension().and_then(|e| e.to_str()) == Some("memex") {
            extract_lina_fences(&text)
        } else {
            text
        };
        loaded.push((file.display().to_string(), source));
    }

    let findings = scan_sources(&loaded);
    if findings.is_empty() {
        return None;
    }

    let mut diagnostics = Vec::with_capacity(findings.len());
    for finding in &findings {
        let file = shown(&finding.file);
        let message = format!(
            "{file}:{}:{}: leftover pipeline `echo` tracing `{}`",
            finding.line, finding.col, finding.expr_text
        );
        if !json {
            eprintln!("error[deny-echo]: {message}");
        }
        diagnostics.push(shared::AgentDiagnostic {
            code: "deny-echo".into(),
            severity: "error".into(),
            span: Some(shared::SpanJson {
                file,
                offset: 0,
                len: 4,
                line: finding.line,
                col: finding.col,
                end_line: finding.line,
                end_col: finding.col + 4,
            }),
            message,
            rationale: "--deny-echo rejects leftover debug `|> echo` taps.".into(),
            spec_ref: Some("lina.gleam4.deny-echo".into()),
            suggested_fix: Some(shared::SuggestedFix {
                description: "Remove the `|> echo` stage before shipping.".into(),
                replacement: String::new(),
                span: None,
            }),
        });
    }

    if json {
        let report = shared::DiagnosticReport {
            ok: false,
            error_count: diagnostics.len(),
            warning_count: 0,
            lines_parsed: 0,
            diagnostics,
        };
        println!("{}", report.to_json());
    } else {
        eprintln!(
            "{} pipeline echo{}: remove `|> echo` or drop --deny-echo",
            findings.len(),
            if findings.len() == 1 { "" } else { "es" }
        );
    }
    Some(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    // r[verify lina.gleam4.deny-echo]
    #[test]
    fn deny_echo_flags_pipeline_echo_and_ignores_clean_code() {
        let dirty = vec![(
            "demo.lina".to_string(),
            "let y = 1 + 2 |> echo |> double;\n".to_string(),
        )];
        let findings = scan_sources(&dirty);
        assert_eq!(findings.len(), 1);
        assert_eq!(findings[0].file, "demo.lina");
        assert_eq!(findings[0].line, 1);
        assert!(findings[0].expr_text.contains("1 + 2"));

        let clean = vec![(
            "clean.lina".to_string(),
            "let y = double(1 + 2);\necho(y);\n".to_string(),
        )];
        assert!(scan_sources(&clean).is_empty());
    }
}
