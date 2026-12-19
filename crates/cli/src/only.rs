//! `--deny-todo` and `--only <fn>` for `lina check`, `lina run` and
//! `lina test`.
//!
//! Both read the compiler tables from a scan: the parser's view of the
//! script and of the files it imports. `--deny-todo` refuses a call of
//! `todo()` or `unimplemented()`. `--only <fn>` keeps the checks that can
//! reach one function, and for `lina check` the diagnostics inside it.

use crate::meta::sources;
use serde_json::json;
use solve::query::{QueryDb, meta::Tables};
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

/// Where a command reads its program from.
pub enum Input<'a> {
    /// A script file or a project folder.
    Path(&'a Path),
    /// Source given on the command line.
    Text(&'a str),
}

/// The tables of the program, from the parser alone.
fn scan(input: &Input) -> Result<Tables, String> {
    let mut db = QueryDb::default();
    match input {
        Input::Text(code) => db.scan_source("<eval>", code),
        Input::Path(path) => {
            let files = sources(&[path.to_path_buf()], false)?;
            let report = db.scan(&files);
            if let Some(diag) = report.diagnostics.first() {
                return Err(diag.message.clone());
            }
        }
    }
    Ok(db.meta(false))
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

/// `--deny-todo`: `Some(exit code)` when the program has a hole or cannot
/// be read, `None` when the command can go on.
// r[impl lina.test.deny-todo]
pub fn deny_todo(input: &Input, json: bool) -> Option<i32> {
    let tables = match scan(input) {
        Ok(tables) => tables,
        Err(message) => return Some(usage(json, &message)),
    };
    let holes = tables.holes();
    if holes.is_empty() {
        return None;
    }
    let mut diagnostics = Vec::new();
    for hole in &holes {
        let file = shown(&hole.file);
        let inside = if hole.caller.is_empty() {
            "the top level".to_owned()
        } else {
            format!("`{}`", hole.caller)
        };
        let message = format!(
            "{file}:{}:{}: `{}()` is a hole in {inside}",
            hole.line, hole.col, hole.callee
        );
        if !json {
            eprintln!("error[deny-todo]: {message}");
        }
        diagnostics.push(shared::AgentDiagnostic {
            code: "deny-todo".into(),
            severity: "error".into(),
            span: Some(shared::SpanJson {
                file,
                offset: 0,
                len: hole.callee.len(),
                line: hole.line,
                col: hole.col,
                end_line: hole.line,
                end_col: hole.col + hole.callee.chars().count(),
            }),
            message,
            rationale: "--deny-todo refuses code that is not written yet.".into(),
            spec_ref: Some("lina.test.deny-todo".into()),
            suggested_fix: None,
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
            "{} hole{}: write the code or remove --deny-todo",
            holes.len(),
            if holes.len() == 1 { "" } else { "s" }
        );
    }
    Some(1)
}

/// `lina run --only <fn>` and `lina test --only <fn>`: the names of the
/// checks that can reach the function.
// r[impl lina.test.only]
pub fn checks_for(input: &Input, name: &str) -> Result<BTreeSet<String>, String> {
    scan(input)?
        .checks_reaching(name)
        .ok_or_else(|| format!("no function `{name}`"))
}

fn same_file(span: &str, row: &str) -> bool {
    let canonical = |name: &str| {
        PathBuf::from(name)
            .canonicalize()
            .map_or_else(|_| name.to_owned(), |p| p.to_string_lossy().into_owned())
    };
    span == row || canonical(span) == canonical(row)
}

/// `lina check --only <fn>`: check the program, and report the
/// diagnostics that are inside the function. A diagnostic with no place
/// is kept.
// r[impl lina.test.only]
pub fn check(path: &Path, name: &str, json: bool) -> i32 {
    let tables = match scan(&Input::Path(path)) {
        Ok(tables) => tables,
        Err(message) => return usage(json, &message),
    };
    let rows = tables.named(name);
    if rows.is_empty() {
        return usage(json, &format!("no function `{name}`"));
    }
    let inside = |span: &shared::SpanJson| {
        rows.iter().any(|row| {
            same_file(&span.file, &row.file) && row.line <= span.line && span.line <= row.end_line
        })
    };
    let (_vm, summary) = crate::build::solve_input(path, None, true, false);
    let mut diagnostics = Vec::new();
    let mut errors = summary.io_errors.len();
    for error in &summary.errors {
        let diag = solve::report_to_agent_diagnostic(error);
        if diag.span.as_ref().is_none_or(&inside) {
            errors += 1;
            diagnostics.push(diag);
        }
    }
    let mut warnings = 0;
    for warning in &summary.warnings {
        let diag = solve::report_to_agent_diagnostic(warning);
        if diag.span.as_ref().is_some_and(&inside) {
            warnings += 1;
            diagnostics.push(diag);
        }
    }
    if json {
        let report = shared::DiagnosticReport {
            ok: errors == 0,
            error_count: errors,
            warning_count: warnings,
            lines_parsed: summary.lines_parsed,
            diagnostics,
        };
        println!("{}", report.to_json());
        return i32::from(errors > 0);
    }
    for error in &summary.io_errors {
        eprintln!("error: {error}");
    }
    for diag in &diagnostics {
        let place = diag.span.as_ref().map_or_else(String::new, |span| {
            format!("{}:{}:{}: ", shown(&span.file), span.line, span.col)
        });
        eprintln!("{place}{}[{}]: {}", diag.severity, diag.code, diag.message);
    }
    eprintln!("`{name}`: {errors} errors, {warnings} warnings");
    i32::from(errors > 0)
}
