//! Interactive REPL backed by Capillary incremental query state.
//!
//! Each accepted turn validates against the accumulated session declarations
//! (and Capillary `QueryDb`), evaluates on a fresh VM with `Echoes` enabled,
//! and commits persistent declarations only after parsing, type checking,
//! compilation, execution, and any checks succeed.

use std::{
    cell::RefCell,
    collections::BTreeMap,
    io::{self, BufRead, IsTerminal, Write},
    path::PathBuf,
    rc::Rc,
    sync::Arc,
};

use parse::{ItemKind, Stmt, StmtKind};
use serde_json::json;
use shared::Located;

use crate::{build, ice};

const SESSION_FILE_NAME: &str = "<repl>.lina";
const PROMPT_PRIMARY: &str = "lina> ";
const PROMPT_CONT: &str = "....> ";
const DEFAULT_HISTORY_LIMIT: usize = 1000;
const HELP_TEXT: &str = "\
Meta-commands:
  :type <expr>   Infer and print the static type of an expression
  :load <path>   Load and evaluate a .lina or .memex file into the session
  :reset         Clear committed bindings, functions, types, and Capillary state
  :history       Print recorded input entries for this session
  :help          Show this help text
  :quit          Exit the REPL";

/// Result of inspecting an accumulated REPL input buffer.
// r[impl lina.repl.multiline]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BufferState {
    /// Only whitespace or comments were entered.
    Empty,
    /// Delimiters, strings, and comments are balanced and ready to evaluate.
    Complete,
    /// More lines are required before evaluating the buffer.
    Incomplete,
}

/// Inspect `source` to decide whether the REPL should wait for another line.
///
/// Tracks nested `{}`, `()`, and `[]` delimiters, double-quoted strings,
/// f-strings/t-strings with `{...}` interpolation, line comments, nested
/// `/* ... */` block comments, and trailing `\` line continuations.
// r[impl lina.repl.multiline]
pub fn frame_status(source: &str) -> BufferState {
    if source.trim().is_empty() {
        return BufferState::Empty;
    }

    let bytes = source.as_bytes();
    let mut stack: Vec<char> = Vec::new();
    let mut i = 0usize;
    let mut saw_code = false;

    while i < bytes.len() {
        let rest = &source[i..];
        let Some(ch) = rest.chars().next() else {
            break;
        };

        if ch.is_whitespace() {
            i += ch.len_utf8();
            continue;
        }

        if rest.starts_with("//") {
            match rest.find('\n') {
                Some(nl) => i += nl + 1,
                None => i = bytes.len(),
            }
            continue;
        }

        if rest.starts_with("/*") {
            saw_code = true;
            match skip_block_comment(rest) {
                Some(consumed) => {
                    i += consumed;
                    continue;
                }
                None => return BufferState::Incomplete,
            }
        }

        saw_code = true;

        if ch == 'f' && rest.as_bytes().get(1) == Some(&b'"') {
            match skip_fstring(&rest[2..]) {
                Some(consumed) => {
                    i += 2 + consumed;
                    continue;
                }
                None => return BufferState::Incomplete,
            }
        }

        if ch == 't' && rest.as_bytes().get(1) == Some(&b'"') {
            match skip_fstring(&rest[2..]) {
                Some(consumed) => {
                    i += 2 + consumed;
                    continue;
                }
                None => return BufferState::Incomplete,
            }
        }

        if ch == '"' {
            match skip_string(&rest[1..]) {
                Some(consumed) => {
                    i += 1 + consumed;
                    continue;
                }
                None => return BufferState::Incomplete,
            }
        }

        match ch {
            '{' | '(' | '[' => stack.push(ch),
            '}' | ')' | ']' => {
                let expected = match ch {
                    '}' => '{',
                    ')' => '(',
                    ']' => '[',
                    _ => unreachable!(),
                };
                if stack.last() == Some(&expected) {
                    stack.pop();
                } else {
                    // Stop continuing on a mismatched closer so the parser
                    // can report the syntax error immediately.
                    return BufferState::Complete;
                }
            }
            _ => {}
        }

        i += ch.len_utf8();
    }

    if !saw_code {
        return BufferState::Empty;
    }
    if !stack.is_empty() || source.trim_end().ends_with('\\') {
        BufferState::Incomplete
    } else {
        BufferState::Complete
    }
}

fn skip_block_comment(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        if rest.starts_with("/*") {
            depth += 1;
            i += 2;
        } else if rest.starts_with("*/") {
            depth -= 1;
            i += 2;
            if depth == 0 {
                return Some(i);
            }
        } else {
            let ch = rest.chars().next()?;
            i += ch.len_utf8();
        }
    }
    None
}

fn skip_string(text: &str) -> Option<usize> {
    let mut chars = text.char_indices();
    while let Some((at, ch)) = chars.next() {
        match ch {
            '\\' => {
                chars.next()?;
            }
            '"' => return Some(at + 1),
            _ => {}
        }
    }
    None
}

fn skip_fstring(text: &str) -> Option<usize> {
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        let mut chars = rest.chars();
        match chars.next()? {
            '"' => return Some(i + 1),
            '\\' => {
                let escaped = chars.next()?;
                i += 1 + escaped.len_utf8();
            }
            '{' if rest.starts_with("{{") => i += 2,
            '{' => {
                let end = skip_interp(&rest[1..])?;
                i += 1 + end;
            }
            ch => i += ch.len_utf8(),
        }
    }
    None
}

fn skip_interp(text: &str) -> Option<usize> {
    let mut depth = 0usize;
    let mut i = 0usize;
    while i < text.len() {
        let rest = &text[i..];
        let ch = rest.chars().next()?;
        match ch {
            '}' if depth == 0 => return Some(i + 1),
            '}' => {
                depth -= 1;
                i += 1;
            }
            '{' => {
                depth += 1;
                i += 1;
            }
            '"' => {
                let consumed = skip_string(&rest[1..])?;
                i += 1 + consumed;
            }
            _ => i += ch.len_utf8(),
        }
    }
    None
}

/// Summary of how statements in a single REPL turn behave.
#[derive(Debug, Clone, PartialEq, Eq)]
struct TurnPlan {
    commit_chunk: String,
    has_expr: bool,
    has_tests: bool,
}

fn is_persistent_stmt(stmt: &Stmt) -> bool {
    match stmt.kind() {
        StmtKind::Let(_)
        | StmtKind::Assignment(_)
        | StmtKind::Unit(_)
        | StmtKind::Module(_)
        | StmtKind::Needs(_) => true,
        StmtKind::Item(item) => !matches!(item.kind(), ItemKind::Tests(_)),
        StmtKind::Expr(_) => false,
    }
}

fn plan_turn(raw: &str, stmts: &[Stmt]) -> TurnPlan {
    let mut persistent_count = 0usize;
    let mut has_expr = false;
    let mut has_tests = false;

    for stmt in stmts {
        if is_persistent_stmt(stmt) {
            persistent_count += 1;
        } else {
            match stmt.kind() {
                StmtKind::Expr(_) => has_expr = true,
                StmtKind::Item(item) if matches!(item.kind(), ItemKind::Tests(_)) => {
                    has_tests = true;
                }
                _ => {}
            }
        }
    }

    let commit_chunk = if persistent_count == 0 {
        String::new()
    } else if persistent_count == stmts.len() {
        raw.trim_end().to_owned()
    } else {
        let mut pieces = Vec::new();
        for stmt in stmts {
            if !is_persistent_stmt(stmt) {
                continue;
            }
            let span = stmt.location().span;
            if let Some(slice) = raw.get(span.start..span.end) {
                let trimmed = slice.trim();
                if !trimmed.is_empty() {
                    pieces.push(trimmed.to_owned());
                }
            }
        }
        pieces.join("\n")
    };

    TurnPlan {
        commit_chunk,
        has_expr,
        has_tests,
    }
}

fn ensure_trailing_newline(src: &str) -> String {
    if src.is_empty() || src.ends_with('\n') {
        src.to_owned()
    } else {
        format!("{src}\n")
    }
}

fn join_source(prefix: &str, addition: &str) -> String {
    let joined = if prefix.trim().is_empty() {
        addition.to_owned()
    } else if addition.trim().is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}\n{addition}")
    };
    ensure_trailing_newline(&joined)
}

fn format_ty_with_dim(
    ty: &shared::Ty,
    dim: Option<&shared::units::Dim>,
    resolutions: &solve::Resolutions,
) -> String {
    let base = ty.display(resolutions);
    match dim {
        Some(d) if !d.is_none() => format!("{base} ({})", d.name()),
        _ => base,
    }
}

fn format_parse_errors(errors: &[shared::Error]) -> String {
    errors
        .iter()
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_solve_errors(summary: &build::SolveSummary) -> String {
    let mut parts = Vec::new();
    for err in &summary.errors {
        let diag = solve::report_to_agent_diagnostic(err);
        parts.push(diag.message);
    }
    for err in &summary.io_errors {
        parts.push(err.to_string());
    }
    parts.join("\n")
}

fn format_runtime_error(report: &miette::Report) -> String {
    if let Some(rt) = report.downcast_ref::<vm::LocatedRtErr>() {
        rt.to_agent_diagnostic().message
    } else {
        report.to_string()
    }
}

fn format_ice(report: &ice::IceReport) -> String {
    match &report.info.location {
        Some(loc) => format!("{}: {} (at {loc})", report.stage, report.info.message),
        None => format!("{}: {}", report.stage, report.info.message),
    }
}

/// Outcome of a single REPL turn.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TurnOutcome {
    pub ok: bool,
    pub kind: &'static str,
    pub turn: usize,
    pub value: Option<String>,
    pub ty: Option<String>,
    pub prints: Vec<String>,
    pub ops: Option<u64>,
    pub revision: u64,
    pub artifact: Option<String>,
    pub warnings: Vec<String>,
    pub error: Option<String>,
}

impl TurnOutcome {
    fn error(turn: usize, kind: &'static str, message: String, revision: u64) -> Self {
        Self {
            ok: false,
            kind,
            turn,
            value: None,
            ty: None,
            prints: Vec::new(),
            ops: None,
            revision,
            artifact: None,
            warnings: Vec::new(),
            error: Some(message),
        }
    }

    /// Render this turn outcome as human-readable text.
    pub fn render_text(&self) -> String {
        let mut lines = Vec::new();
        for p in &self.prints {
            lines.push(p.clone());
        }
        if !self.ok {
            let msg = self.error.as_deref().unwrap_or("error");
            lines.push(format!("error ({}): {msg}", self.kind));
            return lines.join("\n");
        }
        if self.kind == "type" {
            if let Some(ty) = &self.ty {
                lines.push(ty.clone());
            }
            return lines.join("\n");
        }
        if self.kind == "meta" || self.kind == "help" || self.kind == "history" {
            if let Some(value) = &self.value {
                lines.push(value.clone());
            }
            return lines.join("\n");
        }
        if let (Some(value), Some(ty)) = (&self.value, &self.ty) {
            lines.push(format!("{value} : {ty}"));
        } else if let Some(value) = &self.value {
            lines.push(value.clone());
        }
        lines.join("\n")
    }

    /// Render this turn outcome as one deterministic JSON object line.
    // r[impl lina.repl.json-stream]
    pub fn to_json(&self) -> String {
        json!({
            "ok": self.ok,
            "kind": self.kind,
            "turn": self.turn,
            "value": self.value,
            "type": self.ty,
            "prints": self.prints,
            "ops": self.ops,
            "revision": self.revision,
            "artifact": self.artifact,
            "warnings": self.warnings,
            "error": self.error,
        })
        .to_string()
    }
}

/// Parsed REPL meta-command starting with `:`.
// r[impl lina.repl.meta-commands]
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MetaCommand {
    Type(String),
    Load(PathBuf),
    Reset,
    History,
    Help,
    Quit,
}

/// Parse a leading-colon meta-command line.
///
/// Returns `Ok(Some(cmd))` for valid commands, `Ok(None)` for ordinary Lina
/// input, and `Err(msg)` for unknown commands or missing required arguments.
// r[impl lina.repl.meta-commands]
pub fn parse_meta(input: &str) -> Result<Option<MetaCommand>, String> {
    let trimmed = input.trim();
    if !trimmed.starts_with(':') {
        return Ok(None);
    }
    // Leave `::` paths alone if a future expression ever starts with one.
    if trimmed.starts_with("::") {
        return Ok(None);
    }
    let (name, rest) = match trimmed.find(char::is_whitespace) {
        Some(pos) => (&trimmed[..pos], trimmed[pos..].trim()),
        None => (trimmed, ""),
    };
    match name {
        ":type" => {
            if rest.is_empty() {
                Err("usage: :type <expr>".to_owned())
            } else {
                Ok(Some(MetaCommand::Type(rest.to_owned())))
            }
        }
        ":load" => {
            if rest.is_empty() {
                Err("usage: :load <path>".to_owned())
            } else {
                let unquoted = rest
                    .strip_prefix('"')
                    .and_then(|s| s.strip_suffix('"'))
                    .unwrap_or(rest);
                if unquoted.is_empty() {
                    Err("usage: :load <path>".to_owned())
                } else {
                    Ok(Some(MetaCommand::Load(PathBuf::from(unquoted))))
                }
            }
        }
        ":reset" => {
            if !rest.is_empty() {
                Err("usage: :reset".to_owned())
            } else {
                Ok(Some(MetaCommand::Reset))
            }
        }
        ":history" => {
            if !rest.is_empty() {
                Err("usage: :history".to_owned())
            } else {
                Ok(Some(MetaCommand::History))
            }
        }
        ":help" => {
            if !rest.is_empty() {
                Err("usage: :help".to_owned())
            } else {
                Ok(Some(MetaCommand::Help))
            }
        }
        ":quit" => {
            if !rest.is_empty() {
                Err("usage: :quit".to_owned())
            } else {
                Ok(Some(MetaCommand::Quit))
            }
        }
        other => Err(format!("unknown meta-command '{other}'; try :help")),
    }
}

/// Pure-Rust line history backed by an optional flat text file.
#[derive(Debug, Clone)]
pub struct History {
    entries: Vec<String>,
    limit: usize,
    path: Option<PathBuf>,
}

impl History {
    pub fn new(path: Option<PathBuf>, limit: usize) -> Self {
        Self {
            entries: Vec::new(),
            limit: limit.max(1),
            path,
        }
    }

    pub fn default_path() -> Option<PathBuf> {
        std::env::var_os("HOME")
            .or_else(|| std::env::var_os("USERPROFILE"))
            .map(|home| PathBuf::from(home).join(".lina_history"))
    }

    pub fn load(&mut self) {
        let Some(path) = &self.path else {
            return;
        };
        let Ok(content) = std::fs::read_to_string(path) else {
            return;
        };
        self.entries.clear();
        for line in content.lines() {
            let trimmed = line.trim();
            if !trimmed.is_empty() {
                self.push(trimmed.to_owned());
            }
        }
    }

    pub fn push(&mut self, entry: String) {
        let normalized = entry.trim().replace('\n', " ");
        if normalized.is_empty() {
            return;
        }
        if self.entries.last().map(String::as_str) == Some(normalized.as_str()) {
            return;
        }
        self.entries.push(normalized);
        if self.entries.len() > self.limit {
            let overflow = self.entries.len() - self.limit;
            self.entries.drain(..overflow);
        }
    }

    pub fn entries(&self) -> &[String] {
        &self.entries
    }

    pub fn save(&self) -> io::Result<()> {
        let Some(path) = &self.path else {
            return Ok(());
        };
        if let Some(parent) = path.parent()
            && !parent.as_os_str().is_empty()
        {
            std::fs::create_dir_all(parent)?;
        }
        let mut out = self.entries.join("\n");
        if !out.is_empty() {
            out.push('\n');
        }
        std::fs::write(path, out)
    }
}

/// Persistent Capillary-backed REPL session.
// r[impl lina.repl.session-state]
pub struct Session {
    db: solve::query::QueryDb,
    lib: api::Library<()>,
    committed_source: String,
    base_dir: PathBuf,
    session_path: PathBuf,
    turn: usize,
    last_artifact: Option<String>,
    last_stats: Option<solve::query::Stats>,
    history: History,
}

impl Session {
    /// Create a fresh session rooted at `base_dir` for relative imports.
    #[allow(dead_code)]
    pub fn new(base_dir: PathBuf) -> Self {
        Self::with_history(base_dir, None)
    }

    /// Create a fresh session with an optional persistent history file.
    pub fn with_history(base_dir: PathBuf, history_path: Option<PathBuf>) -> Self {
        let base_dir = std::fs::canonicalize(&base_dir).unwrap_or(base_dir);
        let lib = vm::Vm::new().install_library(library::std);
        let session_path = base_dir.join(SESSION_FILE_NAME);
        let mut history = History::new(history_path, DEFAULT_HISTORY_LIMIT);
        history.load();
        Self {
            db: solve::query::QueryDb::default(),
            lib,
            committed_source: String::new(),
            base_dir,
            session_path,
            turn: 0,
            last_artifact: None,
            last_stats: None,
            history,
        }
    }

    /// Current Capillary revision counter.
    pub fn revision(&self) -> u64 {
        self.db.revision().0
    }

    /// Latest committed Capillary artifact hash, if any.
    #[allow(dead_code)]
    pub fn artifact(&self) -> Option<&str> {
        self.last_artifact.as_deref()
    }

    /// Latest Capillary query stats recorded on commit, if any.
    #[allow(dead_code)]
    pub fn last_stats(&self) -> Option<&solve::query::Stats> {
        self.last_stats.as_ref()
    }

    /// Recorded session history entries.
    #[allow(dead_code)]
    pub fn history(&self) -> &[String] {
        self.history.entries()
    }

    /// Persist history to disk when a history path is configured.
    pub fn save_history(&self) -> io::Result<()> {
        self.history.save()
    }

    /// Clear all committed declarations and reset Capillary query state.
    pub fn reset(&mut self) {
        self.db = solve::query::QueryDb::default();
        self.committed_source.clear();
        self.last_artifact = None;
        self.last_stats = None;
    }

    fn entry_name(&self) -> String {
        self.session_path.to_string_lossy().into_owned()
    }

    /// Infer the static type of `expr_src` against committed session state
    /// without executing side effects or mutating committed state.
    // r[impl lina.repl.meta-commands]
    // r[impl lina.repl.error-isolation]
    pub fn type_of(&mut self, expr_src: &str) -> TurnOutcome {
        self.turn += 1;
        let turn = self.turn;
        let rev_before = self.revision();

        let type_src = ensure_trailing_newline(expr_src);
        let (turn_ast, parse_errors) = parse::inspect_module("<repl-type>", &type_src);
        if !parse_errors.is_empty() {
            return TurnOutcome::error(
                turn,
                "parse",
                format_parse_errors(&parse_errors),
                rev_before,
            );
        }

        let stmts = turn_ast.own_stmts();
        if stmts.len() != 1 || !matches!(stmts[0].kind(), StmtKind::Expr(_)) {
            return TurnOutcome::error(
                turn,
                "meta",
                ":type expects a single expression".to_owned(),
                rev_before,
            );
        }

        let candidate = join_source(&self.committed_source, expr_src);
        let (_, summary) = match ice::catch("repl-type", || {
            build::solve_input(&self.session_path, Some(Ok(candidate)), false, false)
        }) {
            Ok(pair) => pair,
            Err(report) => {
                return TurnOutcome::error(turn, "ice", format_ice(&report), rev_before);
            }
        };

        if summary.had_errors() {
            return TurnOutcome::error(turn, "solve", format_solve_errors(&summary), rev_before);
        }

        let expr_node = summary.stmts.iter().rev().find_map(|s| match s.kind() {
            StmtKind::Expr(expr) => Some(expr.id()),
            _ => None,
        });
        let warnings: Vec<String> = summary.warnings.iter().map(|w| w.to_string()).collect();
        let (_, solver, _, _) = summary.into_compilation();
        let resolutions = solve::Resolutions::from(solver);
        let ty = expr_node.and_then(|id| {
            resolutions
                .node_ty(&id)
                .map(|t| format_ty_with_dim(t, resolutions.node_dims.get(&id), &resolutions))
        });

        match ty {
            Some(ty_str) => TurnOutcome {
                ok: true,
                kind: "type",
                turn,
                value: None,
                ty: Some(ty_str),
                prints: Vec::new(),
                ops: None,
                revision: rev_before,
                artifact: self.last_artifact.clone(),
                warnings,
                error: None,
            },
            None => TurnOutcome::error(
                turn,
                "solve",
                "could not determine expression type".to_owned(),
                rev_before,
            ),
        }
    }

    /// Execute a parsed meta-command. Returns `(outcome, should_quit)`.
    // r[impl lina.repl.meta-commands]
    pub fn run_meta(&mut self, cmd: MetaCommand) -> (TurnOutcome, bool) {
        match cmd {
            MetaCommand::Type(expr) => (self.type_of(&expr), false),
            MetaCommand::Load(path) => {
                let resolved = if path.is_relative() {
                    self.base_dir.join(&path)
                } else {
                    path
                };
                match std::fs::read_to_string(&resolved) {
                    Ok(src) => (self.eval_turn(&src), false),
                    Err(err) => {
                        self.turn += 1;
                        let out = TurnOutcome::error(
                            self.turn,
                            "io",
                            format!("{}: {err}", resolved.display()),
                            self.revision(),
                        );
                        (out, false)
                    }
                }
            }
            MetaCommand::Reset => {
                self.turn += 1;
                self.reset();
                let out = TurnOutcome {
                    ok: true,
                    kind: "meta",
                    turn: self.turn,
                    value: Some("session reset".to_owned()),
                    ty: None,
                    prints: Vec::new(),
                    ops: None,
                    revision: self.revision(),
                    artifact: None,
                    warnings: Vec::new(),
                    error: None,
                };
                (out, false)
            }
            MetaCommand::History => {
                self.turn += 1;
                let text = self
                    .history
                    .entries()
                    .iter()
                    .enumerate()
                    .map(|(idx, line)| format!("{}: {line}", idx + 1))
                    .collect::<Vec<_>>()
                    .join("\n");
                let out = TurnOutcome {
                    ok: true,
                    kind: "history",
                    turn: self.turn,
                    value: Some(text),
                    ty: None,
                    prints: Vec::new(),
                    ops: None,
                    revision: self.revision(),
                    artifact: self.last_artifact.clone(),
                    warnings: Vec::new(),
                    error: None,
                };
                (out, false)
            }
            MetaCommand::Help => {
                self.turn += 1;
                let out = TurnOutcome {
                    ok: true,
                    kind: "help",
                    turn: self.turn,
                    value: Some(HELP_TEXT.to_owned()),
                    ty: None,
                    prints: Vec::new(),
                    ops: None,
                    revision: self.revision(),
                    artifact: self.last_artifact.clone(),
                    warnings: Vec::new(),
                    error: None,
                };
                (out, false)
            }
            MetaCommand::Quit => {
                self.turn += 1;
                let out = TurnOutcome {
                    ok: true,
                    kind: "quit",
                    turn: self.turn,
                    value: None,
                    ty: None,
                    prints: Vec::new(),
                    ops: None,
                    revision: self.revision(),
                    artifact: self.last_artifact.clone(),
                    warnings: Vec::new(),
                    error: None,
                };
                (out, true)
            }
        }
    }

    /// Evaluate a raw turn line or multi-line buffer, dispatching meta-commands first.
    /// Returns `(outcome, should_quit)`.
    pub fn handle_input(&mut self, raw: &str) -> (TurnOutcome, bool) {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return (
                TurnOutcome {
                    ok: true,
                    kind: "empty",
                    turn: self.turn,
                    value: None,
                    ty: None,
                    prints: Vec::new(),
                    ops: None,
                    revision: self.revision(),
                    artifact: self.last_artifact.clone(),
                    warnings: Vec::new(),
                    error: None,
                },
                false,
            );
        }

        if trimmed.starts_with(':') && !trimmed.starts_with("::") {
            self.history.push(trimmed.to_owned());
            return match parse_meta(trimmed) {
                Ok(Some(cmd)) => self.run_meta(cmd),
                Ok(None) => (self.eval_turn(raw), false),
                Err(msg) => {
                    self.turn += 1;
                    (
                        TurnOutcome::error(self.turn, "meta", msg, self.revision()),
                        false,
                    )
                }
            };
        }

        self.history.push(raw.to_owned());
        (self.eval_turn(raw), false)
    }

    /// Evaluate one balanced REPL turn.
    ///
    /// On parse, solve, compile, runtime, or check errors, committed session
    /// declarations and Capillary state remain unchanged.
    // r[impl lina.repl.error-isolation]
    pub fn eval_turn(&mut self, raw: &str) -> TurnOutcome {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return TurnOutcome {
                ok: true,
                kind: "empty",
                turn: self.turn,
                value: None,
                ty: None,
                prints: Vec::new(),
                ops: None,
                revision: self.revision(),
                artifact: self.last_artifact.clone(),
                warnings: Vec::new(),
                error: None,
            };
        }

        self.turn += 1;
        let turn = self.turn;
        let rev_before = self.revision();

        let turn_src = ensure_trailing_newline(raw);
        let (turn_ast, parse_errors) = parse::inspect_module("<repl-turn>", &turn_src);
        if !parse_errors.is_empty() {
            return TurnOutcome::error(
                turn,
                "parse",
                format_parse_errors(&parse_errors),
                rev_before,
            );
        }

        let plan = plan_turn(raw, turn_ast.own_stmts());
        let candidate = join_source(&self.committed_source, raw);

        let (mut vm, summary) = match ice::catch("repl-solve", || {
            build::solve_input(&self.session_path, Some(Ok(candidate)), false, false)
        }) {
            Ok(pair) => pair,
            Err(report) => {
                return TurnOutcome::error(turn, "ice", format_ice(&report), rev_before);
            }
        };

        if summary.had_errors() {
            return TurnOutcome::error(turn, "solve", format_solve_errors(&summary), rev_before);
        }

        let warnings: Vec<String> = summary.warnings.iter().map(|w| w.to_string()).collect();

        let expr_node = if plan.has_expr {
            summary.stmts.iter().rev().find_map(|s| match s.kind() {
                StmtKind::Expr(expr) => Some(expr.id()),
                _ => None,
            })
        } else {
            None
        };

        let (stmts, solver, sources, intrinsics) = summary.into_compilation();
        let resolutions = solve::Resolutions::from(solver);
        let inferred_ty = expr_node.and_then(|id| {
            resolutions
                .node_ty(&id)
                .map(|ty| format_ty_with_dim(ty, resolutions.node_dims.get(&id), &resolutions))
        });

        let srcs: std::collections::HashMap<usize, Arc<str>> = sources
            .iter()
            .map(|(&id, ns)| (id, ns.inner().clone()))
            .collect();

        let program = match ice::catch("repl-compile", || {
            let mut ir = compile::Ir::new(resolutions, intrinsics);
            ir.lower(&stmts);
            compile::Compiler::new()
                .with_disasm(false)
                .with_sources(srcs)
                .compile(&mut ir)
        }) {
            Ok(prog) => prog,
            Err(report) => {
                return TurnOutcome::error(turn, "ice", format_ice(&report), rev_before);
            }
        };

        let prints = Rc::new(RefCell::new(Vec::<String>::new()));
        let prints_cb = Rc::clone(&prints);
        let has_tests = plan.has_tests;

        let exec_result = ice::catch("repl-run", move || {
            vm.fixture::<vm::fixtures::Out>()
                .set(move |line| prints_cb.borrow_mut().push(line.to_owned()));
            vm.fixture::<vm::fixtures::Echoes>().on.set(true);
            vm.load_program(program);
            vm.set_sources(sources);
            vm.run()?;
            let checks = if has_tests {
                vm.run_tests()
            } else {
                Vec::new()
            };
            let echoes = vm.fixture::<vm::fixtures::Echoes>().take();
            let ops = u64::MAX - vm.ops_left();
            Ok::<_, miette::Report>((ops, echoes, checks))
        });

        let captured_prints = prints.borrow().clone();
        let (ops, echoes, checks) = match exec_result {
            Err(report) => {
                let mut out = TurnOutcome::error(turn, "ice", format_ice(&report), rev_before);
                out.prints = captured_prints;
                return out;
            }
            Ok(Err(report)) => {
                let mut out =
                    TurnOutcome::error(turn, "runtime", format_runtime_error(&report), rev_before);
                out.prints = captured_prints;
                return out;
            }
            Ok(Ok(triple)) => triple,
        };

        let failed_checks: Vec<_> = checks.iter().filter(|c| c.failed()).collect();
        if !failed_checks.is_empty() {
            let msg = failed_checks
                .iter()
                .map(|c| format!("{}: {}", c.name, c.error.as_deref().unwrap_or("failed")))
                .collect::<Vec<_>>()
                .join("\n");
            let mut out = TurnOutcome::error(turn, "check", msg, rev_before);
            out.prints = captured_prints;
            out.ops = Some(ops);
            return out;
        }

        if !plan.commit_chunk.is_empty() {
            let next_committed = join_source(&self.committed_source, &plan.commit_chunk);
            if let Err(diag_msg) = self.refresh_capillary(&next_committed) {
                let mut out = TurnOutcome::error(turn, "solve", diag_msg, rev_before);
                out.prints = captured_prints;
                out.ops = Some(ops);
                return out;
            }
            self.committed_source = next_committed;
        }

        let value = if plan.has_expr {
            echoes.last().map(|(_, text, _)| text.clone())
        } else {
            None
        };
        let kind = if value.is_some() { "value" } else { "ok" };

        TurnOutcome {
            ok: true,
            kind,
            turn,
            value,
            ty: if plan.has_expr { inferred_ty } else { None },
            prints: captured_prints,
            ops: Some(ops),
            revision: self.revision(),
            artifact: self.last_artifact.clone(),
            warnings,
            error: None,
        }
    }

    /// Update the Capillary `QueryDb` for the validated committed source.
    fn refresh_capillary(&mut self, committed: &str) -> Result<(), String> {
        let entry = self.entry_name();
        let mut pages = BTreeMap::new();
        let committed_src = ensure_trailing_newline(committed);
        pages.insert(entry.clone(), committed_src.clone());

        let requests = parse::imports::requests(committed);
        if !requests.is_empty()
            && let Ok(included) =
                solve::file_uses::include_virtual(&self.session_path, committed_src)
        {
            for file in &included {
                if file.path == self.session_path {
                    continue;
                }
                pages.insert(file.display_name.clone(), file.source.clone());
                let stem = parse::imports::page_stem(&file.display_name);
                pages.insert(stem.to_owned(), file.source.clone());
                if let Ok(rel) = file.path.strip_prefix(&self.base_dir) {
                    let rel_str = rel.to_string_lossy().replace('\\', "/");
                    let rel_stem = parse::imports::page_stem(&rel_str);
                    pages.insert(format!("./{rel_stem}"), file.source.clone());
                    pages.insert(rel_stem.to_owned(), file.source.clone());
                }
            }
        }

        let report = self.db.pages(&[entry], &pages, &self.lib, 1);
        if report.artifact.is_some() {
            self.last_artifact = report.artifact;
            self.last_stats = Some(report.stats);
            return Ok(());
        }

        let hard_errors: Vec<String> = report
            .diagnostics
            .iter()
            .filter(|d| !(d.code == "io" && d.message.starts_with("missing page ")))
            .map(|d| format!("{}: {}", d.code, d.message))
            .collect();

        self.last_stats = Some(report.stats);
        if hard_errors.is_empty() {
            Ok(())
        } else {
            Err(hard_errors.join("\n"))
        }
    }
}

fn emit_outcome(outcome: &TurnOutcome, json: bool) {
    if outcome.kind == "empty" {
        return;
    }
    if json {
        println!("{}", outcome.to_json());
        return;
    }
    if outcome.kind == "quit" {
        return;
    }
    let rendered = outcome.render_text();
    if !rendered.is_empty() {
        println!("{rendered}");
    }
}

/// CLI entrypoint for `lina repl`.
pub fn run(load: Option<PathBuf>, history: Option<PathBuf>, no_history: bool, json: bool) -> i32 {
    let base_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let interactive = io::stdin().is_terminal() && !json;
    let history_path = if no_history {
        None
    } else if history.is_some() {
        history
    } else if interactive {
        History::default_path()
    } else {
        None
    };

    let mut session = Session::with_history(base_dir, history_path);

    if let Some(path) = load {
        let (outcome, _) = session.run_meta(MetaCommand::Load(path));
        emit_outcome(&outcome, json);
        if !outcome.ok {
            let _ = session.save_history();
            return 1;
        }
    }

    let stdin = io::stdin();
    let mut reader = stdin.lock();
    let mut stdout = io::stdout();
    let mut line = String::new();
    let mut buffer = String::new();

    loop {
        if interactive {
            let prompt = if buffer.is_empty() {
                PROMPT_PRIMARY
            } else {
                PROMPT_CONT
            };
            let _ = write!(stdout, "{prompt}");
            let _ = stdout.flush();
        }

        line.clear();
        let bytes_read = match reader.read_line(&mut line) {
            Ok(n) => n,
            Err(err) => {
                if json {
                    session.turn += 1;
                    let outcome = TurnOutcome::error(
                        session.turn,
                        "io",
                        format!("failed to read input: {err}"),
                        session.revision(),
                    );
                    emit_outcome(&outcome, true);
                } else {
                    eprintln!("error: failed to read input: {err}");
                }
                let _ = session.save_history();
                return 1;
            }
        };

        if bytes_read == 0 {
            if !buffer.trim().is_empty() {
                let (outcome, _) = session.handle_input(&buffer);
                emit_outcome(&outcome, json);
                buffer.clear();
            }
            break;
        }

        // Meta-commands are single-line and execute immediately when the buffer
        // is empty so `:quit` or `:reset` works without balancing prior input.
        if buffer.is_empty() {
            let trimmed = line.trim();
            if trimmed.starts_with(':') && !trimmed.starts_with("::") {
                let (outcome, should_quit) = session.handle_input(&line);
                emit_outcome(&outcome, json);
                if should_quit {
                    break;
                }
                continue;
            }
        }

        buffer.push_str(&line);
        match frame_status(&buffer) {
            BufferState::Empty => {
                buffer.clear();
            }
            BufferState::Incomplete => {}
            BufferState::Complete => {
                let turn_src = std::mem::take(&mut buffer);
                let (outcome, should_quit) = session.handle_input(&turn_src);
                emit_outcome(&outcome, json);
                if should_quit {
                    break;
                }
            }
        }
    }

    let _ = session.save_history();
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_dir(tag: &str) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("lina-repl-unit-{tag}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
    }

    // r[verify lina.repl.multiline]
    #[test]
    fn frame_status_handles_delimiters_strings_and_comments() {
        assert_eq!(frame_status(""), BufferState::Empty);
        assert_eq!(frame_status("   \n\t  "), BufferState::Empty);
        assert_eq!(frame_status("// just a comment\n"), BufferState::Empty);
        assert_eq!(frame_status("1 + 2"), BufferState::Complete);
        assert_eq!(
            frame_status("fn f(x: int) -> int {"),
            BufferState::Incomplete
        );
        assert_eq!(
            frame_status("fn f(x: int) -> int {\n  x + 1\n}"),
            BufferState::Complete
        );
        assert_eq!(frame_status("let xs = [1, 2,"), BufferState::Incomplete);
        assert_eq!(frame_status("let xs = [1, 2, 3]"), BufferState::Complete);
        assert_eq!(frame_status("call(1,"), BufferState::Incomplete);
        assert_eq!(frame_status("call(1, 2)"), BufferState::Complete);
        assert_eq!(
            frame_status("let s = \"unterminated"),
            BufferState::Incomplete
        );
        assert_eq!(
            frame_status("let s = \"hello \\\"world\\\"\""),
            BufferState::Complete
        );
        assert_eq!(
            frame_status("let s = f\"value {m[\"k\"]}"),
            BufferState::Incomplete
        );
        assert_eq!(
            frame_status("let s = f\"value {m[\"k\"]}\""),
            BufferState::Complete
        );
        assert_eq!(
            frame_status("/* unclosed /* nested */"),
            BufferState::Incomplete
        );
        assert_eq!(
            frame_status("/* closed /* nested */ */ 42"),
            BufferState::Complete
        );
        assert_eq!(frame_status("1 + \\"), BufferState::Incomplete);
        assert_eq!(frame_status("1 + 2)"), BufferState::Complete);
    }

    // r[verify lina.repl.meta-commands]
    #[test]
    fn parse_meta_covers_valid_and_invalid_commands() {
        assert_eq!(parse_meta("let x = 1"), Ok(None));
        assert_eq!(parse_meta("::foo"), Ok(None));
        assert_eq!(
            parse_meta(":type 1 + 2"),
            Ok(Some(MetaCommand::Type("1 + 2".to_owned())))
        );
        assert_eq!(
            parse_meta(":load foo.lina"),
            Ok(Some(MetaCommand::Load(PathBuf::from("foo.lina"))))
        );
        assert_eq!(
            parse_meta(":load \"dir/my file.lina\""),
            Ok(Some(MetaCommand::Load(PathBuf::from("dir/my file.lina"))))
        );
        assert_eq!(parse_meta(":reset"), Ok(Some(MetaCommand::Reset)));
        assert_eq!(parse_meta(":history"), Ok(Some(MetaCommand::History)));
        assert_eq!(parse_meta(":help"), Ok(Some(MetaCommand::Help)));
        assert_eq!(parse_meta(":quit"), Ok(Some(MetaCommand::Quit)));
        assert!(parse_meta(":type").is_err());
        assert!(parse_meta(":load").is_err());
        assert!(parse_meta(":reset extra").is_err());
        assert!(
            parse_meta(":unknown")
                .unwrap_err()
                .contains("unknown meta-command")
        );
    }

    #[test]
    fn history_deduplicates_truncates_and_persists() {
        let dir = temp_dir("history");
        let path = dir.join("history.txt");

        let mut hist = History::new(Some(path.clone()), 2);
        hist.push("let x = 1".to_owned());
        hist.push("let x = 1".to_owned());
        hist.push("fn f(n: int) -> int {\n  n + 1\n}".to_owned());
        hist.push("x + 2".to_owned());
        assert_eq!(
            hist.entries(),
            &["fn f(n: int) -> int {   n + 1 }", "x + 2"]
        );
        hist.save().unwrap();

        let mut loaded = History::new(Some(path), 10);
        loaded.load();
        assert_eq!(loaded.entries(), hist.entries());
        let _ = std::fs::remove_dir_all(&dir);
    }

    // r[verify lina.repl.json-stream]
    #[test]
    fn turn_outcome_json_has_deterministic_fields() {
        let out = TurnOutcome {
            ok: true,
            kind: "value",
            turn: 2,
            value: Some("42".to_owned()),
            ty: Some("int".to_owned()),
            prints: vec!["hi".to_owned()],
            ops: Some(7),
            revision: 1,
            artifact: Some("abc".to_owned()),
            warnings: Vec::new(),
            error: None,
        };
        let parsed: serde_json::Value = serde_json::from_str(&out.to_json()).unwrap();
        assert_eq!(parsed["ok"], true);
        assert_eq!(parsed["kind"], "value");
        assert_eq!(parsed["turn"], 2);
        assert_eq!(parsed["value"], "42");
        assert_eq!(parsed["type"], "int");
        assert_eq!(parsed["prints"], json!(["hi"]));
        assert_eq!(parsed["ops"], 7);
        assert_eq!(parsed["revision"], 1);
        assert_eq!(parsed["artifact"], "abc");
        assert_eq!(parsed["warnings"], json!([]));
        assert!(parsed["error"].is_null());
    }

    // r[verify lina.repl.session-state]
    // r[verify lina.repl.error-isolation]
    #[test]
    fn session_persists_state_and_isolates_errors() {
        let dir = temp_dir("session");
        let mut session = Session::new(dir.clone());

        assert!(session.eval_turn("let x = 10").ok);
        let rev1 = session.revision();
        assert!(rev1 >= 1);

        assert!(session.eval_turn("fn add_x(n: int) -> int { n + x }").ok);
        let rev2 = session.revision();
        assert!(rev2 > rev1);

        let expr = session.eval_turn("add_x(5)");
        assert!(expr.ok, "{:?}", expr.error);
        assert_eq!(expr.value.as_deref(), Some("15"));
        assert_eq!(expr.ty.as_deref(), Some("int"));
        assert_eq!(session.revision(), rev2);

        let ty = session.type_of("add_x(5)");
        assert!(ty.ok, "{:?}", ty.error);
        assert_eq!(ty.kind, "type");
        assert_eq!(ty.ty.as_deref(), Some("int"));
        assert_eq!(session.revision(), rev2);

        let parse_err = session.eval_turn("let broken = ");
        assert!(!parse_err.ok);
        assert_eq!(parse_err.kind, "parse");
        assert_eq!(session.revision(), rev2);

        let solve_err = session.eval_turn("let bad = x + \"nope\"");
        assert!(!solve_err.ok);
        assert_eq!(solve_err.kind, "solve");
        assert_eq!(session.revision(), rev2);

        let rt_err = session.eval_turn("panic(\"boom\")");
        assert!(!rt_err.ok);
        assert_eq!(rt_err.kind, "runtime");
        assert_eq!(session.revision(), rev2);

        let check_err = session.eval_turn("check 1 == 2");
        assert!(!check_err.ok);
        assert_eq!(check_err.kind, "check");
        assert_eq!(session.revision(), rev2);

        let still_ok = session.eval_turn("add_x(1)");
        assert!(still_ok.ok);
        assert_eq!(still_ok.value.as_deref(), Some("11"));

        let (reset, _) = session.run_meta(MetaCommand::Reset);
        assert!(reset.ok);
        assert_eq!(session.revision(), 0);
        let after_reset = session.eval_turn("x");
        assert!(!after_reset.ok);
        assert_eq!(after_reset.kind, "solve");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
