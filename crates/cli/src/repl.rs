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
    path::{Path, PathBuf},
    rc::Rc,
    sync::Arc,
};

use parse::{ItemKind, Stmt, StmtKind};
use shared::Located;

use crate::{build, ice};

const SESSION_FILE_NAME: &str = "<repl>.lina";
const PROMPT_PRIMARY: &str = "lina> ";
const PROMPT_CONT: &str = "....> ";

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

fn join_source(prefix: &str, addition: &str) -> String {
    if prefix.trim().is_empty() {
        addition.to_owned()
    } else if addition.trim().is_empty() {
        prefix.to_owned()
    } else {
        format!("{prefix}\n{addition}")
    }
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
        if let (Some(value), Some(ty)) = (&self.value, &self.ty) {
            lines.push(format!("{value} : {ty}"));
        } else if let Some(value) = &self.value {
            lines.push(value.clone());
        }
        lines.join("\n")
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
}

impl Session {
    /// Create a fresh session rooted at `base_dir` for relative imports.
    pub fn new(base_dir: PathBuf) -> Self {
        let lib = vm::Vm::new().install_library(library::std);
        let session_path = base_dir.join(SESSION_FILE_NAME);
        Self {
            db: solve::query::QueryDb::default(),
            lib,
            committed_source: String::new(),
            base_dir,
            session_path,
            turn: 0,
            last_artifact: None,
            last_stats: None,
        }
    }

    /// Current Capillary revision counter.
    pub fn revision(&self) -> u64 {
        self.db.revision().0
    }

    /// Latest committed Capillary artifact hash, if any.
    pub fn artifact(&self) -> Option<&str> {
        self.last_artifact.as_deref()
    }

    /// Latest Capillary query stats recorded on commit, if any.
    pub fn last_stats(&self) -> Option<&solve::query::Stats> {
        self.last_stats.as_ref()
    }

    fn entry_name(&self) -> String {
        self.session_path.to_string_lossy().into_owned()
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

        let (turn_ast, parse_errors) = parse::inspect_module("<repl-turn>", raw);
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
        pages.insert(entry.clone(), committed.to_owned());

        let requests = parse::imports::requests(committed);
        if !requests.is_empty()
            && let Ok(included) =
                solve::file_uses::include_virtual(&self.session_path, committed.to_owned())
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

/// CLI entrypoint for `lina repl`.
pub fn run(load: Option<PathBuf>) -> i32 {
    let base_dir = std::env::current_dir().unwrap_or_else(|_| PathBuf::from("."));
    let mut session = Session::new(base_dir);
    let interactive = io::stdin().is_terminal();

    if let Some(path) = load {
        let src = match std::fs::read_to_string(&path) {
            Ok(s) => s,
            Err(err) => {
                eprintln!("{}: {err}", path.display());
                return 1;
            }
        };
        let outcome = session.eval_turn(&src);
        let rendered = outcome.render_text();
        if !rendered.is_empty() {
            println!("{rendered}");
        }
        if !outcome.ok {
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
                eprintln!("error: failed to read input: {err}");
                return 1;
            }
        };

        if bytes_read == 0 {
            if !buffer.trim().is_empty() {
                let outcome = session.eval_turn(&buffer);
                let rendered = outcome.render_text();
                if !rendered.is_empty() {
                    println!("{rendered}");
                }
                buffer.clear();
            }
            break;
        }

        buffer.push_str(&line);
        match frame_status(&buffer) {
            BufferState::Empty => {
                buffer.clear();
            }
            BufferState::Incomplete => {}
            BufferState::Complete => {
                let turn_src = std::mem::take(&mut buffer);
                let outcome = session.eval_turn(&turn_src);
                let rendered = outcome.render_text();
                if !rendered.is_empty() {
                    println!("{rendered}");
                }
            }
        }
    }

    0
}
