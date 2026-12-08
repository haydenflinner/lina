//! Frozen foreign-prefix solve checkpoints.
//!
//! A browser splice is ordered: std, the page's `use` includes, the first
//! unnamed `//# page:` mark, then the page's editable suffix. The foreign
//! prefix is byte-stable across ordinary own-card edits. Solving it is the
//! same work on every compile, so this module memoizes the solver state
//! immediately after the last foreign statement and resumes there.
//!
//! The key is deliberately conservative. It carries the exact foreign
//! bytes, the exact source of every item declared after the boundary (the
//! hoisted interface foreign bodies can observe), and node-id endpoints of
//! the foreign statements. The node endpoints are not semantic input; they
//! are the identity discipline that keeps a cache entry tied to the cached
//! prefix parse whose ids the solver tables use. NodeIds are process-local
//! and never reused, so equal endpoints plus equal statement count are exact
//! within this process-local cache.

use std::cell::RefCell;

use parse::{Ast, StmtKind};
use shared::Located;

use crate::Solver;

#[derive(Clone, PartialEq, Eq, Hash)]
struct ForeignSolveKey {
    file_name: String,
    foreign: String,
    own_items: String,
    first_node: u64,
    last_node: u64,
    foreign_stmts: usize,
}

thread_local! {
    static FOREIGN_SOLVE_CACHE: RefCell<rustc_hash::FxHashMap<ForeignSolveKey, Solver>> =
        RefCell::new(rustc_hash::FxHashMap::default());
}

fn enabled() -> bool {
    !matches!(std::env::var("MIMAS_SOLVECKPT"), Ok(v) if v == "0" || v.is_empty())
}

fn trace() -> bool {
    matches!(std::env::var("MIMAS_SOLVECKPT"), Ok(v) if v == "trace")
}

/// The first unnamed page mark after byte zero, as `(mark byte, end of its
/// line)`. Includes live before it; everything after is solved per edit.
fn own_boundary(ast: &Ast) -> Option<(usize, usize)> {
    let (at, _) = ast
        .page_marks()
        .into_iter()
        .find(|(at, name)| name.is_empty() && *at > 0)?;
    let end = ast.source_text()[at..]
        .find('\n')
        .map(|n| at + n + 1)
        .unwrap_or(ast.source_text().len());
    Some((at, end))
}

/// Exact source of every item the suffix hoists. This first slice is
/// intentionally wider than the semantic minimum: a function body edit
/// invalidates even when its signature is unchanged. That loses some hits,
/// but it cannot invent one — unannotated return types, default law helpers,
// pact interactions and inference side effects all make a body part of
/// what a foreign caller can observe until a narrower interface extraction
// is proved.
fn own_items_key(ast: &Ast, start: usize) -> Option<String> {
    let src = ast.source_text();
    let mut key = String::new();
    for stmt in &ast.stmts()[start..] {
        let StmtKind::Item(item) = stmt.kind() else {
            continue;
        };
        let span = item.location().span;
        let text = src.get(span.start..span.end)?;
        key.push_str("\u{1f}item\u{1e}");
        key.push_str(text);
    }
    Some(key)
}

/// A checkpoint plan for one script-shaped concatenated ast.
pub(crate) struct ForeignCheckpoint {
    key: ForeignSolveKey,
    own_start: usize,
}

pub(crate) fn plan(ast: &Ast, solver: &Solver) -> Option<ForeignCheckpoint> {
    if !enabled() || solver.data_resolver.is_some() {
        return None;
    }
    let (mark, prefix_end) = own_boundary(ast)?;
    let stmts = ast.stmts();
    let own_start = stmts
        .iter()
        .position(|stmt| stmt.location().span.start >= mark)?;
    if own_start == 0 || own_start >= stmts.len() {
        return None;
    }
    // The suffix's unit/infix declarations are whole-file lexer inputs.
    // Incremental parse refuses them; refuse the solve checkpoint too rather
    // than freezing a lex-time coupling.
    let suffix = &ast.source_text()[prefix_end..];
    let mut word = String::new();
    let mut lex_sensitive = false;
    for c in suffix.chars().chain(std::iter::once('\n')) {
        if c.is_alphanumeric() || c == '_' {
            word.push(c);
        } else {
            if matches!(word.as_str(), "unit" | "infix") {
                lex_sensitive = true;
                break;
            }
            word.clear();
        }
    }
    if lex_sensitive {
        return None;
    }
    let foreign = ast.source_text().get(..prefix_end)?.to_string();
    let own_items = own_items_key(ast, own_start)?;
    let first_node = stmts.first()?.id().index();
    let last_node = stmts[own_start - 1].id().index();
    Some(ForeignCheckpoint {
        key: ForeignSolveKey {
            file_name: ast.name().to_string(),
            foreign,
            own_items,
            first_node,
            last_node,
            foreign_stmts: own_start,
        },
        own_start,
    })
}

impl ForeignCheckpoint {
    /// The cached post-foreign solver, cloned so the cache itself remains
    /// immutable. Cloning is part of the checkpoint cost and is measured in
    /// the compile timings rather than hidden.
    pub(crate) fn restore(&self) -> Option<Solver> {
        let hit = FOREIGN_SOLVE_CACHE.with(|cache| cache.borrow().get(&self.key).cloned());
        if trace() {
            eprintln!(
                "SOLVECKPT {} foreign_stmts={}",
                if hit.is_some() { "hit" } else { "miss" },
                self.key.foreign_stmts
            );
        }
        hit
    }

    /// Freeze the solver immediately after the foreign prefix. Errors while
    /// solving the suffix never poison the entry: it is written before the
    /// first own statement runs.
    pub(crate) fn freeze(&self, solver: &Solver) {
        FOREIGN_SOLVE_CACHE.with(|cache| {
            cache
                .borrow_mut()
                .entry(self.key.clone())
                .or_insert_with(|| solver.clone());
        });
    }

    pub(crate) fn own_start(&self) -> usize {
        self.own_start
    }
}
