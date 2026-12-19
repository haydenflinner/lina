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

use parse::{Ast, Function, Ident, Item, ItemKind, NodeId, Stmt, StmtKind, components::Pat, visit::{self, Visitor}};
use shared::Located;

use crate::Solver;

#[derive(Clone, PartialEq, Eq, Hash)]
struct ForeignSolveKey {
    library_fingerprint: u64,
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
    !matches!(std::env::var("LINA_SOLVECKPT").or_else(|_| std::env::var("MIMAS_SOLVECKPT")), Ok(v) if v == "0" || v.is_empty())
}

fn trace() -> bool {
    matches!(std::env::var("LINA_SOLVECKPT").or_else(|_| std::env::var("MIMAS_SOLVECKPT")), Ok(v) if v == "trace")
}

fn refuse(why: &str) -> Option<ForeignCheckpoint> {
    if trace() {
        eprintln!("SOLVECKPT refuse {why}");
    }
    None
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
        // Law checks are generated into a file of their own and absorbed
        // after the page text. Their spans index that generated file, not
        // this concat. They are derived exactly from the impls and pacts
        // already covered by the foreign/own source keys, and nothing before
        // them can reference them, so they are not part of the interface key.
        if item.location().file_id >= parse::LAW_FILE_BASE {
            continue;
        }
        let span = item.location().span;
        let text = src.get(span.start..span.end)?;
        key.push_str("\u{1f}item\u{1e}");
        key.push_str(text);
    }
    Some(key)
}

/// Node identity the current suffix parse brings. Only entries already
/// minted by the pre-body hoist are transplanted; body-time entries belong
/// to the solve that is about to run.
#[derive(Default)]
struct NodeScan {
    nodes: rustc_hash::FxHashSet<NodeId>,
}

impl Visitor for NodeScan {
    fn stmt(&mut self, stmt: &Stmt) {
        self.nodes.insert(stmt.id());
    }
    fn item(&mut self, item: &Item) {
        self.nodes.insert(item.id());
        // `visit` walks a test case's name and expression, but hoisting
        // seeds the synthetic fn under the case's own node id.
        if let ItemKind::Tests(tests) = item.kind() {
            self.nodes.extend(tests.cases.iter().map(|case| case.id));
        }
    }
    fn expr(&mut self, expr: &parse::Expr) {
        self.nodes.insert(expr.id());
    }
    fn pat(&mut self, pat: &Pat) {
        self.nodes.insert(pat.id());
    }
    fn ident(&mut self, ident: &Ident) {
        self.nodes.insert(ident.id);
    }
}

fn suffix_nodes(ast: &Ast, start: usize) -> rustc_hash::FxHashSet<NodeId> {
    let mut scan = NodeScan::default();
    visit::walk_stmts(&ast.stmts()[start..], &mut scan);
    scan.nodes
}

/// Per-program parser inputs and pre-body node-keyed hoist entries that a
/// frozen solver cannot carry across a fresh suffix parse. Everything here
/// is copied forward before the frozen post-foreign state replaces the
/// solver. The copy is small because only entries for current suffix nodes
/// move; foreign node entries are already stable in the frozen state.
pub(crate) struct CurrentSuffixOverlay {
    sources: crate::FxHashMap<shared::FileId, miette::NamedSource<std::sync::Arc<str>>>,
    ast_quantities: crate::FxHashMap<NodeId, shared::units::Dim>,
    exact_literals: rustc_hash::FxHashSet<NodeId>,
    region_blocks: crate::FxHashMap<NodeId, String>,
    ast_quantity_units: crate::FxHashMap<NodeId, String>,
    node_vids: Vec<(NodeId, shared::Vid)>,
    node_decs: Vec<(NodeId, crate::components::DecId)>,
    inout_params: Vec<NodeId>,
}

impl CurrentSuffixOverlay {
    fn capture(ast: &Ast, start: usize, solver: &Solver) -> Self {
        let nodes = suffix_nodes(ast, start);
        Self {
            sources: solver.sources.clone(),
            ast_quantities: solver.ast_quantities.clone(),
            exact_literals: solver.exact_literals.clone(),
            region_blocks: solver.region_blocks.clone(),
            ast_quantity_units: solver.ast_quantity_units.clone(),
            node_vids: solver
                .node_to_vid
                .iter()
                .filter(|(node, _)| nodes.contains(*node))
                .map(|(node, vid)| (*node, *vid))
                .collect(),
            node_decs: solver
                .node_decs
                .iter()
                .filter(|(node, _)| nodes.contains(*node))
                .map(|(node, dec)| (*node, *dec))
                .collect(),
            inout_params: solver
                .inout_params
                .iter()
                .copied()
                .filter(|node| nodes.contains(node))
                .collect(),
        }
    }

    pub(crate) fn apply(self, solver: &mut Solver) {
        solver.sources = self.sources;
        solver.ast_quantities = self.ast_quantities;
        solver.exact_literals = self.exact_literals;
        solver.region_blocks = self.region_blocks;
        solver.ast_quantity_units = self.ast_quantity_units;
        for (node, vid) in self.node_vids {
            solver.node_to_vid.insert(node, vid);
        }
        for (node, dec) in self.node_decs {
            solver.node_decs.insert(node, dec);
        }
        solver.inout_params.extend(self.inout_params);
    }
}

fn function_checkpoint_safe(f: &Function) -> bool {
    // TypeParamId is derived from the parameter's NodeId. A fresh suffix
    // parse therefore gives a generic own item a different rigid-param
    // identity even when its source is unchanged. Canonicalizing that id is
    // separate work; until then these items refuse rather than approximate.
    f.type_params.is_empty()
}

fn item_checkpoint_safe(item: &Item) -> bool {
    match item.kind() {
        ItemKind::Function(f) => function_checkpoint_safe(f),
        // A const can solve before the boundary snapshot and its computed-
        // const artifact carries expression identity into codegen. Refuse it
        // until those artifacts are overlaid rather than reused stale.
        ItemKind::Const(_) => false,
        ItemKind::Struct(s) => s.type_params.is_empty(),
        ItemKind::Enum(e) => e.type_params.is_empty(),
        ItemKind::Impl(i) => {
            i.generics.is_empty()
                && i.bounds.is_empty()
                && i.target_params.is_empty()
                && i.shape.is_none()
                && i.items.iter().all(item_checkpoint_safe)
        }
        // A pact declaration carries member signatures and law-generated
        // fns whose identities are not yet canonical across a fresh suffix
        // parse. Implementations of foreign pacts are the hot case and stay
        // covered; declaring a new own pact refuses for now.
        ItemKind::Pact(_) => false,
        ItemKind::Machine(_) => false,
        ItemKind::Refines(_) => false,
        ItemKind::TypeAlias(a) => a.type_params.is_empty(),
        ItemKind::Use(_) | ItemKind::Tests(_) | ItemKind::Poison(_) => true,
    }
}

fn own_items_checkpoint_safe(ast: &Ast, start: usize) -> bool {
    ast.stmts()[start..].iter().all(|stmt| match stmt.kind() {
        StmtKind::Item(item) => {
            item.location().file_id >= parse::LAW_FILE_BASE || item_checkpoint_safe(item)
        }
        _ => true,
    })
}

/// A checkpoint plan for one script-shaped concatenated ast.
pub(crate) struct ForeignCheckpoint {
    key: ForeignSolveKey,
    own_start: usize,
}

pub(crate) fn plan(ast: &Ast, solver: &Solver) -> Option<ForeignCheckpoint> {
    if !enabled() {
        return None;
    }
    if solver.data_resolver.is_some() {
        return refuse("data-resolver");
    }
    if solver.module_pages {
        return refuse("module-page");
    }
    let Some(library_fingerprint) = solver.library_fingerprint else {
        return refuse("unprepared-solver");
    };
    if ast.stmts().iter().any(|stmt| matches!(stmt.kind(), StmtKind::Module(_))) {
        return refuse("module-file");
    }
    let Some((mark, prefix_end)) = own_boundary(ast) else {
        return refuse("no-own-page-mark");
    };
    let stmts = ast.stmts();
    let Some(own_start) = stmts
        .iter()
        .position(|stmt| stmt.location().span.start >= mark)
    else {
        return refuse("no-own-statement");
    };
    if own_start == 0 || own_start >= stmts.len() {
        return refuse("empty-boundary-side");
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
            if matches!(word.as_str(), "unit" | "infix" | "macro") {
                lex_sensitive = true;
                break;
            }
            word.clear();
        }
    }
    if lex_sensitive {
        return refuse("suffix-lex-declaration");
    }
    let Some(foreign) = ast.source_text().get(..prefix_end).map(str::to_string) else {
        return refuse("foreign-slice");
    };
    if !own_items_checkpoint_safe(ast, own_start) {
        return refuse("own-item-identity");
    }
    let Some(own_items) = own_items_key(ast, own_start) else {
        return refuse("own-item-slice");
    };
    let first_node = stmts.first()?.id().index();
    let last_node = stmts[own_start - 1].id().index();
    Some(ForeignCheckpoint {
        key: ForeignSolveKey {
            library_fingerprint,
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
            cache.borrow_mut().entry(self.key.clone()).or_insert_with(|| solver.clone());
        if cache.borrow().len() > 4 {
            // Snapshots are large and their keys carry the foreign source
            // itself. A live session edits for hours; correctness never
            // depends on retention, so bound the store hard rather than
            // growing one solver per page/version. Clearing is crude but
            // keeps the hot LRU-like case: the current entry is reinserted
            // on the next compile of the same page.
            let key = self.key.clone();
            cache.borrow_mut().clear();
            cache
                .borrow_mut()
                .insert(key, solver.clone());
        }
        });
    }

    pub(crate) fn own_start(&self) -> usize {
        self.own_start
    }

    pub(crate) fn capture_overlay(&self, ast: &Ast, solver: &Solver) -> CurrentSuffixOverlay {
        CurrentSuffixOverlay::capture(ast, self.own_start, solver)
    }
}
