//! Frozen foreign-prefix solve checkpoints.
//!
//! A browser splice is ordered: std, the page's `use` includes, the first
//! unnamed `//# page:` mark, then the page's editable suffix. The foreign
//! prefix is byte-stable across ordinary own-card edits. Solving it is the
//! same work on every compile, so this module memoizes the solver state
//! immediately after the last foreign statement and resumes there.
//!
//! The key hashes each `//# page: <kit>` region by content and hashes only
//! the hoisted interface (signatures, excluding `fn` and `impl` method bodies)
//! of items declared after the boundary, alongside the foreign prefix's
//! `NodeId` endpoints (which stay identical whenever `parse` hits its prefix
//! or per-region AST cache).

use std::cell::{Cell, RefCell};

use parse::{
    Ast, Function, Ident, Item, ItemKind, NodeId, Stmt, StmtKind,
    components::Pat,
    visit::{self, Visitor},
};
use shared::{AdtId, Located, ParamId, Vid};

use crate::Solver;

#[derive(Clone, PartialEq, Eq, Hash)]
struct ForeignSolveKey {
    library_fingerprint: u64,
    foreign_regions: Vec<(String, [u8; 16])>,
    foreign_len: usize,
    own_interface_hash: [u8; 16],
    atoms_sig: [u8; 16],
    first_node: u64,
    last_node: u64,
    foreign_stmts: usize,
}

thread_local! {
    static FOREIGN_SOLVE_CACHE: RefCell<rustc_hash::FxHashMap<ForeignSolveKey, Solver>> =
        RefCell::new(rustc_hash::FxHashMap::default());
    static FOREIGN_SOLVE_STATS: Cell<(u64, u64)> = const { Cell::new((0, 0)) };
}

/// `(hits, misses)` recorded by `FOREIGN_SOLVE_CACHE` on this thread.
#[allow(dead_code)]
pub(crate) fn stats() -> (u64, u64) {
    FOREIGN_SOLVE_STATS.get()
}

fn hash_bytes_128(bytes: &[u8]) -> [u8; 16] {
    let mut h1: u64 = 0xcbf29ce484222325;
    let mut h2: u64 = 0x84222325cbf29ce4;
    for &b in bytes {
        h1 ^= b as u64;
        h1 = h1.wrapping_mul(0x100000001b3);
        h2 ^= (b as u64).wrapping_add(0x9e);
        h2 = h2.wrapping_mul(0x100000001b3).rotate_left(7);
    }
    let len = bytes.len() as u64;
    h1 ^= len;
    h1 = h1.wrapping_mul(0x100000001b3);
    h2 ^= len.rotate_left(13);
    h2 = h2.wrapping_mul(0x100000001b3);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&h1.to_le_bytes());
    out[8..].copy_from_slice(&h2.to_le_bytes());
    out
}

fn foreign_region_hashes(prefix: &str) -> Vec<(String, [u8; 16])> {
    let mut out = Vec::new();
    let mut cur_name = String::new();
    let mut cur_start = 0usize;
    let mut at = 0usize;
    let mut in_island = false;
    for line in prefix.split_inclusive('\n') {
        if !parse::lex::line_in_island(line, &mut in_island)
            && let Some(name) = line.strip_prefix(parse::lex::PAGE_MARK)
        {
            if at > cur_start {
                out.push((cur_name.clone(), hash_bytes_128(&prefix.as_bytes()[cur_start..at])));
            }
            cur_name = name.trim().to_string();
            cur_start = at;
        }
        at += line.len();
    }
    if at > cur_start {
        out.push((cur_name, hash_bytes_128(&prefix.as_bytes()[cur_start..at])));
    }
    out
}

fn atoms_prescan_sig(solver: &Solver) -> [u8; 16] {
    let mut names: Vec<(&str, usize)> = solver
        .atoms
        .shapes
        .iter()
        .map(|(name, (shape, _, _))| {
            let tag = match shape {
                crate::atoms::Shape::Unit => 0usize,
                crate::atoms::Shape::Tuple(n) => 1 + *n,
                crate::atoms::Shape::Struct(fs) => 10_000 + fs.len(),
            };
            (name.as_str(), tag)
        })
        .collect();
    names.sort_unstable();
    let mut buf = Vec::with_capacity(names.len() * 12);
    buf.push(u8::from(solver.atoms.adt.is_some()));
    for (name, tag) in names {
        buf.extend_from_slice(name.as_bytes());
        buf.push(0);
        buf.extend_from_slice(&(tag as u64).to_le_bytes());
    }
    hash_bytes_128(&buf)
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

fn fn_has_explicit_sig(f: &Function, allow_receiver: bool) -> bool {
    f.return_type.is_some()
        && f.wheres.is_empty()
        && f.ensures.is_empty()
        && f.parameters.iter().enumerate().all(|(idx, p)| {
            p.annotation.is_some()
                || (allow_receiver
                    && idx == 0
                    && p.left.as_ident().is_some_and(|i| i.is_receiver()))
        })
}

/// Signature-only interface key for items declared after the own boundary.
/// Excludes `fn` and `impl` method bodies whenever parameter and return types
/// are explicitly written, so editing a literal inside `impl ui::Face for Tip
/// { fn view(self) -> ui::View<Tip> { ... } }` hits `FOREIGN_SOLVE_CACHE`.
fn own_items_interface_key(ast: &Ast, start: usize) -> Option<String> {
    let src = ast.source_text();
    let mut key = String::new();
    for stmt in &ast.stmts()[start..] {
        let StmtKind::Item(item) = stmt.kind() else {
            continue;
        };
        if item.location().file_id >= parse::LAW_FILE_BASE {
            continue;
        }
        let span = item.location().span;
        match item.kind() {
            ItemKind::Tests(_) => {
                // Checks and `@tests` blocks do not affect foreign items.
                continue;
            }
            ItemKind::Function(f) => {
                key.push_str("\u{1f}fn\u{1e}");
                if fn_has_explicit_sig(f, false) {
                    let body_start = f.body.location().span.start;
                    key.push_str(src.get(span.start..body_start)?);
                } else {
                    key.push_str(src.get(span.start..span.end)?);
                }
            }
            ItemKind::Impl(imp) => {
                key.push_str("\u{1f}impl\u{1e}");
                let header_end = imp
                    .items
                    .first()
                    .map(|m| m.location().span.start)
                    .unwrap_or(span.end);
                key.push_str(src.get(span.start..header_end)?);
                for member in &imp.items {
                    let mspan = member.location().span;
                    match member.kind() {
                        ItemKind::Function(f) => {
                            key.push_str("\u{1f}mfn\u{1e}");
                            if fn_has_explicit_sig(f, true) {
                                let body_start = f.body.location().span.start;
                                key.push_str(src.get(mspan.start..body_start)?);
                            } else {
                                key.push_str(src.get(mspan.start..mspan.end)?);
                            }
                        }
                        _ => {
                            key.push_str("\u{1f}mitem\u{1e}");
                            key.push_str(src.get(mspan.start..mspan.end)?);
                        }
                    }
                }
            }
            _ => {
                key.push_str("\u{1f}item\u{1e}");
                key.push_str(src.get(span.start..span.end)?);
            }
        }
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

fn suffix_has_const_or_generics(ast: &Ast, start: usize) -> (bool, bool) {
    let mut has_const = false;
    let mut has_generics = false;
    for stmt in &ast.stmts()[start..] {
        let StmtKind::Item(item) = stmt.kind() else {
            continue;
        };
        if item.location().file_id >= parse::LAW_FILE_BASE {
            continue;
        }
        match item.kind() {
            ItemKind::Const(_) => has_const = true,
            ItemKind::Function(f) if !f.type_params.is_empty() => has_generics = true,
            ItemKind::Struct(s) if !s.type_params.is_empty() => has_generics = true,
            ItemKind::Enum(e) if !e.type_params.is_empty() => has_generics = true,
            ItemKind::TypeAlias(a) if !a.type_params.is_empty() => has_generics = true,
            ItemKind::Impl(i) => {
                if !i.generics.is_empty()
                    || !i.bounds.is_empty()
                    || !i.target_params.is_empty()
                    || i.shape.is_some()
                {
                    has_generics = true;
                }
                for m in &i.items {
                    match m.kind() {
                        ItemKind::Const(_) => has_const = true,
                        ItemKind::Function(f) if !f.type_params.is_empty() => has_generics = true,
                        _ => {}
                    }
                }
            }
            _ => {}
        }
    }
    (has_const, has_generics)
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
    node_vids: Vec<(NodeId, Vid)>,
    node_decs: Vec<(NodeId, crate::components::DecId)>,
    inout_params: Vec<NodeId>,
    rewrites: Vec<(NodeId, parse::Expr)>,
    const_items: Vec<(crate::components::DecId, crate::ConstItem)>,
    generic_node_tys: Vec<(NodeId, crate::components::Ty)>,
    generic_dec_vids: Vec<(crate::components::DecId, Vid)>,
    generic_adts: Vec<(AdtId, crate::components::Adt)>,
    param_bounds: Option<crate::FxHashMap<ParamId, Vec<shared::PactId>>>,
    param_arities: Option<crate::FxHashMap<ParamId, usize>>,
    impl_param_of: Option<crate::FxHashMap<ParamId, (AdtId, usize, ParamId)>>,
    impl_generic_params: Option<crate::FxHashSet<ParamId>>,
    member_params: Option<crate::FxHashSet<ParamId>>,
    bound_assoc: Option<crate::FxHashMap<(ParamId, shared::PactId), Vec<(String, crate::components::Ty)>>>,
}

impl CurrentSuffixOverlay {
    fn capture(ast: &Ast, start: usize, solver: &Solver) -> Self {
        let nodes = suffix_nodes(ast, start);
        let (has_const, has_generics) = suffix_has_const_or_generics(ast, start);
        let node_vids: Vec<(NodeId, Vid)> = solver
            .node_to_vid
            .iter()
            .filter(|(node, _)| nodes.contains(*node))
            .map(|(node, vid)| (*node, *vid))
            .collect();
        let node_decs: Vec<(NodeId, crate::components::DecId)> = solver
            .node_decs
            .iter()
            .filter(|(node, _)| nodes.contains(*node))
            .map(|(node, dec)| (*node, *dec))
            .collect();
        let rewrites = if has_const {
            solver
                .rewrites
                .iter()
                .filter(|(node, _)| nodes.contains(*node))
                .map(|(node, expr)| (*node, expr.clone()))
                .collect()
        } else {
            Vec::new()
        };
        let const_items = if has_const {
            let suffix_decs: rustc_hash::FxHashSet<_> =
                node_decs.iter().map(|(_, d)| *d).collect();
            solver
                .const_items
                .iter()
                .filter(|(dec, _)| suffix_decs.contains(*dec))
                .map(|(dec, item)| (*dec, item.clone()))
                .collect()
        } else {
            Vec::new()
        };
        let (
            generic_node_tys,
            generic_dec_vids,
            generic_adts,
            param_bounds,
            param_arities,
            impl_param_of,
            impl_generic_params,
            member_params,
            bound_assoc,
        ) = if has_generics {
            let mut g_node_tys = Vec::new();
            for &(node, vid) in &node_vids {
                if let Some(ty) = solver.sub(vid) {
                    g_node_tys.push((node, ty.clone()));
                }
            }
            let suffix_decs: rustc_hash::FxHashSet<_> =
                node_decs.iter().map(|(_, d)| *d).collect();
            let mut g_dec_vids = Vec::new();
            for &dec_id in &suffix_decs {
                if let Some(dec) = solver.decs.get(dec_id) {
                    g_dec_vids.push((dec_id, dec.vid));
                }
            }
            let mut g_adts = Vec::new();
            for stmt in &ast.stmts()[start..] {
                let StmtKind::Item(item) = stmt.kind() else {
                    continue;
                };
                if matches!(item.kind(), ItemKind::Struct(_) | ItemKind::Enum(_))
                    && let Some(crate::components::Ty::Adt(aid, _)) = solver
                        .node_to_vid
                        .get(&item.id())
                        .and_then(|v| solver.sub(*v))
                {
                    g_adts.push((*aid, solver.adts[*aid].clone()));
                }
            }
            (
                g_node_tys,
                g_dec_vids,
                g_adts,
                Some(solver.param_bounds.clone()),
                Some(solver.param_arities.clone()),
                Some(solver.impl_param_of.clone()),
                Some(solver.impl_generic_params.clone()),
                Some(solver.member_params.clone()),
                Some(solver.bound_assoc.clone()),
            )
        } else {
            (Vec::new(), Vec::new(), Vec::new(), None, None, None, None, None, None)
        };
        Self {
            sources: solver.sources.clone(),
            ast_quantities: solver.ast_quantities.clone(),
            exact_literals: solver.exact_literals.clone(),
            region_blocks: solver.region_blocks.clone(),
            ast_quantity_units: solver.ast_quantity_units.clone(),
            node_vids,
            node_decs,
            inout_params: solver
                .inout_params
                .iter()
                .copied()
                .filter(|node| nodes.contains(node))
                .collect(),
            rewrites,
            const_items,
            generic_node_tys,
            generic_dec_vids,
            generic_adts,
            param_bounds,
            param_arities,
            impl_param_of,
            impl_generic_params,
            member_params,
            bound_assoc,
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
        for (node, expr) in self.rewrites {
            solver.rewrites.insert(node, expr);
        }
        for (dec, item) in self.const_items {
            solver.const_items.insert(dec, item);
        }
        if let Some(pb) = self.param_bounds {
            solver.param_bounds.extend(pb);
        }
        if let Some(pa) = self.param_arities {
            solver.param_arities.extend(pa);
        }
        if let Some(ip) = self.impl_param_of {
            solver.impl_param_of.extend(ip);
        }
        if let Some(ig) = self.impl_generic_params {
            solver.impl_generic_params.extend(ig);
        }
        if let Some(mp) = self.member_params {
            solver.member_params.extend(mp);
        }
        if let Some(ba) = self.bound_assoc {
            solver.bound_assoc.extend(ba);
        }
        for (aid, adt) in self.generic_adts {
            solver.adts[aid] = adt;
        }
        if !self.generic_node_tys.is_empty() {
            let mut old_to_new_vid = crate::FxHashMap::default();
            for (node, ty) in self.generic_node_tys {
                let old_vid = solver.node_to_vid.get(&node).copied();
                let fresh = solver.vid();
                let _ = solver.register_sub(fresh, ty);
                solver.node_to_vid.insert(node, fresh);
                if let Some(ov) = old_vid {
                    old_to_new_vid.insert(ov, fresh);
                }
            }
            for (dec_id, old_vid) in self.generic_dec_vids {
                if let Some(dec) = solver.decs.get_mut(dec_id)
                    && let Some(&fresh) = old_to_new_vid.get(&old_vid)
                {
                    dec.vid = fresh;
                }
            }
        }
    }
}

fn item_checkpoint_safe(item: &Item) -> bool {
    match item.kind() {
        ItemKind::Function(_) => true,
        // Typed consts are safe: their full text is hashed into
        // `own_interface_hash` and their current suffix `const_items` and
        // `rewrites` are overlaid across the fresh suffix parse.
        ItemKind::Const(c) => c.annotation.is_some(),
        ItemKind::Struct(_) | ItemKind::Enum(_) | ItemKind::TypeAlias(_) => true,
        ItemKind::Impl(i) => i.items.iter().all(item_checkpoint_safe),
        ItemKind::Pact(_) => false,
        ItemKind::Machine(_) => false,
        ItemKind::Refines(_) => false,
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
    let Some(foreign_slice) = ast.source_text().get(..prefix_end) else {
        return refuse("foreign-slice");
    };
    if !own_items_checkpoint_safe(ast, own_start) {
        return refuse("own-item-identity");
    }
    let Some(own_interface) = own_items_interface_key(ast, own_start) else {
        return refuse("own-item-slice");
    };
    let first_node = stmts.first()?.id().index();
    let last_node = stmts[own_start - 1].id().index();
    Some(ForeignCheckpoint {
        key: ForeignSolveKey {
            library_fingerprint,
            foreign_regions: foreign_region_hashes(foreign_slice),
            foreign_len: foreign_slice.len(),
            own_interface_hash: hash_bytes_128(own_interface.as_bytes()),
            atoms_sig: atoms_prescan_sig(solver),
            first_node,
            last_node,
            foreign_stmts: own_start,
        },
        own_start,
    })
}

impl ForeignCheckpoint {
    /// The cached post-foreign solver, cloned so the cache itself remains
    /// immutable.
    pub(crate) fn restore(&self) -> Option<Solver> {
        let hit = FOREIGN_SOLVE_CACHE.with(|cache| cache.borrow().get(&self.key).cloned());
        let (hits, misses) = FOREIGN_SOLVE_STATS.get();
        if hit.is_some() {
            FOREIGN_SOLVE_STATS.set((hits + 1, misses));
        } else {
            FOREIGN_SOLVE_STATS.set((hits, misses + 1));
        }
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
        let mut snap = solver.clone();
        if !snap.std_substitutions_dirty() {
            snap.freeze_checkpoint();
        }
        FOREIGN_SOLVE_CACHE.with(|cache| {
            cache.borrow_mut().entry(self.key.clone()).or_insert_with(|| snap.clone());
            if cache.borrow().len() > 8 {
                let key = self.key.clone();
                cache.borrow_mut().clear();
                cache.borrow_mut().insert(key, snap);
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

#[cfg(test)]
mod tests {
    use super::*;

    fn make_kit(extra: &str) -> String {
        let mut s = String::from("//# page: form_data_kit\n");
        s.push_str("/// fields!(Book) in a doc comment must not disable caching.\n");
        for i in 0..45 {
            s.push_str(&format!("fn kit_fn_{i}(x: int) -> int {{ x + {i} }}\n"));
        }
        s.push_str(extra);
        s
    }

    #[test]
    fn impl_method_body_literal_edit_hits_foreign_solve_cache() {
        let kit = make_kit("pact Face { fn view(self) -> int }\n");
        let suffix1 = "//# page: \n\
            const STEP: int = 8\n\
            struct Tip { x: int }\n\
            impl Face for Tip {\n\
                fn view(self) -> int { kit_fn_0(208) + self.x + STEP }\n\
            }\n\
            fn id_generic<T>(v: T) -> T { v }\n\
            let t = Tip { x = id_generic(1) }\n\
            let out = t.view()\n";
        let suffix2 = suffix1.replace("208", "216");
        let src1 = format!("{kit}{suffix1}");
        let src2 = format!("{kit}{suffix2}");
        let lib = api::Library::new();
        let loaded1 = crate::load_files([("page", src1.as_str())], &lib);
        assert!(loaded1.errors.is_empty(), "{:?}", loaded1.errors);
        let (hits_before, _) = stats();
        let loaded2 = crate::load_files([("<compile>", src2.as_str())], &lib);
        assert!(loaded2.errors.is_empty(), "{:?}", loaded2.errors);
        let (hits_after, _) = stats();
        assert!(
            hits_after > hits_before,
            "mutating literal 208 -> 216 inside impl Face for Tip::view must hit FOREIGN_SOLVE_CACHE ({hits_before} -> {hits_after})"
        );
    }
}
