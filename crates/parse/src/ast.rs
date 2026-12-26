use std::sync::Arc;

use hashbrown::HashMap;
use miette::NamedSource;
use shared::{Located, Result, Span, units::Dim};

use crate::{
    Expr, Ident, Stmt, StmtKind, components::Pat, errors::AlreadyInsideModule, visit::Visitor,
    walk_stmts,
};

/// A collection of statements.
#[derive(Debug, Clone)]
pub struct Ast {
    name: String,
    /// `NamedSource` for the file this ast came from. Cloned into any diagnostics emitted
    /// from post-parse checks (e.g. [`Self::module_name`]) so they render with snippets.
    src: NamedSource<Arc<str>>,
    stmts: Vec<Stmt>,
    /// How many of `stmts` are the prelude's, which rides ahead of the
    /// file's own. Their spans index `prelude.mim`, not this file.
    prelude: usize,
    /// Doc comments without their slashes, keyed by where the token after each starts.
    docs: HashMap<usize, String>,
    /// Dimension of every unit-suffixed number literal (`25kW`), by node. The literal's value is
    /// already in coherent base units; this is what the dimension checker reads.
    quantities: HashMap<NodeId, Dim>,
    /// The unit text as written for each literal in `quantities` (`5ft` -> `"ft"`), kept so
    /// diagnostics can name the unit the user typed rather than its coherent form.
    quantity_units: HashMap<NodeId, String>,
    /// Number literals written with `#` (`#1.10`): exact decimals, a `dec`
    /// wherever they stand (r[impl lina.dec.exact-literal]).
    exact_literals: std::collections::HashSet<NodeId>,
    /// The axis a direction word put on an expression (`up 50.0px`), by the node the
    /// parser wrapped the operand in. The sign is already in the wrapper.
    directions: HashMap<NodeId, Dim>,
    /// Scoped arena blocks (`region r { ... }`), keyed by the block `Expr`'s `NodeId`.
    region_blocks: HashMap<NodeId, String>,
    /// Blood #4 explicit `move` and `match move` node markers.
    linear_meta: crate::linear::LinearMeta,
    /// Gleam #4 transparent pipeline `echo` sites.
    echo_meta: crate::gleam4::EchoMeta,
}
impl Ast {
    /// Creates a new Ast with the given statements.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new(
        name: String,
        src: NamedSource<Arc<str>>,
        stmts: Vec<Stmt>,
        prelude: usize,
        docs: HashMap<usize, String>,
        quantities: HashMap<NodeId, Dim>,
        quantity_units: HashMap<NodeId, String>,
        exact_literals: std::collections::HashSet<NodeId>,
        directions: HashMap<NodeId, Dim>,
        region_blocks: HashMap<NodeId, String>,
    ) -> Self {
        Self {
            name,
            src,
            stmts,
            prelude,
            docs,
            quantities,
            quantity_units,
            exact_literals,
            directions,
            region_blocks,
            linear_meta: crate::linear::LinearMeta::new(),
            echo_meta: crate::gleam4::EchoMeta::new(),
        }
    }

    pub(crate) fn with_linear_meta(mut self, linear_meta: crate::linear::LinearMeta) -> Self {
        self.linear_meta = linear_meta;
        self
    }

    pub(crate) fn with_echo_meta(mut self, echo_meta: crate::gleam4::EchoMeta) -> Self {
        self.echo_meta = echo_meta;
        self
    }

    /// Explicit `move` / `match move` markers recorded during parsing.
    // r[impl lina.blood4.consumption]
    pub fn linear_meta(&self) -> &crate::linear::LinearMeta {
        &self.linear_meta
    }

    /// Transparent pipeline `echo` sites recorded during parsing.
    // r[impl lina.gleam4.pipeline-echo]
    // r[impl lina.gleam4.deny-echo]
    pub fn echo_meta(&self) -> &crate::gleam4::EchoMeta {
        &self.echo_meta
    }

    /// Scoped region blocks (`region r { ... }`) declared in this file.
    pub fn region_blocks(&self) -> impl Iterator<Item = (NodeId, &str)> + '_ {
        self.region_blocks.iter().map(|(id, name)| (*id, name.as_str()))
    }

    /// The number literals written with `#` (`#1.10`), which are `dec`.
    pub fn exact_literals(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.exact_literals.iter().copied()
    }

    /// The axis a direction word tagged the expression `id` with, if one did.
    pub fn direction(&self, id: NodeId) -> Option<Dim> {
        self.directions.get(&id).copied()
    }

    /// The dimension of the unit-suffixed literal `id`, when it is one.
    pub fn quantity(&self, id: NodeId) -> Option<Dim> {
        self.quantities.get(&id).copied()
    }

    /// Every `(node, dim)` pair in `quantities` -- the solver merges these per file so
    /// `table { kwh\n 5kWh }` columns can carry their unit into the schema.
    pub fn quantities(&self) -> impl Iterator<Item = (NodeId, Dim)> + '_ {
        self.quantities.iter().map(|(id, dim)| (*id, *dim))
    }

    /// The unit text as written for the quantity literal `id` (`5ft` -> `"ft"`), if it is one.
    pub fn quantity_unit(&self, id: NodeId) -> Option<&str> {
        self.quantity_units.get(&id).map(String::as_str)
    }

    /// Every `(node, unit-text)` pair in `quantity_units`, for the solver merge.
    pub fn quantity_units(&self) -> impl Iterator<Item = (NodeId, &str)> + '_ {
        self.quantity_units.iter().map(|(id, u)| (*id, u.as_str()))
    }

    /// Clone this file's AST metadata with a replacement statement list
    /// (preserving `src`, `name`, spans, and per-node tables).
    pub fn with_stmts(&self, stmts: Vec<Stmt>, prelude: usize) -> Self {
        Self {
            name: self.name.clone(),
            src: self.src.clone(),
            stmts,
            prelude: prelude.min(self.stmts.len()),
            docs: self.docs.clone(),
            quantities: self.quantities.clone(),
            quantity_units: self.quantity_units.clone(),
            exact_literals: self.exact_literals.clone(),
            directions: self.directions.clone(),
            region_blocks: self.region_blocks.clone(),
            linear_meta: self.linear_meta.clone(),
            echo_meta: self.echo_meta.clone(),
        }
    }

    /// Two parses of adjacent slices of one source, joined back into the
    /// file's AST. The pieces must already carry whole-source byte spans;
    /// metadata keyed by node or byte offset simply unions.
    pub(crate) fn concatenate(
        name: String,
        src: NamedSource<Arc<str>>,
        left: Ast,
        right: Ast,
    ) -> Self {
        let mut stmts = left.stmts;
        stmts.extend(right.stmts);
        let mut docs = left.docs;
        docs.extend(right.docs);
        let mut quantities = left.quantities;
        quantities.extend(right.quantities);
        let mut quantity_units = left.quantity_units;
        quantity_units.extend(right.quantity_units);
        let mut exact_literals = left.exact_literals;
        exact_literals.extend(right.exact_literals);
        let mut directions = left.directions;
        directions.extend(right.directions);
        let mut region_blocks = left.region_blocks;
        region_blocks.extend(right.region_blocks);
        let mut linear_meta = left.linear_meta;
        linear_meta.extend(right.linear_meta);
        let mut echo_meta = left.echo_meta;
        echo_meta.extend(right.echo_meta);
        Self {
            name,
            src,
            stmts,
            prelude: 0,
            docs,
            quantities,
            quantity_units,
            exact_literals,
            directions,
            region_blocks,
            linear_meta,
            echo_meta,
        }
    }

    /// Put the prelude statements this file reaches ahead of its own,
    /// exactly as a whole-file parse does after gathering statements.
    pub(crate) fn ride_prelude(&mut self, kept: Vec<Stmt>) {
        self.prelude = kept.len();
        self.stmts.splice(0..0, kept);
    }

    /// Merge node-level metadata produced when parsing a deferred body slice
    /// on demand into this file's `Ast`.
    pub fn merge_body_meta(
        &mut self,
        quantities: HashMap<NodeId, Dim>,
        quantity_units: HashMap<NodeId, String>,
        exact_literals: std::collections::HashSet<NodeId>,
        directions: HashMap<NodeId, Dim>,
        region_blocks: HashMap<NodeId, String>,
        linear_meta: crate::linear::LinearMeta,
        echo_meta: crate::gleam4::EchoMeta,
    ) {
        self.quantities.extend(quantities);
        self.quantity_units.extend(quantity_units);
        self.exact_literals.extend(exact_literals);
        self.directions.extend(directions);
        self.region_blocks.extend(region_blocks);
        self.linear_meta.extend(linear_meta);
        self.echo_meta.extend(echo_meta);
    }

    /// Consumes the Ast into its inner collection of statements.
    pub fn unpack(self) -> Vec<Stmt> {
        self.stmts
    }

    /// Get a reference to the ast's statements, the prelude's first.
    pub fn stmts(&self) -> &[Stmt] {
        self.stmts.as_ref()
    }

    /// The file's own statements, past the prelude that rides ahead of
    /// them. Use this to slice the file's source by a statement's span:
    /// a prelude statement's span indexes `prelude.mim`, and slicing the
    /// file with it panics or reads the wrong text.
    pub fn own_stmts(&self) -> &[Stmt] {
        &self.stmts[self.prelude.min(self.stmts.len())..]
    }

    /// Get a mutable reference to the ast's statements.
    pub fn stmts_mut(&mut self) -> &mut Vec<Stmt> {
        &mut self.stmts
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub(crate) fn src(&self) -> NamedSource<Arc<str>> {
        self.src.clone()
    }

    /// The exact source text this AST parsed, including any import slicing
    /// blanks the host applied before parsing. Solver checkpoints key on
    /// these bytes rather than a file name or generation counter.
    pub fn source_text(&self) -> &str {
        self.src.inner()
    }

    /// Appends `other`'s statements, and the unit literals they carry, to
    /// this file: generated code (`expand_laws`) that should resolve names as
    /// this file does while its locations point at its own source.
    pub(crate) fn absorb(&mut self, other: Ast) {
        self.stmts.extend(other.stmts);
        self.quantities.extend(other.quantities);
        self.quantity_units.extend(other.quantity_units);
    }

    /// The innermost node whose span covers `offset` (a byte offset into the source), with that
    /// span. Idents count as nodes, so a name wins over the expr or pat it sits in.
    pub fn node_at(&self, offset: usize) -> Option<(NodeId, Span)> {
        struct Innermost {
            offset: usize,
            found: Option<(NodeId, Span)>,
        }
        impl Innermost {
            fn consider(&mut self, id: NodeId, span: Span) {
                let covers = span.start <= self.offset && self.offset < span.end;
                let tighter = self
                    .found
                    .is_none_or(|(_, found)| span.len() <= found.len());
                if covers && tighter {
                    self.found = Some((id, span));
                }
            }
        }
        impl Visitor for Innermost {
            fn expr(&mut self, expr: &Expr) {
                self.consider(expr.id(), expr.span());
            }

            fn pat(&mut self, pat: &Pat) {
                self.consider(pat.id(), pat.span());
            }

            fn ident(&mut self, ident: &Ident) {
                self.consider(ident.id, ident.span());
            }
        }

        let mut innermost = Innermost {
            offset,
            found: None,
        };
        walk_stmts(&self.stmts, &mut innermost);
        innermost.found
    }

    /// The doc comment above the token starting at `position` (a byte offset into the source),
    /// without its slashes. An item's doc is at the start of its span.
    pub fn docs_for(&self, position: usize) -> Option<&str> {
        self.docs.get(&position).map(String::as_str)
    }

    /// The `//# page: name` boundaries of a spliced source
    /// (`lex::PAGE_MARK`), as `(byte start, page name)` in source order.
    /// The own page's marks carry an empty name; a source without marks
    /// yields the one implicit `(0, "")` entry covering the whole file —
    /// every statement has a page either way. The same line scan
    /// `lex::shadow_table` makes, so the regions agree with per-page
    /// lexing.
    pub fn page_marks(&self) -> Vec<(usize, &str)> {
        let src: &str = self.src.inner();
        let mut marks = vec![(0, "")];
        let mut at = 0;
        let mut in_island = false;
        for line in src.split_inclusive('\n') {
            // a `//# page:` inside a prose island is island text, not a mark
            if !crate::lex::line_in_island(line, &mut in_island)
                && let Some(name) = line.strip_prefix(crate::lex::PAGE_MARK)
            {
                marks.push((at, name.trim_end()));
            }
            at += line.len();
        }
        marks
    }

    /// The module page regions of a spliced source, cut out: a named
    /// `//# page:` region whose first own statement is `module k;` (the
    /// splice writes one at the start of a kit's first line for
    /// `use "kit" as k;`). `None` when the file has none. Otherwise the
    /// file's statements as asts in source order: each module region alone
    /// (so `module_name` answers `k` for it), and the runs between them as
    /// plain asts, the first keeping the prelude. Every piece shares this
    /// file's source, id and node ids, so spans, diagnostics and the
    /// solver's node-keyed answers stay as they were.
    // r[impl lina.use.page.as]
    pub fn split_module_pages(&self) -> Option<Vec<Ast>> {
        let src: &str = self.src.inner();
        if !src.contains(crate::lex::PAGE_MARK) || !src.contains("module") {
            return None;
        }
        let marks = self.page_marks();
        let own = self.own_stmts();
        let region = |s: &Stmt| {
            marks
                .partition_point(|(m, _)| *m <= s.span().start())
                .saturating_sub(1)
        };
        let mut seen = std::collections::HashSet::new();
        let mut modules = std::collections::HashSet::new();
        for s in own {
            let r = region(s);
            if seen.insert(r) && matches!(s.kind(), StmtKind::Module(_)) && !marks[r].1.is_empty() {
                modules.insert(r);
            }
        }
        if modules.is_empty() {
            return None;
        }
        let mut out = Vec::new();
        let mut cur: Vec<Stmt> = self.stmts[..self.prelude.min(self.stmts.len())].to_vec();
        let mut cur_prelude = cur.len();
        let mut cur_module: Option<usize> = None;
        for s in own {
            let r = region(s);
            let want = modules.contains(&r).then_some(r);
            if want != cur_module {
                if !cur.is_empty() {
                    out.push(self.piece(std::mem::take(&mut cur), cur_prelude));
                }
                cur_prelude = 0;
                cur_module = want;
            }
            cur.push(s.clone());
        }
        if !cur.is_empty() {
            out.push(self.piece(cur, cur_prelude));
        }
        Some(out)
    }

    /// This file with only `stmts` (the first `prelude` of them the
    /// prelude's), for [`Self::split_module_pages`].
    fn piece(&self, stmts: Vec<Stmt>, prelude: usize) -> Ast {
        Ast {
            name: self.name.clone(),
            src: self.src.clone(),
            stmts,
            prelude,
            docs: self.docs.clone(),
            quantities: self.quantities.clone(),
            quantity_units: self.quantity_units.clone(),
            exact_literals: self.exact_literals.clone(),
            directions: self.directions.clone(),
            region_blocks: self.region_blocks.clone(),
            linear_meta: self.linear_meta.clone(),
            echo_meta: self.echo_meta.clone(),
        }
    }

    pub fn module_name(&self) -> Result<Option<String>> {
        // the prelude rides ahead of the file — a `module` decl is legal
        // first among the file's own statements, not first overall.
        let prelude = self.prelude;
        let module_name = self.stmts.get(prelude).and_then(|stmt| match stmt.kind() {
            StmtKind::Module(module) => Some(if module.name.lexeme == "@" {
                self.name.clone()
            } else {
                module.name.lexeme.clone()
            }),
            _ => None,
        });

        for stmt in self.stmts.iter().skip(prelude + usize::from(module_name.is_some())) {
            if let StmtKind::Module(module) = stmt.kind() {
                Err(AlreadyInsideModule {
                    src: self.src.clone(),
                    at: module.name.location.into(),
                })?
            }
        }

        Ok(module_name)
    }
}

/// A container for both expressions and statements.
///
/// NodeId now includes patterns, which aren't nodes in the sense that these are so...
/// yknow, that's bad
#[derive(Debug, Clone, PartialEq)]
pub enum Node {
    /// Contains a [Stmt].
    Stmt(Stmt),
    /// Contains an [Expr].
    Expr(Expr),
}

#[derive(Debug, Hash, PartialEq, Eq, Clone, Copy, Default)]
pub struct NodeId(u64);
impl NodeId {
    fn counter() -> &'static std::sync::atomic::AtomicU64 {
        use std::sync::atomic::AtomicU64;
        static COUNTER: AtomicU64 = AtomicU64::new(1);
        &COUNTER
    }

    pub fn new() -> Self {
        use std::sync::atomic::Ordering;
        Self(Self::counter().fetch_add(1, Ordering::Relaxed))
    }

    /// Reconstruct a node id loaded from a verified build-time image.
    pub fn from_raw(raw: u64) -> Self {
        Self(raw)
    }

    /// Ensure all future [`NodeId::new`] calls return ids strictly greater than `max_id`.
    pub fn advance_above(max_id: u64) {
        use std::sync::atomic::Ordering;
        let next = max_id.saturating_add(1);
        Self::counter().fetch_max(next, Ordering::Relaxed);
    }

    /// The counter value this node was minted with. Stable across solver phases for the same
    /// ast node, so the checker derives ids from it (e.g. `ParamId` for `<T>` type params).
    pub fn index(self) -> u64 {
        self.0
    }
}

#[cfg(test)]
mod own_stmts_tests {
    use crate::{lex::Lexer, parser::Parser};
    use shared::Located;

    // The prelude rides ahead of every file, and its spans index
    // prelude.mim. `own_stmts` is the file's statements alone, so each
    // span slices the file's own source.
    #[test]
    fn own_stmts_are_the_files_and_their_spans_slice_it() {
        let src = "let a = quot_rem(7, 2);\nfn f(b: int) -> int { b }\n";
        let (ast, errors) = Parser::new(Lexer::new(src, 0, "t".into())).into_ast();
        assert!(errors.is_empty(), "{errors:?}");
        assert!(ast.stmts().len() > ast.own_stmts().len(), "the prelude rides ahead");
        let texts: Vec<&str> = ast
            .own_stmts()
            .iter()
            .map(|s| {
                let sp = s.location().span;
                src[sp.start()..sp.end()].trim()
            })
            .collect();
        assert_eq!(texts, ["let a = quot_rem(7, 2)", "fn f(b: int) -> int { b }"]);
    }

    fn prelude_names(src: &str) -> Vec<String> {
        let (ast, errors) = Parser::new(Lexer::new(src, 0, "t".into())).into_ast();
        assert!(errors.is_empty(), "{errors:?}");
        let n = ast.stmts().len() - ast.own_stmts().len();
        ast.stmts()[..n]
            .iter()
            .map(|s| match s.kind() {
                crate::StmtKind::Item(i) => match i.kind() {
                    crate::ItemKind::Function(f) => f.name.lexeme.clone(),
                    _ => panic!(),
                },
                _ => panic!(),
            })
            .collect()
    }

    // r[verify lina.prelude.shake]
    #[test]
    fn the_prelude_rides_only_as_far_as_the_file_reaches() {
        // no prelude name, no prelude (and `÷` is direct integer division, no prelude needed)
        assert!(prelude_names("let a = 1;").is_empty());
        assert!(prelude_names("let q = 7 ÷ 2;").is_empty());
        // `∘` reaches `__op_compose` (the reserved name, L10)
        assert_eq!(prelude_names("let h = f ∘ g;"), ["__op_compose"]);
        // a name reaches its item wherever it stands: a call, an f-string
        // hole, a method name, a shadowing fn of the same name
        assert_eq!(prelude_names("let q = quot_rem(7, 2);"), ["quot_rem"]);
        assert_eq!(prelude_names("let s = f\"{quot_rem(7, 2)}\";"), ["quot_rem"]);
        assert_eq!(prelude_names("fn compose(a: int) -> int { a }"), ["compose"]);
        // both, in prelude order
        assert_eq!(prelude_names("let h = f ∘ g;\nlet q = quot_rem(7, 2);"), ["quot_rem", "__op_compose"]);
    }
}
