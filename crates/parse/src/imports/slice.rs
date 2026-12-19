//! What `use "page"` brings into a page: the used page's definitions,
//! not its examples, its checks or its other top-level code.
//!
//! A splice puts each included page's text under a `//# page: name`
//! mark, and the importing page's own text under unnamed marks. A page
//! that an `embed "page";` line names comes whole: its region counts as
//! the importer's own code. [`slice`] reads the text and blanks the
//! top-level statements of the used pages that the importer does not
//! get:
//!
//! - **Definitions stay**: `fn`, `struct`, `enum`, `pact`, `impl`,
//!   `const`, `use`, `module`, `unit`, `needs`.
//! - **A `let` stays when something kept reads a name it binds**: the
//!   importer's own code, a definition's body (any definition, used or
//!   not, because each one must still compile), or another kept `let`.
//! - **A statement that writes a kept name stays**: `set_ink(…)` at the
//!   top of florilegium-kit assigns the globals that its `fn`s read. A
//!   write is an assignment, a method call whose value is discarded
//!   (`xs.push(1)`), a `&x` argument, or an argument in an `inout`
//!   parameter's place, directly or inside a called top-level `fn`.
//! - **Everything else goes**: checks, unreached `let`s, bare example
//!   expressions, draws and prints. So does code that waits for the
//!   importer, a statement that reads a name only the importer's side
//!   defines: an import never runs top-level code in the importer
//!   (`use.defs.effects`). hw2-run's exam loop reads the submission's
//!   `SList`, so a submission embeds it. [`waiting`] lists such
//!   statements, so a gate can tell a page that needs `embed`.
//!
//! A pact's laws are generated per impl by the compiler, so they come
//! with the `pact` and `impl` items. [`foreign_law_lines`] names the
//! impls whose laws belong to a used page (its own impl of its own
//! pact), so a check run leaves those out; an impl written in the
//! importer, or one whose type or pact the importer supplies, keeps its
//! laws.
//!
//! The walk is by name, with locals taken out (a parameter, or a `let`
//! once its statement ends). It can keep more than needed (two pages
//! that use one name), and it can miss a write made through an alias
//! (`let t = TABLE; t.push(1)` at top level). A missed name shows as a
//! compile error on the page, never as a wrong value.
//!
//! Blanking keeps every byte offset (`blank`), so lines and
//! spans still point at the text the user wrote.
// r[impl use.defs]

use crate as parse;
use std::collections::{HashMap, HashSet};

use parse::components::{Annotation, Pat, PatKind};
use parse::visit::{self, Visitor};
use parse::{Access, Expr, ExprKind, ItemKind, NodeId, Stmt, StmtKind};
use shared::Located;

/// Whether `src` holds a used page at all: a `//# page: name` line with
/// a name. A page with no includes skips the parse.
fn has_imports(src: &str) -> bool {
    src.lines().any(|l| {
        l.strip_prefix(parse::lex::PAGE_MARK)
            .is_some_and(|n| !n.trim().is_empty())
    })
}

#[derive(Clone, Copy, PartialEq, Debug)]
enum Kind {
    Def,
    Impl,
    Let,
    Check,
    Effect,
}

#[derive(Debug)]
struct Top {
    start: usize,
    end: usize,
    /// The used page's name (lowercase), or `None` for the importer's own text.
    page: Option<String>,
    kind: Kind,
    /// Names a `let` or a definition binds.
    binds: Vec<String>,
    /// Names it reads that are not its own locals.
    reads: HashSet<String>,
    /// Names it may write (see the module doc).
    writes: HashSet<String>,
}

/// The analysis of one spliced source.
struct Plan {
    tops: Vec<Top>,
    keep: Vec<bool>,
    /// Indexes of the impls whose laws belong to their used page.
    foreign_impls: Vec<usize>,
    /// Indexes of the used pages' top-level statements that read a name
    /// only the importer defines (blanked: an import runs none of them).
    waiting: Vec<usize>,
}

/// Reads, local binds and writes inside one statement or `fn` body.
struct Collect<'a> {
    src: &'a str,
    inout: &'a HashMap<String, Vec<usize>>,
    reads: Vec<(String, usize)>,
    /// (name, the offset from which the name is local)
    binds: Vec<(String, usize)>,
    /// Pattern idents a `let` binds, and where its statement ends.
    let_binds: HashMap<usize, usize>,
    /// Member names (`x.name`): not reads.
    members: HashSet<NodeId>,
    writes: Vec<(String, usize)>,
}

/// The variable at the root of a place: `a` in `a.b[c].d`.
fn root(e: &Expr) -> Option<(String, usize)> {
    match e.kind() {
        ExprKind::Ident(i) => Some((i.lexeme.clone(), e.span().start())),
        ExprKind::Access(Access::Dot { left, .. })
        | ExprKind::Access(Access::Square { left, .. })
        | ExprKind::Access(Access::DoubleColon { left, .. }) => root(left),
        ExprKind::Grouping(g) => root(&g.inner),
        _ => None,
    }
}

struct PatIdents(Vec<usize>);
impl Visitor for PatIdents {
    fn pat(&mut self, p: &Pat) {
        if let PatKind::Ident(_) = p.kind() {
            self.0.push(p.span().start());
        }
    }
}

impl<'a> Collect<'a> {
    fn new(src: &'a str, inout: &'a HashMap<String, Vec<usize>>) -> Self {
        Collect {
            src,
            inout,
            reads: Vec::new(),
            binds: Vec::new(),
            let_binds: HashMap::new(),
            members: HashSet::new(),
            writes: Vec::new(),
        }
    }

    /// A method call whose value nobody keeps writes its receiver.
    fn discarded(&mut self, e: &Expr) {
        if let ExprKind::Call(call) = e.kind() {
            if let ExprKind::Access(Access::Dot { left, .. }) = call.left.kind() {
                if let Some(r) = root(left) {
                    self.writes.push(r);
                }
            }
        }
    }

    /// The names that are not local where they are read or written.
    fn finish(self) -> (HashSet<String>, HashSet<String>) {
        let local =
            |name: &str, at: usize| self.binds.iter().any(|(n, from)| n == name && *from <= at);
        let reads = self
            .reads
            .iter()
            .filter(|(n, at)| !local(n, *at))
            .map(|(n, _)| n.clone())
            .collect();
        let writes = self
            .writes
            .iter()
            .filter(|(n, at)| !local(n, *at))
            .map(|(n, _)| n.clone())
            .collect();
        (reads, writes)
    }
}

impl Visitor for Collect<'_> {
    fn item(&mut self, item: &parse::Item) {
        // a method's parameters are its own
        if let ItemKind::Function(f) = item.kind() {
            for b in &f.parameters {
                for n in pat_names(&b.left) {
                    self.binds.push((n, 0));
                }
            }
        }
    }

    fn stmt(&mut self, s: &Stmt) {
        match s.kind() {
            StmtKind::Let(l) => {
                let mut p = PatIdents(Vec::new());
                visit::walk_pat(&l.left, &mut p);
                for at in p.0 {
                    self.let_binds.insert(at, s.span().end());
                }
            }
            StmtKind::Assignment(a) => {
                if let Some(r) = root(&a.left) {
                    self.writes.push(r);
                }
            }
            StmtKind::Expr(e) => self.discarded(e),
            _ => {}
        }
    }

    fn expr(&mut self, e: &Expr) {
        match e.kind() {
            ExprKind::Ident(i) => {
                if !self.members.contains(&e.id()) {
                    self.reads.push((i.lexeme.clone(), e.span().start()));
                }
            }
            ExprKind::Access(Access::Dot { right, .. }) => {
                self.members.insert(right.id());
            }
            ExprKind::Block(b) => {
                // a block's last expression, a loop body's `xs.push(i)`
                if let Some(y) = &b.yielded_expr {
                    self.discarded(y);
                }
            }
            ExprKind::Call(call) => {
                let places = match call.left.kind() {
                    ExprKind::Ident(f) => self.inout.get(&f.lexeme),
                    _ => None,
                };
                for (k, arg) in call.arguments.iter().enumerate() {
                    let at = arg.value.span().start();
                    let amp = self
                        .src
                        .get(..at)
                        .is_some_and(|s| s.trim_end().ends_with('&'));
                    if amp || places.is_some_and(|p| p.contains(&k)) {
                        if let Some(r) = root(&arg.value) {
                            self.writes.push(r);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    fn pat(&mut self, p: &Pat) {
        if let PatKind::Ident(i) = p.kind() {
            let at = p.span().start();
            let from = self.let_binds.get(&at).copied().unwrap_or(at);
            self.binds.push((i.lexeme.clone(), from));
        }
    }
}

/// The names a pattern binds.
fn pat_names(p: &Pat) -> Vec<String> {
    struct Names(Vec<String>);
    impl Visitor for Names {
        fn pat(&mut self, p: &Pat) {
            if let PatKind::Ident(i) = p.kind() {
                self.0.push(i.lexeme.clone());
            }
        }
    }
    let mut n = Names(Vec::new());
    visit::walk_pat(p, &mut n);
    n.0
}

fn analyze(src: &str) -> Option<Plan> {
    if !has_imports(src) {
        return None;
    }
    let (ast, errors) = parse::inspect_module("<imports>", src);
    // a page that does not parse gets its own error from the compile
    if !errors.is_empty() {
        return None;
    }
    let marks = ast.page_marks();
    // r[impl include.embed.whole] an embedded page's region is the
    // importer's own code: nothing in it is blanked
    let embedded: HashSet<String> = ast
        .own_stmts()
        .iter()
        .filter_map(|s| match s.kind() {
            StmtKind::Item(item) => match item.kind() {
                ItemKind::Use(parse::Use::Host(h)) if h.embed => Some(super::page_stem(&h.name).to_lowercase()),
                _ => None,
            },
            _ => None,
        })
        .collect();
    let page_at = |at: usize| -> Option<String> {
        let k = marks.partition_point(|(s, _)| *s <= at);
        let name = marks[k.saturating_sub(1)].1;
        (!name.is_empty() && !embedded.contains(&name.to_lowercase()))
            .then(|| name.to_lowercase())
    };
    let stmts: Vec<&Stmt> = ast
        .own_stmts()
        .iter()
        .filter(|s| s.location().file_id == 0 && s.span().end() <= src.len())
        .collect();

    // `inout` parameter places, by fn name
    let mut inout: HashMap<String, Vec<usize>> = HashMap::new();
    for s in &stmts {
        if let StmtKind::Item(item) = s.kind() {
            if let ItemKind::Function(f) = item.kind() {
                let places: Vec<usize> = f
                    .parameters
                    .iter()
                    .enumerate()
                    .filter(|(_, b)| matches!(b.annotation, Some(Annotation::Inout(..))))
                    .map(|(k, _)| k)
                    .collect();
                if !places.is_empty() {
                    inout
                        .entry(f.name.lexeme.clone())
                        .or_default()
                        .extend(places);
                }
            }
        }
    }

    let mut tops = Vec::new();
    // each top-level fn's own reads and writes, for the closure below
    let mut fns: HashMap<String, (HashSet<String>, HashSet<String>)> = HashMap::new();
    for s in &stmts {
        let (kind, binds) = match s.kind() {
            StmtKind::Let(l) => (Kind::Let, pat_names(&l.left)),
            StmtKind::Expr(_) | StmtKind::Assignment(_) => (Kind::Effect, Vec::new()),
            StmtKind::Item(item) => match item.kind() {
                ItemKind::Tests(_) => (Kind::Check, Vec::new()),
                ItemKind::Function(f) => (Kind::Def, vec![f.name.lexeme.clone()]),
                ItemKind::Struct(st) => (Kind::Def, vec![st.name.lexeme.clone()]),
                ItemKind::Enum(en) => (Kind::Def, vec![en.head.lexeme.clone()]),
                ItemKind::Pact(p) => (Kind::Def, vec![p.name.lexeme.clone()]),
                ItemKind::TypeAlias(a) => (Kind::Def, vec![a.name.lexeme.clone()]),
                ItemKind::Const(c) => (Kind::Def, pat_names(&c.left)),
                ItemKind::Impl(_) => (Kind::Impl, Vec::new()),
                ItemKind::Machine(m) => (Kind::Check, vec![m.name.lexeme.clone()]),
                ItemKind::Refines(_) => (Kind::Check, Vec::new()),
                ItemKind::Use(_) | ItemKind::Poison(_) => (Kind::Def, Vec::new()),
            },
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => (Kind::Def, Vec::new()),
        };
        let mut c = Collect::new(src, &inout);
        visit::walk_stmt(s, &mut c);
        let (mut reads, writes) = c.finish();
        if let StmtKind::Item(item) = s.kind() {
            if let ItemKind::Impl(imp) = item.kind() {
                reads.insert(imp.target.lexeme.clone());
                if let Some(p) = &imp.pact {
                    reads.insert(p.lexeme.clone());
                }
            }
        }
        if let StmtKind::Item(item) = s.kind() {
            if let ItemKind::Function(f) = item.kind() {
                let e = fns.entry(f.name.lexeme.clone()).or_default();
                e.0.extend(reads.iter().cloned());
                e.1.extend(writes.iter().cloned());
            }
        }
        tops.push(Top {
            start: s.span().start(),
            end: s.span().end(),
            page: page_at(s.span().start()),
            kind,
            binds,
            reads,
            writes,
        });
    }

    // close reads and writes over the top-level fns a statement calls;
    // only a used page's statements need it (`waits`, a kept write)
    let close = |t: &Top| -> (HashSet<String>, HashSet<String>) {
        let mut reads = t.reads.clone();
        let mut writes = t.writes.clone();
        let mut seen: HashSet<&str> = HashSet::new();
        let mut stack: Vec<&str> = t
            .reads
            .iter()
            .map(String::as_str)
            .filter(|n| fns.contains_key(*n))
            .collect();
        while let Some(f) = stack.pop() {
            if !seen.insert(f) {
                continue;
            }
            let (fr, fw) = &fns[f];
            writes.extend(fw.iter().cloned());
            for r in fr {
                reads.insert(r.clone());
                if fns.contains_key(r) && !seen.contains(r.as_str()) {
                    stack.push(r.as_str());
                }
            }
        }
        (reads, writes)
    };
    let closed: Vec<(HashSet<String>, HashSet<String>)> = tops
        .iter()
        .map(|t| match (&t.page, t.kind) {
            (Some(_), Kind::Let | Kind::Check | Kind::Effect | Kind::Impl) => close(t),
            _ => (t.reads.clone(), t.writes.clone()),
        })
        .collect();

    // names each used page defines, and the page's own `use` closure
    let mut defined: HashMap<String, HashSet<String>> = HashMap::new();
    let mut all_defined: HashSet<String> = HashSet::new();
    for t in &tops {
        if matches!(t.kind, Kind::Def | Kind::Let) {
            all_defined.extend(t.binds.iter().cloned());
            if let Some(p) = &t.page {
                defined
                    .entry(p.clone())
                    .or_default()
                    .extend(t.binds.iter().cloned());
            }
        }
    }
    let mut uses: HashMap<String, Vec<String>> = HashMap::new();
    for (_, name) in &marks {
        uses.entry(name.to_lowercase()).or_default();
    }
    for stmt in &stmts {
        if let Some(parent) = page_at(stmt.span().start())
            && let StmtKind::Item(item) = stmt.kind()
            && let ItemKind::Use(parse::Use::Host(h)) = item.kind()
        {
            let name = super::child_name(&parent, &h.name);
            uses.entry(parent).or_default().push(super::page_stem(&name).to_lowercase());
        }
    }
    let mut sees: HashMap<String, HashSet<String>> = HashMap::new();
    for page in uses.keys() {
        let mut names = HashSet::new();
        let mut seen = HashSet::new();
        let mut stack = vec![page.clone()];
        while let Some(p) = stack.pop() {
            if !seen.insert(p.clone()) {
                continue;
            }
            names.extend(defined.get(&p).into_iter().flatten().cloned());
            stack.extend(uses.get(&p).into_iter().flatten().cloned());
        }
        sees.insert(page.clone(), names);
    }
    // a name the importer's side supplies, from the used page's view
    let waits = |t: &Top, reads: &HashSet<String>| -> bool {
        let Some(p) = &t.page else { return false };
        let sees = &sees[p];
        reads
            .iter()
            .any(|n| all_defined.contains(n) && !sees.contains(n))
    };

    // r[impl use.defs.items]
    // r[impl use.defs.effects] code that waits for the importer is not kept
    let waiting: Vec<usize> = tops
        .iter()
        .zip(&closed)
        .enumerate()
        .filter(|(_, (t, (r, _)))| {
            matches!(t.kind, Kind::Let | Kind::Check | Kind::Effect) && waits(t, r)
        })
        .map(|(k, _)| k)
        .collect();
    let mut keep: Vec<bool> = tops
        .iter()
        .map(|t| t.page.is_none() || matches!(t.kind, Kind::Def | Kind::Impl))
        .collect();
    let mut live: HashSet<String> = HashSet::new();
    let mut kept_lets: HashSet<String> = HashSet::new();
    for (k, t) in tops.iter().enumerate() {
        if keep[k] {
            live.extend(t.reads.iter().cloned());
            if t.kind == Kind::Let {
                kept_lets.extend(t.binds.iter().cloned());
            }
        }
    }
    // r[impl use.defs.lets]
    loop {
        let mut grew = false;
        for (k, t) in tops.iter().enumerate() {
            if keep[k] {
                continue;
            }
            let take = match t.kind {
                Kind::Let => t.binds.iter().any(|b| live.contains(b)),
                Kind::Effect => closed[k].1.iter().any(|w| kept_lets.contains(w)),
                _ => false,
            };
            if take {
                keep[k] = true;
                grew = true;
                live.extend(t.reads.iter().cloned());
                if t.kind == Kind::Let {
                    kept_lets.extend(t.binds.iter().cloned());
                }
            }
        }
        if !grew {
            break;
        }
    }

    // a used page's impl keeps its laws only when it waits for the importer
    let foreign_impls = tops
        .iter()
        .enumerate()
        .filter(|(k, t)| t.kind == Kind::Impl && t.page.is_some() && !waits(t, &closed[*k].0))
        .map(|(k, _)| k)
        .collect();
    Some(Plan {
        tops,
        keep,
        foreign_impls,
        waiting,
    })
}

/// `src` (a splice, used pages under named `//# page:` marks) with the
/// used pages' checks, examples and unreached `let`s blanked. See the
/// module doc for the rule. A source with no used page, or one that
/// does not parse, comes back unchanged.
pub fn slice(src: &str) -> String {
    let Some(plan) = analyze(src) else {
        return src.to_string();
    };
    let kept: Vec<(usize, usize)> = plan
        .tops
        .iter()
        .zip(&plan.keep)
        .filter(|(_, k)| **k)
        .map(|(t, _)| (t.start, t.end))
        .collect();
    let mut drop: Vec<&Top> = plan
        .tops
        .iter()
        .zip(&plan.keep)
        .filter(|(t, k)| !**k && t.page.is_some())
        // a statement a macro made has no text of its own here
        .filter(|(t, _)| match t.kind {
            Kind::Let => src[t.start..].starts_with("let"),
            Kind::Check => src[t.start..].starts_with("check") || src[t.start..].starts_with('✅'),
            _ => true,
        })
        .filter(|(t, _)| !kept.iter().any(|&(s, e)| s < t.end && t.start < e))
        .map(|(t, _)| t)
        .collect();
    drop.sort_by_key(|t| std::cmp::Reverse(t.start));
    let mut out = src.to_string();
    let mut last = usize::MAX;
    for t in drop {
        // nested or overlapping spans: the outer one already went
        if t.end > last {
            continue;
        }
        out = blank(&out, t.start, t.end);
        last = t.start;
    }
    out
}

/// The used pages' top-level statements in `src` (a splice) that read a
/// name only the importer's side defines, as (page, 1-based line). An
/// import blanks them; a page that needs them to run embeds the page
/// instead. The corpus gate reads this to find a `use` that should be an
/// `embed`.
pub fn waiting(src: &str) -> Vec<(String, usize)> {
    let Some(plan) = analyze(src) else {
        return Vec::new();
    };
    let lines = line_numbers(src);
    plan.waiting
        .iter()
        .map(|&k| {
            let t = &plan.tops[k];
            (t.page.clone().unwrap_or_default(), lines(t.start) + 1)
        })
        .collect()
}

/// The 1-based lines of the impls in used pages whose pact laws belong
/// to that page: neither the type nor the pact comes from the importer.
/// A check run leaves their law checks out (`checks::laws` places a
/// law on its impl's line).
// r[impl use.laws]
pub fn foreign_law_lines(src: &str) -> HashSet<usize> {
    let Some(plan) = analyze(src) else {
        return HashSet::new();
    };
    let lines = line_numbers(src);
    plan.foreign_impls
        .iter()
        .map(|&k| lines(plan.tops[k].start) + 1)
        .collect()
}

fn line_numbers(src: &str) -> impl Fn(usize) -> usize {
    let ends: Vec<_> = src.match_indices('\n').map(|(i, _)| i).collect();
    move |at| ends.partition_point(|&end| end < at)
}

pub fn blank(src: &str, start: usize, end: usize) -> String {
    let rest = &src[end..];
    let pad = rest.len() - rest.trim_start_matches([' ', '\t']).len();
    let end = if rest[pad..].starts_with(';') {
        end + pad + 1
    } else {
        end
    };
    let mut out = String::with_capacity(src.len());
    out.push_str(&src[..start]);
    for c in src[start..end].chars() {
        if c == '\n' {
            out.push('\n');
        } else {
            out.extend(std::iter::repeat(' ').take(c.len_utf8()));
        }
    }
    out.push_str(&src[end..]);
    out
}
