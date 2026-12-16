//! Dependency extraction for incremental solving. This is measurement
//! machinery first: before a solve artifact can be content-addressed, the
//! compiler has to enumerate what the solve of a declaration reads.

use parse::{Ast, Item, ItemKind, Stmt, StmtKind, visit::{self, Visitor}};
use shared::Located;

use crate::{Solver, components::{DecId, DecKind}};

#[derive(Debug, Clone)]
pub struct FnDependency {
    pub name: String,
    pub dec: Option<DecId>,
    /// The decl sits before the first unnamed `//# page:` mark — the
    /// foreign prefix of a browser splice.
    pub foreign: bool,
    pub direct: Vec<DecId>,
    pub transitive: Vec<DecId>,
    /// Transitive dependencies in the importing page's own suffix. These
    /// are the declarations an ordinary card edit can invalidate.
    pub own_dependents: Vec<DecId>,
    /// Transitive dependencies in the concatenated foreign prefix. These
    /// are stable under an own-card edit, but they are not std-resident in
    /// the narrower first-cache sense.
    pub foreign_dependents: Vec<DecId>,
    /// Idents seen in the decl with no `node_decs` resolution. This is
    /// coverage evidence for the extractor itself, not a solve error.
    pub unresolved_idents: usize,
}

#[derive(Debug, Clone, Default)]
pub struct DependencyReport {
    pub functions: Vec<FnDependency>,
    pub foreign_functions: usize,
    pub own_functions: usize,
    /// Own-suffix functions whose transitive dependency closure never
    /// re-enters the own suffix (self aside). Their inputs are frozen under
    /// an ordinary own-card edit, so they are the first exact caching tier.
    pub frozen_closure_own_functions: usize,
    /// Own functions whose transitive closure touches neither own nor
    /// concatenated foreign declarations: the narrow std-resident tier.
    pub std_closure_own_functions: usize,
}

impl Solver {
    /// Extract resolved identifier edges for every function item in `asts`.
    /// The scan deliberately uses `node_decs` produced by the real solve,
    /// not a parallel name resolver: dependency extraction cannot be more
    /// accurate than the solver's own resolution evidence.
    pub fn dependency_report(&self, asts: &[&Ast]) -> DependencyReport {
        let mut functions = Vec::new();
        let mut edges = rustc_hash::FxHashMap::default();
        let mut rows = Vec::new();
        let mut bounds = Vec::new();
        for ast in asts {
            let file = ast.own_stmts().first().map(|s| s.location().file_id);
            let own_at = ast
                .page_marks()
                .into_iter()
                .find(|(at, name)| name.is_empty() && *at > 0)
                .map(|(at, _)| at)
                .unwrap_or(0);
            if let Some(file) = file {
                bounds.push((file, own_at));
            }
            let mut items = Vec::new();
            for stmt in ast.stmts() {
                collect_stmt_items(stmt, &mut items);
            }
            for item in items {
                let ItemKind::Function(function) = item.kind() else { continue };
                let root = self.decs.iter().find_map(|(id, dec)| {
                    (Some(dec.location.file_id) == file
                        && dec.location == function.name.location
                        && matches!(dec.kind, DecKind::Item { .. }))
                    .then_some(id)
                });
                let mut scan = DependencyScan {
                    solver: self,
                    deps: Default::default(),
                    unresolved: 0,
                };
                visit::walk_item(item, &mut scan);
                if let Some(root) = root {
                    scan.deps.remove(&root);
                }
                let foreign = item.location().span.start < own_at;
                rows.push((function.name.lexeme.clone(), root, foreign, scan.deps.into_iter().collect::<Vec<_>>(), scan.unresolved, file, own_at));
            }
        }
        for (name, root, foreign, direct, unresolved, file, own_at) in &rows {
            if let Some(root) = root {
                edges.insert(*root, direct.clone());
            }
            let _ = (name, foreign, unresolved, file, own_at);
        }
        let concat_bounds = |dec: DecId| {
            self.decs.get(dec).and_then(|d| {
                bounds.iter().find_map(|(file, own_at)| {
                    (d.location.file_id == *file).then_some((d.location.span.start, *own_at))
                })
            })
        };
        let is_own_dec = |dec: DecId| concat_bounds(dec).is_some_and(|(start, own_at)| start >= own_at);
        let is_foreign_dec = |dec: DecId| concat_bounds(dec).is_some_and(|(start, own_at)| start < own_at);
        for (name, root, foreign, direct, unresolved, _file, _own_at) in rows {
            let mut transitive = rustc_hash::FxHashSet::default();
            let mut stack = direct.clone();
            while let Some(dec) = stack.pop() {
                if !transitive.insert(dec) {
                    continue;
                }
                if let Some(next) = edges.get(&dec) {
                    stack.extend(next.iter().copied());
                }
            }
            if let Some(root) = root {
                transitive.remove(&root);
            }
            let mut transitive: Vec<_> = transitive.into_iter().collect();
            transitive.sort_by_key(|d| self.decs.get(*d).map_or(0, |dec| dec.location.span.start));
            let own_dependents = transitive.iter().copied().filter(|d| is_own_dec(*d)).collect();
            let foreign_dependents = transitive.iter().copied().filter(|d| is_foreign_dec(*d)).collect();
            functions.push(FnDependency {
                name,
                dec: root,
                foreign,
                direct,
                own_dependents,
                foreign_dependents,
                unresolved_idents: unresolved,
                transitive,
            });
        }
        let mut report = DependencyReport { functions, ..Default::default() };
        for f in &report.functions {
            if f.foreign {
                report.foreign_functions += 1;
            } else {
                report.own_functions += 1;
                if f.own_dependents.is_empty() {
                    report.frozen_closure_own_functions += 1;
                    if f.foreign_dependents.is_empty() {
                        report.std_closure_own_functions += 1;
                    }
                }
            }
        }
        report
    }
}

struct DependencyScan<'a> {
    solver: &'a Solver,
    deps: rustc_hash::FxHashSet<DecId>,
    unresolved: usize,
}

impl Visitor for DependencyScan<'_> {
    fn ident(&mut self, ident: &parse::Ident) {
        if let Some(dec) = self.solver.node_decs.get(&ident.id).copied() {
            if self.solver.decs.get(dec).is_some_and(|d| {
                !matches!(d.kind, DecKind::Local | DecKind::LoopVar)
            }) {
                self.deps.insert(dec);
            }
        } else {
            self.unresolved += 1;
        }
    }
}

fn collect_stmt_items<'a>(stmt: &'a Stmt, out: &mut Vec<&'a Item>) {
    if let StmtKind::Item(item) = stmt.kind() {
        collect_item(item, out);
    }
}

fn collect_item<'a>(item: &'a Item, out: &mut Vec<&'a Item>) {
    out.push(item);
    if let ItemKind::Impl(imp) = item.kind() {
        for item in &imp.items {
            collect_item(item, out);
        }
    }
}

impl Solver {
    /// Keep self edges here. The closure counters above intentionally drop them.
    #[cfg(any(test, feature = "capillary"))]
    pub(crate) fn body_reads(&self, body: &parse::Expr) -> Vec<(usize, usize)> {
        let mut scan = DependencyScan { solver: self, deps: Default::default(), unresolved: 0 };
        visit::walk_expr(body, &mut scan);
        scan.deps.into_iter().filter_map(|id| {
            let at = self.decs.get(id)?.location;
            Some((at.file_id, at.span.start))
        }).collect()
    }
}
