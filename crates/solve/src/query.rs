//! A checking session owns one revision stream. Only owned summaries cross
//! thread boundaries. Solver arenas, macro state and ASTs stay on their thread.
//! Cached bodies must never be passed to code generation.
use crate::file_uses::{self, IncludedFile};
use parse::{ItemKind, StmtKind, components::PatKind, imports, lex::Lexer};
use shared::Located;
use std::collections::{BTreeMap as Map, BTreeSet as Set};
use std::path::{Path, PathBuf};

mod alpha;
mod checks;
pub mod keys;
pub mod meta;
mod store;
pub use keys::{CodegenKey, Tier};
pub use store::{CacheState, DEFAULT_CACHE, SCHEMA};

type Fingerprint = [u8; 32];
type Reads = Map<Key, Fingerprint>;

#[derive(Clone, Copy, Debug, Default, Eq, PartialEq)]
pub struct Revision(pub u64);

#[derive(Clone, Debug, Eq, PartialEq, Ord, PartialOrd)]
enum Key {
    Source(String),
    ParsedModule(String),
    Transclusions(String),
    ResolvedScope,
    ItemSig(String),
    Body(String),
    TypedItem(String),
    EmittedArtifact,
    // r[impl lina.capillary.alpha-id]
    // The workspace definitions a body names. A rename elsewhere keeps it.
    Names(String),
}

#[derive(Clone)]
struct MemoEntry {
    reads: Reads,
    output: Fingerprint,
    changed: Revision,
}

#[derive(Default, Debug, Clone, PartialEq, Eq)]
pub struct Stats {
    pub executed: usize,
    pub hits: usize,
    pub cutoffs: usize,
    pub cycles: usize,
    pub checked: Vec<String>,
    /// Definitions whose cached result this revision reused.
    pub reused_defs: usize,
    /// Checks whose cached pass is still valid.
    pub reused_checks: Vec<String>,
    /// Checks that must run: new, changed, failed, effectful or not unique.
    pub rerun_checks: Vec<String>,
}

impl std::fmt::Display for Stats {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "executed={} hits={} cutoffs={} cycles={} checked={} [{}] reused_defs={} \
            reused_checks={} rerun_checks={} [{}]",
            self.executed, self.hits, self.cutoffs, self.cycles, self.checked.len(),
            self.checked.join(", "), self.reused_defs, self.reused_checks.len(),
            self.rerun_checks.len(), self.rerun_checks.join(", "))
    }
}

#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub struct Diagnostic {
    pub code: &'static str,
    pub path: Vec<String>,
    pub message: String,
}

#[derive(Default, Debug, PartialEq, Eq)]
pub struct Report {
    pub stats: Stats,
    pub diagnostics: Vec<Diagnostic>,
    /// Content address of a checked interface manifest. None is recovery.
    pub artifact: Option<String>,
}

#[derive(Default)]
pub struct QueryDb {
    revision: Revision,
    memo: Map<Key, MemoEntry>,
    parsed: Map<String, Parsed>,
    indexes: Map<String, (Fingerprint, Index)>,
    links: Map<String, Set<String>>,
    // The last successful body graph. Failed revisions never publish edges.
    calls: Map<String, Set<String>>,
    // Per-revision fingerprint of the workspace names each body mentions.
    names: Map<String, Fingerprint>,
    // True when a definition's inferred effects can change a check result.
    effects: Map<String, bool>,
    script_volatile: bool,
    checks: Vec<checks::Row>,
    // r[impl lina.capillary.affected-checks]
    // Check name -> fingerprint of its last pass.
    verdicts: Map<String, Fingerprint>,
    // r[impl lina.meta.tables]
    // The modules of the last revision: session ID and file name.
    modules: Vec<(String, String)>,
    // Session ID of a module -> the session IDs of the modules it imports.
    imports: Map<String, Vec<String>>,
    // The inferred effect set of each definition of the last passing solve.
    fx: Map<String, shared::Fx>,
    // r[impl lina.meta.machines]
    // Session ID of a module and key of a machine member -> what the last
    // passing solve read in the body of the member.
    machines: Map<(String, String), meta::MemberFacts>,
    // r[impl lina.meta.tables]
    // The revision whose modules the solver passed: by a solve of this
    // revision, or by the artifact of one with the same inputs.
    passed: Option<Revision>,
    // The call graph and the effects of a solve that passed when the
    // session published nothing for it. A function that calls itself is a
    // definition cycle for the session and still a checked program.
    cyclic: Option<Unpublished>,
    // r[impl lina.test.mutate]
    // File name -> the text to read in place of the file: one mutant.
    overlay: Map<String, String>,
}

#[derive(Default)]
struct Unpublished {
    calls: Map<String, Set<String>>,
    fx: Map<String, shared::Fx>,
}

#[derive(Clone)]
struct Parsed {
    code: String,
    imports: Vec<(String, Option<String>)>,
    content: Fingerprint,
}

fn digest(bytes: impl AsRef<[u8]>) -> Fingerprint {
    *blake3::hash(bytes.as_ref()).as_bytes()
}

fn tokens(src: &str) -> Fingerprint {
    let mut lexer = Lexer::new(src, 0, "query".into());
    let mut hash = blake3::Hasher::new();
    let mut previous = None;
    for token in &mut lexer {
        if !token.kind.is_comment() {
            // A line break can end a statement. Leading/trailing blank
            // lines and spaces between tokens have no such effect.
            let span = token.location.span();
            if let Some(end) = previous
                && src.get(end..span.start()).is_some_and(|gap| gap.contains('\n'))
            {
                hash.update(b"\n");
            }
            previous = Some(span.end());
            hash.update(format!("{:?}\0", token.kind).as_bytes());
        }
    }
    if lexer.take_errors().is_empty() { *hash.finalize().as_bytes() } else { digest(src) }
}

fn parse_input(name: &str, text: &str) -> Parsed {
    let code = if name.ends_with(".memex") { file_uses::memex_code(text) } else { text.to_owned() };
    let imports = imports::requests(&code).into_iter()
        .map(|r| (r.name, r.alias)).collect();
    Parsed { content: tokens(&code), code, imports }
}

// r[impl lina.capillary.parallel]
// Ready nodes have no dependency on another running job. No worker waits
// on a memo or holds a lock during a recursive request. Merge in key order.
fn parallel<T: Sync, U: Send>(jobs: &[T], limit: usize, f: impl Fn(&T) -> U + Sync) -> Vec<U> {
    let n = limit.clamp(1, 8).min(jobs.len());
    if cfg!(target_arch = "wasm32") || n < 2 {
        return jobs.iter().map(f).collect();
    }
    let f = &f;
    std::thread::scope(|scope| {
        let tasks: Vec<_> = jobs.chunks(jobs.len().div_ceil(n))
            .map(|chunk| scope.spawn(move || chunk.iter().map(f).collect::<Vec<_>>())).collect();
        tasks.into_iter().flat_map(|task| task.join().unwrap()).collect()
    })
}

#[derive(Default)]
struct Stack {
    done: Set<String>,
    order: Vec<String>,
}

// r[impl lina.capillary.cycle]
impl Stack {
    fn visit<'a, C>(&mut self, name: &str, edges: &'a Map<String, C>, code: &'static str,
                    errors: &mut Vec<Diagnostic>)
    where &'a C: IntoIterator<Item = &'a String>,
          <&'a C as IntoIterator>::IntoIter: DoubleEndedIterator {
        // A long import loop must not consume the native or wasm call stack.
        let mut work = vec![(name.to_owned(), false)];
        let mut active = Vec::<String>::new();
        let mut positions = Map::<String, usize>::new();
        while let Some((node, leaving)) = work.pop() {
            if leaving {
                active.pop();
                positions.remove(&node);
                self.done.insert(node.clone());
                self.order.push(node);
                continue;
            }
            if self.done.contains(&node) { continue; }
            if let Some(&start) = positions.get(&node) {
                let mut path = active[start..].to_vec();
                if let Some((first, _)) = path.iter().enumerate().min_by_key(|(_, n)| *n) {
                    path.rotate_left(first);
                }
                path.push(path[0].clone());
                errors.push(Diagnostic { code, message: path.join(" -> "), path });
                continue;
            }
            positions.insert(node.clone(), active.len());
            active.push(node.clone());
            work.push((node.clone(), true));
            if let Some(children) = edges.get(&node) {
                work.extend(children.into_iter().rev().map(|child| (child.clone(), false)));
            }
        }
    }
}

#[derive(Clone)]
struct Item {
    at: (usize, usize),
    sig: Fingerprint,
    body: Fingerprint,
    short: String,
    mentions: Set<String>,
}

#[derive(Clone)]
struct Index {
    residual: Fingerprint,
    items: Map<String, Item>,
    full: bool,
    checks: Vec<checks::Source>,
    // Names the top-level statements mention.
    mentions: Set<String>,
}

fn key(name: &str, alias: &Option<String>) -> String {
    alias.as_ref().map_or_else(|| name.to_owned(), |a| format!("{name} as {a}"))
}

impl QueryDb {
    pub fn revision(&self) -> Revision { self.revision }

    // r[impl lina.capillary.cutoff]
    fn cached(&self, key: &Key, reads: &Reads, stats: &mut Stats) -> bool {
        if self.memo.get(key).is_some_and(|m| m.reads == *reads) {
            stats.hits += 1;
            true
        } else { false }
    }

    fn publish(&mut self, key: Key, reads: Reads, output: Fingerprint, stats: &mut Stats) {
        stats.executed += 1;
        let mut changed = self.revision;
        if let Some(prev) = self.memo.get(&key) && prev.output == output {
            stats.cutoffs += 1;
            changed = prev.changed;
        }
        self.memo.insert(key, MemoEntry { reads, output, changed });
    }

    fn read(&self, reads: &mut Reads, key: Key) {
        if let Some(entry) = self.memo.get(&key) { reads.insert(key, entry.output); }
    }

    /// Check the flat workspace rooted at these files. Read each reachable
    /// path once per revision, including when two parents share a kit.
    pub fn files(&mut self, paths: &[PathBuf], lib: &api::Library<()>, workers: usize) -> Report {
        let mut roots = Vec::new();
        for p in paths {
            match p.canonicalize() {
                Ok(path) => roots.push(path.to_string_lossy().into_owned()),
                Err(e) => return failure("io", format!("{}: {e}", p.display())),
            }
        }
        self.run(&roots, None, lib, workers)
    }

    /// Read `text` in place of the file at `path` in the next revisions, or
    /// read the file again with `None`. The path must exist. This is how a
    /// mutation run gives one mutant to the session.
    pub fn set_overlay(&mut self, path: &Path, text: Option<String>) -> std::io::Result<()> {
        let name = path.canonicalize()?.to_string_lossy().into_owned();
        match text {
            Some(text) => self.overlay.insert(name, text),
            None => self.overlay.remove(&name),
        };
        Ok(())
    }

    /// Virtual page names use the host import spelling. No filesystem access.
    pub fn pages(&mut self, roots: &[String], pages: &Map<String, String>,
                 lib: &api::Library<()>, workers: usize) -> Report {
        self.run(roots, Some(pages), lib, workers)
    }

    /// Transcluded prose contributes navigation edges only. The host owns
    /// its markup grammar. Never inject linked code into the caller's scope.
    pub fn document(&mut self, root: &str, pages: &Map<String, String>, lib: &api::Library<()>,
                    workers: usize, links: impl Fn(&str) -> Set<String>) -> Report {
        let mut report = self.pages(&[root.to_owned()], pages, lib, workers);
        let mut pending = vec![root.to_owned()];
        let mut seen = Set::new();
        while let Some(name) = pending.pop() {
            if !seen.insert(name.clone()) { continue; }
            let Some(text) = pages.get(&name) else { continue };
            let key = Key::Transclusions(name.clone());
            let reads = Map::from([(Key::Source(name.clone()), digest(text))]);
            if !self.cached(&key, &reads, &mut report.stats) {
                let children = links(text);
                self.publish(key, reads, digest(format!("{children:?}")), &mut report.stats);
                self.links.insert(name.clone(), children);
            }
            pending.extend(self.links[&name].iter().filter(|n| pages.contains_key(*n)).cloned());
        }
        let mut graph = Map::new();
        for name in seen {
            if let Some(children) = self.links.get(&name) {
                graph.insert(name, children.clone());
            }
        }
        Stack::default().visit(root, &graph, "transclusion-cycle", &mut report.diagnostics);
        if !report.diagnostics.is_empty() { report.artifact = None; }
        report.finish()
    }

    fn run(&mut self, roots: &[String], pages: Option<&Map<String, String>>,
           lib: &api::Library<()>, workers: usize) -> Report {
        self.revision.0 += 1;
        self.modules.clear();
        let mut report = Report::default();
        let mut pending: Set<_> = roots.iter().map(|n| (n.clone(), None::<String>)).collect();
        let mut edges = Map::<String, Vec<String>>::new();
        let mut files = Map::new();
        let mut seen = Set::new();
        while !pending.is_empty() {
            let batch = std::mem::take(&mut pending);
            let mut jobs = Vec::new();
            for (name, _) in &batch {
                if !seen.insert(name.clone()) { continue; }
                let text = match pages {
                    Some(p) => p.get(name).cloned().ok_or_else(|| format!("missing page {name}")),
                    None => match self.overlay.get(name) {
                        Some(text) => Ok(text.clone()),
                        None => std::fs::read_to_string(name).map_err(|e| format!("{name}: {e}")),
                    },
                };
                let text = match text {
                    Ok(s) => s,
                    Err(msg) => { report.error("io", msg); continue; }
                };
                let reads = Map::from([(Key::Source(name.clone()), digest(&text))]);
                if !self.cached(&Key::ParsedModule(name.clone()), &reads, &mut report.stats) {
                    jobs.push((name.clone(), text, reads));
                }
            }
            let parsed = parallel(&jobs, workers, |(name, text, _)| parse_input(name, text));
            for ((name, _, reads), input) in jobs.into_iter().zip(parsed) {
                self.publish(Key::ParsedModule(name.clone()), reads, input.content, &mut report.stats);
                self.parsed.insert(name, input);
            }
            if !report.diagnostics.is_empty() { return report; }
            for (name, alias) in batch {
                let id = key(&name, &alias);
                if files.contains_key(&id) { continue; }
                let input = &self.parsed[&name];
                let source = match &alias {
                    Some(a) => format!("module {a}; {}", input.code),
                    None => input.code.clone(),
                };
                files.insert(id.clone(), IncludedFile {
                    path: PathBuf::from(&name), display_name: name.clone(), source, alias, region: None,
                });
                for (spec, alias) in &input.imports {
                    let child = if let Some(p) = pages {
                        let child = imports::child_name(&name, spec);
                        let stem = imports::page_stem(&child);
                        [child.clone(), stem.to_owned(), format!("{stem}.lina"), format!("{stem}.memex")]
                            .into_iter().find(|n| p.contains_key(n)).unwrap_or(child)
                    } else {
                        match file_uses::resolve(Path::new(&name), spec) {
                            Ok(Some(path)) => match path.canonicalize() {
                                Ok(p) => p.to_string_lossy().into_owned(),
                                Err(e) => { report.error("io", e.to_string()); continue; }
                            },
                            Ok(None) => continue,
                            Err(e) => { report.error("io", e.to_string()); continue; }
                        }
                    };
                    let target = key(&child, alias);
                    edges.entry(id.clone()).or_default().push(target.clone());
                    if !files.contains_key(&target) { pending.insert((child, alias.clone())); }
                }
            }
        }
        self.imports = edges.clone();
        let mut stack = Stack::default();
        for root in roots { stack.visit(root, &edges, "import-cycle", &mut report.diagnostics); }
        if !report.diagnostics.is_empty() { return report.finish(); }
        let mut ordered: Vec<_> = stack.order.iter().filter_map(|id| files.remove(id)).collect();
        self.check(&mut ordered, roots.len() == 1, lib, workers, &mut report);
        report.finish()
    }

    fn body_inputs(&self, name: &str, calls: &Map<String, Set<String>>) -> Reads {
        let mut reads = Reads::new();
        self.read(&mut reads, Key::ResolvedScope);
        self.read(&mut reads, Key::Body(name.into()));
        self.read(&mut reads, Key::ItemSig(name.into()));
        if let Some(children) = calls.get(name) {
            for child in children { self.read(&mut reads, Key::ItemSig(child.clone())); }
        }
        if let Some(names) = self.names.get(name) {
            reads.insert(Key::Names(name.into()), *names);
        }
        reads
    }

    // r[impl lina.capillary.workspace]
    fn check(&mut self, files: &mut [IncludedFile], slice: bool, lib: &api::Library<()>, workers: usize,
             report: &mut Report) {
        let prepared = match crate::prepared(lib) {
            Ok(p) => p,
            Err(errors) => { report.error("library", format!("{errors:?}")); return; }
        };
        let mut inputs = Reads::new();
        let mut identities = Vec::new();
        for file in files.iter() {
            let id = key(&file.display_name, &file.alias);
            inputs.insert(Key::ParsedModule(id.clone()), self.parsed[&file.display_name].content);
            self.modules.push((id.clone(), file.display_name.clone()));
            identities.push(id);
        }
        let environment = digest(format!("{}:{slice}:{identities:?}", prepared.fingerprint()));
        inputs.insert(Key::Source(String::new()), environment);
        let mut manifest = Reads::new();
        if self.cached(&Key::ResolvedScope, &inputs, &mut report.stats) {
            self.read(&mut manifest, Key::ResolvedScope);
            for name in self.calls.keys() {
                self.read(&mut manifest, Key::TypedItem(name.clone()));
            }
            if self.cached(&Key::EmittedArtifact, &manifest, &mut report.stats) {
                // The inputs are those of the solve that gave the artifact.
                self.passed = Some(self.revision);
                report.artifact = Some(hex(self.memo[&Key::EmittedArtifact].output));
                report.stats.reused_defs = self.calls.len();
                checks::report(self, &mut report.stats);
                return;
            }
        }
        let raw_inputs = inputs.clone();
        if slice { file_uses::slice_files(files); }
        let mut jobs = Vec::new();
        for (i, file) in files.iter().enumerate() {
            let id = &identities[i];
            let hash = digest(&file.source);
            if !self.indexes.get(id).is_some_and(|(k, _)| *k == hash) {
                jobs.push((i, file, hash));
            }
            inputs.insert(Key::ParsedModule(id.clone()), tokens(&file.source));
        }
        let changed = parallel(&jobs, workers, |(i, file, _)| index(*i, file));
        for ((i, _, hash), summary) in jobs.into_iter().zip(changed) {
            self.indexes.insert(identities[i].clone(), (hash, summary));
        }
        let mut items = Map::new();
        let mut scope = vec![environment];
        let mut conservative = false;
        for (i, id) in identities.iter().enumerate() {
            let index = &self.indexes[id].1;
            scope.push(index.residual);
            conservative |= index.full;
            for (name, entry) in &index.items {
                let mut item = entry.clone();
                item.at.0 = i;
                if items.insert(name.clone(), item).is_some() { conservative = true; }
            }
        }
        // Each body reads the names it mentions, not the whole name list.
        self.names = names(&items);
        if conservative { scope.push(digest(format!("{inputs:?}"))); }
        let scope_hash = digest(scope.concat());
        self.publish(Key::ResolvedScope, raw_inputs, scope_hash, &mut report.stats);
        for (name, item) in &items {
            let id = &identities[item.at.0];
            let k = Key::ParsedModule(id.clone());
            let reads = Map::from([(k.clone(), inputs[&k])]);
            for (query, value) in [(Key::ItemSig(name.clone()), item.sig), (Key::Body(name.clone()), item.body)] {
                if !self.cached(&query, &reads, &mut report.stats) {
                    self.publish(query, reads.clone(), value, &mut report.stats);
                }
            }
        }
        let mut skip = crate::FxHashSet::default();
        let mut locations = Map::new();
        for (name, item) in &items {
            locations.insert(item.at, name.clone());
            let reads = self.body_inputs(name, &self.calls);
            if !conservative && self.calls.contains_key(name)
                && self.cached(&Key::TypedItem(name.clone()), &reads, &mut report.stats) {
                skip.insert(item.at);
            }
        }
        // A failed attempt cannot validate a manifest, even if the previous
        // revision happened to export the same set of names.
        let prior = self.memo.remove(&Key::EmittedArtifact);
        let regions: Vec<Option<String>> = files.iter().map(|file| file.region.clone()).collect();
        let loaded = prepared.solve_selected(
            files.iter().map(|file| (file.display_name.as_str(), file.source.as_str())),
            Some(skip),
            Some(&regions),
        );
        if let Some(checked) = &loaded.solver.checked_bodies {
            report.stats.checked = checked.iter().filter_map(|at| locations.get(at).cloned()).collect();
            report.stats.checked.sort();
        }
        if !loaded.errors.is_empty() {
            report.stats.executed += report.stats.checked.len() + 1;
            constant_cycles(&loaded.asts, &mut report.diagnostics);
            for e in loaded.errors { report.error("solve", format!("{e:?}")); }
            return;
        }

        let mut calls = self.calls.clone();
        let mut types = Map::new();
        calls.retain(|name, _| items.contains_key(name));
        for (i, ast) in loaded.asts.iter().enumerate() {
            for stmt in ast.own_stmts() {
                let StmtKind::Item(item) = stmt.kind() else { continue };
                let ItemKind::Function(f) = item.kind() else { continue };
                let Some(name) = locations.get(&(i, f.name.location.span.start)) else { continue };
                if report.stats.checked.binary_search(name).is_err() { continue; }
                if let Some(ty) = loaded.solver.node_ty(item.id()) {
                    types.insert(name.clone(), ty.to_string());
                }
                let deps = loaded.solver.body_reads(&f.body).into_iter()
                    .filter_map(|at| locations.get(&at).cloned()).collect();
                calls.insert(name.clone(), deps);
            }
        }
        // r[impl lina.meta.machines]
        // The solve passed. The solver resolved each name of each machine
        // member: keep the definition of each call site and the reads of
        // the state. This does not wait for the cycle test below, which is
        // about what the session can publish and not about the program.
        let mut defs = Map::new();
        for (i, ast) in loaded.asts.iter().enumerate() {
            for (at, key) in meta::definitions(ast) {
                defs.insert((i, at), (identities[i].clone(), key));
            }
        }
        self.machines.clear();
        for (i, ast) in loaded.asts.iter().enumerate() {
            for (key, facts) in meta::machine_facts(&loaded.solver, ast, &defs) {
                self.machines.insert((identities[i].clone(), key), facts);
            }
        }
        self.passed = Some(self.revision);
        self.cyclic = None;
        let inferred: Vec<(String, shared::Fx)> = loaded
            .solver
            .fn_effects
            .iter()
            .filter_map(|(dec, fx)| {
                let d = loaded.solver.decs.get(*dec)?;
                let name = locations.get(&(d.location.file_id, d.location.span.start))?;
                report
                    .stats
                    .checked
                    .binary_search(name)
                    .is_ok()
                    .then(|| (name.clone(), *fx))
            })
            .collect();
        let mut stack = Stack::default();
        for name in calls.keys() {
            stack.visit(name, &calls, "definition-cycle", &mut report.diagnostics);
        }
        if !report.diagnostics.is_empty() {
            report.stats.executed += report.stats.checked.len() + 1;
            // r[impl lina.meta.tables]
            // No artifact for a cycle. The tables still read the solve.
            let mut fx = self.fx.clone();
            fx.retain(|name, _| items.contains_key(name));
            fx.extend(inferred);
            self.cyclic = Some(Unpublished { calls, fx });
            return;
        }
        self.calls = calls;
        self.effects.retain(|name, _| items.contains_key(name));
        self.fx.retain(|name, _| items.contains_key(name));
        for (name, fx) in inferred {
            self.effects.insert(name.clone(), checks::volatile(fx));
            self.fx.insert(name, fx);
        }
        self.script_volatile = loaded
            .solver
            .script_effects
            .values()
            .any(|fx| checks::volatile(*fx));
        manifest.clear();
        self.read(&mut manifest, Key::ResolvedScope);
        for name in items.keys() {
            let query = Key::TypedItem(name.clone());
            if report.stats.checked.binary_search(name).is_ok() {
                let reads = self.body_inputs(name, &self.calls);
                let result = digest(format!("checked:{:?}:{reads:?}", types.get(name)));
                self.publish(query.clone(), reads, result, &mut report.stats);
            }
            self.read(&mut manifest, query);
        }
        if let Some(m) = prior { self.memo.insert(Key::EmittedArtifact, m); }
        let artifact = digest(format!("capillary-v1:{manifest:?}"));
        self.publish(Key::EmittedArtifact, manifest, artifact, &mut report.stats);
        report.artifact = Some(hex(artifact));
        report.stats.reused_defs = items.len().saturating_sub(report.stats.checked.len());
        let mut sources = Vec::new();
        let mut top = Set::new();
        for id in &identities {
            let index = &self.indexes[id].1;
            sources.extend(index.checks.iter().cloned());
            top.extend(index.mentions.iter().cloned());
        }
        self.checks = checks::plan(self, &items, &sources, &top);
        checks::report(self, &mut report.stats);
    }
}

/// For each item, the workspace definitions that share a name it mentions.
fn names(items: &Map<String, Item>) -> Map<String, Fingerprint> {
    let mut by_short = Map::<&str, Vec<&str>>::new();
    for (key, item) in items {
        by_short.entry(&item.short).or_default().push(key);
    }
    items
        .iter()
        .map(|(key, item)| {
            let found: Vec<_> = item
                .mentions
                .iter()
                .filter_map(|m| by_short.get(m.as_str()))
                .collect();
            (key.clone(), digest(format!("{found:?}")))
        })
        .collect()
}

// Unresolved constants have no DecId edge yet. On a failed solve retain
// the normal error and report any closed path among their initializers.
fn constant_cycles(asts: &[parse::Ast], errors: &mut Vec<Diagnostic>) {
    #[derive(Default)]
    struct Names(Set<String>);
    impl parse::Visitor for Names {
        fn ident(&mut self, ident: &parse::Ident) { self.0.insert(ident.lexeme.clone()); }
    }
    let mut graph = Map::new();
    for ast in asts {
        for stmt in ast.own_stmts() {
            let StmtKind::Item(item) = stmt.kind() else { continue };
            let ItemKind::Const(c) = item.kind() else { continue };
            let Some(id) = c.left.as_ident() else { continue };
            let mut names = Names::default();
            parse::walk_expr(&c.right, &mut names);
            graph.insert(id.lexeme.clone(), names.0);
        }
    }
    let mut stack = Stack::default();
    for name in graph.keys() { stack.visit(name, &graph, "definition-cycle", errors); }
}

fn hex(bytes: Fingerprint) -> String {
    blake3::Hash::from(bytes).to_hex().to_string()
}

/// Scope includes all non-function declarations. An inferred interface,
/// a constant that folds calls or a partial parse needs a whole solve.
fn index(i: usize, file: &IncludedFile) -> Index {
    let src = &file.source;
    let (ast, errors) = parse::inspect_module(&file.display_name, src);
    let mut full = !errors.is_empty();
    let mut rest = String::new();
    let mut previous = 0;
    let mut items = Map::new();
    let mut checks = Vec::new();
    let id = key(&file.display_name, &file.alias);
    for stmt in ast.own_stmts() {
        let StmtKind::Item(item) = stmt.kind() else { continue };
        let span = item.location().span;
        if let ItemKind::Tests(tests) = item.kind() {
            // A check names no definition, so its text stays out of the scope.
            let (Some(gap), Some(text)) =
                (src.get(previous..span.start), src.get(span.start..span.end))
            else {
                full = true;
                continue;
            };
            rest.push_str(gap);
            rest.push('\n');
            previous = span.end;
            for case in &tests.cases {
                let at = case.expr.location().span;
                let code = src.get(at.start..at.end).unwrap_or(text);
                let name = case.name.lexeme.clone();
                checks.push(checks::Source {
                    name,
                    text: tokens(code),
                    mentions: alpha::mentions(code),
                });
            }
            continue;
        }
        let ItemKind::Function(f) = item.kind() else {
            if !matches!(item.kind(), ItemKind::Use(_)) { full = true; }
            continue;
        };
        let body = f.body.location().span.start;
        let (Some(gap), Some(header), Some(code)) =
            (src.get(previous..span.start), src.get(span.start..body), src.get(body..span.end))
            else { full = true; continue };
        rest.push_str(gap);
        rest.push('\n');
        previous = span.end;
        full |= f.return_type.is_none() || f.parameters.iter().any(|p| p.annotation.is_none())
            || !f.wheres.is_empty() || !f.ensures.is_empty();
        let name = format!("{id}::{}", f.name.lexeme);
        let whole = &src[span.start..span.end];
        let params: Set<String> = f
            .parameters
            .iter()
            .filter_map(|p| match p.left.kind() {
                PatKind::Ident(ident) => Some(ident.lexeme.clone()),
                _ => None,
            })
            .collect();
        let entry = Item {
            at: (i, f.name.location.span.start),
            sig: alpha::signature(header),
            body: alpha::body(code, body, &f.body, &params).unwrap_or_else(|| tokens(code)),
            short: f.name.lexeme.clone(),
            mentions: alpha::mentions(whole),
        };
        if item.is_test() {
            let name = f.name.lexeme.clone();
            checks.push(checks::Source {
                name,
                text: tokens(whole),
                mentions: alpha::mentions(whole),
            });
        }
        if items.insert(name, entry).is_some() { full = true; }
    }
    rest.push_str(&src[previous..]);
    Index {
        residual: tokens(&rest),
        items,
        full,
        checks,
        mentions: alpha::mentions(&rest),
    }
}

impl Report {
    pub fn json(&self, stats: bool) -> String {
        use shared::json_string as quote;
        let list = |xs: &[String]| xs.iter().map(|s| quote(s)).collect::<Vec<_>>().join(",");
        let ds = self.diagnostics.iter().map(|d| format!(
            r#"{{"code":{},"path":[{}],"message":{}}}"#, quote(d.code), list(&d.path), quote(&d.message)
        )).collect::<Vec<_>>().join(",");
        let extra = if stats {
            let s = &self.stats;
            // r[impl lina.capillary.tooling]
            format!(concat!(r#","stats":{{"executed":{},"hits":{},"cutoffs":{},"cycles":{},"checked":[{}],"#,
                r#""reused_defs":{},"rechecked_defs":{},"cutoff_hits":{},"reused_checks":[{}],"rerun_checks":[{}]}}"#),
                s.executed, s.hits, s.cutoffs, s.cycles, list(&s.checked), s.reused_defs, s.checked.len(),
                s.cutoffs, list(&s.reused_checks), list(&s.rerun_checks))
        } else { String::new() };
        format!(r#"{{"ok":{},"artifact":{},"diagnostics":[{}]{}}}"#, self.artifact.is_some(),
            self.artifact.as_deref().map_or_else(|| "null".to_owned(), quote), ds, extra)
    }

    fn error(&mut self, code: &'static str, message: String) {
        self.diagnostics.push(Diagnostic { code, message, path: vec![] });
    }
    fn finish(mut self) -> Self {
        self.diagnostics.sort();
        self.diagnostics.dedup();
        self.stats.cycles = self.diagnostics.iter().filter(|d| d.code.ends_with("-cycle")).count();
        self
    }
}

fn failure(code: &'static str, message: String) -> Report {
    let mut report = Report::default();
    report.error(code, message);
    report
}
