//! File-relative `use "…"` for single-file runs (`lina run`/`lina check FILE`).
//!
//! A page host splices `use "kit";` from its page store. A script run from the
//! command line has no store, so the CLI resolves the name against the
//! script's own directory instead: `use "lib/json";` reads `lib/json.lina`
//! next to the file. Names that match no file stay the host's business, as
//! before (`use "img";` in a bot script still means the host page).
//!
//! Rules:
//! - A bare `use "kit";` is the flat splice: the kit's items join the
//!   includer's namespace, the same as the host splice.
//! - `use "kit" as k;` loads the kit as `module k;`, so its items are
//!   reachable as `k::name` and private items stay private (`pub` marks the
//!   API). The two forms can load the same file; each form loads it once.
//! - Each file loads once per form, however many files include it (dedup by
//!   canonical path).
//! - An include cycle is an error that names every file on the cycle.
//! - Dependencies come before the files that include them; the entry file
//!   is last.

use std::{
    fmt,
    path::{Path, PathBuf},
};

use parse::imports::{requests, ImportTarget, ImportWalk};

/// One file the include walk loaded, ready for [`crate::load_files`].
#[derive(Debug, Clone)]
pub struct IncludedFile {
    pub path: PathBuf,
    /// The name diagnostics show for the file.
    pub display_name: String,
    /// The source as the solver sees it (with `module k;` prepended for an
    /// `as k` include).
    pub source: String,
    /// `Some(k)` for a file loaded by `use "…" as k;`.
    pub alias: Option<String>,
    /// File-level region namespace assigned by [`slice_files`] for bare
    /// `use "…";` includes so sibling modules keep isolated `Graph`/`graph_of`
    /// items without prepending a line that would shift diagnostics.
    pub region: Option<String>,
}

/// Why the include walk stopped.
#[derive(Debug)]
pub enum IncludeError {
    Io(PathBuf, std::io::Error),
    /// `use "./x";` (an explicit relative path), a `page:` name or a
    /// `.memex` path that names no file — every candidate tried.
    Missing { from: PathBuf, spec: String, searched: Vec<PathBuf> },
    /// The files on the cycle, the first one repeated at the end.
    Cycle(Vec<PathBuf>),
}

impl fmt::Display for IncludeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IncludeError::Io(p, e) => write!(f, "{}: {e}", p.display()),
            IncludeError::Missing { from, spec, searched } => write!(
                f,
                "{}: `use \"{spec}\"` names no file (looked for {})",
                from.display(),
                searched
                    .iter()
                    .map(|p| format!("`{}`", p.display()))
                    .collect::<Vec<_>>()
                    .join(", ")
            ),
            IncludeError::Cycle(chain) => {
                let names: Vec<String> = chain.iter().map(|p| p.display().to_string()).collect();
                write!(f, "cyclic `use`: {}", names.join(" -> "))
            }
        }
    }
}

impl std::error::Error for IncludeError {}

/// The dirs a `use "page:<name>"` searches for `<name>.memex`, and a bare
/// name searches after its own dir: `MEMEX_PAGES_DIR` entries (a
/// `:`-separated dir list) first, then the `host/web/lessons` and `lessons`
/// dirs of every ancestor of the importing file and of the working dir —
/// the corpus the browser's page store mirrors.
fn page_dirs(dir: &Path) -> Vec<PathBuf> {
    let mut dirs: Vec<PathBuf> = vec![];
    if let Some(v) = std::env::var_os("MEMEX_PAGES_DIR") {
        dirs.extend(std::env::split_paths(&v));
    }
    let mut roots: Vec<PathBuf> = dir.ancestors().map(Path::to_path_buf).collect();
    if let Ok(cwd) = std::env::current_dir() {
        roots.extend(cwd.ancestors().map(Path::to_path_buf));
    }
    for a in roots {
        for d in [a.join("host/web/lessons"), a.join("lessons")] {
            if !dirs.contains(&d) {
                dirs.push(d);
            }
        }
    }
    dirs
}

pub(crate) fn resolve(from: &Path, spec: &str) -> Result<Option<PathBuf>, IncludeError> {
    let target = ImportTarget::new(spec);
    let dir = from.parent().unwrap_or(Path::new("."));
    let mut searched = Vec::new();
    let mut roots = Vec::new();
    if !target.named { roots.push(dir.to_owned()); }
    if !target.local { roots.extend(page_dirs(dir)); }
    for root in roots {
        for file in &target.files {
            let path = root.join(file);
            if path.is_file() { return Ok(Some(path)); }
            searched.push(path);
        }
    }
    if target.named || target.local {
        return Err(IncludeError::Missing { from: from.to_owned(), spec: spec.to_owned(), searched });
    }
    Ok(None)
}

struct Walk {
    graph: ImportWalk<PathBuf>,
    out: Vec<IncludedFile>,
}

impl Walk {
    fn visit(
        &mut self,
        path: &Path,
        canon: PathBuf,
        source: String,
        alias: Option<String>,
    ) -> Result<(), IncludeError> {
        if !self.graph.enter(canon.clone(), alias.as_deref()).map_err(IncludeError::Cycle)? {
            return Ok(());
        }
        let source = if path.extension().is_some_and(|e| e == "memex") { memex_code(&source) } else { source };
        let display_name = path.to_string_lossy().into_owned();
        for req in requests(&source) {
            if req.embed { continue; }
            let Some(file) = resolve(&canon, &req.name)? else { continue };
            let dep_canon = std::fs::canonicalize(&file).map_err(|e| IncludeError::Io(file.clone(), e))?;
            let dep_src = std::fs::read_to_string(&file).map_err(|e| IncludeError::Io(file.clone(), e))?;
            self.visit(&file, dep_canon, dep_src, req.alias)?;
        }
        self.graph.leave();
        let source = match &alias {
            // on the kit's first line, so its line numbers stay as written
            Some(k) => format!("module {k}; {source}"),
            None => source,
        };
        self.out.push(IncludedFile { path: path.to_path_buf(), display_name, source, alias, region: None });
        Ok(())
    }
}

/// Walks `entry`'s file-relative `use "…"` lines and returns every file to
/// load, dependencies first and `entry` (with `entry_source`) last.
// r[impl lina.use.file]
pub fn include_files(entry: &Path, entry_source: String) -> Result<Vec<IncludedFile>, IncludeError> {
    let canon = std::fs::canonicalize(entry).map_err(|e| IncludeError::Io(entry.to_path_buf(), e))?;
    include_entry(entry, canon, entry_source)
}

/// A snippet has a display name but no file to canonicalize. Its imports
/// still resolve against the working directory and use real file identities.
pub fn include_virtual(entry: &Path, source: String) -> Result<Vec<IncludedFile>, IncludeError> {
    include_entry(entry, entry.to_owned(), source)
}

fn include_entry(entry: &Path, canon: PathBuf, entry_source: String) -> Result<Vec<IncludedFile>, IncludeError> {
    let mut walk = Walk { graph: ImportWalk::new(), out: Vec::new() };
    walk.visit(entry, canon, entry_source, None)?;
    // Analyze the entire program after dependency discovery. This lets
    // a check use a suffix declared by another page. The slice preserves
    // byte offsets, so each file still has its own diagnostic source.
    slice_files(&mut walk.out);
    Ok(walk.out)
}

pub(crate) fn slice_files(files: &mut [IncludedFile]) {
    if files.len() > 1 {
        let total_files = files.len();
        let mut program = String::new();
        let mut ranges = Vec::new();
        let mut seen_regions: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        let mut stem_counts: std::collections::HashMap<String, usize> =
            std::collections::HashMap::new();
        for (i, file) in files.iter().enumerate() {
            if i + 1 < total_files && file.alias.is_none() {
                let stem = file
                    .path
                    .file_stem()
                    .and_then(|p| p.to_str())
                    .unwrap_or("module")
                    .to_owned();
                *stem_counts.entry(stem).or_insert(0) += 1;
            }
        }
        for (i, file) in files.iter_mut().enumerate() {
            let name = if i + 1 == total_files {
                file.region = Some(String::new());
                String::new()
            } else if file.alias.is_some() {
                file.region = None;
                file.path
                    .file_stem()
                    .and_then(|p| p.to_str())
                    .unwrap_or("module")
                    .to_owned()
            } else {
                let stem = file
                    .path
                    .file_stem()
                    .and_then(|p| p.to_str())
                    .unwrap_or("module")
                    .to_owned();
                let mut candidate = if stem_counts.get(&stem).copied().unwrap_or(0) > 1 {
                    match file
                        .path
                        .parent()
                        .and_then(|p| p.file_name())
                        .and_then(|p| p.to_str())
                    {
                        Some(parent) if !parent.is_empty() => format!("{parent}_{stem}"),
                        _ => stem,
                    }
                } else {
                    stem
                };
                let count = seen_regions.entry(candidate.clone()).or_insert(0);
                *count += 1;
                if *count > 1 {
                    candidate = format!("{candidate}_{}", *count);
                }
                file.region = Some(candidate.clone());
                candidate
            };
            program.push_str(&parse::imports::page_mark(&name));
            let start = program.len();
            program.push_str(&file.source);
            ranges.push(start..program.len());
            program.push_str("\n\n");
        }
        let sliced = parse::imports::slice(&program);
        for (file, range) in files.iter_mut().zip(ranges) {
            file.source = sliced[range].to_owned();
        }
    }
}

/// A `.memex` file as an importable module: its code cards' text
/// (```lina|mimas|mim|exercise fences) concatenated, prose and the other
/// card kinds left out). Only the entry page keeps its tests.
// r[impl lina.use.memex.module]
pub(crate) fn memex_code(source: &str) -> String {
    const CODE_FENCES: [&str; 4] = ["lina", "mimas", "mim", "exercise"];
    let lines: Vec<&str> = source.lines().collect();
    let mut cards: Vec<String> = vec![];
    let mut i = 0;
    while i < lines.len() {
        let t = lines[i].trim();
        if let Some(kind) = t.strip_prefix("```") {
            if CODE_FENCES.contains(&kind) {
                i += 1;
                let mut card: Vec<&str> = vec![];
                let mut answer = false;
                while i < lines.len() && lines[i].trim() != "```" {
                    let line = lines[i];
                    answer |= kind == "exercise" && line.trim_end() == "---- answer";
                    if !answer && !line.starts_with("---- lines") && !line.starts_with("---- width") {
                        card.push(line);
                    }
                    i += 1;
                }
                cards.push(card.join("\n"));
            }
        }
        i += 1;
    }
    cards.join("\n\n")
}

#[test]
fn dimensions_cross_file_boundaries() {
    let lib = api::Library::default();
    let beam = "fn beam(w: N/m) -> N/m { w }";
    let bad = "let load = beam(320kg/m);";
    let inline = format!("{beam}\n{bad}");
    for files in [vec![("inline", inline.as_str())], vec![("kit", beam), ("main", bad)]] {
        let errors = crate::load_files(files, &lib).errors;
        let msg = format!("{errors:?}");
        assert!(msg.contains("argument `w` of `beam`"), "{msg}");
    }
}
