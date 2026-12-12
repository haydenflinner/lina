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
    collections::HashSet,
    fmt,
    path::{Path, PathBuf},
};

use parse::{HostImports, ItemKind, StmtKind, item::Use};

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

/// One `use "…"` line in a file: the quoted name and its `as` alias.
struct Request {
    spec: String,
    alias: Option<String>,
}

fn requests(name: &str, src: &str) -> Vec<Request> {
    let (ast, _errors) = parse::parse_file_extending(src, 0, name, [false; 3]);
    let mut out = Vec::new();
    for stmt in ast.own_stmts() {
        let StmtKind::Item(item) = stmt.kind() else { continue };
        let ItemKind::Use(Use::Host(host)) = item.kind() else { continue };
        if host.embed {
            continue;
        }
        let alias = match &host.imports {
            None => None,
            Some(HostImports::Default(alias)) => Some(alias.lexeme.clone()),
            // `::{…}` and `::* as ns` are TypeScript-module imports (tsgen).
            Some(_) => continue,
        };
        out.push(Request { spec: host.name.clone(), alias });
    }
    out
}

/// The files `spec` can name from `dir`, first hit wins: `dir/spec` when it
/// carries a Lina or `.memex` extension, else `dir/spec.lina` then
/// `dir/spec.memex` (a literate page imports as a module — see
/// [`memex_module`]).
fn candidates(dir: &Path, spec: &str) -> Vec<PathBuf> {
    let direct = dir.join(spec);
    let has_ext = matches!(
        direct.extension().and_then(|e| e.to_str()),
        Some("lina" | "mimas" | "mim" | "memex")
    );
    if has_ext {
        vec![direct]
    } else {
        vec![
            dir.join(format!("{spec}.lina")),
            dir.join(format!("{spec}.memex")),
        ]
    }
}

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

fn is_explicit_relative(spec: &str) -> bool {
    spec.starts_with("./") || spec.starts_with("../")
}

fn has_memex_ext(spec: &str) -> bool {
    Path::new(spec)
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e == "memex")
}

/// Every file `page_dirs` offers for a page name: `<dir>/<name>.memex`.
fn page_candidates(dirs: &[PathBuf], name: &str) -> Vec<PathBuf> {
    dirs.iter().map(|d| d.join(format!("{name}.memex"))).collect()
}

struct Walk {
    /// The files being visited, outermost first, for the cycle report.
    stack: Vec<PathBuf>,
    /// (canonical path, alias) pairs already loaded.
    done: HashSet<(PathBuf, Option<String>)>,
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
        if let Some(pos) = self.stack.iter().position(|p| p == &canon) {
            let mut chain = self.stack[pos..].to_vec();
            chain.push(canon);
            return Err(IncludeError::Cycle(chain));
        }
        let key = (canon.clone(), alias.clone());
        if self.done.contains(&key) {
            return Ok(());
        }
        self.stack.push(canon.clone());
        let dir = canon.parent().map(Path::to_path_buf).unwrap_or_default();
        let display_name = path.to_string_lossy().into_owned();
        for req in requests(&display_name, &source) {
            let spec = req.spec.as_str();
            // `page:<name>` names a corpus page by stem; a bare name falls
            // back to the page dirs after its own dir (the browser's
            // `use "x"` names a page — same search). `./`, `../`, `/` and
            // suffixed specs stay file-relative.
            let mut searched = if let Some(name) = spec.strip_prefix("page:") {
                page_candidates(&page_dirs(&dir), name)
            } else {
                candidates(&dir, spec)
            };
            let mut file = searched.iter().find(|c| c.is_file()).cloned();
            if file.is_none()
                && !spec.starts_with("page:")
                && !is_explicit_relative(spec)
                && !spec.starts_with('/')
            {
                let extra: Vec<PathBuf> = page_dirs(&dir)
                    .iter()
                    .flat_map(|d| {
                        [
                            d.join(format!("{spec}.memex")),
                            d.join(format!("{spec}.lina")),
                        ]
                    })
                    .collect();
                file = extra.iter().find(|c| c.is_file()).cloned();
                searched.extend(extra);
            }
            let Some(file) = file else {
                if spec.starts_with("page:")
                    || is_explicit_relative(spec)
                    || spec.starts_with('/')
                    || has_memex_ext(spec)
                {
                    return Err(IncludeError::Missing {
                        from: path.to_path_buf(),
                        spec: req.spec,
                        searched,
                    });
                }
                // no file by that name: a host page name, left to the host
                continue;
            };
            let dep_canon = std::fs::canonicalize(&file).map_err(|e| IncludeError::Io(file.clone(), e))?;
            let dep_src = std::fs::read_to_string(&file).map_err(|e| IncludeError::Io(file.clone(), e))?;
            // a .memex page enters as a module: code cards only, checks cut
            let dep_src = if file
                .extension()
                .and_then(|e| e.to_str())
                .is_some_and(|e| e == "memex")
            {
                memex_module(&dep_src)
            } else {
                dep_src
            };
            self.visit(&file, dep_canon, dep_src, req.alias)?;
        }
        self.stack.pop();
        self.done.insert(key);
        let source = match &alias {
            // on the kit's first line, so its line numbers stay as written
            Some(k) => format!("module {k}; {source}"),
            None => source,
        };
        self.out.push(IncludedFile { path: path.to_path_buf(), display_name, source, alias });
        Ok(())
    }
}

/// Walks `entry`'s file-relative `use "…"` lines and returns every file to
/// load, dependencies first and `entry` (with `entry_source`) last.
// r[impl lina.use.file]
pub fn include_files(entry: &Path, entry_source: String) -> Result<Vec<IncludedFile>, IncludeError> {
    let canon = std::fs::canonicalize(entry).map_err(|e| IncludeError::Io(entry.to_path_buf(), e))?;
    let mut walk = Walk { stack: Vec::new(), done: HashSet::new(), out: Vec::new() };
    walk.visit(entry, canon, entry_source, None)?;
    Ok(walk.out)
}

/// A `.memex` file as an importable module: its code cards' text
/// (```lina|mimas|mim|exercise fences) concatenated, prose and the other
/// card kinds left out, with top-level `check` statements cut — a page's
/// own tests are not exports.
// r[impl lina.use.memex.module]
fn memex_module(source: &str) -> String {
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
                while i < lines.len() && lines[i].trim() != "```" {
                    card.push(lines[i]);
                    i += 1;
                }
                cards.push(card.join("\n"));
            }
        }
        i += 1;
    }
    strip_top_checks(&cards.join("\n\n"))
}

/// `src` minus the lines its top-level `check` statements occupy — parsed
/// spans, widened to whole lines, so a `check` that wrapped over
/// continuations goes entirely. Unparseable source passes through.
fn strip_top_checks(src: &str) -> String {
    use shared::Located;
    let (ast, _errors) = parse::parse_file_extending(src, 0, "memex", [false; 3]);
    let mut spans: Vec<(usize, usize)> = ast
        .own_stmts()
        .iter()
        .filter_map(|s| {
            let StmtKind::Item(item) = s.kind() else {
                return None;
            };
            matches!(item.kind(), ItemKind::Tests(_)).then(|| {
                let span = item.location().span;
                (span.start, span.end)
            })
        })
        .collect();
    if spans.is_empty() {
        return src.to_string();
    }
    spans.sort_unstable();
    let bytes = src.as_bytes();
    let mut out = String::with_capacity(src.len());
    let mut at = 0;
    for (start, end) in spans {
        let mut s = start.min(src.len());
        while s > 0 && bytes[s - 1] != b'\n' {
            s -= 1;
        }
        if s < at {
            s = at;
        }
        let mut e = end.min(src.len());
        while e < src.len() && bytes[e] != b'\n' {
            e += 1;
        }
        if e < src.len() {
            e += 1;
        }
        out.push_str(&src[at..s]);
        at = e;
    }
    out.push_str(&src[at..]);
    out
}
