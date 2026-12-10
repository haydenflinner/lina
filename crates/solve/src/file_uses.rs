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
    /// `use "./x";` (an explicit relative path) that names no file.
    Missing { from: PathBuf, spec: String, searched: PathBuf },
    /// The files on the cycle, the first one repeated at the end.
    Cycle(Vec<PathBuf>),
}

impl fmt::Display for IncludeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            IncludeError::Io(p, e) => write!(f, "{}: {e}", p.display()),
            IncludeError::Missing { from, spec, searched } => write!(
                f,
                "{}: `use \"{spec}\"` names no file (looked for `{}`)",
                from.display(),
                searched.display()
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

/// The file `spec` names from `dir`: `dir/spec` when it carries a Lina
/// extension, else `dir/spec.lina`.
fn candidate(dir: &Path, spec: &str) -> PathBuf {
    let direct = dir.join(spec);
    let has_ext = matches!(
        direct.extension().and_then(|e| e.to_str()),
        Some("lina" | "mimas" | "mim")
    );
    if has_ext { direct } else { dir.join(format!("{spec}.lina")) }
}

fn is_explicit_relative(spec: &str) -> bool {
    spec.starts_with("./") || spec.starts_with("../")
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
            let file = candidate(&dir, &req.spec);
            if !file.is_file() {
                if is_explicit_relative(&req.spec) {
                    return Err(IncludeError::Missing {
                        from: path.to_path_buf(),
                        spec: req.spec,
                        searched: file,
                    });
                }
                // no file by that name: a host page name, left to the host
                continue;
            }
            let dep_canon = std::fs::canonicalize(&file).map_err(|e| IncludeError::Io(file.clone(), e))?;
            let dep_src = std::fs::read_to_string(&file).map_err(|e| IncludeError::Io(file.clone(), e))?;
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
