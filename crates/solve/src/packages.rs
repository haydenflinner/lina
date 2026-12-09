//! Odin-style directory package loader for Mimas.
//!
//! Physical package rules:
//! - One directory = one flat package namespace across all direct `*.mimas` and
//!   `*.mim` files in that directory (zero `mod.rs` / `index.mimas` boilerplate).
//! - Sibling files in the same directory see all declarations in the package
//!   without explicit re-exports or `use` glue.
//! - Cross-package dependencies are explicit (`use "./math";`, `use "../util";`,
//!   `use math;`, `use math::Vec2;`, `use math::{A, B};`, `use math::*;`).
//! - Package dependency graphs are strictly acyclic: any cycle (`a -> b -> a`)
//!   fails immediately with [`PackageError::Cycle`] naming the full cycle path.
//! - Single-file `.mimas`/`.mim` scripts and `.lit` `use "page"` host includes
//!   remain 100% backward compatible.

use std::{
    collections::{HashMap, HashSet},
    fmt,
    path::{Path, PathBuf},
};

use api::Library;
use parse::{ItemKind, StmtKind, item::Use};

/// One source file assembled from an Odin-style directory package graph.
#[derive(Debug, Clone)]
pub struct PackageFile {
    pub path: PathBuf,
    /// `None` for the root entry package (flat root namespace); `Some(pkg)` for
    /// imported directory packages.
    pub package: Option<String>,
    pub display_name: String,
    pub source: String,
}

/// Complete, topologically sorted, cycle-free package graph rooted at a directory.
#[derive(Debug, Clone)]
pub struct LoadedPackageGraph {
    pub root_package: String,
    /// Package names in topological order (dependencies before dependents).
    pub packages: Vec<String>,
    pub files: Vec<PackageFile>,
}

/// Errors produced while loading an Odin-style directory package graph.
#[derive(Debug)]
pub enum PackageError {
    Io(std::io::Error),
    NotADirectory(PathBuf),
    EmptyPackage(PathBuf),
    MissingPackage {
        from: String,
        spec: String,
        searched: PathBuf,
    },
    /// Cyclic package import chain, e.g. `["a", "b", "a"]`.
    Cycle(Vec<String>),
}

impl fmt::Display for PackageError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            PackageError::Io(e) => write!(f, "{e}"),
            PackageError::NotADirectory(p) => {
                write!(f, "package path `{}` is not a directory", p.display())
            }
            PackageError::EmptyPackage(p) => {
                write!(
                    f,
                    "package directory `{}` contains no `.lina`, `.mimas`, or `.mim` files",
                    p.display()
                )
            }
            PackageError::MissingPackage {
                from,
                spec,
                searched,
            } => write!(
                f,
                "package `{from}` imports `{spec}`, but `{}` is not a package directory",
                searched.display()
            ),
            PackageError::Cycle(chain) => {
                write!(f, "cyclic package import: {}", chain.join(" -> "))
            }
        }
    }
}

impl std::error::Error for PackageError {}

impl From<std::io::Error> for PackageError {
    fn from(e: std::io::Error) -> Self {
        Self::Io(e)
    }
}

fn is_mimas_source(path: &Path) -> bool {
    path.is_file()
        && matches!(
            path.extension().and_then(|e| e.to_str()),
            Some("lina" | "mimas" | "mim")
        )
}

/// Direct `.mimas` / `.mim` files in `dir`, sorted deterministically by filename.
pub fn direct_package_files(dir: &Path) -> Result<Vec<PathBuf>, std::io::Error> {
    let mut out = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let path = entry.path();
        if is_mimas_source(&path) {
            out.push(path);
        }
    }
    out.sort();
    Ok(out)
}

fn is_package_dir(dir: &Path) -> bool {
    dir.is_dir() && direct_package_files(dir).is_ok_and(|fs| !fs.is_empty())
}

fn package_name_for_dir(dir: &Path) -> String {
    let raw = dir
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("pkg");
    let mut name = String::with_capacity(raw.len());
    for (i, ch) in raw.chars().enumerate() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            if i == 0 && ch.is_ascii_digit() {
                name.push('_');
            }
            name.push(ch);
        } else {
            name.push('_');
        }
    }
    if name.is_empty() {
        "pkg".into()
    } else {
        name
    }
}

/// A package import discovered in a source file.
#[derive(Debug, Clone)]
struct DiscoveredImport {
    /// Original import specifier (`"./math"`, `"../util"`, or `"math"`).
    spec: String,
    /// True if written as a quoted path (`use "./math";`), which requires
    /// resolving as a directory package and rewriting to `use <pkg_name>;`.
    is_path_use: bool,
    /// Byte span in the source file for rewriting quoted directory imports.
    rewrite_span: Option<(usize, usize)>,
}

/// Extract explicit package imports from one source file using Mimas's own parser.
fn scan_imports(name: &str, src: &str) -> (bool, Vec<DiscoveredImport>) {
    let (ast, _errors) = parse::parse_file_extending(src, 0, name, [false; 3]);
    let mut has_explicit_module = false;
    let mut imports = Vec::new();

    for stmt in ast.own_stmts() {
        match stmt.kind() {
            StmtKind::Module(_) => {
                has_explicit_module = true;
            }
            StmtKind::Item(item) => {
                let ItemKind::Use(us) = item.kind() else {
                    continue;
                };
                match us {
                    Use::Host(host) if !host.embed => {
                        let is_rel = host.name.starts_with("./") || host.name.starts_with("../");
                        // Record span of the quoted literal `"..."` inside this `use` stmt
                        // so we can rewrite `use "./math";` -> `use math;`.
                        let stmt_span = shared::Located::location(stmt).span;
                        let start = (stmt_span.start as usize).min(src.len());
                        let end = (stmt_span.end as usize).min(src.len());
                        let slice = &src[start..end];
                        let quoted = format!("\"{}\"", host.name);
                        let rewrite_span = slice.find(&quoted).map(|rel| {
                            let s = start + rel;
                            (s, s + quoted.len())
                        });
                        imports.push(DiscoveredImport {
                            spec: host.name.clone(),
                            is_path_use: is_rel,
                            rewrite_span,
                        });
                    }
                    Use::Singular(path, item_ident) => {
                        let head = path
                            .first()
                            .map(|i| i.lexeme.as_str())
                            .unwrap_or(item_ident.lexeme.as_str());
                        if head != "std" {
                            imports.push(DiscoveredImport {
                                spec: head.to_string(),
                                is_path_use: false,
                                rewrite_span: None,
                            });
                        }
                    }
                    Use::Multi(path, _) | Use::All(path) => {
                        if let Some(first) = path.first()
                            && first.lexeme != "std"
                        {
                            imports.push(DiscoveredImport {
                                spec: first.lexeme.clone(),
                                is_path_use: false,
                                rewrite_span: None,
                            });
                        }
                    }
                    _ => {}
                }
            }
            _ => {}
        }
    }

    (has_explicit_module, imports)
}

/// Resolve an import specifier relative to `pkg_dir` (and `root_dir`).
fn resolve_import_dir(
    pkg_dir: &Path,
    root_dir: &Path,
    imp: &DiscoveredImport,
) -> Result<Option<PathBuf>, PackageError> {
    if imp.is_path_use {
        let candidate = pkg_dir.join(&imp.spec);
        if is_package_dir(&candidate) {
            return Ok(Some(std::fs::canonicalize(&candidate)?));
        }
        return Err(PackageError::MissingPackage {
            from: package_name_for_dir(pkg_dir),
            spec: imp.spec.clone(),
            searched: candidate,
        });
    }
    // Non-relative `use math;` / `use "math";`: check `<pkg_dir>/<spec>` first,
    // then `<root_dir>/<spec>`, then sibling `<pkg_dir>/../<spec>`.
    for base in [Some(pkg_dir), Some(root_dir), pkg_dir.parent()] {
        let Some(base) = base else { continue };
        let candidate = base.join(&imp.spec);
        if is_package_dir(&candidate) {
            return Ok(Some(std::fs::canonicalize(&candidate)?));
        }
    }
    Ok(None)
}

struct Loader {
    root_dir: PathBuf,
    visiting: Vec<(PathBuf, String)>,
    visited: HashSet<PathBuf>,
    pkg_names: HashMap<PathBuf, String>,
    packages_order: Vec<String>,
    files: Vec<PackageFile>,
}

impl Loader {
    fn visit_dir(&mut self, dir: &Path, is_root: bool) -> Result<String, PackageError> {
        let canon = std::fs::canonicalize(dir)?;
        let pkg_name = self
            .pkg_names
            .entry(canon.clone())
            .or_insert_with(|| package_name_for_dir(&canon))
            .clone();

        if let Some(pos) = self.visiting.iter().position(|(p, _)| p == &canon) {
            let mut chain: Vec<String> = self.visiting[pos..]
                .iter()
                .map(|(_, n)| n.clone())
                .collect();
            chain.push(pkg_name);
            return Err(PackageError::Cycle(chain));
        }
        if self.visited.contains(&canon) {
            return Ok(pkg_name);
        }

        let file_paths = direct_package_files(&canon)?;
        if file_paths.is_empty() {
            return Err(PackageError::EmptyPackage(canon));
        }

        self.visiting.push((canon.clone(), pkg_name.clone()));

        let mut prepared_files = Vec::with_capacity(file_paths.len());
        for file_path in file_paths {
            let raw_src = std::fs::read_to_string(&file_path)?;
            let display_name = file_path.to_string_lossy().into_owned();
            let (has_explicit_module, imports) = scan_imports(&display_name, &raw_src);

            let mut rewrites: Vec<(usize, usize, String)> = Vec::new();
            for imp in imports {
                if let Some(dep_dir) = resolve_import_dir(&canon, &self.root_dir, &imp)? {
                    let dep_name = self.visit_dir(&dep_dir, false)?;
                    if let Some((s, e)) = imp.rewrite_span {
                        rewrites.push((s, e, dep_name));
                    }
                }
            }

            // Apply quoted-path rewrites from back to front so byte offsets stay valid.
            let mut final_src = raw_src;
            rewrites.sort_by(|a, b| b.0.cmp(&a.0));
            for (s, e, replacement) in rewrites {
                final_src.replace_range(s..e, &replacement);
            }

            // Imported directory packages share one flat module namespace named after
            // their directory unless the file already declared an explicit `module`.
            let package = if is_root {
                None
            } else {
                if !has_explicit_module {
                    final_src = format!("module {pkg_name};\n{final_src}");
                }
                Some(pkg_name.clone())
            };

            prepared_files.push(PackageFile {
                path: file_path,
                package,
                display_name,
                source: final_src,
            });
        }

        self.visiting.pop();
        self.visited.insert(canon);
        self.packages_order.push(pkg_name.clone());
        self.files.extend(prepared_files);
        Ok(pkg_name)
    }
}

/// Load an Odin-style directory package rooted at `root_dir`, recursively
/// resolving all explicit cross-package imports and rejecting cycles.
pub fn load_package_dir(root_dir: &Path) -> Result<LoadedPackageGraph, PackageError> {
    if !root_dir.is_dir() {
        return Err(PackageError::NotADirectory(root_dir.to_path_buf()));
    }
    let canon_root = std::fs::canonicalize(root_dir)?;
    let mut loader = Loader {
        root_dir: canon_root.clone(),
        visiting: Vec::new(),
        visited: HashSet::new(),
        pkg_names: HashMap::new(),
        packages_order: Vec::new(),
        files: Vec::new(),
    };
    let root_package = loader.visit_dir(&canon_root, true)?;
    Ok(LoadedPackageGraph {
        root_package,
        packages: loader.packages_order,
        files: loader.files,
    })
}

/// Load and solve an Odin-style directory package graph against `library`.
pub fn solve_package_dir(
    root_dir: &Path,
    library: &Library<()>,
) -> Result<crate::Loaded, PackageError> {
    let graph = load_package_dir(root_dir)?;
    let loaded = crate::load_files(
        graph
            .files
            .iter()
            .map(|f| (f.display_name.as_str(), f.source.as_str())),
        library,
    );
    Ok(loaded)
}
