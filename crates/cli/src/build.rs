use api::{Intrinsic, NativeId};
use parse::{Ast, Stmt};
use solve::{Error as SolveError, Solver};
use std::{collections::HashMap, path::Path};

pub fn solve(path: &Path) -> (vm::Vm, SolveSummary) {
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);

    let mut files: Vec<(String, String)> = vec![];
    let mut io_errors: Vec<std::io::Error> = vec![];
    let mut lines_parsed = 0;
    let mut has_main = false;

    if path.is_dir() {
        // Odin-style directory package loading: 1 directory = 1 flat namespace
        // across all `*.mimas` and `*.mim` files, with explicit cross-package
        // imports and strict cycle rejection.
        match solve::packages::load_package_dir(path) {
            Ok(graph) => {
                for pf in graph.files {
                    if pf.package.is_none()
                        && pf.path.file_stem().and_then(|n| n.to_str()) == Some("main")
                    {
                        has_main = true;
                    }
                    lines_parsed += pf.source.lines().count();
                    files.push((pf.display_name, pf.source));
                }
            }
            Err(e) => {
                io_errors.push(std::io::Error::other(e.to_string()));
            }
        }
    } else {
        // Single-file mode: preserve `.mim`, `.mimas`, and `.cpp` transpilation.
        let mimas = match std::fs::read_to_string(path) {
            Ok(mimas) => Some(mimas),
            Err(e) => {
                io_errors.push(std::io::Error::new(
                    e.kind(),
                    format!("{}: {e}", path.display()),
                ));
                None
            }
        };
        if let Some(mimas) = mimas {
            let is_cpp = path.extension().is_some_and(|e| {
                ["cpp", "cc", "cxx", "c++", "hpp", "hxx"].contains(&e.to_string_lossy().as_ref())
            });
            let mimas = if is_cpp {
                match cpp::transpile(&mimas) {
                    Ok(out) => {
                        for diag in &out.diagnostics {
                            eprintln!("{diag}");
                        }
                        Some(out.source)
                    }
                    Err(e) => {
                        io_errors.push(std::io::Error::new(
                            std::io::ErrorKind::InvalidData,
                            format!("{}: {e}", path.display()),
                        ));
                        None
                    }
                }
            } else {
                Some(mimas)
            };
            if let Some(mimas) = mimas {
                // `use "./kit";` pulls a sibling file's definitions in ahead of
                // this one, the way a page include does in the lit host.
                let (includes, errs) = file_includes(path, &mimas);
                io_errors.extend(errs);
                for (name, text) in includes {
                    lines_parsed += text.lines().count();
                    files.push((name, text));
                }
                lines_parsed += mimas.lines().count();
                files.push((path.to_str().unwrap().to_string(), mimas));
            }
        }
    }
    let _ = has_main;

    let loaded = solve::load_files(
        files
            .iter()
            .map(|(name, text)| (name.as_str(), text.as_str())),
        &library,
    );
    let stmts = loaded
        .shipped_asts
        .iter()
        .cloned()
        .chain(loaded.asts.into_iter())
        .flat_map(Ast::unpack)
        .collect();

    let summary = SolveSummary {
        sources: loaded.sources,
        errors: loaded.errors,
        warnings: loaded.warnings,
        io_errors,
        lines_parsed,
        stmts,
        solver: loaded.solver,
        intrinsics: library.intrinsics().iter().map(|(a, b)| (*a, *b)).collect(),
    };
    (vm, summary)
}

pub struct SolveSummary {
    pub sources: vm::Sources,
    pub errors: Vec<SolveError>,
    /// Non-fatal lint diagnostics from the grades pass -- the solve
    /// succeeded, these render as warnings.
    pub warnings: Vec<miette::Report>,
    pub io_errors: Vec<std::io::Error>,
    pub lines_parsed: usize,
    pub stmts: Vec<Stmt>,
    pub solver: Solver,
    pub intrinsics: HashMap<NativeId, Intrinsic>,
}

impl SolveSummary {
    pub fn had_errors(&self) -> bool {
        !self.errors.is_empty() || !self.io_errors.is_empty()
    }

    pub fn into_compilation(
        self,
    ) -> (Vec<Stmt>, Solver, vm::Sources, HashMap<NativeId, Intrinsic>) {
        (self.stmts, self.solver, self.sources, self.intrinsics)
    }
}

/// The files a single-file script includes with `use "…";`, dependencies
/// first, each once, as `(display name, source)`.
///
/// A use names a file relative to the file that holds it: `use "kit";` reads
/// a sibling `kit.lina` (or `kit.mim` / `kit.mimas`), and `use
/// "../../tools/lib/cdp";` reads that path with the same suffixes. A name
/// that already ends in `.lina`, `.mim` or `.mimas` is read as written.
/// The included files share the script's flat namespace, as a directory
/// package's files do. A bare name with no file behind it is left alone: in
/// the lit host it names a page, which the CLI cannot see. A `./` or `../`
/// path with no file behind it is an error, because only a file can be
/// meant.
// r[impl lina.use.file]
pub fn file_includes(root: &Path, root_src: &str) -> (Vec<(String, String)>, Vec<std::io::Error>) {
    fn candidates(dir: &Path, page: &str) -> Vec<std::path::PathBuf> {
        let has_ext = Path::new(page)
            .extension()
            .and_then(|e| e.to_str())
            .is_some_and(|e| matches!(e, "lina" | "mim" | "mimas"));
        if has_ext {
            vec![dir.join(page)]
        } else {
            ["lina", "mim", "mimas"]
                .iter()
                .map(|ext| dir.join(format!("{page}.{ext}")))
                .collect()
        }
    }
    fn visit(
        file: &Path,
        src: &str,
        seen: &mut std::collections::HashSet<std::path::PathBuf>,
        out: &mut Vec<(String, String)>,
        errs: &mut Vec<std::io::Error>,
    ) {
        let dir = file.parent().map(Path::to_path_buf).unwrap_or_default();
        for site in hash::use_sites(src) {
            let page = site.page.as_str();
            let found = candidates(&dir, page).into_iter().find(|c| c.is_file());
            let Some(found) = found else {
                if page.starts_with("./") || page.starts_with("../") || page.starts_with('/') {
                    errs.push(std::io::Error::new(
                        std::io::ErrorKind::NotFound,
                        format!(
                            "{}: use \"{page}\": no file {}.lina (paths are relative to this file)",
                            file.display(),
                            dir.join(page).display()
                        ),
                    ));
                }
                continue;
            };
            let canon = std::fs::canonicalize(&found).unwrap_or(found.clone());
            if !seen.insert(canon) {
                continue;
            }
            match std::fs::read_to_string(&found) {
                Ok(text) => {
                    visit(&found, &text, seen, out, errs);
                    out.push((found.to_string_lossy().into_owned(), text));
                }
                Err(e) => errs.push(std::io::Error::new(
                    e.kind(),
                    format!("{}: {e}", found.display()),
                )),
            }
        }
    }
    let mut seen = std::collections::HashSet::new();
    if let Ok(c) = std::fs::canonicalize(root) {
        seen.insert(c);
    }
    let mut out = Vec::new();
    let mut errs = Vec::new();
    visit(root, root_src, &mut seen, &mut out, &mut errs);
    (out, errs)
}
