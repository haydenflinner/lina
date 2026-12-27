use api::{Intrinsic, NativeId};
use parse::{Ast, Stmt};
use shared::Located;
use solve::{Error as SolveError, Solver};
use std::{collections::HashMap, path::Path};

const STDLIB_IMAGE_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/stdlib_image.bin"));
const STDLIB_IMAGE_BUILD_FP: &str = env!("LINA_STDLIB_IMAGE_BUILD_FP");
const STDLIB_IMAGE_FEATURES_MASK: &str = env!("LINA_STDLIB_IMAGE_FEATURES_MASK");

fn ensure_stdlib_image_registered() {
    if STDLIB_IMAGE_BYTES.is_empty() {
        return;
    }
    if let (Ok(fp), Ok(mask)) = (
        STDLIB_IMAGE_BUILD_FP.parse::<u64>(),
        STDLIB_IMAGE_FEATURES_MASK.parse::<u64>(),
    ) {
        solve::register_stdlib_image(STDLIB_IMAGE_BYTES, fp, mask);
    }
}

pub fn solve_input(
    path: &Path,
    source: Option<std::io::Result<String>>,
    json: bool,
    execute: bool,
) -> (vm::Vm, SolveSummary) {
    solve_input_with_embeds(path, source, None, json, execute, false, Session::Repeated)
}

pub enum Session {
    Single,
    Repeated,
}

/// [`solve_input`], and with `sealed` a Vm that has no host access: the
/// library is whole, so the program compiles as it does for `lina run`,
/// and each native that a sealed run may not call is a refusal
/// ([`library::SealAllow`], [`vm::Vm::seal`]).
pub fn solve_input_with_embeds(
    path: &Path,
    source: Option<std::io::Result<String>>,
    embed_preamble: Option<String>,
    json: bool,
    execute: bool,
    sealed: bool,
    session: Session,
) -> (vm::Vm, SolveSummary) {
    ensure_stdlib_image_registered();
    let timing = std::env::var_os("LINA_SOLVE_TIMING")
        .or_else(|| std::env::var_os("MIMAS_SOLVE_TIMING"))
        .is_some();
    let mut laps = shared::trace::LapTimer::new("CLI", "cli", timing);
    let mut lap = move |step: &str| {
        laps.lap(step);
    };
    let use_callable_only = !sealed
        && !(json && execute)
        && !STDLIB_IMAGE_BYTES.is_empty()
        && solve::stdlib_image::enabled()
        && !matches!(std::env::var("LINA_LAZY_STD"), Ok(v) if v == "0" || v.is_empty())
        && !matches!(std::env::var("LINA_BUILT_DECLS"), Ok(v) if v == "0" || v.is_empty())
        && !vm::api::has_host_lina_regs();
    let mut vm = vm::Vm::new();
    let mut output = None;
    let mut allow = None;
    let mut library = {
        let mut _install_span = shared::trace::span("vm.install_library", "install");
        _install_span.add_dep(if sealed {
            "library:std_sealed"
        } else if use_callable_only {
            "library:std_callable_only"
        } else {
            "library:std"
        });
        if use_callable_only {
            vm.install_library_callable_only(|api| {
                library::std(api);
            })
        } else {
            vm.install_library(|api| {
                if sealed {
                    let mut noted = library::std_sealed(api);
                    if json && execute {
                        output = Some(noted.structured_output(api));
                    }
                    allow = Some(noted);
                    return;
                }
                library::std(api);
                if json && execute {
                    output = Some(library::structured_output(api));
                }
            })
        }
    };
    lap("vm_install_library");
    if let Some(allow) = allow {
        // The library holds each native here, also one that another crate
        // links in, so the list of refusals is whole.
        vm.seal(allow.denied(&library));
        vm.fixture::<std::cell::Cell<Option<library::ChildGrants>>>()
            .set(Some(library::sealed_grants()));
    }
    if json {
        vm.fixture::<vm::fixtures::Out>().set(|_| {});
        if execute {
            vm.fixture::<vm::fixtures::JsonOut>()
                .set(|line| println!("{line}"));
        }
    }

    let mut files: Vec<(String, String, Option<String>)> = vec![];
    if let Some(preamble) = embed_preamble {
        if !preamble.is_empty() {
            files.push(("<embed>".to_string(), preamble, Some(String::new())));
        }
    }
    let mut io_errors: Vec<std::io::Error> = vec![];
    let mut lines_parsed = 0;
    let mut has_main = false;

    let virtual_entry = source.is_some();
    let mut load_span = shared::trace::span("load.files", "load");
    if !virtual_entry && path.is_dir() {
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
                    let line_count = pf.source.lines().count();
                    lines_parsed += line_count;
                    if shared::trace::is_enabled() {
                        let role = if pf.package.is_some() {
                            "package"
                        } else {
                            "user"
                        };
                        let id = shared::trace::record_source(
                            role,
                            pf.source.len(),
                            line_count,
                            shared::trace::hash_tag(pf.source.as_bytes()),
                        );
                        load_span.add_dep(id);
                    }
                    files.push((pf.display_name, pf.source, None));
                }
            }
            Err(e) => {
                load_span.set_error_kind("io");
                io_errors.push(std::io::Error::other(e.to_string()));
            }
        }
    } else {
        // Single-file mode: preserve `.mim`, `.mimas`, and `.cpp` transpilation.
        let mimas = match source.unwrap_or_else(|| std::fs::read_to_string(path)) {
            Ok(mimas) => Some(mimas),
            Err(e) => {
                load_span.set_error_kind("io");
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
                        if !json {
                            for diag in &out.diagnostics {
                                eprintln!("{diag}");
                            }
                        }
                        Some(out.source)
                    }
                    Err(e) => {
                        load_span.set_error_kind("cpp_transpile");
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
                // `use "rel/path";` reads that file next to the script
                let include = if virtual_entry {
                    solve::file_uses::include_virtual
                } else {
                    solve::file_uses::include_files
                };
                match include(path, mimas) {
                    Ok(included) => {
                        for (idx, f) in included.into_iter().enumerate() {
                            let line_count = f.source.lines().count();
                            lines_parsed += line_count;
                            if shared::trace::is_enabled() {
                                let role = if virtual_entry && idx == 0 {
                                    if path.as_os_str() == "<stdin>" {
                                        "stdin"
                                    } else {
                                        "eval"
                                    }
                                } else if idx == 0 {
                                    "user"
                                } else {
                                    "included"
                                };
                                let id = shared::trace::record_source(
                                    role,
                                    f.source.len(),
                                    line_count,
                                    shared::trace::hash_tag(f.source.as_bytes()),
                                );
                                load_span.add_dep(id);
                            }
                            files.push((f.display_name, f.source, f.region));
                        }
                    }
                    Err(e) => {
                        load_span.set_error_kind("include");
                        io_errors.push(std::io::Error::other(e.to_string()));
                    }
                }
            }
        }
    }
    load_span.set_count(files.len() as u64);
    drop(load_span);
    let _ = has_main;

    let mut solve_span = shared::trace::span("solve.load_files", "solve");
    let inputs = files
        .iter()
        .map(|(name, text, region)| (name.as_str(), text.as_str(), region.as_deref()));
    // Repeated callers (REPL, mutation testing) amortize stdlib preparation.
    // Keep the image path and its canonical retry together.
    let mut loaded = if matches!(session, Session::Single) && STDLIB_IMAGE_BYTES.is_empty() {
        solve::load_files_once(inputs, &library)
    } else {
        solve::load_files_with_regions(inputs, &library)
    };
    if use_callable_only && (loaded.solver.needs_shipped_asts() || !loaded.from_stdlib_image) {
        vm = vm::Vm::new();
        library = vm.install_library(|api| {
            library::std(api);
        });
        loaded = solve::load_files_with_regions(
            files
                .iter()
                .map(|(name, text, region)| (name.as_str(), text.as_str(), region.as_deref())),
            &library,
        );
    }
    if !loaded.errors.is_empty() {
        solve_span.set_error_kind("solve");
    }
    solve_span.set_count(lines_parsed as u64);
    drop(solve_span);
    lap("load_files_total");
    let has_lazy = loaded.solver.has_lazy_std();
    let mut skipped_fns = 0u64;
    let mut skipped_methods = 0u64;
    let shipped_stmts: Vec<Stmt> = if !has_lazy {
        loaded
            .shipped_asts
            .iter()
            .cloned()
            .flat_map(Ast::unpack)
            .collect()
    } else {
        let mut out = Vec::new();
        for ast in loaded.shipped_asts.iter() {
            for stmt in ast.stmts() {
                if let parse::StmtKind::Item(item) = stmt.kind() {
                    if let parse::ItemKind::Function(_) = item.kind()
                        && loaded.solver.is_skipped_std_node(item.id())
                    {
                        skipped_fns += 1;
                        continue;
                    }
                    if let parse::ItemKind::Impl(imp) = item.kind() {
                        if imp.items.iter().any(|m| {
                            matches!(m.kind(), parse::ItemKind::Function(_))
                                && loaded.solver.is_skipped_std_node(m.id())
                        }) {
                            let mut kept: Vec<parse::Item> = Vec::new();
                            for m in &imp.items {
                                if matches!(m.kind(), parse::ItemKind::Function(_))
                                    && loaded.solver.is_skipped_std_node(m.id())
                                {
                                    skipped_methods += 1;
                                    continue;
                                }
                                kept.push(m.clone());
                            }
                            if !kept.is_empty() {
                                let mut filtered = imp.clone();
                                filtered.items = kept;
                                out.push(Stmt::new(
                                    parse::StmtKind::Item(
                                        item.clone()
                                            .with_kind(parse::ItemKind::Impl(filtered)),
                                    ),
                                    stmt.id(),
                                    stmt.location(),
                                ));
                            }
                            continue;
                        }
                    }
                }
                out.push(stmt.clone());
            }
        }
        out
    };
    if shared::trace::is_enabled() && (skipped_fns > 0 || skipped_methods > 0) {
        shared::trace::add_lazy_skipped(skipped_fns, skipped_methods);
    }
    let std_stmt_count = shipped_stmts.len();
    let stmts = shipped_stmts
        .into_iter()
        .chain(loaded.asts.into_iter().flat_map(Ast::unpack))
        .collect();
    lap("unpack_stmts");

    let summary = SolveSummary {
        output,
        sources: loaded.sources,
        errors: loaded.errors,
        warnings: loaded.warnings,
        io_errors,
        lines_parsed,
        stmts,
        std_stmt_count,
        solver: loaded.solver,
        intrinsics: library.intrinsics().iter().map(|(a, b)| (*a, *b)).collect(),
    };
    (vm, summary)
}

pub struct SolveSummary {
    pub output: Option<NativeId>,
    pub sources: vm::Sources,
    pub errors: Vec<SolveError>,
    /// Non-fatal lint diagnostics from the grades pass -- the solve
    /// succeeded, these render as warnings.
    pub warnings: Vec<miette::Report>,
    pub io_errors: Vec<std::io::Error>,
    pub lines_parsed: usize,
    pub stmts: Vec<Stmt>,
    pub std_stmt_count: usize,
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
