use clap::Parser;
use colored::Colorize;
use num_format::{Locale, ToFormattedString};
use serde_json::json;
use std::{path::PathBuf, time::Duration};

mod audit;
mod build;
mod capillary;
mod echo;
mod embed;
mod fmt;
mod ice;
mod input;
mod machine;
mod meta;
mod mutate;
mod only;
mod refines;
mod render;
mod repl;
mod sealed;
mod standalone;
pub use input::*;

const ICE_EXIT_CODE: i32 = 101;

fn detect_trace_flag(raw_args: &[String]) -> bool {
    let mut args = raw_args.iter().skip(1);
    while let Some(arg) = args.next() {
        let s = arg.as_str();
        if s == "--" {
            break;
        }
        if s == "-e"
            || s == "--format"
            || s == "--only"
            || s == "--cache"
            || s == "--report"
            || s == "--embed"
        {
            let _ = args.next();
            continue;
        }
        if s == "--trace" {
            return args.next().is_some();
        }
        if s.starts_with("--trace=") {
            return true;
        }
    }
    false
}

fn main() {
    let raw_args: Vec<String> = std::env::args().collect();
    let trace_boot = detect_trace_flag(&raw_args);
    if trace_boot {
        shared::trace::init("lina-cli");
        shared::trace::mark(
            shared::trace::TID_MAIN,
            "pre_main_and_flag_scan",
            "boundary",
            "unobserved",
            "unobserved",
            Some("time before trace recorder init (pre-main and raw --trace scan) is unobserved; correlate via metadata.clock.recorder_init_monotonic_raw_ns"),
        );
    }
    let mut entry_span = shared::trace::span("cli.entry", "cli");
    let mut parse_span = shared::trace::span("cli.parse_args", "cli");
    ice::install_hook();
    // Standalone single-file executable created by `lina build --bin` (`LINABDL2`).
    if let Some(bundle_v2) = standalone::load_self_bundle_v2() {
        let code = match bundle_v2 {
            Ok(payload) => match compile::Program::decode_runtime(&payload) {
                Ok(program) => {
                    let mut vm = vm::Vm::new();
                    vm.load_prebuilt_runtime(program, library::std_runtime);
                    vm.fixture::<library::ScriptArgs>().set(raw_args.clone());
                    match vm.run() {
                        Ok(_) => 0,
                        Err(e) => {
                            eprintln!("runtime error: {e:?}");
                            1
                        }
                    }
                }
                Err(e) => {
                    eprintln!("error: failed to decode bundled program: {e}");
                    1
                }
            },
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        };
        drop(parse_span);
        drop(entry_span);
        shared::trace::disable();
        std::process::exit(code);
    }
    // Standalone single-file executable created by `lina embed bundle`.
    // Executes directly from the embedded `LINAEAV1` artifact and bundled
    // source without reading any external CSV, transform, `.lna`, or `.lina`.
    if let Some(bundle) = embed::load_self_bundle() {
        let code = match bundle {
            Ok((name, art_bytes, runtime_src)) => {
                match embed::decode_bundle_preamble(&name, &art_bytes) {
                    Ok(preamble) => {
                        let script_args: Vec<String> = raw_args.iter().skip(1).cloned().collect();
                        let exe_path = std::env::current_exe()
                            .unwrap_or_else(|_| PathBuf::from("<bundle>"));
                        build_with_embed(
                            Some(exe_path),
                            Some(runtime_src),
                            Some(preamble),
                            script_args,
                            false,
                            false,
                            true,
                            false,
                            false,
                            false,
                            None,
                            None,
                            None,
                        )
                    }
                    Err(e) => {
                        eprintln!("error: {e}");
                        1
                    }
                }
            }
            Err(e) => {
                eprintln!("error: {e}");
                1
            }
        };
        drop(parse_span);
        drop(entry_span);
        shared::trace::disable();
        std::process::exit(code);
    }
    let args = massage_args(raw_args);
    let input = match Cli::try_parse_from(&args) {
        Ok(input) => input,
        Err(error) if error.use_stderr() && requested_json(&args) => {
            parse_span.set_error_kind("cli_args");
            drop(parse_span);
            drop(entry_span);
            shared::trace::disable();
            println!("{}", json!({"ok":false,"error":error.to_string()}));
            std::process::exit(2);
        }
        Err(error) => {
            drop(parse_span);
            drop(entry_span);
            shared::trace::disable();
            error.exit();
        }
    };
    drop(parse_span);
    if input.color && !input.is_json() {
        unsafe {
            std::env::set_var("CLICOLOR_FORCE", "1");
        }
    }
    let trace_out = match &input.command {
        Some(Commands::Run { trace, .. }) => trace.clone(),
        _ => None,
    };
    if trace_out.is_none() && trace_boot {
        shared::trace::disable();
    }
    let json = input.is_json();
    let status_code = if json {
        ice::catch("command", || dispatch(input, json)).unwrap_or_else(|report| {
            report.emit(true);
            ICE_EXIT_CODE
        })
    } else {
        dispatch(input, json)
    };
    if status_code != 0 {
        entry_span.set_outcome("err");
    }
    drop(entry_span);
    if let Some(trace_path) = trace_out {
        let outcome = if status_code == 0 { "ok" } else { "err" };
        shared::trace::set_outcome(outcome, status_code);
        if let Err(e) = shared::trace::flush_to_file(&trace_path) {
            eprintln!("warning: failed to write trace file: {e}");
        }
    }
    std::process::exit(status_code);
}

// r[impl lina.cli.json-all]
fn dispatch(input: Cli, json: bool) -> i32 {
    match input.command {
        Some(Commands::Check {
            path,
            files,
            stats,
            cache,
            no_cache,
            only: only_fn,
            deny_todo,
            deny_echo,
        }) => {
            if deny_todo {
                let targets = if files.is_empty() {
                    vec![resolve_path(path.clone())]
                } else {
                    files.clone()
                };
                for target in &targets {
                    if let Some(code) = only::deny_todo(&only::Input::Path(target), json) {
                        return code;
                    }
                }
            }
            if deny_echo {
                let targets = if files.is_empty() {
                    vec![resolve_path(path.clone())]
                } else {
                    files.clone()
                };
                for target in &targets {
                    if let Some(code) = echo::deny_echo(target, json) {
                        return code;
                    }
                }
            }
            if let Some(name) = only_fn {
                only::check(&resolve_path(path), &name, json)
            } else if files.is_empty() {
                check(path, input.color, json)
            } else {
                // r[impl lina.capillary.persist]
                let cache = capillary::Cache::new(cache, no_cache);
                capillary::check_files(&files, stats, &cache, json)
            }
        }
        Some(Commands::Build {
            bin_out,
            eject_rust,
            rt_bin,
            lina_crates,
            path,
        }) => {
            if let Some(out_exe) = bin_out {
                let entry = resolve_path(path);
                standalone::cmd_build_bin(&entry, &out_exe, rt_bin.as_deref(), json)
            } else if let Some(out_dir) = eject_rust {
                let entry = resolve_path(path);
                standalone::cmd_eject_rust(&entry, &out_dir, lina_crates.as_deref(), json)
            } else {
                build(
                    path,
                    None,
                    vec![],
                    input.color,
                    json,
                    false,
                    input.dump_bytes,
                    input.dump_ir,
                    input.time,
                    None,
                    None,
                    None,
                )
            }
        }
        Some(Commands::Iface {
            pages,
            no_solve,
            paths,
        }) => meta::iface(&paths, meta::Gather { pages, no_solve }, json),
        Some(Commands::Meta { command }) => match command {
            MetaCommands::Tables {
                pages,
                no_solve,
                paths,
            } => meta::tables(&paths, meta::Gather { pages, no_solve }, json),
            MetaCommands::Query {
                table,
                filters,
                select,
                pages,
                no_solve,
                paths,
            } => meta::query(
                &table,
                &filters,
                select.as_deref(),
                &paths,
                meta::Gather { pages, no_solve },
                json,
            ),
            MetaCommands::Lint {
                rules,
                baseline,
                write_baseline,
                pages,
                no_solve,
                paths,
            } => meta::lint(
                &paths,
                rules.as_deref(),
                baseline.as_deref(),
                write_baseline,
                meta::Gather { pages, no_solve },
                json,
            ),
        },
        Some(Commands::Fmt { check, fix, paths }) => fmt::run(&paths, check, fix, json),
        Some(Commands::Hash { path, scoped, deps }) => hash(path, scoped || deps, deps, json),
        Some(Commands::Audit {
            trust,
            pages,
            paths,
        }) => audit::run(trust, pages, &paths, json),
        Some(Commands::Link { addr, blobs }) => link(&addr, blobs, json),
        Some(Commands::Embed { command }) => match command {
            EmbedCommands::Build {
                transform,
                inputs,
                out,
                max_ops,
                max_input_bytes,
                max_output_bytes,
            } => embed::cmd_build(
                &transform,
                &inputs,
                &out,
                max_ops,
                max_input_bytes,
                max_output_bytes,
                json,
            ),
            EmbedCommands::Check {
                transform,
                inputs,
                artifact,
                max_input_bytes,
            } => embed::cmd_check(&transform, &inputs, &artifact, max_input_bytes, json),
            EmbedCommands::Inspect { artifact } => embed::cmd_inspect(&artifact, json),
            EmbedCommands::Bundle {
                transform,
                inputs,
                name,
                runtime,
                out,
                max_ops,
                max_input_bytes,
                max_output_bytes,
            } => embed::cmd_bundle(
                &transform,
                &inputs,
                &name,
                &runtime,
                &out,
                max_ops,
                max_input_bytes,
                max_output_bytes,
                json,
            ),
        },
        Some(Commands::Repl {
            load,
            history,
            no_history,
        }) => repl::run(load, history, no_history, json),
        Some(Commands::Cpp { path }) => cpp_dump(&path, json),
        Some(Commands::Run {
            path,
            eval,
            affected,
            cache,
            no_cache,
            only: only_fn,
            deny_todo,
            embed,
            trace: _,
            script_args,
        }) => {
            if deny_todo && let Some(code) = deny(&path, eval.as_deref(), json) {
                return code;
            }
            let embed_preamble = if embed.is_empty() {
                None
            } else {
                match embed::load_runtime_embeds(&embed) {
                    Ok(p) => Some(p),
                    Err(e) => {
                        if json {
                            println!("{}", json!({"ok": false, "error": e}));
                        } else {
                            eprintln!("error: {e}");
                        }
                        return 1;
                    }
                }
            };
            build_with_embed(
                path,
                eval,
                embed_preamble,
                script_args,
                input.color,
                json,
                true,
                input.dump_bytes,
                input.dump_ir,
                input.time,
                affected.then(|| capillary::Cache::new(cache, no_cache)),
                only_fn,
                None,
            )
        }
        Some(Commands::Test {
            path,
            mutate: mutants,
            only: only_fn,
            budget,
            classes,
            deny_todo,
            sealed,
            report,
            script_args,
        }) => {
            if deny_todo && let Some(code) = deny(&path, None, json) {
                return code;
            }
            if sealed {
                return test_sealed(
                    path,
                    script_args,
                    input.color,
                    json,
                    input.time,
                    only_fn,
                    report,
                );
            }
            if mutants {
                let options = mutate::Options {
                    only: only_fn,
                    budget,
                    classes,
                };
                mutate::run(&resolve_path(path), &options, json)
            } else {
                build(
                    path,
                    None,
                    script_args,
                    input.color,
                    json,
                    true,
                    input.dump_bytes,
                    input.dump_ir,
                    input.time,
                    None,
                    only_fn,
                    None,
                )
            }
        }
        None if json => {
            println!(
                "{}",
                json!({"ok":false,"error":"expected a command or script"})
            );
            2
        }
        None => 0,
    }
}

/// `--deny-todo` before a run. Source from stdin is not scanned.
fn deny(path: &Option<PathBuf>, eval: Option<&str>, json: bool) -> Option<i32> {
    match eval {
        Some(code) => only::deny_todo(&only::Input::Text(code), json),
        None if path.as_deref() == Some(std::path::Path::new("-")) => None,
        None => only::deny_todo(&only::Input::Path(&resolve_path(path.clone())), json),
    }
}

fn needs_check_compile(stmts: &[parse::Stmt]) -> bool {
    fn item_needs_compile(item: &parse::Item) -> bool {
        match item.kind() {
            parse::ItemKind::Function(f) => !f.ensures.is_empty(),
            parse::ItemKind::Impl(imp) => imp.items.iter().any(item_needs_compile),
            parse::ItemKind::Tests(t) => t
                .cases
                .iter()
                .any(|c| c.name.lexeme.starts_with("ensures ")),
            parse::ItemKind::Machine(_) | parse::ItemKind::Refines(_) => true,
            _ => false,
        }
    }
    stmts.iter().any(|s| match s.kind() {
        parse::StmtKind::Item(item) => item_needs_compile(item),
        _ => false,
    })
}

fn check(path: Option<PathBuf>, color: bool, json: bool) -> i32 {
    let timer = std::time::Instant::now();
    let path = resolve_path(path);
    let (mut vm, summary) =
        match ice::catch("check", || {
            build::solve_input_with_embeds(&path, None, None, json, false, false, build::Session::Single)
        }) {
            Ok(s) => s,
            Err(report) => {
                report.emit(json);
                return ICE_EXIT_CODE;
            }
        };
    let total_duration = timer.elapsed();

    // When static solve succeeded, only lower and compile if the program has
    // runtime check obligations (`ensures` property tests, `machine`, or
    // `refines`). `proved_traps` are already available on the solver.
    let mut ensures_failures: Vec<(String, miette::Report)> = Vec::new();
    let lines_parsed = summary.lines_parsed;
    if !summary.had_errors() {
        let warnings_saved = summary.warnings;
        let errors_saved = summary.errors;
        let io_saved = summary.io_errors;
        let mut proved_traps_json: Vec<serde_json::Value> = Vec::new();
        let mut machine_failures = 0usize;
        let mut machine_diags: Vec<shared::AgentDiagnostic> = Vec::new();
        let mut refines_failures = 0usize;
        let mut refines_diags: Vec<shared::AgentDiagnostic> = Vec::new();
        if needs_check_compile(&summary.stmts) {
            let (stmts, solver, sources, intrinsics) = (
                summary.stmts,
                summary.solver,
                summary.sources,
                summary.intrinsics,
            );
            let compiled = ice::catch("ensures-check-compile", || {
                let resolutions = solve::Resolutions::from(solver);
                let mut ir = compile::Ir::new(resolutions, intrinsics);
                ir.lower(&stmts);
                compile::Compiler::new().compile(&mut ir)
            });
            if json && let Err(report) = &compiled {
                report.emit(true);
                return ICE_EXIT_CODE;
            }
            if let Ok(program) = compiled {
                for trap in &program.proved_traps {
                    proved_traps_json.push(json!({
                        "file": trap.span.file_id,
                        "start": trap.span.span.start,
                        "end": trap.span.span.end,
                        "kind": trap.kind.as_str(),
                        "reason": trap.reason,
                    }));
                }
                let needs_run = program.tests.iter().any(|n| n.starts_with("ensures "))
                    || !program.machines.is_empty()
                    || !program.refines.is_empty();
                if needs_run {
                    vm.load_program(program);
                    vm.set_sources(sources);
                    ensures_failures = vm.run_ensures_checks(500_000);
                    let (mf, md, _) = machine::run_all(&mut vm, None, json);
                    machine_failures = mf;
                    machine_diags = md;
                    let (rf, rd) = refines::run_all(&mut vm, None, json);
                    refines_failures = rf;
                    refines_diags = rd;
                }
            }
        } else {
            for trap in summary.solver.proved_traps() {
                proved_traps_json.push(json!({
                    "file": trap.span.file_id,
                    "start": trap.span.span.start,
                    "end": trap.span.span.end,
                    "kind": trap.kind.as_str(),
                    "reason": trap.reason,
                }));
            }
        }
        if json {
            let mut diagnostics: Vec<shared::AgentDiagnostic> = Vec::new();
            for e in &errors_saved {
                diagnostics.push(solve::report_to_agent_diagnostic(e));
            }
            for (_name, e) in &ensures_failures {
                diagnostics.push(runtime_report_to_agent_diagnostic(e));
            }
            diagnostics.extend(machine_diags);
            diagnostics.extend(refines_diags);
            for w in &warnings_saved {
                diagnostics.push(solve::report_to_agent_diagnostic(w));
            }
            let error_count = errors_saved.len()
                + io_saved.len()
                + ensures_failures.len()
                + machine_failures
                + refines_failures;
            let report = shared::DiagnosticReport {
                ok: error_count == 0,
                error_count,
                warning_count: warnings_saved.len(),
                lines_parsed,
                diagnostics,
            };
            let base_json = report.to_json();
            if proved_traps_json.is_empty() {
                println!("{base_json}");
            } else {
                let mut val: serde_json::Value =
                    serde_json::from_str(&base_json).unwrap_or_else(|_| json!({}));
                if let Some(obj) = val.as_object_mut() {
                    obj.insert("proved_traps".into(), json!(proved_traps_json));
                }
                println!("{}", serde_json::to_string(&val).unwrap_or(base_json));
            }
            return i32::from(error_count > 0);
        }
        for w in &warnings_saved {
            render::emit(w.as_ref(), color);
        }
        for (_name, e) in &ensures_failures {
            render::emit(e.as_ref(), color);
        }
        let seperator = "-".repeat(50);
        println!("{seperator}");
        let count = ensures_failures.len() + machine_failures + refines_failures;
        println!(
            "  {}",
            format!(
                "Found {} error{}.",
                count.to_string().bright_red().bold(),
                if count == 1 { "" } else { "s" },
            )
            .bold()
        );
        println!(
            "  {}",
            format!(
                "Ran on {} lines in {}.",
                lines_parsed.to_formatted_string(&Locale::en),
                format_duration(total_duration),
            )
            .italic()
            .bright_black()
        );
        println!("{seperator}");
        return i32::from(count > 0);
    }

    if json {
        println!(
            "{}",
            solve::reports_to_json(
                &summary.errors,
                &summary.warnings,
                &summary.io_errors,
                summary.lines_parsed,
            )
        );
        return i32::from(summary.had_errors());
    }

    emit_errors(&summary, color);
    emit_warnings(&summary, color);
    report_meta_errors(&summary);

    let seperator = "-".repeat(50);
    println!("{seperator}");
    let count = summary.errors.len() + summary.io_errors.len();
    println!(
        "  {}",
        format!(
            "Found {} error{}.",
            count.to_string().bright_red().bold(),
            if count == 1 { "" } else { "s" },
        )
        .bold()
    );
    println!(
        "  {}",
        format!(
            "Ran on {} lines in {}.",
            summary.lines_parsed.to_formatted_string(&Locale::en),
            format_duration(total_duration),
        )
        .italic()
        .bright_black()
    );
    println!("{seperator}");

    i32::from(summary.had_errors())
}

/// `mimas hash`: content-hash the top-level fns of a `.mim` file (or every
/// `.mim` under a directory) and print `fn <name>  L<line>  <blake3>` per item.
/// `--scoped` prints the scoped hash instead — alpha-renamed locals, dep-hash
/// callee references — a different hash namespace than the token-level one.
/// `--deps` additionally indents each item's relocation sites beneath it:
/// `-> <name>  <dep hash>` per `@dep:` edge, `-> @self` for recursion.
fn hash(path: Option<PathBuf>, scoped: bool, deps: bool, json: bool) -> i32 {
    let mut records = Vec::new();
    let path = resolve_path(path);
    let (paths, io_errors) = if path.is_file() {
        (vec![path], vec![])
    } else {
        solve::mim_files(&path)
    };
    let mut io_errors = io_errors;
    let mut n_items = 0usize;
    for file_path in &paths {
        let source = match std::fs::read_to_string(file_path) {
            Ok(s) => s,
            Err(e) => {
                io_errors.push(std::io::Error::new(
                    e.kind(),
                    format!("{}: {e}", file_path.display()),
                ));
                continue;
            }
        };
        let items = hash::extract(&source);
        // `use "name";` resolves to a sibling `<name>.mim` — the same
        // page-include BFS the lit host runs.
        let dir = file_path
            .parent()
            .map(|p| p.to_path_buf())
            .unwrap_or_default();
        let globals = scoped.then(|| {
            hash::Globals::for_page(&source, |name| {
                if name.contains('/') || name.contains('\\') {
                    return None;
                }
                std::fs::read_to_string(dir.join(format!("{name}.mim"))).ok()
            })
        });
        let prefix = if paths.len() > 1 {
            format!("{}: ", file_path.display())
        } else {
            String::new()
        };
        for item in &items {
            let digest = match &globals {
                Some(globals) => item.scoped_hash(globals),
                None => item.hash(),
            };
            let mut edges = Vec::new();
            if !json {
                println!(
                    "{prefix}fn {}  L{}  {}",
                    item.name,
                    item.line(&source),
                    digest
                );
            }
            if deps && let Some(globals) = &globals {
                for reloc in item.relocs(globals).unwrap_or_default() {
                    match reloc {
                        hash::Reloc::Dep { name, hash, .. } if json => {
                            edges.push(json!({"kind":"dep","name":name,"hash":hash}));
                        }
                        hash::Reloc::SelfRef { .. } if json => {
                            edges.push(json!({"kind":"self","name":null,"hash":null}));
                        }
                        hash::Reloc::Dep { name, hash, .. } => {
                            println!("{prefix}  -> {name}  {hash}");
                        }
                        hash::Reloc::SelfRef { .. } => {
                            println!("{prefix}  -> @self");
                        }
                    }
                }
            }
            if json {
                records.push(json!({"file":file_path.to_string_lossy(), "name":item.name,
                    "line":item.line(&source), "hash":digest.to_string(), "deps":edges}));
            }
            n_items += 1;
        }
    }
    if json {
        let errors: Vec<_> = io_errors.iter().map(ToString::to_string).collect();
        println!(
            "{}",
            json!({"ok":errors.is_empty(),"scoped":scoped,"items":records,"errors":errors})
        );
        return i32::from(!errors.is_empty());
    }
    if !io_errors.is_empty() {
        println!(
            "\n{}: The following errors occurred while trying to read files...",
            "error".bright_red().bold()
        );
        io_errors.iter().for_each(|error| {
            println!("{error}");
        });
        return 1;
    }
    if n_items == 0 {
        println!("no fn items");
    }
    0
}

/// `mimas link <addr> [--blobs <dir>]` — assemble the module a scoped
/// address names: fetch its blob, follow `@dep:` edges breadth-first,
/// patch the markers, print the self-contained source. `--blobs` names
/// the base dir (`<dir>-scoped` is read) or a scoped dir outright.
fn link(addr: &str, blobs: Option<PathBuf>, json: bool) -> i32 {
    let dir = match scoped_dir(blobs) {
        Ok(d) => d,
        Err(e) => {
            if json {
                println!("{}", json!({"ok":false,"addr":addr,"error":e}));
            } else {
                eprintln!("{e}");
            }
            return 2;
        }
    };
    let fetch = |key: &str| {
        let path = dir.join(key);
        std::fs::read_to_string(&path).ok()
    };
    match hash::link::link(addr, fetch) {
        Ok(linked) => {
            if json {
                println!("{}", json!({"ok":true,"addr":addr,"source":linked.source}));
                return 0;
            }
            print!("{}", linked.source);
            if !linked.source.ends_with('\n') {
                println!();
            }
            0
        }
        Err(e) => {
            if json {
                println!("{}", json!({"ok":false,"addr":addr,"error":e.to_string()}));
            } else {
                eprintln!("link {addr}: {e}");
            }
            1
        }
    }
}

/// `mimas cpp <file>` — transpile a C++ file to mimas source and print it.
/// Diagnostics go to stderr so the emitted `.mim` can be piped.
fn cpp_dump(path: &std::path::Path, json: bool) -> i32 {
    let file = path.to_string_lossy();
    let source = match std::fs::read_to_string(path) {
        Ok(s) => s,
        Err(e) => {
            if json {
                println!("{}", json!({"ok":false,"file":file,"error":e.to_string()}));
            } else {
                eprintln!("{}: {e}", path.display());
            }
            return 2;
        }
    };
    match cpp::transpile(&source) {
        Ok(out) => {
            let unsupported_count = out.unsupported_diagnostics().len();
            if json {
                let diagnostics: Vec<_> = out.diagnostics.iter().map(ToString::to_string).collect();
                println!(
                    "{}",
                    json!({
                        "ok": unsupported_count == 0,
                        "file": file,
                        "source": out.source,
                        "diagnostics": diagnostics,
                        "has_unsupported": unsupported_count > 0,
                        "unsupported_count": unsupported_count
                    })
                );
                return if unsupported_count == 0 { 0 } else { 1 };
            }
            for diag in &out.diagnostics {
                eprintln!("{diag}");
            }
            print!("{}", out.source);
            if unsupported_count == 0 { 0 } else { 1 }
        }
        Err(e) => {
            if json {
                println!("{}", json!({"ok":false,"file":file,"error":e.to_string()}));
            } else {
                eprintln!("{e}");
            }
            1
        }
    }
}

/// `--blobs` (or its default) → the scoped blob dir: `<dir>-scoped` when
/// the name isn't already scoped, `./blobs-scoped` when no flag is given.
fn scoped_dir(blobs: Option<PathBuf>) -> Result<PathBuf, String> {
    let base = blobs.unwrap_or_else(|| PathBuf::from("blobs"));
    let scoped = if base
        .file_name()
        .is_some_and(|n| n.to_string_lossy().ends_with("-scoped"))
    {
        base.clone()
    } else {
        let mut name = base.as_os_str().to_os_string();
        name.push("-scoped");
        PathBuf::from(name)
    };
    if scoped.is_dir() {
        Ok(scoped)
    } else {
        Err(format!(
            "no scoped blob dir at {} (looked next to {})",
            scoped.display(),
            base.display()
        ))
    }
}

fn emit_summary(
    lines: usize,
    warnings: usize,
    diagnostics: Vec<shared::AgentDiagnostic>,
    mut fields: serde_json::Value,
) {
    let errors = diagnostics.len() - warnings;
    let report = shared::DiagnosticReport {
        ok: errors == 0,
        error_count: errors,
        warning_count: warnings,
        lines_parsed: lines,
        diagnostics,
    };
    let base: serde_json::Map<String, serde_json::Value> =
        serde_json::from_str(&report.to_json()).expect("valid diagnostic report");
    fields.as_object_mut().unwrap().extend(base);
    println!("{fields}");
}

/// `lina test FILE --sealed`: run the file with no host access, and with
/// `--report PATH` write what the run reached to PATH. See [`sealed`].
// r[impl lina.test.sealed]
fn test_sealed(
    path: Option<PathBuf>,
    script_args: Vec<String>,
    color: bool,
    json: bool,
    time: bool,
    only_fn: Option<String>,
    report: Option<PathBuf>,
) -> i32 {
    if let Some(why) = report.as_deref().and_then(sealed::report_fault) {
        if json {
            println!("{}", json!({"ok":false,"error":why}));
        } else {
            eprintln!("{why}");
        }
        return 2;
    }
    let file = path
        .as_deref()
        .map_or_else(String::new, |p| p.to_string_lossy().into_owned());
    let mut verdict = sealed::Verdict::default();
    let ran = build(
        path,
        None,
        script_args,
        color,
        json,
        true,
        false,
        false,
        time,
        None,
        only_fn.clone(),
        Some(&mut verdict),
    );
    // A refused call fails the run, also when the program caught the error
    // and each check passed.
    let code = if ran == 0 && !verdict.denied().is_empty() {
        1
    } else {
        ran
    };
    if let Some(to) = report {
        let text = verdict.report(&file, only_fn.as_deref(), code);
        if let Err(why) = sealed::write_report(&to, &text) {
            let why = format!("cannot write the report {}: {why}", to.display());
            if json {
                println!("{}", json!({"ok":false,"error":why}));
            } else {
                eprintln!("{why}");
            }
            return 2;
        }
    }
    code
}

/// Note why a sealed run stopped before its end.
fn stopped(sealed: &mut Option<&mut sealed::Verdict>, why: impl Into<String>) {
    if let Some(verdict) = sealed.as_deref_mut() {
        verdict.error = Some(why.into());
    }
}

#[allow(clippy::too_many_arguments)]
fn build(
    path: Option<PathBuf>,
    eval: Option<String>,
    script_args: Vec<String>,
    color: bool,
    json: bool,
    execute: bool,
    disasm: bool,
    dump_ir: bool,
    time: bool,
    affected: Option<capillary::Cache>,
    only_fn: Option<String>,
    sealed: Option<&mut sealed::Verdict>,
) -> i32 {
    build_with_embed(
        path,
        eval,
        None,
        script_args,
        color,
        json,
        execute,
        disasm,
        dump_ir,
        time,
        affected,
        only_fn,
        sealed,
    )
}

#[allow(clippy::too_many_arguments)]
fn build_with_embed(
    path: Option<PathBuf>,
    eval: Option<String>,
    embed_preamble: Option<String>,
    script_args: Vec<String>,
    color: bool,
    json: bool,
    execute: bool,
    disasm: bool,
    dump_ir: bool,
    time: bool,
    affected: Option<capillary::Cache>,
    only_fn: Option<String>,
    mut sealed: Option<&mut sealed::Verdict>,
) -> i32 {
    let timer = std::time::Instant::now();
    // r[impl lina.test.only]
    let keep = match (&only_fn, &eval) {
        (None, _) => None,
        (Some(name), Some(code)) => Some(only::checks_for(&only::Input::Text(code), name)),
        (Some(name), None) => {
            let target = resolve_path(path.clone());
            Some(only::checks_for(&only::Input::Path(&target), name))
        }
    };
    let keep = match keep {
        None => None,
        Some(Ok(names)) => Some(names),
        Some(Err(message)) => {
            if json {
                println!("{}", json!({"ok":false,"error":message}));
            } else {
                eprintln!("{message}");
            }
            stopped(&mut sealed, message);
            return 2;
        }
    };
    // r[impl lina.cli.snippets]
    let (path, source) = match eval {
        Some(code) => (PathBuf::from("<eval>"), Some(Ok(code))),
        None if execute && path.as_deref() == Some(std::path::Path::new("-")) => (
            PathBuf::from("<stdin>"),
            Some(std::io::read_to_string(std::io::stdin())),
        ),
        None => (resolve_path(path), None),
    };

    let seal = sealed.is_some();
    let (mut vm, summary) = match ice::catch("check", || {
        build::solve_input_with_embeds(
            &path, source, embed_preamble, json, execute, seal, build::Session::Single,
        )
    }) {
        Ok(s) => s,
        Err(report) => {
            report.emit(json);
            stopped(&mut sealed, "the compiler failed on the file");
            return ICE_EXIT_CODE;
        }
    };
    if let Some(verdict) = sealed.as_deref_mut() {
        verdict.denied = vm.fixture::<vm::Seal>().denied();
    }
    if summary.had_errors() {
        stopped(&mut sealed, "the file does not compile");
    }
    if json && summary.had_errors() {
        println!(
            "{}",
            solve::reports_to_json(
                &summary.errors,
                &summary.warnings,
                &summary.io_errors,
                summary.lines_parsed,
            )
        );
        return 1;
    }
    if !json {
        emit_errors(&summary, color);
        emit_warnings(&summary, color);
        report_meta_errors(&summary);
    }
    if summary.had_errors() {
        return 1;
    }

    let lines = summary.lines_parsed;
    let output = summary.output;
    let mut diagnostics = Vec::new();
    if json {
        diagnostics.extend(
            summary
                .warnings
                .iter()
                .map(solve::report_to_agent_diagnostic),
        );
    }
    let warning_count = diagnostics.len();
    let disasm = disasm && !json;
    let std_stmt_count = summary.std_stmt_count;
    let (stmts, solver, sources, intrinsics) = summary.into_compilation();
    let mut srcs: std::collections::HashMap<usize, std::sync::Arc<str>> =
        if disasm || output.is_some() {
            sources
                .iter()
                .map(|(&id, ns)| (id, ns.inner().clone()))
                .collect()
        } else {
            std::collections::HashMap::new()
        };
    let timing = std::env::var_os("LINA_SOLVE_TIMING")
        .or_else(|| std::env::var_os("MIMAS_SOLVE_TIMING"))
        .is_some();
    let t_res = timing.then(std::time::Instant::now);
    let (program, dumped_ir_json) = match ice::catch("compilation", || {
        let res_span = shared::trace::span("compile.resolutions", "compile");
        let resolutions = solve::Resolutions::from(solver);
        drop(res_span);
        if let Some(t) = t_res {
            eprintln!("MAIN resolutions_from: {:?}", t.elapsed());
        }
        let t_ir = timing.then(std::time::Instant::now);
        let ir_span = shared::trace::span("compile.ir_lower", "compile");
        let mut ir = compile::Ir::new(resolutions, intrinsics);
        ir.structured_output = output.map(|native| (native, std::mem::take(&mut srcs)));
        if dump_ir && json {
            let (std_stmts, user_stmts) = stmts.split_at(std_stmt_count.min(stmts.len()));
            ir.reserve_item_bodies(std_stmts);
            ir.std_body_end = Some(ir.bodies.len());
            let ordered: Vec<_> = user_stmts.iter().chain(std_stmts.iter()).cloned().collect();
            ir.lower(&ordered);
        } else {
            ir.lower(&stmts);
        }
        drop(ir_span);
        if let Some(t) = t_ir {
            eprintln!("MAIN ir_lower: {:?}", t.elapsed());
        }
        let ir_json = if dump_ir && json {
            Some(ir.to_json())
        } else {
            if dump_ir {
                println!("{ir}");
            }
            None
        };
        let t_comp = timing.then(std::time::Instant::now);
        let comp_span = shared::trace::span("compile.codegen", "compile");
        let compiled = compile::Compiler::new()
            .with_disasm(disasm)
            .with_sources(srcs)
            .compile(&mut ir);
        drop(comp_span);
        if let Some(t) = t_comp {
            eprintln!("MAIN compile: {:?}", t.elapsed());
        }
        let t_drop_ir = timing.then(std::time::Instant::now);
        // `cli::build` runs once per process right before `std::process::exit`;
        // `compile::Ir` holds only in-memory tables, so skip pure deallocation churn.
        std::mem::forget(ir);
        shared::trace::note_teardown("ir_drop", "skipped:mem_forget");
        shared::trace::mark(
            shared::trace::TID_MAIN,
            "teardown.ir_forget",
            "teardown",
            "skipped",
            "skipped",
            Some("std::mem::forget(ir) on single-shot exit"),
        );
        if let Some(t) = t_drop_ir {
            eprintln!("MAIN drop_ir: {:?}", t.elapsed());
        }
        (compiled, ir_json)
    }) {
        Ok(p) => p,
        Err(report) => {
            report.emit(json);
            stopped(&mut sealed, "the compiler failed on the file");
            return ICE_EXIT_CODE;
        }
    };
    if let Some(ir_json) = &dumped_ir_json {
        if !execute {
            println!("{ir_json}");
            return 0;
        }
        println!("{{\"kind\":\"ir\",\"data\":{ir_json}}}");
    }
    // r[impl lina.cli.run-jsonl]
    if execute {
        let mut resolved_args = Vec::with_capacity(script_args.len() + 1);
        resolved_args.push(path.to_string_lossy().into_owned());
        resolved_args.extend(script_args);
        vm.fixture::<library::ScriptArgs>().set(resolved_args);
        // r[impl lina.capillary.affected-checks]
        let affected = affected.and_then(|cache| capillary::Affected::plan(&path, cache));
        let reused = affected
            .as_ref()
            .map(capillary::Affected::reused)
            .unwrap_or_default();
        let skip = reused.clone();

        // the program, then its `check` lines on the world it left: a
        // failing check fails the run (exit 1), as it goes red on a page
        // (r[impl check.run.fails])
        let only_filter = only_fn.clone();
        let result = ice::catch("execution", move || {
            let t_load = timing.then(std::time::Instant::now);
            let load_span = shared::trace::span("vm.load_program", "vm");
            vm.load_program(program);
            if !skip.is_empty() {
                vm.retain_tests(|name| !skip.contains(name));
            }
            if let Some(keep) = &keep {
                vm.retain_tests(|name| keep.contains(name));
            }
            vm.set_sources(sources);
            drop(load_span);
            if let Some(t) = t_load {
                eprintln!("MAIN vm_load: {:?}", t.elapsed());
            }
            let tracing = shared::trace::is_enabled();
            let flow_id = if tracing {
                shared::trace::mark_jit_unavailable(
                    "cranelift/jit backend (lina-jit) is not linked in lina-cli",
                );
                Some(shared::trace::next_flow_id())
            } else {
                None
            };
            let t_run = timing.then(std::time::Instant::now);
            // the run's whole spend, top level + checks: no budget armed,
            // so the count falls out of `ops_left` (r[impl check.ops])
            let mut run_span = shared::trace::span("vm.run", "vm");
            let vm_epoch_us = if tracing {
                let ep = shared::trace::now_us();
                if let Some(fid) = flow_id {
                    run_span.set_flow(fid);
                    shared::trace::flow_start_at(shared::trace::TID_MAIN, "cli->eval", fid, "flow", ep);
                }
                vm.trace_spans_enable(true);
                ep
            } else {
                0.0
            };
            let run_res = vm.run();
            let vm_eval_end_raw_us = if tracing {
                shared::trace::now_us()
            } else {
                0.0
            };
            if run_res.is_err() {
                run_span.set_error_kind("runtime");
            }
            drop(run_span);
            let r = run_res.map(|()| {
                let mut chk_span = shared::trace::span("vm.checks", "vm");
                let checks = vm.run_tests();
                chk_span.set_count(checks.len() as u64);
                if checks.iter().any(|c| c.failed()) {
                    chk_span.set_error_kind("check_failed");
                }
                drop(chk_span);
                let (mf, md, records) = machine::run_all(&mut vm, only_filter.as_deref(), json);
                let (rf, rd) = refines::run_all(&mut vm, only_filter.as_deref(), json);
                (u64::MAX - vm.ops_left(), checks, (mf, rf), md, rd, records)
            });
            if r.is_err() {
                shared::trace::mark(
                    shared::trace::TID_MAIN,
                    "vm.run.error",
                    "vm",
                    "running",
                    "err",
                    Some("runtime error (details omitted for safety)"),
                );
            }
            if tracing {
                let flat = vm.trace_spans_take();
                let names: std::collections::HashMap<usize, String> = vm
                    .trace_map()
                    .into_iter()
                    .map(|c| (c.body, c.name))
                    .collect();
                let dropped = flat.first().copied().unwrap_or(0.0).max(0.0) as u64;
                let spans: Vec<(u32, &str, f64, f64)> = flat[1..]
                    .chunks_exact(3)
                    .map(|t| {
                        let body = t[0] as usize;
                        let name = names.get(&body).map(String::as_str).unwrap_or("body");
                        (body as u32, name, t[1], t[2])
                    })
                    .collect();
                let eval_outcome = if r.is_ok() { "ok" } else { "err" };
                shared::trace::record_span(
                    shared::trace::TID_EVAL,
                    "vm.eval",
                    "vm",
                    vm_epoch_us,
                    vm_eval_end_raw_us,
                    "running",
                    eval_outcome,
                    Some(spans.len() as u64),
                );
                shared::trace::record_vm_spans(vm_epoch_us, dropped, flow_id, &spans);
                if let Some(fid) = flow_id {
                    shared::trace::flow_end_at(
                        shared::trace::TID_EVAL,
                        "cli->eval",
                        fid,
                        "flow",
                        vm_epoch_us,
                    );
                }
                vm.trace_spans_enable(false);
            }
            if let Some(t) = t_run {
                eprintln!("MAIN vm_run: {:?}", t.elapsed());
            }
            let t_drop_vm = timing.then(std::time::Instant::now);
            let drop_vm_span = shared::trace::span("teardown.vm_drop", "teardown");
            drop(vm);
            drop(drop_vm_span);
            shared::trace::note_teardown("vm_drop", "measured");
            if let Some(t) = t_drop_vm {
                eprintln!("MAIN drop_vm: {:?}", t.elapsed());
            }
            r
        });
        let t_drop_stmts = timing.then(std::time::Instant::now);
        // `stmts` is pure in-memory AST nodes and this process exits right after `build`.
        std::mem::forget(stmts);
        shared::trace::note_teardown("stmts_drop", "skipped:mem_forget");
        shared::trace::mark(
            shared::trace::TID_MAIN,
            "teardown.stmts_forget",
            "teardown",
            "skipped",
            "skipped",
            Some("std::mem::forget(stmts) on single-shot exit"),
        );
        if let Some(t) = t_drop_stmts {
            eprintln!("MAIN drop_stmts: {:?}", t.elapsed());
        }
        match result {
            Err(report) => {
                report.emit(json);
                stopped(&mut sealed, "the runtime failed");
                return ICE_EXIT_CODE;
            }
            Ok(Err(report)) => {
                stopped(&mut sealed, format!("the program stopped: {report}"));
                if json {
                    diagnostics.push(runtime_report_to_agent_diagnostic(&report));
                    emit_summary(lines, warning_count, diagnostics, json!({"kind":"result"}));
                } else {
                    emit_runtime_error(&report, color);
                }
                return 1;
            }
            Ok(Ok((ops, checks, (machines_failed, refines_failed), machine_diags, refines_diags, records))) => {
                let capillary = affected.map(|plan| plan.finish(&checks));
                let failed: Vec<_> = checks.iter().filter(|c| c.failed()).collect();
                let unreached = checks.iter().filter(|c| c.not_reached).count();
                diagnostics.extend(machine_diags);
                diagnostics.extend(refines_diags);
                // A sealed run that called a refused native fails, also when
                // the program caught the error.
                let denied = sealed
                    .as_deref()
                    .map(sealed::Verdict::denied)
                    .unwrap_or_default();
                let mut verify_failed = machines_failed + refines_failed;
                if !denied.is_empty() {
                    let message = format!(
                        "sealed run: the program called {}, and a sealed run has no host access",
                        denied.join(", ")
                    );
                    if !json {
                        eprintln!("{} {message}", "✕".red());
                    }
                    diagnostics.push(shared::AgentDiagnostic {
                        code: "sealed-denied".into(),
                        severity: "error".into(),
                        span: None,
                        message,
                        rationale: "A sealed run counts only when no call reached the host.".into(),
                        spec_ref: Some("lina.test.sealed".into()),
                        suggested_fix: None,
                    });
                    verify_failed += 1;
                }
                if let Some(verdict) = sealed.as_deref_mut() {
                    verdict.completed = true;
                    verdict.checks = (
                        checks.len() - failed.len() - unreached,
                        failed.len(),
                        unreached,
                    );
                    verdict.machines = records;
                    verdict.machines_failed = machines_failed;
                    verdict.refines_failed = refines_failed;
                }
                if json {
                    for name in &reused {
                        println!(
                            "{}",
                            json!({"kind":"check","name":name,"ok":true,
                            "not_reached":false,"error":null,"cached":true})
                        );
                    }
                    for c in &checks {
                        println!(
                            "{}",
                            json!({"kind":"check","name":c.name,"ok":!c.failed() && !c.not_reached,
                            "not_reached":c.not_reached,"error":c.error})
                        );
                        if let Some(error) = &c.error {
                            diagnostics.push(shared::AgentDiagnostic {
                                code: "check-failed".into(),
                                severity: "error".into(),
                                span: None,
                                message: format!("{}: {error}", c.name),
                                rationale: "The check failed during execution.".into(),
                                spec_ref: Some("check.run.fails".into()),
                                suggested_fix: None,
                            });
                        }
                    }
                    emit_summary(
                        lines,
                        warning_count,
                        diagnostics,
                        json!({
                            "kind":"result","ops":ops,"elapsed_ms":timer.elapsed().as_millis(),
                            "checks_passed":checks.len() - failed.len() - unreached,
                            "checks_failed":failed.len() + verify_failed,"checks_unreached":unreached,
                            "checks_reused":reused.len(),"capillary":capillary
                        }),
                    );
                    return i32::from(!failed.is_empty() || verify_failed > 0);
                }
                for c in &failed {
                    eprintln!(
                        "{} {}: {}",
                        "✕".red(),
                        c.name,
                        c.error.as_deref().unwrap_or("failed")
                    );
                }
                // a `check` in a block no run reached: neither pass nor fail
                // (r[impl check.block.unreached])
                for c in checks.iter().filter(|c| c.not_reached) {
                    eprintln!("{} {}: not reached", "○".bright_black(), c.name);
                }
                if !reused.is_empty() {
                    eprintln!("{} checks reused from the cache", reused.len());
                }
                if !failed.is_empty() || verify_failed > 0 {
                    eprintln!(
                        "{} of {} checks failed",
                        failed.len() + verify_failed,
                        checks.len() + verify_failed
                    );
                }
                // a run's report says what it cost in ops — deterministic,
                // so cost reads as work, not wall time (check.ops); wall
                // time rides along only when `--time` asks
                let detail = if time {
                    format!("ran in {} · {ops} ops", format_duration(timer.elapsed()))
                } else {
                    format!("{ops} ops")
                };
                eprintln!("{}", detail.italic().bright_black());
                if !failed.is_empty() || verify_failed > 0 {
                    return 1;
                }
            }
        }
    }

    if !execute {
        if json {
            emit_summary(
                lines,
                warning_count,
                diagnostics,
                json!({"elapsed_ms":timer.elapsed().as_millis()}),
            );
            return 0;
        }
        let seperator = "-".repeat(50);
        println!("{seperator}");
        println!(
            "  {}",
            format!(
                "Compiled {} lines in {}.",
                lines.to_formatted_string(&Locale::en),
                format_duration(timer.elapsed()),
            )
            .italic()
            .bright_black()
        );
        println!("{seperator}");
    }

    0
}

// bare `mimas foo.mim` means `mimas run foo.mim`; inject `run` when the first
// positional isn't already a subcommand. `mimas` alone still falls through to help.
fn massage_args(mut args: Vec<String>) -> Vec<String> {
    const SUBCOMMANDS: [&str; 14] = [
        "check", "build", "hash", "run", "link", "cpp", "fmt", "help", "iface", "meta", "test",
        "audit", "repl", "embed",
    ];
    let mut i = 1;
    let mut running = false;
    while i < args.len() {
        let a = args[i].as_str();
        if a == "--" {
            break;
        }
        if !running && a == "run" {
            running = true;
            i += 1;
            continue;
        }
        if a == "-e" || a == "-" {
            let stdin = a == "-";
            if !running {
                args.insert(i, "run".into());
                i += 1;
            }
            if stdin {
                // Keep global flags before the first script argument.
                i += 1;
                while i < args.len() {
                    match args[i].as_str() {
                        "--" => break,
                        "--format" | "--trace" => i += 2,
                        "--color" | "--json" | "--time" | "--dump-ir" | "--dump-bytes" => i += 1,
                        flag if flag.starts_with("--format=") || flag.starts_with("--trace=") => {
                            i += 1
                        }
                        _ => {
                            args.insert(i, "--".into());
                            break;
                        }
                    }
                }
            }
            break;
        }
        if a == "--format" || a == "--trace" {
            i += 2;
            continue;
        }
        if a.starts_with('-') {
            i += 1;
            continue;
        }
        if !running && !SUBCOMMANDS.contains(&a) {
            args.insert(i, "run".to_string());
        }
        break;
    }
    args
}

// Only needed when clap could not construct Cli. massage_args has already
// inserted the implicit separator for stdin script arguments.
fn requested_json(args: &[String]) -> bool {
    let mut args = args.iter().skip(1).map(String::as_str);
    while let Some(arg) = args.next() {
        match arg {
            "--" => break,
            "-e" => {
                args.next();
            }
            "--json" | "--format=json" => return true,
            "--format" if args.next() == Some("json") => return true,
            _ => {}
        }
    }
    false
}

fn resolve_path(path: Option<PathBuf>) -> PathBuf {
    path.unwrap_or_else(|| std::env::current_dir().expect("Cannot access the current directory!"))
}

fn emit_runtime_error(report: &miette::Report, color: bool) {
    render::emit(report.as_ref(), color);
}

fn runtime_report_to_agent_diagnostic(report: &miette::Report) -> shared::AgentDiagnostic {
    if let Some(rt) = report.downcast_ref::<vm::LocatedRtErr>() {
        return rt.to_agent_diagnostic();
    }
    solve::report_to_agent_diagnostic(report)
}

fn emit_errors(summary: &build::SolveSummary, color: bool) {
    for error in &summary.errors {
        render::emit(error.as_ref(), color);
    }
}

fn emit_warnings(summary: &build::SolveSummary, color: bool) {
    for warning in &summary.warnings {
        render::emit(warning.as_ref(), color);
    }
}

fn report_meta_errors(summary: &build::SolveSummary) {
    if !summary.io_errors.is_empty() {
        println!(
            "\n{}: The following errors occurred while trying to read your project's files...",
            "error".bright_red().bold()
        );
        summary.io_errors.iter().for_each(|error| {
            println!("{error}");
        })
    }
}

fn format_duration(d: Duration) -> String {
    if d.as_micros() < 1000 {
        format!("{}µs", d.as_micros())
    } else if d.as_millis() < 1000 {
        format!("{}ms", d.as_millis())
    } else {
        format!("{:.2}s", d.as_secs_f32())
    }
}
