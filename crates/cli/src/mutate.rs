//! `lina test --mutate`: mutation testing with the checks of the script.
//!
//! The run puts one small bug at a time in the script. Capillary plans
//! each mutant: a check whose fingerprint did not change cannot see the
//! bug, so only the checks that reach the changed definition run. A
//! mutant that fails a check is killed. A mutant that passes them all
//! survived.

use compile::mutate::{Class, Mutant, mutants};
use serde_json::{Value, json};
use solve::query::QueryDb;
use std::{
    collections::BTreeSet,
    path::{Path, PathBuf},
};

/// The text of the Vm error for a run that used its whole op budget.
const OUT_OF_OPS: &str = "op budget ran out";

/// A mutant run has at least this many ops, so a slow check is not a
/// timeout.
const MIN_BUDGET: u64 = 2_000_000;

/// What `lina test --mutate` was asked for.
#[derive(Debug, Default, Clone)]
pub struct Options {
    /// Only the mutants in this function.
    pub only: Option<String>,
    /// The op budget of one mutant run.
    pub budget: Option<u64>,
    /// The mutant classes, with commas between them. All when `None`.
    pub classes: Option<String>,
}

/// What the checks said about one program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Outcome {
    /// Every check passed. For a mutant: it survived.
    Passed,
    /// These checks failed.
    Failed {
        by: Vec<String>,
        first_error: String,
    },
    /// It did not check or compile. A mutant like this is no test.
    Invalid { why: String },
    /// It ran out of ops: a loop that does not end.
    Timeout,
}

/// One run: the outcome, how many checks ran, and the ops of the run.
#[derive(Debug, Clone)]
pub struct Ran {
    pub outcome: Outcome,
    pub checks: Vec<(String, bool)>,
    pub ops: u64,
}

/// Compile `source` as the script at `path` and run its checks, without
/// the checks in `skip`. `budget` bounds the whole run, top level and
/// checks.
pub fn execute(path: &Path, source: &str, skip: &BTreeSet<String>, budget: Option<u64>) -> Ran {
    let invalid = |why: String| Ran {
        outcome: Outcome::Invalid { why },
        checks: Vec::new(),
        ops: 0,
    };
    let ran = crate::ice::catch("mutant", || {
        let (mut vm, summary) =
            crate::build::solve_input(path, Some(Ok(source.to_owned())), true, false);
        if summary.had_errors() {
            let why = summary
                .errors
                .first()
                .map(|e| format!("{e:?}"))
                .or_else(|| summary.io_errors.first().map(ToString::to_string))
                .unwrap_or_default();
            return invalid(why);
        }
        let (stmts, solver, sources, intrinsics) = summary.into_compilation();
        let resolutions = solve::Resolutions::from(solver);
        let mut ir = compile::Ir::new(resolutions, intrinsics);
        ir.lower(&stmts);
        let program = compile::Compiler::new().compile(&mut ir);
        vm.fixture::<library::ScriptArgs>()
            .set(vec![path.to_string_lossy().into_owned()]);
        vm.fixture::<library::ExitTrap>().enable();
        vm.load_program(program);
        if !skip.is_empty() {
            vm.retain_tests(|name| !skip.contains(name));
        }
        vm.set_sources(sources);
        let start = budget.unwrap_or(u64::MAX);
        if let Some(ops) = budget {
            vm.set_op_budget(ops);
        }
        // A runaway `push` must not take the machine with it.
        vm.set_mem_budget(1 << 30);
        if let Err(report) = vm.run() {
            let text = format!("{report:?}");
            let outcome = if text.contains(OUT_OF_OPS) {
                Outcome::Timeout
            } else {
                Outcome::Failed {
                    by: vec!["the top level".to_owned()],
                    first_error: text,
                }
            };
            return Ran {
                outcome,
                checks: Vec::new(),
                ops: start.saturating_sub(vm.ops_left()),
            };
        }
        let results = vm.run_tests();
        let ops = start.saturating_sub(vm.ops_left());
        let failed: Vec<_> = results.iter().filter(|r| r.failed()).collect();
        let timeout = failed
            .iter()
            .any(|r| r.error.as_deref().is_some_and(|e| e.contains(OUT_OF_OPS)));
        let outcome = if failed.is_empty() {
            Outcome::Passed
        } else if timeout {
            Outcome::Timeout
        } else {
            Outcome::Failed {
                by: failed.iter().map(|r| r.name.clone()).collect(),
                first_error: failed[0].error.clone().unwrap_or_default(),
            }
        };
        Ran {
            outcome,
            checks: results
                .iter()
                .map(|r| (r.name.clone(), !r.failed() && !r.not_reached))
                .collect(),
            ops,
        }
    });
    ran.unwrap_or_else(|report| invalid(format!("the compiler stopped: {}", report.info.message)))
}

/// The op budget of a mutant: generous beside the unmutated run, so only
/// a loop that does not end reaches it.
pub fn budget_for(baseline_ops: u64) -> u64 {
    baseline_ops.saturating_mul(10).max(MIN_BUDGET)
}

fn classes(list: Option<&str>) -> Result<Vec<Class>, String> {
    let Some(list) = list else {
        return Ok(Class::ALL.to_vec());
    };
    let mut out = Vec::new();
    for name in list.split(',').map(str::trim).filter(|n| !n.is_empty()) {
        let class = Class::parse(name).ok_or_else(|| {
            let known: Vec<_> = Class::ALL.iter().map(|c| c.name()).collect();
            format!(
                "no mutant class `{name}`: the classes are {}",
                known.join(", ")
            )
        })?;
        if !out.contains(&class) {
            out.push(class);
        }
    }
    Ok(out)
}

/// The status of one mutant and the checks that judged it.
struct Verdict {
    status: &'static str,
    killed_by: Vec<String>,
    why: String,
    checks_run: usize,
    checks_pruned: usize,
}

fn line_of(src: &str, line: usize) -> &str {
    src.lines().nth(line.saturating_sub(1)).unwrap_or("").trim()
}

fn mutant_json(file: &str, src: &str, mutated: &str, m: &Mutant, v: &Verdict) -> Value {
    json!({
        "kind": "mutant",
        "id": m.id,
        "status": v.status,
        "class": m.class.name(),
        "file": file,
        "line": m.line,
        "col": m.col,
        "end_line": m.end_line,
        "end_col": m.end_col,
        "function": m.function,
        "original": m.original,
        "replacement": m.replacement,
        "before": line_of(src, m.line),
        "after": line_of(mutated, m.line),
        "killed_by": v.killed_by,
        "why": v.why,
        "checks_run": v.checks_run,
        "checks_pruned": v.checks_pruned,
    })
}

fn fail(json: bool, message: &str) -> i32 {
    if json {
        println!(
            "{}",
            json!({"kind": "result", "ok": false, "error": message})
        );
    } else {
        eprintln!("{message}");
    }
    2
}

fn shown(path: &Path) -> String {
    let name = path.to_string_lossy().into_owned();
    let base = std::env::current_dir()
        .ok()
        .and_then(|dir| dir.canonicalize().ok())
        .map(|dir| format!("{}/", dir.to_string_lossy()));
    match base {
        Some(base) => name
            .strip_prefix(&base)
            .map_or_else(|| name.clone(), str::to_owned),
        None => name,
    }
}

/// Run the mutants of the script at `path`. Exit 0 when no mutant
/// survived, 1 when one did, 2 when the unmutated script does not pass.
// r[impl lina.test.mutate]
pub fn run(path: &Path, options: &Options, json: bool) -> i32 {
    let path: PathBuf = match path.canonicalize() {
        Ok(path) if path.is_file() => path,
        Ok(path) => {
            return fail(
                json,
                &format!("{}: --mutate takes one script file", path.display()),
            );
        }
        Err(e) => return fail(json, &format!("{}: {e}", path.display())),
    };
    let src = match std::fs::read_to_string(&path) {
        Ok(src) => src,
        Err(e) => return fail(json, &format!("{}: {e}", path.display())),
    };
    let file = shown(&path);
    let wanted = match classes(options.classes.as_deref()) {
        Ok(wanted) => wanted,
        Err(message) => return fail(json, &message),
    };
    let (mut list, skipped) = match mutants(&src, &wanted) {
        Ok(found) => found,
        Err(message) => return fail(json, &format!("{file}: {message}")),
    };
    if let Some(only) = &options.only {
        // r[impl lina.test.only]
        let mut db = QueryDb::default();
        db.scan_source(&file, &src);
        if db.meta(false).named(only).is_empty() {
            return fail(json, &format!("{file}: no function `{only}`"));
        }
        let short = only.rsplit("::").next().unwrap_or(only);
        list.retain(|m| m.function == short);
    }

    // The unmutated script: every check must pass, or no mutant result
    // means anything.
    let lib = vm::Vm::new().install_library(library::std);
    let workers = std::thread::available_parallelism().map_or(1, usize::from);
    let mut db = QueryDb::default();
    let plan = db.files(std::slice::from_ref(&path), &lib, workers);
    if plan.artifact.is_none() {
        let first = plan
            .diagnostics
            .first()
            .map_or_else(String::new, |d| format!(": {}", d.message));
        return fail(json, &format!("{file}: the script does not check{first}"));
    }
    let baseline = execute(&path, &src, &BTreeSet::new(), None);
    if baseline.outcome != Outcome::Passed {
        let why = match &baseline.outcome {
            Outcome::Failed { by, first_error } => {
                format!("{} failed: {first_error}", by.join(", "))
            }
            Outcome::Invalid { why } => why.clone(),
            Outcome::Timeout | Outcome::Passed => "ran out of ops".to_owned(),
        };
        return fail(
            json,
            &format!("{file}: the checks do not pass without a mutant: {why}"),
        );
    }
    db.record_checks(
        baseline
            .checks
            .iter()
            .map(|(name, ok)| (name.as_str(), *ok)),
    );
    let checks_total = baseline.checks.len();
    let budget = options.budget.unwrap_or_else(|| budget_for(baseline.ops));
    if !json {
        println!(
            "{file}: {} mutants, {checks_total} checks, {budget} ops for each mutant",
            list.len()
        );
    }

    let mut counts = [0usize; 5];
    let (mut checks_run, mut checks_pruned) = (0usize, 0usize);
    for m in &list {
        let mutated = m.apply(&src);
        let planned = match db.set_overlay(&path, Some(mutated.clone())) {
            Ok(()) => db.files(std::slice::from_ref(&path), &lib, workers),
            Err(e) => return fail(json, &format!("{file}: {e}")),
        };
        let verdict = if planned.artifact.is_none() {
            let why = planned
                .diagnostics
                .first()
                .map_or_else(String::new, |d| d.code.to_owned());
            Verdict {
                status: "invalid",
                killed_by: Vec::new(),
                why,
                checks_run: 0,
                checks_pruned: 0,
            }
        } else if planned.stats.rerun_checks.is_empty() {
            // No check can reach the changed definition.
            Verdict {
                status: "survived",
                killed_by: Vec::new(),
                why: "no check reaches this code".to_owned(),
                checks_run: 0,
                checks_pruned: checks_total,
            }
        } else {
            let skip: BTreeSet<String> = planned.stats.reused_checks.iter().cloned().collect();
            let ran = execute(&path, &mutated, &skip, Some(budget));
            let run = ran.checks.len();
            let pruned = checks_total.saturating_sub(run);
            let (status, killed_by, why) = match ran.outcome {
                Outcome::Passed => ("survived", Vec::new(), String::new()),
                Outcome::Failed { by, first_error } => ("killed", by, first_error),
                Outcome::Timeout => ("timeout", Vec::new(), OUT_OF_OPS.to_owned()),
                Outcome::Invalid { why } => ("invalid", Vec::new(), why),
            };
            Verdict {
                status,
                killed_by,
                why,
                checks_run: run,
                checks_pruned: pruned,
            }
        };
        let slot = match verdict.status {
            "killed" => 0,
            "survived" => 1,
            "timeout" => 2,
            _ => 3,
        };
        counts[slot] += 1;
        if verdict.status == "survived" && verdict.checks_run == 0 {
            counts[4] += 1;
        }
        checks_run += verdict.checks_run;
        checks_pruned += verdict.checks_pruned;
        if json {
            println!("{}", mutant_json(&file, &src, &mutated, m, &verdict));
            continue;
        }
        let place = format!("{file}:{}:{}", m.line, m.col);
        let inside = if m.function.is_empty() {
            String::new()
        } else {
            format!("  in {}", m.function)
        };
        println!(
            "{:8}  {place}  {:6}  {}{inside}",
            verdict.status,
            m.class.name(),
            m.change()
        );
        if verdict.status == "survived" {
            println!("  - {}", line_of(&src, m.line));
            println!("  + {}", line_of(&mutated, m.line));
            if !verdict.why.is_empty() {
                println!("  {}", verdict.why);
            }
        }
    }
    if let Err(e) = db.set_overlay(&path, None) {
        return fail(json, &format!("{file}: {e}"));
    }

    let [killed, survived, timeout, invalid, uncovered] = counts;
    // A timeout is a detected bug: the checks did not pass.
    let judged = killed + survived + timeout;
    let score = if judged == 0 {
        100.0
    } else {
        ((killed + timeout) as f64) * 100.0 / (judged as f64)
    };
    if json {
        println!(
            "{}",
            json!({
                "kind": "result",
                "ok": survived == 0,
                "file": file,
                "mutants": list.len(),
                "killed": killed,
                "survived": survived,
                "timeout": timeout,
                "invalid": invalid,
                "uncovered": uncovered,
                "score": (score * 10.0).round() / 10.0,
                "budget": budget,
                "baseline_ops": baseline.ops,
                "checks": checks_total,
                "checks_run": checks_run,
                "checks_pruned": checks_pruned,
                "skipped": {
                    "unlocated": skipped.unlocated,
                    "in_checks": skipped.in_checks,
                    "unparseable": skipped.unparseable,
                    "duplicate": skipped.duplicate,
                },
            })
        );
    } else {
        println!(
            "{} mutants: {killed} killed, {survived} survived, {timeout} timed out, \
             {invalid} invalid. Score {score:.1}%.",
            list.len()
        );
        println!(
            "Checks run: {checks_run}. Capillary pruned {checks_pruned} that no mutant could reach."
        );
    }
    i32::from(survived > 0)
}
