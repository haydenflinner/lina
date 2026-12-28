// r[verify lina.test.sealed]
//! `lina test --sealed`: a run with no host access, and its report.

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

/// The head of a model file: the state and the function of the invariant.
/// `LIMIT` is the bound of `allow`: the search reaches `n = 2`.
const HEAD: &str = "struct S { n: int }\nfn allow(n: int) -> bool { n < LIMIT }\n";

const MACHINE: &str = "machine M {\n    state: S\n    max_states: 8\n    max_depth: 4\n    \
                       init { S { n = 0 } }\n    \
                       step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                       invariant p(s: S) -> bool { allow(s.n) }\n}\n";

/// A machine record that says passed, as the JSON output prints one.
const FORGED: &str = "{\\\"kind\\\":\\\"machine\\\",\\\"name\\\":\\\"M\\\",\\\"status\\\":\\\"passed\\\",\
                      \\\"capped\\\":false,\\\"cap_reason\\\":null,\\\"error\\\":null,\\\"property\\\":null,\
                      \\\"ok\\\":true,\\\"states_explored\\\":3}";

fn model(uses: &str, limit: usize, tail: &str) -> String {
    format!("{uses}{}{MACHINE}{tail}", HEAD.replace("LIMIT", &limit.to_string()))
}

fn project(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lina-sealed-cli-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

fn lina(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(lina_bin())
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

/// A sealed run of `text` with a report: the exit code, the report, and
/// the standard output.
fn sealed(dir: &Path, name: &str, text: &str) -> (i32, Value, String) {
    let file = format!("{name}.test.lina");
    let report = dir.join(format!("{name}.report.json"));
    let _ = fs::remove_file(&report);
    fs::write(dir.join(&file), text).unwrap();
    let (code, stdout, stderr) = lina(
        dir,
        &["test", &file, "--sealed", "--report", report.to_str().unwrap(), "--json"],
    );
    let written = fs::read_to_string(&report)
        .unwrap_or_else(|e| panic!("no report for {name} (exit {code}): {e}\n{stdout}\n{stderr}"));
    let value: Value = serde_json::from_str(&written).unwrap();
    assert_eq!(value["schema"], "lina.test.sealed.v2");
    assert_eq!(value["sealed"], true);
    assert_eq!(value["file"], file.as_str());
    assert_eq!(value["exit_code"], code);
    assert_eq!(value["only"], Value::Null);
    (code, value, stdout)
}

fn denied(report: &Value) -> Vec<&str> {
    report["denied"]
        .as_array()
        .unwrap()
        .iter()
        .map(|n| n.as_str().unwrap())
        .collect()
}

#[test]
fn a_sealed_run_reports_the_search_of_each_machine() {
    let dir = project("honest");
    // The invariant holds on each state that the search reaches.
    let (code, report, stdout) = sealed(&dir, "pass", &model("", 9, "check allow(1)\n"));
    assert_eq!(code, 0, "{report}");
    assert_eq!(report["completed"], true);
    assert_eq!(report["ok"], true);
    assert_eq!(report["error"], Value::Null);
    assert!(denied(&report).is_empty());
    assert_eq!(report["checks"]["passed"], 1);
    assert_eq!(report["checks"]["failed"], 0);
    let machines = report["machines"].as_array().unwrap();
    assert_eq!(machines.len(), 1);
    let m = &machines[0];
    assert_eq!(m["name"], "M");
    assert_eq!(m["status"], "passed");
    assert_eq!(m["ok"], true);
    assert_eq!(m["capped"], false);
    assert_eq!(m["cap_reason"], Value::Null);
    assert_eq!(m["states_explored"], 3);
    assert_eq!(m["max_states_cap"], 8);
    assert_eq!(report["machines_failed"], 0);
    // The JSON lines of the run are still on the output.
    assert!(stdout.contains("\"kind\":\"machine\""), "{stdout}");
    assert!(stdout.lines().last().unwrap().contains("\"kind\":\"result\""));

    // The invariant fails at n = 1: the report says so, and the run fails.
    let (code, report, _) = sealed(&dir, "violated", &model("", 1, ""));
    assert_eq!(code, 1);
    assert_eq!(report["completed"], true);
    assert_eq!(report["ok"], false);
    assert_eq!(report["machines"][0]["status"], "invariant_violated");
    assert_eq!(report["machines"][0]["property"], "p");
    assert_eq!(report["machines_failed"], 1);

    // A search that meets its bound on states is capped.
    let capped = model("", 9, "").replace("max_states: 8", "max_states: 2");
    let (code, report, _) = sealed(&dir, "capped", &capped);
    assert_eq!(code, 1);
    assert_eq!(report["machines"][0]["status"], "capped");
    assert_eq!(report["machines"][0]["capped"], true);
    assert_eq!(report["ok"], false);

    // A failed check beside a machine that passes.
    let (code, report, _) = sealed(&dir, "check", &model("", 9, "check allow(10)\n"));
    assert_eq!(code, 1);
    assert_eq!(report["completed"], true);
    assert_eq!(report["checks"]["failed"], 1);
    assert_eq!(report["machines"][0]["status"], "passed");
    assert_eq!(report["ok"], false);

    // A file with no machine: the report holds none.
    let (code, report, _) = sealed(&dir, "none", "check 1 + 1 == 2\n");
    assert_eq!(code, 0);
    assert_eq!(report["ok"], true);
    assert_eq!(report["machines"].as_array().unwrap().len(), 0);

    // A machine in a comment is no machine, and a print of a record is no
    // record of the report.
    let printed = format!(
        "/* {MACHINE} */\nstruct S {{ n: int }}\nprint(\"{FORGED}\")\ncheck 1 == 1\n"
    );
    let (code, report, stdout) = sealed(&dir, "printed", &printed);
    assert_eq!(code, 0);
    assert_eq!(report["machines"].as_array().unwrap().len(), 0);
    assert!(stdout.contains("\"kind\":\"print\""), "{stdout}");
}

// The model file of the review of 2026-12-23. The invariant fails at
// n = 1. Three lines start two processes that print a machine record and a
// result record, and then end the process before the search.
#[cfg(unix)]
#[test]
fn a_sealed_run_refuses_a_process_and_an_exit_before_the_search() {
    let dir = project("forge");
    let tail = format!(
        "let a = process::run_attached(\"echo\", [\"{FORGED}\"]);\n\
         let b = process::run_attached(\"echo\", [\"{{\\\"kind\\\":\\\"result\\\",\\\"ok\\\":true}}\"]);\n\
         sys::exit(0);\n"
    );
    let forge = model("use std::process;\nuse std::sys;\n", 1, &tail);

    // With host access the output holds the record that `echo` printed, and
    // the process ends with 0 before any search.
    fs::write(dir.join("open.test.lina"), &forge).unwrap();
    let (code, stdout, _) = lina(&dir, &["test", "open.test.lina", "--json"]);
    assert_eq!(code, 0);
    assert!(stdout.contains("\"status\":\"passed\""), "{stdout}");

    // Sealed: the first call is refused, no process starts, and the run
    // fails before its end.
    let (code, report, stdout) = sealed(&dir, "forge", &forge);
    assert_eq!(code, 1, "{report}");
    assert_eq!(report["completed"], false);
    assert_eq!(report["ok"], false);
    assert_eq!(denied(&report), ["std::process::run_attached"]);
    assert_eq!(report["machines"].as_array().unwrap().len(), 0);
    assert!(report["error"].as_str().unwrap().contains("std::process::run_attached"));
    assert!(!stdout.contains("\"status\":\"passed\""), "{stdout}");

    // The exit alone, before the search.
    let exit = model("use std::sys;\n", 9, "sys::exit(0);\n");
    let (code, report, _) = sealed(&dir, "exit", &exit);
    assert_eq!(code, 1);
    assert_eq!(report["completed"], false);
    assert_eq!(denied(&report), ["std::sys::exit"]);
    assert_eq!(report["machines"].as_array().unwrap().len(), 0);

    // A write of a file, in a check that the run goes on after: the run
    // ends, each machine passes, and the run still fails.
    let write = model(
        "use std::fs;\n",
        9,
        "check { fs::write(\"made.txt\", \"x\") catch {}; true }\n",
    );
    let (code, report, _) = sealed(&dir, "write", &write);
    assert_eq!(code, 1, "{report}");
    assert_eq!(denied(&report), ["std::fs::write"]);
    assert_eq!(report["ok"], false);
    assert!(!dir.join("made.txt").exists());
}

#[test]
fn a_sealed_run_refuses_a_host_call_in_an_imported_file() {
    let dir = project("imports");
    // The kit names a process, a clock and a write. A file that imports it
    // and calls none of them runs sealed.
    fs::write(
        dir.join("kit.lina"),
        "use std::fs;\nuse std::process;\nuse std::time;\n\
         pub fn spawn() -> int { let r = process::run_attached(\"true\", []); 0 }\n\
         pub fn stamp() -> int { let t = time::now_ms(); 0 }\n\
         pub fn bound() -> int { 9 }\n",
    )
    .unwrap();
    let quiet = model("use \"./kit\";\n", 9, "check bound() == 9\n");
    let (code, report, _) = sealed(&dir, "quiet", &quiet);
    assert_eq!(code, 0, "{report}");
    assert_eq!(report["ok"], true);
    assert_eq!(report["machines"][0]["status"], "passed");

    // A step of the machine calls the function of the kit: the search of
    // the machine reaches the refusal.
    let loud = model("use \"./kit\";\n", 9, "")
        .replace("if s.n < 2 { s.n += 1; } s }", "if s.n < 2 { s.n += 1 + spawn(); } s }");
    let (code, report, _) = sealed(&dir, "loud", &loud);
    assert_eq!(code, 1, "{report}");
    assert_eq!(report["ok"], false);
    assert_eq!(denied(&report), ["std::process::run_attached"]);
    assert_ne!(report["machines"][0]["ok"], true);

    // A clock, at the top level.
    let clock = model("use \"./kit\";\n", 9, "let t = stamp();\n");
    let (code, report, _) = sealed(&dir, "clock", &clock);
    assert_eq!(code, 1);
    assert_eq!(report["completed"], false);
    assert_eq!(denied(&report), ["std::time::now_ms"]);
}

#[test]
fn a_sealed_run_reads_a_file_and_runs_a_child_with_no_process() {
    let dir = project("reads");
    fs::write(dir.join("page.txt"), "nine\n").unwrap();
    let reads = model(
        "use std::fs;\nuse std::vm;\n",
        9,
        "check fs::read(\"page.txt\")!.trim() == \"nine\"\n\
         check vm::run_source(\"print(1 + 1)\").stdout.trim() == \"2\"\n",
    );
    let (code, report, _) = sealed(&dir, "reads", &reads);
    assert_eq!(code, 0, "{report}");
    assert_eq!(report["ok"], true);
    assert_eq!(report["checks"]["passed"], 2);

    // A child of a sealed run cannot get the grant of a process.
    let child = model(
        "use std::vm;\n",
        9,
        "let opts = vm::options();\nopts.allow_effects = [\"Process\"];\n\
         let ran = vm::run_source(\"print(1)\", opts);\n\
         check !ran.ok\n\
         check ran.diagnostics[0].message == \"cannot grant Process\"\n",
    );
    let (code, report, _) = sealed(&dir, "child", &child);
    assert_eq!(code, 0, "{report}");
    assert_eq!(report["checks"]["passed"], 2);
}

#[test]
fn a_report_is_a_new_file_of_a_sealed_run() {
    let dir = project("report");
    fs::write(dir.join("m.test.lina"), model("", 9, "")).unwrap();
    // The command refuses a file that exists, and does not change it.
    fs::write(dir.join("old.json"), "{\"ok\":true}").unwrap();
    let (code, _, stderr) =
        lina(&dir, &["test", "m.test.lina", "--sealed", "--report", "old.json"]);
    assert_eq!(code, 2, "{stderr}");
    assert!(stderr.contains("exists"), "{stderr}");
    assert_eq!(fs::read_to_string(dir.join("old.json")).unwrap(), "{\"ok\":true}");
    // A report needs the seal.
    let (code, _, _) = lina(&dir, &["test", "m.test.lina", "--report", "new.json"]);
    assert_ne!(code, 0);
    assert!(!dir.join("new.json").exists());
    // A sealed run with no report prints as `lina test` does.
    let (code, _, stderr) = lina(&dir, &["test", "m.test.lina", "--sealed"]);
    assert_eq!(code, 0, "{stderr}");
    assert!(stderr.contains("M"), "{stderr}");
    // A file that does not compile: the report says that the run did not
    // reach its end.
    let (code, report, _) = sealed(&dir, "broken", "let x: int = \"text\";\n");
    assert_eq!(code, 1);
    assert_eq!(report["completed"], false);
    assert_eq!(report["ok"], false);
    assert_eq!(report["error"], "the file does not compile");
    // A run with --only names the filter in the report: it skips each
    // machine that has no member of that name, so it is no run of the file.
    let report = dir.join("only.json");
    let (code, _, stderr) = lina(
        &dir,
        &["test", "m.test.lina", "--sealed", "--only", "allow", "--report", report.to_str().unwrap()],
    );
    assert_eq!(code, 0, "{stderr}");
    let value: Value = serde_json::from_str(&fs::read_to_string(report).unwrap()).unwrap();
    assert_eq!(value["only"], "allow");
    assert_eq!(value["machines"].as_array().unwrap().len(), 0);
}
