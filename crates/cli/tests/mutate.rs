// r[verify lina.test.mutate]
// r[verify lina.test.deny-todo]
// r[verify lina.test.only]
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const LIB: &str = "fn clamp(n: int, lo: int, hi: int) -> int {\n    \
                   if n < lo { return lo }\n    if n > hi { return hi }\n    n\n}\n\
                   fn area(w: int, h: int) -> int { w * h }\n\
                   fn spare(n: int) -> int { n + 1 }\n\
                   check clamp(5, 0, 10) == 5\n\
                   check clamp(0 - 3, 0, 10) == 0\n\
                   check clamp(12, 0, 10) == 10\n\
                   check area(2, 3) == 6\n";
const LOOP: &str = "fn count(n: int) -> int {\n    let i = 0\n    while i < n { i += 1 }\n    i\n}\n\
                    check count(3) == 3\n";
const HOLES: &str = "fn later(n: int) -> int { todo(\"write it\") }\n\
                     fn done(n: int) -> int { n + 1 }\ncheck done(1) == 2\n";

fn project(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lina-mutate-cli-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("lib.lina"), LIB).unwrap();
    fs::write(dir.join("loop.lina"), LOOP).unwrap();
    fs::write(dir.join("holes.lina"), HOLES).unwrap();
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

/// The exit code, the `mutant` lines and the last line of a JSON run.
fn jsonl(dir: &Path, args: &[&str]) -> (i32, Vec<Value>, Value) {
    let (code, stdout, stderr) = lina(dir, args);
    let mut lines: Vec<Value> = stdout
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("{e}: {line} {stderr}")))
        .collect();
    let last = lines.pop().unwrap_or_else(|| panic!("no output: {stderr}"));
    lines.retain(|line| line["kind"] == "mutant");
    (code, lines, last)
}

fn count(value: &Value, key: &str) -> u64 {
    value[key]
        .as_u64()
        .unwrap_or_else(|| panic!("no {key} in {value}"))
}

#[test]
fn mutate_reports_each_mutant_and_runs_only_the_reached_checks() {
    let dir = project("mutate");
    let (code, mutants, result) = jsonl(&dir, &["test", "lib.lina", "--mutate", "--json"]);
    assert_eq!(code, 1, "{result}");
    assert_eq!(result["kind"], "result");
    assert_eq!(result["ok"], false);
    assert_eq!(result["file"], "lib.lina");
    assert_eq!(count(&result, "checks"), 4);
    assert_eq!(count(&result, "mutants") as usize, mutants.len());
    assert_eq!(
        count(&result, "killed")
            + count(&result, "survived")
            + count(&result, "timeout")
            + count(&result, "invalid"),
        count(&result, "mutants"),
        "{result}"
    );
    assert!(count(&result, "killed") > 0, "{result}");
    assert!(count(&result, "uncovered") > 0, "{result}");
    assert!(count(&result, "checks_pruned") > 0, "{result}");

    // Each mutant has its exact place and the line before and after.
    for mutant in &mutants {
        assert_eq!(mutant["file"], "lib.lina");
        assert!(count(mutant, "line") >= 1 && count(mutant, "col") >= 1);
        assert_ne!(mutant["before"], mutant["after"], "{mutant}");
    }
    // One check reaches `area`. The other three do not run for its mutants.
    let int_div = mutants
        .iter()
        .find(|m| m["function"] == "area" && m["replacement"] == "~/")
        .expect("the `*` to `~/` mutant");
    assert_eq!(int_div["status"], "killed", "{int_div}");
    assert_eq!(int_div["class"], "arith");
    assert_eq!((count(int_div, "line"), count(int_div, "col")), (6, 36));
    assert_eq!(int_div["killed_by"][0], "area(2, 3) == 6");
    assert_eq!(count(int_div, "checks_run"), 1, "{int_div}");
    assert_eq!(count(int_div, "checks_pruned"), 3, "{int_div}");
    // `/` gives a float where the function returns an int: it does not check.
    let float_div = mutants
        .iter()
        .find(|m| m["function"] == "area" && m["replacement"] == "/")
        .expect("the `*` to `/` mutant");
    assert_eq!(float_div["status"], "invalid", "{float_div}");
    // No check reaches `spare`, so its mutants survive and no check runs.
    let spare: Vec<_> = mutants
        .iter()
        .filter(|m| m["function"] == "spare")
        .collect();
    assert!(!spare.is_empty());
    for mutant in spare {
        assert_eq!(mutant["status"], "survived", "{mutant}");
        assert_eq!(count(mutant, "checks_run"), 0);
        assert_eq!(mutant["why"], "no check reaches this code");
    }
    // A return forced to the wrong value is seen by the three clamp checks.
    let forced = mutants
        .iter()
        .find(|m| m["function"] == "clamp" && m["class"] == "return" && m["original"] == "n")
        .expect("the return mutant");
    assert_eq!(forced["status"], "killed", "{forced}");
    assert_eq!(count(forced, "checks_run"), 3, "{forced}");

    // The same sources give the same report.
    let (_, again, _) = jsonl(&dir, &["test", "lib.lina", "--mutate", "--json"]);
    assert_eq!(mutants, again);

    // The text form shows a survivor as a two-line diff.
    let (code, text, _) = lina(&dir, &["test", "lib.lina", "--mutate"]);
    assert_eq!(code, 1);
    assert!(text.contains("survived  lib.lina:7:"), "{text}");
    assert!(
        text.contains("  - fn spare(n: int) -> int { n + 1 }"),
        "{text}"
    );
    assert!(
        text.contains("  + fn spare(n: int) -> int { n - 1 }"),
        "{text}"
    );
    assert!(text.contains("Capillary pruned"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn mutate_takes_a_function_a_class_list_and_a_budget() {
    let dir = project("options");
    let (code, mutants, result) = jsonl(
        &dir,
        &["test", "lib.lina", "--mutate", "--only", "area", "--json"],
    );
    assert!(!mutants.is_empty());
    assert!(
        mutants.iter().all(|m| m["function"] == "area"),
        "{mutants:?}"
    );
    assert_eq!(count(&result, "uncovered"), 0);
    assert_eq!(code, i32::from(count(&result, "survived") > 0));
    let (code, _, result) = jsonl(
        &dir,
        &["test", "lib.lina", "--mutate", "--only", "nope", "--json"],
    );
    assert_eq!(code, 2);
    assert!(
        result["error"]
            .as_str()
            .unwrap()
            .contains("no function `nope`")
    );

    let (_, mutants, _) = jsonl(
        &dir,
        &[
            "test",
            "lib.lina",
            "--mutate",
            "--classes",
            "cmp,cond",
            "--json",
        ],
    );
    assert!(!mutants.is_empty());
    assert!(
        mutants
            .iter()
            .all(|m| m["class"] == "cmp" || m["class"] == "cond")
    );
    let (code, _, result) = jsonl(
        &dir,
        &[
            "test",
            "lib.lina",
            "--mutate",
            "--classes",
            "nope",
            "--json",
        ],
    );
    assert_eq!(code, 2);
    assert!(
        result["error"]
            .as_str()
            .unwrap()
            .contains("no mutant class `nope`")
    );

    // A loop with no end stops at the budget and counts as a timeout.
    let (_, mutants, result) = jsonl(
        &dir,
        &[
            "test",
            "loop.lina",
            "--mutate",
            "--classes",
            "arith",
            "--budget",
            "50000",
            "--json",
        ],
    );
    assert_eq!(count(&result, "budget"), 50000);
    let reversed = mutants
        .iter()
        .find(|m| m["replacement"] == "-=")
        .expect("the `+=` to `-=` mutant");
    assert_eq!(reversed["status"], "timeout", "{reversed}");
    assert!(count(&result, "timeout") >= 1);

    // The checks must pass before a mutant means anything.
    fs::write(
        dir.join("red.lina"),
        "fn one() -> int { 1 }\ncheck one() == 2\n",
    )
    .unwrap();
    let (code, _, result) = jsonl(&dir, &["test", "red.lina", "--mutate", "--json"]);
    assert_eq!(code, 2);
    assert!(
        result["error"].as_str().unwrap().contains("do not pass"),
        "{result}"
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn deny_todo_refuses_a_hole_before_the_command_runs() {
    let dir = project("holes");
    // Without the flag a hole that no check reaches is no error.
    let (code, _, plain) = jsonl(&dir, &["check", "holes.lina", "--json"]);
    assert_eq!(code, 0, "{plain}");
    let (code, _, denied) = jsonl(&dir, &["check", "holes.lina", "--deny-todo", "--json"]);
    assert_eq!(code, 1, "{denied}");
    assert_eq!(denied["ok"], false);
    assert_eq!(denied["error_count"], 1);
    let diag = &denied["diagnostics"][0];
    assert_eq!(diag["code"], "deny-todo");
    assert_eq!(diag["span"]["file"], "holes.lina");
    assert_eq!(diag["span"]["line"], 1);
    assert_eq!(diag["span"]["col"], 27);
    assert!(
        diag["message"]
            .as_str()
            .unwrap()
            .contains("`todo()` is a hole in `later`")
    );

    for command in ["run", "test"] {
        let (code, stdout, stderr) = lina(&dir, &[command, "holes.lina", "--deny-todo"]);
        assert_eq!(code, 1, "{command}: {stdout} {stderr}");
        assert!(
            stderr.contains("error[deny-todo]: holes.lina:1:27"),
            "{stderr}"
        );
        let (code, _, _) = lina(&dir, &[command, "holes.lina"]);
        assert_eq!(code, 0, "{command}");
    }
    // A file with no hole runs as before.
    let (code, _, result) = jsonl(&dir, &["test", "lib.lina", "--deny-todo", "--json"]);
    assert_eq!(code, 0, "{result}");
    assert_eq!(count(&result, "checks_passed"), 4);

    let (code, _, denied) = jsonl(
        &dir,
        &[
            "run",
            "-e",
            "fn f() -> int { unimplemented() }",
            "--deny-todo",
            "--json",
        ],
    );
    assert_eq!(code, 1, "{denied}");
    assert!(
        denied["diagnostics"][0]["message"]
            .as_str()
            .unwrap()
            .contains("`unimplemented()` is a hole in `f`")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn only_keeps_the_checks_and_the_diagnostics_of_one_function() {
    let dir = project("only");
    let (code, _, all) = jsonl(&dir, &["test", "lib.lina", "--json"]);
    assert_eq!(code, 0, "{all}");
    assert_eq!(count(&all, "checks_passed"), 4);
    let (_, _, area) = jsonl(&dir, &["test", "lib.lina", "--only", "area", "--json"]);
    assert_eq!(count(&area, "checks_passed"), 1, "{area}");
    let (_, _, clamp) = jsonl(&dir, &["run", "lib.lina", "--only", "clamp", "--json"]);
    assert_eq!(count(&clamp, "checks_passed"), 3, "{clamp}");
    let (_, _, spare) = jsonl(&dir, &["run", "lib.lina", "--only", "spare", "--json"]);
    assert_eq!(count(&spare, "checks_passed"), 0, "{spare}");
    let (code, _, missing) = jsonl(&dir, &["run", "lib.lina", "--only", "nope", "--json"]);
    assert_eq!(code, 2);
    assert!(
        missing["error"]
            .as_str()
            .unwrap()
            .contains("no function `nope`")
    );

    // `lina check --only` reports the errors inside the function.
    let bad = LIB.replace("{ n + 1 }", "{ \"one\" }");
    fs::write(dir.join("bad.lina"), bad).unwrap();
    let (code, _, whole) = jsonl(&dir, &["check", "bad.lina", "--json"]);
    assert_eq!(code, 1, "{whole}");
    let (code, _, area) = jsonl(&dir, &["check", "bad.lina", "--only", "area", "--json"]);
    assert_eq!(code, 0, "{area}");
    assert_eq!(area["error_count"], 0);
    let (code, _, spare) = jsonl(&dir, &["check", "bad.lina", "--only", "spare", "--json"]);
    assert_eq!(code, 1, "{spare}");
    assert!(count(&spare, "error_count") >= 1);
    assert_eq!(spare["diagnostics"][0]["span"]["line"], 7);
    let (code, _, missing) = jsonl(&dir, &["check", "bad.lina", "--only", "nope", "--json"]);
    assert_eq!(code, 2);
    assert_eq!(missing["ok"], false);
    let _ = fs::remove_dir_all(&dir);
}
