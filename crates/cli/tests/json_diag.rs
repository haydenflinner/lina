//! End-to-end CLI tests for Vera-inspired structured agent-first JSON diagnostics
//! (`mimas check --json` / `--format json` and `mimas run --json`).
//! Credits Vera (Alasdair Allan, https://veralang.dev/).

use std::process::Command;

fn run_cli(args: &[&str], src: &str, name: &str) -> std::process::Output {
    let dir = std::env::temp_dir().join(format!("mimas-json-diag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(name);
    std::fs::write(&file, src).unwrap();
    let mut cmd = Command::new(env!("CARGO_BIN_EXE_mimas"));
    cmd.args(args).arg(&file);
    cmd.output().unwrap()
}

// r[verify mimas.diag.json]
#[test]
fn check_json_emits_structured_parse_and_contract_diagnostics() {
    let out = run_cli(
        &["check", "--json"],
        "fn broken(x: int) -> int where x > 0 ensures result < 0 { x + 1 }\n",
        "ensures_bad.mim",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    for needle in [
        "\"ok\":false",
        "\"error_count\":1",
        "\"code\":\"E0302\"",
        "\"severity\":\"error\"",
        "\"spec_ref\":\"mimas.contract.ensures\"",
        "\"rationale\":",
        "\"suggested_fix\":{",
    ] {
        assert!(stdout.contains(needle), "missing {needle} in:\n{stdout}");
    }
}

// r[verify mimas.diag.json]
#[test]
fn check_format_json_flag_finds_ensures_arbitrary_counterexample() {
    let out = run_cli(
        &["--format", "json", "check"],
        "fn buggy_double(x: int) -> int ensures result >= x { x * 2 }\n",
        "counterexample.mim",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"code\":\"R0302\""), "{stdout}");
    assert!(
        stdout.contains("\"spec_ref\":\"mimas.contract.ensures\""),
        "{stdout}"
    );
    assert!(stdout.contains("counterexample (x = -1)"), "{stdout}");
}

// r[verify mimas.diag.json] r[verify mimas.fx.inference]
#[test]
fn check_json_reports_inference_needs_exceeded_with_fix() {
    let out = run_cli(
        &["check", "--json"],
        "needs {};\nuse std::inference;\nfn ask(q: str) -> str { inference::complete(q) }\nlet r = ask(\"hi\");\n",
        "infer_pure.mim",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"code\":\"E0305\""), "{stdout}");
    assert!(
        stdout.contains("\"spec_ref\":\"mimas.fx.inference\""),
        "{stdout}"
    );
    assert!(stdout.contains("needs { inference };"), "{stdout}");
}

// r[verify mimas.diag.json]
#[test]
fn check_json_passes_cleanly_on_valid_program() {
    let out = run_cli(
        &["check", "--json"],
        "fn my_abs(x: int) -> int ensures result >= 0 { if x < 0 { -x } else { x } }\nlet y = my_abs(-5);\n",
        "valid.mim",
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"ok\":true"), "{stdout}");
    assert!(stdout.contains("\"error_count\":0"), "{stdout}");
}

// r[verify mimas.diag.json] r[verify mimas.contract.ensures]
#[test]
fn run_json_emits_runtime_postcondition_backtrace_and_spec_ref() {
    let out = run_cli(
        &["run", "--json"],
        "use std::math::Vec2;\nfn f(x: int) -> int ensures result >= 0 { x * 2 }\nfn g(x: int) -> int { f(x) }\nlet n = -Vec2::from_angle(0.0rad).x.to_int() - 2;\ng(n);\n",
        "rt_ensures.mim",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"code\":\"R0302\""), "{stdout}");
    assert!(
        stdout.contains("\"spec_ref\":\"mimas.contract.ensures\""),
        "{stdout}"
    );
    assert!(stdout.contains("stack backtrace:"), "{stdout}");
}
