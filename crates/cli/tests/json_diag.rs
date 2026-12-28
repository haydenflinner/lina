//! End-to-end CLI tests for Vera-inspired structured agent-first JSON diagnostics
//! (`mimas check --json` / `--format json` and `mimas run --json`).
//! Credits Vera (Alasdair Allan, https://veralang.dev/).

use std::{path::PathBuf, process::Command};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

fn run_cli(args: &[&str], src: &str, name: &str) -> std::process::Output {
    let dir = std::env::temp_dir().join(format!("mimas-json-diag-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(name);
    std::fs::write(&file, src).unwrap();
    let mut cmd = Command::new(lina_bin());
    cmd.args(args).arg(&file);
    cmd.output().unwrap()
}

// r[verify lina.diag.json]
#[test]
fn check_json_emits_structured_parse_and_contract_diagnostics() {
    let out = run_cli(
        &["check", "--json"],
        "fn broken(x: int) -> int where x > 0 ensures result < 0 { x + 1 }\n",
        "ensures_bad.lina",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    for needle in [
        "\"ok\":false",
        "\"error_count\":1",
        "\"code\":\"E0302\"",
        "\"severity\":\"error\"",
        "\"spec_ref\":\"lina.contract.ensures\"",
        "\"rationale\":",
        "\"suggested_fix\":{",
    ] {
        assert!(stdout.contains(needle), "missing {needle} in:\n{stdout}");
    }
}

// r[verify lina.diag.json]
#[test]
fn check_format_json_flag_finds_ensures_arbitrary_counterexample() {
    let out = run_cli(
        &["--format", "json", "check"],
        "fn buggy_double(x: int) -> int ensures result >= x { x * 2 }\n",
        "counterexample.lina",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"code\":\"R0302\""), "{stdout}");
    assert!(
        stdout.contains("\"spec_ref\":\"lina.contract.ensures\""),
        "{stdout}"
    );
    assert!(stdout.contains("counterexample (x = -1)"), "{stdout}");
}

// r[verify lina.diag.json] r[verify lina.fx.inference]
#[test]
fn check_json_reports_inference_needs_exceeded_with_fix() {
    let out = run_cli(
        &["check", "--json"],
        "needs {};\nuse std::inference;\nfn ask(q: str) -> str { inference::complete(q) }\nlet r = ask(\"hi\");\n",
        "infer_pure.lina",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"code\":\"E0305\""), "{stdout}");
    assert!(
        stdout.contains("\"spec_ref\":\"lina.fx.inference\""),
        "{stdout}"
    );
    assert!(stdout.contains("needs { inference };"), "{stdout}");
}

// r[verify lina.diag.json]
#[test]
fn check_json_passes_cleanly_on_valid_program() {
    let out = run_cli(
        &["check", "--json"],
        "fn my_abs(x: int) -> int ensures result >= 0 { if x < 0 { -x } else { x } }\nlet y = my_abs(-5);\n",
        "valid.lina",
    );
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"ok\":true"), "{stdout}");
    assert!(stdout.contains("\"error_count\":0"), "{stdout}");
}

// r[verify lina.diag.json] r[verify lina.contract.ensures]
#[test]
fn run_json_emits_runtime_postcondition_backtrace_and_spec_ref() {
    let out = run_cli(
        &["run", "--json"],
        "use std::math::Vec2;\nfn f(x: int) -> int ensures result >= 0 { x * 2 }\nfn g(x: int) -> int { f(x) }\nlet n = -Vec2::from_angle(0.0rad).x.to_int() - 2;\ng(n);\n",
        "rt_ensures.lina",
    );
    assert_eq!(out.status.code(), Some(1));
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("\"code\":\"R0302\""), "{stdout}");
    assert!(
        stdout.contains("\"spec_ref\":\"lina.contract.ensures\""),
        "{stdout}"
    );
    assert!(stdout.contains("stack backtrace:"), "{stdout}");
}
