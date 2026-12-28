// r[verify lina.capillary.tooling]
// r[verify lina.capillary.persist]
// r[verify lina.capillary.affected-checks]
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

const KIT: &str = "fn step(n: int) -> int {\n    let bump = 1\n    n + bump\n}\n\
                   fn double(n: int) -> int { n * 2 }\n";
const MAIN: &str = "use \"./kit\";\nfn price() -> int { step(2) }\nfn fee() -> int { double(3) }\n\
                    check price() == 3\ncheck fee() == 6\n";

fn lina(dir: &Path, args: &[&str]) -> Value {
    let out = Command::new(lina_bin())
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    let stdout = String::from_utf8(out.stdout).unwrap();
    let last = stdout.lines().last().unwrap_or_default();
    serde_json::from_str(last).unwrap_or_else(|e| panic!("{e}: {stdout} {:?}", out.stderr))
}

fn check(dir: &Path) -> Value {
    lina(dir, &["check", "--stats", "--json", "--files", "main.lina"])
}

fn run(dir: &Path) -> Value {
    lina(dir, &["run", "--affected", "--json", "main.lina"])
}

fn count(value: &Value, path: &[&str]) -> usize {
    let mut at = value;
    for key in path {
        at = &at[*key];
    }
    match at {
        Value::Array(items) => items.len(),
        other => other.as_u64().unwrap_or(u64::MAX) as usize,
    }
}

#[test]
fn check_and_run_share_a_warm_store() {
    let dir = std::env::temp_dir().join(format!("capillary-cli-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("kit.lina"), KIT).unwrap();
    fs::write(dir.join("main.lina"), MAIN).unwrap();

    let cold = check(&dir);
    assert_eq!(cold["ok"], true, "{cold}");
    assert_eq!(cold["cache_hit"], false, "{cold}");
    assert!(count(&cold, &["stats", "rechecked_defs"]) > 0, "{cold}");
    assert!(dir.join(".lina-cache/capillary.v1").is_file());

    let warm = check(&dir);
    assert_eq!(warm["cache_hit"], true, "{warm}");
    assert_eq!(count(&warm, &["stats", "rechecked_defs"]), 0, "{warm}");
    assert!(count(&warm, &["stats", "hits"]) > 0, "{warm}");

    // The first run has no cached passes, the second reuses both.
    let first = run(&dir);
    assert_eq!(first["ok"], true, "{first}");
    assert_eq!(count(&first, &["checks_passed"]), 2, "{first}");
    assert_eq!(count(&first, &["checks_reused"]), 0, "{first}");
    let second = run(&dir);
    assert_eq!(count(&second, &["checks_passed"]), 0, "{second}");
    assert_eq!(count(&second, &["checks_reused"]), 2, "{second}");

    // A comment and a local rename reuse both passes.
    let renamed = KIT
        .replace("bump", "extra")
        .replace("fn double", "// x2\nfn double");
    fs::write(dir.join("kit.lina"), renamed).unwrap();
    let comment = run(&dir);
    assert_eq!(count(&comment, &["checks_reused"]), 2, "{comment}");
    assert_eq!(
        count(&comment, &["capillary", "rechecked_defs"]),
        0,
        "{comment}"
    );

    // A body edit runs only the check that reaches it.
    fs::write(dir.join("kit.lina"), KIT.replace("n + bump", "bump + n")).unwrap();
    let body = run(&dir);
    assert_eq!(count(&body, &["checks_passed"]), 1, "{body}");
    assert_eq!(count(&body, &["checks_reused"]), 1, "{body}");
    assert_eq!(count(&body, &["capillary", "rechecked_defs"]), 1, "{body}");

    // A corrupt store starts cold and still checks.
    fs::write(
        dir.join(".lina-cache/capillary.v1"),
        "capillary.v1\ngarbage",
    )
    .unwrap();
    let reset = check(&dir);
    assert_eq!(reset["ok"], true, "{reset}");
    assert_eq!(reset["cache_hit"], false, "{reset}");
    assert!(reset["cache"]["reset"].is_string(), "{reset}");

    let off = lina(
        &dir,
        &["check", "--json", "--no-cache", "--files", "main.lina"],
    );
    assert_eq!(off["cache"]["enabled"], false, "{off}");
    fs::remove_dir_all(dir).unwrap();
}
