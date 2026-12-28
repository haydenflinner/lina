use std::{fs, path::PathBuf, process::Command};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

// r[verify lina.capillary.workspace]
#[test]
fn one_cli_process_checks_all_roots_and_a_shared_import() {
    let dir = std::env::temp_dir().join(format!("capillary-{}", std::process::id()));
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("kit.lina"), "fn rate() -> int { 2 }").unwrap();
    fs::write(dir.join("left.lina"), "use \"./kit\";\nfn cost() -> int { rate() }").unwrap();
    fs::write(dir.join("right.memex"), "= Total\n```lina\nuse \"./kit\";\nfn price() -> int { rate() }\n```\n").unwrap();
    let check = || Command::new(lina_bin()).current_dir(&dir)
        .args(["check", "--stats", "--json", "--files", "left.lina", "right.memex"])
        .output().unwrap();
    let valid = check();
    let json = String::from_utf8(valid.stdout).unwrap();
    assert!(valid.status.success(), "{json} {:?}", valid.stderr);
    assert!(json.contains("\"ok\":true") && json.contains("\"stats\":"));
    assert_eq!(json.matches("kit.lina::rate").count(), 1);
    fs::write(dir.join("kit.lina"), "use \"./left\";").unwrap();
    let cycle = check();
    assert!(!cycle.status.success());
    assert!(String::from_utf8(cycle.stdout).unwrap().contains("import-cycle"));
    fs::remove_dir_all(dir).unwrap();
}
