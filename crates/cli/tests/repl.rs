use std::{
    fs,
    io::Write,
    path::{Path, PathBuf},
    process::{Command, Stdio},
};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

fn run_repl(dir: &Path, args: &[&str], input: &str) -> std::process::Output {
    let mut cmd = Command::new(lina_bin());
    cmd.current_dir(dir)
        .arg("repl")
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped());
    let mut child = cmd.spawn().expect("spawn lina repl");
    child
        .stdin
        .as_mut()
        .expect("piped stdin")
        .write_all(input.as_bytes())
        .expect("write repl input");
    child.wait_with_output().expect("wait for lina repl")
}

fn parse_jsonl(stdout: &[u8]) -> Vec<serde_json::Value> {
    String::from_utf8_lossy(stdout)
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            serde_json::from_str(line).unwrap_or_else(|e| panic!("invalid json line `{line}`: {e}"))
        })
        .collect()
}

fn temp_dir(name: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("lina-repl-it-{name}-{}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

// r[verify lina.repl.session-state]
// r[verify lina.repl.multiline]
// r[verify lina.repl.json-stream]
#[test]
fn repl_persists_bindings_functions_types_units_and_imports_in_json_mode() {
    let dir = temp_dir("persist");
    fs::write(dir.join("helper.lina"), "pub fn bonus() -> int { 5 }\n").unwrap();

    let script = concat!(
        "use \"./helper\";\n",
        "unit widgets\n",
        "struct Point { x: int, y: int }\n",
        "enum Color { Red, Blue }\n",
        "fn total(p: Point) -> int {\n",
        "  p.x + p.y + bonus()\n",
        "}\n",
        "let origin = Point { x = 3, y = 4 }\n",
        "let stock = 5widgets\n",
        "total(origin)\n",
        "Color::Red\n",
        "stock\n",
        ":quit\n",
    );

    let out = run_repl(&dir, &["--json", "--no-history"], script);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let rows = parse_jsonl(&out.stdout);
    let value_rows: Vec<&serde_json::Value> =
        rows.iter().filter(|r| r["kind"] == "value").collect();
    assert_eq!(value_rows.len(), 3, "rows: {rows:?}");
    assert_eq!(value_rows[0]["value"], "12");
    assert_eq!(value_rows[0]["type"], "int");
    assert_eq!(value_rows[1]["value"].as_str(), Some("Color::Red"));
    assert!(value_rows[2]["value"].as_str().unwrap_or("").contains("5"));
    assert!(
        rows.last()
            .is_some_and(|r| r["kind"] == "quit" && r["ok"] == true)
    );
    let _ = fs::remove_dir_all(&dir);
}

// r[verify lina.repl.meta-commands]
// r[verify lina.repl.error-isolation]
#[test]
fn repl_meta_commands_and_error_isolation() {
    let dir = temp_dir("meta");
    fs::write(dir.join("seed.lina"), "let base = 40\n").unwrap();

    let script = concat!(
        ":help\n",
        ":load seed.lina\n",
        ":type base + 2\n",
        ":bogus\n",
        "let broken = base + \"bad\"\n",
        "let oops = \n",
        "panic(\"fail\")\n",
        "check 1 == 2\n",
        "base + 2\n",
        ":history\n",
        ":reset\n",
        "base\n",
        ":quit\n",
    );

    let out = run_repl(&dir, &["--json", "--no-history"], script);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let rows = parse_jsonl(&out.stdout);
    assert_eq!(rows[0]["kind"], "help");
    assert_eq!(rows[0]["ok"], true);
    assert!(rows[0]["value"].as_str().unwrap_or("").contains(":type"));

    assert_eq!(rows[1]["ok"], true);
    let rev_after_load = rows[1]["revision"].as_u64().unwrap();
    assert!(rev_after_load >= 1);

    assert_eq!(rows[2]["kind"], "type");
    assert_eq!(rows[2]["ok"], true);
    assert_eq!(rows[2]["type"], "int");

    assert_eq!(rows[3]["kind"], "meta");
    assert_eq!(rows[3]["ok"], false);
    assert!(
        rows[3]["error"]
            .as_str()
            .unwrap_or("")
            .contains("unknown meta-command")
    );

    assert_eq!(rows[4]["kind"], "solve");
    assert_eq!(rows[4]["ok"], false);
    assert_eq!(rows[4]["revision"].as_u64(), Some(rev_after_load));

    assert_eq!(rows[5]["kind"], "parse");
    assert_eq!(rows[5]["ok"], false);
    assert_eq!(rows[5]["revision"].as_u64(), Some(rev_after_load));

    assert_eq!(rows[6]["kind"], "runtime");
    assert_eq!(rows[6]["ok"], false);
    assert_eq!(rows[6]["revision"].as_u64(), Some(rev_after_load));

    assert_eq!(rows[7]["kind"], "check");
    assert_eq!(rows[7]["ok"], false);
    assert_eq!(rows[7]["revision"].as_u64(), Some(rev_after_load));

    assert_eq!(rows[8]["kind"], "value");
    assert_eq!(rows[8]["ok"], true);
    assert_eq!(rows[8]["value"], "42");
    assert_eq!(rows[8]["type"], "int");

    assert_eq!(rows[9]["kind"], "history");
    assert_eq!(rows[9]["ok"], true);
    assert!(
        rows[9]["value"]
            .as_str()
            .unwrap_or("")
            .contains(":load seed.lina")
    );

    assert_eq!(rows[10]["kind"], "meta");
    assert_eq!(rows[10]["ok"], true);
    assert_eq!(rows[10]["revision"], 0);

    assert_eq!(rows[11]["kind"], "solve");
    assert_eq!(rows[11]["ok"], false);

    assert_eq!(rows[12]["kind"], "quit");
    assert_eq!(rows[12]["ok"], true);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn repl_text_mode_prints_typed_expression_and_saves_history() {
    let dir = temp_dir("text-history");
    let history = dir.join("hist.txt");

    let out = run_repl(
        &dir,
        &["--history", history.to_str().unwrap()],
        "let n = 20\nn + 22\n:quit\n",
    );
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(stdout.contains("42 : int"), "stdout: {stdout}");

    let saved = fs::read_to_string(&history).expect("history saved");
    assert!(saved.contains("let n = 20"), "saved: {saved}");
    assert!(saved.contains("n + 22"), "saved: {saved}");
    let _ = fs::remove_dir_all(&dir);
}
