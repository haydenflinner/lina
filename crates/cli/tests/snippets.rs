// r[verify lina.cli.snippets]
use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Output, Stdio};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

fn invoke(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(lina_bin())
        .args(args)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn().unwrap();
    child.stdin.take().unwrap().write_all(input).unwrap();
    child.wait_with_output().unwrap()
}

fn stdout(args: &[&str], input: &[u8]) -> String {
    let out = invoke(args, input);
    assert!(out.status.success(), "{out:?}");
    String::from_utf8(out.stdout).unwrap()
}

#[test]
fn top_level_and_explicit_output() {
    assert_eq!(stdout(&["-e", "2 + 3"], b""), "");
    assert_eq!(stdout(&["run", "-e", "let x = 6; print(x * 7)"], b"").trim(), "42");
    let code = r#"use std::sys; print(sys::arg(0)! + sys::arg(1)!)"#;
    assert_eq!(stdout(&["-e", code, "--", "--json"], b"").trim(), "<eval>--json");
}

#[test]
fn stdin_with_or_without_separator() {
    let code = br#"use std::sys; print(sys::arg(0)! + sys::args().join("/"))"#;
    for args in [&["run", "-", "a b", "-c"], &["-", "--", "a b", "-c"]] {
        assert_eq!(stdout(args, code).trim(), "<stdin>a b/-c");
    }
    assert!(!invoke(&["-"], &[255]).status.success());
}

#[test]
fn json_reports_name_the_actual_input() {
    for (args, name) in [
        (vec!["--json", "-e", "print(missing_name)"], "<eval>"),
        (vec!["run", "-", "--format", "json"], "<stdin>"),
    ] {
        let out = invoke(&args, b"print(missing_name)");
        assert_eq!(out.status.code(), Some(1), "{out:?}");
        let json = String::from_utf8(out.stdout).unwrap();
        assert!(json.starts_with('{') && json.contains(name), "{json}");
    }
}

#[test]
fn file_with_main_runs_once() {
    let path = std::env::temp_dir().join(format!("lina-main-{}.lina", std::process::id()));
    std::fs::write(&path, "fn main() { print(42) }\nmain()").unwrap();
    let out = stdout(&["run", path.to_str().unwrap()], b"");
    std::fs::remove_file(path).unwrap();
    assert_eq!(out.trim(), "42");
}

// r[verify lina.std.records]
#[test]
fn filter_piped_records() {
    let code = r#"use std::sys; print(sys::stdin()!.split_nul().filter(|s| re"[.]rs$".is_match(s)).join(","))"#;
    assert_eq!(stdout(&["-e", code], b"one.rs\0two.c\0three.rs\0").trim(), "one.rs,three.rs");
    let lines = r#"use std::sys; print(sys::stdin_lines()!.join("/"))"#;
    assert_eq!(stdout(&["-e", lines], b"a\r\n\nb\n").trim(), "a//b");
    assert!(!invoke(&["-e", lines], &[255]).status.success());
}

#[cfg(unix)]
#[test]
fn capture_process_and_replace() {
    let code = r#"use std::process;
let out = process::output("printf", ["id=42"])!
check out.code == 0
check out.stderr == ""
print(re"([0-9]+)".replace(out.stdout, "[$1]"))"#;
    assert_eq!(stdout(&["-e", code], b"").trim(), "id=[42]");
}

fn records(args: &[&str], stdin: &[u8], code: i32) -> Vec<serde_json::Value> {
    let out = invoke(args, stdin);
    assert_eq!(out.status.code(), Some(code), "{out:?}");
    assert!(out.stderr.is_empty(), "{out:?}");
    String::from_utf8(out.stdout)
        .unwrap()
        .lines()
        .map(|line| serde_json::from_str(line).unwrap_or_else(|e| panic!("{line}: {e}")))
        .collect()
}

// r[verify lina.cli.run-jsonl]
#[test]
fn print_keeps_source_and_typed_values_before_show() {
    let code = r#"
struct Dot { x: int }
impl Show for Dot { fn show(self) -> str { f"dot {self.x}" } }
let p = Dot { x = 7 }
let name = "tom"
let x = 41
print((f"hello {name}"))
let greeting = t"hello {name}"
print(greeting)
warn(greeting)
let s = f"hello {name}"
print(s)
print(f"{{x}} {x + 1} {p}")
print(p)
let a = [1, 2]
print(f"{a.pop()!}/{a.pop()!}")
check a.len() == 0
"#;
    let rows = records(&["-e", code, "--json"], b"", 0);
    assert_eq!(
        rows[0],
        serde_json::json!({"kind":"print","template":"hello {name}",
        "values":["tom"],"exprs":["name"],"text":"hello tom"})
    );
    assert_eq!(rows[1], rows[0]);
    assert_eq!(rows[2]["kind"], "warn");
    assert_eq!(rows[2]["template"], "hello {name}");
    assert_eq!(
        rows[3],
        serde_json::json!({"kind":"print","value":"hello tom","text":"hello tom"})
    );
    assert_eq!(rows[4]["template"], "{{x}} {x + 1} {p}");
    assert_eq!(rows[4]["values"], serde_json::json!([42, {"x":7}]));
    assert_eq!(rows[4]["text"], "{x} 42 dot 7");
    assert_eq!(rows[5]["value"], serde_json::json!({"x":7}));
    assert_eq!(rows[6]["values"], serde_json::json!([2, 1]));
    assert_eq!(rows[7]["kind"], "check");
    assert_eq!(rows[8]["kind"], "result");
    assert_eq!(rows[8]["checks_passed"], 1);
    assert!(rows[8]["ops"].is_number());
}

// r[verify lina.cli.run-jsonl]
#[test]
fn stream_is_unbounded_and_survives_failures() {
    let src = br#"for i in 300 { warn(f"same {1}"); print(i) }
panic("stop")"#;
    let rows = records(&["run", "-", "--format", "json"], src, 1);
    assert_eq!(rows.len(), 302);
    assert_eq!(rows[0]["template"], "same {1}");
    assert_eq!(rows[300]["value"], 299);
    assert_eq!(rows[301]["ok"], false);
    assert_eq!(rows[301]["error_count"], 1);
    let rows = records(&["--json", "-"], b"check 1 == 2", 1);
    assert_eq!(rows[0]["ok"], false);
    assert_eq!(rows[1]["checks_failed"], 1);
    assert_eq!(rows[1]["diagnostics"][0]["spec_ref"], "check.run.fails");
    let rows = records(&["-", "--json"], &[255], 1);
    assert_eq!(rows.len(), 1);
    assert_eq!(rows[0]["ok"], false);
}

// r[verify lina.cli.run-jsonl]
#[test]
fn json_text_matches_human_units_and_debug_output() {
    let src = r#"print(20.0px)
print(f"width {20.0px}")
print([1, 2])
dbg(true)
print("a\nb")"#;
    let rows = records(&["--json", "-e", src], b"", 0);
    let human = stdout(&["-e", src], b"");
    let rendered: String = rows[..5]
        .iter()
        .map(|r| format!("{}\n", r["text"].as_str().unwrap()))
        .collect();
    assert_eq!(rendered, human);
    assert_eq!(rows[2]["value"], serde_json::json!([1, 2]));
    assert_eq!(rows[3]["kind"], "dbg");
    assert_eq!(rows[3]["value"], true);
    let args = br#"use std::sys; print(sys::args().join("/"))"#;
    assert_eq!(stdout(&["-", "a", "--json"], args).trim(), "a/--json");
}

// r[verify lina.cli.json-all]
#[test]
fn single_document_commands_and_bare_path() {
    let dir = std::env::temp_dir().join(format!("lina-json-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("demo.lina");
    let p = path.to_str().unwrap();
    std::fs::write(&path, "fn answer() -> int { 42 }\nprint(answer())\n").unwrap();
    for args in [
        vec!["--json", p],
        vec![p, "--json"],
        vec!["run", "--json", p],
    ] {
        assert_eq!(records(&args, b"", 0)[0]["value"], 42);
    }
    assert_eq!(
        records(&["build", "--format=json", p], b"", 0)[0]["ok"],
        true
    );
    assert_eq!(
        records(&["hash", "--deps", p, "--json"], b"", 0)[0]["items"][0]["name"],
        "answer"
    );
    assert_eq!(
        records(&["fmt", "--json", p], b"", 0)[0]["files_checked"],
        1
    );
    assert_eq!(
        records(&["fmt", "--check", "--json"], b"let x=1;", 1)[0]["changed"],
        true
    );
    assert_eq!(
        records(&["link", "abc", "--blobs", p, "--json"], b"", 2)[0]["ok"],
        false
    );
    std::fs::remove_file(path.as_path()).unwrap();
    assert_eq!(records(&["cpp", "--json", p], b"", 2)[0]["ok"], false);
    std::fs::remove_dir(dir).unwrap();
}
