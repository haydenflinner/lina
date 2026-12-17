// r[verify lina.cli.snippets]
use std::io::Write;
use std::process::{Command, Output, Stdio};

fn invoke(args: &[&str], input: &[u8]) -> Output {
    let mut child = Command::new(env!("CARGO_BIN_EXE_lina"))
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
