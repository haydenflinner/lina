//! Exercise the public Lina calls. The parent itself must keep running.
use vm::Vm;

fn verify(source: &str) {
    let source = format!("use std::vm; use std::vm::RunOpts;\n{source}");
    let mut parent = Vm::compile(&source, library::std).unwrap();
    parent.run().unwrap();
    let checks = parent.run_tests();
    assert!(
        !checks.is_empty() && checks.iter().all(vm::TestResult::passed),
        "{source}\n{checks:?}"
    );
}

// r[verify lina.std.vm.run]
#[test]
fn fresh_globals_and_captures() {
    verify(
        r#"
let xs = [7]
let first = vm::run_source("let xs = [2]; xs[0] = 3; print(xs[0]);")
let other = vm::run_source("print(xs[0]);")
check xs == [7]
check first.ok
check first.stdout == "3\n"
check !other.ok
check other.stdout == ""
"#,
    );
}

#[test]
fn pipe_explicit_inputs_and_keep_secrets_out() {
    verify(
        r#"
let cfg = RunOpts { args = ["blue"], env = { "INK": "sky" }, ..vm::options() }
let a = vm::run_source("use std::sys; print(sys::args()[0]); print(sys::env(\"INK\")!); sys::eprint(\"note\");", cfg)
let b = vm::run_source("use std::sys; print(sys::stdin_lines()!.join(\"-\")); check sys::env(\"PATH\") == null", RunOpts { stdin = a.stdout, ..vm::options() })
check a.ok
check a.stderr == "note\n"
check b.ok
check b.stdout == "blue-sky\n"
check b.checks_passed == 1
"#,
    );
}

#[test]
fn exit_returns_to_parent() {
    verify(
        r#"
let a = vm::run_source("use std::sys; sys::exit(0); print(1);")
let b = vm::run_source("use std::sys; sys::exit(42);")
check a.ok && a.exit_code == 0 && a.stdout == ""
check !b.ok && b.exit_code == 42
check vm::run_source("print(5)").stdout == "5\n"
"#,
    );
}

// r[verify lina.std.vm.attenuation]
#[test]
fn pure_calls_cannot_touch_os_or_delegate() {
    verify(
        r#"
let a = vm::run_source("use std::fs; print(fs::read(\"missing\")!);")
let b = vm::run_source("use std::net; print(net::free_port()!);")
let c = vm::run_source("use std::process; print(process::run(\"missing\", [])!);")
let d = vm::run_source("use std::vm; use std::vm::RunOpts; let r = vm::run_source(\"print(1)\", RunOpts { allow_effects = [\"Net\"], ..vm::options() }); print(r.diagnostics[0].code);", RunOpts { allow_effects = ["FsRead"], ..vm::options() })
check !a.ok && a.diagnostics[0].code == "denied"
check !b.ok && b.diagnostics[0].code == "denied"
check !c.ok && c.diagnostics[0].code == "denied"
check d.ok && d.stdout == "denied\n"
"#,
    );
}

#[test]
fn operation_and_depth_limits() {
    verify(
        r#"
let looped = vm::run_source("while true {}", RunOpts { max_ops = 100, ..vm::options() })
let nested = vm::run_source("use std::vm; let r = vm::run_source(\"print(2)\"); print(r.diagnostics[0].code);", RunOpts { max_depth = 1, ..vm::options() })
let capped = vm::run_source("use std::vm; let r = vm::run_source(\"while true {}\"); print(r.ok);", RunOpts { max_ops = 500, ..vm::options() })
check !looped.ok && looped.diagnostics[0].code == "R0201"
check looped.ops_used == 100
check nested.ok && nested.stdout == "depth\n"
check !capped.ok && capped.ops_used == 500
"#,
    );
}

// r[verify lina.std.vm.structured-output]
#[test]
fn template_events_final_value_and_byte_cap() {
    verify(
        r#"
let r = vm::run_source("let x = 7; print(t\"n={x}\"); x + 1")
let short = vm::run_source("print(\"ééé\");", RunOpts { max_output_bytes = 3, ..vm::options() })
check r.ok && r.events.len() == 1 && r.events[0].kind == "print"
check r.events[0].strings == ["n=", ""]
check r.events[0].exprs == ["x"]
check r.events[0].values_json == ["7"]
check r.value_json == "8"
check short.ok && short.truncated && short.stdout == "é"
"#,
    );
}

#[test]
fn faults_and_checks_keep_source_positions() {
    verify(
        r#"
let a = vm::run_source("let bad: int = \"text\";")
let b = vm::run_source("panic(\"oops\");")
let c = vm::run_source("check 1 == 1\ncheck 2 == 3")
let d = vm::run_source("if true { check { print(9); false } }\ncheck false", RunOpts { run_checks = false, ..vm::options() })
check !a.ok && a.diagnostics[0].stage == "compile"
check a.diagnostics[0].line == 1 && a.diagnostics[0].col > 0
check !b.ok && b.diagnostics[0].stage == "runtime"
check b.diagnostics[0].line == 1 && b.diagnostics[0].message.len() > 0
check !c.ok && c.checks_passed == 1 && c.checks_failed == 1
check c.checks[0].passed && !c.checks[1].passed
check c.checks[1].line == 2 && c.checks[1].label.len() > 0
check d.ok && d.checks.len() == 0 && d.stdout == ""
"#,
    );
}

#[cfg(not(target_arch = "wasm32"))]
#[test]
fn file_loading_requires_caller_access_and_read_requires_child_access() {
    use std::cell::Cell;
    let dir = std::env::temp_dir().join(format!("lina-dispatch-{}", std::process::id()));
    std::fs::create_dir(&dir).unwrap();
    std::fs::write(dir.join("in.txt"), "sample").unwrap();
    std::fs::write(
        dir.join("read.lina"),
        r#"use std::fs; print(fs::read("in.txt")!);"#,
    )
    .unwrap();
    let source = format!(
        r#"
use std::vm;
use std::vm::RunOpts;
let opts = RunOpts {{ cwd = {:?}, allow_effects = ["FsRead"], ..vm::options() }}
let result = vm::run_file("read.lina", opts)
let answer = result.stdout
let denied = vm::run_file("read.lina", RunOpts {{ cwd = opts.cwd, ..vm::options() }})
let reason = denied.diagnostics[0].code
"#,
        dir.to_string_lossy()
    );
    for granted in [false, true] {
        let mut parent = Vm::compile(&source, library::std).unwrap();
        parent
            .fixture::<Cell<Option<library::ChildGrants>>>()
            .set(Some(library::ChildGrants {
                fs_read: granted,
                ..Default::default()
            }));
        parent.run().unwrap();
        assert_eq!(
            parent.resolve_name_to_string("answer").unwrap().unwrap(),
            if granted { "sample\n" } else { "" }
        );
        assert_eq!(
            parent.resolve_name_to_string("reason").unwrap().unwrap(),
            "denied"
        );
    }
    std::fs::remove_file(dir.join("read.lina")).unwrap();
    std::fs::remove_file(dir.join("in.txt")).unwrap();
    std::fs::remove_dir(dir).unwrap();
}

#[test]
fn typed_args_reach_the_child_once() {
    verify(
        r#"
use std::cli;
struct Config { steps: int }
let cfg = Config { steps = 42 }
let args = cli::to_args(cfg)
let r = vm::run_source("use std::sys; print(sys::args().join(\"|\"));", RunOpts { args, ..vm::options() })
check r.ok && args.len() > 0
check r.stdout == args.join("|") + "\n"
check r.events.len() == 1
"#,
    );
}
