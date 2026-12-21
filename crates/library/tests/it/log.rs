// r[verify lina.std.log]
//! Structured `std::log` over `Severity`, `std::debug::caller_line`/`srcfile`, `Moment`,
//! template-preserving `--json` JSONL output, and `with Log = MemLog::new() { ... }` (Item 266).

use std::cell::RefCell;
use std::rc::Rc;

use vm::Vm;
use vm::fixtures::{JsonOut, Out};

fn capture_human(src: &str) -> Vec<String> {
    let lines = Rc::new(RefCell::new(Vec::new()));
    let sink = lines.clone();
    let mut vm = Vm::compile(src, library::std).expect("log test compiled");
    vm.fixture::<Out>().set(move |line| {
        sink.borrow_mut().push(line.to_owned());
    });
    vm.run().expect("log test ran");
    lines.borrow().clone()
}

fn capture_json(src: &str) -> Vec<String> {
    let lines = Rc::new(RefCell::new(Vec::new()));
    let sink = lines.clone();
    let mut vm = Vm::compile(src, library::std).expect("log json test compiled");
    vm.fixture::<JsonOut>().set(move |line| {
        sink.borrow_mut().push(line.to_owned());
    });
    vm.run().expect("log json test ran");
    lines.borrow().clone()
}

#[test]
fn log_emits_human_readable_lines_with_level_filter() {
    let lines = capture_human(
        r#"
use std::log;
use std::Severity;
log::set_level(Severity::Warn);
log::trace("skip trace");
log::debug("skip debug");
log::info("skip info");
log::warn("disk high", {"pct": "91"});
log::error("write failed");
log::fatal("unrecoverable");
log::set_default_level(Severity::Error);
log::emit_default("via default");
"#,
    );
    assert_eq!(lines.len(), 4, "{lines:#?}");
    assert!(
        lines[0].contains("WARN") && lines[0].contains("disk high") && lines[0].contains("pct=91"),
        "{lines:#?}"
    );
    assert!(
        lines[1].contains("ERROR") && lines[1].contains("write failed"),
        "{lines:#?}"
    );
    assert!(
        lines[2].contains("FATAL") && lines[2].contains("unrecoverable"),
        "{lines:#?}"
    );
    assert!(
        lines[3].contains("ERROR") && lines[3].contains("via default"),
        "{lines:#?}"
    );
}

#[test]
fn log_preserves_templates_in_json_mode() {
    let lines = capture_json(
        r#"
use std::log;
use std::Severity;
log::set_level(Severity::Info);
let user = "ada";
let tries = 3;
log::info(t"login {user} attempt {tries}", {"route": "/auth"});
log::log(Severity::Warn, "plain warning");
"#,
    );
    assert_eq!(lines.len(), 2, "{lines:#?}");
    assert!(lines[0].contains(r#""kind":"log""#), "{}", lines[0]);
    assert!(lines[0].contains(r#""level":"info""#), "{}", lines[0]);
    assert!(
        lines[0].contains(r#""template":"login {user} attempt {tries}""#),
        "{}",
        lines[0]
    );
    assert!(
        lines[0].contains(r#""exprs":["user","tries"]"#),
        "{}",
        lines[0]
    );
    assert!(
        lines[0].contains(r#""fields":{"route":"/auth"}"#),
        "{}",
        lines[0]
    );
    assert!(lines[0].contains(r#""ts":""#), "{}", lines[0]);
    assert!(lines[1].contains(r#""level":"warn""#), "{}", lines[1]);
    assert!(
        lines[1].contains(r#""value":"plain warning""#),
        "{}",
        lines[1]
    );
}

#[test]
fn log_pact_effect_captures_with_memlog_and_forwards_with_hostlog() {
    let src = r#"
use std::Severity;
use std::log;
fn handle_req(path: str) needs { Log } {
    Log::emit(Severity::Info, "request", {"path": path});
}
let mem = MemLog::new();
with Log = mem {
    handle_req("/health");
}
let count = mem.len();
let first_msg = mem.records[0].msg;
let first_path = mem.records[0].fields["path"];
let first_level = mem.records[0].level;
log::set_level(Severity::Info);
with Log = (HostLog {}) {
    handle_req("/live");
}
"#;
    let lines = Rc::new(RefCell::new(Vec::new()));
    let sink = lines.clone();
    let mut vm = Vm::compile(src, library::std).expect("log effect test compiled");
    vm.fixture::<Out>().set(move |line| {
        sink.borrow_mut().push(line.to_owned());
    });
    vm.run().expect("log effect test ran");
    assert_eq!(vm.resolve_name_to_string("count").unwrap().unwrap(), "1");
    assert_eq!(
        vm.resolve_name_to_string("first_msg").unwrap().unwrap(),
        "request"
    );
    assert_eq!(
        vm.resolve_name_to_string("first_path").unwrap().unwrap(),
        "/health"
    );
    assert!(
        vm.resolve_name_to_string("first_level")
            .unwrap()
            .unwrap()
            .contains("Info"),
        "{:?}",
        vm.resolve_name_to_string("first_level")
    );
    let out = lines.borrow();
    assert_eq!(out.len(), 1, "{out:#?}");
    assert!(
        out[0].contains("INFO") && out[0].contains("request") && out[0].contains("path=/live"),
        "{out:#?}"
    );
}

#[test]
fn log_enabled_and_level_helpers() {
    let mut vm = Vm::execute(
        r#"
use std::log;
use std::Severity;
log::set_level(Severity::Warn);
let cur = log::level() == Severity::Warn;
let d = log::enabled(Severity::Debug);
let w = log::enabled(Severity::Warn);
let def = log::default_level() == Severity::Info;
"#,
        library::std,
    )
    .expect("log helpers ran");
    assert_eq!(vm.resolve_name_to_string("cur").unwrap().unwrap(), "true");
    assert_eq!(vm.resolve_name_to_string("d").unwrap().unwrap(), "false");
    assert_eq!(vm.resolve_name_to_string("w").unwrap().unwrap(), "true");
    assert_eq!(vm.resolve_name_to_string("def").unwrap().unwrap(), "true");
}

// r[verify lina.log.any-dict]
#[test]
fn log_any_dict_shorthand_auto_stringifies_and_preserves_json_types() {
    let src = r#"
use std::log;
use std::Severity;
fn parse_port(s: str) -> int! { raise "bad port value" }
log::set_level(Severity::Info);
let path = "/etc/foo";
let port = parse_port("abc") catch |e| {
    log::warn("skipping unreadable file", { path, e, fallback: 8080 });
    8080
};
let direct = parse_port("xyz") catch |e| log::fallback(8080, "bad port", e);
"#;
    let human = Rc::new(RefCell::new(Vec::new()));
    let hsink = human.clone();
    let mut vm = Vm::compile(src, library::std).expect("log any-dict compiled");
    vm.fixture::<Out>().set(move |line| {
        hsink.borrow_mut().push(line.to_owned());
    });
    vm.run().expect("log any-dict ran");
    assert_eq!(vm.resolve_name_to_string("port").unwrap().unwrap(), "8080");
    assert_eq!(vm.resolve_name_to_string("direct").unwrap().unwrap(), "8080");
    let lines = human.borrow();
    assert_eq!(lines.len(), 2, "{lines:#?}");
    assert!(
        lines[0].contains("e=\"bad port value\"")
            && lines[0].contains("fallback=8080")
            && lines[0].contains("path=/etc/foo"),
        "{}",
        lines[0]
    );
    assert!(
        lines[1].contains("WARN")
            && lines[1].contains("bad port")
            && lines[1].contains("err=\"bad port value\"")
            && lines[1].contains("fallback=8080"),
        "{}",
        lines[1]
    );

    let json = Rc::new(RefCell::new(Vec::new()));
    let jsink = json.clone();
    let mut jvm = Vm::compile(src, library::std).expect("log any-dict json compiled");
    jvm.fixture::<JsonOut>().set(move |line| {
        jsink.borrow_mut().push(line.to_owned());
    });
    jvm.run().expect("log any-dict json ran");
    let jlines = json.borrow();
    assert_eq!(jlines.len(), 2, "{jlines:#?}");
    assert!(
        jlines[0].contains(r#""e":"bad port value""#)
            && jlines[0].contains(r#""fallback":8080"#)
            && jlines[0].contains(r#""path":"/etc/foo""#),
        "{}",
        jlines[0]
    );
    assert!(
        jlines[1].contains(r#""err":"bad port value""#)
            && jlines[1].contains(r#""fallback":8080"#),
        "{}",
        jlines[1]
    );
}

// r[verify lina.log.fallback]
#[test]
fn memlog_captures_log_fallback_with_heterogeneous_fields() {
    let src = r#"
use std::Severity;
use std::log;
fn parse_port(s: str) -> int! { raise "not a number" }
fn load_port(raw: str) -> int needs { Log } {
    parse_port(raw) catch |e| log_fallback(8080, "bad port", e)
}
let mem = MemLog::new();
let port = with Log = mem {
    load_port("abc")
};
let count = mem.len();
let msg = mem.records[0].msg;
let err = mem.records[0].fields["err"];
let fb = mem.records[0].fields["fallback"];
"#;
    let mut vm = Vm::compile(src, library::std).expect("memlog fallback compiled");
    vm.run().expect("memlog fallback ran");
    assert_eq!(vm.resolve_name_to_string("port").unwrap().unwrap(), "8080");
    assert_eq!(vm.resolve_name_to_string("count").unwrap().unwrap(), "1");
    assert_eq!(
        vm.resolve_name_to_string("msg").unwrap().unwrap(),
        "bad port"
    );
    assert_eq!(
        vm.resolve_name_to_string("err").unwrap().unwrap(),
        "not a number"
    );
    assert_eq!(vm.resolve_name_to_string("fb").unwrap().unwrap(), "8080");
}
