//! Integration tests for PEP 750-style `t"..."` (`Template` / `Hole`).
//! r[verify mimas.str.template]

fn run(src: &str) -> String {
    let mut vm = vm::Vm::compile(src, library::std)
        .unwrap_or_else(|e| panic!("compile failed:\n{e:?}\n--- source ---\n{src}"));
    vm.run()
        .unwrap_or_else(|e| panic!("runtime failed:\n{e:?}\n--- source ---\n{src}"));
    let checks = vm.run_tests();
    let failed: Vec<_> = checks.iter().filter(|c| c.failed()).collect();
    assert!(
        failed.is_empty(),
        "checks failed: {failed:?}\n--- source ---\n{src}"
    );
    String::new()
}

#[test]
fn template_basics_and_reflection() {
    run(r#"
let tok = "--bogus";
let count = 3;
let rate = 25%;
let msg = t"unknown flag {tok}: expected {count} args at {rate}";

check msg.len() == 3
check !msg.is_plain()
check msg.strings() == ["unknown flag ", ": expected ", " args at ", ""]
check msg.exprs() == ["tok", "count", "rate"]
check msg.holes().len() == 3
check msg.holes()[0].expr == "tok"
check msg.holes()[0].render() == "--bogus"
check msg.holes()[2].render() == "25%"
check msg.render() == "unknown flag --bogus: expected 3 args at 25%"
check f"{msg}" == "unknown flag --bogus: expected 3 args at 25%"
"#);
}

#[test]
fn template_plain_and_escaping() {
    run(r#"
let plain = t"just static text";
check plain.is_plain()
check plain.len() == 0
check plain.strings() == ["just static text"]
check plain.render() == "just static text"

let x = 42;
let esc = t"{{literal}} and {x}";
check esc.strings() == ["{literal} and ", ""]
check esc.exprs() == ["x"]
check esc.render() == "{literal} and 42"

let adj = t"{1}{2}";
check adj.strings() == ["", "", ""]
check adj.render() == "12"
"#);
}

#[test]
fn template_concat_preserves_invariant() {
    run(r#"
let a = "alpha";
let b = 99;
let t1 = t"left {a} mid";
let t2 = t" more {b} right";
let joined = t1 + t2;

check joined.len() == 2
check joined.strings() == ["left ", " mid more ", " right"]
check joined.exprs() == ["a", "b"]
check joined.render() == "left alpha mid more 99 right"

let with_str = "prefix: " + t1 + "!";
check with_str.strings() == ["prefix: left ", " mid!"]
check with_str.render() == "prefix: left alpha mid!"
"#);
}

#[test]
fn template_join_with_for_safe_dsls_and_debug() {
    run(r#"
fn sql_escape(s: str) -> str {
    "'" + s.replace("'", "''") + "'"
}

let user = "O'Brien";
let min_age = 21;
let q = t"SELECT * FROM users WHERE name = {user} AND age >= {min_age}";

let parameterized = q.join_with(|_| "?");
check parameterized == "SELECT * FROM users WHERE name = ? AND age >= ?"
check q.exprs() == ["user", "min_age"]

let annotated = q.join_with(|h| f"[{h.expr}={h.render()}]");
check annotated == "SELECT * FROM users WHERE name = [user=O'Brien] AND age >= [min_age=21]"

let escaped = q.join_with(|h| sql_escape(h.render()));
check escaped == "SELECT * FROM users WHERE name = 'O''Brien' AND age >= '21'"
"#);
}

#[test]
fn template_in_raise_and_coalesce_and_absolve() {
    run(r#"
fn require(opt: int?, label: str) -> int! {
    return opt ?? raise t"missing {label}";
}

check require(7, "port")! == 7

let caught = require(null, "port") absolve |err| {
    // err carries the live Template, still cleavable in absolve!
    check f"{err}" == "missing port";
    check err is Template;
    if err is Template {
        check err.exprs() == ["label"];
        check err.strings() == ["missing ", ""];
    }
    -1
};
check caught == -1
"#);
}

#[test]
fn template_holds_units_and_structs_lazily() {
    run(r#"
struct Point { x: int, y: int }
let p = Point { x = 3, y = 4 };
let d = 10px;
let t = t"moved {p} by {d}";
check t.exprs() == ["p", "d"]
check t.render().contains("moved") && t.render().contains("3")
"#);
}
