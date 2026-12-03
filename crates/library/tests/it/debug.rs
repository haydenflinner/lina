// `std::debug::caller_line` maps a live frame back to source: the CallNative pc writeback plus
// the chunk loc tables turn `frames[k].ip` into a line number without the script passing one.
#[test]
fn caller_line_reports_the_call_site() {
    // `emit()` is invoked on line 7, the direct `caller_line` on line 9.
    let src = "use std::debug;
fn emit() -> int {
    debug::caller_line(1)!
}
fn run() -> int {
    emit()
}
let VIA_EMIT = run();
let DIRECT = debug::caller_line(0)!;
";
    let mut vm = vm::Vm::execute(src, library::std).expect("compiled");
    assert_eq!(vm.resolve_name_to_string("VIA_EMIT").unwrap().unwrap(), "6");
    assert_eq!(vm.resolve_name_to_string("DIRECT").unwrap().unwrap(), "9");
}

#[test]
fn srcfile_returns_the_caller_file() {
    let src = "use std::debug;
let SRC = debug::srcfile(0)!;
";
    let mut vm = vm::Vm::execute(src, library::std).expect("compiled");
    let text = vm.resolve_name_to_string("SRC").unwrap().unwrap();
    assert!(text.starts_with("use std::debug;"), "{text}");
    assert!(text.contains("let SRC"), "{text}");
}

// r[verify mimas.inspect.by-name]
// A block local that reuses a top-level `let`'s name must not hide the `let` from a host
// reading by name: `rows` names the list, not the scratch buffer inside `view`'s block.
#[test]
fn a_top_level_let_wins_its_name_over_a_block_local() {
    let src = "let rows = [1, 2, 3];
let view = {
    let rows = 40;
    rows + 2
};
";
    for _ in 0..8 {
        let mut vm = vm::Vm::execute(src, library::std).expect("compiled");
        assert_eq!(
            vm.resolve_name_to_string("rows").unwrap().unwrap(),
            "[1, 2, 3]"
        );
        assert_eq!(vm.resolve_name_to_string("view").unwrap().unwrap(), "42");
        assert!(
            matches!(vm.local_inspect("rows"), Some(vm::Inspect::Array(_))),
            "{:?}",
            vm.local_inspect("rows")
        );
    }
}

// r[verify mimas.inspect.scoped]
// The hillbillies ledger page's own loops, with std: the page's env once
// listed `i` and `k` as page values. A `for` over a generator binds per pass
// as well.
#[test]
fn a_pages_loops_leave_no_top_level_name() {
    let src = "let key = [\"radio\", \"tv\"];
let total = key.len();
let twice = for k in key collect if key.filter(|x| x == k).len() > 1 { 1 } else { 0 };
let bare = for i in total collect i;
subscript upto(n: int) -> int { let c = 0; while c < n { yield c; c += 1; } }
let gen_sum = 0;
for g in upto(3) { gen_sum += g; }
";
    let mut vm = vm::Vm::execute(src, library::std).expect("compiled");
    assert_eq!(
        vm.resolve_name_to_string("twice").unwrap().unwrap(),
        "[0, 0]"
    );
    assert_eq!(
        vm.resolve_name_to_string("bare").unwrap().unwrap(),
        "[0, 1]"
    );
    assert_eq!(vm.resolve_name_to_string("gen_sum").unwrap().unwrap(), "3");
    let names: Vec<String> = vm.frames()[0]
        .locals
        .iter()
        .map(|(n, _)| n.clone())
        .collect();
    for name in ["k", "i", "g", "$fidx"] {
        assert!(
            vm.resolve_name(name).is_none(),
            "`{name}` leaked into the top level"
        );
        assert!(
            !names.iter().any(|n| n == name),
            "`{name}` leaked: {names:?}"
        );
    }
}

// Two top-level `let`s of one name: the later one is the binding in scope at the end.
#[test]
fn a_later_let_wins_its_name() {
    let src = "let x = 1;
let y = x + 1;
let x = y * 10;
";
    for _ in 0..8 {
        let mut vm = vm::Vm::execute(src, library::std).expect("compiled");
        assert_eq!(vm.resolve_name_to_string("x").unwrap().unwrap(), "20");
    }
}
