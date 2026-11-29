//! Closures capture by reference: a write to a captured local reaches the
//! one binding the enclosing body and every closure made in its scope share.

test_run!(
    // r[verify mimas.closure.capture-ref]
    // SICP's make-withdraw, with the balance in a local of the maker
    make_withdraw_keeps_its_balance,
    "fn make_withdraw(start: int) -> (int) -> str {
    let balance = start;
    |amount: int| {
        if amount > balance { return \"Insufficient funds\"; }
        balance -= amount;
        f\"{balance}\"
    }
}
let w = make_withdraw(100);
let first = w(50);
let second = w(70);
let third = w(20);",
    "first" => "\"50\"",
    "second" => "\"Insufficient funds\"",
    "third" => "\"30\"",
);

test_run!(
    // r[verify mimas.closure.capture-ref]
    // SICP's own form: the balance is the maker's parameter, and two
    // accounts made by one maker keep apart
    make_withdraw_writes_its_parameter,
    "fn make_withdraw(balance: int) -> (int) -> int {
    |amount: int| { balance -= amount; balance }
}
let w1 = make_withdraw(100);
let w2 = make_withdraw(100);
let a = w1(50);
let b = w2(70);
let c = w1(40);",
    "a" => "50",
    "b" => "30",
    "c" => "10",
);

test_run!(
    // r[verify mimas.closure.capture-shared]
    // two closures made in one scope share the counter, and the body sees it
    two_closures_share_a_counter,
    "fn counter() -> int {
    let n = 0;
    let inc = || { n += 1; };
    let read = || n;
    inc();
    inc();
    inc();
    read() * 10 + n
}",
    "counter()" => "33",
);

test_run!(
    // r[verify mimas.closure.capture-ref]
    // a write in the body after the closure is made reaches the closure
    a_later_write_in_the_body_reaches_the_closure,
    "fn f() -> int {
    let x = 1;
    let get = || x;
    x = 7;
    get()
}",
    "f()" => "7",
);

test_run!(
    // r[verify mimas.closure.capture-loop]
    // each pass of a `for` binds a fresh `i`: three closures answer 0, 1, 2
    a_for_variable_is_fresh_each_pass,
    "fn f() -> [int] {
    let fs: [() -> int] = [];
    for i in 0..3 { fs.push(|| i); }
    [fs[0](), fs[1](), fs[2]()]
}",
    "f()" => "[0, 1, 2]",
);

test_run!(
    // r[verify mimas.closure.capture-loop]
    // the same over a list's elements
    a_for_element_is_fresh_each_pass,
    "fn f() -> [str] {
    let fs: [() -> str] = [];
    for s in [\"a\", \"b\", \"c\"] { fs.push(|| s); }
    [fs[0](), fs[1](), fs[2]()]
}",
    "f()" => "[\"a\", \"b\", \"c\"]",
);

test_run!(
    // r[verify mimas.closure.capture-loop]
    // a `let` in the loop body is a fresh cell each pass: each closure
    // counts on its own
    a_let_in_a_loop_body_is_fresh_each_pass,
    "fn f() -> [int] {
    let fs: [() -> int] = [];
    for i in 0..3 {
        let n = i * 10;
        fs.push(|| { n += 1; n });
    }
    fs[0]();
    fs[0]();
    fs[2]();
    [fs[0](), fs[1](), fs[2]()]
}",
    "f()" => "[3, 11, 22]",
);

test_run!(
    // r[verify mimas.closure.capture-loop]
    // a variable declared outside the loop stays one cell: closures made
    // in every pass bump the same counter
    a_variable_outside_the_loop_is_one_cell,
    "fn f() -> int {
    let count = 0;
    let bumps: [() -> ()] = [];
    for _i in 0..2 { bumps.push(|| { count += 1; }); }
    bumps[0]();
    bumps[1]();
    bumps[1]();
    count
}",
    "f()" => "3",
);

test_run!(
    // r[verify mimas.closure.capture-loop]
    // a `while` counter declared outside the loop is shared too
    a_while_counter_is_one_cell,
    "fn f() -> [int] {
    let i = 0;
    let fs: [() -> int] = [];
    while i < 3 { fs.push(|| i); i += 1; }
    [fs[0](), fs[1](), fs[2]()]
}",
    "f()" => "[3, 3, 3]",
);

test_run!(
    // r[verify mimas.closure.capture-ref]
    // a closure two levels in writes a local of the outer fn, and a local
    // of the closure between
    nested_closures_write_through,
    "fn f() -> int {
    let total = 0;
    let outer = |k: int| {
        let seen = 0;
        let inner = || { total += k; seen += 1; };
        inner();
        inner();
        seen
    };
    let s = outer(5);
    total * 10 + s
}",
    "f()" => "102",
);

test_run!(
    // r[verify mimas.closure.capture-generator]
    // a closure inside a generator body writes a generator local; the
    // body reads it across resumptions
    a_capture_inside_a_generator,
    "subscript ticks(n: int) -> int {
    let k = 0;
    let step = || { k += 1; };
    while k < n {
        step();
        yield k * 10;
    }
}
fn all() -> [int] {
    let out: [int] = [];
    for t in ticks(3) { out.push(t); }
    out
}",
    "all()" => "[10, 20, 30]",
);

test_run!(
    // r[verify mimas.closure.capture-generator]
    // a generator body still writes its own parameter
    a_generator_writes_its_parameter,
    "subscript down(n: int) -> int {
    while n > 0 { yield n; n -= 1; }
}
fn all() -> [int] {
    let out: [int] = [];
    for t in down(3) { out.push(t); }
    out
}",
    "all()" => "[3, 2, 1]",
);

test_run!(
    // r[verify mimas.closure.capture-inout]
    // `&n` on a captured binding lends the shared binding
    a_captured_binding_lends_to_inout,
    "fn bump(x: inout int) { x += 10; }
fn f() -> int {
    let n = 1;
    let g = || bump(&n);
    g();
    g();
    bump(&n);
    n
}",
    "f()" => "31",
);

test_run!(
    // r[verify mimas.closure.capture-ref]
    // a match arm's binding is a local like any other
    a_match_binding_is_captured_by_reference,
    "fn f(v: int) -> int {
    match v {
        0 => 0,
        x => {
            let add = |d: int| { x += d; };
            add(2);
            add(3);
            x
        }
    }
}",
    "f(10)" => "15",
);

test_run!(
    // r[verify mimas.closure.capture-ref]
    // a struct in a captured local: rebinding it is seen by the closure
    a_rebound_struct_is_seen,
    "struct P { x: int }
fn f() -> int {
    let p = P { x: 1 };
    let get = || p.x;
    let set = |v: int| { p = P { x: v }; };
    set(9);
    get()
}",
    "f()" => "9",
);

#[test]
// r[verify mimas.closure.capture-cell]
// only a captured local some assignment writes lives in a cell; a captured
// local that nothing writes, and a written one no closure captures, stay plain
fn only_written_captures_are_cells() {
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);
    let loaded = solve::load_files(
        [(
            "test",
            "fn f() -> int {
    let read_only = 1;
    let written = 2;
    let plain = 3;
    plain += 1;
    let g = || { written += read_only; };
    g();
    written + plain
}",
        )],
        &library,
    );
    assert!(loaded.errors.is_empty(), "{:?}", loaded.errors);
    let r = solve::Resolutions::from(loaded.solver);
    let names: Vec<&str> = r
        .capture_cells
        .iter()
        .map(|&d| r.decs[d].name.as_str())
        .collect();
    assert_eq!(names, ["written"]);
}

#[test]
// r[verify mimas.lint.capture-store]
// a store after the closure is made is read by the closure: no dead-store
// warning
fn a_store_a_closure_reads_is_not_dead() {
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);
    let loaded = solve::load_files(
        [(
            "test",
            "fn f() -> int {
    let x = 1;
    let get = || x;
    let r = get();
    x = 5;
    r + get()
}",
        )],
        &library,
    );
    assert!(loaded.errors.is_empty(), "{:?}", loaded.errors);
    let r = solve::Resolutions::from(loaded.solver);
    let text: Vec<String> = r.warnings.iter().map(|w| format!("{w}")).collect();
    assert!(text.iter().all(|w| !w.contains("never read")), "{text:?}");
}

#[test]
// r[verify mimas.lint.param-write]
// a parameter in a capture cell: the store after the closure is made is read
// by the closure, so no "stays inside the call" warning
fn a_captured_parameter_store_does_not_warn() {
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);
    let loaded = solve::load_files(
        [(
            "test",
            "fn mk(n: int) -> () -> int {
    let g = || n;
    n = 5;
    g
}
let r = mk(1)();",
        )],
        &library,
    );
    assert!(loaded.errors.is_empty(), "{:?}", loaded.errors);
    let r = solve::Resolutions::from(loaded.solver);
    let text: Vec<String> = r.warnings.iter().map(|w| format!("{w}")).collect();
    assert!(text.iter().all(|w| !w.contains("stays inside")), "{text:?}");
}

test_run!(
    // r[verify mimas.closure.capture-ref]
    a_parameter_written_after_capture,
    "fn mk(n: int) -> () -> int {
    let g = || n;
    n = 5;
    g
}",
    "mk(1)()" => "5",
);

#[test]
// r[verify mimas.closure.capture-cell]
// a cell only where a write can follow a capture: `after` is written after
// the closure is made, `looped` on the loop's next pass; `before` is written
// only before any capture, and `k` is bound inside the loop and written
// before the capture in its own pass, so both stay plain
fn a_cell_only_where_a_write_can_follow_a_capture() {
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);
    let loaded = solve::load_files(
        [(
            "test",
            "fn f() -> int {
    let before = 1;
    before += 1;
    let after = 1;
    let looped = 0;
    let g = || before + after;
    after = 5;
    for _i in 0..2 { let h = || looped; looped += h() + 1; }
    let inner = 0;
    for i in 0..2 { let k = i; k += 1; let m = || k; inner += m(); }
    g() + inner + looped
}",
        )],
        &library,
    );
    assert!(loaded.errors.is_empty(), "{:?}", loaded.errors);
    let r = solve::Resolutions::from(loaded.solver);
    let mut names: Vec<&str> = r
        .capture_cells
        .iter()
        .map(|&d| r.decs[d].name.as_str())
        .collect();
    names.sort();
    assert_eq!(names, ["after", "looped"]);
}

test_run!(
    // r[verify mimas.closure.capture-cell]
    // the write comes before the capture in each pass, but the next pass
    // writes after the last pass's closure was made: one shared cell
    a_write_on_the_next_pass_follows_the_capture,
    "fn f() -> [int] {
    let n = 0;
    let fs: [() -> int] = [];
    for _i in 0..3 { n += 1; fs.push(|| n); }
    [fs[0](), fs[1](), fs[2]()]
}",
    "f()" => "[3, 3, 3]",
);

test_run!(
    // r[verify mimas.closure.capture-cell]
    // written only before the closure is made: the closure holds the final value
    a_write_before_the_capture_is_kept,
    "fn f() -> int {
    let s = 1;
    s += 4;
    let get = || s;
    get()
}",
    "f()" => "5",
);
