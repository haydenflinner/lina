use vm::{Captured::*, Vm};

test_vm!(
    coalesce,
    "let present: int? = 3;
     let absent: int? = null;
     let s: str? = null;",
    "present ?? 99" => Int(3),
    "absent ?? 99" => Int(99),
    r#"s ?? "default""# => str!("default"),
);

test_vm!(
    coalesce_chained,
    "let a: int? = null;
     let b: int? = null;
     let c: int? = 7;",
    "a ?? b ?? 0" => Int(0),
    "a ?? (c ?? -1)" => Int(7),
);

// `??` binds looser than `+`, so `a ?? 2 + 3` is `a ?? (2 + 3)`
test_vm!(
    coalesce_precedence,
    "let a: int? = null;",
    "a ?? 2 + 3" => Int(5),
    "(a ?? 5) * 2" => Int(10),
    "(a ?? 5) + 3" => Int(8),
);

test_vm!(
    coalesce_result_is_non_optional,
    "let a: int? = null;
     let r: int = a ?? 7;",
    "r + 1" => Int(8),
);

// T? assigned-through stays T?, no nesting
test_vm!(
    option_assign_through_flattens,
    "let a: int? = 5;
     let b: int? = a;
     let spaced: int ? ? = a;",
    "b ?? -1" => Int(5),
    "spaced ?? -1" => Int(5),
);

test_vm!(
    option_flatten_null_rides_through,
    "let a: int? = null;
     let b: int? = a;",
    "b ?? -1" => Int(-1),
);

test_vm!(
    option_fn_return_flatten,
    "fn maybe() -> int? { 5 }
     let x: int? = maybe();",
    "x ?? -1" => Int(5),
);

test_vm!(
    index_option,
    "let foo: [int]? = [0];
    let bar: [int]? = null;",
    "foo?[0]" => Int(0),
    "bar?[0]" => Null,
);

test_vm!(
    index_unwrap,
    "let foo: [int]? = [0];",
    "foo![0]" => Int(0),
);

// the `?` taints the trailing array drills, so a null from the `?[0]` short-circuit rides through
// the plain `[0]` and comes out null rather than faulting
test_vm!(
    taint_ride_null_short_circuits,
    "let a: [{[[int]]}] = [{ foo : [[7]] }];
     let b: [{[[int]]}] = [{ bar : [[8]] }];",
    "a[0][\"foo\"]?[0][0]" => Int(7),
    "b[0][\"foo\"]?[0][0]" => Null,
);

// taint through a `.field` drill: present rides to the value, null short-circuits the chain
test_vm!(
    taint_through_dot_field,
    "struct Row { cells: [int] }
     let rows: [Row]? = [Row { cells = [4, 5] }];
     let empty: [Row]? = null;",
    "rows?[0].cells[1]" => Int(5),
    "empty?[0].cells[1]" => Null,
);

test_vm!(
    dot_chain_deep,
    "struct A { b: B? }
     struct B { c: C? }
     struct C { v: int }
     let inner = C { v = 9 };
     let mid = B { c = inner };
     let present = A { b = mid };
     let nulled = A { b = null };
     let midnull = A { b = B { c = null } };",
    "present.b?.c?.v ?? -1" => Int(9),
    "nulled.b?.c?.v ?? -1" => Int(-1),
    "midnull.b?.c?.v ?? -1" => Int(-1),
);

test_vm!(
    index_chain,
    "let m: [[int]?]? = [[1, 2], null];",
    "m?[0]?[1] ?? -1" => Int(2),
    "m?[1]?[0] ?? -1" => Int(-1),
);

test_vm!(
    mixed_dot_index,
    "struct Box { items: [int] }
     let present: Box? = Box { items = [10, 20] };
     let absent: Box? = null;",
    "present?.items[0] ?? -1" => Int(10),
    "absent?.items[0] ?? -1" => Int(-1),
);

// optional-on-the-left runs null-safely against a non-optional rhs
test_vm!(
    eq_opt_lhs,
    "let a: int = 5;
     let present: int? = 5;
     let absent: int? = null;",
    "present == a" => Bool(true),
    "absent == a" => Bool(false),
    "absent != a" => Bool(true),
);

test_vm!(
    eq_opt_both_sides,
    "let five: int? = 5;
     let other: int? = 5;
     let n1: int? = null;
     let n2: int? = null;",
    "five == other" => Bool(true),
    "n1 == n2" => Bool(true),
    "five == n1" => Bool(false),
);

// `a == b` (int vs int?) and `b == a` are both legal -- equality is symmetric, and
// comparing null against a concrete value is just false.
test_vm!(
    eq_asymmetry_soundness_guard,
    "let a: int = 5;
     let b: int? = null;",
    "a == b" => Bool(false),
);

test_vm!(
    result_auto_wrap_then_unwrap,
    "fn foo() -> int! { 42 }",
    "foo()!" => Int(42),
);

test_vm!(
    result_let_annotation_unwrap,
    "let a: int! = 7;",
    "a!" => Int(7),
);

test_vm!(
    result_absolve_passes_ok_through,
    "fn foo() -> int! { 7 }",
    "foo() absolve |_| 0" => Int(7),
);

test_vm!(
    result_absolve_handles_raise,
    "fn foo() -> int! { raise \"bad\" }",
    "foo() absolve |_| 99" => Int(99),
);

test_vm!(
    result_absolve_reads_error,
    "fn foo() -> str! { raise \"oops\" }",
    "foo() absolve |e| f\"saw: {e}\"" => str!("saw: oops"),
);

test_fail!(
    result_unwrap_raised_errors,
    "fn foo() -> int! { raise \"bad\" }\nlet TEST_VALUE = foo()!;"
);

// `raise` carries any value — the payload stays a `Val` until something asks
// for text. A raised call bound without `!`/`?`/`absolve` keeps its wrapper.
test_vm!(
    raise_any_value_keeps_payload,
    "fn die() -> int! { raise 42 }
     fn die_list() -> int! { raise [1, 2] }
     fn die_dict() -> int! { raise {x : 9} }",
    "die()" => Raised(Box::new(Int(42))),
    "die_list()" => Raised(Box::new(array!(Int(1), Int(2)))),
    "die_dict()" => Raised(Box::new(dict! { {x: Int(9)} })),
);

// `?` in a `T?` function turns a structured raise into its null without
// touching the payload; `absolve`'s handler binds the payload itself
// (`e: any`) — format it explicitly for the old str note.
test_vm!(
    raise_any_value_boundaries,
    "fn die() -> str! { raise 42 }
     fn die_list() -> str! { raise [1, 2] }
     fn quiet() -> str? { die()? }
     fn quiet_list() -> str? { die_list()? }",
    "die() absolve |e| f\"saw: {e}\"" => str!("saw: 42"),
    "die_list() absolve |e| f\"{e}\"" => str!("[1, 2]"),
    "quiet()" => Null,
    "quiet_list()" => Null,
);

test_vm!(
    raise_nested_payload,
    "fn inner() -> int! { raise 7 }
     fn outer() -> str! { raise inner() }",
    "outer() absolve |e| f\"{e}\"" => str!("<raised 7>"),
);

// `match` narrows the `any` payload with runtime probes: variant arms test
// the instance layout, literals test structural eq. A `_` arm is required —
// the payload could be anything.
test_vm!(
    absolve_match_enum_variants,
    "enum Dir { Fwd, Bak }
     fn retry() -> int! { raise Dir::Fwd }
     fn back() -> int! { raise Dir::Bak }",
    "retry() absolve |e| match e { Dir::Fwd => -1, Dir::Bak => 1, _ => 0 }" => Int(-1),
    "back() absolve |e| match e { Dir::Fwd => -1, Dir::Bak => 1, _ => 0 }" => Int(1),
);

test_vm!(
    absolve_match_non_adt_falls_through,
    "enum Dir { Fwd, Bak }
     fn retry() -> int! { raise 42 }",
    "retry() absolve |e| match e { Dir::Fwd => -1, Dir::Bak => 1, _ => 0 }" => Int(0),
);

test_vm!(
    absolve_match_literal_probe,
    "enum Dir { Fwd, Bak }
     fn die() -> int! { raise 42 }
     fn err() -> int! { raise \"nope\" }
     fn flo() -> int! { raise Dir::Fwd }",
    "die() absolve |e| match e { 42 => 1, 7 => 2, _ => 0 }" => Int(1),
    "err() absolve |e| match e { 42 => 1, 7 => 2, _ => 0 }" => Int(0),
    // an int payload must not fall into a variant arm even when its value
    // collides with the variant's layout tag (any-scrutinee matches never
    // take the `switch` jump table — the two tag spaces overlap)
    "flo() absolve |e| match e { 5 => 9, Dir::Fwd => 1, _ => 0 }" => Int(1),
    "die() absolve |e| match e { 5 => 9, Dir::Fwd => 1, _ => 0 }" => Int(0),
);

test_vm!(
    absolve_match_variant_fields,
    "enum Err { Fatal { code: int }, Soft }
     fn die() -> int! { raise Err::Fatal { code = 7 } }",
    // a passed probe proves the variant, so `code` binds `int` for real
    "die() absolve |e| match e { Err::Fatal { code } => code, _ => 0 }" => Int(7),
    "die() absolve |e| match e { Err::Soft => -1, _ => 0 }" => Int(0),
);

test_vm!(
    absolve_match_generic_variant_binds_any,
    "enum Wrap<T> { Full(T), Empty }
     fn die() -> str! { raise Wrap::Full(3) }",
    // `x` is `any` — the probe proves `Full`, not `T` — but binding works
    "die() absolve |e| match e { Wrap::Full(x) => f\"{x}\", _ => \"empty\" }" => str!("3"),
);

test_vm!(
    absolve_match_nullbind_probe,
    "fn die() -> int! { raise 42 }
     fn none() -> int! { raise null }",
    "die() absolve |e| match e { x? => 1, _ => 0 }" => Int(1),
    "none() absolve |e| match e { x? => 1, _ => 0 }" => Int(0),
);

test_vm!(
    absolve_match_or_pattern,
    "enum Dir { Fwd, Bak }
     fn retry() -> int! { raise Dir::Fwd }",
    "retry() absolve |e| match e { Dir::Fwd | 7 => -1, _ => 0 }" => Int(-1),
);

// `any` is quarantined: it can't be used where a concrete type is expected.
// `match` (or formatting) is the way back to a real type.
test_fail!(
    absolve_any_is_quarantined,
    "fn retry() -> int! { raise 7 }\nretry() absolve |e| e + 1;",
    "fn retry() -> int! { raise 7 }\nretry() absolve |e| e;",
    "fn retry() -> int! { raise 7 }\nlet n: int = retry() absolve |e| e;",
);

test_fail!(
    absolve_match_requires_catchall,
    "enum Dir { Fwd, Bak }
     fn retry() -> int! { raise Dir::Fwd }
     retry() absolve |e| match e { Dir::Fwd => -1, Dir::Bak => 1 };",
);

test_fail!(
    unwrap_raised_int_errors,
    "fn foo() -> int! { raise 42 }\nlet TEST_VALUE = foo()!;"
);

test_fail!(
    unwrap_raised_list_errors,
    "fn foo() -> int! { raise [1, 2] }\nlet TEST_VALUE = foo()!;"
);

// a raised structured payload survives the heap snapshot intact — the
// `SnapVal` tree recurses through the payload like any other value.
#[test]
fn raised_payload_survives_snapshot() {
    let source = r#"
fn die() -> int! { raise [1, 2] }
let held = die();
let TEST_VALUE = 0;
"#;
    let mut vm = Vm::execute(source, |_| {}).expect("compiled and ran");
    let snap = vm.snapshot().expect("snapshot");
    vm.restore(&snap).expect("restore");
    assert_eq!(
        vm.resolve_name("held"),
        Some(Raised(Box::new(array!(Int(1), Int(2))))),
    );
}

// r[verify lina.error.catch]
test_vm!(
    catch_bare_fallback_ok_and_err,
    "fn parse_port(ok: bool) -> int! { if ok { 80 } else { raise \"bad\" } }",
    "parse_port(true) catch 8080" => Int(80),
    "parse_port(false) catch 8080" => Int(8080),
);

// r[verify lina.error.catch]
test_vm!(
    catch_binding_reads_error_payload,
    "fn fail() -> str! { raise \"oops\" }",
    "fail() catch |e| f\"saw: {e}\"" => str!("saw: oops"),
);

// r[verify lina.error.catch]
test_vm!(
    catch_early_return_from_enclosing_fn,
    "fn start(ok: bool) -> int! { if ok { 0 } else { raise \"enoent\" } }
     fn run(ok: bool) -> int {
         let code = start(ok) catch |why| {
             return 127;
         };
         code + 1
     }",
    "run(true)" => Int(1),
    "run(false)" => Int(127),
);

// r[verify lina.error.catch]
test_vm!(
    catch_loop_continue_and_break,
    "fn parse(i: int) -> int! {
         if i == 1 { raise \"skip\" }
         if i == 3 { raise \"stop\" }
         i * 10
     }
     fn sum_until_stop() -> int {
         let total = 0;
         for i in 0..5 {
             let v = parse(i) catch |e| {
                 if e == \"skip\" { continue; }
                 break;
             };
             total = total + v;
         }
         total
     }",
    "sum_until_stop()" => Int(20),
);

// r[verify lina.error.try]
test_vm!(
    try_catch_scopes_propagate_and_raise,
    "fn step(n: int) -> int! {
         if n < 0 { raise \"neg\" }
         n + 1
     }
     fn run(n: int) -> int {
         try {
             let a = step(n)?;
             if a == 5 { raise \"five\"; }
             step(a)?
         } catch |e| {
             if e == \"neg\" { -1 } else { -2 }
         }
     }",
    "run(1)" => Int(3),
    "run(-1)" => Int(-1),
    "run(4)" => Int(-2),
);

// r[verify lina.error.null-else]
test_vm!(
    let_else_nullable_alongside_catch,
    "fn opt(flag: bool) -> int? { if flag { 10 } else { null } }
     fn res(flag: bool) -> int! { if flag { 5 } else { raise \"boom\" } }
     fn combine(a: bool, b: bool) -> int {
         let x? = opt(a) else { return -1 };
         let y = res(b) catch 0;
         x + y
     }",
    "combine(true, true)" => Int(15),
    "combine(true, false)" => Int(10),
    "combine(false, true)" => Int(-1),
);

// r[verify lina.error.try]
test_vm!(
    try_catch_mixed_error_phi_atom_str_and_null,
    "fn maybe(flag: bool) -> int? { if flag { 1 } else { null } }
     fn run(mode: int) -> str {
         try {
             if mode == 0 { raise #NotFound; }
             if mode == 1 { raise \"boom\"; }
             let _v = maybe(mode == 3)?;
             \"ok\"
         } catch |e| f\"{e}\"
     }",
    "run(0)" => str!("#NotFound"),
    "run(1)" => str!("boom"),
    "run(2)" => str!("`maybe(mode == 3)` was null"),
    "run(3)" => str!("ok"),
);
