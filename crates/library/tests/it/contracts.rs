//! `where` clauses and `[T; n]` arrays end to end: what passes, what panics at
//! runtime, and what the checker rejects outright (see `solve/src/lens.rs`).

// --- where predicates ---

test_run!(
    where_len_known_ok,
    "fn f(xs: [int]) -> int where xs.len() > 2 { xs.len() }",
    "f([1, 2, 3])" => "3"
);

test_run!(
    where_len_unknown_ok,
    // `xs`'s length isn't provable at the call site -- the entry check runs it
    "fn f(xs: [int]) -> int where xs.len() > 1 { xs[0] }
     fn g() -> [int] { [9, 8] }",
    "f(g())" => "9"
);

test_fail!(
    where_len_unknown_fails,
    // same unknown shape, wrong answer at runtime -- the entry check fires
    "fn f(xs: [int]) where xs.len() > 2 { 0 }
     fn g() -> [int] { [1] }
     f(g());"
);

test_fail!(
    where_scalar_runtime_fails,
    // `n > 0` on a computed argument -- unprovable statically, false at runtime
    "fn f(n: int) where n > 0 { n }
     fn g() -> int { -2 }
     f(g());"
);

// --- [T; n] contracts ---

test_run!(
    sized_param_ok,
    "fn f(m: [int; 3]) -> int { m[0] + m[2] }",
    "f([10, 20, 30])" => "40"
);

test_fail!(
    sized_param_runtime_fail,
    // `m` is `[int]` at the call site -- the compiler can't prove its length, so
    // the callee's entry check does it
    "fn f(m: [int; 4]) -> int { 0 }
     fn make() -> [int] { [1, 2, 3] }
     f(make());"
);

test_fail!(
    sized_let_runtime_fail,
    // a `[int; 3]` binding from a value the checker can't size -- the
    // lowered check sits on the rhs expr
    "fn make() -> [int] { [1, 2] }
     let m: [int; 3] = make();"
);

test_run!(
    sized_matrix_ok,
    "fn f(m: [float; 2, 3]) -> int { m.len() }",
    "f([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])" => "2"
);

test_fail!(
    sized_matrix_runtime_fail,
    // outer len is right, a row's isn't -- the per-element check catches it
    "fn f(m: [float; 2, 2]) -> int { 0 }
     fn make() -> [[f32]] { [[1.0, 2.0], [3.0, 4.0, 5.0]] }
     f(make());"
);

test_run!(
    sized_after_where,
    // sized param and a where predicate compose -- both checked at entry
    "fn f(m: [int; 2], n: int) -> int where n > 0 { m[0] + n }",
    "f([10, 20], 5)" => "15"
);

test_fail!(
    sized_after_where_runtime,
    "fn f(m: [int; 2], n: int) -> int where n > 0 { m[0] + n }
     fn z() -> int { 0 }
     f([10, 20], z());"
);

test_fail!(
    sized_push_rejected,
    // length-changing methods on a sized array fail at compile time
    "let m: [int; 3] = [1, 2, 3];
     m.push(4);",
    "let m: [int; 3] = [1, 2, 3];
     m.pop();",
    "let m: [int; 3] = [1, 2, 3];
     m.extend([4]);"
);

test_run!(
    sized_inplace_ok,
    // length-preserving mutation is fine -- the pin is about size, not contents
    "let m: [int; 3] = [3, 1, 2];
     m.shuffle();",
    "m.len()" => "3"
);

#[test]
fn contract_failure_renders_the_arg_span() {
    // `__contract_fail` carries RtErr::Contract -- the message is the diagnostic
    // title itself, and LocatedRtErr underlines the throwing inst's span
    let src = "fn f(m: [int; 4]) -> int { 0 }\nfn make() -> [int] { [1, 2, 3] }\nf(make());";
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("expected a contract failure")
    };
    let rendered = format!("{err:?}");
    eprintln!("{rendered}");
    // the arriving length rides along in the message -- `got` is the runtime len
    assert!(
        rendered.contains("× expected an array of length 4, got 3"),
        "{rendered}"
    );
    assert!(rendered.contains("the contract fails here"), "{rendered}");
}

#[test]
fn contract_failure_names_the_inner_dimension() {
    // a matrix whose outer len is right but a row is wrong: the walk reaches the
    // row's len check at dimension 1 and says so
    let src = "fn f(m: [float; 2, 2]) -> int { 0 }\nfn make() -> [[float]] { [[1.0, 2.0], [3.0, 4.0, 5.0]] }\nf(make());";
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("expected a contract failure")
    };
    let rendered = format!("{err:?}");
    eprintln!("{rendered}");
    assert!(
        rendered.contains("× expected an array of length 2 at dimension 1, got 3"),
        "{rendered}"
    );
}

#[test]
fn where_failure_renders_the_predicate_span() {
    // `from_angle` computes (it isn't a field ctor), so `z` stays opaque to
    // the const folder and the where check stays runtime — a foldable arg
    // would be caught statically instead
    let src = "use std::math::Vec2;\nfn f(n: int) -> int where n > 0 { n }\nfn z() -> int { Vec2::from_angle(0.5rad).x.to_int() }\nf(z());";
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("expected a contract failure")
    };
    let rendered = format!("{err:?}");
    eprintln!("{rendered}");
    assert!(rendered.contains("× where `n > 0` failed"), "{rendered}");
    assert!(rendered.contains("the contract fails here"), "{rendered}");
}

// --- `ensures` postconditions (Vera-inspired: static discharge, Arbitrary counterexample, runtime trap) ---

test_run!(
    ensures_discharged_abs_ok,
    "fn my_abs(x: int) -> int ensures result >= 0 { if x < 0 { -x } else { x } }",
    "my_abs(-7) + my_abs(3)" => "10"
);

test_run!(
    ensures_with_where_and_early_return_ok,
    "fn safe_step(x: int) -> int where x >= 0 ensures result >= 1 {
        if x == 0 { return 1; }
        x + 1
    }",
    "safe_step(0) + safe_step(4)" => "6"
);

// r[verify lina.contract.ensures]
#[test]
fn ensures_runtime_trap_reports_backtrace_and_spec_ref() {
    // Non-discharged postcondition that fails on an opaque negative input at runtime.
    let src = r#"
use std::math::Vec2;
fn inner(x: int) -> int ensures result >= 0 {
    x * 2
}
fn outer(x: int) -> int {
    inner(x)
}
let neg = -Vec2::from_angle(0.0rad).x.to_int() - 3;
outer(neg);
"#;
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("expected postcondition runtime trap");
    };
    let rt = err
        .0
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("fault should be LocatedRtErr");
    assert_eq!(rt.spec_ref(), Some("lina.contract.ensures"));
    assert!(
        rt.backtrace.len() >= 2,
        "expected multi-frame backtrace, got {:?}",
        rt.backtrace
    );
    let rendered = format!("{err:?}");
    assert!(
        rendered.contains("ensures `result >= 0` failed in `inner`"),
        "{rendered}"
    );
    assert!(rendered.contains("lina.contract.ensures"), "{rendered}");
    assert!(rendered.contains("outer"), "{rendered}");
    let agent_diag = rt.to_agent_diagnostic();
    assert_eq!(agent_diag.code, "R0302");
    assert_eq!(agent_diag.spec_ref.as_deref(), Some("lina.contract.ensures"));
    assert!(agent_diag.rationale.contains("stack backtrace:"));
}

// r[verify lina.contract.ensures]
#[test]
fn ensures_early_return_traps_on_violation() {
    let src = r#"
fn early_bad(x: int) -> int ensures result > 0 {
    if x < 10 { return x - 5; }
    x
}
early_bad(2);
"#;
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("expected early return postcondition trap");
    };
    let rt = err
        .0
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("fault should be LocatedRtErr");
    assert_eq!(rt.spec_ref(), Some("lina.contract.ensures"));
    let rendered = format!("{err:?}");
    assert!(rendered.contains("got -3"), "{rendered}");
}

// r[verify lina.contract.ensures]
#[test]
fn ensures_arbitrary_property_check_finds_counterexample() {
    // `twice(x)` is never called at top level, yet `run_ensures_checks` finds x = -1!
    let src = r#"
fn twice(x: int) -> int ensures result >= x {
    x * 2
}
"#;
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);
    let loaded = solve::load_files([("prop.mim", src)], &library);
    assert!(loaded.errors.is_empty(), "{:?}", loaded.errors);
    let stmts: Vec<_> = loaded
        .shipped_asts
        .iter()
        .cloned()
        .chain(loaded.asts.into_iter())
        .flat_map(parse::Ast::unpack)
        .collect();
    let resolutions = solve::Resolutions::from(loaded.solver);
    let mut ir = compile::Ir::new(
        resolutions,
        library.intrinsics().iter().map(|(a, b)| (*a, *b)).collect(),
    );
    ir.lower(&stmts);
    let program = compile::Compiler::new().compile(&mut ir);
    vm.load_program(program);
    vm.set_sources(loaded.sources);
    let failures = vm.run_ensures_checks(200_000);
    assert_eq!(failures.len(), 1, "expected 1 ensures counterexample failure");
    let msg = format!("{}", failures[0].1);
    assert!(
        msg.contains("counterexample (x = -1)"),
        "expected minimal counterexample x = -1, got: {msg}"
    );
    assert!(msg.contains("got -2"), "{msg}");
}

test_run!(
    dependent_library_output,
    "fn keep(xs: [int]) -> [int] ensures result.len() == xs.len() { xs }
     fn read(xs: [int], i: int) -> int where i >= 0 && i < xs.len() { xs[i] }
     let pair: [int; 2] = keep([10, 20]);",
    "read(keep(pair), 1)" => "20"
);

#[test]
fn dependent_result_still_checked_at_runtime() {
    let src = "fn incorrect(xs: [int]) -> [int] ensures result.len() == xs.len() { [] }
               let pair: [int; 2] = incorrect([10, 20]);";
    let Err(err) = vm::Vm::execute(src, library::std) else {
        panic!("a false length guarantee must trap");
    };
    let fault = err.0.downcast_ref::<vm::LocatedRtErr>().expect("runtime postcondition");
    assert_eq!(fault.spec_ref(), Some("lina.contract.ensures"));
}

test_run!(
    contextual_closure_return,
    "enum Side { Left, Right }
     let choose: (bool) -> Side = |b| { if b { return Left; } Right };
     let widen: (int) -> float = |x| x;",
    "choose(true) == Side::Left" => "true",
    "widen(7) == 7.0" => "true"
);

test_run!(
    exit_length_may_differ_from_entry,
    "fn grow(xs: [int]) -> [int] ensures result.len() == xs.len() {
        xs.push(9);
        xs
     }
     let pair: [int; 2] = grow([1]);",
    "pair[1]" => "9"
);
