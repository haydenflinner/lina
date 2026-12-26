//! The host can cap how many ops an entry runs: a loop with no end is an error, not a hang.
use vm::Vm;

#[test]
fn endless_loop_hits_the_op_budget() {
    let mut vm = Vm::compile("let i = 0;\nwhile true { i += 1; }", |_| {}).unwrap();
    vm.set_op_budget(50_000);
    let err = vm.run().unwrap_err().to_string();
    assert!(err.contains("ran too long"), "{err}");
}

#[test]
fn a_finite_program_fits_the_budget() {
    let mut vm = Vm::compile("let i = 0;\nwhile i < 100 { i += 1; }", |_| {}).unwrap();
    vm.set_op_budget(1_000_000);
    vm.run().unwrap();
}

#[test]
fn budget_covers_calls_into_functions() {
    let mut vm = Vm::compile(
        "fn spin() { while true { } }\nfn f() -> int { spin(); 1 }",
        |_| {},
    )
    .unwrap();
    vm.set_op_budget(20_000);
    let err = vm.call_fn_result("f").unwrap_err().to_string();
    assert!(err.contains("ran too long"), "{err}");
}

// ----- memory budget (see `vm::mem`) -----

const MB: usize = 1 << 20;

#[test]
fn doubling_a_string_hits_the_memory_budget() {
    // `s = s + s` thirty times is ~1 GB in a handful of ops — the op budget can't see it
    let mut vm = Vm::compile(
        "let s = \"xxxxxxxx\";\nlet i = 0;\nwhile i < 30 { s = s + s; i += 1; }",
        |_| {},
    )
    .unwrap();
    vm.set_op_budget(1_000_000);
    vm.set_mem_budget(64 * MB);
    let err = vm.run().unwrap_err().to_string();
    assert!(err.contains("MB"), "{err}");
    assert!(!err.contains("ran too long"), "{err}");
}

#[test]
fn garbage_is_not_counted_once_collected() {
    // ~25 MB allocated in all, but almost none of it live at once: a batched run collects
    // between batches and measures, so it stays under a 4 MB budget
    let mut vm = Vm::compile(
        "let i = 0;\nwhile i < 200000 { let t = [i, i, i, i, i, i, i, i, i, i, i, i]; i += 1; }",
        |_| {},
    )
    .unwrap();
    vm.set_op_budget(100_000_000);
    vm.set_mem_budget(4 * MB);
    vm.run().unwrap();
    assert!(vm.mem_estimate() < 4 * MB, "{}", vm.mem_estimate());
}

#[test]
fn garbage_inside_a_host_call_is_collected_too() {
    // `call_fn_result` runs in batches with collections between them, like `run`
    let mut vm = Vm::compile(
        "fn churn() -> int {\n  let i = 0;\n  while i < 200000 { let t = [i, i, i, i, i, i, i, i, i, i, i, i]; i += 1; }\n  i\n}",
        |_| {},
    )
    .unwrap();
    vm.run().unwrap();
    vm.set_op_budget(100_000_000);
    vm.set_mem_budget(4 * MB);
    vm.call_fn_result("churn").unwrap();
}

#[test]
fn dead_strings_leave_the_intern_table() {
    // every intermediate string used to stay in memory through the intern table's own `Arc`
    let mut vm = Vm::compile(
        "let s = \"\";\nlet i = 0;\nwhile i < 2000 { s = s + \"abcdefgh\"; i += 1; }",
        |_| {},
    )
    .unwrap();
    vm.run().unwrap();
    // the 2000 intermediates total ~16 MB; only the last (16 KB) is live
    let live = vm.mem_settle();
    assert!(live < MB, "{live}");
}

// ----- call depth -----

#[test]
fn deep_recursion_is_its_own_error() {
    let mut vm = Vm::compile(
        "fn down(n: int) -> int { down(n + 1) + 1 }\nfn go() -> int { down(0) }",
        |_| {},
    )
    .unwrap();
    vm.run().unwrap();
    vm.set_op_budget(100_000_000);
    vm.set_max_depth(500);
    let err = vm.call_fn_result("go").unwrap_err().to_string();
    assert!(err.contains("recursion is too deep"), "{err}");
    assert!(!err.contains("loop that never ends"), "{err}");
}

#[test]
fn default_depth_limit_stops_endless_recursion_before_the_op_budget() {
    let mut vm = Vm::compile("fn f() -> int { f() + 1 }\nlet x = f();", |_| {}).unwrap();
    vm.set_op_budget(u64::MAX);
    let err = vm.run().unwrap_err().to_string();
    assert!(err.contains("more than 10000 calls"), "{err}");
}

#[test]
fn recursion_inside_the_limit_still_works() {
    let mut vm = Vm::compile(
        "fn sum(n: int) -> int { if n == 0 { 0 } else { n + sum(n - 1) } }\nlet x = sum(5000);",
        |_| {},
    )
    .unwrap();
    vm.set_op_budget(10_000_000);
    vm.run().unwrap();
    assert_eq!(vm.depth(), 1);
}

#[test]
fn a_faulting_probe_leaves_the_depth_unchanged() {
    // hosts probe a live session with injected calls (`resolve_for_scene`); a fault in the probe
    // must unwind its frames inside the Vm, so the host needs no heap snapshot to repair the thread
    let mut vm = Vm::compile(
        "pact Draw { fn draw(self) -> int; }
         struct Spin { n: int }
         impl Draw for Spin { fn draw(self) -> int { while true { } self.n } }
         struct Deep { n: int }
         impl Draw for Deep { fn draw(self) -> int { Deep { n = self.n + 1 }.draw() } }
         let s = Spin { n = 1 };
         let d = Deep { n = 0 };",
        |_| {},
    )
    .unwrap();
    vm.run().unwrap();
    let depth = vm.depth();
    vm.set_op_budget(10_000);
    let _ = vm.resolve_for_scene("s", "draw");
    assert_eq!(vm.depth(), depth);
    vm.set_op_budget(10_000_000);
    vm.set_max_depth(100);
    let _ = vm.resolve_for_scene("d", "draw");
    assert_eq!(vm.depth(), depth);
    // and the session still answers
    assert!(vm.resolve_name("s").is_some());
}

// a host that asks only "does this value draw itself?" gets the drawing or
// nothing, and the value's text is not written; `resolve_for_scene` still
// answers the text where the value does not draw. A packed list snapshots
// to the same `Inspect` as a boxed one.
#[test]
fn resolve_draw_answers_a_drawing_or_nothing() {
    use vm::{Inspect, SceneResult};
    let mut vm = Vm::compile(
        "pact Draw { fn draw(self) -> int; }
         struct Dot { n: int }
         impl Draw for Dot { fn draw(self) -> int { self.n + 1 } }
         struct Plain { n: int }
         let d = Dot { n = 4 };
         let p = Plain { n = 4 };
         let xs = [1, 2, 3];
         let fs = [0.5, 1.5];",
        |_| {},
    )
    .unwrap();
    vm.run().unwrap();
    assert_eq!(vm.resolve_draw("d", "draw"), Some(Inspect::Int(5)));
    assert_eq!(vm.resolve_draw("p", "draw"), None);
    assert_eq!(vm.resolve_draw("xs", "draw"), None);
    assert_eq!(vm.resolve_draw("nope", "draw"), None);
    assert!(matches!(vm.resolve_for_scene("d", "draw"), Some(SceneResult::Drawn(Inspect::Int(5)))));
    assert!(matches!(vm.resolve_for_scene("xs", "draw"), Some(SceneResult::Fallback(t)) if t == "[1, 2, 3]"));
    assert_eq!(
        vm.local_inspect("xs"),
        Some(Inspect::Array(vec![Inspect::Int(1), Inspect::Int(2), Inspect::Int(3)]))
    );
    assert_eq!(vm.local_inspect("fs"), Some(Inspect::Array(vec![Inspect::Float(0.5), Inspect::Float(1.5)])));
}

#[test]
fn runtime_error_captures_multi_frame_backtrace() {
    let src = "\
fn leaf(n: int) -> int {
    if n > 0 { return 1 + leaf(n - 1); }
    10 ~/ 0
}
fn mid(n: int) -> int {
    if n > 0 { return 1 + mid(n - 1); }
    leaf(0)
}
fn outer(n: int) -> int {
    if n > 0 { return 1 + outer(n - 1); }
    mid(0)
}
outer(0);
";
    let mut vm = Vm::compile(src, |_| {}).unwrap();
    let err = vm.run().unwrap_err();
    let loc = err
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("fault should be LocatedRtErr");
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    let names: Vec<Option<&str>> = loc
        .backtrace
        .iter()
        .map(|f| f.function.as_deref())
        .collect();
    assert_eq!(
        names,
        vec![Some("leaf"), Some("mid"), Some("outer"), Some("<entry>")],
        "unexpected backtrace frames: {:?}",
        loc.backtrace
    );
    // Innermost frame points at line 3 (`10 ~/ 0`), callers point at their call lines.
    assert_eq!(loc.backtrace[0].line, 3);
    assert_eq!(loc.backtrace[1].line, 7);
    assert_eq!(loc.backtrace[2].line, 11);
    assert_eq!(loc.backtrace[3].line, 13);
    let help = loc
        .backtrace_text
        .as_deref()
        .expect("multi-frame fault should format backtrace_text");
    assert!(help.contains("stack backtrace:"), "{help}");
    assert!(help.contains("0: leaf"), "{help}");
    assert!(help.contains("1: mid"), "{help}");
    assert!(help.contains("2: outer"), "{help}");
    assert!(help.contains("3: <entry>"), "{help}");
}

#[test]
fn recursion_too_deep_preserves_located_backtrace() {
    let src = "\
fn dive(n: int) -> int {
    1 + dive(n + 1)
}
dive(0);
";
    let mut vm = Vm::compile(src, |_| {}).unwrap();
    vm.set_max_depth(8);
    vm.set_op_budget(100_000);
    let err = vm.run().unwrap_err();
    let loc = err
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("RecursionTooDeep should preserve LocatedRtErr");
    assert!(matches!(loc.kind, vm::RtErr::RecursionTooDeep { depth: 8 }));
    assert_eq!(loc.backtrace.len(), 8);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("dive"));
    assert_eq!(loc.backtrace.last().unwrap().function.as_deref(), Some("<entry>"));
    assert!(loc.backtrace_text.is_some());
}

#[test]
fn single_frame_fault_omits_backtrace_help() {
    let mut vm = Vm::compile("let x = 1 ~/ 0;", |_| {}).unwrap();
    let err = vm.run().unwrap_err();
    let loc = err
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("fault should be LocatedRtErr");
    assert_eq!(loc.backtrace.len(), 1);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("<entry>"));
    assert!(loc.backtrace_text.is_none());
}

fn compile_and_fault(src: &str, mem_budget: Option<usize>) -> (vm::Error, usize) {
    let (program, sources) = Vm::compile_parts(&[("repro.lina", src)], |_| {}).expect("compile");
    let plans = program.bulk_plans.len();
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, |_| {});
    if let Some(b) = mem_budget {
        vm.set_mem_budget(b);
    }
    let err = vm.run().expect_err("expected runtime fault");
    (err, plans)
}

#[test]
fn bulk_eval_toplevel_helper_preserves_backtrace_and_json_contract() {
    // Exact shape of repro-w5-toplevel-helper-backtrace.lina:
    // BulkEval at BodyId::ZERO inlining `inv(x)` must preserve `inv` frame,
    // exact `10 div x` span, R0101 code, and `lina.num.div` spec_ref without
    // replaying iterator effects.
    let bulk_src = "\
let iter_calls = 0;
fn mk_end() -> int { iter_calls += 1; 4 }
fn inv(x: int) -> int {
    10 div x
}
let out = for i in 0..mk_end() collect inv(i);
";
    let (program, sources) =
        Vm::compile_parts(&[("repro.lina", bulk_src)], |_| {}).expect("compile");
    assert!(
        program.bulk_plans.len() >= 1,
        "expected BulkEval plan for top-level helper for..collect"
    );
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, |_| {});
    let err = vm.run().expect_err("expected DivByZero");
    // Iterator side effect must execute exactly once (no replay on fault).
    assert_eq!(vm.resolve_name("iter_calls"), Some(vm::Captured::Int(1)));

    let loc = err
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("fault should be LocatedRtErr");
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    let frames: Vec<(Option<&str>, usize, usize)> = loc
        .backtrace
        .iter()
        .map(|f| (f.function.as_deref(), f.line, f.col))
        .collect();
    assert_eq!(
        frames,
        vec![(Some("inv"), 4, 5), (Some("<entry>"), 6, 40)],
        "unexpected BulkEval backtrace frames: {:?}",
        loc.backtrace
    );
    let diag = loc.to_agent_diagnostic();
    assert_eq!(diag.code, "R0101");
    assert_eq!(diag.spec_ref.as_deref(), Some("lina.num.div"));
    let span = diag.span.as_ref().expect("span");
    assert_eq!((span.line, span.col, span.end_line, span.end_col), (4, 5, 4, 13));
    assert!(diag.rationale.contains("stack backtrace:"), "{}", diag.rationale);
    assert!(diag.rationale.contains("0: inv (repro.lina:4:5)"), "{}", diag.rationale);
    assert!(
        diag.rationale.contains("1: <entry> (repro.lina:6:40)"),
        "{}",
        diag.rationale
    );

    // Compare against explicit scalar loop: same code, spec_ref, fault span, and frame names.
    let scalar_src = "\
let iter_calls = 0;
fn mk_end() -> int { iter_calls += 1; 4 }
fn inv(x: int) -> int {
    10 div x
}
let acc = 0;
for i in 0..mk_end() { acc += inv(i); }
";
    let (serr, _) = compile_and_fault(scalar_src, None);
    let sloc = serr.downcast_ref::<vm::LocatedRtErr>().unwrap();
    let sdiag = sloc.to_agent_diagnostic();
    assert_eq!(diag.code, sdiag.code);
    assert_eq!(diag.spec_ref, sdiag.spec_ref);
    assert_eq!(diag.span, sdiag.span);
    assert_eq!(loc.backtrace[0], sloc.backtrace[0]);
    assert_eq!(loc.backtrace[1].function, sloc.backtrace[1].function);
}

#[test]
fn bulk_eval_nested_and_array_fast_path_helper_backtraces() {
    // Nested helper chain inside a non-entry function: inv -> wrap -> run -> <entry>.
    let nested_src = "\
fn inv(x: int) -> int {
    10 div x
}
fn wrap(x: int) -> int {
    inv(x)
}
fn run() -> [int] {
    for i in 0..4 collect wrap(i)
}
let ys = run();
";
    let (err, plans) = compile_and_fault(nested_src, None);
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    let frames: Vec<(Option<&str>, usize)> = loc
        .backtrace
        .iter()
        .map(|f| (f.function.as_deref(), f.line))
        .collect();
    assert_eq!(
        frames,
        vec![
            (Some("inv"), 2),
            (Some("wrap"), 5),
            (Some("run"), 8),
            (Some("<entry>"), 10),
        ]
    );

    // Array-backed `for x in xs collect inv(x)` exercises `try_fast_int_slice_op`.
    let array_fast_src = "\
fn inv(x: int) -> int {
    10 div x
}
let xs = [2, 1, 0, 4];
let ys = for x in xs collect inv(x);
";
    let (err, plans) = compile_and_fault(array_fast_src, None);
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    let frames: Vec<(Option<&str>, usize)> = loc
        .backtrace
        .iter()
        .map(|f| (f.function.as_deref(), f.line))
        .collect();
    assert_eq!(frames, vec![(Some("inv"), 2), (Some("<entry>"), 5)]);

    // Two distinct call sites report the second (actually faulting) call site.
    let two_sites_src = "\
fn inv(x: int) -> int {
    10 div x
}
let ok = for i in 1..4 collect inv(i);
let bad = for i in 0..4 collect inv(i);
";
    let (err, plans) = compile_and_fault(two_sites_src, None);
    assert!(plans >= 2);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    let frames: Vec<(Option<&str>, usize)> = loc
        .backtrace
        .iter()
        .map(|f| (f.function.as_deref(), f.line))
        .collect();
    assert_eq!(frames, vec![(Some("inv"), 2), (Some("<entry>"), 5)]);
}

#[test]
fn bulk_eval_never_emits_misleading_synthetic_frames_and_keeps_first_fault_order() {
    // 1. Caller fault before helper call in same expression must NOT blame `inv`.
    let caller_first = "\
fn inv(x: int) -> int { 10 div x }
let ys = for i in 0..4 collect (10 div i) + inv(i + 1);
";
    let (err, plans) = compile_and_fault(caller_first, None);
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    assert_eq!(loc.backtrace.len(), 1);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("<entry>"));
    assert_eq!(loc.backtrace[0].line, 2);
    assert!(loc.backtrace_text.is_none());

    // 2. Faulting argument expression before entering `safe` must NOT blame `safe`.
    let arg_fault = "\
fn safe(x: int) -> int { x + 1 }
let ys = for i in 0..4 collect safe(10 div i);
";
    let (err, plans) = compile_and_fault(arg_fault, None);
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    assert_eq!(loc.backtrace.len(), 1);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("<entry>"));
    assert!(loc.backtrace_text.is_none());

    // 3. Untaken helper branch must NOT blame `inv` when taken branch faults in caller.
    let branch_caller = "\
fn inv(x: int) -> int { 10 div x }
let ys = for i in 0..4 collect if i == 0 { 10 div i } else { inv(i) };
";
    let (err, plans) = compile_and_fault(branch_caller, None);
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert_eq!(loc.backtrace.len(), 1);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("<entry>"));
    assert!(loc.backtrace_text.is_none());

    // 4. Inclusive range `end + 1` overflow happens before any lane runs -> NOT in `inv`.
    let range_overflow = "\
fn inv(x: int) -> int { 10 div x }
let ys = for i in 5..=9223372036854775807 collect inv(i);
";
    let (err, plans) = compile_and_fault(range_overflow, Some(1 << 20));
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::IntegerOverflow));
    assert_eq!(loc.backtrace.len(), 1);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("<entry>"));
    assert!(loc.backtrace_text.is_none());

    // 5. Tight memory budget + non-faulting helper -> TooLarge in `<entry>`, NOT in `inv`.
    let too_large = "\
fn inv(x: int) -> int { 10 div x }
let ys = for i in 0..1048576 collect inv(1);
";
    let (err, plans) = compile_and_fault(too_large, Some(1 << 20));
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::TooLarge { .. }));
    assert_eq!(loc.backtrace.len(), 1);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("<entry>"));
    assert!(loc.backtrace_text.is_none());

    // 6. Tight memory budget + early-lane helper fault -> first-fault DivByZero wins
    //    over TooLarge AND preserves `inv` backtrace.
    let fault_before_oom = "\
fn inv(x: int) -> int {
    10 div x
}
let ys = for i in 0..1048576 collect inv(i);
";
    let (err, plans) = compile_and_fault(fault_before_oom, Some(1 << 20));
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    let frames: Vec<(Option<&str>, usize)> = loc
        .backtrace
        .iter()
        .map(|f| (f.function.as_deref(), f.line))
        .collect();
    assert_eq!(frames, vec![(Some("inv"), 2), (Some("<entry>"), 4)]);

    // 7. Helper overflow / invalid shift / direct bulk index-out-of-bounds.
    let shift_helper = "\
fn shl_bad(x: int) -> int {
    1 << x
}
let ys = for i in 62..65 collect shl_bad(i);
";
    let (err, plans) = compile_and_fault(shift_helper, None);
    assert!(plans >= 1);
    let loc = err.downcast_ref::<vm::LocatedRtErr>().unwrap();
    assert!(matches!(loc.kind, vm::RtErr::InvalidShift));
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("shl_bad"));
    assert_eq!(loc.backtrace[0].line, 2);
    assert_eq!(loc.backtrace[1].function.as_deref(), Some("<entry>"));
    assert_eq!(loc.backtrace[1].line, 4);
}
