//! The entry frame's names are the program's top-level bindings. A loop's
//! binding, the hidden index a `for` over a list walks with (`$fidx`), a
//! block's `let` and a match arm's binding are locals of the entry body, but
//! each belongs to the construct that declares it. A host that reads the top
//! level by name, or lists it (a page's env, `#m.name` in prose), must not see
//! them: the hillbillies ledger page once showed `i: 95` and `k: "tv"` as page
//! values, left over from its `for … collect` checks.

use vm::Captured::*;
use vm::{DebugEvent, Vm};

/// The names the entry frame lists, sorted.
fn entry_names(vm: &mut Vm) -> Vec<String> {
    let mut names: Vec<String> = vm
        .frames()
        .into_iter()
        .next()
        .map(|f| f.locals.into_iter().map(|(name, _)| name).collect())
        .unwrap_or_default();
    names.sort();
    names
}

#[track_caller]
fn assert_unbound(vm: &mut Vm, names: &[&str]) {
    for name in names {
        assert_eq!(
            vm.resolve_name(name),
            None,
            "`{name}` leaked into the top level"
        );
        assert!(
            vm.local_inspect(name).is_none(),
            "`{name}` leaked into the top level"
        );
    }
}

// r[verify lina.inspect.scoped]
#[test]
fn a_collect_loop_leaves_no_top_level_name() {
    let mut vm = Vm::execute(
        "let xs = for j in 3 collect j * 2;
         let words = for k in [\"a\", \"tv\"] collect k;",
        |_| {},
    )
    .expect("compiled and ran");
    assert_eq!(vm.resolve_name("xs"), Some(array!(Int(0), Int(2), Int(4))));
    assert_eq!(
        vm.resolve_name("words"),
        Some(array!(str!("a"), str!("tv")))
    );
    assert_unbound(&mut vm, &["j", "k", "$fidx"]);
    assert_eq!(entry_names(&mut vm), ["words", "xs"]);
}

// r[verify lina.inspect.scoped]
#[test]
fn loop_statements_and_their_bodies_leave_no_top_level_name() {
    let mut vm = Vm::execute(
        "let total = 0;
         for i in 4 { let sq = i * i; total += sq; }
         for w in [10, 20] { total += w; }
         let n = 0;
         while n < 3 { let step = 1; n += step; }
         let grid = for r in 2 collect for c in 3 collect r * 3 + c;",
        |_| {},
    )
    .expect("compiled and ran");
    assert_eq!(vm.resolve_name("total"), Some(Int(44)));
    assert_eq!(vm.resolve_name("n"), Some(Int(3)));
    assert_eq!(
        vm.resolve_name("grid"),
        Some(array!(
            array!(Int(0), Int(1), Int(2)),
            array!(Int(3), Int(4), Int(5))
        ))
    );
    assert_unbound(&mut vm, &["i", "sq", "w", "step", "r", "c", "$fidx"]);
    assert_eq!(entry_names(&mut vm), ["grid", "n", "total"]);
}

// r[verify lina.inspect.scoped]
#[test]
fn block_and_match_arm_locals_leave_no_top_level_name() {
    let mut vm = Vm::execute(
        "let v = { let t = 4; t * 2 };
         let w = match v { 7 => 0, m => m + 1 };
         let s = if v > 1 { let inner = 3; inner } else { 0 };",
        |_| {},
    )
    .expect("compiled and ran");
    assert_eq!(vm.resolve_name("v"), Some(Int(8)));
    assert_eq!(vm.resolve_name("w"), Some(Int(9)));
    assert_eq!(vm.resolve_name("s"), Some(Int(3)));
    assert_unbound(&mut vm, &["t", "m", "inner"]);
    assert_eq!(entry_names(&mut vm), ["s", "v", "w"]);
}

// r[verify lina.inspect.scoped]
// The other forms that bind per pass or per branch: a comprehension (a
// `for … collect` underneath), a walk over a dict's entries, a `while let`
// and an `if let`. A top-level destructuring `let` is still top level.
#[test]
fn comprehensions_and_bound_conditions_leave_no_top_level_name() {
    // `while let` unwraps an optional itself: `v` binds the int while
    // `queue` is not null
    let mut vm = Vm::execute(
        "let ys = [x * 2 for x in [1, 2, 3] if x > 1];
         let d = { a : 1, b : 2 };
         let vals = 0;
         for (key, val) in d { vals += val; }
         let queue: int? = 3;
         let drained = 0;
         while let v = queue { drained += v; queue = if v > 1 { v - 1 } else { null }; }
         let pair = (4, 5);
         let sum = if let (a, b) = pair { a + b } else { 0 };
         let (left, right) = pair;",
        |_| {},
    )
    .expect("compiled and ran");
    assert_eq!(vm.resolve_name("ys"), Some(array!(Int(4), Int(6))));
    assert_eq!(vm.resolve_name("vals"), Some(Int(3)));
    assert_eq!(vm.resolve_name("drained"), Some(Int(6)));
    assert_eq!(vm.resolve_name("sum"), Some(Int(9)));
    assert_eq!(vm.resolve_name("left"), Some(Int(4)));
    assert_eq!(vm.resolve_name("right"), Some(Int(5)));
    assert_unbound(&mut vm, &["x", "key", "val", "v", "a", "b", "$fidx"]);
    assert_eq!(
        entry_names(&mut vm),
        [
            "d", "drained", "left", "pair", "queue", "right", "sum", "vals", "ys"
        ]
    );
}

// r[verify lina.inspect.by-name]
// A loop variable that reuses a top-level `let`'s name leaves the `let` as the
// name's binding.
#[test]
fn a_top_level_let_keeps_its_name_past_a_loop_that_reuses_it() {
    let mut vm = Vm::execute(
        "let i = 10;
         let ys = for i in 2 collect i;",
        |_| {},
    )
    .expect("compiled and ran");
    assert_eq!(vm.resolve_name("i"), Some(Int(10)));
    assert_eq!(entry_names(&mut vm), ["i", "ys"]);
}

// r[verify lina.inspect.scoped]
// A fn called from inside a top-level loop cannot name the loop's variable,
// so its frame does not list it among the globals it sees.
#[test]
fn a_callee_frame_does_not_see_the_callers_loop_variable() {
    let mut vm = Vm::compile(
        "fn bump(x: int) -> int { x + 1 }
         let ys = for j in 2 collect bump(j);",
        |_| {},
    )
    .expect("compiled");
    let mut in_callee = false;
    loop {
        let (done, _) = vm.debug_step_events().expect("step should not fault");
        let frames = vm.frames();
        if frames.len() > 1 {
            in_callee = true;
            let top = frames.last().unwrap();
            let names: Vec<&str> = top.locals.iter().map(|(n, _)| n.as_str()).collect();
            assert!(names.contains(&"x"), "the callee's own local: {names:?}");
            assert!(
                !names.iter().any(|n| *n == "j" || n.starts_with('$')),
                "the callee sees the caller's loop: {names:?}"
            );
        }
        if done {
            break;
        }
    }
    assert!(in_callee, "the loop never called `bump`");
}

// r[verify lina.inspect.scoped-debug]
// The step debugger shows the locals of the code it stands in: compiled for
// it, the entry frame still lists a top-level loop's binding while the loop
// runs. A local the compiler made (`$fidx`) never shows.
#[test]
fn a_step_debugger_still_shows_the_loop_variable() {
    let mut vm =
        Vm::compile_debug("let xs = for k in [5, 6] collect k + 1;", |_| {}).expect("compiled");
    let mut saw = Vec::new();
    loop {
        let (done, events) = vm.debug_step_events().expect("step should not fault");
        for e in events {
            if let DebugEvent::LocalChanged { name, value, .. } = e {
                assert!(
                    !name.starts_with('$'),
                    "a compiler-made local showed: {name}"
                );
                if name == "k" {
                    saw.push(value);
                }
            }
        }
        if done {
            break;
        }
    }
    assert!(saw.contains(&Int(5)), "never saw k = 5: {saw:?}");
    assert!(saw.contains(&Int(6)), "never saw k = 6: {saw:?}");
}

/// `yield_frame`-style native: latches the cooperative pause.
fn tick<'gc>(ctx: vm::Ctx<'gc>) {
    ctx.state().paused.set(true);
}

fn frames_to_end(vm: &mut Vm) -> usize {
    let mut pauses = 0;
    loop {
        vm.set_op_budget(100_000);
        if vm.run_frame().expect("frame should not fault") {
            return pauses;
        }
        pauses += 1;
        assert!(pauses < 100, "the loop never ends");
    }
}

// r[verify lina.inspect.scoped-carry]
// A live edit carries a paused top-level loop's state by name (`Vm::rebind`):
// the loop resumes where it stood, not from its first pass. The loop's binding
// and its index are out of the top-level bindings, so rebind must still find
// them.
#[test]
fn a_paused_top_level_loop_resumes_in_place_after_an_edit() {
    let old_src = "let total = 0;
         for v in [1, 2, 3, 4, 5] { total += v; tick(); }";
    let new_src = "let added = 7;
         let total = 0;
         for v in [1, 2, 3, 4, 5] { total += v; tick(); }";
    let mut old = Vm::compile(old_src, |api| api.add_named("tick", tick)).expect("compiled");
    for _ in 0..3 {
        old.set_op_budget(100_000);
        assert!(!old.run_frame().expect("frame should not fault"));
    }
    // paused after the third pass: v = 3, total = 1 + 2 + 3
    assert_eq!(old.resolve_name("total"), Some(Int(6)));
    let snap = old.snapshot().expect("snapshot");
    let mut new = Vm::compile(new_src, |api| api.add_named("tick", tick)).expect("compiled");
    new.set_op_budget(100_000);
    assert!(!new.run_frame().expect("frame should not fault"));
    let carried = new.rebind(&mut old, &snap).expect("rebind");
    assert!(carried.carried > 0, "{carried:?}");
    // two passes left (v = 4, 5), each pausing once; a loop that restarted
    // would pause four more times and end at 6 + 15 = 21
    assert_eq!(frames_to_end(&mut new), 2);
    assert_eq!(new.resolve_name("total"), Some(Int(15)));
    assert_eq!(new.resolve_name("added"), Some(Int(7)));
}

// r[verify lina.inspect.scoped-debug]
// Debug-compiled `for ... collect` loops (array, range, inclusive range, block
// body, list comprehension, and inside a function) bypass opaque `BulkEval` so
// loop and block locals appear in exact iteration order before the collected
// binding updates, while `$`-prefixed compiler locals stay hidden.
#[test]
fn compile_debug_preserves_for_collect_visibility_and_event_order() {
    let mut vm = Vm::compile_debug(
        "let a = for k in [5, 6] collect k + 1;
         let b = for i in 0..3 { let t = i * 2; collect t + 1; };
         let c = for r in 1..=2 collect r * 10;
         let d = [m + 100 for m in [1, 2]];",
        |_| {},
    )
    .expect("compiled");

    let mut events = Vec::new();
    loop {
        let (done, step_events) = vm.debug_step_events().expect("step should not fault");
        for e in step_events {
            if let DebugEvent::LocalChanged { name, value, .. } = e {
                assert!(
                    !name.starts_with('$'),
                    "compiler-made local leaked into debug events: {name}"
                );
                events.push((name, value));
            }
        }
        if done {
            break;
        }
    }

    let pos_of = |needle: (&str, vm::Captured)| {
        events
            .iter()
            .position(|e| e.0 == needle.0 && e.1 == needle.1)
            .unwrap_or_else(|| panic!("missing event {:?} in {:?}", needle, events))
    };

    // `k` steps 5 -> 6 before `a` binds to [6, 7].
    let k5 = pos_of(("k", Int(5)));
    let k6 = pos_of(("k", Int(6)));
    let a_done = pos_of(("a", array!(Int(6), Int(7))));
    assert!(k5 < k6 && k6 < a_done, "bad order for a: {events:?}");

    // Block-body collect steps i -> t -> i -> t -> i -> t before `b` binds.
    let i0 = pos_of(("i", Int(0)));
    let t0 = pos_of(("t", Int(0)));
    let i1 = pos_of(("i", Int(1)));
    let t2 = pos_of(("t", Int(2)));
    let i2 = pos_of(("i", Int(2)));
    let t4 = pos_of(("t", Int(4)));
    let b_done = pos_of(("b", array!(Int(1), Int(3), Int(5))));
    assert!(
        i0 < t0 && t0 < i1 && i1 < t2 && t2 < i2 && i2 < t4 && t4 < b_done,
        "bad order for b: {events:?}"
    );

    // Inclusive range steps r = 1 -> 2 before `c` binds.
    let r1 = pos_of(("r", Int(1)));
    let r2 = pos_of(("r", Int(2)));
    let c_done = pos_of(("c", array!(Int(10), Int(20))));
    assert!(r1 < r2 && r2 < c_done, "bad order for c: {events:?}");

    // List comprehension steps m = 1 -> 2 before `d` binds.
    let m1 = pos_of(("m", Int(1)));
    let m2 = pos_of(("m", Int(2)));
    let d_done = pos_of(("d", array!(Int(101), Int(102))));
    assert!(m1 < m2 && m2 < d_done, "bad order for d: {events:?}");
}

// r[verify lina.inspect.scoped]
// A top-level `for ... collect` calling a user helper keeps real callee frames
// and call/return event order in `Vm::compile`, and if a top-level `let` shares
// the loop variable's name, the callee sees the top-level `let`, never the
// loop's iteration variable.
#[test]
fn top_level_collect_helper_preserves_callee_event_order_and_shadowing() {
    let mut vm = Vm::compile(
        "fn bump(x: int) -> int { x + 1 }
         let j = 99;
         let ys = for j in 2 collect bump(j);",
        |_| {},
    )
    .expect("compiled");

    let mut trace = Vec::new();
    let mut saw_x = Vec::new();
    loop {
        let (done, events) = vm.debug_step_events().expect("step should not fault");
        for e in events {
            match e {
                DebugEvent::Called {
                    function_name: Some(name),
                    ..
                } if name == "bump" => trace.push("call:bump".to_string()),
                DebugEvent::Returned { base } if base > 0 => trace.push("ret:bump".to_string()),
                DebugEvent::LocalChanged {
                    base, name, value, ..
                } => {
                    assert!(
                        !name.starts_with('$'),
                        "compiler-made local leaked: {name}"
                    );
                    if base > 0 && name == "x" {
                        saw_x.push(value.clone());
                        trace.push(format!("x={value}"));
                    }
                    if base == 0 && name == "ys" && value == array!(Int(1), Int(2)) {
                        trace.push("ys=[1,2]".to_string());
                    }
                }
                _ => {}
            }
        }
        let frames = vm.frames();
        if frames.len() > 1 {
            let top = frames.last().unwrap();
            let j_val = top
                .locals
                .iter()
                .find(|(n, _)| n == "j")
                .map(|(_, v)| v.clone());
            assert_eq!(
                j_val,
                Some(Int(99)),
                "callee must see top-level j=99, not loop var: {:?}",
                top.locals
            );
        }
        if done {
            break;
        }
    }

    assert_eq!(saw_x, vec![Int(0), Int(1)]);
    assert_eq!(
        trace,
        vec![
            "call:bump",
            "x=0",
            "ret:bump",
            "call:bump",
            "x=1",
            "ret:bump",
            "ys=[1,2]",
        ]
    );
    assert_eq!(vm.resolve_name("j"), Some(Int(99)));
    assert_eq!(vm.resolve_name("ys"), Some(array!(Int(1), Int(2))));
    assert_eq!(entry_names(&mut vm), ["j", "ys"]);
}

// Alternating normal (`debug = false`) and step-debugger (`debug = true`)
// compiles — including `compile_files_kept` + `from_kept` — must stay isolated
// across inline checkpoints and body caches.
#[test]
fn debug_and_optimized_compiles_stay_isolated_and_match_faults() {
    let src = "fn bump(x: int) -> int { x + 1 }
               fn run() -> [int] { for j in 0..3 collect bump(j) }
               let xs = for k in [5, 6] collect k + 1;
               let ys = run();";

    // 1. Optimized kept compile: runs cleanly, hides `k` and `j`.
    let (mut opt1, kept_opt) =
        Vm::compile_files_kept(&[("<compile>", src)], |_| {}, None, false).expect("opt compile");
    opt1.run().expect("opt run");
    assert_eq!(opt1.resolve_name("xs"), Some(array!(Int(6), Int(7))));
    assert_eq!(
        opt1.resolve_name("ys"),
        Some(array!(Int(1), Int(2), Int(3)))
    );
    assert_unbound(&mut opt1, &["k", "j", "$fidx"]);

    // 2. Debug kept compile on the exact same source: sees `k` and `j` while stepping.
    let (_dbg1, kept_dbg) =
        Vm::compile_files_kept(&[("<compile>", src)], |_| {}, None, true).expect("dbg compile");
    let mut dbg_vm = Vm::from_kept(&kept_dbg, |_| {}).expect("from_kept dbg");
    let mut saw_k = Vec::new();
    let mut saw_j = Vec::new();
    loop {
        let (done, events) = dbg_vm.debug_step_events().expect("step should not fault");
        for e in events {
            if let DebugEvent::LocalChanged {
                base, name, value, ..
            } = e
            {
                assert!(!name.starts_with('$'), "compiler local leaked: {name}");
                if base == 0 && name == "k" {
                    saw_k.push(value);
                } else if base > 0 && name == "j" {
                    saw_j.push(value);
                }
            }
        }
        if done {
            break;
        }
    }
    assert_eq!(saw_k, vec![Int(5), Int(6)]);
    assert_eq!(saw_j, vec![Null, Int(0), Int(1), Int(2), Int(3)]);
    assert_eq!(dbg_vm.resolve_name("xs"), Some(array!(Int(6), Int(7))));
    assert_eq!(
        dbg_vm.resolve_name("ys"),
        Some(array!(Int(1), Int(2), Int(3)))
    );

    // 3. Another optimized VM from `kept_opt` still works cleanly with scoped locals hidden.
    let mut opt2 = Vm::from_kept(&kept_opt, |_| {}).expect("from_kept opt");
    opt2.run().expect("opt2 run");
    assert_unbound(&mut opt2, &["k", "j", "$fidx"]);

    // 4. Fault parity between optimized (`BulkEval`) and `compile_debug` (scalar).
    for (fault_src, budget, needle) in [
        (
            "let v = for i in 5..=9223372036854775807 collect i;",
            Some(1 << 20),
            "overflow",
        ),
        (
            "let v = for i in 0..1048576 collect (10 ÷ i);",
            Some(1 << 20),
            "zero",
        ),
        (
            "let xs = [1, 2]; let v = for i in 0..1048576 collect xs[i];",
            Some(1 << 20),
            "bounds",
        ),
        (
            "let v = for i in 62..65 collect 1 << i;",
            None,
            "shift",
        ),
        (
            "let v = for i in 0..1048576 collect i;",
            Some(1 << 20),
            "memory",
        ),
    ] {
        for debug in [false, true] {
            let mut vm = Vm::compile_files_opts(&[("<compile>", fault_src)], |_| {}, None, debug)
                .expect("compiled");
            if let Some(b) = budget {
                vm.set_mem_budget(b);
            }
            let err = vm
                .run()
                .expect_err(&format!("expected `{needle}` (debug={debug}) for `{fault_src}`"))
                .to_string()
                .to_lowercase();
            assert!(
                err.contains(needle) || (needle == "memory" && (err.contains("mb") || err.contains("bigger than"))),
                "debug={debug} expected `{needle}` for `{fault_src}`, got: {err}"
            );
        }
    }
}

// A top-level `for ... collect` calling a user helper with side-effecting
// iterator expressions must evaluate the iterator exactly once in BOTH
// `Vm::run()` (hot `BulkEval`) and `Vm::debug_step_events()` (cold scalar
// fallback), and preserve fault parity across both execution modes.
#[test]
fn top_level_collect_step_fallback_evaluates_iterator_once_and_matches_faults() {
    let src = "let calls = 0;
               fn bump(x: int) -> int { x + 1 }
               fn mk_start() -> int { calls += 1; 1 }
               fn mk_end() -> int { calls += 10; 4 }
               let ys = for j in mk_start()..mk_end() collect bump(j);";

    // Ordinary `Vm::run()` (hot BulkEval).
    let mut fast = Vm::compile(src, |_| {}).expect("compiled");
    fast.run().expect("run");
    assert_eq!(fast.resolve_name("calls"), Some(Int(11)));
    assert_eq!(
        fast.resolve_name("ys"),
        Some(array!(Int(2), Int(3), Int(4)))
    );
    assert_unbound(&mut fast, &["j", "$fidx"]);

    // Stepped `Vm::debug_step_events()` (cold scalar fallback).
    let mut stepped = Vm::compile(src, |_| {}).expect("compiled");
    let mut bump_calls = 0usize;
    loop {
        let (done, events) = stepped.debug_step_events().expect("step");
        for e in events {
            if let DebugEvent::Called {
                function_name: Some(name),
                ..
            } = e
                && name == "bump"
            {
                bump_calls += 1;
            }
        }
        if done {
            break;
        }
    }
    assert_eq!(bump_calls, 3);
    assert_eq!(stepped.resolve_name("calls"), Some(Int(11)));
    assert_eq!(
        stepped.resolve_name("ys"),
        Some(array!(Int(2), Int(3), Int(4)))
    );
    assert_unbound(&mut stepped, &["j", "$fidx"]);

    // Fault parity between hot `Vm::run()` and cold `Vm::debug_step()` on top-level helper loop.
    let fault_cases = [
        (
            "fn id(x: int) -> int { x }
             let ys = for i in 5..=9223372036854775807 collect id(i);",
            "overflow",
        ),
        (
            "fn inv(x: int) -> int { 10 ÷ x }
             let ys = for i in 0..3 collect inv(i);",
            "zero",
        ),
    ];
    for (fsrc, needle) in fault_cases {
        let mut r = Vm::compile(fsrc, |_| {}).expect("compiled");
        let r_err = r.run().unwrap_err().to_string().to_lowercase();
        assert!(r_err.contains(needle), "run expected `{needle}`, got {r_err}");

        let mut s = Vm::compile(fsrc, |_| {}).expect("compiled");
        let s_err = loop {
            match s.debug_step() {
                Ok(true) => panic!("stepped run unexpectedly succeeded for `{fsrc}`"),
                Ok(false) => continue,
                Err(e) => break e.to_string().to_lowercase(),
            }
        };
        assert!(
            s_err.contains(needle),
            "debug_step expected `{needle}`, got {s_err}"
        );
    }
}
