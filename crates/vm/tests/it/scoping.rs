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

// r[verify mimas.inspect.scoped]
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

// r[verify mimas.inspect.scoped]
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

// r[verify mimas.inspect.scoped]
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

// r[verify mimas.inspect.scoped]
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

// r[verify mimas.inspect.by-name]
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

// r[verify mimas.inspect.scoped]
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

// r[verify mimas.inspect.scoped-debug]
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

// r[verify mimas.inspect.scoped-carry]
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
