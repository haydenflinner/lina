//! Closures capture by reference, without std: a write to a captured local
//! reaches the one binding the body and its closures share.

use vm::{Captured, Captured::*, Vm};

test_vm!(
    // r[verify mimas.closure.capture-ref]
    make_withdraw_keeps_its_balance,
    "fn make_withdraw(balance: int) -> (int) -> int {
         |amount: int| { if amount > balance { return -1; } balance -= amount; balance }
     }
     let w = make_withdraw(100);
     let first = w(50);
     let second = w(70);
     let third = w(20);",
    "first" => Int(50),
    "second" => Int(-1),
    "third" => Int(30),
);

test_vm!(
    // r[verify mimas.closure.capture-shared]
    two_closures_share_a_counter,
    "fn f() -> int {
         let n = 0;
         let inc = || { n += 1; };
         let read = || n;
         inc(); inc(); inc();
         read() * 10 + n
     }",
    "f()" => Int(33),
);

test_vm!(
    // r[verify mimas.closure.capture-loop]
    // three closures made in `for i in 0..3`, each returning `i`, return 0, 1, 2
    a_for_variable_is_fresh_each_pass,
    "fn f() -> int {
         let a = || -1;
         let b = || -1;
         let c = || -1;
         for i in 0..3 {
             if i == 0 { a = || i; } else if i == 1 { b = || i; } else { c = || i; }
         }
         a() * 100 + b() * 10 + c()
     }",
    "f()" => Int(12),
);

test_vm!(
    // r[verify mimas.closure.capture-loop]
    // a counter declared before the loop is one cell: closures made in two
    // passes bump the same counter
    a_counter_outside_the_loop_is_one_cell,
    "fn f() -> int {
         let count = 0;
         let a = || {};
         let b = || {};
         for i in 0..2 {
             if i == 0 { a = || { count += 1; }; } else { b = || { count += 10; }; }
         }
         a(); b(); b();
         count
     }",
    "f()" => Int(21),
);

test_vm!(
    // r[verify mimas.closure.capture-ref]
    nested_closures_write_through,
    "fn f() -> int {
         let total = 0;
         let outer = |k: int| { let inner = || { total += k; }; inner(); inner(); };
         outer(5);
         outer(1);
         total
     }",
    "f()" => Int(12),
);

// the debugger's frame view shows a local in a capture cell as its value,
// not as the one-slot list that holds it
// r[verify mimas.closure.capture-cell]
#[test]
fn a_frame_shows_a_cell_local_as_its_value() {
    let mut vm = Vm::compile(
        "fn f() -> int {
             let n = 41;
             let inc = || { n += 1; };
             inc();
             n
         }
         let r = f();",
        |_| {},
    )
    .expect("source should compile");
    let mut seen: Vec<Captured> = Vec::new();
    loop {
        let (done, _) = vm.debug_step_events().expect("step should not fault");
        for frame in vm.frames() {
            for (name, v) in &frame.locals {
                if name == "n" {
                    seen.push(v.clone());
                }
            }
        }
        if done {
            break;
        }
    }
    assert!(seen.contains(&Int(42)), "{seen:?}");
    assert!(seen.iter().all(|v| !matches!(v, Array(_))), "{seen:?}");
}
