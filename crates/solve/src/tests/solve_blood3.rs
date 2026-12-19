//! Tests for Blood #3 refinement types, Rattle/AnTT `@never_panics`/`@total`
//! contract ladder (opaque callee bodies), and microsecond octagon proofs.

use crate::Octagon;
use shared::CheckedOp;

// --- Octagon / difference-logic prover unit tests ---

// r[verify lina.blood3.octagon]
#[test]
fn octagon_proves_bounds_and_loop_index_safety() {
    let mut oct = Octagon::new();
    let i = oct.var("i").unwrap();
    let n = oct.var("n").unwrap();
    oct.assume_ge(n, 0);
    oct.assume_ge(i, 0);
    oct.assume_diff_le(i, n, -1); // i < n
    oct.close();

    assert!(!oct.is_unsat());
    assert!(oct.proves_in_bounds(i, n));
    assert_eq!(
        Octagon::checked(oct.proves_in_bounds(i, n)),
        CheckedOp::Proved
    );
}

// r[verify lina.blood3.octagon]
#[test]
fn octagon_unproved_index_stays_checked() {
    let mut oct = Octagon::new();
    let i = oct.var("i").unwrap();
    let n = oct.var("n").unwrap();
    oct.assume_ge(i, 0);
    oct.assume_diff_le(i, n, 0); // i <= n (off-by-one counterexample: i == n)
    oct.close();

    assert!(!oct.proves_in_bounds(i, n));
    assert_eq!(
        Octagon::checked(oct.proves_in_bounds(i, n)),
        CheckedOp::Checked
    );
}

// r[verify lina.blood3.octagon]
#[test]
fn octagon_proves_non_zero_and_overflow_safety() {
    let mut oct = Octagon::new();
    let port = oct.var("port").unwrap();
    oct.assume_bound(port, 1, 65_535);
    let step = oct.var("step").unwrap();
    oct.assume_bound(step, 0, 1024);
    oct.close();

    assert!(oct.proves_non_zero(port));
    assert!(oct.proves_add_safe(oct.interval(port), oct.interval(step)));
    assert!(oct.proves_sub_safe(oct.interval(port), oct.interval(step)));
    assert!(oct.proves_mul_safe(oct.interval(port), oct.interval(step)));

    let big = oct.var("big").unwrap();
    oct.assume_bound(big, 0, i64::MAX);
    oct.close();
    assert!(!oct.proves_add_safe(oct.interval(big), (Some(1), Some(1))));
}

// r[verify lina.blood3.octagon]
#[test]
fn octagon_detects_unsat_and_respects_max_vars() {
    let mut unsat = Octagon::new();
    let x = unsat.var("x").unwrap();
    unsat.assume_bound(x, 10, 5);
    unsat.close();
    assert!(unsat.is_unsat());

    let mut capped = Octagon::new();
    for k in 0..crate::octagon::MAX_VARS {
        assert!(capped.var(&format!("v{k}")).is_some());
    }
    assert!(capped.var("overflow_var").is_none());
}

// --- Type-level `where` refinements ---

// r[verify lina.blood3.refinements]
test_success!(
    type_alias_where_chained_range,
    "type Port = int where 1 <= it <= 65535;
     fn listen(p: Port) -> int { p }
     listen(443);"
);

// r[verify lina.blood3.refinements]
test_success!(
    param_and_field_where_refinements,
    "struct Packet { port: int where 1 <= it <= 65535, size: int where it >= 0 }
     fn clamp_port(p: int where 1 <= it <= 65535) -> int { p }
     clamp_port(80);"
);

// r[verify lina.blood3.refinements]
test_fail!(
    param_where_refinement_rejects_bad_literal,
    "fn clamp_port(p: int where 1 <= it <= 65535) -> int { p }
     clamp_port(0);"
);

// r[verify lina.blood3.refinements]
test_success!(
    type_alias_non_empty_len_predicate,
    "type NonEmpty<T> = [T] where it.len > 0;"
);

// --- Rattle/AnTT contract ladder (`@never_panics`, `@total`, opaque callees) ---

// r[verify lina.contracts.ladder]
test_success!(
    never_panics_calls_never_panics_callee,
    "fn leaf(x: int) -> int @never_panics { x + 1 }
     fn caller(x: int) -> int @never_panics { leaf(x) }
     caller(4);"
);

// r[verify lina.contracts.ladder]
test_fail!(
    never_panics_rejects_unmarked_callee_opaque,
    "fn leaf(x: int) -> int { x + 1 }
     fn caller(x: int) -> int @never_panics { leaf(x) }"
);

// r[verify lina.contracts.ladder]
test_fail!(
    never_panics_rejects_unwrap,
    "fn bad(x: int?) -> int @never_panics { x! }"
);

// r[verify lina.contracts.ladder]
test_success!(
    total_accepts_bounded_for_and_total_callee,
    "fn step(x: int) -> int @total { x + 1 }
     fn sum_n(n: int) -> int @total {
         let acc = 0;
         for i in 0..n { acc = step(acc); }
         acc
     }
     sum_n(5);"
);

// r[verify lina.contracts.ladder]
test_fail!(
    total_rejects_recursion,
    "fn spin(n: int) -> int @total { spin(n) }"
);

// r[verify lina.contracts.ladder]
test_fail!(
    total_rejects_unbounded_loop,
    "fn forever() -> int @total { loop {} }"
);

// r[verify lina.contracts.ladder]
test_fail!(
    total_rejects_while_loop,
    "fn wait(n: int) -> int @total { while n > 0 { n = n - 1; } n }"
);
