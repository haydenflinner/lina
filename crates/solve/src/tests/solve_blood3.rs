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

// --- Remainder / integer division octagon soundness (#758) ---

fn solved_trap_kinds(src: &str) -> Vec<shared::TrapKind> {
    let mut session = crate::tests::solve_test_utils::TestSession(crate::Solver::new());
    session.run(src, "octagon_rem.lina").expect("source solves");
    session.0.proved_traps().iter().map(|t| t.kind).collect()
}

// r[verify lina.blood3.octagon]
#[test]
fn octagon_proves_div_rem_safe_rules_out_min_neg1_and_zero() {
    let oct = Octagon::new();
    // Divisor strictly positive or <= -2: safe regardless of dividend.
    assert!(oct.proves_div_rem_safe(None, Some((Some(1), None))));
    assert!(oct.proves_div_rem_safe(None, Some((Some(2), Some(2)))));
    assert!(oct.proves_div_rem_safe(None, Some((None, Some(-2)))));
    assert!(oct.proves_div_rem_safe(None, Some((Some(i64::MIN), Some(i64::MIN)))));

    // Divisor may be 0: never safe.
    assert!(!oct.proves_div_rem_safe(Some((Some(0), Some(10))), Some((Some(0), Some(10)))));
    assert!(!oct.proves_div_rem_safe(Some((Some(1), Some(1))), Some((Some(-2), Some(2)))));
    assert!(!oct.proves_div_rem_safe(None, None));

    // Divisor may be -1 (non-zero, hi == -1): unsafe unless dividend > i64::MIN.
    assert!(!oct.proves_div_rem_safe(None, Some((Some(-1), Some(-1)))));
    assert!(!oct.proves_div_rem_safe(None, Some((None, Some(-1)))));
    assert!(!oct.proves_div_rem_safe(Some((Some(i64::MIN), Some(i64::MAX))), Some((Some(-1), Some(-1)))));
    assert!(!oct.proves_div_rem_safe(Some((None, Some(0))), Some((Some(-5), Some(-1)))));

    // Divisor may be -1, dividend provably > i64::MIN: safe.
    assert!(oct.proves_div_rem_safe(Some((Some(0), None)), Some((None, Some(-1)))));
    assert!(oct.proves_div_rem_safe(Some((Some(-100), Some(100))), Some((Some(-1), Some(-1)))));
    assert!(oct.proves_div_rem_safe(Some((Some(i64::MIN + 1), None)), Some((Some(-1), Some(-1)))));
}

// r[verify lina.blood3.octagon]
#[test]
fn octagon_forget_preserves_other_vars_and_clears_target() {
    let mut oct = Octagon::new();
    let x = oct.var("x").unwrap();
    let y = oct.var("y").unwrap();
    oct.assume_ge(x, 1);
    oct.assume_diff_le(x, y, 0); // x <= y => y >= 1 after closure
    oct.close();
    assert!(oct.proves_non_zero(x));
    assert!(oct.proves_non_zero(y));

    oct.forget(x);
    assert_eq!(oct.interval(x), (None, None));
    assert!(!oct.proves_non_zero(x));
    // Transitive lower bound y >= 1 survives projection of x.
    assert!(oct.proves_non_zero(y));
}

// r[verify lina.blood3.octagon]
#[test]
fn octagon_mod_and_div_reject_unbounded_neg1_and_prove_safe_refinements() {
    use shared::TrapKind::{DivByZero, ModByZero};

    // Unbounded LHS with divisor that can be -1 MUST NOT be proved.
    for src in [
        "fn f(x: int) -> int { x mod -1 }",
        "fn f(x: int, d: int where it < 0) -> int { x mod d }",
        "fn f(x: int, d: int where -5 <= it <= -1) -> int { x mod d }",
        "fn f(x: int, d: int where it == -1) -> int { x mod d }",
        "fn f(x: int, d: int) -> int { if d < 0 { x mod d } else { 0 } }",
        "fn f(x: int) -> int { x ~/ -1 }",
        "fn f(x: int, d: int where it < 0) -> int { x ~/ d }",
    ] {
        let traps = solved_trap_kinds(src);
        assert!(
            !traps.contains(&ModByZero) && !traps.contains(&DivByZero),
            "expected no div/mod proof for `{src}`, got {traps:?}"
        );
    }

    // Safe refinements: d > 0, d <= -2, or (x > i64::MIN && d < 0) MUST still prove.
    for (src, want) in [
        ("fn f(x: int, d: int where it > 0) -> int { x mod d }", ModByZero),
        ("fn f(x: int, d: int where it <= -2) -> int { x mod d }", ModByZero),
        ("fn f(x: int) -> int { x mod -2 }", ModByZero),
        ("fn f(x: int where it >= 0, d: int where it < 0) -> int { x mod d }", ModByZero),
        ("fn f(x: int where it >= -100) -> int { x mod -1 }", ModByZero),
        ("fn f(x: int, d: int where it > 0) -> int { x ~/ d }", DivByZero),
        ("fn f(x: int where it >= 0, d: int where it < 0) -> int { x ~/ d }", DivByZero),
    ] {
        let traps = solved_trap_kinds(src);
        assert!(
            traps.contains(&want),
            "expected `{want:?}` proof for `{src}`, got {traps:?}"
        );
    }
}

// r[verify lina.blood3.octagon]
#[test]
fn octagon_forgets_reassigned_shadowed_and_loop_mutated_vars() {
    use shared::TrapKind::ModByZero;

    for src in [
        "fn f(x: int) -> int { let d = 2; d = 0; x mod d }",
        "fn f(x: int) -> int { let a = 1; a = x; a mod -1 }",
        "fn f(x: int) -> int { let a = 1; let a = x; a mod -1 }",
        "fn f(flag: bool, x: int) -> int { let a = 1; if flag { a = x; } a mod -1 }",
        "fn f(x: int) -> int { let d = 2; { d = 0; } x mod d }",
        "fn f(x: int) -> int { let d = 2; let acc = 0; while d > 0 { d = d - 1; acc = acc + (x mod d); } acc }",
    ] {
        let traps = solved_trap_kinds(src);
        assert!(
            !traps.contains(&ModByZero),
            "expected no ModByZero proof after mutation in `{src}`, got {traps:?}"
        );
    }
}
