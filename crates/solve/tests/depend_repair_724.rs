//! Regression tests for #724 dependent elaboration repairs:
//! - Blocker #2: `inout` parameter mutations (`&x`, `&t`, `inout self`, transitive global `inout`,
//!   and loop pre-invalidation across `while`/`for`/`loop`)
//! - Blocker #3: closures capturing locals mutated after closure definition (via assignment or
//!   `inout`, straight-line, in loops, self-mutating closures, and nested closures)
//! - Preservation of static positives and real static negatives for unmutated bindings.

use parse::{Parser, lex::Lexer};
use solve::{BUILTIN_SRC, Result, Solver};

const TENSOR_STUB_PRELUDE: &str = r#"
struct Tensor {}
fn zeros(dims: [int]) -> Tensor { Tensor {} }
fn ones(dims: [int]) -> Tensor { Tensor {} }
impl Tensor {
    fn matmul(self, other: Tensor) -> Tensor { Tensor {} }
    fn shape(self) -> [int] { [] }
    fn rank(self) -> int { 0 }
}
"#;

fn solve_tensor_src(body: &str) -> Result<Solver> {
    let builtin_leaked: &'static str = BUILTIN_SRC;
    let caller_leaked: &'static str =
        Box::leak(format!("{TENSOR_STUB_PRELUDE}\n{body}").into_boxed_str());
    let mut sources = std::collections::HashMap::new();
    sources.insert(
        0,
        miette::NamedSource::new("builtin.lina", std::sync::Arc::<str>::from(builtin_leaked)),
    );
    sources.insert(
        1,
        miette::NamedSource::new(
            "depend_repair_724.lina",
            std::sync::Arc::<str>::from(caller_leaked),
        ),
    );
    let mut solver = Solver::new();
    solver.set_sources(sources);
    let ast_builtin = Parser::new(Lexer::new(builtin_leaked, 0, "builtin.lina".to_string()))
        .try_into_ast()
        .expect("parse error in builtin source");
    let ast_caller = Parser::new(Lexer::new(
        caller_leaked,
        1,
        "depend_repair_724.lina".to_string(),
    ))
    .try_into_ast()
    .expect("parse error in test source");
    solver.solve_all([&ast_builtin, &ast_caller])?;
    Ok(solver)
}

fn solve_tensor_err(body: &str) -> String {
    match solve_tensor_src(body) {
        Ok(_) => panic!("expected compile failure for:\n{body}"),
        Err(err) => format!("{err:?}"),
    }
}

#[test]
fn repair_724_inout_int_tensor_self_and_global_invalidate() {
    // g4_03: valid `inout int` mutation must not falsely reject and must defer to Dynamic.
    let s_valid_int = solve_tensor_src(
        r#"
        fn bump(x: inout int) {
            x = 5;
        }
        fn valid_inout() -> Tensor {
            let k = 3;
            bump(&k);
            let a = zeros([2, k]);
            let b = zeros([5, 4]);
            a.matmul(b)
        }
        "#,
    )
    .unwrap();
    assert!(
        s_valid_int.depend_stats().constraints_deferred >= 2,
        "inout int mutation must defer zeros and matmul to Dynamic: {:?}",
        s_valid_int.depend_stats()
    );

    // g4_04: mismatching `inout int` must NOT fabricate static proof; must defer to checked dynamic.
    let s_bad_int = solve_tensor_src(
        r#"
        fn bump(x: inout int) {
            x = 5;
        }
        fn bad_inout() -> Tensor {
            let k = 3;
            let a = zeros([2, k]);
            bump(&k);
            let b = zeros([k, 4]);
            a.matmul(b)
        }
        "#,
    )
    .unwrap();
    assert!(
        s_bad_int.depend_stats().constraints_deferred >= 2,
        "post-inout int use must defer instead of fabricating static proof: {:?}",
        s_bad_int.depend_stats()
    );

    // g4_09: valid `inout Tensor` replacement must invalidate tensor shape to Dynamic.
    let s_valid_tensor = solve_tensor_src(
        r#"
        fn replace_t(t: inout Tensor) {
            t = zeros([2, 5]);
        }
        fn run_ok() -> Tensor {
            let t = zeros([2, 3]);
            replace_t(&t);
            t.matmul(zeros([5, 4]))
        }
        "#,
    )
    .unwrap();
    assert!(
        s_valid_tensor.depend_stats().constraints_deferred >= 1,
        "inout Tensor replacement must defer matmul to Dynamic: {:?}",
        s_valid_tensor.depend_stats()
    );

    // `inout self` method mutating receiver must invalidate receiver shape to Dynamic.
    let s_inout_self = solve_tensor_src(
        r#"
        impl Tensor {
            fn replace_self(inout self) {
                self = zeros([2, 5]);
            }
        }
        fn run_self() -> Tensor {
            let t = zeros([2, 3]);
            t.replace_self();
            t.matmul(zeros([5, 4]))
        }
        "#,
    )
    .unwrap();
    assert!(
        s_inout_self.depend_stats().constraints_deferred >= 1,
        "inout self mutation must defer matmul to Dynamic: {:?}",
        s_inout_self.depend_stats()
    );

    // Transitive global mutation via `inout` inside a helper must invalidate `g` at call site.
    let s_global_inout = solve_tensor_src(
        r#"
        let g = 3;
        fn bump(x: inout int) { x = 5; }
        fn bump_g() { bump(&g); }
        fn wrap() { bump_g(); }
        wrap();
        let a = zeros([2, g]);
        let b = zeros([5, 4]);
        let _c = a.matmul(b);
        "#,
    )
    .unwrap();
    assert!(
        s_global_inout.depend_stats().constraints_deferred >= 2,
        "transitive global inout mutation must defer to Dynamic: {:?}",
        s_global_inout.depend_stats()
    );

    // Branch `inout` propagates after `if` without leaking into the sibling `else` branch.
    let s_branch_after = solve_tensor_src(
        r#"
        fn bump(x: inout int) { x = 5; }
        fn branch_ok(flag: bool) -> Tensor {
            let k = 3;
            if flag {
                bump(&k);
            } else {
                let _ok = zeros([2, k]).matmul(zeros([3, 4]));
            }
            zeros([2, k]).matmul(zeros([5, 4]))
        }
        "#,
    )
    .unwrap();
    assert!(
        s_branch_after.depend_stats().constraints_deferred >= 2,
        "post-branch inout must defer to Dynamic: {:?}",
        s_branch_after.depend_stats()
    );
    let err_else_static = solve_tensor_err(
        r#"
        fn bump(x: inout int) { x = 5; }
        fn branch_else_bad(flag: bool) -> Tensor {
            let k = 3;
            if flag {
                bump(&k);
            } else {
                let _bad = zeros([2, k]).matmul(zeros([5, 4]));
            }
            zeros([2, 4])
        }
        "#,
    );
    assert!(
        err_else_static.contains("incompatible shapes"),
        "sibling else branch must preserve static k=3; got: {err_else_static}"
    );
}

#[test]
fn repair_724_inout_loop_prepass_while_for_loop_and_self() {
    // g4_10: `while` loop calling `bump(&x, p)` after using `x` must pre-invalidate `x`.
    let s_while_crash = solve_tensor_src(
        r#"
        fn bump(x: inout int, next: int) {
            x = next;
        }
        fn loop_inout(m: int, k: int, p: int, n: int) -> Tensor {
            let x = k;
            let y = zeros([m, k]);
            let i = 0;
            while i < 2 {
                let _ = y.matmul(zeros([x, n]));
                bump(&x, p);
                i = i + 1;
            }
            y
        }
        "#,
    )
    .unwrap();
    assert!(
        s_while_crash.depend_stats().constraints_deferred >= 2,
        "while loop inout must pre-invalidate x before body check: {:?}",
        s_while_crash.depend_stats()
    );

    // Valid `while` loop mutating `x` via `inout` must not falsely reject.
    let s_while_valid = solve_tensor_src(
        r#"
        fn bump(x: inout int, next: int) { x = next; }
        fn loop_inout_valid() -> Tensor {
            let x = 3;
            let out = zeros([2, 4]);
            let i = 0;
            while i < 2 {
                if i == 1 {
                    out = zeros([2, 5]).matmul(zeros([x, 4]));
                }
                bump(&x, 5);
                i = i + 1;
            }
            out
        }
        "#,
    )
    .unwrap();
    assert!(
        s_while_valid.depend_stats().constraints_deferred >= 2,
        "valid while loop inout must defer to Dynamic: {:?}",
        s_while_valid.depend_stats()
    );

    // `for` loop mutating `x` via `inout` must pre-invalidate `x`.
    let s_for_inout = solve_tensor_src(
        r#"
        fn bump(x: inout int, next: int) { x = next; }
        fn for_inout() -> Tensor {
            let x = 3;
            let out = zeros([2, 4]);
            for i in 0..2 {
                if i == 1 {
                    out = zeros([2, 5]).matmul(zeros([x, 4]));
                }
                bump(&x, 5);
            }
            out
        }
        "#,
    )
    .unwrap();
    assert!(
        s_for_inout.depend_stats().constraints_deferred >= 2,
        "for loop inout must pre-invalidate x: {:?}",
        s_for_inout.depend_stats()
    );

    // `loop` calling `inout self` method must pre-invalidate receiver `t`.
    let s_loop_self = solve_tensor_src(
        r#"
        impl Tensor {
            fn replace_self(inout self) {
                self = zeros([2, 5]);
            }
        }
        fn loop_self() -> Tensor {
            let t = zeros([2, 3]);
            let i = 0;
            loop {
                let _ = t.matmul(zeros([5, 4]));
                t.replace_self();
                i = i + 1;
                if i >= 2 { break; }
            }
            t
        }
        "#,
    )
    .unwrap();
    assert!(
        s_loop_self.depend_stats().constraints_deferred >= 1,
        "loop inout self must pre-invalidate receiver: {:?}",
        s_loop_self.depend_stats()
    );
}

#[test]
fn repair_724_closure_captures_mutated_after_definition() {
    // g4_01: valid closure capturing local mutated after closure definition.
    let s_valid = solve_tensor_src(
        r#"
        fn valid_closure_capture() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                let a = zeros([2, k]);
                let b = zeros([5, 4]);
                a.matmul(b)
            };
            k = 5;
            f()
        }
        "#,
    )
    .unwrap();
    assert!(
        s_valid.depend_stats().constraints_deferred >= 2,
        "closure capturing later-mutated local must defer to Dynamic: {:?}",
        s_valid.depend_stats()
    );

    // g4_02: mismatching closure capturing later-mutated local must NOT fabricate static proof.
    let s_bad = solve_tensor_src(
        r#"
        fn bad_closure_capture() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                let a = zeros([2, k]);
                let b = zeros([3, 4]);
                a.matmul(b)
            };
            k = 5;
            f()
        }
        "#,
    )
    .unwrap();
    assert!(
        s_bad.depend_stats().constraints_deferred >= 2,
        "g4_02 must defer instead of fabricating static [2, 4]: {:?}",
        s_bad.depend_stats()
    );

    // g4_12: closure invoked in a loop before `k = 5` must NOT fabricate static proof.
    let s_loop = solve_tensor_src(
        r#"
        fn run_loop() -> Tensor {
            let k = 3;
            let a = zeros([2, k]);
            let f = || -> Tensor {
                a.matmul(zeros([k, 4]))
            };
            let i = 0;
            while i < 2 {
                let _ = f();
                k = 5;
                i = i + 1;
            }
            a
        }
        "#,
    )
    .unwrap();
    assert!(
        s_loop.depend_stats().constraints_deferred >= 2,
        "g4_12 closure in loop must defer to Dynamic: {:?}",
        s_loop.depend_stats()
    );

    // Closure capturing local mutated later via `inout` (`bump(&k)`) must defer to Dynamic.
    let s_inout_capture = solve_tensor_src(
        r#"
        fn bump(x: inout int) { x = 5; }
        fn closure_inout_capture() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                zeros([2, k]).matmul(zeros([5, 4]))
            };
            bump(&k);
            f()
        }
        "#,
    )
    .unwrap();
    assert!(
        s_inout_capture.depend_stats().constraints_deferred >= 2,
        "closure capturing local mutated via inout must defer: {:?}",
        s_inout_capture.depend_stats()
    );

    // Closure capturing Tensor mutated after definition (direct assign and `inout`) must defer.
    let s_tensor_capture = solve_tensor_src(
        r#"
        fn replace_t(t: inout Tensor) { t = zeros([2, 5]); }
        fn closure_tensor_capture() -> Tensor {
            let t = zeros([2, 3]);
            let f = || -> Tensor {
                t.matmul(zeros([5, 4]))
            };
            replace_t(&t);
            f()
        }
        "#,
    )
    .unwrap();
    assert!(
        s_tensor_capture.depend_stats().constraints_deferred >= 1,
        "closure capturing tensor mutated via inout must defer: {:?}",
        s_tensor_capture.depend_stats()
    );

    // Self-mutating closure: reading captured `k` before mutating `k` inside `f` must not assume
    // `k == 3` across repeated calls.
    let s_self_mut = solve_tensor_src(
        r#"
        fn self_mut_closure() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                let a = zeros([2, k]);
                k = 5;
                a.matmul(zeros([3, 4]))
            };
            let _ = f();
            f()
        }
        "#,
    )
    .unwrap();
    assert!(
        s_self_mut.depend_stats().constraints_deferred >= 2,
        "closure mutating captured local must defer on entry: {:?}",
        s_self_mut.depend_stats()
    );

    // Nested closure capturing outer local mutated after outer closure definition.
    let s_nested = solve_tensor_src(
        r#"
        fn nested_closure_capture() -> Tensor {
            let k = 3;
            let outer = || -> Tensor {
                let inner = || -> Tensor {
                    zeros([2, k]).matmul(zeros([5, 4]))
                };
                inner()
            };
            k = 5;
            outer()
        }
        "#,
    )
    .unwrap();
    assert!(
        s_nested.depend_stats().constraints_deferred >= 2,
        "nested closure capturing later-mutated local must defer: {:?}",
        s_nested.depend_stats()
    );
}

#[test]
fn repair_724_preserves_unmutated_positives_and_real_static_negatives() {
    // Unmutated closure capture STILL proves statically with zero deferred constraints.
    let s_pos = solve_tensor_src(
        r#"
        fn unmutated_pos() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                zeros([2, k]).matmul(zeros([k, 4]))
            };
            f()
        }
        "#,
    )
    .unwrap();
    assert_eq!(
        s_pos.depend_stats().constraints_deferred,
        0,
        "unmutated closure capture must remain fully static: {:?}",
        s_pos.depend_stats()
    );
    assert!(s_pos.depend_stats().constraints_proved >= 3);

    // Outer scope BEFORE `k = 5` still retains static `k == 3` even though closure defers `k`.
    let err_pre_mut = solve_tensor_err(
        r#"
        fn bad_before_mutation() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                zeros([2, k]).matmul(zeros([5, 4]))
            };
            let _bad_now = zeros([2, k]).matmul(zeros([5, 4]));
            k = 5;
            f()
        }
        "#,
    );
    assert!(
        err_pre_mut.contains("incompatible shapes"),
        "use of k before k=5 must still catch static mismatch; got: {err_pre_mut}"
    );

    // Unmutated closure capture with mismatched dims STILL fails statically.
    let err_unmut_closure = solve_tensor_err(
        r#"
        fn unmutated_neg() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                zeros([2, k]).matmul(zeros([5, 4]))
            };
            f()
        }
        "#,
    );
    assert!(
        err_unmut_closure.contains("incompatible shapes"),
        "unmutated closure mismatch must fail statically; got: {err_unmut_closure}"
    );

    // Unrelated `inout` (`bump(&other)`) leaves `k` static and catches real mismatch.
    let err_unrelated_inout = solve_tensor_err(
        r#"
        fn bump(x: inout int) { x = 5; }
        fn unrelated_inout() -> Tensor {
            let k = 3;
            let other = 3;
            bump(&other);
            zeros([2, k]).matmul(zeros([5, 4]))
        }
        "#,
    );
    assert!(
        err_unrelated_inout.contains("incompatible shapes"),
        "unrelated inout must not invalidate k; got: {err_unrelated_inout}"
    );

    // Unrelated `inout` inside a `while` loop leaves `z` static and catches real mismatch.
    let err_loop_unrelated = solve_tensor_err(
        r#"
        fn bump(x: inout int, next: int) { x = next; }
        fn loop_unrelated() -> Tensor {
            let x = 3;
            let z = 3;
            let i = 0;
            while i < 2 {
                let _ = zeros([2, z]).matmul(zeros([5, 4]));
                bump(&x, 5);
                i = i + 1;
            }
            zeros([2, 4])
        }
        "#,
    );
    assert!(
        err_loop_unrelated.contains("incompatible shapes"),
        "unrelated loop inout must not invalidate z; got: {err_loop_unrelated}"
    );

    // Top-level `&k` must NOT act as an indirect call that invalidates unrelated global `g`.
    let err_top_global = solve_tensor_err(
        r#"
        let g = 3;
        fn bump_g() { g = 5; }
        fn bump_local(x: inout int) { x = 10; }
        let k = 3;
        bump_local(&k);
        let _bad = zeros([2, g]).matmul(zeros([5, 4]));
        "#,
    );
    assert!(
        err_top_global.contains("incompatible shapes"),
        "local inout call at top level must not wipe unrelated global g; got: {err_top_global}"
    );

    // Shadowed `let k = 5; k = 7;` mutates a distinct DecId and must not weaken earlier capture.
    let err_shadowed = solve_tensor_err(
        r#"
        fn shadow_preserves_original() -> Tensor {
            let k = 3;
            let f = || -> Tensor {
                zeros([2, k]).matmul(zeros([5, 4]))
            };
            let k = 5;
            k = 7;
            let _ = k;
            f()
        }
        "#,
    );
    assert!(
        err_shadowed.contains("incompatible shapes"),
        "mutating shadowed binding must not invalidate earlier captured DecId; got: {err_shadowed}"
    );
}
