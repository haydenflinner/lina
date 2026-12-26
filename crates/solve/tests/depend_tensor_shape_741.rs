//! Regression tests for #741 dependent tensor shape analysis:
//! - Pervasive tensor vs scalar comparisons (`==`, `!=`, `<`, `<=`, `>`, `>=`) in both operand
//!   orders (`t op s`, `s op t`), preserving static shapes (concrete, symbolic, empty, rank-0)
//!   and falling back dynamically for dynamic tensors or generic operands.
//! - Static broadcast shape checking and inference for `mask_fill` and `mask_where`, including
//!   2-way and 3-way broadcasts, rank-0, empty size-0 extents, symbolic `where`/`if` facts,
//!   partial-dynamic 3-way soundness, control-flow/handler/loop interactions, and diagnostics.

use parse::{Parser, lex::Lexer};
use solve::{Result, Solver};

const TENSOR_MASK_STUB_PRELUDE: &str = r#"
struct Tensor {}
fn zeros(dims: [int]) -> Tensor! { Tensor {} }
fn ones(dims: [int]) -> Tensor! { Tensor {} }
fn full(dims: [int], v: float) -> Tensor! { Tensor {} }
fn arange(n: int) -> Tensor! { Tensor {} }
fn tensor(data: any) -> Tensor! { Tensor {} }
impl Tensor {
    fn matmul(self, other: Tensor) -> Tensor! { Tensor {} }
    fn t(self) -> Tensor! { Tensor {} }
    fn reshape(self, dims: [int]) -> Tensor! { Tensor {} }
    fn mask_fill(self, mask: Tensor, v: float) -> Tensor! { Tensor {} }
    fn mask_where(self, mask: Tensor, src: Tensor) -> Tensor! { Tensor {} }
    fn shape(self) -> [int] { [] }
    fn rank(self) -> int { 0 }
}
"#;

fn solve_src(src: &str) -> Result<Solver> {
    let mut solver = Solver::new();
    let owned = Box::leak(Box::new(src.to_string()));
    let mut sources = std::collections::HashMap::new();
    sources.insert(
        0,
        miette::NamedSource::new(
            "depend_tensor_shape_741.lina",
            std::sync::Arc::<str>::from(owned.as_str()),
        ),
    );
    solver.set_sources(sources);
    let ast = Parser::new(Lexer::new(
        owned,
        0,
        "depend_tensor_shape_741.lina".to_string(),
    ))
    .try_into_ast()
    .unwrap();
    solver.solve(&ast)?;
    Ok(solver)
}

fn solve_tensor_src(body: &str) -> Result<Solver> {
    let full = format!("{TENSOR_MASK_STUB_PRELUDE}\n{body}");
    solve_src(&full)
}

fn solve_tensor_err(body: &str) -> String {
    match solve_tensor_src(body) {
        Ok(_) => panic!("expected compile failure for:\n{body}"),
        Err(err) => format!("{err:?}"),
    }
}

#[test]
fn scalar_comparisons_all_ops_both_orders_preserve_static_shapes() {
    // All 6 operators in both operand orders with int/float literals, unary negation,
    // variables, consts, expressions, and fallible unwrapped scalars keep static shapes
    // with zero deferrals.
    let ok = solve_tensor_src(
        r#"
        const THRESH = 1.5;
        fn get_scalar() -> float! { 2.5 }
        fn require_2d(x: Tensor) -> Tensor where x.rank() == 2 { x }
        fn cmp_all(m: int, k: int, n: int, sf: float, si: int, xs: [float]) -> Tensor! {
            let a = zeros([m, k])?;
            let b = zeros([k, n])?;
            let _ = require_2d(a == 0);
            let _ = require_2d(0 == a);
            let _ = require_2d(a != 1.5);
            let _ = require_2d(1.5 != a);
            let _ = require_2d(a < -1);
            let _ = require_2d(-1 > a);
            let _ = require_2d(a <= -2.5);
            let _ = require_2d(-2.5 >= a);
            let _ = require_2d(a > sf);
            let _ = require_2d(sf < a);
            let _ = require_2d(a >= si);
            let _ = require_2d(si <= a);
            let _ = require_2d(a > THRESH);
            let _ = require_2d(THRESH < a);
            let _ = require_2d(a < (sf + 1.0));
            let _ = require_2d((0.0 / 0.0) == a);
            let _ = require_2d(a >= get_scalar()?);
            let _ = require_2d(xs[0] <= a);
            let left = (0 < a) * (a <= 3.0);
            let right = (b >= -1.0) + (2 != b);
            left.matmul(right)?
        }
        "#,
    )
    .unwrap();
    assert_eq!(
        ok.depend_stats().constraints_deferred,
        0,
        "scalar comparisons should stay statically proved: {:?}",
        ok.depend_stats()
    );
    assert!(
        ok.depend_stats().constraints_proved >= 20,
        "expected static comparison + contract proofs: {:?}",
        ok.depend_stats()
    );
}

#[test]
fn scalar_comparisons_catch_downstream_mismatches_in_both_orders() {
    for (label, expr) in [
        ("t == int", "zeros([2, 3])? == 0"),
        ("int == t", "0 == zeros([2, 3])?"),
        ("t != float", "zeros([2, 3])? != 1.5"),
        ("float != t", "1.5 != zeros([2, 3])?"),
        ("t < int", "zeros([2, 3])? < 2"),
        ("int > t", "2 > zeros([2, 3])?"),
        ("t <= neg_float", "zeros([2, 3])? <= -1.0"),
        ("neg_float >= t", "-1.0 >= zeros([2, 3])?"),
        ("t > var_float", "zeros([2, 3])? > s"),
        ("var_float < t", "s < zeros([2, 3])?"),
        ("t >= var_int", "zeros([2, 3])? >= k"),
        ("var_int <= t", "k <= zeros([2, 3])?"),
    ] {
        let err = solve_tensor_err(&format!(
            r#"
            fn bad(s: float, k: int) -> Tensor! {{
                let m = {expr};
                m.matmul(zeros([5, 4])?)?
            }}
            "#
        ));
        assert!(
            err.contains("incompatible shapes"),
            "[{label}] expected incompatible shapes error, got: {err}"
        );
    }

    // ReLU-gradient style arithmetic composition now catches mismatches across scalar masks.
    let err_arith = solve_tensor_err(
        r#"
        fn bad_grad() -> Tensor! {
            let grad = zeros([2, 4])?;
            let inp = zeros([2, 3])?;
            grad * (inp > 0)
        }
        "#,
    );
    assert!(
        err_arith.contains("incompatible shapes"),
        "got: {err_arith}"
    );

    // `where` rank contract catches mismatch on scalar comparison output.
    let err_rank = solve_tensor_err(
        r#"
        fn require_2d(x: Tensor) -> Tensor where x.rank() == 2 { x }
        fn bad_rank() -> Tensor! {
            require_2d(0 < zeros([3])?)
        }
        "#,
    );
    assert!(
        err_rank.contains("rank contract violated"),
        "got: {err_rank}"
    );
}

#[test]
fn scalar_and_tensor_comparisons_defer_soundly_for_dynamic_and_generic_operands() {
    // Static tensor vs dynamic tensor comparison in both orders MUST degrade to Dynamic:
    // never falsely reject `[2, 5] x ([1, 4] > dyn_t)` and never fabricate proof for `[2, 1] x ...`.
    let dyn_rhs_valid = solve_tensor_src(
        r#"
        fn cmp_rhs(dyn_t: Tensor) -> Tensor! {
            let c = zeros([1, 4])? > dyn_t;
            zeros([2, 5])?.matmul(c)?
        }
        "#,
    )
    .unwrap();
    assert!(
        dyn_rhs_valid.depend_stats().constraints_deferred >= 2,
        "{:?}",
        dyn_rhs_valid.depend_stats()
    );

    let dyn_lhs_valid = solve_tensor_src(
        r#"
        fn cmp_lhs(dyn_t: Tensor) -> Tensor! {
            let c = dyn_t <= zeros([1, 4])?;
            zeros([2, 5])?.matmul(c)?
        }
        "#,
    )
    .unwrap();
    assert!(
        dyn_lhs_valid.depend_stats().constraints_deferred >= 2,
        "{:?}",
        dyn_lhs_valid.depend_stats()
    );

    let dyn_rhs_checked = solve_tensor_src(
        r#"
        fn cmp_rhs_checked(dyn_t: Tensor) -> Tensor! {
            let c = zeros([1, 4])? == dyn_t;
            zeros([2, 1])?.matmul(c)?
        }
        "#,
    )
    .unwrap();
    assert!(
        dyn_rhs_checked.depend_stats().constraints_deferred >= 2,
        "must not fabricate static proof on dyn rhs comparison: {:?}",
        dyn_rhs_checked.depend_stats()
    );

    // Dynamic tensor vs scalar in both orders also defers cleanly without fabricating static proof.
    let dyn_t_scalar = solve_tensor_src(
        r#"
        fn cmp_dyn_scalar(dyn_t: Tensor, dims: [int]) -> Tensor! {
            let a = dyn_t > 0;
            let b = 0.0 < dyn_t;
            let c = zeros(dims)? >= 1;
            let d = 1 <= zeros(dims)?;
            let _ = a.matmul(b)?;
            c.matmul(d)?
        }
        "#,
    )
    .unwrap();
    assert!(
        dyn_t_scalar.depend_stats().constraints_deferred >= 6,
        "{:?}",
        dyn_t_scalar.depend_stats()
    );

    // Generic operand `<T>(x: T)` must NEVER be assumed scalar.
    let generic_cmp = solve_tensor_src(
        r#"
        fn cmp_generic<T>(x: T) -> Tensor! {
            let a = zeros([1, 4])? > x;
            let b = x < zeros([1, 4])?;
            zeros([2, 5])?.matmul(a + b)?
        }
        "#,
    )
    .unwrap();
    assert!(
        generic_cmp.depend_stats().constraints_deferred >= 3,
        "generic comparison operand must defer: {:?}",
        generic_cmp.depend_stats()
    );
}

#[test]
fn mask_fill_and_mask_where_broadcasts_rank0_empty_and_symbolic_positives() {
    let ok = solve_tensor_src(
        r#"
        fn require_cols(a: Tensor, b: Tensor) -> Tensor
            where a.shape()[1] == b.shape()[1]
        { a }

        fn all_valid(m: int, a: int, b: int, one: int, zero: int) -> Tensor!
            where a == b && one == 1 && zero == 0
        {
            // 2-way mutual broadcast + downstream matmul & where contract.
            let mf = zeros([2, 1])?.mask_fill(ones([1, 3])?, -1.0)?;
            let _ = require_cols(mf, zeros([4, 3])?);
            let _ = mf.matmul(zeros([3, 5])?)?;

            // 3-way mutual broadcast + rank-differing broadcast.
            let mw3 = zeros([2, 1, 1])?.mask_where(ones([1, 3, 1])?, ones([1, 1, 4])?)?;
            let _ = mw3.reshape([24])?;
            let mwr = zeros([1])?.mask_where(ones([2, 1])?, ones([1, 3])?)?;
            let _ = mwr.matmul(zeros([3, 2])?)?;

            // Fed directly by scalar comparisons in both orders.
            let base = arange(4)?;
            let _ = base.mask_fill(base > 1, -1.0)?.reshape([2, 2])?;
            let _ = base.mask_where(1 < base, ones([4])?)?.reshape([2, 2])?;

            // Rank-0 scalar tensors (`zeros([])` and `tensor(1.0)`).
            let s0 = tensor(1.0)?;
            let _ = s0.mask_fill(zeros([2, 2])? == 0, 9.0)?.matmul(zeros([2, 3])?)?;
            let _ = zeros([2, 2])?.mask_fill(0.0 == s0, 9.0)?.matmul(zeros([2, 3])?)?;
            let _ = s0.mask_where(s0 > 0, tensor(2.0)?)?.reshape([1])?;

            // Empty extents (`[0]`, `[2, 0]`, `[0, 1]` with `[1, 2]`, symbolic `zero == 0`).
            let _ = zeros([0])?.mask_fill(ones([1])?, 1.0)?.reshape([0])?;
            let _ = zeros([1])?.mask_fill(ones([0])?, 1.0)?.reshape([0])?;
            let _ = zeros([2, 0])?.mask_fill(ones([1, 1])?, 1.0)?.reshape([0])?;
            let _ = zeros([0, 1])?.mask_where(ones([1, 2])?, ones([1, 1])?)?.reshape([0])?;
            let _ = zeros([zero])?.mask_fill(ones([one])?, 1.0)?.reshape([0])?;
            let _ = (zeros([0])? < 5).mask_where(5 > zeros([1])?, zeros([])?)?.reshape([0])?;

            // Symbolic `where a == b && one == 1`.
            let sym = zeros([m, one])?.mask_where(zeros([1, b])? > 0, zeros([m, a])?)?;
            sym.matmul(zeros([a, 2])?)?
        }
        "#,
    )
    .unwrap();
    assert_eq!(
        ok.depend_stats().constraints_deferred,
        0,
        "all static mask_fill/mask_where broadcasts should prove cleanly: {:?}",
        ok.depend_stats()
    );
}

#[test]
fn mask_fill_and_mask_where_reject_static_invalid_combinations() {
    let bad_cases = [
        (
            "mask_fill [2] vs [3]",
            "zeros([2])?.mask_fill(ones([3])?, 1.0)?",
            "mask_fill",
        ),
        (
            "mask_fill [2,3] vs [2,2]",
            "zeros([2, 3])?.mask_fill(ones([2, 2])?, 1.0)?",
            "mask_fill",
        ),
        (
            "mask_fill empty [0] vs [3]",
            "zeros([0])?.mask_fill(ones([3])?, 1.0)?",
            "mask_fill",
        ),
        (
            "mask_fill empty [3] vs [0]",
            "zeros([3])?.mask_fill(ones([0])?, 1.0)?",
            "mask_fill",
        ),
        (
            "mask_fill empty [2,0] vs [2,3]",
            "zeros([2, 0])?.mask_fill(ones([2, 3])?, 1.0)?",
            "mask_fill",
        ),
        (
            "mask_fill via scalar cmp mask",
            "zeros([2, 3])?.mask_fill(0 < zeros([2, 4])?, 1.0)?",
            "mask_fill",
        ),
        (
            "mask_where t vs mask",
            "zeros([2])?.mask_where(ones([3])?, ones([1])?)?",
            "mask_where",
        ),
        (
            "mask_where t vs src",
            "zeros([2])?.mask_where(ones([1])?, ones([3])?)?",
            "mask_where",
        ),
        (
            "mask_where mask vs src",
            "zeros([1])?.mask_where(ones([2])?, ones([3])?)?",
            "mask_where",
        ),
        (
            "mask_where 3-way post-bc mismatch",
            "zeros([2, 1])?.mask_where(ones([1, 3])?, ones([2, 4])?)?",
            "mask_where",
        ),
        (
            "mask_where empty [0] [0] [3]",
            "zeros([0])?.mask_where(ones([0])?, ones([3])?)?",
            "mask_where",
        ),
        (
            "mask_where empty [1] [0] [3]",
            "zeros([1])?.mask_where(ones([0])?, ones([3])?)?",
            "mask_where",
        ),
        (
            "mask_where empty [3] [1] [0]",
            "zeros([3])?.mask_where(ones([1])?, ones([0])?)?",
            "mask_where",
        ),
        (
            "mask_where via scalar cmp mask mismatch",
            "zeros([2, 1])?.mask_where(zeros([1, 3])? > 0, zeros([2, 4])?)?",
            "mask_where",
        ),
        (
            "mask_fill downstream matmul mismatch",
            "zeros([2, 1])?.mask_fill(ones([1, 3])?, 1.0)?.matmul(zeros([5, 4])?)?",
            "matmul",
        ),
        (
            "mask_where downstream matmul mismatch",
            "zeros([2, 1])?.mask_where(ones([1, 3])?, ones([1, 1])?)?.matmul(zeros([5, 4])?)?",
            "matmul",
        ),
    ];

    for (label, expr, expected_op) in bad_cases {
        let err = solve_tensor_err(&format!(
            r#"
            fn bad() -> Tensor! {{
                {expr}
            }}
            "#
        ));
        assert!(
            err.contains("incompatible shapes") && err.contains(expected_op),
            "[{label}] expected incompatible shapes in `{expected_op}`, got: {err}"
        );
    }

    // Symbolic unguarded mismatch and affine mismatch diagnostics.
    let err_sym = solve_tensor_err(
        r#"
        fn bad_sym(m: int, a: int, b: int) -> Tensor! {
            zeros([m, a])?.mask_fill(zeros([m, b])? > 0, 1.0)?
        }
        "#,
    );
    assert!(
        err_sym.contains("cannot prove equal dimensions") && err_sym.contains("mask_fill"),
        "got: {err_sym}"
    );

    let err_affine = solve_tensor_err(
        r#"
        fn bad_affine(m: int, k: int) -> Tensor! {
            zeros([m, k])?.mask_where(zeros([m, k + 1])? > 0, zeros([m, k])?)?
        }
        "#,
    );
    assert!(
        err_affine.contains("incompatible shapes") && err_affine.contains("mask_where"),
        "got: {err_affine}"
    );
}

#[test]
fn mask_fill_and_mask_where_dynamic_fallback_and_partial_static_checks() {
    // Dynamic operand in mask_fill or compatible partial-dynamic mask_where must degrade
    // to Dynamic (never falsely reject valid runtime broadcasts or fabricate static proof).
    let dyn_ok = solve_tensor_src(
        r#"
        fn dyn_valid(dyn_t: Tensor, dyn_m: Tensor, dyn_s: Tensor) -> Tensor! {
            let f1 = dyn_t.mask_fill(ones([1, 4])?, 0.0)?;
            let f2 = zeros([1, 4])?.mask_fill(dyn_m, 0.0)?;
            let w1 = dyn_t.mask_where(ones([1, 4])?, ones([1, 4])?)?;
            let w2 = zeros([1, 4])?.mask_where(dyn_m, ones([1, 4])?)?;
            let w3 = zeros([1, 4])?.mask_where(ones([1, 4])?, dyn_s)?;
            let w4 = dyn_t.mask_where(dyn_m, dyn_s)?;
            // If any of these fabricated `[1, 4]`, `[2, 5] x [1, 4]` would falsely fail.
            let _ = zeros([2, 5])?.matmul(f1)?;
            let _ = zeros([2, 5])?.matmul(f2)?;
            let _ = zeros([2, 5])?.matmul(w1)?;
            let _ = zeros([2, 5])?.matmul(w2)?;
            let _ = zeros([2, 5])?.matmul(w3)?;
            zeros([2, 5])?.matmul(w4)?
        }
        "#,
    )
    .unwrap();
    assert!(
        dyn_ok.depend_stats().constraints_deferred >= 12,
        "expected dynamic deferrals across mask_fill/mask_where + matmul: {:?}",
        dyn_ok.depend_stats()
    );

    // Partial-dynamic mask_where with TWO statically incompatible operands MUST still reject
    // statically regardless of which of the 3 positions is dynamic!
    for (label, expr) in [
        ("dyn recv, bad mask vs src", "dyn_t.mask_where(ones([2])?, ones([3])?)?"),
        ("dyn mask, bad recv vs src", "zeros([2])?.mask_where(dyn_t, ones([3])?)?"),
        ("dyn src, bad recv vs mask", "zeros([2])?.mask_where(ones([3])?, dyn_t)?"),
        ("dyn recv, bad empty mask vs src", "dyn_t.mask_where(ones([0])?, ones([3])?)?"),
        ("dyn mask, bad empty recv vs src", "zeros([3])?.mask_where(dyn_t, ones([0])?)?"),
        ("dyn src, bad empty recv vs mask", "zeros([0])?.mask_where(ones([3])?, dyn_t)?"),
    ] {
        let err = solve_tensor_err(&format!(
            r#"
            fn bad_partial(dyn_t: Tensor) -> Tensor! {{
                {expr}
            }}
            "#
        ));
        assert!(
            err.contains("incompatible shapes") && err.contains("mask_where"),
            "[{label}] expected partial-dynamic static rejection, got: {err}"
        );
    }
}

#[test]
fn control_flow_handlers_loops_and_non_tensor_equality_soundness() {
    // `if` guard fact enables static mask_fill/mask_where; mismatched `catch`/`absolve`
    // and loop mutations degrade cleanly to Dynamic.
    let ok = solve_tensor_src(
        r#"
        fn cf_sound(k: int, p: int, flag: bool) -> Tensor! {
            if k == p {
                let _ = zeros([2, k])?.mask_fill(0 < zeros([1, p])?, 1.0)?.matmul(zeros([p, 3])?)?;
            }
            let c = zeros([2, 3])?.mask_fill(ones([2, 3])?, 1.0) catch zeros([5, 4])!;
            let _ = zeros([2, 5])?.matmul(c)?;

            let a = zeros([2, 3])?.mask_where(ones([2, 3])?, ones([2, 3])?) absolve |_| zeros([5, 4])!;
            let _ = zeros([2, 5])?.matmul(a)?;

            let mut_t = zeros([1, 4])?;
            let i = 0;
            while i < 2 {
                let m = mut_t > 0;
                if i == 1 {
                    let _ = zeros([2, 5])?.matmul(m)?;
                }
                mut_t = zeros([5, 4])?;
                i = i + 1;
            }

            // Optional tensor comparisons have result type `bool`, not `Tensor`, so comparing
            // `Tensor?` against `null` or another `Tensor?` must NOT trigger pervasive tensor errors.
            let opt_a: Tensor? = if flag { null } else { zeros([2])? };
            let opt_b: Tensor? = zeros([3])?;
            let _eq_null: bool = (opt_a == null);
            let _eq_opt: bool = (opt_a == opt_b);

            // `Tensor == any` / `any == Tensor` has result type `bool`, not `Tensor`.
            let dyn_any: any = "not a tensor";
            let _eq_any_r: bool = (zeros([2])? == dyn_any);
            let _eq_any_l: bool = (dyn_any == zeros([2])?);

            zeros([2, 2])?
        }
        "#,
    )
    .unwrap();
    assert!(
        ok.depend_stats().constraints_deferred >= 3,
        "expected deferrals on mismatched handlers and mutated loop tensor: {:?}",
        ok.depend_stats()
    );

    // Non-numeric comparisons still fail typechecking cleanly.
    let err_str = solve_tensor_err(
        r#"
        fn bad_str() -> bool {
            zeros([2])! == "nope"
        }
        "#,
    );
    assert!(
        err_str.contains("Mismatched") || err_str.contains("mismatched"),
        "expected type mismatch for Tensor == str, got: {err_str}"
    );

    let err_bool = solve_tensor_err(
        r#"
        fn bad_bool() -> bool {
            true == zeros([2])!
        }
        "#,
    );
    assert!(
        err_bool.contains("Mismatched") || err_bool.contains("mismatched"),
        "expected type mismatch for bool == Tensor, got: {err_bool}"
    );
}

#[test]
fn empty_and_rank0_comparisons_chained_masks_and_unannotated_closure_soundness() {
    // Rank-0 and empty extents across scalar comparisons (both orders), tensor-vs-tensor
    // comparisons, and chained `mask_fill` -> `mask_where` preserve exact static shapes.
    let ok = solve_tensor_src(
        r#"
        fn require_rank0(x: Tensor) -> Tensor where x.rank() == 0 { x }
        fn require_rank1(x: Tensor) -> Tensor where x.rank() == 1 { x }
        fn require_rank2(x: Tensor) -> Tensor where x.rank() == 2 { x }

        fn check_empty_and_chains() -> Tensor! {
            let z0 = zeros([])?;
            let _ = require_rank0(z0 == 1);
            let _ = require_rank0(1 == z0);
            let _ = require_rank0(z0 != 0.0);
            let _ = require_rank0(0.0 != z0);

            let e1 = zeros([0])?;
            let _ = require_rank1(e1 < 1.5);
            let _ = require_rank1(1.5 > e1);
            let _ = require_rank1(e1 == ones([1])?);
            let _ = require_rank1(ones([1])? == e1);

            let e2 = zeros([2, 0])?;
            let _ = require_rank2(e2 <= -1);
            let _ = require_rank2(-1 >= e2);
            let _ = require_rank2(e2 == ones([1, 1])?);
            let _ = (zeros([0, 1])? == ones([1, 2])?).reshape([0])?;

            // Chained scalar cmp -> mask_fill -> mask_where -> matmul.
            let a = zeros([2, 1])?;
            let b = zeros([1, 3])?;
            let chained = a
                .mask_fill(a > 0, -1.0)?
                .mask_where(0 < b, zeros([2, 3])?)?;
            chained.matmul(zeros([3, 4])?)?
        }
        "#,
    )
    .unwrap();
    assert_eq!(
        ok.depend_stats().constraints_deferred,
        0,
        "empty/rank-0 comparisons and chained masks should prove statically: {:?}",
        ok.depend_stats()
    );

    // Tensor-vs-tensor empty broadcast mismatches fail statically.
    for (label, expr) in [
        ("[0] == [3]", "zeros([0])? == zeros([3])?"),
        ("[3] > [0]", "zeros([3])? > zeros([0])?"),
        ("[2, 0] != [2, 3]", "zeros([2, 0])? != zeros([2, 3])?"),
        (
            "deferred unwrap mismatch",
            "{ let r = zeros([2, 1])?.mask_fill(ones([1, 3])?, 1.0); r?.matmul(zeros([5, 4])?)? }",
        ),
    ] {
        let err = solve_tensor_err(&format!(
            r#"
            fn bad() -> Tensor! {{
                {expr}
            }}
            "#
        ));
        assert!(
            err.contains("incompatible shapes"),
            "[{label}] expected incompatible shapes error, got: {err}"
        );
    }

    // Unannotated closure parameter (unresolved Vid) must NEVER be assumed scalar.
    let cl_vid = solve_tensor_src(
        r#"
        fn unannotated_closure() -> Tensor! {
            let f = |x| {
                let c = zeros([1, 4])? > x;
                zeros([2, 5])?.matmul(c)?
            };
            f(zeros([5, 4])?)?
        }
        "#,
    )
    .unwrap();
    assert!(
        cl_vid.depend_stats().constraints_deferred >= 2,
        "closure param broadcast must defer soundly: {:?}",
        cl_vid.depend_stats()
    );
}
