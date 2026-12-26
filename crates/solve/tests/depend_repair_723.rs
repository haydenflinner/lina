//! Regression tests for #723 dependent elaboration repairs:
//! - #1: dynamic `Tensor` vs scalar broadcast in both operand orders (`T + dyn_t`, `dyn_t + T`,
//!   `T + scalar`, `scalar + T`, generic/unknown operand fallback, static negatives preserved)
//! - #4: `absolve` and `catch` / `try ... catch` handler shape/value joins, non-closure and
//!   early-return handlers, diverging `catch` handlers/bodies, and static negatives preserved.

use parse::{Parser, lex::Lexer};
use solve::{Result, Solver};

const TENSOR_STUB_PRELUDE: &str = r#"
struct Tensor {}
fn zeros(dims: [int]) -> Tensor! { Tensor {} }
fn ones(dims: [int]) -> Tensor! { Tensor {} }
fn cat(ts: [Tensor], dim: int) -> Tensor! { Tensor {} }
impl Tensor {
    fn matmul(self, other: Tensor) -> Tensor! { Tensor {} }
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
            "depend_repair_723.lina",
            std::sync::Arc::<str>::from(owned.as_str()),
        ),
    );
    solver.set_sources(sources);
    let ast = Parser::new(Lexer::new(owned, 0, "depend_repair_723.lina".to_string()))
        .try_into_ast()
        .unwrap();
    solver.solve(&ast)?;
    Ok(solver)
}

fn solve_tensor_src(body: &str) -> Result<Solver> {
    let full = format!("{TENSOR_STUB_PRELUDE}\n{body}");
    solve_src(&full)
}

fn solve_tensor_err(body: &str) -> String {
    match solve_tensor_src(body) {
        Ok(_) => panic!("expected compile failure for:\n{body}"),
        Err(err) => format!("{err:?}"),
    }
}

#[test]
fn repair_723_broadcast_dynamic_tensor_both_orders_defers_safely() {
    // Blocker #1 false-reject repros: `zeros([1, 4]) + dyn_t` and `dyn_t + zeros([1, 4])`
    // must degrade to Dynamic instead of stamping `[1, 4]`.
    let rhs_valid = solve_tensor_src(
        r#"
        fn add_rhs(dyn_t: Tensor) -> Tensor! {
            let c = zeros([1, 4])? + dyn_t;
            zeros([2, 5])?.matmul(c)?
        }
        "#,
    )
    .unwrap();
    assert!(
        rhs_valid.depend_stats().constraints_deferred >= 2,
        "expected dynamic broadcast + matmul deferral, got {:?}",
        rhs_valid.depend_stats()
    );

    let lhs_valid = solve_tensor_src(
        r#"
        fn add_lhs(dyn_t: Tensor) -> Tensor! {
            let c = dyn_t + zeros([1, 4])?;
            zeros([2, 5])?.matmul(c)?
        }
        "#,
    )
    .unwrap();
    assert!(
        lhs_valid.depend_stats().constraints_deferred >= 2,
        "expected dynamic lhs broadcast + matmul deferral, got {:?}",
        lhs_valid.depend_stats()
    );

    // Blocker #1 false-accept repros: `[2, 1] x (zeros([1, 4]) + dyn_t)` must defer to runtime
    // check rather than statically proving `[2, 1] x [1, 4]`.
    let rhs_checked = solve_tensor_src(
        r#"
        fn add_rhs_checked(dyn_t: Tensor) -> Tensor! {
            let c = zeros([1, 4])? + dyn_t;
            zeros([2, 1])?.matmul(c)?
        }
        "#,
    )
    .unwrap();
    assert!(
        rhs_checked.depend_stats().constraints_deferred >= 2,
        "must not fabricate static proof on dyn rhs broadcast: {:?}",
        rhs_checked.depend_stats()
    );

    let lhs_checked = solve_tensor_src(
        r#"
        fn add_lhs_checked(dyn_t: Tensor) -> Tensor! {
            let c = dyn_t + zeros([1, 4])?;
            zeros([2, 1])?.matmul(c)?
        }
        "#,
    )
    .unwrap();
    assert!(
        lhs_checked.depend_stats().constraints_deferred >= 2,
        "must not fabricate static proof on dyn lhs broadcast: {:?}",
        lhs_checked.depend_stats()
    );

    // Generic / unknown operand types must never be assumed scalar.
    let generic_op = solve_tensor_src(
        r#"
        fn add_generic<T>(x: T) -> Tensor! {
            let a = zeros([1, 4])? + x;
            let b = x + zeros([1, 4])?;
            zeros([2, 5])?.matmul(a + b)?
        }
        "#,
    )
    .unwrap();
    assert!(
        generic_op.depend_stats().constraints_deferred >= 3,
        "unknown generic broadcast operand must defer: {:?}",
        generic_op.depend_stats()
    );
}

#[test]
fn repair_723_broadcast_scalar_both_orders_preserves_positives_and_negatives() {
    // Positive scalar broadcasts in both orders preserve concrete and symbolic static shapes.
    let ok = solve_tensor_src(
        r#"
        fn scale_both(m: int, k: int, n: int, s: float) -> Tensor! {
            let a = (zeros([m, k])? + 1.0) * 2;
            let b = (3 * (s + zeros([k, n])?));
            a.matmul(b)?
        }
        "#,
    )
    .unwrap();
    assert_eq!(
        ok.depend_stats().constraints_deferred,
        0,
        "scalar broadcasts should remain statically proved: {:?}",
        ok.depend_stats()
    );

    // Real static negatives are preserved in both scalar orders and for static tensor pairs.
    let err_rhs = solve_tensor_err(
        r#"
        fn bad_rhs() -> Tensor! {
            let c = zeros([2, 3])? + 1.0;
            c.matmul(zeros([5, 4])?)?
        }
        "#,
    );
    assert!(err_rhs.contains("incompatible shapes"), "got: {err_rhs}");

    let err_lhs = solve_tensor_err(
        r#"
        fn bad_lhs() -> Tensor! {
            let c = 1.0 + zeros([2, 3])?;
            c.matmul(zeros([5, 4])?)?
        }
        "#,
    );
    assert!(err_lhs.contains("incompatible shapes"), "got: {err_lhs}");

    let err_int_lhs = solve_tensor_err(
        r#"
        fn bad_int_lhs() -> Tensor! {
            let c = 2 * zeros([2, 3])?;
            c.matmul(zeros([5, 4])?)?
        }
        "#,
    );
    assert!(
        err_int_lhs.contains("incompatible shapes"),
        "got: {err_int_lhs}"
    );

    let err_static_bc = solve_tensor_err(
        r#"
        fn bad_static_bc() -> Tensor! {
            zeros([2, 3])? + zeros([2, 5])?
        }
        "#,
    );
    assert!(
        err_static_bc.contains("incompatible shapes"),
        "got: {err_static_bc}"
    );
}

#[test]
fn repair_723_absolve_and_catch_handler_joins_defer_when_mismatched_or_unknown() {
    // Blocker #4 false-reject & false-accept repros on `absolve` (both operand positions).
    let abs_valid_rhs = solve_tensor_src(
        r#"
        fn run_valid(k: int) -> Tensor! {
            let t = zeros([3, k]) absolve |_| zeros([5, 4])!;
            zeros([2, 5])?.matmul(t)?
        }
        "#,
    )
    .unwrap();
    assert!(
        abs_valid_rhs.depend_stats().constraints_deferred >= 1,
        "{:?}",
        abs_valid_rhs.depend_stats()
    );

    let abs_valid_lhs = solve_tensor_src(
        r#"
        fn run_valid(k: int) -> Tensor! {
            let t = zeros([2, k]) absolve |_| zeros([2, 5])!;
            t.matmul(zeros([5, 4])?)?
        }
        "#,
    )
    .unwrap();
    assert!(
        abs_valid_lhs.depend_stats().constraints_deferred >= 1,
        "{:?}",
        abs_valid_lhs.depend_stats()
    );

    let abs_checked = solve_tensor_src(
        r#"
        fn run_checked(k: int) -> Tensor! {
            let a = zeros([2, 3])?;
            let t = zeros([3, k]) absolve |_| zeros([5, 4])!;
            a.matmul(t)?
        }
        "#,
    )
    .unwrap();
    assert!(
        abs_checked.depend_stats().constraints_deferred >= 1,
        "mismatched absolve handler must defer matmul to runtime: {:?}",
        abs_checked.depend_stats()
    );

    // Non-closure handler and closure with early `return` must fall back to Dynamic.
    let abs_fn_handler = solve_tensor_src(
        r#"
        fn mk_fallback(_e: any) -> Tensor { zeros([5, 4])! }
        fn run_fn_handler(k: int) -> Tensor! {
            let t = zeros([3, k]) absolve mk_fallback;
            zeros([2, 5])?.matmul(t)?
        }
        "#,
    )
    .unwrap();
    assert!(abs_fn_handler.depend_stats().constraints_deferred >= 1);

    let abs_early_return = solve_tensor_src(
        r#"
        fn run_early_ret(k: int, alt: bool) -> Tensor! {
            let t = zeros([3, k]) absolve |_| {
                if alt {
                    return zeros([5, 4])!;
                }
                zeros([3, k])!
            };
            zeros([2, 5])?.matmul(t)?
        }
        "#,
    )
    .unwrap();
    assert!(abs_early_return.depend_stats().constraints_deferred >= 1);

    // Dynamic lhs + static handler must also degrade to Dynamic (never fabricate handler shape).
    let abs_dyn_lhs = solve_tensor_src(
        r#"
        fn run_dyn_lhs(maybe_t: Tensor!) -> Tensor! {
            let t = maybe_t absolve |_| zeros([5, 4])!;
            zeros([2, 3])?.matmul(t)?
        }
        "#,
    )
    .unwrap();
    assert!(abs_dyn_lhs.depend_stats().constraints_deferred >= 1);

    // `catch` (bare, bound, and `try ... catch`) with mismatched tensor shapes or int values.
    let catch_all = solve_tensor_src(
        r#"
        fn run_catch(k: int, ok: bool) -> Tensor! {
            let t1 = zeros([3, k]) catch zeros([5, 4])!;
            let t2 = zeros([3, k]) catch |_e| zeros([5, 4])!;
            let t3 = try { zeros([3, k])? } catch zeros([5, 4])!;
            let n = try {
                if !ok { raise "e"; }
                3
            } catch 5;
            let _ = zeros([2, 5])?.matmul(t1)?;
            let _ = zeros([2, 5])?.matmul(t2)?;
            let _ = zeros([2, 5])?.matmul(t3)?;
            zeros([2, 5])?.matmul(zeros([n, 4])?)?
        }
        "#,
    )
    .unwrap();
    assert!(
        catch_all.depend_stats().constraints_deferred >= 4,
        "expected dynamic deferrals across catch forms: {:?}",
        catch_all.depend_stats()
    );
}

#[test]
fn repair_723_absolve_and_catch_preserve_static_positives_and_negatives() {
    // Matching concrete, symbolic, and `where`-equal shapes stay static (`constraints_deferred == 0`).
    let ok = solve_tensor_src(
        r#"
        fn run_same(m: int, a: int, b: int, n: int) -> Tensor!
            where a == b
        {
            let x = zeros([m, a]) absolve |_| ones([m, b])!;
            let w = zeros([b, n]) catch ones([a, n])!;
            let y = zeros([m, a]) catch |e| { raise e; };
            let z = try { raise "always" } catch zeros([b, n])!;
            let _ = y.matmul(z)?;
            x.matmul(w)?
        }
        "#,
    )
    .unwrap();
    assert_eq!(
        ok.depend_stats().constraints_deferred,
        0,
        "matching/diverging handler shapes should stay static: {:?}",
        ok.depend_stats()
    );

    // Real static negatives are preserved for matching shapes, diverging handlers/bodies, and
    // internal handler bugs.
    let err_abs_same = solve_tensor_err(
        r#"
        fn bad() -> Tensor! {
            let t = zeros([2, 3]) absolve |_| ones([2, 3])!;
            t.matmul(zeros([5, 4])?)?
        }
        "#,
    );
    assert!(
        err_abs_same.contains("incompatible shapes"),
        "got: {err_abs_same}"
    );

    let err_catch_same = solve_tensor_err(
        r#"
        fn bad() -> Tensor! {
            let t = zeros([2, 3]) catch ones([2, 3])!;
            t.matmul(zeros([5, 4])?)?
        }
        "#,
    );
    assert!(
        err_catch_same.contains("incompatible shapes"),
        "got: {err_catch_same}"
    );

    let err_catch_div = solve_tensor_err(
        r#"
        fn bad() -> Tensor! {
            let t = zeros([2, 3]) catch |e| raise e;
            t.matmul(zeros([5, 4])?)?
        }
        "#,
    );
    assert!(
        err_catch_div.contains("incompatible shapes"),
        "got: {err_catch_div}"
    );

    let err_try_div_body = solve_tensor_err(
        r#"
        fn bad() -> Tensor! {
            let t = try { raise "always" } catch zeros([5, 4])!;
            zeros([2, 3])?.matmul(t)?
        }
        "#,
    );
    assert!(
        err_try_div_body.contains("incompatible shapes"),
        "got: {err_try_div_body}"
    );

    let err_inside_handler = solve_tensor_err(
        r#"
        fn bad(k: int) -> Tensor! {
            zeros([2, k]) absolve |_| zeros([2, 3])!.matmul(zeros([5, 4])!)!
        }
        "#,
    );
    assert!(
        err_inside_handler.contains("incompatible shapes"),
        "got: {err_inside_handler}"
    );

    let err_inside_catch = solve_tensor_err(
        r#"
        fn bad(k: int) -> Tensor! {
            zeros([2, k]) catch zeros([2, 3])!.matmul(zeros([5, 4])!)!
        }
        "#,
    );
    assert!(
        err_inside_catch.contains("incompatible shapes"),
        "got: {err_inside_catch}"
    );
}
