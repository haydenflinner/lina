//! Regression unit tests for #703 dependent elaboration repairs:
//! - Bounded normalization & elimination of O(2^N) doubling blowup (`+`, `-`, `*`)
//! - Collision-free structural atom keys & DSU affine substitution
//! - Loop mutation pre-invalidation, outer/global mutation invalidation, assignment LHS checking
//! - Reachable `where` shape contracts on `Tensor`-returning callees & negative index guards
//! - Dynamic `[Tensor]` lists in `cat`/`stack` (`cram-kit.lina` control) vs literal `[]` rejection
//! - `infer_slice`/`infer_unfold` symbolic bounds, `infer_broadcast` `where a == 1`, `where a == -1`
//! - `view.rs` generic struct instantiation, `open_bytes` / `open_bytes_evolved` schema compatibility,
//!   and full RFC 8259 JSON number/escape parsing.

use crate::{
    Result, Solver,
    components::Ty,
    depend::{
        core::{
            ElabCtx, EvalBudget, EvalLimits, Evidence, Level, Neutral, NormError, PureBinaryOp,
            Val, affine_diff_const, eval_binary, val_node_count,
        },
        shape::{
            check_non_negative_dims, infer_broadcast, infer_reshape, infer_slice, infer_unfold,
        },
        view::{
            ZcField, ZcFieldKind, ZcSchemaInfo, check_open_schema_compat,
            check_struct_matches_schema_with_args, parse_schema_json,
        },
    },
};
use parse::{Parser, lex::Lexer};

const TENSOR_STUB_PRELUDE: &str = r#"
struct Tensor {}
fn zeros(dims: [int]) -> Tensor { Tensor {} }
fn ones(dims: [int]) -> Tensor { Tensor {} }
fn cat(ts: [Tensor], dim: int) -> Tensor { Tensor {} }
fn stack(ts: [Tensor], dim: int) -> Tensor { Tensor {} }
impl Tensor {
    fn matmul(self, other: Tensor) -> Tensor { Tensor {} }
    fn reshape(self, dims: [int]) -> Tensor { Tensor {} }
    fn slice(self, dim: int, start: int, end: int) -> Tensor { Tensor {} }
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
            "depend_repair_703.lina",
            std::sync::Arc::<str>::from(owned.as_str()),
        ),
    );
    solver.set_sources(sources);
    let ast = Parser::new(Lexer::new(owned, 0, "depend_repair_703.lina".to_string()))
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
fn bounded_norm_no_exponential_doubling_add_and_mul() {
    let mut ctx = ElabCtx::default();
    let k = ctx.push_param(Some("k".into()), Val::sort_int());

    // 30 repeated doublings (`s_{i+1} = s_i + s_i`) must stay O(1) in AST nodes and O(N) in steps.
    let mut cur = k.clone();
    let mut total_steps = 0usize;
    for _ in 0..30 {
        let mut budget = EvalBudget::new(EvalLimits::default());
        cur = eval_binary(PureBinaryOp::Add, cur.clone(), cur, &ctx.metas, &mut budget).unwrap();
        total_steps += budget.steps;
        assert!(
            val_node_count(&cur) <= 8,
            "doubled symbolic value grew unexpectedly: {} nodes",
            val_node_count(&cur)
        );
    }
    assert!(
        total_steps < 600,
        "doubling normalization used too many steps: {total_steps}"
    );
    let mut budget = EvalBudget::new(EvalLimits::default());
    let expected = eval_binary(
        PureBinaryOp::Mul,
        Val::Int(1i64 << 30),
        k.clone(),
        &ctx.metas,
        &mut budget,
    )
    .unwrap();
    assert_eq!(ctx.prove_eq(&cur, &expected).unwrap(), Some(true));

    // Repeated squaring (`s_{i+1} = s_i * s_i`) must fail cleanly on the node budget instead of
    // growing exponentially past degree/node limits.
    let mut sq = k;
    let mut hit_cap = false;
    for _ in 0..20 {
        let mut step_budget = EvalBudget::new(EvalLimits::default());
        match eval_binary(
            PureBinaryOp::Mul,
            sq.clone(),
            sq.clone(),
            &ctx.metas,
            &mut step_budget,
        ) {
            Ok(next) => {
                assert!(val_node_count(&next) <= 128);
                sq = next;
            }
            Err(NormError::StepBudgetExceeded { .. }) => {
                hit_cap = true;
                break;
            }
            Err(other) => panic!("unexpected error during repeated squaring: {other:?}"),
        }
    }
    assert!(hit_cap, "repeated squaring must trigger bounded cap cleanly");
}

#[test]
fn bounded_norm_sub_collapse_atom_keys_and_depth_70_sum() {
    let mut ctx = ElabCtx::default();
    let k = ctx.push_param(Some("k".into()), Val::sort_int());
    let p = ctx.push_param(Some("p".into()), Val::sort_int());

    // `k - (k + 1)` collapses directly to `Val::Int(-1)`.
    let mut budget = EvalBudget::new(EvalLimits::default());
    let k_plus_1 =
        eval_binary(PureBinaryOp::Add, k.clone(), Val::Int(1), &ctx.metas, &mut budget).unwrap();
    let diff = eval_binary(PureBinaryOp::Sub, k.clone(), k_plus_1, &ctx.metas, &mut budget).unwrap();
    assert_eq!(diff, Val::Int(-1));

    // Structural atom keys must never collide between `Proj(Var(0), "0")` and `Fst(Var(0))`,
    // or between `Proj(Var(0), "a.b")` and `Proj(Proj(Var(0), "a"), "b")`.
    let proj_zero = Val::Neu(Neutral::Proj(Box::new(Neutral::Var(Level(0))), "0".into()));
    let fst_var = Val::Neu(Neutral::Fst(Box::new(Neutral::Var(Level(0)))));
    assert_eq!(affine_diff_const(&proj_zero, &fst_var), None);

    let proj_dot = Val::Neu(Neutral::Proj(Box::new(Neutral::Var(Level(0))), "a.b".into()));
    let nested_proj = Val::Neu(Neutral::Proj(
        Box::new(Neutral::Proj(Box::new(Neutral::Var(Level(0))), "a".into())),
        "b".into(),
    ));
    assert_eq!(affine_diff_const(&proj_dot, &nested_proj), None);

    // 70-term sums of `k` and `p` stay depth-2 compact and prove equal under `where k == p`.
    ctx.assume_eq(k.clone(), p.clone());
    let mut sum_k = k.clone();
    let mut sum_p = p.clone();
    for _ in 0..69 {
        let mut b1 = EvalBudget::new(ctx.limits);
        sum_k = eval_binary(PureBinaryOp::Add, sum_k, k.clone(), &ctx.metas, &mut b1).unwrap();
        let mut b2 = EvalBudget::new(ctx.limits);
        sum_p = eval_binary(PureBinaryOp::Add, sum_p, p.clone(), &ctx.metas, &mut b2).unwrap();
    }
    assert!(val_node_count(&sum_k) <= 8);
    assert_eq!(ctx.prove_eq(&sum_k, &sum_p).unwrap(), Some(true));
}

#[test]
fn bounded_norm_solver_e2e_doubling_chains_stay_fast() {
    let mut add_lines = String::from("fn double_chain(k: int) -> int {\n    let s0 = k;\n");
    for i in 1..=30 {
        add_lines.push_str(&format!("    let s{i} = s{} + s{};\n", i - 1, i - 1));
    }
    add_lines.push_str("    s30\n}\n");
    let solver_plain = solve_src(&add_lines).unwrap();
    assert!(
        solver_plain.depend_stats().elapsed_us < 250_000,
        "non-dependent doubling chain took too long: {:?}",
        solver_plain.depend_stats()
    );

    let mut tensor_lines = String::from("fn tensor_chain(k: int) -> Tensor {\n    let s0 = k;\n");
    for i in 1..=30 {
        tensor_lines.push_str(&format!("    let s{i} = s{} + s{};\n", i - 1, i - 1));
    }
    tensor_lines.push_str("    zeros([2, s30]).matmul(zeros([s30, 3]))\n}\n");
    let solver_tensor = solve_tensor_src(&tensor_lines).unwrap();
    assert!(
        solver_tensor.depend_stats().elapsed_us < 250_000,
        "tensor doubling chain took too long: {:?}",
        solver_tensor.depend_stats()
    );

    let mut mul_lines = String::from("fn mul_chain(k: int) -> int {\n    let s0 = k;\n");
    for i in 1..=22 {
        mul_lines.push_str(&format!("    let s{i} = s{} * s{};\n", i - 1, i - 1));
    }
    mul_lines.push_str("    s22\n}\n");
    let solver_mul = solve_src(&mul_lines).unwrap();
    assert!(
        solver_mul.depend_stats().elapsed_us < 250_000,
        "mul squaring chain took too long: {:?}",
        solver_mul.depend_stats()
    );
}

#[test]
fn dsu_affine_substitution_broadcast_nonneg_7d_reshape_and_slice_bounds() {
    let mut ctx = ElabCtx::default();
    let m = ctx.push_param(Some("m".into()), Val::sort_int());
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    ctx.assume_eq(a.clone(), b.clone());

    let mut budget = EvalBudget::new(ctx.limits);
    let a_plus_1 =
        eval_binary(PureBinaryOp::Add, a.clone(), Val::Int(1), &ctx.metas, &mut budget).unwrap();
    let b_plus_1 =
        eval_binary(PureBinaryOp::Add, b.clone(), Val::Int(1), &ctx.metas, &mut budget).unwrap();
    let b_plus_2 =
        eval_binary(PureBinaryOp::Add, b.clone(), Val::Int(2), &ctx.metas, &mut budget).unwrap();
    assert_eq!(ctx.prove_eq(&a_plus_1, &b_plus_1).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&a_plus_1, &b_plus_2).unwrap(), Some(false));

    let reshaped = infer_reshape(
        &ctx,
        &Evidence::Static(vec![m.clone(), a.clone()]),
        &Evidence::Static(vec![b.clone(), m.clone()]),
    );
    assert!(reshaped.is_ok(), "where a == b must prove [m, a] -> [b, m]");

    // Broadcast-by-1 under `where one_dim == 1`.
    let one_dim = ctx.push_param(Some("one_dim".into()), Val::sort_int());
    ctx.assume_eq(one_dim.clone(), Val::Int(1));
    let bc = infer_broadcast(
        &ctx,
        &Evidence::Static(vec![one_dim, Val::Int(4)]),
        &Evidence::Static(vec![Val::Int(3), Val::Int(4)]),
        "+",
    )
    .unwrap();
    assert_eq!(bc, Evidence::Static(vec![Val::Int(3), Val::Int(4)]));

    // Non-negativity under `where neg_dim == -1`.
    let neg_dim = ctx.push_param(Some("neg_dim".into()), Val::sort_int());
    ctx.assume_eq(neg_dim.clone(), Val::Int(-1));
    assert_eq!(ctx.known_int(&neg_dim), Some(-1));
    assert!(check_non_negative_dims(&[neg_dim, Val::Int(4)], &ctx, "zeros").is_err());

    // 7-D symbolic reshape succeeds under raised monomial degree cap.
    let d: Vec<Val> = (0..7)
        .map(|i| ctx.push_param(Some(format!("d{i}")), Val::sort_int()))
        .collect();
    let rev: Vec<Val> = d.iter().rev().cloned().collect();
    assert!(infer_reshape(&ctx, &Evidence::Static(d), &Evidence::Static(rev)).is_ok());

    // `infer_slice` & `infer_unfold` respect `where two == 2` and never fabricate static proof for
    // unproved symbolic extents.
    let two = ctx.push_param(Some("two".into()), Val::sort_int());
    let unk = ctx.push_param(Some("unk".into()), Val::sort_int());
    ctx.assume_eq(two.clone(), Val::Int(2));
    assert!(
        infer_slice(
            &ctx,
            &Evidence::Static(vec![two.clone(), m.clone()]),
            Some(0),
            Some(0),
            Some(100),
        )
        .is_err()
    );
    assert_eq!(
        infer_slice(
            &ctx,
            &Evidence::Static(vec![two.clone(), m.clone()]),
            Some(0),
            Some(0),
            Some(2),
        )
        .unwrap(),
        Evidence::Static(vec![Val::Int(2), m.clone()])
    );
    assert!(
        !infer_slice(
            &ctx,
            &Evidence::Static(vec![unk, m.clone()]),
            Some(0),
            Some(0),
            Some(2),
        )
        .unwrap()
        .is_static()
    );
    assert!(
        infer_unfold(
            &ctx,
            &Evidence::Static(vec![two, m]),
            Some(0),
            Some(5),
            Some(1),
        )
        .is_err()
    );
}

#[test]
fn loop_outer_mutations_and_assign_lhs_soundness() {
    // Valid dynamic `while` loop mutating int dim and tensor binding after use must NOT falsely
    // reject and must defer the mutated binding to Dynamic.
    let loop_solver = solve_tensor_src(
        r#"
        fn loop_mut_valid() -> Tensor {
            let x = 3;
            let y = zeros([2, 3]);
            let out = zeros([2, 4]);
            let i = 0;
            while i < 2 {
                if i == 1 {
                    out = zeros([2, 5]).matmul(zeros([x, 4]));
                    out = y.matmul(zeros([5, 4]));
                }
                x = 5;
                y = zeros([2, 5]);
                i = i + 1;
            }
            out
        }
        "#,
    )
    .unwrap();
    assert!(
        loop_solver.depend_stats().constraints_deferred >= 1,
        "loop-mutated bindings must defer to Dynamic: {:?}",
        loop_solver.depend_stats()
    );

    // Non-mutated mismatch inside loop STILL fails at compile time.
    let err_loop_static = solve_tensor_err(
        r#"
        fn loop_static_bad() -> Tensor {
            let y = zeros([2, 3]);
            let i = 0;
            while i < 2 {
                let _ = y.matmul(zeros([5, 4]));
                i = i + 1;
            }
            y
        }
        "#,
    );
    assert!(
        err_loop_static.contains("incompatible shapes"),
        "got: {err_loop_static}"
    );

    // Module-level `let g` mutated by helper `fn bump()` (directly and transitively) is invalidated
    // on call and inside other functions, avoiding both stale static proofs and false rejects.
    let outer_solver = solve_tensor_src(
        r#"
        let g = 3;
        fn bump() { g = 5; }
        fn wrap() { bump(); }
        wrap();
        let a = zeros([2, 5]);
        let b = zeros([g, 4]);
        let _c = a.matmul(b);
        "#,
    )
    .unwrap();
    assert!(
        outer_solver.depend_stats().constraints_deferred >= 1,
        "outer global mutated by callee must defer to Dynamic: {:?}",
        outer_solver.depend_stats()
    );

    // Assignment LHS index expression is checked (catches invalid matmul in LHS).
    let err_lhs = solve_tensor_err(
        r#"
        let arr = [0, 1, 2];
        arr[zeros([2, 3]).matmul(zeros([5, 4])).shape()[0]] = 99;
        "#,
    );
    assert!(err_lhs.contains("incompatible shapes"), "got: {err_lhs}");
}

#[test]
fn callee_where_contracts_and_dynamic_cat_lists() {
    // `Tensor`-returning callee's `where` contract is enforced at call sites.
    let err_concrete = solve_tensor_err(
        r#"
        fn forward(x: Tensor, w: Tensor) -> Tensor
            where x.shape()[1] == w.shape()[0]
        {
            x.matmul(w)
        }
        let _ = forward(zeros([2, 3]), zeros([5, 4]));
        "#,
    );
    assert!(
        err_concrete.contains("shape contract violated"),
        "got: {err_concrete}"
    );

    // Unguarded distinct rigid symbols at a `where` call site are rejected just like `matmul`.
    let err_sym = solve_tensor_err(
        r#"
        fn forward(x: Tensor, w: Tensor) -> Tensor
            where x.shape()[1] == w.shape()[0]
        {
            x.matmul(w)
        }
        fn caller(m: int, k: int, p: int, n: int) -> Tensor {
            forward(zeros([m, k]), zeros([p, n]))
        }
        "#,
    );
    assert!(
        err_sym.contains("cannot prove `where` shape contract"),
        "got: {err_sym}"
    );

    // Dynamic Tensor inputs remain accepted (no false rejection).
    solve_tensor_src(
        r#"
        fn forward(x: Tensor, w: Tensor) -> Tensor
            where x.shape()[1] == w.shape()[0]
        {
            x.matmul(w)
        }
        fn dyn_caller(x: Tensor, w: Tensor) -> Tensor {
            forward(x, w)
        }
        "#,
    )
    .unwrap();

    // Dynamic `[Tensor]` lists in `cat`/`stack` (as in `cram-kit.lina`) are deferred, not rejected
    // as empty lists, while literal `cat([], 0)` is still rejected statically.
    let cat_dyn = solve_tensor_src(
        r#"
        fn join_all(parts: [Tensor]) -> Tensor {
            let _ = stack(parts, 0);
            cat(parts, 0)
        }
        "#,
    )
    .unwrap();
    assert!(cat_dyn.depend_stats().constraints_deferred >= 2);

    let err_empty = solve_tensor_err("let _ = cat([], 0);");
    assert!(
        err_empty.contains("requires at least one tensor"),
        "got: {err_empty}"
    );
}

#[test]
fn view_json_rfc8259_generic_structs_and_open_schema_compat() {
    // Floats, scientific notation, `\b`/`\f`, and `\uXXXX` (including surrogate pairs) parse cleanly.
    let raw = r#"{"name":"Tick","version":1,"scale":1.5,"eps":2.5e-3,"neg":-0.25,"note":"\u0041\b\f\uD83D\uDE00","fields":[{"name":"seq","type":"int","nullable":false}]}"#;
    let parsed = parse_schema_json(raw).expect("valid RFC 8259 schema JSON must parse");
    assert_eq!(parsed.name, "Tick");
    assert_eq!(parsed.version, 1);
    assert_eq!(parsed.fields.len(), 1);

    // Non-integer version and malformed escapes still fail.
    assert!(
        parse_schema_json(
            r#"{"name":"Tick","version":1.5,"fields":[{"name":"seq","type":"int"}]}"#
        )
        .is_err()
    );
    assert!(
        parse_schema_json(
            r#"{"name":"Tick","version":1,"bad":"\uD800","fields":[{"name":"seq","type":"int"}]}"#
        )
        .is_err()
    );

    // Generic struct instantiation (`struct Wrap<T> { seq: T }` with `[Ty::Int]` vs `[Ty::Str]`).
    let solver = solve_src("struct Wrap<T> { seq: T }").unwrap();
    let wrap_id = solver
        .adts
        .iter()
        .find_map(|(id, adt)| (adt.name == "Wrap").then_some(id))
        .expect("Wrap struct registered");
    let schema_int = ZcSchemaInfo {
        name: "Wrap".into(),
        version: 1,
        fields: vec![ZcField {
            name: "seq".into(),
            ty: ZcFieldKind::Int,
            nullable: false,
        }],
    };
    assert!(check_struct_matches_schema_with_args(&solver, wrap_id, &[Ty::Int], &schema_int).is_ok());
    assert!(
        check_struct_matches_schema_with_args(&solver, wrap_id, &[Ty::Str], &schema_int).is_err()
    );

    // Exact and evolved open schema compatibility checks.
    let schema_str = ZcSchemaInfo {
        name: "Wrap".into(),
        version: 2,
        fields: vec![ZcField {
            name: "seq".into(),
            ty: ZcFieldKind::Str,
            nullable: false,
        }],
    };
    let schema_v2_ok = ZcSchemaInfo {
        name: "Wrap".into(),
        version: 2,
        fields: vec![
            ZcField {
                name: "seq".into(),
                ty: ZcFieldKind::Int,
                nullable: false,
            },
            ZcField {
                name: "extra".into(),
                ty: ZcFieldKind::Str,
                nullable: true,
            },
        ],
    };
    assert!(
        check_open_schema_compat(
            &Evidence::Static(schema_int.clone()),
            &Evidence::Static(schema_v2_ok.clone()),
            false
        )
        .is_err()
    );
    assert!(
        check_open_schema_compat(
            &Evidence::Static(schema_int.clone()),
            &Evidence::Static(schema_v2_ok),
            true
        )
        .is_ok()
    );
    assert!(
        check_open_schema_compat(
            &Evidence::Static(schema_int),
            &Evidence::Static(schema_str),
            true
        )
        .is_err()
    );
}
