//! Unit and solver-integration tests for dependent elaboration (`crate::depend`).
//!
//! Covers:
//! - Shared stratified NbE core (`core.rs`): no `Type : Type`, De Bruijn beta/eta, affine
//!   symbolic normalization, fuel/depth bounds, unification + occurs check, `Evidence::Dynamic`
//! - Symbolic & concrete shape inference (`shape.rs`): `matmul`, `cat`, `t`, `reshape`, `dot`,
//!   `stack`, broadcasting, `squeeze`, `permute`, `slice`, `unfold`, positive & compile-fail
//! - External zero-copy schema & layout derivation (`view.rs`): unchanged unannotated structs across
//!   both `"capnp_rel"` and `"arrow_col"`, accessor checks, malformed JSON, evolution limits
//! - Relational query output schema inference (`rel.rs`): `DataFrame` & `Sqlite` parity,
//!   allowlist checks, identifier validation, duplicate/missing/wrong-type rejection, dynamic cases

use crate::{
    Result, Solver,
    depend::{
        core::{
            CoreTerm, ElabCtx, ElabError, EvalBudget, EvalLimits, Evidence, IndexSort, MetaTable,
            NormError, PureBinaryOp, SurfTerm, UnifyError, Universe, Val, eval_binary, format_val,
            normalize, unify,
        },
        rel::{
            RelColKind, RelPredicateInfo, RelQueryPlan, RelSchema, check_rel_query,
            infer_rel_output_schema, is_valid_rel_ident, parse_sqlite_create_tables,
        },
        shape::{
            format_shape, infer_broadcast, infer_cat, infer_dot, infer_flatten, infer_matmul,
            infer_permute, infer_reshape, infer_slice, infer_squeeze, infer_stack, infer_transpose,
            infer_unfold,
        },
        view::{
            ZcField, ZcFieldKind, ZcLayoutKind, ZcSchemaInfo, ZcViewInfo, check_evolved_layout,
            check_struct_matches_schema, check_view_accessor, parse_schema_json, validate_schema,
        },
    },
};
use parse::{Parser, lex::Lexer};
use std::collections::BTreeMap;

fn solve_src(src: &str) -> Result<Solver> {
    let mut solver = Solver::new();
    let owned = Box::leak(Box::new(src.to_string()));
    let mut sources = std::collections::HashMap::new();
    sources.insert(
        0,
        miette::NamedSource::new("depend_test.lina", std::sync::Arc::<str>::from(owned.as_str())),
    );
    solver.set_sources(sources);
    let ast = Parser::new(Lexer::new(owned, 0, "depend_test.lina".to_string()))
        .try_into_ast()
        .unwrap();
    solver.solve(&ast)?;
    Ok(solver)
}

// ── Core NbE / stratified universe tests ─────────────────────────────────────

#[test]
fn core_rejects_type_in_type_and_enforces_finite_levels() {
    let mut ctx = ElabCtx::default();
    assert!(matches!(
        ctx.infer(&SurfTerm::Name("Type".into())),
        Err(ElabError::Norm(NormError::TypeInTypeForbidden))
    ));
    let u0 = Universe::Index(IndexSort::Nat).type_of().unwrap();
    let u1 = u0.type_of().unwrap();
    assert_eq!(u0, Universe::Ty(0));
    assert_eq!(u1, Universe::Ty(1));
    assert!(matches!(
        Universe::Ty(crate::depend::core::MAX_UNIVERSE_LEVEL).type_of(),
        Err(NormError::UniverseOverflow(_))
    ));
}

#[test]
fn core_normalizes_bounded_terms_and_catches_fuel_and_depth_exhaustion() {
    let mut tm = CoreTerm::IntLit(0);
    for _ in 0..32 {
        tm = CoreTerm::Binary {
            op: PureBinaryOp::Add,
            lhs: Box::new(tm),
            rhs: Box::new(CoreTerm::IntLit(1)),
        };
    }
    let metas = MetaTable::new();
    let (nf, steps) = normalize(&vec![], &tm, &metas, EvalLimits::default()).unwrap();
    assert_eq!(nf, CoreTerm::IntLit(32));
    assert!(steps > 0 && steps < EvalLimits::default().max_steps);

    let err = normalize(
        &vec![],
        &tm,
        &metas,
        EvalLimits {
            max_steps: 4,
            max_depth: 64,
        },
    )
    .unwrap_err();
    assert!(matches!(err, NormError::StepBudgetExceeded { limit: 4 }));

    let err = normalize(
        &vec![],
        &tm,
        &metas,
        EvalLimits {
            max_steps: 1000,
            max_depth: 3,
        },
    )
    .unwrap_err();
    assert!(matches!(err, NormError::DepthExceeded { limit: 3 }));
}

#[test]
fn core_unification_and_occurs_check() {
    let mut metas = MetaTable::new();
    let mut budget = EvalBudget::new(EvalLimits::default());
    let m = metas.fresh();
    unify(
        0,
        &Val::Seq(vec![Val::Meta(m), Val::Int(8)]),
        &Val::Seq(vec![Val::Int(4), Val::Int(8)]),
        &mut metas,
        &mut budget,
    )
    .unwrap();
    assert_eq!(format_val(&metas.force(Val::Meta(m))), "4");

    let loop_m = metas.fresh();
    assert!(matches!(
        unify(
            0,
            &Val::Meta(loop_m),
            &Val::Seq(vec![Val::Meta(loop_m)]),
            &mut metas,
            &mut budget
        ),
        Err(UnifyError::OccursCheck(_))
    ));
}

// ── Shape inference tests ────────────────────────────────────────────────────

#[test]
fn shape_symbolic_matmul_cat_transpose_reshape_and_affine_equiv() {
    let mut ctx = ElabCtx::default();
    let m = ctx.push_param(Some("m".into()), Val::sort_int());
    let k = ctx.push_param(Some("k".into()), Val::sort_int());
    let n = ctx.push_param(Some("n".into()), Val::sort_int());

    let x = Evidence::Static(vec![m.clone(), k.clone()]);
    let w = Evidence::Static(vec![k.clone(), n.clone()]);
    let y = infer_matmul(&ctx, &x, &w).unwrap();
    assert_eq!(format_shape(y.as_static().unwrap(), &ctx), "[m, n]");

    let yt = infer_transpose(&ctx, &y).unwrap();
    assert_eq!(format_shape(yt.as_static().unwrap(), &ctx), "[n, m]");

    // m * k == k * m via sorted monomial normalization.
    let restored = infer_reshape(&ctx, &yt, &y).unwrap();
    assert_eq!(format_shape(restored.as_static().unwrap(), &ctx), "[m, n]");

    // `cat` sums along the concatenated symbolic axis.
    let c = infer_cat(&ctx, &[y.clone(), y.clone()], Some(0)).unwrap();
    assert_eq!(format_shape(c.as_static().unwrap(), &ctx), "[m + m, n]");

    // `stack` inserts literal count axis.
    let st = infer_stack(&ctx, &[y.clone(), y.clone()], Some(0)).unwrap();
    assert_eq!(format_shape(st.as_static().unwrap(), &ctx), "[2, m, n]");

    // Affine commutativity: [b, a + b] × [b + a, n] -> [b, n].
    let mut budget = EvalBudget::new(ctx.limits);
    let ab = eval_binary(PureBinaryOp::Add, m.clone(), n.clone(), &ctx.metas, &mut budget).unwrap();
    let ba = eval_binary(PureBinaryOp::Add, n.clone(), m.clone(), &ctx.metas, &mut budget).unwrap();
    let left = Evidence::Static(vec![k.clone(), ab]);
    let right = Evidence::Static(vec![ba, n.clone()]);
    let out = infer_matmul(&ctx, &left, &right).unwrap();
    assert_eq!(format_shape(out.as_static().unwrap(), &ctx), "[k, n]");

    // Batched matmul broadcasts leading dims.
    let b1 = Evidence::Static(vec![Val::Int(1), m.clone(), k.clone()]);
    let b2 = Evidence::Static(vec![Val::Int(4), k, n.clone()]);
    let bout = infer_matmul(&ctx, &b1, &b2).unwrap();
    assert_eq!(format_shape(bout.as_static().unwrap(), &ctx), "[4, m, n]");

    // 1-D dot & flatten.
    let v = Evidence::Static(vec![Val::Int(5)]);
    assert_eq!(
        infer_dot(&ctx, &v, &v).unwrap(),
        Evidence::Static(vec![Val::Int(1)])
    );
    let flat = infer_flatten(&ctx, &Evidence::Static(vec![Val::Int(2), Val::Int(3)])).unwrap();
    assert_eq!(flat, Evidence::Static(vec![Val::Int(6)]));
}

#[test]
fn shape_rejects_incompatible_and_unguarded_and_preserves_dynamic() {
    let mut ctx = ElabCtx::default();
    let m = ctx.push_param(Some("m".into()), Val::sort_int());
    let k = ctx.push_param(Some("k".into()), Val::sort_int());
    let p = ctx.push_param(Some("p".into()), Val::sort_int());
    let n = ctx.push_param(Some("n".into()), Val::sort_int());

    // Concrete mismatch.
    let a = Evidence::Static(vec![Val::Int(2), Val::Int(3)]);
    let b = Evidence::Static(vec![Val::Int(4), Val::Int(5)]);
    let err = infer_matmul(&ctx, &a, &b).unwrap_err();
    assert!(err.msg.contains("3") && err.msg.contains("4"), "{err:?}");

    // Rank-1 matmul rejected (matches vm::tensor::matmul).
    let r1 = Evidence::Static(vec![Val::Int(3)]);
    assert!(infer_matmul(&ctx, &r1, &r1).is_err());

    // Distinct unguarded rigid symbols rejected with helpful diagnostic.
    let sx = Evidence::Static(vec![m.clone(), k.clone()]);
    let sw = Evidence::Static(vec![p.clone(), n.clone()]);
    assert!(infer_matmul(&ctx, &sx, &sw).is_err());

    // Once a guard assumes `k == p`, the exact same matmul succeeds.
    ctx.assume_eq(k.clone(), p.clone());
    let ok = infer_matmul(&ctx, &sx, &sw).unwrap();
    assert_eq!(format_shape(ok.as_static().unwrap(), &ctx), "[m, n]");

    // Provably unequal offset `k` vs `k + 1` always rejected.
    let mut budget = EvalBudget::new(ctx.limits);
    let k1 = eval_binary(PureBinaryOp::Add, k.clone(), Val::Int(1), &ctx.metas, &mut budget).unwrap();
    let sw_bad = Evidence::Static(vec![k1, n]);
    assert!(infer_matmul(&ctx, &sx, &sw_bad).is_err());

    // `cat`, `reshape`, `permute`, `squeeze`, `slice`, `unfold`, broadcast compile-fail cases.
    assert!(
        infer_cat(
            &ctx,
            &[
                Evidence::Static(vec![Val::Int(2), Val::Int(3)]),
                Evidence::Static(vec![Val::Int(2), Val::Int(5)]),
            ],
            Some(0),
        )
        .is_err()
    );
    assert!(
        infer_reshape(
            &ctx,
            &Evidence::Static(vec![Val::Int(6)]),
            &Evidence::Static(vec![Val::Int(4)]),
        )
        .is_err()
    );
    assert!(
        infer_permute(
            &ctx,
            &Evidence::Static(vec![Val::Int(2), Val::Int(2)]),
            Some(&[0, 0]),
        )
        .is_err()
    );
    assert!(
        infer_squeeze(
            &ctx,
            &Evidence::Static(vec![Val::Int(2), Val::Int(3)]),
            Some(1),
        )
        .is_err()
    );
    assert!(
        infer_slice(
            &ctx,
            &Evidence::Static(vec![Val::Int(4)]),
            Some(0),
            Some(2),
            Some(9),
        )
        .is_err()
    );
    assert!(
        infer_unfold(
            &ctx,
            &Evidence::Static(vec![Val::Int(4)]),
            Some(0),
            Some(5),
            Some(1),
        )
        .is_err()
    );
    assert!(
        infer_broadcast(
            &ctx,
            &Evidence::Static(vec![Val::Int(2)]),
            &Evidence::Static(vec![Val::Int(3)]),
            ">",
        )
        .is_err()
    );

    // Dynamic input never fabricates static output shape.
    let dyn_in = Evidence::dynamic("cli arg");
    assert!(!infer_matmul(&ctx, &a, &dyn_in).unwrap().is_static());
    assert!(!infer_cat(&ctx, &[a, dyn_in], Some(0)).unwrap().is_static());
}

// ── Zero-copy external schema & layout tests ─────────────────────────────────

fn tick_schema() -> ZcSchemaInfo {
    ZcSchemaInfo {
        name: "Tick".into(),
        version: 1,
        fields: vec![
            ZcField { name: "seq".into(), ty: ZcFieldKind::Int, nullable: false },
            ZcField { name: "price".into(), ty: ZcFieldKind::Float, nullable: false },
            ZcField { name: "qty".into(), ty: ZcFieldKind::Int, nullable: false },
            ZcField { name: "sym".into(), ty: ZcFieldKind::Str, nullable: false },
        ],
    }
}

#[test]
fn zc_view_validates_unannotated_struct_and_both_layouts() {
    let solver = solve_src(
        "struct Tick { seq: int, price: float, qty: int, sym: str }
         struct BadName { seq: int, price: float, count: int, sym: str }
         struct BadType { seq: int, price: float, qty: str, sym: str }
         struct BadNull { seq: int?, price: float, qty: int, sym: str }",
    )
    .unwrap();
    let schema = tick_schema();
    validate_schema(&schema).unwrap();

    let find_adt = |name: &str| {
        solver
            .adts
            .iter()
            .find(|(_, a)| a.name == name)
            .map(|(id, _)| id)
            .unwrap()
    };

    check_struct_matches_schema(&solver, find_adt("Tick"), &schema).unwrap();
    assert!(check_struct_matches_schema(&solver, find_adt("BadName"), &schema).is_err());
    assert!(check_struct_matches_schema(&solver, find_adt("BadType"), &schema).is_err());
    assert!(check_struct_matches_schema(&solver, find_adt("BadNull"), &schema).is_err());

    // Both existing layouts accepted; unknown layout rejected.
    assert_eq!(ZcLayoutKind::parse("capnp_rel").unwrap(), ZcLayoutKind::CapnpRel);
    assert_eq!(ZcLayoutKind::parse("arrow_col").unwrap(), ZcLayoutKind::ArrowCol);
    assert!(ZcLayoutKind::parse("parquet_v9").is_err());

    // Evolution allowed only on `capnp_rel`.
    assert!(check_evolved_layout(&Evidence::Static(ZcLayoutKind::CapnpRel)).is_ok());
    assert!(check_evolved_layout(&Evidence::Static(ZcLayoutKind::ArrowCol)).is_err());

    // View accessor checks match schema for both layouts.
    for layout in [ZcLayoutKind::CapnpRel, ZcLayoutKind::ArrowCol] {
        let view = ZcViewInfo {
            schema: Evidence::Static(schema.clone()),
            layout: Evidence::Static(layout),
            evolved: false,
            borrowed: true,
            requires_runtime_byte_check: true,
        };
        assert!(check_view_accessor(&view, "sum_int", "qty").is_ok());
        assert!(check_view_accessor(&view, "sum_float", "price").is_ok());
        assert!(check_view_accessor(&view, "get_str_bytes", "sym").is_ok());
        assert!(check_view_accessor(&view, "find_int", "seq").is_ok());
        assert!(check_view_accessor(&view, "get_int", "sym").is_err());
        assert!(check_view_accessor(&view, "sum_int", "price").is_err());
        assert!(check_view_accessor(&view, "get_int", "missing").is_err());
    }

    // Dynamic schema defers accessor checks without fabricating static proof.
    let dyn_view = ZcViewInfo {
        schema: Evidence::dynamic("runtime json"),
        layout: Evidence::dynamic("cli arg"),
        evolved: false,
        borrowed: true,
        requires_runtime_byte_check: true,
    };
    assert!(check_view_accessor(&dyn_view, "get_int", "anything").is_ok());
    assert!(dyn_view.requires_runtime_byte_check);
}

#[test]
fn zc_schema_json_accepts_valid_and_rejects_malformed() {
    let valid = r#"{"name":"Tick","version":1,"fields":[{"name":"seq","type":"int","nullable":false},{"name":"sym","type":"str","nullable":true}]}"#;
    let parsed = parse_schema_json(valid).unwrap();
    assert_eq!(parsed.name, "Tick");
    assert_eq!(parsed.fields.len(), 2);
    assert!(parsed.fields[1].nullable);

    assert!(parse_schema_json("{").is_err());
    assert!(parse_schema_json(r#"{"name":"","version":1,"fields":[]}"#).is_err());
    assert!(parse_schema_json(r#"{"name":"X","version":1,"fields":[{"name":"a","type":"bogus"}]}"#).is_err());
    assert!(parse_schema_json(r#"{"name":"X","version":1,"fields":[{"name":"a","type":"int"},{"name":"a","type":"str"}]}"#).is_err());
}

// ── Relational query schema inference & parity tests ─────────────────────────

#[test]
fn rel_infers_matching_schema_for_dataframe_and_sqlite_and_rejects_errors() {
    let tables = parse_sqlite_create_tables(
        "CREATE TABLE sales(owner INTEGER, region TEXT, product TEXT, amount INTEGER);
         INSERT INTO sales VALUES (1,'East','Tea',10);",
    );
    assert_eq!(tables.len(), 1);
    assert_eq!(tables[0].0, "sales");
    let sql_src = &tables[0].1;

    let mut frame_cols = BTreeMap::new();
    frame_cols.insert("owner".into(), RelColKind::Int);
    frame_cols.insert("region".into(), RelColKind::Str);
    frame_cols.insert("product".into(), RelColKind::Str);
    frame_cols.insert("amount".into(), RelColKind::Int);
    let df_src = RelSchema {
        cols: frame_cols,
        closed: true,
    };
    assert_eq!(&df_src, sql_src);

    let make_plan = |table: Evidence<String>, src: Evidence<RelSchema>| RelQueryPlan {
        table_name: table,
        source_schema: src,
        filters: vec![
            RelPredicateInfo {
                columns: Evidence::Static(vec!["owner".into()]),
                expected_kind: RelColKind::Int,
            },
            RelPredicateInfo {
                columns: Evidence::Static(vec!["product".into(), "amount".into()]),
                expected_kind: RelColKind::Unknown,
            },
        ],
        // Finite enum-driven allowlist set.
        key_columns: Evidence::Static(vec!["region".into(), "product".into()]),
        label: "label".into(),
        metrics: vec![
            ("total".into(), "sum".into(), "amount".into()),
            ("peak".into(), "max".into(), "amount".into()),
        ],
        order: vec!["label".into()],
        has_dynamic_order: false,
    };

    let df_out = check_rel_query(&make_plan(
        Evidence::Static("<frame>".into()),
        Evidence::Static(df_src.clone()),
    ))
    .unwrap();
    let sq_out = check_rel_query(&make_plan(
        Evidence::Static("sales".into()),
        Evidence::Static(sql_src.clone()),
    ))
    .unwrap();
    assert_eq!(df_out.schema, sq_out.schema);
    assert!(!df_out.requires_runtime_check);
    assert!(!sq_out.requires_runtime_check);

    let fs = infer_rel_output_schema("label", &[("total".into(), "sum".into(), "amount".into())]);
    assert!(fs.closed);
    assert_eq!(fs.cols.len(), 2);

    // Reject unknown sort column.
    let mut bad_sort = make_plan(Evidence::Static("sales".into()), Evidence::Static(sql_src.clone()));
    bad_sort.order = vec!["nonexistent".into()];
    assert!(check_rel_query(&bad_sort).is_err());

    // Reject case-insensitive duplicate output column.
    let mut dup_col = make_plan(Evidence::Static("sales".into()), Evidence::Static(sql_src.clone()));
    dup_col.metrics.push(("LABEL".into(), "min".into(), "amount".into()));
    assert!(check_rel_query(&dup_col).is_err());

    // Reject non-str group key.
    let mut bad_key = make_plan(Evidence::Static("sales".into()), Evidence::Static(sql_src.clone()));
    bad_key.key_columns = Evidence::Static(vec!["amount".into()]);
    assert!(check_rel_query(&bad_key).is_err());

    // Reject non-int aggregate column.
    let mut bad_agg = make_plan(Evidence::Static("sales".into()), Evidence::Static(sql_src.clone()));
    bad_agg.metrics = vec![("bad".into(), "sum".into(), "region".into())];
    assert!(check_rel_query(&bad_agg).is_err());

    // Reject SQL injection table identifier.
    assert!(!is_valid_rel_ident("order] UNION SELECT 1 --"));
    let mut bad_tbl = make_plan(
        Evidence::Static("sales; DROP TABLE sales".into()),
        Evidence::Static(sql_src.clone()),
    );
    bad_tbl.source_schema = Evidence::dynamic("untrusted");
    assert!(check_rel_query(&bad_tbl).is_err());

    // Dynamic column choice stays honest and marks `requires_runtime_check = true`.
    let mut dyn_key = make_plan(Evidence::Static("sales".into()), Evidence::Static(sql_src.clone()));
    dyn_key.key_columns = Evidence::dynamic("cli arg");
    let dyn_out = check_rel_query(&dyn_key).unwrap();
    assert!(dyn_out.requires_runtime_check);
    assert_eq!(dyn_out.schema, sq_out.schema);
}

#[test]
fn depend_stats_records_cost_on_ordinary_program() {
    let solver = solve_src("let x = 2 + 3; let y = x * 4;").unwrap();
    // Ordinary programs still solve cleanly and incur negligible overhead.
    let stats = solver.depend_stats();
    assert!(stats.bindings_tracked >= 2, "{stats:?}");
    assert!(stats.elapsed_us < 100_000, "{stats:?}");
}

// ── Rollback-DSU transitive equality & scoping tests ─────────────────────────

const TENSOR_STUB_PRELUDE: &str = r#"
struct Tensor {}
fn zeros(dims: [int]) -> Tensor { Tensor {} }
fn ones(dims: [int]) -> Tensor { Tensor {} }
fn cat(ts: [Tensor], dim: int) -> Tensor { Tensor {} }
fn stack(ts: [Tensor], dim: int) -> Tensor { Tensor {} }
fn runtime_dim() -> int { 7 }
impl Tensor {
    fn matmul(self, other: Tensor) -> Tensor { Tensor {} }
    fn dot(self, other: Tensor) -> Tensor { Tensor {} }
    fn t(self) -> Tensor { Tensor {} }
    fn reshape(self, dims: [int]) -> Tensor { Tensor {} }
    fn squeeze(self, dim: int) -> Tensor { Tensor {} }
    fn shape(self) -> [int] { [] }
    fn rank(self) -> int { 0 }
}
"#;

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
fn dsu_elab_ctx_chains_reverse_affine_and_arbitrary_length() {
    let mut ctx = ElabCtx::default();
    let n = 256;
    let vars: Vec<Val> = (0..n)
        .map(|i| ctx.push_param(Some(format!("v{i}")), Val::sort_int()))
        .collect();

    // Forward chain of length 256: v0 == v1 == ... == v255.
    for i in 0..n - 1 {
        assert!(ctx.try_assume_eq(vars[i].clone(), vars[i + 1].clone()));
    }
    assert_eq!(ctx.prove_eq(&vars[0], &vars[n - 1]).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&vars[n - 1], &vars[0]).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&vars[13], &vars[240]).unwrap(), Some(true));

    // Shape inference exercises transitive DSU equality across `matmul`, `reshape`, `squeeze`.
    let x = Evidence::Static(vec![vars[0].clone(), vars[1].clone()]);
    let w = Evidence::Static(vec![vars[n - 1].clone(), vars[2].clone()]);
    let y = infer_matmul(&ctx, &x, &w).unwrap();
    assert_eq!(format_shape(y.as_static().unwrap(), &ctx), "[v0, v2]");

    let r_src = Evidence::Static(vec![vars[0].clone()]);
    let r_dst = Evidence::Static(vec![vars[n - 1].clone()]);
    assert!(infer_reshape(&ctx, &r_src, &r_dst).is_ok());

    // Reverse-inserted chain in a fresh scope: u127 == u126 == ... == u0.
    ctx.with_scope(|ctx| {
        let rev: Vec<Val> = (0..128)
            .map(|i| ctx.push_param(Some(format!("u{i}")), Val::sort_int()))
            .collect();
        for i in (0..127).rev() {
            assert!(ctx.try_assume_eq(rev[i].clone(), rev[i + 1].clone()));
        }
        assert_eq!(ctx.prove_eq(&rev[0], &rev[127]).unwrap(), Some(true));
        assert_eq!(ctx.prove_eq(&rev[127], &rev[0]).unwrap(), Some(true));
        // Still completely disjoint from the outer `v` chain.
        assert_eq!(ctx.prove_eq(&rev[0], &vars[0]).unwrap(), None);

        // Bridge `squeeze` through a chain to literal `1`.
        assert!(ctx.try_assume_eq(rev[127].clone(), Val::Int(1)));
        let sq = infer_squeeze(
            ctx,
            &Evidence::Static(vec![vars[0].clone(), rev[0].clone()]),
            Some(1),
        )
        .unwrap();
        assert_eq!(format_shape(sq.as_static().unwrap(), ctx), "[v0]");
    });

    // Transitivity across NbE/affine equivalences (`a + b == b + a`, `(z + m) - m == z`, `m * k == k * m`).
    ctx.with_scope(|ctx| {
        let a = ctx.push_param(Some("a".into()), Val::sort_int());
        let b = ctx.push_param(Some("b".into()), Val::sort_int());
        let x = ctx.push_param(Some("x".into()), Val::sort_int());
        let y = ctx.push_param(Some("y".into()), Val::sort_int());
        let z = ctx.push_param(Some("z".into()), Val::sort_int());
        let m = ctx.push_param(Some("m".into()), Val::sort_int());
        let k = ctx.push_param(Some("k".into()), Val::sort_int());
        let u = ctx.push_param(Some("u".into()), Val::sort_int());
        let v = ctx.push_param(Some("v".into()), Val::sort_int());

        let mut budget = EvalBudget::new(ctx.limits);
        let ab = eval_binary(PureBinaryOp::Add, a.clone(), b.clone(), &ctx.metas, &mut budget).unwrap();
        let ba = eval_binary(PureBinaryOp::Add, b, a, &ctx.metas, &mut budget).unwrap();
        let zm = eval_binary(PureBinaryOp::Add, z.clone(), m.clone(), &ctx.metas, &mut budget).unwrap();
        let zm_m = eval_binary(PureBinaryOp::Sub, zm, m.clone(), &ctx.metas, &mut budget).unwrap();
        let mk = eval_binary(PureBinaryOp::Mul, m.clone(), k.clone(), &ctx.metas, &mut budget).unwrap();
        let km = eval_binary(PureBinaryOp::Mul, k, m, &ctx.metas, &mut budget).unwrap();

        assert!(ctx.try_assume_eq(x.clone(), ab));
        assert!(ctx.try_assume_eq(ba, y.clone()));
        assert!(ctx.try_assume_eq(y, zm_m));
        assert_eq!(ctx.prove_eq(&x, &z).unwrap(), Some(true));
        assert_eq!(ctx.prove_eq(&z, &x).unwrap(), Some(true));

        assert!(ctx.try_assume_eq(u.clone(), mk));
        assert!(ctx.try_assume_eq(km, v.clone()));
        assert_eq!(ctx.prove_eq(&u, &v).unwrap(), Some(true));

        // Compound Seq / Pair / Record structural congruence using DSU classes.
        let seq1 = Val::Seq(vec![x.clone(), u.clone()]);
        let seq2 = Val::Seq(vec![z.clone(), v.clone()]);
        assert_eq!(ctx.prove_eq(&seq1, &seq2).unwrap(), Some(true));
        let pair1 = Val::Pair(Box::new(x), Box::new(u));
        let pair2 = Val::Pair(Box::new(z), Box::new(v));
        assert_eq!(ctx.prove_eq(&pair1, &pair2).unwrap(), Some(true));
    });
}

#[test]
fn dsu_elab_ctx_nested_scopes_siblings_shadowing_and_failed_speculation() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let c = ctx.push_param(Some("c".into()), Val::sort_int());
    let d = ctx.push_param(Some("d".into()), Val::sort_int());

    ctx.assume_eq(a.clone(), b.clone());
    assert_eq!(ctx.prove_eq(&a, &b).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&a, &c).unwrap(), None);

    // Nested scopes: 3 levels deep with incremental rollback.
    let cp1 = ctx.checkpoint();
    ctx.assume_eq(b.clone(), c.clone());
    assert_eq!(ctx.prove_eq(&a, &c).unwrap(), Some(true));
    let cp2 = ctx.checkpoint();
    ctx.assume_eq(c.clone(), d.clone());
    assert_eq!(ctx.prove_eq(&a, &d).unwrap(), Some(true));
    ctx.rollback(cp2);
    assert_eq!(ctx.prove_eq(&a, &d).unwrap(), None);
    assert_eq!(ctx.prove_eq(&a, &c).unwrap(), Some(true));
    ctx.rollback(cp1);
    assert_eq!(ctx.prove_eq(&a, &c).unwrap(), None);
    assert_eq!(ctx.prove_eq(&a, &b).unwrap(), Some(true));

    // Sibling scopes (`then` vs `else`): assumptions never bleed across siblings.
    ctx.with_scope(|ctx| {
        ctx.assume_eq(b.clone(), c.clone());
        assert_eq!(ctx.prove_eq(&a, &c).unwrap(), Some(true));
    });
    ctx.with_scope(|ctx| {
        assert_eq!(ctx.prove_eq(&a, &c).unwrap(), None);
        ctx.assume_eq(b.clone(), d.clone());
        assert_eq!(ctx.prove_eq(&a, &d).unwrap(), Some(true));
    });
    assert_eq!(ctx.prove_eq(&a, &c).unwrap(), None);
    assert_eq!(ctx.prove_eq(&a, &d).unwrap(), None);

    // Shadowing by same binder name keeps distinct de Bruijn levels & binder generations.
    ctx.with_scope(|ctx| {
        let shadowed_a = ctx.push_param(Some("a".into()), Val::sort_int());
        assert_eq!(ctx.prove_eq(&shadowed_a, &b).unwrap(), None);
        assert_eq!(ctx.prove_eq(&shadowed_a, &a).unwrap(), None);
        ctx.assume_eq(shadowed_a.clone(), d.clone());
        assert_eq!(ctx.prove_eq(&shadowed_a, &d).unwrap(), Some(true));
        assert_eq!(ctx.prove_eq(&a, &d).unwrap(), None);
    });

    // Bare `pop()` + `push_param()` reuses the numeric Level slot, yet unique binder generation
    // prevents stale equality facts from aliasing the new binder.
    let reused_old = ctx.push_param(Some("tmp".into()), Val::sort_int());
    ctx.assume_eq(a.clone(), reused_old.clone());
    assert_eq!(ctx.prove_eq(&b, &reused_old).unwrap(), Some(true));
    ctx.pop();
    let reused_new = ctx.push_param(Some("tmp".into()), Val::sort_int());
    assert_eq!(reused_old, reused_new); // same numeric Level
    assert_eq!(ctx.prove_eq(&b, &reused_new).unwrap(), None);
    ctx.pop();

    // Failed speculation rolls back binders, metas, and DSU facts completely.
    let pre_size = ctx.size();
    let pre_facts = ctx.assumed_fact_count();
    let m0 = ctx.metas.fresh();
    let spec_res: std::result::Result<(), &'static str> = ctx.try_speculate(|ctx| {
        let _extra = ctx.push_param(Some("spec".into()), Val::sort_int());
        let mut budget = EvalBudget::new(ctx.limits);
        ctx.metas.solve(m0, Val::Int(42), &mut budget).unwrap();
        ctx.assume_eq(b.clone(), c.clone());
        ctx.assume_eq(c.clone(), d.clone());
        assert_eq!(ctx.prove_eq(&a, &d).unwrap(), Some(true));
        Err("speculation rejected")
    });
    assert_eq!(spec_res, Err("speculation rejected"));
    assert_eq!(ctx.size(), pre_size);
    assert_eq!(ctx.assumed_fact_count(), pre_facts);
    assert_eq!(ctx.metas.get(m0), None);
    assert_eq!(ctx.prove_eq(&a, &c).unwrap(), None);
    assert_eq!(ctx.prove_eq(&a, &d).unwrap(), None);

    // Nested speculation: inner fails and rolls back, outer commits cleanly.
    let outer_ok: std::result::Result<(), &'static str> = ctx.try_speculate(|ctx| {
        ctx.assume_eq(b.clone(), c.clone());
        let inner: std::result::Result<(), &'static str> = ctx.try_speculate(|ctx| {
            ctx.assume_eq(c.clone(), d.clone());
            assert_eq!(ctx.prove_eq(&a, &d).unwrap(), Some(true));
            Err("inner failed")
        });
        assert!(inner.is_err());
        assert_eq!(ctx.prove_eq(&a, &d).unwrap(), None);
        assert_eq!(ctx.prove_eq(&a, &c).unwrap(), Some(true));
        Ok(())
    });
    assert!(outer_ok.is_ok());
    assert_eq!(ctx.prove_eq(&a, &c).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&a, &d).unwrap(), None);
}

#[test]
fn dsu_elab_ctx_contradictions_and_unrelated_unknowns_never_promoted() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let k = ctx.push_param(Some("k".into()), Val::sort_int());
    let u = ctx.push_param(Some("u".into()), Val::sort_int());
    let v = ctx.push_param(Some("v".into()), Val::sort_int());

    // Direct ground contradiction refused.
    assert!(!ctx.try_assume_eq(Val::Int(2), Val::Int(3)));
    assert_eq!(ctx.prove_eq(&Val::Int(2), &Val::Int(3)).unwrap(), Some(false));

    // Direct affine contradiction refused (`k == k + 1`).
    let mut budget = EvalBudget::new(ctx.limits);
    let k1 = eval_binary(PureBinaryOp::Add, k.clone(), Val::Int(1), &ctx.metas, &mut budget).unwrap();
    assert!(!ctx.try_assume_eq(k.clone(), k1.clone()));
    assert_eq!(ctx.prove_eq(&k, &k1).unwrap(), Some(false));

    // Transitive ground contradiction: `a == 2`, `a == b`, `b == 3` must refuse `b == 3`.
    ctx.with_scope(|ctx| {
        assert!(ctx.try_assume_eq(a.clone(), Val::Int(2)));
        assert!(ctx.try_assume_eq(a.clone(), b.clone()));
        assert!(!ctx.try_assume_eq(b.clone(), Val::Int(3)));
        assert_eq!(ctx.prove_eq(&Val::Int(2), &Val::Int(3)).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&a, &Val::Int(3)).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&b, &Val::Int(3)).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&b, &Val::Int(2)).unwrap(), Some(true));
        // Unrelated unknowns remain strictly `None`.
        assert_eq!(ctx.prove_eq(&u, &v).unwrap(), None);
    });

    // Cross-class ground merge contradiction: `a == 2`, `b == 3`, `a == b`.
    ctx.with_scope(|ctx| {
        assert!(ctx.try_assume_eq(a.clone(), Val::Int(2)));
        assert!(ctx.try_assume_eq(b.clone(), Val::Int(3)));
        assert!(!ctx.try_assume_eq(a.clone(), b.clone()));
        assert_eq!(ctx.prove_eq(&a, &b).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&Val::Int(2), &Val::Int(3)).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&u, &v).unwrap(), None);
    });

    // Transitive affine-offset contradiction: `a == k`, `a == b`, `b == k + 1`.
    ctx.with_scope(|ctx| {
        assert!(ctx.try_assume_eq(a.clone(), k.clone()));
        assert!(ctx.try_assume_eq(a.clone(), b.clone()));
        // Querying un-interned `k + 1` against `b` (in class `{a, b, k}`) refutes immediately.
        assert_eq!(ctx.prove_eq(&b, &k1).unwrap(), Some(false));
        assert!(!ctx.try_assume_eq(b.clone(), k1.clone()));
        assert_eq!(ctx.prove_eq(&k, &k1).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&b, &k1).unwrap(), Some(false));
    });

    // Cross-class affine-offset contradiction: `a == k`, `b == k + 1`, `a == b`.
    ctx.with_scope(|ctx| {
        assert!(ctx.try_assume_eq(a.clone(), k.clone()));
        assert!(ctx.try_assume_eq(b.clone(), k1.clone()));
        assert!(!ctx.try_assume_eq(a.clone(), b.clone()));
        assert_eq!(ctx.prove_eq(&a, &b).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&u, &v).unwrap(), None);
    });
}

#[test]
fn dsu_elab_ctx_meta_invalidation_and_budgets() {
    let mut ctx = ElabCtx::default();
    let a = ctx.push_param(Some("a".into()), Val::sort_int());
    let b = ctx.push_param(Some("b".into()), Val::sort_int());
    let c = ctx.push_param(Some("c".into()), Val::sort_int());

    let m0 = ctx.metas.fresh();
    let m1 = ctx.metas.fresh();
    let m2 = ctx.metas.fresh();
    let m3 = ctx.metas.fresh();

    // Unrelated unsolved metas are never conflated.
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &Val::Meta(m1)).unwrap(), None);
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &a).unwrap(), None);

    // Meta participates in transitive chain, then is solved -> invalidates and rebuilds DSU.
    ctx.assume_eq(Val::Meta(m0), a.clone());
    ctx.assume_eq(a.clone(), b.clone());
    assert_eq!(ctx.prove_eq(&Val::Meta(m0), &b).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&b, &Val::Int(7)).unwrap(), None);

    let mut budget = EvalBudget::new(ctx.limits);
    ctx.metas.solve(m0, Val::Int(7), &mut budget).unwrap();
    assert_eq!(ctx.prove_eq(&b, &Val::Int(7)).unwrap(), Some(true));
    assert_eq!(ctx.prove_eq(&b, &Val::Int(8)).unwrap(), Some(false));

    // Re-solving / overwriting `m0` invalidates the previous solution `7` cleanly.
    ctx.metas.solve(m0, Val::Int(9), &mut budget).unwrap();
    assert_eq!(ctx.prove_eq(&b, &Val::Int(7)).unwrap(), Some(false));
    assert_eq!(ctx.prove_eq(&b, &Val::Int(9)).unwrap(), Some(true));

    // Meta solved to a rigid variable bridges into the variable's class.
    ctx.with_scope(|ctx| {
        ctx.assume_eq(Val::Meta(m1), c.clone());
        let mut budget = EvalBudget::new(ctx.limits);
        ctx.metas.solve(m1, Val::Int(9), &mut budget).unwrap();
        assert_eq!(ctx.prove_eq(&c, &b).unwrap(), Some(true));
    });

    // Meta inside arithmetic expression (`?m2 + 1 == c`) resolves once `?m2 = 4`.
    ctx.with_scope(|ctx| {
        let mut budget = EvalBudget::new(ctx.limits);
        let m2_plus_1 = eval_binary(
            PureBinaryOp::Add,
            Val::Meta(m2),
            Val::Int(1),
            &ctx.metas,
            &mut budget,
        )
        .unwrap();
        ctx.assume_eq(m2_plus_1, c.clone());
        assert_eq!(ctx.prove_eq(&c, &Val::Int(5)).unwrap(), None);
        ctx.metas.solve(m2, Val::Int(4), &mut budget).unwrap();
        assert_eq!(ctx.prove_eq(&c, &Val::Int(5)).unwrap(), Some(true));
    });

    // Meta solved to a value that conflicts with an earlier assumption never promotes contradiction.
    ctx.with_scope(|ctx| {
        assert!(ctx.try_assume_eq(Val::Meta(m3), Val::Int(3)));
        let mut budget = EvalBudget::new(ctx.limits);
        ctx.metas.solve(m3, Val::Int(5), &mut budget).unwrap();
        assert_eq!(ctx.prove_eq(&Val::Meta(m3), &Val::Int(3)).unwrap(), Some(false));
        assert_eq!(ctx.prove_eq(&Val::Int(3), &Val::Int(5)).unwrap(), Some(false));
    });

    // Tight step budget returns `Err(NormError::StepBudgetExceeded)` cleanly.
    let mut tight = ElabCtx::new(EvalLimits {
        max_steps: 2,
        max_depth: 64,
    });
    let x = tight.push_param(Some("x".into()), Val::sort_int());
    let y = tight.push_param(Some("y".into()), Val::sort_int());
    let mut loose = ElabCtx::default();
    let _ = loose.push_param(Some("x".into()), Val::sort_int());
    let _ = loose.push_param(Some("y".into()), Val::sort_int());
    let mut big_ctx = ElabCtx::new(EvalLimits {
        max_steps: 2048,
        max_depth: 64,
    });
    let chain: Vec<Val> = (0..64)
        .map(|i| big_ctx.push_param(Some(format!("c{i}")), Val::sort_int()))
        .collect();
    for i in 0..63 {
        big_ctx.assume_eq(chain[i].clone(), chain[i + 1].clone());
    }
    big_ctx.limits = EvalLimits {
        max_steps: 2,
        max_depth: 64,
    };
    assert!(matches!(
        big_ctx.prove_eq(&chain[0], &chain[63]),
        Err(NormError::StepBudgetExceeded { limit: 2 })
    ));
    let _ = (x, y);
}

#[test]
fn dsu_elab_ctx_matches_independent_semantic_oracle() {
    use std::collections::VecDeque;

    // Independent BFS-over-edge-list semantic equality oracle with ground constants 0..4 and
    // symbolic variables 4..14 (14 total terms: 0..4 are ground ints, 4..14 are rigid vars).
    #[derive(Clone)]
    struct SemOracle {
        edges: Vec<(usize, usize)>,
    }
    impl SemOracle {
        fn reachable(&self, s: usize) -> Vec<usize> {
            let mut vis = [false; 14];
            let mut q = VecDeque::new();
            vis[s] = true;
            q.push_back(s);
            let mut out = Vec::new();
            while let Some(u) = q.pop_front() {
                out.push(u);
                for &(x, y) in &self.edges {
                    let nxt = if x == u {
                        Some(y)
                    } else if y == u {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(v) = nxt
                        && !vis[v]
                    {
                        vis[v] = true;
                        q.push_back(v);
                    }
                }
            }
            out
        }
        fn ground_of(&self, s: usize) -> Option<usize> {
            self.reachable(s).into_iter().find(|&u| u < 4)
        }
        fn try_assume(&mut self, a: usize, b: usize) -> bool {
            if a == b {
                return true;
            }
            if let (Some(ga), Some(gb)) = (self.ground_of(a), self.ground_of(b))
                && ga != gb
            {
                return false;
            }
            if !self.reachable(a).contains(&b) {
                self.edges.push((a, b));
            }
            true
        }
        fn prove(&self, a: usize, b: usize) -> Option<bool> {
            if self.reachable(a).contains(&b) {
                return Some(true);
            }
            if let (Some(ga), Some(gb)) = (self.ground_of(a), self.ground_of(b)) {
                return Some(ga == gb);
            }
            None
        }
    }

    let mut ctx = ElabCtx::default();
    let mut terms = Vec::with_capacity(14);
    for g in 0..4 {
        terms.push(Val::Int(g as i64));
    }
    for v in 0..10 {
        terms.push(ctx.push_param(Some(format!("s{v}")), Val::sort_int()));
    }

    let mut oracle = SemOracle { edges: Vec::new() };
    let mut cps = vec![(ctx.checkpoint(), 0usize)];
    let mut seed: u64 = 0xDEADBEEF_695_CAFE;
    let mut next = || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        seed
    };

    for step in 0..500 {
        let op = next() % 100;
        if op < 55 {
            let a = (next() as usize) % 14;
            let b = (next() as usize) % 14;
            let got = ctx.try_assume_eq(terms[a].clone(), terms[b].clone());
            let want = oracle.try_assume(a, b);
            assert_eq!(got, want, "step {step} assume({a}, {b})");
        } else if op < 75 && cps.len() < 12 {
            cps.push((ctx.checkpoint(), oracle.edges.len()));
        } else if op < 95 && cps.len() > 1 {
            let pick = (next() as usize) % cps.len();
            let (ccp, elen) = cps[pick];
            ctx.rollback(ccp);
            oracle.edges.truncate(elen);
            cps.truncate(pick + 1);
        } else {
            let a = (next() as usize) % 14;
            let b = (next() as usize) % 14;
            assert_eq!(ctx.prove_eq(&terms[a], &terms[b]).unwrap(), oracle.prove(a, b));
        }

        if step % 25 == 0 {
            for i in 0..14 {
                for j in 0..14 {
                    assert_eq!(
                        ctx.prove_eq(&terms[i], &terms[j]).unwrap(),
                        oracle.prove(i, j),
                        "full matrix mismatch at step {step} pair ({i}, {j})"
                    );
                }
            }
        }
    }
}

#[test]
fn dsu_e2e_solver_where_and_guarded_chains_reverse_nested_else_shadowing_invalidation_dynamic() {
    // 1. Multi-hop `where` chain (forward, comma-separated and `&&`, plus reverse order).
    let ok_where = solve_tensor_src(
        r#"
        fn forward_chain(m: int, a: int, b: int, c: int, d: int, e: int, n: int) -> Tensor
            where a == b, b == c, c == d, d == e
        {
            let x = zeros([m, a]);
            let w = zeros([e, n]);
            x.matmul(w)
        }

        fn reverse_chain(m: int, a: int, b: int, c: int, d: int, e: int, n: int) -> Tensor
            where d == e && c == d && b == c && a == b
        {
            let x = zeros([m, e]);
            let w = zeros([a, n]);
            let y = x.matmul(w);
            let _r = zeros([a]).reshape([e]);
            y
        }

        fn affine_chain(m: int, a: int, b: int, x: int, y: int, n: int) -> Tensor
            where x == a + b, b + a == y
        {
            zeros([m, x]).matmul(zeros([y, n]))
        }

        fn squeeze_chain(m: int, a: int, b: int, c: int) -> Tensor
            where a == b, b == c, c == 1
        {
            zeros([m, a]).squeeze(1)
        }
        "#,
    )
    .unwrap();
    assert!(ok_where.depend_stats().constraints_proved >= 5);

    // 2. Programmatically generated 24-hop `where` chain exercising arbitrary length end-to-end.
    let mut params = vec!["m: int".to_string()];
    for i in 0..=24 {
        params.push(format!("v{i}: int"));
    }
    params.push("n: int".to_string());
    let where_preds: Vec<String> = (0..24).map(|i| format!("v{i} == v{}", i + 1)).collect();
    let long_chain_src = format!(
        "fn long_chain({}) -> Tensor where {} {{ zeros([m, v0]).matmul(zeros([v24, n])) }}",
        params.join(", "),
        where_preds.join(", ")
    );
    solve_tensor_src(&long_chain_src).unwrap();

    // 3. Guarded `if` chains (conjunctive `&&` and nested `if`s), plus `where` call-site contract.
    solve_tensor_src(
        r#"
        fn callee(x: Tensor, w: Tensor) -> Tensor
            where x.shape()[1] == w.shape()[0]
        {
            x.matmul(w)
        }

        fn guarded_conj(m: int, a: int, b: int, c: int, d: int, n: int) -> Tensor {
            let x = zeros([m, a]);
            let w = zeros([d, n]);
            if a == b && b == c && c == d {
                let _ = callee(x, w);
                x.matmul(w)
            } else {
                zeros([m, n])
            }
        }

        fn guarded_nested(m: int, a: int, b: int, c: int, d: int, n: int) -> Tensor {
            if a == b {
                if b == c {
                    if c == d {
                        let _ = zeros([m, a]).matmul(zeros([d, n]));
                    }
                }
                zeros([m, a]).matmul(zeros([b, n]))
            } else {
                zeros([m, n])
            }
        }
        "#,
    )
    .unwrap();

    // 4. Nested scope exit: inner `b == c` MUST NOT leak after inner `if` exits.
    let err_exit = solve_tensor_err(
        r#"
        fn leak_after_nested(m: int, a: int, b: int, c: int, n: int) -> Tensor {
            if a == b {
                if b == c {
                    let _ = zeros([m, a]).matmul(zeros([c, n]));
                }
                zeros([m, a]).matmul(zeros([c, n]))
            } else {
                zeros([m, n])
            }
        }
        "#,
    );
    assert!(
        err_exit.contains("cannot prove equal dimensions in `matmul`"),
        "{err_exit}"
    );

    // 5. `else` sibling MUST NOT see `then` guard facts.
    let err_else = solve_tensor_err(
        r#"
        fn leak_to_else(m: int, a: int, b: int, c: int, n: int) -> Tensor {
            if a == b && b == c {
                zeros([m, a]).matmul(zeros([c, n]))
            } else {
                zeros([m, a]).matmul(zeros([c, n]))
            }
        }
        "#,
    );
    assert!(
        err_else.contains("cannot prove equal dimensions in `matmul`"),
        "{err_else}"
    );

    // 6. `else if` sibling MUST NOT see earlier `if` branch facts.
    let err_elseif = solve_tensor_err(
        r#"
        fn leak_to_elseif(m: int, a: int, b: int, c: int, n: int) -> Tensor {
            if a == b {
                zeros([m, a]).matmul(zeros([b, n]))
            } else if b == c {
                zeros([m, a]).matmul(zeros([c, n]))
            } else {
                zeros([m, n])
            }
        }
        "#,
    );
    assert!(
        err_elseif.contains("cannot prove equal dimensions in `matmul`"),
        "{err_elseif}"
    );

    // 7. Shadowing in same block, nested block, and nested function MUST NOT inherit outer chain.
    let err_shadow_block = solve_tensor_err(
        r#"
        fn shadow_same_block(m: int, k: int, p: int, q: int, n: int) -> Tensor
            where k == p, p == q
        {
            let a = zeros([m, k]);
            let k = n;
            let b = zeros([k, n]);
            a.matmul(b)
        }
        "#,
    );
    assert!(
        err_shadow_block.contains("cannot prove equal dimensions in `matmul`"),
        "{err_shadow_block}"
    );

    let err_shadow_closure = solve_tensor_err(
        r#"
        fn outer_shadow(m: int, k: int, p: int, q: int, n: int) -> Tensor
            where k == p, p == q
        {
            let inner = |k: int, q: int| -> Tensor {
                zeros([2, k]).matmul(zeros([q, 2]))
            };
            inner(m, n)
        }
        "#,
    );
    assert!(
        err_shadow_closure.contains("cannot prove equal dimensions in `matmul`"),
        "{err_shadow_closure}"
    );

    // Top-level sibling function MUST NOT see earlier function's `where` chain after rollback.
    let err_sibling_fn = solve_tensor_err(
        r#"
        fn first_fn(m: int, k: int, p: int, q: int, n: int) -> Tensor
            where k == p, p == q
        {
            zeros([m, k]).matmul(zeros([q, n]))
        }

        fn second_fn(m: int, k: int, q: int, n: int) -> Tensor {
            zeros([m, k]).matmul(zeros([q, n]))
        }
        "#,
    );
    assert!(
        err_sibling_fn.contains("cannot prove equal dimensions in `matmul`"),
        "{err_sibling_fn}"
    );

    // Outer binding remains intact after nested shadowing block exits.
    solve_tensor_src(
        r#"
        fn outer_survives_shadow(m: int, k: int, p: int, q: int, n: int) -> Tensor
            where k == p, p == q
        {
            let a = zeros([m, k]);
            {
                let k = n;
                let _ = zeros([k, n]);
            }
            let b = zeros([q, n]);
            a.matmul(b)
        }
        "#,
    )
    .unwrap();

    // 8. Mutable invalidation: mutation inside `then` stays valid in `else` sibling, degrades to
    //    `Dynamic` after `if/else` (never fabricates static proof).
    let mut_solver = solve_tensor_src(
        r#"
        fn mutated_in_branch(flag: bool, m: int, k: int, p: int, q: int, n: int) -> Tensor
            where k == p, p == q
        {
            let x = k;
            if flag {
                x = n;
            } else {
                // `else` sibling still sees unmutated `x == k == p == q`.
                let _ = zeros([m, x]).matmul(zeros([q, n]));
            }
            // After `if/else`, `x` is invalidated to Dynamic -> deferred, never forged static.
            zeros([m, x]).matmul(zeros([q, n]))
        }
        "#,
    )
    .unwrap();
    assert!(
        mut_solver.depend_stats().constraints_deferred >= 1,
        "mutated binding after if/else must defer as dynamic: {:?}",
        mut_solver.depend_stats()
    );

    // 9. Contradictory guards MUST NOT promote contradictions into static proofs.
    let err_contra_direct = solve_tensor_err(
        r#"
        fn contra_direct() -> Tensor {
            if 2 == 3 {
                zeros([2, 2]).matmul(zeros([3, 2]))
            } else {
                zeros([2, 2])
            }
        }
        "#,
    );
    assert!(
        err_contra_direct.contains("incompatible shapes in `matmul`"),
        "{err_contra_direct}"
    );

    let err_contra_trans = solve_tensor_err(
        r#"
        fn contra_trans(m: int, a: int, b: int, n: int) -> Tensor
            where a == 2, a == b, b == 3
        {
            zeros([m, a]).matmul(zeros([3, n]))
        }
        "#,
    );
    assert!(
        err_contra_trans.contains("incompatible shapes in `matmul`"),
        "{err_contra_trans}"
    );

    // 10. Negative case: disconnected chains stay rejected.
    let err_disconnected = solve_tensor_err(
        r#"
        fn disconnected(m: int, a: int, b: int, c: int, d: int, n: int) -> Tensor
            where a == b, c == d
        {
            zeros([m, a]).matmul(zeros([d, n]))
        }
        "#,
    );
    assert!(
        err_disconnected.contains("cannot prove equal dimensions in `matmul`"),
        "{err_disconnected}"
    );

    // 11. Dynamic unknown: runtime value never enters DSU or promotes to static.
    let dyn_solver = solve_tensor_src(
        r#"
        fn dynamic_unknown(m: int, k: int, p: int, n: int) -> Tensor
            where k == p
        {
            let d = runtime_dim();
            if d == k {
                zeros([m, d]).matmul(zeros([p, n]))
            } else {
                zeros([m, n])
            }
        }
        "#,
    )
    .unwrap();
    assert!(
        dyn_solver.depend_stats().constraints_deferred >= 1,
        "dynamic unknown must stay deferred: {:?}",
        dyn_solver.depend_stats()
    );
}

#[test]
fn dsu_performance_evidence_long_chains_and_nested_scopes() {
    let start = std::time::Instant::now();

    // 1. 2,000-node chain: build in O(n log n) and run 2,000 end-to-end `prove_eq` queries
    //    within default `EvalLimits` (1024-step budget per query).
    let n = 2_000;
    let mut ctx = ElabCtx::default();
    let vars: Vec<Val> = (0..n)
        .map(|i| ctx.push_param(Some(format!("p{i}")), Val::sort_int()))
        .collect();
    for i in 0..n - 1 {
        assert!(ctx.try_assume_eq(vars[i].clone(), vars[i + 1].clone()));
    }
    for i in 0..n {
        assert_eq!(
            ctx.prove_eq(&vars[i], &vars[n - 1 - i]).unwrap(),
            Some(true)
        );
    }

    // 2. 500 nested checkpoint / union / query / rollback cycles over the 2,000-node base context
    //    (O(delta) rollback avoids cloning the 2,000-var environment or DSU).
    let extra_a = ctx.push_param(Some("ea".into()), Val::sort_int());
    let extra_b = ctx.push_param(Some("eb".into()), Val::sort_int());
    for _ in 0..500 {
        let cp = ctx.checkpoint();
        ctx.assume_eq(extra_a.clone(), vars[0].clone());
        ctx.assume_eq(extra_b.clone(), vars[n - 1].clone());
        assert_eq!(ctx.prove_eq(&extra_a, &extra_b).unwrap(), Some(true));
        ctx.rollback(cp);
        assert_eq!(ctx.prove_eq(&extra_a, &extra_b).unwrap(), None);
    }

    let elapsed = start.elapsed();
    eprintln!(
        "dsu_perf: 2000-node chain + 2000 prove_eq + 500 checkpoint/rollback cycles took {:.2} ms",
        elapsed.as_secs_f64() * 1000.0
    );
    // Generous ceiling even on unoptimized debug builds; rollback DSU completes in a few ms.
    assert!(
        elapsed.as_secs() < 5,
        "rollback DSU perf benchmark unexpectedly slow: {elapsed:?}"
    );
}
