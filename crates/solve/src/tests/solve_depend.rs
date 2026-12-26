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
