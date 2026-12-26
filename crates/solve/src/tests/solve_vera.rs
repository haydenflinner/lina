//! Tests for Vera-inspired (Alasdair Allan, https://veralang.dev/) solver capabilities:
//! - Structured agent-first JSON diagnostics (`#r()` spec_ref + rationale + suggested_fix)
//! - `ensures` postcondition static discharge & static refutation (const-folding + linear intervals)
//! - First-class `Fx::INFERENCE` effect tracking & `needs`/`const` enforcement.

use api::{Library, NativeId};
use parse::{Parser, lex::Lexer};
use shared::Fx;

use crate::{Resolutions, Solver, components::Ty, report_to_agent_diagnostic, reports_to_json};

fn solve_with_inference_native(src: &str) -> (Solver, Vec<crate::Error>) {
    let mut solver = Solver::new();
    solver.declare_native_fn(
        "infer_mock".to_string(),
        vec![Some(Ty::Str)],
        vec![None],
        Some(Ty::Str),
        None,
        NativeId::from(999),
        None,
        None,
        String::new(),
        Some(Fx::INFERENCE),
        vec![false],
        false,
    );
    let (ast, mut errors) = Parser::new(Lexer::new(src, 0, "test.mim".into())).into_ast();
    if errors.is_empty()
        && let Err(e) = solver.solve_all(std::iter::once(&ast))
    {
        errors.push(e);
    }
    (solver, errors)
}

fn solve_plain(src: &str) -> (Solver, Vec<crate::Error>, Vec<miette::Report>) {
    let lib = Library::default();
    let loaded = crate::load_files([("test.mim", src)], &lib);
    (loaded.solver, loaded.errors, loaded.warnings)
}

// ---- 1. Structured JSON diagnostics ----

// r[verify lina.diag.json]
#[test]
fn json_diagnostic_schema_on_parse_error() {
    let src = "let x = 1 let y = 2;";
    let (_ast, errs) = Parser::new(Lexer::new(src, 0, "demo.mim".into())).into_ast();
    assert!(!errs.is_empty(), "expected parse error");
    let diag = report_to_agent_diagnostic(&errs[0]);
    assert_eq!(diag.severity, "error");
    assert_eq!(diag.code, "E0101");
    assert_eq!(diag.spec_ref.as_deref(), Some("lina.block.semicolon"));
    assert!(diag.span.is_some());
    let fix = diag.suggested_fix.as_ref().expect("expected concrete suggested_fix");
    assert_eq!(fix.replacement, ";");
    let json = diag.to_json();
    for key in [
        "\"code\":",
        "\"severity\":",
        "\"span\":",
        "\"message\":",
        "\"rationale\":",
        "\"spec_ref\":\"lina.block.semicolon\"",
        "\"suggested_fix\":",
    ] {
        assert!(json.contains(key), "missing {key} in {json}");
    }
}

// r[verify lina.diag.json]
#[test]
fn json_diagnostic_on_type_mismatch_and_float_div() {
    let (_s, errs, _) = solve_plain("let x: int = 1.5;");
    assert!(!errs.is_empty());
    let d = report_to_agent_diagnostic(&errs[0]);
    assert_eq!(d.code, "E0201");
    assert_eq!(d.spec_ref.as_deref(), Some("lina.let.type-fixed"));
    assert_eq!(
        d.suggested_fix.as_ref().map(|f| f.replacement.as_str()),
        Some(".to_int()")
    );

    let (_s2, errs2, _) = solve_plain("let q: int = 5 / 2;");
    assert!(!errs2.is_empty());
    let d2 = report_to_agent_diagnostic(&errs2[0]);
    assert_eq!(d2.code, "E0202");
    assert_eq!(d2.spec_ref.as_deref(), Some("lina.num.div"));
    assert_eq!(
        d2.suggested_fix.as_ref().map(|f| f.replacement.as_str()),
        Some("div")
    );
}

// r[verify lina.diag.json]
#[test]
fn json_diagnostic_on_where_and_ensures_violations() {
    let (_s, errs, _) = solve_plain(
        "fn pos(n: int) -> int where n > 0 { n }\nlet a = pos(-3);",
    );
    assert!(!errs.is_empty());
    let d = report_to_agent_diagnostic(&errs[0]);
    assert_eq!(d.code, "E0301");
    assert_eq!(d.spec_ref.as_deref(), Some("lina.contract.where"));
    assert!(d.rationale.contains("n > 0"));

    let (_s2, errs2, _) = solve_plain(
        "fn broken(x: int) -> int where x > 0 ensures result < 0 { x + 1 }",
    );
    assert!(!errs2.is_empty(), "expected static EnsuresViolation");
    let d2 = report_to_agent_diagnostic(&errs2[0]);
    assert_eq!(d2.code, "E0302");
    assert_eq!(d2.spec_ref.as_deref(), Some("lina.contract.ensures"));
    assert!(d2.suggested_fix.is_some());

    let envelope = reports_to_json(&errs2, &[], &[], 1);
    assert!(envelope.contains("\"ok\":false"));
    assert!(envelope.contains("\"error_count\":1"));
    assert!(envelope.contains("\"spec_ref\":\"lina.contract.ensures\""));
}

// r[verify lina.diag.json]
#[test]
fn json_diagnostic_on_unused_binding_warning() {
    let (_s, errs, warns) = solve_plain("fn f() -> int { let unused_var = 7; 1 }");
    assert!(errs.is_empty(), "{errs:?}");
    assert!(!warns.is_empty(), "expected UnusedBinding warning");
    let d = report_to_agent_diagnostic(&warns[0]);
    assert_eq!(d.code, "W0101");
    assert_eq!(d.severity, "warning");
    assert_eq!(d.spec_ref.as_deref(), Some("grade.usage.exact"));
    assert_eq!(
        d.suggested_fix.as_ref().map(|f| f.replacement.as_str()),
        Some("_unused_var")
    );
}

// ---- 2. `ensures` static discharge & refutation ----

// r[verify lina.contract.ensures]
#[test]
fn ensures_const_folding_discharges_and_refutes() {
    let (solver, errs, _) = solve_plain("fn forty_two() -> int ensures result == 42 { 40 + 2 }");
    assert!(errs.is_empty(), "{errs:?}");
    let res = Resolutions::from(solver);
    assert_eq!(res.discharged_ensures.len(), 1, "expected const ensures to discharge");

    let (_s2, errs2, _) = solve_plain("fn bad_const() -> int ensures result > 0 { -5 }");
    assert!(!errs2.is_empty(), "expected static EnsuresViolation");
    let d = report_to_agent_diagnostic(&errs2[0]);
    assert_eq!(d.code, "E0302");
}

// r[verify lina.contract.ensures]
#[test]
fn ensures_linear_interval_discharges_abs_and_where_propagation() {
    let src = r#"
fn my_abs(x: int) -> int ensures result >= 0 {
    if x < 0 { -x } else { x }
}

fn inc_pos(x: int) -> int where x >= 5 ensures result >= 6, result > x {
    x + 1
}
"#;
    let (solver, errs, _) = solve_plain(src);
    assert!(errs.is_empty(), "{errs:?}");
    let res = Resolutions::from(solver);
    assert_eq!(
        res.discharged_ensures.len(),
        3,
        "all 3 linear/affine postconditions should statically discharge"
    );
}

// r[verify lina.contract.ensures]
#[test]
fn ensures_affine_refutes_impossible_postcondition() {
    let (_s, errs, _) = solve_plain("fn bad_inc(x: int) -> int ensures result > x { x - 1 }");
    assert!(!errs.is_empty(), "expected affine EnsuresViolation");
    assert_eq!(report_to_agent_diagnostic(&errs[0]).code, "E0302");
}

// r[verify lina.contract.ensures]
#[test]
fn ensures_indeterminate_remains_for_runtime_check() {
    let (solver, errs, _) = solve_plain("fn twice(x: int) -> int ensures result >= x { x * 2 }");
    assert!(errs.is_empty(), "{errs:?}");
    let res = Resolutions::from(solver);
    assert!(
        res.discharged_ensures.is_empty(),
        "unbounded `x * 2 >= x` is indeterminate (false for x < 0) and must not statically discharge"
    );
}

// ---- 3. `Fx::INFERENCE` effect tracking ----

// r[verify lina.fx.inference]
#[test]
fn inference_effect_rejected_by_pure_needs_and_const() {
    // Pure page (`needs {}`) calling an `inference` native must fail with E0305 + mimas.fx.inference.
    let (_s, errs) = solve_with_inference_native(
        "needs {};\nfn ask(q: str) -> str { infer_mock(q) }\nlet a = ask(\"hi\");",
    );
    assert!(!errs.is_empty(), "expected NeedsExceeded on pure page calling inference");
    let d = report_to_agent_diagnostic(&errs[0]);
    assert_eq!(d.code, "E0305");
    assert_eq!(d.spec_ref.as_deref(), Some("lina.fx.inference"));
    assert!(
        d.suggested_fix
            .as_ref()
            .is_some_and(|f| f.replacement.contains("inference")),
        "expected fix suggesting `needs {{ inference }}`, got {:?}",
        d.suggested_fix
    );

    // `needs { inference }` succeeds and surfaces `Fx::INFERENCE` on `ask`.
    let (solver_ok, errs_ok) = solve_with_inference_native(
        "needs { inference };\nfn ask(q: str) -> str { infer_mock(q) }\nlet a = ask(\"hi\");",
    );
    assert!(errs_ok.is_empty(), "{errs_ok:?}");
    let res = Resolutions::from(solver_ok);
    let ask_fx = res
        .decs
        .iter()
        .find(|(_, d)| d.name == "ask")
        .and_then(|(id, _)| res.fn_effects.get(&id).copied())
        .expect("ask should have inferred fx");
    assert!(ask_fx.contains(Fx::INFERENCE), "expected Fx::INFERENCE, got {ask_fx}");

    // `const` cannot call an `inference` function.
    let (_s_c, errs_c) = solve_with_inference_native(
        "fn ask(q: str) -> str { infer_mock(q) }\nconst C: str = ask(\"hi\");",
    );
    assert!(!errs_c.is_empty(), "expected ImpureConst for inference in const");
    let dc = report_to_agent_diagnostic(&errs_c[0]);
    assert_eq!(dc.code, "E0306");
    assert_eq!(dc.spec_ref.as_deref(), Some("lina.fx.inference"));

    // A struct default that calls an effectful function must also be rejected
    // when materialized by `const S0 = S {}` through solver rewrites.
    let (_s_d, errs_d) = solve_with_inference_native(
        "fn ask(q: str) -> str { infer_mock(q) }\nstruct S { msg: str = ask(\"hi\") }\nconst S0 = S {};",
    );
    assert!(
        !errs_d.is_empty(),
        "expected ImpureConst for effectful struct field default in const"
    );
    let dd = report_to_agent_diagnostic(&errs_d[0]);
    assert_eq!(dd.code, "E0306");
    assert_eq!(dd.spec_ref.as_deref(), Some("lina.fx.inference"));
}

#[test]
fn contextual_closure_tail_checks_expected_result() {
    let (_, errors, _) = solve_plain("
        enum Direction { Left, Right }
        let choose: (bool) -> Direction = |b| if b { Left } else { Right };
        let scale: (int) -> float = |n| if n == 0 { 0 } else { 1 };
        let plain = |n: int| n + 1;
    ");
    assert!(errors.is_empty(), "{errors:?}");
}
