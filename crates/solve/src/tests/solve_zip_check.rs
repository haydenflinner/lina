//! Tests for unified `.zip()` equal-length proofs and explicit `ZipPolicy` enforcement.
// r[verify lina.zip.no-silent-truncation]
// r[verify lina.zip.equal-length-proof]
// r[verify lina.zip.policy]
// r[verify lina.zip.diagnostic]

use crate::{Octagon, Result, Solver, ZipPolicyKind, components::Ty, zip_check};
use parse::{Parser, lex::Lexer};

fn parse_first_expr(src: &str) -> parse::Expr {
    let owned = Box::leak(Box::new(src.to_string()));
    let lexer = Lexer::new(owned, 0, "zip_test.lina".to_string());
    let parser = Parser::new(lexer);
    let ast = parser.try_into_ast().unwrap();
    match ast.stmts().first().map(parse::Stmt::kind) {
        Some(parse::StmtKind::Expr(e)) => e.clone(),
        other => panic!("expected expr stmt, got {other:?}"),
    }
}

#[test]
fn octagon_proves_equal_lengths_and_rejects_unproved_diff() {
    let mut oct = Octagon::new();
    let a = oct.var("a.len").unwrap();
    let b = oct.var("b.len").unwrap();
    let c = oct.var("c.len").unwrap();
    oct.assume_diff_le(a, b, 0);
    oct.assume_diff_le(b, a, 0);
    oct.assume_diff_le(a, c, 0); // only a <= c (not a == c)
    oct.close();

    assert!(zip_check::prove_equal_length(&oct, "a.len", "b.len"));
    assert!(zip_check::prove_equal_length(&oct, "b.len", "a.len"));
    assert!(!zip_check::prove_equal_length(&oct, "a.len", "c.len"));
}

#[test]
fn octagon_proves_equal_singleton_literal_lengths() {
    let mut oct = Octagon::new();
    let a = oct.var("a.len").unwrap();
    let b = oct.var("b.len").unwrap();
    oct.assume_bound(a, 4, 4);
    oct.assume_bound(b, 4, 4);
    oct.close();

    assert!(zip_check::prove_equal_length(&oct, "a.len", "b.len"));
}

#[test]
fn recognizes_inline_zip_policy_expressions() {
    assert_eq!(
        zip_check::policy_kind_from_expr(&parse_first_expr("ZipPolicy::Strict")),
        Some(ZipPolicyKind::Strict)
    );
    assert_eq!(
        zip_check::policy_kind_from_expr(&parse_first_expr("ZipPolicy::Truncate")),
        Some(ZipPolicyKind::Truncate)
    );
    assert_eq!(
        zip_check::policy_kind_from_expr(&parse_first_expr("ZipPolicy::Pad(0, \"\")")),
        Some(ZipPolicyKind::Pad)
    );
    assert_eq!(
        zip_check::policy_kind_from_expr(&parse_first_expr("xs")),
        None
    );
}

// Standalone solve-crate stub matching std `ZipPolicy` + list `zip` surface.
const ZIP_STUB: &str = "
enum ZipPolicy<A, B> {
    Strict,
    Truncate,
    Pad(A, B),
}
fn __list_zip_policy<A, B>(xs: [A], ys: [B], policy: ZipPolicy<A, B>) -> [(A, B)] {
    []
}
";

fn solve_zip_src(src: &str) -> Result<()> {
    let full = format!("{ZIP_STUB}\n{src}");
    let leaked: &'static str = Box::leak(full.into_boxed_str());
    let mut sources = std::collections::HashMap::new();
    sources.insert(
        0,
        miette::NamedSource::new("zip_test.lina", std::sync::Arc::<str>::from(leaked)),
    );
    let mut solver = Solver::new();
    let mut lib = api::Library::new();
    let arr_t = Ty::array(Ty::Anon(0));
    let arr_u = Ty::array(Ty::Anon(1));
    lib.method(api::ApiMethod {
        recv_ty: arr_t.clone(),
        name: "len".into(),
        parameters: vec![],
        param_dims: vec![],
        param_names: vec![],
        return_ty: Some(Ty::Int),
        return_dim: None,
        takes_self: true,
        mutates_recv: false,
        effects: Some(shared::Fx::empty()),
        consumes: vec![],
        consumes_recv: false,
        must_use: false,
        ctor: None,
        doc: String::new(),
        validate: None,
        src: None,
        call: (),
    });
    lib.method(api::ApiMethod {
        recv_ty: arr_t,
        name: "zip".into(),
        parameters: vec![Some(arr_u)],
        param_dims: vec![None],
        param_names: vec!["other".into()],
        return_ty: Some(Ty::array(Ty::Tuple(vec![Ty::Anon(0), Ty::Anon(1)]))),
        return_dim: None,
        takes_self: true,
        mutates_recv: false,
        effects: Some(shared::Fx::empty()),
        consumes: vec![false],
        consumes_recv: false,
        must_use: false,
        ctor: None,
        doc: String::new(),
        validate: None,
        src: None,
        call: (),
    });
    solver.install_library(&lib);
    solver.set_sources(sources);
    let ast = Parser::new(Lexer::new(leaked, 0, "zip_test.lina".to_string()))
        .try_into_ast()
        .expect("parse error in test source");
    solver.solve(&ast)?;
    Ok(())
}

#[test]
fn proved_literal_lengths_allow_two_arg_zip() {
    solve_zip_src("let _ = [1, 2, 3].zip([4, 5, 6]);").unwrap();
}

#[test]
fn proved_where_clause_allows_two_arg_zip() {
    solve_zip_src(
        "fn pair(a: [int], b: [int]) -> [(int, int)] where a.len() == b.len() { a.zip(b) }",
    )
    .unwrap();
}

#[test]
fn proved_branch_guard_allows_two_arg_zip() {
    solve_zip_src(
        "fn pair(a: [int], b: [int]) -> [(int, int)] { if a.len() == b.len() { a.zip(b) } else { [] } }",
    )
    .unwrap();
}

#[test]
fn proved_early_return_guard_allows_two_arg_zip() {
    solve_zip_src(
        "fn pair(a: [int], b: [int]) -> [(int, int)] { if a.len() != b.len() { return []; } a.zip(b) }",
    )
    .unwrap();
}

#[test]
fn explicit_zip_policy_allows_unproved_lengths() {
    solve_zip_src(
        "fn s(a: [int], b: [int]) -> [(int, int)] { a.zip(b, ZipPolicy::Strict) }
         fn t(a: [int], b: [int]) -> [(int, int)] { a.zip(b, ZipPolicy::Truncate) }
         fn p(a: [int], b: [int]) -> [(int, int)] { a.zip(b, ZipPolicy::Pad(0, 0)) }",
    )
    .unwrap();
}

#[test]
fn unproved_list_zip_rejected_without_policy() {
    let err = solve_zip_src("fn pair(a: [int], b: [int]) -> [(int, int)] { a.zip(b) }")
        .expect_err("expected unproved zip to fail");
    let msg = format!("{err:?}");
    assert!(msg.contains("ZipPolicy"), "{msg}");
}

#[test]
fn mismatched_literal_list_zip_rejected_without_policy() {
    let err = solve_zip_src("let _ = [1, 2, 3].zip([4, 5]);")
        .expect_err("expected mismatched literal zip to fail");
    let msg = format!("{err:?}");
    assert!(msg.contains("ZipPolicy"), "{msg}");
}

#[test]
fn compose_library_indices() {
    let api = "
        fn copy_ids(xs: [int]) -> [int] ensures result.len() == xs.len() { xs }
        fn pair_ids(xs: [int]) -> int where xs.len() == 2 { xs[0] }
    ";
    solve_zip_src(&format!("{api} let _ = pair_ids(copy_ids([1, 2]));")).unwrap();
    for stmt in ["let _ = pair_ids(copy_ids([1]));", "let bad: [int; 2] = copy_ids([1]);"] {
        let err = solve_zip_src(&format!("{api} {stmt}")).unwrap_err();
        assert!(format!("{err:?}").contains("indexed result"), "{err:?}");
    }
}

#[test]
fn result_index_composition_and_dynamic_fallback() {
    let api = "
        fn copy_ids(xs: [int]) -> [int] ensures result.len() == xs.len() { xs }
        fn pack(a: int, b: int) -> [int] ensures result.len() == a * b { [1, 2, 3, 4] }
        fn read(xs: [int], i: int) -> int where i >= 0 && i < xs.len() { xs[i] }
    ";
    for stmt in [
        "let ids: [int; 4] = copy_ids(pack(2, 2));",
        "fn dynamic(xs: [int]) -> int { read(copy_ids(xs), 99) }",
        "let _ = read(copy_ids(pack(2, 2)), 3);",
    ] {
        solve_zip_src(&format!("{api} {stmt}")).unwrap();
    }
    for stmt in [
        "let _ = read(copy_ids(pack(2, 2)), 4);",
        "let ids: [int; 3] = copy_ids(pack(2, 2));",
    ] {
        let err = solve_zip_src(&format!("{api} {stmt}")).unwrap_err();
        assert!(format!("{err:?}").contains("indexed result"), "{err:?}");
    }
}

#[test]
fn contextual_size_is_scoped_to_the_callers_guard() {
    let api = "fn make(n: int) -> [int] ensures result.len() == n { [1, 2] }";
    let bad = "fn guarded(n: int) where n == 2 { let xs: [int; 3] = make(n); }";
    let err = solve_zip_src(&format!("{api} {bad}")).unwrap_err();
    assert!(format!("{err:?}").contains("indexed result"), "{err:?}");
    solve_zip_src(&format!("{api}
        fn unguarded(n: int) {{ let xs: [int; 3] = make(n); }}
        fn changed(n: int) -> [int] ensures result.len() == n {{ n = 2; [1, 2] }}
        let ys: [int; 2] = changed(3);
    ")).unwrap();
}
