//! Parser tests for Gleam #4: `with <-/←` continuations, flat `with Name = spec;`,
//! `opaque struct` / `opaque enum`, pipeline `echo`, and `@external(native|js|wasm, ...)`.
// r[verify lina.gleam4.with-continuation]
// r[verify lina.gleam4.opaque-types]
// r[verify lina.gleam4.pipeline-echo]
// r[verify lina.gleam4.external-targets]

use crate::{ExprKind, ItemKind, Parser, StmtKind, gleam4, lex::Lexer};

fn parse_src(src: &str) -> (crate::Ast, Vec<shared::Error>) {
    Parser::new(Lexer::new(src, 0, "gleam4.lina".to_string())).into_ast()
}

#[test]
fn with_continuation_ascii_and_unicode_desugar_to_call_with_trailing_closure() {
    for arrow in ["<-", "←"] {
        let src = format!(
            "fn f() {{
                with tx {arrow} db.transaction();
                tx
            }}"
        );
        let (ast, errors) = parse_src(&src);
        assert!(errors.is_empty(), "arrow `{arrow}` errors: {errors:?}");
        let StmtKind::Item(item) = ast.own_stmts()[0].kind() else {
            panic!("expected fn item");
        };
        let ItemKind::Function(func) = item.kind() else {
            panic!("expected function");
        };
        let ExprKind::Block(body) = func.body.kind() else {
            panic!("expected block body");
        };
        let yielded = body.yielded_expr.as_ref().expect("expected yielded call");
        let ExprKind::Call(call) = yielded.kind() else {
            panic!("expected call, got {:?}", yielded.kind());
        };
        assert_eq!(call.arguments.len(), 1);
        let ExprKind::Closure(clo) = call.arguments[0].value.kind() else {
            panic!("expected trailing closure arg");
        };
        assert_eq!(clo.parameters.len(), 1);
    }
}

#[test]
fn with_zero_arg_guard_ascii_and_unicode_desugar() {
    for arrow in ["<-", "←"] {
        let src = format!(
            "fn f(bad: bool) {{
                with {arrow} guard(bad, 42);
                1
            }}"
        );
        let (ast, errors) = parse_src(&src);
        assert!(
            errors.is_empty(),
            "guard arrow `{arrow}` errors: {errors:?}"
        );
        let StmtKind::Item(item) = ast.own_stmts()[0].kind() else {
            panic!("expected fn item");
        };
        let ItemKind::Function(func) = item.kind() else {
            panic!("expected function");
        };
        let ExprKind::Block(body) = func.body.kind() else {
            panic!("expected block body");
        };
        let yielded = body.yielded_expr.as_ref().expect("expected yielded call");
        let ExprKind::Call(call) = yielded.kind() else {
            panic!("expected guard call");
        };
        assert_eq!(call.arguments.len(), 3);
        let ExprKind::Closure(clo) = call.arguments[2].value.kind() else {
            panic!("expected 0-arg trailing closure");
        };
        assert!(clo.parameters.is_empty());
    }
}

#[test]
fn with_flat_scope_does_not_collide_with_use_or_record_update() {
    let src = r#"
use std::math;
fn f(s: Point) -> Point {
    with Fs = MemFs::new();
    let p = s with { x = 1 };
    let with_val = 2;
    p
}
"#;
    let (_, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
}

#[test]
fn opaque_struct_and_enum_attach_opaque_attr_and_reject_fn() {
    let (ast, errors) = parse_src(
        "pub opaque struct Token { raw: str }
         pub opaque enum State { Open, Closed }",
    );
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    let own = ast.own_stmts();
    assert_eq!(own.len(), 2);
    for stmt in own {
        let StmtKind::Item(item) = stmt.kind() else {
            panic!("expected item");
        };
        assert!(gleam4::has_opaque_attr(item.attrs()));
    }

    let (_, bad_errors) = parse_src("@opaque fn nope() { 1 }");
    assert!(!bad_errors.is_empty(), "@opaque on fn must be rejected");
}

#[test]
fn pipeline_echo_desugars_transparently_and_records_site() {
    let src = "let y = 1 + 2 |> echo |> double;";
    let (ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected errors: {errors:?}");
    assert_eq!(ast.echo_meta().len(), 1);
    let site = &ast.echo_meta().sites()[0];
    assert_eq!(site.file, "gleam4.lina");
    assert_eq!(site.line, 1);
    assert!(site.expr_text.contains("1 + 2"));

    let (_, ml_errors) = parse_src("let z = items\n    |> echo\n    |> double;");
    assert!(ml_errors.is_empty(), "multiline pipe errors: {ml_errors:?}");
}

#[test]
fn external_attr_accepts_native_js_wasm_and_bare_and_rejects_bad() {
    for ok in [
        "fn a() -> int @external { 0 }",
        "fn b() -> int @external(native, \"host\", \"b\") { 0 }",
        "fn c() -> int @external(js, \"./mod.js\", \"c\") { 0 }",
        "fn d() -> int @external(wasm, \"env\", \"d\") { 0 }",
    ] {
        let (_, errors) = parse_src(ok);
        assert!(errors.is_empty(), "expected valid `{ok}`, got {errors:?}");
    }
    for bad in [
        "fn e() -> int @external(ruby, \"m\", \"e\") { 0 }",
        "fn f() -> int @external(js, \"m\") { 0 }",
        "fn g() -> int @external(wasm, \"\", \"g\") { 0 }",
    ] {
        let (_, errors) = parse_src(bad);
        assert!(!errors.is_empty(), "expected error for `{bad}`");
    }
}
