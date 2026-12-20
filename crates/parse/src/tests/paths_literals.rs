//! Parser tests for leading `.a.b` field-path selectors and deep `with` updates.
// r[verify lina.cinch5.field-paths]
// r[verify lina.cinch5.deep-update]

use crate::{Access, AccessKind, Call, ExprKind, Literal, Parser, StmtKind, lex::Lexer};

fn parse_src(src: &str) -> (crate::Ast, Vec<shared::Error>) {
    Parser::new(Lexer::new(src, 0, "paths_literals.lina".to_string())).into_ast()
}

#[test]
fn leading_field_path_desugars_to_closure() {
    let (ast, errors) = parse_src("let f = .user.name;");
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
    let StmtKind::Let(binding) = ast.stmts()[0].kind() else {
        panic!("expected let binding");
    };
    let ExprKind::Closure(clo) = binding.right.kind() else {
        panic!("expected closure, got {:?}", binding.right.kind());
    };
    assert_eq!(clo.parameters.len(), 1);
    let ExprKind::Access(Access::Dot {
        left,
        right,
        kind: AccessKind::Direct,
    }) = clo.body.kind()
    else {
        panic!("expected outer dot access");
    };
    assert_eq!(right.as_ident().map(|i| i.lexeme.as_str()), Some("name"));
    let ExprKind::Access(Access::Dot {
        right: inner_right,
        kind: AccessKind::Direct,
        ..
    }) = left.kind()
    else {
        panic!("expected inner dot access");
    };
    assert_eq!(
        inner_right.as_ident().map(|i| i.lexeme.as_str()),
        Some("user")
    );
}

#[test]
fn leading_field_path_supports_optional_chain_in_call_args() {
    let (ast, errors) = parse_src("let out = xs.map(.profile?.email);");
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
    let StmtKind::Let(binding) = ast.stmts()[0].kind() else {
        panic!("expected let binding");
    };
    let ExprKind::Call(call) = binding.right.kind() else {
        panic!("expected call expression");
    };
    assert_eq!(call.arguments.len(), 1);
    let ExprKind::Closure(clo) = call.arguments[0].value.kind() else {
        panic!("expected selector closure argument");
    };
    assert!(matches!(
        clo.body.kind(),
        ExprKind::Access(Access::Dot {
            kind: AccessKind::Option,
            ..
        })
    ));
}

#[test]
fn deep_with_update_lowers_to_nested_blocks() {
    let (ast, errors) = parse_src("let next = s with { a.b.c = 42, a.d = 7 };");
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
    let StmtKind::Let(binding) = ast.stmts()[0].kind() else {
        panic!("expected let binding");
    };
    let ExprKind::Block(root) = binding.right.kind() else {
        panic!("expected root block from deep update");
    };
    let Some(yielded) = &root.yielded_expr else {
        panic!("expected yielded helper call");
    };
    let ExprKind::Call(Call { left, arguments }) = yielded.kind() else {
        panic!("expected helper call");
    };
    assert_eq!(
        left.as_ident().map(|i| i.lexeme.as_str()),
        Some("__cinch_with_fields")
    );
    assert_eq!(arguments.len(), 3);
    assert!(matches!(
        arguments[1].value.kind(),
        ExprKind::Literal(Literal::String(k)) if k == "a"
    ));
}

#[test]
fn deep_with_does_not_steal_if_condition_block() {
    let (_, errors) = parse_src("let v = if with { 1 } else { 2 };");
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
}

#[test]
fn deep_with_rejects_overlapping_paths() {
    let (_, errors) = parse_src("let next = s with { a = 1, a.b = 2 };");
    assert!(
        !errors.is_empty(),
        "expected parse error for overlapping field paths"
    );
}
