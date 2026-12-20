// r[verify lina.blood4.linear-types]
// r[verify lina.blood4.consumption]
use crate::{ItemKind, Parser, StmtKind, lex::Lexer};

fn parse_src(src: &str) -> (crate::Ast, Vec<shared::Error>) {
    Parser::new(Lexer::new(src, 0, "linear.lina".to_string())).into_ast()
}

#[test]
fn parses_linear_struct_and_linear_enum() {
    let src = r#"
linear struct FileHandle { fd: int }
pub linear struct Tx { id: int }
linear enum Lease { Active(int), Released }
struct AttrHandle @linear { fd: int }
enum AttrLease @linear { Held(int), Free }
"#;
    let (ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
    let linear_items: Vec<_> = ast
        .stmts()
        .iter()
        .filter_map(|s| match s.kind() {
            StmtKind::Item(item) if crate::linear::has_linear_attr(item.attrs()) => {
                Some(match item.kind() {
                    ItemKind::Struct(st) => st.name.lexeme.clone(),
                    ItemKind::Enum(en) => en.head.lexeme.clone(),
                    _ => String::new(),
                })
            }
            _ => None,
        })
        .collect();
    assert_eq!(
        linear_items,
        vec!["FileHandle", "Tx", "Lease", "AttrHandle", "AttrLease"]
    );
}

#[test]
fn records_move_and_match_move_markers() {
    let src = r#"
linear enum State { Open(int), Closed }
fn finish(s: State) -> int {
    match move s {
        State::Open(n) => n,
        State::Closed => 0,
    }
}
fn forward(s: State) -> int {
    finish(move s)
}
"#;
    let (ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
    assert!(
        ast.linear_meta().match_moves().count() == 1,
        "expected one match move marker"
    );
    assert!(
        ast.linear_meta().move_exprs().count() == 1,
        "expected one explicit move marker"
    );
}

#[test]
fn contextual_linear_and_move_preserve_existing_code() {
    let src = r#"
fn move(a: int, b: int) -> int { a + b }
let linear = 1;
let sum = move(linear, 2);
let m = 0;
let picked = match m { 0 => sum, _ => 0 };
"#;
    let (ast, errors) = parse_src(src);
    assert!(
        errors.is_empty(),
        "contextual keywords must not break existing code: {errors:?}"
    );
    assert!(ast.linear_meta().move_exprs().count() == 0);
    assert!(ast.linear_meta().match_moves().count() == 0);
}

#[test]
fn rejects_linear_attr_on_function() {
    let (_ast, errors) = parse_src("@linear fn bad() -> int { 1 }");
    assert!(
        !errors.is_empty(),
        "`@linear` on a function must produce a parse error"
    );
}
