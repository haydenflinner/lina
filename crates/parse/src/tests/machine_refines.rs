// r[verify lina.machine.explore]
// r[verify lina.refines.law]
use crate::{ItemKind, Parser, StmtKind, lex::Lexer};

fn parse_src(src: &str) -> (crate::Ast, Vec<shared::Error>) {
    Parser::new(Lexer::new(src, 0, "machine_refines.lina".to_string())).into_ast()
}

#[test]
fn parses_machine_with_bounds_inits_steps_and_properties() {
    let src = r#"
enum Phase { Idle, Active, Done }
struct State { phase: Phase, count: int }

machine Counter {
    state: State
    max_states: 256
    max_depth: 12
    init { State { phase = Phase::Idle, count = 0 } }
    step start(s: State) -> State { State { phase = Phase::Active, count = 1 } }
    step finish(s: State) -> State { State { phase = Phase::Done, count = s.count } }
    invariant bounded(s: State) -> bool { s.count <= 2 }
    eventually done(s: State) -> bool { s.phase == Phase::Done }
}
"#;
    let (ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
    let machine = ast.stmts().iter().find_map(|s| match s.kind() {
        StmtKind::Item(item) => match item.kind() {
            ItemKind::Machine(m) => Some(m),
            _ => None,
        },
        _ => None,
    });
    let m = machine.expect("expected parsed Machine item");
    assert_eq!(m.name.lexeme, "Counter");
    assert_eq!(m.max_states, Some(256));
    assert_eq!(m.max_depth, Some(12));
    assert_eq!(m.inits.len(), 1);
    assert_eq!(m.steps.len(), 2);
    assert_eq!(m.properties.len(), 2);
    assert_eq!(m.steps[0].name.lexeme, "start");
    assert_eq!(m.steps[1].name.lexeme, "finish");
}

#[test]
fn parses_machine_contextual_keyword_preserves_variables() {
    let src = "let machine = 42;\nlet step = machine + 1;\nlet law = step;";
    let (_ast, errors) = parse_src(src);
    assert!(
        errors.is_empty(),
        "contextual keywords must not break vars: {errors:?}"
    );
}

#[test]
fn rejects_machine_missing_state_or_init() {
    let (ast_no_state, errs_no_state) = parse_src("machine Broken { init { 0 } }");
    assert!(!errs_no_state.is_empty(), "missing state: must error");
    let _ = ast_no_state;

    let (_ast_no_init, errs_no_init) = parse_src("machine Broken { state: int }");
    assert!(!errs_no_init.is_empty(), "missing init must error");
}

#[test]
fn parses_refines_attr_and_law_syntax() {
    let src = r#"
fn ref_add(a: int, b: int) -> int { a + b }
fn fast_add(a: int, b: int) -> int { a + b } @refines(ref_add)
law refines(fast_add, ref_add)
"#;
    let (ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
    let specs = crate::collect_refines(ast.stmts());
    assert_eq!(specs.len(), 2);
    assert_eq!(specs[0].fast_fn, "fast_add");
    assert_eq!(specs[0].ref_fn, "ref_add");
    assert!(!specs[0].via_law);
    assert_eq!(specs[1].fast_fn, "fast_add");
    assert_eq!(specs[1].ref_fn, "ref_add");
    assert!(specs[1].via_law);
}

#[test]
fn rejects_invalid_refines_attr_arity() {
    let (_ast, errors) = parse_src("fn f(x: int) -> int { x } @refines(a, b)");
    assert!(!errors.is_empty(), "invalid @refines arity must error");
}
