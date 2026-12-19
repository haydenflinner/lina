//! Tests for Item 311: compiler-native weak `@alias("...")`, peer `@glyph("...")`,
//! ZWJ `🏃‍➡️` vs `🏃` disambiguation, VS-16 normalization, and `✅` check twin.

use parse::{Parser, lex::Lexer};

use crate::Solver;

fn solve(src: &str) -> (Solver, Vec<crate::Error>) {
    let mut solver = Solver::new();
    let (ast, mut errors) = Parser::new(Lexer::new(src, 0, "test.lina".into())).into_ast();
    if errors.is_empty()
        && let Err(e) = solver.solve_all(std::iter::once(&ast))
    {
        errors.push(e);
    }
    (solver, errors)
}

#[test]
fn alias_warns_and_records_quickfix_while_glyph_is_silent() {
    let src = r#"
fn double(x: int) -> int @alias("dbl") @glyph("⚡") { x * 2 }
let a = double(3)
let b = ⚡(3)
let c = dbl(3)
"#;
    let (solver, errors) = solve(src);
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(solver.alias_uses.len(), 1, "{:?}", solver.alias_uses);
    assert_eq!(solver.alias_uses[0].alias, "dbl");
    assert_eq!(solver.alias_uses[0].canonical, "double");
    assert!(
        solver
            .warnings
            .iter()
            .any(|w| w.to_string().contains("weak alias")),
        "{:?}",
        solver.warnings
    );
}

#[test]
fn weak_precedence_lets_user_binding_shadow_alias_and_glyph() {
    let src = r#"
fn double(x: int) -> int @alias("dbl") @glyph("⚡") { x * 2 }
fn test_local() -> int {
    let dbl = 40
    let ⚡ = 2
    dbl + ⚡
}
"#;
    let (solver, errors) = solve(src);
    assert!(errors.is_empty(), "{errors:?}");
    assert!(
        solver.alias_uses.is_empty(),
        "local binding must shadow alias without warning: {:?}",
        solver.alias_uses
    );
}

#[test]
fn glyph_rejects_ascii_multiple_and_same_scope_duplicates() {
    let (_, ascii_errs) = solve(r#"fn f(x: int) -> int @glyph("word") { x }"#);
    assert!(
        !ascii_errs.is_empty(),
        "plain ASCII @glyph must be rejected"
    );

    let (_, multi_errs) = solve(r#"fn f(x: int) -> int @glyph("⚡") @glyph("🔥") { x }"#);
    assert!(
        !multi_errs.is_empty(),
        "multiple @glyph on one item must be rejected"
    );

    let (_, dup_errs) = solve(
        r#"
fn f(x: int) -> int @glyph("⚡") { x }
fn g(x: int) -> int @glyph("⚡") { x + 1 }
"#,
    );
    assert!(
        !dup_errs.is_empty(),
        "duplicate @glyph in the same scope must be rejected"
    );
}

#[test]
fn contextual_scoping_permits_same_glyph_on_distinct_types() {
    let src = r#"
struct BoxA { v: int }
struct BoxB { v: int }
impl BoxA {
    fn squeeze(self) -> int @glyph("🗜️") { self.v }
}
impl BoxB {
    fn squeeze(self) -> int @glyph("🗜") { self.v * 2 }
}
let a = BoxA { v = 3 }.🗜()
let b = BoxB { v = 3 }.🗜️()
"#;
    let (solver, errors) = solve(src);
    assert!(errors.is_empty(), "{errors:?}");
    assert!(solver.alias_uses.is_empty());
}

#[test]
fn zwj_running_and_running_back_stay_distinct() {
    let src = r#"
fn fwd(x: int) -> int @glyph("🏃‍➡️") { x + 1 }
fn bwd(x: int) -> int @glyph("🏃") { x - 1 }
let a = 🏃‍➡️(10)
let b = 🏃‍➡(10)
let c = 🏃(10)
"#;
    let (_, errors) = solve(src);
    assert!(errors.is_empty(), "{errors:?}");
}

#[test]
fn checkmark_is_zero_warning_peer_of_check() {
    let src = r#"
fn __check_operand<T>(x: T) -> T { x }
fn panic(_msg: str) {}
fn is_sq(x: int, y: int) -> bool { x * x == y }
check is_sq(3, 9)
✅ is_sq(4, 16)
"#;
    let (solver, errors) = solve(src);
    assert!(errors.is_empty(), "{errors:?}");
    assert!(solver.warnings.is_empty(), "{:?}", solver.warnings);
}
