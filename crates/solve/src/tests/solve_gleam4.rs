//! Solver tests for Gleam #4: `opaque struct`/`opaque enum` privacy and
//! `with <-/←` continuation type-checking.
// r[verify lina.gleam4.with-continuation]
// r[verify lina.gleam4.opaque-types]

use crate::{BUILTIN_SRC, Result, Solver};
use parse::{Parser, lex::Lexer};

fn solve_pair(mod_src: &str, caller_src: &str) -> Result<Solver> {
    let builtin_leaked: &'static str = BUILTIN_SRC;
    let mod_leaked: &'static str = Box::leak(mod_src.to_string().into_boxed_str());
    let caller_leaked: &'static str = Box::leak(caller_src.to_string().into_boxed_str());
    let mut sources = std::collections::HashMap::new();
    sources.insert(
        0,
        miette::NamedSource::new("builtin.lina", std::sync::Arc::<str>::from(builtin_leaked)),
    );
    sources.insert(
        1,
        miette::NamedSource::new("mod.lina", std::sync::Arc::<str>::from(mod_leaked)),
    );
    sources.insert(
        2,
        miette::NamedSource::new("caller.lina", std::sync::Arc::<str>::from(caller_leaked)),
    );
    let mut solver = Solver::new();
    solver.set_sources(sources);
    let ast_builtin = Parser::new(Lexer::new(builtin_leaked, 0, "builtin.lina".to_string()))
        .try_into_ast()
        .expect("parse error in builtin source");
    let ast_mod = Parser::new(Lexer::new(mod_leaked, 1, "mod.lina".to_string()))
        .try_into_ast()
        .expect("parse error in mod source");
    let ast_caller = Parser::new(Lexer::new(caller_leaked, 2, "caller.lina".to_string()))
        .try_into_ast()
        .expect("parse error in caller source");
    solver.solve_all([&ast_builtin, &ast_mod, &ast_caller])?;
    Ok(solver)
}

#[test]
fn opaque_struct_allows_internal_access_and_external_methods() {
    let mod_src = r#"
module tokens;
pub opaque struct Token { raw: int }
impl Token {
    pub fn make(n: int) -> Token { Token { raw = n } }
    pub fn value(self) -> int { self.raw }
}
"#;
    let caller_src = r#"
use tokens::Token;
fn run() -> int {
    let t = Token::make(7);
    t.value()
}
"#;
    assert!(solve_pair(mod_src, caller_src).is_ok());
}

#[test]
fn opaque_struct_rejects_external_constructor_and_field_read() {
    let mod_src = r#"
module tokens;
pub opaque struct Token { raw: int }
impl Token {
    pub fn make(n: int) -> Token { Token { raw = n } }
}
"#;
    let ctor_caller = r#"
use tokens::Token;
fn bad() -> Token { Token { raw = 9 } }
"#;
    assert!(
        solve_pair(mod_src, ctor_caller).is_err(),
        "external struct constructor for opaque type must fail"
    );

    let field_caller = r#"
use tokens::Token;
fn bad() -> int {
    let t = Token::make(9);
    t.raw
}
"#;
    assert!(
        solve_pair(mod_src, field_caller).is_err(),
        "external field access on opaque type must fail"
    );
}

#[test]
fn opaque_enum_rejects_external_variant_construction() {
    let mod_src = r#"
module gate;
pub opaque enum State { Open, Closed }
impl State {
    pub fn open() -> State { State::Open }
}
"#;
    let bad_caller = r#"
use gate::State;
fn bad() -> State { State::Closed }
"#;
    assert!(
        solve_pair(mod_src, bad_caller).is_err(),
        "external variant construction for opaque enum must fail"
    );
}

#[test]
fn with_continuation_typechecks_inside_solver() {
    let mod_src = r#"
fn with_double(n: int, f: (int) -> int) -> int {
    f(n * 2)
}
fn guard(ok: bool, fallback: int, f: () -> int) -> int {
    if ok { f() } else { fallback }
}
fn compute(ok: bool, n: int) -> int {
    with <- guard(ok, 0);
    with doubled <- with_double(n);
    doubled + 1
}
"#;
    let caller_src = "fn entry() -> int { compute(true, 4) }";
    assert!(solve_pair(mod_src, caller_src).is_ok());
}
