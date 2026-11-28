//! Bare variants (`mimas.enum.bare`): where a slot expects enum `E`, a
//! capitalized name that is a variant of `E` is that variant.

use crate::test_runner;

const DIR: &str = "enum Dir { Up, Down, Left(int), Jump { h: int } }
enum Arrow { Up, Down }
struct Move { d: Dir, n: int }
fn f(d: Dir) -> int { match d { Up => 1, Down => 2, Left(k) => k, Jump { h } => h * 10 } }
fn opt(d: Dir?) -> int { match d { x? => f(x), _ => 0 } }
fn back() -> Dir { Down }";

fn run(src: &str) -> String {
    test_runner::render(DIR, src)
}

fn rejected(src: &str, needle: &str) {
    let err = test_runner::try_execute(src).expect_err(&format!("`{src}` should be rejected"));
    let text = format!("{err:?}");
    assert!(text.contains(needle), "`{src}`: expected `{needle}` in:\n{text}");
}

// r[verify mimas.enum.bare]
#[test]
fn a_bare_variant_fills_the_slot_its_enum_expects() {
    // an argument, with a payload, with named fields
    assert_eq!(run("f(Up)"), "1");
    assert_eq!(run("f(Left(7))"), "7");
    assert_eq!(run("f(Jump(h = 3))"), "30");
    // a return, a struct field, a typed `let`, a list element, an option
    assert_eq!(run("f(back())"), "2");
    assert_eq!(run("f(Move { d: Left(5), n: 1 }.d)"), "5");
    assert_eq!(run("{ let d: Dir = Down; f(d) }"), "2");
    assert_eq!(run("{ let ds: [Dir] = [Up, Down]; f(ds[1]) }"), "2");
    assert_eq!(run("opt(Left(9))"), "9");
    // beside `==` against a typed side, either way round
    assert_eq!(run("{ let d = back(); d == Down }"), "true");
    assert_eq!(run("{ let d = back(); Up == d }"), "false");
    // two enums share a variant name: the slot picks
    assert_eq!(run("{ let a: Arrow = Up; a == Arrow::Up }"), "true");
    // the full name and the atom still work, and mean the same value
    assert_eq!(run("{ let d: Dir = Up; d == Dir::Up && d == #Up }"), "true");
    // a pattern nested in a payload reads its own slot's enum
    let wrap = format!("{DIR}\nenum Wrap {{ One(Dir), Two(Dir, Arrow) }}
fn w(x: Wrap) -> int {{ match x {{ One(Up) => 1, One(_) => 2, Two(Left(k), Down) => k, Two(_, _) => 0 }} }}");
    assert_eq!(test_runner::render(&wrap, "w(One(Up))"), "1");
    assert_eq!(test_runner::render(&wrap, "w(Two(Left(6), Down))"), "6");
}

// r[verify mimas.enum.bare.clash]
#[test]
fn a_bare_variant_that_names_something_else_is_an_error() {
    // a struct named like the variant
    rejected(
        "struct Text { s: str }\nenum Img { Text(str), Dot }\nfn f(i: Img) -> int { match i { Text(s) => 1, Dot => 2 } }",
        "`Text` is both `Img::Text` and a type here",
    );
    // a const named like the variant, in an argument
    rejected(
        "enum Dir { Up, Down }\nconst Up = 3;\nfn f(d: Dir) -> int { 1 }\nf(Up)",
        "write `Dir::Up`",
    );
    // std's `Add` pact against an `Op::Add` slot
    rejected(
        "enum Op { Add(int), Clear }\nfn f(o: Op) -> int { 1 }\nf(Add(3))",
        "`Add` is both `Op::Add` and a pact here",
    );
}

// r[verify mimas.enum.bare.elsewhere]
#[test]
fn elsewhere_a_bare_name_resolves_as_before() {
    // no enum expected: an undeclared capital is still undefined
    rejected(&format!("{DIR}\nlet d = Up;"), "Up");
    // a capitalized arm name the scrutinee's enum lacks is not a binding
    rejected(&format!("{DIR}\nmatch back() {{ Sideways => 1, _ => 0 }};"), "Sideways");
    // a lowercase arm name still binds
    assert_eq!(run("match back() { d => f(d) }"), "2");
    // a struct pattern by its own name still works
    assert_eq!(test_runner::render("struct P { x: int }\nlet p = P { x: 3 }", "match p { P { x } => x }"), "3");
}
