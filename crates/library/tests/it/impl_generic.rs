//! `impl<T: B> Mul<Stream<T>> for int`: an impl with type parameters of
//! its own, so a reflected operator (`k * s`) goes through the pacts.

use crate::test_runner;

fn rejected(src: &str, needle: &str) {
    let err = test_runner::try_execute(src).expect_err(&format!("`{src}` should be rejected"));
    let text = format!("{err:?}");
    assert!(text.contains(needle), "`{src}`: expected `{needle}` in:\n{text}");
}

// r[verify mimas.impl.generic]
#[test]
fn a_number_on_the_left_goes_through_the_pact() {
    let s = "let s = stream([1, 2, 3])\nlet f = stream([0.5, 1.5])";
    assert_eq!(test_runner::render(s, "(2 * s).list()"), "[2, 4, 6]");
    assert_eq!(test_runner::render(s, "(2.0 * f).list()"), "[1.0, 3.0]");
    assert_eq!(test_runner::render(s, "(3 * s).list() == (s * 3).list()"), "true");
    assert_eq!(test_runner::render("let t = tally([\"x\", \"x\", \"y\"])", "(3 * t).weight(\"x\")"), "6");
    assert_eq!(test_runner::render("let p = post(5)", "(1 + p).at"), "6");
    assert_eq!(test_runner::render("let p = post(5.0)", "(1.5 + p).at"), "6.5");
}

// r[verify mimas.impl.generic]
#[test]
fn a_page_writes_its_own_generic_impl() {
    let src = "struct Box<T> { v: T }
impl<T> Mul<Box<T>> for int {
    type Out = [T];
    fn mul(self, b: Box<T>) -> [T] { let out: [T] = []; for _i in self { out.push(b.v) }; out }
}
let b = Box { v: \"a\" }
let n = Box { v: 7 }";
    assert_eq!(test_runner::render(src, "2 * b"), "[\"a\", \"a\"]");
    assert_eq!(test_runner::render(src, "3 * n"), "[7, 7, 7]");
    // a bound on the impl's parameter holds at each use
    rejected(
        "pact Named { fn name(self) -> str; }
struct Box<T> { v: T }
impl<T: Named> Mul<Box<T>> for int { type Out = int; fn mul(self, b: Box<T>) -> int { self } }
2 * Box { v: 1 }",
        "Named",
    );
    // an inherent impl takes no parameters of its own
    rejected("struct S {}\nimpl<T> S { fn f(self) -> int { 1 } }", "belong to a pact impl");
}
