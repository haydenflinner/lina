//! `a ^ b`, the power operator, through the `Pow` pact.

use crate::test_runner;

fn run(src: &str) -> String {
    test_runner::render("let n = 3\nlet k = 2\nlet x = 2.0", src)
}

fn rejected(src: &str, needle: &str) {
    let err = test_runner::try_execute(src).expect_err(&format!("`{src}` should be rejected"));
    let text = format!("{err:?}");
    assert!(text.contains(needle), "`{src}`: expected `{needle}` in:\n{text}");
}

// r[verify lina.op.pow]
#[test]
fn power_binds_tightest_and_groups_right() {
    assert_eq!(run("2^3^2"), "512");
    assert_eq!(run("n^k^2"), "81");
    assert_eq!(run("-n^2"), "-9");
    assert_eq!(run("-2^2"), "-4");
    assert_eq!(run("(-n)^2"), "9");
    assert_eq!(run("2 * n^2"), "18");
    assert_eq!(run("n^2 * 2"), "18");
    assert_eq!(run("n^2 + 1"), "10");
    // glued or spaced, the same operator
    assert_eq!(run("n ^ 2"), "9");
}

// r[verify lina.op.pow.types]
#[test]
fn int_and_float_powers() {
    assert_eq!(run("n^2"), "9");
    assert_eq!(run("n^k"), "9");
    assert_eq!(run("x^2"), "4.0");
    assert_eq!(run("x^k"), "4.0");
    assert_eq!(run("n^0.5 > 1.7"), "true");
    assert_eq!(run("n^-1 * 3.0"), "1.0");
    assert_eq!(run("2^-1"), "0.5");
    assert_eq!(run("2^(-1)"), "0.5");
    assert_eq!(run("n^(-1) * 3.0"), "1.0");
    assert_eq!(run("2^-0x1"), "0.5");
    assert_eq!(run("n^-0x1 * 3.0"), "1.0");
    // unary `+` is abs, not a negative literal
    assert_eq!(run("2 ^ +(-1)"), "2");
    assert_eq!(run("n ^ +(-1)"), "3");
    assert_eq!(run("(+(-2)) ^ 3"), "8");
    // the method spelling stays
    assert_eq!(run("n.pow(2)"), "9");
    // an int result is an int
    assert_eq!(run("{ let m: int = n^2; m }"), "9");
    // 64-bit integer boundaries stay exact ints
    assert_eq!(run("{ let m: int = 2 ^ 62; m }"), "4611686018427387904");
    assert_eq!(run("{ let m: int = (-2) ^ 63; m }"), "-9223372036854775808");
    assert_eq!(run("1 ^ 5000000000"), "1");
    assert_eq!(run("0 ^ 5000000000"), "0");
    assert_eq!(run("(-1) ^ 5000000000"), "1");
    assert_eq!(run("(-1) ^ 5000000001"), "-1");
    assert_eq!(run("1 ^ int::MAX"), "1");
    assert_eq!(run("0 ^ int::MAX"), "0");
    assert_eq!(run("(-1) ^ int::MAX"), "-1");
    assert_eq!(run("int::MIN ^ 0"), "1");
    assert_eq!(run("int::MIN ^ 1"), "-9223372036854775808");
    assert_eq!(run("int::MAX ^ 0"), "1");
    assert_eq!(run("int::MAX ^ 1"), "9223372036854775807");
    // float operand keeps float even past i64::MAX
    assert_eq!(run("2.0 ^ 63"), "9.223372036854776e18");
    assert_eq!(run("2 ^ 63.0"), "9.223372036854776e18");
    assert_eq!(run("{ let e = -1; 2.0 ^ e }"), "0.5");
    // dead branch with overflowing int pow stays int and never faults
    assert_eq!(run("{ let m: int = if false { 2 ^ 63 } else { 1 }; m }"), "1");
}

// r[verify lina.op.pow.types] r[verify lina.int.checked]
#[test]
fn int_pow_const_runtime_overflow_and_error_order() {
    // Const int powers, including const operands, boundaries, and dead branches
    assert_eq!(
        test_runner::render(
            "const A = 2
const B = 62
const C: int = 2 ^ 62
const D: int = A ^ B
const E: int = (-2) ^ 63
const F: int = 1 ^ 5000000000
const G: int = 0 ^ 5000000000
const H: int = (-1) ^ 5000000001
const NEG: float = A ^ (-1)
const DEAD: int = if false { 2 ^ 63 } else { 9 }",
            "(C == D, E == -9223372036854775807 - 1, F, G, H, NEG, DEAD)",
        ),
        "[true, true, 1, 0, -1, 0.5, 9]"
    );

    // Runtime `int ^ int` overflows fail with `integer arithmetic overflowed` (never float)
    for src in [
        "let x = 2 ^ 63;",
        "let x: int = 2 ^ 63;",
        "let x: float = 2 ^ 63;",
        "let a = 2; let b = 63; let x = a ^ b;",
        "let x = (-2) ^ 64;",
        "let x = -2 ^ 63;",
        "let x = -(-2) ^ 63;",
        "let x = 2 ^ 2 ^ 6;",
        "let x = 2 ^ 5000000000;",
        "let a = 2; let b = 5000000000; let x = a ^ b;",
        "let x = 2.pow(63);",
        "let x = 2.pow(5000000000);",
        "let x = (2 ^ 63) + (1 ~/ 0);",
        "let x = (2 ^ 63) ^ 0;",
        "let x = 0 ^ (2 ^ 63);",
        "let x = (2 ^ 63) ^ -1;",
    ] {
        rejected(src, "integer arithmetic overflowed");
    }

    // Const `int ^ int` overflows fail at compile time with ConstOverflow
    for src in [
        "const C = 2 ^ 63;",
        "struct F { x: float } const C: F = F { x = 2 ^ 63 };",
        "const A = 2; const B = 63; const C = A ^ B;",
        "const C = (-2) ^ 64;",
        "const C = -2 ^ 63;",
        "const C = 2 ^ 5000000000;",
        "const C = (2 ^ 63) + (1 ~/ 0);",
        "const C = (2 ^ 63) ^ 0;",
        "const C = 0 ^ (2 ^ 63);",
        "const C = (2 ^ 63) ^ -1;",
    ] {
        rejected(src, "integer arithmetic overflows");
    }
    rejected("const C: float = 2 ^ 63;", "mismatched types");

    // Non-literal negative exponents fail at runtime naming the float spelling
    for src in [
        "let e = -1; let x = 2 ^ e;",
        "const E = -1; let x = 2 ^ E;",
        "let x = 2 ^ (1 - 2);",
        "let x = 2 ^ ((-2) ^ 3);",
        "let x = 2 ^ -2 ^ 3;",
        "let x = 2.pow(-1);",
        "let x = (2 ^ (1 - 2)) + (1 ~/ 0);",
    ] {
        rejected(src, "2.0.pow(");
    }

    // Non-literal negative exponents in const fail at compile time naming the float spelling
    for src in [
        "const E = -1; const C = 2 ^ E;",
        "const C = 2 ^ (1 - 2);",
        "const C = 2 ^ ((-2) ^ 3);",
        "const C = 2 ^ -2 ^ 3;",
        "const C = (2 ^ (1 - 2)) + (1 ~/ 0);",
    ] {
        rejected(src, "2.0.pow(");
    }

    // Left-to-right error order: div-by-zero before later pow error (runtime and const)
    for src in [
        "let x = (1 ~/ 0) + (2 ^ 63);",
        "let x = (1 ~/ 0) + (2 ^ (1 - 2));",
        "let x = (1 ~/ 0) ^ 0;",
        "let x = (1 ~/ 0) ^ (2 ^ 63);",
        "let x = (1 ~/ 0) ^ -1;",
        "let x = (1 ~/ 0) ^ 2 ^ 63;",
    ] {
        rejected(src, "divided by zero");
    }
    for src in [
        "const C = (1 ~/ 0) + (2 ^ 63);",
        "const C = (1 ~/ 0) + (2 ^ (1 - 2));",
        "const C = (1 ~/ 0) ^ 0;",
        "const C = (1 ~/ 0) ^ (2 ^ 63);",
        "const C = (1 ~/ 0) ^ -1;",
        "const C = (1 ~/ 0) ^ 2 ^ 63;",
    ] {
        rejected(src, "attempted to divide by zero");
    }
}

// r[verify lina.op.pow.units]
#[test]
fn a_quantity_squares_its_unit() {
    assert_eq!(test_runner::render("let w = 3.0m", "w ^ 2"), test_runner::render("", "9.0m^2"));
    assert_eq!(test_runner::render("", "2.0m ^ 2"), test_runner::render("", "4.0m^2"));
    assert_eq!(test_runner::render("let w = 2.0m", "w ^ (-2)"), test_runner::render("let w = 2.0m", "w ^ -2"));
    assert_eq!(test_runner::render("let w = 3.0m", "w^2 + 1.0m^2"), test_runner::render("", "10.0m^2"));
    // a quantity literal keeps its own unit exponent: `2.0m^2` is two square metres
    assert_eq!(test_runner::render("", "2.0m^2 + 1.0m^2"), test_runner::render("", "3.0m^2"));
    rejected("let w = 3.0m\nlet e = 2.0\nw ^ e", "whole-number literal exponent");
}

// r[verify lina.op.pow]
#[test]
fn a_user_type_implements_pow() {
    let src = "struct V { x: float }
impl Pow<int> for V {
    type Out = V;
    fn pow(self, k: int) -> V { V { x: self.x.pow(k * 1.0) } }
}
fn sq<T: Pow<int, Out = T>>(v: T) -> T { v ^ 2 }
let v = V { x: 3.0 }";
    assert_eq!(test_runner::render(src, "(v ^ 2).x"), "9.0");
    assert_eq!(test_runner::render(src, "sq(v).x"), "9.0");
    assert_eq!(test_runner::render(src, "sq(5)"), "25");
}

// r[verify lina.ident.symbols]
#[test]
fn a_caret_is_never_part_of_a_name() {
    // `x^2` was one name; now it is `x ^ 2`
    rejected("let x^2 = 4", "");
    assert_eq!(test_runner::render("let a = 5", "a^2"), "25");
}
