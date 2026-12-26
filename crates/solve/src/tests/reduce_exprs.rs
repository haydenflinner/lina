use parse::Literal::*;

// Basic literals
test_reduction!(int, "1" => Int(1));
test_reduction!(hex, "0xf" => Int(15));
test_reduction!(float, "1.2" => Float(1.2));
test_reduction!(string, "\"foo\"" => String("foo".into()));
test_reduction!(r#true, "true" => True);
test_reduction!(r#false, "false" => False);
test_reduction!(null, "null" => Null);
test_reduction!(unit, "()" => Unit);

// Logicals
test_reduction!(
    and,
    "true && true" => True,
    "true && false" => False,
    "false && false" => False,
);
test_reduction!(
    or,
    "true || true" => True,
    "true || false" => True,
    "false || false" => False,
);

// Equalities
test_reduction!(
    equal,
    "() == ()" => True,
    "null == null" => True,
    "true == true" => True,
    "true == false" => False,
    "false == false" => True,
    "false == true" => False,
    "0 == 0" => True,
    "0 == 1" => False,
    "0.0 == 0.0" => True,
    "0.0 == 0.1" => False,
    "0 == 0.0" => True,
    "0 == 0.1" => False,
    r#""foo" == "foo""# => True,
    r#""foo" == "bar""# => False,
);
test_reduction!(
    not_equal,
    "() != ()" => False,
    "null != null" => False,
    "true != true" => False,
    "true != false" => True,
    "false != false" => False,
    "false != true" => True,
    "0 != 0" => False,
    "0 != 1" => True,
    "0.0 != 0.0" => False,
    "0.0 != 0.1" => True,
    "0 != 0.0" => False,
    "0 != 0.1" => True,
    r#""foo" != "foo""# => False,
    r#""foo" != "bar""# => True,
);
test_reduction!(
    greater_than,
    "0 > 1" => False,
    "1 > 1" => False,
    "2 > 1" => True,
    "0.0 > 1.0" => False,
    "1.0 > 1.0" => False,
    "2.0 > 1.0" => True,
    "0 > 1.0" => False,
    "1 > 1.0" => False,
    "2 > 1.0" => True,
);
test_reduction!(
    greater_than_or_equal,
    "0 >= 1" => False,
    "1 >= 1" => True,
    "2 >= 1" => True,
    "0.0 >= 1.0" => False,
    "1.0 >= 1.0" => True,
    "2.0 >= 1.0" => True,
    "0 >= 1.0" => False,
    "1 >= 1.0" => True,
    "2 >= 1.0" => True,
);
test_reduction!(
    less_than,
    "0 < 1" => True,
    "1 < 1" => False,
    "2 < 1" => False,
    "0.0 < 1.0" => True,
    "1.0 < 1.0" => False,
    "2.0 < 1.0" => False,
    "0 < 1.0" => True,
    "1 < 1.0" => False,
    "2 < 1.0" => False,
);
test_reduction!(
    less_than_or_equal,
    "0 <= 1" => True,
    "1 <= 1" => True,
    "2 <= 1" => False,
    "0.0 <= 1.0" => True,
    "1.0 <= 1.0" => True,
    "2.0 <= 1.0" => False,
    "0 <= 1.0" => True,
    "1 <= 1.0" => True,
    "2 <= 1.0" => False,
);
test_reduction!(
    positive,
    "+1" => Int(1),
    "+-1" => Int(1),
    "+1.2" => Float(1.2),
    "+-1.2" => Float(1.2),
);
test_reduction!(
    negative,
    "-1" => Int(-1),
    "--1" => Int(1),
    "-1.2" => Float(-1.2),
    "--1.2" => Float(1.2),
);
test_reduction!(
    not,
    "!true" => False,
    "!false" => True,
);
test_reduction!(
    bitwise_not,
    "~0" => Int(-1),
    "~1" => Int(-2),
);
test_reduction!(group, "(1)" => Int(1));

// Arithmetic
test_reduction!(
    addition,
    "1 + 1" => Int(2),
    "1.5 + 0.5" => Float(2.0),
    "1 + 0.5" => Float(1.5),
);
test_reduction!(
    subtraction,
    "5 - 3" => Int(2),
    "1.5 - 0.5" => Float(1.0),
);
test_reduction!(
    multiplication,
    "2 * 3" => Int(6),
    "2.0 * 0.5" => Float(1.0),
);
test_reduction!(
    division,
    "10.0 / 4.0" => Float(2.5),
    "10 / 4" => Float(2.5),
);
test_reduction!(integer_div, "10 ~/ 3" => Int(3));
test_reduction!(modulo, "5 mod 2" => Int(1));

// Bitwise
test_reduction!(
    bitwise,
    "0xff & 0x0f" => Int(0x0f),
    "0x0f | 0xf0" => Int(0xff),
    "0xff ⊕ 0xff" => Int(0),
    "1 << 0" => Int(1),
    "1 << 3" => Int(8),
    "1 << 62" => Int(4611686018427387904),
    "1 << 63" => Int(i64::MIN),
    "(-9223372036854775807 - 1) << 1" => Int(0),
    "0 << 63" => Int(0),
    "8 >> 0" => Int(8),
    "8 >> 3" => Int(1),
    "1 >> 63" => Int(0),
    "-1 >> 63" => Int(-1),
    "(-9223372036854775807 - 1) >> 63" => Int(-1),
    "0 >> 63" => Int(0),
);

#[test]
fn shift_out_of_range_and_error_order() {
    use super::solve_test_utils::*;
    use crate::utils::{ReduceError, reduce_simple};

    let eval = |src: &str| {
        let _t = TestResetter;
        let lexer = parse::lex::Lexer::new(src, 0, "test".into());
        let mut parser = parse::Parser::new(lexer);
        let expr = parser.expr();
        assert!(parser.errors().is_empty(), "{src}: {:?}", parser.errors());
        reduce_simple(&expr)
    };

    for bad in [
        "1 << -1",
        "1 >> -1",
        "1 << -64",
        "1 >> -64",
        "1 << (-9223372036854775807 - 1)",
        "1 >> (-9223372036854775807 - 1)",
        "1 << 64",
        "1 >> 64",
        "1 << 65",
        "1 >> 65",
        "1 << 100",
        "1 >> 100",
        "1 << 4294967295",
        "1 >> 4294967295",
        "1 << 4294967296",
        "1 >> 4294967296",
        "1 << 9223372036854775807",
        "1 >> 9223372036854775807",
        "0 << 64",
        "0 >> 64",
        "-1 << 64",
        "-1 >> 64",
    ] {
        assert!(
            matches!(eval(bad), Err(ReduceError::InvalidShift(_))),
            "expected ReduceError::InvalidShift for `{bad}`, got {:?}",
            eval(bad)
        );
    }

    // Error order: left-to-right operand evaluation before operator evaluation.
    assert!(matches!(
        eval("(1 << 64) + (1 ~/ 0)"),
        Err(ReduceError::InvalidShift(_))
    ));
    assert!(matches!(
        eval("(1 >> 64) + (1 ~/ 0)"),
        Err(ReduceError::InvalidShift(_))
    ));
    assert!(matches!(
        eval("(1 ~/ 0) + (1 << 64)"),
        Err(ReduceError::DivideByZero(_))
    ));
    assert!(matches!(
        eval("(1 ~/ 0) + (1 >> 64)"),
        Err(ReduceError::DivideByZero(_))
    ));
    assert!(matches!(
        eval("(1 ~/ 0) << 64"),
        Err(ReduceError::DivideByZero(_))
    ));
    assert!(matches!(
        eval("1 << (1 ~/ 0)"),
        Err(ReduceError::DivideByZero(_))
    ));
    let nested = eval("(1 << 64) << -1");
    let Err(ReduceError::InvalidShift(loc)) = nested else {
        panic!("expected InvalidShift for `(1 << 64) << -1`, got {nested:?}");
    };
    assert_eq!(loc.span.start, 1, "inner shift should fail before outer");
}

#[test]
fn logical_short_circuit_and_unknown_lhs() {
    use super::solve_test_utils::*;
    use crate::utils::{ReduceError, reduce_simple};

    let eval = |src: &str| {
        let _t = TestResetter;
        let lexer = parse::lex::Lexer::new(src, 0, "test".into());
        let mut parser = parse::Parser::new(lexer);
        let expr = parser.expr();
        assert!(parser.errors().is_empty(), "{src}: {:?}", parser.errors());
        reduce_simple(&expr)
    };

    // Short-circuited RHS is not evaluated (wide shifts, negative shifts, div-by-zero).
    for src in [
        "false && ((1 << 64) == 0)",
        "false && ((1 >> 64) == 0)",
        "false && ((1 << -1) == 0)",
        "false && ((1 >> -1) == 0)",
        "false && ((1 ~/ 0) == 0)",
        "((1 << 0) == 2) && ((1 << 64) == 0)",
        "false && ((1 << 3) == 8)",
    ] {
        assert_eq!(eval(src).unwrap(), Some(False), "failed on `{src}`");
    }
    for src in [
        "true || ((1 << 64) == 0)",
        "true || ((1 >> 64) == 0)",
        "true || ((1 << -1) == 0)",
        "true || ((1 >> -1) == 0)",
        "true || ((1 ~/ 0) == 0)",
        "((1 << 63) < 0) || ((1 >> 64) == 0)",
        "true || ((8 >> 3) == 0)",
    ] {
        assert_eq!(eval(src).unwrap(), Some(True), "failed on `{src}`");
    }

    // Valid evaluated RHS controls.
    assert_eq!(eval("true && ((1 << 63) < 0)").unwrap(), Some(True));
    assert_eq!(eval("true && ((1 << 0) == 2)").unwrap(), Some(False));
    assert_eq!(eval("false || ((-1 >> 63) == -1)").unwrap(), Some(True));
    assert_eq!(eval("false || ((1 >> 63) == 1)").unwrap(), Some(False));

    // Evaluated invalid RHS and invalid LHS (left-to-right diagnostics).
    for bad_shift in [
        "true && ((1 << 64) == 0)",
        "true && ((1 >> 64) == 0)",
        "true && ((1 << -1) == 0)",
        "true && ((1 >> -1) == 0)",
        "false || ((1 << 64) == 0)",
        "false || ((1 >> 64) == 0)",
        "false || ((1 << -1) == 0)",
        "false || ((1 >> -1) == 0)",
        "((1 << 64) == 0) && false",
        "((1 >> 64) == 0) || true",
        "((1 << -1) == 0) && false",
        "((1 >> -1) == 0) || true",
        "((1 << 64) == 0) && ((1 ~/ 0) == 0)",
        "((1 >> -1) == 0) || ((1 ~/ 0) == 0)",
    ] {
        assert!(
            matches!(eval(bad_shift), Err(ReduceError::InvalidShift(_))),
            "expected InvalidShift for `{bad_shift}`, got {:?}",
            eval(bad_shift)
        );
    }
    for bad_div in [
        "true && ((1 ~/ 0) == 0)",
        "false || ((1 ~/ 0) == 0)",
        "((1 ~/ 0) == 0) && ((1 << 64) == 0)",
        "((1 ~/ 0) == 0) || ((1 << -1) == 0)",
        "((1 ~/ 0) == 0) && false",
        "((1 ~/ 0) == 0) || true",
    ] {
        assert!(
            matches!(eval(bad_div), Err(ReduceError::DivideByZero(_))),
            "expected DivideByZero for `{bad_div}`, got {:?}",
            eval(bad_div)
        );
    }

    // Unknown LHS controls: do not fold and do not eagerly fault on RHS.
    for unknown in [
        "x && false",
        "x && true",
        "x || false",
        "x || true",
        "x && ((1 << 64) == 0)",
        "x || ((1 << 64) == 0)",
        "x && ((1 << -1) == 0)",
        "x || ((1 >> -1) == 0)",
        "x && ((1 ~/ 0) == 0)",
        "x || ((1 ~/ 0) == 0)",
        "x + (9223372036854775807 + 1)",
        "x == (9223372036854775807 + 1)",
        "x && ((9223372036854775807 + 1) == 0)",
        "x || ((-(-9223372036854775807 - 1)) == 0)",
        "true && x",
        "false || x",
    ] {
        assert_eq!(eval(unknown).unwrap(), None, "expected None for `{unknown}`");
    }
}

#[test]
fn int_overflow_boundaries_and_error_order() {
    use super::solve_test_utils::*;
    use crate::utils::{ReduceError, reduce_simple};

    let eval = |src: &str| {
        let _t = TestResetter;
        let lexer = parse::lex::Lexer::new(src, 0, "test".into());
        let mut parser = parse::Parser::new(lexer);
        let expr = parser.expr();
        assert!(parser.errors().is_empty(), "{src}: {:?}", parser.errors());
        reduce_simple(&expr)
    };

    // Exact 64-bit boundaries stay valid and compare without f64 precision loss.
    assert_eq!(eval("9223372036854775807 + 0").unwrap(), Some(Int(i64::MAX)));
    assert_eq!(eval("-9223372036854775807 - 1").unwrap(), Some(Int(i64::MIN)));
    assert_eq!(eval("(-9223372036854775807 - 1) + 0").unwrap(), Some(Int(i64::MIN)));
    assert_eq!(eval("(-9223372036854775807 - 1) + 1").unwrap(), Some(Int(i64::MIN + 1)));
    assert_eq!(eval("-9223372036854775807").unwrap(), Some(Int(-i64::MAX)));
    assert_eq!(eval("-(-9223372036854775807)").unwrap(), Some(Int(i64::MAX)));
    assert_eq!(eval("+(-9223372036854775807)").unwrap(), Some(Int(i64::MAX)));
    assert_eq!(eval("9223372036854775807 * 1").unwrap(), Some(Int(i64::MAX)));
    assert_eq!(eval("9223372036854775807 * -1").unwrap(), Some(Int(-i64::MAX)));
    assert_eq!(eval("(-9223372036854775807 - 1) * 1").unwrap(), Some(Int(i64::MIN)));
    assert_eq!(eval("(-9223372036854775807 - 1) ~/ 1").unwrap(), Some(Int(i64::MIN)));
    assert_eq!(eval("(-9223372036854775807 - 1) mod 1").unwrap(), Some(Int(0)));
    assert_eq!(eval("9223372036854775807 > 9223372036854775806").unwrap(), Some(True));
    assert_eq!(eval("(-9223372036854775807 - 1) < -9223372036854775807").unwrap(), Some(True));

    // Short-circuited logical RHS skips overflow without faulting.
    for (src, want) in [
        ("false && ((9223372036854775807 + 1) == 0)", False),
        ("true || ((-(-9223372036854775807 - 1)) == 0)", True),
        ("false && (((-9223372036854775807 - 1) ~/ -1) == 0)", False),
        ("true || (((-9223372036854775807 - 1) mod -1) == 0)", True),
    ] {
        assert_eq!(eval(src).unwrap(), Some(want), "failed on `{src}`");
    }

    // Overflowing add/sub/mul, unary -/+, and MIN div/rem all return ReduceError::Overflow.
    for bad in [
        "9223372036854775807 + 1",
        "(-9223372036854775807 - 1) + -1",
        "4611686018427387904 + 4611686018427387904",
        "(-9223372036854775807 - 1) - 1",
        "9223372036854775807 - -1",
        "0 - (-9223372036854775807 - 1)",
        "9223372036854775807 * 2",
        "(-9223372036854775807 - 1) * -1",
        "(-9223372036854775807 - 1) * 2",
        "3037000500 * 3037000500",
        "-(-9223372036854775807 - 1)",
        "+(-9223372036854775807 - 1)",
        "(-9223372036854775807 - 1) ~/ -1",
        "(-9223372036854775807 - 1) mod -1",
    ] {
        assert!(
            matches!(eval(bad), Err(ReduceError::Overflow(_))),
            "expected ReduceError::Overflow for `{bad}`, got {:?}",
            eval(bad)
        );
    }

    // Left-to-right error order between overflow, div-by-zero, and invalid shift.
    assert!(matches!(
        eval("(9223372036854775807 + 1) + (1 ~/ 0)"),
        Err(ReduceError::Overflow(_))
    ));
    assert!(matches!(
        eval("(1 ~/ 0) + (9223372036854775807 + 1)"),
        Err(ReduceError::DivideByZero(_))
    ));
    assert!(matches!(
        eval("(9223372036854775807 + 1) + (1 << 64)"),
        Err(ReduceError::Overflow(_))
    ));
    assert!(matches!(
        eval("(1 << 64) + (9223372036854775807 + 1)"),
        Err(ReduceError::InvalidShift(_))
    ));
    let nested = eval("(9223372036854775807 + 1) + 1");
    let Err(ReduceError::Overflow(loc)) = nested else {
        panic!("expected Overflow for `(9223372036854775807 + 1) + 1`, got {nested:?}");
    };
    assert_eq!(loc.span.start, 1, "inner overflow should fail before outer");
}

// Cannot be reduced
test_reduction!(access, "foo.bar" => None);
test_reduction!(block_with_stmts, "{ let a = 0; 0 }" => None);
test_reduction!(r#break, "break 0" => None);
test_reduction!(call, "foo()" => None);
test_reduction!(collect, "collect 0" => None);
test_reduction!(r#continue, "continue" => None);
test_reduction!(r#for, "for a in b {}" => None);
test_reduction!(ident, "foo" => None);
test_reduction!(r#loop, "loop {}" => None);
test_reduction!(r#match, "match foo {}" => None);
test_reduction!(coalescence, "foo ?? bar" => None);
test_reduction!(r#return, "return 0" => None);
test_reduction!(unwrap, "a!" => None);
test_reduction!(r#while, "while foo {}" => None);
