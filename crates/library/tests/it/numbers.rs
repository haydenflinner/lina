use crate::test_runner;

test_run!(
    int_abs,
    "(7).abs()" => "7",
    "(0).abs()" => "0",
    "(-5).abs()" => "5",
    "(-1).abs()" => "1",
    "(1).abs()" => "1",
    "(42).abs()" => "42",
    "(-42).abs()" => "42",
    "(+7).abs()" => "7",
    "(-(-7)).abs()" => "7",
    "(+(-7)).abs()" => "7",
    "(-(+7)).abs()" => "7",
);

// r[verify lina.int.checked]
test_run!(
    int_abs_near_bounds_and_bulk_parity,
    "fn abs_scalar(xs: [int]) -> [int] {
         let out: [int] = [];
         for x in xs {
             out.push(x.abs());
         }
         out
     }
     fn abs_bulk(xs: [int]) -> [int] {
         for x in xs collect x.abs()
     }
     fn id_abs(x: int) -> int { x.abs() }
     let near_min = int::MIN + 1;
     let sample = [int::MIN + 1, int::MIN + 2, -42, -1, 0, 1, 42, int::MAX - 1, int::MAX];",
    "int::MAX.abs()" => "9223372036854775807",
    "(int::MAX - 1).abs()" => "9223372036854775806",
    "(int::MIN + 1).abs()" => "9223372036854775807",
    "(-9223372036854775807).abs()" => "9223372036854775807",
    "(int::MIN + 2).abs()" => "9223372036854775806",
    "(-int::MAX).abs()" => "9223372036854775807",
    "near_min.abs()" => "9223372036854775807",
    "id_abs(near_min)" => "9223372036854775807",
    "id_abs(0)" => "0",
    "id_abs(-1)" => "1",
    "abs_scalar(sample) == abs_bulk(sample)" => "true",
    "abs_scalar(sample)" => "[9223372036854775807, 9223372036854775806, 42, 1, 0, 1, 42, 9223372036854775806, 9223372036854775807]",
);

// r[verify lina.op.wrap]
test_run!(
    int_wrap_boundaries_and_signed_floored_semantics,
    "fn wrap_scalar(xs: [int], m: int) -> [int] {
         let out: [int] = [];
         for x in xs {
             out.push(x.wrap(m));
         }
         out
     }
     fn wrap_collect(xs: [int], m: int) -> [int] {
         for x in xs collect x.wrap(m)
     }
     fn wrap_neg1(x: int) -> int { x.wrap(-1) }
     let min_i = -9223372036854775807 - 1;
     let neg1 = -1;
     let sample = [int::MIN, int::MIN + 1, -9, -1, 0, 1, 9, int::MAX - 1, int::MAX];",
    // Repro: i64::MIN.wrap(-1) must produce 0, never ICE.
    "min_i.wrap(-1)" => "0",
    "min_i.wrap(neg1)" => "0",
    "int::MIN.wrap(-1)" => "0",
    "wrap_neg1(min_i)" => "0",
    "wrap_neg1([min_i, int::MIN + 1, -1, 0, 1, int::MAX])" => "[0, 0, 0, 0, 0, 0]",
    "wrap_scalar(sample, -1)" => "[0, 0, 0, 0, 0, 0, 0, 0, 0]",
    "wrap_collect(sample, -1)" => "[0, 0, 0, 0, 0, 0, 0, 0, 0]",
    "wrap_scalar(sample, -4) == wrap_collect(sample, -4)" => "true",
    "wrap_scalar(sample, 4) == wrap_collect(sample, 4)" => "true",
    // Extreme dividends & moduli: MIN, MAX, zero, negative, positive.
    "int::MIN.wrap(1)" => "0",
    "int::MIN.wrap(-2)" => "0",
    "int::MIN.wrap(2)" => "0",
    "int::MIN.wrap(-3)" => "-2",
    "int::MIN.wrap(3)" => "1",
    "int::MIN.wrap(-5)" => "-3",
    "int::MIN.wrap(5)" => "2",
    "int::MIN.wrap(int::MIN)" => "0",
    "int::MIN.wrap(int::MIN + 1)" => "-1",
    "int::MIN.wrap(int::MAX)" => "9223372036854775806",
    "(int::MIN + 1).wrap(-1)" => "0",
    "(int::MIN + 1).wrap(int::MIN)" => "-9223372036854775807",
    "(int::MIN + 1).wrap(int::MAX)" => "0",
    "int::MAX.wrap(-1)" => "0",
    "int::MAX.wrap(1)" => "0",
    "int::MAX.wrap(int::MIN)" => "-1",
    "int::MAX.wrap(int::MAX)" => "0",
    "(1).wrap(int::MIN)" => "-9223372036854775807",
    "(-1).wrap(int::MIN)" => "-1",
    "(-1).wrap(int::MAX)" => "9223372036854775806",
    "(0).wrap(-1)" => "0",
    "(0).wrap(1)" => "0",
    "(0).wrap(int::MIN)" => "0",
    "(0).wrap(int::MAX)" => "0",
    "(9).wrap(-4)" => "-3",
    "(-9).wrap(-4)" => "-1",
    "(8).wrap(-4)" => "0",
    "(-8).wrap(-4)" => "0",
    "(1).wrap(-4)" => "-3",
    "(-1).wrap(-4)" => "-1",
    // float::wrap non-regression
    "(-0.5).wrap(2.0)" => "1.5",
    "(-9.0).wrap(-4.0)" => "-1.0",
    "(9.0).wrap(-4.0)" => "-3.0",
    "(-9223372036854775808.0).wrap(-1.0) == 0.0" => "true",
    "(9223372036854775808.0).wrap(-1.0)" => "0.0",
);

// r[verify lina.op.wrap]
#[test]
fn int_wrap_vm_matches_wide_i128_control_matrix() {
    fn i128_floored_wrap(n: i64, m: i64) -> i64 {
        let n128 = i128::from(n);
        let m128 = i128::from(m);
        let q_trunc = n128 / m128;
        let r_trunc = n128 - m128 * q_trunc;
        let q_floor = if r_trunc != 0 && ((n128 < 0) != (m128 < 0)) {
            q_trunc - 1
        } else {
            q_trunc
        };
        let r = n128 - m128 * q_floor;
        assert_eq!(m128 * q_floor + r, n128);
        if m128 > 0 {
            assert!(0 <= r && r < m128);
        } else {
            assert!(m128 < r && r <= 0);
        }
        i64::try_from(r).unwrap()
    }

    fn lina_int(v: i64) -> String {
        if v == i64::MIN {
            "int::MIN".to_string()
        } else {
            v.to_string()
        }
    }

    // Exact CLI repro runs cleanly without panicking.
    let repro = "let n = -9223372036854775807 - 1; print(n.wrap(-1));";
    test_runner::try_execute(repro).expect("exact int::MIN.wrap(-1) repro must not fault or ICE");

    let vals: &[i64] = &[
        i64::MIN,
        i64::MIN + 1,
        i64::MIN + 2,
        -1_000_000_007,
        -9,
        -7,
        -4,
        -3,
        -2,
        -1,
        0,
        1,
        2,
        3,
        4,
        7,
        9,
        1_000_000_007,
        i64::MAX - 1,
        i64::MAX,
    ];

    let mut pairs = Vec::new();
    let mut expected = Vec::new();
    for &n in vals {
        for &m in vals {
            if m == 0 {
                continue;
            }
            pairs.push((n, m));
            expected.push(i128_floored_wrap(n, m));
        }
    }

    let ns = pairs
        .iter()
        .map(|(n, _)| lina_int(*n))
        .collect::<Vec<_>>()
        .join(", ");
    let ms = pairs
        .iter()
        .map(|(_, m)| lina_int(*m))
        .collect::<Vec<_>>()
        .join(", ");
    let src = format!(
        "let ns = [{ns}];\n\
         let ms = [{ms}];\n\
         let out: [int] = [];\n\
         for i in 0..ns.len() {{\n\
             out.push(ns[i].wrap(ms[i]));\n\
         }}\n\
         let TEST_VALUE = out;\n"
    );

    let mut vm = vm::Vm::execute(&src, library::std).expect("wrap matrix program compiled and ran");
    let captured = vm.resolve_name("TEST_VALUE").expect("TEST_VALUE bound");
    let expected_str = format!(
        "[{}]",
        expected
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    );
    assert_eq!(format!("{captured}"), expected_str);
}

test_run!(
    int_min,
    "(2).min(7)" => "2",
    "(7).min(2)" => "2",
    "(10).min(-3)" => "-3",
    "(4).min(4)" => "4",
);

test_run!(
    int_max,
    "(2).max(7)" => "7",
    "(7).max(2)" => "7",
    "(10).max(-3)" => "10",
    "(4).max(4)" => "4",
);

test_run!(
    int_clamp_in_range,
    "(5).clamp(1, 10)" => "5",
    "(1).clamp(1, 10)" => "1",
    "(10).clamp(1, 10)" => "10",
);

test_run!(
    int_clamp_below,
    "(-3).clamp(1, 10)" => "1",
    "(0).clamp(1, 10)" => "1",
);

test_run!(
    int_clamp_above,
    "(20).clamp(1, 10)" => "10",
    "(11).clamp(1, 10)" => "10",
);

test_run!(
    int_clamp_negative_range,
    "(-5).clamp(-10, -1)" => "-5",
    "(-50).clamp(-10, -1)" => "-10",
    "(50).clamp(-10, -1)" => "-1",
);

test_run!(
    int_to_str,
    "(42).to_str()" => r#""42""#,
    "(0).to_str()" => r#""0""#,
    "(-7).to_str()" => r#""-7""#,
);

test_run!(
    // r[verify lina.num.convert]
    int_to_float,
    "(3).to_float()" => "3.0",
    "(0).to_float()" => "0.0",
    "(-2).to_float()" => "-2.0",
);

// to_float yields a real float (chains into float-only methods)
test_run!(
    int_to_float_is_float,
    "(2).to_float().sqrt()" => "1.4142135623730951",
    "(9).to_float().sqrt()" => "3.0",
);

test_run!(
    int_methods_chain,
    "(-5).abs().min(3)" => "3",
    "(-20).clamp(1, 10).max(5)" => "5",
);

// int::random(n) is uniform in 0..n; assert the range, not the value
test_run!(
    int_random,
    "int::random(1)" => "0",
);

test_run!(
    int_random_in_range,
    "let n = int::random(100);",
    "n >= 0 && n < 100" => "true",
);

test_run!(
    int_random_small_range,
    "let n = int::random(2);",
    "n == 0 || n == 1" => "true",
);

test_run!(
    float_floor,
    "(3.7).floor()" => "3.0",
    "(3.0).floor()" => "3.0",
    "(-3.2).floor()" => "-4.0",
    "(-3.0).floor()" => "-3.0",
);

test_run!(
    float_ceil,
    "(3.2).ceil()" => "4.0",
    "(3.0).ceil()" => "3.0",
    "(-3.7).ceil()" => "-3.0",
    "(-3.0).ceil()" => "-3.0",
);

test_run!(
    float_round,
    "(3.2).round()" => "3.0",
    "(3.5).round()" => "4.0",
    "(2.5).round()" => "3.0",
    "(-3.5).round()" => "-4.0",
    "(-2.5).round()" => "-3.0",
);

// to_int truncates toward zero (as i64), not floor
test_run!(
    float_to_int_positive,
    "(3.7).to_int()" => "3",
    "(3.2).to_int()" => "3",
    "(3.0).to_int()" => "3",
);

test_run!(
    // r[verify lina.num.convert]
    float_to_int_negative_truncates_toward_zero,
    "(-3.7).to_int()" => "-3",
    "(-3.2).to_int()" => "-3",
    "(-0.9).to_int()" => "0",
);

// to_int truncates, floor rounds down -- they differ for negatives
test_run!(
    float_to_int_differs_from_floor,
    "(-3.5).to_int()" => "-3",
    "(-3.5).floor()" => "-4.0",
);

test_run!(
    float_abs,
    "(4.5).abs()" => "4.5",
    "(0.0).abs()" => "0.0",
    "(-0.0).abs().to_str()" => r#""0.0""#,
    "(-0.0).abs().total_cmp(0.0)" => "0",
    "(-4.0).abs()" => "4.0",
    "(-2.5).abs()" => "2.5",
    "float::MIN.abs() == float::MAX" => "true",
    "float::MAX.abs() == float::MAX" => "true",
    "(-9223372036854775808.0).abs() == 9223372036854775808.0" => "true",
    "float::NEG_INF.abs() == float::INF" => "true",
    "float::INF.abs() == float::INF" => "true",
    "float::NAN.abs().is_nan()" => "true",
);

test_run!(
    float_abs_scalar_bulk_parity,
    "fn abs_scalar(xs: [float]) -> [float] {
         let out: [float] = [];
         for x in xs {
             out.push(x.abs());
         }
         out
     }
     fn abs_bulk(xs: [float]) -> [float] {
         for x in xs collect x.abs()
     }
     let sample = [float::MIN, -9223372036854775808.0, -2.5, -0.0, 0.0, 2.5, float::MAX, float::NEG_INF, float::INF];",
    "abs_scalar(sample) == abs_bulk(sample)" => "true",
    "abs_scalar([-0.0])[0].total_cmp(0.0)" => "0",
    "abs_bulk([-0.0])[0].total_cmp(0.0)" => "0",
);

test_run!(
    float_max,
    "(2.5).max(7.5)" => "7.5",
    "(7.5).max(2.5)" => "7.5",
    "(3.0).max(-1.0)" => "3.0",
);

test_run!(
    float_min,
    "(2.5).min(7.5)" => "2.5",
    "(7.5).min(2.5)" => "2.5",
    "(-1.0).min(3.0)" => "-1.0",
);

test_run!(
    float_sqrt,
    "(9.0).sqrt()" => "3.0",
    "(4.0).sqrt()" => "2.0",
    "(2.0).sqrt()" => "1.4142135623730951",
    "(0.0).sqrt()" => "0.0",
);

test_run!(
    float_format,
    r#"(3.14159).format(0)"# => r#""3""#,
    r#"(3.14159).format(2)"# => r#""3.14""#,
    r#"(3.14159).format(4)"# => r#""3.1416""#,
    r#"(1.0).format(3)"# => r#""1.000""#,
);

// format rounds at the requested precision (half-to-even on the binary repr)
test_run!(
    float_format_rounding,
    r#"(2.5).format(0)"# => r#""2""#,
    r#"(0.125).format(2)"# => r#""0.12""#,
    r#"(3.005).format(2)"# => r#""3.00""#,
);

test_run!(
    float_format_negative,
    r#"(-3.14159).format(2)"# => r#""-3.14""#,
);

test_run!(
    float_methods_chain,
    "(-2.5).abs().floor()" => "2.0",
    "(7.3).floor().to_int()" => "7",
);

// float::random(n) is uniform in 0.0..n; assert the range, not the value
test_run!(
    float_random_in_range,
    "let n = float::random(1.0);",
    "n >= 0.0 && n < 1.0" => "true",
);

test_run!(
    float_random_larger_range,
    "let n = float::random(10.0);",
    "n >= 0.0 && n < 10.0" => "true",
);

// bool::random() returns a bool; we can't pin the value, but it equals itself
test_run!(
    bool_random_is_bool,
    "let b = bool::random();",
    "b == b" => "true",
    "b || !b" => "true",
);

test_run!(
    float_to_str,
    r#"(3.5).to_str()"# => r#""3.5""#,
    r#"(3.0).to_str()"# => "\"3.0\"",
);

test_run!(
    int_pow,
    "(2).pow(10)" => "1024",
    "(7).pow(0)" => "1",
    "(-3).pow(3)" => "-27",
    "(0).pow(0)" => "1",
    "(1).pow(62)" => "1",
    "(2).pow(62)" => "4611686018427387904",
    "(-2).pow(63)" => "-9223372036854775808",
    "(1).pow(5000000000)" => "1",
    "(0).pow(5000000000)" => "0",
    "(-1).pow(5000000000)" => "1",
    "(-1).pow(5000000001)" => "-1",
);

// a negative exponent is a fraction, and a power past int::MAX is an
// error, not a wrapped number
test_fail!(
    int_pow_rejects,
    "let x = (2).pow(-1);",
    "let x = (2).pow(63);",
    "let x = (-2).pow(64);",
    "let x = (10).pow(19);",
    "let x = (2).pow(5000000000);",
);

// a float-only method on an int widens the receiver (`lina.num.widen`)
// r[verify lina.num.widen]
test_run!(
    int_widens_for_float_methods,
    "(9).sqrt()" => "3.0",
    "(3).format(2)" => r#""3.00""#,
);

// arity / type mismatches
test_fail!(
    method_arity_and_type_mismatches,
    "let x = (3).min();",
    "let x = (3).clamp(1);",
    "let x = (3).min(2.0);",
    "let x = (3.5).format(2.0);"
);

// instance method dispatch on a user struct
test_run!(
    instance_method_dispatch,
    "struct Pair { a: int, b: int }
     impl Pair {
         fn sum(self) -> int { self.a + self.b }
         fn scaled(self, k: int) -> int { self.sum() * k }
     }
     let p = Pair { a = 3, b = 4 };",
    "p.sum()" => "7",
    "p.scaled(2)" => "14",
);

// std::math::PI
test_run!(
    math_pi_value,
    "use std::math::PI;",
    "PI" => "3.141592653589793",
);

test_run!(
    math_pi_is_float,
    "use std::math::PI;
     let p: float = PI;",
    "p" => "3.141592653589793",
);

test_run!(
    math_pi_arithmetic,
    "use std::math::PI;",
    "PI * 2.0" => "6.283185307179586",
    "PI > 3.0" => "true",
    "PI < 4.0" => "true",
);

test_run!(
    math_pi_in_expression,
    "use std::math::PI;
     let r: float = 2.0;",
    "PI * r * r" => "12.566370614359172",
);

// int literal coerces to float in float arithmetic, so PI + 1 is valid float
test_run!(
    math_pi_int_literal_coerces,
    "use std::math::PI;",
    "PI + 1" => "4.141592653589793",
);

// PI is float, not int -- binding it to an int slot must be rejected
test_fail!(math_pi_not_int, "use std::math::PI; let _: int = PI;");

test_run!(
    float_trig_and_friends,
    "(0.0).sin()" => "0.0",
    "(0.0).cos()" => "1.0",
    "(1.0).atan2(1.0).to(\"rad\") * 4.0 == std::math::PI" => "true",
    "(2.0).pow(10.0)" => "1024.0",
    "(1.0).exp().ln()" => "1.0",
    "(0.0).tanh()" => "0.0",
    "(20.0).tanh()" => "1.0",
    "(0.0).sinh()" => "0.0",
    "(0.0).cosh()" => "1.0",
    "(5.5).clamp(0.0, 1.0)" => "1.0",
    "(-2.5).clamp(0.0, 1.0)" => "0.0",
    "(-3.0).signum()" => "-1.0",
    "std::math::TAU == 2.0 * std::math::PI" => "true",
);

test_fail!(
    number_method_without_call_is_not_a_value,
    "1.max;",
    "1.5.min;",
    r#"f"{3.max}";"#,
);

// r[verify lina.num.text]
// a float's text reads back as the same float: `print`, `"{x}"` and
// `to_str()` agree, a whole number keeps its `.0`, and the corners are
// spelled as the constants that name them
test_run!(
    float_text_is_a_float_literal,
    "(2.0).to_str()" => "\"2.0\"",
    "(0.0).to_str()" => "\"0.0\"",
    "(-0.0).to_str()" => "\"-0.0\"",
    "(0.1).to_str()" => "\"0.1\"",
    "(0.1 + 0.2).to_str()" => "\"0.30000000000000004\"",
    "(1e21).to_str()" => "\"1e21\"",
    "(1.0 / 0.0).to_str()" => "\"float::INF\"",
    "(-1.0 / 0.0).to_str()" => "\"float::NEG_INF\"",
    "(0.0 / 0.0).to_str()" => "\"float::NAN\"",
    "f\"{2.0} and {7}\"" => "\"2.0 and 7\"",
    "[1.0, 2.5, 3.0]" => "[1.0, 2.5, 3.0]",
    "360.0" => "360.0",
);

// r[verify lina.num.text]
// the primitive serde: a float's text is mimas source, and reading it
// back prints the same text again
#[test]
fn float_text_round_trips_through_the_lexer() {
    for src in [
        "2.0",
        "0.0",
        "-0.0",
        "0.1",
        "0.1 + 0.2",
        "1e21",
        "1e-7",
        "1.0 / 0.0",
        "-1.0 / 0.0",
        "0.0 / 0.0",
        "float::MAX",
        "float::MIN_POSITIVE",
        "123456789.125",
        "1.0 / 3.0",
    ] {
        let text = test_runner::render("", src);
        let again = test_runner::render("", &text);
        assert_eq!(
            again, text,
            "{src} printed {text}, which read back as {again}"
        );
    }
}

test_run!(
    float_unary_plus_identity_and_const_parity,
    "const C_NEG: float = +(-5.5);
     const C_NZ: float = +(-0.0);
     const C_INT: int = +(-5);
     fn pos_f(x: float) -> float { +x }
     fn abs_f(x: float) -> float { x.abs() }
     fn dir_f(x: float) -> float { let q = (x * 1.0px)↑; q.to(1px) }
     let z = 0.0;
     let nz = -z;
     let xs = [-5.5, nz, 0.0, 7.25];",
    "C_NEG" => "-5.5",
    "C_NZ.to_str()" => "\"-0.0\"",
    "C_INT" => "5",
    "pos_f(-5.5)" => "-5.5",
    "pos_f(nz).to_str()" => "\"-0.0\"",
    "abs_f(-5.5)" => "5.5",
    "abs_f(nz).to_str()" => "\"0.0\"",
    "dir_f(-5.5)" => "-5.5",
    "dir_f(nz).to_str()" => "\"-0.0\"",
    "(for x in xs collect +x).map(|v: float| v.to_str())" => "[\"-5.5\", \"-0.0\", \"0.0\", \"7.25\"]",
    "(for x in xs collect x.abs()).map(|v: float| v.to_str())" => "[\"5.5\", \"0.0\", \"0.0\", \"7.25\"]",
);
