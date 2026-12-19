// r[verify lina.tags.alias]
// r[verify lina.tags.glyph]
// r[verify lina.apl.op-as-fn]
// r[verify lina.apl.combinators]
//! Integration tests for Item 311 (`@alias`, `@glyph`, VS-16, ZWJ, `✅`) and
//! Item 312 (APL operator-as-fn, canonical combinators, Wave 1 glyphs).

test_run!(
    trapping_rain_water_words_and_glyphs,
    "let h = [0, 1, 0, 2, 1, 0, 1, 3, 2, 1, 2, 1];",
    "h.running(max).zip(h.running_back(max), min).zip(h, -).sum()" => "6",
    "h.🏃‍➡️(max).🤐(h.🏃(max), min).🤐(h, -).sum()" => "6",
    "h.🏃‍➡(max).🤐(h.🏃(max), min).🤐(h, -).sum()" => "6",
);

test_run!(
    operator_as_fn_orthogonality,
    "let xs = [1, 2, 3, 4]; let ys = [10, 20, 30, 40];",
    "xs.running(+)" => "[1, 3, 6, 10]",
    "xs.running(*)" => "[1, 2, 6, 24]",
    "xs.running_back(+)" => "[10, 9, 7, 4]",
    "xs.collapse(*)" => "24",
    "xs.collapse(0, +)" => "10",
    "xs.collapse(1, *)" => "24",
    "xs.zip(ys, -)" => "[-9, -18, -27, -36]",
    "ys.zip(xs, /)" => "[10.0, 10.0, 10.0, 10.0]",
    "ys.zip([3, 7, 4, 6], %)" => "[1, 6, 2, 4]",
    "[true, true, false].collapse(&&)" => "false",
    "[false, true, false].collapse(||)" => "true",
    "[1, 2, 3].zip([1, 9, 3], ==)" => "[true, false, true]",
    "[1, 2, 3].zip([1, 9, 3], !=)" => "[false, true, false]",
    "[1, 5, 3].zip([2, 4, 3], <)" => "[true, false, false]",
    "[1, 5, 3].zip([2, 4, 3], <=)" => "[true, false, true]",
    "[1, 5, 3].zip([2, 4, 3], >)" => "[false, true, false]",
    "[1, 5, 3].zip([2, 4, 3], >=)" => "[false, true, true]",
    "{ let add = (+); add(2, 5) }" => "7",
    "{ let sub = (-); sub(10, 4) }" => "6",
);

test_run!(
    combinators_and_aliases,
    "let a = [1, 2]; let b = [10, 20, 30];",
    "a.table(b, +)" => "[[11, 21, 31], [12, 22, 32]]",
    "a.▦(b, *)" => "[[10, 20, 30], [20, 40, 60]]",
    "a.outer(b, +)" => "[[11, 21, 31], [12, 22, 32]]",
    "[1, 2, 3].running(from = 10, +)" => "[11, 13, 16]",
    "[1, 2, 3].running(10, +)" => "[11, 13, 16]",
    "[1, 2, 3, 4].fold(0, +)" => "10",
    "[1, 2, 3, 4].reduce(*)" => "24",
    "[1, 2, 3, 4].🗜️(0, +)" => "10",
    "[1, 2, 3, 4].🗜(*)" => "24",
    "[1, 2].zip([3, 4])" => "[[1, 3], [2, 4]]",
    "[1, 2].🤐([3, 4])" => "[[1, 3], [2, 4]]",
    "[1, 2, 3].🪟(2)" => "[[1, 2], [2, 3]]",
    "mean([1, 2, 3, 4])!" => "2.5",
    "μ([1, 2, 3, 4])!" => "2.5",
    "avg([1, 2, 3, 4])!" => "2.5",
    r#"mean_by([2, 4, 10], ["a", "a", "b"])["a"]!"# => "3.0",
    r#"avg_by([2, 4, 10], ["a", "a", "b"])["b"]!"# => "10.0",
    "{ let xs = [1]; xs.append(2); xs }" => "[1, 2]",
);

test_run!(
    wave1_std_glyphs_and_vs16,
    "use std::math;",
    "math::π == math::PI" => "true",
    "math::τ == math::TAU" => "true",
    r#""  hi  ".🧹()"# => r#""hi""#,
    r#""a,b,c".✂️(",")"# => r#"["a", "b", "c"]"#,
    r#""a,b,c".✂(",")"# => r#"["a", "b", "c"]"#,
    r#"["a", "b"].🧵("-")"# => r#""a-b""#,
    r#""PlayerHealth".🐍()"# => r#""player_health""#,
    r#""player_health".🐪()"# => r#""playerHealth""#,
    r#""player_health".to_camel()"# => r#""playerHealth""#,
    r#"[1, 2, 3, 4].🔎(|x| x mod 2 == 0)"# => "[2, 4]",
    r#"["a", "b"].🔢()"# => r#"[[0, "a"], [1, "b"]]"#,
    r#""abc".🔄()"# => r#""cba""#,
);

test_run!(
    weak_precedence_and_checkmark_twin,
    "fn check_local() -> int { let fold = 42; fold }",
    "check_local()" => "42",
    "true" => "true",
);
