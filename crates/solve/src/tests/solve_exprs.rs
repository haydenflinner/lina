use super::solve_test_utils::*;
use crate::components::Ty::*;

// Sets and access
test_ty!(array, "[0]" => array!(Int));
test_ty!(tuple, "(0,)" => tuple!(Int));
test_ty!(triple_tuple, "(0, 0, 0)" => tuple!(Int, Int, Int));
test_ty!(dictionary, "{ a : 0 }" => dictionary!(Int));
test_ty!(coerced_array, "[0, null]" => array!(option!(Int)));
test_ty!(coerced_dictionary, "{ a : 0, b : null }" => dictionary!(option!(Int)));
test_ty!(coerced_tuple_with_null, "(0, null)" => tuple!(Int, Null));
test_ty!(
    array_access,
    "let a = [0];",
    "a[0]" => Int,
);
test_ty!(
    tuple_access,
    "let a = (0, 1);",
    "a.0" => Int,
);
test_fail!(
    tuple_access_out_of_bounds,
    "let a = (0, 1);
    let b = a.2;"
);
test_ty!(
    optional_array_access,
    "let a: [int]? = null;",
    "a?[0]" => option!(Int),
);
test_ty!(
    dictionary_access,
    "let a = { foo : [0] };",
    "a[\"foo\"]" => option!(array!(Int)),
);
test_ty!(
    optional_dictionary_access,
    "let a: {int}? = null;",
    "a?[\"foo\"]" => option!(Int),
);
test_ty!(
    chained_sets,
    "let a = [ { foo : [ [0] ] } ];",
    "a[0][\"foo\"]?[0][0]" => option!(Int),
);
test_ty!(
    chained_optional_set_accesses,
    "let a: [[{int}?]?]? = null;",
    "a?[0]?[0]?[\"foo\"]" => option!(Int),
);
test_ty!(dict_index_is_option, "let d = { a : 0 };", "d[\"a\"]" => option!(Int));
test_fail!(
    plain_index_after_dict,
    "let d = { a : { b : 0 } }; let y = d[\"a\"][\"b\"];"
);
test_fail!(
    plain_dot_on_option,
    "struct Foo { x: int }
     let a: Foo? = null;
     let y = a.x;"
);
test_ty!(
    taint_square_then_dot,
    "struct Foo { x: int }
     let a: [Foo]? = null;",
    "a?[0].x" => option!(Int),
);
test_ty!(
    taint_dot_then_square,
    "struct Foo { items: [int] }
     let a: Foo? = null;",
    "a?.items[0]" => option!(Int),
);
test_fail!(
    taint_stops_at_grouping,
    "let a = [ { foo : [[0]] } ]; let y = (a[0][\"foo\"]?[0])[0];"
);
// one `?` per dict you reach through. dict<dict<array>>: the `["y"]` miss needs its own `?`, so a
// single `?` then plain `[0]` is rejected; `?[0]` is required.
test_fail!(
    dict_dict_array_one_question,
    "let f: {{[int]}} = dict::new(); let y = f[\"x\"]?[\"y\"][0];"
);
test_ty!(
    dict_dict_array_two_questions,
    "let f: {{[int]}} = dict::new();",
    "f[\"x\"]?[\"y\"]?[0]" => option!(Int),
);
// a terminal dict option is fine -- you only need a `?` to reach *through* one.
test_ty!(
    dict_dict_terminal_option,
    "let f: {{int}} = dict::new();",
    "f[\"x\"]?[\"y\"]" => option!(Int),
);

// Blocks
test_ty!(block_no_yield, "{}" => Unit);
test_ty!(block_yield, "{ 0 }" => Int);
test_fail!(
    block_isolated_scope,
    "{ let x = 0; }
    let y = x;"
);

// Loops / control flows
test_ty!(loop_infinite, "loop {}" => Never);
test_ty!(loop_unit, "loop { break; }" => Unit);
test_ty!(loop_value, "loop { break 0; }" => Int);
test_ty!(loop_collect, "loop { collect 0; break; }" => array!(Int));
test_ty!(loop_collect_infinite, "loop { collect 0; }" => Never);
test_ty!(loop_with_only_continue, "loop { continue; }" => Never);
test_ty!(while_empty, "while true {}" => Unit);
test_ty!(while_value, "while true { break 0; }" => option!(Int));
test_ty!(while_break_str, "while true { break \"a\"; }" => option!(Str));
test_ty!(while_let, "while let a = 0 { break a + 1; }" => option!(Int));
test_ty!(
    while_let_on_option,
    "let a: int? = 0;
    let c = while let b = a { break b + 1; };",
    "c" => option!(Int)
);
test_ty!(while_collect, "while true { collect 0; }" => array!(Int));
test_ty!(for_in, "for x in [] {}" => Unit);
test_ty!(for_in_str, "for x in \"foo\" { collect x }" => array!(Str));
test_ty!(for_in_int, "for x in 5 { collect x }" => array!(Int));
test_ty!(for_in_break, "for x in [] { break; }" => Unit);
test_ty!(for_in_break_unit, "for x in [] { break (); }" => Unit);
test_ty!(for_in_break_value, "for x in [] { break 0; }" => option!(Int));
test_ty!(for_in_dict, "for (x, y) in { foo : 10 } { break y; }" => option!(Int));
test_ty!(
    for_in_break_option,
    "for x in [] {
        if true {
            break 0;
        } else {
            break null;
        }
    }" => option!(Int)
);
test_ty!(
    for_in_nested_break,
    "for x in [0, 1, 2] {
        break for y in [3, 4, 5] {
            break y;
        };
    }" => option!(Int)
);
test_ty!(for_in_collect, "for x in [0] { collect x; }" => array!(Int));
test_ty!(
    for_in_yields_element_type,
    "let a = [1.0, 2.0];
     let b = for x in a { collect x; };",
    "b" => array!(Float)
);
test_fail!(for_in_no_mut_iter, "for i in 1 { i = 0; }");
test_ty!(
    nested_collection,
    "let a = [0, 1, 2];
    let b = [0, 1, 2];",
    "for x in a {
        collect for y in b {
            collect y;
        };
    }" => array!(array!(Int))
);
test_ty!(
    for_in_collect_and_break,
    "for x in [0, 1, 2] {
        if x >= 1 {
            collect x;
        } else {
            break;
        }
    }" => array!(Int)
);
test_fail!(for_in_drop_value, "for x in [] { 0 }");
test_fail!(
    for_in_break_while_collection,
    "for x in [] { break 0; collect 0; }"
);
test_ty!(
    for_over_dict,
    r#"let d = { a : 1, b : 2 };
    let keys = for (k, v) in d collect k;"#,
    "keys" => array!(Str)
);

test_fail!(loop_break_while_collection, "loop { break 0; collect 0; }");
test_fail!(break_out_of_context, "break;");
test_fail!(collect_out_of_context, "collect 0;");
test_fail!(continue_out_of_context, "continue;");
test_fail!(return_out_of_context, "return;");

// Equality
test_ty!(
    equalities,
    "1 == 1" => Bool,
    "1 != 1" => Bool,
    "1 > 1" => Bool,
    "1 >= 1" => Bool,
    "1 < 1" => Bool,
    "1 <= 1" => Bool,
    "1 == 1.0" => Bool,
);
test_ty!(
    option_equality,
    "let a: int? = 1;",
    "a == 1" => Bool,
    "a == null" => Bool,
);
test_fail!(error_from_invalid_type_comp, "1 == true;");
test_fail!(error_from_invalid_ord_comp, "1 > true;");
test_ty!(string_ordering, "\"a\" > \"b\"" => Bool);
test_fail!(string_int_ordering, "let a = \"a\" > 1;");
test_fail!(
    string_option_ordering,
    "let s: str? = null; let a = s < \"b\";"
);
test_fail!(bool_ordering, "let a = true > false;");
test_fail!(array_ordering, "let a = [] > [];");
test_fail!(dict_ordering, "let a = dict::new() > dict::new();");
test_fail!(null_ordering, "let a = null > null;");

// Evaluations
test_ty!(
    numerical_evaluations,
    "1 + 1" => Int,
    "1.0 * 1.0" => Float,
    "1.0 / 1.0" => Float,
    "1 mod 1" => Int,
    "1 ~/ 1" => Int,
    "1 & 1" => Int,
    "1 | 1" => Int,
    "1 ⊕ 1" => Int,
    "1 << 1" => Int,
    "1 >> 1" => Int,
);
test_ty!(
    // r[verify lina.num.div]
    int_division_yields_float,
    "1 / 1" => Float,
    "7 ÷ 2" => Int,
    "7 div 2" => Int,
    "7 ~/ 2" => Int,
    "(16, 12) ÷ (2, 2)" => tuple!(Int, Int),
    "{ let (h, w) = (16, 12) ÷ (2, 2); h }" => Int,
    "{ let (q, r) = quot_rem(7, 2); (q, r) }" => tuple!(Int, Int),
);

#[test]
fn float_division_in_int_slot_suggests_obelus_and_div() {
    let err = TEST_SESSION
        .with(|s| {
            let mut s = s.borrow_mut();
            s.reset();
            s.run("fn mid(a: int, b: int) -> int { (a + b) / 2 }", "test")
        })
        .expect_err("expected a type mismatch for `/` in `int` return");
    let rendered = format!("{err:?}");
    assert!(
        rendered.contains("÷") && rendered.contains("div") && rendered.contains("expected int but found float"),
        "expected helpful division diagnostic, got:\n{rendered}"
    );
}
test_ty!(
    // r[verify lina.num.percent]
    percent_spellings,
    "7 % 3" => Int,
    "7%3" => Int,
);
test_ty!(
    // r[verify lina.num.promotion]
    int_float_mixed_arithmetic,
    "1 + 0.1" => Float,
    "1 - 0.1" => Float,
    "1 * 0.1" => Float,
    "0.1 + 1" => Float,
);
test_ty!(
    tuple_evaluations,
    "(0, 0) + (0, 0)" => tuple!(Int, Int),
    "(0, 0) - (0, 0)" => tuple!(Int, Int),
    "(0, 0) / (0, 0)" => tuple!(Float, Float),
    "(0, 0) * (0, 0)" => tuple!(Int, Int),
    "(0, 0) ~/ (0, 0)" => tuple!(Int, Int),
    "(0, 0) mod (0, 0)" => tuple!(Int, Int),
    "(0, 0) ⊕ (0, 0)" => tuple!(Int, Int),
    "(0, 0) << (0, 0)" => tuple!(Int, Int),
    "(0, 0) >> (0, 0)" => tuple!(Int, Int),
    "(0, 0.0) + (0.0, 0)" => tuple!(Float, Float),
    "(true, false) & (false, true)" => tuple!(Bool, Bool),
);
test_ty!(string_addition, r#""hi" + "hi""# => Str);
test_fail!(tuple_eval_mismatch, "let a = (0, 0) + (0, 0, 0);");
test_fail!(error_from_float_bitwise, "1.0 & 1.0;");
test_fail!(bitwise_not_on_float, "let a = ~1.0;");
test_fail!(bitwise_not_on_bool, "let a = ~true;");
test_fail!(string_plus_int, "let a = \"foo\" + 1;");
test_fail!(string_subtraction, "let a = \"foo\" - \"bar\";");
test_fail!(add_option_int, "let a: int? = 1; let b = a + 1;");

// Groupings
test_ty!(empty_grouping, "()" => Unit);
test_ty!(grouping, "(0)" => Int);

// If
test_ty!(empty_if, "if true {}" => Unit);
test_ty!(empty_if_else, "if true {} else {}" => Unit);
test_ty!(filled_if_else, "if true { 0 } else { 0 }" => Int);
test_ty!(chained_if_else, "if true { 0 } else if false { 0 } else { 0 }" => Int);
test_fail!(non_bool_if_condition, "if 0 {}");
test_fail!(non_unit_if_without_else, "if true { 0 }");
test_fail!(
    if_else_mismatched_types,
    "if true { 0 } else if true { 0 } else { [] }"
);
test_fail!(
    bind_on_refutable_if_flow,
    "let a: int = if true { 0 } else if false { 1 };"
);

// if let
test_ty!(if_let, "if let a = 0 {}" => Unit);
test_ty!(
    if_let_tuple,
    "let a = (0, 1.0);
    let d = if let (b, c) = a { c } else { 0.0 };",
    "d" => Float,
);
test_ty!(
    if_let_op,
    "let a: int? = null;",
    "if let a? = a { a } else { 1 }" => Int,
);
test_ty!(
    if_let_literal_int,
    "let n = 5;",
    "if let 5 = n { 1 } else { 0 }" => Int,
);
test_ty!(
    if_let_literal_bool,
    "let b = true;",
    "if let true = b { 1 } else { 0 }" => Int,
);
test_ty!(
    if_let_literal_str,
    r#"let s = "hi";"#,
    r#"if let "hi" = s { 1 } else { 0 }"# => Int,
);
test_ty!(
    if_let_struct,
    "struct Pair { a: int, b: int }
     let p = Pair { a = 1, b = 2 };",
    "if let Pair { a, b } = p { a + b } else { 0 }" => Int,
);
test_ty!(
    if_let_tuple_struct,
    "struct Wrap(int);
     let w = Wrap(7);",
    "if let Wrap(x) = w { x } else { 0 }" => Int,
);
test_ty!(
    if_let_enum_unit_variant,
    "enum Color { Red, Blue }
     let c = Color::Red {};",
    "if let Color::Red = c { 1 } else { 0 }" => Int,
);
test_ty!(
    if_let_enum_tuple_variant,
    "enum Shape { Circle(int), Square(int, int) }
     let s = Shape::Circle(3);",
    "if let Shape::Circle(r) = s { r } else { 0 }" => Int,
);
test_ty!(
    if_let_enum_struct_variant,
    "enum Msg { Quit, Move { x: int, y: int } }
     let m = Msg::Move { x = 1, y = 2 };",
    "if let Msg::Move { x, y } = m { x + y } else { 0 }" => Int,
);
test_ty!(
    if_let_or,
    "let n = 1;",
    "if let 0 | 1 = n { 1 } else { 0 }" => Int,
);

test_ty!(
    if_let_null_pattern,
    "let a: int? = 0;",
    "if let b? = a { b } else { 0 }" => Int,
);

// `while let b? = …` binds the value inside an option or a result, as
// `if let b? = …` does; `while let b = o` still unwraps an option itself
// r[verify lina.while.nullbind]
test_ty!(
    while_let_nullbind_option,
    "let a: int? = 0;",
    "while let b? = a { break b + 1; }" => option!(Int),
);
// r[verify lina.while.nullbind]
test_ty!(
    while_let_nullbind_result,
    "fn step(i: int) -> int! { if i < 3 { i } else { raise \"done\" } }",
    "while let b? = step(0) { break b * 2; }" => option!(Int),
    "if let b? = step(0) { b } else { 0 }" => Int,
);
// r[verify lina.while.nullbind]
test_fail!(
    while_let_nullbind_needs_an_option,
    "let a = 0;
     let c = while let b? = a { break b; };",
);

// an `if` expression is a call argument like any other, also to a method
// (snake-royale's `w.net.set("winner", if alive_n == 1 { last.nick } else { "nobody" })`)
test_ty!(
    if_expression_as_call_argument,
    "fn pick(k: str, v: str) -> str { k + v }
     struct Net { tag: str }
     impl Net { fn set(self, k: str, v: str) -> str { k + v + self.tag } }
     let n = Net { tag = \"!\" };
     let alive_n = 1;",
    "pick(\"w\", if alive_n == 1 { \"ann\" } else { \"nobody\" })" => Str,
    "n.set(\"winner\", if alive_n == 1 { \"ann\" } else { \"nobody\" })" => Str,
    "pick(if alive_n > 0 { \"a\" } else { \"b\" }, \"c\")" => Str,
);

// Simple literals
test_ty!(unit, "()" => Unit);
test_ty!(bools, "true" => Bool, "false" => Bool);
test_ty!(int, "1" => Int);
test_ty!(float, "0.1" => Float);
test_ty!(hex, "0xffffff" => Int);
test_ty!(string, r#""foo""# => Str);
test_ty!(fstring_literal_only, r#"f"foo""# => Str);
test_ty!(
    fstring_with_expr,
    "let a = 0;",
    r#"f"a is {a}""# => Str,
);
test_fail!(fstring_unknown_ident, r#"let a = f"{nope}";"#);

// Logical
test_ty!(
    logical,
    "true && false" => Bool,
    "true || false" => Bool,
);
test_fail!(logical_on_int, "let a = 0 && 0;");

// postfix accesses chain onto block expressions (the `while {...}.flatten()` parse bug)
test_ty!(chain_after_match, "match 0 { _ => (1, 2) }.0" => Int);
test_ty!(chain_after_if, "if true { (1, 2) } else { (3, 4) }.0" => Int);
test_ty!(chain_after_loop, "loop { break (1, 2); }.0" => Int);

// Null Coalescence
test_ty!(coalescence, "let a: int? = null;", "a ?? 0" => Int);
test_ty!(
    nested_coalescence,
    "let a: int? = null;
     let b: int? = null;",
    "a ?? b ?? 0" => Int,
);
test_ty!(
    assign_coalesce_operator,
    "let a: int? = null;
    a ??= 1;",
    "a" => option!(Int)
);
test_fail!(invalid_null_coalescence_target, "let a = 0 ?? 0;");

test_ty!(coalesce_null_left, "null ?? 0" => Int);

test_ty!(
    unary,
    "let a = 0;
    let b = false;",
    "+a" => Int,
    "-a" => Int,
    "~a" => Int,
    "!b" => Bool,
);
test_fail!(unary_minus_on_bool, "let a = -true;");

// In expressions
test_ty!(
    in_array,
    "let a = [0, 1, 2];",
    "0 in a" => Bool,
    "0 !in a" => Bool,
);

test_ty!(
    in_str,
    r#""hello" in "say hello world""# => Bool,
    r#""hello" !in "say hello world""# => Bool,
);

test_ty!(
    in_dict,
    r#"let a = { foo : 0 };"#,
    r#""foo" in a"# => Bool,
    r#""foo" !in a"# => Bool,
);

test_fail!(
    in_does_not_search_values,
    "let a = { foo : 0}; let b = 0 in a;"
);

// ice prevention
test_fail!(div_by_zero, "const DIV_ZERO: int = 1 ~/ 0;");
test_fail!(mod_by_zero, "const MOD_ZERO: int = 1 mod 0;");
test_fail!(negative_shift, "const SHIFT_NEG: int = 1 << -1;");
test_fail!(
    giant_hex_const,
    "const GIANT_HEX: int = 0xffffffffffffffffffff;"
);
test_fail!(giant_hex_let, "let a = 0xffffffffffffffffff;");
test_fail!(tuple_ident_index, "let a = (0, 1); let b = a.foo;");
// Matches runtime `BinOp::eval_int` / `lina.int.checked`: const int overflow is a compile error, not wrapped.
test_fail!(
    add_overflow,
    "const ADD_OVER: int = 9223372036854775807 + 1;"
);
test_fail!(
    mul_overflow,
    "const MUL_OVER: int = 9223372036854775807 * 2;"
);
// Matches runtime `BinOp::eval_int` (`0..64` shift count range): wide shift is a compile error, not wrapped.
test_fail!(shift_overflow, "const SHIFT_OVER: int = 1 << 100;");
test_success!(const_tuple, "const T: (int, int) = (1, 2);");
test_success!(
    const_struct,
    "struct S { x: int }
     const S0: S = S { x = 5 };"
);
test_success!(const_dict, "const D: {int} = { a : 1, b : 2 };");

// TypeMismatch shapes
test_fail!(
    let_annotation_mismatch,
    "let a: int = \"str\";",
    "let a: bool = 0;",
    // an int value: a literal `0` would be a float here (`mimas.num.literal`)
    "let n = 0; let a: float = n;",
);
test_fail!(nested_array_element_mismatch, "let a: [[int]] = [[\"x\"]];");
test_fail!(dict_value_mismatch, "let a: {int} = { k: \"x\" };");
test_fail!(tuple_element_mismatch, "let a: (int, str) = (0, 0);");
test_fail!(
    tuple_arity_mismatch,
    "let a: (int, int, int) = (0, 1);",
    "let a: (int, int) = (0, 1, 2);",
);
test_fail!(index_assign_mismatch, "let a = [0]; a[0] = \"x\";");
test_ty!(string_square_index, "let s = \"hi\";", "s[0]" => Str);
test_fail!(for_iter_elem_used_wrong, "for x in [0] { let y: str = x; }");
test_fail!(while_cond_non_bool, "while 5 {}");
test_fail!(logical_rhs_non_bool, "let x = true && 2;");
test_fail!(
    chained_if_arms_mismatch,
    "let a = if true { 0 } else if true { 1 } else { \"x\" };"
);
test_fail!(
    loop_yield_arms_mismatch,
    "loop { break 0; break \"x\"; }",
    "loop { collect 0; collect \"x\"; }",
);

// NotFound positions
test_fail!(notfound_type_annotation, "let a: Nope = 0;");
test_fail!(notfound_in_array, "let a = [missing];");

// IfNeedsElse: a value-yielding if/chain with no else
test_fail!(if_yields_str_without_else, "let x = if true { \"a\" };");
test_fail!(
    if_chain_yields_without_else,
    "let x = if true { 0 } else if false { 1 };"
);

// InvalidEvaluation
test_fail!(eval_str_div, "let x = \"a\" / \"b\";");
test_fail!(eval_bool_plus, "let x = true + false;");
test_fail!(eval_array_plus, "let x = [0] + [1];");
test_fail!(
    eval_dict_plus,
    "let a = {a:0}; let b = {b:1}; let x = a + b;"
);
test_fail!(eval_float_bitor, "let x = 1.0 | 1.0;");
test_fail!(eval_shift_by_float, "let x = 1 << 1.0;");

// InvalidUnary
test_fail!(unary_neg_str, "let x = -\"hello\";");
test_fail!(unary_not_int, "let x = !5;");

// comparison / iter target
test_fail!(compare_structs, "struct S {} let c = S {} > S {};");
test_fail!(
    iter_over_non_iterable,
    "for x in true {}",
    "for x in 1.0 {}",
    "struct S {} for x in S {} {}",
);

// InvalidAccess / InvalidInTarget
test_fail!(
    square_index_on_non_indexable,
    "let x = 5; let y = x[0];",
    "let x = true; let y = x[0];",
);
test_fail!(
    in_on_non_collection,
    "let x = 5 in 10;",
    "let x = true in false;",
);

// loop/flow context errors beyond top-level
test_fail!(collect_in_fn_no_loop, "fn f() { collect 0; }");
test_fail!(continue_in_fn_no_loop, "fn f() { continue; }");
test_fail!(break_value_at_top_level, "break 5;");
test_fail!(return_value_at_top_level, "return 5;");
test_fail!(
    break_value_with_collection,
    "while true { collect 0; break 5; }",
    "for x in [] { collect 0; break 5; }",
);

test_ty!(
    optional_string_square_index,
    "let s: str? = null;",
    "s?[0]" => option!(Str),
);
test_fail!(
    str_square_index_by_str,
    "let s = \"abc\"; let c = s[\"k\"];"
);
// r[verify lina.str.index]
test_fail!(string_index_assign, "let s = \"abc\"; s[0] = \"x\";");

// a `()`-expected block whose tail yields a value names the missing `;`
// and points at the tail line, not the whole block
// r[verify lina.block.semicolon]
#[test]
fn loop_body_tail_value_names_the_semicolon() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| {
            s.borrow_mut().run(
                "let d = { a : 1 };\nfor i in 0..3 {\n    i + 1\n}",
                "test",
            )
        })
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("the block ends in a value, not `()`"), "{rendered}");
    assert!(rendered.contains("end it with `;`"), "{rendered}");
}

// a `-> ()` fn body gets the same tail-line wording
#[test]
fn unit_fn_tail_value_names_the_semicolon() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| s.borrow_mut().run("fn f() -> () { 1 + 2 }", "test"))
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("the block ends in a value, not `()`"), "{rendered}");
}

// controls: statement bodies and `!`-diverging loops still solve
test_success!(loop_body_statements_ok, "for i in 0..3 { let x = i * 2; }");
test_success!(loop_body_diverges_ok, "for i in 0..3 { continue }");

// unique-owner dot-receiver inference on unconstrained type variables
test_success!(
    unique_field_infers_struct_param,
    "struct UniqueItem { only_field: int }
     fn apply<T>(xs: [T], f: (T) -> bool) -> bool { true }
     let xs = [];
     let _ = apply(xs, |x| x.only_field > 0);"
);
test_success!(
    unique_method_infers_receiver,
    "struct Widget { v: int }
     impl Widget { fn only_widget_method(self) -> int { self.v } }
     fn apply<T>(xs: [T], f: (T) -> bool) -> bool { true }
     let xs = [];
     let _ = apply(xs, |w| w.only_widget_method() > 0);"
);
test_fail!(
    ambiguous_field_does_not_guess,
    "struct A { shared: int }
     struct B { shared: int }
     fn apply<T>(xs: [T], f: (T) -> bool) -> bool { true }
     let xs = [];
     let _ = apply(xs, |x| x.shared > 0);"
);

// match / if with a diverging (`Never`) first arm infer the non-diverging arm's type
test_ty!(
    match_never_first_arm_infers_second,
    "fn f(x: int?) -> int! { let y = match x { null => raise \"nope\", v => v! }; return y; }",
    "f(1)!" => Int,
);
test_ty!(
    if_never_then_arm_infers_else,
    "fn f(bad: bool) -> int! { let y = if bad { raise \"nope\" } else { 42 }; return y; }",
    "f(false)!" => Int,
);

// `x!` after a null test passes through while `x`'s payload type is still open
// (`let x = last(xs)` in a loop before anything says what `xs` holds)
// r[verify lina.union.narrow.open-payload]
test_ty!(
    unwrap_after_null_test_on_an_open_payload,
    "fn last<T>(xs: [T]) -> T? { null }
     fn pick() -> int { let xs = []; let t = 0; for _i in 0..3 { let x = last(xs); t = if x == null { 0 } else { x! }; } t }
     fn skip() -> int { let xs = []; let t = 0; for _i in 0..3 { let x = last(xs); if x == null { continue } t = x!; } t }",
    "pick()" => Int,
    "skip()" => Int,
);
// r[verify lina.union.narrow.open-payload]
test_fail!(
    unwrap_on_the_null_arm_of_an_open_payload,
    "fn last<T>(xs: [T]) -> T? { null }
     fn bad() -> int { let xs: [int] = []; let t = 0; for _i in 0..3 { let x = last(xs); if x == null { t = x!; } } t }",
);

// `r?.x`, `r?.m()` and `r?[i]` on a result propagate the raise, then access:
// a result has no null to chain past. On an option `?.` stays the chain.
// r[verify lina.propagate.result-chain]
test_ty!(
    result_chain_propagates,
    "struct P { x: int, xs: [int] }
     impl P { fn dbl(self) -> int { self.x * 2 } }
     fn f(n: int) -> P! { if n > 0 { P { x = n, xs = [n] } } else { raise \"no\" } }
     fn q(n: int) -> [int]! { if n > 0 { [n] } else { raise \"no\" } }
     fn g(n: int) -> int! { f(n)?.x }
     fn h(n: int) -> int! { f(n)?.dbl() }
     fn k(n: int) -> int! { f(n)?.xs[0] }
     fn r(n: int) -> int! { q(n)?[0] }
     fn quiet(n: int) -> int? { f(n)?.x }
     fn o(p: P?) -> int? { p?.x }",
    "g(1)!" => Int,
    "h(1)!" => Int,
    "k(1)!" => Int,
    "r(1)!" => Int,
    "quiet(1)" => option!(Int),
    "o(null)" => option!(Int),
    "{ let p: P? = null; p?.x }" => option!(Int),
);
// r[verify lina.propagate.result-chain]
test_fail!(
    result_chain_needs_somewhere_to_go,
    "struct P { x: int }
     fn f(n: int) -> P! { P { x = n } }
     let a = f(1)?.x;",
    "struct P { x: int }
     fn f(n: int) -> P! { P { x = n } }
     fn g(n: int) -> int { f(n)?.x }",
);

// Const shift parity with runtime InvalidShift (`0 <= count < 64`).
test_fail!(
    const_shift_out_of_range,
    "const X: int = 1 << 64;",
    "const X: int = 1 >> 64;",
    "const X: int = 1 << 65;",
    "const X: int = 1 >> 65;",
    "const X: int = 1 << 4294967295;",
    "const X: int = 1 >> 4294967295;",
    "const X: int = 1 << 4294967296;",
    "const X: int = 1 >> 4294967296;",
    "const X: int = 1 << 9223372036854775807;",
    "const X: int = 1 >> -1;",
    "const X: int = 1 << -64;",
    "const X: int = 0 << 64;",
    "const X: int = 0 >> 64;",
    "const N: int = 64; const X: int = 1 << N;",
    "const XS: [int] = [1 << 64];",
    "const T: (int, int) = (1 >> 64, 0);",
    "const X: int = if true { 1 << 64 } else { 7 };",
    "const X: int = if false { 7 } else { 1 >> 64 };",
    "fn f(x: int = 1 << 64) -> int { x }",
    "fn f(n: int) -> int { 1 << n } const X: int = f(64);",
    "fn f(x: int) -> int where x == (1 << 64) { x } let y = f(1);",
    "fn f(x: int) -> int where x == (1 << 64) { x } let y = f(2);",
);

test_success!(
    const_shift_valid_endpoints_and_dead_branches,
    "const L0: int = 1 << 0;
     const L63: int = 1 << 63;
     const LMIN: int = (-9223372036854775807 - 1) << 1;
     const R0: int = 1 >> 0;
     const R63: int = -1 >> 63;
     const RMIN: int = (-9223372036854775807 - 1) >> 63;
     const Z0: int = 0 << 63;
     const Z1: int = 0 >> 63;
     const DEAD_L: int = if false { 1 << 64 } else { 7 };
     const DEAD_R: int = if true { 7 } else { 1 >> 64 };
     const DEAD_NEG: int = if false { 1 << -1 } else { 7 };
     fn pick(cond: bool, k: int) -> int { if cond { 1 << k } else { 7 } }
     const DEAD_FN: int = pick(false, 64);
     const OK_FN: int = pick(true, 63);"
);

// An invalid literal shift in a body must not falsely fold to `1` and trigger
// a bogus `ensures` refutation ("body always evaluates to 1").
test_success!(
    ensures_does_not_fold_invalid_shift_to_one,
    "fn g() -> int ensures result == 2 { 1 << 64 }"
);

#[test]
fn const_shift_error_order_matches_runtime() {
    use super::solve_test_utils::*;
    let check_err = |src: &str, needle: &str| {
        let _t = TestResetter;
        let err = TEST_SESSION
            .with(|s| s.borrow_mut().run(src, "test"))
            .expect_err(&format!("expected `{src}` to fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };
    check_err(
        "const X = (1 << 64) + (1 ~/ 0);",
        "attempted to shift by an invalid integer",
    );
    check_err(
        "const X = (1 >> 64) + (1 ~/ 0);",
        "attempted to shift by an invalid integer",
    );
    check_err(
        "const X = (1 ~/ 0) + (1 << 64);",
        "attempted to divide by zero",
    );
    check_err(
        "const X = (1 ~/ 0) << 64;",
        "attempted to divide by zero",
    );
    check_err(
        "const X = 1 << (1 ~/ 0);",
        "attempted to divide by zero",
    );
}

// Const logical short-circuiting aligns with native VM while preserving type/name
// checking in skipped operands and left-to-right diagnostics on evaluated operands.
test_success!(
    const_logical_short_circuit_accepts_skipped_faults_and_valid_controls,
    "const S_AND_WIDE_L: bool = false && ((1 << 64) == 0);
     const S_AND_WIDE_R: bool = false && ((1 >> 64) == 0);
     const S_AND_NEG_L: bool = false && ((1 << -1) == 0);
     const S_AND_NEG_R: bool = false && ((1 >> -1) == 0);
     const S_AND_DIV: bool = false && ((1 ~/ 0) == 0);
     const S_AND_BLK: bool = false && ({ let z = 1 << 64; z == 0 });
     const S_OR_WIDE_L: bool = true || ((1 << 64) == 0);
     const S_OR_WIDE_R: bool = true || ((1 >> 64) == 0);
     const S_OR_NEG_L: bool = true || ((1 << -1) == 0);
     const S_OR_NEG_R: bool = true || ((1 >> -1) == 0);
     const S_OR_DIV: bool = true || ((1 ~/ 0) == 0);
     const S_OR_BLK: bool = true || ({ let z = 1 >> 64; z == 0 });
     const LHS_F: bool = (1 << 0) == 2;
     const LHS_T: bool = (1 << 63) < 0;
     const S_AND_REF: bool = LHS_F && ((1 << 64) == 0);
     const S_OR_REF: bool = LHS_T || ((1 >> 64) == 0);
     const S_AND_IF: bool = (if true { false } else { true }) && ((1 << 64) == 0);
     const S_OR_IF: bool = (if true { true } else { false }) || ((1 >> 64) == 0);
     const V_AND_T: bool = true && ((1 << 63) < 0);
     const V_AND_F: bool = true && ((1 << 0) == 2);
     const V_OR_T: bool = false || ((-1 >> 63) == -1);
     const V_OR_F: bool = false || ((1 >> 63) == 1);
     fn guard_unknown_lhs(x: bool) -> bool where x && ((1 << 64) == 0) { x }
     fn call_unknown(b: bool) -> bool { guard_unknown_lhs(b) }
     fn guard_or(x: bool) -> bool where x || ((1 << 64) == 0) { x }
     let ok_or: bool = guard_or(true);"
);

test_fail!(
    const_logical_retains_type_name_and_const_checks_in_skipped_operands,
    "const X: bool = false && missing_flag;",
    "const X: bool = true || missing_flag;",
    "const X: bool = false && ((missing_int << 64) == 0);",
    "const X: bool = false && 123;",
    "const X: bool = true || \"nope\";",
    "const X: bool = false && ((1 << 1.0) == 0);",
    "const X: bool = true || ((1 >> \"x\") == 0);",
    "let dyn_flag = true; const X: bool = false && dyn_flag;",
    "let dyn_flag = false; const X: bool = true || dyn_flag;",
);

#[test]
fn const_logical_evaluated_errors_and_left_to_right_diagnostics() {
    use super::solve_test_utils::*;
    let check_err = |src: &str, needle: &str| {
        let _t = TestResetter;
        let err = TEST_SESSION
            .with(|s| s.borrow_mut().run(src, "test"))
            .expect_err(&format!("expected `{src}` to fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };

    for src in [
        "const X: bool = true && ((1 << 64) == 0);",
        "const X: bool = true && ((1 >> 64) == 0);",
        "const X: bool = true && ((1 << -1) == 0);",
        "const X: bool = true && ((1 >> -1) == 0);",
        "const X: bool = true && ({ let z = 1 << 64; z == 0 });",
        "const X: bool = false || ((1 << 64) == 0);",
        "const X: bool = false || ((1 >> 64) == 0);",
        "const X: bool = false || ((1 << -1) == 0);",
        "const X: bool = false || ((1 >> -1) == 0);",
        "const X: bool = ((1 << 64) == 0) && false;",
        "const X: bool = ((1 >> 64) == 0) || true;",
        "const X: bool = ((1 << -1) == 0) && false;",
        "const X: bool = ((1 >> -1) == 0) || true;",
        "const X: bool = ((1 << 64) == 0) && ((1 ~/ 0) == 0);",
        "const X: bool = ((1 >> -1) == 0) || ((1 ~/ 0) == 0);",
        "const X: bool = ({ let a = 1 << 64; a == 0 }) && ((1 ~/ 0) == 0);",
        "const X: bool = true && (((1 << 64) + (1 ~/ 0)) == 0);",
        "fn g(x: bool) -> bool where x && ((1 << 64) == 0) { x } let r = g(true);",
    ] {
        check_err(src, "attempted to shift by an invalid integer");
    }

    for src in [
        "const X: bool = true && ((1 ~/ 0) == 0);",
        "const X: bool = false || ((1 ~/ 0) == 0);",
        "const X: bool = ((1 ~/ 0) == 0) && ((1 << 64) == 0);",
        "const X: bool = ((1 ~/ 0) == 0) || ((1 << -1) == 0);",
        "const X: bool = ((1 ~/ 0) == 0) && false;",
        "const X: bool = ((1 ~/ 0) == 0) || true;",
        "const X: bool = false || (((1 ~/ 0) + (1 << 64)) == 0);",
    ] {
        check_err(src, "attempted to divide by zero");
    }

    // `where x && ((1 << 64) == 0)` with `x = false` short-circuits to `false` (where-clause failure, not InvalidShift).
    check_err(
        "fn g(x: bool) -> bool where x && ((1 << 64) == 0) { x } let r = g(false);",
        "`where` clause cannot hold",
    );
}

// Const integer overflow parity (`lina.int.checked`): required const paths fail with
// `ConstOverflow` while boundaries, dead branches, and optional folding remain accepted.
test_success!(
    const_overflow_boundaries_dead_branches_and_optional_folding,
    "const MAX: int = 9223372036854775807;
     const MIN: int = -9223372036854775807 - 1;
     const MAX0: int = MAX + 0;
     const MIN0: int = MIN - 0;
     const MIN_P1: int = MIN + 1;
     const NEG_MAX: int = -MAX;
     const POS_NEG_MAX: int = +(-MAX);
     const MIN_DIV1: int = MIN ~/ 1;
     const MIN_MOD1: int = MIN mod 1;
     const CMP_MAX: bool = MAX > (MAX - 1);
     const CMP_MIN: bool = MIN < (MIN + 1);
     const DEAD_ADD: int = if false { 9223372036854775807 + 1 } else { 7 };
     const DEAD_NEG: int = if true { 7 } else { -MIN };
     const DEAD_POS: int = if true { 7 } else { +MIN };
     const DEAD_DIV: int = if false { MIN ~/ -1 } else { 7 };
     const DEAD_MOD: int = if false { MIN mod -1 } else { 7 };
     const DEAD_AND: bool = false && ((MAX + 1) == 0);
     const DEAD_OR: bool = true || ((-MIN) == 0);
     fn pick(c: bool, k: int) -> int { if c { k + 1 } else { 7 } }
     const DEAD_FN: int = pick(false, MAX);
     const OK_FN: int = pick(true, 6);
     let rt_live = 9223372036854775807 + 1;
     let rt_dead = if false { 9223372036854775807 + 1 } else { 0 };
     let rt_dead_neg = if false { -MIN } else { 0 };
     fn ensures_no_wrap() -> int ensures result > 0 { 9223372036854775807 + 1 }
     fn pos_only(x: int) -> int where x > 0 { x }
     let rt_dead_where = if false { pos_only(9223372036854775807 + 1) } else { 42 };
     fn eq_over(x: int) -> int where x == (9223372036854775807 + 1) { x }
     fn call_eq_over_dyn(n: int) -> int { eq_over(n) }
     struct DefOver { x: int = 9223372036854775807 + 1 }
     const DEF_OVERRIDE: DefOver = DefOver { x = 5 };
     let rt_dead_def = if false { DefOver {} } else { DefOver { x = 1 } };"
);

#[test]
fn const_overflow_diagnostics_and_fault_order() {
    use super::solve_test_utils::*;
    let check_err = |src: &str, needle: &str| {
        let _t = TestResetter;
        let err = TEST_SESSION
            .with(|s| s.borrow_mut().run(src, "test"))
            .expect_err(&format!("expected `{src}` to fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };

    for src in [
        "const X: int = 9223372036854775807 + 1;",
        "const X: int = (-9223372036854775807 - 1) - 1;",
        "const X: int = 9223372036854775807 - -1;",
        "const X: int = 9223372036854775807 * 2;",
        "const X: int = (-9223372036854775807 - 1) * -1;",
        "const X: int = -(-9223372036854775807 - 1);",
        "const X: int = +(-9223372036854775807 - 1);",
        "const X: int = (-9223372036854775807 - 1) ~/ -1;",
        "const X: int = (-9223372036854775807 - 1) mod -1;",
        "const A: int = 9223372036854775807; const B: int = A + 1;",
        "const MIN: int = -9223372036854775807 - 1; const NEG: int = -MIN;",
        "const MIN: int = -9223372036854775807 - 1; const POS: int = +MIN;",
        "const XS: [int] = [9223372036854775807 + 1];",
        "const T: (int, int) = (9223372036854775807 * 2, 0);",
        "struct S { x: int } const S0: S = S { x = 9223372036854775807 + 1 };",
        "struct S { x: int } const S0: S = S(9223372036854775807 + 1);",
        "const (A, B) = (9223372036854775807 + 1, 2);",
        "const D: {int} = { a: 9223372036854775807 + 1 };",
        "struct S {} impl S { const BAD: int = 9223372036854775807 + 1; }",
        "fn f() -> int { const BAD: int = 9223372036854775807 + 1; BAD }",
        "const ARR = [1, 2]; const X = ARR[9223372036854775807 + 1];",
        "const ARR = [9223372036854775807, 1]; const X = ARR[0] + ARR[1];",
        "const X: int = if true { 9223372036854775807 + 1 } else { 7 };",
        "const X: int = if false { 7 } else { -(-9223372036854775807 - 1) };",
        "const X: bool = true && ((9223372036854775807 + 1) == 0);",
        "const X: bool = false || ((-(-9223372036854775807 - 1)) == 0);",
        "fn f(x: int = 9223372036854775807 + 1) -> int { x }",
        "fn add1(x: int) -> int { x + 1 } const X: int = add1(9223372036854775807);",
        "fn neg1(x: int) -> int { -x } const X: int = neg1(-9223372036854775807 - 1);",
        "fn f(x: int) -> int where x + 1 > 0 { x } let y = f(9223372036854775807);",
        "const X = (9223372036854775807 + 1) + (1 ~/ 0);",
        "const X = (9223372036854775807 + 1) + (1 << 64);",
        "const X = ({ let a = 9223372036854775807 + 1; a }) + (1 ~/ 0);",
        "fn add1(x: int) -> int { x + 1 } const X = add1(9223372036854775807) + (1 ~/ 0);",
        "struct S { x: int, y: int } const S0 = S(9223372036854775807 + 1, 1 ~/ 0);",
    ] {
        check_err(src, "integer arithmetic overflows");
    }

    for src in [
        "const X = (1 ~/ 0) + (9223372036854775807 + 1);",
        "struct S { x: int, y: int } const S0 = S(1 ~/ 0, 9223372036854775807 + 1);",
    ] {
        check_err(src, "attempted to divide by zero");
    }

    check_err(
        "const X = (1 << 64) + (9223372036854775807 + 1);",
        "attempted to shift by an invalid integer",
    );
}

test_success!(
    const_struct_default_fields_and_rewrites,
    "const BASE: int = 40;
     const N: int = 3;
     struct S { x: int = 1, y: int = 2 }
     const S0 = S {};
     const S_BEFORE: int = S_AFTER_X + 1;
     const S_AFTER_X: int = S0.x;
     const S_PARTIAL = S { y = 9 };
     const S_UPD = S { y = 9, ..S0 };
     const S_UPD_X: int = S_UPD.x;
     const S_GRP = (S {});
     const S_GRP_X: int = (S {}).x;
     const S_EQ: bool = S {} == S { x = 1, y = 2 };
     const S_ARR = [S {}, S { x = 5 }];
     const S_TUP = (S {}, 10);
     const (S_A, S_B) = (S {}, 20);
     const S_REC = { item: S {} };
     const S_IF = if true { S {} } else { S { x = 9 } };
     const S_BLK = { let a = S {}; a };
     fn make_s() -> S { S {} }
     const S_FROM_FN = make_s();
     const S_FROM_FN_X: int = S_FROM_FN.x;
     impl S {
         const ZERO: S = S {};
         const ZERO_SELF: S = Self {};
     }
     fn use_local() -> int {
         const LOCAL = S {};
         LOCAL.x
     }
     struct Inner { a: int = 7 }
     struct Outer { inner: Inner = Inner {}, b: int = BASE + 2 }
     const O0 = Outer {};
     const O0_A: int = O0.inner.a;
     const O0_B: int = O0.b;
     const O1 = O0 with { inner.a = 99 };
     const O1_A: int = O1.inner.a;
     enum E { V { a: int, b: int = 9 }, W { x: int = 4 } }
     const E0 = E::W {};
     const E1 = E::V { a = 1 };
     const E2 = E::V(1);
     const E_ARR = [E::W {}, E::V { a = 2 }];
     struct FloatLit { f: float = 4 }
     const FL0 = FloatLit {};
     const FL0_F: float = FL0.f;
     fn sum3() -> int { let n = 0; for i in 0..4 { n += i; } n }
     struct Comp { x: int = sum3() }
     const COMP0 = Comp {};"
);

#[test]
fn const_struct_default_field_errors_and_safety() {
    use super::solve_test_utils::*;
    let check_err = |src: &str, needle: &str| {
        let _t = TestResetter;
        let err = TEST_SESSION
            .with(|s| s.borrow_mut().run(src, "test"))
            .expect_err(&format!("expected `{src}` to fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };

    for src in [
        "struct DefOver { x: int = 9223372036854775807 + 1 } const DEF_USE: DefOver = DefOver {};",
        "struct DefOver { x: int = 9223372036854775807 + 1 } const DEF_GRP = (DefOver {});",
        "struct DefOver { x: int = 9223372036854775807 + 1 } const DEF_TUP = (DefOver {}, 1 ~/ 0);",
        "struct DefOver { x: int = 9223372036854775807 + 1 } const DEF_ARR = [DefOver {}];",
        "enum E { V { x: int = 9223372036854775807 + 1 } } const E0 = E::V {};",
        "struct Inner { x: int = 9223372036854775807 + 1 } struct Outer { i: Inner = Inner {} } const O0 = Outer {};",
        "struct DefOver { x: int = 9223372036854775807 + 1 } fn mk() -> DefOver { DefOver {} } const S0 = mk();",
    ] {
        check_err(src, "integer arithmetic overflows");
    }

    check_err(
        "struct DefDiv { x: int = 1 ~/ 0 } const BAD = DefDiv {};",
        "attempted to divide by zero",
    );
    check_err(
        "struct DefShift { x: int = 1 << 64 } const BAD = DefShift {};",
        "attempted to shift by an invalid integer",
    );
    check_err(
        "struct S { req: int, opt: int = 1 } const S0 = S {};",
        "missing field",
    );
    check_err(
        "struct S { x: int = S0.x } const S0 = S {};",
        "unresolved constant",
    );
    // Non-const parameter or non-foldable fn inside a block-scoped const must
    // error at compile time rather than promoting to an uninitialized global.
    for src in [
        "struct S { x: int = 1, y: int } fn f(v: int) -> int { const L = S { y = v }; L.y }",
        "fn sum3() -> int { let n = 0; for i in 0..4 { n += i; } n } struct S { x: int = sum3() } fn f() -> int { const L = S {}; L.x }",
        "struct S { x: int = 1 } const S0 = S::default();",
    ] {
        let _t = TestResetter;
        assert!(
            TEST_SESSION
                .with(|s| s.borrow_mut().run(src, "test"))
                .is_err(),
            "expected `{src}` to fail compile-time const checking"
        );
    }
}

test_success!(
    const_structural_equality_alignment,
    "struct S { x: int, y: int }
     const A = S { x = 1, y = 2 };
     const B = S { y = 2, x = 1 };
     const D = S { y = 3, x = 1 };
     const P_POS = S(1, 2);
     const P_REC: S = { y: 2, x: 1 };
     const P_TUP: S = (1, 2);
     impl S { const SELF_S: S = Self { y = 2, x = 1 }; }
     // Compile-time branch guards prove the exact folded boolean value during solve.
     const CHK_EQ: int = if A == B { 1 } else { 1 ~/ 0 };
     const CHK_NE: int = if A != B { 1 ~/ 0 } else { 1 };
     const CHK_DIFF_EQ: int = if A == D { 1 ~/ 0 } else { 1 };
     const CHK_DIFF_NE: int = if A != D { 1 } else { 1 ~/ 0 };
     const CHK_POS: int = if P_POS == B { 1 } else { 1 ~/ 0 };
     const CHK_REC: int = if P_REC == A { 1 } else { 1 ~/ 0 };
     const CHK_TUP: int = if P_TUP == B { 1 } else { 1 ~/ 0 };
     const CHK_SELF: int = if S::SELF_S == A { 1 } else { 1 ~/ 0 };

     // Defaults and `..base` updates
     struct Def { x: int = 1, y: int = 2 }
     const D0 = Def {};
     const D_PART = Def { y = 2 };
     const D_EXPLICIT = Def { x = 1, y = 2 };
     const D_UPD = Def { y = 9, ..D0 };
     const D_UPD_EXP = Def { x = 1, y = 9 };
     const CHK_DEF_1: int = if D_PART == D0 { 1 } else { 1 ~/ 0 };
     const CHK_DEF_2: int = if D_PART == D_EXPLICIT { 1 } else { 1 ~/ 0 };
     const CHK_DEF_NE: int = if D_PART != D_EXPLICIT { 1 ~/ 0 } else { 1 };
     const CHK_UPD_EQ: int = if D_UPD == D_UPD_EXP { 1 } else { 1 ~/ 0 };
     const CHK_UPD_NE: int = if D_UPD != D0 { 1 } else { 1 ~/ 0 };

     // Nested structures & dicts
     struct Outer { inner: Def, tag: int = 5 }
     const O1 = Outer { inner = Def { y = 2 } };
     const O2 = Outer { tag = 5, inner = Def { x = 1, y = 2 } };
     const O3 = Outer { tag = 6, inner = Def {} };
     const CHK_NEST_EQ: int = if O1 == O2 { 1 } else { 1 ~/ 0 };
     const CHK_NEST_NE: int = if O1 != O3 { 1 } else { 1 ~/ 0 };
     const ARR_EQ: int = if [A, B] == [B, A] { 1 } else { 1 ~/ 0 };
     const REC1 = { a: 1, b: 2 };
     const REC2 = { b: 2, a: 1 };
     const CHK_DICT_EQ: int = if REC1 == REC2 { 1 } else { 1 ~/ 0 };
     const CHK_DICT_NE: int = if REC1 != REC2 { 1 ~/ 0 } else { 1 };

     // Enum variants (same variant vs distinct variants vs unit variants)
     enum E { Empty, Other, V { a: int, b: int = 9 }, W { a: int, b: int = 9 } }
     const EV1: E = E::V { b = 9, a = 1 };
     const EV2: E = E::V(1);
     const EW1: E = E::W { a = 1, b = 9 };
     const EE1: E = E::Empty;
     const EE2: E = E::Other;
     const CHK_EV_EQ: int = if EV1 == EV2 { 1 } else { 1 ~/ 0 };
     const CHK_EV_DIFF: int = if EV1 == EW1 { 1 ~/ 0 } else { 1 };
     const CHK_EV_DIFF_NE: int = if EV1 != EW1 { 1 } else { 1 ~/ 0 };
     const CHK_UNIT_EQ: int = if EE1 == E::Empty { 1 } else { 1 ~/ 0 };
     const CHK_UNIT_NE: int = if EE1 != EE2 { 1 } else { 1 ~/ 0 };
     const CHK_UNIT_VS_DATA: int = if EE1 == EV1 { 1 ~/ 0 } else { 1 };

     // Numeric semantics inside reordered structs
     struct F { x: float, y: float }
     const INF = 1e308 * 10.0;
     const NAN = INF - INF;
     const FZ1 = F { x = -0.0, y = 1.0 };
     const FZ2 = F { y = 1.0, x = 0.0 };
     const FN1 = F { x = NAN, y = 1.0 };
     const FN2 = F { y = 1.0, x = NAN };
     const CHK_NEG_ZERO: int = if FZ1 == FZ2 { 1 } else { 1 ~/ 0 };
     const CHK_NAN_EQ: int = if FN1 == FN2 { 1 ~/ 0 } else { 1 };
     const CHK_NAN_NE: int = if FN1 != FN2 { 1 } else { 1 ~/ 0 };
     const BIG1 = S { x = 9007199254740992, y = 0 };
     const BIG2 = S { y = 0, x = 9007199254740993 };
     const CHK_BIG_NE: int = if BIG1 != BIG2 { 1 } else { 1 ~/ 0 };

     // Optional struct vs null
     const OPT_SOME: S? = { y: 2, x: 1 };
     const OPT_NONE: S? = null;
     const CHK_OPT_NE: int = if OPT_SOME != OPT_NONE { 1 } else { 1 ~/ 0 };
     const CHK_OPT_EQ: int = if OPT_SOME == A { 1 } else { 1 ~/ 0 };"
);

#[test]
fn const_struct_equality_preserves_field_eval_order() {
    use super::solve_test_utils::*;
    let check_err = |src: &str, needle: &str| {
        let _t = TestResetter;
        let err = TEST_SESSION
            .with(|s| s.borrow_mut().run(src, "test"))
            .expect_err(&format!("expected `{src}` to fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };

    check_err(
        "struct S { x: int, y: int } const C = S { y = 1 ~/ 0, x = 9223372036854775807 + 1 } == S { x = 1, y = 2 };",
        "attempted to divide by zero",
    );
    check_err(
        "struct S { x: int, y: int } const C = S { x = 9223372036854775807 + 1, y = 1 ~/ 0 } == S { x = 1, y = 2 };",
        "integer arithmetic overflows",
    );
    check_err(
        "struct S { x: int, y: int } const C = S { x = 1, y = 2 } == S { y = 9223372036854775807 + 1, x = 1 ~/ 0 };",
        "integer arithmetic overflows",
    );
    check_err(
        "struct S { x: int, y: int } const C = S { x = 1, y = 2 } == S { y = 1 ~/ 0, x = 9223372036854775807 + 1 };",
        "attempted to divide by zero",
    );
}

// Integer exponentiation (`lina.op.pow.types` & `lina.int.checked`):
// const vs variable, negative literal vs const/computed, float promotion,
// overflow, dead branches, widened float slots, and left-to-right error order.
#[test]
fn int_pow_const_types_boundaries_and_error_order() {
    use crate::{Solver, components::Ty};
    use parse::{Parser, lex::Lexer};

    let run = |src: &str| -> crate::Result<()> {
        let mut solver = Solver::new();
        let mut lib = api::Library::new();
        let make_method = |recv_ty: Ty, name: &str, params: Vec<std::option::Option<Ty>>, ret: Ty| api::ApiMethod {
            recv_ty,
            name: name.into(),
            parameters: params.clone(),
            param_dims: vec![None; params.len()],
            param_names: (0..params.len()).map(|i| format!("arg{i}")).collect(),
            return_ty: Some(ret),
            return_dim: None,
            takes_self: true,
            mutates_recv: false,
            effects: Some(shared::Fx::empty()),
            consumes: vec![false; params.len()],
            consumes_recv: false,
            must_use: false,
            ctor: None,
            doc: String::new(),
            validate: None,
            src: None,
            call: (),
        };
        lib.method(make_method(Ty::Int, "pow", vec![Some(Ty::Int)], Ty::Int));
        lib.method(make_method(Ty::Float, "pow", vec![Some(Ty::Float)], Ty::Float));
        lib.method(make_method(Ty::Int, "to_float", vec![], Ty::Float));
        solver.install_library(&lib);

        let mut sources = std::collections::HashMap::new();
        sources.insert(
            0,
            miette::NamedSource::new("test", std::sync::Arc::<str>::from(src)),
        );
        solver.set_sources(sources);
        let ast = Parser::new(Lexer::new(src, 0, "test".into()))
            .try_into_ast()
            .unwrap();
        solver.solve(&ast)?;
        Ok(())
    };

    let check_err = |src: &str, needle: &str| {
        let err = run(src).expect_err(&format!("expected `{src}` to fail"));
        let msg = err.to_string();
        assert!(
            msg.contains(needle),
            "for `{src}` expected error containing `{needle}`, got `{msg}`"
        );
    };

    run(
        "const P62: int = 2 ^ 62;
         const N63: int = (-2) ^ 63;
         const BASE: int = 2;
         const EXP62: int = 62;
         const P62_VAR: int = BASE ^ EXP62;
         const P10_EXPR: int = (1 + 1) ^ (5 + 5);
         const ZERO_BIG: int = 0 ^ 5000000000;
         const ONE_BIG: int = 1 ^ 5000000000;
         const NEG1_EVEN: int = (-1) ^ 5000000000;
         const NEG1_ODD: int = (-1) ^ 5000000001;
         const POS_NEG1: int = 2 ^ +(-1);
         const POS_BASE: int = (+(-2)) ^ 3;
         const NEG_LIT: float = 2 ^ -1;
         const NEG_PAREN: float = 2 ^ (-1);
         const NEG_HEX: float = 2 ^ -0x1;
         const NEG_BASE_CONST: float = BASE ^ (-1);
         const FLT_LHS: float = 2.0 ^ 63;
         const FLT_RHS: float = 2 ^ 63.0;
         const EXP_NEG: int = -1;
         const FLT_LHS_NEG_CONST: float = 2.0 ^ EXP_NEG;
         struct F { x: float }
         const WIDEN_FIELD: F = F { x = BASE ^ EXP62 };
         const ARR_POW: [int] = [BASE ^ 10, 2 ^ 62];
         fn sq(x: int) -> int { x ^ 2 }
         const FN_POW: int = sq(9);
         const CHK_P62: int = if P62 == 4611686018427387904 { 1 } else { 1 ~/ 0 };
         const CHK_N63: int = if N63 == (-9223372036854775807 - 1) { 1 } else { 1 ~/ 0 };
         const CHK_VAR: int = if P62_VAR == P62 { 1 } else { 1 ~/ 0 };
         const CHK_EXPR: int = if P10_EXPR == 1024 { 1 } else { 1 ~/ 0 };
         const CHK_BIG: int = if ZERO_BIG == 0 && ONE_BIG == 1 && NEG1_EVEN == 1 && NEG1_ODD == -1 { 1 } else { 1 ~/ 0 };
         const CHK_POS: int = if POS_NEG1 == 2 && POS_BASE == 8 { 1 } else { 1 ~/ 0 };
         const CHK_NEG_LIT: int = if NEG_LIT == 0.5 && NEG_PAREN == 0.5 && NEG_HEX == 0.5 && NEG_BASE_CONST == 0.5 { 1 } else { 1 ~/ 0 };
         const CHK_FN: int = if FN_POW == 81 { 1 } else { 1 ~/ 0 };
         const DEAD_OVER: int = if false { 2 ^ 63 } else { 7 };
         const DEAD_NEG: int = if false { 2 ^ EXP_NEG } else { 7 };
         const DEAD_AND: bool = false && ((2 ^ 63) == 0);
         const DEAD_OR: bool = true || ((2 ^ (1 - 2)) == 0);
         let rt_over_int: int = 2 ^ 63;
         let rt_over_float: float = 2 ^ 63;
         let rt_dead_if: int = if false { 2 ^ 63 } else { 1 };
         let a = 2;
         let e = -1;
         let rt_neg_lit: float = a ^ -1;
         let rt_neg_paren: float = a ^ (-1);
         let rt_neg_hex: float = a ^ -0x1;
         let rt_neg_var: int = a ^ e;
         let rt_neg_const: int = a ^ EXP_NEG;
         let rt_neg_expr: int = 2 ^ (1 - 2);
         let rt_neg_pow_expr: int = 2 ^ ((-2) ^ 3);
         let rt_neg_unary_pow: int = 2 ^ -2 ^ 3;",
    )
    .unwrap();

    // Overflowing `int ^ int` in const fails with ConstOverflow (never float).
    for src in [
        "const C = 2 ^ 63;",
        "const C: int = 2 ^ 63;",
        "struct F { x: float } const C: F = F { x = 2 ^ 63 };",
        "const A = 2; const B = 63; const C = A ^ B;",
        "struct F { x: float } const A = 2; const B = 63; const C: F = F { x = A ^ B };",
        "const C = (1 + 1) ^ (30 + 33);",
        "const C = 2 ^ 2 ^ 6;",
        "const C = -2 ^ 63;",
        "const C = -(-2) ^ 63;",
        "const C = (-2) ^ 64;",
        "const C = 2 ^ 5000000000;",
        "const C = (2 ^ 63) ^ -1;",
        "const C = (2 ^ 63) ^ 0;",
        "const C = 0 ^ (2 ^ 63);",
        "const C = [2 ^ 63];",
        "fn p63(x: int) -> int { x ^ 63 } const C = p63(2);",
        "fn f(x: int = 2 ^ 63) -> int { x }",
        "struct S { x: int = 2 ^ 63 } const S0 = S {};",
        "const C = (2 ^ 63) + (1 ~/ 0);",
        "const C = (2 ^ 63) + (1 << 64);",
        "const C = (2 ^ 63) ^ (1 ~/ 0);",
    ] {
        check_err(src, "integer arithmetic overflows");
    }

    // Non-literal negative exponents on `int ^ int` in const fail with NegativePow.
    for src in [
        "const E = -1; const C = 2 ^ E;",
        "const C = 2 ^ (1 - 2);",
        "const C = 2 ^ ((-2) ^ 3);",
        "const C = 2 ^ -2 ^ 3;",
        "fn p(x: int, e: int) -> int { x ^ e } const C = p(2, -1);",
        "const C = (2 ^ (1 - 2)) + (1 ~/ 0);",
    ] {
        check_err(src, "negative exponent on integer power");
    }

    // Left-to-right fault order: div-by-zero and shift fail before later pow errors.
    for src in [
        "const C = (1 ~/ 0) + (2 ^ 63);",
        "const C = (1 ~/ 0) + (2 ^ (1 - 2));",
        "const C = (1 ~/ 0) ^ 0;",
        "const C = (1 ~/ 0) ^ (2 ^ 63);",
        "const C = (1 ~/ 0) ^ -1;",
        "const C = (1 ~/ 0) ^ 2 ^ 63;",
    ] {
        check_err(src, "attempted to divide by zero");
    }

    check_err(
        "const C = (1 << 64) + (2 ^ 63);",
        "attempted to shift by an invalid integer",
    );

    // Type checks: `2 ^ 63` is `int`, `2 ^ -1` is `float`.
    check_err("let x: str = 2 ^ 63;", "mismatched types");
    check_err("const C: float = 2 ^ 63;", "mismatched types");
    check_err("let x: int = 2 ^ -1;", "mismatched types");
    check_err("let a = 2; let x: int = a ^ (-1);", "mismatched types");
    check_err("const C: int = 2 ^ -1;", "mismatched types");
    check_err("const C = (2.to_float()) ^ 3;", "non-constant value");
}
