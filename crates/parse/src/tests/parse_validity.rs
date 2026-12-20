// assignment targets
test_ok!(
    valid_assignment_targets,
    "a = 1;",
    "a.b = 1;",
    "a[0] = 1;",
    "a.b.c = 1;"
);
test_fail!(
    invalid_assignment_targets,
    "a() = 1;",
    "fn() {} = 1;",
    "(a) = 1;",
    "true = 1;",
    "1 = 1;",
    "a + b = 1;"
);

// dot access
test_ok!(valid_dot_access, "a = b.c;", "a = b.0;");
test_fail!(invalid_dot_access_operator, "a = b.+;", "a = b.;");

// call arguments
test_ok!(
    positional_then_named_ok,
    "foo(1, a=2);",
    "foo(1, 2, a=3, b=4);"
);
test_fail!(named_before_positional, "foo(a=1, 2);", "foo(x=1, y=2, 3);");

// missing semicolons / unexpected tokens
test_fail!(missing_semicolon_let, "let a = 5", "let a = 5 let b = 6;");
test_fail!(missing_semicolon_assign, "a = 1");
// a `}` ends a statement the way a newline does -- `{ i += 1 }` needs no `;`
test_ok!(
    statement_before_closing_brace,
    "fn f() { a = 1 }",
    "fn f() { a += 1 }",
    "while true { i = i + 1 }",
    "fn f() { let x = 1 }",
    "if c { a.b = 1 } else { a[0] -= 2 }"
);
// `mut` is only an error right before a binding; alone it's an ordinary name
test_ok!(mut_is_still_a_name, "let mut = 1;", "let mut: int = 1;");
test_fail!(
    let_mut_is_rejected,
    "let mut i = 0;",
    "let mut (a, b) = (1, 2);"
);
test_fail!(unexpected_token_close_paren, "a = );", "a = ;");
test_fail!(unexpected_token_double_colon_leading, "a = ::;");

// expected identifier
test_fail!(
    expected_identifier_stray_symbol,
    "a = @;",
    "a = `;",
    "a = #;"
);
test_fail!(
    keyword_as_name,
    "let if = 1;",
    "let fn = 1;",
    "let self = 1;",
    "let match = 1;",
    "let return = 1;"
);

// unexpected end of input
test_fail!(unexpected_end_let, "let", "let a", "let a =", "let a = 1 +");
test_fail!(unexpected_end_block, "fn f() {", "if true", "match x {");

// unmatched brackets
test_fail!(unmatched_brackets, "{", "[", "(", "{a:", "fn foo() {");

// impl items
test_ok!(
    valid_impl_items,
    "impl Foo { fn x() {} }",
    "impl Foo { const X: int = 1; }",
    "impl Drawable for Foo {}",
    "impl Drawable for Foo { fn draw() {} }"
);
test_fail!(
    invalid_impl_item,
    "impl Foo { let x = 1; }",
    "impl Foo { struct S; }",
    "impl Foo for Bar { x = 1; }"
);
// `impl X for T via Y` -- braceless, with a block, or partial
// r[verify lina.impl.via]
test_ok!(
    impl_via_forms,
    "impl Drawable for Foo via Defaults",
    "impl Drawable for Foo via Defaults {}",
    "impl Drawable for Foo via Defaults { fn draw() {} }"
);
// r[verify lina.impl.via]
test_fail!(
    impl_via_rejected_on_inherent,
    "impl Foo via Defaults",
    "impl Foo via Defaults {}"
);
// `pact A: B` -- one bound or a `+`-list
// r[verify lina.pact.requires]
test_ok!(
    pact_requires_forms,
    "pact A: B {}",
    "pact A: B + C { fn f() -> (); }"
);

// `pact P<R>` -- a pact head takes type parameters with defaults, an impl
// and a bound name the arguments, and a bound may pin an associated type
// r[verify lina.pact.params]
test_ok!(
    pact_type_params_forms,
    "pact Add<R> { fn add(self, o: R) -> Self; }",
    "pact Add<Rhs = Self> { type Out; fn add(self, o: Rhs) -> Out; }",
    "pact P<A, B = A> {}",
    "impl Mul<float> for Vec2 { type Out = Vec2; }",
    "impl Add<T> for Stream<T> { type Out = Stream<T>; }",
    "fn sum<T: Add<Out = T>>(xs: [T]) -> T { xs[0] }",
    "fn f<T: Mul<float, Out = T> + Show>(x: T) -> T { x }",
    "pact G: Add<Out = Self> + Neg<Out = Self> {}"
);
// r[verify lina.impl.bare-name]
test_fail!(pact_args_need_for, "impl Box<int> {}");

// pact items
test_ok!(
    valid_pact_items,
    "pact Foo { fn bar() -> (); }",
    "pact Foo { const BAR: int; }",
    "pact Foo { fn bar() { 0 } }"
);
test_fail!(
    invalid_pact_item,
    "pact Foo { let x = 1; }",
    "pact Foo { struct S; }"
);
test_fail!(pact_const_annotation_required, "pact Foo { const BAR; }");
test_fail!(
    pact_const_with_default_rejected,
    "pact Foo { const BAR: int = 0; }"
);
test_fail!(
    pact_sig_default_param_rejected,
    "pact Foo { fn bar(x: int = 0); }"
);
test_fail!(
    pact_pub_marker_rejected,
    "pact Foo { pub fn bar() -> (); }",
    "pact Foo { pub const BAR: int; }"
);
// a sig's `;` may be left off before the pact's `}`, as before a newline
test_ok!(
    pact_sig_semi_optional_before_brace,
    "pact Foo { fn bar() -> () }",
    "pact Foo { const BAR: int }"
);
test_fail!(
    pact_sig_missing_semi,
    "pact Foo { fn bar() -> () fn baz() -> () }",
    "pact Foo { const BAR: int const BAZ: int; }"
);

// fn body required at top level
test_ok!(fn_with_body_ok, "fn foo() {}", "fn foo() -> int { 0 }");
test_fail!(missing_fn_body_toplevel, "fn foo();", "fn foo() -> int;");

// `@test` attributes
test_ok!(
    test_attribute_ok,
    "fn foo() @test {}",
    "fn foo() @test {}",
    "pub fn foo() @test {}"
);
test_fail!(
    test_attribute_rejected,
    "fn foo(x: int) @test {}",
    "fn foo(self) @test {}",
    "struct Foo @test {}",
    "@test const X = 1;",
    "fn foo() @unknown {}",
    "fn foo() @test @test {}",
    "impl Foo { fn foo(self) @test {} }"
);

// `assert!(expr)` -- parse-time rewrite; empty / extra args are rejected
test_ok!(
    assert_bang_ok,
    "assert!(true);",
    "assert!(1 == 2);",
    "assert!((1 == 2));",
    "assert!(1 in [1]);",
    "assert!(1 !in [2]);",
    "assert!(foo());",
    "assert!(1 == 2,);"
);
test_fail!(
    assert_bang_arity,
    "assert!();",
    "assert!(1, 2);",
    "assert!(1, 2, 3);"
);

// `@tests [ expr, ... ]`
test_ok!(
    tests_list_ok,
    "@tests [ true ]",
    "@tests [ true, false ]",
    "@tests [\n    1 == 1,\n    2 == 2,\n]",
    "@tests [ true, ]"
);
test_fail!(
    tests_list_rejected,
    "@tests []",
    "@tests fn foo() {}",
    "@tests struct Foo {}",
    "pub @tests [ true ]",
    "@tests pub [ true ]",
    "@test [ true ]",
    "@tests @tests [ true ]"
);

#[test]
fn tests_list_keeps_expressions() {
    let lexer = crate::lex::Lexer::new("@tests [ 1 == 2, true ]", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    assert_eq!(super::utils::file_stmts(&ast).len(), 1);
    let text = super::utils::file_stmts(&ast)[0].to_string();
    assert!(text.contains("@tests"), "{text}");
    assert!(text.contains("1 == 2"), "{text}");
    assert!(text.contains("true"), "{text}");
    assert!(!text.contains("panic"), "{text}");
}

// `check <expr>` lines -- the literate spelling of a `@tests` case
test_ok!(
    // r[verify check.line]
    checks_ok,
    "check x == 1",
    "check f(2) == 3",
    "check x",
    "check x == 1, y == 2",
    "check !done",
    // a check's expression may be a block
    "check { let a = 2; a * 3 } == 6",
    "check {\n    xs.len() == 2\n}",
    // an `absolve` whose handler ended in `}` hands the chain back:
    // the `==` binds the absolved value, same as the parenthesized form
    "check f() absolve |_e| { 0 } == 5",
    "check f() absolve |e| { g() } == h()",
);
test_fail!(
    // r[verify check.retired]
    // r[verify check.contextual]
    checks_rejected,
    // `check:` was a retired list form; `:` can't start an expression
    "check:",
    "check: x == 1",
    "check: { x == 1 }",
    // `is` is gone -- plain `==` is the check spelling now
    "check x is 1",
    // the retired keywords are ordinary identifiers again (`example { x }`
    // alone is an expression closing the input, so a stray `}` follows it)
    "where: x == 1",
    "example { x } }",
    // an unclosed block after `check` is an error, and doesn't spin the parser
    "check { a[1..] == b",
    // an unclosed `check {` followed by an item -- deleting the `}` used to
    // loop forever on `fn` (it can't open a check) until the fuel guard
    // panicked; panic-fuzzing found this as `guide.lit` minus one `}` token
    "check {\n    1 == 1\n\nfn f() -> int { 1 }",
    // a `check` alone on a line is a plain identifier, not a block opener --
    // the expr statement runs into a missing-semicolon error, never silently
    // swallowing the next line's expression as a check
    "check\n    f() == 1"
);

fn check_item(source: &str) -> crate::Tests {
    let lexer = crate::lex::Lexer::new(source, 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    let stmts = super::utils::file_stmts(&ast);
    assert_eq!(stmts.len(), 1, "{source} should be one item");
    let crate::StmtKind::Item(item) = stmts[0].kind() else {
        panic!("{source} should be an item")
    };
    let crate::ItemKind::Tests(tests) = item.kind() else {
        panic!("{source} should be a check list")
    };
    tests.clone()
}

#[test]
fn check_line_is_ordinary_equality() {
    // each `check` line is its own `@tests` item, named by its expr snippet
    let lexer = crate::lex::Lexer::new(
        "check square(0) == 0\ncheck square(4) == 16\n",
        0,
        "test".into(),
    );
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    assert_eq!(super::utils::file_stmts(&ast).len(), 2);
    for (i, want) in ["square(0) == 0", "square(4) == 16"].iter().enumerate() {
        let crate::StmtKind::Item(item) = super::utils::file_stmts(&ast)[i].kind() else {
            panic!("check line should be an item")
        };
        let crate::ItemKind::Tests(tests) = item.kind() else {
            panic!("check line should be a tests item")
        };
        assert_eq!(tests.cases.len(), 1);
        assert_eq!(&tests.cases[0].name.lexeme, want);
        // `check` bodies desugar like `assert` -- operand lets + an
        // if-panic inside a block that yields `true`.
        assert!(matches!(
            tests.cases[0].expr.kind(),
            crate::ExprKind::Block(_)
        ));
    }
    // a bare expr takes the same desugar, with no operand pair
    let tests = check_item("check alive()");
    assert_eq!(tests.cases[0].name.lexeme, "alive()");
    assert!(matches!(
        tests.cases[0].expr.kind(),
        crate::ExprKind::Block(_)
    ));
    // `,` chains a second check on the same line
    let tests = check_item("check f() == 0, g() == 1");
    assert_eq!(tests.cases.len(), 2);
}

// r[verify check.spaced]
#[test]
fn check_opens_before_a_spaced_paren_bracket_or_minus() {
    // juxtaposition would read `check (x)` as the call `check(x)`; a gap
    // after the word opens a check before `(`, `[` and `-` as before a name
    for (src, name) in [
        ("check (a * b).same(c)", "(a * b).same(c)"),
        ("check (f(0)) == 0", "(f(0)) == 0"),
        ("check [1 2] == xs", "[1 2] == xs"),
        ("check -x < 0", "-x < 0"),
    ] {
        let tests = check_item(src);
        assert_eq!(tests.cases.len(), 1, "{src}");
        assert_eq!(&tests.cases[0].name.lexeme, name, "{src}");
    }
}

#[test]
fn check_lines_stand_alone() {
    // no block, no paragraph -- consecutive `check` lines are independent items
    let lexer = crate::lex::Lexer::new(
        "fn f() -> int { 0 }\ncheck f() == 0\ncheck f() == 1\n\nfn g() {}\n",
        0,
        "test".into(),
    );
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    assert_eq!(super::utils::file_stmts(&ast).len(), 4);
    for i in [1, 2] {
        let crate::StmtKind::Item(item) = super::utils::file_stmts(&ast)[i].kind() else {
            panic!("check line should be an item")
        };
        assert!(matches!(item.kind(), crate::ItemKind::Tests(_)));
    }
}

// r[verify check.line]
#[test]
fn same_source_checks_mint_distinct_names() {
    // two `check` lines with the same source text used to mint the same test
    // name (`pll_wild()` twice on games/rubiks-kit): the second dec shadowed
    // the first, which the duplicate-fn rule then names as a redeclare.
    // names dedupe across the whole file, not only inside one check line.
    let lexer = crate::lex::Lexer::new("check f()\ncheck f()\n", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    let names: Vec<String> = super::utils::file_stmts(&ast)
        .iter()
        .map(|s| {
            let crate::StmtKind::Item(item) = s.kind() else {
                panic!("check line should be an item")
            };
            let crate::ItemKind::Tests(tests) = item.kind() else {
                panic!("check line should be a tests item")
            };
            tests.cases[0].name.lexeme.clone()
        })
        .collect();
    assert_eq!(names, ["f()", "f() #2"]);
    // a `@tests` list draws from the same table, so the two spellings
    // can't mint each other's names either
    let lexer =
        crate::lex::Lexer::new("check f()\n@tests [f(), f()]\n", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    let names: Vec<String> = super::utils::file_stmts(&ast)
        .iter()
        .flat_map(|s| {
            let crate::StmtKind::Item(item) = s.kind() else {
                panic!("check line should be an item")
            };
            let crate::ItemKind::Tests(tests) = item.kind() else {
                panic!("check line should be a tests item")
            };
            tests.cases.iter().map(|c| c.name.lexeme.clone()).collect::<Vec<_>>()
        })
        .collect();
    assert_eq!(names, ["f()", "f() #2", "f() #3"]);
}

// r[verify lina.array.comprehension]
#[test]
fn check_of_a_comprehension_is_named_by_the_whole_bracket() {
    // the comprehension's loop node spans from `[` to `]`, so the
    // registered name is the line's snippet — a host that scans the
    // source for `check` lines finds it (it used to start at the head,
    // `p > 0.0 for p in …`, and the bracketed check was "not registered")
    for src in [
        "[p > 0.0 for p in [1.0, 2.0]].all(|b| b)",
        "[x for x in xs]",
        "[x for x in xs if x > 0].len() > 0",
        "[y for x in xs for y in x].sum() > 0",
    ] {
        let tests = check_item(&format!("check {src}\n"));
        assert_eq!(tests.cases.len(), 1, "{src}");
        assert_eq!(&tests.cases[0].name.lexeme, src);
    }
}

#[test]
fn check_word_still_lexes_as_ident() {
    // `check` is only special before a same-line `:`/`{`/expr
    for src in [
        "check.push(x);",
        "let check = 5;",
        "check(x);",
        "check[0];",
        "check-1;",
        "check == 5;",
    ] {
        let lexer = crate::lex::Lexer::new(src, 0, "test".into());
        assert!(crate::Parser::new(lexer).try_into_ast().is_ok(), "{src}");
    }
}

// modules
test_ok!(single_module_ok, "module a;");
test_ok!(nested_module_path_ok, "module a::b;");

// a second `module` decl is caught by `module_name()`, not by `into_ast`
#[test]
fn already_inside_module() {
    let lexer = crate::lex::Lexer::new("module a; module b;", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    assert!(
        ast.module_name().is_err(),
        "second `module` decl should be rejected"
    );
}

#[test]
fn single_module_name_ok() {
    let lexer = crate::lex::Lexer::new("module a;", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    assert!(ast.module_name().is_ok());
}

// use
test_ok!(
    ordinary_use_ok,
    "use a::b;",
    "use foo::{ bar, baz };",
    "use foo::{ bar, baz, };",
    "use foo::*;"
);
test_fail!(glob_all_modules_rejected, "use a::*::*;");

// r[verify lina.fx.needs]
// `needs` writes the `granting` vocabulary; an unknown name errors at parse
test_ok!(
    needs_decl_forms,
    "needs {};",
    "needs { net, time };",
    "needs { any };",
    "needs { unaudited };",
    "needs { doc, net, rng, yield, io, time };"
);
test_fail!(
    needs_unknown_effect_rejected,
    "needs { bogus };",
    "needs { net, bogus };",
    "needs { any, docc };"
);
// (`needs net;` is legal -- `needs` stays a name and juxtaposes like any fn)
test_fail!(
    needs_body_is_names_only,
    "needs { 1 };",
    "needs { net() };"
);

// type annotations
test_ok!(tuple_type_one_element_ok, "let i: (int,) = z;");
test_fail!(
    single_type_parens_rejected,
    "fn f(x: (int)) -> int { 0 }",
    "let i: (int) = z;"
);
test_ok!(
    single_optional_annotation_ok,
    "let x: int? = a;",
    "fn f(x: int?) -> int { 0 }"
);
test_fail!(
    double_hook_annotation_rejected,
    "fn f(x: int??) -> int { 0 }",
    "let x: int?? = a;"
);

// pact bounds in annotations
test_ok!(
    pact_bound_parenthesized_ok,
    "fn f(d: (Foo + Bar)?) -> int { 0 }",
    "fn f(d: Foo + Bar) -> int { 0 }",
    "fn f(d: Foo + Bar + Baz) -> int { 0 }"
);
test_fail!(
    pact_bound_constraint_rejected,
    "fn f(d: Foo + Bar?) -> int { 0 }",
    "fn f(d: Foo? + Bar) -> int { 0 }",
    "fn f(d: Foo! + Bar?) -> int { 0 }"
);
test_fail!(
    non_pact_in_bound_rejected,
    "fn f(d: int + Foo) -> int { 0 }",
    "fn f(d: Foo + str) -> int { 0 }"
);

// reserved-but-unparsed syntax
test_fail!(let_mut_not_parsed, "let mut x = 5;");
test_fail!(
    as_cast_not_parsed,
    "a = 5 as float;",
    "let x: float = 5 as float;"
);
// the word forms of the logical operators are the operators themselves
test_ok!(
    word_operators_parse,
    "a = true and false;",
    "a = true or false;",
    "a = not true;",
    "a = not x and (y or not z);"
);
test_fail!(
    elif_not_parsed,
    "a = if true { 1 } elif false { 2 } else { 3 };"
);
test_fail!(single_quoted_string_rejected, "a = 'foo';");

// `1.2.3` lexes as Float(1.2) then `.3` tuple-index; parser accepts it
// (a solver error, NotATuple, catches it later) so it PARSES
test_ok!(malformed_number_parses_as_tuple_index, "a = 1.2.3;");

// access target permissiveness -- nonsensical receivers parse fine; the solver lints, not the
// parser
test_ok!(
    access_targets,
    "a = b.c.d;",
    "a = b().c;",
    "a = (b).c;",
    "a = 0.a;",
    "a = 0.0.a;",
    r#"a = "foo".a;"#,
    "a = [].a;",
    "a = {x: 1}.a;",
    "a = 0();",
    "a = 0[0];",
    r#"a = 0["foo"];"#,
    "a = 0.0[0];",
    r#"a = 0.0["foo"];"#,
    "a = [][0];",
    r#"a = []["foo"];"#,
    "a = {x: 1}[0];",
    r#"a = {x: 1}["foo"];"#,
    "a = true();",
    "a = true[0];",
    r#"a = true["foo"];"#,
    "a = \"foo\"[0];",
    r#"a = "foo"["foo"];"#,
    r#"a = "hello".len();"#
);
test_ok!(
    call_targets,
    "a.b();",
    "a()();",
    "(a)();",
    "true();",
    "0();",
    "0.0();",
    "\"foo\"();",
    "{x: 1}();",
    "[]();"
);
test_ok!(
    equality_targets,
    "a = b.c == c;",
    "a = b() == c;",
    "a = (b) == c;",
    "a = true == b;"
);
test_ok!(
    evaluation_targets,
    "a = b.c + c;",
    "a = b() + c;",
    "a = (b) + c;",
    "a = true + b;",
    "a = b++ + b;"
);
test_ok!(
    logical_targets,
    "a = b.c && c;",
    "a = b() && c;",
    "a = (b) && c;",
    "a = true && b;"
);
test_ok!(
    unwrap_targets,
    "a = b!;",
    "a = b.c!;",
    "a = b()!;",
    "a = b!.c;",
    "a = b!()();"
);
test_ok!(
    coalescence_targets,
    "a = b ?? c;",
    "a = b.c ?? d;",
    "a = b() ?? c;",
    "a = (b) ?? c;"
);
test_ok!(
    in_targets,
    "a = 0 in b;",
    "a = b in c;",
    r#"a = "x" in "xyz";"#
);
test_fail!(in_does_not_chain, "a = b in c in d;");

// misc valid forms
test_ok!(while_statement_no_semicolon, "while true {}");
test_ok!(empty_tuple_struct, "struct Foo();");
test_ok!(struct_literal_in_grouping, "a = (Foo {});");
test_ok!(
    struct_literal_in_if_body,
    "a = if true { Foo {} } else { Foo {} };"
);
test_ok!(
    struct_literal_inside_a_condition_bracket,
    "if foo(Bar { a = 1 }) { c(); }",
    "if a == (if b { 1 } else { 2 }) { c(); }",
    "if a[Bar { x = 1 }] { c(); }",
    "while foo(Bar { a = 1 }) { c(); }",
    "for i in foo(Bar { a = 1 }) { c(); }"
);
test_ok!(pattern_match_or, "match x { 0 | 1 | 2 => 1, _ => 2 }");
test_ok!(match_arm_with_guard, "match x { 0 if true => 1, _ => 2 }");
test_ok!(struct_literal_trailing_comma, "a = Foo { a = 1, };");
test_ok!(
    fstring_valid,
    r#"a = f"hello";"#,
    r#"a = f"hello {name}";"#,
    r#"a = f"{1 + 2}";"#,
    r#"a = f"{foo("multi
     line")}";"#
);
test_ok!(
    valueless_break_before_statement,
    "loop {
         break
         let x = 1;
     }"
);
test_ok!(
    closure_with_return_type,
    "a = |a: int| -> int { a };",
    "a = || -> int { 1 };"
);
test_fail!(closure_return_type_after_body, "a = || { 1 } -> int;");
test_ok!(
    pact_default_body_no_semi,
    "pact Foo { fn bar() { 0 } }",
    "pact Foo { fn a() { 0 } fn b(); fn c() -> int { 1 } }"
);

test_ok!(
    long_else_if_ladder_parses,
    format!(
        "fn f(x) {{ if x == 0 {{ 0 }}{} else {{ -1 }} }}",
        (1..80)
            .map(|i| format!(" else if x == {i} {{ {i} }}"))
            .collect::<String>()
    )
);
test_ok!(
    deeply_nested_blocks_parse,
    format!("fn main() {{ {}{} }}", "if a { ".repeat(40), "}".repeat(40))
);
test_fail!(
    deep_nesting_does_not_overflow_the_stack,
    format!(
        "fn main() {{ let x = {}1{}; }}",
        "(".repeat(4000),
        ")".repeat(4000)
    )
);

// `T??` lexes as DoubleHook; the annotation loop turns it into a targeted diagnostic
test_fail!(doubled_option_annotation, "let a: int?? = 5;");

// misdirection: common habits from other languages get a teaching error
test_fail!(misdirect_elif, "if x == 1 {} elif x == 2 {}");
// A leading `||` continues an existing expression.
// r[verify lina.stmt.double-pipe]
test_ok!(
    line_can_start_with_double_pipe,
    "fn f(a: bool, b: bool) -> bool {\n    let both = a\n        || b;\n    both\n}",
    "let x = a\n|| b;",
    "check false\n|| true",
    "let x = a\n// another alternative\n|| b\n|| c;"
);
// `||` at the end of the line continues it, and a closure with no
// parameters is still a value.
test_ok!(
    double_pipe_at_line_end_and_closure_values,
    "let both = a ||\n    b;",
    "let f = || 5;",
    "fn make() -> () -> int { || 5 }",
    "run(|| go());"
);
test_fail!(misdirect_as, "let y = x as float;");
test_fail!(misdirect_if_assign, "if x = 5 {}");

// a pattern renames a field with `=` or with the literal's `:`
// r[verify lina.struct.pattern-eq]
test_ok!(
    struct_pattern_colon_renames,
    "let P { x: a } = q;",
    "match q { P { x: a, y } => a }",
    "match q { Tree::Br { v: _, l, r } => l }"
);

// generics: decls take params, annotations take applications, impls take neither
test_ok!(
    generic_declarations_parse,
    "fn id<T>(x: T) -> T { x }",
    "fn map<T, U>(xs: [T], f: (T) -> U) -> [U] { [] }",
    "struct Pair<A, B> { first: A, second: B }",
    "struct Point<T>(T, T)",
    "enum List<T> { E, C { first: T, rest: List<T> } }",
    "let p: Pair<int, str> = x;",
    "let l: List<int> = y;",
    "impl List { fn f(self) {} }"
);
// a pact impl may restate the target's params (`impl Add<T> for Stream<T>`,
// r[verify lina.pact.params.generic-target]); a concrete one specializes
test_fail!(
    impl_specialization_rejected,
    "impl List<T> {}",
    "impl Pact for List<int> {}"
);
test_ok!(impl_restated_params, "impl Pact for List<T> {}");

#[test]
fn misdirection_renders_spelling() {
    let (_, errors) = crate::tests::utils::parse("let y = x as float;");
    let rendered = format!("{:?}", errors[0]);
    assert!(
        rendered.contains("to_float"),
        "the `as` hint should teach a conversion method: {rendered}"
    );
}

// `where` predicates on fns + fixed-size array annotations
test_ok!(
    where_clauses_parse,
    "fn f(xs: [int]) where xs.len() > 2 { xs }",
    "fn f(xs: [int], n: int) where xs.len() > n, n > 0 { xs[0] }",
    // `where` stays an ordinary identifier everywhere else
    "let where = 5;",
    "let b = where_fn(a);",
    // impl methods take them too
    "impl P { fn f(self, xs: [int]) where xs.len() > 0 {} }"
);
test_ok!(
    sized_array_annotations_parse,
    "let a: [int; 4] = x;",
    "let m: [f32; 4, 8] = x;",
    "fn f(m: [f32; 4, 8]) -> [f32; 4] { m[0] }",
    "let growable: [int] = y;"
);
test_fail!(
    malformed_where_clauses,
    "fn f(xs: [int]) where { xs }",
    "fn f(xs: [int]) where, { xs }"
);
test_fail!(
    malformed_sized_arrays,
    "let a: [int;] = x;",
    "let a: [int; x] = x;",
    "let a: [int; 4,] = x;"
);

#[test]
fn a_declared_fn_takes_back_an_operator_word() {
    // nand2tetris writes its own `not`/`and`/`or` gates: declaring the fn
    // makes the word a name on that source -- calls, passing it as a value
    let src = "fn nand(a: int, b: int) -> int { 1 - a * b }\n\
               fn not(a: int) -> int { nand(a, a) }\n\
               fn and(a: int, b: int) -> int { not(nand(a, b)) }\n\
               fn or(a: int, b: int) -> int { nand(not(a), not(b)) }\n\
               let f = not;\n\
               let ok = true && !false;\n";
    let lexer = crate::lex::Lexer::new(src, 0, "test".into());
    assert!(crate::Parser::new(lexer).try_into_ast().is_ok());
    // only the declared words: `or` stays the operator here
    assert_eq!(
        crate::lex::shadowed_words("fn not(a: int) -> int { a }"),
        [false, false, true]
    );
    assert_eq!(
        crate::lex::shadowed_words("pub fn and(a: int) -> int { a }"),
        [true, false, false]
    );
    // a mention in a comment, a longer name, or `fn` inside a word doesn't count
    assert_eq!(
        crate::lex::shadowed_words("// fn not(x)\nfn notify() {}\nlet defn not = 1"),
        [false; 3]
    );
}

#[test]
fn a_spliced_source_shadows_per_page() {
    // the host's splice marks each page; a page's `fn not` reaches the
    // pages that `use` it (downstream), never the pages it uses
    let src = "//# page: kit\nfn ok() -> bool { not false }\n\n\
               //# page: n2t-lib\nfn not(a: int) -> int { 1 - a }\n\n\
               //# page: gates\nuse \"n2t-lib\";\nuse \"kit\";\nlet x = not(1);\n";
    let lexer = crate::lex::Lexer::new(src, 0, "test".into());
    assert!(crate::Parser::new(lexer).try_into_ast().is_ok());
    let t = crate::lex::shadow_table(src);
    let at = |needle: &str| crate::lex::shadow_at(&t, src.find(needle).unwrap())[2];
    assert!(!at("not false"), "kit keeps the operator");
    assert!(at("fn not"), "the declaring page");
    assert!(at("not(1)"), "a page that uses it");
}

#[test]
fn opp_is_an_enum_and_its_flip() {
    // `opp Sky { Sun, Moon }` parses to the enum plus `impl Opp for
    // Sky`, both at the declaration
    let lexer = crate::lex::Lexer::new("opp Sky { Sun, Moon }\nlet x = 1;", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    let kinds: Vec<String> = super::utils::file_stmts(&ast).iter().map(|s| s.to_string()).collect();
    assert_eq!(kinds.len(), 3, "{kinds:?}");
    assert!(kinds[0].starts_with("enum Sky"), "{kinds:?}");
    assert!(kinds[1].starts_with("impl Opp for Sky"), "{kinds:?}");
    // r[verify lina.opp.glyph]
    // glyphs on the ends add `fn glyph` to the impl; one glyph alone is an error
    let lexer = crate::lex::Lexer::new("opp Sky { Sun \"☀\", Moon \"☾\" }", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    let kinds: Vec<String> = super::utils::file_stmts(&ast).iter().map(|s| s.to_string()).collect();
    assert!(kinds[1].contains("fn glyph(self) -> str"), "{kinds:?}");
    let lexer = crate::lex::Lexer::new("opp Sky { Sun \"☀\", Moon }", 0, "test".into());
    assert!(crate::Parser::new(lexer).try_into_ast().is_err());
    // r[verify lina.enum.glyph]
    // an enum's plain variants may carry glyphs too -- all or none
    let lexer =
        crate::lex::Lexer::new("enum Suit { Spades \"♠\", Hearts \"♥\" }", 0, "test".into());
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    let kinds: Vec<String> = super::utils::file_stmts(&ast).iter().map(|s| s.to_string()).collect();
    assert_eq!(kinds.len(), 2, "{kinds:?}");
    assert!(
        kinds[1].starts_with("impl Suit") && kinds[1].contains("fn glyph(self) -> str"),
        "{kinds:?}"
    );
    for src in [
        "enum Suit { Spades \"♠\", Hearts }",
        "enum E { A \"a\", B(int) \"b\" }",
    ] {
        let lexer = crate::lex::Lexer::new(src, 0, "test".into());
        assert!(crate::Parser::new(lexer).try_into_ast().is_err(), "{src}");
    }
    // r[verify lina.notation.user]
    // `notation x(…)` is `fn __lit_x(…)`; the word stays a name elsewhere
    let lexer = crate::lex::Lexer::new(
        "notation rpn(s: str) -> int { 1 }\nlet notation = 2;",
        0,
        "test".into(),
    );
    let ast = crate::Parser::new(lexer).try_into_ast().unwrap();
    let kinds: Vec<String> = super::utils::file_stmts(&ast).iter().map(|s| s.to_string()).collect();
    assert!(
        kinds[0].starts_with("fn __lit_rpn(s: str) -> int"),
        "{kinds:?}"
    );
    assert_eq!(kinds.len(), 2, "{kinds:?}");
    // emoji are names: an opp's ends can be glyphs themselves
    let lexer = crate::lex::Lexer::new("opp Sky { ☀, ☾ }\nlet x = !Sky::☀;", 0, "test".into());
    assert!(crate::Parser::new(lexer).try_into_ast().is_ok());
    // the word stays a name elsewhere
    for src in ["let opp = 1;", "opp(2);", "opp.x;", "opp == 3;"] {
        let lexer = crate::lex::Lexer::new(src, 0, "test".into());
        assert!(crate::Parser::new(lexer).try_into_ast().is_ok(), "{src}");
    }
    // exactly two plain ends
    for src in [
        "opp Tri { A, B, C }",
        "opp One { A }",
        "opp P { A(int), B }",
    ] {
        let lexer = crate::lex::Lexer::new(src, 0, "test".into());
        assert!(crate::Parser::new(lexer).try_into_ast().is_err(), "{src}");
    }
}

#[test]
fn a_granting_use_still_feeds_shadow_sets() {
    // `uses()` reads the quoted name regardless of the granting tail
    let pages = [
        ("kit", "fn not(a: int) -> int { 1 - a }"),
        ("own", "use \"kit\" granting { rng };"),
    ];
    assert_eq!(crate::lex::shadow_sets(&pages)[1], [false, false, true]);
}

// r[verify lina.comment.trivia]
// every comment form is trivia — it never reaches the statement list and
// never affects eval; a file of only comments has no statements at all
test_ok!(
    doc_and_literal_comments_are_trivia,
    "//! scope docs\na = 1;",
    "/// outer docs\na = 1;",
    "//// dead code\na = 1;",
    "/** block docs */\na = 1;",
    "/*! inner block */\na = 1;",
    "/*** dead block */\na = 1;",
    "/***/\na = 1;"
);
test_ok!(
    prose_island_is_trivia,
    "```\nthe module doc\n```\na = 1;",
    "a = 1;\n```\nnotes\n```",
    "```\nbetween statements\n```\na = 1;\n```\nafter\n```"
);

#[test]
fn prose_island_holds_no_statements() {
    use crate::tests::utils::parse_to_strings;
    let (stmts, errors) = parse_to_strings("```\nlet fake = 0;\nuse \"nothing\";\n```\n1 + 1;");
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(stmts, ["1 + 1"]);
}

#[test]
fn page_mark_inside_island_is_island_text() {
    use crate::tests::utils::parse;
    let (ast, errors) = parse("```\n//# page: fake\n```\nlet a = 1;");
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(ast.page_marks(), vec![(0, "")]);
}

// r[verify lina.stmt.double-pipe]
#[test]
fn leading_double_pipe_in_conditions_continues_the_expression() {
    for source in [
        "if a\n || b { let x = 1; }",
        "while a\n || b { break; }",
        "if a\n || b\n || c { let x = 1; }",
        "if a ||\n b {}",
        "if (a\n || b) {}",
        "while (a\n || b) {}",
    ] {
        crate::tests::utils::assert_parses(source);
    }
}

// r[verify lina.sub.decl]
// r[verify lina.sub.arms]
#[test]
fn accessor_prefixes_recover_without_panicking() {
    let source = "struct G { a: [int] } impl G { subscript(i: int) -> int { inout { yield self.a[i]; } remove { self.a[i] = 0; } } } let g = G { a = [1] }; let p = &g[0]; p.remove();";
    for end in 0..=source.len() {
        assert!(std::panic::catch_unwind(|| crate::tests::utils::parse(&source[..end])).is_ok(), "accessor prefix {end}: {:?}", &source[..end]);
    }
}

#[test]
fn for_fields_prefixes_recover_without_panicking() {
    let source = "struct W { a: [int] } let w = W { a = [1] }; for_fields!(W, w, [int] => |field| { let x = field.value[0]; });";
    for end in (0..source.len()).filter(|&end| source.is_char_boundary(end)) {
        assert!(std::panic::catch_unwind(|| crate::tests::utils::parse(&source[..end])).is_ok(), "for_fields prefix {end}: {:?}", &source[..end]);
    }
}

// `@scans` on a method: the loop-call lint flags methods too, so the
// mark that answers it must be writable there
test_ok!(
    scans_on_an_impl_method,
    "impl S {\n    fn f(self) -> int @scans { self.a }\n}",
    "impl S {\n    pub fn f(self) -> int @scans { self.a }\n}"
);
test_fail!(
    an_unknown_attribute_on_a_method_still_fails,
    "impl S {\n    fn f(self) -> int @nope { 1 }\n}"
);

// `impl<T: B> P<…> for X`: an impl's own type parameters
// r[verify lina.impl.generic]
test_ok!(
    impl_own_type_params,
    "impl<T: AbelianGroup> Mul<Stream<T>> for int { type Out = Stream<T>; }",
    "impl<T> Mul<Tally<T>> for int { type Out = Tally<T>; }"
);

test_ok!(
    native_js_interop_and_svelte_syntax,
    "struct Ev { type: str, match: bool }",
    "impl Ev { fn delete(self) -> bool { self.match } }",
    "let x = { type: \"a\", in: 1, match: true };",
    "let y = x.type;",
    "let z = x.match(re\"foo\");",
    "let a = xs?.[0];",
    "let b = cb?.(1, 2);",
    "let a = [...xs, 1, ...ys];",
    "let o = { ...base, type: \"ok\", ...extra };",
    "f(1, ...args);",
    "fn g(a: int, b?: str, ...rest: [int]) -> int { a }",
    "let c = |a, b?: str, c = 1, ...r| a;",
    "async fn load(url: str) -> str { let r = await fetch(url); await r.text() }",
    "pub async fn run() -> () { let f = async |x| await load(x); await f(\"hi\"); }",
    "let v = html { <input bind:value bind:checked={ok} use:focus use:tip={msg} style:color={c} {...attrs} /> {@html raw} {@render slot(1)} };"
);

#[test]
fn string_hex_and_unicode_escapes_unescape() {
    let (ast, errs) = crate::tests::utils::parse(r#"let s = "\x1b[31m\u{0}\u{1f600}";"#);
    assert!(errs.is_empty(), "{errs:?}");
    let crate::StmtKind::Let(l) = ast.own_stmts()[0].kind() else { panic!("expected let") };
    let crate::ExprKind::Literal(crate::Literal::String(val)) = l.right.kind() else {
        panic!("expected string literal");
    };
    assert_eq!(val, "\x1b[31m\0\u{1f600}");
}

test_ok!(
    native_style_props_and_effect_blocks,
    "props { title: str, subtitle?: str }",
    "effect { let x = 1; return || { x }; }",
    "style { .btn { padding: 4px 12px; color: #701c27; background: var(--panel2, #fff); &.live { color: #ff858c; } &:focus-visible { outline: 2px solid var(--focus); } } .live :global(svg) { color: #ff858c; } @media (max-width: 640px) { .btn { left: 8px; } } }",
    "let s = style { .box { gap: $gap; padding: $(pad)px; } };"
);

#[test]
fn props_block_with_defaults_parses_cleanly() {
    let (ast, errs) = crate::tests::utils::parse("props { title: str, subtitle?: str, count: int = 3 }");
    assert!(errs.is_empty(), "{errs:?}");
    assert!(ast.own_stmts().len() >= 2);
}

#[test]
fn host_use_named_default_and_namespace_imports_parse_cleanly() {
    let (ast, errs) = crate::tests::utils::parse(
        r#"
        use "./note-picture"::NotePicture;
        use "./social"::{Social, NotePicture as Pic};
        use "./UiIcon.svelte" as UiIcon;
        use "./utils"::* as utils;
        use "svelte"::onMount;
        use "../rules/terms";
        "#,
    );
    assert!(errs.is_empty(), "{errs:?}");
    assert_eq!(ast.own_stmts().len(), 6);
}

// r[verify lina.attr.kebab-case]
#[test]
fn attribute_kebab_case_strings_negative_numbers_and_key_val_args() {
    let (ast, errs) = crate::tests::utils::parse(
        r#"
        struct StateSpaceDesk @card(state-space-desk) { n: int }
        struct ClassicMacDesk @card("classic-mac-desk") { n: int }
        struct Win98Desk @card(win-98-desk) { n: int }
        fn my_face() @kind(my-kind, face:tree) {}
        fn on_click() @on(click, -42, -1.5, true, flow:column) {}
        let _k = fns!(kind);
        let _o = fns!(on);
        "#,
    );
    assert!(errs.is_empty(), "{errs:?}");
    let stmts = ast.own_stmts();
    let item_attr_args = |idx: usize| -> Vec<String> {
        let crate::StmtKind::Item(item) = stmts[idx].kind() else {
            panic!("expected item at {idx}");
        };
        item.attrs()[0].args.clone()
    };
    assert_eq!(item_attr_args(0), vec!["state-space-desk"]);
    assert_eq!(item_attr_args(1), vec!["classic-mac-desk"]);
    assert_eq!(item_attr_args(2), vec!["win-98-desk"]);
    assert_eq!(item_attr_args(3), vec!["my-kind", "face:tree"]);
    assert_eq!(
        item_attr_args(4),
        vec!["click", "-42", "-1.5", "true", "flow:column"]
    );
}

test_fail!(
    attribute_kebab_case_rejects_malformed_hyphens,
    "struct Bad1 @card(-leading) { n: int }",
    "struct Bad2 @card(trailing-) { n: int }",
    "struct Bad3 @card(spaced - hyphen) { n: int }"
);
