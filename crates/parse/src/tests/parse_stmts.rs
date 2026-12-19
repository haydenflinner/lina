use crate::{
    IntoExpr, IntoStmt, block, components::*, expr::*, float, ident, ident_expr, int, item::*,
    lex::TyKw, stmt::*,
};
#[cfg(test)]
use crate::{enu, enum_struct, enum_tuple, struc};
use pretty_assertions::assert_eq;

macro_rules! stmt_test {
    ($name:ident, $source:expr, $expected:expr) => {
        #[cfg(test)]
        #[test]
        fn $name() {
            let kind: crate::StmtKind = $expected.into();
            let expected = kind.into_stmt();
            let lexer = crate::lex::Lexer::new($source, 0, "test".into());
            let mut parser = crate::Parser::new(lexer);
            let output = parser.stmt();
            assert!(parser.errors().is_empty(), "{:?}", parser.errors());
            assert_eq!(output.kind(), expected.kind(), "`{}` failed!", $source);
        }
    };
}

stmt_test!(
    let_inferred,
    "let a = 0;",
    Let::new(ident!("a").into(), int!(0), None)
);

stmt_test!(
    let_explicate_bool,
    "let a: bool = true;",
    Let::new(
        ident!("a").into(),
        Literal::True.into_expr(),
        Some(Annotation::Kw(TyKw::Bool)),
    )
);
stmt_test!(
    let_explicate_int,
    "let a: int = 1;",
    Let::new(ident!("a").into(), int!(1), Some(Annotation::Kw(TyKw::Int)))
);
stmt_test!(
    let_explicate_float,
    "let a: float = 0.0;",
    Let::new(
        ident!("a").into(),
        float!(0.0),
        Some(Annotation::Kw(TyKw::Float)),
    )
);
stmt_test!(
    let_explicate_hex,
    "let a: int = 0xffffff;",
    Let::new(
        ident!("a").into(),
        Literal::Hex("ffffff".into()).into_expr(),
        Some(Annotation::Kw(TyKw::Int)),
    )
);
stmt_test!(
    let_explicate_string,
    r#"let a: str = "foo";"#,
    Let::new(
        ident!("a").into(),
        Literal::String("foo".into()).into_expr(),
        Some(Annotation::Kw(TyKw::Str)),
    )
);
stmt_test!(
    let_explicate_array,
    "let a: [int] = [0];",
    Let::new(
        ident!("a").into(),
        Literal::Array(vec![int!(0)]).into_expr(),
        Some(Annotation::Array(
            Box::new(Annotation::Kw(TyKw::Int)),
            vec![]
        )),
    )
);
stmt_test!(
    let_explicate_dictionary,
    "let a: {int} = {a: 0};",
    Let::new(
        ident!("a").into(),
        Literal::Record(vec![(ident!("a"), int!(0))]).into_expr(),
        Some(Annotation::Dictionary(Box::new(Annotation::Kw(TyKw::Int)))),
    )
);
stmt_test!(
    let_type_obj,
    "let a: Foo = Foo {};",
    Let::new(
        ident!("a").into(),
        Literal::Struct(StructLiteral {
            name: ident_expr!("Foo"),
            fields: vec![],
            base: None,
        })
        .into_expr(),
        Some(Annotation::Ty(ident!("Foo"))),
    )
);

stmt_test!(
    let_fn_annotation,
    "let f: (int) -> int = 0;",
    Let::new(
        ident!("f").into(),
        int!(0),
        Some(Annotation::Function(
            vec![Annotation::Kw(TyKw::Int)],
            Box::new(Annotation::Kw(TyKw::Int)),
        )),
    )
);
stmt_test!(
    let_fn_annotation_no_params,
    "let f: () -> str = 0;",
    Let::new(
        ident!("f").into(),
        int!(0),
        Some(Annotation::Function(
            vec![],
            Box::new(Annotation::Kw(TyKw::Str)),
        )),
    )
);
stmt_test!(
    let_fn_annotation_multi_params,
    "let f: (int, str) -> bool = 0;",
    Let::new(
        ident!("f").into(),
        int!(0),
        Some(Annotation::Function(
            vec![Annotation::Kw(TyKw::Int), Annotation::Kw(TyKw::Str)],
            Box::new(Annotation::Kw(TyKw::Bool)),
        )),
    )
);
stmt_test!(
    let_fn_annotation_higher_order,
    "let f: (int) -> (int) -> int = 0;",
    Let::new(
        ident!("f").into(),
        int!(0),
        Some(Annotation::Function(
            vec![Annotation::Kw(TyKw::Int)],
            Box::new(Annotation::Function(
                vec![Annotation::Kw(TyKw::Int)],
                Box::new(Annotation::Kw(TyKw::Int)),
            )),
        )),
    )
);

stmt_test!(
    let_else,
    "let a = b else return;",
    Let::new_with_else(
        ident!("a").into(),
        ident_expr!("b"),
        None,
        Some(Return::new(None).into_expr())
    )
);

stmt_test!(
    let_else_null_bind,
    "let a? = b else return;",
    Let::new_with_else(
        Pat::new(
            PatKind::NullBind(Box::new(ident!("a").into())),
            shared::Location::default(),
        ),
        ident_expr!("b"),
        None,
        Some(Return::new(None).into_expr())
    )
);

stmt_test!(
    let_else_break,
    "let a = b else break;",
    Let::new_with_else(
        ident!("a").into(),
        ident_expr!("b"),
        None,
        Some(Break::new(None).into_expr())
    )
);

stmt_test!(
    cosnt_inferred,
    "const A = 0;",
    Const::new(ident!("A"), int!(0), None).into_item()
);

stmt_test!(
    cosnt_explicate,
    "const A: int = 0;",
    Const::new(ident!("A"), int!(0), Some(Annotation::Kw(TyKw::Int))).into_item()
);

stmt_test!(
    const_destructure_tuple,
    "const (A, B) = c;",
    Const::new(
        Pat::new(
            PatKind::Tuple(vec![
                Pat::new(ident!("A").into(), shared::Location::default()),
                Pat::new(ident!("B").into(), shared::Location::default()),
            ]),
            shared::Location::default()
        ),
        ident!("c").into_expr(),
        None,
    )
    .into_item()
);

stmt_test!(
    const_destructure_prefix,
    "const FIELD_(X, Y) = c;",
    Const::new(
        Pat::new(
            PatKind::Tuple(vec![
                Pat::new(ident!("FIELD_X").into(), shared::Location::default()),
                Pat::new(ident!("FIELD_Y").into(), shared::Location::default()),
            ]),
            shared::Location::default()
        ),
        ident!("c").into_expr(),
        None,
    )
    .into_item()
);

stmt_test!(
    let_destructure_prefix,
    "let FIELD_(X, Y) = c;",
    Let::new(
        Pat::new(
            PatKind::Tuple(vec![
                Pat::new(ident!("FIELD_X").into(), shared::Location::default()),
                Pat::new(ident!("FIELD_Y").into(), shared::Location::default()),
            ]),
            shared::Location::default()
        ),
        ident!("c").into_expr(),
        None,
    )
);

stmt_test!(
    assign_block,
    "let i = { 0 };",
    Let::new(
        ident!("i").into(),
        Block::new_with_yield(vec![], int!(0)).into_expr(),
        None,
    )
);

stmt_test!(
    assign_loop,
    "let i = loop { break 0; };",
    Let::new(
        ident!("i").into(),
        Loop::new(block!(Break::new(Some(int!(0))).into_expr().into_stmt())).into_expr(),
        None,
    )
);

stmt_test!(
    assign_if,
    "let i = if a 0 else 1;",
    Let::new(
        ident!("i").into(),
        If::new_with_else(ident_expr!("a"), int!(0), int!(1)).into_expr(),
        None,
    )
);

stmt_test!(
    assign_match,
    "let i = match a { 0 => 1 };",
    Let::new(
        ident!("i").into(),
        Match::new(
            ident_expr!("a"),
            vec![MatchCase::new(
                crate::components::Pat::new(
                    crate::components::PatKind::Literal(crate::expr::Literal::Int(0)),
                    shared::Location::default()
                ),
                None,
                int!(1)
            )],
            false,
        )
        .into_expr(),
        None,
    )
);

stmt_test!(
    let_int,
    "let i: int = 0;",
    Let::new(ident!("i").into(), int!(0), Some(Annotation::Kw(TyKw::Int)))
);

stmt_test!(
    let_float,
    "let i: float = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Kw(TyKw::Float)),
    )
);

stmt_test!(
    let_str,
    "let i: str = 0;",
    Let::new(ident!("i").into(), int!(0), Some(Annotation::Kw(TyKw::Str)))
);

stmt_test!(
    let_array,
    "let i: [int] = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Array(
            Box::new(Annotation::Kw(TyKw::Int)),
            vec![]
        )),
    )
);

stmt_test!(
    let_dictionary,
    "let i: {str} = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Dictionary(Box::new(Annotation::Kw(TyKw::Str)))),
    )
);

stmt_test!(
    let_fn,
    "let i: (int, str) -> int = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Function(
            vec![Annotation::Kw(TyKw::Int), Annotation::Kw(TyKw::Str)],
            Box::new(Annotation::Kw(TyKw::Int))
        )),
    )
);

stmt_test!(
    let_option,
    "let i: int? = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Option(Box::new(Annotation::Kw(TyKw::Int)))),
    )
);

stmt_test!(
    let_result,
    "let i: int! = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Result(Box::new(Annotation::Kw(TyKw::Int)))),
    )
);

stmt_test!(
    let_option_of_result,
    "let i: int!? = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Option(Box::new(Annotation::Result(Box::new(
            Annotation::Kw(TyKw::Int)
        ))))),
    )
);

stmt_test!(
    let_null,
    "let i = null;",
    Let::new(ident!("i").into(), Literal::Null.into_expr(), None)
);

stmt_test!(
    let_absurd_type,
    "let i: [ { (int?, str, int) -> [ [ [int] ] ]? } ] = 0;",
    Let::new(
        ident!("i").into(),
        int!(0),
        Some(Annotation::Array(
            Box::new(Annotation::Dictionary(Box::new(Annotation::Function(
                vec![
                    Annotation::Option(Box::new(Annotation::Kw(TyKw::Int))),
                    Annotation::Kw(TyKw::Str),
                    Annotation::Kw(TyKw::Int),
                ],
                Box::new(Annotation::Option(Box::new(Annotation::Array(
                    Box::new(Annotation::Array(
                        Box::new(Annotation::Array(
                            Box::new(Annotation::Kw(TyKw::Int)),
                            vec![]
                        )),
                        vec![]
                    )),
                    vec![]
                ))))
            )))),
            vec![]
        )),
    )
);

stmt_test!(
    return_stmt_no_value,
    "return;",
    Return::new(None).into_expr()
);

stmt_test!(
    return_stmt_with_value,
    "return 0;",
    Return::new(Some(int!(0))).into_expr()
);

stmt_test!(break_stmt_no_value, "break;", Break::new(None).into_expr());

stmt_test!(
    break_stmt_with_value,
    "break 0;",
    Break::new(Some(int!(0))).into_expr()
);

stmt_test!(
    collect_stmt,
    "collect 0;",
    Collect::new(int!(0)).into_expr()
);

stmt_test!(
    r#use,
    "use foo;",
    Use::Singular(vec![], ident!("foo")).into_item()
);

stmt_test!(
    use_nested,
    "use foo::bar;",
    Use::Singular(vec![ident!("foo")], ident!("bar")).into_item()
);

stmt_test!(
    use_all,
    "use foo::*;",
    Use::All(vec![ident!("foo"),]).into_item()
);

stmt_test!(
    use_multi,
    "use foo::{ bar, baz };",
    Use::Multi(vec![ident!("foo")], vec![ident!("bar"), ident!("baz")]).into_item()
);

stmt_test!(
    module,
    "module foo;",
    StmtKind::Module(Module::new(ident!("foo")))
);

stmt_test!(
    identity_module,
    "module @;",
    StmtKind::Module(Module::new(ident!("test")))
);

// r[verify lina.fx.needs]
stmt_test!(
    needs_decl,
    "needs { net, time };",
    Needs::new(vec![ident!("net"), ident!("time")])
);

// r[verify lina.fx.needs]
stmt_test!(needs_empty, "needs {};", Needs::new(vec![]));

// `needs` stays an ordinary name everywhere the decl grammar doesn't fit:
// bound like any ident, applied like any fn value, and inside a block
// `needs {x}` is a juxtaposition call, never a declaration.
// r[verify lina.fx.needs]
#[test]
fn needs_is_contextual() {
    use crate::tests::utils::assert_parses;
    assert_parses("let needs = 1;");
    assert_parses("needs(1);");
    assert_parses("fn f() { needs { x } }");
    // a newline between `needs` and `{` closes the statement like anywhere else
    let (_, errors) = crate::tests::utils::parse_to_strings("needs\n{ x };");
    assert!(errors.is_empty(), "{errors:?}");
}

stmt_test!(
    assign,
    "foo = 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::Identity, int!(1),)
);

stmt_test!(
    logical_assignment,
    "foo = 1 && 1;",
    Assignment::new(
        ident_expr!("foo"),
        AssignmentOp::Identity,
        Logical::new(int!(1), LogicalOp::And, int!(1)).into_expr(),
    )
);

stmt_test!(
    null_coalecence_assign,
    "foo = bar ?? 0;",
    Assignment::new(
        ident_expr!("foo"),
        AssignmentOp::Identity,
        Coalescence::new(ident_expr!("bar"), int!(0)).into_expr(),
    )
);

// stmt_test!(
//     self_dot_assign,
//     "self.foo = 1;",
//     Assignment::new(
//         Access::Identity {
//             right: ident!("foo")
//         }
//         .into_expr(),
//         AssignmentOp::Identity,
//         int!(1),
//     )
// );

stmt_test!(
    dot_assign,
    "foo.bar = 1;",
    Assignment::new(
        Access::Dot {
            left: ident_expr!("foo"),
            right: ident_expr!("bar"),
            kind: AccessKind::Direct,
        }
        .into_expr(),
        AssignmentOp::Identity,
        int!(1),
    )
);

stmt_test!(
    array_assign,
    "foo[0] = 1;",
    Assignment::new(
        Access::Square {
            left: ident_expr!("foo"),
            key: int!(0),
            kind: AccessKind::Direct,
        }
        .into_expr(),
        AssignmentOp::Identity,
        int!(1),
    )
);

stmt_test!(
    plus_equal,
    "foo += 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::PlusEqual, int!(1),)
);

stmt_test!(
    minus_equal,
    "foo -= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::MinusEqual, int!(1),)
);

stmt_test!(
    star_equal,
    "foo *= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::StarEqual, int!(1),)
);

stmt_test!(
    slash_equal,
    "foo /= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::SlashEqual, int!(1),)
);

stmt_test!(
    and_equal,
    "foo &= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::AndEqual, int!(1),)
);

stmt_test!(
    or_equal,
    "foo |= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::OrEqual, int!(1),)
);

stmt_test!(
    xor_equal,
    "foo ⊕= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::XorEqual, int!(1),)
);

// `^=` retired with `^` — report and parse on as `⊕=`.
#[test]
fn caret_equal_is_old_xor_assign() {
    let lexer = crate::lex::Lexer::new("foo ^= 1;", 0, "test".into());
    let mut parser = crate::Parser::new(lexer);
    let stmt = parser.stmt();
    assert_eq!(stmt.to_string(), "foo ⊕= 1");
    assert_eq!(parser.errors().len(), 1);
}

stmt_test!(
    mod_equal,
    "foo %= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::ModEqual, int!(1),)
);

stmt_test!(
    div_equal,
    "foo ~/= 1;",
    Assignment::new(ident_expr!("foo"), AssignmentOp::DivEqual, int!(1),)
);

stmt_test!(
    general_self_reference,
    "foo = self;",
    Assignment::new(
        ident_expr!("foo"),
        AssignmentOp::Identity,
        ident_expr!("self"),
    )
);

stmt_test!(
    comment_above_statement,
    "
            // nothing in here!
            foo = bar;    
        ",
    Assignment::new(
        ident_expr!("foo"),
        AssignmentOp::Identity,
        ident_expr!("bar"),
    )
);

stmt_test!(
    optional_semicolon_fn,
    "fn foo() {}",
    Function::new(ident!("foo"), vec![], None, block!()).into_item()
);

stmt_test!(
    optional_semicolon_if,
    "if true {}",
    If::new(Literal::True.into_expr(), block!()).into_expr()
);

stmt_test!(optional_semicolon_block, "{}", block!());

stmt_test!(
    optional_semicolon_struct,
    "struct Foo {}",
    Struct::new(ident!("Foo"), vec![]).into_item()
);

stmt_test!(
    optional_semicolon_impl,
    "impl Foo {}",
    Impl::new(ident!("Foo"), None, None, vec![]).into_item()
);

stmt_test!(
    impl_block,
    "impl Foo { fn foo() {} }",
    Impl::new(
        ident!("Foo"),
        None,
        None,
        vec![Function::new(ident!("foo"), vec![], None, block!()).into_item()],
    )
    .into_item()
);

stmt_test!(
    impl_pact_for_target,
    "impl Drawable for Foo {}",
    Impl::new(ident!("Foo"), Some(ident!("Drawable")), None, vec![]).into_item()
);

stmt_test!(
    impl_pact_with_method,
    "impl Drawable for Foo { fn draw() {} }",
    Impl::new(
        ident!("Foo"),
        Some(ident!("Drawable")),
        None,
        vec![Function::new(ident!("draw"), vec![], None, block!()).into_item()],
    )
    .into_item()
);

stmt_test!(
    empty_pact,
    "pact Foo {}",
    Pact::new(ident!("Foo"), vec![], vec![]).into_item()
);

stmt_test!(
    pact_fn,
    "pact Foo { fn foo(); }",
    Pact::new(
        ident!("Foo"),
        vec![],
        vec![PactItem::Fn {
            generics: vec![],
            name: ident!("foo"),
            parameters: vec![],
            return_type: None,
            default: None,
            location: shared::Location::default(),
        }]
    )
    .into_item()
);

stmt_test!(
    pact_fn_annotated,
    "pact Foo { fn foo() -> (); }",
    Pact::new(
        ident!("Foo"),
        vec![],
        vec![PactItem::Fn {
            generics: vec![],
            name: ident!("foo"),
            parameters: vec![],
            return_type: Some(Annotation::Unit),
            default: None,
            location: shared::Location::default(),
        }]
    )
    .into_item()
);

stmt_test!(
    pact_fn_default_body,
    "pact Foo { fn foo() { 0 } }",
    Pact::new(
        ident!("Foo"),
        vec![],
        vec![PactItem::Fn {
            generics: vec![],
            name: ident!("foo"),
            parameters: vec![],
            return_type: None,
            default: Some(Block::new_with_yield(vec![], int!(0)).into_expr()),
            location: shared::Location::default(),
        }]
    )
    .into_item()
);

stmt_test!(
    pact_const,
    "pact Foo { const FOO: int; }",
    Pact::new(
        ident!("Foo"),
        vec![],
        vec![PactItem::Const {
            name: ident!("FOO"),
            annotation: Annotation::Kw(TyKw::Int),
            location: shared::Location::default(),
        }]
    )
    .into_item()
);

stmt_test!(
    pact_multi_member,
    "pact Foo { const ID: int; fn name() -> str; fn cost() -> int; }",
    Pact::new(
        ident!("Foo"),
        vec![],
        vec![
            PactItem::Const {
                name: ident!("ID"),
                annotation: Annotation::Kw(TyKw::Int),
                location: shared::Location::default(),
            },
            PactItem::Fn {
                generics: vec![],
                name: ident!("name"),
                parameters: vec![],
                return_type: Some(Annotation::Kw(TyKw::Str)),
                default: None,
                location: shared::Location::default(),
            },
            PactItem::Fn {
                generics: vec![],
                name: ident!("cost"),
                parameters: vec![],
                return_type: Some(Annotation::Kw(TyKw::Int)),
                default: None,
                location: shared::Location::default(),
            },
        ]
    )
    .into_item()
);

stmt_test!(
    optional_semicolon_loop,
    "loop {}",
    Loop::new(block!()).into_expr()
);

stmt_test!(
    optional_semicolon_for,
    "for a in b {}",
    For::new(ident!("a"), ident_expr!("b"), block!()).into_expr()
);

stmt_test!(
    optional_semicolon_match,
    "match foo {}",
    Match::new(ident_expr!("foo"), vec![], false).into_expr()
);

stmt_test!(
    deconstruct_tuple,
    "let (a, b) = c;",
    Let::new(
        Pat::new(
            PatKind::Tuple(vec![
                Pat::new(ident!("a").into(), shared::Location::default()),
                Pat::new(ident!("b").into(), shared::Location::default()),
            ]),
            shared::Location::default()
        ),
        ident!("c").into_expr(),
        None,
    )
);

stmt_test!(
    let_option_array,
    "let i: [int]? = null;",
    Let::new(
        ident!("i").into(),
        Literal::Null.into_expr(),
        Some(Annotation::Option(Box::new(Annotation::Array(
            Box::new(Annotation::Kw(TyKw::Int)),
            vec![]
        )))),
    )
);

stmt_test!(
    let_tuple_explicit,
    "let i: (int, str) = (0, \"a\");",
    Let::new(
        ident!("i").into(),
        Literal::Tuple(vec![int!(0), Literal::String("a".into()).into_expr()]).into_expr(),
        Some(Annotation::Tuple(vec![
            Annotation::Kw(TyKw::Int),
            Annotation::Kw(TyKw::Str)
        ])),
    )
);

stmt_test!(
    let_one_tuple_explicit,
    "let i: (int,) = z;",
    Let::new(
        ident!("i").into(),
        ident_expr!("z"),
        Some(Annotation::Tuple(vec![Annotation::Kw(TyKw::Int)])),
    )
);

stmt_test!(
    let_pact_bound,
    "let i: Foo + Bar = z;",
    Let::new(
        ident!("i").into(),
        ident_expr!("z"),
        Some(Annotation::Bounds(vec![ident!("Foo"), ident!("Bar")])),
    )
);

stmt_test!(
    let_pact_bound_grouped_optional,
    "let i: (Foo + Bar)? = z;",
    Let::new(
        ident!("i").into(),
        ident_expr!("z"),
        Some(Annotation::Option(Box::new(Annotation::Bounds(vec![
            ident!("Foo"),
            ident!("Bar")
        ])))),
    )
);

stmt_test!(
    plus_equal_on_dot_access,
    "foo.bar += 1;",
    Assignment::new(
        Access::Dot {
            left: ident_expr!("foo"),
            right: ident_expr!("bar"),
            kind: AccessKind::Direct,
        }
        .into_expr(),
        AssignmentOp::PlusEqual,
        int!(1),
    )
);

stmt_test!(
    const_negative_int,
    "const A = -1;",
    Const::new(
        ident!("A"),
        Unary::new(UnaryOp::Negative, int!(1)).into_expr(),
        None,
    )
    .into_item()
);

stmt_test!(
    tuple_struct_with_multiple_fields,
    "struct Foo(int, str)",
    Struct::new(
        ident!("Foo"),
        vec![
            StructField {
                attrs: Default::default(),
                name: FieldKey::Int(0),
                annotation: Annotation::Kw(TyKw::Int),
                location: shared::Location::default(),
                public: false,
                wheres: vec![],
            },
            StructField {
                attrs: Default::default(),
                name: FieldKey::Int(1),
                annotation: Annotation::Kw(TyKw::Str),
                location: shared::Location::default(),
                public: false,
                wheres: vec![],
            },
        ],
    )
    .into_item()
);

stmt_test!(r#enum, "enum Foo {}", enu!(Foo {}).into_item());

stmt_test!(
    enum_with_fields,
    "enum Foo {
        Bar,
        Fizz,
    }",
    enu!(Foo {
        enum_struct!(Bar),
        enum_struct!(Fizz)
    })
    .into_item()
);

stmt_test!(
    enum_with_struct_fields,
    "enum Foo {
        Bar {
            fizz: int,
        },
        Buzz {
            baz: int,
        }
    }",
    enu!(Foo {
        enum_struct!(Bar {
            fizz: Annotation::Kw(TyKw::Int)
        }),
        enum_struct!(Buzz {
            baz: Annotation::Kw(TyKw::Int)
        })
    })
    .into_item()
);

stmt_test!(
    enum_with_tuple_fields,
    "enum Foo {
        Bar(),
        Buzz(int)
    }",
    enu!(Foo {
        enum_tuple!(Bar()),
        enum_tuple!(Buzz(Annotation::Kw(TyKw::Int)))
    })
    .into_item()
);

stmt_test!(r#struct, "struct Foo {}", struc!(Foo).into_item());

stmt_test!(struct_no_body, "struct Foo;", struc!(Foo).into_item());

stmt_test!(
    struct_with_fields,
    "struct Foo {
        bar: int,
        fizz: str,
    }",
    struc!(Foo {
        bar: Annotation::Kw(TyKw::Int),
        fizz: Annotation::Kw(TyKw::Str)
    })
    .into_item()
);

stmt_test!(
    struct_with_more_fields,
    "struct F {f: str}",
    struc!(F {
        f: Annotation::Kw(TyKw::Str)
    })
    .into_item()
);

stmt_test!(
    tuple_struct,
    "struct Foo(int)",
    struc!(Foo(Annotation::Kw(TyKw::Int))).into_item()
);

// r[verify lina.struct.alias]
stmt_test!(
    struct_alias_class,
    "class Foo { bar: int }",
    struc!(Foo {
        bar: Annotation::Kw(TyKw::Int)
    })
    .into_item()
);

stmt_test!(
    struct_alias_record,
    "record Foo { bar: int }",
    struc!(Foo {
        bar: Annotation::Kw(TyKw::Int)
    })
    .into_item()
);

stmt_test!(
    struct_alias_record_tuple,
    "record Foo(int, str)",
    struc!(Foo(Annotation::Kw(TyKw::Int), Annotation::Kw(TyKw::Str))).into_item()
);

stmt_test!(
    struct_alias_record_unit,
    "record Foo;",
    struc!(Foo).into_item()
);

// `record`/`class` stay names everywhere the decl shape isn't there:
// a bare application, a parenthesized call, a comparison.
test_ok!(
    record_stays_a_name,
    "record x",
    "record(x)",
    "record x < 3",
    "class.meth(4)",
);

// r[verify lina.struct.members]
#[test]
fn struct_members_become_an_impl() {
    let src = "struct V {\n    x: int,\n    fn get(self) -> int { self.x }\n}";
    let ast = crate::Parser::new(crate::lex::Lexer::new(src, 0, "t".into()))
        .try_into_ast()
        .unwrap();
    let stmts = super::utils::file_stmts(&ast);
    assert_eq!(stmts.len(), 2);
    let StmtKind::Item(item) = stmts[1].kind() else {
        panic!("expected an item, got {:?}", stmts[1].kind())
    };
    let ItemKind::Impl(imp) = item.kind() else {
        panic!("expected an impl, got {:?}", item.kind())
    };
    assert_eq!(imp.target.lexeme, "V");
    assert_eq!(imp.items.len(), 1);
}

// r[verify check.test.impl]
#[test]
fn test_attr_on_impl_member() {
    let src = "impl C {\n    fn works() @test { assert!(1 == 1) }\n}";
    let ast = crate::Parser::new(crate::lex::Lexer::new(src, 0, "t".into()))
        .try_into_ast()
        .unwrap();
    let stmts = super::utils::file_stmts(&ast);
    let StmtKind::Item(item) = stmts[0].kind() else {
        panic!("expected an item, got {:?}", stmts[0].kind())
    };
    let ItemKind::Impl(imp) = item.kind() else {
        panic!("expected an impl, got {:?}", item.kind())
    };
    assert!(imp.items[0].is_test());
}

// r[verify check.test.impl]
#[test]
fn test_attr_on_struct_member() {
    let src = "struct C {\n    v: int,\n    fn works() @test { assert!(1 == 1) }\n}";
    let ast = crate::Parser::new(crate::lex::Lexer::new(src, 0, "t".into()))
        .try_into_ast()
        .unwrap();
    let stmts = super::utils::file_stmts(&ast);
    let StmtKind::Item(item) = stmts[1].kind() else {
        panic!("expected an item, got {:?}", stmts[1].kind())
    };
    let ItemKind::Impl(imp) = item.kind() else {
        panic!("expected an impl, got {:?}", item.kind())
    };
    assert_eq!(imp.target.lexeme, "C");
    assert!(imp.items[0].is_test());
}

// r[verify check.test.impl]
#[test]
fn test_attr_on_method_still_fails() {
    let src = "impl C {\n    fn works(self) @test {}\n}";
    let errors = crate::Parser::new(crate::lex::Lexer::new(src, 0, "t".into()))
        .try_into_ast()
        .unwrap_err();
    assert!(errors[0]
        .to_string()
        .contains("`@test` cannot annotate a method"));
}

// r[verify check.test.impl]
#[test]
fn tests_list_in_impl_still_fails() {
    let src = "impl C {\n    @tests\n    [C{base: 1}.base == 1]\n}";
    let errors = crate::Parser::new(crate::lex::Lexer::new(src, 0, "t".into()))
        .try_into_ast()
        .unwrap_err();
    assert!(errors[0].to_string().contains("cannot annotate a method"));
}

stmt_test!(
    function,
    "fn foo() {}",
    Function::new(ident!("foo"), vec![], None, block!()).into_item()
);

stmt_test!(
    test_attribute,
    "fn foo() @test {}",
    Function::new(ident!("foo"), vec![], None, block!())
        .into_item()
        .with_attrs(vec![Attribute {
            name: ident!("test"),
            args: vec![],
        }])
);

stmt_test!(
    test_attribute_before_pub,
    "pub fn foo() @test {}",
    Function::new(ident!("foo"), vec![], None, block!())
        .into_item()
        .with_attrs(vec![Attribute {
            name: ident!("test"),
            args: vec![],
        }])
        .with_public()
);

stmt_test!(
    method,
    "fn foo(self) {}",
    Function {
        name: ident!("foo"),
        role: FnRole::Fn,
        type_params: vec![],
        wheres: vec![],
        ensures: vec![],
        parameters: vec![Binding::new(ident!("self"))],
        return_type: None,
        body: block!(),
    }
    .into_item()
);

stmt_test!(
    function_with_parameters,
    "fn foo(bar, baz) {}",
    Function::new(
        ident!("foo"),
        vec![Binding::new(ident!("bar")), Binding::new(ident!("baz")),],
        None,
        block!(),
    )
    .into_item()
);

stmt_test!(
    function_with_typed_parameters,
    "fn foo(bar: int, baz: str) {}",
    Function::new(
        ident!("foo"),
        vec![
            Binding::new(ident!("bar")).with_annotation(Annotation::Kw(TyKw::Int)),
            Binding::new(ident!("baz")).with_annotation(Annotation::Kw(TyKw::Str)),
        ],
        None,
        block!(),
    )
    .into_item()
);

stmt_test!(
    function_with_return_type,
    "fn foo(bar, baz) -> () {}",
    Function::new(
        ident!("foo"),
        vec![Binding::new(ident!("bar")), Binding::new(ident!("baz")),],
        Some(Annotation::Unit),
        block!(),
    )
    .into_item()
);

stmt_test!(
    multi_fn,
    "multi fn combine(a, b) {}",
    Function {
        name: ident!("combine"),
        role: FnRole::Multi,
        type_params: vec![],
        wheres: vec![],
        ensures: vec![],
        parameters: vec![Binding::new(ident!("a")), Binding::new(ident!("b")),],
        return_type: None,
        body: block!(),
    }
    .into_item()
);

stmt_test!(
    method_decl,
    "method combine(a: V::Num, b: V::Num) {}",
    Function {
        name: ident!("combine"),
        role: FnRole::Method,
        type_params: vec![],
        wheres: vec![],
        ensures: vec![],
        parameters: vec![
            Binding::new(ident!("a")).with_annotation(Annotation::Path(vec![
                ident!("V"),
                ident!("Num"),
            ])),
            Binding::new(ident!("b")).with_annotation(Annotation::Path(vec![
                ident!("V"),
                ident!("Num"),
            ])),
        ],
        return_type: None,
        body: block!(),
    }
    .into_item()
);

stmt_test!(
    function_with_default_parameters,
    "fn foo(bar=1, baz) {}",
    Function::new(
        ident!("foo"),
        vec![
            Binding::new(ident!("bar")).with_initilization(int!(1)),
            Binding::new(ident!("baz")),
        ],
        None,
        block!(),
    )
    .into_item()
);

stmt_test!(
    function_with_everything,
    r#"fn foo(bar: int = 1, baz: str = "hi") -> int {}"#,
    Function::new(
        ident!("foo"),
        vec![
            Binding::new(ident!("bar"))
                .with_initilization(int!(1))
                .with_annotation(Annotation::Kw(TyKw::Int)),
            Binding::new(ident!("baz"))
                .with_initilization(Literal::String("hi".to_string()).into_expr())
                .with_annotation(Annotation::Kw(TyKw::Str)),
        ],
        Some(Annotation::Kw(TyKw::Int)),
        block!(),
    )
    .into_item()
);

stmt_test!(
    comment_ignored,
    "// hello!
     let a = 0;",
    Let::new(ident!("a").into(), int!(0), None)
);

// `use "page";` is a request to the host, kept as an item
#[test]
fn use_a_host_script_by_name() {
    let ast = crate::Parser::new(crate::lex::Lexer::new("use \"dcic-kit\";", 0, "t".into()))
        .try_into_ast()
        .unwrap();
    assert_eq!(super::utils::file_stmts(&ast).len(), 1);
}

// a struct literal straight after `match`/`if` needs parentheses; say so
#[test]
fn head_struct_literal_gets_a_pointed_error() {
    {
        let src = "fn a() { match P { n = 7 } { _ => 1 } }";
        let err = crate::Parser::new(crate::lex::Lexer::new(src, 0, "t".into()))
            .try_into_ast()
            .unwrap_err();
        let text = format!("{err:?}");
        assert!(
            text.contains("struct literals need parentheses"),
            "{src}: {text}"
        );
    }
}

// -- generics -------------------------------------------------------------------

stmt_test!(
    function_generic_single_param,
    "fn id<T>(x: T) -> T {}",
    Function {
        name: ident!("id"),
        role: FnRole::Fn,
        type_params: vec![ident!("T").into()],
        wheres: vec![],
        ensures: vec![],
        parameters: vec![Binding::new(ident!("x")).with_annotation(Annotation::Ty(ident!("T")))],
        return_type: Some(Annotation::Ty(ident!("T"))),
        body: block!(),
    }
    .into_item()
);

stmt_test!(
    function_generic_two_params,
    "fn map<T, U>(xs: [T]) {}",
    Function {
        name: ident!("map"),
        role: FnRole::Fn,
        type_params: vec![ident!("T").into(), ident!("U").into()],
        wheres: vec![],
        ensures: vec![],
        parameters: vec![
            Binding::new(ident!("xs")).with_annotation(Annotation::Array(
                Box::new(Annotation::Ty(ident!("T"))),
                vec![]
            ))
        ],
        return_type: None,
        body: block!(),
    }
    .into_item()
);

stmt_test!(
    struct_generic,
    "struct Pair<A, B> { first: A, second: B }",
    Struct {
        name: ident!("Pair"),
        type_params: vec![ident!("A").into(), ident!("B").into()],
        fields: vec![
            StructField {
                attrs: Default::default(),
                name: FieldKey::Ident(ident!("first")),
                annotation: Annotation::Ty(ident!("A")),
                location: shared::Location::default(),
                public: false,
                wheres: vec![],
            },
            StructField {
                attrs: Default::default(),
                name: FieldKey::Ident(ident!("second")),
                annotation: Annotation::Ty(ident!("B")),
                location: shared::Location::default(),
                public: false,
                wheres: vec![],
            },
        ],
    }
    .into_item()
);

stmt_test!(
    enum_generic,
    "enum List<T> { E, C { first: T, rest: List<T> } }",
    Enum {
        head: ident!("List"),
        type_params: vec![ident!("T").into()],
        members: vec![
            (ident!("E"), Member::Struct(vec![])),
            (
                ident!("C"),
                Member::Struct(vec![
                    StructField {
                        attrs: Default::default(),
                        name: FieldKey::Ident(ident!("first")),
                        annotation: Annotation::Ty(ident!("T")),
                        location: shared::Location::default(),
                        public: true,
                        wheres: vec![],
                    },
                    StructField {
                        attrs: Default::default(),
                        name: FieldKey::Ident(ident!("rest")),
                        annotation: Annotation::Applied(
                            vec![ident!("List")],
                            vec![Annotation::Ty(ident!("T"))],
                        ),
                        location: shared::Location::default(),
                        public: true,
                        wheres: vec![],
                    },
                ]),
            ),
        ],
    }
    .into_item()
);

stmt_test!(
    applied_annotation,
    "let p: Pair<int, str> = x;",
    Let::new(
        ident!("p").into(),
        ident_expr!("x"),
        Some(Annotation::Applied(
            vec![ident!("Pair")],
            vec![Annotation::Kw(TyKw::Int), Annotation::Kw(TyKw::Str)],
        )),
    )
);

// ...but an `if`/`while` body may begin with an assignment
#[test]
fn if_body_starting_with_an_assignment_is_fine() {
    for src in [
        "fn a() { let x = 0; if true { x = 1; } }",
        "fn a() { let x = 0; while x < 3 { x = x + 1; } }",
    ] {
        crate::Parser::new(crate::lex::Lexer::new(src, 0, "t".into()))
            .try_into_ast()
            .unwrap_or_else(|e| panic!("{src}: {e:?}"));
    }
}

// `use "page@H";` / `use "page@latest";` / `use "page" granting {…};` --
// the version tail rides inside the quoted name, the grant outside it.
// r[verify lina.use.page.target]
#[test]
fn use_a_pinned_page() {
    let h = "a".repeat(64);
    let (ast, errors) = crate::tests::utils::parse(&format!("use \"kit@{h}\";"));
    assert!(errors.is_empty(), "{errors:?}");
    let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
        panic!("expected an item")
    };
    let ItemKind::Use(Use::Host(host)) = item.kind() else {
        panic!("expected a host use")
    };
    assert_eq!(host.name, format!("kit@{h}"));
    assert_eq!(
        host.target(),
        crate::UseTarget::Pinned {
            page: "kit",
            hash: h.as_str()
        }
    );
    assert!(host.grants.is_none());
}

// r[verify lina.use.page.target]
#[test]
fn use_a_following_page() {
    let (ast, errors) = crate::tests::utils::parse("use \"kit@latest\";");
    assert!(errors.is_empty(), "{errors:?}");
    let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
        panic!("expected an item")
    };
    let ItemKind::Use(Use::Host(host)) = item.kind() else {
        panic!("expected a host use")
    };
    assert_eq!(host.target(), crate::UseTarget::Follow("kit"));
}

// r[verify lina.use.page.granting]
#[test]
fn use_page_granting() {
    let (ast, errors) = crate::tests::utils::parse("use \"kit\" granting { net, rng };");
    assert!(errors.is_empty(), "{errors:?}");
    let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
        panic!("expected an item")
    };
    let ItemKind::Use(Use::Host(host)) = item.kind() else {
        panic!("expected a host use")
    };
    assert_eq!(host.grants_fx(), Some(shared::Fx::NET | shared::Fx::RNG));
    assert_eq!(
        format!("{}", Use::Host(host.clone())),
        "use \"kit\" granting { net, rng };"
    );
}

// r[verify lina.use.page.granting]
#[test]
fn use_page_granting_empty_is_a_purity_assertion() {
    let (ast, errors) = crate::tests::utils::parse("use \"kit\" granting {};");
    assert!(errors.is_empty(), "{errors:?}");
    let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
        panic!("expected an item")
    };
    let ItemKind::Use(Use::Host(host)) = item.kind() else {
        panic!("expected a host use")
    };
    assert_eq!(host.grants_fx(), Some(shared::Fx::empty()));
}

// r[verify lina.use.page.granting]
#[test]
fn use_page_granting_unknown_effect_errors() {
    let (_, errors) = crate::tests::utils::parse("use \"kit\" granting { magic };");
    assert!(!errors.is_empty());
}

#[test]
fn use_page_granting_must_share_the_line() {
    // `granting` on the next line is no clause -- include lines are one
    // line each, so the use ends at the newline.
    let (ast, _) = crate::tests::utils::parse("use \"kit\"\ngranting { net };");
    let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
        panic!("expected an item")
    };
    let ItemKind::Use(Use::Host(host)) = item.kind() else {
        panic!("expected a host use")
    };
    assert!(host.grants.is_none());
}

// r[verify lina.use.page.embed]
#[test]
fn embed_page_is_a_host_include_in_place() {
    let (ast, errors) = crate::tests::utils::parse("embed \"slide-2\" granting { rng };");
    assert!(errors.is_empty(), "{errors:?}");
    let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
        panic!("expected an item")
    };
    let ItemKind::Use(Use::Host(host)) = item.kind() else {
        panic!("expected a host use")
    };
    assert!(host.embed);
    assert_eq!(host.name, "slide-2");
    assert_eq!(host.grants_fx(), Some(shared::Fx::RNG));
    assert_eq!(
        format!("{}", Use::Host(host.clone())),
        "embed \"slide-2\" granting { rng };"
    );
    let (ast, errors) = crate::tests::utils::parse("use \"kit\";");
    assert!(errors.is_empty(), "{errors:?}");
    let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
        panic!("expected an item")
    };
    let ItemKind::Use(Use::Host(host)) = item.kind() else {
        panic!("expected a host use")
    };
    assert!(!host.embed, "a `use` line imports");
}

// r[verify lina.use.page.embed]
#[test]
fn embed_stays_an_ordinary_name_elsewhere() {
    // contextual: no quoted name right after it, no include
    for src in [
        "let embed = 1\nembed + 2",
        "fn embed(s: str) -> str { s }\nembed(\"x\")",
        "let embed = 1\nembed\n\"x\"",
    ] {
        let (ast, errors) = crate::tests::utils::parse(src);
        assert!(errors.is_empty(), "{src}: {errors:?}");
        assert!(
            !super::utils::file_stmts(&ast).iter().any(|s| matches!(
                s.kind(),
                StmtKind::Item(i) if matches!(i.kind(), ItemKind::Use(_))
            )),
            "{src}"
        );
    }
}

#[test]
fn check_match_and_check_if_parse() {
    for src in [
        "check match x { 1 => true, _ => false }",
        "check if ok { a == 1 } else { b == 2 }",
    ] {
        let (ast, errors) = crate::tests::utils::parse(src);
        assert!(errors.is_empty(), "{src}: {errors:?}");
        assert!(
            matches!(
                super::utils::file_stmts(&ast)[0].kind(),
                StmtKind::Item(i) if matches!(i.kind(), ItemKind::Tests(_))
            ),
            "{src}"
        );
    }
}

// r[verify lina.contract.ensures]
#[test]
fn ensures_clauses_parse_with_and_without_where() {
    let cases = [
        ("fn abs(x: int) -> int ensures result >= 0 { x }", 0, 1),
        (
            "fn f(x: int) -> int where x > 0 ensures result >= 1, result <= 100 { x }",
            1,
            2,
        ),
        (
            "fn g(x: int) -> int ensures result > x where x >= 0 { x + 1 }",
            1,
            1,
        ),
    ];
    for (src, want_w, want_e) in cases {
        let (ast, errors) = crate::tests::utils::parse(src);
        assert!(errors.is_empty(), "{src}: {errors:?}");
        let StmtKind::Item(item) = super::utils::file_stmts(&ast)[0].kind() else {
            panic!("expected item for {src}");
        };
        let ItemKind::Function(f) = item.kind() else {
            panic!("expected fn for {src}");
        };
        assert_eq!(f.wheres.len(), want_w, "{src}");
        assert_eq!(f.ensures.len(), want_e, "{src}");
    }
}

#[test]
fn ensures_stays_ordinary_identifier_outside_fn_tail() {
    for src in [
        "let ensures = 42; ensures + 1;",
        "fn ensures(x: int) -> int { x }\nensures(5);",
    ] {
        let (_ast, errors) = crate::tests::utils::parse(src);
        assert!(errors.is_empty(), "{src}: {errors:?}");
    }
}

// r[verify lina.fx.inference]
#[test]
fn needs_and_with_accept_inference_effect() {
    let (ast, errors) = crate::tests::utils::parse(
        "needs { inference };\nlet out = with inference = [\"ok\"] { 1 };",
    );
    assert!(errors.is_empty(), "{errors:?}");
    assert_eq!(super::utils::file_stmts(&ast).len(), 2);
}
