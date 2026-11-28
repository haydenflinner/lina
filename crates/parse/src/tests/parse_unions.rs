//! Union type syntax: aliases, `|` and `-` in annotations, atom members,
//! type tests with `is`, and the closure cases where `|` already delimits.

use crate::{
    Ast, ExprKind, ItemKind, StmtKind,
    components::Annotation,
    expr::LogicalOp,
};

fn parse(src: &str) -> Ast {
    let (ast, errors) = super::utils::parse(src);
    assert!(errors.is_empty(), "{src}: {errors:?}");
    ast
}

fn errs(src: &str) -> Vec<String> {
    super::utils::parse(src)
        .1
        .iter()
        .map(ToString::to_string)
        .collect()
}

fn let_annotation(src: &str) -> Annotation {
    let ast = parse(src);
    let StmtKind::Let(l) = ast.own_stmts()[0].kind() else {
        panic!("{src}: not a let")
    };
    l.annotation.clone().expect("let has an annotation")
}

fn let_value(src: &str) -> crate::Expr {
    let ast = parse(src);
    let StmtKind::Let(l) = ast.own_stmts()[0].kind() else {
        panic!("{src}: not a let")
    };
    l.right.clone()
}

// r[verify mimas.union.alias]
#[test]
fn type_alias_item() {
    let ast = parse("type Vehicle = Car | Truck | Bike;");
    let StmtKind::Item(item) = ast.own_stmts()[0].kind() else {
        panic!("not an item")
    };
    let ItemKind::TypeAlias(alias) = item.kind() else {
        panic!("not a type alias: {}", item.kind())
    };
    assert_eq!(alias.name.lexeme, "Vehicle");
    let Annotation::Union(members) = &alias.annotation else {
        panic!("not a union: {}", alias.annotation)
    };
    let names: Vec<String> = members.iter().map(ToString::to_string).collect();
    assert_eq!(names, ["Car", "Truck", "Bike"]);
}

// r[verify mimas.union.alias]
#[test]
fn type_alias_generic_and_public() {
    let ast = parse("pub type Tree<T> = Leaf<T> | Node<T>;");
    let StmtKind::Item(item) = ast.own_stmts()[0].kind() else {
        panic!("not an item")
    };
    assert!(item.public());
    let ItemKind::TypeAlias(alias) = item.kind() else {
        panic!("not a type alias: {}", item.kind())
    };
    assert_eq!(alias.type_params.len(), 1);
    assert_eq!(
        alias.annotation.to_string(),
        "Leaf<T> | Node<T>",
        "{}",
        alias.annotation
    );
}

// r[verify mimas.union.syntax]
#[test]
fn union_precedence_and_difference() {
    let ann = let_annotation("let f: (int) -> int | str = g;");
    let Annotation::Function(params, ret) = ann else {
        panic!("not a function type")
    };
    assert_eq!(params.len(), 1);
    assert_eq!(ret.to_string(), "int | str");

    let ann = let_annotation("let q: Vehicle - Bike = q;");
    assert!(matches!(ann, Annotation::Difference(..)), "{ann}");
    assert_eq!(ann.to_string(), "Vehicle - Bike");

    let ann = let_annotation("let x: (Car | Truck)? = x;");
    assert_eq!(ann.to_string(), "(Car | Truck)?");
}

// r[verify mimas.union.atoms]
#[test]
fn atom_members() {
    let ann = let_annotation("let k: #In | #Call | #None = k;");
    let Annotation::Union(members) = ann else {
        panic!("not a union")
    };
    assert!(
        members
            .iter()
            .all(|m| matches!(m, Annotation::Atom(_))),
        "{members:?}"
    );
    assert_eq!(
        members.iter().map(ToString::to_string).collect::<Vec<_>>(),
        ["#In", "#Call", "#None"]
    );
}

// r[verify mimas.union.syntax]
#[test]
fn closure_unions_need_parentheses() {
    parse("let f = |v: (Car | Truck)| v;");
    parse("let f = |v: [(Car | Truck)]| v;");

    // Without the parentheses the first `|` closes the parameter list, so the
    // text keeps its older meaning: a `Car` parameter and a body using `|`..
    let e = let_value("let f = |v: Car | Truck| v;");
    let ExprKind::Closure(closure) = e.kind() else {
        panic!("not a closure: {e}")
    };
    assert_eq!(closure.parameters[0].annotation.as_ref().map(ToString::to_string).as_deref(), Some("Car"));
    assert!(matches!(closure.body.kind(), ExprKind::Evaluation(_)), "{e}");
}

// r[verify mimas.union.is]
#[test]
fn is_type_test() {
    let e = let_value("let b = v is Car;");
    let ExprKind::Is(is) = e.kind() else {
        panic!("not an is test: {e}")
    };
    assert_eq!(is.ty.to_string(), "Car");

    let e = let_value("let b = v is Car | Truck;");
    let ExprKind::Is(is) = e.kind() else {
        panic!("not an is test: {e}")
    };
    assert_eq!(is.ty.to_string(), "Car | Truck");
}

// r[verify mimas.union.is]
#[test]
fn is_binds_like_equality() {
    let e = let_value("let b = v is Car && go;");
    let ExprKind::Logical(logical) = e.kind() else {
        panic!("not a logical expression: {e}")
    };
    assert_eq!(logical.op, LogicalOp::And);
    assert!(matches!(logical.left.kind(), ExprKind::Is(_)), "{e}");
}

// r[verify mimas.union.match]
#[test]
fn type_keyword_match_arm_parses() {
    parse("let x = match v { str => 1, Car => 2, _ => 0 };");
}

// r[verify mimas.union.alias]
#[test]
fn type_stays_a_name_and_nested_alias_is_an_error() {
    parse("let type = 1;");
    assert!(!errs("if c { type X = int; }").is_empty());
}

// `is` once spelled a retired check form. It is a type test now, but a
// number still is not a type, so this program must not come back.
// r[verify check.retired]
#[test]
fn retired_check_is_still_rejected() {
    assert!(!errs("check x is 1").is_empty());
}
