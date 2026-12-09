use crate::components::Ty::*;

// -- generic functions: every use gets fresh type variables ----------------------

test_ty!(
    generic_fn_single_use,
    "fn id<T>(x: T) -> T { x }",
    "id(1)" => Int,
);

test_ty!(
    generic_fn_instantiates_fresh_per_use,
    "fn id<T>(x: T) -> T { x }",
    "id(1)" => Int,
    "id(\"s\")" => Str,
    "id(true)" => Bool,
);

test_ty!(
    generic_fn_two_params,
    "fn pick<T, U>(a: T, b: U) -> T { a }",
    "pick(1, \"s\")" => Int,
    "pick(\"s\", 1)" => Str,
);

test_ty!(
    generic_fn_fn_param,
    "fn apply<T, U>(x: T, f: (T) -> U) -> U { f(x) }",
    "apply(1, |n| n + 1)" => Int,
    "apply(\"s\", |s| 1)" => Int,
    "apply(1, |n| \"s\")" => Str,
);

test_ty!(
    generic_fn_body_can_annotate_params,
    "fn wrap<T>(x: T) -> [T] {
        let y: T = x;
        let xs: [T] = [y];
        xs
    }",
    "wrap(1)" => array!(Int),
);

test_ty!(
    generic_fn_called_inside_generic_fn,
    "fn id<T>(x: T) -> T { x }
    fn twice<T>(x: T) -> T { id(id(x)) }",
    "twice(1)" => Int,
);

// the signature itself stays polymorphic (params survive in the decl's type)
test_ty!(
    generic_fn_signature_has_params,
    "fn id<T>(x: T) -> T { x }",
    "id" => func!((unknown!()) -> unknown!()),
);

// -- generic structs ------------------------------------------------------------

test_ty!(
    generic_struct_fields,
    "struct Pair<A, B> { first: A, second: B }",
    "(Pair { first = 1, second = \"x\" }).first" => Int,
    "(Pair { first = 1, second = \"x\" }).second" => Str,
    "(Pair { first = \"s\", second = 2 }).first" => Str,
);

// tuple structs
test_ty!(
    generic_tuple_struct_ctor,
    "struct Pair2<A, B>(A, B)",
    "Pair2(1, \"x\").0" => Int,
    "Pair2(1, \"x\").1" => Str,
);

// -- generic enums --------------------------------------------------------------

test_ty!(
    generic_enum_variant_ctor,
    "enum Opt<T> { Nope, Yep(T) }",
    "match Opt::Yep(1) { Opt::Yep(v) => v, Opt::Nope => 0 }" => Int,
    "match Opt::Yep(\"s\") { Opt::Yep(v) => v, Opt::Nope => \"\" }" => Str,
);

test_ty!(
    generic_enum_recursive,
    "enum List<T> { E, C { first: T, rest: List<T> } }
    fn head_or<T>(l: List<T>, default: T) -> T {
        match l {
            List::E => default,
            List::C { first, rest } => first,
        }
    }",
    "head_or(List::C { first = 1, rest = List::E }, 0)" => Int,
    "head_or(List::E, \"s\")" => Str,
);

// -- generic impls --------------------------------------------------------------

test_ty!(
    generic_impl_methods,
    "enum List<T> { E, C { first: T, rest: List<T> } }
    impl List {
        fn push(self, v: T) -> List<T> {
            List::C { first = v, rest = self }
        }
        fn head_or(self, default: T) -> T {
            match self {
                List::E => default,
                List::C { first, rest } => first,
            }
        }
    }",
    "List::E.push(1).head_or(0)" => Int,
    "List::E.push(\"s\").head_or(\"\")" => Str,
);

test_ty!(
    generic_method_on_generic_adt,
    "struct Box<T> { v: T }
    impl Box {
        fn get(self) -> T { self.v }
        fn map<U>(self, f: (T) -> U) -> Box<U> { Box { v = f(self.v) } }
    }",
    "(Box { v = 1 }).get()" => Int,
    "(Box { v = 1 }).map(|x| \"s\").get()" => Str,
);

// -- failures -------------------------------------------------------------------

test_fail!(
    generic_struct_wrong_arity,
    "struct Pair<A, B> { first: A, second: B } let p: Pair<int> = Pair { first = 1, second = 2 };",
    "struct Pair<A, B> { first: A, second: B } let p: Pair<int, int, int> = Pair { first = 1, second = 2 };",
);

test_fail!(
    generic_annotation_mismatch,
    "struct Pair<A, B> { first: A, second: B } let p: Pair<int, int> = Pair { first = 1, second = \"x\" };",
);

test_fail!(
    generic_enum_wrong_arity,
    "enum Opt<T> { Nope, Yep(T) } let o: Opt<int, int> = Opt::Nope;",
);

test_fail!(
    generic_enum_inconsistent_element,
    "enum List<T> { E, C { first: T, rest: List<T> } }
    let l = List::C { first = 1, rest = List::C { first = \"s\", rest = List::E } };",
);

test_fail!(
    non_generic_applied,
    "struct Foo { x: int } let f: Foo<int> = Foo { x = 1 };",
);

// generic items reached through a module path instantiate fresh params per use.
test_multi_file!(
    generic_fn_cross_module,
    foo => "module @; pub fn id<T>(x: T) -> T { x }",
    main => "module @; pub fn use_it() -> int { foo::id(1) + foo::id(2) }";
    "main::use_it()" => Int,
);

test_multi_file!(
    generic_enum_cross_module,
    foo => "module @; pub enum List<T> { E, C { first: T, rest: List<T> } }",
    main => "module @; pub fn len(l: foo::List<int>) -> int { match l { foo::List::E => 0, foo::List::C{first, rest} => 1 + len(rest) } }";
    "main::len(foo::List::C{first=1, rest=foo::List::E})" => Int,
);

// a generic param named `A` must not be read as the ampere unit -- params take
// precedence over unit lookup in both annotation resolution and dims.
test_ty!(
    generic_param_shadows_unit,
    "fn tick<A>(x: A) -> A { x } let y = tick(3);",
    "y" => Int,
);

test_ty!(
    generic_param_named_like_unit_in_struct,
    "struct Holder<A> { v: A } let h: Holder<int> = Holder { v = 7 };",
    "h.v" => Int,
);

test_fail!(
    generic_param_shadows_unit_mismatch,
    "fn tick<A>(x: A) -> A { x } let y: str = tick(3);",
);

// -- generic field arithmetic ---------------------------------------------------
// a field read through a generic receiver keeps the receiver's param, so `r.x + r.w`
// is `T + T` -- unifiable, and the result rides the same param.

test_ty!(
    generic_struct_field_arithmetic,
    "struct Rect<T> { x: T, y: T, w: T, h: T }
    fn right<T>(r: Rect<T>) -> T { r.x + r.w }",
    "right(Rect { x = 1.0, y = 2.0, w = 3.0, h = 4.0 })" => Float,
    "right(Rect { x = 1, y = 2, w = 3, h = 4 })" => Int,
);

test_ty!(
    generic_struct_field_relational,
    "struct Rect<T> { x: T, y: T, w: T, h: T }
    fn fits<T>(r: Rect<T>) -> bool { r.w <= r.x }",
    "fits(Rect { x = 1, y = 2, w = 3, h = 4 })" => Bool,
);

// `impl Rect` sees the adt's own params, so `self` methods need no `<T>` of their own
test_ty!(
    generic_struct_impl_method_arithmetic,
    "struct Rect<T> { x: T, y: T, w: T, h: T }
    impl Rect {
        fn right(self) -> T { self.x + self.w }
        fn contains(self, x: T, y: T) -> bool {
            x >= self.x && x <= self.x + self.w && y >= self.y && y <= self.y + self.h
        }
    }
    let r = Rect { x = 1.0, y = 2.0, w = 3.0, h = 4.0 };",
    "r.right()" => Float,
    "r.contains(2.0, 3.0)" => Bool,
);

// distinct params still can't mix (`a + b` where `a: T`, `b: U` is a type error)
test_ty!(
    generic_fn_no_annotate_body_int,
    "fn f(a, b) -> int { a + b }",
    "f(1, 2)" => Int,
);

// an unannotated param pins to whatever its arithmetic demands
test_ty!(
    bare_param_arithmetic_infers,
    "fn f(x) -> int { x + 1 }",
    "f(3)" => Int,
);

// pinning sticks: `x + 1` settled `x` to int, so `f(3.5)` is an error
test_fail!(
    bare_param_pinning_sticks,
    "fn f(x) -> int { x + 1 } let r = f(3.5);",
);

test_ty!(
    bare_param_list_body,
    "fn f(x) -> [int] { [x + 1, x] }",
    "f(3)" => array!(Int),
);

// -- bounded params -------------------------------------------------------------
// r[verify lina.generic.bound]
// `<T: Draw>` lets the body call the pact's methods on a `T`; each use is held to the
// bound once its type settles. `Self` in the pact's signatures reads as `T`, not the bound.

test_ty!(
    bounded_param_method_call,
    "pact Show { fn show(self) -> str; }
     struct Dot { x: int }
     impl Show for Dot { fn show(self) -> str { f\"dot {self.x}\" } }
     fn label<T: Show>(x: T) -> str { x.show() }",
    "label(Dot { x = 1 })" => Str,
);

test_ty!(
    bounded_param_self_return_stays_param,
    "pact Step { fn step(self) -> Self; }
     struct N { v: int }
     impl Step for N { fn step(self) -> N { N { v = self.v + 1 } } }
     fn twice<T: Step>(x: T) -> T { x.step().step() }",
    "twice(N { v = 1 }).v" => Int,
);

test_ty!(
    bounded_param_two_bounds,
    "pact A { fn a(self) -> int; }
     pact B { fn b(self) -> str; }
     struct S { v: int }
     impl A for S { fn a(self) -> int { self.v } }
     impl B for S { fn b(self) -> str { \"s\" } }
     fn both<T: A + B>(x: T) -> str { f\"{x.a()} {x.b()}\" }",
    "both(S { v = 1 })" => Str,
);

test_ty!(
    bounded_adt_param_reaches_impl_methods,
    "pact Show { fn show(self) -> str; }
     struct Dot { x: int }
     impl Show for Dot { fn show(self) -> str { \"dot\" } }
     struct Box<T: Show> { v: T }
     impl Box { fn label(self) -> str { self.v.show() } }",
    "Box { v = Dot { x = 1 } }.label()" => Str,
);

test_ty!(
    bounded_param_passes_through_generic_caller,
    "pact Show { fn show(self) -> str; }
     struct Dot { x: int }
     impl Show for Dot { fn show(self) -> str { \"dot\" } }
     fn label<T: Show>(x: T) -> str { x.show() }
     fn relabel<U: Show>(y: U) -> str { label(y) }",
    "relabel(Dot { x = 1 })" => Str,
);

test_ty!(
    nested_generic_annotation_closes_with_double_caret,
    "struct Box<T> { v: T }
     fn wrap<T>(x: T) -> Box<Box<T>> { Box { v = Box { v = x } } }",
    "wrap(1).v.v" => Int,
);

test_fail!(
    unbounded_param_has_no_members,
    "pact Show { fn show(self) -> str; }
     fn label<T>(x: T) -> str { x.show() }",
);

test_fail!(
    bound_not_satisfied,
    "pact Show { fn show(self) -> str; }
     struct Dot { x: int }
     fn label<T: Show>(x: T) -> str { x.show() }
     let s = label(Dot { x = 1 });",
    "pact Show { fn show(self) -> str; }
     struct Dot { x: int }
     struct Box<T: Show> { v: T }
     let b = Box { v = Dot { x = 1 } };",
    "pact Show { fn show(self) -> str; }
     fn label<T: Show>(x: T) -> str { x.show() }
     let s = label(3);",
);

test_fail!(
    bound_must_name_a_pact,
    "struct Dot { x: int }
     fn label<T: Dot>(x: T) -> str { \"\" }",
);

test_success!(
    bare_adt_in_own_impl_is_self,
    "struct Node<T> { v: T, next: Node<T>? }
     struct LL<T> { head: Node<T>?, tail: Node<T>? }
     impl LL {
         fn new() -> LL {
             LL { head = null, tail = null }
         }
     }
     let l = LL::new();"
);

// `impl LL` on `struct LL<T>` puts `T` in scope -- `-> LL` inside means
// `LL<T>` like `Self`. the bare-adt fill also fires for a self-field
// (`next: Node` = `Node<T>`) but not for an applied head (`Node<T>`).
test_success!(
    bare_adt_self_fill_keeps_applied_heads,
    "struct Node<T> { v: T, next: Node<T>? }
     enum List<T> { E, C { first: T, rest: List<T> } }
     impl List {
         fn push(self, v: T) -> List {
             List::C { first = v, rest = self }
         }
     }
     let l = List::E.push(1);"
);

// outside the impl there are no params to mean: `let x: List` was
// `Adt(List, [])` -- an arity mismatch against `List<?>` that printed as
// `expected List but found List`. now it's the arity error up front.
#[test]
fn bare_generic_annotation_is_an_arity_error() {
    use super::solve_test_utils::*;
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| {
            s.borrow_mut().run(
                "enum List<T> { E, C { first: T, rest: List<T> } }
         let x: List = List::E;",
                "test",
            )
        })
        .unwrap_err()
        .to_string();
    assert!(e.contains("type argument"), "{e}");
}

// a generic adt's `Self` renders with its args when they differ -- two
// `Self`s on one line was the diagnostic that hid the bare-`LL` arity bug.
#[test]
fn identity_display_keeps_args() {
    use super::solve_test_utils::*;
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| {
            s.borrow_mut().run(
                "struct Box<T> { v: T }
         impl Box {
             fn take(self, other: Self) { }
         }
         let b: Box<str> = Box { v = \"s\" };
         b.take(Box { v = 1 });",
                "test",
            )
        })
        .unwrap_err();
    let msg = format!("{e:?}");
    assert!(!msg.contains("expected Self but found Self"), "{msg}");
    assert!(msg.contains("Box<"), "{msg}");
}
