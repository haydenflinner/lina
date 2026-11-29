use super::solve_test_utils::*;
use crate::components::Ty::*;

test_ty!(
    explicate,
    "let a: int? = null;
     let b: bool? = false;",
    "a" => option!(Int),
    "b" => option!(Bool),
);
test_ty!(
    option_array,
    "let a: [int]? = null;",
    "a" => option!(array!(Int)),
);
test_ty!(
    option_dict,
    "let a: {int}? = null;",
    "a" => option!(dictionary!(Int)),
);
test_ty!(
    array_of_optional,
    "let a: [int?] = [0, null, 1];",
    "a" => array!(option!(Int)),
);
test_ty!(
    dict_of_optional,
    "let a: {int?} = { x : 0, y : null };",
    "a" => dictionary!(option!(Int)),
);
test_ty!(
    coerce_from_if,
    "if true { 0 } else { null }" => option!(Int)
);
// an else arm that fails to *solve* must surface its error -- the
// option-coercion retry used to re-query the half-solved node, get a
// memoized Ok, and swallow it, leaving unresolved idents that panicked
// the emitter (fuzz: `x.year year < y.year` parses `year < y.year{...}`
// as the if's unbraced body).
test_fail!(
    else_arm_solve_error_not_swallowed,
    "struct S { year: int }
     fn f(first: S) -> S? {
         if true {
             null
         } else {
             let s: S? = null;
             if s!.year year < first.year { s } else { first }
         }
     }"
);
test_ty!(
    coerce_from_loop,
    "loop { break 0; break null; }" => option!(Int)
);
test_ty!(
    flattening,
    "let a = if true { 0 } else { null };
    let b = if true { a } else { null };
    let c = if true { b } else { null };",
    "c" => option!(Int)
);
test_ty!(unwrap, "let a: int? = 0;", "a!" => Int);

// A trailing `?` after a call or square access is `mimas.propagate`: inside a
// `T?` function it is the option's value, and the function returns null early.
test_ty!(
    postfix_hook_after_square,
    "let a: [int?] = [1, null, 3];
     fn second() -> int? { let v = a[1]?; v }",
    "second()" => option!(Int),
);
test_ty!(
    postfix_hook_after_call,
    "fn maybe() -> int? { 5 }
     fn plus() -> int? { maybe()? + 1 }",
    "plus()" => option!(Int),
);
test_ty!(
    unwrap_through_dot,
    "struct Foo { x: int }
     let foo: Foo? = Foo { x = 0 };",
    "foo!.x" => Int,
);

test_ty!(
    t_against_option,
    "let a: int = 0;
     let b: int? = a;",
    "b" => option!(Int)
);
test_fail!(unwrap_non_option, "let a = 0; let b = a!;");
test_fail!(
    option_against_t,
    "let a: int? = null;
     let b: int = a;"
);
test_fail!(
    coalesce_mismatched_types,
    "let a: int? = null; let b = a ?? \"default\";"
);

test_fail!(
    null_is_permanent,
    "let a = null;
    if true {
        a = 1;
    } else {
        a = null;
    };"
);

test_fail!(
    option_ordering_error,
    "let a: int = 0;
    let b: int? = null;
    let c = a > b;"
);

test_fail!(
    option_ordering_error_reversed,
    "let a: int = 0;
    let b: int? = null;
    let c = b > a;"
);

test_ty!(
    match_option_null_and_bind_exhaustive,
    "let x: int? = 0;",
    "match x { null => 0, n? => n }" => Int,
);

test_ty!(
    match_option_null_and_wildcard_exhaustive,
    "let x: int? = 0;",
    "match x { null => 0, _ => 1 }" => Int,
);

test_ty!(
    match_option_with_panic_terminator,
    "let x: int? = 0;",
    "match x { n? => n, ! }" => Int,
);

test_fail!(
    match_option_only_bind_non_exhaustive,
    "let x: int? = 0; let y = match x { n? => n };"
);

test_fail!(
    match_option_only_null_non_exhaustive,
    "let x: int? = 0; let y = match x { null => 0 };"
);

test_fail!(coalesce_assign_on_non_option, "let a = 0; a ??= 1;");

// `x == null` where x can never hold null names the missing `?` on the
// declaration rather than reporting a bare mismatch on the `null`.
#[test]
fn never_null_eq_message() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| {
            s.borrow_mut().run(
                "struct N { v: int }\nlet n = N { v = 0 };\nlet c = n == null;",
                "test",
            )
        })
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("`N` can never be `null`"), "{rendered}");
    assert!(rendered.contains("always `false`"), "{rendered}");
    assert!(rendered.contains("`N?`"), "{rendered}");
}

#[test]
fn never_null_ne_message() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| s.borrow_mut().run("let x = 3;\nlet c = x != null;", "test"))
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("`int` can never be `null`"), "{rendered}");
    assert!(rendered.contains("always `true`"), "{rendered}");
}

#[test]
fn never_null_eq_reversed() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| s.borrow_mut().run("let x = 3;\nlet c = null == x;", "test"))
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("`int` can never be `null`"), "{rendered}");
}

// the field-declaration case: `self.head == null` where head was
// declared `Node` instead of `Node?`.
test_fail!(
    never_null_eq_method_field,
    "struct L { head: int }
     impl L {
         fn is_empty(self) -> bool { self.head == null }
     }"
);

// `null` in a non-compare position gets the same `?` advice through
// the general unification error.
#[test]
fn null_mismatch_let_message() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| s.borrow_mut().run("let a: int = null;", "test"))
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("`int` is never `null`"), "{rendered}");
    assert!(rendered.contains("`int?`"), "{rendered}");
}

test_fail!(null_mismatch_argument, "fn f(a: int) {} f(null);");

// controls: options still compare to `null`, and `null == null` is fine.
test_success!(null_eq_option_ok, "let a: int? = null; let c = a == null;");
test_success!(null_eq_null_ok, "let c = null == null;");

// An `int?` must not fulfill a `null` slot: `null` is meant to be an
// unboxable singleton, and a smuggled tagged value would break that
// representation. The `(Option, Null)` unify arm that let it through is
// gone — only the `null` literal (type `null`) fulfills `null` now.
test_fail!(
    option_does_not_fulfill_null_slot,
    "let o: int? = 1;
     let x: null = o;"
);

// The literal pattern `null` still matches an option scrutinee — the
// pattern's type fulfills the scrutinee (`null <= int?`), the direction
// the check always meant; it no longer needs `opt <= null`.
test_success!(
    null_literal_pattern_still_matches_option,
    "let o: int? = 1;
     let x = match o { null => 0, n? => n };"
);

// `if c { null } else { o }` used to join to `null` through the removed
// arm (which then tripped `BareNullBinding` on a `let`). The join now
// retries swapped and lands on `int?`.
test_success!(
    null_arm_joins_option_else,
    "fn f(c: bool, o: int?) -> int? {
        if c { null } else { o }
    }"
);

// a tuple literal in a tuple-typed slot injects each member at its own
// position — the same per-element rule a list literal gets in a list
// slot. `return (null, null)` into `(Node?, int?)` takes each `null`
// into its `?` (mimas.union.invariant's literal clause).
test_success!(
    tuple_literal_injects_each_member,
    "enum T { New { x: int }, Old { x: int } }
     fn f(c: bool) -> (T?, int?) {
        if c { return (T::New { x = 1 }, null); }
        (null, 2)
     }"
);

// a *named* `(null, null)` still does not fit `(int?, int?)` — the
// tuple type's members are an exact position, so the literal-only
// injection above does not apply through a binding.
test_fail!(
    named_tuple_does_not_inject_members,
    "let t = (null, null);
     let u: (int?, int?) = t;"
);

// and a list literal takes each entry into the slot's element type —
// `[u]` of `u: T::New` fills `[T]` (mimas.union.invariant's literal
// clause), even though a *named* `[T::New]` must not fit `[T]`.
test_success!(
    list_literal_injects_each_entry,
    "enum T { New { x: int }, Old { x: int } }
     fn f(u: T::New) -> [T] {
        let a: [T] = [u];
        a
     }"
);
test_fail!(
    named_list_does_not_inject_entries,
    "enum T { New { x: int }, Old { x: int } }
     fn f(u: T::New) -> [T] {
        let xs = [u];
        let a: [T] = xs;
        a
     }"
);

// a `.member` on a `T?` names the unwrap spellings, not "has no fields"
// r[verify mimas.option.access]
#[test]
fn option_member_access_names_the_unwrap() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| {
            s.borrow_mut().run(
                "fn find_all(xs: [str]) -> [[str]]? { [] }\nlet m = find_all([\"a\"]).flatten();",
                "test",
            )
        })
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("this is an option"), "{rendered}");
    assert!(rendered.contains("unwrap it with `!` or `?`"), "{rendered}");
}

// a `T?` where a settled type is wanted names the unwrap spellings
#[test]
fn option_used_as_settled_names_the_unwrap() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| {
            s.borrow_mut()
                .run("let d = { a : 1 };\nlet x: int = d[\"a\"];", "test")
        })
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("this is an option"), "{rendered}");
    assert!(rendered.contains("unwrap it with `!` or `?`"), "{rendered}");
}

// an operator on a `T?` (a bare arm binding after `null`) names the unwrap
// and the `x?` arm, not "cannot use `+` with types `int?` and `int`"
// r[verify mimas.option.operand]
#[test]
fn option_operand_names_the_unwrap_and_the_arm() {
    let _t = TestResetter;
    let e = TEST_SESSION
        .with(|s| {
            s.borrow_mut().run(
                "fn bump(o: int?) -> int {\n    match o {\n        null => 0,\n        i => i + 1,\n    }\n}",
                "test",
            )
        })
        .unwrap_err();
    let rendered = format!("{e:?}");
    assert!(rendered.contains("this is an option (int?)"), "{rendered}");
    assert!(rendered.contains("`x? =>`"), "{rendered}");
}

// control: the `i?` arm binds the value inside, so the same body checks.
test_success!(
    option_operand_after_some_arm_ok,
    "fn bump(o: int?) -> int {\n    match o {\n        null => 0,\n        i? => i + 1,\n    }\n}"
);

// controls: `?` access still unwraps, and option-to-option binds fine.
test_success!(
    option_member_after_unwrap_ok,
    "let d = { a : [1] };\nlet x = d[\"a\"]?[0];"
);
test_success!(option_into_option_ok, "let a: int? = 1; let b: int? = a;");
