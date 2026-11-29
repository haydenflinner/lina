// r[verify mimas.enum.variant-type]
// A catch-all after variant arms binds the remaining variant types as a
// union. When every member is a variant of the match enum, that union is
// still a value of the enum itself.
test_success!(
    union_of_same_enum_variants_injects_into_enum,
    "enum Val { Num(float), Bool(bool), Fun }
    fn eval(v: Val) -> Val {
        match v {
            Val::Fun => Val::Num(0.0),
            other => other,
        }
    }"
);

// The same injection accepts an explicitly written union of variants of one
// enum, but no member from another enum may ride along.
test_success!(
    explicit_variant_union_injects_into_enum,
    "enum Val { Num(float), Bool(bool) }
    type ValBits = Val::Num | Val::Bool
    fn widen(x: ValBits) -> Val { x }"
);

test_fail!(
    mixed_variant_union_does_not_inject_into_enum,
    "enum Val { Num(float), Bool(bool) }
    enum Other { A }
    type Mixed = Val::Num | Other::A
    fn widen(x: Mixed) -> Val { x }"
);

// Nested recursive constructors meet their enum type through an impl, where
// the concrete implementer is spelled `Self` inside type arguments. The
// variant-to-enum injection must still bind the constructor's type argument.
test_success!(
    nested_generic_enum_constructors_in_impl_self,
    "enum DragSpec<T> {
        To(T),
        Closest([DragSpec<T>]),
        Floating(DragSpec<T>),
        Snap(DragSpec<T>, float),
    }
    struct Hand { x: int }
    impl Hand {
        fn drag(self) -> DragSpec<Hand> {
            let orders: [DragSpec<Hand>] = [DragSpec::To(self)]
            DragSpec::Snap(DragSpec::Floating(DragSpec::Closest(orders)), 1.0)
        }
    }"
);

// The same nesting outside an impl is the control case: no `Self` appears in
// the array's element type.
test_success!(
    nested_generic_enum_constructors_plain,
    "enum DragSpec<T> {
        To(T),
        Closest([DragSpec<T>]),
        Floating(DragSpec<T>),
        Snap(DragSpec<T>, float),
    }
    struct Hand { x: int }
    fn drag() -> DragSpec<Hand> {
        let orders: [DragSpec<Hand>] = [DragSpec::To(Hand { x = 0 })]
        DragSpec::Snap(DragSpec::Floating(DragSpec::Closest(orders)), 1.0)
    }"
);

// Flow narrowing is part of the value's type. Copying a narrowed variant into
// a new mutable local does not make that local a slot for the whole enum;
// annotating the local is the correct way to widen it.
#[test]
fn narrowed_variant_copy_does_not_accept_whole_enum() {
    use super::solve_test_utils::*;
    let _t = TestResetter;
    let err = TEST_SESSION
        .with(|s| {
            s.borrow_mut().run(
                "enum Ty { V { n: int }, I, B }
                fn apply(s: [(int, Ty)], t: Ty) -> Ty {
                    match t {
                        Ty::V { n } => {
                            let r = t;
                            for p in s { if p.0 == n { r = p.1 } }
                            r
                        }
                        _ => t,
                    }
                }",
                "test",
            )
        })
        .unwrap_err();
    let mismatch = err
        .downcast_ref::<crate::errors::TypeMismatch>()
        .expect("the copy rejects the whole enum as a type mismatch");
    assert_eq!(mismatch.expected, "Ty::V");
    assert_eq!(mismatch.found, "Ty");
}

test_success!(
    annotated_variant_copy_accepts_whole_enum,
    "enum Ty { V { n: int }, I, B }
    fn apply(s: [(int, Ty)], t: Ty) -> Ty {
        match t {
            Ty::V { n } => {
                let r: Ty = t;
                for p in s { if p.0 == n { r = p.1 } }
                r
            }
            _ => t,
        }
    }"
);

// Injection through a generic member binds that member's type argument. If
// `Box<int>` did not pin `T` here, the result slot could bind `T` to `str`
// and this incorrect call would pass. r[verify mimas.union.inject]
test_fail!(
    union_injection_binds_generic_member_before_result,
    "struct Box<T> { v: T }
    fn choose<T>(x: Box<T> | str) -> T { loop {} }
    let y: str = choose(Box { v = 1 });"
);

// ---- Exact-mode invariance ----
//
// Value-injection rules are Inject-mode only. Inside a shared container's
// arguments (list elements, dict values) and other exact positions (tuples,
// fn params/returns) a `T::New` is not a `T`, an `int` is not an `int?`, and
// `null` is not a `T?`: an alias written through the wider name would
// corrupt the invariant the narrower name relies on. r[verify
// mimas.union.invariant]

test_fail!(
    variant_list_does_not_fulfill_enum_list,
    "enum T { New { x: int }, Old { x: int } }
    fn f(xs: [T::New]) -> [T] {
        let ys: [T] = xs;
        ys
    }"
);

test_fail!(
    variant_option_list_does_not_fulfill_enum_option_list,
    "enum T { New { x: int }, Old { x: int } }
    fn f(xs: [T::New?]) -> [T?] {
        let ys: [T?] = xs;
        ys
    }"
);

test_fail!(
    option_list_does_not_fulfill_plain_list,
    "fn f(xs: [int]) -> [int?] {
        let ys: [int?] = xs;
        ys
    }"
);

test_fail!(
    result_list_does_not_fulfill_plain_list,
    "fn f(xs: [int]) -> [int!] {
        let ys: [int!] = xs;
        ys
    }"
);

test_fail!(
    variant_tuple_does_not_fulfill_enum_tuple,
    "enum T { New { x: int }, Old { x: int } }
    fn f(p: (T::New, int)) -> (T, int) {
        let q: (T, int) = p;
        q
    }"
);

test_fail!(
    variant_dict_does_not_fulfill_enum_dict,
    "enum T { New { x: int }, Old { x: int } }
    fn f(d: {str: T::New}) -> {str: T} {
        let e: {str: T} = d;
        e
    }"
);

// `fn(T::New)` fulfilling a `fn(T)` slot was the leak's most dangerous
// shape: the slot can call the value with `T::Old`, which `g` never
// accepted.
test_fail!(
    narrower_fn_does_not_fulfill_wider_fn,
    "enum T { New { x: int }, Old { x: int } }
    fn f(g: (T::New) -> int) -> int {
        let h: (T) -> int = g;
        h(T::Old { x = 0 })
    }"
);

// Returns are covariant instead — a function value is immutable, so a
// narrower return is a safe serve, and `null` returns ride the option
// (this is what `absolve |_| null` into a `T?` slot relies on).
test_success!(
    narrower_fn_return_still_fulfills,
    "enum T { New { x: int }, Old { x: int } }
    fn apply(g: (int) -> T::New, x: int) -> T { g(x) }
    fn f(g: (int) -> T::New) -> (int) -> T { g }"
);

test_success!(
    null_returning_fn_fulfills_option_return,
    "let h: (int) -> int? = |x| null;"
);

// ...but only at the surface: a returned shared list keeps its exact
// element type, or `g` could grow `T::Old`s through the `[T]` alias.
test_fail!(
    fn_returned_list_stays_invariant,
    "enum T { New { x: int }, Old { x: int } }
    fn f(g: (int) -> [T::New]) -> (int) -> [T] { g }"
);

// Controls: the Inject direction is untouched — a variant value still
// fulfills the enum's slot, an option of it still fulfills `T?`, and an
// `[T]` still fulfills an `[T]` slot.
test_success!(
    variant_still_fulfills_enum_slot,
    "enum T { New { x: int }, Old { x: int } }
    fn f(u: T::New) -> T { u }"
);

test_success!(
    variant_option_still_fulfills_enum_option,
    "enum T { New { x: int }, Old { x: int } }
    fn f(u: T::New?) -> T? { u }"
);

test_success!(
    enum_list_still_fulfills_enum_list,
    "enum T { New { x: int }, Old { x: int } }
    fn f(xs: [T]) -> [T] {
        let ys: [T] = xs;
        ys
    }"
);

// ---- the join retries swapped ----
//
// `match`/`if`/literal joins are directional: each later arm must fit the
// accumulator. When that fails the join retries the other direction — the
// accumulator fitting the later arm — before giving up, so the arm order
// `T::New` then `T` joins to `T` just as `T` then `T::New` always did.

test_success!(
    match_joins_variant_arm_before_enum_arm,
    "enum T { New { x: int }, Old { x: int } }
    fn f(t: T, u: T::New) -> T {
        match t {
            T::New => u,
            _ => t,
        }
    }"
);

// (`is` can't produce this shape: `if t is T::New { t } else { t }` narrows
// the else's `t` to `T::Old`, which is the two-variant gap tested below.)
test_success!(
    if_joins_variant_arm_before_enum_else,
    "enum T { New { x: int }, Old { x: int } }
    fn f(t: T, u: T::New, c: bool) -> T {
        if c { u } else { t }
    }"
);

test_success!(
    array_literal_joins_variant_then_enum,
    "enum T { New { x: int }, Old { x: int } }
    fn f(t: T, u: T::New) -> [T] {
        [u, t]
    }"
);

test_success!(
    loop_break_joins_variant_then_enum,
    "enum T { New { x: int }, Old { x: int } }
    fn f(t: T, u: T::New) -> T {
        loop {
            if t is T::New { break u }
            break t
        }
    }"
);

// The same retry closes a member arm before its union: `str` then
// `int | str` joins to `int | str`, where the join used to fail outright.
test_success!(
    if_joins_member_arm_before_union_else,
    "fn f(u: int | str, s: str) -> int | str {
        if s == \"x\" { s } else { u }
    }"
);

// Control: `T` then `T::New` always joined, and a genuinely disjoint pair
// still has no join in either direction.
test_success!(
    match_joins_enum_arm_before_variant_arm,
    "enum T { New { x: int }, Old { x: int } }
    fn f(t: T, u: T::New) -> T {
        match t {
            _ => t,
            T::New => u,
        }
    }"
);

test_fail!(
    match_join_of_disjoint_arms_still_fails,
    "enum T { New { x: int }, Old { x: int } }
    fn f(t: T) -> int {
        match t {
            T::New => 1,
            _ => \"x\",
        }
    }"
);

// Known gap: two arms narrowed to *different* variants still do not join —
// neither fits the other, and the join does not form `T::New | T::Old`
// (which `-> T` would accept through member injection). The swap retry
// only closes the cases where one arm is already a supertype of the other.
test_fail!(
    match_join_of_two_variant_arms_still_fails,
    "enum T { New { x: int }, Old { x: int }, Mid { x: int } }
    fn f(t: T) -> T {
        match t {
            T::New => t,
            T::Old => t,
            _ => t,
        }
    }"
);
