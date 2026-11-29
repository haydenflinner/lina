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
