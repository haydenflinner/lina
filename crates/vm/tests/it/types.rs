use vm::Captured::*;

test_vm!(
    instance,
    "struct Foo {}",
    "Foo {}" => instance!(Foo {})
);

test_vm!(
    instance_with_fields,
    "struct Foo { a: int, b: int }",
    "Foo { a = 0, b = 1 }" => instance!(Foo { a = Int(0), b = Int(1) })
);

test_vm!(
    get_instance_field,
    "struct Foo { x: int }
    let foo = Foo { x = 42 };",
    "foo.x" => Int(42)
);

test_vm!(
    set_instance_field,
    "struct Foo { x: int }
    let foo = Foo { x = 42 };
    foo.x = 0;",
    "foo.x" => Int(0)
);

test_vm!(
    instance_option_field,
    "struct Foo { a: int }
    let foo: Foo? = null;",
    "foo?.a" => Null,
);

// a tuple-struct constructor is a first-class value -- bind it, then call it
test_vm!(
    tuple_struct_ctor_as_value,
    "struct Wrap(int);
     let make = Wrap;
     let w = make(7);",
    "if let Wrap(x) = w { x } else { -1 }" => Int(7),
);

// `print`/`display`/f-strings render an instance as `Name { field: .. }`, not the bare
// `@id { .. }` the runtime used to fall back to before struct/variant names were threaded
// through to the VM. Field names since 2026-11-27 (mimas.display.one); a positional struct
// shows `Wrap(9)`.
test_vm!(
    instance_display_uses_struct_name,
    "struct Node { next: Node?, prev: Node?, val: int }
     let n = Node { next = null, prev = null, val = 3 };",
    r#"f"{n}""# => str!("Node { next: null, prev: null, val: 3 }"),
);

test_vm!(
    tuple_struct_display_uses_struct_name,
    "struct Wrap(int);
     let w = Wrap(9);",
    r#"f"{w}""# => str!("Wrap(9)"),
);

// enum variant instances display qualified as `Enum::Variant { .. }`
test_vm!(
    enum_variant_display_uses_qualified_name,
    "enum Shape { Circle { radius: int }, Square(int) }",
    r#"f"{Shape::Circle { radius = 5 }}""# => str!("Shape::Circle { radius: 5 }"),
    r#"f"{Shape::Square(4)}""# => str!("Shape::Square(4)"),
);

// a self-referential instance (`a.next = b; b.prev = a;`) used to blow the native stack --
// `render_into` recursed through instance fields with no cycle detection. A revisited
// ancestor now prints a short back-reference named by content (`Node 1 ↺`, the node
// whose first scalar field is 1) instead of descending or failing, so `print`/`display`
// say something useful about a doubly linked list.
test_vm!(
    // r[verify mimas.display.cycle]
    displaying_a_reference_cycle_shows_a_back_reference,
    "struct Node { next: Node?, prev: Node?, val: int }
     let a = Node { next = null, prev = null, val = 1 };
     let b = Node { next = null, prev = a, val = 2 };
     a.next = b;",
    r#"f"{a}""# => str!("Node { next: Node { next: null, prev: Node 1 ↺, val: 2 }, prev: null, val: 1 }"),
);

// `S::default()` -- the implicit memberwise-default ctor every struct carries:
// numbers 0, strs "", bools false, collections empty, options null, nested
// structs defaulted recursively. an `impl` member named `default` shadows it.
test_vm!(
    // r[verify mimas.struct.default]
    default_ctor_all_member_kinds,
    "struct Foo { a: int, f: float, s: str, ok: bool, xs: [int], m: {int}, t: (int, str), maybe: int? }",
    "Foo::default()" => instance!(Foo {
        a = Int(0), f = Float(0.0), s = str!(""), ok = Bool(false),
        xs = array!(), m = dict!({}), t = array!(Int(0), str!("")), maybe = Null,
    }),
);

test_vm!(
    default_ctor_nested_struct,
    "struct In { n: int }
     struct Out { i: In, tag: str }",
    "Out::default()" => instance!(Out { i = instance!(In { n = Int(0) }), tag = str!("") }),
);

test_vm!(
    default_ctor_tuple_struct,
    "struct W(int, str)",
    "W::default()" => instance!(W { x = Int(0), y = str!("") }),
);

test_vm!(
    default_ctor_impl_member_shadows,
    "struct Foo { a: int }
     impl Foo { fn default() -> Foo { Foo { a = 7 } } }",
    "Foo::default().a" => Int(7),
);

// an enum can't pick its own variant; a generic member has no value to default
// to; and the ctor takes no arguments.
test_fail!(default_ctor_enum, "enum E { A, B } let e = E::default();");
test_fail!(
    default_ctor_generic_member,
    "struct P<T> { x: T } let p = P::default();"
);
test_fail!(
    default_ctor_with_args,
    "struct S { a: int } let s = S::default(1);"
);

// r[verify mimas.union.injection]
test_vm!(
    union_members_inject_and_is_tests_runtime_tags,
    "struct UCar { wheels: int }
     struct UTruck { axles: int }
     type UVehicle = UCar | UTruck
     fn uclassify(v: UVehicle) -> int { if v is UCar { 1 } else { 2 } }",
    "uclassify(UTruck { axles = 2 })" => Int(2),
    "uclassify(UCar { wheels = 4 })" => Int(1),
);

// r[verify mimas.union.narrow]
test_vm!(
    union_is_narrows_positive_and_negative_branches,
    "type UShape = int | str
     fn unum(x: UShape) -> int { if x is int { x } else { 0 } }
     fn ustr(x: UShape) -> str { if x is int { \"i\" } else { x } }",
    "unum(3)" => Int(3),
    "ustr(\"ok\")" => str!("ok"),
);

// r[verify mimas.union.difference]
test_vm!(
    union_difference_removes_a_member,
    "struct DCar { wheels: int }
     struct DTruck { axles: int }
     struct DBike { bells: int }
     type DVehicle = DCar | DTruck | DBike
     type DHeavy = DVehicle - DBike
     fn dheavy(x: DHeavy) -> int { if x is DCar { 1 } else { 2 } }",
    "dheavy(DTruck { axles = 2 })" => Int(2),
);

// strict list invariance: `[Car]` is not `[Car | Truck]` merely because Car
// is a member. r[verify mimas.union.list-invariant]
test_fail!(
    union_list_invariance,
    "struct LCar { wheels: int }
     struct LTruck { axles: int }
     type LVehicle = LCar | LTruck
     fn ltakes(vs: [LVehicle]) -> int { 1 }
     ltakes([LCar { wheels = 4 }])"
);

// two sequence types share one runtime tag, so they cannot both be union
// members. r[verify mimas.union.disjoint]
test_fail!(
    union_rejects_overlapping_sequence_tags,
    "type BadUnion = [int] | (int, int)"
);

// r[verify mimas.union.alias-generic]
test_vm!(
    generic_alias_expands_and_null_normalizes_to_option,
    "struct GCar { wheels: int }
     type GMaybeCars<T> = [T] | null
     fn gcount(x: GMaybeCars<GCar>) -> int { if x == null { 0 } else { 1 } }",
    "gcount(null)" => Int(0),
);
