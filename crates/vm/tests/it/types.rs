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

// r[verify mimas.union.inject]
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
// is a member — a *named* `[LCar]` must not serve a `[LVehicle]` slot, or a
// push through the wide name lands a `LTruck` in the narrow one's storage.
// r[verify mimas.union.invariant]
test_fail!(
    union_list_invariance,
    "struct LCar { wheels: int }
     struct LTruck { axles: int }
     type LVehicle = LCar | LTruck
     fn ltakes(vs: [LVehicle]) -> int { 1 }
     let xs: [LCar] = [LCar { wheels = 4 }];
     ltakes(xs)"
);

// …but a list *literal* still takes each entry into the union — the literal
// is freshly made in the slot, so per-entry injection is safe.
// r[verify mimas.union.invariant]
test_vm!(
    union_list_literal_injects_per_entry,
    "struct LCar { wheels: int }
     struct LTruck { axles: int }
     type LVehicle = LCar | LTruck
     fn ltakes(vs: [LVehicle]) -> int { 1 }",
    "ltakes([LCar { wheels = 4 }, LTruck { axles = 2 }])" => Int(1),
);

// two sequence types share one runtime tag, so they cannot both be union
// members. r[verify mimas.union.disjoint]
test_fail!(
    union_rejects_overlapping_sequence_tags,
    "type BadUnion = [int] | (int, int)"
);

// r[verify mimas.union.alias.generic]
test_vm!(
    generic_alias_expands_and_null_normalizes_to_option,
    "struct GCar { wheels: int }
     type GMaybeCars<T> = [T] | null
     fn gcount(x: GMaybeCars<GCar>) -> int { if x == null { 0 } else { 1 } }",
    "gcount(null)" => Int(0),
);

// Type arms narrow the scrutinee inside their own arm, and the named members
// together exhaust the union. r[verify mimas.union.match]
test_vm!(
    union_match_type_arms_narrow_and_exhaust,
    "struct MACar { wheels: int }
     struct MATruck { axles: int }
     type MAVehicle = MACar | MATruck
     fn mawheels(v: MAVehicle) -> int {
       match v {
         MACar => v.wheels,
         MATruck => v.axles,
       }
     }",
    "mawheels(MACar { wheels = 4 })" => Int(4),
    "mawheels(MATruck { axles = 2 })" => Int(2),
);

// A plain binding after a type arm binds the union difference that remains.
// r[verify mimas.union.match]
test_vm!(
    union_match_binder_after_type_arm_gets_difference,
    "struct MBCar { wheels: int }
     struct MBTruck { axles: int }
     struct MBBike { bells: int }
     type MBVehicle = MBCar | MBTruck | MBBike
     type MBHeavy = MBVehicle - MBBike
     fn mbheavy(h: MBHeavy) -> int { if h is MBCar { 10 } else { 20 } }
     fn mbrest(v: MBVehicle) -> int {
       match v {
         MBBike => 0,
         rest => mbheavy(rest),
       }
     }",
    "mbrest(MBBike { bells = 1 })" => Int(0),
    "mbrest(MBCar { wheels = 4 })" => Int(10),
    "mbrest(MBTruck { axles = 2 })" => Int(20),
);

// A named-member match with no catch-all must cover every union member.
// r[verify mimas.union.exhaustive]
test_fail!(
    union_match_reports_missing_member,
    "struct MCCar { wheels: int }
     struct MCTruck { axles: int }
     struct MCBike { bells: int }
     type MCVehicle = MCCar | MCTruck | MCBike
     fn mcmissing(v: MCVehicle) -> int {
       match v {
         MCCar => 1,
         MCTruck => 2,
       }
     }"
);

// A type arm outside the scrutinee union is a type error, not an unreachable
// runtime branch. r[verify mimas.union.match]
test_fail!(
    union_match_rejects_unrelated_type_arm,
    "struct MDCar { wheels: int }
     struct MDTruck { axles: int }
     struct MDBike { bells: int }
     type MDVehicle = MDCar | MDTruck
     fn mdimpossible(v: MDVehicle) -> int {
       match v {
         MDBike => 0,
         MDCar => 1,
         MDTruck => 2,
       }
     }"
);

// Struct patterns test their type before reading fields on a union.
// r[verify mimas.union.match]
test_vm!(
    union_match_struct_patterns_test_then_bind_fields,
    "struct MSCar { wheels: int }
     struct MSTruck { axles: int }
     type MSVehicle = MSCar | MSTruck
     fn msread(v: MSVehicle) -> int {
       match v {
         MSCar { wheels } => wheels,
         MSTruck { axles } => axles,
       }
     }",
    "msread(MSCar { wheels = 4 })" => Int(4),
    "msread(MSTruck { axles = 2 })" => Int(2),
);

// `T | null` is an option outside the match, while its member arms still
// narrow the non-null value inside the arm. r[verify mimas.union.match]
test_vm!(
    union_option_match_takes_null_and_member_arms,
    "struct MOCar { wheels: int }
     struct MOTruck { axles: int }
     type MOVehicle = MOCar | MOTruck | null
     fn moread(v: MOVehicle) -> int {
       match v {
         null => 0,
         MOCar => v.wheels,
         MOTruck => v.axles,
       }
     }",
    "moread(null)" => Int(0),
    "moread(MOCar { wheels = 4 })" => Int(4),
    "moread(MOTruck { axles = 2 })" => Int(2),
);

// Enum variants are union members and variant arms exhaust them.
// r[verify mimas.union.exhaustive]
test_vm!(
    union_of_enum_variants_matches_variant_arms,
    "enum MEKind { MEA(int), MEB(int) }
     type MEOne = MEKind::MEA | MEKind::MEB
     fn mevalue(v: MEOne) -> int {
       match v {
         MEKind::MEA(n) => n,
         MEKind::MEB(n) => n + 10,
       }
     }",
    "mevalue(MEKind::MEA(2))" => Int(2),
    "mevalue(MEKind::MEB(2))" => Int(12),
);

// A literal arm is a probe on its primitive member, not a type error on the
// whole union. r[verify mimas.union.match]
test_vm!(
    union_match_literal_arms_probe_primitive_members,
    "type MLVal = int | str
     fn mlread(v: MLVal) -> int {
       match v {
         0 => 10,
         1 => 11,
         _ => 12,
       }
     }",
    "mlread(0)" => Int(10),
    "mlread(1)" => Int(11),
    "mlread(\"x\")" => Int(12),
);

// When the proven branch returns, the rest of the block sees the negative
// narrow. r[verify mimas.union.narrow.exit]
test_vm!(
    union_early_return_narrows_rest_of_block,
    "type MXVal = int | str
     fn mxread(x: MXVal) -> int {
       if x is str { return 0 }
       x
     }",
    "mxread(7)" => Int(7),
    "mxread(\"x\")" => Int(0),
);

// Rebinding the narrowed name inside the proven region would make later
// narrowed reads unsound. r[verify mimas.union.narrow.stable]
test_fail!(
    union_narrowed_binding_cannot_be_reassigned,
    "type MAVal = int | str
     fn mutatenarrow(x: MAVal) -> int {
       if x is int { x = 4; }
       0
     }"
);

// An exiting branch narrows the continuation to the other side of the
// test even when the test had an `else`. r[verify mimas.union.narrow.exit]
test_vm!(
    union_if_else_exit_narrows_after_join,
    "type JVal = int | str
     fn wantsstr(s: str) -> int { 1 }
     fn negflow(x: JVal) -> int {
       if x is str { return 0 } else { 10 }
       x
     }
     fn posflow(x: JVal) -> int {
       if x is int { return 0 } else { 10 }
       wantsstr(x)
     }",
    "negflow(7)" => Int(7),
    "negflow(\"x\")" => Int(0),
    "posflow(7)" => Int(0),
    "posflow(\"x\")" => Int(1),
);

// Equality with null narrows a stable option binding in both directions.
// r[verify mimas.union.narrow.null]
test_vm!(
    union_null_equality_narrows_option,
    "fn nonnull(x: int?) -> int { if x != null { x + 1 } else { 0 } }
     fn afterreturn(x: int?) -> int {
       if x == null { return 0 }
       x + 1
     }",
    "nonnull(4)" => Int(5),
    "nonnull(null)" => Int(0),
    "afterreturn(4)" => Int(5),
    "afterreturn(null)" => Int(0),
);

// `#A | #B` is a closed atom set. Literals in that slot carry their one
// atom's type, and atom arms exhaust the set. r[verify mimas.union.atoms]
test_vm!(
    union_atom_set_injects_matches_and_narrows,
    "type AInCall = #In | #Call
     fn aclass(x: AInCall) -> int {
       match x {
         #In => 1,
         #Call => 2,
       }
     }
     fn anarrow(x: AInCall) -> int { if x is #In { 1 } else { 2 } }",
    "aclass(#In)" => Int(1),
    "aclass(#Call)" => Int(2),
    "anarrow(#Call)" => Int(2),
);

// An atom outside a closed set is not a member merely because every atom
// shares the open `atom` enum at runtime. r[verify mimas.union.atoms]
test_fail!(
    union_atom_set_rejects_atom_outside_set,
    "type AInCall2 = #In | #Call
     fn aclass2(x: AInCall2) -> int { if x is #In { 1 } else { 2 } }
     aclass2(#None)"
);

// A common field reads through each member's own slot; the layouts chosen
// here put `x` in different positions. r[verify mimas.union.field]
test_vm!(
    union_common_field_reads_each_member_slot,
    "struct FCar { wheels: int, x: int }
     struct FTruck { x: int, axles: int }
     type FVehicle = FCar | FTruck
     fn fx(v: FVehicle) -> int { v.x }",
    "fx(FCar { wheels = 4, x = 10 })" => Int(10),
    "fx(FTruck { x = 20, axles = 2 })" => Int(20),
);

// The same common-field rule reaches struct enum variants once narrowing or
// injection has put their layouts in the union. r[verify mimas.union.field]
test_vm!(
    union_common_field_reads_variant_layouts,
    "enum VImg { VRect { x: int, w: int }, VEllipse { x: int, h: int }, VCam }
     type VHolder = VImg::VRect | VImg::VEllipse
     fn vx(h: VHolder) -> int { h.x }
     fn vroute(img: VImg) -> int {
       match img {
         VImg::VRect { x, .. } => vx(img),
         VImg::VEllipse { x, .. } => vx(img),
         VImg::VCam => 0,
       }
     }",
    "vroute(VImg::VRect { x = 3, w = 4 })" => Int(3),
    "vroute(VImg::VEllipse { x = 5, h = 6 })" => Int(5),
);

// A common-field write stores through the member layout the value actually
// carries. r[verify mimas.union.field]
test_vm!(
    union_common_field_writes_each_member_slot,
    "struct WCar { wheels: int, x: int }
     struct WTruck { x: int, axles: int }
     type WVehicle = WCar | WTruck
     fn wset(v: WVehicle) -> int { v.x = 7; v.x }",
    "wset(WCar { wheels = 4, x = 10 })" => Int(7),
    "wset(WTruck { x = 20, axles = 2 })" => Int(7),
);

// r[verify mimas.union.method]
test_vm!(
    union_common_pact_method_dispatches_each_member,
    "pact Label { fn label(self) -> str; }
     struct A { tag: str }
     struct B { n: int }
     impl Label for A { fn label(self) -> str { self.tag } }
     impl Label for B { fn label(self) -> str { f\"b{self.n}\" } }
     type U = A | B
     fn label_of(u: U) -> str { u.label() }",
    "label_of(A { tag = \"aye\" })" => str!("aye"),
    "label_of(B { n = 7 })" => str!("b7")
);

// r[verify mimas.union.method]
test_vm!(
    union_variant_members_dispatch_through_enum_pact_impl,
    "pact Tag { fn tag(self) -> str; }
     enum E { X, Y, Z }
     impl Tag for E {
         fn tag(self) -> str {
             match self { E::X => \"x\", E::Y => \"y\", E::Z => \"z\" }
         }
     }
     type U = E::X | E::Y
     fn tag_of(u: U) -> str { u.tag() }",
    "tag_of(E::X)" => str!("x"),
    "tag_of(E::Y)" => str!("y")
);

// r[verify mimas.union.method]
test_fail!(
    union_method_requires_a_common_pact,
    "pact Label { fn label(self) -> str; }
     struct A; struct B;
     impl Label for A { fn label(self) -> str { \"a\" } }
     type U = A | B
     fn f(u: U) -> str { u.label() }"
);

// r[verify mimas.union.method]
test_vm!(
    union_whose_members_implement_a_pact_fits_the_pact,
    "pact Label { fn label(self) -> str; }
     struct PA; struct PB;
     impl Label for PA { fn label(self) -> str { \"pa\" } }
     impl Label for PB { fn label(self) -> str { \"pb\" } }
     type PU = PA | PB
     fn announce(x: Label) -> str { x.label() }
     fn forward(u: PU) -> str { announce(u) }",
    "forward(PA)" => str!("pa"),
    "forward(PB)" => str!("pb")
);

// r[verify mimas.union.method]
test_vm!(
    union_inherent_method_dispatches_each_member,
    "struct IA { x: int }
     struct IB { x: int }
     impl IA { fn plus(self, n: int) -> int { self.x + n } }
     impl IB { fn plus(self, n: int) -> int { self.x + 2 * n } }
     type IU = IA | IB
     fn plus_three(u: IU) -> int { u.plus(3) }",
    "plus_three(IA { x = 4 })" => Int(7),
    "plus_three(IB { x = 4 })" => Int(10)
);

// r[verify mimas.union.method]
test_vm!(
    union_inherent_method_on_enum_parent_calls_the_shared_impl,
    "enum IE { IX, IY }
     impl IE {
         fn name(self) -> str {
             match self { IE::IX => \"x\", IE::IY => \"y\" }
         }
     }
     type IEU = IE::IX | IE::IY
     fn use_enum(u: IEU) -> str { u.name() }",
    "use_enum(IE::IX)" => str!("x"),
    "use_enum(IE::IY)" => str!("y")
);

// r[verify mimas.union.method]
test_fail!(
    union_inherent_method_requires_one_signature,
    "struct MA; struct MB;
     impl MA { fn value(self) -> int { 1 } }
     impl MB { fn value(self, scale: int) -> int { scale } }
     type MU = MA | MB
     fn f(u: MU) -> int { u.value() }"
);

// r[verify mimas.union.method]
test_fail!(
    union_with_a_member_outside_the_pact_does_not_fit_the_pact,
    "pact PL { fn label(self) -> str; }
     struct PI; struct PJ;
     impl PL for PI { fn label(self) -> str { \"pi\" } }
     type PU = PI | PJ
     fn announce(x: PL) -> str { x.label() }
     fn forward(u: PU) -> str { announce(u) }"
);

// `&&` carries the left test's proven truth into the right operand and
// into the branch. r[verify mimas.union.narrow]
test_vm!(
    union_null_and_narrows_right_operand,
    "fn andread(x: int?) -> int {
       if x != null && x > 0 { x } else { 0 }
     }
     fn orread(x: int?) -> int {
       if x == null || x < 0 { 0 } else { x }
     }",
    "andread(3)" => Int(3),
    "andread(null)" => Int(0),
    "orread(-2)" => Int(0),
    "orread(4)" => Int(4),
);

// An `||` whose proven branch exits leaves both tests false, so the
// remaining union is the difference of both. r[verify mimas.union.narrow]
test_vm!(
    union_or_exit_narrows_both_false,
    "type LNVal = int | str | bool
     fn lnread(x: LNVal) -> bool {
       if x is int || x is str { return false }
       x
     }",
    "lnread(true)" => Bool(true),
    "lnread(3)" => Bool(false),
    "lnread(\"x\")" => Bool(false),
);

// Negation swaps the narrowing branches of a type test.
// r[verify mimas.union.narrow]
test_vm!(
    union_not_is_swaps_narrowing,
    "type NTVal = int | str
     fn ntread(x: NTVal) -> int {
       if !(x is int) { return 0 }
       x
     }",
    "ntread(4)" => Int(4),
    "ntread(\"x\")" => Int(0),
);

// An operator whose pact every member implements dispatches to the runtime
// member. r[verify mimas.union.method]
test_vm!(
    union_operator_dispatches_shared_pact,
    "pact Scalable { fn mul(self, n: int) -> int; }
     struct OA { x: int }
     struct OB { x: int }
     impl Scalable for OA { fn mul(self, n: int) -> int { self.x * n + 1 } }
     impl Scalable for OB { fn mul(self, n: int) -> int { self.x * n + 2 } }
     type OU = OA | OB
     fn scale(u: OU, n: int) -> int { u * n }",
    "scale(OA { x = 3 }, 4)" => Int(13),
    "scale(OB { x = 3 }, 4)" => Int(14),
);

// A unary operator uses the same shared-pact dispatch.
// r[verify mimas.union.method]
test_vm!(
    union_unary_operator_dispatches_shared_pact,
    "pact Negable { fn neg(self) -> int; }
     struct NA { x: int }
     struct NB { x: int }
     impl Negable for NA { fn neg(self) -> int { 0 - self.x } }
     impl Negable for NB { fn neg(self) -> int { 0 - (self.x * 2) } }
     type NU = NA | NB
     fn negate(u: NU) -> int { -u }",
    "negate(NA { x = 3 })" => Int(-3),
    "negate(NB { x = 3 })" => Int(-6),
);

// A `Self` operand would let different runtime members meet inside one
// member's implementation, so the union operator does not apply.
// r[verify mimas.union.method]
test_fail!(
    union_operator_rejects_a_self_typed_operand,
    "pact AddSelf { fn add(self, rhs: Self) -> int; }
     struct SA { x: int }
     struct SB { x: int }
     impl AddSelf for SA { fn add(self, rhs: SA) -> int { self.x + rhs.x } }
     impl AddSelf for SB { fn add(self, rhs: SB) -> int { self.x + rhs.x } }
     type SU = SA | SB
     fn add(u: SU, v: SU) -> int { u + v }"
);
