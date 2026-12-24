//! A named variant of an enum as a record type of its own: `E::V` in a
//! parameter, a return type, a field and a list, built where the slot names
//! it, taken into its enum, and matched back out.
use vm::Captured::*;

const ACTIONS: &str = "enum VAction {
       Append { doc: str, bytes: int },
       Publish { doc: str, covered: int },
       Reset,
     }";

// A struct-literal variant in a slot that names the variant is the variant
// record. r[verify lina.variant.construct]
test_vm!(
    variant_record_built_in_a_let_slot,
    format!("{ACTIONS}
     let a: VAction::Append = VAction::Append {{ doc = \"p\", bytes = 3 }};"),
    "a.bytes" => Int(3),
    "a.doc" => str!("p"),
);

// The tail of a function body, a `return` and both branches of an `if` fill
// the return slot. r[verify lina.variant.construct]
test_vm!(
    variant_record_built_in_a_return_slot,
    format!("{ACTIONS}
     fn vmake(doc: str, n: int) -> VAction::Append {{ VAction::Append {{ doc, bytes = n }} }}
     fn vearly(n: int) -> VAction::Append {{
       if n < 0 {{ return VAction::Append {{ doc = \"neg\", bytes = 0 }}; }}
       VAction::Append {{ doc = \"pos\", bytes = n }}
     }}
     fn vpick(big: bool) -> VAction::Append {{
       if big {{ VAction::Append {{ doc = \"big\", bytes = 9 }} }} else {{ VAction::Append {{ doc = \"small\", bytes = 1 }} }}
     }}
     fn varm(k: int) -> VAction::Append {{
       match k {{
         0 => VAction::Append {{ doc = \"zero\", bytes = 0 }},
         _ => VAction::Append {{ doc = \"more\", bytes = k }},
       }}
     }}"),
    "vmake(\"p\", 4).bytes" => Int(4),
    "vearly(-1).doc" => str!("neg"),
    "vearly(2).bytes" => Int(2),
    "vpick(true).bytes" => Int(9),
    "vpick(false).doc" => str!("small"),
    "varm(0).doc" => str!("zero"),
    "varm(5).bytes" => Int(5),
);

// A `T!` return slot takes the record of its `T`, and an optional slot takes
// it too. r[verify lina.variant.construct]
test_vm!(
    variant_record_built_in_result_and_option_slots,
    format!("{ACTIONS}
     fn vchecked(n: int) -> VAction::Append! {{
       if n < 0 {{ raise \"negative\"; }}
       VAction::Append {{ doc = \"ok\", bytes = n }}
     }}
     fn vmaybe(n: int) -> VAction::Append? {{
       if n < 0 {{ return null; }}
       VAction::Append {{ doc = \"some\", bytes = n }}
     }}"),
    "vchecked(2)!.bytes" => Int(2),
    "vmaybe(3)!.bytes" => Int(3),
    "vmaybe(-1) == null" => Bool(true),
);

// Tuple and unit variants fill a return slot the same way.
// r[verify lina.variant.construct]
test_vm!(
    tuple_and_unit_variant_records_in_a_return_slot,
    "enum VNum { N(int), S(str), Zero }
     fn vn(k: int) -> VNum::N { VNum::N(k) }
     fn vzero() -> VNum::Zero { VNum::Zero }
     fn vread(x: VNum::N) -> int { match x { VNum::N(v) => v } }
     fn vname(x: VNum) -> str { match x { VNum::N => \"n\", VNum::S => \"s\", VNum::Zero => \"zero\" } }",
    "vread(vn(7))" => Int(7),
    "vname(vzero())" => str!("zero"),
);

// A list of one variant holds the records, and a literal fills it entry by
// entry. r[verify lina.variant.construct]
test_vm!(
    variant_record_batch,
    format!("{ACTIONS}
     fn vtotal(batch: [VAction::Append]) -> int {{
       let n = 0;
       for a in batch {{ n += a.bytes; }}
       n
     }}
     let vbatch: [VAction::Append] = [
       VAction::Append {{ doc = \"a\", bytes = 1 }},
       VAction::Append {{ doc = \"b\", bytes = 2 }},
     ];"),
    "vtotal(vbatch)" => Int(3),
    "vtotal([VAction::Append { doc = \"c\", bytes = 5 }])" => Int(5),
);

// The record is a value of its enum: it goes where the enum is expected, and
// a type arm takes it back out. r[verify lina.variant.construct]
test_vm!(
    variant_record_injects_and_matches_back,
    format!("{ACTIONS}
     fn vmake(n: int) -> VAction::Append {{ VAction::Append {{ doc = \"p\", bytes = n }} }}
     fn vsize(a: VAction::Append) -> int {{ a.bytes }}
     fn vweigh(x: VAction) -> int {{
       match x {{
         VAction::Append => vsize(x),
         VAction::Publish => x.covered,
         VAction::Reset => 0,
       }}
     }}"),
    "vweigh(vmake(6))" => Int(6),
    "vweigh(VAction::Publish { doc = \"d\", covered = 2 })" => Int(2),
    "vweigh(VAction::Reset)" => Int(0),
);

// A constructor in a slot of the enum is the enum, as before: two arms with
// two variants meet. r[verify lina.variant.construct]
test_vm!(
    enum_slot_keeps_the_enum_type,
    format!("{ACTIONS}
     fn vany(k: int) -> VAction {{
       match k {{
         0 => VAction::Append {{ doc = \"a\", bytes = 1 }},
         1 => VAction::Publish {{ doc = \"p\", covered = 2 }},
         _ => VAction::Reset,
       }}
     }}
     fn vkind(x: VAction) -> int {{ match x {{ VAction::Append => 1, VAction::Publish => 2, VAction::Reset => 3 }} }}"),
    "vkind(vany(0)) + vkind(vany(1)) * 10 + vkind(vany(2)) * 100" => Int(321),
);

// A slot of one variant refuses a constructor of another variant.
// r[verify lina.variant.construct]
test_fail!(
    variant_slot_refuses_another_variant,
    "enum VAction { Append { doc: str, bytes: int }, Publish { doc: str, covered: int }, Reset }
     fn vwrong() -> VAction::Append { VAction::Publish { doc = \"d\", covered = 1 } }"
);

// The enum does not go where one variant is expected.
// r[verify lina.variant.construct]
test_fail!(
    variant_slot_refuses_the_enum,
    "enum VAction { Append { doc: str, bytes: int }, Reset }
     fn vnarrow(x: VAction) -> VAction::Append { x }"
);

// A list of one variant is not a list of the enum: a push through the wide
// name would put another variant in it. r[verify lina.union.invariant]
test_fail!(
    variant_batch_is_not_an_enum_list,
    "enum VAction { Append { doc: str, bytes: int }, Reset }
     fn vwide(xs: [VAction]) -> int { let n = 0; for _x in xs { n += 1; } n }
     fn vuse(batch: [VAction::Append]) -> int { vwide(batch) }"
);

// A match on a value of one variant is whole with that variant's pattern.
// r[verify lina.variant.match]
test_vm!(
    variant_record_match_is_exhaustive_with_its_own_pattern,
    format!("{ACTIONS}
     fn vmake(n: int) -> VAction::Append {{ VAction::Append {{ doc = \"p\", bytes = n }} }}
     fn vshow(a: VAction::Append) -> int {{
       match a {{
         VAction::Append {{ doc, bytes }} => if doc == \"p\" {{ bytes + 100 }} else {{ bytes }},
       }}
     }}"),
    "vshow(vmake(3))" => Int(103),
);

// A struct still needs its own pattern and nothing else.
// r[verify lina.variant.match]
test_vm!(
    struct_match_is_unchanged,
    "struct VPoint { x: int, y: int }
     fn vsum(p: VPoint) -> int { match p { VPoint { x, y } => x + y } }",
    "vsum(VPoint { x = 1, y = 2 })" => Int(3),
);

// A variant record calls the methods of its enum.
// r[verify lina.variant.method]
test_vm!(
    variant_record_calls_enum_methods,
    format!("{ACTIONS}
     impl VAction {{
       fn label(self) -> str {{
         match self {{ VAction::Append => \"append\", VAction::Publish => \"publish\", VAction::Reset => \"reset\" }}
       }}
       fn weight(self, scale: int) -> int {{
         match self {{
           VAction::Append {{ doc, bytes }} => if doc == \"\" {{ 0 }} else {{ bytes * scale }},
           VAction::Publish {{ doc, covered }} => if doc == \"\" {{ 0 }} else {{ covered * scale }},
           VAction::Reset => 0,
         }}
       }}
     }}
     fn vmake(n: int) -> VAction::Append {{ VAction::Append {{ doc = \"p\", bytes = n }} }}"),
    "vmake(2).label()" => str!("append"),
    "vmake(2).weight(5)" => Int(10),
);

// A method that lends `self` could write another variant to the place, so a
// variant record does not reach it. r[verify lina.variant.method]
test_fail!(
    variant_record_does_not_lend_itself_to_an_enum_method,
    "enum VAction { Append { doc: str, bytes: int }, Reset }
     impl VAction { fn clear(inout self) { self = VAction::Reset; } }
     fn vbreak(x: VAction::Append) -> int { let a = x; a.clear(); 1 }"
);

// Two arms that hand back two variant records of one enum meet at the enum,
// as the two branches of an `if` do. r[verify lina.variant.join]
test_vm!(
    variant_records_join_in_match_arms,
    "enum VReply { Done { n: int }, Kept { n: int }, Idle }
     enum VAsk { Do { n: int }, Keep { n: int }, Wait }
     fn vdo(a: VAsk::Do) -> VReply::Done { VReply::Done { n = a.n + 1 } }
     fn vkeep(a: VAsk::Keep) -> VReply::Kept { VReply::Kept { n = a.n } }
     fn vserve(a: VAsk) -> VReply {
       match a {
         VAsk::Do => vdo(a),
         VAsk::Keep => vkeep(a),
         VAsk::Wait => VReply::Idle,
       }
     }
     fn vcode(r: VReply) -> int { match r { VReply::Done { n } => n, VReply::Kept { n } => n * 10, VReply::Idle => -1 } }",
    "vcode(vserve(VAsk::Do { n = 4 }))" => Int(5),
    "vcode(vserve(VAsk::Keep { n = 4 }))" => Int(40),
    "vcode(vserve(VAsk::Wait))" => Int(-1),
);
