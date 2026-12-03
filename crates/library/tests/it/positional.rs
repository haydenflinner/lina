// A struct without naming each field (`mimas.struct.positional`): its name
// called like a function, `V(0, -1)`, or a tuple where the struct is
// expected, `[(0, -1), (1, 1)]`. Fields fill in declaration order; a named
// argument (`V(y = 5, x = 2)`) fills its field by name.

const DECLS: &str = "struct V { x: float, y: float }
     struct Piece { cells: [V] }
     fn f(v: V) -> float { v.x + v.y }";

// r[verify mimas.struct.positional]
test_run!(
    a_struct_name_calls_like_a_function,
    DECLS,
    "V(0, -1).y" => "-1.0",
    "V(y = 5, x = 2).x" => "2.0",
    "Piece([V(0, -1), V(1, 1)]).cells[1].x" => "1.0",
);

// r[verify mimas.struct.positional]
test_run!(
    a_tuple_fills_a_struct_slot,
    DECLS,
    "{ let p: V = (5, 6); p.x }" => "5.0",
    "f((1, 2))" => "3.0",
    "Piece { cells: [(0, -1), (0, 0), (1, 1)] }.cells[2].x" => "1.0",
    // with nothing expecting a struct, a tuple stays a tuple
    "{ let t = (1, 2); t.0 }" => "1",
);

// r[verify mimas.struct.positional] r[verify mimas.record.const]
test_run!(
    positional_structs_fold_in_consts,
    "struct V { x: float, y: float }
     struct Piece { cells: [V] }
     const L = Piece { cells: [(0, -1), (0, 0), (0, 1), (1, 1)] }
     const M = Piece([V(2, 3)])
     const O: V = (7, 8);",
    "L.cells[3].x" => "1.0",
    "M.cells[0].y" => "3.0",
    "O.y" => "8.0",
);

// r[verify mimas.struct.positional]
test_fail!(
    positional_mistakes_are_compile_errors,
    "struct V { x: float, y: float } let v = V(1, 2, 3);",
    "struct V { x: float, y: float } let v = V(1);",
    "struct V { x: float, y: float } let v = V(z = 1, x = 2);",
    "struct V { x: float, y: float } let v: V = (1, 2, 3);",
);

// A variant with named fields calls the same way (`mimas.enum.positional`):
// `V::Num(3.5)` is the literal `V::Num { n = 3.5 }`, defaults included.
const VDECLS: &str = "enum V { Num { n: float }, Err { e: str }, Pair { a: int, b: int = 9 } }
     fn num(v: V) -> float { match v { V::Num { n } => n, _ => -1.0 } }
     fn pair(v: V) -> int { match v { V::Pair { a, b } => a * 10 + b, _ => -1 } }
     fn err(v: V) -> str { match v { V::Err { e } => e, _ => \"\" } }";

// r[verify mimas.enum.positional]
test_run!(
    a_variant_name_calls_like_a_function,
    VDECLS,
    "num(V::Num(3.5))" => "3.5",
    "err(V::Err(\"bad\"))" => "\"bad\"",
    "pair(V::Pair(1, 2))" => "12",
    "pair(V::Pair(b = 2, a = 1))" => "12",
    "pair(V::Pair(1))" => "19",
    "V::Num(2.0) == V::Num { n = 2.0 }" => "true",
    "[V::Num(1.0), V::Num(2.0)].map(num).sum()" => "3.0",
);

// r[verify mimas.enum.positional]
test_fail!(
    variant_call_mistakes_are_compile_errors,
    "enum V { Num { n: float } } let v = V::Num(1.0, 2.0);",
    "enum V { Pair { a: int, b: int } } let v = V::Pair(1);",
    "enum V { Num { n: float } } let v = V::Num(\"x\");",
    "enum V { Num { n: float } } let v = V::Num(z = 1.0);",
);

// r[verify mimas.enum.positional]
test_run!(
    variant_calls_fold_in_consts,
    "enum V { Num { n: float }, Pair { a: int, b: int = 9 } }
     fn num(v: V) -> float { match v { V::Num { n } => n, _ => -1.0 } }
     const Z = V::Num(0.5)
     const L = [V::Num(1.0), V::Pair(1)];",
    "num(Z)" => "0.5",
    "L.len()" => "2",
    "num(L[0])" => "1.0",
);
