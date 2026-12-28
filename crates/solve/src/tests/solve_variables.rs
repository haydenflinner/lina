use crate::components::Ty::*;

// Inferred lets
test_ty!(
    let_infer_unit,
    "let a = ();",
    "a" => Unit
);
test_fail!(bare_null_rejected, "let a = null;");
test_ty!(
    let_infer_bools,
    "let a = true;",
    "a" => Bool, "false" => Bool
);
test_ty!(
    let_infer_int,
    "let a = 1;",
    "a" => Int
);
test_ty!(
    let_infer_float,
    "let a = 0.1;",
    "a" => Float
);
test_ty!(
    let_infer_hex,
    "let a = 0xffffff;",
    "a" => Int
);
test_ty!(
    let_infer_string,
    r#"let a = "foo";"#,
    "a" => Str
);
test_ty!(
    let_infer_empty_array,
    "let a = [];",
    "a" => array!(unknown!())
);
test_ty!(
    let_infer_array,
    "let a = [0];",
    "a" => array!(Int)
);
test_ty!(
    let_infer_empty_dictionary,
    "let a = dict::new();",
    // the keys are open too: `{K: V}` until a use settles them
    "a" => crate::components::Ty::dict_of(unknown!(), unknown!()),
);
test_ty!(
    let_infer_dictionary,
    "let a = { a : 0 };",
    "a" => dictionary!(Int)
);
test_ty!(
    let_infer_tuple_mixed,
    "let a = (0, 1.0);",
    "a" => tuple!(Int, Float)
);

// Explicate lets
test_ty!(
    let_explicate_unit,
    "let a: () = ();",
    "a" => Unit
);
test_ty!(
    let_explicate_bools,
    "let a: bool = true;",
    "a" => Bool,
);
test_ty!(
    let_explicate_int,
    "let a: int = 1;",
    "a" => Int
);
test_ty!(
    let_explicate_float,
    "let a: float = 0.1;",
    "a" => Float
);
test_ty!(
    let_explicate_hex,
    "let a: int = 0xffffff;",
    "a" => Int
);
test_ty!(
    let_explicate_string,
    r#"let a: str = "foo";"#,
    "a" => Str
);
test_ty!(
    let_explicate_array,
    "let a: [int] = [0];",
    "a" => array!(Int)
);
test_ty!(
    let_explicate_tuple,
    "let a: (int, int, int) = (0, 1, 2);",
    "a" => tuple!(Int, Int, Int)
);
test_ty!(
    let_explicate_dictionary,
    "let a: {int} = { a : 0 };",
    "a" => dictionary!(Int)
);
test_ty!(
    empty_array_unifies_with_typed_array,
    "let a: [int] = [];",
    "a" => array!(Int)
);
test_ty!(
    empty_dict_unifies_with_typed_dict,
    "let a: {int} = dict::new();",
    "a" => dictionary!(Int)
);

// Shadowing
test_ty!(
    // r[verify lina.let.type-fixed]
    let_shadowing,
    "let a: int = 0;
     let a: bool = false;",
    "a" => Bool
);
test_ty!(
    let_shadowing_inferred,
    "let a = 0;
     let a = \"foo\";",
    "a" => Str
);
test_ty!(
    let_shadowing_after_block,
    "let a = 0;
     {
         let a = \"foo\";
     }
     let a: bool = true;",
    "a" => Bool
);

// let else
test_ty!(
    let_else,
    "let a: int? = 0;
     let b? = a else loop {};",
    "b" => Int,
);

test_ty!(
    let_else_result_unwraps,
    "let a: int! = 0;
     let b? = a else loop {};",
    "b" => Int,
);
test_ty!(
    let_else_enum_tuple_variant,
    "enum Shape { Circle(int), Square(int, int) }
     let s = Shape::Circle(3);
     let Shape::Circle(r) = s else loop {};",
    "r" => Int,
);
test_ty!(
    let_else_enum_struct_variant,
    "enum Msg { Quit, Move { x: int, y: int } }
     let m = Msg::Move { x = 1, y = 2 };
     let Msg::Move { x, y } = m else loop {};",
    "x" => Int,
);
test_success!(
    let_else_literal_guard,
    "let n = 5;
     let 5 = n else loop {};"
);
test_success!(
    let_else_or_pattern,
    "let n = 1;
     let 0 | 1 = n else loop {};"
);
test_fail!(
    let_else_needs_divergent_else,
    "let a: int? = 0; let b? = a else 0;"
);
test_fail!(
    let_else_refutable_needs_else,
    "let a: int? = 0; let b? = a;"
);
test_fail!(
    let_else_binding_absent_in_else,
    "let a: int? = 0; let b? = a else { let _c = b + 1; loop {} };"
);

// Const
test_ty!(
    const_inferred,
    "const A = 0;",
    "A" => Int,
);
test_ty!(
    const_explicate,
    "const A: int = 0;",
    "A" => Int,
);
test_fail!(const_shadow, "const A: int = 0; const A: bool = false;");
test_ty!(
    const_use_const,
    "const A: int = 1; const B: int = 1 + A;",
    "B" => Int,
);
test_ty!(
    const_array,
    "const A: [int] = [0];",
    "A" => array!(Int),
);
test_ty!(
    const_array_with_const_ident,
    "const A: int = 1;
     const B: [int] = [A, 2];",
    "B" => array!(Int),
);
test_ty!(
    const_array_nested,
    "const A: int = 1;
     const B: [int] = [A, 2];
     const C: [[int]] = [B, [A, 3]];",
    "C" => array!(array!(Int)),
);
test_fail!(const_array_with_local_ident, "let a = 1; const A = [a, 2];");
test_fail!(non_const_array, "const A = [foo()];");
test_fail!(
    // r[verify lina.const.compile-time]
    const_non_literal,
    // a runtime value is still not a const (a pure fn call is: `mimas.const.computed`)
    "let y = 3;
     const BUZZ = y + 1;"
);
test_fail!(
    const_reassignment,
    "const A = 0;
     A = 1;"
);
test_fail!(
    const_index_assign,
    "const A = [0];
    A[0] = 1;"
);
test_fail!(const_redeclared, "const A = 0; const A = 1;");
test_fail!(const_references_local, "let a = 0; const B = a;");
test_ty!(
    const_tuple_destructure,
    "const (A, B) = (1, 2);",
    "A" => Int,
    "B" => Int,
);
test_ty!(
    const_tuple_destructure_mixed,
    r#"const (S, N, F) = ("hi", 42, 1.5);"#,
    "S" => Str,
    "N" => Int,
    "F" => Float,
);
test_ty!(
    const_tuple_destructure_nested,
    "const ((A, B), C) = ((1, 2), 3);",
    "A" => Int,
    "B" => Int,
    "C" => Int,
);
test_ty!(
    const_destructure_of_const,
    "const T = (1, 2);
     const (A, B) = T;",
    "A" => Int,
    "B" => Int,
);
test_ty!(
    const_destructure_composed,
    "const X = 1;
     const (A, B) = (X + 1, X + 2);",
    "A" => Int,
    "B" => Int,
);
test_ty!(
    const_destructure_visible_in_fn,
    "const (A, B) = (1, 2);
     fn sum() -> int { A + B }",
    "sum()" => Int,
);
test_ty!(
    const_destructure_block_scoped,
    "fn f() -> int { const (A, B) = (3, 4); A * B }",
    "f()" => Int,
);
test_fail!(
    const_destructure_missing_member,
    "const (A, B, C) = (1, 2);"
);
test_fail!(const_destructure_extra_member, "const (A) = (1, 2);");
test_fail!(const_destructure_non_tuple, "const (A, B) = 5;");
test_fail!(
    const_destructure_non_const_rhs,
    "fn f() -> int { match 0 { _ => 1 } }
     const (A, B) = (f(), 2);"
);
test_fail!(const_destructure_literal_pat, "const 1 = 1;");
test_fail!(const_destructure_redundant_name, "const (A, A) = (1, 2);");
test_ty!(
    const_prefix_destructure,
    "const FIELD_(X, Y, W, H) = (40.0, 40.0, 960.0, 720.0);",
    "FIELD_X" => Float,
    "FIELD_Y" => Float,
    "FIELD_W" => Float,
    "FIELD_H" => Float,
);
test_ty!(
    const_prefix_destructure_nested,
    "const A_(X, B_(Y, Z)) = (1, (2, 3));",
    "A_X" => Int,
    "A_B_Y" => Int,
    "A_B_Z" => Int,
);
test_ty!(
    const_prefix_destructure_mixed,
    r#"const C_(S, N) = ("hi", 42);"#,
    "C_S" => Str,
    "C_N" => Int,
);
test_fail!(
    const_prefix_destructure_wrong_arity,
    "const A_(X, Y, Z) = (1, 2);"
);
// `Foo(X)` without the `_` stays a real variant pattern -- only `Foo_(X)`
// is prefix sugar -- so const still rejects it as unbindable.
test_fail!(const_variant_pat_is_not_prefix, "const Foo(X) = (1,);");
// the same sugar works in `let`, `match`, `for` -- every pattern position
test_ty!(
    let_prefix_destructure,
    "let P_(X, B_(Y)) = (1.0, (2.0,));",
    "P_X" => Float,
    "P_B_Y" => Float,
);
test_fail!(
    const_cycle,
    "const A: int = B; const B: int = A;",
    "const A: int = A;",
);
test_fail!(use_non_module, "const A = 0; use A;");
test_fail!(assign_to_undefined, "x = 5;");
test_fail!(
    assign_to_loop_var,
    "for i in [1, 2] { i = 0; }",
    "for c in \"abc\" { c = \"x\"; }",
);

// Mutating the iterated collection mid-loop
test_fail!(
    index_write_to_iterated_array,
    "let xs = [1, 2];
     for x in xs { xs[0] = 0; }",
    "let xs = [1, 2];
     for x in xs { xs[0] += 1; }",
    "let xs = [1, 2];
     for x in xs { let i = 0; xs[i] = 0; }",
);
test_fail!(
    index_write_to_iterated_dict,
    "let d = dict::new();
     for (k, v) in d { d[\"a\"] = 1; }",
);
test_fail!(
    index_write_through_iterated_field,
    "struct Wrap { arr: [int] }
     let w = Wrap { arr = [1] };
     for x in w.arr { w.arr[0] = 0; }",
);
test_fail!(
    nested_loop_outer_mutation,
    "let xs = [1];
     for a in xs {
         for b in xs { xs[0] = 0; }
     }",
);
test_fail!(
    closure_mutating_iterated_collection,
    "let xs = [1];
     for x in xs { let f = || { xs[0] = 0; }; }",
);
// rebinding is not mutation, sibling writes are fine, element writes are fine, and
// shadowed names resolve to a different binding
test_ty!(
    assign_iterated_after_loop,
    "let xs = [1]; for x in xs {} xs[0] = 0;"
);
test_ty!(
    rebind_iterated_inside_loop,
    "let xs = [1]; for x in xs { xs = []; }",
);
test_ty!(
    index_write_to_other_collection_in_loop,
    "let xs = [1]; let ys = [2];
     for x in xs { ys[0] = 0; }",
);
test_ty!(
    index_write_shadowed_in_loop,
    "let xs = [1];
     for x in xs { let xs = [2]; xs[0] = 0; }",
);
test_ty!(
    index_write_to_sibling_field_in_loop,
    "struct Wrap { arr: [int], n: int }
     let w = Wrap { arr = [1], n = 0 };
     for x in w.arr { w.n = 1; }",
);
// Alias-aware loop mutation diagnostics (positive + negative controls)
test_ty!(
    alias_read_after_advancing_recursive_cursor,
    "struct Node { val: int, next: Node? }
     fn last(head: Node) -> int {
         let cur = head;
         while cur.next != null { cur = cur.next!; }
         let v = cur.val;
         v
     }",
);
test_fail!(
    alias_write_after_advancing_recursive_cursor,
    "struct Node { items: [int], next: Node? }
     fn update(head: Node) {
         let cur = head;
         cur = cur.next!;
         for x in head.next!.items { cur.items[0] = x; }
     }",
);
test_fail!(
    alias_write_through_cursor_with_saved_root,
    "struct Node { items: [int], next: Node? }
     fn update() {
         let cur = Node { items = [1], next = Node { items = [2], next = null } };
         let saved = cur;
         cur = cur.next!;
         for x in saved.next!.items { cur.items[0] = x; }
     }",
);
test_fail!(
    alias_write_to_iterated_array,
    "let xs = [1, 2];
     let alias = xs;
     for x in xs { alias[0] = x; }",
    "let xs = [1, 2];
     let a = xs;
     let b = a;
     for x in xs { b[0] = x; }",
    "let xs = [1, 2];
     let alias = xs;
     for x in alias { xs[0] = x; }",
    "struct Wrap { arr: [int] }
     let w = Wrap { arr = [1] };
     let a = w.arr;
     for x in w.arr { a[0] = x; }",
    "struct Wrap { arr: [int] }
     let w = Wrap { arr = [1] };
     let w2 = w;
     for x in w.arr { w2.arr[0] = x; }",
    "let xs = [1, 2];
     let alias = xs;
     if true { alias = [0]; }
     for x in xs { alias[0] = x; }",
    "let xs = [1, 2];
     let alias = [0];
     if true { alias = xs; }
     for x in xs { alias[0] = x; }",
);
test_ty!(
    rebound_alias_before_loop_is_allowed,
    "let xs = [1, 2];
     let alias = xs;
     alias = [0];
     for x in xs { alias[0] = x; }",
);
test_ty!(
    shadowed_alias_inside_loop_is_allowed,
    "let xs = [1, 2];
     let alias = xs;
     for x in xs { let alias = [0]; alias[0] = x; }",
);
test_ty!(
    alias_mutation_after_loop_is_allowed,
    "let xs = [1, 2];
     let alias = xs;
     for x in xs {}
     alias[0] = 3;",
);
test_ty!(
    distinct_indexed_lookups_do_not_false_alias,
    "struct Unit { deps: [str] }
     fn link(units: {Unit}, key: str) {
         let u = units[key]!;
         for dep in u.deps {
             let obj = units[dep]!;
             obj.deps[0] = key;
         }
     }",
);
test_ty!(
    distinct_array_indices_do_not_false_alias,
    "let rows = [[1, 2], [3, 4]];
     let a = rows[0];
     let b = rows[1];
     for x in a { b[0] = x; }",
);
test_fail!(
    alias_of_indexed_lookup_or_container_still_rejected,
    "struct Unit { deps: [str] }
     fn bad(units: {Unit}, key: str) {
         let u = units[key]!;
         let alias_u = u;
         for dep in u.deps {
             alias_u.deps[0] = dep;
         }
     }",
    "let rows = [[1, 2], [3, 4]];
     let alias = rows;
     for x in rows[0] { alias[0][0] = x; }",
);

// Patterns
test_fail!(tuple_pattern_on_non_tuple, "let (a, b) = 0;");

test_ty!(
    tuple_destruction,
    "let foo = (0, 0.1, false);
    let (a, b, c) = foo;",
    "a" => Int,
    "b" => Float,
    "c" => Bool
);

test_ty!(
    nested_tuple_destruction,
    "let foo = ((0, 1), (1.1, 2.2));
    let ((a, b), (b, c)) = foo;",
    "a" => Int,
    "b" => Float,
);

// Violatons
test_fail!(violate_infered_type, "let a = 0; a = true;");
test_fail!(violate_explicate_type, "let a: int = 0; a = true;");
test_fail!(annotation_value_mismatch, "let a: int = true;");
test_fail!(typed_array_rejects_wrong_element, "let a: [int] = [1.0];");
test_fail!(read_undefined_variable, "let a = zz;");
test_fail!(missing_members_in_tuple_destroy, "let (a) = (0, 1);");
test_fail!(extra_members_in_tuple_destroy, "let (a, b, c) = (0, 1);");

test_ty!(
    for_tuple_destruction,
    "let pairs = [(0, true)];
    for (a, b) in pairs {
        let _x: int = a;
        let _y: bool = b;
    }"
);

test_ty!(
    for_nested_tuple_destruction,
    "let nested = [((0, 1.0), false)];
    for ((a, b), c) in nested {
        let _x: int = a;
        let _y: float = b;
        let _z: bool = c;
    }"
);

test_fail!(
    for_missing_members_in_tuple_destroy,
    "for (a) in [(0, 1)] {}"
);
test_fail!(
    for_extra_members_in_tuple_destroy,
    "for (a, b, c) in [(0, 1)] {}"
);

// Scoping
test_ty!(
    block_hoist,
    "let a = 0;
    let b = {
        let c = a;
        c
    };",
    "b" => Int,
);
test_ty!(
    same_name_in_block,
    "let a = 0;
    {
        let a = [0];
    }",
    "a" => Int
);
test_fail!(
    read_iterator_after_loop,
    "for x in [] {}
    let a = x;"
);
test_fail!(
    read_param_after_fn,
    "fn foo(a: int) { a }
     let b = a;"
);
test_fail!(
    read_var_from_other_fn,
    "fn foo(a: int) {}
     fn bar() { a }"
);
test_fail!(
    read_var_after_if,
    "if true { let a = 0; }
     let b = a;"
);
test_fail!(
    read_while_let_binding_outside,
    "let opt: int? = 1;
     while let x = opt { break; };
     let z = x;"
);

test_fail!(
    const_min_div_rem_overflow_ices,
    "const A: int = (-9223372036854775807 - 1) mod -1;",
    "const B: int = (-9223372036854775807 - 1) ~/ -1;"
);

// an array holding structs allocates at each use site, like a struct const
test_success!(
    const_struct_in_array,
    "struct P { x: int } const A = [P { x = 1 }];"
);
test_success!(
    const_array_of_struct_consts,
    "struct P { x: int } const R = P { x = 1 }; const L = P { x = -1 }; const BOTH = [R L];"
);

// a tuple variant names its constructor (a fn), not a value
test_fail!(
    const_tuple_variant_ctor,
    "enum Shape { Dot, Box(int) } const B = Shape::Box;"
);
