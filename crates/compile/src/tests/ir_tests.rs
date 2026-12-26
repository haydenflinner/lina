// Full-IR snapshot tests were retired: they pinned the exact shape of an intermediate
// representation, so every *intentional* lowering/codegen change broke a pile of them at once --
// high churn, low signal. Lowering correctness is covered end-to-end by the vm tests (they run the
// program and check the result). What lives here instead:
//   - lowering *shape* properties that a result-only test can't see (e.g. "match uses a jump
//     table"),
//   - optimizer guarantees that a result-only test *structurally* can't see, because the
//     optimization produces the same result with fewer/cheaper ops (DVE, fall-through elision,
//     constant hoisting). A vm test passes whether or not these fired; these don't.

use super::compile_test_utils::{compile_ops, lower_ir};
use crate::Op;

// match: jump-table vs chain. lots of specific rules govern when a match can use a jump table, and
// getting them wrong is destructive, so pin down what does and doesn't switch.

#[test]
fn match_lowers_to_switch() {
    let ir = lower_ir(
        "enum Color { Red, Green, Blue }
         fn f(c: Color) -> int { match c { Color::Red => 0, Color::Green => 1, Color::Blue => 2 } }",
    );
    assert!(ir.contains("switch"), "expected a jump table:\n{ir}");
    assert!(!ir.contains("is_instance"), "should not chain:\n{ir}");
}

#[test]
fn ints_can_also_switch() {
    let ir = lower_ir(
        "let a = 0;
        match a { 0 => {}, 1 => {}, 5 => {}, _ => {} }",
    );
    assert!(ir.contains("switch"), "expected a jump table:\n{ir}");
    assert!(!ir.contains("is_instance"), "should not chain:\n{ir}");
}

#[test]
fn match_or_pattern_lowers_to_single_switch() {
    let ir = lower_ir(
        "enum Color { Red, Green, Blue }
         fn f(c: Color) -> int { match c { Color::Red | Color::Green => 0, Color::Blue => 1 } }",
    );
    assert_eq!(
        ir.matches("switch").count(),
        1,
        "expected exactly one switch:\n{ir}"
    );
    assert!(!ir.contains("is_instance"), "should not chain:\n{ir}");
}

#[test]
fn guarded_match_falls_back_to_chain() {
    let ir = lower_ir(
        "enum Color { Red, Green }
         fn f(c: Color, b: bool) -> int { match c { Color::Red if b => 0, _ => 1 } }",
    );
    assert!(!ir.contains("switch"), "a guard can't switch:\n{ir}");
    assert!(
        ir.contains("is_instance"),
        "expected an is_instance chain:\n{ir}"
    );
}

// optimizer guarantees (op-stream, post-optimization)

#[test]
fn dead_if_statement_leaves_no_jump() {
    // `if` as a statement with an empty body yields no value and has no effect: dead-value elim
    // drops the merge value, and fall-through elision drops the jump into the merge.
    let ops = compile_ops("let a = 0;\nif a == 0 {}");
    assert!(
        !ops.iter().any(|op| matches!(op, Op::Jump { .. })),
        "no leftover unconditional jump expected:\n{ops:#?}"
    );
}

#[test]
fn empty_branches_thread_away() {
    // both arms are empty forwarder blocks; threading + fall-through should leave no stray jumps.
    let ops = compile_ops("let a = 1;\nif a == 1 {} else {}");
    assert!(
        !ops.iter().any(|op| matches!(op, Op::Jump { .. })),
        "empty forwarder blocks should be threaded out:\n{ops:#?}"
    );
}

#[test]
fn overflow_const_does_not_fold() {
    // not folded: the add survives (as an immediate, `MAX` in a reg) to fault at runtime.
    let ops = compile_ops("let a = 9223372036854775807 + 1;");
    assert!(
        ops.iter()
            .any(|op| matches!(op, Op::AddIntImm { val: 1, .. })),
        "an overflowing const add must be left for the runtime fault:\n{ops:#?}"
    );
}

#[test]
fn while_body_falls_through() {
    let ops = compile_ops("let s = 0;\nlet i = 0;\nwhile i < 10 { s = s + i; i = i + 1; }");
    let jumps = ops
        .iter()
        .filter(|op| matches!(op, Op::Jump { .. }))
        .count();
    assert_eq!(jumps, 1, "only the back-edge jump should remain:\n{ops:#?}");
}

#[test]
fn for_body_falls_through() {
    let ops = compile_ops("let s = 0;\nfor i in 10 { s = s + i; }");
    let jumps = ops
        .iter()
        .filter(|op| matches!(op, Op::Jump { .. }))
        .count();
    let for_nexts = ops
        .iter()
        .filter(|op| matches!(op, Op::ForNext { .. }))
        .count();
    // the loop tail (incr + test + back-edge) fuses into one ForNext, so no plain Jump survives.
    assert_eq!(jumps, 0, "the back-edge is now a ForNext:\n{ops:#?}");
    assert_eq!(
        for_nexts, 1,
        "the loop tail should be a single ForNext:\n{ops:#?}"
    );
}

// A const is its literal, and a use of the whole const builds a fresh value. A read
// of one field needs none of that: it is the field's own initializer.
// r[verify lina.const.read]
#[test]
fn a_field_read_on_a_const_struct_builds_nothing() {
    let ops = compile_ops(
        "struct L { rows: int, cw: float }\nconst WELL = L { rows = 20, cw = 33.0 };\nlet n = WELL.rows;\nlet w = WELL.cw;",
    );
    assert!(
        !ops.iter().any(|op| matches!(op, Op::NewInstance { .. })),
        "a field of a const struct should not build the struct:\n{ops:#?}"
    );
}

// r[verify lina.const.read]
#[test]
fn an_indexed_field_read_on_a_const_list_builds_nothing() {
    let ops = compile_ops(
        "struct B { row: int, name: str }\nconst MENU = [B { row = 0, name = \"a\" }, B { row = 1, name = \"b\" }];\nlet n = 0;\nfor i in 2 { n = n + MENU[i].row; }",
    );
    // Every program carries the prelude's bodies (766c74b), and `quot_rem`
    // builds its tuple with a `NewArray`. Count against a program with no
    // code of its own, so only the file's allocations are checked.
    let allocs = |ops: &[Op]| {
        ops.iter()
            .filter(|op| matches!(op, Op::NewInstance { .. } | Op::NewArray { .. }))
            .count()
    };
    let prelude = allocs(&compile_ops("let n = 0;"));
    assert_eq!(
        allocs(&ops),
        prelude,
        "`MENU[i].row` should read one stored list:\n{ops:#?}"
    );
}

// This harness has no std, so it has no `__freeze`: without it a const cannot be
// made read-only, and so it is not shared. Each use builds its own value, as
// before `mimas.const.shared`. With std the const is one stored value
// (`library/tests/it/const_read.rs`).
#[test]
fn without_std_a_const_used_whole_is_still_built() {
    let ops =
        compile_ops("struct B { row: int }\nconst ONE = B { row = 0 };\nlet b = ONE;\nb.row = 5;");
    assert!(
        ops.iter().any(|op| matches!(op, Op::NewInstance { .. })),
        "a const bound to a name is a fresh struct:\n{ops:#?}"
    );
}

#[test]
fn loop_invariant_arith_const_becomes_immediate() {
    // `7` folds into the add as an immediate -- inlined, never loaded into a register at all.
    let ops = compile_ops("let s = 0;\nfor i in 100 { s = s + 7; }");
    assert!(
        ops.iter()
            .any(|op| matches!(op, Op::AddIntImm { val: 7, .. })),
        "loop-invariant arith constant should inline as an immediate:\n{ops:#?}"
    );
    assert!(
        !ops.iter().any(|op| matches!(
            op,
            Op::LoadConst {
                constant: crate::Constant::Int(7),
                ..
            }
        )),
        "the immediate constant should not be loaded into a register:\n{ops:#?}"
    );
}

// const-fold correctness: each arithmetic/comparison/bit operator must fold to the right
// constant. these pin `BinOp::eval_int` / `eval_float` -- a result-only vm test can't, since
// the runtime has its own (separately-tested) arithmetic and would compute the right answer
// even if folding were wrong.
fn folds_to(src: &str, expected: crate::Constant) {
    let ops = compile_ops(&format!("let x = {src};"));
    assert!(
        ops.iter()
            .any(|op| matches!(op, Op::LoadConst { constant, .. } if *constant == expected)),
        "`{src}` should fold to {expected:?}:\n{ops:#?}"
    );
}

#[test]
fn const_fold_int_ops() {
    use crate::Constant::{Bool, Int};
    folds_to("7 + 3", Int(10));
    folds_to("7 - 3", Int(4));
    folds_to("7 * 3", Int(21));
    folds_to("7 ~/ 3", Int(2));
    folds_to("7 mod 3", Int(1));
    folds_to("6 & 3", Int(2));
    folds_to("6 | 1", Int(7));
    folds_to("6 ⊕ 3", Int(5));
    folds_to("1 << 4", Int(16));
    folds_to("1 << 0", Int(1));
    folds_to("1 << 63", Int(i64::MIN));
    folds_to("32 >> 2", Int(8));
    folds_to("1 >> 63", Int(0));
    folds_to("(0 - 1) >> 63", Int(-1));
    folds_to("3 < 5", Bool(true));
    folds_to("5 < 3", Bool(false));
    folds_to("3 <= 3", Bool(true));
    folds_to("5 > 3", Bool(true));
    folds_to("3 >= 5", Bool(false));
    folds_to("3 == 3", Bool(true));
    folds_to("3 != 3", Bool(false));
}

#[test]
fn const_fold_does_not_fold_invalid_shifts() {
    for src in [
        "let x = 1 << 64;",
        "let x = 1 >> 64;",
        "let x = 1 << -1;",
        "let x = 1 >> -1;",
        "let x = 1 << 4294967296;",
    ] {
        let ops = compile_ops(src);
        assert!(
            ops.iter().any(|op| matches!(
                op,
                Op::Bin {
                    op: crate::BinOp::BitShiftLeft | crate::BinOp::BitShiftRight,
                    ..
                }
            )),
            "invalid literal shift `{src}` must stay a runtime shift op, not fold:\n{ops:#?}"
        );
    }
}

#[test]
fn const_fold_does_not_fold_overflowing_int_ops() {
    for src in [
        "let x = 9223372036854775807 + 1;",
        "let x = (-9223372036854775807 - 1) - 1;",
        "let x = 9223372036854775807 * 2;",
        "let x = (-9223372036854775807 - 1) * -1;",
        "let x = (-9223372036854775807 - 1) ~/ -1;",
        "let x = (-9223372036854775807 - 1) mod -1;",
        "let x = -(-9223372036854775807 - 1);",
        "let x = +(-9223372036854775807 - 1);",
    ] {
        let ops = compile_ops(src);
        assert!(
            ops.iter().any(|op| matches!(
                op,
                Op::AddInt { .. }
                    | Op::AddIntImm { .. }
                    | Op::SubInt { .. }
                    | Op::SubIntImm { .. }
                    | Op::MultInt { .. }
                    | Op::MultIntImm { .. }
                    | Op::ModInt { .. }
                    | Op::ModIntImm { .. }
                    | Op::Bin { .. }
                    | Op::Unary { .. }
            )),
            "overflowing literal op `{src}` must stay a runtime op, not fold:\n{ops:#?}"
        );
    }
}

#[test]
fn const_fold_float_ops() {
    use crate::Constant::{Bool, Float};
    folds_to("1.5 + 2.5", Float(4.0));
    folds_to("5.0 - 2.0", Float(3.0));
    folds_to("2.0 * 3.0", Float(6.0));
    folds_to("7.0 / 2.0", Float(3.5));
    folds_to("1.5 < 2.5", Bool(true));
    folds_to("2.5 <= 2.5", Bool(true));
    folds_to("2.5 > 1.5", Bool(true));
    folds_to("1.5 >= 2.5", Bool(false));
    folds_to("1.5 == 1.5", Bool(true));
    folds_to("1.5 != 2.5", Bool(true));
}

#[test]
fn const_struct_with_default_fields_lowers_without_ice() {
    let ops = compile_ops("struct S { x: int = 1 }\nconst S0 = S {};\nlet s = S0;\nlet v = S0.x;");
    assert!(
        ops.iter().any(|op| matches!(op, Op::NewInstance { .. })),
        "whole defaulted const struct should allocate an instance:\n{ops:#?}"
    );
    assert!(
        ops.iter().any(|op| matches!(
            op,
            Op::LoadConst {
                constant: crate::Constant::Int(1),
                ..
            }
        )),
        "default field value 1 should be lowered into the const struct:\n{ops:#?}"
    );

    // Direct field read on a defaulted const struct folds without building the struct.
    let read_ops = compile_ops("struct S { x: int = 1, y: int = 2 }\nconst S0 = S {};\nlet v = S0.x;");
    let allocs = |ops: &[Op]| {
        ops.iter()
            .filter(|op| matches!(op, Op::NewInstance { .. } | Op::NewArray { .. }))
            .count()
    };
    let prelude = allocs(&compile_ops("let v = 0;"));
    assert_eq!(
        allocs(&read_ops),
        prelude,
        "`S0.x` on a defaulted const struct should not build the struct:\n{read_ops:#?}"
    );

    // Column read on a const list of defaulted structs also builds nothing.
    let col_ops = compile_ops(
        "struct S { x: int = 1, y: int = 2 }\nconst XS = [S {}, S { x = 5 }];\nlet n = 0;\nfor i in 2 { n = n + XS[i].x; }",
    );
    assert_eq!(
        allocs(&col_ops),
        prelude,
        "`XS[i].x` on defaulted const structs should fold to a constant column:\n{col_ops:#?}"
    );

    // Grouping, nested defaults, updates, enum defaults, fn-returned defaults,
    // destructuring, impl/local consts, and pure computed defaults all lower cleanly.
    for src in [
        "struct S { x: int = 1 }\nconst S0 = (S {});\nlet s = S0;",
        "struct S { x: int = 1, y: int = 2 }\nconst S0 = S {};\nconst S1 = S { y = 9, ..S0 };\nlet s = S1;",
        "struct Inner { a: int = 7 }\nstruct Outer { i: Inner = Inner {}, b: int = 2 }\nconst O0 = Outer {};\nlet o = O0;",
        "struct S { x: int = 1 }\nconst (A, B) = (S {}, 2);\nlet a = A;",
        "struct S { x: int = 1 }\nfn mk() -> S { S {} }\nconst S0 = mk();\nlet s = S0;",
        "struct S { x: int = 1 }\nimpl S { const ZERO: S = S {}; }\nlet s = S::ZERO;",
        "struct S { x: int = 1 }\nfn f() -> int { const L = S {}; L.x }\nlet v = f();",
        "enum E { V { a: int, b: int = 9 }, W { x: int = 4 } }\nconst E0 = E::W {};\nconst E1 = E::V { a = 1 };\nconst E2 = E::V(1);\nlet xs = [E0, E1, E2];",
        "fn sum3() -> int { let n = 0; for i in 0..4 { n += i; } n }\nstruct S { x: int = sum3() }\nconst S0 = S {};\nlet s = S0;",
    ] {
        let lowered = compile_ops(src);
        assert!(
            !lowered.is_empty(),
            "expected `{src}` to lower cleanly to bytecode"
        );
    }

    // Whole-number literal default in a `float` struct field (`int_as_float`)
    // must lower as `Constant::Float`, never a raw `Constant::Int`.
    let float_ops = compile_ops(
        "struct W { f: float = 4 }\nconst W0 = W {};\nlet a = W0.f;\nlet w = W0;",
    );
    assert!(
        float_ops.iter().any(|op| matches!(
            op,
            Op::LoadConst {
                constant: crate::Constant::Float(v),
                ..
            } if *v == 4.0
        )),
        "int-literal default in float field must lower as Float(4.0):\n{float_ops:#?}"
    );
    assert!(
        !float_ops.iter().any(|op| matches!(
            op,
            Op::LoadConst {
                constant: crate::Constant::Int(4),
                ..
            }
        )),
        "int-literal default in float field must not leak Int(4):\n{float_ops:#?}"
    );
}

#[test]
fn const_struct_reordered_fields_compare_equal() {
    let assert_bool = |src: &str, expected: bool| {
        let ops = compile_ops(src);
        assert!(
            ops.iter().any(|op| matches!(
                op,
                Op::LoadConst {
                    constant: crate::Constant::Bool(v),
                    ..
                } if *v == expected
            )),
            "for `{src}` expected LoadConst(Bool({expected})):\n{ops:#?}"
        );
        assert!(
            !ops.iter().any(|op| matches!(
                op,
                Op::LoadConst {
                    constant: crate::Constant::Bool(v),
                    ..
                } if *v != expected
            )),
            "for `{src}` did not expect opposite Bool:\n{ops:#?}"
        );
    };

    assert_bool(
        "struct S { x: int, y: int }\nconst A = S { x = 1, y = 2 };\nconst B = S { y = 2, x = 1 };\nconst C = A == B;\nlet c = C;",
        true,
    );
    assert_bool(
        "struct S { x: int, y: int }\nconst A = S { x = 1, y = 2 };\nconst B = S { y = 2, x = 1 };\nconst C = A != B;\nlet c = C;",
        false,
    );
    assert_bool(
        "struct S { x: int = 1, y: int = 2 }\nconst A = S { x = 1, y = 2 };\nconst B = S { y = 2 };\nconst C = A == B;\nlet c = C;",
        true,
    );
    assert_bool(
        "struct S { x: int = 1, y: int = 2 }\nconst S0 = S {};\nconst A = S { x = 1, y = 9 };\nconst B = S { y = 9, ..S0 };\nconst C = A == B;\nlet c = C;",
        true,
    );
    assert_bool(
        "struct S { x: int, y: int }\nconst A = S(1, 2);\nconst B: S = { y: 2, x: 1 };\nconst C = A == B;\nlet c = C;",
        true,
    );
    assert_bool(
        "const D1 = { a: 1, b: 2 };\nconst D2 = { b: 2, a: 1 };\nconst C = D1 == D2;\nlet c = C;",
        true,
    );
    assert_bool(
        "enum E { A { x: int }, B { x: int } }\nconst X: E = E::A { x = 1 };\nconst Y: E = E::B { x = 1 };\nconst C = X == Y;\nlet c = C;",
        false,
    );
    assert_bool(
        "enum E { A { x: int }, B { x: int } }\nconst X: E = E::A { x = 1 };\nconst Y: E = E::B { x = 1 };\nconst C = X != Y;\nlet c = C;",
        true,
    );
}
