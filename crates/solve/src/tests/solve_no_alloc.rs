//! Static `@no_alloc` verification tests: reject GC heap allocations inside
//! `@no_alloc` functions/methods while accepting scalars, unboxed `value struct`s,
//! `inout` mutations on pre-allocated buffers, and `@no_alloc` callee chains.

test_success!(
    no_alloc_scalars_and_value_structs,
    "value struct Rect { x: int, y: int, w: int, h: int }
     value struct Cell { glyph: int, fg: int, bg: int, attrs: int }
     fn area(r: Rect) -> int @no_alloc { r.w * r.h }
     fn make_cell(ch: int, fg: int, bg: int) -> Cell @no_alloc {
         Cell { glyph = ch, fg = fg, bg = bg, attrs = 0 }
     }
     fn combine(r: Rect) -> int @no_alloc {
         let a = area(r);
         let c = make_cell(65, 7, 0);
         a + c.glyph
     }
     combine(Rect { x = 0, y = 0, w = 80, h = 24 });"
);

fn run_with_builtins(src: &str) -> crate::Result<()> {
    use super::solve_test_utils::*;
    let _t = TestResetter;
    let full = format!("{}\n{src}", crate::BUILTIN_SRC);
    TEST_SESSION.with(|s| s.borrow_mut().run(&full, "no_alloc_test.lina"))
}

#[test]
fn no_alloc_inout_preallocated_buffer() {
    run_with_builtins(
        "value struct Cell { glyph: int, fg: int, bg: int, attrs: int }
         struct Buf { cells: [Cell], gen: int }
         impl Buf {
             fn set_cell(inout self, idx: int, c: Cell) -> () @no_alloc {
                 self.cells[idx] = c;
                 self.gen = self.gen + 1;
             }
         }
         let b = Buf { cells = [Cell { glyph = 32, fg = 0, bg = 0, attrs = 0 }], gen = 0 };
         b.set_cell(0, Cell { glyph = 65, fg = 7, bg = 0, attrs = 1 });",
    )
    .expect("inout mutation on pre-allocated buffer should pass @no_alloc");
}

test_fail!(
    no_alloc_rejects_fstring,
    "fn bad(n: int) -> str @no_alloc { f\"n={n}\" }"
);

test_fail!(
    no_alloc_rejects_string_concat,
    "fn bad(a: str, b: str) -> str @no_alloc { a + b }"
);

test_fail!(
    no_alloc_rejects_list_literal,
    "fn bad(x: int) -> [int] @no_alloc { [x, x + 1] }"
);

test_fail!(
    no_alloc_rejects_dict_literal,
    "fn bad(x: int) -> {int} @no_alloc { { a: x } }"
);

test_fail!(
    no_alloc_rejects_tuple_literal,
    "fn bad(x: int) -> (int, int) @no_alloc { (x, x + 1) }"
);

test_fail!(
    no_alloc_rejects_closure,
    "fn bad(x: int) -> (int) -> int @no_alloc { |y: int| x + y }"
);

test_fail!(
    no_alloc_rejects_comprehension,
    "fn bad(xs: [int]) -> [int] @no_alloc { for x in xs collect x * 2 }"
);

test_fail!(
    no_alloc_rejects_boxed_struct,
    "struct Big { a: int, b: int, c: int, d: int, e: int }
     fn bad() -> Big @no_alloc { Big { a = 1, b = 2, c = 3, d = 4, e = 5 } }"
);

test_fail!(
    no_alloc_rejects_unannotated_callee,
    "fn helper(x: int) -> int { x + 1 }
     fn bad(x: int) -> int @no_alloc { helper(x) }"
);

test_fail!(
    no_alloc_rejects_args_and_duplicate,
    "fn bad(x: int) -> int @no_alloc(1) { x }",
    "fn bad(x: int) -> int @no_alloc @no_alloc { x }"
);
