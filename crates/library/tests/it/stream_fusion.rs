//! Stream fusion for chained array pipelines (`map`/`filter`/`mapi`/`flat_map`/`zip`
//! into `fold`/`foldi`/`find`/`any`/`all`/`map`/`filter`/`mapi`/`flat_map`).
//!
//! Covers both runtime semantics (including post-filter indices, short-circuiting,
//! empty lists, unequal zips, nested flat_maps, captured closures, and non-literal
//! function values) and the structural guarantee that fused pipelines allocate zero
//! intermediate arrays.

use compile::Inst;
use vm::Vm;

fn count_new_arrays(src: &str) -> usize {
    let (_prog, ir, _sources) =
        Vm::compile_parts_ir(&[("<test>", src)], library::std).expect("compile failed");
    ir.bodies
        .values()
        .map(|b| {
            b.blocks
                .values()
                .flat_map(|blk| blk.stream.iter().map(|&id| &b.instructions[id]))
                .filter(|inst| matches!(inst, Inst::NewArray))
                .count()
        })
        .sum()
}

#[test]
fn fused_filter_map_fold_allocates_zero_intermediate_arrays() {
    let base = count_new_arrays("fn f(xs: [int]) -> int { 0 }");
    let fused = count_new_arrays(
        "fn f(xs: [int]) -> int {
            xs.filter(|x| x mod 2 == 0)
              .map(|x| x * x)
              .filter(|x| x > 10)
              .fold(0, |a, x| a + x)
        }",
    );
    assert_eq!(
        fused, base,
        "filter.map.filter.fold should emit zero NewArray ops (base={base}, fused={fused})"
    );
}

#[test]
fn fused_zip_map_filter_any_allocates_zero_intermediate_stream_arrays() {
    let base = count_new_arrays("fn f(xs: [int], ys: [int]) -> bool { false }");
    let fused = count_new_arrays(
        "fn f(xs: [int], ys: [int]) -> bool {
            xs.zip(ys)
              .map(|p| p.0 + p.1)
              .filter(|s| s > 5)
              .any(|s| s == 10)
        }",
    );
    // Only the 2-tuple `(a[i], b[i])` emitted by `zip` uses a `NewArray`; all
    // three intermediate stream arrays (`zip`, `map`, `filter`) are eliminated.
    assert!(
        fused <= base + 1,
        "zip.map.filter.any should emit at most 1 NewArray (the pair tuple) (base={base}, fused={fused})"
    );
}

#[test]
fn fused_map_filter_map_allocates_only_output_array() {
    let base = count_new_arrays("fn f(xs: [int]) -> [int] { [] }");
    let fused = count_new_arrays(
        "fn f(xs: [int]) -> [int] {
            xs.filter(|x| x > 0)
              .map(|x| x * 2)
              .filter(|x| x < 10)
              .map(|x| x + 1)
        }",
    );
    assert_eq!(
        fused, base,
        "4-stage array-producing pipeline should allocate only the single output array (base={base}, fused={fused})"
    );
}

test_run!(
    fused_pipelines_to_consumers,
    "let xs = [1, 2, 3, 4, 5, 6];
     let ys = [10, 20, 30, 40];
     let empty: [int] = [];
     let dbl = |x: int| x * 2;",
    // filter -> map -> fold
    "xs.filter(|x| x mod 2 == 0).map(|x| x * x).fold(0, |a, x| a + x)" => "56",
    // multi-stage filter -> map -> filter -> map
    "xs.filter(|x| x > 1).map(|x| x * 3).filter(|x| x < 16).map(|x| x + 1)" => "[7, 10, 13, 16]",
    // empty input across pipeline
    "empty.filter(|x| x > 0).map(|x| x * 2).fold(99, |a, x| a + x)" => "99",
    "empty.filter(|x| x > 0).map(|x| x * 2)" => "[]",
    // non-literal closure variable in stage
    "xs.map(dbl).filter(|x| x > 6).fold(0, |a, x| a + x)" => "30",
    // mapi before and after filter (post-filter index must count surviving elements!)
    "xs.filter(|x| x mod 2 == 0).mapi(|i, x| i * 100 + x)" => "[2, 104, 206]",
    "xs.mapi(|i, x| i + x).filter(|x| x > 5)" => "[7, 9, 11]",
    // foldi after filter
    "xs.filter(|x| x mod 2 == 1).foldi(0, |i, a, x| a + i * 10 + x)" => "39",
    // zip into map -> filter -> fold
    "xs.zip(ys).map(|p| p.0 * p.1).filter(|x| x >= 40).fold(0, |a, x| a + x)" => "290",
    // zip with empty
    "xs.zip(empty).map(|p| p.0 + p.1).fold(7, |a, x| a + x)" => "7",
    // find / any / all over fused pipelines
    "xs.map(|x| x * x).filter(|x| x > 10).find(|x| x mod 2 == 1)" => "25",
    "xs.map(|x| x * x).filter(|x| x > 100).find(|x| x > 0)" => "null",
    "xs.filter(|x| x > 2).map(|x| x * 10).any(|x| x == 40)" => "true",
    "xs.filter(|x| x > 2).map(|x| x * 10).any(|x| x == 20)" => "false",
    "xs.filter(|x| x mod 2 == 0).map(|x| x * 3).all(|x| x mod 6 == 0)" => "true",
    "xs.filter(|x| x > 0).map(|x| x - 3).all(|x| x > 0)" => "false",
    "empty.map(|x| x + 1).all(|x| x > 100)" => "true",
    "empty.map(|x| x + 1).any(|x| x > 0)" => "false",
    // flat_map into filter -> map -> fold / find / array
    "xs.filter(|x| x <= 3).flat_map(|x| [x, x * 10]).filter(|x| x > 2).fold(0, |a, x| a + x)" => "63",
    "xs.flat_map(|x| if x mod 2 == 0 { [x, x + 100] } else { [] }).map(|x| x + 1)" => "[3, 103, 5, 105, 7, 107]",
    "xs.flat_map(|x| [x, x * 10]).find(|x| x >= 20)" => "20",
    "xs.flat_map(|x| [x, x * 10]).any(|x| x == 30)" => "true",
    "xs.flat_map(|x| [x, x * 10]).all(|x| x < 30)" => "false",
    // nested flat_map -> flat_map -> fold
    "[1, 2].flat_map(|x| [x, x + 1]).flat_map(|y| [y, y * 10]).fold(0, |a, z| a + z)" => "88",
);

test_run!(
    fused_short_circuit_stops_upstream_work,
    "let ticks = [0];
     fn bump(x: int) -> int { ticks[0] = ticks[0] + 1; x * 2 }
     let found = [1, 2, 3, 4, 5, 6].map(|x| bump(x)).find(|x| x == 4);
     let after_find = ticks[0];
     ticks[0] = 0;
     let has = [1, 2, 3, 4, 5].flat_map(|x| [bump(x), bump(x) + 1]).any(|x| x == 4);
     let after_any = ticks[0];
     ticks[0] = 0;
     let ok = [1, 2, 3, 4, 5].map(|x| bump(x)).all(|x| x < 6);
     let after_all = ticks[0];",
    "found" => "4",
    "after_find" => "2",
    "has" => "true",
    "after_any" => "4",
    "ok" => "false",
    "after_all" => "3",
);
