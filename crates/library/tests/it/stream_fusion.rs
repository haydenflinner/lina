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
        "fn f(xs: [int], ys: [int]) -> bool where xs.len() == ys.len() {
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
    "xs.zip(ys, ZipPolicy::Truncate).map(|p| p.0 * p.1).filter(|x| x >= 40).fold(0, |a, x| a + x)" => "290",
    // zip with empty (explicit ZipPolicy::Truncate)
    "xs.zip(empty, ZipPolicy::Truncate).map(|p| p.0 + p.1).fold(7, |a, x| a + x)" => "7",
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

fn count_insts(src: &str, pred: impl Fn(&Inst) -> bool) -> usize {
    let (_prog, ir, _sources) =
        Vm::compile_parts_ir(&[("<test>", src)], library::std).expect("compile failed");
    ir.bodies
        .values()
        .map(|b| {
            b.blocks
                .values()
                .flat_map(|blk| blk.stream.iter().map(|&id| &b.instructions[id]))
                .filter(|inst| pred(inst))
                .count()
        })
        .sum()
}

fn count_insts_delta(prelude: &str, extra: &str, pred: impl Fn(&Inst) -> bool) -> usize {
    let base = count_insts(prelude, &pred);
    let combined = format!("{prelude}\n{extra}");
    let total = count_insts(&combined, &pred);
    total.saturating_sub(base)
}

#[test]
fn fused_pipeline_inlines_literal_closures_with_zero_calls() {
    let base_clo = count_insts("fn f(xs: [int]) -> int { 0 }", |i| {
        matches!(i, Inst::MakeClosure { .. } | Inst::Call { .. })
    });
    let fused_clo = count_insts(
        "fn f(xs: [int]) -> int {
            xs.filter(|x| x mod 2 == 0)
              .map(|x| x * x)
              .filter(|x| x > 10)
              .fold(0, |a, x| a + x)
        }",
        |i| matches!(i, Inst::MakeClosure { .. } | Inst::Call { .. }),
    );
    assert_eq!(
        fused_clo, base_clo,
        "4-stage pipeline with literal closures should emit zero MakeClosure/Call ops (base={base_clo}, fused={fused_clo})"
    );

    let single_clo = count_insts(
        "fn f(xs: [int]) -> [int] { xs.map(|x| x * 2) }",
        |i| matches!(i, Inst::MakeClosure { .. } | Inst::Call { .. }),
    );
    assert_eq!(
        single_clo, base_clo,
        "single-stage xs.map(|x| ...) should inline closure with zero MakeClosure/Call ops"
    );
}

const REC_PRELUDE: &str = "
enum Recur<S, R> {
    Next(S),
    Done(R),
}
fn tail_recurse<S, R>(seed: S, step: (S) -> Recur<S, R>) -> R {
    let state = seed;
    while true {
        match step(state) {
            Recur::Next(next) => { state = next; }
            Recur::Done(result) => { return result; }
        }
    }
    panic(\"unreachable\")
}
";

#[test]
fn fused_tail_recurse_tuple_sra_emits_zero_allocs_and_zero_calls() {
    let allocs_or_calls = count_insts_delta(
        REC_PRELUDE,
        "fn sum_to(n: int) -> int {
            tail_recurse((0, 0), |st| {
                let (i, total) = st;
                if i >= n {
                    Recur::Done(total)
                } else {
                    Recur::Next((i + 1, total + i))
                }
            })
        }",
        |i| {
            matches!(
                i,
                Inst::NewArray
                    | Inst::NewInstance { .. }
                    | Inst::MakeClosure { .. }
                    | Inst::Call { .. }
                    | Inst::CallDirect { .. }
            )
        },
    );
    assert_eq!(
        allocs_or_calls, 0,
        "fused tail_recurse with tuple SRA must emit 0 NewArray/NewInstance/MakeClosure/Call ops (got {allocs_or_calls})"
    );
}

#[test]
fn fused_tail_recurse_match_and_scalar_emit_zero_allocs_and_zero_calls() {
    let allocs_or_calls = count_insts_delta(
        REC_PRELUDE,
        "fn fib(n: int) -> int {
            tail_recurse((0, 1, n), |st| {
                let (a, b, k) = st;
                match k {
                    0 => Recur::Done(a),
                    _ => Recur::Next((b, a + b, k - 1)),
                }
            })
        }",
        |i| {
            matches!(
                i,
                Inst::NewArray
                    | Inst::NewInstance { .. }
                    | Inst::MakeClosure { .. }
                    | Inst::Call { .. }
                    | Inst::CallDirect { .. }
            )
        },
    );
    assert_eq!(
        allocs_or_calls, 0,
        "fused match-based tail_recurse with 3-tuple SRA must emit 0 allocs/calls (got {allocs_or_calls})"
    );
}

test_run!(
    fused_tail_recurse_runtime_semantics,
    "enum Recur<S, R> { Next(S), Done(R) }
     fn tail_recurse<S, R>(seed: S, step: (S) -> Recur<S, R>) -> R {
         let state = seed;
         while true {
             match step(state) {
                 Recur::Next(next) => { state = next; }
                 Recur::Done(result) => { return result; }
             }
         }
         panic(\"unreachable\")
     }
     // 2-tuple SRA (standard loop_to_tail_recurse shape)
     fn sum_to(n: int) -> int {
         tail_recurse((0, 0), |st| {
             let (i, total) = st;
             if i >= n { Recur::Done(total) }
             else { Recur::Next((i + 1, total + i)) }
         })
     }
     // 3-tuple SRA with swap (b, a + b) and tail-position match
     fn fib(n: int) -> int {
         tail_recurse((0, 1, n), |st| {
             let (a, b, k) = st;
             match k {
                 0 => Recur::Done(a),
                 _ => Recur::Next((b, a + b, k - 1)),
             }
         })
     }
     // Scalar state (Collatz steps)
     fn collatz_len(n: int) -> int {
         tail_recurse((n, 0), |st| {
             let (x, steps) = st;
             if x <= 1 { Recur::Done(steps) }
             else if x mod 2 == 0 { Recur::Next((x ~/ 2, steps + 1)) }
             else { Recur::Next((3 * x + 1, steps + 1)) }
         })
     }
     // Pure scalar state (no tuple)
     fn countdown(n: int) -> int {
         tail_recurse(n, |x| if x <= 0 { Recur::Done(42) } else { Recur::Next(x - 1) })
     }
     // Non-literal Recur expression fallback
     fn step_helper(x: int) -> Recur<int, int> {
         if x >= 10 { Recur::Done(x) } else { Recur::Next(x + 3) }
     }
     fn via_helper(start: int) -> int {
         tail_recurse(start, |x| step_helper(x))
     }
     // Captured mutable outer variable + early return inside non-inlinable closure fallback
     let seen = [0];
     let with_cap = tail_recurse(0, |i| {
         seen[0] = seen[0] + 1;
         if i >= 4 { Recur::Done(seen[0]) } else { Recur::Next(i + 1) }
     });
     let with_early_ret = tail_recurse((0, 0), |st| {
         let (i, acc) = st;
         if i >= 5 { return Recur::Done(acc); }
         Recur::Next((i + 1, acc + i))
     });",
    "sum_to(10)" => "45",
    "sum_to(1000)" => "499500",
    "fib(0)" => "0",
    "fib(1)" => "1",
    "fib(10)" => "55",
    "fib(20)" => "6765",
    "collatz_len(27)" => "111",
    "countdown(100)" => "42",
    "via_helper(0)" => "12",
    "with_cap" => "5",
    "with_early_ret" => "10",
);

const FIX_UNFOLD_PRELUDE: &str = "
fn fixpoint<S>(seed: S, step: (S) -> S, done: (S, S) -> bool) -> S {
    let cur = seed;
    while true {
        let next = step(cur);
        if done(cur, next) { return next; }
        cur = next;
    }
    panic(\"unreachable\")
}
fn unfold<S, A>(seed: S, step: (S) -> (A, S)?) -> [A] {
    let out: [A] = [];
    let cur = seed;
    while let (item, next) = step(cur) {
        out.push(item);
        cur = next;
    }
    out
}
";

#[test]
fn fused_fixpoint_and_unfold_pipeline_emit_zero_allocs_and_zero_calls() {
    let fix_ops = count_insts_delta(
        FIX_UNFOLD_PRELUDE,
        "fn newton_sqrt(target: float) -> float {
            fixpoint(1.0, |x| 0.5 * (x + target / x), |a, b| (a - b) * (a - b) < 1.0e-20)
        }",
        |i| {
            matches!(
                i,
                Inst::NewArray
                    | Inst::NewInstance { .. }
                    | Inst::MakeClosure { .. }
                    | Inst::Call { .. }
                    | Inst::CallDirect { .. }
            )
        },
    );
    assert_eq!(
        fix_ops, 0,
        "fused fixpoint must emit 0 allocs/closures/calls (got {fix_ops})"
    );

    let hylo_ops = count_insts_delta(
        FIX_UNFOLD_PRELUDE,
        "fn sum_even_sq(n: int) -> int {
            unfold(n, |k| if k <= 0 { null } else { (k, k - 1) })
                .filter(|x| x mod 2 == 0)
                .map(|x| x * x)
                .fold(0, |a, x| a + x)
        }",
        |i| {
            matches!(
                i,
                Inst::NewArray
                    | Inst::NewInstance { .. }
                    | Inst::MakeClosure { .. }
                    | Inst::Call { .. }
                    | Inst::CallDirect { .. }
            )
        },
    );
    assert_eq!(
        hylo_ops, 0,
        "fused unfold(...).filter(...).map(...).fold(...) must emit 0 NewArray/MakeClosure/Call ops (got {hylo_ops})"
    );
}

test_run!(
    fused_fixpoint_and_unfold_runtime_semantics,
    "fn fixpoint<S>(seed: S, step: (S) -> S, done: (S, S) -> bool) -> S {
         let cur = seed;
         while true {
             let next = step(cur);
             if done(cur, next) { return next; }
             cur = next;
         }
         panic(\"unreachable\")
     }
     fn unfold<S, A>(seed: S, step: (S) -> (A, S)?) -> [A] {
         let out: [A] = [];
         let cur = seed;
         while let (item, next) = step(cur) {
             out.push(item);
             cur = next;
         }
         out
     }
     let s2 = fixpoint(1.0, |x| 0.5 * (x + 2.0 / x), |a, b| (a - b) * (a - b) < 1.0e-20);
     let sqrt2_ok = (s2 * s2 - 2.0) * (s2 * s2 - 2.0) < 1.0e-16;
     let countdown = unfold(5, |k| if k <= 0 { null } else { (k, k - 1) });
     let hylo_sum = unfold(6, |k| if k <= 0 { null } else { (k, k - 1) })
         .filter(|x| x mod 2 == 0)
         .map(|x| x * x)
         .fold(0, |a, x| a + x);
     // Infinite unfold short-circuited by find in O(1) space with 0 allocations:
     let first_big_sq = unfold(1, |k| (k, k + 1))
         .map(|k| k * k)
         .find(|sq| sq > 100);
     let has_mult_7 = unfold(1, |k| (k, k + 1))
         .map(|k| k * 3)
         .any(|v| v mod 7 == 0);",
    "sqrt2_ok" => "true",
    "countdown" => "[5, 4, 3, 2, 1]",
    "hylo_sum" => "56",
    "first_big_sq" => "121",
    "has_mult_7" => "true",
);


