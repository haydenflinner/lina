# How many instructions does a column cost?

Graydon Hoare's [Vectorized Interpreters: MRT for PL](https://venge.net/graydon/talks/VectorizedInterpretersTalk-2023-05-12.pdf) (Spring 2023) helped shape Lina and Memex. Slides 18–26 separate two decisions. Store like fields together. Let the interpreter choose an operation once for many values. A native loop can then do the work even on a machine without SIMD or a JIT.

## Count links from each leaf to the root

Each position names one tree node. Its subtree size includes itself, so a size of one identifies a leaf. Its depth counts the links back to the root. Keep the two columns aligned and omit names and parent links from the scan. The Memex lesson *Trees as columns* computes these columns from a syntax tree.

```lina
{{#include ../../../examples/leaf_links.lina}}
```

Run these from the repository root with the local Lina CLI on your path. To compare eager and lazy compilation, repeat the commands with `LINA_LAZY_STD=0`. The tally check exercises an eager table helper that depends on deferred methods.

```sh
lina run examples/leaf_links.lina
lina run examples/leaf_queries.lina
lina run examples/mask_gather.lina
lina run examples/empty_masks.lina
lina run examples/lazy_tally.lina
lina run examples/vector_dispatch.lina
lina run examples/array_lifting.lina
lina run examples/reflected_columns.lina
lina run --dump-bytes -e 'let x = iota(4097); print(x[x > 31].sum())'
```

## Follow the work

### Data and control (slides 18–23, 29–32)

Look in body zero for a comparison, `get_index` and a native call. In `crates/compile/src/codegen/op.rs`, `Inst::GetIndex` becomes `Op::GetIndex`. In `crates/vm/src/val.rs`, `bin` still boxes lanes and recursively compares each value with the scalar. In `heap.rs`, `array_val` packs nonempty boolean results into 64-bit words. List equality compares whole lists. List addition concatenates them.

### Selection (slides 21–26)

In `vm/src/vm.rs` under `crates`, `get_index` sends flat indices to `indices.rs::gather`. A packed mask of matching length and a readable numeric store can skip the position list. Count set bits to reserve the result, then visit low bits first in each word.

This also serves `Columns.mask` in `library/src/array_ops.lina`, which selects from the current row order. Calling `rows()` or `project()` still reads each selected row. Use `mask.where()` when you actually need reusable indices. It calls `__list_where` in `library/src/methods/array.rs`.

### Reduction (slides 23–26, 56–57)

Selection still builds an independent result. The native `sum_int` checks every addition in order. An intermediate overflow fails even if a later value would cancel it. `sum_float` uses compensated `fsum` in `library/src/lib.rs`. Changing the grouping can change the answer.

For a read, a boolean mask must match the source length, even when the mask has no elements. During lowering, `compile/src/ir/emit.rs` marks a boolean key so `get_index` can check the length without reading a first element. With `let m: [bool] = []`, `[2,3][m]` fails. With `let ids: [int] = []`, `[2,3][ids]` selects zero positions. An untyped `[]` alone leaves the index type ambiguous.

### Which loops remain?

In `solve/src/traits/solve.rs`, `lane_tree` rewrites eligible scalar arithmetic with stable operands to a loop. It restricts gathers to preserve error order. Other lifted calls can become maps. The `map` and `filter` declarations in `library/src/methods/array.rs` are compiler intrinsics. `compile/src/ir/emit.rs::try_emit_fused_pipeline` can remove intermediate lists for eligible chains. A fused loop may still dispatch bytecode per lane.

In `examples/array_lifting.lina`, the captured log sees both calls for one lane before the next. The same file tests nested axes, singleton expansion and scatter. Multiple writes to the same index need their original order.

### Other query paths (slides 39, 45–46)

In `library/src/ecs.lina`, `World.query` calls `project`, scans entity order and builds IDs and rows. A live component column supports individual edits. A DataFrame filter instead reaches `library/src/std_lib/dataframe.rs::__q_filter`, which builds a Polars lazy filter and calls `q_run`. Neither API guarantees the VM mask path. Run `leaf_queries.lina` to check the selected depths and total through both paths.

## Count dispatch and storage separately

The child VMs in `vector_dispatch.lina` include setup and print. They sum the values above 31 in `iota(n)`. These counts measure VM operations. Native loop iterations, allocations and elapsed time have different costs.

| Rows | Scalar ops | Lifted predicate ops | Bulk ops | Sum |
|---:|---:|---:|---:|---:|
| 0 | 20 | 18 | 16 | 0 |
| 65 | 313 | 474 | 16 | 1,584 |
| 4,097 | 20,473 | 28,698 | 16 | 8,390,160 |

The lifted version uses a scalar function `keep(x)` in place of `x > 31`. The same selection then costs thousands more VM operations. The result still has the same order and sum.

For 4,097 rows, `mask_gather.lina` reports a one-bit mask and 4,065 selected values in a 16-bit store. The mask uses 65 words. The old `positions` reserved 4,097 machine words even for sparse masks. Direct numeric gather removes that 32,776-byte request on a 64-bit host. That figure describes reserved capacity. Peak memory depends on the other live buffers.

The comparison scratch space, selected values, integer repacking and allocation guard remain. Integer indices keep the indexed gather path. Boxed data and unpacked masks can still use positions. Nested indices recurse. Flattening ragged rows would need segment boundaries to preserve empty rows and shape.

Slides 50–55 suggest trying chunks of 1–8 KB for locality. A bitmap word here is a storage unit. This pipeline still processes whole columns, including the final partial word. Smaller batches could bound scratch space but add dispatches. Point lookups across scattered fields can favor rows. Before splitting a reduction or moving a filter, preserve effects, errors, row order and numeric results.
