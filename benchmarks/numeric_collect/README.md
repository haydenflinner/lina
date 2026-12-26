# Generic Pure Numeric `for ... collect` BulkEval Record (`#735`)

This record documents generic compiler and VM support for unconditional pure numeric `for ... collect` comprehensions (and desugared `[expr for ... in ...]` list comprehensions) lowered through the existing `Inst::BulkEval` / `Op::BulkEval` (`Program::bulk_plans`) path, with **zero new VM opcodes** and **zero edits to Memex lessons or kits**.

## What Changed

- **`crates/compile/src/ir/bulk.rs` + `crates/compile/src/ir/emit.rs`**:
  - Added intercept point 4 (`try_lower_bulk_for_collect`) in `impl Emit for For`, emitting `Inst::BulkEval` for eligible unconditional pure numeric `for ... collect` comprehensions over:
    - Ranges (`start..end`, `start..=end`) via `BulkInputKind::Range { inclusive }`
    - Integer counts (`for i in n`) via `BulkInputKind::Count`
    - Typed numeric/bool 1D arrays (`for x in xs`) via `BulkInputKind::Array(BulkType)`
    - Arbitrary `[T]` arrays with unused loop bindings (`for _a in acts collect 0.0`) via `BulkInputKind::SeqLen`
  - Added `BulkInputKind::IndexedArray(BulkType)`, `BulkInputKind::RefLen`, `BulkStep::IndexArray`, and `BulkStep::ArrayLen` so pure indexed reads (`arr[idx]`) and `.len()` calls on outer local/global 1D arrays lower generically (covering stencils such as `u[i] + step * v[i]`, `(x[i] - x[i - 1]).abs()`, clamped boundary blur `x[(i - 1).max(0)]`, reverse indices `a[n - 1 - i]`, and nested indirect gathers `lut[idx[i]]`).
  - Extended pure scalar lane operations with `BulkFloatUnary::{Sin, Cos, Tan, Exp, Ln}`, `BulkFloatBin::Pow`, `int::abs` (checked), `int_as_float` literal coercion, and `1..=8`-parameter pure scalar helper inlining (`register_fn`).
  - Guarded unsupported / tricky shapes so they fall back cleanly to scalar lowering with zero `BulkEval` IR emitted:
    - Filtered comprehensions (`for ... if cond collect ...`) — preserves exact sparse memory/op budgets
    - Impure/raising/panicking/contracted bodies, loop-carried assignments, `break`/`continue`/`return`, early `collect` followed by other statements
    - Destructuring patterns (`for (i, x) in xs.enumerate()`), captured/mutated cells (`capture_cells`), generators, dicts, strings
    - Non-numeric outputs (`bool`, `dec`, structs, strings, nested arrays), arrow index-from-end (`xs[0←]`), `sign_negs`/`dec_literals`/`dec_scales`/`op_decs`/`pact_ops`/`flip_args`
    - Non-identifier array receivers (`rows[k][i]`) so empty loops never evaluate receiver sub-expressions
  - Preserved exact evaluation order (`start` -> `end` -> outer captures; `reuse_input = None` so `for x in xs collect x` always yields a fresh unaliased copy), checked `end + 1` overflow on `..=`, checked arithmetic/div/mod/shift/bounds traps, lazy branching, and memory budgets (`ctx.check_alloc_n`).
- **`crates/vm/src/bulk.rs`**:
  - Implemented execution for `Range`, `Count`, `SeqLen`, `RefLen`, `IndexedArray`, `IndexArray`, `ArrayLen`, transcendental float ops, and fast-path constant fill (`vec![val; out_len]`) and identity/range copy.
- **`crates/library/tests/it/bulk_lift.rs`**:
  - Added 6 focused compiler + runtime test suites covering IR admission, O(1) VM op savings, stencils/blur/gather, transcendentals/3-arg helpers/blocks/`SeqLen`, evaluation order/empty loops/extreme `i64` bounds, runtime exceptions + memory budgets, and 16 missed-case/unsupported-shape fallback controls.

## Matched Binary Comparability Audit

Both compared CLIs were built on the same macOS host with identical flags (`CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 cargo build --offline --locked --no-default-features -p lina-cli -j2`):

| Role | Commit | Size | `__TEXT` | SHA-256 |
| --- | --- | --- | --- | --- |
| Matched baseline (`b2576ab`) | `b2576ab` (`local/unified-692-721-p1`) | `73M` | `41,205,760 B` | `0b57a5597f85acab7ae11cf6e439513b67cd49d5f542bcf17dfb244c45da0018` |
| Candidate (`local/numeric-collect-735`) | `local/numeric-collect-735` | `73M` | `41,222,144 B` (`+0.04%`) | `ef69e2f993fe9e35eda1692bdd48070cfe5f42c9cadd625df7a8ff2d5c636cbe` |

## Unchanged Real Memex Corpus Reach (`host/web/lessons/*.lina`)

Scanned all `266` unchanged `.lina` files under `host/web/lessons/` (from isolated DSA checkout `1157cbb6b`) using `--dump-bytes build` on matched `b2576ab` vs candidate:

- **Compile parity**: `99/99` compilable files compile cleanly on both (`0` regressions; `167` require browser host modules or optional features outside `--no-default-features`).
- **BulkEval file reach**: `12 -> 28` files (`+16` newly hit unchanged files, `2.33x`).
- **Static `BulkEval` sites**: `25 -> 1,148` sites (`+1,123` new sites, `45.9x`).
- **Runtime test parity across all 22 gaining lesson kits**: `22/22` strict semantic parity (`lina test --json`).

## Measured Op Savings & Parity on Real Unchanged Witnesses

### 1. Direct unchanged `.lina` files, verbatim `.memex` lessons, and controls (`16/16` strict parity)

| Witness | Category | `BulkEval` (`b2576ab` → `cand`) | `b2576ab` ops | `cand` ops | Ops saved | Parity |
| --- | --- | --- | --- | --- | --- | --- |
| `host/web/lessons/spectral-tv.memex` (verbatim) | hit_memex | `12 → 26` (`+14`) | `76,769` | `54,173` | `-22,596` (`-29.43%`) | `true` |
| `host/web/lessons/htc/10-testing.memex` (verbatim) | hit_memex | `0 → 1` (`+1`) | `4,840` | `4,225` | `-615` (`-12.71%`) | `true` |
| `host/web/lessons/tree-kit.lina` | hit_lina | `2 → 10` (`+8`) | `680` | `636` | `-44` (`-6.47%`) | `true` |
| `host/web/lessons/book/02-values.memex` (verbatim) | hit_memex | `0 → 1` (`+1`) | `399` | `374` | `-25` (`-6.27%`) | `true` |
| `host/web/lessons/cpm-kit.lina` | hit_lina | `0 → 4` (`+4`) | `31,020` | `29,484` | `-1,536` (`-4.95%`) | `true` |
| `host/web/lessons/onramp/from-c.memex` (verbatim) | hit_memex | `0 → 1` (`+1`) | `409` | `394` | `-15` (`-3.67%`) | `true` |
| `host/web/lessons/binary-struct.test.lina` | hit_lina | `2 → 8` (`+6`) | `170,218` | `167,046` | `-3,172` (`-1.86%`) | `true` |
| `host/web/lessons/sixbirds-kit.lina` | hit_lina | `0 → 82` (`+82`) | `1,675,392` | `1,647,885` | `-27,507` (`-1.64%`) | `true` |
| `tools/memex-opt/echo_bench.test.lina` | hit_lina | `2 → 10` (`+8`) | `2,345,538` | `2,327,788` | `-17,750` (`-0.76%`) | `true` |
| `host/web/lessons/binary-laws.test.lina` | hit_lina | `2 → 8` (`+6`) | `264,872` | `263,018` | `-1,854` (`-0.70%`) | `true` |
| `host/web/lessons/wave-kit.lina` | hit_lina | `0 → 315` (`+315`) | `6,109,645` | `6,086,311` | `-23,334` (`-0.38%`) | `true` |
| `host/web/lessons/htc/12-sorting.memex` (verbatim) | hit_memex | `0 → 4` (`+4`) | `2,748,451` | `2,738,373` | `-10,078` (`-0.37%`) | `true` |
| `host/web/lessons/dcic/guide.memex` (verbatim) | missed_case (filter) | `0 → 0` | `391` | `391` | `0` (`0.00%`) | `true` |
| `host/web/lessons/spc-kit.lina` | control | `0 → 0` | `577` | `577` | `0` (`0.00%`) | `true` |
| `host/web/lessons/bitset-kit.lina` | control | `0 → 0` | `9,851,717` | `9,851,717` | `0` (`0.00%`) | `true` |
| `host/web/lessons/pga2-kit.lina` | control | `0 → 0` | `17,679,708` | `17,679,708` | `0` (`0.00%`) | `true` |

In-repo `examples/bulk_lift_bench.lina` (`18/18` checks identical):
- `unary_int_reuse_1000`: `2,038 → 34 ops` (`-98.33%`)
- `unary_float_clamp_1000`: `3,044 → 41 ops` (`-98.65%`)
- Total: `6,263 → 1,256 ops` (`-79.95%`); fallback controls unchanged (`113` and `152` ops).

### 2. Scaled real-workload drivers importing unchanged kits (11 alternating AB/BA rounds, `7/7` strict parity)

| Driver | Unchanged Source | `BulkEval` (`b2576ab` → `cand`) | `b2576ab` ops | `cand` ops | Ops saved | `b2576ab` inner med (IQR) | `cand` inner med (IQR) | Inner speedup | Parity |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `wave_new_scale` | `wave-kit.lina` (`wave_new(512)` × 100) | `0 → 177` | `3,290,545` | `879,645` | `-73.27%` | `35ms (80)` | `27ms (49)` | `1.30x` | `true` |
| `spectral_tv_scale` | `spectral-tv.memex` (`N=256`, 44 bins + blur) | `3 → 7` | `3,669,932` | `2,867,480` | `-21.87%` | `33ms (35)` | `28ms (2)` | `1.18x` | `true` |
| `shelf_stat_scale` | `shelf-stat-kit.lina` (`sag_at(256)` × 60) | `0 → 10` | `1,142,865` | `927,585` | `-18.84%` | `10ms (4)` | `9ms (1)` | `1.11x` | `true` |
| `tree_preorder_scale` | `tree-kit.lina` (`N=4096` × 20) | `2 → 6` | `4,211,557` | `3,555,917` | `-15.57%` | `133ms (164)` | `105ms (148)` | `1.27x` | `true` |
| `cpm_schedule_scale` | `cpm-kit.lina` (`N=256` × 10) | `0 → 4` | `1,313,622` | `1,262,262` | `-3.91%` | `35ms (51)` | `21ms (14)` | `1.67x` | `true` |
| `echo_reduce_scale` | `echo-bench-kit.lina` (`N=2000` × 40) | `0 → 2` | `1,717,842` | `1,711,442` | `-0.37%` | `12ms (7)` | `12ms (0)` | `1.00x` | `true` |
| `cal_scalar_loop_1m` | zero-BulkEval scalar calibration | `0 → 0` | `4,000,031` | `4,000,031` | `0.00%` | `26ms (8)` | `30ms (17)` | `0.87x` | `true` |

## Focused Verification Suite Results

All tests executed with `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0` (`--no-default-features`, `-j2`):

- `lina-library --test it bulk_lift`: **16/16 passed**
- `lina-compile --lib`: **90/90 passed**
- `lina-vm --lib`: **4/4 passed**
- Existing `lina-library --test it` focused regression sweep (19 modules: `bulk_lift`, `lists`, `array::`, `array_num`, `axes`, `mem_budget`, `runtime_errors`, `short_circuit`, `stream_fusion`, `capture::`, `dec::`, `units::`, `operators`, `numbers`, `math`, `range_value`, `subscripts`, `effects`, `contracts`): **509/509 passed**. (`inplace_for` fails with a pre-existing `solve` `cannot mutate while iterating` error on `for r in &xs` reproduced identically on baseline `b2576ab`.)

## Remaining Gaps

1. **Filtered comprehensions (`for ... if cond collect ...`)**: Intentionally guarded to fall back to scalar lowering so sparse filters (`for i in 0..200000 if i < 5 collect i`) never falsely trip memory budgets and huge filtered ranges (`for i in 0..10^10 if false collect i`) cannot bypass op budgets/pause.
2. **Bool-output comprehensions (`for x in xs collect x > 0`)**: Intentionally fall back until `BulkEval` emits packed `ArrayStore::Bits`.
3. **In-place / accumulate `for` loops and `.map(...).sum()` fusion**: Out of scope for pure `for ... collect` (e.g., `spectral-tv.memex`'s `rebuild` AXPY loop and `speeds` inner `while`, `wave-kit`'s FFT loops).
4. **Optional-feature / browser-hosted lessons**: `dcic/growth.memex` and `dcic/memo.memex` (which import `DataFrame` via `dcic-kit.lina`) and browser-only lessons (`Img`/`ui`/`game`) were not run on the `--no-default-features` CLI; default-features and `--release` measurements remain for centralized validation.
5. **Other backends (`bcgen` / `jit` / `wasmgen` / `plgen`)**: No new opcodes were added, so `bcgen`/`jit`/`plgen` inherit `Op::BulkEval` delegation to `step` unchanged (`wasmgen` keeps its existing `Err("bulk_eval")` fallback); full cross-backend test suites were not rebuilt in this focused run.
6. **Shared-host timing noise**: Alternating AB/BA inner timings ran on an active shared macOS host (IQR up to `148–164ms` on `tree_preorder_scale`); VM op counts are strictly deterministic.
