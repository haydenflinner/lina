# Bulk Lift & Native `[float]` Benchmark Record

This directory holds [`bench_lift_timing.lina`](bench_lift_timing.lina), the identical-source 9-trial timing and allocation benchmark comparing frozen baseline `643719c` against the combined `#707` + `#708` candidate (`b96e0df` on `local/bulk-combined-707`), separating `#707` compiler bulk lowering (zero source edits) from `#708` explicit `[float]` array methods (`benchmarks/float_array/bench_bulk_f64.lina`).

## Identifiers and Commands

- **Baseline (`643719c`)**: commit `643719c706f3557c6fddb8c92fb6947a560c90e3`, dev-profile CLI `/Users/wow/orca/workspaces/dsa/lina-unified-validation/host/target/debug/lina` (SHA-256 `ba2775fa34ef7118d9f6f7bafc64ddade8f913af2d2667cfe0e6e6689b6cee31`).
- **Candidate (`b96e0df`)**: commit `b96e0df86af3373604237b0dfde6c949ab11212b` on `local/bulk-combined-707` (merging preserved `local/bulk-707` `1ad088cbe0e9499797747aa2ed399e885b279392` and `local/bulk-708` `887f383aff776606c31b5808dfb2f8cee9187bc3`), dev-profile CLI `/Users/wow/orca/workspaces/lina/bulk-707/target-bulk/debug/lina` (SHA-256 `c070a500f615873de0375e9a8b8895011e4c453d1623f5a2b95f70da4032d546`).

Exact commands run from `/Users/wow/orca/workspaces/lina/bulk-707`:

```sh
BASE=/Users/wow/orca/workspaces/dsa/lina-unified-validation/host/target/debug/lina
CAND=/Users/wow/orca/workspaces/lina/bulk-707/target-bulk/debug/lina

# 1. Identical-source 9-trial timing & store comparison (#707 compiler lowering)
"$BASE" run --time benchmarks/bulk_lift/bench_lift_timing.lina
"$CAND" run --time benchmarks/bulk_lift/bench_lift_timing.lina

# 2. Identical-source per-kernel op & store parity suite (#707)
"$BASE" test --time examples/bulk_lift_bench.lina
"$CAND" test --time examples/bulk_lift_bench.lina

# 3. Unchanged repo examples & scalar baseline parity
"$BASE" run --time examples/array_lifting.lina
"$CAND" run --time examples/array_lifting.lina
"$BASE" run --time examples/reflected_columns.lina
"$CAND" run --time examples/reflected_columns.lina
"$BASE" run --time examples/vector_dispatch.lina
"$CAND" run --time examples/vector_dispatch.lina
"$BASE" run --time benchmarks/float_array/bench_scalar_baseline.lina
"$CAND" run --time benchmarks/float_array/bench_scalar_baseline.lina

# 4. Separate #708 explicit [float] API benchmark (candidate only)
"$CAND" run --time benchmarks/float_array/bench_bulk_f64.lina
```

## `#707` Identical-Source Results: `bench_lift_timing.lina`

Every case runs 1 warmup call plus 9 timed trials (`N=20,000 × 10` reps for cases 1–8; `N=256 × 200` reps for case 9) and prints a deterministic checksum (`chk`) and single-call `__sequence_stores()` delta (`stores`). All 9 checksums match exactly across `643719c` and `b96e0df` (`diff` of `(case, chk)` pairs is empty).

### Run A (quieter host: total `9.78s / 327,563,562 ops` → `342ms / 279,653 ops`)

| Case | Checksum (`643719c` = `b96e0df`) | Stores (`643719c` → `b96e0df`) | `643719c` med [min..max] iqr | `b96e0df` med [min..max] iqr | Wall Speedup |
| --- | --- | --- | --- | --- | --- |
| `1.unary_int_add1(20kx10)` | `200000` | `1 → 1` | `51ms [24..77] iqr=31ms` | `0ms [0..1] iqr=1ms` | `>51x` (sub-ms) |
| `2.chained_unary_int(20kx10)` | `-599980` | `1 → 1` | `98ms [65..228] iqr=43ms` | `4ms [3..6] iqr=1ms` | `24.5x` |
| `3.unary_float_clamp(20kx10)` | `15.0000` | `1 → 1` | `64ms [40..127] iqr=17ms` | `6ms [5..9] iqr=2ms` | `10.7x` |
| `4.binary_int_add(20kx10)` | `399980` | `1 → 1` | `165ms [114..309] iqr=59ms` | `1ms [0..1] iqr=1ms` | `165.0x` |
| `5.binary_int_mask_shift(20kx10)` | `3430` | `4 → 2` | `218ms [189..358] iqr=43ms` | `1ms [1..2] iqr=1ms` | `218.0x` |
| `6.binary_float_abs_diff(20kx10)` | `199937.5000` | `1 → 1` | `85ms [48..219] iqr=55ms` | `2ms [1..5] iqr=1ms` | `42.5x` |
| `7.lane_tree_float(20kx10)` | `524986.2500` | `1 → 1` | `124ms [99..144] iqr=22ms` | `3ms [3..4] iqr=1ms` | `41.3x` |
| `8.lane_tree_gather(20kx10)` | `199995.0000` | `1 → 1` | `115ms [103..158] iqr=25ms` | `4ms [3..5] iqr=1ms` | `28.8x` |
| `9.ppr_lifted(256x200)` | `67.680000` | `3 → 3` | `56ms [47..64] iqr=12ms` | `2ms [2..2] iqr=0ms` | `28.0x` |

### Run B (back-to-back repo-path parity verification under heavier host load: total `16.85s / 327,563,562 ops` → `1.28s / 279,653 ops`)

| Case | Checksum (`643719c` = `b96e0df`) | Stores (`643719c` → `b96e0df`) | `643719c` med [min..max] iqr | `b96e0df` med [min..max] iqr | Wall Speedup |
| --- | --- | --- | --- | --- | --- |
| `1.unary_int_add1(20kx10)` | `200000` | `1 → 1` | `27ms [25..229] iqr=93ms` | `1ms [0..27] iqr=7ms` | `27.0x` |
| `2.chained_unary_int(20kx10)` | `-599980` | `1 → 1` | `151ms [64..245] iqr=60ms` | `4ms [3..27] iqr=1ms` | `37.8x` |
| `3.unary_float_clamp(20kx10)` | `15.0000` | `1 → 1` | `141ms [35..233] iqr=87ms` | `5ms [4..35] iqr=3ms` | `28.2x` |
| `4.binary_int_add(20kx10)` | `399980` | `1 → 1` | `120ms [40..175] iqr=29ms` | `1ms [1..1] iqr=0ms` | `120.0x` |
| `5.binary_int_mask_shift(20kx10)` | `3430` | `4 → 2` | `247ms [157..367] iqr=71ms` | `3ms [1..79] iqr=17ms` | `82.3x` |
| `6.binary_float_abs_diff(20kx10)` | `199937.5000` | `1 → 1` | `109ms [44..176] iqr=32ms` | `2ms [1..45] iqr=0ms` | `54.5x` |
| `7.lane_tree_float(20kx10)` | `524986.2500` | `1 → 1` | `358ms [217..571] iqr=141ms` | `3ms [3..59] iqr=1ms` | `119.3x` |
| `8.lane_tree_gather(20kx10)` | `199995.0000` | `1 → 1` | `430ms [127..716] iqr=320ms` | `11ms [3..79] iqr=52ms` | `39.1x` |
| `9.ppr_lifted(256x200)` | `67.680000` | `3 → 3` | `260ms [42..372] iqr=124ms` | `2ms [2..86] iqr=2ms` | `130.0x` |

## Per-Case Op & Store Counts (`examples/bulk_lift_bench.lina` and Repo Examples)

Identical source (`examples/bulk_lift_bench.lina`, `N=1,000`, all outputs matched):

| Case | Output (`643719c` = `b96e0df` except noted stores) | `643719c` ops | `b96e0df` ops | Stores (`643719c` → `b96e0df`) |
| --- | --- | --- | --- | --- |
| `unary_int_add1_1000` | `sum=500500` | `7,038` | `34` | `1 → 1` |
| `unary_int_reuse_1000` | `sum=500500` | `9,042` | `2,038` (incl. 2k setup loop) | `1 → 0` |
| `unary_float_clamp_1000` | `first=0.0 mid=0.5 last=1.0` | `16,048` | `3,044` (incl. 3k setup loop) | `1 → 1` |
| `chained_unary_int_1000` | `first=-1 last=-2998` | `11,043` | `40` | `1 → 1` |
| `binary_int_add_1000` | `sum=999000` | `15,062` | `41` | `1 → 1` |
| `binary_int_bitand_scalar_1000` | `ksum=31020 vsum=7320` | `28,089` | `43` | `4 → 2` |
| `binary_float_abs_diff_1000` | `sum=1250.0` | `16,056` | `35` | `1 → 1` |
| `lane_tree_float_1000` | `sum=5000.0` | `31,084` | `38` | `1 → 1` |
| `lane_tree_gather_1000` | `sum=3500.0` | `41,079` | `43` | `1 → 1` |
| `lazy_branch_guard` | `[0, 100, 50, 0, 20]` | `75` | `25` | n/a |
| `fallback_side_effect_order` | `ok` | `113` | `113` | n/a |
| `fallback_raise_contract_str` | `ok` | `152` | `152` | n/a |
| **Total (`bulk_lift_bench.lina`)** | 18/18 checks | `175,595` (`367ms`) | `6,263` (`305ms`) | — |

Unchanged repo examples and scalar baseline (stdout diff empty / checksums bit-identical):

- `examples/array_lifting.lina`: `1,518 → 1,103 ops` (exact stdout match)
- `examples/reflected_columns.lina`: `66,510 → 59,513 ops` (exact stdout match)
- `examples/vector_dispatch.lina`: `50,388 → 50,388 ops` (exact stdout match)
- `benchmarks/float_array/bench_scalar_baseline.lina`: `39,315,228 → 39,315,228 ops` (`spec=35.79146117926575 ppr=514.1859455413507 spc=132752.4588042777 mkt=8.950986207050097` bit-identical; scalar loops unchanged)

## Separate `#708` Explicit `[float]` API Results (`bench_bulk_f64.lina`)

Requires rewriting loops to call native `[float]` methods (`add_scaled`, `div_elem`, `scaled`, `abs_diff_sum`, `clamp_elem`, `mul_elem`, `sub_elem`) on candidate `b96e0df` (9-trial medians vs scalar loops in the same dev binary):

- `spectral_tv.rebuild(256x44, x20)`: scalar `med=13ms [9..21] iqr=8ms` → bulk `med=0ms [0..3] iqr=1ms` (`>max`)
- `ppr.combine_delta(256, x200)`: scalar `med=17ms [9..46] iqr=15ms` → bulk `med=1ms [1..5] iqr=1ms` (`17.00x`)
- `spc.imr_ranges(20k, x10)`: scalar `med=21ms [12..129] iqr=18ms` → bulk `med=0ms [0..1] iqr=1ms` (`>max`)
- `market.carrying_step(40x20, x100)`: scalar `med=25ms [12..40] iqr=15ms` → bulk `med=10ms [3..21] iqr=3ms` (`2.50x`)

## What the VM Op Counter Excludes

`ops_used` counts VM bytecode dispatch instructions executed in the interpreter loop. It does **not** count element-level work inside native or bulk VM instructions:

- One `Op::BulkEval` (`#707`) counts as **1 VM op** regardless of array length `N`, input count, or lane-plan step count (all `N` iterations, bounds/broadcast checks, integer overflow checks, and float arithmetic execute in Rust inside `crates/vm/src/bulk.rs`).
- One native `[float]` method call (`#708`, e.g., `add_scaled`, `div_elem`, `abs_diff_sum`) likewise counts as **1 `CallNative` VM op** regardless of `N`.
- Existing native array helpers (`iota`, `array::new_filled`, `.sum()`) also count as 1 VM op each on both baseline and candidate.

Consequently, `ops_used` measures bytecode dispatch elimination (the 7N–41N wrapper overhead); end-to-end execution cost must be read from wall-clock timings (`med`, `[min..max]`, `iqr`) and `__sequence_stores()`.

## Fallback Rules and Measurement Limits

### Fallback Boundaries (`#707`)

`crates/compile/src/ir/bulk.rs` lowers only pure scalar numeric kernels (unary lifted calls / `.map` chains, `__broadcast_pair` with optional singleton scalar unwrapping, and `__axis_collect` / `__axis_into` fused `lane_tree` expressions) and falls back cleanly with zero emitted `BulkEval` IR for:

- Functions with concrete declared effects, `raise`, `panic`, `where` / `ensures` contracts, `inout` / `multi fn` dispatch, or unsupported statements/loops.
- Closures capturing mutable cells or non-scalar state, overloaded operators, or non-numeric types (e.g., `str`, `dec`, ADTs).
- Imperative `for` loops (such as `bench_scalar_baseline.lina` and `vector_dispatch.lina`).
- Inline array literals (e.g., `[2.0]`) passed directly inside a `solve::lane_tree` expression (must be bound to an identifier or written as a scalar literal for `solve::lane_tree` to form an axis tree).

Runtime safety is preserved across both `#707` and `#708`: memory budgets (`ctx.check_alloc_n` / `ctx.charge`), integer overflow / div-by-zero / shift-range traps, lazy branch evaluation (untaken branches do not trap), leading-gather bounds checks before empty-output short-circuits, COW slice isolation, and self-/cross-argument aliasing checks.

### Measurement Limits

- **Profile**: Both compared binaries are `dev` (`unoptimized`, `CARGO_PROFILE_DEV_DEBUG=0`) builds. Relative speedups in `dev` reflect unoptimized Rust VM dispatch vs unoptimized Rust tight loops and will shift under `--release` (release benchmarking is left to centralized validation).
- **Clock granularity**: `std::time::now_ms()` returns integer milliseconds, so sub-millisecond candidate medians (`1.unary_int_add1` in Run A, `spectral_tv.rebuild`, `spc.imr_ranges`) floor to `0ms` and cannot yield a finite ratio without more reps or higher-resolution timing.
- **Host noise**: Measurements ran on a shared macOS host with concurrent background workloads and no CPU pinning; Run A vs Run B illustrates trial jitter (`max` spikes up to `79–86ms` on candidate and `229–716ms` on baseline under load).
- **Warmup & scope**: Each benchmark runs 1 warmup invocation and 9 timed trials in a single process. `lina-plgen` has 0 unit tests in-tree (compile-verified only).
