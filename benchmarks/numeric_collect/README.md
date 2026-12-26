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
5. **Other backends (`bcgen` / `jit` / `wasmgen` / `plgen`)**: Resolved for `wasmgen`, `bcgen`, and `jit` in the follow-up child commit below; remaining unexercised backend test harnesses are documented there.
6. **Shared-host timing noise**: Alternating AB/BA inner timings ran on an active shared macOS host (IQR up to `148–164ms` on `tree_preorder_scale`); VM op counts are strictly deterministic.

---

## Backend Parity & Fault-Order Follow-Up (Child Commit over `01c075d`)

Commit `01c075d` and both matched binaries (`lina-b2576ab` SHA-256 `0b57a5597f85acab7ae11cf6e439513b67cd49d5f542bcf17dfb244c45da0018`, `lina-01c075d` SHA-256 `ef69e2f993fe9e35eda1692bdd48070cfe5f42c9cadd625df7a8ff2d5c636cbe`) are preserved unchanged.

### 1. Confirmed `wasmgen` Regression on `01c075d` vs `b2576ab` — and Fix

- **Diagnosis**: Direct unchanged `for ... collect` functions (`squares`, `copy_ints`, `stencil`, `zeros`) emit `0` `Inst::BulkEval` on `b2576ab` (ordinary scalar `NewArray`/`ForNext`/`Push`/`GetIndex` IR supported by `wfull::emit_waffle_ir`), whereas `01c075d` emits `4` `Inst::BulkEval` instructions (`#0..#3`). Because `crates/wasmgen/src/wfull.rs:2104-2105` bails on `Inst::BulkEval { .. } => Err("bulk_eval".to_string())?;`, all 4 bodies (and any callers) regressed to skipped in `wasmgen` on `01c075d`.
- **Fix (preserving VM `BulkEval` savings untouched)**:
  - Added `native: Option<api::NativeId>` to `BulkStep::FloatBin` and `BulkStep::FloatUnary` and implemented `compile::expand_bulk_eval_body(body, bulk_plans)` in `crates/compile/src/ir/bulk.rs`, expanding single-driver `Inst::BulkEval` plans (`Range { inclusive }`, `Count`, `Array`, `SeqLen` plus `Scalar`, `IndexedArray`, `RefLen`) back into standard scalar `NewArray` + `ForNext` + `Push` + `GetIndex` + `CallNative` IR blocks while preserving checked `end + 1` inclusive overflow, `Phi` predecessor rewiring on block split, `locs`, and `kinds`.
  - Wired `compile::expand_bulk_eval_body` at the top of `crates/wasmgen/src/wfull.rs::emit_waffle_ir` before `analyze_body`, native import collection, and `wbody_full`, fixing every `emit_waffle_ir` caller without touching DSA or degrading VM bytecode.
  - Unexpandable multi-array / `Gather` plans stay unexpanded and continue to hit `wfull.rs:2105` `Err("bulk_eval")` cleanly.

### 2. Real `bcgen` Typed-Array Parity Bug Found & Fixed

- Running the new `bulk_collect_parity` fixture in `crates/bcgen-test` immediately caught that `crates/bcgen/src/lib.rs` only matched `Val::Array` (omitting `Val::IntArray | Val::FloatArray` returned by `BulkEval`) in `Op::Len`, `Op::Push`, `Op::GetField`, and `Op::SetField` — failing with `len: Array(...) has no length` when iterating a `BulkEval` result inside a `bcgen`-compiled body.
- Added `Val::IntArray(a) | Val::FloatArray(a)` arms in `crates/bcgen/src/lib.rs` (and switched `Op::Push` to `seq_push` with the frozen check) matching `vm::vm` and `vm::bc::jit`.

### 3. Bounded Controls: Inclusive Endpoint Overflow & First-Fault vs Allocation Order

- **First-fault vs allocation order (`crates/vm/src/bulk.rs`)**: On `01c075d`, `ctx.check_alloc_n(out_len, 8)?` ran before any lane executed, so e.g. `for i in 0..1048576 collect (10 ÷ i)` or `for i in 0..1048576 collect xs[i]` (with `xs = []`) under `set_mem_budget(1 << 20)` returned `TooLarge` instead of `DivByZero`/`IndexOutOfBounds` as scalar `b2576ab` does. Updated `exec_bulk_eval` so when `check_alloc_n` fails with `TooLarge` on a potentially faulting plan (`plan_can_fault(plan)`), it probes up to `out_len.min(max_elems).min(131_072)` lanes with zero heap allocation so earlier arithmetic/shift/bounds faults win over `TooLarge`, while non-faulting huge ranges still fail in O(1) with `TooLarge`.
- **Inclusive endpoint overflow**: Verified exact parity with scalar `For::emit` (`end.checked_add(1)`) across `5..=i64::MAX` (overflow), `i64::MAX..=i64::MAX` (overflow), `(i64::MAX-2)..=(i64::MAX-1)` (succeeds with 2 elements), and `i64::MAX..=(i64::MAX-1)` (succeeds with `[]` without evaluating body).

### 4. Focused Backend Parity & Verification Results

All builds and tests ran with existing `CARGO_TARGET_DIR`, `CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0`, normal DSA `tools/build-lock --cpus 2 --mem 4G`, `DSA_LOCK_DISKPRUNE=/usr/bin/false`, `--offline --locked -j2`, zero pruning, and zero broad builds:

| Target | Result | Key Coverage |
| --- | --- | --- |
| `lina-compile --lib` | **93/93 passed** | Includes 3 unit tests for `expand_bulk_eval_body` (inclusive `end + 1`, branches, `Phi` rewiring, `Gather`/multi-array guard) |
| `lina-vm --lib` | **4/4 passed** | VM core unit suite |
| `lina-library --test it bulk_lift` | **18/18 passed** | Includes `for_collect_inclusive_endpoint_overflow_and_boundary_controls` and `for_collect_first_fault_precedes_allocation_budget_error` |
| `lina-bcgen-test --test parity` | **18/18 passed** | Includes `bulk_collect_parity` (proves `Op::BulkEval` executed in bcgen bodies, typed-array `Len` parity, inclusive upper bounds, stencil, fallback) |
| `lina-jit --lib` | **12/12 passed** | Includes `for_collect_bulk_eval_jit_parity_and_fault_controls` (Cranelift JIT vs VM parity for normal `for..collect`, inclusive overflow, and first-fault vs allocation order under 1 MB budget) |
| `lina-wasmgen --lib` + standalone `emit_waffle_ir` probe | **built & verified** | 10 `for..collect` functions (`bulk_eval_in_ir=10`, `emitted_bodies=13`, `wasm_bytes=15471`, `user_skips=0`, `wasmparser::validate` OK) + negative control (`Gather` -> `neg_ctrl_bulk_eval_skips=1`). Regression test also added to `crates/wasmgen/tests/emit_waffle.rs`. |
| Unchanged witness op-savings check (`child` vs `01c075d` vs `b2576ab`) | **exact match with `01c075d`** | `bulk_lift_bench.lina`: `6263 → 1256 → 1256`; `spectral-tv`: `76769 → 54173 → 54173`; `tree-kit`: `680 → 636 → 636`; `cpm-kit`: `31020 → 29484 → 29484`; `wave-kit`: `6109645 → 6086311 → 6086311` |

### 5. Documented Unexercised Backend Coverage

- **`cargo test -p lina-wasmgen --test emit_waffle` (Wasmtime harness)**: Not executed via Cargo because `crates/wasmgen/Cargo.toml` lists `lina` (with default features: `polars`, `burn`, `darkly`, `xlsx`, `parquet`, `http`, `sqlite`, `archive`) and `wasmtime` in `[dev-dependencies]`, which would trigger a broad workspace build. Real Wasm execution parity is instead verified via local Node.js `WebAssembly` below (Section 6).
- **`cargo test -p lina-jit-test --test it`**: Not executed for the same `[dev-dependencies]` (`lina` default features) reason; Cranelift JIT compilation and runtime parity against the VM were executed directly via `cargo test -p lina-jit --lib`.
- **`lina-plgen` (pliron/MLIR) and `wasm32` target builds**: Not built or exercised in this focused run.
- **DSA host callers (`host/eval/src/wgame.rs`, `host/eval/src/jit.rs`)**: Not rebuilt (DSA worktree kept completely untouched); both invoke `lina_wasmgen::wfull::emit_waffle_ir` directly and inherit the expansion automatically when Lina is pinned.

---

## Real Wasm Runtime Execution Parity via Node.js `WebAssembly` (Child Commit over `69d976f`)

Commit `69d976f` (as well as `01c075d`, `b2576ab`, and both matched baseline binaries) is preserved unchanged.

### 1. Reproducible Probe & Strict Import Contract

- **Emission & VM oracle**: `benchmarks/numeric_collect/wasm_exec_probe.rs` compiles each Lina test module via `Vm::compile_parts_ir` with `library::std`, runs the matched native VM to record exact element values/order (or fault message), emits Wasm via `lina_wasmgen::wfull::emit_waffle_ir` (`MathNatives` inline math + declared return classes matching `crates/wasmgen/tests/emit_waffle.rs`), validates with `wasmparser::validate`, and writes `.wasm` files plus `manifest.json`.
- **Execution runner**: `benchmarks/numeric_collect/wasm_exec_run.mjs` executes every emitted module under local Node.js `v26.12.1` `WebAssembly.Instance` with bounded timeouts (`perl -e 'alarm ...'`) and **explicit import failure**:
  - Only `env` imports are accepted (`__pause`/`__fuel` globals if present, `echo`, allowlisted real math host functions `int::abs`/`float::{sin,cos,tan,exp,ln,pow,ceil,round}`, and unused declaration imports for std prelude `__contract_fail` and inlined `MathNatives` ops that throw if ever invoked at runtime).
  - Any unknown module, global, or native import throws immediately (verified by a dedicated negative guard module importing `env.n999999_i_i`).
  - For every value case, verifies **both** the exact `echo` element stream from `emit_all()` (plus clean `__raised_k == 0`, `__catching == 0`) **and** a direct linear-memory `TAG_ARRAY` header + element decode from `run_case()` against the matched native VM.
- **One-command reproduction** (after `cargo build --offline --locked --no-default-features -p lina-wasmgen -p lina-library -p lina-vm --lib -j2`):
  ```sh
  benchmarks/numeric_collect/run_wasm_exec_probe.sh
  ```
- **Saved machine-readable results**: `benchmarks/numeric_collect/wasm_exec_results.json`.

### 2. Real Silent Data-Corruption Bug Caught & Fixed by Wasm Execution

- Executing `trap_int_abs_min_overflow` (`let xs = [-5, -9223372036854775807 - 1, 7]; for x in xs collect x.abs()`) on `69d976f` revealed a real silent data-corruption bug that `wasmparser::validate` alone could not detect:
  - When `UnaryOp::Positive` (`x.abs()`) or `UnaryOp::Negative` (`-x`) operated on a `GetIndex` `K::Word` operand and fed `Push` (`K::Word`), `wrt.rs::analyze_body` ignored `body.kinds` and `wfull.rs:2172` fell back to `.unwrap_or(K::Float)`, emitting `f64.abs` / `f64.neg` on raw `i64` bits (`[-5, i64::MIN, 7]` silently produced `[9223372036854775803, 0, 7]` without trapping on `i64::MIN`!).
- **Fix**: Updated `crates/wasmgen/src/wrt.rs` (operand `need` + producer `snap_mask` for `UnaryOp::Negative | UnaryOp::Positive`) and `crates/wasmgen/src/wfull.rs` (`emit_unary`) to consult `body.kinds.get(&iid)` (`OperandKind::Int => K::Int`, `OperandKind::Float => K::Float`) before falling back.

### 3. Execution Parity Summary (`28/28` Passed, `0` Failed on Node `v26.12.1`)

| Category | Cases Verified | Result |
| --- | --- | --- |
| Value + order parity (`echo` + direct `TAG_ARRAY` memory read) | `squares` (8), `inclusive_nonzero_start` (`3..=7`, `-2..=2`, near-`i64::MAX`, 12), `empty_ranges` (6 empty forms, 3 sentinels), `copy_int_unaliased` (8), `copy_float_affine` (4), `stencil_boundary_selection` (5), `float_fill` (`0.0`, `-1.25`, `SeqLen` `2.5`, 10), `trig_and_math` (`sin`/`cos`/`pow`/`ln` + inlined `abs`/`sqrt`/`max`/`min`, 13), `trig_tan_exp` (4), `nested_branches` (10), `two_collects_one_fn` (12), `count_and_helper_inline` (7), `int_minmax_abs_and_bitwise` (17), `int_array_neg_and_abs` (8), `float_array_neg_and_abs` (8), `int_div_float_and_rounding` (13) | **16/16 exact parity** (bit-exact for ints and deterministic floats; `<= 1e-12` for host `Math.*` transcendentals) |
| Checked overflow & fault traps | `trap_inclusive_overflow`, `trap_inclusive_max_self`, `trap_int_add_overflow`, `trap_int_sub_overflow`, `trap_int_mul_overflow`, `trap_int_abs_min_overflow`, `trap_int_neg_min_overflow`, `trap_div_by_zero`, `trap_mod_by_zero`, `trap_index_oob`, `trap_neg_index_oob` | **11/11 trapped in Wasm** matching VM fault |
| Pre-existing `wasmgen` gap control | `gap_shift_oob_bulk_vs_scalar` (`1 << i` for `62..65`) | **Expanded `BulkEval` matches scalar `wasmgen` identically** (`["4611686018427387904","-9223372036854775808","1"]`); see Unsupported / Pre-existing Gaps below |
| Negative controls & import guard | Unexpandable `Gather` plan (`neg_ctrl_bulk_eval_skips=2`), strict unknown-import rejection (`env.n999999_i_i`), `mustNeverCall` trap on `__contract_fail` & inlined `float::{abs,min,max,floor}` | **All passed** |

Focused regression controls re-run after the `wrt.rs`/`wfull.rs` fix under DSA `tools/build-lock --cpus 2 --mem 4G` (`-j2`, `DSA_LOCK_DISKPRUNE=/usr/bin/false`):
- `lina-compile --lib`: **93/93 passed**
- `lina-library --test it bulk_lift`: **18/18 passed**
- `lina-bcgen-test --test parity`: **18/18 passed**
- `lina-jit --lib`: **12/12 passed**

### 4. Unsupported & Pre-Existing Gap Cases

- **Out-of-range bit shifts (`BitShiftLeft` / `BitShiftRight`, pre-existing in `crates/wasmgen/src/wfull.rs:2917-2930`)**: On `69c8f68`, `wfull.rs` lowered `<<` / `>>` directly to Wasm `i64.shl` / `i64.shr_s` (mod-64 masked per WebAssembly spec) without trapping (original `69c8f68` evidence preserved verbatim in `benchmarks/numeric_collect/wasm_exec_results_69c8f68.json`). Resolved in `#746` (`benchmarks/wasm_shifts/README.md`): `wfull.rs` now guards integer shifts with `(count as u64) >= 64` traps, and `gap_shift_oob_bulk_vs_scalar` now verifies that both expanded `BulkEval` and `scalar_control` trap in Wasm matching the VM.
- **Unexpandable `BulkEval` plans (`Gather`, multi-array broadcast)**: Intentionally remain on `wfull.rs:2105`'s `Err("bulk_eval")` skip path (verified by `neg_ctrl_bulk_eval_skips=2`).
- **Host-dependent float transcendentals (`sin`/`cos`/`tan`/`exp`/`ln`/`pow`) and `ceil`/`round`**: Emitted as typed `env.n{id}_*` imports (inlined `MathNatives` currently covers `abs`, `min`, `max`, `floor`, `clamp`, `to`, `to_int`); hosts must supply them (and `round` must round ties away from zero to match Rust `f64::round`).
- **`int::pow` (`^`)**: Not lowered into `BulkEval` and not inlined by `wasmgen`; falls back cleanly to scalar + host import `int::pow` (outside the probe's strict import allowlist).
