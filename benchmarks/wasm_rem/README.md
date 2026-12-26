# Signed Integer Remainder Parity Record (`#758`)

This record documents confirmed unsound octagon trap elision and backend divergence for signed 64-bit integer remainder (`mod` / `%`) across `lina-solve`, `lina-bcgen`, and `lina-wasmgen` relative to `#749` checked VM semantics (`02d81ec`), their narrow fixes, reproducible before/after evidence, and remaining documented gaps.

## Root Causes

1. **Unsound octagon proof elision (`crates/solve/src/octagon.rs`)**:
   - `EvaluationOp::Modulo` and `EvaluationOp::Div | EvaluationOp::Obelus` marked operations as `CheckedOp::Proved` based solely on `non_zero` (`lo > 0 || hi < 0`), without ruling out the checked signed overflow pair `(i64::MIN, -1)`.
   - Consequently, every `x mod -1`, `x mod d` with `d: int where it < 0` / `-5 <= it <= -1` / `it == -1`, and `if d < 0 { x mod d }` was marked `Proved` even when `x` was unbounded (`i64::MIN` reachable).
   - In addition, `Octagon` never projected out (`forget`) variables on `StmtKind::Assignment`, `StmtKind::Let` shadowing, or mutations inside nested `Block` / `If` / `Match` / `For` / `While` / `Loop` / `Closure` expressions, causing stale proofs on reassigned divisors (`let d = 2; d = 0; x mod d`), `while`-decremented divisors hitting `0`, and reassigned/shadowed dividends (`let a = 1; a = x; a mod -1`).
2. **`bcgen` panics and compile failures (`crates/bcgen/src/lib.rs`)**:
   - `Op::ModInt` and `Op::ModIntImm` emitted raw Rust `{a} % b` / `{a} % {val}i64`. On `i64::MIN % -1`, raw `%` panics the host thread instead of returning `Err(RtErr::IntegerOverflow)` with `*io.op_ip = offset` to match `#749` VM semantics.
   - `Op::ModIntImm` with `val == 0` emitted `{a} % 0i64`, which fails `rustc` compilation under deny-by-default `unconditional_panic` even when guarded in an untaken branch (`if false { x mod 0 } else { x + 1 }`).
3. **`wasmgen` `i64::MIN % -1` divergence (`crates/wasmgen/src/wfull.rs`)**:
   - `checked_int` and `checked_int_imm` lowered `BinOp::Mod` directly to raw WebAssembly `i64.rem_s`.
   - Per the WebAssembly specification, `i64.rem_s(i64::MIN, -1)` returns `0` instead of trapping, diverging from native VM `RtErr::IntegerOverflow` in scalar functions, immediate `-1` remainders, and expanded `for..collect` (`BulkEval`) loops.

## Narrow Fixes

- **`crates/solve/src/octagon.rs`**:
  - Added `Octagon::proves_div_rem_safe(lhs, rhs)` requiring both non-zero divisor (`b > 0 || b < 0`) and overflow impossibility (`b > 0`, `b <= -2`, or `a > i64::MIN`), used for `EvaluationOp::Modulo` and `EvaluationOp::Div | EvaluationOp::Obelus`.
  - Added `Octagon::forget(x)` (sound DBM projection after `close()`) and invalidated reassigned/shadowed variables across `Let`, `Assignment`, `Block`, `If`, `Match`, `For`, `While`, `Loop`, and `Closure`.
- **`crates/bcgen/src/lib.rs`**:
  - `Op::ModInt`: when `proved`, emits `a.wrapping_rem(b)`; when unproved, checks `b == 0 -> Err(RtErr::ModByZero)` and `a.checked_rem(b) -> Err(RtErr::IntegerOverflow)`, setting `*io.op_ip = offset`.
  - `Op::ModIntImm`: for `val == 0`, evaluates `a` (preserving `bin_cold_imm_int` on non-Int) and returns `Err(RtErr::ModByZero)` without emitting `% 0i64`; for `val == -1 && !proved`, uses `a.checked_rem(-1i64) -> Err(RtErr::IntegerOverflow)`; for `proved || val != -1`, uses `a.wrapping_rem(val)`. Added `unreachable_code` to generated body `#[allow(...)]`.
- **`crates/wasmgen/src/wfull.rs` & `crates/wasmgen/src/lib.rs`**:
  - `checked_int` (`BinOp::Mod`, `!proved`): traps (`unreachable`) on `a == i64::MIN && b == -1` before `WOp::I64RemS` (preserving `b == 0` remainder-by-zero trap).
  - `checked_int_imm` (`BinOp::Mod`, `v == -1 && !proved`): traps (`unreachable`) on `a == i64::MIN` before `WOp::I64RemS`; `v == 0` keeps `WOp::Unreachable`; `v != 0 && v != -1` keeps zero-overhead `WOp::I64RemS`.
  - Updated the module doc comment in `crates/wasmgen/src/lib.rs`.

## Reproducible Before vs After Evidence

All Wasm modules were emitted via `lina_wasmgen::wfull::emit_waffle_ir`, validated with `wasmparser::validate`, and executed in local Node.js `v26.12.1` `WebAssembly` with strict unknown-import rejection against the matched native VM oracle:

| Artifact / Suite | State | Result |
| --- | --- | --- |
| `benchmarks/wasm_rem/baseline_02d81ec_results.json` | Pre-fix `02d81ec` (`--allow-divergence`) | **14/31 matched VM, 17 diverged** (all 17 `MIN % -1` cases silently returned `0` / ran post-trap echoes; `proved_mods=1` unsoundly set on `mod -1`, `d < 0`, `-5 <= d <= -1`, `d == -1`, `if d < 0`, reassigned/shadowed LHS, reassigned `d = 0`, and `while`-decremented `d`) |
| `benchmarks/wasm_rem/fixed_results.json` | Post-fix `local/rem-parity-758` (`--check-proofs`) | **31/31 matched VM, 0 diverged** (228 valid elements bit-exact in echo + `TAG_ARRAY`; all 26 trap/prefix cases matched VM; all unsafe `proved_mods` dropped to `0`; all 4 safe dependent refinements kept `proved_mods=4`; `valid_scalar_imm_matrix` kept 5 safe literal proofs and dropped `-1`; strict import guard passed) |
| `cargo test --offline --locked --no-default-features -p lina-solve --lib -j2` | Post-fix | **1260 passed, 0 failed** (incl. 4 new octagon `proves_div_rem_safe`, `forget`, refinement, and mutation regressions) |
| `cargo test --offline --locked --no-default-features -p lina-compile --lib -j2` | Post-fix | **95 passed, 0 failed** |
| `cargo test --offline --locked --no-default-features -p lina-vm --test it -j2 -- expressions::` | Post-fix | **68 passed, 0 failed** |
| `cargo test --offline --locked --no-default-features -p lina-bcgen-test --test parity -j2` | Post-fix | **19 passed, 0 failed** (incl. `rem_parity` with 13 entries, zero delegation, exact VM parity on valid/overflow/zero/octagon/mutation cases) |
| `benchmarks/wasm_shifts/run_wasm_shift_probe.sh` | Post-fix regression (`#746`) | **46/46 matched VM, 0 diverged** |

### Reproducing Locally (Zero Wasmtime / Zero Default-Feature Builds)

```sh
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo build --offline --locked --no-default-features \
    -p lina-wasmgen -p lina-library -p lina-vm -p lina-bcgen --lib -j2

CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo test --offline --locked --no-default-features -p lina-solve --lib -j2
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo test --offline --locked --no-default-features -p lina-bcgen-test --test parity -j2

benchmarks/wasm_rem/run_wasm_rem_probe.sh --check-proofs
benchmarks/wasm_shifts/run_wasm_shift_probe.sh --out-json /tmp/shifts_check.json
```

## Documented Limits & Remaining Gaps

1. **Trap payload vs `RtErr::IntegerOverflow`**: Consistent with `crates/wasmgen/src/lib.rs`'s existing contract for checked arithmetic, division/modulo by zero, and out-of-range shifts, Wasm halts via an `unreachable` trap rather than returning a structured `RtErr::IntegerOverflow` payload.
2. **Unexercised Wasmtime & native JIT/plgen test harnesses**: `cargo test -p lina-wasmgen --test emit_waffle` was intentionally not built locally because `crates/wasmgen/Cargo.toml` `[dev-dependencies]` pulls in `wasmtime` and default-feature `lina`. `lina-jit-test` and `lina-plgen` were not built or modified; however, both `jit` and `plgen` already route unproved `MIN % -1` through `estep` (matching VM `#749`) and benefit directly from the upstream `solve::octagon` soundness fix so `is_proved(off)` is no longer set on unsafe `mod` / `~/` operations.
3. **Float remainder & `i64` octagon domain cap**: Float `%` (`OperandKind::Float`) does not trap and is unchanged. Octagon bounds near `i64::MIN` / `i64::MAX` (`|k| > i64::MAX / 2`) degrade conservatively to unbounded (`CheckedOp::Checked`) because the DBM encodes unary bounds as `2 * k`.
4. **Cross-function / array-length mutation in octagon**: `Octagon::forget` now soundly invalidates direct local assignments, shadowing, and nested block/branch/loop/closure assignments within `check_fn`; interprocedural aliasing or `arr.push`/`arr.pop` length mutations in `octagon.rs` remain outside the scope of `#758`.
