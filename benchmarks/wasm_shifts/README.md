# Wasmgen Integer Shift Parity Record (`#746`)

This record documents the confirmed WebAssembly vs native VM divergence for integer bit shifts (`<<` / `>>`) identified in `#735` (`69c8f68`), its narrow fix in `crates/wasmgen/src/wfull.rs`, reproducible Node.js `WebAssembly` execution evidence before and after the fix, and remaining documented limits.

## Root Cause

- **Native VM semantics (`crates/compile/src/ir/ops.rs::BinOp::eval_int`, `crates/vm/src/bulk.rs::eval_int_bin`)**:
  - `BitShiftLeft` (`<<`) and `BitShiftRight` (`>>`) convert the shift count `b: i64` to `u32` and apply `a.checked_shl(s)` / `a.checked_shr(s)`, returning `RtErr::InvalidShift` (`"shift amount out of range"`) whenever `b < 0` or `b >= 64` (including `64`, `65`, `-1`, `-64`, `2^32`, `i64::MAX`, `i64::MIN`, and regardless of whether LHS is `0`, positive, or negative).
  - For valid counts `0 <= b < 64`, `<<` performs 64-bit two's complement left shift (`wrapping_shl`, no overflow trap on shifted-out high bits) and `>>` performs 64-bit signed arithmetic right shift (`wrapping_shr`).
- **Pre-fix `wasmgen` behavior on `eb21b35` (`crates/wasmgen/src/wfull.rs:2922`)**:
  - `emit_bin` lowered `BinOp::BitShiftLeft` and `BinOp::BitShiftRight` directly to raw WebAssembly `i64.shl` and `i64.shr_s` with no shift-count check.
  - Per the WebAssembly specification, `i64.shl` and `i64.shr_s` silently mask the shift count `mod 64` (`count & 63`), so invalid counts returned bogus wrapped values instead of trapping (e.g. `1 << 64 == 1`, `1 << -1 == -9223372036854775808`, `1 << 4294967296 == 1`, `256 >> -1 == 0`) in both scalar functions and expanded `for..collect` (`BulkEval`) loops.

## Narrow Fix

- **`crates/wasmgen/src/wfull.rs` (`emit_bin`, `OperandKind::Int`)**:
  - Split `BinOp::BitShiftLeft | BinOp::BitShiftRight` out from the pure bitwise `BitAnd | BitOr | BitXor` arm.
  - **Constant RHS (`self.imm(r, OperandKind::Int) == Some(c)`)**:
    - Valid `(c as u64) < 64`: emits `cmp_imm` (`i64.const c; i64.shl` / `i64.shr_s`) with zero runtime check overhead.
    - Invalid `(c as u64) >= 64`: emits `WOp::Unreachable` (with dummy `k64(0)` for SSA record consistency, matching `checked_int_imm` for `÷ 0` / `mod 0`), so taken paths trap while untaken branches and empty loops validate and never trap.
  - **Dynamic RHS**:
    - Checks `WOp::I64GeU(b, 64)` — a single unsigned 64-bit compare that catches all negative counts (`b < 0`), counts `>= 64`, and values above `u32::MAX` (such as `4294967296 = 2^32`, which would silently alias `0` under an `i32` wrap) — and calls `self.trap_if(bad)` before emitting `WOp::I64Shl` or `WOp::I64ShrS`.
- **`crates/wasmgen/src/lib.rs`**:
  - Documented the out-of-range integer shift trap (`unreachable` matching `RtErr::InvalidShift`) alongside checked integer arithmetic and division/modulo by zero.

## Preserved Baseline vs Post-Fix Execution Evidence

All Wasm modules were emitted via `lina_wasmgen::wfull::emit_waffle_ir`, validated with `wasmparser::validate`, and executed in local Node.js `v26.12.1` `WebAssembly` with strict unknown-import rejection (zero silent stubs) against the matched native VM oracle:

| Artifact | Commit / State | Result |
| --- | --- | --- |
| `benchmarks/numeric_collect/wasm_exec_results_69c8f68.json` | Preserved original `#735` (`69c8f68`) baseline evidence | `28/28` with `gap_shift_oob_bulk_vs_scalar` documenting `["4611686018427387904","-9223372036854775808","1"]` masked shift control |
| `benchmarks/wasm_shifts/baseline_eb21b35_results.json` | Pre-fix `eb21b35` shift matrix capture (`--allow-divergence`) | **6/36 matched VM, 30/36 diverged** (all 6 valid groups bit-exact across 512 elements; all 30 invalid boundary/direction/sign/scalar/collected/trap-order cases silently wrapped instead of trapping) |
| `benchmarks/wasm_shifts/fixed_results.json` | Post-fix (`local/wasm-shifts-746`, expanded with self-shift, `Phi` count, nested shifts, side-effect order, and discarded-statement controls) | **46/46 matched VM, 0 diverged** (7 valid groups = 548 elements bit-exact in both `echo` and linear-memory `TAG_ARRAY`; 39 invalid/trap-order cases all trapped with `unreachable` matching VM `RtErr::InvalidShift`, including exact prefix echoes and `scalar_control` parity; strict import guard passed) |
| `benchmarks/numeric_collect/wasm_exec_results.json` | Post-fix `#735` regression suite | **28/28 passed, 0 failed** (`gap_shift_oob_bulk_vs_scalar` now verifies both expanded `BulkEval` and `scalar_control` trap in Wasm matching VM; `neg_ctrl_bulk_eval_skips=2`) |

### Reproducing Locally (Zero Wasmtime / Zero Default-Feature Builds)

```sh
CARGO_INCREMENTAL=0 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_TEST_DEBUG=0 \
  cargo build --offline --locked --no-default-features \
    -p lina-wasmgen -p lina-library -p lina-vm --lib -j2

benchmarks/wasm_shifts/run_wasm_shift_probe.sh
benchmarks/numeric_collect/run_wasm_exec_probe.sh
```

## Documented Limits & Remaining Gaps

1. **Trap payload vs `RtErr::InvalidShift`**: Consistent with `crates/wasmgen/src/lib.rs`'s existing contract for `IntegerOverflow`, `DivByZero`, and `ModByZero`, Wasm halts via an `unreachable` trap rather than returning a structured `RtErr::InvalidShift` error string.
2. **Compile-time `const` shift folding (`crates/solve/src/utils/reduce.rs:220-226`)**: `const X = 1 << 64;` reduces via `wrapping_shl`/`wrapping_shr` during compile-time constant evaluation, so **both** the native VM and Wasm receive constant `1` (empirically verified: `VM=OK(Int(1))`, `WASM=OK:1`). This is left untouched to keep `#746` narrowly scoped to `wasmgen` runtime divergence.
3. **Explicit wrapping bit operations (`std::bits::{shl, ushr}`)**: `std::bits::shl` and `std::bits::ushr` are explicitly wrapping/unsigned native functions, distinct from the checked `<<` / `>>` integer operators.
4. **Unexercised Wasmtime harness & other backends**: `cargo test -p lina-wasmgen --test emit_waffle` was intentionally not built locally because `crates/wasmgen/Cargo.toml` `[dev-dependencies]` pulls in `wasmtime` and default-feature `lina` (`polars`, `burn`, `darkly`, etc.). Real Wasm execution parity was verified via local Node.js `v26.12.1` `WebAssembly` and `wasmparser::validate`; `lina-plgen` and `wasm32` target builds were not exercised.
5. **Unrelated pre-existing `wasmgen` divergences**: `i64::MIN % -1` (returns `0` in Wasm vs overflow in VM, documented in `crates/wasmgen/src/lib.rs`) remains out of scope.
