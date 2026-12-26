# Native Bulk `f64` Array Math in `lina-library`

This note specifies the standard-library native numeric operations added to
`[float]` (`crates/library/src/methods/array_num.rs`), grounded in Graydon
Hoare's *Vectorized Interpreters: MRT for PL* (2023) and the Memex workload
study (`docs/devlog/vector-interpreters-workloads.memex` at `d3a11a55b`).

No compiler, solver, IR, bytecode, JIT, or VM lowering code was changed. Every
operation is a pure `#[native]` method (`#[effects()]`) executing through
existing `CallNative` dispatch across VM, Cranelift JIT, bytecode, Pliron, and
WASM backends.

## 1. Existing API Audit (`643719c`)

Before adding methods, we audited `crates/library/src/methods/array.rs`,
`crates/library/src/array_ops.lina`, `crates/library/src/std_lib/math.rs`, and
`crates/library/src/std_lib/tensor.rs`:

- **Existing native $O(1)$-dispatch ops on `[float]`:** `sum` (compensated
  `fsum`), `min`, `max`, `product`, `dot` (`⋅`), `inf`, `sup`, `argsort`,
  `sorted`, `reorder`, `replicate`, `slice` / `slice_from` / strided `slice(a, b, step)`,
  `array::new_filled`, gather `xs[idx]`, mask `xs[mask]`, scatter-add
  `xs[idx] += vals`.
- **Reserved operators and names (untouched):**
  - On `[T]`, `+` / `add` / `union` and `-` / `sub` / `minus` carry Z-set
    append/concat/removal semantics. Elementwise arithmetic therefore uses
    explicit names (`add_elem`, `sub_elem`, `mul_elem`, `div_elem`) rather than
    repurposing `+`/`-` or introducing new syntax.
  - `std::tensor` provides elementwise math and `matmul`, but uses `f32`
    storage, which introduces $> 10^{-7}$ error on `spectral-tv` and breaks
    `check residual < 1e-8`.
  - Scatter-add over `iota(n)` allocates or inspects an index array and cannot
    express `out[i] += coeff * row[i]` without allocating a temporary scaled
    copy per band.
- **Naming consistency with `array.rs`:** Imperative verbs on `[T]` mutate in
  place (`reverse`, `shuffle`, `reorder`, `scale`, `add_scaled`) and return
  `()`. Past participles and pure math operations return a new value
  (`reversed`, `shuffled`, `sorted`, `scaled`, `add_elem`, `sub_elem`,
  `mul_elem`, `div_elem`, `add_scalar`, `clamp_elem`, `diff`, `abs_sum`,
  `abs_diff_sum`).

## 2. Native `[float]` Surface and Contracts

All 12 methods take and return ordinary `[float]` lists via a zero-copy
`FloatSeq<'gc>` handle that borrows `ArrayStore::Floats` and contiguous
(`step == 1`) `ArrayStore::View` slices directly without boxing into `Val`.

| Method | Signature | Mutates | Semantics |
| --- | --- | --- | --- |
| `add_scaled` | `([float], float, [float]) -> ()` | Yes (`index: 0`) | In-place `self[i] = self[i] + (scale * other[i])` with separate `f64` multiply and add rounding |
| `scale` | `([float], float) -> ()` | Yes (`index: 0`) | In-place `self[i] *= factor` |
| `scaled` | `([float], float) -> [float]` | No | Returns `[self[i] * factor]` |
| `add_elem` | `([float], [float]) -> [float]` | No | Returns `[self[i] + other[i]]` |
| `sub_elem` | `([float], [float]) -> [float]` | No | Returns `[self[i] - other[i]]` |
| `mul_elem` | `([float], [float]) -> [float]` | No | Returns `[self[i] * other[i]]` |
| `div_elem` | `([float], [float]) -> [float]` | No | Returns `[self[i] / other[i]]` (IEEE-754 `f64`) |
| `add_scalar` | `([float], float) -> [float]` | No | Returns `[self[i] + delta]` |
| `clamp_elem` | `([float], float, float) -> [float]` | No | Returns `[self[i].clamp(lo, hi)]` |
| `diff` | `([float]) -> [float]` | No | Returns `[self[i] - self[i - 1]]` for `i in 1..len` |
| `abs_sum` | `([float]) -> float` | No | Compensated L1 norm `∑ \|self[i]\|` (`crate::fsum`) |
| `abs_diff_sum` | `([float], [float]) -> float` | No | Compensated L1 distance `∑ \|self[i] - other[i]\|` (`crate::fsum`) |

### Rounding Contract

- `add_scaled` explicitly evaluates `let prod = scale * src[i]; dst[i] += prod;`
  in `f64`, never `f64::mul_add` (FMA) and never `f32`. Constructive witness
  tested in Rust and Lina: with `a = 1.0 + float::EPSILON` and
  `acc = -(1.0 + 2.0 * float::EPSILON)`, separate multiply-then-add yields
  exact `0.0` while FMA yields $2^{-104} \neq 0.0$.
- In spectral TV band reconstruction (`rebuild`), the hot loop becomes:
  ```lina
  let out = dc[0..];
  for k in 1..(bands.len() + 1) {
      let weight = if k >= lo && k <= hi { g } else { 1.0 };
      if weight == 0.0 { continue; }
      out.add_scaled(weight * k.to_float() * h2, bands[k - 1]);
  }
  ```
  This avoids `f32`, avoids index arrays, detaches the COW view `dc[0..]` once
  on the first write (leaving `dc` unchanged), and matches the scalar loop
  bit-for-bit (`0.0` error).
- `abs_sum` and `abs_diff_sum` use Neumaier compensated summation
  (`crate::fsum`), consistent with `sum_float` and `dot_float`
  (`lina.agg.compensated`).

### Lengths, Aliasing, Empty Inputs, and Guards

- **Lengths:** Binary array methods (`add_scaled`, `add_elem`, `sub_elem`,
  `mul_elem`, `div_elem`, `abs_diff_sum`) require `self.len() == other.len()`.
  Mismatches fail with `RtErr::Custom("<op>: lists have <a> and <b> elements")`
  before mutating `self`. `diff` returns `[]` for lengths `0` and `1`.
- **Empty inputs:** All `[float]` empty representations (`[]`,
  `array::new_filled(0.0, 0)`, empty slices `xs[0..0]`) are accepted:
  - `add_scaled` / `scale` on empty writable lists are no-ops; on frozen/const
    empty lists they fail with `RtErr::const_write()`.
  - Pure array-returning ops return `[]`.
  - `abs_sum` and `abs_diff_sum` return `0.0`.
  - `clamp_elem` validates `!(lo.is_nan() || hi.is_nan() || lo > hi)` even on
    empty lists, matching scalar `float.clamp`.
- **Aliasing and storage views:**
  - Direct self-aliasing (`xs.add_scaled(s, xs)`, `xs.add_elem(xs)`,
    `xs.abs_diff_sum(xs)`) is checked before mutably borrowing and executes
    without borrow conflict or extra copy, preserving bit-exact separate
    rounding.
  - COW views sharing an immutable base (`let out = dc[0..]; out.add_scaled(c, dc)`
    or overlapping slices `a = xs[0..4]`, `b = xs[2..6]`) detach `self` into an
    owned `ArrayStore::Floats` buffer without mutating `dc`, `xs`, or `b`.
  - Strided views (`step > 1`), compacted `ArrayStore::F32`, and demoted
    `ArrayStore::Vals` / `Val::Array` backings are all supported transparently.
- **Mutability guards:** `add_scaled` and `scale` submit
  `vm::api::NativeMutates { index: 0 }`, so the solver rejects mutating a list
  while iterating over it (`for x in xs { xs.add_scaled(...); }`), and runtime
  writes reject `const`/frozen lists with `RtErr::const_write()`.

## 3. Frozen `643719c` Baseline Measurements

Measured on the local MacBook using the frozen prebuilt CLI
(`~/orca/workspaces/dsa/lina-unified-validation/host/target/debug/lina`,
commit `643719c`) running `benchmarks/float_array/bench_scalar_baseline.lina`
(1 warmup + 9 trials, zero compiler warnings):

| Kernel | Scalar median `[min..max]` (IQR) | Notes |
| --- | --- | --- |
| `spectral_tv.rebuild(256x44, x20)` | 13 ms `[12..26]` (IQR 1 ms) | Isolated single call: 154,963 ops (including setup); ~58k ops/rebuild |
| `ppr.combine_delta(256, x200)` | 13 ms `[12..14]` (IQR 1 ms) | Two scalar `O(N)` loops per round (`r / deg`, `a*tele + b*next` + L1) |
| `spc.imr_ranges(20k, x10)` | 16 ms `[15..34]` (IQR 5 ms) | Scalar loop `(x[i] - x[i-1]).abs()` |
| `market.carrying_step(40x20, x100)` | 17 ms `[17..117]` (IQR 12 ms) | Scalar `S x B` diffusion loop |

Total baseline benchmark run: `821 ms`, `39,315,228` VM ops.

## 4. Gap Map: Reusable Library vs. Compiler Followups

Beyond `f64` array math, the five-workload study exposed four remaining
vectorization gaps. Each maps cleanly to either a reusable standard-library
native pass or a compiler/VM lowering followup:

| Gap | Workload evidence (`643719c`) | Reusable library path (no compiler edits) | Compiler / VM lowering followup |
| --- | --- | --- | --- |
| **Bitwise bulk ops on `[int]`** | `echo_reduce` spends 983k VM ops unpacking `word & mask` and `word >> bits` on 16k packed rows | Add `IntSeq<'gc>` native methods in `crates/library/src/methods/`: `bit_and_scalar`, `bit_or_scalar`, `bit_xor_scalar`, `shl_scalar`, `shr_scalar`, `ushr_scalar` (plus elementwise `bit_and_elem` / `bit_or_elem` / `bit_xor_elem`) directly over `ArrayStore::Ints\|U8\|U16\|U32\|I32\|Range\|View` | Lower pure lifted scalar bitwise functions (`lina.array.lift`) in `compile`/`vm`/`jit`/`wasmgen` to native vector kernels |
| **Segmented reductions & scans** | `xs.segmented_reduce(heads, \|a, b\| a + b)` takes 125,036 VM ops at $N = 10{,}000$ due to closure callbacks | Add native monoid reductions on `[int]` and `[float]` in `crates/library`: `segmented_sum`, `segmented_min`, `segmented_max` (taking `heads: [bool]` or CSR `offsets: [int]`) directly over `ArrayStore::Bits` / `Ints` / `Floats` | Specialize general closure `segmented_reduce` / `segmented_scan` when the closure is an associative primitive op in `compile` |
| **Grouping & dictionary encoding** | `xs.key()`, `xs.unique()`, `xs.index_of()`, `xs.membership()` in `array_ops.lina` take 220,135 VM ops at $N = 10{,}000$ | Replace `__list_key`, `__list_unique`, `__list_index_of`, `__list_membership` (and add `group_indices`) with native Rust routines in `crates/library` using `FxHashMap<vm::Key, usize>` plus a dense small-integer fast path over `U8`/`U16`/`U32` | None required for library calls; optional compiler fusion for `group_by` + reduction pipelines |
| **Dense graph indexing (CSR/COO)** | `search-rank-kit` `ppr` rebuilds COO/degree/active-index tables in scalar loops and gathers `r_scaled[edge_src]` before scatter-add | Build a small reusable `std` graph-index helper (CSR `offsets` from degrees via existing `sum_before` / exclusive prefix sum + scatter, `out_degrees`, and a generic `gather_scale_scatter_add` or `spmv` over `(offsets, targets, weights, x)`) composed from `IntSeq` + `FloatSeq` | Lower fused gather-op-scatter loops when `lina.array.lane-tree` extends into VM/JIT/WASM |
| **Multi-op expression fusion** | Chained bulk ops (e.g., `bv.add_scalar(-sv).mul_elem(w_row)`) still allocate one temporary `[float]` per stage | Keep in-place mutators (`add_scaled`, `scale`) for hot accumulators | Lower `lina.array.lane-tree` fused arithmetic trees in `compile`/`vm` (matching `host/tsgen/src/emit.rs`) and `lina.array.lift` pure scalar leaves to single-pass native kernels |

## 5. Centralized Validation Commands

Run these on a host with disk space above the build gate (separately from P0
repairs):

```sh
# 1. Unit tests for f64 slice kernels (including FMA-vs-separate-rounding witness)
cargo test -p lina-library --lib methods::array_num

# 2. Integration tests (parity, aliasing, COW views, lengths, empty, const/for guards, types)
cargo test -p lina-library --test it -- array_num::

# 3. Native doc-comment examples (exercises all 12 new doc blocks)
cargo test -p lina-library --test it -- doc_examples::

# 4. Stdlib image & lazy/eager parity
cargo test -p lina-library --test stdlib_image_parity
cargo test -p lina-library --test it -- lazy_std::

# 5. CLI fixture + side-by-side benchmark harness (after building lina-cli)
cargo build -p lina-cli
target/debug/lina run --time crates/library/tests/float_array_bulk.lina
target/debug/lina run --time benchmarks/float_array/bench_bulk_f64.lina
```
