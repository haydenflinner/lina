# Dependent Elaboration (First Slice)

This document describes the first practical slice of dependent elaboration in standalone Lina,
implemented on branch `haydenflinner/dependent-elab` (branched from `a4ffe1f` with `4f7d292` merged
cleanly).

## Design

Inspired by [`brendanzab/language-garden/elab-dependent`](https://github.com/brendanzab/language-garden/tree/main/elab-dependent),
the shared kernel in `crates/solve/src/depend/core.rs` separates core syntax (de Bruijn **indices**)
from its semantic domain (de Bruijn **levels**), uses bidirectional `check`/`infer` elaboration,
and compares types and indices by Normalization by Evaluation (NbE).

Key invariants:

- **No `Type : Type`.** Pure index sorts (`Nat`, `Int`, `Bool`, `Sym`, `Seq`, `Tuple`, `Record`,
  `FiniteSet`) live strictly below `Type0`. Universes ascend strictly `Type0 : Type1 : ... : Type4`
  (`MAX_UNIVERSE_LEVEL = 4`).
- **Bounded termination.** Evaluation, quotation, conversion checking, and first-order unification
  share an explicit `EvalBudget` (`DEFAULT_STEP_BUDGET = 1024`, `DEFAULT_DEPTH_CAP = 64`). Exceeding
  either returns `NormError` rather than diverging.
- **No fabricated static evidence.** Every tracked index carries `Evidence<T>` (`Static(T)` or
  `Dynamic { reason }`). Runtime-only dimensions, layouts, schemas, wire bytes, and column choices
  remain `Dynamic` and require runtime validation (`T!` / `?` / explicit guards).
- **Ordinary inference & caches preserved.** The pass runs as a post-solve step in
  `Solver::solve_all` right after `upgrade::check`, plus a 26-line `__rel_query` output-schema hook
  in `crates/solve/src/frames.rs`. `Ty`, `Prepared`, `StdResolutions`, `LINAEAV1`, and Capillary
  cache formats are unchanged.

## Modules

| File | Role |
| --- | --- |
| `crates/solve/src/depend/core.rs` | Stratified universes, de Bruijn core/NbE, bounded affine normalizer, unification with occurs check, bidirectional `ElabCtx` with rollback-DSU transitive equality, `Evidence<T>` |
| `crates/solve/src/depend/dsu.rs` | Pure native Rust union-by-size rollback DSU (`RollbackDsu` / `DsuCheckpoint`) with `O(log n)` `&self` `find`, `O(1)` checkpoints, and `O(delta)` rollback |
| `crates/solve/src/depend/shape.rs` | Shape inference and validation built on `core` (`matmul`, `dot`, `cat`, `stack`, `t`, `swap_dims`, `permute`, `unsqueeze`, `squeeze`, `flatten`, `reshape`, broadcasts, reductions, `slice`, `unfold`, `cumsum`) |
| `crates/solve/src/depend/view.rs` | External zero-copy schema validation for unchanged unannotated structs across `"capnp_rel"` and `"arrow_col"`, zero-dependency schema JSON parser, borrowing provenance, accessor checks |
| `crates/solve/src/depend/rel.rs` | Shared `query rel` output-schema inference, identifier validation (`[A-Za-z_][A-Za-z0-9_]*`), finite enum allowlist checking, SQLite `CREATE TABLE` DDL parser |
| `crates/solve/src/depend/mod.rs` | Type-directed AST pass wiring the three domains and recording `DependStats` |

## Three Runnable Examples

### 1. Symbolic Shapes (`examples/dependent/shapes.lina`)

- Infers concrete and symbolic output shapes for `matmul`, `cat`, `t`, and `reshape`
  (`x: [m, k], w: [k, n] => y: [m, n], yt: [n, m], doubled: [m + m, n]`).
- Proves affine equivalence (`a + b ≡ b + a`, `n * m ≡ m * n`) without concrete numbers.
- Discharges `if k == p` / `where k == p` equality guards.
- Rejects incompatible concrete shapes, rank-1 `matmul`, unguarded distinct rigid symbols,
  provably unequal offsets (`k` vs `k + 1`), incompatible `cat`/`reshape`/`permute`/`squeeze`/
  `slice`/`unfold`/broadcast, and negative dimensions.
- Keeps CLI dimensions from `sys::args()` dynamic and validated at runtime.

### 2. Zero-Copy External Schema Views (`examples/dependent/zero_copy_view.lina`)

- Uses an ordinary unannotated `struct Tick { seq: int, price: float, qty: int, sym: str }` with
  no `@archive`, derives, or annotations.
- Encodes and opens across **both** `"capnp_rel"` and `"arrow_col"` layouts at the use site.
- Validates static schema JSON/tuple definitions, struct field count/order/names/types/nullability,
  layout compatibility, `open_bytes_evolved` (`capnp_rel` only), and view accessors (`get_*`,
  `sum_int`, `sum_float`, `find_int`, `is_null`).
- Preserves zero-copy borrowing (`copied_bytes == 0`, `materialized_rows == 0`, `borrowed_reads > 0`).
- Keeps wire bytes explicitly fallible (`ZcView!`) and tests malformed bytes and dynamic layouts.

### 3. Shared Relational Output Schema (`examples/dependent/relational_schema.lina`)

- Runs one `query rel` over both `DataFrame` (Polars) and `Sqlite`.
- Infers closed output schema `{ label: str, total: int, peak: int }` directly into
  `rows.pull(...)` (`[str]!` / `[int]!`) and rejects typo'd columns (`NoSuchColumn`) statically.
- Checks finite enum-driven allowlists (`match by { By::Region => "region", ... }`) against static
  `table {}` and SQLite `CREATE TABLE` schemas.
- Preserves parameter binding, mandatory `Scoped.scope` tenant isolation, identifier checks, and
  runtime allowlist decoding for CLI controls.

## Compile-Time Cost

`Solver::depend_stats()` reports `DependStats`:

- `bindings_tracked`: pure index bindings recorded in the pass.
- `calls_elaborated`: dependent call/operator sites checked.
- `norm_steps`: NbE reduction steps consumed.
- `constraints_proved` / `constraints_deferred`: static proofs discharged vs dynamic fallbacks.
- `elapsed_us`: wall-clock pass time (non-wasm32 targets).

Worst-case cost is bounded by `EvalLimits` (`max_steps = 1024`, `max_depth = 64`), polynomial
monomial bounds (`<= 8` terms, `<= 6` factors per product), and a single linear AST walk.

## Known Limits & Gaps (Honest First Slice)

1. **No user-facing dependent type annotations in syntax yet.** Surface Lina keeps its existing
   syntax; dependent indices are inferred from pure expressions, `where` clauses, `if` guards,
   schemas, and `query rel` ASTs rather than writing `Tensor<[m, n]>` directly in type annotations.
2. **Transitive equality closure is scoped equivalence (not full congruence closure or SMT).**
   `ElabCtx::prove_eq` combines NbE conversion, bounded affine/monomial algebra, and arbitrary-length
   sound transitive equality over scoped `where`/`if`/`match` facts backed by [`RollbackDsu`]
   (`crates/solve/src/depend/dsu.rs`), with exact checkpoint/rollback on scope exit, sibling
   branches, and failed speculation, scoped binder generations, metavariable invalidation, and
   ground/affine-offset contradiction guards. Full congruence closure over arbitrary uninterpreted
   function applications and general SMT linear-inequality solving remain outside this slice.
3. **Inter-procedural index summaries are limited.** Calling a user function checks simple
   `where x.shape()[i] == w.shape()[j]` / `where x.rank() == k` contracts at the call site, but
   does not yet synthesize polymorphic shape return summaries across arbitrary helper calls.
4. **Mutable bindings invalidate static indices.** Reassigning a `let` variable degrades its
   tracked index to `Evidence::Dynamic` rather than performing flow-sensitive SSA refinement.
5. **SQLite schema tracking is literal-DDL based.** Static table schemas are extracted from literal
   `CREATE TABLE` strings in `exec`/`exec_batch`; dynamic DDL, views (`CREATE VIEW`), and `ALTER
   TABLE` remain `Evidence::Dynamic`.
6. **Zero-copy view field accessors still return `T?!` / `T!`.** Runtime header/bounds/checksum
   validation is intentionally retained for dynamic bytes and safety; static checking eliminates
   name/type/layout mismatches without forging wire validity.

## Verification Commands

```sh
export DSA_LOCK_DISKPRUNE=/usr/bin/false
/Users/wow/orca/workspaces/dsa/lina-perf-664/tools/build-lock --try \
  cargo test -p lina-solve --lib depend
/Users/wow/orca/workspaces/dsa/lina-perf-664/tools/build-lock --try \
  cargo test -p lina-library --test dependent_elab
/Users/wow/orca/workspaces/dsa/lina-perf-664/tools/build-lock --try \
  cargo run -p lina-cli -- run examples/dependent/shapes.lina
/Users/wow/orca/workspaces/dsa/lina-perf-664/tools/build-lock --try \
  cargo run -p lina-cli -- run examples/dependent/zero_copy_view.lina
/Users/wow/orca/workspaces/dsa/lina-perf-664/tools/build-lock --try \
  cargo run -p lina-cli -- run examples/dependent/relational_schema.lina
```

## Library-defined lengths and contextual checking

The checker uses existing Lina contracts to pass size information between
ordinary functions. The name of the library and the name of the function
play no role. For example, a library can describe a size-preserving pass:

```lina
fn keep(xs: [int]) -> [int] ensures result.len() == xs.len() { xs }

fn read(xs: [int], i: int) -> int where i >= 0 && i < xs.len() { xs[i] }

let pair: [int; 2] = keep([10, 20]);
let second = read(keep(pair), 1);
```

Changing the index to 2 makes the consumer precondition false. Changing
the annotation on pair to three elements contradicts the producer's
postcondition. Both errors point at the call. A postcondition describes
successful returns. The VM still checks the producer, even if its caller
expects precisely the promised length.

The pass recognizes an outer array length equality in either order.
It substitutes complete direct arguments, including known lengths of
nested calls, and consults the dependent kernel for scoped integer facts.
It deliberately leaves methods, omitted defaults and unresolved dimensions
to existing checks. An unannotated growable variable does not gain a
permanent size. A function can therefore still receive a size at runtime.
This leaves general type families and first-class proofs as future work.

A closure checked against a function type receives both the parameter
types and the result slot. Explicit result annotations take precedence.
Closures with no expected type still infer their result. For example:

```lina
enum Side { Left, Right }
let choose: (bool) -> Side = |b| { if b { return Left; } Right };
```

Scalar and literal-member checking share the same integer widening step.
An erased union injection prefers exact matches and then matches with no
inference bindings. If competing branches would commit different binding
sequences, the checker conservatively declines the injection. It never
chooses a different inferred type just because two members were swapped.
No user-defined implicit conversion search is enabled.
