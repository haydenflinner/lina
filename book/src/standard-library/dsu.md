# Disjoint Set Union (`std::dsu`)

`std::dsu` provides disjoint set union-find (equivalence classes over integer indices `0 .. n`) as an always-available pure Lina standard library module. Import it with `use std::dsu;`.

Two separate types prevent rollback callers from paying for full snapshots and prevent ordinary callers from paying for undo logs:

- **`Dsu`** — ordinary union-find using **union by size** and **path halving**.
- **`RollbackDsu`** — rollback-capable union-find using **union by size** and an explicit **undo history** with **no unlogged path compression** and **no full snapshots**.

Both types break equal-size merge ties deterministically by keeping the **smaller root index**, so `union(sets, a, b)` and `union(sets, b, a)` produce identical trees and roots.

## Ordinary `Dsu`

Every operation takes explicit operands under `std::dsu` (matching methods on `Dsu` are also provided). Out-of-bounds indices and negative sizes raise descriptive `T!` errors **before any mutation** occurs.

| Function | Method | Behavior |
| :-- | :-- | :-- |
| `dsu::new(n) -> Dsu!` | `Dsu::new(n)` | Create `n` singleton sets `0 .. n` (`n == 0` allowed; `n < 0` raises). |
| `dsu::union(sets, a, b) -> bool!` | `sets.union(a, b)` | Merge components of `a` and `b`; returns `true` if merged, `false` if already connected. |
| `dsu::find(sets, x) -> int!` | `sets.find(x)` | Canonical root of `x` with path halving. |
| `dsu::connected(sets, a, b) -> bool!` | `sets.connected(a, b)` | `true` iff `a` and `b` share a component. |
| `dsu::size(sets, x) -> int!` | `sets.size(x)` | Number of elements in `x`'s component. |
| `dsu::count(sets) -> int` | `sets.count()` | Current number of disjoint components. |
| `dsu::len(sets) -> int` | `sets.len()` | Total number of elements `n`. |

```lina
use std::dsu;

let sets = dsu::new(5)!;
let merged = dsu::union(sets, 3, 1)!; // true; tie keeps smaller root 1
let again  = dsu::union(sets, 1, 3)!; // false; already connected
let root   = dsu::find(sets, 3)!;     // 1
let same   = dsu::connected(sets, 1, 3)!; // true
let sz     = dsu::size(sets, 3)!;     // 2
let comps  = dsu::count(sets);        // 4
```

## Rollback `RollbackDsu` and `Checkpoint`

Use `RollbackDsu` when search, backtracking, or offline connectivity must undo merges cleanly without copying the whole structure.

| Function | Method | Behavior |
| :-- | :-- | :-- |
| `dsu::rollback_new(n) -> RollbackDsu!` | `RollbackDsu::new(n)` | Create `n` singleton sets with empty undo history. |
| `dsu::rollback_union(sets, a, b) -> bool!` | `sets.union(a, b)` | Union by size; records one undo entry only when a merge occurs. |
| `dsu::rollback_find(sets, x) -> int!` | `sets.find(x)` | Read-only parent walk (`O(log n)` worst case, zero path compression). |
| `dsu::rollback_connected(sets, a, b) -> bool!` | `sets.connected(a, b)` | Read-only connectivity test. |
| `dsu::rollback_size(sets, x) -> int!` | `sets.size(x)` | Read-only component size lookup. |
| `dsu::rollback_count(sets) -> int` | `sets.count()` | Current number of disjoint components. |
| `dsu::rollback_len(sets) -> int` | `sets.len()` | Total number of elements `n`. |
| `dsu::history_len(sets) -> int` | `sets.history_len()` | Number of logged merges currently on the undo stack. |
| `dsu::checkpoint(sets) -> Checkpoint` | `sets.checkpoint()` | Record a lightweight checkpoint token (no full snapshot). |
| `dsu::rollback(sets, cp) -> ()!` | `sets.rollback(cp)` | Undo all merges performed after `cp`. |

### Checkpoint token validity

A `Checkpoint` token follows strict ownership and nesting rules:

1. **Instance ownership**: a token is valid only for the exact `RollbackDsu` instance that created it. Passing a token from another instance or a default-initialized `Checkpoint::default()` raises an error before mutating either instance.
2. **Nested invalidation**: rolling back to an earlier checkpoint `cp1` unwinds all merges made after `cp1` and **invalidates** every checkpoint `cp2` taken strictly after `cp1` — even if subsequent merges later return `history_len` to `cp2`'s previous depth.
3. **Reusable target checkpoint**: `cp1` itself **remains valid** after `dsu::rollback(sets, cp1)!`, so callers can explore multiple competing branches from the same checkpoint without creating a new token each time.
4. **Checked before mutation**: any invalid index or invalid/stale checkpoint raises without modifying `sets`.

## Complexity and measured costs

| Operation | `Dsu` | `RollbackDsu` |
| :-- | :-- | :-- |
| `new(n)` | `O(n)` time and space | `O(n)` time and space |
| `find` / `connected` / `size` | `O(α(n))` amortized (path halving) | `O(log n)` worst case (read-only) |
| `union` | `O(α(n))` amortized | `O(log n)` worst case (+2 ints on merge, 0 on no-op) |
| `checkpoint` | — | `O(1)` time and space (no snapshot copy) |
| `rollback` | — | `O(k)` for `k` undone merges since `cp` |

Measured locally on Apple Silicon with the release `lina` CLI (`--no-default-features`, embedded `LINAEAV1` stdlib image):

- `Dsu` linear chain (`n = 10,000`): `new < 1 ms`, `9,999` unions in `10 ms`, `10,000` finds in `4 ms`.
- Balanced binomial tree (`n = 8,192`, depth 13):
  - `Dsu`: `8,191` unions in `6 ms`, `8,192` finds in `3 ms` per pass.
  - `RollbackDsu`: `8,191` unions in `6 ms`, `8,192` finds in `5 ms` per pass, full rollback of all `8,191` merges in `2 ms`.
- Speculative branching (`n = 2,048`, `1,000` cycles of `10` unions + `rollback`): `10 ms` total (`~10 µs` per cycle).

## Worked example: e-graph congruence closure and speculative bridges

```lina
{{#include ../../../examples/dsu_equivalence.lina}}
```

Run it with:

```sh
lina run examples/dsu_equivalence.lina
```

To verify parity without lazy stdlib stubbing:

```sh
LINA_LAZY_STD=0 lina run examples/dsu_equivalence.lina
```
