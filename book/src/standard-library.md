# Standard Library

Lina ships a standard library available to scripts, embedded hosts, and Memex pages without extra configuration. Core data structures and pure modules are always available, including in `--no-default-features` and child VM builds.

| Module | Covers |
| :-- | :-- |
| [`std::dsu`](./standard-library/dsu.md) | Disjoint set union-find (`Dsu`) and rollback-capable union-find (`RollbackDsu`) |
