//! Rollback Disjoint Set Union-Find (DSU) for scoped equality reasoning.
//!
//! Designed as a pure, zero-dependency, native Rust implementation for `lina-solve` (which sits
//! strictly below `lina-compile` and `lina-vm` in the workspace dependency graph and therefore
//! cannot invoke the Lina VM or `std::dsu` without introducing a circular dependency).
//!
//! Uses union-by-size **without** path compression so that:
//! - [`RollbackDsu::find`] takes `&self` and runs in `O(log n)` worst-case time.
//! - [`RollbackDsu::checkpoint`] is `O(1)`.
//! - [`RollbackDsu::rollback`] restores exact parent pointers, component sizes, component count,
//!   and element count in `O(delta)` time proportional to the operations performed after the
//!   checkpoint.

use super::core::{EvalBudget, NormError};

/// Opaque snapshot marker returned by [`RollbackDsu::checkpoint`] and consumed by
/// [`RollbackDsu::rollback`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsuCheckpoint {
    history_len: usize,
    node_count: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct UndoEntry {
    child: usize,
    parent: usize,
    prev_parent_size: usize,
}

/// Union-by-size disjoint set forest with exact O(1)-checkpoint / O(delta)-rollback semantics.
#[derive(Clone, Debug, Default)]
pub struct RollbackDsu {
    parent: Vec<usize>,
    size: Vec<usize>,
    history: Vec<UndoEntry>,
    components: usize,
}

impl RollbackDsu {
    /// Create an empty rollback DSU.
    pub fn new() -> Self {
        Self::default()
    }

    /// Create a rollback DSU pre-populated with `n` singleton sets `0..n`.
    pub fn with_elements(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            history: Vec::new(),
            components: n,
        }
    }

    /// Total number of elements currently allocated in the DSU.
    #[inline]
    pub fn len(&self) -> usize {
        self.parent.len()
    }

    /// Whether the DSU has no elements.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.parent.is_empty()
    }

    /// Current number of disjoint equivalence classes.
    #[inline]
    pub fn components(&self) -> usize {
        self.components
    }

    /// Number of recorded merge operations currently on the undo stack.
    #[inline]
    pub fn history_len(&self) -> usize {
        self.history.len()
    }

    /// Allocate a fresh singleton set and return its element identifier.
    #[inline]
    pub fn make_set(&mut self) -> usize {
        let id = self.parent.len();
        self.parent.push(id);
        self.size.push(1);
        self.components += 1;
        id
    }

    /// Find the canonical root of `x` in `O(log n)` time without mutating the forest.
    #[inline]
    pub fn find(&self, mut x: usize) -> usize {
        debug_assert!(x < self.parent.len(), "DSU index {x} out of bounds ({})", self.parent.len());
        while self.parent[x] != x {
            x = self.parent[x];
        }
        x
    }

    /// Bounds-checked variant of [`Self::find`].
    #[inline]
    pub fn try_find(&self, x: usize) -> Option<usize> {
        if x >= self.parent.len() {
            return None;
        }
        Some(self.find(x))
    }

    /// Find the canonical root of `x` while charging each hop against `budget`.
    #[inline]
    pub fn find_budgeted(&self, mut x: usize, budget: &mut EvalBudget) -> Result<usize, NormError> {
        debug_assert!(x < self.parent.len(), "DSU index {x} out of bounds ({})", self.parent.len());
        budget.tick()?;
        while self.parent[x] != x {
            x = self.parent[x];
            budget.tick()?;
        }
        Ok(x)
    }

    /// Return `true` iff `a` and `b` are valid elements in the same equivalence class.
    #[inline]
    pub fn connected(&self, a: usize, b: usize) -> bool {
        a < self.parent.len() && b < self.parent.len() && self.find(a) == self.find(b)
    }

    /// Size of the equivalence class containing `x`.
    #[inline]
    pub fn set_size(&self, x: usize) -> usize {
        let r = self.find(x);
        self.size[r]
    }

    /// Merge the equivalence classes of `a` and `b`.
    ///
    /// Uses union-by-size with deterministic tie-breaking by smaller root index (matching
    /// `std::dsu::RollbackDsu`). Returns `Some((surviving_root, merged_child))` when two distinct
    /// sets were merged, or `None` when `a` and `b` were already in the same class.
    pub fn union_with_roots(&mut self, a: usize, b: usize) -> Option<(usize, usize)> {
        let mut ra = self.find(a);
        let mut rb = self.find(b);
        if ra == rb {
            return None;
        }
        if self.size[ra] < self.size[rb] || (self.size[ra] == self.size[rb] && rb < ra) {
            std::mem::swap(&mut ra, &mut rb);
        }
        let prev_parent_size = self.size[ra];
        self.history.push(UndoEntry {
            child: rb,
            parent: ra,
            prev_parent_size,
        });
        self.parent[rb] = ra;
        self.size[ra] += self.size[rb];
        self.components -= 1;
        Some((ra, rb))
    }

    /// Merge the equivalence classes of `a` and `b`, returning `true` iff they were previously
    /// distinct.
    #[inline]
    pub fn union(&mut self, a: usize, b: usize) -> bool {
        self.union_with_roots(a, b).is_some()
    }

    /// Capture an `O(1)` checkpoint of the current DSU state (both merges and element count).
    #[inline]
    pub fn checkpoint(&self) -> DsuCheckpoint {
        DsuCheckpoint {
            history_len: self.history.len(),
            node_count: self.parent.len(),
        }
    }

    /// Roll back all merges and `make_set` allocations performed after `cp`.
    ///
    /// Panics if `cp` is from a deeper state than the current DSU.
    pub fn rollback(&mut self, cp: DsuCheckpoint) {
        assert!(
            cp.history_len <= self.history.len() && cp.node_count <= self.parent.len(),
            "invalid DSU rollback checkpoint: {cp:?} vs history={}, nodes={}",
            self.history.len(),
            self.parent.len()
        );
        while self.history.len() > cp.history_len {
            let entry = self.history.pop().expect("history_len checked above");
            self.parent[entry.child] = entry.child;
            self.size[entry.parent] = entry.prev_parent_size;
            self.components += 1;
        }
        if self.parent.len() > cp.node_count {
            let removed = self.parent.len() - cp.node_count;
            self.parent.truncate(cp.node_count);
            self.size.truncate(cp.node_count);
            self.components -= removed;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::depend::core::EvalLimits;
    use std::collections::VecDeque;

    /// Independent reference oracle backed by an explicit edge list + snapshot stack and BFS
    /// reachability. Completely independent of union-find logic.
    #[derive(Clone, Debug, Default)]
    struct GraphOracle {
        n: usize,
        edges: Vec<(usize, usize)>,
    }

    impl GraphOracle {
        fn with_elements(n: usize) -> Self {
            Self { n, edges: Vec::new() }
        }

        fn make_set(&mut self) -> usize {
            let id = self.n;
            self.n += 1;
            id
        }

        fn union(&mut self, a: usize, b: usize) -> bool {
            if self.connected(a, b) {
                return false;
            }
            self.edges.push((a, b));
            true
        }

        fn reachable(&self, start: usize) -> Vec<usize> {
            let mut visited = vec![false; self.n];
            let mut q = VecDeque::new();
            visited[start] = true;
            q.push_back(start);
            let mut out = Vec::new();
            while let Some(u) = q.pop_front() {
                out.push(u);
                for &(x, y) in &self.edges {
                    let next = if x == u {
                        Some(y)
                    } else if y == u {
                        Some(x)
                    } else {
                        None
                    };
                    if let Some(v) = next
                        && !visited[v]
                    {
                        visited[v] = true;
                        q.push_back(v);
                    }
                }
            }
            out
        }

        fn connected(&self, a: usize, b: usize) -> bool {
            if a >= self.n || b >= self.n {
                return false;
            }
            self.reachable(a).contains(&b)
        }

        fn set_size(&self, x: usize) -> usize {
            self.reachable(x).len()
        }

        fn components(&self) -> usize {
            let mut seen = vec![false; self.n];
            let mut count = 0;
            for i in 0..self.n {
                if !seen[i] {
                    count += 1;
                    for v in self.reachable(i) {
                        seen[v] = true;
                    }
                }
            }
            count
        }

        fn checkpoint(&self) -> (usize, usize) {
            (self.n, self.edges.len())
        }

        fn rollback(&mut self, cp: (usize, usize)) {
            self.edges.truncate(cp.1);
            self.n = cp.0;
        }
    }

    /// Deterministic operation vocabulary shared with Lina rollback DSU differential cases.
    #[derive(Clone, Copy, Debug)]
    enum DsuOp {
        MakeSet,
        Union(usize, usize),
        QueryConnected(usize, usize),
        QuerySetSize(usize),
        QueryComponents,
        Checkpoint,
        RollbackTo(usize),
    }

    fn run_differential_trace(initial_n: usize, ops: &[DsuOp]) -> Vec<usize> {
        let mut dsu = RollbackDsu::with_elements(initial_n);
        let mut oracle = GraphOracle::with_elements(initial_n);
        let mut dsu_cps = Vec::new();
        let mut oracle_cps = Vec::new();
        let mut transcript = Vec::new();

        for &op in ops {
            match op {
                DsuOp::MakeSet => {
                    let a = dsu.make_set();
                    let b = oracle.make_set();
                    assert_eq!(a, b);
                    transcript.push(a);
                }
                DsuOp::Union(u, v) => {
                    let a = dsu.union(u, v);
                    let b = oracle.union(u, v);
                    assert_eq!(a, b, "union({u}, {v}) mismatch");
                    transcript.push(usize::from(a));
                }
                DsuOp::QueryConnected(u, v) => {
                    let a = dsu.connected(u, v);
                    let b = oracle.connected(u, v);
                    assert_eq!(a, b, "connected({u}, {v}) mismatch");
                    transcript.push(usize::from(a));
                }
                DsuOp::QuerySetSize(u) => {
                    let a = dsu.set_size(u);
                    let b = oracle.set_size(u);
                    assert_eq!(a, b, "set_size({u}) mismatch");
                    transcript.push(a);
                }
                DsuOp::QueryComponents => {
                    let a = dsu.components();
                    let b = oracle.components();
                    assert_eq!(a, b, "components mismatch");
                    transcript.push(a);
                }
                DsuOp::Checkpoint => {
                    dsu_cps.push(dsu.checkpoint());
                    oracle_cps.push(oracle.checkpoint());
                }
                DsuOp::RollbackTo(idx) => {
                    let dcp = dsu_cps[idx];
                    let ocp = oracle_cps[idx];
                    dsu.rollback(dcp);
                    oracle.rollback(ocp);
                    dsu_cps.truncate(idx + 1);
                    oracle_cps.truncate(idx + 1);
                    assert_eq!(dsu.len(), oracle.n);
                    assert_eq!(dsu.components(), oracle.components());
                }
            }
        }
        transcript
    }

    #[test]
    fn dsu_basic_nested_rollback_and_idempotence() {
        let ops = vec![
            DsuOp::QueryComponents,
            DsuOp::Checkpoint, // cp 0: 5 singletons
            DsuOp::Union(0, 1),
            DsuOp::Union(1, 2),
            DsuOp::QueryConnected(0, 2),
            DsuOp::QuerySetSize(2),
            DsuOp::Checkpoint, // cp 1: {0,1,2}, {3}, {4}
            DsuOp::MakeSet,    // node 5
            DsuOp::Union(2, 5),
            DsuOp::Union(3, 4),
            DsuOp::Union(5, 4),
            DsuOp::QueryConnected(0, 3),
            DsuOp::QuerySetSize(0),
            DsuOp::QueryComponents,
            DsuOp::RollbackTo(1), // back to {0,1,2}, {3}, {4} (node 5 removed)
            DsuOp::QueryConnected(0, 2),
            DsuOp::QueryConnected(0, 3),
            DsuOp::QueryComponents,
            DsuOp::RollbackTo(1), // idempotent repeat rollback
            DsuOp::QueryComponents,
            DsuOp::RollbackTo(0), // back to 5 singletons
            DsuOp::QueryConnected(0, 1),
            DsuOp::QueryComponents,
        ];
        let transcript = run_differential_trace(5, &ops);
        assert_eq!(
            transcript,
            vec![5, 1, 1, 1, 3, 5, 1, 1, 1, 1, 6, 1, 1, 0, 3, 3, 0, 5]
        );
    }

    #[test]
    fn dsu_matches_independent_oracle_across_deterministic_prng_trace() {
        // Deterministic xorshift64 sequence so results are 100% reproducible.
        let mut seed: u64 = 0x5017_E695_D501_C0DE;
        let mut next = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut dsu = RollbackDsu::with_elements(8);
        let mut oracle = GraphOracle::with_elements(8);
        let mut cps = vec![(dsu.checkpoint(), oracle.checkpoint())];

        for step in 0..1500 {
            let r = next() % 100;
            if r < 10 && dsu.len() < 48 {
                assert_eq!(dsu.make_set(), oracle.make_set());
            } else if r < 52 {
                let n = dsu.len();
                let u = (next() as usize) % n;
                let v = (next() as usize) % n;
                assert_eq!(dsu.union(u, v), oracle.union(u, v), "step {step}");
            } else if r < 68 && cps.len() < 16 {
                cps.push((dsu.checkpoint(), oracle.checkpoint()));
            } else if r < 82 && cps.len() > 1 {
                let target = (next() as usize) % cps.len();
                let (dcp, ocp) = cps[target];
                dsu.rollback(dcp);
                oracle.rollback(ocp);
                cps.truncate(target + 1);
            } else {
                let n = dsu.len();
                let u = (next() as usize) % n;
                let v = (next() as usize) % n;
                assert_eq!(dsu.connected(u, v), oracle.connected(u, v), "step {step}");
                assert_eq!(dsu.set_size(u), oracle.set_size(u), "step {step}");
                assert_eq!(dsu.components(), oracle.components(), "step {step}");
            }
            // Periodically verify every pair against the independent oracle.
            if step % 75 == 0 {
                let n = dsu.len();
                assert_eq!(n, oracle.n);
                assert_eq!(dsu.components(), oracle.components());
                for i in 0..n {
                    assert_eq!(dsu.set_size(i), oracle.set_size(i));
                    for j in 0..n {
                        assert_eq!(dsu.connected(i, j), oracle.connected(i, j));
                    }
                }
            }
        }
    }

    #[test]
    fn dsu_handles_long_chains_in_log_depth_and_respects_budget() {
        let n = 4096;
        let mut dsu = RollbackDsu::with_elements(n);
        // Forward chain
        for i in 0..n - 1 {
            assert!(dsu.union(i, i + 1));
        }
        assert!(dsu.connected(0, n - 1));
        assert!(dsu.connected(n - 1, 0));
        assert_eq!(dsu.components(), 1);
        assert_eq!(dsu.set_size(0), n);

        // Logarithmic height: find on 4096 nodes must stay well under 32 steps.
        let mut budget = EvalBudget::new(EvalLimits {
            max_steps: 32,
            max_depth: 64,
        });
        let r0 = dsu.find_budgeted(0, &mut budget).unwrap();
        let rn = dsu.find_budgeted(n - 1, &mut budget).unwrap();
        assert_eq!(r0, rn);
        assert!(budget.steps <= 32, "expected log-depth find, took {} steps", budget.steps);

        // Tight budget triggers StepBudgetExceeded cleanly.
        let mut tiny = EvalBudget::new(EvalLimits {
            max_steps: 1,
            max_depth: 64,
        });
        // At least one endpoint in a merged tree has depth >= 1 (needs >= 2 ticks).
        let err = dsu
            .find_budgeted(0, &mut tiny)
            .and_then(|_| dsu.find_budgeted(n - 1, &mut tiny));
        assert!(matches!(err, Err(NormError::StepBudgetExceeded { limit: 1 })));
    }

    #[test]
    fn dsu_matches_lina_std_dsu_deterministic_differential_cases() {
        // Mirrors the exact deterministic LCG traces and tie-breaking rules of `std::dsu::RollbackDsu`
        // (union-by-size, ties broken by keeping smaller root index, no path compression).
        let next_rand = |st: &mut i64| -> usize {
            *st = (*st * 1103515245 + 12345) % 2147483647;
            if *st < 0 {
                *st = -*st;
            }
            *st as usize
        };

        // Symmetric tie-break & binomial tree parity (n = 64 -> root 0 for every element).
        let mut sa = RollbackDsu::with_elements(4);
        let mut sb = RollbackDsu::with_elements(4);
        assert!(sa.union(2, 0));
        assert!(sb.union(0, 2));
        assert!(sa.union(3, 1));
        assert!(sb.union(1, 3));
        assert!(sa.union(3, 2));
        assert!(sb.union(0, 1));
        for k in 0..4 {
            assert_eq!(sa.find(k), sb.find(k));
        }

        let m = 64;
        let mut bin = RollbackDsu::with_elements(m);
        let mut step = 1;
        while step < m {
            let mut i = 0;
            while i < m {
                assert!(bin.union(i, i + step));
                i += step * 2;
            }
            step *= 2;
        }
        for k in 0..m {
            assert_eq!(bin.find(k), 0);
            assert_eq!(bin.set_size(k), m);
        }

        // Part A & B seeds from `crates/library/tests/it/dsu.rs`: verify exact agreement with
        // independent flat-graph oracle across nested checkpoints & rollbacks.
        for seed in [11i64, 29, 101, 2026] {
            let n = 16;
            let mut rb = RollbackDsu::with_elements(n);
            let mut oracle = GraphOracle::with_elements(n);
            let mut cps = vec![(rb.checkpoint(), oracle.checkpoint())];
            let mut st = seed;
            for _ in 0..70 {
                let op = next_rand(&mut st) % 10;
                if op < 5 {
                    let a = next_rand(&mut st) % n;
                    let b = next_rand(&mut st) % n;
                    assert_eq!(rb.union(a, b), oracle.union(a, b));
                } else if op < 7 {
                    cps.push((rb.checkpoint(), oracle.checkpoint()));
                } else if op < 9 {
                    let pick = next_rand(&mut st) % cps.len();
                    let (dcp, ocp) = cps[pick];
                    rb.rollback(dcp);
                    oracle.rollback(ocp);
                    cps.truncate(pick + 1);
                } else {
                    assert_eq!(rb.try_find(n), None);
                }
                assert_eq!(rb.components(), oracle.components());
                for x in 0..n {
                    assert_eq!(rb.set_size(x), oracle.set_size(x));
                    let v = (x + 5) % n;
                    assert_eq!(rb.connected(x, v), oracle.connected(x, v));
                }
            }
        }
    }
}
