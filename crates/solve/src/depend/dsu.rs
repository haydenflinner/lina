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

use std::fmt;
use std::sync::atomic::{AtomicU64, Ordering};

use super::core::{EvalBudget, NormError};

static NEXT_DSU_OWNER_ID: AtomicU64 = AtomicU64::new(1);

#[inline]
fn next_owner_id() -> u64 {
    NEXT_DSU_OWNER_ID.fetch_add(1, Ordering::Relaxed)
}

/// Error returned by [`RollbackDsu::try_rollback`] when a checkpoint token belongs to a different
/// [`RollbackDsu`] instance (including clones) or was invalidated by an earlier rollback.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DsuRollbackError {
    ForeignCheckpoint {
        expected_owner: u64,
        actual_owner: u64,
    },
    StaleCheckpoint {
        checkpoint_id: u64,
    },
}

impl fmt::Display for DsuRollbackError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ForeignCheckpoint {
                expected_owner,
                actual_owner,
            } => write!(
                f,
                "checkpoint belongs to a different RollbackDsu (expected owner {expected_owner}, got {actual_owner})"
            ),
            Self::StaleCheckpoint { checkpoint_id } => {
                write!(f, "stale or invalidated DSU checkpoint token {checkpoint_id}")
            }
        }
    }
}

impl std::error::Error for DsuRollbackError {}

/// Opaque snapshot marker returned by [`RollbackDsu::checkpoint`] and consumed by
/// [`RollbackDsu::try_rollback`] / [`RollbackDsu::rollback`].
///
/// Each checkpoint is bound to the exact [`RollbackDsu`] instance that created it and remains live
/// until an earlier checkpoint on that instance is rolled back (matching `std::dsu::RollbackDsu`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DsuCheckpoint {
    owner_id: u64,
    cp_id: u64,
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
#[derive(Debug)]
pub struct RollbackDsu {
    parent: Vec<usize>,
    size: Vec<usize>,
    history: Vec<UndoEntry>,
    components: usize,
    owner_id: u64,
    next_cp_id: u64,
    live_checkpoints: Vec<DsuCheckpoint>,
}

impl Default for RollbackDsu {
    fn default() -> Self {
        Self::new()
    }
}

impl Clone for RollbackDsu {
    fn clone(&self) -> Self {
        // Clones receive a fresh owner identity and empty live-checkpoint stack so checkpoints
        // created on the original instance can never be applied to the clone (or vice versa).
        Self {
            parent: self.parent.clone(),
            size: self.size.clone(),
            history: self.history.clone(),
            components: self.components,
            owner_id: next_owner_id(),
            next_cp_id: 1,
            live_checkpoints: Vec::new(),
        }
    }
}

impl RollbackDsu {
    /// Create an empty rollback DSU.
    pub fn new() -> Self {
        Self::with_elements(0)
    }

    /// Create a rollback DSU pre-populated with `n` singleton sets `0..n`.
    pub fn with_elements(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
            size: vec![1; n],
            history: Vec::new(),
            components: n,
            owner_id: next_owner_id(),
            next_cp_id: 1,
            live_checkpoints: Vec::new(),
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
    ///
    /// The returned token is bound to this [`RollbackDsu`] instance and remains valid until an
    /// earlier checkpoint on this instance is rolled back.
    #[inline]
    pub fn checkpoint(&mut self) -> DsuCheckpoint {
        let cp_id = self.next_cp_id;
        self.next_cp_id += 1;
        let cp = DsuCheckpoint {
            owner_id: self.owner_id,
            cp_id,
            history_len: self.history.len(),
            node_count: self.parent.len(),
        };
        self.live_checkpoints.push(cp);
        cp
    }

    #[inline]
    pub(crate) fn validate_checkpoint(&self, cp: DsuCheckpoint) -> Result<usize, DsuRollbackError> {
        if cp.owner_id != self.owner_id {
            return Err(DsuRollbackError::ForeignCheckpoint {
                expected_owner: self.owner_id,
                actual_owner: cp.owner_id,
            });
        }
        let idx = match self.live_checkpoints.last() {
            Some(last) if last.cp_id == cp.cp_id => self.live_checkpoints.len() - 1,
            _ => self
                .live_checkpoints
                .binary_search_by_key(&cp.cp_id, |entry| entry.cp_id)
                .map_err(|_| DsuRollbackError::StaleCheckpoint {
                    checkpoint_id: cp.cp_id,
                })?,
        };
        let live = self.live_checkpoints[idx];
        if live != cp || cp.history_len > self.history.len() || cp.node_count > self.parent.len() {
            return Err(DsuRollbackError::StaleCheckpoint {
                checkpoint_id: cp.cp_id,
            });
        }
        Ok(idx)
    }

    /// Fallible rollback matching `std::dsu::rollback`: validates instance ownership and liveness
    /// before mutating any state, invalidates checkpoints created strictly after `cp`, and keeps
    /// `cp` itself live so callers may branch repeatedly from the same checkpoint.
    pub fn try_rollback(&mut self, cp: DsuCheckpoint) -> Result<(), DsuRollbackError> {
        let idx = self.validate_checkpoint(cp)?;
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
        self.live_checkpoints.truncate(idx + 1);
        Ok(())
    }

    /// Roll back all merges and `make_set` allocations performed after `cp`.
    ///
    /// Panics if `cp` is foreign or stale (invalidated by an earlier rollback), never silently
    /// corrupting DSU state.
    pub fn rollback(&mut self, cp: DsuCheckpoint) {
        self.try_rollback(cp)
            .unwrap_or_else(|err| panic!("invalid DSU rollback checkpoint: {err}"));
    }

    /// Release a private checkpoint at the top of the stack that will never be reused.
    #[inline]
    pub(crate) fn discard_checkpoint(&mut self, cp: DsuCheckpoint) {
        if self.live_checkpoints.last().copied() == Some(cp) {
            self.live_checkpoints.pop();
        }
    }

    #[cfg(test)]
    #[inline]
    pub(crate) fn live_checkpoint_count(&self) -> usize {
        self.live_checkpoints.len()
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
                    rb.try_rollback(dcp).expect("live checkpoint should roll back");
                    oracle.rollback(ocp);
                    while cps.len() > pick + 1 {
                        let (stale, _) = cps.pop().expect("checked length");
                        assert!(matches!(
                            rb.try_rollback(stale),
                            Err(DsuRollbackError::StaleCheckpoint { .. })
                        ));
                    }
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

    #[test]
    fn dsu_rejects_stale_checkpoint_even_when_history_and_nodes_regrow() {
        let mut dsu = RollbackDsu::with_elements(8);
        let cp0 = dsu.checkpoint();

        assert!(dsu.union(0, 1));
        assert!(dsu.union(1, 2));
        let cp1 = dsu.checkpoint(); // history_len = 2, nodes = 8

        assert!(dsu.union(3, 4));
        let added = dsu.make_set(); // node 8
        assert_eq!(added, 8);
        assert!(dsu.union(2, added));
        let cp2 = dsu.checkpoint(); // history_len = 4, nodes = 9

        // Roll back to cp1: cp2 becomes stale while cp1 stays live.
        dsu.try_rollback(cp1).unwrap();
        assert_eq!(dsu.len(), 8);
        assert_eq!(dsu.history_len(), 2);

        // Regrow an alternative branch reaching the EXACT same (history_len=4, nodes=9) as cp2.
        assert!(dsu.union(5, 6));
        let added_alt = dsu.make_set();
        assert_eq!(added_alt, 8);
        assert!(dsu.union(6, 7));
        assert_eq!(dsu.history_len(), 4);
        assert_eq!(dsu.len(), 9);

        // Stale cp2 MUST be rejected without mutating the alternative branch!
        let err = dsu.try_rollback(cp2).unwrap_err();
        assert!(matches!(err, DsuRollbackError::StaleCheckpoint { .. }));
        assert!(dsu.connected(5, 7));
        assert!(!dsu.connected(3, 4));
        assert_eq!(dsu.history_len(), 4);
        assert_eq!(dsu.len(), 9);

        // cp1 is still reusable.
        dsu.try_rollback(cp1).unwrap();
        assert!(!dsu.connected(5, 6));
        assert!(dsu.connected(0, 2));
        assert_eq!(dsu.history_len(), 2);
        assert_eq!(dsu.len(), 8);

        // Rolling back to cp0 invalidates cp1 too.
        dsu.try_rollback(cp0).unwrap();
        assert_eq!(dsu.components(), 8);
        assert!(matches!(
            dsu.try_rollback(cp1),
            Err(DsuRollbackError::StaleCheckpoint { .. })
        ));
    }

    #[test]
    fn dsu_rejects_stale_zero_merge_adjacent_checkpoint() {
        let mut dsu = RollbackDsu::with_elements(4);
        let cp_first = dsu.checkpoint();
        let cp_second = dsu.checkpoint();
        assert_ne!(cp_first, cp_second);

        // Rolling back to cp_first invalidates strictly newer cp_second even with zero merges.
        dsu.try_rollback(cp_first).unwrap();
        assert!(matches!(
            dsu.try_rollback(cp_second),
            Err(DsuRollbackError::StaleCheckpoint { .. })
        ));
        // cp_first remains reusable.
        assert!(dsu.union(0, 1));
        dsu.try_rollback(cp_first).unwrap();
        assert!(!dsu.connected(0, 1));
    }

    #[test]
    fn dsu_rejects_foreign_and_cloned_checkpoints_without_mutation() {
        let mut left = RollbackDsu::with_elements(6);
        let mut right = RollbackDsu::with_elements(6);
        assert!(left.union(0, 1));
        assert!(left.union(1, 2));
        let cp_left = left.checkpoint();

        assert!(right.union(3, 4));
        assert!(right.union(4, 5));
        let cp_right = right.checkpoint();

        // Cross-instance rollback rejected with zero mutation to either DSU.
        assert!(matches!(
            left.try_rollback(cp_right),
            Err(DsuRollbackError::ForeignCheckpoint { .. })
        ));
        assert!(matches!(
            right.try_rollback(cp_left),
            Err(DsuRollbackError::ForeignCheckpoint { .. })
        ));
        assert!(left.connected(0, 2));
        assert!(!left.connected(3, 5));
        assert_eq!(left.history_len(), 2);
        assert!(right.connected(3, 5));
        assert!(!right.connected(0, 2));
        assert_eq!(right.history_len(), 2);

        // Cloned DSU gets a fresh owner identity so original tokens cannot mutate the clone.
        let mut cloned = left.clone();
        assert!(cloned.union(3, 4));
        assert!(matches!(
            cloned.try_rollback(cp_left),
            Err(DsuRollbackError::ForeignCheckpoint { .. })
        ));
        assert!(cloned.connected(3, 4));
        assert_eq!(cloned.history_len(), 3);

        let cp_cloned = cloned.checkpoint();
        assert!(matches!(
            left.try_rollback(cp_cloned),
            Err(DsuRollbackError::ForeignCheckpoint { .. })
        ));
        assert_eq!(left.history_len(), 2);
    }

    #[test]
    #[should_panic(expected = "stale or invalidated DSU checkpoint")]
    fn dsu_rollback_panics_on_stale_checkpoint() {
        let mut dsu = RollbackDsu::with_elements(4);
        let cp0 = dsu.checkpoint();
        dsu.union(0, 1);
        let cp1 = dsu.checkpoint();
        dsu.rollback(cp0);
        dsu.union(2, 3);
        dsu.rollback(cp1);
    }

    #[test]
    #[should_panic(expected = "different RollbackDsu")]
    fn dsu_rollback_panics_on_foreign_checkpoint() {
        let mut a = RollbackDsu::with_elements(4);
        let mut b = RollbackDsu::with_elements(4);
        let cp_b = b.checkpoint();
        a.union(0, 1);
        a.rollback(cp_b);
    }
}
