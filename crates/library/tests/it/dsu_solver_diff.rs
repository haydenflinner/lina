//! Cross-implementation differential tests comparing the actual solver rollback DSU
//! (`solve::depend::dsu::RollbackDsu`) directly against VM-executed Lina `std::dsu::RollbackDsu`
//! on identical operation traces — including equal-size root ties, binomial trees, nested
//! rollback, checkpoint reuse, stale-token rejection, and foreign-token rejection.

use solve::depend::dsu::{DsuRollbackError, RollbackDsu};
use vm::{Captured, Vm};

#[derive(Clone, Copy, Debug)]
enum TraceOp {
    /// `union(a, b)` -> records `1` if merged, `0` if already connected.
    Union(usize, usize),
    /// `checkpoint()` -> pushes live checkpoint, records new live stack length.
    Checkpoint,
    /// `rollback(live[idx])` -> rolls back and moves strictly newer checkpoints to `stale`.
    Rollback(usize),
    /// `try_rollback(stale[idx])` -> must fail as stale without mutating state (records `1`).
    TryStaleRollback(usize),
    /// `try_rollback(foreign_cp)` -> must fail as foreign without mutating state (records `1`).
    TryForeignRollback,
    /// `find(oob)` -> must fail out-of-bounds without mutating state (records `1`).
    TryOobFind(usize),
}

fn snapshot_solver(dsu: &RollbackDsu, n: usize, op_result: i64, out: &mut Vec<i64>) {
    out.push(op_result);
    out.push(dsu.components() as i64);
    out.push(dsu.history_len() as i64);
    for x in 0..n {
        out.push(dsu.find(x) as i64);
    }
    for x in 0..n {
        out.push(dsu.set_size(x) as i64);
    }
}

fn run_solver_trace(n: usize, ops: &[TraceOp]) -> Vec<i64> {
    let mut dsu = RollbackDsu::with_elements(n);
    let mut foreign = RollbackDsu::with_elements(n);
    if n >= 2 {
        let _ = foreign.union(0, n - 1);
    }
    let foreign_cp = foreign.checkpoint();

    let mut live_cps = vec![dsu.checkpoint()];
    let mut stale_cps = Vec::new();
    let mut trace = Vec::with_capacity(ops.len() * (3 + 2 * n));

    for &op in ops {
        let res = match op {
            TraceOp::Union(a, b) => i64::from(dsu.union(a, b)),
            TraceOp::Checkpoint => {
                live_cps.push(dsu.checkpoint());
                live_cps.len() as i64
            }
            TraceOp::Rollback(idx) => {
                let target = live_cps[idx];
                dsu.try_rollback(target)
                    .expect("solver live checkpoint rollback should succeed");
                while live_cps.len() > idx + 1 {
                    stale_cps.push(live_cps.pop().expect("live_cps len checked"));
                }
                1
            }
            TraceOp::TryStaleRollback(idx) => {
                let stale = stale_cps[idx];
                i64::from(matches!(
                    dsu.try_rollback(stale),
                    Err(DsuRollbackError::StaleCheckpoint { .. })
                ))
            }
            TraceOp::TryForeignRollback => i64::from(matches!(
                dsu.try_rollback(foreign_cp),
                Err(DsuRollbackError::ForeignCheckpoint { .. })
            )),
            TraceOp::TryOobFind(x) => i64::from(dsu.try_find(x).is_none()),
        };
        snapshot_solver(&dsu, n, res, &mut trace);
    }

    trace
}

fn build_lina_trace_program(n: usize, ops: &[TraceOp]) -> String {
    let mut encoded = Vec::with_capacity(ops.len() * 3);
    for &op in ops {
        match op {
            TraceOp::Union(a, b) => encoded.extend([0i64, a as i64, b as i64]),
            TraceOp::Checkpoint => encoded.extend([1, 0, 0]),
            TraceOp::Rollback(idx) => encoded.extend([2, idx as i64, 0]),
            TraceOp::TryStaleRollback(idx) => encoded.extend([3, idx as i64, 0]),
            TraceOp::TryForeignRollback => encoded.extend([4, 0, 0]),
            TraceOp::TryOobFind(x) => encoded.extend([5, x as i64, 0]),
        }
    }
    let ops_csv = encoded
        .iter()
        .map(i64::to_string)
        .collect::<Vec<_>>()
        .join(", ");

    format!(
        r#"
use std::dsu;

let n = {n};
let ops: [int] = [{ops_csv}];

let r = dsu::rollback_new(n)!;
let foreign = dsu::rollback_new(n)!;
if n >= 2 {{
    let _ = dsu::rollback_union(foreign, 0, n - 1)!;
}}
let foreign_cp = dsu::checkpoint(foreign);

let live_cps: [dsu::Checkpoint] = [dsu::checkpoint(r)];
let stale_cps: [dsu::Checkpoint] = [];
let TRACE: [int] = [];

let pos = 0;
while pos < ops.len() {{
    let tag = ops[pos];
    let a = ops[pos + 1];
    let b = ops[pos + 2];
    pos += 3;

    let res = 0;
    if tag == 0 {{
        let merged = dsu::rollback_union(r, a, b)!;
        res = if merged {{ 1 }} else {{ 0 }};
    }} else if tag == 1 {{
        live_cps.push(dsu::checkpoint(r));
        res = live_cps.len();
    }} else if tag == 2 {{
        dsu::rollback(r, live_cps[a])!;
        while live_cps.len() > a + 1 {{
            stale_cps.push(live_cps.pop()!);
        }}
        res = 1;
    }} else if tag == 3 {{
        let msg = "";
        let _ = dsu::rollback(r, stale_cps[a]) absolve |e| {{ msg = f"{{e}}"; () }};
        res = if msg.contains("stale") {{ 1 }} else {{ 0 }};
    }} else if tag == 4 {{
        let msg = "";
        let _ = dsu::rollback(r, foreign_cp) absolve |e| {{ msg = f"{{e}}"; () }};
        res = if msg.contains("different RollbackDsu") {{ 1 }} else {{ 0 }};
    }} else if tag == 5 {{
        let msg = "";
        let _ = dsu::rollback_find(r, a) absolve |e| {{ msg = f"{{e}}"; -1 }};
        res = if msg.contains("out of bounds") {{ 1 }} else {{ 0 }};
    }}

    TRACE.push(res);
    TRACE.push(dsu::rollback_count(r));
    TRACE.push(dsu::history_len(r));
    for x in 0 .. n {{
        TRACE.push(dsu::rollback_find(r, x)!);
    }}
    for x in 0 .. n {{
        TRACE.push(dsu::rollback_size(r, x)!);
    }}
}}
"#
    )
}

fn run_vm_trace(n: usize, ops: &[TraceOp]) -> Vec<i64> {
    let src = build_lina_trace_program(n, ops);
    let mut vm = Vm::execute(&src, library::std).unwrap_or_else(|err| {
        panic!("VM execution of std::dsu trace failed: {err:?}");
    });
    let captured = vm.resolve_name("TRACE").expect("TRACE should be bound");
    match captured {
        Captured::Array(items) => items
            .into_iter()
            .map(|item| match item {
                Captured::Int(v) => v,
                other => panic!("expected Captured::Int in TRACE, got {other:?}"),
            })
            .collect(),
        other => panic!("expected Captured::Array for TRACE, got {other:?}"),
    }
}

fn assert_solver_matches_vm(label: &str, n: usize, ops: &[TraceOp]) {
    let solver_trace = run_solver_trace(n, ops);
    let vm_trace = run_vm_trace(n, ops);
    assert_eq!(
        solver_trace.len(),
        vm_trace.len(),
        "{label}: trace length mismatch (solver={}, vm={})",
        solver_trace.len(),
        vm_trace.len()
    );
    let stride = 3 + 2 * n;
    for (step, (s_chunk, v_chunk)) in solver_trace
        .chunks_exact(stride)
        .zip(vm_trace.chunks_exact(stride))
        .enumerate()
    {
        assert_eq!(
            s_chunk, v_chunk,
            "{label}: mismatch at step {step} ({:?})\n  solver: {s_chunk:?}\n  vm:     {v_chunk:?}",
            ops[step]
        );
    }
}

#[test]
fn solver_dsu_matches_vm_std_dsu_on_root_ties_and_binomial_trees() {
    // 1. Explicit root-tie breaking in both argument orders and across equal sizes 1, 2, 3, 4.
    let tie_ops = vec![
        TraceOp::Union(3, 1), // size 1 vs 1 -> smaller root 1 wins
        TraceOp::Union(1, 3), // duplicate no-op
        TraceOp::Union(5, 4), // size 1 vs 1 -> smaller root 4 wins
        TraceOp::Checkpoint,  // live[1]
        TraceOp::Union(5, 3), // size 2 (root 4) vs size 2 (root 1) -> smaller root 1 wins
        TraceOp::Rollback(1),
        TraceOp::Union(1, 4), // swapped argument order -> must also pick root 1
        TraceOp::Union(7, 6), // size 1 vs 1 -> root 6
        TraceOp::Union(2, 0), // size 1 vs 1 -> root 0
        TraceOp::Union(6, 0), // size 2 (root 6) vs size 2 (root 0) -> root 0 wins
        TraceOp::Checkpoint,  // live[2]
        TraceOp::Union(3, 7), // size 4 (root 1) vs size 4 (root 0) -> root 0 wins
        TraceOp::Rollback(2),
        TraceOp::Union(6, 5), // swapped size 4 vs size 4 -> root 0 still wins
        TraceOp::Union(9, 8), // size 1 vs 1 -> root 8
        TraceOp::Union(11, 10), // size 1 vs 1 -> root 10
        TraceOp::Union(8, 11), // size 2 vs 2 -> root 8
        TraceOp::Union(10, 4), // size 4 (root 8) vs size 8 (root 0) -> larger size root 0 wins
        TraceOp::Rollback(0), // full unwind to 12 singletons
    ];
    assert_solver_matches_vm("explicit_root_ties_12", 12, &tie_ops);

    // 2. Worst-case equal-size binomial tree on n = 64 with checkpoints at every doubling level.
    let m = 64;
    let mut bin_ops = Vec::new();
    let mut step = 1;
    let mut live_count = 1usize;
    while step < m {
        let mut i = 0;
        while i < m {
            // Alternate argument order so ties are tested in both directions.
            if (i / (step * 2)) % 2 == 0 {
                bin_ops.push(TraceOp::Union(i, i + step));
            } else {
                bin_ops.push(TraceOp::Union(i + step, i));
            }
            i += step * 2;
        }
        bin_ops.push(TraceOp::Checkpoint);
        live_count += 1;
        step *= 2;
    }
    // Unwind level by level, verifying exact canonical roots at every intermediate height.
    for idx in (0..live_count - 1).rev() {
        bin_ops.push(TraceOp::Rollback(idx));
    }
    assert_solver_matches_vm("binomial_tree_64", m, &bin_ops);
}

#[test]
fn solver_dsu_matches_vm_std_dsu_on_nested_rollback_stale_and_foreign_tokens() {
    let ops = vec![
        // Adjacent zero-merge checkpoints: rolling back live[0] invalidates live[1] -> stale[0].
        TraceOp::Checkpoint,       // live[1] at history_len = 0
        TraceOp::Rollback(0),      // evicts live[1] -> stale[0]
        TraceOp::TryStaleRollback(0),
        // Layer 1 merges + duplicate no-op
        TraceOp::Union(2, 0),
        TraceOp::Union(1, 2),
        TraceOp::Union(0, 1), // duplicate
        TraceOp::Checkpoint,  // live[1] at history_len = 2
        // Layer 2 merges
        TraceOp::Union(4, 3),
        TraceOp::Union(2, 4),
        TraceOp::Checkpoint,  // live[2] at history_len = 4
        // Layer 3 merges
        TraceOp::Union(6, 5),
        TraceOp::Union(7, 6),
        TraceOp::Union(0, 7),
        // Unwind layer 3 -> back to live[2]
        TraceOp::Rollback(2),
        // Unwind layer 2 -> back to live[1]; live[2] becomes stale[1]
        TraceOp::Rollback(1),
        // Regrow an alternative branch from live[1] to the exact same history_len (4) as stale[1]!
        TraceOp::Union(5, 6),
        TraceOp::Union(6, 7),
        // Stale token with matching history_len MUST be rejected without mutating state.
        TraceOp::TryStaleRollback(1),
        // Foreign token MUST be rejected without mutating state.
        TraceOp::TryForeignRollback,
        // Out-of-bounds find MUST be rejected without mutating state.
        TraceOp::TryOobFind(8),
        // Reuse live[1] again, then unwind to live[0] (invalidating live[1] -> stale[2]).
        TraceOp::Rollback(1),
        TraceOp::Union(3, 7),
        TraceOp::Rollback(0),
        TraceOp::TryStaleRollback(2),
    ];
    assert_solver_matches_vm("nested_stale_and_foreign_8", 8, &ops);
}

#[test]
fn solver_dsu_matches_vm_std_dsu_across_deterministic_prng_traces() {
    // Mirrors the deterministic LCG from `crates/library/tests/it/dsu.rs` across its 4 Part B seeds
    // plus 2 tie-heavy small-universe seeds (`n = 8`), verifying every canonical root on every step.
    let cases: &[(i64, usize, usize)] = &[
        (11, 16, 80),
        (29, 16, 80),
        (101, 16, 80),
        (2026, 16, 80),
        (4242, 8, 90),
        (9001, 8, 90),
    ];

    for &(seed, n, steps) in cases {
        let mut st = seed;
        let mut next_rand = || -> usize {
            st = (st * 1103515245 + 12345) % 2147483647;
            if st < 0 {
                st = -st;
            }
            st as usize
        };

        let mut ops = Vec::new();
        let mut live_len = 1usize;
        let mut stale_len = 0usize;

        for _ in 0..steps {
            let op = next_rand() % 10;
            if op < 5 {
                let a = next_rand() % n;
                let b = next_rand() % n;
                ops.push(TraceOp::Union(a, b));
            } else if op < 7 {
                ops.push(TraceOp::Checkpoint);
                live_len += 1;
            } else if op < 9 {
                let pick = next_rand() % live_len;
                ops.push(TraceOp::Rollback(pick));
                let evicted = live_len - (pick + 1);
                live_len = pick + 1;
                for _ in 0..evicted {
                    ops.push(TraceOp::TryStaleRollback(stale_len));
                    stale_len += 1;
                }
            } else if next_rand() % 2 == 0 {
                ops.push(TraceOp::TryForeignRollback);
            } else {
                ops.push(TraceOp::TryOobFind(n));
            }
        }

        assert_solver_matches_vm(&format!("prng_seed_{seed}_n_{n}"), n, &ops);
    }
}
