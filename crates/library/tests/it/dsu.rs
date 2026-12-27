//! Comprehensive tests for `std::dsu` (ordinary `Dsu` and `RollbackDsu`),
//! including deterministic differential tests against a simple flat-array oracle,
//! adversarial chains, nested rollback, token validity, bounds-before-mutation,
//! and module privacy enforcement.

// r[verify lina.std.dsu.equivalence]
test_run!(
    dsu_basic_empty_duplicates_transitivity_and_ties,
    r#"
    use std::dsu;

    // Empty DSU
    let empty = dsu::new(0)!;
    let empty_rb = dsu::rollback_new(0)!;

    // Negative size rejected
    let neg_msg = "";
    let _ = dsu::new(-3) absolve |e| { neg_msg = f"{e}"; dsu::new(0)! };
    let neg_rb_msg = "";
    let _ = dsu::rollback_new(-2) absolve |e| { neg_rb_msg = f"{e}"; dsu::rollback_new(0)! };

    // Transitivity, duplicates, sizes, counts, deterministic tie-breaking
    let s = dsu::new(6)!;
    let m1 = dsu::union(s, 3, 1)!;   // tie (1 == 1) -> keeps smaller root 1
    let dup1 = dsu::union(s, 1, 3)!; // duplicate -> false
    let self1 = dsu::union(s, 3, 3)!; // self no-op -> false
    let m2 = dsu::union(s, 5, 4)!;   // tie (1 == 1) -> keeps smaller root 4
    let m3 = dsu::union(s, 4, 2)!;   // size 2 vs 1 -> keeps 4 (size 3)
    let m4 = dsu::union(s, 3, 5)!;   // size 2 (root 1) vs size 3 (root 4) -> keeps 4 (size 5)

    // Symmetric tie test: union(a, b) and union(b, a) produce identical roots
    let sa = dsu::new(4)!;
    let sb = dsu::new(4)!;
    let _ = dsu::union(sa, 2, 0)!;
    let _ = dsu::union(sb, 0, 2)!;
    let _ = dsu::union(sa, 3, 1)!;
    let _ = dsu::union(sb, 1, 3)!;
    let _ = dsu::union(sa, 3, 2)!;
    let _ = dsu::union(sb, 0, 1)!;
    let sym_ok = true;
    for k in 0 .. 4 {
        if dsu::find(sa, k)! != dsu::find(sb, k)! { sym_ok = false; }
    }
    "#,
    "dsu::len(empty)" => "0",
    "dsu::count(empty)" => "0",
    "dsu::rollback_len(empty_rb)" => "0",
    "dsu::rollback_count(empty_rb)" => "0",
    "neg_msg.contains(\"negative size\")" => "true",
    "neg_rb_msg.contains(\"negative size\")" => "true",
    "m1" => "true",
    "dup1" => "false",
    "self1" => "false",
    "m2 && m3 && m4" => "true",
    "dsu::find(s, 1)!" => "4",
    "dsu::find(s, 3)!" => "4",
    "dsu::find(s, 0)!" => "0",
    "dsu::connected(s, 1, 2)!" => "true",
    "dsu::connected(s, 0, 1)!" => "false",
    "dsu::size(s, 3)!" => "5",
    "dsu::size(s, 0)!" => "1",
    "dsu::count(s)" => "2",
    "dsu::len(s)" => "6",
    "sym_ok" => "true",
);

test_run!(
    dsu_invalid_indices_checked_before_mutation,
    r#"
    use std::dsu;

    // Empty DSU rejects index 0 on every indexed operation
    let e = dsu::new(0)!;
    let e_find = "";
    let _ = dsu::find(e, 0) absolve |msg| { e_find = f"{msg}"; -1 };
    let e_union = "";
    let _ = dsu::union(e, 0, 0) absolve |msg| { e_union = f"{msg}"; false };
    let e_conn = "";
    let _ = dsu::connected(e, 0, 0) absolve |msg| { e_conn = f"{msg}"; false };
    let e_size = "";
    let _ = dsu::size(e, 0) absolve |msg| { e_size = f"{msg}"; -1 };

    // Non-empty DSU & RollbackDsu reject invalid indices without mutating state
    let s = dsu::new(4)!;
    let r = dsu::rollback_new(4)!;
    let _ = dsu::union(s, 0, 1)!;
    let _ = dsu::rollback_union(r, 0, 1)!;

    let errs = 0;
    let _ = dsu::union(s, 0, 4) absolve |_| { errs += 1; false };
    let _ = dsu::union(s, -1, 2) absolve |_| { errs += 1; false };
    let _ = dsu::connected(s, 1, 99) absolve |_| { errs += 1; false };
    let _ = dsu::connected(s, -5, 1) absolve |_| { errs += 1; false };
    let _ = dsu::find(s, 4) absolve |_| { errs += 1; -1 };
    let _ = dsu::size(s, -1) absolve |_| { errs += 1; -1 };

    let rb_errs = 0;
    let _ = dsu::rollback_union(r, 0, 4) absolve |_| { rb_errs += 1; false };
    let _ = dsu::rollback_union(r, -1, 2) absolve |_| { rb_errs += 1; false };
    let _ = dsu::rollback_connected(r, 1, 4) absolve |_| { rb_errs += 1; false };
    let _ = dsu::rollback_find(r, -2) absolve |_| { rb_errs += 1; -1 };
    let _ = dsu::rollback_size(r, 4) absolve |_| { rb_errs += 1; -1 };
    "#,
    "e_find.contains(\"out of bounds\")" => "true",
    "e_union.contains(\"out of bounds\")" => "true",
    "e_conn.contains(\"out of bounds\")" => "true",
    "e_size.contains(\"out of bounds\")" => "true",
    "errs" => "6",
    "rb_errs" => "5",
    "dsu::count(s)" => "3",
    "dsu::size(s, 0)!" => "2",
    "dsu::rollback_count(r)" => "3",
    "dsu::history_len(r)" => "1",
    "dsu::rollback_size(r, 0)!" => "2",
);

// r[verify lina.std.dsu.rollback]
test_run!(
    dsu_rollback_nested_branching_and_token_validity,
    r#"
    use std::dsu;

    let r = dsu::rollback_new(8)!;
    let cp0 = dsu::checkpoint(r);

    // No-op rollback immediately after checkpoint
    dsu::rollback(r, cp0)!;
    let noop_ok = dsu::rollback_count(r) == 8 && dsu::history_len(r) == 0;

    // Layer 1 merges + duplicate no-op
    let _ = dsu::rollback_union(r, 0, 1)!;
    let _ = dsu::rollback_union(r, 1, 2)!;
    let dup = dsu::rollback_union(r, 0, 2)!;
    let hist_l1 = dsu::history_len(r); // 2 (duplicate did not push)
    let cp1 = dsu::checkpoint(r);

    // Layer 2 merges
    let _ = dsu::rollback_union(r, 3, 4)!;
    let _ = dsu::rollback_union(r, 2, 4)!;
    let cp2 = dsu::checkpoint(r);

    // Layer 3 merges + reads (must not compress or corrupt rollback)
    let _ = dsu::rollback_union(r, 5, 6)!;
    let _ = dsu::rollback_union(r, 6, 7)!;
    let _ = dsu::rollback_union(r, 0, 7)!;
    let all_conn = dsu::rollback_connected(r, 1, 7)! && dsu::rollback_size(r, 5)! == 8 && dsu::rollback_count(r) == 1;

    // Roll back to cp2: undoes layer 3, keeps layer 1 + 2
    dsu::rollback(r, cp2)!;
    let at_cp2 = dsu::rollback_count(r) == 4
        && dsu::history_len(r) == 4
        && dsu::rollback_connected(r, 0, 4)!
        && !dsu::rollback_connected(r, 5, 6)!
        && dsu::rollback_size(r, 0)! == 5;

    // Roll back to cp1: invalidates cp2, keeps cp1 valid
    dsu::rollback(r, cp1)!;
    let at_cp1 = dsu::rollback_count(r) == 6
        && dsu::history_len(r) == 2
        && dsu::rollback_connected(r, 0, 2)!
        && !dsu::rollback_connected(r, 3, 4)!
        && dsu::rollback_size(r, 1)! == 3;

    // Take an alternative branch from cp1 that reaches the same history_len (4) as cp2
    let _ = dsu::rollback_union(r, 5, 6)!;
    let _ = dsu::rollback_union(r, 6, 7)!;
    // Stale cp2 MUST be rejected even though history_len == 4 again, without mutating r!
    let stale_msg = "";
    let _ = dsu::rollback(r, cp2) absolve |e| { stale_msg = f"{e}"; () };
    let after_stale = dsu::rollback_connected(r, 5, 7)! && dsu::history_len(r) == 4 && dsu::rollback_count(r) == 4;

    // Reusing cp1 again works cleanly
    dsu::rollback(r, cp1)!;
    let reused_cp1 = !dsu::rollback_connected(r, 5, 6)! && dsu::history_len(r) == 2 && dsu::rollback_count(r) == 6;

    // Cross-instance token rejection (no mutation to either instance)
    let other = dsu::rollback_new(8)!;
    let _ = dsu::rollback_union(other, 0, 7)!;
    let other_cp = dsu::checkpoint(other);
    let cross_msg = "";
    let _ = dsu::rollback(r, other_cp) absolve |e| { cross_msg = f"{e}"; () };
    let after_cross = dsu::rollback_connected(r, 0, 2)! && dsu::history_len(r) == 2
        && dsu::rollback_connected(other, 0, 7)! && dsu::history_len(other) == 1;

    // Default-initialized Checkpoint token rejected without panic or mutation
    let bad_cp = dsu::Checkpoint::default();
    let def_msg = "";
    let _ = dsu::rollback(r, bad_cp) absolve |e| { def_msg = f"{e}"; () };
    let after_def = dsu::rollback_connected(r, 0, 2)! && dsu::history_len(r) == 2;

    // Roll back all the way to cp0; cp1 becomes stale
    dsu::rollback(r, cp0)!;
    let at_cp0 = dsu::rollback_count(r) == 8 && dsu::history_len(r) == 0 && !dsu::rollback_connected(r, 0, 1)!;
    let cp1_stale = "";
    let _ = dsu::rollback(r, cp1) absolve |e| { cp1_stale = f"{e}"; () };
    "#,
    "noop_ok" => "true",
    "dup" => "false",
    "hist_l1" => "2",
    "all_conn" => "true",
    "at_cp2" => "true",
    "at_cp1" => "true",
    "stale_msg.contains(\"stale\")" => "true",
    "after_stale" => "true",
    "reused_cp1" => "true",
    "cross_msg.contains(\"different RollbackDsu\")" => "true",
    "after_cross" => "true",
    "def_msg.contains(\"invalid\")" => "true",
    "after_def" => "true",
    "at_cp0" => "true",
    "cp1_stale.contains(\"stale\")" => "true",
);

test_run!(
    dsu_adversarial_chains_and_balanced_depth,
    r#"
    use std::dsu;

    // 1. Forward and reverse adversarial linear chains of length 128
    let n = 128;
    let fwd = dsu::new(n)!;
    let rev = dsu::new(n)!;
    let rb_fwd = dsu::rollback_new(n)!;
    let cp_mid = dsu::checkpoint(rb_fwd);
    let ok = true;

    for i in 0 .. n - 1 {
        if !dsu::union(fwd, i, i + 1)! { ok = false; }
        if !dsu::union(rev, n - 1 - i, n - 2 - i)! { ok = false; }
        if !dsu::rollback_union(rb_fwd, i, i + 1)! { ok = false; }
        if i == 63 { cp_mid = dsu::checkpoint(rb_fwd); }
    }
    if dsu::count(fwd) != 1 || dsu::count(rev) != 1 || dsu::rollback_count(rb_fwd) != 1 { ok = false; }
    if dsu::size(fwd, n - 1)! != n || dsu::size(rev, 0)! != n { ok = false; }
    // Repeated find across the chain must stay consistent
    let r_fwd = dsu::find(fwd, 0)!;
    let r_rev = dsu::find(rev, 0)!;
    for k in 0 .. n {
        if dsu::find(fwd, k)! != r_fwd { ok = false; }
        if dsu::find(rev, k)! != r_rev { ok = false; }
        if dsu::rollback_find(rb_fwd, k)! != r_fwd { ok = false; }
    }

    // Roll back half the chain
    dsu::rollback(rb_fwd, cp_mid)!;
    if dsu::rollback_count(rb_fwd) != 64 { ok = false; }
    if dsu::rollback_size(rb_fwd, 0)! != 65 { ok = false; }
    if !dsu::rollback_connected(rb_fwd, 0, 64)! { ok = false; }
    if dsu::rollback_connected(rb_fwd, 64, 65)! { ok = false; }

    // 2. Worst-case union-by-size binomial-tree merges (n = 64 -> max depth 6)
    let m = 64;
    let b = dsu::new(m)!;
    let rb = dsu::rollback_new(m)!;
    let step = 1;
    while step < m {
        let i = 0;
        while i < m {
            let merged_b = dsu::union(b, i, i + step)!;
            let merged_rb = dsu::rollback_union(rb, i, i + step)!;
            if !merged_b || !merged_rb { ok = false; }
            i += step * 2;
        }
        step *= 2;
    }
    // Equal-size tie break always picks smaller root, so final root is 0
    for k in 0 .. m {
        if dsu::find(b, k)! != 0 || dsu::rollback_find(rb, k)! != 0 { ok = false; }
        if dsu::size(b, k)! != m || dsu::rollback_size(rb, k)! != m { ok = false; }
    }
    "#,
    "ok" => "true",
);

// r[verify lina.std.dsu.partition]
test_run!(
    dsu_differential_oracle_ordinary_and_rollback,
    r#"
    use std::dsu;

    // Simple obviously-correct oracle: flat component-id array.
    // Every merge scans 0..n and rewrites all members of the merged class.
    fn oracle_new(n: int) -> [int] {
        [i for i in 0 .. n]
    }
    fn oracle_clone(o: [int]) -> [int] {
        [x for x in o]
    }
    fn oracle_union(o: [int], a: int, b: int) -> bool {
        let ca = o[a];
        let cb = o[b];
        if ca == cb { return false; }
        for i in 0 .. o.len() {
            if o[i] == cb { o[i] = ca; }
        }
        true
    }
    fn oracle_size(o: [int], x: int) -> int {
        let cx = o[x];
        let c = 0;
        for v in o { if v == cx { c += 1; } }
        c
    }
    fn oracle_count(o: [int]) -> int {
        let seen: [int] = [];
        for v in o {
            if !(v in seen) { seen.push(v); }
        }
        seen.len()
    }

    // Deterministic LCG
    fn next_rand(st: [int]) -> int {
        st[0] = (st[0] * 1103515245 + 12345) mod 2147483647;
        if st[0] < 0 { st[0] = -st[0]; }
        st[0]
    }

    let ok = true;
    // Part A: Differential ordinary Dsu vs RollbackDsu vs oracle across 6 seeds
    for seed in [1, 7, 42, 1337, 99991, 314159] {
        let n = 18;
        let s = dsu::new(n)!;
        let rb = dsu::rollback_new(n)!;
        let o = oracle_new(n);
        let rng = [seed];
        for _step in 0 .. 45 {
            let a = next_rand(rng) mod n;
            let b = next_rand(rng) mod n;
            let m_o = oracle_union(o, a, b);
            let m_s = dsu::union(s, a, b)!;
            let m_r = dsu::rollback_union(rb, a, b)!;
            if m_s != m_o || m_r != m_o { ok = false; }
            if dsu::count(s) != oracle_count(o) || dsu::rollback_count(rb) != oracle_count(o) { ok = false; }
            // Check exact root parity between Dsu and RollbackDsu + sizes + connectivity vs oracle
            for x in 0 .. n {
                let rx = dsu::find(s, x)!;
                let rrx = dsu::rollback_find(rb, x)!;
                if rx != rrx { ok = false; }
                let osz = oracle_size(o, x);
                if dsu::size(s, x)! != osz || dsu::rollback_size(rb, x)! != osz { ok = false; }
            }
            for _q in 0 .. 4 {
                let u = next_rand(rng) mod n;
                let v = next_rand(rng) mod n;
                let oc = o[u] == o[v];
                if dsu::connected(s, u, v)! != oc || dsu::rollback_connected(rb, u, v)! != oc { ok = false; }
            }
        }
    }

    // Part B: Differential RollbackDsu vs snapshot-stack oracle with nested checkpoints & rollbacks
    for seed in [11, 29, 101, 2026] {
        let n = 16;
        let rb = dsu::rollback_new(n)!;
        let o = oracle_new(n);
        let cps: [dsu::Checkpoint] = [dsu::checkpoint(rb)];
        let snaps: [[int]] = [oracle_clone(o)];
        let rng = [seed];

        for _step in 0 .. 70 {
            let op = next_rand(rng) mod 10;
            if op < 5 {
                // union (including occasional duplicates/self-unions)
                let a = next_rand(rng) mod n;
                let b = next_rand(rng) mod n;
                let mo = oracle_union(o, a, b);
                let mr = dsu::rollback_union(rb, a, b)!;
                if mr != mo { ok = false; }
            } else if op < 7 {
                // push nested checkpoint
                cps.push(dsu::checkpoint(rb));
                snaps.push(oracle_clone(o));
            } else if op < 9 {
                // roll back to a random live checkpoint (popping strictly newer ones)
                let pick = next_rand(rng) mod cps.len();
                dsu::rollback(rb, cps[pick])!;
                o = oracle_clone(snaps[pick]);
                while cps.len() > pick + 1 {
                    let stale = cps.pop()!;
                    let _ = snaps.pop();
                    // Verify popped checkpoint is now stale!
                    let rejected = false;
                    let _ = dsu::rollback(rb, stale) absolve |_| { rejected = true; () };
                    if !rejected { ok = false; }
                }
            } else {
                // invalid index attempt must not perturb state
                let bad_rej = false;
                let _ = dsu::rollback_union(rb, 0, n) absolve |_| { bad_rej = true; false };
                if !bad_rej { ok = false; }
            }

            if dsu::rollback_count(rb) != oracle_count(o) { ok = false; }
            for x in 0 .. n {
                if dsu::rollback_size(rb, x)! != oracle_size(o, x) { ok = false; }
            }
            for u in 0 .. n {
                let v = (u + 5) mod n;
                if dsu::rollback_connected(rb, u, v)! != (o[u] == o[v]) { ok = false; }
            }
        }
    }
    "#,
    "ok" => "true",
);

test_run!(
    dsu_method_syntax_parity,
    r#"
    use std::dsu::{Dsu, RollbackDsu};

    let s = Dsu::new(5)!;
    let m1 = s.union(0, 2)!;
    let m2 = s.union(2, 4)!;
    let m3 = s.union(0, 4)!;

    let r = RollbackDsu::new(5)!;
    let cp = r.checkpoint();
    let _ = r.union(1, 3)!;
    let before_rb = r.connected(1, 3)! && r.size(1)! == 2 && r.count() == 4 && r.history_len() == 1;
    r.rollback(cp)!;
    let after_rb = !r.connected(1, 3)! && r.size(1)! == 1 && r.count() == 5 && r.history_len() == 0;
    "#,
    "m1 && m2 && !m3" => "true",
    "s.find(4)! == 0 && s.connected(0, 4)! && s.size(2)! == 3 && s.count() == 3 && s.len() == 5" => "true",
    "before_rb && after_rb" => "true",
);

test_fail!(
    dsu_private_helpers_are_sealed,
    r#"
    use std::dsu;
    let s = dsu::new(3)!;
    let _ = dsu::find_halving(s, 0);
    "#,
);

test_fail!(
    rollback_dsu_private_helpers_are_sealed,
    r#"
    use std::dsu;
    let r = dsu::rollback_new(3)!;
    let _ = dsu::find_no_compress(r, 0);
    "#,
);

test_fail!(
    dsu_bounds_helper_is_sealed,
    r#"
    use std::dsu;
    let _ = dsu::check_index(3, 0, "find");
    "#,
);

test_run!(
    dsu_roots_snapshot_is_flat_and_independent,
    r#"
    use std::dsu;
    let empty = dsu::roots(dsu::new(0)!);
    let s = dsu::new(5)!;
    let _ = s.union(2, 3)!;
    let _ = s.union(0, 1)!;
    let _ = s.union(0, 2)!;
    let old = s.roots();
    let _ = s.union(3, 4)!;
    let current = dsu::roots(s);
    current[0] = 4;
    "#,
    "empty.len()" => "0",
    "old == [0, 0, 0, 0, 4]" => "true",
    "current == [4, 0, 0, 0, 0]" => "true",
    "s.roots() == [0, 0, 0, 0, 0]" => "true",
    "s.count()" => "1"
);
