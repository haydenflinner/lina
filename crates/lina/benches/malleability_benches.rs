//! Malleability-cost benchmarks, written after reading ChrysaLisp's
//! docs/ai_digest/malleability.md. Two questions:
//!
//! 1. What does dynamic dispatch cost in Mimas today, and how does it scale
//!    with the number of implementers the dispatch chain tests? ChrysaLisp
//!    caches a slot on the interned symbol so a method lookup is amortized
//!    O(1); Mimas compiles pact/union dispatch to an `IsInstance` chain,
//!    which is O(position) per call. The matrix below measures direct
//!    (monomorphic) calls against pact-dispatched calls at 1/4/16/64
//!    implementers, with the receiver at the first and last chain position,
//!    plus a polymorphic union call site.
//!
//! 2. What does one method redefinition cost? ChrysaLisp monkey-patching is
//!    a single hmap write plus cache repair; Mimas compiles whole programs,
//!    so one edit re-pays compile + instantiate + top-level re-run. The
//!    scaling curve is the quantitative contrast — the malleability price
//!    a host pays per edit as a page grows.

use std::{fmt::Write as _, hint::black_box, time::Duration};

use criterion::{BatchSize, Criterion, criterion_group, criterion_main};
use lina::{library, vm::Vm};

/// Hot-loop iterations per timed run. One iteration is one method call plus
/// loop overhead; the `mono` baseline carries the same loop overhead, so
/// `pact - mono` isolates the dispatch chain's cost.
const N: usize = 30_000;

/// Generate a program with `k` implementers of one pact. Every implementer
/// is a one-field struct with an identical method body so per-call work is
/// constant across k; only the dispatch chain length differs.
fn pact_program(k: usize, driver: &str) -> String {
    let mut s = String::from("pact Shape {\n    fn area(self) -> float;\n}\n");
    for i in 0..k {
        writeln!(s, "struct T{i} {{ x: float }}").unwrap();
        writeln!(s, "impl Shape for T{i} {{").unwrap();
        writeln!(s, "    fn area(self) -> float {{ self.x * 2.0 + 1.0 }}").unwrap();
        writeln!(s, "}}").unwrap();
    }
    // The measured call sites. `mono` is statically `T0` — a direct call,
    // no dispatch. `poly` takes the pact type — the compiled IsInstance
    // chain. Both loops are shaped identically so their difference is
    // dispatch alone.
    s.push_str(&format!(
        "fn mono(t: T0, n: int) -> float {{
    let acc = 0.0;
    for i in n {{ acc += t.area(); }}
    acc
}}
fn poly(s: Shape, n: int) -> float {{
    let acc = 0.0;
    for i in n {{ acc += s.area(); }}
    acc
}}
{driver}"
    ));
    s
}

fn dispatch(c: &mut Criterion) {
    let mut g = c.benchmark_group("dispatch");
    for &k in &[1usize, 4, 16, 64] {
        // Baseline: statically-typed receiver, direct call. Independent of k
        // at runtime but generated per-k so compile shape matches its row.
        let src = pact_program(k, &format!("mono(T0 {{ x = 1.5 }}, {N});"));
        g.bench_function(format!("mono_k{k}"), |b| {
            b.iter_batched(
                || Vm::compile(src.as_str(), library::std).unwrap(),
                |mut vm| {
                    vm.run().unwrap();
                    vm
                },
                BatchSize::PerIteration,
            )
        });
        // Receiver is the first-declared implementer: best case for a
        // declaration-ordered IsInstance chain.
        let src = pact_program(k, &format!("poly(T0 {{ x = 1.5 }}, {N});"));
        g.bench_function(format!("pact_first_k{k}"), |b| {
            b.iter_batched(
                || Vm::compile(src.as_str(), library::std).unwrap(),
                |mut vm| {
                    vm.run().unwrap();
                    vm
                },
                BatchSize::PerIteration,
            )
        });
        // Receiver is the last-declared implementer: worst case, every other
        // implementer's test fails first.
        let src = pact_program(k, &format!("poly(T{} {{ x = 1.5 }}, {N});", k - 1));
        g.bench_function(format!("pact_last_k{k}"), |b| {
            b.iter_batched(
                || Vm::compile(src.as_str(), library::std).unwrap(),
                |mut vm| {
                    vm.run().unwrap();
                    vm
                },
                BatchSize::PerIteration,
            )
        });
    }
    g.finish();
}

/// Polymorphic call site: one union-typed variable holds a different
/// implementer on rotation, so the same `.area()` site sees a different
/// receiver type on most iterations — the workload an inline cache would
/// either serve or thrash on. The `u = tX` assignments copy handles (no
/// allocation); the if-chain overhead is part of the workload and constant
/// across k.
fn union_program(k: usize) -> String {
    assert!(k >= 4);
    let mut s = String::from("pact Shape {\n    fn area(self) -> float;\n}\n");
    for i in 0..k {
        writeln!(s, "struct T{i} {{ x: float }}").unwrap();
        writeln!(s, "impl Shape for T{i} {{").unwrap();
        writeln!(s, "    fn area(self) -> float {{ self.x * 2.0 + 1.0 }}").unwrap();
        writeln!(s, "}}").unwrap();
    }
    let members: Vec<String> = (0..k).map(|i| format!("T{i}")).collect();
    writeln!(s, "type U = {}", members.join(" | ")).unwrap();
    s.push_str(&format!(
        "fn mixed(n: int) -> float {{
    let t0 = T0 {{ x = 1.5 }};
    let t1 = T1 {{ x = 1.5 }};
    let t2 = T2 {{ x = 1.5 }};
    let t3 = T3 {{ x = 1.5 }};
    let u: U = t0;
    let acc = 0.0;
    for i in n {{
        let r = i mod 4;
        if r == 0 {{ u = t0; }}
        else if r == 1 {{ u = t1; }}
        else if r == 2 {{ u = t2; }}
        else {{ u = t3; }}
        acc += u.area();
    }}
    acc
}}
mixed({N});"
    ));
    s
}

fn union_mixed(c: &mut Criterion) {
    let mut g = c.benchmark_group("dispatch_union");
    for &k in &[4usize, 16] {
        let src = union_program(k);
        g.bench_function(format!("mixed4_k{k}"), |b| {
            b.iter_batched(
                || Vm::compile(src.as_str(), library::std).unwrap(),
                |mut vm| {
                    vm.run().unwrap();
                    vm
                },
                BatchSize::PerIteration,
            )
        });
    }
    g.finish();
}

/// Generate the redefinition-scaling program: `types` implementers of one
/// pact. `salt` flips exactly one method body (T0's addend) and nothing
/// else — the shape of the smallest realistic hot edit.
fn scaling_program(types: usize, salt: usize) -> String {
    let mut s = String::from("pact Shape {\n    fn area(self) -> float;\n}\n");
    for i in 0..types {
        writeln!(s, "struct T{i} {{ x: float }}").unwrap();
        writeln!(s, "impl Shape for T{i} {{").unwrap();
        writeln!(s, "    fn area(self) -> float {{ self.x * 2.0 + {i}.0 }}").unwrap();
        writeln!(s, "}}").unwrap();
    }
    if salt != 0 {
        // T0's body is the one an edit touched: same shape, different
        // constant, so its cache key changes and every other body's does
        // not.
        s = s.replace("self.x * 2.0 + 0.0", &format!("self.x * 2.0 + 0.{}", salt));
    }
    // Top level builds instances of every type and folds them — the state a
    // live page would have to rebuild after a recompile-and-restart edit.
    s.push_str("let total = 0.0;\n");
    for i in 0..types {
        writeln!(s, "total += T{i} {{ x = 1.5 }}.area();").unwrap();
    }
    s
}

fn redefinition(c: &mut Criterion) {
    let mut g = c.benchmark_group("redefinition");
    // The pipeline floor under everything: a near-empty program. The gap
    // between this and any real compile is what the program's own source
    // costs; the floor itself is std/builtin solving plus pipeline fixed
    // cost that every edit re-pays regardless of caches.
    let tiny = "let x = 1;";
    g.bench_function("floor_cold", |b| {
        b.iter(|| {
            compile::body_cache_off(|| {
                Vm::compile(black_box(tiny), library::std).unwrap()
            })
        })
    });
    g.bench_function("floor_warm", |b| {
        b.iter(|| Vm::compile(black_box(tiny), library::std).unwrap())
    });
    // Same trivial program with no std installed at all: separates the
    // cost of installing+solving the standard library from the language
    // pipeline's own fixed cost. The gap between floor_warm and this is
    // the per-edit tax a frozen precompiled std would remove.
    g.bench_function("floor_nostd", |b| {
        b.iter(|| Vm::compile(black_box(tiny), |_| {}).unwrap())
    });
    for &types in &[5usize, 20, 50, 100, 200] {
        let base = scaling_program(types, 0);
        let edit = scaling_program(types, 1);
        // The full-compile cost: cache off, so no body reads or writes.
        // This is what a cold start pays and what one edit would cost if
        // the bodycache did not exist.
        g.bench_function(format!("cold_t{types}"), |b| {
            b.iter(|| {
                compile::body_cache_off(|| {
                    Vm::compile(black_box(base.as_str()), library::std).unwrap()
                })
            })
        });
        // The realistic hot edit: variant A compiles in the untimed setup
        // (warming every shared body), then the timed compile recompiles
        // variant B, which differs in exactly one method body. Across
        // iterations the two variants alternate — the alternating-edit
        // case — and both one-method variants enter the process-wide
        // cache, so this measures the steady-state edit-compile cost:
        // the full front pipeline plus keying, hits and relocation.
        g.bench_function(format!("edit_t{types}"), |b| {
            b.iter_batched(
                || Vm::compile(base.as_str(), library::std).unwrap(),
                |_| Vm::compile(black_box(edit.as_str()), library::std).unwrap(),
                BatchSize::PerIteration,
            )
        });
    }
    g.finish();
}

criterion_group! {
    name = dispatch_g;
    config = Criterion::default()
        .sample_size(10)
        .without_plots()
        .measurement_time(Duration::from_secs(4))
        .warm_up_time(Duration::from_secs(1));
    targets = dispatch, union_mixed
}
criterion_group! {
    name = redef_g;
    config = Criterion::default()
        .sample_size(10)
        .without_plots()
        .measurement_time(Duration::from_secs(3))
        .warm_up_time(Duration::from_secs(1));
    targets = redefinition
}
criterion_main!(dispatch_g, redef_g);
