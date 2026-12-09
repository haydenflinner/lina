//! Integration tests and zero-GC hot-loop benchmark for unboxed `value struct`s
//! and scoped `region r { ... }` bump arenas.

use std::time::Instant;
use vm::{Captured, Vm};

#[test]
fn value_struct_inline_copy_semantics_and_zero_gc() {
    let src = r#"
value struct Particle { x: float, y: float, vx: float, vy: float }

fn step(p: Particle, dt: float) -> Particle {
    Particle {
        x = p.x + p.vx * dt,
        y = p.y + p.vy * dt,
        vx = p.vx,
        vy = p.vy,
    }
}

fn test_copy() -> float {
    let a = Particle { x = 1.0, y = 2.0, vx = 3.0, vy = 4.0 };
    let b = a;
    b.x = 99.0;
    // Value semantics: mutating `b.x` must NOT mutate `a.x`!
    a.x + b.x
}

fn run_steps(n: int) -> float {
    let p = Particle { x = 0.0, y = 0.0, vx = 1.5, vy = -0.5 };
    let i = 0;
    while i < n {
        p = step(p, 0.01);
        i = i + 1;
    }
    p.x + p.y
}

fn run_10k() -> float { run_steps(10000) }
"#;
    let mut vm = Vm::compile(src, |_| {}).unwrap();
    vm.run().unwrap();

    let copy_res = vm.call_fn_result("test_copy").unwrap();
    assert_eq!(copy_res, Captured::Float(100.0));

    vm.reset_gc_charge_counter();
    let sum = vm.call_fn_result("run_10k").unwrap();
    let gc_bytes = vm.gc_bytes_charged();
    assert_eq!(
        gc_bytes, 0,
        "unboxed value struct hot loop charged {gc_bytes} GC bytes"
    );
    if let Captured::Float(v) = sum {
        assert!((v - 100.0).abs() < 1e-6, "unexpected sum {v}");
    } else {
        panic!("expected float, got {sum:?}");
    }
}

#[test]
fn scoped_region_arena_o1_reset_and_zero_gc() {
    let src = r#"
struct Scratch { a: float, b: float, c: float, d: float, e: float, f: float }

fn eval_pair(s1: Scratch, s2: Scratch, depth: int) -> float {
    if depth > 0 {
        return eval_pair(s2, s1, depth - 1);
    }
    s1.a + s2.a + s2.f
}

fn run_region_loop(n: int) -> float {
    let acc = 0.0;
    let i = 0;
    while i < n {
        let delta = region r {
            let s1 = Scratch { a = 1.0, b = 2.0, c = 3.0, d = 4.0, e = 5.0, f = 6.0 };
            let s2 = Scratch { a = s1.a + 0.5, b = s1.b, c = s1.c, d = s1.d, e = s1.e, f = s1.f };
            eval_pair(s1, s2, 0)
        };
        acc = acc + delta;
        i = i + 1;
    }
    acc
}

fn nested_and_early_return(flag: bool) -> int {
    region outer {
        let a = Scratch { a = 1.0, b = 2.0, c = 3.0, d = 4.0, e = 5.0, f = 6.0 };
        if flag {
            return 42;
        }
        region inner {
            let b = Scratch { a = a.a, b = a.b, c = a.c, d = a.d, e = a.e, f = a.f };
            if b.f > 5.0 { 10 } else { 0 }
        }
    }
}

fn test_early() -> int { nested_and_early_return(true) }
fn test_nested() -> int { nested_and_early_return(false) }
fn run_50k() -> float { run_region_loop(50000) }
"#;
    let mut vm = Vm::compile(src, |_| {}).unwrap();
    vm.run().unwrap();

    let early = vm.call_fn_result("test_early").unwrap();
    assert_eq!(early, Captured::Int(42));
    assert_eq!(
        vm.region_stats().2,
        0,
        "early return must unwind region stack to 0 live slots"
    );

    let nested = vm.call_fn_result("test_nested").unwrap();
    assert_eq!(nested, Captured::Int(10));
    assert_eq!(vm.region_stats().2, 0, "nested regions must unwind cleanly");

    vm.reset_gc_charge_counter();
    let total = vm.call_fn_result("run_50k").unwrap();
    let gc_bytes = vm.gc_bytes_charged();
    let (allocs, resets, live) = vm.region_stats();

    assert_eq!(
        gc_bytes, 0,
        "scoped region loop charged {gc_bytes} GC bytes"
    );
    assert_eq!(live, 0, "region arena must have 0 live slots after loop exit");
    assert!(
        allocs >= 100_000,
        "expected >=100k region bump allocs, got {allocs}"
    );
    assert!(
        resets >= 50_000,
        "expected >=50k O(1) region resets, got {resets}"
    );
    if let Captured::Float(v) = total {
        assert!((v - 425_000.0).abs() < 1e-3, "unexpected total {v}");
    } else {
        panic!("expected float, got {total:?}");
    }
}

/// Real 200,000-iteration hot-loop benchmark comparing:
/// 1. Baseline GC-boxed struct allocation per step,
/// 2. Unboxed `value struct` (0 GC bytes charged),
/// 3. Scoped `region r { ... }` bump arena for wide 6-field scratch structs (0 GC bytes charged).
#[test]
fn hot_loop_zero_gc_benchmark() {
    const ITERS: i64 = 200_000;

    // 1. Baseline GC-boxed Particle (non-value struct)
    let boxed_src = format!(
        r#"
struct Particle {{ x: float, y: float, vx: float, vy: float }}
fn make_step(p: Particle, dt: float) -> Particle {{
    let q = Particle {{ x = p.x + p.vx * dt, y = p.y + p.vy * dt, vx = p.vx, vy = p.vy }};
    q.vx = q.vx * 0.999999;
    q
}}
fn bench() -> float {{
    let p = Particle {{ x = 0.0, y = 0.0, vx = 1.0, vy = 2.0 }};
    let i = 0;
    while i < {ITERS} {{
        p = make_step(p, 0.01);
        i = i + 1;
    }}
    p.x + p.y
}}
"#
    );
    let mut vm_boxed = Vm::compile(&boxed_src, |_| {}).unwrap();
    vm_boxed.run().unwrap();
    vm_boxed.reset_gc_charge_counter();
    let t0 = Instant::now();
    let boxed_res = vm_boxed.call_fn_result("bench").unwrap();
    let boxed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let boxed_gc_bytes = vm_boxed.gc_bytes_charged();

    // 2. Unboxed `value struct Particle` (identical algorithm!)
    let unboxed_src = format!(
        r#"
value struct Particle {{ x: float, y: float, vx: float, vy: float }}
fn make_step(p: Particle, dt: float) -> Particle {{
    let q = Particle {{ x = p.x + p.vx * dt, y = p.y + p.vy * dt, vx = p.vx, vy = p.vy }};
    q.vx = q.vx * 0.999999;
    q
}}
fn bench() -> float {{
    let p = Particle {{ x = 0.0, y = 0.0, vx = 1.0, vy = 2.0 }};
    let i = 0;
    while i < {ITERS} {{
        p = make_step(p, 0.01);
        i = i + 1;
    }}
    p.x + p.y
}}
"#
    );
    let mut vm_unboxed = Vm::compile(&unboxed_src, |_| {}).unwrap();
    vm_unboxed.run().unwrap();
    vm_unboxed.reset_gc_charge_counter();
    let t1 = Instant::now();
    let unboxed_res = vm_unboxed.call_fn_result("bench").unwrap();
    let unboxed_ms = t1.elapsed().as_secs_f64() * 1000.0;
    let unboxed_gc_bytes = vm_unboxed.gc_bytes_charged();

    // 3. Wide 6-field scratch struct: GC-boxed vs `region r { ... }`
    // Recursive helper prevents inlining/scalar-replacement so real runtime
    // struct allocations are measured in both lanes.
    let scratch_boxed_src = format!(
        r#"
struct Scratch {{ a: float, b: float, c: float, d: float, e: float, f: float }}
fn touch(s: Scratch, depth: int) -> float {{
    if depth > 0 {{
        return 1.0 + touch(s, depth - 1);
    }}
    s.a = s.a + 0.5;
    s.a + s.b + s.c + s.d + s.e + s.f
}}
fn bench() -> float {{
    let acc = 0.0;
    let i = 0;
    while i < {ITERS} {{
        let s = Scratch {{ a = 1.0, b = 2.0, c = 3.0, d = 4.0, e = 5.0, f = 6.0 }};
        acc = acc + touch(s, 0);
        i = i + 1;
    }}
    acc
}}
"#
    );
    let mut vm_s_boxed = Vm::compile(&scratch_boxed_src, |_| {}).unwrap();
    vm_s_boxed.run().unwrap();
    vm_s_boxed.reset_gc_charge_counter();
    let t2 = Instant::now();
    let s_boxed_res = vm_s_boxed.call_fn_result("bench").unwrap();
    let s_boxed_ms = t2.elapsed().as_secs_f64() * 1000.0;
    let s_boxed_gc_bytes = vm_s_boxed.gc_bytes_charged();

    let scratch_region_src = format!(
        r#"
struct Scratch {{ a: float, b: float, c: float, d: float, e: float, f: float }}
fn touch(s: Scratch, depth: int) -> float {{
    if depth > 0 {{
        return 1.0 + touch(s, depth - 1);
    }}
    s.a = s.a + 0.5;
    s.a + s.b + s.c + s.d + s.e + s.f
}}
fn bench() -> float {{
    let acc = 0.0;
    let i = 0;
    while i < {ITERS} {{
        let v = region r {{
            let s = Scratch {{ a = 1.0, b = 2.0, c = 3.0, d = 4.0, e = 5.0, f = 6.0 }};
            touch(s, 0)
        }};
        acc = acc + v;
        i = i + 1;
    }}
    acc
}}
"#
    );
    let mut vm_s_region = Vm::compile(&scratch_region_src, |_| {}).unwrap();
    vm_s_region.run().unwrap();
    vm_s_region.reset_gc_charge_counter();
    let t3 = Instant::now();
    let s_region_res = vm_s_region.call_fn_result("bench").unwrap();
    let s_region_ms = t3.elapsed().as_secs_f64() * 1000.0;
    let s_region_gc_bytes = vm_s_region.gc_bytes_charged();
    let (reg_allocs, reg_resets, reg_live) = vm_s_region.region_stats();

    eprintln!(
        "\n=== Phase C Zero-GC Hot-Loop Benchmark ({ITERS} iterations) ===\n\
         Particle GC-boxed   : {boxed_ms:.2} ms | GC charged: {boxed_gc_bytes} bytes\n\
         Particle value      : {unboxed_ms:.2} ms | GC charged: {unboxed_gc_bytes} bytes\n\
         Scratch6 GC-boxed   : {s_boxed_ms:.2} ms | GC charged: {s_boxed_gc_bytes} bytes\n\
         Scratch6 region r   : {s_region_ms:.2} ms | GC charged: {s_region_gc_bytes} bytes | region_allocs={reg_allocs} resets={reg_resets} live={reg_live}\n"
    );

    assert_eq!(
        boxed_res, unboxed_res,
        "unboxed value struct must match GC-boxed result"
    );
    assert_eq!(
        s_boxed_res, s_region_res,
        "region arena must match GC-boxed result"
    );
    assert!(
        boxed_gc_bytes > 0,
        "baseline boxed struct should charge GC bytes"
    );
    assert_eq!(
        unboxed_gc_bytes, 0,
        "unboxed value struct must charge 0 GC bytes"
    );
    assert!(
        s_boxed_gc_bytes > 0,
        "baseline 6-field scratch should charge GC bytes"
    );
    assert_eq!(
        s_region_gc_bytes, 0,
        "region arena scratch must charge 0 GC bytes"
    );
    assert_eq!(reg_live, 0, "region arena must reclaim all slots on exit");
}
