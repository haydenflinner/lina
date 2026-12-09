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

#[test]
fn plain_struct_auto_inferred_zero_gc_and_aliasing_preserved() {
    // 1. Plain unannotated `struct` (<= 4 scalar fields, local-only mutation)
    // automatically gets zero-GC `Val::InlineStruct` storage with no keyword!
    let auto_src = r#"
struct Particle { x: float, y: float, vx: float, vy: float }
struct OptPair { a: int?, b: float? }

fn step(p: Particle, dt: float) -> Particle {
    let q = Particle {
        x = p.x + p.vx * dt,
        y = p.y + p.vy * dt,
        vx = p.vx,
        vy = p.vy,
    };
    q.vx = q.vx * 1.0;
    q
}

fn run_plain_10k() -> float {
    let p = Particle { x = 0.0, y = 0.0, vx = 1.5, vy = -0.5 };
    let i = 0;
    while i < 10000 {
        p = step(p, 0.01);
        i = i + 1;
    }
    p.x + p.y
}

fn run_opt_10k() -> int {
    let acc = 0;
    let i = 0;
    while i < 10000 {
        let o = OptPair { a = i, b = null };
        acc = acc + (o.a ?? 0);
        i = i + 1;
    }
    acc
}
"#;
    let mut vm_auto = Vm::compile(auto_src, |_| {}).unwrap();
    vm_auto.run().unwrap();

    vm_auto.reset_gc_charge_counter();
    let sum = vm_auto.call_fn_result("run_plain_10k").unwrap();
    assert_eq!(
        vm_auto.gc_bytes_charged(),
        0,
        "plain eligible struct should auto-unbox with 0 GC bytes"
    );
    if let Captured::Float(v) = sum {
        assert!((v - 100.0).abs() < 1e-6, "unexpected sum {v}");
    } else {
        panic!("expected float, got {sum:?}");
    }

    vm_auto.reset_gc_charge_counter();
    let opt_sum = vm_auto.call_fn_result("run_opt_10k").unwrap();
    assert_eq!(
        vm_auto.gc_bytes_charged(),
        0,
        "optional-scalar plain struct should auto-unbox with 0 GC bytes"
    );
    assert_eq!(opt_sum, Captured::Int(49_995_000));

    // 2. Plain structs with observable reference-identity mutation hazards
    // (shared alias mutation, parameter mutation, closure-captured mutation,
    // or >4 fields) MUST stay boxed and preserve exact Mimas reference semantics!
    let ref_src = r#"
struct AliasBox { x: int }
struct ParamBox { x: int }
struct ClosureBox { x: int }
struct WideBox { a: float, b: float, c: float, d: float, e: float }

fn test_alias_ref() -> int {
    let a = AliasBox { x = 1 };
    let b = a;
    b.x = 99;
    // Reference semantics preserved: mutating `b.x` mutates `a.x`!
    a.x
}

fn bump(p: ParamBox) {
    p.x = p.x + 1;
}

fn test_param_ref() -> int {
    let p = ParamBox { x = 41 };
    bump(p);
    p.x
}

fn test_closure_ref() -> int {
    let c = ClosureBox { x = 1 };
    let read = || c.x;
    c.x = 7;
    read()
}

fn touch_wide(w: WideBox, depth: int) -> float {
    if depth > 0 {
        return 1.0 + touch_wide(w, depth - 1);
    }
    w.a = w.a + 0.5;
    w.a + w.e
}

fn run_wide_1k() -> float {
    let acc = 0.0;
    let i = 0;
    while i < 1000 {
        let w = WideBox { a = 1.0, b = 2.0, c = 3.0, d = 4.0, e = 5.0 };
        acc = acc + touch_wide(w, 0);
        i = i + 1;
    }
    acc
}
"#;
    let mut vm_ref = Vm::compile(ref_src, |_| {}).unwrap();
    vm_ref.run().unwrap();
    assert_eq!(vm_ref.call_fn_result("test_alias_ref").unwrap(), Captured::Int(99));
    assert_eq!(vm_ref.call_fn_result("test_param_ref").unwrap(), Captured::Int(42));
    assert_eq!(vm_ref.call_fn_result("test_closure_ref").unwrap(), Captured::Int(7));

    vm_ref.reset_gc_charge_counter();
    let wide = vm_ref.call_fn_result("run_wide_1k").unwrap();
    assert_eq!(wide, Captured::Float(6500.0));
    assert!(
        vm_ref.gc_bytes_charged() > 0,
        "5-field struct exceeds 4-field inline limit and must stay boxed"
    );
}

/// Real 200,000-iteration hot-loop benchmark comparing:
/// 1. Plain unannotated `struct Particle` (automatically inferred unboxed `Val::InlineStruct`, 0 B GC),
/// 2. Explicit `value struct Particle` (compile-time guarantee, 0 B GC),
/// 3. Shared-ref mutated `struct Particle` (param mutation forces boxed `Val::Instance`, ~9.6 MB GC),
/// 4. Wide 6-field scratch struct: GC-boxed vs `region r { ... }` bump arena (0 B GC).
#[test]
fn hot_loop_zero_gc_benchmark() {
    const ITERS: i64 = 200_000;

    // 1. Plain unannotated `struct Particle` — automatically inferred unboxed!
    let plain_auto_src = format!(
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
    let mut vm_plain = Vm::compile(&plain_auto_src, |_| {}).unwrap();
    vm_plain.run().unwrap();
    vm_plain.reset_gc_charge_counter();
    let t0 = Instant::now();
    let plain_res = vm_plain.call_fn_result("bench").unwrap();
    let plain_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let plain_gc_bytes = vm_plain.gc_bytes_charged();

    // 2. Explicit `value struct Particle` (compile-time guarantee; identical algorithm!)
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

    // 3. Shared-ref mutated `struct Particle`: mutating a function parameter (`dampen(q)`)
    // requires reference semantics, so the struct cleanly stays GC-boxed.
    let boxed_src = format!(
        r#"
struct Particle {{ x: float, y: float, vx: float, vy: float }}
fn dampen(p: Particle) {{
    p.vx = p.vx * 0.999999;
}}
fn make_step(p: Particle, dt: float) -> Particle {{
    let q = Particle {{ x = p.x + p.vx * dt, y = p.y + p.vy * dt, vx = p.vx, vy = p.vy }};
    dampen(q);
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
    let t_box = Instant::now();
    let boxed_res = vm_boxed.call_fn_result("bench").unwrap();
    let boxed_ms = t_box.elapsed().as_secs_f64() * 1000.0;
    let boxed_gc_bytes = vm_boxed.gc_bytes_charged();

    // 4. Wide 6-field scratch struct: GC-boxed vs `region r { ... }`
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
         Particle plain (auto) : {plain_ms:.2} ms | GC charged: {plain_gc_bytes} bytes\n\
         Particle value (opt)  : {unboxed_ms:.2} ms | GC charged: {unboxed_gc_bytes} bytes\n\
         Particle shared-ref   : {boxed_ms:.2} ms | GC charged: {boxed_gc_bytes} bytes\n\
         Scratch6 GC-boxed     : {s_boxed_ms:.2} ms | GC charged: {s_boxed_gc_bytes} bytes\n\
         Scratch6 region r     : {s_region_ms:.2} ms | GC charged: {s_region_gc_bytes} bytes | region_allocs={reg_allocs} resets={reg_resets} live={reg_live}\n"
    );

    assert_eq!(
        plain_res, unboxed_res,
        "auto-inferred plain struct must match explicit value struct result"
    );
    assert_eq!(
        boxed_res, plain_res,
        "auto-inferred plain struct must match shared-ref boxed result"
    );
    assert_eq!(
        s_boxed_res, s_region_res,
        "region arena must match GC-boxed result"
    );
    assert_eq!(
        plain_gc_bytes, 0,
        "plain unannotated Particle must automatically get 0 GC bytes"
    );
    assert_eq!(
        unboxed_gc_bytes, 0,
        "explicit value struct must charge 0 GC bytes"
    );
    assert!(
        boxed_gc_bytes > 0,
        "shared-ref mutated Particle must stay boxed and charge GC bytes"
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

#[test]
fn call_pact_dispatches_inline_and_region_structs() {
    let src = r#"
pact Score {
    fn score(self) -> int;
}

value struct InlinePt {
    x: int,
    y: int,
}

impl Score for InlinePt {
    fn score(self) -> int {
        self.x + self.y
    }
}

struct WideRec {
    a: int,
    b: int,
    c: int,
    d: int,
    e: int,
}

impl Score for WideRec {
    fn score(self) -> int {
        self.a + self.b + self.c + self.d + self.e
    }
}

fn eval_score<T: Score>(v: T) -> int {
    v.score()
}

fn run_both() -> int {
    let p = InlinePt { x = 10, y = 32 };
    let r = region arena {
        let w = WideRec { a = 1, b = 2, c = 3, d = 4, e = 5 };
        eval_score(w)
    };
    eval_score(p) + r
}
"#;
    let mut vm = Vm::compile(src, |_| {}).unwrap();
    vm.run().unwrap();
    assert_eq!(vm.call_fn_result("run_both").unwrap(), Captured::Int(57));
}
