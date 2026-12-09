//! Unit tests for `value struct` validation and static `region r { ... }` escape checking.

use super::solve_test_utils::*;

fn run(src: &str) {
    TEST_SESSION.with(|s| s.borrow_mut().run(src, "test").unwrap());
}

fn err(src: &str) -> Option<String> {
    TEST_SESSION.with(|s| s.borrow_mut().run(src, "test").err().map(|e| e.to_string()))
}

#[test]
fn value_struct_valid_scalars_pass() {
    let _t = TestResetter;
    run("value struct Vec2 { x: float, y: float }
value struct Particle { x: float, y: float, vx: float, vy: float }
#[value]
struct Flagged { id: int, active: bool }
fn step(p: Particle, dt: float) -> Particle {
    Particle { x = p.x + p.vx * dt, y = p.y + p.vy * dt, vx = p.vx, vy = p.vy }
}");
}

#[test]
fn value_struct_rejects_non_scalar_field() {
    let _t = TestResetter;
    let e = err("value struct Bad { label: str, x: float }").unwrap();
    assert!(e.contains("non-scalar") && e.contains("label"), "{e}");
}

#[test]
fn value_struct_rejects_more_than_four_fields() {
    let _t = TestResetter;
    let e = err("value struct TooWide { a: int, b: int, c: int, d: int, e: int }").unwrap();
    assert!(e.contains("TooWide") && e.contains("4"), "{e}");
}

#[test]
fn value_struct_rejects_generic_params() {
    let _t = TestResetter;
    let e = err("value struct Wrap<T> { x: T }").unwrap();
    assert!(e.contains("Wrap") && e.contains("generic"), "{e}");
}

#[test]
fn plain_scalar_struct_auto_inferred_value_returns_from_region() {
    let _t = TestResetter;
    // Plain unannotated `struct Vec2` (<= 4 scalar fields, no aliasing hazard)
    // is automatically inferred as an unboxed value struct and copies out of `region r`.
    run("struct Scratch { a: float, b: float, c: float, d: float, e: float }
struct Vec2 { x: float, y: float }
fn compute(n: float) -> Vec2 {
    region r {
        let s = Scratch { a = n, b = n + 1.0, c = n + 2.0, d = n + 3.0, e = n + 4.0 };
        let out = Vec2 { x = s.a + s.b, y = s.c + s.d + s.e };
        out.x = out.x * 2.0;
        out
    }
}");
}

#[test]
fn plain_struct_with_shared_alias_mutation_stays_boxed() {
    let _t = TestResetter;
    // Mutating through an alias (`let b = a; b.val = 2`) disqualifies `Box` from
    // auto-unboxing, so `Box` stays region/heap-allocated and cannot escape `region r`.
    let e = err("struct Box { val: int }
fn alias_mut() -> int {
    let a = Box { val = 1 };
    let b = a;
    b.val = 2;
    a.val
}
fn leak() -> Box {
    region r {
        let n = Box { val = 42 };
        n
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn plain_struct_with_param_mutation_stays_boxed() {
    let _t = TestResetter;
    let e = err("struct Counter { n: int }
fn inc(c: Counter) { c.n = c.n + 1; }
fn leak() -> Counter {
    region r {
        let c = Counter { n = 1 };
        c
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn plain_struct_with_array_elem_mutation_stays_boxed() {
    let _t = TestResetter;
    let e = err("struct Pair(int, int)
fn touch() -> int {
    let xs = [Pair(1, 2)];
    xs[0].0 = 9;
    xs[0].0
}
fn leak() -> Pair {
    region r {
        let p = Pair(1, 2);
        p
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn plain_struct_with_closure_capture_mutation_stays_boxed() {
    let _t = TestResetter;
    let e = err("struct Pair { a: int, b: int }
fn cap_mut() -> int {
    let p = Pair { a = 1, b = 2 };
    let f = || p.a;
    p.a = 9;
    f()
}
fn leak() -> Pair {
    region r {
        let p = Pair { a = 1, b = 2 };
        p
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn region_scalar_and_value_struct_return_allowed() {
    let _t = TestResetter;
    run("struct Scratch { a: float, b: float, c: float, d: float, e: float }
value struct Vec2 { x: float, y: float }
fn compute(n: float) -> Vec2 {
    region r {
        let s = Scratch { a = n, b = n + 1.0, c = n + 2.0, d = n + 3.0, e = n + 4.0 };
        Vec2 { x = s.a + s.b, y = s.c + s.d + s.e }
    }
}");
}

#[test]
fn region_escape_via_block_yield_rejected() {
    let _t = TestResetter;
    let e = err("struct Node { label: str, val: int }
fn leak() -> Node {
    region r {
        let n = Node { label = \"x\", val = 42 };
        n
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn region_escape_via_early_return_rejected() {
    let _t = TestResetter;
    let e = err("struct Node { label: str, val: int }
fn leak_ret() -> Node {
    region r {
        let n = Node { label = \"x\", val = 7 };
        return n;
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn region_escape_via_outer_assignment_rejected() {
    let _t = TestResetter;
    let e = err("struct Node { label: str, val: int }
fn leak_assign() -> int {
    let outer = Node { label = \"a\", val = 0 };
    region r {
        let local = Node { label = \"b\", val = 9 };
        outer = local;
    }
    outer.val
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn region_nested_inner_cannot_escape_to_outer() {
    {
        let _t = TestResetter;
        // Outer region value read inside inner region is legal.
        run("struct Node { label: str, val: int }
fn nested_ok() -> int {
    region outer {
        let o = Node { label = \"o\", val = 10 };
        region inner {
            let i = Node { label = \"i\", val = o.val + 5 };
            i.val
        }
    }
}");
    }
    let _t = TestResetter;
    // Inner region value escaping to outer region is rejected.
    let e = err("struct Node { label: str, val: int }
fn nested_leak() -> int {
    region outer {
        let o = Node { label = \"o\", val = 0 };
        region inner {
            let i = Node { label = \"i\", val = 99 };
            o = i;
        }
        o.val
    }
}")
    .unwrap();
    assert!(e.contains("region `inner`") && e.contains("escape"), "{e}");
}
