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
    let e = err("struct Node { val: int }
fn leak() -> Node {
    region r {
        let n = Node { val = 42 };
        n
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn region_escape_via_early_return_rejected() {
    let _t = TestResetter;
    let e = err("struct Node { val: int }
fn leak_ret() -> Node {
    region r {
        let n = Node { val = 7 };
        return n;
    }
}")
    .unwrap();
    assert!(e.contains("region `r`") && e.contains("escape"), "{e}");
}

#[test]
fn region_escape_via_outer_assignment_rejected() {
    let _t = TestResetter;
    let e = err("struct Node { val: int }
fn leak_assign() -> int {
    let outer = Node { val = 0 };
    region r {
        let local = Node { val = 9 };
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
        run("struct Node { val: int }
fn nested_ok() -> int {
    region outer {
        let o = Node { val = 10 };
        region inner {
            let i = Node { val = o.val + 5 };
            i.val
        }
    }
}");
    }
    let _t = TestResetter;
    // Inner region value escaping to outer region is rejected.
    let e = err("struct Node { val: int }
fn nested_leak() -> int {
    region outer {
        let o = Node { val = 0 };
        region inner {
            let i = Node { val = 99 };
            o = i;
        }
        o.val
    }
}")
    .unwrap();
    assert!(e.contains("region `inner`") && e.contains("escape"), "{e}");
}
