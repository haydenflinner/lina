//! Blood #4 `grade = 1` linear resource type tests (`linear struct`,
//! `linear enum`, `move`, `match move`, `inout` borrowing, and Capillary hashing).

// r[verify lina.blood4.linear-types]
// r[verify lina.blood4.consumption]

use crate::query::QueryDb;
use std::collections::BTreeMap;

fn run_err(src: &str) -> String {
    use super::solve_test_utils::*;
    let _t = TestResetter;
    let err = TEST_SESSION
        .with(|s| s.borrow_mut().run(src, "linear_test.lina"))
        .expect_err("expected solve to reject linear resource violation");
    format!("{err:?}")
}

fn run_with_builtins(src: &str) -> crate::Result<()> {
    use super::solve_test_utils::*;
    let _t = TestResetter;
    let full = format!("{}\n{src}", crate::BUILTIN_SRC);
    TEST_SESSION.with(|s| s.borrow_mut().run(&full, "linear_test.lina"))
}

// --- Valid single consumption ---

// r[verify lina.blood4.linear-types]
test_success!(
    linear_struct_single_move,
    "linear struct Handle { fd: int }
     fn close(h: Handle) -> int {
         let Handle { fd } = move h;
         fd
     }
     fn run() -> int {
         let h = Handle { fd = 7 };
         close(move h)
     }
     run();"
);

// r[verify lina.blood4.consumption]
test_success!(
    linear_consumed_in_both_if_branches,
    "linear struct Handle { fd: int }
     fn close(h: Handle) -> int {
         let Handle { fd } = move h;
         fd
     }
     fn run(flag: bool) -> int {
         let h = Handle { fd = 3 };
         if flag {
             close(move h)
         } else {
             close(move h) + 1
         }
     }
     run(true);"
);

// r[verify lina.blood4.consumption]
test_success!(
    linear_consumed_before_early_return,
    "linear struct Handle { fd: int }
     fn close(h: Handle) -> int {
         let Handle { fd } = move h;
         fd
     }
     fn run(early: bool) -> int {
         let h = Handle { fd = 9 };
         if early {
             return close(move h);
         }
         close(move h) + 1
     }
     run(false);"
);

// r[verify lina.blood4.consumption]
test_success!(
    linear_match_move_enum_payload_extraction,
    "linear struct Fd { id: int }
     linear enum Conn { Open(Fd), Closed }
     fn close_fd(f: Fd) -> int {
         let Fd { id } = move f;
         id
     }
     fn finish(c: Conn) -> int {
         match move c {
             Conn::Open(fd) => close_fd(move fd),
             Conn::Closed => 0,
         }
     }
     fn run() -> int {
         let c = Conn::Open(Fd { id = 4 });
         finish(move c)
     }
     run();"
);

// r[verify lina.blood4.consumption]
#[test]
fn linear_inout_borrows_then_single_move() {
    run_with_builtins(
        "linear struct FileHandle { fd: int, bytes: int }
         fn write_more(h: inout FileHandle, n: int) {
             h.bytes = h.bytes + n;
         }
         fn close(h: FileHandle) -> int {
             let FileHandle { fd, bytes } = move h;
             bytes
         }
         fn run() -> int {
             let h = FileHandle { fd = 3, bytes = 0 };
             write_more(&h, 12);
             write_more(&h, 8);
             close(move h)
         }
         run();",
    )
    .expect("inout borrows before a single move should solve");
}

// r[verify lina.blood4.consumption]
test_success!(
    linear_fresh_binding_per_loop_iteration,
    "linear struct Lease { slot: int }
     fn release(l: Lease) -> int {
         let Lease { slot } = move l;
         slot
     }
     fn run() -> int {
         let total = 0;
         for i in 0..3 {
             let l = Lease { slot = i };
             total = total + release(move l);
         }
         total
     }
     run();"
);

// --- Rejected violations ---

// r[verify lina.blood4.consumption]
#[test]
fn rejects_double_move_citing_prior_move() {
    let msg = run_err(
        "linear struct Handle { fd: int }
         fn close(h: Handle) -> int {
             let Handle { fd } = move h;
             fd
         }
         fn bad() -> int {
             let h = Handle { fd = 5 };
             let a = close(move h);
             let b = close(move h);
             a + b
         }",
    );
    assert!(
        msg.contains("already moved"),
        "expected double-move diagnostic, got: {msg}"
    );
}

// r[verify lina.blood4.consumption]
#[test]
fn rejects_silent_drop_on_fallthrough() {
    let msg = run_err(
        "linear struct Handle { fd: int }
         fn bad() -> int {
             let h = Handle { fd = 1 };
             42
         }",
    );
    assert!(
        msg.contains("not consumed"),
        "expected unconsumed diagnostic on fallthrough, got: {msg}"
    );
}

// r[verify lina.blood4.consumption]
#[test]
fn rejects_one_sided_if_branch_mismatch() {
    let msg = run_err(
        "linear struct Handle { fd: int }
         fn close(h: Handle) -> int {
             let Handle { fd } = move h;
             fd
         }
         fn bad(flag: bool) -> int {
             let h = Handle { fd = 2 };
             if flag {
                 let _ = close(move h);
             }
             0
         }",
    );
    assert!(
        msg.contains("some branches"),
        "expected branch-mismatch diagnostic, got: {msg}"
    );
}

// r[verify lina.blood4.consumption]
#[test]
fn rejects_early_return_without_consuming_linear_binding() {
    let msg = run_err(
        "linear struct Handle { fd: int }
         fn close(h: Handle) -> int {
             let Handle { fd } = move h;
             fd
         }
         fn bad(early: bool) -> int {
             let h = Handle { fd = 2 };
             if early {
                 return 0;
             }
             close(move h)
         }",
    );
    assert!(
        msg.contains("early return"),
        "expected early-return unconsumed diagnostic, got: {msg}"
    );
}

// r[verify lina.blood4.consumption]
#[test]
fn rejects_moving_outer_linear_binding_in_loop() {
    let msg = run_err(
        "linear struct Handle { fd: int }
         fn close(h: Handle) -> int {
             let Handle { fd } = move h;
             fd
         }
         fn bad() -> int {
             let h = Handle { fd = 2 };
             for _ in 0..3 {
                 let _ = close(move h);
             }
             0
         }",
    );
    assert!(
        msg.contains("inside a loop"),
        "expected loop-move diagnostic, got: {msg}"
    );
}

// r[verify lina.blood4.consumption]
#[test]
fn rejects_inout_borrow_after_move() {
    let err = run_with_builtins(
        "linear struct FileHandle { fd: int, bytes: int }
         fn touch(h: inout FileHandle) { h.bytes = h.bytes + 1; }
         fn close(h: FileHandle) -> int {
             let FileHandle { fd, bytes } = move h;
             bytes
         }
         fn bad() -> int {
             let h = FileHandle { fd = 3, bytes = 0 };
             let n = close(move h);
             touch(&h);
             n
         }",
    )
    .expect_err("expected solve to reject borrow after move");
    let msg = format!("{err:?}");
    assert!(
        msg.contains("already moved"),
        "expected double-use diagnostic for borrow after move, got: {msg}"
    );
}

// r[verify lina.blood4.consumption]
test_fail!(
    rejects_unconsumed_payload_in_match_move_arm,
    "linear struct Fd { id: int }
     linear enum Conn { Open(Fd), Closed }
     fn bad(c: Conn) -> int {
         match move c {
             Conn::Open(fd) => 0,
             Conn::Closed => 1,
         }
     }"
);

// --- Capillary structural hash sensitivity ---

// r[verify lina.blood4.linear-types]
#[test]
fn capillary_hash_changes_when_linear_modifier_toggles() {
    let plain = "struct Handle { fd: int }\nfn close(h: Handle) -> int { let Handle { fd } = move h; fd }\n";
    let linear = "linear struct Handle { fd: int }\nfn close(h: Handle) -> int { let Handle { fd } = move h; fd }\n";
    let commented = format!("// unrelated comment\n{linear}");

    let mut db = QueryDb::default();
    let p_pages = BTreeMap::from([("mod".to_string(), plain.to_string())]);
    let l_pages = BTreeMap::from([("mod".to_string(), linear.to_string())]);
    let c_pages = BTreeMap::from([("mod".to_string(), commented)]);

    let r1 = db.pages(&["mod".into()], &p_pages, &api::Library::default(), 1);
    let r2 = db.pages(&["mod".into()], &l_pages, &api::Library::default(), 1);
    let r3 = db.pages(&["mod".into()], &c_pages, &api::Library::default(), 1);

    assert!(r1.artifact.is_some(), "{r1:?}");
    assert!(r2.artifact.is_some(), "{r2:?}");
    assert_ne!(
        r1.artifact, r2.artifact,
        "toggling `linear` modifier must invalidate Capillary artifact"
    );
    assert_eq!(
        r2.artifact, r3.artifact,
        "comment-only edit must keep Capillary artifact unchanged"
    );
}
