//! Grades-pass coverage: the usage-count lints (unused binding, unused param, dead store)
//! and the `Fx` inference that backs safe page eval.
//!
//! Effect fakes register through `Solver::declare_native_fn` -- the same entry point real
//! libraries drive via `install_library`, so `#[effects]` declarations and test stubs land
//! identically in `NativeBinding::sig`.

use super::solve_test_utils::*;
use crate::components::{DecId, Ty};
use api::NativeId;
use shared::Fx;

/// Register a zero-arg native named `name`, with `fx` as its `#[effects]` declaration
/// (`None` = unannotated, which inference must read as `Fx::unknown()`).
fn native(name: &str, fx: Option<Fx>) {
    native_opts(name, 0, &[], false, fx);
}

/// `arity` untyped params, `consumes[i]` marks slot `i` `@consumes`, `must_use`
/// flags the return. What `@consumes`/`@must_use` land as post-install.
fn native_opts(name: &str, arity: usize, consumes: &[usize], must_use: bool, fx: Option<Fx>) {
    TEST_SESSION.with(|s| {
        let mut slots = vec![false; arity];
        for &i in consumes {
            slots[i] = true;
        }
        s.borrow_mut().0.declare_native_fn(
            name.to_string(),
            vec![None; arity],
            vec![None; arity],
            Some(Ty::Unit),
            None,
            NativeId::from(999),
            None,
            None,
            String::new(),
            fx,
            slots,
            must_use,
        );
    });
}

fn run(src: &str) {
    TEST_SESSION.with(|s| s.borrow_mut().run(src, "test").unwrap());
}

/// The solve's lint output, as the diagnostic's own message line.
fn warning_texts() -> Vec<String> {
    TEST_SESSION.with(|s| {
        s.borrow()
            .0
            .warnings
            .iter()
            .map(|w| w.to_string())
            .collect()
    })
}

fn warns(src: &str) -> Vec<String> {
    run(src);
    warning_texts()
}

/// The `DecId` of the dec named `name` (any kind). `fn` decs are what `fn_effects` keys on.
/// The test source's dec named `name`. The prelude's decs come first and
/// are skipped: since 62a522d its `compose` binds `|x: A|`, `f` and `g`,
/// and a test asking for its own `x` must not get the prelude's.
fn dec_named(name: &str) -> DecId {
    TEST_SESSION.with(|s| {
        s.borrow()
            .0
            .decs
            .iter()
            .find(|(_, d)| d.name == name && d.location.file_id != shared::PRELUDE_FILE)
            .map_or_else(|| panic!("no dec named {name}"), |(id, _)| id)
    })
}

fn fn_fx(name: &str) -> Fx {
    let dec = dec_named(name);
    TEST_SESSION.with(|s| {
        s.borrow()
            .0
            .fn_effects
            .get(&dec)
            .copied()
            .unwrap_or_else(|| panic!("no inferred effects for {name}"))
    })
}

fn script_fx() -> Fx {
    TEST_SESSION.with(|s| {
        s.borrow()
            .0
            .script_effects
            .get("test")
            .copied()
            .unwrap_or_else(|| panic!("no script effects recorded"))
    })
}

fn dec_reads(name: &str) -> crate::Use {
    let dec = dec_named(name);
    TEST_SESSION.with(|s| s.borrow().0.dec_uses.get(&dec).map(|u| u.reads).unwrap())
}

// ---- usage lints

#[test]
fn unused_let_binding_warns() {
    let _t = TestResetter;
    let w = warns("fn f() -> int { let x = 1; 2 }");
    assert_eq!(w, ["unused variable `x`"]);
}

#[test]
fn underscore_binding_is_quiet() {
    let _t = TestResetter;
    let w = warns("fn f() -> int { let _x = 1; 2 }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn read_binding_is_quiet() {
    let _t = TestResetter;
    let w = warns("fn f() -> int { let x = 1; x + 1 }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn unused_param_warns() {
    let _t = TestResetter;
    let w = warns("fn f(x, y) { y }");
    assert_eq!(w, ["unused parameter `x`"]);
}

#[test]
fn unused_closure_param_warns() {
    let _t = TestResetter;
    let w = warns("fn f() -> int { let g = |x| 1; g(2) }");
    assert_eq!(w, ["unused parameter `x`"]);
}

#[test]
fn self_param_reads_count() {
    let _t = TestResetter;
    // `self` is the method's declared parameter -- reading it must count.
    // The identity resolve used to return no dec, so every impl method
    // warned `unused parameter self` no matter what the body did.
    let w = warns("struct W { x: float } impl W { fn f(self) -> float { self.x } }");
    assert!(w.is_empty(), "{w:?}");
    let w = warns(
        "pact P { fn f(self) -> float; } struct W { x: float } impl P for W { fn f(self) -> float { self.x } }",
    );
    assert!(w.is_empty(), "{w:?}");
}

// r[verify lina.lint.pact-default]
#[test]
fn pact_default_params_are_the_contract() {
    let _t = TestResetter;
    // the pact fixes a default method's signature: a default that ignores a
    // parameter (or `self`) is still the shape every impl must take
    let w = warns(
        "pact P { fn fit(self, p: float, v: float) -> float { 1.0 } fn locked(self) -> bool { false } }",
    );
    assert!(w.is_empty(), "{w:?}");
    // a local in the default body is still linted
    let w =
        warns("pact P { fn f(self) -> float { let unused = 2.0; self.g() } fn g(self) -> float; }");
    assert_eq!(w, ["unused variable `unused`"]);
}

#[test]
fn pact_impl_params_are_the_contract() {
    let _t = TestResetter;
    let w = warns(
        "pact P { fn f(self, p: float) -> float; } struct W { x: float } impl P for W { fn f(self, p: float) -> float { 1.0 } }",
    );
    assert!(w.is_empty(), "{w:?}");
}

// r[verify lina.lint.capture-reads]
#[test]
fn a_store_read_only_by_a_closure_is_live() {
    let _t = TestResetter;
    let w = warns("fn f() -> int { let g = [1, 2]; let h = |i: int| g[i]; h(0) }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn unused_self_param_still_warns() {
    let _t = TestResetter;
    let w = warns("struct W { x: float } impl W { fn f(self) -> float { 1.0 } }");
    assert_eq!(w, ["unused parameter `self`"]);
}

#[test]
fn dead_store_warns_on_overwrite() {
    let _t = TestResetter;
    let w = warns("fn f() -> int { let x = 1; x = 2; x }");
    assert_eq!(w, ["this store to `x` is never read"]);
}

#[test]
fn read_write_is_not_dead() {
    let _t = TestResetter;
    // `x = x + 1` reads the old value -- nothing is dead
    let w = warns("fn f() -> int { let x = 1; x = x + 1; x }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn init_dead_when_both_arms_overwrite() {
    let _t = TestResetter;
    // `x = 1` is dead on both paths -- each arm overwrites before any read. The arms'
    // writes survive the merge to the `x` read, so only the `let` reports.
    let w = warns("fn f(c: bool) -> int { let x = 1; if c { x = 2; } else { x = 3; }; x }");
    assert_eq!(w, ["this store to `x` is never read"]);
}

#[test]
fn branch_writes_survive_merge() {
    let _t = TestResetter;
    // on the else path `x`'s value is the `let` -- the union merge keeps all three writes
    // alive until the read, so nothing is dead
    let w = warns("fn f(c: bool) -> int { let x = 1; if c { x = 2; }; x }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn store_dead_on_every_path_warns() {
    let _t = TestResetter;
    // the `let`, both arm writes, all dead once `x = 4` lands -- reported once each
    let w = warns("fn f(c: bool) -> int { let x = 1; if c { x = 2; } else { x = 3; }; x = 4; x }");
    assert_eq!(w.len(), 3, "{w:?}");
}

#[test]
fn write_before_return_is_dead() {
    let _t = TestResetter;
    let w = warns("fn f() -> int { let x = 1; x = 2; return x }");
    assert_eq!(w, ["this store to `x` is never read"]);
}

#[test]
fn unused_loop_var_warns() {
    let _t = TestResetter;
    let w = warns("fn f() { for x in [1, 2] { 0; } }");
    assert_eq!(w, ["unused variable `x`"]);
}

#[test]
fn unused_binding_unread_at_scope_end() {
    let _t = TestResetter;
    // x is never read: one `unused` warning, not a dead-store pile
    let w = warns("fn f() -> int { let x = 1; x = 2; 0 }");
    assert_eq!(w, ["unused variable `x`"]);
}

#[test]
fn site_counts_are_recorded() {
    let _t = TestResetter;
    run("fn f() -> int { let x = 1; let y = x; let z = x + y; z }");
    assert_eq!(dec_reads("x"), crate::Use::Many);
    assert_eq!(dec_reads("y"), crate::Use::Once);
    assert_eq!(dec_reads("z"), crate::Use::Once);
}

// ---- effect inference (`mimas.fx.infer`)

// r[verify lina.fx.infer]
#[test]
fn pure_fn_has_no_effects() {
    let _t = TestResetter;
    run("fn f() -> int { 1 }");
    assert_eq!(fn_fx("f"), Fx::empty());
}

// r[verify lina.fx.infer]
#[test]
fn native_declared_effects_reach_caller() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    run("fn f() { net_get() }");
    assert_eq!(fn_fx("f"), Fx::NET);
}

// r[verify lina.fx.infer]
#[test]
fn effects_flow_through_user_calls() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    native("print_it", Some(Fx::IO));
    run("fn inner() { net_get() } fn mid() { inner(); print_it(); } fn f() { mid() }");
    assert_eq!(fn_fx("f"), Fx::NET | Fx::IO);
}

// r[verify lina.fx.infer]
#[test]
fn unannotated_native_is_unaudited() {
    let _t = TestResetter;
    native("mystery", None);
    run("fn f() { mystery() }");
    assert!(fn_fx("f").contains(Fx::UNAUDITED));
    assert!(fn_fx("f").contains(Fx::ANY));
}

// r[verify lina.fx.infer]
#[test]
fn explicit_pure_annotation_stays_pure() {
    let _t = TestResetter;
    native("tally", Some(Fx::empty()));
    run("fn f() { tally() }");
    assert_eq!(fn_fx("f"), Fx::empty());
}

// r[verify lina.fx.infer]
#[test]
fn recursion_settles() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    run("fn f(n) { if n > 0 { f(n - 1) } else { net_get() } }");
    assert_eq!(fn_fx("f"), Fx::NET);
}

// r[verify lina.fx.infer]
#[test]
fn script_level_effects_are_recorded() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    run("let _x = net_get();");
    assert_eq!(script_fx(), Fx::NET);
}

// r[verify lina.fx.infer]
#[test]
fn script_picks_up_fn_effects() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    run("fn f() { net_get() } let _x = f();");
    assert_eq!(script_fx(), Fx::NET);
}

// r[verify lina.fx.infer]
// r[verify lina.fx.fn-value]
#[test]
fn a_call_through_a_param_adds_nothing() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    // `g` came in through the call: whatever fn it is was charged where
    // it was written, so `f` itself does nothing
    run("fn f(g) { g() } fn h() { f(|| net_get()) }");
    assert_eq!(fn_fx("f"), Fx::empty());
    assert_eq!(fn_fx("h"), Fx::NET);
    // a fn named as a value brings its effects to where it is named
    run("fn f2(g) { g() } fn n() { net_get() } fn h2() { f2(n) }");
    assert_eq!(fn_fx("h2"), Fx::NET);
}

// r[verify lina.fx.infer]
// r[verify lina.fx.fn-value]
#[test]
fn a_call_through_a_top_level_let_is_unknown() {
    let _t = TestResetter;
    // the value did not come in through `f`'s call
    run("let g = || 1; fn f() { g() }");
    assert!(fn_fx("f").contains(Fx::UNAUDITED));
}

// r[verify lina.fx.infer]
#[test]
fn higher_order_native_propagates_non_closure_callback_effects() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    TEST_SESSION.with(|s| {
        s.borrow_mut().0.declare_native_fn(
            "apply_cb".to_string(),
            vec![Some(Ty::Fn(crate::components::FnHeader::new(
                vec![],
                Ty::Unit,
                false,
            )))],
            vec![None],
            Some(Ty::Unit),
            None,
            NativeId::from(998),
            None,
            None,
            String::new(),
            Some(Fx::pure()),
            vec![false],
            false,
        );
    });
    run(
        "fn pure_cb() {} \
         fn impure_cb() { net_get() } \
         let global_cb = impure_cb; \
         fn calls_pure() { apply_cb(pure_cb) } \
         fn calls_impure() { apply_cb(impure_cb) } \
         fn calls_opaque(cb: () -> ()) { apply_cb(cb) } \
         fn calls_opaque_impure() { calls_opaque(impure_cb) } \
         fn calls_global() { apply_cb(global_cb) }",
    );
    assert_eq!(fn_fx("calls_pure"), Fx::pure());
    assert_eq!(fn_fx("calls_impure"), Fx::NET);
    // Under `lina.fx.fn-value`, a fn parameter's effects are charged where the
    // fn value is made/named (so `calls_opaque` itself is pure, its caller
    // `calls_opaque_impure` gets `Fx::NET`, and reading a top-level `let` fn
    // fails closed to `Fx::UNAUDITED`).
    assert_eq!(fn_fx("calls_opaque"), Fx::pure());
    assert_eq!(fn_fx("calls_opaque_impure"), Fx::NET);
    assert!(fn_fx("calls_global").contains(Fx::UNAUDITED));
}

#[test]
fn bare_use_member_gets_the_glob_hint() {
    let _t = TestResetter;
    // `use musi` binds the module's own name (already reachable as
    // `musi::`) — `pat` alone stays unbound, and the error names both
    // the module that has it and the glob that would import it. The
    // module stands in for a native one like `music`/`std`.
    TEST_SESSION.with(|s| {
        let mut s = s.borrow_mut();
        let adt = s.0.ensure_module_path(&["musi".to_string()]);
        let dec = s.0.dec_id(
            &parse::Ident::synthetic("pat".to_string()),
            Ty::Int,
            crate::components::DecKind::Local,
            crate::components::Vis::Public,
        );
        s.0.adts[adt].as_struct_mut().fields.insert(
            "pat".to_string(),
            crate::components::Field {
                ty: Ty::Int,
                declaration_location: shared::Location::default(),
                constant: true,
                dec,
            },
        );
    });
    let e = err("use musi; let _x = pat;").unwrap();
    assert!(e.contains("`use musi` imports the module's name"), "{e}");
}

#[test]
fn check_as_a_call_says_its_a_line() {
    let _t = TestResetter;
    // `check(x)` touching the word parses as a call to `check`, which
    // doesn't exist -- the error names the spacing fix
    let e = err("check(1 == 1)").unwrap();
    assert!(e.contains("`check` isn't a function"), "{e}");
}

#[test]
fn warnings_are_not_errors() {
    let _t = TestResetter;
    // lints never fail a solve -- the code still runs
    TEST_SESSION.with(|s| {
        s.borrow_mut()
            .run("fn f() -> int { let x = 1; x = 2; x }", "test")
            .unwrap();
    });
}

// ---- consuming + must_use (Stage 1)

/// The solve error a source produces, if any.
fn err(src: &str) -> Option<String> {
    TEST_SESSION.with(|s| s.borrow_mut().run(src, "test").err().map(|e| e.to_string()))
}

#[test]
fn use_after_consume_errors() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err("fn f() -> int { let ch = 1; close(ch); ch }").unwrap();
    assert!(e.contains("`ch` was consumed by `close`"), "{e}");
}

#[test]
fn consume_counts_as_a_use() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    // passing `ch` to `close` reads it -- no unused-binding lint
    let w = warns("fn f() { let ch = 1; close(ch); }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn restoring_consumed_binding_reborns_it() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    run("fn f() -> int { let ch = 1; close(ch); ch = 2; ch }");
}

#[test]
fn consume_on_one_branch_poisons_the_join() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err("fn f(c: bool) -> int { let ch = 1; if c { close(ch); }; ch }").unwrap();
    assert!(e.contains("consumed"), "{e}");
}

#[test]
fn consume_branch_with_rebirth_is_fine() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    // consumed only inside the arm, re-stored before the join -- `ch` is live again
    run("fn f(c: bool) -> int { let ch = 1; if c { close(ch); ch = 2; }; ch }");
}

#[test]
fn consuming_a_temporary_is_free() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    native_opts("mk", 0, &[], false, Some(Fx::empty()));
    run("fn f() { close(mk()); }");
}

/// Struct decl used by the field-path tests. A free fn builds values so each
/// test source can stay on one line after `PDECL`.
const PDECL: &str = "struct P { id: int, other: int, list: [int] } fn pctor() -> P { P { id = 1, other = 2, list = [0] } } ";

#[test]
fn consuming_an_indexed_element_is_refused() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    // `a[i]` can't name which element died -- bind it (`let x = a[i]`) first
    let e = err("fn f() { let arr = [1, 2]; close(arr[0]); }").unwrap();
    assert!(e.contains("can't be consumed"), "{e}");
    let e = err(&format!(
        "{PDECL} fn f() {{ let p = pctor(); close(p.list[0]); }}"
    ))
    .unwrap();
    assert!(e.contains("can't be consumed"), "{e}");
}

#[test]
fn consuming_a_field_kills_just_that_field() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    // `r.id` is dead but its sibling `r.other` stays live
    run(&format!(
        "{PDECL} fn f() -> int {{ let r = pctor(); close(r.id); r.other }}"
    ));
}

#[test]
fn reading_a_consumed_field_errors() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err(&format!(
        "{PDECL} fn f() -> int {{ let r = pctor(); close(r.id); r.id }}"
    ))
    .unwrap();
    assert!(e.contains("`r.id` was consumed by `close`"), "{e}");
}

#[test]
fn reading_the_parent_after_field_consume_errors() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    native_opts("touch", 1, &[], false, Some(Fx::empty()));
    // whole `r` reads every member -- dead `r.id` included
    let e = err(&format!(
        "{PDECL} fn f() {{ let r = pctor(); close(r.id); touch(r); }}"
    ))
    .unwrap();
    assert!(e.contains("consumed by `close`"), "{e}");
}

#[test]
fn restoring_a_consumed_field_reborns_it() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    run(&format!(
        "{PDECL} fn f() -> int {{ let r = pctor(); close(r.id); r.id = 9; r.id }}"
    ));
}

#[test]
fn field_consume_on_one_branch_poisons_the_join() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err(&format!(
        "{PDECL} fn f(c: bool) -> int {{ let r = pctor(); if c {{ close(r.id); }}; r.id }}"
    ))
    .unwrap();
    assert!(e.contains("consumed"), "{e}");
    // ...but the untouched sibling stays live through the same join
    run(&format!(
        "{PDECL} fn f(c: bool) -> int {{ let r = pctor(); if c {{ close(r.id); }}; r.other }}"
    ));
}

#[test]
fn field_consume_branch_rebirth_is_fine() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    run(&format!(
        "{PDECL} fn f(c: bool) -> int {{ let r = pctor(); if c {{ close(r.id); r.id = 3; }}; r.id }}"
    ));
}

#[test]
fn consuming_a_loopvar_field_is_fine() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    // each iteration binds `r` fresh -- its fields can die there (the asteroids
    // `squish::drop(r.id)` shape)
    run(&format!(
        "{PDECL} fn f() {{ for r in [pctor()] {{ close(r.id); }} }}"
    ));
}

#[test]
fn consuming_an_outer_dec_field_inside_a_loop_is_refused() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err(&format!(
        "{PDECL} fn f() {{ let r = pctor(); for x in [1, 2] {{ close(r.id); }} }}"
    ))
    .unwrap();
    assert!(e.contains("can't be consumed"), "{e}");
}

#[test]
fn double_consuming_a_field_errors() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err(&format!(
        "{PDECL} fn f() {{ let r = pctor(); close(r.id); close(r.id); }}"
    ))
    .unwrap();
    assert!(e.contains("consumed"), "{e}");
}

#[test]
fn consuming_a_global_is_refused() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err("let ch = 1; close(ch);").unwrap();
    assert!(e.contains("can't be consumed"), "{e}");
}

#[test]
fn consuming_outer_dec_inside_a_loop_is_refused() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err("fn f() { let ch = 1; for x in [1, 2] { close(ch); } }").unwrap();
    assert!(e.contains("can't be consumed"), "{e}");
}

#[test]
fn consuming_a_loopvar_is_fine() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    // each iteration binds `x` fresh -- it can die there
    run("fn f() { for x in [1, 2] { close(x); } }");
}

#[test]
fn consuming_a_capture_is_refused() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    let e = err("fn f() { let ch = 1; let g = || { close(ch); 0 }; g(); }").unwrap();
    assert!(e.contains("can't be consumed"), "{e}");
}

#[test]
fn consuming_a_dec_inside_its_own_loop_scope_is_fine() {
    let _t = TestResetter;
    native_opts("close", 1, &[0], false, Some(Fx::empty()));
    run("fn f() { for x in [1, 2] { let ch = x; close(ch); } }");
}

#[test]
fn must_use_result_discard_warns() {
    let _t = TestResetter;
    native_opts("reply", 0, &[], true, Some(Fx::empty()));
    let w = warns("fn f() { reply(); }");
    assert_eq!(
        w,
        ["the result of `reply` is `must_use` and can't be discarded"]
    );
}

#[test]
fn must_use_result_bound_is_quiet() {
    let _t = TestResetter;
    native_opts("reply", 0, &[], true, Some(Fx::empty()));
    let w = warns("fn f() { let _x = reply(); }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn non_must_use_discard_is_quiet() {
    let _t = TestResetter;
    native("reply", Some(Fx::empty()));
    let w = warns("fn f() { reply(); }");
    assert!(w.is_empty(), "{w:?}");
}

// ---- user-facing `@consumes` / `@must_use` contracts

// r[verify lina.consumes.user-fn]
#[test]
fn user_fn_use_after_consume_errors() {
    let _t = TestResetter;
    let e = err("fn close(ch) @consumes(ch) {} fn f() -> int { let ch = 1; close(ch); ch }").unwrap();
    assert!(e.contains("`ch` was consumed by `close`"), "{e}");
}

// r[verify lina.consumes.user-fn]
#[test]
fn user_fn_valid_consume_is_fine() {
    let _t = TestResetter;
    run("fn close(ch) @consumes(ch) {} fn f() { let ch = 1; close(ch); }");
}

// r[verify lina.consumes.user-fn]
#[test]
fn user_fn_consume_branch_poisons_join() {
    let _t = TestResetter;
    let e = err("fn close(ch) @consumes(ch) {} fn f(c: bool) -> int { let ch = 1; if c { close(ch); }; ch }").unwrap();
    assert!(e.contains("consumed"), "{e}");
}

// r[verify lina.consumes.user-method]
#[test]
fn user_method_can_consume_receiver() {
    let _t = TestResetter;
    let e = err("struct H { id: int } impl H { fn finish(self) @consumes(self) {} } fn f() -> int { let h = H { id = 1 }; h.finish(); h.id }").unwrap();
    assert!(e.contains("`h` was consumed by `finish`"), "{e}");
}

// r[verify lina.consumes.user-method]
#[test]
fn user_method_consumption_offsets_arguments_after_self() {
    let _t = TestResetter;
    let e = err("struct H { id: int } impl H { fn absorb(self, other: H) @consumes(other) {} } fn f() -> int { let a = H { id = 1 }; let b = H { id = 2 }; a.absorb(b); b.id }").unwrap();
    assert!(e.contains("`b` was consumed by `absorb`"), "{e}");
    // `other` is slot 1, so consuming it leaves the receiver itself live.
    run("struct H { id: int } impl H { fn absorb(self, other: H) @consumes(other) {} } fn f() -> int { let a = H { id = 1 }; let b = H { id = 2 }; a.absorb(b); a.id }");
}

// r[verify lina.consumes.user-must-use]
#[test]
fn user_must_use_result_discard_warns() {
    let _t = TestResetter;
    let w = warns("fn reply() -> int @must_use { 1 } fn f() { reply(); }");
    assert_eq!(
        w,
        ["the result of `reply` is `must_use` and can't be discarded"]
    );
}

// r[verify lina.consumes.user-must-use]
#[test]
fn user_must_use_result_bound_is_quiet() {
    let _t = TestResetter;
    let w = warns("fn reply() -> int @must_use { 1 } fn f() { let _x = reply(); }");
    assert!(w.is_empty(), "{w:?}");
}

// r[verify lina.consumes.alias]
#[test]
fn consuming_one_name_consumes_direct_aliases() {
    let _t = TestResetter;
    let e = err("fn close(ch) @consumes(ch) {} fn f() -> int { let ch = 1; let same = ch; close(ch); same }").unwrap();
    assert!(e.contains("`same` was consumed by `close`"), "{e}");
}

// r[verify lina.consumes.alias]
#[test]
fn rebirth_of_one_name_reborns_direct_aliases() {
    let _t = TestResetter;
    run("fn close(ch) @consumes(ch) {} fn f() -> int { let ch = 1; let same = ch; close(ch); ch = 2; same }");
}

// r[verify lina.consumes.user-fn]
#[test]
fn function_value_rebind_keeps_the_consumption_contract() {
    let _t = TestResetter;
    let e = err("fn close(ch) @consumes(ch) {} fn f() -> int { let ch = 1; let close2 = close; close2(ch); ch }").unwrap();
    assert!(e.contains("`ch` was consumed by `close`"), "{e}");
}

// r[verify lina.consumes.pact]
#[test]
fn pact_dispatch_conservatively_takes_impl_consumption() {
    let _t = TestResetter;
    let e = err("pact Finish { fn finish(self); } struct H { id: int } impl Finish for H { fn finish(self) @consumes(self) {} } fn f() -> int { let h = H { id = 1 }; h.finish(); h.id }").unwrap();
    assert!(e.contains("`h` was consumed by `finish`"), "{e}");
}

// r[verify lina.consumes.protocol]
#[test]
fn state_indexed_protocol_accepts_the_valid_transition() {
    let _t = TestResetter;
    run(
        "struct Ready {} struct Done {} struct Artifact<S> { id: int, state: S }          fn start(id: int) -> Artifact<Ready> { Artifact { id, state = Ready {} } }          fn finish(a: Artifact<Ready>) -> Artifact<Done> @consumes(a) { Artifact { id = a.id, state = Done {} } }          fn f() -> int { let a = start(1); let d = finish(a); d.id }",
    );
}

// r[verify lina.consumes.protocol]
#[test]
fn state_indexed_protocol_rejects_reconsumption_and_wrong_state() {
    let _t = TestResetter;
    let src = "struct Ready {} struct Done {} struct Artifact<S> { id: int, state: S }          fn start(id: int) -> Artifact<Ready> { Artifact { id, state = Ready {} } }          fn finish(a: Artifact<Ready>) -> Artifact<Done> @consumes(a) { Artifact { id = a.id, state = Done {} } } ";
    let e = err(&format!(
        "{src} fn f() {{ let a = start(1); finish(a); finish(a); }}"
    ))
    .unwrap();
    assert!(e.contains("consumed"), "{e}");
    // Even before the consumption checker runs, `Done` is not `Ready`:
    // the state parameter is part of the type.
    let e = err(&format!(
        "{src} fn f() {{ let a = start(1); let d = finish(a); finish(d); }}"
    ))
    .unwrap();
    assert!(!e.is_empty(), "{e}");
}

#[test]
fn while_counter_increment_is_live() {
    let _t = TestResetter;
    // `i += 1` at the loop bottom feeds `i < n` on the next pass -- the
    // back-edge keeps the store live
    let w = warns("fn f(n: int) -> int { let i = 0; while i < n { i += 1; } i }");
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn for_carried_prev_is_live() {
    let _t = TestResetter;
    let w = warns(
        "fn f(a: [int]) -> int {
            let prev = 0;
            for v in a { if prev == v { prev = v + 1; } }
            prev
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn nested_loop_counter_is_live() {
    let _t = TestResetter;
    let w = warns(
        "fn f(n: int) -> int {
            let i = 0;
            while i < n {
                let j = 0;
                while j < n { j += 1; }
                i += 1;
            }
            i
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn truly_dead_store_inside_loop_still_warns() {
    let _t = TestResetter;
    // `x` is never read anywhere -- the write is dead for real
    let w = warns("fn f(n: int) { let x = 0; while x < n { x += 1; } x = 0; }");
    // x is read (in `x < n`) so unused-binding doesn't own it; the `x = 0`
    // overwrite past the loop is dead
    assert!(w.iter().any(|m| m.contains("never read")), "{w:?}");
}

#[test]
fn continue_path_store_is_live_when_read_next_pass() {
    let _t = TestResetter;
    let w = warns(
        "fn f(a: [int]) -> int {
            let acc = 0;
            for v in a {
                acc += v;
                if v < 0 { acc += 1; continue; }
            }
            acc
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn break_path_store_reaches_exit_read() {
    let _t = TestResetter;
    // `acc += 100` on the break path is read by the `acc` after the loop --
    // exit flows carry evidence just like fall-through ones
    let w = warns(
        "fn f(a: [int]) -> int {
            let acc = 0;
            for v in a {
                acc += v;
                if v < 0 { acc += 100; break; }
            }
            acc
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn let_unread_on_one_continue_path_stays_live() {
    let _t = TestResetter;
    // `c` is unread on the `continue` path but read on the others -- scope
    // exit must consult the break/continue flows before calling a store dead
    let w = warns(
        "fn f(spells: [int], cards: [int]) -> int {
            let acc = 0;
            for s in spells {
                let c = cards[s];
                if s > 0 { acc += s; continue; }
                acc += c;
            }
            acc
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn merge_inherited_pending_store_stays_live() {
    let _t = TestResetter;
    // `over = 2` kills the `over = 1` span on this path, but that span is
    // still pending on the `by <= 10.0` sibling -- a merge must not rebrand
    // inherited pending writes as segment-local and flag them eagerly
    let w = warns(
        "fn f(lives: int, score: int, by: float) -> int {
            let over = 0;
            if score >= 400 { over = 1; }
            if by > 10.0 {
                if lives > 1 { return 7; }
                over = 2;
            }
            over
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn else_if_arm_write_then_late_write_stays_live() {
    let _t = TestResetter;
    // the asteroids shape: read in an else-if arm, writes in two branches,
    // read at the tail
    let w = warns(
        "fn f(ship: int, reborn0: float, dt: float) -> float {
            let reborn = reborn0;
            if ship > 0 { } else if reborn > 0.0 { reborn -= dt; }
            if ship < 0 { reborn = 1.4; }
            reborn
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn loop_carried_store_read_after_loop() {
    let _t = TestResetter;
    // ui-kit's `hit`: written inside the loop on every path that reaches it,
    // read after the loop
    let w = warns(
        "fn f(ws: [int]) -> int {
            let hit = -1;
            for s in ws {
                if s < 0 { continue; }
                hit = s;
            }
            hit
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

#[test]
fn break_path_write_inside_loop_is_live() {
    let _t = TestResetter;
    // meridian's `leaf`/`lv`: written right before `break`, read after the
    // loop -- the exit flow proves the store live
    let w = warns(
        "fn f(a: [int]) -> int {
            let leaf = 0;
            let lv = 0.5;
            loop {
                let tn = a[0];
                if tn > 0 { leaf = tn; lv = 1.0; break; }
                if tn < 0 { break; }
            }
            if lv > 0.0 { leaf } else { -leaf }
        }",
    );
    assert!(w.is_empty(), "{w:?}");
}

// ---- page authority: `needs` bounds the page's inferred set and is its
// authority for `granting`; a use-site grant must cover its include's own
// set (`mimas.fx.needs`, `mimas.use.page.grant-narrow`,
// `mimas.use.page.grant-check`)

// r[verify lina.fx.needs]
#[test]
fn needs_covering_inferred_passes() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    run("needs { net, time }; net_get();");
}

// r[verify lina.fx.needs]
#[test]
fn inferred_beyond_needs_refuses() {
    let _t = TestResetter;
    native("clock", Some(Fx::TIME));
    let e = err("needs { net }; clock();").unwrap();
    assert!(e.contains("beyond its declared `needs"), "{e}");
}

// r[verify lina.fx.needs]
#[test]
fn empty_needs_declares_the_page_pure() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    run("needs {}; let _x = 1;");
    let e = err("needs {}; net_get();").unwrap();
    assert!(e.contains("needs"), "{e}");
}

// r[verify lina.fx.needs]
#[test]
fn absent_needs_stays_permissive() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    // no declaration, no check -- the page holds ambient authority
    run("net_get();");
}

// r[verify lina.fx.needs]
#[test]
fn needs_bounds_what_the_page_runs() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    // f's NET is inferred but the page never calls it -- the declaration
    // bounds the page's own top-level footprint, not an export it never runs
    run("needs {}; fn f() { net_get() }");
    // fresh session for the second solve -- `Solver::solve` re-run on one
    // solver aliases `fn` decs by site, so `f` wouldn't earn its own
    // `fn_effects` entry (a solver-reuse wart, not this check's semantics)
    TEST_SESSION.with(|s| s.borrow_mut().reset());
    native("net_get", Some(Fx::NET));
    let e = err("needs {}; fn f() { net_get() } f();").unwrap();
    assert!(e.contains("needs"), "{e}");
}

// r[verify lina.fx.with]
#[test]
fn with_region_keeps_its_fx_requirement() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    // stand-ins for `library::std`'s desugar targets — `#[effects(rng)]` on
    // both, as the real `__fx_rng_push`/`__fx_rng_pop` declare
    native_opts("__fx_rng_push", 1, &[], false, Some(Fx::RNG));
    native("__fx_rng_pop", Some(Fx::RNG));
    // covered: `needs` declares the region's rng and the body's net
    run("needs { rng, net }; let _x = with rng = 7 { net_get() };");
    // a `with` channels the effect, it doesn't launder it — the region
    // itself still needs `rng` authority
    let e = err("needs {}; let _x = with rng = 7 { 1 };").unwrap();
    assert!(e.contains("needs"), "{e}");
    // and a body's effects aren't hidden inside the region either
    let e = err("needs { rng }; let _x = with rng = 7 { net_get() };").unwrap();
    assert!(e.contains("needs"), "{e}");
}

// r[verify lina.fx.needs]
#[test]
fn page_needs_records_the_declaration() {
    let _t = TestResetter;
    run("needs { net, time }; let _x = 1;");
    TEST_SESSION.with(|s| {
        let needs = &s.borrow().0.page_needs;
        assert_eq!(needs.len(), 1, "{needs:?}");
        assert_eq!(needs[0].0, "test");
        assert_eq!(needs[0].2, Fx::NET | Fx::TIME);
    });
}

// r[verify lina.fx.needs]
#[test]
fn spliced_pages_needs_bound_their_own_regions() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    native("clock", Some(Fx::TIME));
    // each page's `needs` bounds that page's region alone: kit is pure by
    // its own declaration, own text asks the ambient grant
    run("//# page: kit\nneeds {}; let _x = 1;\n//# page: \nnet_get();\n");
    let e = err("//# page: kit\nneeds {}; net_get();\n//# page: \nlet _x = 1;\n").unwrap();
    assert!(e.contains("needs"), "{e}");
}

// r[verify lina.use.page.grant-narrow]
#[test]
fn grant_within_ambient_authority_passes() {
    let _t = TestResetter;
    // no `needs`: the page holds the audited six, so any audited grant fits
    run("use \"kit\" granting { net, rng };");
    run("needs { net, rng }; use \"kit\" granting { net };");
}

// r[verify lina.use.page.grant-narrow]
#[test]
fn grant_beyond_ambient_authority_refuses() {
    let _t = TestResetter;
    // ambient authority is `any` -- `unaudited` must be declared to hand down
    let e = err("use \"kit\" granting { unaudited };").unwrap();
    assert!(e.contains("authority"), "{e}");
    run("needs { unaudited }; use \"kit\" granting { unaudited };");
}

// r[verify lina.use.page.grant-narrow]
#[test]
fn grant_beyond_declared_needs_refuses() {
    let _t = TestResetter;
    let e = err("needs { rng }; use \"kit\" granting { net, rng };").unwrap();
    assert!(e.contains("exceeds this page's own authority"), "{e}");
}

// r[verify lina.use.page.grant-narrow]
#[test]
fn a_spliced_pages_grants_narrow_by_its_needs() {
    let _t = TestResetter;
    // kit writes a `needs { rng }`, so its `use "deep" granting { net }`
    // exceeds kit's own authority even though own text could grant it
    let e = err(
        "//# page: kit\nneeds { rng }; use \"deep\" granting { net };\n//# page: \nlet _x = 1;\n",
    )
    .unwrap();
    assert!(e.contains("exceeds this page's own authority"), "{e}");
}

// r[verify lina.use.page.grant-check]
#[test]
fn spliced_include_effects_fit_the_grant() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    // the shape `splice_marked` emits: the include under its mark, own text
    // (carrying the `use` line) last
    run("//# page: kit\nnet_get();\n//# page: \nuse \"kit\" granting { net };\n");
    // `granting {}` is a purity assertion -- a pure include fits it
    run("//# page: kit\nlet _x = 1;\n//# page: \nuse \"kit\" granting {};\n");
}

// r[verify lina.use.page.grant-check]
#[test]
fn spliced_include_beyond_its_grant_refuses() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    let e = err("//# page: kit\nnet_get();\n//# page: \nuse \"kit\" granting {};\n").unwrap();
    assert!(e.contains("`kit` needs"), "{e}");
    let e = err("//# page: kit\nnet_get();\n//# page: \nuse \"kit\" granting { io };\n").unwrap();
    assert!(e.contains("`kit` needs"), "{e}");
}

// A grant bounds every item the include declares, not only its top level:
// a kit fn that draws from `rng` is refused under `granting {}`, by its name,
// even when the page calls it from its own code.
// r[verify lina.use.page.grant-check]
#[test]
fn a_grant_bounds_the_include_fns() {
    let _t = TestResetter;
    native("draw_rng", Some(Fx::RNG));
    let kit = "//# page: kit\nfn roll() -> int { draw_rng(); 1 }\n//# page: \n";
    let e = err(&format!("{kit}use \"kit\" granting {{}};\nlet _x = roll();\n")).unwrap();
    assert!(e.contains("`fn roll` needs {rng}"), "{e}");
    // an uncalled kit fn is still the kit's own code
    let e = err(&format!("{kit}use \"kit\" granting {{}};\n")).unwrap();
    assert!(e.contains("`fn roll`"), "{e}");
    run(&format!("{kit}use \"kit\" granting {{ rng }};\nlet _x = roll();\n"));
    // the page's own fns stay under its ambient authority
    run("//# page: kit\nlet _y = 1;\n//# page: \nuse \"kit\" granting {};\nfn mine() -> int { draw_rng(); 2 }\n");
}

// ---- for-element dead stores

// r[verify lina.for.elem-write]
#[test]
fn elem_member_write_warns_on_computed_iterator() {
    let _t = TestResetter;
    // `make()` hands each pass a fresh W -- `w.n =` writes that value and dies
    let w = warns(
        "struct W { n: int } fn make() -> [W] { [W { n = 0 }] } fn f() { for w in make() { w.n = 1; } }",
    );
    assert!(
        w.iter().any(|m| m.contains("die with each pass")),
        "{w:?}"
    );
}

// r[verify lina.for.elem-write]
#[test]
fn elem_member_write_silent_on_place_iterator() {
    let _t = TestResetter;
    // `for w in ws` binds the shared element -- `w.n =` lands in `ws`
    let w = warns(
        "struct W { n: int } fn f(ws: [W]) { for w in ws { w.n = 1; } }",
    );
    assert!(
        w.iter().all(|m| !m.contains("die with each pass")),
        "{w:?}"
    );
}

// r[verify lina.for.elem-write]
#[test]
fn elem_tuple_member_write_warns_on_call_iterator() {
    let _t = TestResetter;
    // the crushfield shape: `pr.1 =` writes the pair a call produced, never a list slot
    let w = warns(
        "struct W { n: int } fn pairs() -> [(int, W)] { [(0, W { n = 0 })] } fn f() { for pr in pairs() { pr.1 = W { n = 9 }; } }",
    );
    assert!(
        w.iter().any(|m| m.contains("die with each pass")),
        "{w:?}"
    );
}

// r[verify lina.for.elem-write]
#[test]
fn elem_member_write_warns_on_dict_pair() {
    let _t = TestResetter;
    // `for p in d` yields a fresh (key, value) pair -- `p.1 =` dies even though `d`
    // is a place
    let w = warns(
        "struct W { n: int } fn f(d: {W}) { for p in d { p.1 = W { n = 9 }; } }",
    );
    assert!(
        w.iter().any(|m| m.contains("die with each pass")),
        "{w:?}"
    );
}

// r[verify lina.for.elem-write]
#[test]
fn elem_dict_value_write_through_stays_legal() {
    let _t = TestResetter;
    // `p.1.n` writes through the pair to the shared value -- observed, no flag
    let w = warns(
        "struct W { n: int } fn f(d: {W}) { for p in d { p.1.n = 9; } }",
    );
    assert!(
        w.iter().all(|m| !m.contains("die with each pass")),
        "{w:?}"
    );
}

// r[verify lina.for.elem-write]
#[test]
fn elem_read_and_deeper_write_are_fine() {
    let _t = TestResetter;
    // reads of the fresh element are fine, and `w.n.x` writes an object `w`
    // only references -- only first-level member writes die with the pass
    let w = warns(
        "struct V { x: int } struct W { n: V } fn make() -> [W] { [W { n = V { x = 0 } }] } fn f() { for w in make() { w.n.x = 1; w.n; } }",
    );
    assert!(
        w.iter().all(|m| !m.contains("die with each pass")),
        "{w:?}"
    );
}

// r[verify lina.for.elem-write]
#[test]
fn elem_write_shadowed_let_is_fine() {
    let _t = TestResetter;
    // the shadowed `x` is a different dec -- the lint tracks bindings, not names
    let w = warns(
        "struct W { n: int } fn make() -> [W] { [W { n = 0 }] } fn f() { for x in make() { let x = W { n = 1 }; x.n = 2; x.n; } }",
    );
    assert!(
        w.iter().all(|m| !m.contains("die with each pass")),
        "{w:?}"
    );
}

// r[verify lina.for.elem-write]
#[test]
fn elem_member_write_nested_loops_are_independent() {
    let _t = TestResetter;
    // `w` shares `ws`'s element (live); `p` is fresh from `mk()` (dead)
    let w = warns(
        "struct W { n: int } fn mk() -> [W] { [W { n = 0 }] } fn f(ws: [W]) { for w in ws { for p in mk() { w.n = 1; p.n = 2; } } }",
    );
    assert_eq!(
        w.iter()
            .filter(|m| m.contains("die with each pass"))
            .count(),
        1,
        "{w:?}"
    );
}

// r[verify lina.for.elem-bind]
#[test]
fn destructure_member_compound_assign_errors() {
    let _t = TestResetter;
    // `for (i, v)` members are loop variables too -- `v += 1` writes the pass's
    // own int copy, dead exactly like `x = ...`
    let e = err("fn f(pairs: [(int, int)]) { for (i, v) in pairs { v += 1; } }").unwrap();
    assert!(e.contains("cannot assign to loop variable"), "{e}");
}

// r[verify lina.for.elem-bind]
#[test]
fn destructure_member_rebind_errors() {
    let _t = TestResetter;
    let e = err(
        "struct W { n: int } fn f(xs: [(int, W)]) { for (i, w) in xs { w = W { n = 9 }; } }",
    )
    .unwrap();
    assert!(e.contains("cannot assign to loop variable"), "{e}");
}

// r[verify lina.for.elem-bind]
#[test]
fn destructure_member_field_write_stays_legal() {
    let _t = TestResetter;
    // the member binds the shared element -- `w.n =` writes through, no flag
    let w = warns(
        "struct W { n: int } fn f(xs: [(int, W)]) { for (i, w) in xs { w.n = 1; } }",
    );
    assert!(
        w.iter().all(|m| !m.contains("die with each pass")),
        "{w:?}"
    );
    // and the member write is not AssignToLoopVar -- only `w =` / `w op=` are
    let e = err("struct W { n: int } fn f(xs: [(int, W)]) { for (i, w) in xs { w.n = 1; } }");
    assert!(e.is_none(), "{e:?}");
}

// r[verify lina.lint.loop-call.literal]
#[test]
fn a_fresh_list_literal_is_not_a_scanned_collection() {
    // pic-kit's shape: `square` -> `rectangle` -> `polygon([...])`. The
    // literal has four points whatever `w` is, so a loop of shapes is linear.
    let w = warns(
        "fn poly(pts: [int]) -> int { let n = 0; for p in pts { n += p; } n }
         fn rect(w: int, h: int) -> int { poly([0, w, w, h]) }
         fn row(n: int, side: int) -> int {
             let acc = 0;
             for i in 0..n { acc += rect(side, side) + i; }
             acc
         }",
    );
    assert!(!w.iter().any(|m| m.contains("iterates too")), "{w:?}");
}

// r[verify lina.lint.loop-call]
#[test]
fn handing_a_loop_an_outer_collection_still_warns() {
    let w = warns(
        "fn poly(pts: [int]) -> int { let n = 0; for p in pts { n += p; } n }
         fn row(xs: [int]) -> int {
             let acc = 0;
             for x in xs { acc += poly(xs) + x; }
             acc
         }",
    );
    assert!(w.iter().any(|m| m.contains("poly") && m.contains("iterates too")), "{w:?}");
}

/// A method that walks `self`, and a loop that calls it; `mark` goes after
/// the method's signature.
fn looped_method(mark: &str) -> String {
    format!(
        "struct D {{ words: [int] }}
         impl D {{
             fn find(self, w: int) -> int {mark} {{ let n = 0; for x in self.words {{ if x == w {{ n += 1; }} }} n }}
         }}
         fn count(d: D, ws: [int]) -> int {{
             let acc = 0;
             for w in ws {{ acc += d.find(w); }}
             acc
         }}"
    )
}

// r[verify lina.lint.loop-call]
#[test]
fn a_loop_calling_a_scanning_method_warns() {
    let _t = TestResetter;
    let w = warns(&looped_method(""));
    assert!(
        w.iter()
            .any(|m| m.contains("find") && m.contains("iterates too")),
        "{w:?}"
    );
}

// `@scans` on the method quiets it, the same as on a free fn
// r[verify lina.lint.loop-call]
#[test]
fn scans_on_a_method_quiets_its_looped_call() {
    let _t = TestResetter;
    let w = warns(&looped_method("@scans"));
    assert!(!w.iter().any(|m| m.contains("iterates too")), "{w:?}");
}

// ---- phase-one exact-use grades

// r[verify grade.phase1]
#[test]
fn exact_use_once_positive() {
    let _t = TestResetter;
    run("fn once(x: int) -> int @grade(x, \"1\") { x + 1 }");
}

// r[verify grade.phase1]
#[test]
fn exact_use_context_addition_positive() {
    let _t = TestResetter;
    run("fn copy2(x: int) -> (int, int) @grade(x, \"2\") { (x, x) }");
}

// r[verify grade.phase1]
#[test]
fn exact_use_counterexample_names_budget_and_observed() {
    let _t = TestResetter;
    let e = err("fn twice(x: int) -> int @grade(x, \"1\") { x + x }")
    .unwrap();
    assert!(e.contains("annotated `1`"), "{e}");
    assert!(e.contains("uses it 2 times"), "{e}");
}

// r[verify grade.phase1]
#[test]
fn exact_use_dereliction_zero_positive() {
    let _t = TestResetter;
    run("fn drop_like(x: int) -> int @grade(x, \"0\") { 0 }");
}

// r[verify grade.phase1]
#[test]
fn exact_use_branch_join_positive() {
    let _t = TestResetter;
    // `x` occurs in both arm texts, but the arms are alternatives: the join
    // is one, not the sequential sum two.
    run("fn branch(flag: bool, x: int) -> int @grade(x, \"1\") { if flag { x } else { x } }");
}

// r[verify grade.phase1]
#[test]
fn exact_use_interval_from_maybe_positive() {
    let _t = TestResetter;
    run("fn from_maybe(flag: bool, default: int) -> int @grade(default, \"0..1\") { if flag { default } else { 0 } }");
}

// r[verify grade.phase1]
#[test]
fn exact_use_wildcard_consumes_nothing() {
    let _t = TestResetter;
    run("fn wildcard_drop(x: int) -> int @grade(x, \"0\") { match x { _ => 0 } }");
}

// r[verify grade.phase1]
#[test]
fn exact_use_constructor_consumes_once() {
    let _t = TestResetter;
    run("fn inspect_literal(x: int) -> int @grade(x, \"1\") { match x { 0 => 0, _ => 1 } }");
    let e = err("fn bad_inspect_literal(x: int) -> int @grade(x, \"0\") { match x { 0 => 0, _ => 1 } }")
    .unwrap();
    assert!(e.contains("uses it 1 times"), "{e}");
}

// r[verify grade.phase1]
#[test]
fn exact_use_closure_invocations_multiply_captures() {
    let _t = TestResetter;
    run("fn promoted_twice(x: int) -> int @grade(x, \"2\") { let f = || { x }; f(); f() }");
    let e = err("fn bad_promoted_twice(x: int) -> int @grade(x, \"1\") { let f = || { x }; f(); f() }")
    .unwrap();
    assert!(e.contains("uses it 2 times"), "{e}");
}

// r[verify grade.phase1]
#[test]
fn exact_use_escaping_closure_is_explicitly_unsupported() {
    let _t = TestResetter;
    let e = err("fn escape(x: int) @grade(x, \"0..∞\") { let f = || { x }; f }")
    .unwrap();
    assert!(
        e.contains("escaping closure") || e.contains("cannot check"),
        "{e}"
    );
}

// ---- phase-two grades-in-Ty + destructive moves

// r[verify grade.phase2]
#[test]
fn exact_use_ty_grade_inline_syntax_linear_pass() {
    let _t = TestResetter;
    run("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn ok(t: Token use linear) -> int { spend(t) }");
}

// r[verify grade.phase2]
#[test]
fn exact_use_ty_grade_double_use_rejected() {
    let _t = TestResetter;
    let e = err("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn bad(t: Token use 1) -> int { spend(t) + spend(t) }")
    .unwrap();
    assert!(e.contains("uses it 2 times"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_ty_grade_drop_without_use_rejected() {
    let _t = TestResetter;
    let e = err("struct Token { id: int }
fn bad_drop(t: Token use 1) -> int { 0 }")
    .unwrap();
    assert!(e.contains("uses it 0 times"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_destructive_move_let_alias_transfers_ownership() {
    let _t = TestResetter;
    // Valid chained move: x -> y -> z -> spend(z)
    run("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn ok_move(x: Token use 1) -> int {
    let y = x;
    let z = y;
    spend(z)
}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_destructive_move_use_after_move_rejected() {
    let _t = TestResetter;
    let e = err("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn bad_uam(x: Token use 1) -> int {
    let y = x;
    spend(x) + spend(y)
}")
    .unwrap();
    assert!(e.contains("moved") || e.contains("uses it 2 times"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_destructive_move_drop_alias_rejected() {
    let _t = TestResetter;
    let e = err("struct Token { id: int }
fn bad_drop_alias(x: Token use 1) -> int {
    let y = x;
    0
}")
    .unwrap();
    assert!(e.contains("y") && e.contains("uses it 0 times"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_affine_drop_ok_double_use_rejected() {
    {
        let _t = TestResetter;
        run("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn drop_affine(t: Token use 0..1) -> int { 0 }
fn use_affine(flag: bool, t: Token use affine) -> int {
    if flag { spend(t) } else { 0 }
}");
    }
    let _t = TestResetter;
    let e = err("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn bad_affine(t: Token use 0..1) -> int { spend(t) + spend(t) }")
    .unwrap();
    assert!(e.contains("uses it 2 times"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_linear_branch_drop_in_one_arm_rejected() {
    let _t = TestResetter;
    let e = err("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn bad_branch(flag: bool, t: Token use 1) -> int {
    if flag { spend(t) } else { 0 }
}")
    .unwrap();
    assert!(e.contains("0..1"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_function_return_linear_must_be_consumed() {
    {
        let _t = TestResetter;
        run("struct Token { id: int }
fn mint(n: int) -> Token use 1 { Token { id = n } }
fn spend(t: Token use 1) -> int { t.id }
fn ok_call() -> int {
    let t = mint(7);
    spend(t)
}");
    }
    {
        let _t = TestResetter;
        let e = err("struct Token { id: int }
fn mint(n: int) -> Token use 1 { Token { id = n } }
fn bad_leak() -> int {
    let t = mint(7);
    0
}")
        .unwrap();
        assert!(e.contains("t") && e.contains("uses it 0 times"), "{e}");
    }
    let _t = TestResetter;
    let e2 = err("struct Token { id: int }
fn mint(n: int) -> Token use 1 { Token { id = n } }
fn bad_discard() -> int {
    mint(7);
    0
}")
    .unwrap();
    assert!(e2.contains("uses it 0 times"), "{e2}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_struct_with_linear_field_propagates_linearity() {
    {
        let _t = TestResetter;
        run("struct Token { id: int }
struct Vault { tok: Token use 1 }
fn spend(t: Token use 1) -> int { t.id }
fn open_vault(v: Vault) -> int {
    let Vault { tok } = v;
    spend(tok)
}");
    }
    let _t = TestResetter;
    let e = err("struct Token { id: int }
struct Vault { tok: Token use 1 }
fn drop_vault(v: Vault) -> int { 0 }")
    .unwrap();
    assert!(e.contains("v") && e.contains("uses it 0 times"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_if_let_and_let_else_supported() {
    {
        let _t = TestResetter;
        run("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn use_if_let(opt: int?, t: Token use 1) -> int {
    if let n? = opt {
        n + spend(t)
    } else {
        spend(t)
    }
}
fn use_let_else(opt: int?, t: Token use 1) -> int {
    let n? = opt else { return spend(t); };
    n + spend(t)
}");
    }
    let _t = TestResetter;
    let e = err("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn bad_let_else(opt: int?, t: Token use 1) -> int {
    let n? = opt else { return 0; };
    n + spend(t)
}")
    .unwrap();
    assert!(e.contains("0..1"), "{e}");
}

// r[verify grade.phase2]
#[test]
fn exact_use_loop_safety_local_ok_outer_capture_rejected() {
    {
        let _t = TestResetter;
        // Loop-local linear resources created and consumed per iteration are safe.
        run("struct Token { id: int }
fn mint(n: int) -> Token use 1 { Token { id = n } }
fn spend(t: Token use 1) -> int { t.id }
fn ok_loop(n: int) -> int {
    let acc = 0;
    for i in 0..n {
        let t = mint(i);
        acc = acc + spend(t);
    }
    acc
}");
    }
    {
        let _t = TestResetter;
        // Capturing an outer linear binding inside a loop body is rejected!
        let e = err("struct Token { id: int }
fn spend(t: Token use 1) -> int { t.id }
fn bad_loop_capture(n: int, t: Token use 1) -> int {
    let acc = 0;
    for i in 0..n {
        acc = acc + spend(t);
    }
    acc
}")
        .unwrap();
        assert!(e.contains("loop") && e.contains("t"), "{e}");
    }
    let _t = TestResetter;
    // Dropping a loop-local linear resource inside the loop is also rejected!
    let e2 = err("struct Token { id: int }
fn mint(n: int) -> Token use 1 { Token { id = n } }
fn bad_loop_drop(n: int) -> int {
    for i in 0..n {
        let t = mint(i);
    }
    0
}")
    .unwrap();
    assert!(e2.contains("t") && e2.contains("uses it 0 times"), "{e2}");
}

#[test]
fn bit_pattern_bindings_suppress_false_unused_but_warn_when_genuinely_unused() {
    fn register_bit_stubs() {
        TEST_SESSION.with(|s| {
            let solver = &mut s.borrow_mut().0;
            let leaf = solver.ensure_module_path(&["std".into(), "bytes".into()]);
            for (name, params, ret) in [
                ("bit_has_bits", vec![Ty::Int, Ty::Int, Ty::Int], Ty::Bool),
                (
                    "bit_extract_int",
                    vec![Ty::Int, Ty::Int, Ty::Int, Ty::Bool, Ty::Bool],
                    Ty::Int,
                ),
                ("bit_extract_bytes", vec![Ty::Int, Ty::Int, Ty::Int], Ty::Int),
                ("bit_extract_rest", vec![Ty::Int, Ty::Int], Ty::Int),
            ] {
                let fn_params = params
                    .into_iter()
                    .map(|t| shared::FnParam::new(None, t, false))
                    .collect();
                let ty = Ty::Fn(shared::FnHeader::new(fn_params, ret, false));
                let dec = solver.dec_id_unnoted(
                    name.to_string(),
                    shared::Location::default(),
                    ty.clone(),
                    crate::components::DecKind::Item {
                        defaults: vec![],
                        wheres: vec![],
                        ensures: vec![],
                    },
                    crate::components::Vis::Public,
                );
                solver.adts[leaf].as_struct_mut().insert(
                    name.to_string(),
                    crate::components::Field {
                        ty,
                        constant: true,
                        declaration_location: Default::default(),
                        dec,
                    },
                );
            }
        });
    }

    // Valid bit-pattern bindings used in body, size(n), and guard emit 0 warnings.
    {
        let _t = TestResetter;
        register_bit_stubs();
        let w = warns(
            "fn decode(buf: int) -> int {
                 match buf {
                     <<tag:8, n:16-big, payload:bytes-size(n), rest:bytes>> => tag + payload + rest,
                     _ => 0,
                 }
             }
             fn guarded(buf: int) -> int {
                 match buf {
                     <<tag:8, rest:bytes>> if tag == 1 => rest,
                     _ => 0,
                 }
             }",
        );
        assert!(w.is_empty(), "expected no warnings for used bit-pattern bindings, got {w:?}");
    }
    // Genuinely unused bit-pattern binding warns exactly once; real unused let still warns.
    {
        let _t = TestResetter;
        register_bit_stubs();
        let w = warns(
            "fn decode_unused(buf: int) -> int {
                 let dead_local = 99;
                 match buf {
                     <<tag:8, unused_seg:8, _pad:8, rest:bytes>> => tag + rest,
                     _ => 0,
                 }
             }",
        );
        assert_eq!(
            w,
            ["unused variable `dead_local`", "unused variable `unused_seg`"],
            "expected one warning each for dead_local and unused_seg, got {w:?}"
        );
    }
}
