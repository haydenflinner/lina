//! Pact effects in the solver: a fn's own `needs { … }` bounds its built-in
//! bits, a named pact allows its handlers' effects, and `granting { Pact }`
//! narrows what a spliced-in kit may need.

use super::solve_test_utils::*;
use crate::components::Ty;
use api::NativeId;
use shared::Fx;

fn native(name: &str, fx: Option<Fx>) {
    TEST_SESSION.with(|s| {
        s.borrow_mut().0.declare_native_fn(
            name.to_string(),
            vec![],
            vec![],
            Some(Ty::Unit),
            None,
            NativeId::from(999),
            None,
            None,
            String::new(),
            fx,
            vec![],
            false,
        );
    });
}

fn run(src: &str) {
    TEST_SESSION.with(|s| s.borrow_mut().run(src, "test").unwrap());
}

fn err(src: &str) -> Option<String> {
    TEST_SESSION.with(|s| s.borrow_mut().run(src, "test").err().map(|e| e.to_string()))
}

/// A `Clock` pact with a wall clock (reads `time`) and a fixed one (pure).
const CLOCKS: &str = "
pact Clock { fn now(self) -> int }
struct Wall { id: int }
impl Clock for Wall { fn now(self) -> int { tick(); 1 } }
struct Fixed { t: int }
impl Clock for Fixed { fn now(self) -> int { self.t } }
";

// r[verify lina.fx.fn-needs]
#[test]
fn fn_needs_bounds_its_bits() {
    let _t = TestResetter;
    native("net_get", Some(Fx::NET));
    run("fn f() needs { net } { net_get() }");
    TEST_SESSION.with(|s| s.borrow_mut().reset());
    native("net_get", Some(Fx::NET));
    let e = err("fn f() needs {} { net_get() }").unwrap();
    assert!(e.contains("`f` does {net}"), "{e}");
}

// r[verify lina.fx.pact-effect]
#[test]
fn a_named_pact_allows_its_handlers_effects() {
    let _t = TestResetter;
    native("tick", Some(Fx::TIME));
    run(&format!(
        "{CLOCKS}fn stamp() -> int needs {{ Clock }} {{ Clock::now() }}\n\
         let _x = with Clock = (Fixed {{ t = 1700 }}) {{ stamp() }};"
    ));
}

// r[verify lina.fx.pact-effect]
#[test]
fn a_pact_does_not_cover_other_bits() {
    let _t = TestResetter;
    native("tick", Some(Fx::TIME));
    native("net_get", Some(Fx::NET));
    let e = err(&format!(
        "{CLOCKS}fn stamp() -> int needs {{ Clock }} {{ net_get(); Clock::now() }}"
    ))
    .unwrap();
    assert!(e.contains("`stamp` does {net}"), "{e}");
}

// r[verify lina.fx.grant-pact]
#[test]
fn a_granted_pact_lets_the_kit_need_it() {
    let _t = TestResetter;
    native("tick", Some(Fx::TIME));
    run(&format!(
        "{CLOCKS}//# page: kit\nfn stamp() -> int needs {{ Clock }} {{ Clock::now() }}\n\
         //# page: \nuse \"kit\" granting {{ Clock }};\n"
    ));
}

// r[verify lina.fx.grant-pact]
#[test]
fn a_kit_that_needs_an_ungranted_pact_is_refused() {
    let _t = TestResetter;
    native("tick", Some(Fx::TIME));
    let e = err(&format!(
        "{CLOCKS}pact Fs {{ fn read(self, path: str) -> str }}\n\
         //# page: kit\nfn load() -> str needs {{ Fs }} {{ Fs::read(\"a\") }}\n\
         //# page: \nuse \"kit\" granting {{ Clock }};\n"
    ))
    .unwrap();
    assert!(e.contains("needs pact `Fs` in `load`"), "{e}");
}

// r[verify lina.fx.grant-pact]
#[test]
fn a_pact_grant_narrows_by_the_pages_needs() {
    let _t = TestResetter;
    native("tick", Some(Fx::TIME));
    run(&format!(
        "{CLOCKS}needs {{ Clock }}; use \"kit\" granting {{ Clock }};"
    ));
    TEST_SESSION.with(|s| s.borrow_mut().reset());
    native("tick", Some(Fx::TIME));
    let e = err(&format!(
        "{CLOCKS}needs {{ time }}; use \"kit\" granting {{ Clock }};"
    ))
    .unwrap();
    assert!(e.contains("grants pact `Clock`"), "{e}");
}
