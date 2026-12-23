//! Static `with` monomorphization: a handler installed by `with` reaches
//! its callees as a direct call, with no pact dispatch left on the path.

use crate::{BodyId, Inst, Ir};

fn lowered(src: &str) -> Ir {
    let lexer = parse::lex::Lexer::new(src, 0, String::new());
    let ast = parse::Parser::new(lexer).try_into_ast().unwrap();
    let mut solver = solve::Solver::new();
    solver.solve(&ast).unwrap();
    let resolutions = solver.into();
    let mut ir = Ir::new(resolutions, Default::default());
    ir.lower(&ast.unpack());
    ir
}

fn pact_calls(ir: &Ir, body: BodyId) -> usize {
    ir.bodies[body]
        .instructions
        .values()
        .filter(|i| matches!(i, Inst::CallPact { .. }))
        .count()
}

const SRC: &str = "pact Clock { fn now(self) -> int }
struct Fixed { t: int }
impl Clock for Fixed { fn now(self) -> int { self.t } }
struct Wall { t: int }
impl Clock for Wall { fn now(self) -> int { self.t * 2 } }
fn stamp() -> int needs { Clock } { Clock::now() }
fn twice() -> int needs { Clock } { stamp() + stamp() }
let a = with Clock = (Fixed { t = 1 }) { twice() };
let b = with Clock = (Wall { t = 1 }) { twice() };
";

// r[verify lina.fx.mono]
#[test]
fn a_static_with_leaves_no_pact_dispatch() {
    let mut ir = lowered(SRC);
    let before: usize = ir.bodies.iter().map(|(id, _)| pact_calls(&ir, id)).sum();
    assert!(
        before >= 1,
        "the generic `stamp` dispatches through `Clock`"
    );
    let report = crate::with_mono::specialize(&mut ir);
    // `twice` and `stamp`, once per handler type
    assert_eq!(report.clones.len(), 4, "{report:?}");
    assert_eq!(report.direct, 2, "{report:?}");
    for (_, clone) in &report.clones {
        assert_eq!(
            pact_calls(&ir, *clone),
            0,
            "clone {clone:?} still dispatches"
        );
    }
    // the generic originals stay for any caller without a static handler
    let after: usize = ir.bodies.iter().map(|(id, _)| pact_calls(&ir, id)).sum();
    assert_eq!(after, before);
}

// r[verify lina.fx.mono]
#[test]
fn a_dynamic_handler_keeps_its_dispatch() {
    // a handler whose type is a pact bound, not one struct, stays dynamic
    let mut ir = lowered(
        "pact Clock { fn now(self) -> int }
struct Fixed { t: int }
impl Clock for Fixed { fn now(self) -> int { self.t } }
fn stamp() -> int needs { Clock } { Clock::now() }
fn via<C: Clock>(c: C) -> int { with Clock = c { stamp() } }
let a = via(Fixed { t = 1 });
",
    );
    let report = crate::with_mono::specialize(&mut ir);
    assert!(report.clones.is_empty(), "{report:?}");
    assert_eq!(report.direct, 0, "{report:?}");
}

// r[verify lina.fx.mono]
#[test]
fn a_second_run_makes_no_new_clones() {
    let mut ir = lowered(SRC);
    let first = crate::with_mono::specialize(&mut ir);
    let bodies = ir.bodies.len();
    let second = crate::with_mono::specialize(&mut ir);
    assert_eq!(second, first);
    assert_eq!(ir.bodies.len(), bodies, "a second run cloned again");
}
