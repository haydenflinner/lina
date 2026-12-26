//! Automated lazy-vs-eager parity and regression tests for demand-driven
//! standard library preparation (`#658`). Uses `Prepared::new_lazy` and
//! `Prepared::new_eager` directly so tests never race on `LINA_LAZY_STD`.

use std::collections::HashMap;

use api::{Intrinsic, NativeId};
use parse::Ast;
use vm::Vm;

fn std_lib() -> (Vm, api::Library<()>) {
    let mut vm = Vm::new();
    let lib = vm.install_library(library::std);
    (vm, lib)
}

fn run_with_prepared(
    prepared: &solve::Prepared,
    files: &[(&str, &str)],
) -> (Result<String, Vec<String>>, usize, bool, usize) {
    let (mut vm, lib) = std_lib();
    let intrinsics: HashMap<NativeId, Intrinsic> =
        lib.intrinsics().iter().map(|(a, b)| (*a, *b)).collect();
    let loaded = prepared.solve(files.iter().copied());
    if !loaded.errors.is_empty() {
        let msgs = loaded.errors.iter().map(|e| format!("{e:?}")).collect();
        return (Err(msgs), 0, false, 0);
    }
    let resolutions = solve::Resolutions::from(loaded.solver);
    let skipped = resolutions.skipped_std_bodies.len();
    let lazy_active = resolutions.lazy_std_active;
    let stmts: Vec<_> = loaded
        .shipped_asts
        .iter()
        .cloned()
        .flat_map(Ast::unpack)
        .chain(loaded.asts.into_iter().flat_map(Ast::unpack))
        .collect();
    let mut ir = compile::Ir::new(resolutions, intrinsics);
    ir.lower(&stmts);
    let program = compile::Compiler::new().compile(&mut ir);
    let chunk_count = program.chunks.len();
    let out = std::rc::Rc::new(std::cell::RefCell::new(String::new()));
    let sink = out.clone();
    vm.fixture::<vm::fixtures::Out>().set(move |line| {
        let mut s = sink.borrow_mut();
        s.push_str(line);
        s.push('\n');
    });
    vm.load_program(program);
    vm.set_sources(loaded.sources);
    if let Err(e) = vm.run() {
        return (Err(vec![format!("{e:?}")]), skipped, lazy_active, chunk_count);
    }
    let checks = vm.run_tests();
    for c in checks {
        if c.failed() || c.not_reached {
            return (
                Err(vec![format!("check failed: {}", c.name)]),
                skipped,
                lazy_active,
                chunk_count,
            );
        }
    }
    let text = out.borrow().clone();
    (Ok(text), skipped, lazy_active, chunk_count)
}

fn assert_lazy_eager_ok(name: &str, files: &[(&str, &str)], expected_stdout: &str) {
    let (_, lib) = std_lib();
    let eager = solve::Prepared::new_eager(&lib).expect("eager prepare");
    let lazy = solve::Prepared::new_lazy(&lib).expect("lazy prepare");
    let (e_res, e_skip, e_active, _) = run_with_prepared(&eager, files);
    let (l_res, _, l_active, _) = run_with_prepared(&lazy, files);
    let e_out = e_res.unwrap_or_else(|e| panic!("{name}: eager failed: {e:?}"));
    let l_out = l_res.unwrap_or_else(|e| panic!("{name}: lazy failed: {e:?}"));
    assert_eq!(e_skip, 0, "{name}: eager must not skip stdlib bodies");
    assert!(!e_active, "{name}: eager must report lazy_std_active=false");
    assert!(l_active, "{name}: lazy must report lazy_std_active=true");
    assert_eq!(e_out, expected_stdout, "{name}: eager output mismatch");
    assert_eq!(l_out, e_out, "{name}: lazy output diverged from eager");
}

#[test]
fn lazy_matches_eager_log_pact_effects() {
    let src = r#"
use std::Severity;
use std::log;
fn handle_req(path: str) needs { Log } {
    Log::emit(Severity::Info, "request", {"path": path});
}
let mem = MemLog::new();
with Log = mem {
    handle_req("/ok");
}
print(mem.len());
print(mem.records[0].msg);
log::set_level(Severity::Info);
with Log = (HostLog {}) {
    handle_req("/host");
}
"#;
    let (_, lib) = std_lib();
    let eager = solve::Prepared::new_eager(&lib).expect("eager prepare");
    let lazy = solve::Prepared::new_lazy(&lib).expect("lazy prepare");
    let (e_res, e_skip, e_active, _) = run_with_prepared(&eager, &[("log.lina", src)]);
    let (l_res, _, l_active, _) = run_with_prepared(&lazy, &[("log.lina", src)]);
    let e_out = e_res.expect("log eager");
    let l_out = l_res.expect("log lazy");
    assert_eq!(e_skip, 0);
    assert!(!e_active && l_active);
    for out in [&e_out, &l_out] {
        assert!(out.starts_with("1\nrequest\n"), "unexpected prefix: {out:?}");
        assert!(out.contains("INFO") && out.contains("request path=/host"), "missing HostLog line: {out:?}");
    }
}

#[test]
fn lazy_matches_eager_reflect_and_checkpoint() {
    let (_, lib) = std_lib();
    let lazy = solve::Prepared::new_lazy(&lib).expect("lazy prepare");
    let eager = solve::Prepared::new_eager(&lib).expect("eager prepare");
    // Prior regression: reflection macros triggered force_all which left
    // skipped_std_bodies empty and re-enabled fixed-prefix INLINE_CHECKPOINTS,
    // panicking inside bodycache on subsequent compiles on the same thread.
    let reflect_src = r#"
fn add(a: int, b: int) -> int @read { a + b }
struct Point { x: int, y: int }
enum Color { Red, Blue }
let s = sig!(add);
let fs = fns!(read);
let pfields = fields!(Point);
let cvar = variants!(Color);
let g = graph!(add);
print(s.name);
print(fs.len());
print(pfields.len());
print(cvar.len());
print(g.ins.len());
"#;
    let plain_src = "print(1 + 2);\n";
    let (lr1, lskip1, lactive1, _) = run_with_prepared(&lazy, &[("refl.lina", reflect_src)]);
    let (er1, _, _, _) = run_with_prepared(&eager, &[("refl.lina", reflect_src)]);
    let l_out1 = lr1.unwrap_or_else(|e| panic!("reflect lazy failed: {e:?}"));
    let e_out1 = er1.unwrap_or_else(|e| panic!("reflect eager failed: {e:?}"));
    assert!(lactive1, "lazy_std_active must remain true after force_all");
    assert_eq!(lskip1, 0, "reflection force_all materializes all stdlib bodies");
    assert_eq!(l_out1, e_out1);
    let (lr2, lskip2, lactive2, _) = run_with_prepared(&lazy, &[("plain.lina", plain_src)]);
    assert!(lactive2 && lskip2 > 0);
    assert_eq!(lr2.unwrap(), "3\n");
    let (lr3, _, lactive3, _) = run_with_prepared(&lazy, &[("refl2.lina", reflect_src)]);
    assert!(lactive3);
    assert_eq!(lr3.unwrap(), "add\n1\n2\n2\n2\n");
}

#[test]
fn lazy_matches_eager_shadowing() {
    let helper = "fn and(a: int, b: int) -> int { a + b }\nfn not(x: int) -> int { x * 10 }\n";
    let driver = r#"
use "./helper.lina";
enum PosNeg { Up, Down }
print(PosNeg::Up);
print(and(2, 3));
print(not(4));
"#;
    assert_lazy_eager_ok(
        "shadowing",
        &[("driver.lina", driver), ("helper.lina", helper)],
        "PosNeg::Up\n5\n40\n",
    );
}

#[test]
fn lazy_matches_eager_edited_program() {
    let (_, lib) = std_lib();
    let lazy = solve::Prepared::new_lazy(&lib).expect("lazy prepare");
    let eager = solve::Prepared::new_eager(&lib).expect("eager prepare");
    let driver = "use \"./m.lina\";\nprint(val());\n";
    let v1 = "fn val() -> int { 10 }\n";
    let v2 = "fn val() -> int { 42 }\n";
    for (label, m) in [("v1", v1), ("v2", v2)] {
        let e = run_with_prepared(&eager, &[("d.lina", driver), ("m.lina", m)]).0.unwrap();
        let l = run_with_prepared(&lazy, &[("d.lina", driver), ("m.lina", m)]).0.unwrap();
        assert_eq!(l, e, "edited program {label}");
        assert_eq!(l, if label == "v1" { "10\n" } else { "42\n" });
    }
}

#[test]
fn lazy_matches_eager_indirect_dependencies() {
    // lazy -> eager -> eager -> lazy (`World::spawn` -> `apply` -> `commit` -> `put_bundle` -> `parts`)
    // plus `Use`-rib snapshot (`Plan::to_json` calls `json::encode`).
    let ecs_src = r#"
use std::ecs::*;
struct Hp { n: int }
fn bump(h: Hp) -> Hp { Hp { n = h.n + 1 } }
let w = World::new().spawn(Hp { n = 3 });
let p = Schedule::new().add(bump).compile()!;
let next = p.step(w).world;
print(next.table<Hp>()[0].n);
print(p.to_json().len() > 0);
"#;
    assert_lazy_eager_ok("ecs_indirect_and_use_rib", &[("ecs.lina", ecs_src)], "4\ntrue\n");

    // pact default -> lazy (`Iter` default `.map`/`.filter`/`.to_list` -> `__pull_*`),
    // bounded-generic `Ord::cmp`, implicit `Show`, and `Arbitrary` laws.
    let pact_src = r#"
use std::Severity;
struct Seq { n: int }
impl Iter for Seq {
    type Item = int;
    fn iter(self) -> () -> int? {
        let i = 0;
        || {
            if i < self.n {
                let v = i;
                i += 1;
                v
            } else {
                null
            }
        }
    }
}
fn min_ord<T: Ord>(a: T, b: T) -> T { if a.cmp(b) <= 0 { a } else { b } }
let out = Seq { n = 4 }.map(|x| x * 2).filter(|x| x >= 2).to_list();
print(out);
print(min_ord(3, 1));
print((2, "b") > (1, "z"));
print(Severity::Warn);
print([Severity::Error]);
"#;
    assert_lazy_eager_ok(
        "pact_default_bounded_ord_show",
        &[("p.lina", pact_src)],
        "[2, 4, 6]\n1\ntrue\nWARN\n[ERROR]\n",
    );
}

#[test]
fn lazy_matches_eager_reachable_ecs_generator() {
    let src = r#"
use std::ecs::*;
struct P { x: int }
let w = World::new().spawn(P { x = 1 }).spawn(P { x = 5 });
let ps = w.column<P>();
let total = 0;
for p in ps.live { total += p.x; }
print(total);
"#;
    assert_lazy_eager_ok("ecs_generator", &[("g.lina", src)], "6\n");
}

#[test]
fn lazy_matches_eager_dsu() {
    let src = r#"
use std::dsu;
let s = dsu::new(6)!;
print(dsu::union(s, 3, 1)!);
print(dsu::union(s, 1, 3)!);
print(dsu::union(s, 1, 5)!);
print(dsu::find(s, 5)!);
print(dsu::connected(s, 3, 5)!);
print(dsu::size(s, 5)!);
print(dsu::count(s));
check dsu::roots(s) == [0, 1, 2, 1, 4, 1];
check s.roots() == dsu::roots(s);

let r = dsu::rollback_new(4)!;
let cp = dsu::checkpoint(r);
print(dsu::rollback_union(r, 2, 0)!);
print(dsu::rollback_count(r));
dsu::rollback(r, cp)!;
print(dsu::rollback_count(r));
"#;
    assert_lazy_eager_ok(
        "std_dsu",
        &[("dsu_use.lina", src)],
        "true\nfalse\ntrue\n1\ntrue\n3\n4\ntrue\n3\n4\n",
    );
}

#[test]
fn lazy_skips_unused_bodies_and_emits_no_empty_stubs() {
    let (_, lib) = std_lib();
    let eager = solve::Prepared::new_eager(&lib).expect("eager prepare");
    let lazy = solve::Prepared::new_lazy(&lib).expect("lazy prepare");
    let (e_out, e_skip, _, e_chunks) = run_with_prepared(&eager, &[("p.lina", "print(1);\n")]);
    let (l_out, l_skip, l_active, l_chunks) = run_with_prepared(&lazy, &[("p.lina", "print(1);\n")]);
    assert_eq!(e_out.unwrap(), "1\n");
    assert_eq!(l_out.unwrap(), "1\n");
    assert_eq!(e_skip, 0);
    assert!(l_active);
    assert!(l_skip > 400, "expected >400 skipped stdlib bodies, got {l_skip}");
    assert!(
        l_chunks < e_chunks / 5,
        "expected far fewer compiled chunks lazy={l_chunks} vs eager={e_chunks}"
    );
    // Lowering a skipped body directly must panic loudly rather than creating an empty stub.
    let loaded = lazy.solve([("p.lina", "print(1);\n")]);
    let resolutions = solve::Resolutions::from(loaded.solver);
    let skipped_dec = *resolutions
        .skipped_std_bodies
        .iter()
        .next()
        .expect("at least one skipped body");
    let intrinsics: HashMap<NativeId, Intrinsic> =
        lib.intrinsics().iter().map(|(a, b)| (*a, *b)).collect();
    let panic = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut ir = compile::Ir::new(resolutions, intrinsics);
        let _ = ir.lower_single_item_body_for_test(skipped_dec);
    }));
    assert!(panic.is_err(), "lowering a skipped stdlib body must panic, not stub");
}

#[test]
fn lazy_matches_eager_diagnostics() {
    let (_, lib) = std_lib();
    let eager = solve::Prepared::new_eager(&lib).expect("eager prepare");
    let lazy = solve::Prepared::new_lazy(&lib).expect("lazy prepare");
    for (name, src) in [
        ("parse", "let x = ;"),
        ("type", "let x: int = \"bad\";"),
        ("undef", "print(does_not_exist);"),
        ("unit", "let x = 1m + 2s;"),
    ] {
        let e = eager.solve([(name, src)]);
        let l = lazy.solve([(name, src)]);
        assert!(!e.errors.is_empty() && !l.errors.is_empty(), "{name}");
        assert_eq!(e.errors.len(), l.errors.len(), "{name}: error count mismatch");
    }
}

#[test]
fn lazy_custom_library_stays_eager() {
    let (_, mut lib) = std_lib();
    lib.add_source("broken_custom", "fn bad() -> int { \"not an int\" }");
    let err = solve::Prepared::new_lazy(&lib);
    assert!(err.is_err(), "custom add_source must still be checked eagerly");
}
