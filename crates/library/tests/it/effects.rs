//! `#[effects]` declarations on real library natives, end to end: the `#[native]` macro
//! submits a `NativeEffects` record to inventory, `install` joins it onto the native's
//! `sig.effects`, and the grades pass's inference lifts it into
//! `Resolutions::{fn_effects, script_effects}` -- the sets a host gates peer code on.

use shared::Fx;
use solve::{Resolutions, load_files};

fn solve(src: &str) -> Resolutions {
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);
    let loaded = load_files([("test", src)], &library);
    assert!(loaded.errors.is_empty(), "{:?}", loaded.errors);
    Resolutions::from(loaded.solver)
}

#[test]
fn print_is_io() {
    assert_eq!(solve("print(1);").script_effects["test"], Fx::IO);
}

#[test]
fn random_draws_are_rng() {
    let r = solve("let _x = int::random(3);");
    assert_eq!(r.script_effects["test"], Fx::RNG);
}

#[test]
fn shuffle_and_seed_are_rng() {
    let r = solve("let xs = [1, 2]; xs.shuffle(); random::seed(4);");
    assert_eq!(r.script_effects["test"], Fx::RNG);
}

#[test]
fn effects_accumulate_through_user_calls() {
    let r = solve("fn deal() -> int { int::random(52) } fn f() { print(deal()); } let _x = f();");
    assert_eq!(r.script_effects["test"], Fx::IO | Fx::RNG);
}

#[vm::native]
fn unannotated_probe() -> i64 {
    1
}

fn install_with_unannotated(api: &mut vm::api::Api<'_, '_>) {
    library::std(api);
    api.add(unannotated_probe);
}

#[test]
fn unannotated_native_fails_closed() {
    // `unannotated_probe` declares no `#[effects]` -- its callers can't be graded
    let mut vm = vm::Vm::new();
    let library = vm.install_library(install_with_unannotated);
    let loaded = load_files([("test", "let _x = unannotated_probe();")], &library);
    assert!(loaded.errors.is_empty(), "{:?}", loaded.errors);
    let r = Resolutions::from(loaded.solver);
    assert!(r.script_effects["test"].contains(Fx::UNAUDITED));
}

#[test]
fn declared_pure_native_stays_pure() {
    // `sys::file` is `#[effects()]` -- an explicit empty declaration, not unaudited
    let r = solve("use std::sys; let _x = sys::file();");
    assert_eq!(r.script_effects["test"], Fx::empty());
}

#[test]
fn fs_reads_are_io() {
    let r = solve("use std::fs; let _x = fs::read(\"x\");");
    assert_eq!(r.script_effects["test"], Fx::IO);
}

#[test]
fn pure_script_has_no_effects() {
    assert_eq!(solve("let _x = 1 + 2;").script_effects["test"], Fx::empty());
}

// ---- the gate: `Vm::compile_files_gated` refuses a file whose inferred
// effects exceed the grant, before codegen; `Vm::audit_files` reports the
// same footprint without building a program.

#[test]
fn gate_admits_fitting_code() {
    let files = [("main", "print(1);")];
    assert!(vm::Vm::compile_files_gated(&files, library::std, Some(Fx::IO)).is_ok());
}

#[test]
fn gate_refuses_io_under_pure_grant() {
    let files = [("main", "print(1);")];
    let err = vm::Vm::compile_files_gated(&files, library::std, Some(Fx::empty()))
        .err()
        .expect("io page must not build under an empty grant");
    let msg = err.to_string();
    assert!(msg.contains("main"), "{msg}");
    assert!(msg.contains("io"), "{msg}");
}

#[test]
fn gate_is_per_file() {
    // the peer helper wants rng; own page stays pure. A `doc`-only grant
    // rejects on `helper`'s name even though the offending call is there.
    let files = [
        ("own", "let _x = helper();"),
        ("helper", "fn helper() -> int { int::random(3) }"),
    ];
    let err = vm::Vm::compile_files_gated(&files, library::std, Some(Fx::DOC))
        .err()
        .expect("helper's rng must not fit a doc grant");
    let msg = err.to_string();
    assert!(msg.contains("own") || msg.contains("helper"), "{msg}");
}

#[test]
fn unannotated_native_needs_unaudited_grant() {
    let files = [("main", "let _x = unannotated_probe();")];
    // `ANY` does not carry the flag: ungraded code is refused even under a
    // maximally permissive *audited* grant -- opting in is explicit.
    assert!(
        vm::Vm::compile_files_gated(
            &files,
            install_with_unannotated,
            Some(Fx::ANY & !Fx::UNAUDITED)
        )
        .is_err()
    );
    assert!(
        vm::Vm::compile_files_gated(
            &files,
            install_with_unannotated,
            Some(Fx::ANY | Fx::UNAUDITED)
        )
        .is_ok()
    );
}

#[test]
fn audit_reports_each_files_fx() {
    let files = [
        ("own", "let _x = helper();"),
        ("helper", "fn helper() -> int { int::random(3) }"),
    ];
    let audit = vm::Vm::audit_files(&files, library::std).unwrap();
    assert_eq!(audit.script_effects["helper"], Fx::empty());
    assert!(audit.script_effects["own"].contains(Fx::RNG));
}

#[test]
fn audit_surfaces_lint_warnings() {
    // script-top-level bindings are globals (always ω, never linted) -- the
    // unused-binding lint only fires inside a fn body
    let files = [("main", "fn f() -> int { let unused = 4; 1 } let _x = f();")];
    let audit = vm::Vm::audit_files(&files, library::std).unwrap();
    assert!(
        audit
            .warnings
            .iter()
            .any(|w| w.to_string().contains("unused")),
        "{:?}",
        audit.warnings
    );
}

// r[verify lina.fx.infer] str methods are pure: a `needs {}` guard such as
// `req.path.starts_with("a/")` must grade empty, not unaudited (found
// writing keycard guards for tools/memex key).
#[test]
fn str_methods_are_pure() {
    let r = solve(
        "let p = \"a/b\"; let _x = p.starts_with(\"a/\") && p.ends_with(\"b\") && p.contains(\"/\"); let _y = p.split(\"/\"); let _z = p.trim().to_lower().replace(\"a\", \"c\");",
    );
    assert_eq!(r.script_effects["test"], Fx::empty());
}
