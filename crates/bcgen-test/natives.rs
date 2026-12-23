// Included by both `build.rs` (where it supplies the native table
// `Vm::compile_parts` resolves `CallNative` ids against) and `src/lib.rs`
// (where tests install the same natives into the run Vm). Native ids are
// registration-order, so both sites must run identical installs — keeping the
// definitions in one `include!`d file is what guarantees that.

pub fn install(api: &mut vm::api::Api<'_, '_>) {
    api.add_named("host_add", host_add);
    api.add_named("keep", keep);
}

#[vm::native]
fn host_add<'gc>(_ctx: vm::Ctx<'gc>, a: i64, b: i64) -> i64 {
    a + b
}

fn keep<'gc>(ctx: vm::Ctx<'gc>, v: vm::Val<'gc>) {
    ctx.fixture::<Kept>().0.borrow_mut().push(v.capture());
}

/// Values `keep` was called with, captured to owned snapshots at native-call
/// time so tests can compare across two separate VM runs.
#[derive(Default)]
pub struct Kept(pub std::cell::RefCell<Vec<vm::Captured>>);

/// The raise fixture that the interpreter, the JIT and wasm also run
/// (`jit-test/fixtures/lanes/raise_through.lina`).
pub const RAISE: &str = include_str!("../jit-test/fixtures/lanes/raise_through.lina");

/// The raise fixture's entries that return, at the top level, then its
/// uncaught raise. `keep` holds what each entry returns. The test that
/// calls all ten entries by name loads this same program.
pub const RAISE_ENTRIES: &str = "keep(run_caught());\nkeep(run_dropped());\nkeep(message());\n\
keep(run_stored());\nkeep(run_nested());\nlet TEST_VALUE = run_uncaught()!;\n";

/// A raise caught out of a `with` region 200 times, then a raise caught
/// out of a plain call 200 times. The interpreter keeps -200.0, 200.0
/// and -200.0. bcgen's bodies did not finish the first loop: a fuel
/// exit at an op that emitted no code resumed on that op forever.
pub const CAUGHT_MANY: &str = "pact P { fn put(self, c: float) -> float }\nstruct T { n: float }\n\
impl P for T {\n    fn put(self, c: float) -> float {\n        self.n += 1.0;\n        self.n\n    }\n}\n\
fn mid(x: float) -> float! needs { P } {\n    P::put(x);\n    if x > 1.0 {\n        raise \"big\"\n    }\n    x\n}\n\
fn once(t: T) -> float {\n    with P = t { mid(3.0) } catch |e| { -1.0 }\n}\n\
fn many() -> float {\n    let t = T { n = 0.0 };\n    let s = 0.0;\n    for i in 0..200 {\n        s = s + once(t);\n    }\n    keep(s);\n    t.n\n}\n\
fn bare(x: float) -> float! {\n    if x > 1.0 {\n        raise \"big\"\n    }\n    x\n}\n\
fn many_bare() -> float {\n    let s = 0.0;\n    for i in 0..200 {\n        s = s + (bare(3.0) catch |e| { -1.0 });\n    }\n    s\n}\n\
keep(many());\nkeep(many_bare());\nlet TEST_VALUE = 1;\n";

/// The source of one raise program.
pub fn raise_program(entries: &str) -> String {
    format!("{RAISE}\nfn note(x: float) {{ keep(x) }}\n{entries}")
}

/// The indirect raise fixture: a raise from a closure or pact call
/// (`jit-test/fixtures/lanes/raise_indirect.lina`).
pub const INDIRECT: &str = include_str!("../jit-test/fixtures/lanes/raise_indirect.lina");

/// The indirect fixture's entries that return, at the top level, then its
/// uncaught raise. The test that calls every entry by name loads this
/// same program.
pub const INDIRECT_ENTRIES: &str = "keep(late_catch());\nkeep(dropped());\nkeep(returned());\n\
keep(shown());\nkeep(shown_raise());\nkeep(escaped());\nlet TEST_VALUE = uncaught()!;\n";

/// The source of the indirect raise program.
pub fn indirect_program() -> String {
    format!("{INDIRECT}\nfn note(x: float) {{ keep(x) }}\n{INDIRECT_ENTRIES}")
}
