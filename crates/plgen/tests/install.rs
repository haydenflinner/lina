//! The layout stamp a pliron module carries, and the host check that reads
//! it back (`plgen::install`). A linked object's table needs the pliron
//! toolchain; these tests stand in a JIT table for it, which installs
//! through the same check. r[verify lina.bc.layout]

use lina_plgen::{InstallRefusal, LAYOUT_FN, Stamp};
use vm::{Captured, Vm};

/// Two programs with the same body count and other code.
const SAME_SIZE_A: &str = "fn scale(n: int) -> int { n * 2 }\nlet TEST_VALUE = scale(3);";
const SAME_SIZE_B: &str = "fn scale(n: int) -> int { n * 5 }\nlet TEST_VALUE = scale(3);";
/// A static `with` handler: `with_mono` clones `stamp` for `Fixed`.
const EFFECTS: &str = "pact Clock { fn now(self) -> int }
struct Fixed { t: int }
impl Clock for Fixed { fn now(self) -> int { self.t } }
fn stamp(n: int) -> int needs { Clock } { Clock::now() + n }
let TEST_VALUE = with Clock = (Fixed { t = 40 }) { stamp(2) };";

fn install_lib(api: &mut vm::api::Api<'_, '_>) {
    library::codegen(api);
}

fn compile(src: &str) -> (compile::Program, vm::Sources) {
    Vm::compile_parts(&[("main", src)], install_lib).expect("compiles")
}

fn nsig() -> u64 {
    Vm::new().install_library(install_lib).fingerprint_install()
}

/// The layout constant the emitted module's `mimas_pliron_layout` returns:
/// what a host reads back from the linked object.
fn emitted_layout(program: &compile::Program, stamp: Stamp) -> u64 {
    let (_, text) = lina_plgen::emit_module(program, &vm::bc::jit::layout(), false, stamp);
    let at = text.find(&format!("llvm.func @{LAYOUT_FN}:")).expect("layout fn emitted");
    let rest = &text[at..];
    let start = rest.find("builtin.integer <").expect("layout constant") + "builtin.integer <".len();
    let end = start + rest[start..].find(':').unwrap();
    rest[start..end].parse::<i64>().expect("an i64 constant") as u64
}

/// The stamp a host reads from the object emitted for `program`.
fn object_stamp(program: &compile::Program) -> Stamp {
    let stamp = Stamp::new(nsig(), program);
    assert_eq!(emitted_layout(program, stamp), stamp.layout, "the module returns its program's layout");
    stamp
}

fn loaded(program: compile::Program, sources: vm::Sources) -> Vm {
    let mut vm = Vm::new();
    vm.load_prebuilt(program, sources, install_lib);
    vm
}

#[test]
fn a_module_on_its_own_program_installs_and_runs() {
    let (program, sources) = compile(SAME_SIZE_A);
    let stamp = object_stamp(&program);
    let jit = jit::compile(&program).expect("jit");
    let mut vm = loaded(program, sources);
    lina_plgen::install(&mut vm, stamp, nsig(), jit.bodies()).expect("its own program");
    assert!(vm.run().is_ok());
    assert!(matches!(vm.resolve_name("TEST_VALUE"), Some(Captured::Int(6))));
}

/// A stale object of another program with a table of the same size: the
/// layout differs, nothing installs and the run is the interpreter's.
#[test]
fn a_stale_module_of_the_same_size_is_refused() {
    let (a, a_sources) = compile(SAME_SIZE_A);
    let (b, _) = compile(SAME_SIZE_B);
    assert_eq!(a.chunks.len(), b.chunks.len(), "the fixtures must have equal tables");
    let stale = object_stamp(&b);
    let b_bodies = jit::compile(&b).expect("jit").bodies();
    let mut vm = loaded(a, a_sources);
    match lina_plgen::install(&mut vm, stale, nsig(), b_bodies) {
        Err(InstallRefusal::Layout(m)) => {
            assert_eq!(m.built_bodies, m.loaded_bodies);
            assert_ne!(m.built, m.loaded);
        }
        other => panic!("expected a layout refusal, got {other:?}"),
    }
    assert!(vm.run().is_ok());
    assert!(matches!(vm.resolve_name("TEST_VALUE"), Some(Captured::Int(6))));
}

/// A module emitted with `with_mono` on is refused on the program compiled
/// with it off, and the other way around; each installs on its own mode.
#[test]
fn a_module_of_the_other_mono_mode_is_refused() {
    let want = {
        let (p, s) = compile(EFFECTS);
        let mut vm = loaded(p, s);
        vm.run().unwrap();
        vm.resolve_name("TEST_VALUE")
    };
    assert!(matches!(want, Some(Captured::Int(42))), "{want:?}");
    let on = vm::with_mono_mode(true, || compile(EFFECTS));
    let off = vm::with_mono_mode(false, || compile(EFFECTS));
    assert_ne!(on.0.layout_fingerprint(), off.0.layout_fingerprint(), "the two modes gave one layout");
    for (built, run_on) in [(&on, &off), (&off, &on)] {
        let stamp = object_stamp(&built.0);
        let bodies = jit::compile(&built.0).expect("jit").bodies();
        let mut vm = loaded(run_on.0.clone(), run_on.1.clone());
        assert!(
            matches!(lina_plgen::install(&mut vm, stamp, nsig(), bodies), Err(InstallRefusal::Layout(_))),
            "a module of the other mode installed"
        );
        vm.run().unwrap();
        assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    }
    for mode in [&on, &off] {
        let stamp = object_stamp(&mode.0);
        let bodies = jit::compile(&mode.0).expect("jit").bodies();
        let mut vm = loaded(mode.0.clone(), mode.1.clone());
        lina_plgen::install(&mut vm, stamp, nsig(), bodies).expect("its own mode");
        vm.run().unwrap();
        assert_eq!(vm.resolve_name("TEST_VALUE"), want);
    }
}

/// The native-table check comes first: an object numbered against another
/// install is refused even on its own program.
#[test]
fn a_module_of_another_install_is_refused() {
    let (program, sources) = compile(SAME_SIZE_A);
    let mut stamp = object_stamp(&program);
    stamp.nsig ^= 1;
    let bodies = jit::compile(&program).expect("jit").bodies();
    let mut vm = loaded(program, sources);
    let err = lina_plgen::install(&mut vm, stamp, nsig(), bodies).unwrap_err();
    assert!(matches!(err, InstallRefusal::NativeTable { .. }), "{err:?}");
    assert!(err.to_string().contains("native-table drift"), "{err}");
}
