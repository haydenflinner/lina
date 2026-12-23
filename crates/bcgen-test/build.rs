mod natives {
    include!("natives.rs");
}

use std::{env, fs, path::PathBuf};

/// For each `fixtures/*.mimas`: compile to a `Program` and emit a specialized
/// bodies module into `OUT_DIR` (included by `src/lib.rs` as `generated::<stem>`).
/// Compiling here rather than checking generated source in keeps the fixture
/// the single source of truth.
fn main() {
    let out = PathBuf::from(env::var("OUT_DIR").unwrap());
    println!("cargo:rerun-if-changed=fixtures");
    println!("cargo:rerun-if-changed=natives.rs");
    // The bodies are built for one IR: the parity tests compile the same
    // fixture again at run time, so a `LINA_WITH_MONO` that differs from
    // the one these bodies saw gives a program with other bodies
    // (r[verify lina.fx.mono]).
    println!("cargo:rerun-if-env-changed=LINA_WITH_MONO");
    let mut paths: Vec<_> = fs::read_dir("fixtures")
        .unwrap()
        .map(|e| e.unwrap().path())
        .filter(|p| p.extension().is_some_and(|e| e == "lina" || e == "mimas"))
        .collect();
    paths.sort();
    for path in paths {
        let stem = path.file_stem().unwrap().to_str().unwrap().to_string();
        let source = fs::read_to_string(&path).unwrap();
        let (program, _sources) =
            vm::Vm::compile_parts(&[("main", source.as_str())], natives::install)
                .unwrap_or_else(|e| panic!("fixture {} failed to compile: {e:?}", path.display()));
        fs::write(out.join(format!("{stem}.rs")), bcgen::emit(&program, "vm")).unwrap();
    }
    // the raise fixture, in both modes
    println!("cargo:rerun-if-changed=../jit-test/fixtures/lanes/raise_through.lina");
    let emit = |stem: &str| {
        let source = natives::raise_program(natives::RAISE_ENTRIES);
        let (program, _sources) =
            vm::Vm::compile_parts(&[("main", source.as_str())], natives::install)
                .unwrap_or_else(|e| panic!("raise program {stem} failed to compile: {e:?}"));
        fs::write(out.join(format!("{stem}.rs")), bcgen::emit(&program, "vm")).unwrap();
    };
    vm::with_mono_mode(true, || emit("raise_mono"));
    vm::with_mono_mode(false, || emit("raise_plain"));
    // the indirect raise fixture, in both modes
    println!("cargo:rerun-if-changed=../jit-test/fixtures/lanes/raise_indirect.lina");
    let emit_indirect = |stem: &str| {
        let source = natives::indirect_program();
        let (program, _sources) =
            vm::Vm::compile_parts(&[("main", source.as_str())], natives::install)
                .unwrap_or_else(|e| panic!("indirect program {stem} failed to compile: {e:?}"));
        fs::write(out.join(format!("{stem}.rs")), bcgen::emit(&program, "vm")).unwrap();
    };
    vm::with_mono_mode(true, || emit_indirect("indirect_mono"));
    vm::with_mono_mode(false, || emit_indirect("indirect_plain"));
    let (program, _sources) =
        vm::Vm::compile_parts(&[("main", natives::CAUGHT_MANY)], natives::install)
            .expect("caught_many compiles");
    fs::write(out.join("caught_many.rs"), bcgen::emit(&program, "vm")).unwrap();
}
