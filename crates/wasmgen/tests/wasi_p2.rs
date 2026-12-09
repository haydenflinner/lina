//! WASI Preview 2 (`wasi:http/incoming-handler@0.2.0` + Component Model) export tests.
//! Inspired by Vera (Alasdair Allan, https://veralang.dev/).

use mimas::vm::Vm;
use mimas_wasmgen::{
    Opts,
    wasi_p2::{WasiP2Config, emit_wasi_p2},
};
use wasmparser::{Validator, WasmFeatures};

const PURE_SRC: &str = r#"
fn fib(n: int) -> int {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}

fn add_scaled(a: int, b: float) -> float {
    a.to_float() + b * 2.0
}

fn is_positive(x: int) -> bool {
    x > 0
}
"#;

const HTTP_SRC: &str = r#"
fn route_status(req: int) -> int {
    if req == 1 {
        200
    } else if req == 2 {
        201
    } else {
        404
    }
}

fn double_it(n: int) -> int {
    n * 2
}
"#;

// r[verify mimas.wasm.wasi-p2]
#[test]
fn emits_valid_wasi_p2_component_and_runs_pure_exports() {
    let (program, ir, _s) =
        Vm::compile_parts_ir(&[("<pure>", PURE_SRC)], |api| mimas::library::std(api))
            .expect("compile");
    let cfg = WasiP2Config {
        package: "nina:math-demo@0.1.0".into(),
        world: "math-world".into(),
        export_fns: vec!["fib".into(), "add_scaled".into(), "is_positive".into()],
        http_handler: None,
    };
    let art = emit_wasi_p2(&program, &ir, &Opts::default(), &cfg).expect("emit_wasi_p2");

    // 1. Validate core module AND Component Model binary with wasmparser.
    wasmparser::validate(&art.core_module_bytes).expect("core module must be valid wasm");
    let mut validator = Validator::new_with_features(WasmFeatures::all());
    validator
        .validate_all(&art.component_bytes)
        .expect("component binary must be valid Component Model wasm");

    // 2. Verify WIT output.
    assert!(art.wit.contains("package nina:math-demo@0.1.0;"), "{}", art.wit);
    assert!(art.wit.contains("world math-world {"), "{}", art.wit);
    assert!(art.wit.contains("export fib: func(p0: s64) -> s64;"), "{}", art.wit);
    assert!(art.wit.contains("export add-scaled: func(p0: s64, p1: f64) -> f64;"), "{}", art.wit);
    assert!(art.wit.contains("export is-positive: func(p0: s64) -> bool;"), "{}", art.wit);
    assert!(art.wit.contains("veralang.dev"), "{}", art.wit);
    assert_eq!(art.exports.len(), 3);

    // 3. Execute exported pure functions + cabi_realloc under wasmtime.
    let engine = wasmtime::Engine::default();
    let module = wasmtime::Module::new(&engine, &art.core_module_bytes).expect("wasmtime module");
    let mut store = wasmtime::Store::new(&engine, ());
    let mut linker = wasmtime::Linker::new(&engine);
    // Satisfy any unused prelude `env` imports if present.
    for imp in module.imports() {
        if let wasmtime::ExternType::Func(fty) = imp.ty() {
            linker
                .func_new(imp.module(), imp.name(), fty, |_, _, _| {
                    Err(wasmtime::Error::msg("unused env import"))
                })
                .expect("define stub");
        }
    }
    let inst = linker.instantiate(&mut store, &module).expect("instantiate");
    let fib = inst
        .get_typed_func::<i64, i64>(&mut store, "fib")
        .expect("fib export");
    assert_eq!(fib.call(&mut store, 10).expect("fib(10)"), 55);

    let add_scaled = inst
        .get_typed_func::<(i64, f64), f64>(&mut store, "add_scaled")
        .expect("add_scaled export");
    assert_eq!(add_scaled.call(&mut store, (3, 2.5)).expect("add_scaled"), 8.0);

    let realloc = inst
        .get_typed_func::<(i32, i32, i32, i32), i32>(&mut store, "cabi_realloc")
        .expect("cabi_realloc export");
    let p1 = realloc.call(&mut store, (0, 0, 1, 16)).expect("alloc 1");
    let p2 = realloc.call(&mut store, (0, 0, 1, 32)).expect("alloc 2");
    assert_eq!(p2, p1 + 16);
}

// r[verify mimas.wasm.wasi-p2]
#[test]
fn emits_valid_wasi_http_incoming_handler_component_and_executes_adapter() {
    let (program, ir, _s) =
        Vm::compile_parts_ir(&[("<http>", HTTP_SRC)], |api| mimas::library::std(api))
            .expect("compile");
    let cfg = WasiP2Config {
        package: "nina:http-demo@0.1.0".into(),
        world: "http-service".into(),
        export_fns: vec!["double_it".into()],
        http_handler: Some("route_status".into()),
    };
    let art = emit_wasi_p2(&program, &ir, &Opts::default(), &cfg).expect("emit_wasi_p2");

    // 1. Validate core module AND Component Model binary with wasmparser.
    wasmparser::validate(&art.core_module_bytes).expect("core module must be valid wasm");
    let mut validator = Validator::new_with_features(WasmFeatures::all());
    validator
        .validate_all(&art.component_bytes)
        .expect("http component binary must be valid Component Model wasm");

    // 2. Verify WIT output declares `wasi:http/incoming-handler@0.2.0`.
    assert_eq!(
        art.http_handler_export.as_deref(),
        Some("wasi:http/incoming-handler@0.2.0")
    );
    assert!(
        art.wit.contains("export wasi:http/incoming-handler@0.2.0;"),
        "{}",
        art.wit
    );

    // 3. Execute the `wasi:http/incoming-handler@0.2.0#handle` core adapter under wasmtime.
    let engine = wasmtime::Engine::default();
    let module = wasmtime::Module::new(&engine, &art.core_module_bytes).expect("wasmtime module");
    let mut store = wasmtime::Store::new(&engine, ());
    let mut linker = wasmtime::Linker::new(&engine);
    for imp in module.imports() {
        if let wasmtime::ExternType::Func(fty) = imp.ty() {
            linker
                .func_new(imp.module(), imp.name(), fty, |_, _, _| {
                    Err(wasmtime::Error::msg("unused env import"))
                })
                .expect("define stub");
        }
    }
    let inst = linker.instantiate(&mut store, &module).expect("instantiate");
    let handle = inst
        .get_typed_func::<(i32, i32), ()>(&mut store, "wasi:http/incoming-handler@0.2.0#handle")
        .expect("wasi http handle export");
    let status = inst
        .get_global(&mut store, "__wasi_http_status")
        .expect("__wasi_http_status global");

    handle.call(&mut store, (1, 0)).expect("handle(1)");
    assert_eq!(status.get(&mut store).i64(), Some(200));

    handle.call(&mut store, (2, 0)).expect("handle(2)");
    assert_eq!(status.get(&mut store).i64(), Some(201));

    handle.call(&mut store, (99, 0)).expect("handle(99)");
    assert_eq!(status.get(&mut store).i64(), Some(404));
}
