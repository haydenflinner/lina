//! Static exhaustive backend parity table for Gleam #4 features:
//! - `with pat <- call();` / `with pat ← call();` / 0-arg `with <- guard();`
//!   and flat block-tail `with Fs = MemFs::new();` effect scoping
//! - Module-enforced `opaque struct` and `opaque enum` (`@opaque`)
//! - Transparent pipeline `echo` (`x |> echo |> f`) and `--deny-echo`
//! - Unified `@external(native|js|wasm, "module", "symbol")` declarations
//!
//! Every feature lowers to existing AST and IR forms (`Call`, `Closure`,
//! `Block`, `Let`, `FString`, and item attributes). Zero new `ExprKind`,
//! `ItemKind`, `Op`, or `Inst` variants are introduced.
//!
//! r[impl lina.gleam4.with-continuation]
//! r[impl lina.gleam4.opaque-types]
//! r[impl lina.gleam4.pipeline-echo]
//! r[impl lina.gleam4.deny-echo]
//! r[impl lina.gleam4.external-targets]

/// Static parity record for one compiler stage or backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendParityRow {
    pub stage: &'static str,
    pub with_continuation: &'static str,
    pub opaque_types: &'static str,
    pub pipeline_echo: &'static str,
    pub external_targets: &'static str,
    pub new_opcodes: usize,
    pub anchor: &'static str,
}

/// Exhaustive parity ledger across all 9 Lina solver, compile, execution, and codegen stages.
pub const BACKEND_PARITY: &[BackendParityRow] = &[
    BackendParityRow {
        stage: "solve",
        with_continuation: "desugared to Call + Closure + Block; flat scope uses with_desugar",
        opaque_types: "AdtFlags::IS_OPAQUE; enforces constructor/field/variant/pattern privacy",
        pipeline_echo: "desugared to Block + Let + echo() + print(FString) + yield temp",
        external_targets: "validates @external(native|js|wasm, module, symbol) and bare @external",
        new_opcodes: 0,
        anchor: "crates/solve/src/opaque.rs, crates/parse/src/gleam4.rs",
    },
    BackendParityRow {
        stage: "compile",
        with_continuation: "ordinary Call + Closure IR lowering",
        opaque_types: "erased after solve; zero runtime wrapper or tag cost",
        pipeline_echo: "ordinary Let + Call(echo) + Call(print) + FString IR lowering",
        external_targets: "ordinary function/attribute metadata; trust audit tracks @external",
        new_opcodes: 0,
        anchor: "crates/compile/src/ir/emit.rs",
    },
    BackendParityRow {
        stage: "vm",
        with_continuation: "ordinary closure capture and call dispatch",
        opaque_types: "ordinary struct/enum value layout",
        pipeline_echo: "ordinary echo() records inline trace bubble + print() emits file:line expr = val",
        external_targets: "native target dispatches registered host native; js/wasm validated statically",
        new_opcodes: 0,
        anchor: "crates/vm/src/vm.rs, crates/library/src/prelude.rs",
    },
    BackendParityRow {
        stage: "jit",
        with_continuation: "ordinary compiled closure and call path",
        opaque_types: "ordinary struct/enum layout",
        pipeline_echo: "ordinary echo()/print() call trampolines with typed value",
        external_targets: "native target dispatches registered host symbol via existing FFI bridge",
        new_opcodes: 0,
        anchor: "crates/jit/src/emit.rs",
    },
    BackendParityRow {
        stage: "plgen",
        with_continuation: "ordinary lowered closure and call",
        opaque_types: "ordinary struct/enum layout",
        pipeline_echo: "ordinary lowered echo()/print() calls",
        external_targets: "native target lowers to existing external symbol linkage",
        new_opcodes: 0,
        anchor: "crates/plgen/src/lib.rs",
    },
    BackendParityRow {
        stage: "wasmgen",
        with_continuation: "ordinary WASM indirect/direct call + closure table",
        opaque_types: "ordinary WASM struct/enum layout",
        pipeline_echo: "ordinary WASM echo()/print() host imports",
        external_targets: "wasm target maps (module, symbol) import; native/js rejected at link",
        new_opcodes: 0,
        anchor: "crates/wasmgen/src/wfull.rs",
    },
    BackendParityRow {
        stage: "bcgen",
        with_continuation: "ordinary Rust closure and call emit",
        opaque_types: "ordinary struct/enum layout",
        pipeline_echo: "ordinary Rust echo()/print() call emit",
        external_targets: "native target emits registered host call stub",
        new_opcodes: 0,
        anchor: "crates/bcgen/src/lib.rs",
    },
    BackendParityRow {
        stage: "rsgen",
        with_continuation: "desugared Call + Closure AST before subset check",
        opaque_types: "erased after solve; emits ordinary private-field structs",
        pipeline_echo: "desugared Block + Let + Call AST before emit",
        external_targets: "native target emits extern symbol binding metadata",
        new_opcodes: 0,
        anchor: "crates/rsgen/src/subset.rs",
    },
    BackendParityRow {
        stage: "tsgen",
        with_continuation: "desugared Call + Closure AST lowers cleanly to JS callbacks",
        opaque_types: "exports public type/methods while hiding constructors across modules",
        pipeline_echo: "emits inline echo trace call and returns temp value unchanged",
        external_targets: "js target unifies module/symbol imports and reduces raw JsAny leakage",
        new_opcodes: 0,
        anchor: "tools/tsgen",
    },
];

/// Verifies all 9 required backend stages are present with zero new opcodes.
pub fn parity_complete() -> bool {
    const REQUIRED: [&str; 9] = [
        "solve", "compile", "vm", "jit", "plgen", "wasmgen", "bcgen", "rsgen", "tsgen",
    ];
    REQUIRED.iter().all(|stage| {
        BACKEND_PARITY
            .iter()
            .any(|row| row.stage == *stage && row.new_opcodes == 0)
    })
}
