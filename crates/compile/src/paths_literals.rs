//! Static exhaustive backend parity ledger for `Upgrade<From>`, leading
//! `.a.b` field-path selectors, deep functional record updates
//! (`s with { a.b.c = v }`), and `FromList`/`FromMap` literal overloading.
//!
//! All four features lower to existing AST/IR forms (`pact` impls,
//! `ExprKind::Closure` + `Access::Dot`, `Literal::Struct` with `base`, and
//! `Call` via `solver.rewrites`). Zero new `ExprKind`, `ItemKind`, `Op`, or
//! `Inst` variants are introduced.
//!
//! r[impl lina.cinch5.upgrade]
//! r[impl lina.cinch5.field-paths]
//! r[impl lina.cinch5.deep-update]
//! r[impl lina.cinch5.from-literals]

/// Static parity record for one compiler stage or backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendParityRow {
    pub stage: &'static str,
    pub upgrade: &'static str,
    pub field_paths: &'static str,
    pub deep_update: &'static str,
    pub from_literals: &'static str,
    pub anchor: &'static str,
}

/// Exhaustive parity ledger across all 8 Lina solver/compile/execution stages.
pub const BACKEND_PARITY: &[BackendParityRow] = &[
    BackendParityRow {
        stage: "solve",
        upgrade: "pact Upgrade<From>; acyclic, non-self, silent-drop checks",
        field_paths: "desugared to Closure; parameter type inferred from slot",
        deep_update: "rewritten to Literal::Struct with base via struct_fields",
        from_literals: "rewritten to T::from_list / T::from_map Call via record_hints",
        anchor: "crates/solve/src/upgrade.rs, crates/solve/src/paths_literals.rs",
    },
    BackendParityRow {
        stage: "compile",
        upgrade: "ordinary pact impl method call",
        field_paths: "ordinary Closure + Access::Dot lowering",
        deep_update: "solver.rewrites -> Inst::NewInstance with base loads",
        from_literals: "solver.rewrites -> ordinary Call lowering",
        anchor: "crates/compile/src/ir/emit.rs:1863,2551",
    },
    BackendParityRow {
        stage: "vm",
        upgrade: "ordinary function/method dispatch",
        field_paths: "ordinary closure + OpCode::GetField",
        deep_update: "OpCode::NewInstance + OpCode::GetField",
        from_literals: "ordinary call dispatch",
        anchor: "crates/vm/src/vm.rs:2780,4089",
    },
    BackendParityRow {
        stage: "jit",
        upgrade: "ordinary compiled call",
        field_paths: "ordinary closure + Op::GetField fast path",
        deep_update: "Op::NewInstance + Op::GetField helpers",
        from_literals: "ordinary compiled call",
        anchor: "crates/jit/src/emit.rs:2601,2677",
    },
    BackendParityRow {
        stage: "plgen",
        upgrade: "ordinary lowered call",
        field_paths: "ordinary closure + H::GetField fast path",
        deep_update: "H::NewInstance + H::GetField helpers",
        from_literals: "ordinary lowered call",
        anchor: "crates/plgen/src/lib.rs:3436,3552",
    },
    BackendParityRow {
        stage: "wasmgen",
        upgrade: "ordinary WASM call",
        field_paths: "ordinary closure + Inst::GetField",
        deep_update: "Inst::NewInstance + Inst::GetField",
        from_literals: "ordinary WASM call",
        anchor: "crates/wasmgen/src/wfull.rs:1534,1549",
    },
    BackendParityRow {
        stage: "bcgen",
        upgrade: "ordinary Rust call emit",
        field_paths: "ordinary closure + Op::GetField emit",
        deep_update: "Op::NewInstance + Op::GetField emit",
        from_literals: "ordinary Rust call emit",
        anchor: "crates/bcgen/src/lib.rs:1521,1635",
    },
    BackendParityRow {
        stage: "rsgen",
        upgrade: "plain pact/impl AST subset",
        field_paths: "desugared Closure AST before subset check",
        deep_update: "desugared Call/Struct AST before emit",
        from_literals: "solver.rewrites -> plain Call AST",
        anchor: "crates/rsgen/src/subset.rs:328",
    },
];

/// Verifies all 8 required backend stages are present in `BACKEND_PARITY`.
pub fn parity_complete() -> bool {
    const REQUIRED: [&str; 8] = [
        "solve", "compile", "vm", "jit", "plgen", "wasmgen", "bcgen", "rsgen",
    ];
    REQUIRED
        .iter()
        .all(|stage| BACKEND_PARITY.iter().any(|row| row.stage == *stage))
}
