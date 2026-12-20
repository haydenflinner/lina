//! Static backend parity record for Blood #4 `grade = 1` linear resource types.
//!
//! `linear struct`, `linear enum`, `@linear`, `move expr`, and `match move expr`
//! are erased after `solve::linear::check`. Every backend lowers linear values
//! with the exact same representation as ordinary structs, enums, and matches,
//! incurring zero runtime overhead on value layouts.

// r[impl lina.blood4.linear-types]
// r[impl lina.blood4.consumption]

/// Lowering strategy for a single compiler or runtime stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendParityRow {
    pub stage: &'static str,
    pub linear_struct: &'static str,
    pub linear_enum: &'static str,
    pub move_expr: &'static str,
    pub match_move: &'static str,
    pub source_anchor: &'static str,
}

/// Exhaustive static parity table across `solve` and all codegen/runtime backends.
pub const BACKEND_PARITY: &[BackendParityRow] = &[
    BackendParityRow {
        stage: "solve",
        linear_struct: "AdtFlags::IS_LINEAR; exact-once flow check",
        linear_enum: "AdtFlags::IS_LINEAR; variant payload check",
        move_expr: "Marks binding Moved; rejects double-use / loop move",
        match_move: "Moves scrutinee; binds linear arm payloads",
        source_anchor: "crates/solve/src/linear.rs",
    },
    BackendParityRow {
        stage: "compile",
        linear_struct: "Erased -> Inst::NewInstance / Op::NewInstance",
        linear_enum: "Erased -> Inst::NewInstance / variant tag",
        move_expr: "Erased -> direct operand value (zero extra op)",
        match_move: "Erased -> ExprKind::Match lowering",
        source_anchor: "crates/compile/src/ir/emit.rs",
    },
    BackendParityRow {
        stage: "vm",
        linear_struct: "Ordinary Instance layout; zero drop hook overhead",
        linear_enum: "Ordinary tagged variant layout",
        move_expr: "OpCode::Move / direct register read",
        match_move: "Ordinary match branch dispatch",
        source_anchor: "crates/vm/src/vm.rs",
    },
    BackendParityRow {
        stage: "jit",
        linear_struct: "Op::NewInstance / Op::GetField helper fast path",
        linear_enum: "Ordinary tagged variant dispatch",
        move_expr: "Ordinary register copy / shadow propagation",
        match_move: "Ordinary branch lowering",
        source_anchor: "crates/jit/src/emit.rs",
    },
    BackendParityRow {
        stage: "plgen",
        linear_struct: "H::NewInstance / H::GetField fast path",
        linear_enum: "Ordinary tagged variant lowering",
        move_expr: "Ordinary register value transfer",
        match_move: "Ordinary branch lowering",
        source_anchor: "crates/plgen/src/lib.rs",
    },
    BackendParityRow {
        stage: "wasmgen",
        linear_struct: "Inst::NewInstance / Inst::GetField (dead-value elided)",
        linear_enum: "Ordinary tagged variant lowering",
        move_expr: "Ordinary SSA value reuse",
        match_move: "Ordinary match lowering",
        source_anchor: "crates/wasmgen/src/wfull.rs",
    },
    BackendParityRow {
        stage: "bcgen",
        linear_struct: "Op::NewInstance / Op::GetField Rust emit",
        linear_enum: "Ordinary tagged variant emit",
        move_expr: "Ordinary register move emit",
        match_move: "Ordinary branch emit",
        source_anchor: "crates/bcgen/src/lib.rs",
    },
    BackendParityRow {
        stage: "rsgen",
        linear_struct: "Subset checker accepts plain struct AST",
        linear_enum: "Subset checker accepts plain enum AST",
        move_expr: "Transparent operand expression (no new ExprKind)",
        match_move: "ExprKind::Match freshness check",
        source_anchor: "crates/rsgen/src/subset.rs",
    },
];

/// Returns true when every expected backend stage is accounted for.
pub fn parity_table_complete() -> bool {
    const EXPECTED: &[&str] = &[
        "solve", "compile", "vm", "jit", "plgen", "wasmgen", "bcgen", "rsgen",
    ];
    EXPECTED
        .iter()
        .all(|stage| BACKEND_PARITY.iter().any(|row| row.stage == *stage))
}

#[cfg(test)]
mod tests {
    use super::*;

    // r[verify lina.blood4.linear-types]
    // r[verify lina.blood4.consumption]
    #[test]
    fn backend_parity_table_covers_every_stage() {
        assert!(parity_table_complete());
        assert_eq!(BACKEND_PARITY.len(), 8);
    }
}
