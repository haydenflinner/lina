mod ir {
    #[allow(clippy::module_inception)]
    mod ir;
    pub use ir::*;
    mod cli_shape;
    pub(crate) mod ecs_shape;
    mod emit;
    pub(crate) mod json_shape;
    pub(crate) use emit::is_generic_law;
    use emit::*;
    mod place;
    use place::*;
    mod body;
    mod bulk;
    mod constant;
    mod ids;
    mod inst;
    mod ops;
    mod reflect;
    pub use body::*;
    pub use bulk::*;
    pub use constant::*;
    pub use ids::*;
    pub use inst::*;
    pub use ops::*;
    pub use reflect::*;

    // rexport this
    pub use parse::AccessKind;
}
mod program_codec;
pub use ir::*;

#[macro_use]
mod codegen {
    mod bodycache;
    mod clean;
    mod compiler;
    pub(crate) mod opt;
    #[macro_use]
    mod op;
    mod program;
    mod render;
    #[cfg(feature = "capillary")]
    pub use bodycache::body_cache_codegen_key;
    pub use bodycache::{
        body_cache_codegen_stats, body_cache_has_codegen_key, body_cache_off, body_cache_stats,
        body_cache_verified, body_cache_with_codegen_keys,
    };
    pub use compiler::*;
    pub use op::*;
    pub use program::*;
}
pub use codegen::*;

mod dataflow;
pub use dataflow::*;

// Mutants of a source text, for `lina test --mutate`.
pub mod mutate;

// Blood #4 grade = 1 linear resource backend parity record.
pub mod linear;
// Bit-syntax lowering descriptors and static backend parity table.
mod bitsyntax;
pub use bitsyntax::*;

// Bounded state-machine model descriptors lowered from `machine` items.
mod machine;
pub use machine::{MachineEntry, MachineSpec};

// Differential equivalence descriptors lowered from `@refines` / `law refines`.
mod refines;
pub use refines::{CompiledRefinesSpec, RefinesParamKind};

// Isolated actor runtime descriptors lowered with zero new VM opcodes.
pub mod actor;
pub use actor::{
    ActorBudgetConfig, ActorSpec, CompiledSelectorArmKind, CompiledSelectorSpec,
    CompiledSubjectSpec,
};

// r[impl lina.fx.mono]
mod with_mono;
pub use with_mono::{MonoReport, specialize_with, with_mono_mode};

// Static backend parity table for Upgrade<From>, .a.b paths, deep updates, and FromList/FromMap.
pub mod paths_literals;

// Static backend parity table for Gleam #4 (`with <-/←`, `opaque`, pipeline `echo`, `@external`).
pub mod gleam4;

// Static backend parity table for unified checked `.zip()` and `ZipPolicy`.
pub mod zip_policy;
pub use zip_policy::{ZIP_BACKEND_PARITY, ZipBackendParityRow, zip_parity_complete};

#[cfg(test)]
mod tests {
    #[macro_use]
    mod compile_test_utils;

    mod bitsyntax_tests;
    mod bytecode;
    mod gleam4_tests;
    mod ir_tests;
    mod opt_tests;
    mod paths_literals_tests;
    mod reflect_tests;
    mod with_mono_tests;
    mod zip_policy_tests;
}
