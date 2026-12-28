#![warn(clippy::dbg_macro)]
#![warn(clippy::map_unwrap_or)]
#![warn(clippy::similar_names)]
#![warn(clippy::todo)]
#![warn(clippy::undocumented_unsafe_blocks)]
// temporary
#![allow(clippy::result_large_err)]

pub mod components {
    mod adt;
    mod control_flow;
    mod rib;
    mod ty;
    pub use adt::*;
    pub use control_flow::*;
    pub use rib::*;
    pub use ty::*;
}

pub mod traits {
    mod hoist;
    mod query;
    mod solve;
    pub(crate) use hoist::*;
    pub use query::*;
    pub use solve::*;
}

pub mod utils {
    mod macros;
    mod printer;
    mod reduce;
    pub use printer::*;
    pub use reduce::*;
}

/// The solver's maps are keyed by small ids (`NodeId`, `DecId`, `Vid`) and
/// short names; SipHash was a tenth of a solve. Fx is the hasher rustc
/// uses for the same shapes.
pub type FxIndexMap<K, V> = indexmap::IndexMap<K, V, rustc_hash::FxBuildHasher>;
pub type FxIndexSet<T> = indexmap::IndexSet<T, rustc_hash::FxBuildHasher>;
pub type FxHashMap<K, V> = rustc_hash::FxHashMap<K, V>;
pub type FxHashSet<T> = rustc_hash::FxHashSet<T>;

mod affine;
mod contracts;
mod deps;
pub use contracts::FnContract;
mod octagon;
pub use octagon::Octagon;
pub mod zip_check;
pub use zip_check::{ZipLengthError, ZipLengthProof, ZipPolicyKind, ZipReceiverKind};
mod atoms;
mod exhaustion;
pub use exhaustion::missing_patterns;
mod frames;
mod enum_text;
pub mod file_uses;
mod lazy_std;
#[cfg(any(test, feature = "capillary"))]
pub mod query;
mod lens;
pub mod bitsyntax;
pub mod depend;
pub mod machine;
pub mod refines;
mod narrow_paths;
mod load;
pub mod packages;
mod pact_fx;
mod pact_params;
pub(crate) mod paths_literals;
mod resolutions;
mod solver;
mod solveckpt;
pub mod stdlib_image;
mod unify;
pub use deps::*;
pub use load::*;
pub use resolutions::*;
pub use solver::*;
use unify::*;

mod dims;
mod exact_grades;
mod grades;
mod linear;
mod no_alloc;
mod opaque;
mod regions;
pub mod actor;
mod unions;
pub mod upgrade;
pub use grades::{Use, UseInfo};
pub mod diag_json;
pub use diag_json::{report_to_agent_diagnostic, reports_to_json};
pub mod errors;
pub use errors::{Error, Result};

#[cfg(test)]
mod tests {
    #[macro_use]
    pub mod solve_test_utils;
    mod capillary;
    mod capillary_meta;
    mod capillary_persist;

    mod reduce_exprs;
    mod solve_alias_glyph;
    mod solve_atoms;
    mod solve_audit;
    mod solve_bitsyntax;
    mod solve_blood3;
    mod solve_contracts;
    mod solve_enums;
    mod solve_exprs;
    mod solve_functions;
    mod solve_generics;
    mod solve_grades;
    mod solve_pact_fx;
    mod solve_inferred;
    mod solve_linear;
    mod solve_no_alloc;
    mod solve_match;
    mod solve_modules;
    mod solve_options;
    mod solve_packages;
    mod solve_file_uses;
    mod solve_pacts;
    mod solve_regions;
    mod solve_results;
    mod solve_structs;
    mod solve_unions;
    mod solve_variables;
    mod solve_vera;
    mod solve_cinch5;
    mod solve_depend;
    mod solve_gleam4;
    mod solve_zip_check;
}

mod subscripts;
