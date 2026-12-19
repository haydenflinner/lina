//! Proof metadata for statically eliminated runtime checks.
//!
//! Unproved operations remain [`CheckedOp::Checked`] and keep their exact
//! existing trap semantics across every backend.
// r[impl lina.blood3.octagon]

use crate::Location;

/// Whether a potentially-trapping operation (bounds, integer overflow, or
/// div/mod-by-zero) still requires a runtime trap check.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Default)]
pub enum CheckedOp {
    /// No proof discharged this check; emit the normal runtime trap check.
    #[default]
    Checked,
    /// Octagon / difference-logic analysis proved the check cannot trap.
    Proved,
}

impl CheckedOp {
    pub const fn is_proved(self) -> bool {
        matches!(self, Self::Proved)
    }
}

/// Which runtime fault a proved-away check eliminated.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum TrapKind {
    Bounds,
    Overflow,
    DivByZero,
    ModByZero,
}

impl TrapKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bounds => "bounds",
            Self::Overflow => "overflow",
            Self::DivByZero => "div_by_zero",
            Self::ModByZero => "mod_by_zero",
        }
    }
}

/// Compact source-span record for one eliminated runtime trap check.
/// Surfaced to `lina check --json`, `meta` queries, and lazy Memex code-card gutters.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub struct ProvedTrap {
    pub span: Location,
    pub kind: TrapKind,
    pub reason: String,
}
