//! Metadata for Blood #4 `grade = 1` linear resource declarations and moves.
//!
//! `linear struct` and `linear enum` lower through the existing item attribute
//! channel (`@linear`, mirroring `value struct` -> `@value`) so `Struct` and
//! `Enum` AST shapes stay stable across downstream passes and backends.
//! Explicit `move expr` and `match move scrutinee { ... }` sites are recorded
//! by `NodeId` on [`crate::Ast`] so expression shapes stay unchanged as well.

use std::collections::HashSet;

use crate::{Attribute, NodeId};

/// Item attribute synthesized for `linear struct` and `linear enum`.
// r[impl lina.blood4.linear-types]
pub const LINEAR_ATTR: &str = "linear";

/// Returns true when an item carries the `linear` modifier (`linear struct`,
/// `linear enum`, `struct S @linear`, or `enum E @linear`).
// r[impl lina.blood4.linear-types]
pub fn has_linear_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| a.name.lexeme == LINEAR_ATTR)
}

/// Side table of explicit `move` and `match move` markers recorded during parsing.
// r[impl lina.blood4.consumption]
#[derive(Debug, Clone, Default)]
pub struct LinearMeta {
    /// Operand node IDs written as explicit `move expr`.
    move_exprs: HashSet<NodeId>,
    /// `Match` expression node IDs written as `match move expr { ... }`.
    match_moves: HashSet<NodeId>,
}

impl LinearMeta {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert_move(&mut self, id: NodeId) {
        self.move_exprs.insert(id);
    }

    pub fn is_move(&self, id: NodeId) -> bool {
        self.move_exprs.contains(&id)
    }

    pub fn move_exprs(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.move_exprs.iter().copied()
    }

    pub fn insert_match_move(&mut self, id: NodeId) {
        self.match_moves.insert(id);
    }

    pub fn is_match_move(&self, id: NodeId) -> bool {
        self.match_moves.contains(&id)
    }

    pub fn match_moves(&self) -> impl Iterator<Item = NodeId> + '_ {
        self.match_moves.iter().copied()
    }

    pub fn extend(&mut self, other: Self) {
        self.move_exprs.extend(other.move_exprs);
        self.match_moves.extend(other.match_moves);
    }
}
