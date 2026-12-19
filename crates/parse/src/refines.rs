// r[impl lina.refines.law]
//! Refinement equivalence declarations (`@refines(ref_fn)` and `law refines(fast_fn, ref_fn)`).
//!
//! Declares that `fast_fn` refines `ref_fn`: both functions must share the same
//! parameter and return types, and differential checks verify their outputs
//! agree across deterministic inputs and available execution backends.

use crate::{Ident, IntoItem, ItemKind, Parser, Stmt, StmtKind, lex::TokKind};
use shared::Location;

/// A top-level `law refines(fast_fn, ref_fn)` declaration.
#[derive(Debug, PartialEq, Clone)]
pub struct Refines {
    pub fast_fn: Ident,
    pub ref_fn: Ident,
    pub location: Location,
}

impl From<Refines> for ItemKind {
    fn from(refines: Refines) -> Self {
        Self::Refines(refines)
    }
}

impl IntoItem for Refines {}

#[mutants::skip]
impl std::fmt::Display for Refines {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "law refines({}, {})", self.fast_fn, self.ref_fn)
    }
}

/// Unified refinement specification extracted from either a trailing
/// `@refines(ref_fn)` attribute or a top-level `law refines(fast_fn, ref_fn)`.
#[derive(Debug, PartialEq, Eq, Clone)]
pub struct RefinesSpec {
    pub fast_fn: String,
    pub ref_fn: String,
    pub via_law: bool,
    pub location: Location,
}

/// Collect all `@refines(...)` and `law refines(...)` specs from a statement list.
pub fn collect_refines<S: std::borrow::Borrow<Stmt>>(stmts: &[S]) -> Vec<RefinesSpec> {
    let mut specs = Vec::new();
    for stmt in stmts {
        let StmtKind::Item(item) = stmt.borrow().kind() else {
            continue;
        };
        match item.kind() {
            ItemKind::Function(f) => {
                for attr in item.attrs() {
                    if attr.name.lexeme == "refines" && attr.args.len() == 1 {
                        specs.push(RefinesSpec {
                            fast_fn: f.name.lexeme.clone(),
                            ref_fn: attr.args[0].clone(),
                            via_law: false,
                            location: attr.name.location,
                        });
                    }
                }
            }
            ItemKind::Refines(r) => {
                specs.push(RefinesSpec {
                    fast_fn: r.fast_fn.lexeme.clone(),
                    ref_fn: r.ref_fn.lexeme.clone(),
                    via_law: true,
                    location: r.location,
                });
            }
            _ => {}
        }
    }
    specs
}

impl<'s> Parser<'s> {
    /// Contextual lookahead for `law refines(fast_fn, ref_fn)`.
    pub(crate) fn refines_intro(&self) -> bool {
        self.at(TokKind::Ident("law"))
            && self.nth(1) == TokKind::Ident("refines")
            && self.nth(2) == TokKind::LeftParenthesis
    }

    /// Parse a top-level `law refines(fast_fn, ref_fn)` declaration.
    pub(crate) fn refines_decl(&mut self) -> Refines {
        let start = self.next_start();
        self.expect(TokKind::Ident("law"));
        self.expect(TokKind::Ident("refines"));
        self.expect(TokKind::LeftParenthesis);
        let fast_fn = self.require_ident();
        self.expect(TokKind::Comma);
        let ref_fn = self.require_ident();
        self.eat(TokKind::Comma);
        self.expect(TokKind::RightParenthesis);
        Refines {
            fast_fn,
            ref_fn,
            location: self.location(start),
        }
    }
}
