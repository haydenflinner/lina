use super::*;
use crate::{NodeId, expr::*, item::Item};
use shared::{Located, Location};
use std::sync::Arc;

/// Declares all the various needed pieces of the ExprKinds.
macro_rules! declare_stmt_kinds {
    (#[doc = $doc:expr]$name:ident { $($tok:ident), * $(,)? }) => {
        #[derive(Debug, PartialEq, Clone)]
        pub enum $name {
            $(
                $tok($tok),
            )*
        }

        impl IntoStmt for $name {}

        #[mutants::skip]
        impl std::fmt::Display for $name {
            fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                 match self {
                    $($name::$tok(v) => std::fmt::Display::fmt(v, f),)*
                }
            }
        }
    };
}

declare_stmt_kinds!(
    /// if you delete this comment you get an error ;)
    StmtKind {
        Let,
        Module,
        Assignment,
        Expr,
        Item,
        Unit,
        Needs
    }
);

/// A wrapper around a Stmt, containing additional information discovered while parsing.
#[derive(Debug, Clone)]
pub struct Stmt {
    // Filtering and lowering the standard library clone statements. Share
    // their subtrees until a parser pass edits one of the copies.
    kind: Arc<StmtKind>,
    #[allow(unused)]
    id: NodeId,
    location: Location,
}
impl Stmt {
    /// Creates a new stmt.
    pub fn new(kind: StmtKind, id: NodeId, location: Location) -> Self {
        Self {
            kind: Arc::new(kind),
            id,
            location,
        }
    }

    /// Returns a reference to the inner StmtKind.
    pub fn kind(&self) -> &StmtKind {
        self.kind.as_ref()
    }

    pub(crate) fn kind_mut(&mut self) -> &mut StmtKind {
        Arc::make_mut(&mut self.kind)
    }

    /// Get the stmt's id.
    #[allow(unused)]
    pub fn id(&self) -> NodeId {
        self.id
    }
}

impl Located for Stmt {
    fn location(&self) -> Location {
        self.location
    }
}

#[mutants::skip]
impl std::fmt::Display for Stmt {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        std::fmt::Display::fmt(self.kind(), f)
    }
}

/// Derives two methods to convert the T into a [Stmt], supporting both a standard
/// `into_stmt` method, and a `into_stmt_lazy` for tests.
pub trait IntoStmt: Sized + Into<StmtKind> {
    /// Converts self into a statement with a default span. Used in tests, where all spans are
    /// expected to be 0, 0.
    fn into_stmt(self) -> Stmt
    where
        Self: Sized,
    {
        Stmt {
            id: NodeId::default(),
            kind: Arc::new(self.into()),
            location: Location::default(),
        }
    }
}

impl PartialEq<Stmt> for Stmt {
    fn eq(&self, other: &Stmt) -> bool {
        self.kind == other.kind
    }
}

#[test]
fn cloned_statements_share_until_edited() {
    let original = Module::new(crate::Ident::synthetic("before")).into_stmt();
    let mut edited = original.clone();
    assert!(Arc::ptr_eq(&original.kind, &edited.kind));
    let StmtKind::Module(module) = edited.kind_mut() else {
        unreachable!()
    };
    module.name.lexeme = "after".into();
    assert_eq!(original.to_string(), "module before;");
    assert_eq!(edited.to_string(), "module after;");
    assert_eq!(original.id(), edited.id());
}
