use crate::{Expr, ExprKind, IntoExpr, components::Annotation};

/// A type test: `v is Bike`, true when the value of `v` is a value of the type
/// (r[impl mimas.union.is]).
#[derive(Debug, PartialEq, Clone)]
pub struct Is {
    pub left: Expr,
    pub ty: Annotation,
}

impl Is {
    pub(crate) fn new(left: Expr, ty: Annotation) -> Self {
        Self { left, ty }
    }
}

impl From<Is> for ExprKind {
    fn from(v: Is) -> Self {
        Self::Is(v)
    }
}

impl IntoExpr for Is {}

#[mutants::skip]
impl std::fmt::Display for Is {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(&format!("{} is {}", self.left, self.ty))
    }
}
