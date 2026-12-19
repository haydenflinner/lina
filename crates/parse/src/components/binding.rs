use crate::{Expr, components::*};
use shared::{Located, Location, Span};

#[derive(Debug, PartialEq, Clone)]
pub struct Binding {
    pub left: Pat,
    pub right: Option<Expr>,
    pub annotation: Option<Annotation>,
    /// `x?: T` — an optional parameter.
    pub optional: bool,
    /// `...xs: [T]` — a rest/variadic parameter.
    pub rest: bool,
    /// Type-level `where` refinement predicates on a parameter (`p: int where 1 <= it <= 65535`).
    /// r[impl lina.blood3.refinements]
    pub wheres: Vec<Expr>,
}
impl Binding {
    pub(crate) fn new(left: impl Into<Pat>) -> Self {
        Self {
            left: left.into(),
            right: None,
            annotation: None,
            optional: false,
            rest: false,
            wheres: vec![],
        }
    }

    #[cfg(test)]
    pub(crate) fn with_annotation(mut self, annotation: Annotation) -> Self {
        self.annotation = Some(annotation);
        self
    }

    #[cfg(test)]
    pub(crate) fn with_initilization(mut self, right: Expr) -> Self {
        self.right = Some(right);
        self
    }

    pub fn location(&self) -> Location {
        Location::new(
            self.left.file_id(),
            Span::new(
                self.left.span().start(),
                self.right
                    .as_ref()
                    .map_or_else(|| self.left.span().end(), |v| v.span().end()),
            ),
        )
    }
}

#[mutants::skip]
impl std::fmt::Display for Binding {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let prefix = if self.rest { "..." } else { "" };
        let opt = if self.optional { "?" } else { "" };
        let left = &self.left;
        let where_str = if self.wheres.is_empty() {
            String::new()
        } else {
            format!(" where {}", self.wheres.iter().map(|w| w.to_string()).collect::<Vec<_>>().join(", "))
        };
        match (&self.right, &self.annotation) {
            (None, None) => f.pad(&format!("{prefix}{left}{opt}{where_str}")),
            (Some(right), None) => f.pad(&format!("{prefix}{left}{opt}{where_str} = {right}")),
            (None, Some(annotation)) => f.pad(&format!("{prefix}{left}{opt}: {annotation}{where_str}")),
            (Some(right), Some(annotation)) => {
                f.pad(&format!("{prefix}{left}{opt}: {annotation}{where_str} = {right}"))
            }
        }
    }
}
