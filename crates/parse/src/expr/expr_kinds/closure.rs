use itertools::Itertools;

use crate::{
    Expr, ExprKind, IntoExpr,
    components::{Annotation, Binding},
};

/// Representation of Closure declaration in mimas.
#[derive(Debug, PartialEq, Clone)]
pub struct Closure {
    /// The parameters of this Closure.
    pub parameters: Vec<Binding>,
    /// The body of the Closure declaration.
    pub body: Expr,
    /// The return annotation, if any.
    pub return_type: Option<Annotation>,
}
impl Closure {
    /// Creates a new Closure declaration.
    #[cfg(test)]
    pub(crate) fn new(parameters: Vec<Binding>, body: Expr) -> Self {
        Self {
            parameters,
            body,
            return_type: None,
        }
    }
}
impl From<Closure> for ExprKind {
    fn from(closure: Closure) -> Self {
        Self::Closure(closure)
    }
}
impl IntoExpr for Closure {}

#[mutants::skip]
impl std::fmt::Display for Closure {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // In a closure's own `|…|` spelling a bare union would close the
        // parameter list early, so its group parentheses are significant.
        fn ann(annotation: &Annotation) -> String {
            match annotation {
                Annotation::Union(_) | Annotation::Difference(..) => format!("({annotation})"),
                _ => annotation.to_string(),
            }
        }
        let param_str = self
            .parameters
            .iter()
            .map(|binding| {
                let left = binding.left.to_string();
                match (&binding.right, &binding.annotation) {
                    (None, None) => left,
                    (None, Some(annotation)) => format!("{left}: {}", ann(annotation)),
                    (Some(right), None) => format!("{left} = {right}"),
                    (Some(right), Some(annotation)) => {
                        format!("{left}: {} = {right}", ann(annotation))
                    }
                }
            })
            .join(", ");
        let ret = self
            .return_type
            .as_ref()
            .map(|ret| format!(" -> {}", ann(ret)))
            .unwrap_or_default();
        f.pad(&format!("|{param_str}|{ret} {}", self.body))
    }
}
