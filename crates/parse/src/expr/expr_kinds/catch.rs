use crate::{Expr, ExprKind, Ident, IntoExpr};

/// Lexical error recovery: `expr catch fallback`, `expr catch |e| handler`,
/// `try { ... } catch fallback`, and `try { ... } catch |e| handler`.
///
/// Always lowered inline in the enclosing function frame (zero closure
/// allocation), so `return`, `break`, `continue`, and `raise` inside `handler`
/// target the enclosing function or loop natively.
#[derive(Debug, PartialEq, Clone)]
pub struct Catch {
    /// True for `try { ... } catch ...`, where `?` and `raise` inside `body`
    /// jump straight to `handler` instead of returning from the enclosing fn.
    pub is_try: bool,
    pub body: Expr,
    /// Optional error binding from `catch |e| ...` (`None` for `catch fallback`
    /// and `catch |_| ...`).
    pub binding: Option<Ident>,
    /// Inline handler expression or block.
    pub handler: Expr,
}

impl Catch {
    pub(crate) fn new(is_try: bool, body: Expr, binding: Option<Ident>, handler: Expr) -> Self {
        Self {
            is_try,
            body,
            binding,
            handler,
        }
    }
}

impl From<Catch> for ExprKind {
    fn from(catch: Catch) -> Self {
        Self::Catch(catch)
    }
}
impl IntoExpr for Catch {}

#[mutants::skip]
impl std::fmt::Display for Catch {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let head = if self.is_try {
            format!("try {}", self.body)
        } else {
            format!("{}", self.body)
        };
        match &self.binding {
            Some(b) => f.pad(&format!("{head} catch |{b}| {}", self.handler)),
            None => f.pad(&format!("{head} catch {}", self.handler)),
        }
    }
}
