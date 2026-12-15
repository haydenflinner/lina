use itertools::Itertools;

use crate::{
    Expr,
    components::{Annotation, Binding, TypeParam},
    expr::Ident,
    item::{IntoItem, ItemKind},
};

/// Which dispatch role a `fn`-shaped item plays: an ordinary `fn`, a `multi
/// fn` generic (whose own body is the dispatch fallback), or a `method` arm
/// of one (its parameter annotations are the dispatch keys). The ordinary
/// `fn` is the default -- multis are opt-in.
#[derive(Debug, PartialEq, Clone, Copy, Default)]
pub enum FnRole {
    #[default]
    Fn,
    Multi,
    Method,
}

/// Representation of function declaration in mimas. Visibility lives on the wrapping [Item].
#[derive(Debug, PartialEq, Clone)]
pub struct Function {
    /// The name, if any, of this function. Anonymous functions do not have names.
    pub name: Ident,
    /// Dispatch role: ordinary `fn`, `multi fn` generic, or `method` arm.
    pub role: FnRole,
    /// The declared type parameters, `<T, U>` after the name. Empty for non-generic fns.
    pub type_params: Vec<TypeParam>,
    /// The parameters of this function.
    pub parameters: Vec<Binding>,
    /// `where` predicates between the signature and the body, each checked against the
    /// bound arguments at call sites when provable and again when the call runs.
    /// `fn f(xs: [int]) where xs.len() > 2 { ... }` holds two here for `a, b` written
    /// comma-separated.
    pub wheres: Vec<Expr>,
    /// `ensures` postcondition predicates between the signature and the body, each
    /// binding `result` to the function's return value (inspired by Vera,
    /// Alasdair Allan, https://veralang.dev/). Discharged statically where
    /// decidable, checked with `Arbitrary` counterexamples when generatable, and
    /// enforced by a runtime trap fallback otherwise.
    // r[impl lina.contract.ensures]
    pub ensures: Vec<Expr>,
    /// The body of the function declaration.
    pub body: Expr,
    /// The type bound for the return.
    pub return_type: Option<Annotation>,
}
impl Function {
    /// A closed arithmetic body has no calls, captures, stores, indexed
    /// reads or contracts. Keep partial integer operations out of a lane.
    pub fn lane_arithmetic(&self) -> bool {
        use crate::{EvaluationOp as Op, ExprKind as E, Literal as L};
        fn pure(f: &Function, e: &Expr) -> bool {
            match e.kind() {
                E::Block(b) => b.body.is_empty() && b.yielded_expr.as_ref().is_some_and(|e| pure(f,e)),
                E::Grouping(g) => pure(f, &g.inner),
                E::Ident(i) => f.parameters.iter().any(|p| p.left.as_ident().is_some_and(|a| a.lexeme == i.lexeme)),
                E::Literal(L::Int(_) | L::Float(_)) => true,
                E::Evaluation(v) => matches!(v.op, Op::Plus | Op::Minus | Op::Multiply | Op::Divide)
                    && pure(f,&v.left) && pure(f,&v.right),
                _ => false,
            }
        }
        self.role == FnRole::Fn && self.wheres.is_empty() && self.ensures.is_empty()
            && matches!(self.parameters.len(), 1 | 2) && pure(self, &self.body)
    }

    /// Creates a new function declaration.
    #[cfg(test)]
    pub(crate) fn new(
        name: Ident,
        // todo, dont think this should be binding, or at least, this shouldnt contain a pat
        parameters: Vec<Binding>,
        return_type: Option<Annotation>,
        body: Expr,
    ) -> Self {
        Self {
            name,
            role: FnRole::Fn,
            type_params: vec![],
            parameters,
            wheres: vec![],
            ensures: vec![],
            body,
            return_type,
        }
    }

    pub fn is_method(&self) -> bool {
        self.parameters
            .first()
            .and_then(|b| b.left.as_ident())
            .is_some_and(|i| i.is_receiver())
    }
}
impl From<Function> for ItemKind {
    fn from(function: Function) -> Self {
        Self::Function(function)
    }
}
impl IntoItem for Function {}

#[mutants::skip]
impl std::fmt::Display for Function {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let generics = if self.type_params.is_empty() {
            String::new()
        } else {
            format!("<{}>", self.type_params.iter().join(", "))
        };
        let param_str = self.parameters.iter().join(", ");
        let ret_str = self
            .return_type
            .as_ref()
            .map_or(String::new(), |ret| format!(" -> {ret}"));
        let where_str = if self.wheres.is_empty() {
            String::new()
        } else {
            format!(" where {}", self.wheres.iter().join(", "))
        };
        let ensures_str = if self.ensures.is_empty() {
            String::new()
        } else {
            format!(" ensures {}", self.ensures.iter().join(", "))
        };
        let keyword = match self.role {
            FnRole::Fn => "fn",
            FnRole::Multi => "multi fn",
            FnRole::Method => "method",
        };
        f.pad(&format!(
            "{keyword} {}{generics}({param_str}){ret_str}{where_str}{ensures_str} {}",
            self.name, self.body
        ))
    }
}

/// One of the inbuilt functions mimas's runtime supports.
#[derive(Debug, PartialEq, Clone)]
pub enum FfiFn {
    Print,
    Stringify,
}

impl TryFrom<String> for FfiFn {
    type Error = ();

    fn try_from(value: String) -> Result<Self, Self::Error> {
        match value.as_str() {
            "print" => Ok(FfiFn::Print),
            "stringify" => Ok(FfiFn::Stringify),
            _ => Err(()),
        }
    }
}
