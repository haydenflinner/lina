use itertools::Itertools;

use crate::{
    Expr, Ident,
    components::{Annotation, TypeParam},
    item::{IntoItem, ItemKind},
};

/// `type Vehicle = Car | Truck | Bike;` -- a second name for a type, declared at
/// the top level. Visibility lives on the wrapping [Item]
/// (r[impl lina.union.alias] r[impl lina.union.alias.generic]).
/// Optional `where` refinement predicates constrain the aliased type using `it`
/// (r[impl lina.blood3.refinements]).
#[derive(Debug, PartialEq, Clone)]
pub struct TypeAlias {
    pub name: Ident,
    pub type_params: Vec<TypeParam>,
    pub annotation: Annotation,
    pub wheres: Vec<Expr>,
}

impl From<TypeAlias> for ItemKind {
    fn from(alias: TypeAlias) -> Self {
        Self::TypeAlias(alias)
    }
}
impl IntoItem for TypeAlias {}

#[mutants::skip]
impl std::fmt::Display for TypeAlias {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let params = if self.type_params.is_empty() {
            String::new()
        } else {
            format!("<{}>", self.type_params.iter().join(", "))
        };
        let where_str = if self.wheres.is_empty() {
            String::new()
        } else {
            format!(" where {}", self.wheres.iter().join(", "))
        };
        f.pad(&format!(
            "type {}{params} = {}{where_str};",
            self.name, self.annotation
        ))
    }
}
