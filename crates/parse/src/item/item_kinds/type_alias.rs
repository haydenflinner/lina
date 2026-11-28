use itertools::Itertools;

use crate::{
    Ident,
    components::{Annotation, TypeParam},
    item::{IntoItem, ItemKind},
};

/// `type Vehicle = Car | Truck | Bike;` -- a second name for a type, declared at
/// the top level. Visibility lives on the wrapping [Item]
/// (r[impl mimas.union.alias] r[impl mimas.union.alias.generic]).
#[derive(Debug, PartialEq, Clone)]
pub struct TypeAlias {
    pub name: Ident,
    pub type_params: Vec<TypeParam>,
    pub annotation: Annotation,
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
        f.pad(&format!("type {}{params} = {};", self.name, self.annotation))
    }
}
