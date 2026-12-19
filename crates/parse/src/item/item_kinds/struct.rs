use crate::{
    components::{Annotation, TypeParam},
    expr::Ident,
    item::{IntoItem, ItemKind},
};

use itertools::Itertools;
use shared::Location;

/// Representation of a struct declaration in mimas. Visibility lives on the wrapping [Item];
/// field-level visibility is on `StructField`.
#[derive(Debug, PartialEq, Clone)]
pub struct Struct {
    pub name: Ident,
    /// The declared type parameters, `<A, B>` after the name. Empty for non-generic structs.
    pub type_params: Vec<TypeParam>,
    pub fields: Vec<StructField>,
}
impl Struct {
    #[cfg(test)]
    pub(crate) fn new(name: Ident, fields: Vec<StructField>) -> Self {
        Self {
            name,
            type_params: vec![],
            fields,
        }
    }
}

impl From<Struct> for ItemKind {
    fn from(s: Struct) -> Self {
        Self::Struct(s)
    }
}
impl IntoItem for Struct {}

/// Inert metadata for declaration reflection. No expression is executed.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FieldAttrs {
    pub pk: bool,
    pub auto: bool,
    pub unique: bool,
    pub index: bool,
    pub no_index: bool,
    pub finite: bool,
    pub precision: i64,
    pub scale: i64,
    pub tag: bool,
    pub struct_tag: bool,
    pub keys: Vec<(String, Vec<String>)>,
    pub pii: Vec<String>,
    pub secret: Vec<String>,
    pub len: i64,
    pub default: Option<FieldLiteral>,
    pub check: Option<(String, FieldLiteral)>,
    pub references: Option<(String, String)>,
    pub rename_from: String,
    pub on_delete: String,
    pub endian: String,
    pub bytes: i64,
    pub bits: i64,
    pub skip: i64,
    pub len_field: String,
    pub when: String,
    pub magic: Option<FieldLiteral>,
    /// Canonical text of any type-level `where` refinement predicate on this field,
    /// exposed to `fields!(T)` reflection so ORM / UI consumers can read bounds
    /// without reparsing the AST. r[impl lina.blood3.refinements]
    pub refinement: String,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FieldLiteral {
    Int(i64),
    Float(f64),
    Bool(bool),
    Text(String),
}

#[derive(Debug, Clone)]
pub struct StructField {
    pub attrs: FieldAttrs,
    pub name: FieldKey,
    pub location: Location,
    pub annotation: Annotation,
    pub public: bool,
    /// Type-level `where` refinement predicates on this field (`x: int where 0 <= it <= 255`).
    /// r[impl lina.blood3.refinements]
    pub wheres: Vec<crate::Expr>,
}

#[derive(Debug, Clone, PartialEq)]
pub enum FieldKey {
    Ident(Ident),
    Int(usize),
}

#[mutants::skip]
impl std::fmt::Display for FieldKey {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            FieldKey::Ident(ident) => f.pad(&ident.to_string()),
            FieldKey::Int(i) => f.pad(&i.to_string()),
        }
    }
}

#[mutants::skip]
impl std::fmt::Display for Struct {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let generics = if self.type_params.is_empty() {
            String::new()
        } else {
            format!("<{}>", self.type_params.iter().join(", "))
        };
        f.pad(&format!(
            "struct {}{generics} {{ {} }}",
            self.name,
            self.fields
                .iter()
                .map(
                    |StructField {
                         name, annotation, ..
                     }| format!("{name}: {annotation}")
                )
                .join(", ")
        ))
    }
}

impl PartialEq for StructField {
    fn eq(&self, other: &Self) -> bool {
        self.attrs == other.attrs
            && self.name == other.name
            && self.annotation == other.annotation
            && self.wheres == other.wheres
    }
}
