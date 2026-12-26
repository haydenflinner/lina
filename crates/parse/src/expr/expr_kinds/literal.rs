use crate::{Expr, ExprKind, FieldKey, IntoExpr, expr::Ident, lex::TokKind};
use itertools::Itertools;

/// Representation of a literal in mimas, aka a constant compile-time value.
#[derive(Debug, PartialEq, Clone)]
pub enum Literal {
    /// true
    True,
    /// false
    False,
    /// null
    Null,
    /// unit as value
    Unit,
    /// A string literal
    String(String),
    /// Int
    Int(i64),
    Float(f64),
    /// A hex-format number
    Hex(String),
    /// An array literal ([0, 1, 2])
    Array(Vec<Expr>),
    /// A struct literal (Foo { a: 0 })
    Struct(StructLiteral),
    /// A bare-brace literal (`{ a: 0, b: 1 }`) typed by where it goes: the struct a
    /// slot expects, else a dict. r[impl lina.record.literal]
    Record(Vec<DictField>),
    /// A tuple literal ((0, 1))
    Tuple(Vec<Expr>),
}

pub type DictField = (Ident, Expr);

#[derive(Debug, PartialEq, Clone)]
pub struct StructLiteral {
    pub name: Expr,
    pub fields: Vec<(FieldKey, Expr)>,
    /// `Foo { x = 1, ..base }` -- every field not listed is read from `base`, a
    /// value of the same struct type.
    pub base: Option<Expr>,
}

impl From<Literal> for ExprKind {
    fn from(literal: Literal) -> Self {
        Self::Literal(literal)
    }
}
impl IntoExpr for Literal {}

#[mutants::skip]
impl std::fmt::Display for Literal {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Literal::True => f.pad("true"),
            Literal::False => f.pad("false"),
            Literal::Null => f.pad("null"),
            Literal::Unit => f.pad("()"),
            Literal::String(s) => f.pad(&format!("\"{}\"", s)),
            Literal::Int(r) => f.pad(&r.to_string()),
            Literal::Float(r) => f.pad(&format!("{r}")),
            Literal::Hex(h) => f.pad(&h.to_string()),
            Literal::Array(members) => f.pad(&format!(
                "[{}]",
                members.iter().map(|member| member.to_string()).join(", ")
            )),
            Literal::Record(fields) => f.pad(&format!(
                "{{ {} }}",
                fields
                    .iter()
                    .map(|(Ident { lexeme, .. }, symbol)| if lexeme.chars().all(|c| c.is_alphanumeric() || c == '_') {
                        format!("{lexeme}: {symbol}")
                    } else {
                        format!("{lexeme:?}: {symbol}")
                    })
                    .join(", ")
            )),
            Literal::Struct(StructLiteral { name, fields, base }) => f.pad(&format!(
                "{name} {{ {}{} }}",
                fields
                    .iter()
                    .map(|(name, value)| format!("{name} = {value}"))
                    .join(", "),
                base.as_ref()
                    .map_or(String::new(), |b| if fields.is_empty() {
                        format!("..{b}")
                    } else {
                        format!(", ..{b}")
                    })
            )),
            Literal::Tuple(exprs) => f.pad(&format!(
                "({})",
                exprs.iter().map(|v| v.to_string()).join(", ")
            )),
        }
    }
}

impl TryFrom<TokKind<'_>> for Literal {
    type Error = ();

    fn try_from(value: TokKind<'_>) -> Result<Self, Self::Error> {
        match value {
            TokKind::True => Ok(Literal::True),
            TokKind::False => Ok(Literal::False),
            TokKind::Null => Ok(Literal::Null),
            TokKind::String(s) => Ok(Literal::String(crate::lex::unescape_str(s, &['"']))),
            TokKind::Int(n) => Ok(Literal::Int(n)),
            TokKind::Float(n) => Ok(Literal::Float(n)),
            // a quantity is a float in the coherent base unit; its dimension rides in the ast
            TokKind::Quantity(n, unit) => shared::units::parse(unit)
                .map(|(dim, scale)| {
                    // an integer unit (`index`, `row`, `col`, a `unit node: int;`)
                    // makes a whole literal an `int` -- `3row` indexes, so
                    // `xs[3index]` typechecks; `3.5index` stays a float, and indexing
                    // by it is a type error like any other float key
                    // r[impl lina.unit.integer]
                    if dim.is_integer() && (n * scale).fract() == 0.0 {
                        Literal::Int((n * scale) as i64)
                    } else {
                        Literal::Float(n * scale)
                    }
                })
                .ok_or(()),
            // r[impl lina.int.range]
            TokKind::Hex(n) => Ok(Literal::Hex(if n.contains('_') {
                n.replace('_', "")
            } else {
                n.to_string()
            })),
            _ => Err(()),
        }
    }
}
