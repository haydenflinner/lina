pub mod codec;
pub mod dec;
pub mod diag;
mod fx;
pub mod grade;
mod id;
mod interner;
mod literal;
mod location;
mod num;
mod plain_path;
pub mod proof;
pub mod quote;
pub mod schema;
pub mod trace;
mod ty;
pub mod units;
pub mod weights;
pub mod zc;

pub use diag::*;
pub use fx::*;
pub use grade::{GradeCount, UsageGrade};
pub use id::*;
pub use interner::*;
pub use literal::*;
pub use location::*;
pub use num::*;
pub use proof::{CheckedOp, ProvedTrap, TrapKind};
pub use ty::*;

pub type Error = miette::Report;
pub type Result<T> = std::result::Result<T, Error>;

id!(pub AdtId);
id!(pub BodyId);
pub use plain_path::plain_path;
