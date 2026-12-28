//! Static `@no_alloc` attribute metadata for zero-GC-allocation functions and methods.
//!
//! Functions and methods annotated with `@no_alloc` are statically verified by
//! `solve::no_alloc` to perform zero GC heap allocations (permitting scalars,
//! unboxed `value struct`s, `inout` mutations on pre-allocated buffers, and
//! `@no_alloc`-verified callees and stdlib natives).

use crate::Attribute;
use shared::Location;

/// Trailing attribute name marking a zero-allocation function or method.
pub const NO_ALLOC_ATTR: &str = "no_alloc";

/// Returns true when `name` is the built-in `@no_alloc` function attribute.
pub fn is_no_alloc_attr(name: &str) -> bool {
    name == NO_ALLOC_ATTR
}

/// Returns true when an item carries `@no_alloc`.
pub fn has_no_alloc_attr(attrs: &[Attribute]) -> bool {
    attrs.iter().any(|a| is_no_alloc_attr(&a.name.lexeme))
}

/// Validation failure for a malformed `@no_alloc` attribute on a function item.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NoAllocAttrError {
    pub at: Location,
    pub msg: &'static str,
    pub label: &'static str,
}

/// Validate `@no_alloc` attributes on a function/method item.
/// Returns `Ok(true)` if the item is marked `@no_alloc`, `Ok(false)` if not,
/// or `Err` when `@no_alloc` is duplicated or supplied with arguments.
pub fn validate_no_alloc_attrs(attrs: &[Attribute]) -> Result<bool, NoAllocAttrError> {
    let mut seen = false;
    for attr in attrs {
        if !is_no_alloc_attr(&attr.name.lexeme) {
            continue;
        }
        if seen {
            return Err(NoAllocAttrError {
                at: attr.name.location,
                msg: "duplicate `@no_alloc` attribute",
                label: "remove the duplicate `@no_alloc`",
            });
        }
        if !attr.args.is_empty() {
            return Err(NoAllocAttrError {
                at: attr.name.location,
                msg: "`@no_alloc` takes no arguments",
                label: "write `@no_alloc` with no argument list",
            });
        }
        seen = true;
    }
    Ok(seen)
}
