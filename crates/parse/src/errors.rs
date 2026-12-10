// parse-time diagnostics, miette-derived. each kind carries its own `NamedSource` (cloned
// from the parser's per-file source) and a `SourceSpan` (translated from a `Location` at the
// throw site).
//
// the one chompy holdover is [`LexError`] -- a thin bridge wrapping chompy's `DiagBox`
// (still produced by the lex-helper trait the lexer impls). goes away when the lexer is
// rewritten off chompy.

use std::sync::Arc;

use miette::{Diagnostic, NamedSource, SourceSpan};
use thiserror::Error;

pub use shared::{Error, Result};

/// Bridge for chompy lex helper errors. The wrapped `DiagBox` carries the chompy-side
/// label/location info; we render its debug form as the diagnostic title. Goes away when
/// the lexer is rewritten off `chompy::lex::Lex`.
#[derive(Error, Debug, Diagnostic)]
#[error("{}", self.format())]
pub struct LexError {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    pub diag: chompy::diagnostics::DiagBox,
    #[label("here")]
    pub at: SourceSpan,
}

impl LexError {
    fn format(&self) -> String {
        format!("{:?}", self.diag)
    }
}

#[derive(Error, Debug, Diagnostic)]
#[error("unterminated f-string expression")]
pub struct UnterminatedFStringExpr {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this `{{` in an f-string was never closed with a `}}`")]
    pub at: SourceSpan,
}

/// Catch-all for syntax habits from other languages (`and`, `elif`, `as`, ...) -- caught
/// where a `;` was expected so the error teaches the mimas spelling instead of pointing at
/// a confusing semicolon.
#[derive(Error, Debug, Diagnostic)]
#[error("{msg}")]
pub struct Misdirection {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub msg: String,
    pub label: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("missing semicolon")]
pub struct MissingSemiColon {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this statement needs to end with a `;`")]
    pub at: SourceSpan,
}

/// Something the grammar needs next (an expression, a pattern, ...) isn't there.
#[derive(Error, Debug, Diagnostic)]
#[error("expected {what}")]
pub struct Expected {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected {what} here")]
    pub at: SourceSpan,
    pub what: &'static str,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`?`/`!` can't constrain a single pact in a `+` bound")]
#[diagnostic(help("parenthesize the whole bound to apply it to every pact, e.g. `(Foo + Bar)?`"))]
pub struct PactBoundConstraint {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this binds one pact, not the whole bound")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("only pacts can be joined with `+`")]
pub struct NonPactInBound {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this `+` may only join pact names")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("parentheses around a single type do nothing")]
#[diagnostic(help("for a one-element tuple, add a trailing comma: `(T,)`"))]
pub struct SingleTypeParens {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("these parentheses are unnecessary")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("doubled option")]
pub struct DoubledOption {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("options auto-flatten, so `T??` is just `T?` -- write that instead")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("nesting too deep")]
pub struct NestingTooDeep {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this is nested too deeply to parse")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unexpected token")]
pub struct UnexpectedToken {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{tok} is not valid in this position")]
    pub at: SourceSpan,
    pub tok: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid assignment target")]
pub struct InvalidAssignmentTarget {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this expression cannot be assigned a value")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("cannot glob-import all modules")]
pub struct UseAllModules {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot glob-import all modules")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid dot access")]
pub struct InvalidDotAccess {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("only identifiers or integers can be used with dot access")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{unit}` is not a unit")]
#[diagnostic(help("`v.in(u)` lifts a number into a unit: `v.in(px)`, `v.in(px↕)`, `v.in(s)`"))]
pub struct UnknownUnit {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no unit is spelled this way")]
    pub at: SourceSpan,
    pub unit: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("named argument before positional")]
pub struct NamedBeforePositional {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("positional arguments must be provided prior to specifying titled parameters")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid impl item")]
pub struct InvalidImplItem {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("impl blocks can only declare constants and functions")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid pact item")]
pub struct InvalidPactItem {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("pacts can only declare constants and functions")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("missing function body")]
pub struct MissingFunctionBody {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("functions without bodies are not valid here")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("already in module")]
pub struct AlreadyInsideModule {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot declare a second module within the same file")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("expected token")]
pub struct ExpectedToken {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected `{expected}` here")]
    pub at: SourceSpan,
    pub expected: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unexpected end of input")]
pub struct UnexpectedEnd {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("input ended here")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid pub marker")]
pub struct InvalidPubMarker {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("all members of pacts inherit the visibility of their pact by default")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("annotation required")]
pub struct PactConstAnnotationRequired {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("pacts must annotate the type of their const declarations")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("default parameter value not allowed in pact signature")]
pub struct PactSigDefaultParam {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("pact method signatures cannot give parameters default values")]
    pub at: SourceSpan,
}

/// `B { ..b, up = false }`: the `..base` spread closes a struct literal.
#[derive(Error, Debug, Diagnostic)]
#[error("`..base` comes last in a struct literal")]
#[diagnostic(help("move it after the fields: `B {{ up = false, ..b }}`"))]
pub struct StructBaseNotLast {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this spread")]
    pub at: SourceSpan,
}

/// `let 0..3 = x`: a range pattern stands only in a match arm.
#[derive(Error, Debug, Diagnostic)]
#[error("a range pattern only stands in a `match` arm")]
#[diagnostic(help("compare instead: `if lo <= x && x < hi`"))]
pub struct RangePatternPlace {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this range")]
    pub at: SourceSpan,
}

/// `0..3 | 7..9 =>`: each range binds its own name, which `|` cannot join.
#[derive(Error, Debug, Diagnostic)]
#[error("a range pattern cannot be one side of `|`")]
#[diagnostic(help("write one arm per range"))]
pub struct RangePatternInOr {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this pattern")]
    pub at: SourceSpan,
}

/// `impl Box<T> { … }`: an `impl` names its type bare; the struct's own
/// parameters are in scope in the body (combo item C18a).
#[derive(Error, Debug, Diagnostic)]
#[error("an `impl` names its type without parameters")]
#[diagnostic(help("write `impl {name}`: the parameters come from the struct, and they (`{params}`) are in scope in the body"))]
pub struct ImplTypeParams {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("drop this `<...>`")]
    pub at: SourceSpan,
    pub name: String,
    pub params: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("type parameters are not allowed here")]
#[diagnostic(help("only `fn`, `struct`, `enum`, and `impl` items declare type parameters"))]
pub struct GenericsNotAllowed {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("unexpected `<...>`")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unknown attribute")]
#[diagnostic(help(
    "language attributes include `#[test]`, `#[tests]`, `#[consumes(…)]` and `#[must_use]`. Any other name is a mark on a function, and it needs a `fns!(name)` in the program that reads it"
))]
pub struct UnknownAttribute {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` is not a known attribute")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`#[{name}]` takes no arguments")]
#[diagnostic(help("write `#[{name}]`. Only a mark, an attribute `fns!` reads, carries arguments"))]
pub struct AttributeTakesNoArguments {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the language reads `#[{name}]` itself")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("duplicate attribute")]
pub struct DuplicateAttribute {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`#[{name}]` was already specified")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`#[{name}]` is only valid on functions")]
pub struct AttributeNotOnFunction {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this attribute cannot go on this item")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`#[test]` functions cannot take parameters")]
pub struct TestTakesParameters {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("a test is called with no arguments")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`#[test]` cannot annotate a method")]
pub struct TestOnMethod {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("tests must be free functions")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`assert!` takes exactly one expression")]
#[diagnostic(help("write `assert!(add(1, 2) == 3)`"))]
pub struct AssertArity {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`assert!` is not a call -- it wraps a single expression")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`#[tests]` annotates a list of expressions")]
#[diagnostic(help(
    "write `#[tests] [ add(1, 2) == 3, add(0, 0) == 0 ]`, or mark a function `#[test]`"
))]
pub struct TestsNeedsList {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected `[` here")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`#[tests]` list cannot be empty")]
pub struct TestsEmpty {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("add at least one expression")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`#[tests]` cannot be `pub`")]
pub struct TestsNotPublic {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("test lists are not part of a module's public API")]
    pub at: SourceSpan,
}
