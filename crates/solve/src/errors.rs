use itertools::Itertools;
use miette::{Diagnostic, NamedSource, SourceSpan};
use std::sync::Arc;
use thiserror::Error;

pub use shared::{Error, Result};

#[derive(Error, Debug, Diagnostic)]
#[error("bare `null` binding")]
#[diagnostic(help("annotate the type so it can hold more than null, e.g. `let x: int? = null`"))]
pub struct BareNullBinding {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`null` here can never be anything else, so this binding is useless")]
    pub at: SourceSpan,
}

/// `Foo<int>` where `Foo` was declared without type params (and the args aren't units, as in
/// `Interval<kW>`).
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` is not generic")]
#[diagnostic(help(
    "declare it with parameters, e.g. `struct {name}<T>` -- or drop the `<...>`; only unit names may go there"
))]
pub struct NotGeneric {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no type arguments allowed on `{name}`")]
    pub at: SourceSpan,
    pub name: String,
}

/// `Pair<int>` where `Pair` wants two type arguments.
#[derive(Error, Debug, Diagnostic)]
#[error("wrong number of type arguments")]
pub struct GenericArity {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` takes {expected} type argument(s) but {found} were supplied")]
    pub at: SourceSpan,
    pub name: String,
    pub expected: usize,
    pub found: usize,
}

#[derive(Error, Debug, Diagnostic)]
#[error("union types are not implemented yet")]
#[diagnostic(help("the parser knows this syntax; the checker and runtime land in a later commit"))]
pub struct UnionNotImplemented {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("not implemented here yet")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("union members `{left}` and `{right}` cannot be told apart at run time")]
#[diagnostic(help(
    "wrap one side in an enum variant, or give the payloads different runtime types"
))]
pub struct UnionOverlap {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("these members share a runtime tag")]
    pub at: SourceSpan,
    pub left: String,
    pub right: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("cannot assign to narrowed binding `{name}`")]
#[diagnostic(help(
    "the type test only proves the narrower type inside this branch; move the assignment outside it or rebind the value first"
))]
pub struct NarrowedAssignment {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this write would make the branch's narrowed type unsound")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("method `{method}` differs across the union: `{first}` and `{second}`")]
#[diagnostic(help("stage-1 union method calls need one signature across every member"))]
pub struct UnionMethodMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the common call is ambiguous here")]
    pub at: SourceSpan,
    pub method: String,
    pub first: String,
    pub second: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{member}` cannot be a union member")]
#[diagnostic(help("stage-1 union members must be closed, runtime-distinguishable types"))]
pub struct InvalidUnionMember {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("not a closed runtime type")]
    pub at: SourceSpan,
    pub member: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("recursive type alias `{name}` needs a type constructor around the recursion")]
#[diagnostic(help("write the recursion under a list, dict, option, tuple, or type argument"))]
pub struct RecursiveAlias {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("bare recursion here")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("type alias `{name}` expects {expected} type argument(s), found {found}")]
pub struct UnionArity {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("wrong number of type arguments")]
    pub at: SourceSpan,
    pub name: String,
    pub expected: usize,
    pub found: usize,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{right}` is not a member of `{left}`")]
#[diagnostic(help("a difference type can only remove members of the left side"))]
pub struct DifferenceNotMember {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("not present on the left")]
    pub at: SourceSpan,
    pub left: String,
    pub right: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("this difference type removes every member")]
#[diagnostic(help("leave at least one member, or use a different type"))]
pub struct EmptyDifference {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("empty result")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("mismatched types")]
pub struct TypeMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected {expected} but found {found}")]
    pub at: SourceSpan,
    pub expected: String,
    pub found: String,
}

/// a `()`-expected block whose last line yields a value: the fix is a
/// `;` on that line, so the span lands there, not on the whole block.
#[derive(Error, Debug, Diagnostic)]
#[error("the block ends in a value, not `()`")]
#[diagnostic(help("end it with `;` to drop the value"))]
pub struct ExpectedUnitValue {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this line yields {ty}")]
    pub at: SourceSpan,
    pub ty: String,
}

/// `.member` on a `T?` — the member belongs to the value inside, which
/// the writer has to unwrap first.
#[derive(Error, Debug, Diagnostic)]
#[error("this is an option ({ty}): unwrap it with `!` or `?`")]
#[diagnostic(help(
    "in a `match`, bind the value inside with `x? =>`; a bare `x =>` binds the whole option, even after a `null` arm"
))]
pub struct OptionAccess {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{member}' belongs to the value inside")]
    pub at: SourceSpan,
    pub ty: String,
    pub member: String,
}

/// a `T?` where a settled non-optional type was required: the found
/// side holds an option the writer has to unwrap.
#[derive(Error, Debug, Diagnostic)]
#[error("this is an option ({found}): unwrap it with `!` or `?`")]
pub struct OptionMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected {expected} but found {found}")]
    pub at: SourceSpan,
    pub expected: String,
    pub found: String,
}

/// An operator on a `T?` operand: the operator needs the value inside.
/// A bare binding after a `null` arm (`null => 0, i => i + 1`) is the
/// usual way in: `i` still holds the whole option; `i?` binds the value.
#[derive(Error, Debug, Diagnostic)]
#[error("this is an option ({ty}): unwrap it with `!` or `?`")]
#[diagnostic(help(
    "in a `match`, bind the value inside with `x? =>`; a bare `x =>` binds the whole option, even after a `null` arm"
))]
pub struct OptionOperand {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{op}` needs the value inside `{ty}`")]
    pub at: SourceSpan,
    pub ty: String,
    pub op: String,
}

/// `null` where a settled non-optional type was required: the `?` in
/// the declaration is what's missing, not a different value.
#[derive(Error, Debug, Diagnostic)]
#[error("`{ty}` is never `null`")]
#[diagnostic(help("write the type `{ty}?` to allow `null`"))]
pub struct NullMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected {expected} but found {found}")]
    pub at: SourceSpan,
    pub expected: String,
    pub found: String,
    pub ty: String,
}

/// `/` where an `int` was expected: `/` always yields a `float`, so name
/// `÷` / `div` and explicit rounding methods right in the help.
#[derive(Error, Debug, Diagnostic)]
#[error("mismatched types: `/` always produces a `float`")]
#[diagnostic(help(
    "use `÷` (or `div`) for integer division, or convert with `.floor()`, `.round()`, or `.to_int()`"
))]
pub struct FloatDivForInt {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected {expected} but found {found}")]
    pub at: SourceSpan,
    pub expected: String,
    pub found: String,
}

/// Mixing a `Percent` ratio with an absolute measurement/number in `+`, `-`, or `<`
/// — a percentage is a proportion, not an absolute quantity.
#[derive(Error, Debug, Diagnostic)]
#[error("{msg}")]
pub struct PercentOpError {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub msg: String,
    pub label: String,
    #[help]
    pub help: String,
}

#[allow(unused)]
#[derive(Error, Debug, Diagnostic)]
#[error("cannot infer parameter type")]
pub struct CannotInferParameter {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("parameter '{name}' needs a type annotation, default value, or constraining use")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("undefined variable")]
pub struct NotFound {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("could not find a value for '{name}' in scope")]
    pub at: SourceSpan,
    pub name: String,
    #[help]
    pub help: Option<String>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`check` isn't a function")]
#[diagnostic(help("write `check x` -- or `check (x)` with a space, if it must be wrapped"))]
pub struct CheckIsNotCallable {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`check` takes a line, not a call")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid `??` target")]
pub struct CoalesceNonOptional {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("left operand of `??` has type `{ty}`, which is never null")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid pattern")]
pub struct InvalidPattern {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("pattern `{pattern}` cannot bind a value of type `{ty}`")]
    pub at: SourceSpan,
    pub pattern: String,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("or-pattern alternatives bind different names")]
pub struct InconsistentOrBindings {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` is not bound in all alternatives of this or-pattern")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("if missing else clause")]
pub struct IfNeedsElse {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("if expressions without an else clause must evaluate to ()")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("let-else needs a diverging else")]
pub struct LetElseMustDiverge {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this else must diverge -- return, break, continue, or panic")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid unwrap")]
pub struct InvalidUnwrap {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("attempted to unwrap {ty}, which is not an option")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("collect outside loop")]
pub struct CollectOutsideLoop {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot collect outside of a loop")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("break outside loop")]
pub struct BreakOutsideLoop {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot break outside of a loop")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("break value with collection")]
pub struct BreakValueWhileCollection {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot break a value in a loop also using `collect`")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("continue outside loop")]
pub struct ContinueOutOfLoop {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot use `continue` outside of a loop")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("return outside function")]
pub struct ReturnOutOfFunction {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot use `return` outside of a function")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`?` has nowhere to send a null or a raise")]
pub struct PropagateOutsideFallible {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{why}")]
    pub at: SourceSpan,
    pub why: String,
    #[help]
    pub help: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`?` on a value that can't be null")]
pub struct PropagateOnPlain {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label(
        "this is `{ty}`, never null and never raised -- `?` passes on a `T?`'s null or a `T!`'s raise"
    )]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("raise outside result-returning function")]
pub struct RaiseOutsideResult {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`raise` is only valid in a function whose return type is annotated with `!`")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("absolve on non-result")]
pub struct AbsolveNonResult {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`absolve` expects a result on the left, found `{ty}`")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid evaluation")]
pub struct InvalidEvaluation {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot use `{op}` with types `{lhs}` and `{rhs}`")]
    pub at: SourceSpan,
    pub lhs: String,
    pub rhs: String,
    pub op: String,
}

/// A closure whose slot states a fn type with another number of parameters.
#[derive(Error, Debug, Diagnostic)]
#[error("this closure takes {got} parameter(s); its slot expects {want}")]
#[diagnostic(help("give the closure {want} parameter(s), or change the type it fills"))]
pub struct ClosureArity {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{got} parameter(s) here")]
    pub at: SourceSpan,
    pub got: usize,
    pub want: usize,
}

/// `t[0] = 7` on a tuple: a tuple is a value, not written in place.
#[derive(Error, Debug, Diagnostic)]
#[error("a tuple is not written in place")]
#[diagnostic(help("build a new one: `{name} = ({slots})` with the slot you want changed"))]
pub struct TupleSlotWrite {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` is a tuple")]
    pub at: SourceSpan,
    pub name: String,
    pub slots: String,
}

/// `a ∧ b` on numbers or bools: `∧` and `∨` are named operators (wedge,
/// vee), not logical and/or.
#[derive(Error, Debug, Diagnostic)]
#[error("`{op}` is a named operator, not logic")]
#[diagnostic(help(
    "for logic write `{keyboard}`; `{op}` binds like `*`, so `a < b {op} c < d` joins `b` and `c`"
))]
pub struct LogicGlyph {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{op}` between `{lhs}` and `{rhs}`")]
    pub at: SourceSpan,
    pub op: String,
    pub keyboard: &'static str,
    pub lhs: String,
    pub rhs: String,
}

/// A named operator (`∧`, `⋅`, `×`, …) between two values neither of whose
/// types has its method. r[impl lina.op.named]
#[derive(Error, Debug, Diagnostic)]
#[error("`{op}` has no meaning here")]
#[diagnostic(help(
    "`{op}` is `{method}`: give `{lhs}` a `fn {method}(self, o: {rhs})`, or `{rhs}` a `fn {rmethod}(self, o: {lhs})`"
))]
pub struct UnboundOperator {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no `{method}` on `{lhs}` and no `{rmethod}` on `{rhs}`")]
    pub at: SourceSpan,
    pub lhs: String,
    pub rhs: String,
    pub op: String,
    pub method: &'static str,
    pub rmethod: &'static str,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid unary operation")]
pub struct InvalidUnary {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot use `{op}` with type `{ty}`")]
    pub at: SourceSpan,
    pub ty: String,
    pub op: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("not all paths return")]
pub struct NotAllPathsReturn {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("function body has paths that do not return '{ty}'")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("this `{{ … }}` has nothing to say what it is")]
#[diagnostic(help(
    "its values differ, so it can't be a dict -- name the struct (`Pt {{ x: 1, y: 2 }}`) or give its slot a type"
))]
pub struct UntypedRecord {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("mixed values with no struct to fill")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("not a struct")]
pub struct NotAStruct {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{ty}' is not a struct")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("not an enum")]
pub struct NotAnEnum {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{ty}' is not an enum with variants")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("not a pact")]
pub struct NotAPact {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{ty}' is not a pact")]
    pub at: SourceSpan,
    pub ty: String,
}

/// `s["k"]` on a string. Its own error because the generic index path would otherwise report a
/// mismatch against a freshly minted element vid, putting an internal `?mimas<T>` in front of the
/// user.
#[derive(Error, Debug, Diagnostic)]
#[error("strings are indexed by int")]
#[diagnostic(help("index with a character position, like `s[0]`"))]
pub struct StringIndexing {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this key isn't an int")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("strings can't be assigned into")]
#[diagnostic(help("strings are immutable -- build a new string instead"))]
pub struct AssignToStringIndex {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this string can't be changed in place")]
    pub at: SourceSpan,
}

/// Reaching a pact *constant* -- rather than a method -- through the abstract pact type has no
/// lowering yet: each impl supplies a different value, and there's no dispatch for constants the
/// way there is for methods. Rejected here so it reads as a scope limit instead of surfacing as
/// an ICE further down the pipeline.
#[derive(Error, Debug, Diagnostic)]
#[error("pact constant `{member}` can't be reached through `{via}`")]
#[diagnostic(help(
    "constants don't dispatch the way pact methods do -- read it off a concrete type \
     (`TheType::{member}`), or add a pact method that returns it"
))]
pub struct PactConstantNotDispatchable {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{via}` is only known by its pact here, so the value isn't decided yet")]
    pub at: SourceSpan,
    pub member: String,
    pub via: String,
}

/// Calling a pact method that takes `Self` through the abstract pact type. `Self` is the
/// receiver's concrete type, which a bound doesn't pin down, so any implementer would satisfy the
/// parameter and the callee would read another type's fields by slot.
#[derive(Error, Debug, Diagnostic)]
#[error("pact method `{member}` can't be called through `{via}`")]
#[diagnostic(help(
    "`{member}` takes `{param}`, which must be the receiver's concrete type -- call it on a \
     concrete type instead"
))]
pub struct PactMethodNotDispatchable {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the receiver is only known as `{via}` here, so `Self` isn't decided yet")]
    pub at: SourceSpan,
    pub member: String,
    pub param: String,
    pub via: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("'{member}' is declared by more than one pact in this bound")]
#[diagnostic(help("a `+` bound can't combine pacts that share a member name -- rename one"))]
pub struct AmbiguousPactMember {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("ambiguous across the bound's pacts")]
    pub at: SourceSpan,
    pub member: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{target}` already implements pact `{pact}`")]
pub struct DuplicatePactImpl {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("duplicate impl of `{pact}`")]
    pub at: SourceSpan,
    pub target: String,
    pub pact: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("enum cannot be constructed directly")]
pub struct EnumNotConstructable {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("pick a variant of `{name}`")]
    pub at: SourceSpan,
    pub name: String,
    #[help]
    pub variants: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unrecognized field")]
pub struct FieldNotFound {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no field or method named '{field_name}'")]
    pub at: SourceSpan,
    pub field_name: String,
}

/// `S::default()` where the adt or one of its members can't be
/// defaulted. `at` is the member's declaration when a member is the
/// problem, else the `default` at the call.
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}::default()` can't be built")]
pub struct NoDefault {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{reason}")]
    pub at: SourceSpan,
    pub name: String,
    pub reason: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("out of bounds tuple read")]
pub struct OutOfBoundsTupleRead {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label(
        "tried to index tuple at index {tried_index}, but it only has {max_index} fields ({ty})"
    )]
    pub at: SourceSpan,
    pub tried_index: usize,
    pub max_index: usize,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid tuple index")]
pub struct InvalidTupleIndex {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("tuples are dot-indexed by slot (`.0`) or axis name (`.x` `.y` `.z` `.t`)")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("not a tuple")]
pub struct NotATuple {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("only tuples may be indexed by integers")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid access")]
pub struct InvalidAccess {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{ty}' cannot be indexed")]
    pub at: SourceSpan,
    pub ty: String,
}

/// A dict key type that cannot be a key: a list, a dict, a function or `()`.
/// r[impl lina.dict.key.refused]
#[derive(Error, Debug, Diagnostic)]
#[error("`{ty}` cannot be a dict key: {why}")]
#[diagnostic(help(
    "a key is a string, number, bool, or a tuple or plain struct made of those: `{{(int, int): bool}}`"
))]
pub struct InvalidDictKey {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this key type")]
    pub at: SourceSpan,
    pub ty: String,
    pub why: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid in target")]
pub struct InvalidInTarget {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot use `in` on `{ty}`")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("variant not found")]
pub struct VariantNotFound {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("a variant called '{name}' was not found on enum")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("missing fields")]
pub struct MissingStructFields {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("missing definitions for {}", self.fields.iter().join(", "))]
    pub at: SourceSpan,
    pub fields: Vec<String>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("type has no fields")]
pub struct TypeHasNoFields {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("type '{ty}' does not have fields and therefore cannot be accessed")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("not callable")]
pub struct NotCallable {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{ty}' cannot be called")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("missing arguments")]
pub struct MissingArguments {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("call is missing required arguments")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("required parameter after optional")]
pub struct RequiredAfterOptional {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("once a parameter has a default, every later one must too")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unknown named argument")]
pub struct UnknownNamedArgument {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no parameter named '{name}'")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("duplicate named argument")]
pub struct DuplicateNamedArgument {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{name}' was already supplied")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("extra arguments")]
pub struct ExtraArguments {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("call has more arguments than possible")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("missing tuple members")]
pub struct MissingTupleMembers {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("tuple is missing required members")]
    pub at: SourceSpan,
    /// the ctor spelling when the arity mismatch is at a call site -- a
    /// destructuring pattern has no ctor to suggest, so it stays `None`
    #[help]
    pub ctor: Option<String>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("extra tuple members")]
pub struct ExtraTupleMembers {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("tuple has more members than possible")]
    pub at: SourceSpan,
    #[help]
    pub ctor: Option<String>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("const declared multiple times")]
pub struct MultipleConstDeclarations {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{name}' is already defined as a constant")]
    pub at: SourceSpan,
    pub name: String,
    // the original may live in another file, so it gets its own sub-diagnostic
    #[related]
    pub original: Vec<ConstDefinedHere>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`fn {name}` is already defined at line {line}")]
pub struct MultipleFnDeclarations {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label(
        "this `fn` replaces the earlier one — rename one of them, or write a `pact`/`multi fn` to choose by type"
    )]
    pub at: SourceSpan,
    pub name: String,
    pub line: usize,
    // the original may live in another file, so it gets its own sub-diagnostic
    #[related]
    pub original: Vec<ConstDefinedHere>,
}

/// `x.m()` on a type two pacts each give an `m`, with no inherent `m` (C3).
#[derive(Error, Debug, Diagnostic)]
#[error("`{member}` on `{ty}` is given by more than one pact: {pacts}")]
#[diagnostic(help("say which: {spellings}"))]
pub struct AmbiguousMethod {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("which pact's `{member}`?")]
    pub at: SourceSpan,
    pub member: String,
    pub ty: String,
    pub pacts: String,
    pub spellings: String,
}

/// A second `notation` of one tag in one page region.
#[derive(Error, Debug, Diagnostic)]
#[error("`notation {name}` is already defined at line {line}")]
#[diagnostic(help("rename one of them, or keep one"))]
pub struct MultipleNotationDeclarations {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("a second `notation {name}`")]
    pub at: SourceSpan,
    pub name: String,
    pub line: usize,
}

/// A bare name that two `//# page:` regions define, met where neither is
/// the use's own region nor the page's. r[impl lina.region.bare]
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` is defined by more than one included page: {spellings}")]
#[diagnostic(help("write the one you mean with its page: {spellings}"))]
pub struct AmbiguousName {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("which `{name}`?")]
    pub at: SourceSpan,
    pub name: String,
    pub spellings: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("type declared multiple times")]
pub struct MultipleTypeDeclarations {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{name}' is already defined as a type")]
    pub at: SourceSpan,
    pub name: String,
    #[related]
    pub original: Vec<ConstDefinedHere>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` defined here")]
#[diagnostic(severity(Advice))]
pub struct ConstDefinedHere {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("previous definition here")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("impl item declared multiple times")]
pub struct DuplicateImplDeclaration {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("...with the name used here")]
    pub at: SourceSpan,
    // none for a member a host/native adt brought -- it has no source to point at
    #[label("'{name}' has already been declared")]
    pub original_at: Option<SourceSpan>,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("cannot assign to constant value")]
pub struct AssignToConst {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{name}' is defined as a constant")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("cannot assign to loop variable")]
#[diagnostic(help(
    "each pass binds a fresh `{name}`, and a closure made in a pass keeps that pass's value. To change it inside one pass, bind a local first: `let {name} = {name};`"
))]
pub struct AssignToLoopVar {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{name}' is a loop iterator and cannot be manually mutated")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("cannot mutate `{name}` while iterating over it")]
#[diagnostic(help(
    "collect what you need during the loop and apply the changes after it, or loop over a snapshot (`for x in xs collect x`)"
))]
pub struct MutateWhileIterating {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label(
        "this mutates `{name}` mid-loop, so elements can be skipped, visited twice, or looped forever"
    )]
    pub at: SourceSpan,
    pub name: String,
    #[related]
    pub iterating: Vec<IteratingHere>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` is being iterated")]
#[diagnostic(severity(Advice))]
pub struct IteratingHere {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the loop holds `{name}` for the whole body")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("writes to `{name}`'s members die with each pass of this loop")]
#[diagnostic(severity(Warning))]
pub struct DeadElemWrite {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{iter}` produces `{name}` fresh every iteration")]
    pub at: SourceSpan,
    pub name: String,
    pub iter: String,
    #[help]
    pub help: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("a const is computed before the program runs, so it can't have effects")]
pub struct ImpureConst {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this calls something with effects: {effects}")]
    pub at: SourceSpan,
    pub effects: String,
    #[help]
    pub help: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("non-constant value")]
pub struct NonConstantValue {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{value}' cannot be evaluated at compile time")]
    pub at: SourceSpan,
    pub value: String,
}

#[allow(unused)]
#[derive(Error, Debug, Diagnostic)]
#[error("value can be reduced")]
pub struct CanBeReduced {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this expression can be reduced to '{reduction}'")]
    pub at: SourceSpan,
    pub reduction: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid impl target")]
pub struct InvalidImplTarget {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("impl can only be used on structs")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("self out of context")]
pub struct SelfOutOfContext {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`self` can only be used inside a method that uses `self`")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid use target")]
pub struct InvalidUseTarget {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this is not a module")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid assign target")]
pub struct InvalidAssignTarget {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this cannot be assigned to")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid comparison")]
pub struct InvalidComparison {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("these types cannot be compared")]
    pub at: SourceSpan,
}

/// `x == null` where `x`'s type can never hold null — the declaration
/// is what's wrong, not the `null` literal.
#[derive(Error, Debug, Diagnostic)]
#[error("`{ty}` can never be `null`")]
#[diagnostic(help(
    "this `{op}` is always `{answer}` — write the type `{ty}?` if it should be able to hold `null`"
))]
pub struct NeverNull {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this is `{ty}`")]
    pub at: SourceSpan,
    pub ty: String,
    pub op: &'static str,
    pub answer: &'static str,
}

#[derive(Error, Debug, Diagnostic)]
#[error("attempted to divide by zero")]
pub struct DivideByZero {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this operation will panic at runtime")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("pacts are not values")]
pub struct PactIsNotAValue {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("a pact names a behavior, not a value -- bind a type that implements it instead")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` is not a value")]
pub struct NotAValue {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this names a module or a type -- reach into it with `::` instead")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("methods are not values")]
pub struct MethodIsNotAValue {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("call it -- a method can't be bound or passed around on its own")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("integer arithmetic overflows")]
pub struct ConstOverflow {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this operation overflows a 64 bit integer")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("negative exponent on integer power")]
pub struct NegativePow {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("exponent is {exponent}, must be 0 or more; a negative power is a float (`{base}.0 ^ {exponent}` or `{base}.0.pow({exponent}.0)`)")]
    pub at: SourceSpan,
    pub base: i64,
    pub exponent: i64,
}

#[derive(Error, Debug, Diagnostic)]
#[error("attempted to shift by an invalid integer")]
pub struct InvalidShift {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("bit shift count must be between 0 and 63")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("cannot convert hex")]
pub struct InvalidHex {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this cannot be converted into a 64 bit integer")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` is private to its module")]
pub struct PrivateAccess {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` is not visible from this module")]
    pub access_at: SourceSpan,
    pub name: String,
    // the declaration may live in another file, so it gets its own sub-diagnostic
    // (and source) instead of a second label on `src`
    #[related]
    pub declaration: Vec<PrivateDeclaredHere>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` defined here")]
#[diagnostic(severity(Advice))]
pub struct PrivateDeclaredHere {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("declared here without `pub`")]
    pub at: SourceSpan,
    pub name: String,
}

/// Access to an `opaque` type's constructor, variant, field, or pattern outside its defining module.
// r[impl lina.gleam4.opaque-types]
#[derive(Error, Debug, Diagnostic)]
#[error("cannot access {what} of opaque type `{name}` outside its defining module")]
#[diagnostic(help("use public methods or constructors exported by `{name}`'s module"))]
pub struct OpaqueAccess {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{what} of `{name}` is private to its defining module")]
    pub access_at: SourceSpan,
    pub what: String,
    pub name: String,
    #[related]
    pub declaration: Vec<OpaqueDeclaredHere>,
}

// r[impl lina.gleam4.opaque-types]
#[derive(Error, Debug, Diagnostic)]
#[error("opaque type `{name}` declared here")]
#[diagnostic(severity(Advice))]
pub struct OpaqueDeclaredHere {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("declared `opaque` here")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("nested `fn` declaration")]
#[diagnostic(help(
    "use a closure (`let {name} = |...| ...`) -- mimas only supports `fn` at module scope"
))]
pub struct NestedFn {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`fn` can only be declared at the top level")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`method {name}` has no `multi fn {name}` to attach to")]
#[diagnostic(help("declare the generic first: `multi fn {name}(...) -> T {{ fallback }}`"))]
pub struct MultiNoGeneric {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no `multi fn` by this name is in scope")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`method {name}` targets `{name}`, which isn't a `multi fn`")]
#[diagnostic(help("only a `multi fn` takes `method` arms -- `{name}` is an ordinary `fn`"))]
pub struct MultiNotGeneric {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this `method` attaches to an ordinary `fn`")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`method` arity doesn't match its `multi fn`")]
pub struct MultiArityMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this arm takes {found} parameters; the generic declares {expected}")]
    pub at: SourceSpan,
    pub expected: usize,
    pub found: usize,
}

#[derive(Error, Debug, Diagnostic)]
#[error("undispatchable `method` parameter type")]
#[diagnostic(help(
    "a dispatch key must be a concrete type (`Ship`, `V::Num`, `int`), or a pact (`Draw`) -- not `{what}`"
))]
pub struct MultiBadKey {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{what}` can't be dispatched on")]
    pub at: SourceSpan,
    pub what: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`method` key reaches outside its `multi fn`'s bound")]
#[diagnostic(help(
    "each `method` parameter must name a type the generic's parameter accepts -- `{what}` doesn't"
))]
pub struct MultiKeyOutOfBounds {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{what}` isn't covered by the generic's bound at this position")]
    pub at: SourceSpan,
    pub what: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unreachable `method {name}` arm")]
#[diagnostic(help("an earlier `method` arm already matches every call this one would"))]
pub struct MultiMethodUnreachable {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this arm can never run")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("ambiguous `method {name}` arms")]
#[diagnostic(help(
    "both arms can match the same call and neither's keys cover the other's -- \
     order decides today, so split the overlap or add a more specific arm first"
))]
pub struct MultiMethodAmbiguous {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this arm also matches calls the earlier arm answers")]
    pub at: SourceSpan,
    // `None` when the earlier arm lives in another file -- a label can only
    // point into `src`
    #[label("first-match order picks this arm over the later one")]
    pub earlier_at: Option<SourceSpan>,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`method` returns `{found}` but its `multi fn` returns `{expected}`")]
pub struct MultiReturnMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this arm's `->` disagrees with the generic's")]
    pub at: SourceSpan,
    pub found: String,
    pub expected: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid iterator target")]
pub struct InvalidIterTarget {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot iterate over `{ty}` -- expected an array, dict, str, or int")]
    pub at: SourceSpan,
    pub ty: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("non-constant default value")]
pub struct NonConstDefault {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("parameter defaults must be knowable at compile time")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("a struct or dict can't be a parameter default")]
#[diagnostic(help(
    "a default is a number, string, bool, null, or a list of those -- make the parameter optional and build the value in the body"
))]
pub struct NonScalarDefault {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this default allocates")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unresolved constant `{name}`")]
#[diagnostic(help("constants can't depend on themselves, directly or through a cycle"))]
pub struct UnresolvedConst {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("could not reduce `{name}` to a constant value")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("non-exhaustive match")]
pub struct NonExhaustiveMatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{summary}")]
    pub at: SourceSpan,
    pub summary: String,
    #[help]
    pub help: Option<String>,
    #[related]
    pub variant_defs: Vec<VariantDefinedHere>,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` defined here")]
#[diagnostic(severity(Advice))]
pub struct VariantDefinedHere {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this variant has no matching arm")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unrecognized pact constant")]
pub struct PactConstNotFound {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{pact}' does not have a constant named '{name}'")]
    pub at: SourceSpan,
    pub name: String,
    pub pact: String,
}

/// A pact declared the same function name twice without the two being
/// operator-shaped overloads with different operand types. r[impl lina.pact.overload]
#[derive(Error, Debug, Diagnostic)]
#[error("pact function declared twice")]
#[diagnostic(help(
    "two pact functions may share a name only as overloads: each `self` plus one operand whose written types differ"
))]
pub struct DuplicatePactFunction {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{name}' is declared again here")]
    pub at: SourceSpan,
    #[label("first declared here")]
    pub original_at: SourceSpan,
    pub name: String,
}

/// An overloaded pact function carries a default body, which the impl
/// pairing can't attribute to one overload. r[impl lina.pact.overload]
#[derive(Error, Debug, Diagnostic)]
#[error("an overloaded pact function cannot have a default body")]
pub struct PactOverloadDefault {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{name}' is overloaded; give each impl its own body")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unrecognized pact function")]
pub struct PactFunctionNotFound {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("'{pact}' does not have a function named '{name}'")]
    pub at: SourceSpan,
    pub name: String,
    pub pact: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{target}` does not fully fulfill its pact `{pact}`")]
#[diagnostic(help("missing: {missing}"))]
pub struct PactImplIncomplete {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this impl is missing required members")]
    pub at: SourceSpan,
    pub target: String,
    pub pact: String,
    pub missing: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{target}` implements `{pact}` but not `{requires}`, which `{pact}` requires")]
#[diagnostic(help("`pact {pact}: {requires}` -- add an `impl {requires} for {target}`"))]
pub struct PactRequires {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this impl owes `{requires}`")]
    pub at: SourceSpan,
    pub target: String,
    pub pact: String,
    pub requires: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{via}` has members without defaults, so `via` can't synthesize its impl for `{target}`")]
#[diagnostic(help(
    "write `impl {via} for {target}` yourself -- `via` can only build an impl whose members all carry defaults"
))]
pub struct ViaRequiresImpl {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("missing: {missing}")]
    pub at: SourceSpan,
    pub target: String,
    pub via: String,
    pub missing: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error(
    "`{member}` has a different signature on `{pact}` than on `{via}`, so it can't be forwarded"
)]
#[diagnostic(help(
    "a `via` impl forwards by name -- write `{member}` in the impl block to keep a different shape"
))]
pub struct ViaSignatureMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("forwarded from `{via}` here")]
    pub at: SourceSpan,
    pub member: String,
    pub pact: String,
    pub via: String,
}

/// stop a giant type/value string from flooding a diagnostic label
pub(crate) fn elide(s: String) -> String {
    const MAX: usize = 100;
    if s.chars().count() <= MAX {
        s
    } else {
        format!("{}...", s.chars().take(MAX).collect::<String>())
    }
}

#[derive(Error, Debug, Diagnostic)]
#[error("unknown unit")]
#[diagnostic(help(
    "units are things like m, s, kg, W, kWh, usd -- see the Units page of the book"
))]
pub struct UnknownUnit {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` isn't a unit")]
    pub at: SourceSpan,
    pub name: String,
}

/// Dimensional analysis: two quantities that don't agree, or a quantity where a plain number (or
/// another dimension) was declared.
#[derive(Error, Debug, Diagnostic)]
#[error("{what}")]
#[diagnostic(help("{help}"))]
pub struct DimensionMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub what: String,
    pub label: String,
    pub help: String,
}

/// `df.pull("revnue")` on a frame whose columns the checker knows (a `table {}` literal, a
/// `.schema("…")` declaration, or a `query {}` result) -- a typo'd name is a check-time
/// error, not a runtime raise.
#[derive(Error, Debug, Diagnostic)]
#[error("no column `{name}`")]
#[diagnostic(help("this dataframe's columns: {columns}"))]
pub struct NoSuchColumn {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("there's no `{name}` here")]
    pub at: SourceSpan,
    pub name: String,
    pub columns: String,
}

/// `query z { t }` where `t` has a `w` column that isn't numbers. `query z`
/// keeps the weights in `w`, so an int or float `w` is read as the weights and
/// any other `w` can't be.
#[derive(Error, Debug, Diagnostic)]
#[error(
    "query z keeps the weights in a column named `w`, and this table's `w` is {ty}: \
     rename it before the query (`.rename(\"w\", \"width\")!`) or make it numbers"
)]
pub struct ZsetWeightNotInt {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this table's `w` is {ty}, not a number")]
    pub at: SourceSpan,
    pub ty: String,
}

/// An operation on two tables whose weight kinds do not meet, such as a
/// Z-set and a plain table, or a Z-set scaled by a float. The message names
/// the written conversion (`shared::weights::mix_message`).
/// r[impl lina.query.zset.kind-mix]
#[derive(Error, Debug, Diagnostic)]
#[error("{msg}")]
pub struct ZsetKindMix {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub msg: String,
    pub label: String,
}

/// `k * z` where `z` is a table and `k` is not an `int` or a `float`. Scaling
/// multiplies each weight by `k`.
#[derive(Error, Debug, Diagnostic)]
#[error(
    "scaling a Z-set multiplies its weights by a number, and this factor is {ty}: \
     write an int (`2 * z`) or a float (`0.5 * z`)"
)]
pub struct ZsetScaleNotInt {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this factor is {ty}, not a number")]
    pub at: SourceSpan,
    pub ty: String,
}

/// `a + b` or `a - b` on two tables whose column names differ. The Z-set sum
/// matches rows by every column but `w`, so both sides need the same names.
#[derive(Error, Debug, Diagnostic)]
#[error("`{op}` on two tables needs the same column names on both sides: {detail}")]
pub struct ZsetColumnsDiffer {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("these tables have different columns")]
    pub at: SourceSpan,
    pub op: String,
    pub detail: String,
}

/// `t.item()` where the checker knows `t` has some number of columns other than
/// one (not counting `w`). `item` takes the one value of a one-row, one-column
/// table.
#[derive(Error, Debug, Diagnostic)]
#[error(
    "item() takes one value out of a table with one column, and this table has {count}: \
     {columns}; `select` the one you want first"
)]
pub struct FrameItemColumns {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this table has {count} columns")]
    pub at: SourceSpan,
    pub count: usize,
    pub columns: String,
}

/// `data "name"` where the host's schema resolver has no such source -- a
/// mistyped card name, or a URL whose schema was never fetched. With no
/// resolver installed the name isn't checked at all (the `use "…"` kind
/// of inert).
#[derive(Error, Debug, Diagnostic)]
#[error("no data source `{name}`")]
#[diagnostic(help(
    "the host supplies schemas for `data \"…\"` -- check the name, or fetch the source first"
))]
pub struct UnknownDataSource {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no schema resolves to `{name}`")]
    pub at: SourceSpan,
    pub name: String,
}

/// A native's literal validator rejected the call -- e.g. `s.find("(")` where the regex
/// doesn't compile. The validator supplies the message; see `api::LitValidator`.
#[derive(Error, Debug, Diagnostic)]
#[error("`..base` needs a struct")]
#[diagnostic(help(
    "an enum variant's fields can't be filled from another value -- its base might be a different variant"
))]
pub struct UpdateNeedsStruct {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("list every field instead")]
    pub at: SourceSpan,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid literal argument")]
pub struct BadLiteralArg {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{msg}")]
    pub at: SourceSpan,
    pub msg: String,
}

/// A `.schema("…")` spec that doesn't parse (`fare:floatt`, a missing `:`, an unknown
/// type or unit).
#[derive(Error, Debug, Diagnostic)]
#[error("bad schema spec")]
#[diagnostic(help(
    "a spec looks like `zone:int fare:float kwh:kWh` -- `int`, `float`, `str`, `bool`, or a unit"
))]
pub struct BadSchemaSpec {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{msg}")]
    pub at: SourceSpan,
    pub msg: String,
}

/// An expr fulfills a `[T; n]` position but carries a statically known length that
/// disagrees -- e.g. a two-element literal into a `len == 4` slot. Unproven lengths
/// don't reach this error: they lower to a runtime check instead.
#[derive(Error, Debug, Diagnostic)]
#[error("array size mismatch")]
pub struct ArrayLenMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("expected {expected} but this is provably {found}")]
    pub at: SourceSpan,
    pub expected: String,
    pub found: String,
}

/// A call site provably violates a `where` predicate on the callee -- the args are
/// concrete enough to show it can never hold, so it fails now rather than at the
/// function's entry check.
#[derive(Error, Debug, Diagnostic)]
#[error("`where` clause cannot hold")]
pub struct WhereViolation {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{fn_name}` requires `{predicate}`, which is false for these arguments")]
    pub at: SourceSpan,
    pub fn_name: String,
    pub predicate: String,
}

/// A function's body provably violates one of its own `ensures` postconditions —
/// const-folding or linear-interval analysis shows the postcondition cannot hold.
// r[impl lina.contract.ensures]
#[derive(Error, Debug, Diagnostic)]
#[error("`ensures` postcondition cannot hold")]
#[diagnostic(help(
    "strengthen the `where` precondition, update the return expression, or adjust the `ensures` postcondition"
))]
pub struct EnsuresViolation {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{fn_name}` promises `{predicate}`, which is provably false ({detail})")]
    pub at: SourceSpan,
    pub fn_name: String,
    pub predicate: String,
    pub detail: String,
}

/// `push`/`pop`/`extend` on a `[T; n]` -- the type pins the length, so
/// length-changing methods are rejected outright (in-place permutations like
/// `sort` stay legal).
#[derive(Error, Debug, Diagnostic)]
#[error("cannot change a fixed-size array's length")]
pub struct SizedArrayMutation {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{method}` changes the length of `{ty}`")]
    pub at: SourceSpan,
    pub method: String,
    pub ty: String,
}

// ---- grade-pass warnings (`grades.rs`) -- lints, not errors: they collect on
// `Solver::warnings`/`Resolutions::warnings` and never fail a solve

#[derive(Error, Debug, Diagnostic)]
#[error("unused variable `{name}`")]
#[diagnostic(
    severity(Warning),
    help("prefix the name with `_` if the binding is intentional (`let _{name} = ...`)")
)]
pub struct UnusedBinding {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` is bound here but never read")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{alias}` is a weak alias for `{canonical}`")]
#[diagnostic(
    severity(Warning),
    help("replace `{alias}` with `{canonical}` (run `lina fmt --fix` or apply the quick-fix)")
)]
pub struct AliasUsed {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("prefer `{canonical}` over alias `{alias}`")]
    pub at: SourceSpan,
    pub alias: String,
    pub canonical: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{n}` is past 2^53, so as a `float` it loses its last digits")]
#[diagnostic(severity(Warning), help("write it as a float (`{n}.0`) if the rounding is fine, or keep it in an `int` slot"))]
pub struct LossyFloatLiteral {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this whole number widens to a float")]
    pub at: SourceSpan,
    pub n: i64,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{alias}` is `{original}` under a second name: changing `{alias}` changes `{original}`")]
#[diagnostic(
    severity(Warning),
    help("`let {alias} = {original}` shares the value, it does not copy it. Copy with `{original}.copy()` (a list or dict) or `T {{ ..{original} }}` (a struct), or change `{original}` itself")
)]
pub struct SharedAlias {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this name shares `{original}`'s value")]
    pub at: SourceSpan,
    #[label("this change shows through `{original}`, which is read later")]
    pub change: SourceSpan,
    pub alias: String,
    pub original: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{op}` keeps the sign of its left side, which may be negative here")]
#[diagnostic(
    severity(Warning),
    help("`-1 {op} 4` is -1, not 3. Write `x.wrap(n)` for a value in `0..n`, or `x rem n` to keep the sign on purpose")
)]
pub struct SignedModulo {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this side can be below zero")]
    pub at: SourceSpan,
    pub op: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("a failed `{call}` is dropped without a trace")]
#[diagnostic(
    severity(Warning),
    help("pass the failure on with `?`, report it (`absolve |e| warn(e)`), or name the binding (`absolve |_why| {{}}`) to say the drop is on purpose")
)]
pub struct DroppedWrite {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this handler discards the error")]
    pub at: SourceSpan,
    pub call: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("unused parameter `{name}`")]
#[diagnostic(
    severity(Warning),
    help("prefix the name with `_` if the parameter is intentional")
)]
pub struct UnusedParam {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` is declared but never read in the body")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("this store to `{name}` is never read")]
#[diagnostic(
    severity(Warning),
    help("the value stored here is overwritten or goes out of scope before any read")
)]
pub struct DeadStore {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this value is never used")]
    pub at: SourceSpan,
    pub name: String,
}

/// A store to a plain parameter's binding that dies at the body's end.
/// The param is a local copy: `n = 0` inside `f(n: int)` never reaches
/// the caller's value, which is the beginner trap this names.
// r[impl lina.lint.param-write]
#[derive(Error, Debug, Diagnostic)]
#[error("this write to `{name}` stays inside the call")]
#[diagnostic(
    severity(Warning),
    help(
        "`{name}` is the caller's value copied in -- to write back, take `inout` and pass with `&`; to write its innards (`{name}.f = `), no `&` is needed"
    )
)]
pub struct ParamWriteDies {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the caller's `{name}` never sees this store")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{outer}` calls `{name}` inside a loop, and `{name}` iterates too")]
#[diagnostic(
    code(loop_call),
    severity(Warning),
    help(
        "hoist `{name}` out of the loop, or pass it a cursor so its scan resumes where it stopped; if one walk per pass is the point (a lookup per item), mark `{name}` `@scans`"
    )
)]
pub struct LoopCall {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` re-walks its collection on every pass")]
    pub at: SourceSpan,
    pub name: String,
    pub outer: String,
}

// ---- grade-pass refusals (Stage 1 `consuming`) -- these fail the solve: a
// consumed binding has been given away and the program must not pretend it
// still has it.

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` was consumed by `{by}` and can't be used again")]
#[diagnostic(help("rebind `{name}` if you need to keep using a value here"))]
pub struct UseAfterConsume {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` is used after being consumed")]
    pub at: SourceSpan,
    #[label("consumed by `{by}` here")]
    pub consumed_at: SourceSpan,
    pub name: String,
    pub by: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` can't be consumed here")]
pub struct ConsumeForbidden {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{why}")]
    pub at: SourceSpan,
    pub name: String,
    pub why: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("the result of `{name}` is `must_use` and can't be discarded")]
#[diagnostic(
    severity(Warning),
    help("bind it (`let x = {name}(...)`) or handle what it returns")
)]
pub struct MustUseResult {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this return value must not be dropped")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`fn {name}` shadows the word operator `{name}` (`{symbol}`)")]
#[diagnostic(
    code(shadowed_builtin),
    severity(Warning),
    help(
        "on this source `{name}` is now your fn -- `{name}(x)` calls it and `{name}` passes it; \
         spell the operator `{symbol}`. Hosts can allow this per page (Memex: page property \
         `allow` = `shadowed_builtin`)"
    )
)]
pub struct ShadowedBuiltin {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` names this fn here, not the operator")]
    pub at: SourceSpan,
    pub name: String,
    pub symbol: &'static str,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` isn't in scope -- `use {module}` imports the module's name, not its members")]
#[diagnostic(help(
    "write `use {module}::*;` to bring its members into scope -- or say `{module}::{name}`"
))]
pub struct BareImportMember {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{module}::{name}` resolves, `{name}` doesn't")]
    pub at: SourceSpan,
    pub module: String,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` shadows the built-in type `{name}`")]
#[diagnostic(
    code(shadowed_builtin),
    severity(Warning),
    help(
        "every program has `{name}` from the prelude (an opp like `Side`/`Order`, say); on this \
         source `{name}` is now your type and the built-in one is out of reach. Rename yours, or \
         allow it (Memex: page property `allow` = `shadowed_builtin`)"
    )
)]
pub struct ShadowedBuiltinType {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` names this type here, not the built-in")]
    pub at: SourceSpan,
    pub name: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`{field}: {ty}` isn't an axis, so it can't be part of `space {space}`")]
#[diagnostic(help(
    "a space's fields are axes -- types with a flip (`impl Opp`): an `opp`, `bool`, a number \
     (its flip is negation), a `Dial`, or another space. Declare a plain `struct` for data \
     that isn't an axis"
))]
pub struct SpaceFieldNotAnAxis {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this field's type has no flip")]
    pub at: SourceSpan,
    pub space: String,
    pub field: String,
    pub ty: String,
}

// ---- effect gate (`Vm::compile_files_gated`) -- a refusal, not a lint: the
// file's inferred effects exceed what the host granted, so it never runs.

#[derive(Error, Debug, Diagnostic)]
#[error("refused: `{file}` needs effects {have} beyond the granted {allowed}")]
#[diagnostic(help(
    "grant the missing effects, or remove the natives producing them from `{file}`"
))]
pub struct FxGate {
    pub file: String,
    pub have: String,
    pub allowed: String,
}

// ---- ambient-capability refusals (`needs`/`granting` in `grades.rs`) -- a
// page opted into the discipline by declaring it, so a breach fails the
// solve like any other checked contract.

/// The page's inferred effect set escapes the `needs` it declared.
#[derive(Error, Debug, Diagnostic)]
#[error("the page's code needs {missing} beyond its declared `needs {declared}`")]
#[diagnostic(help("extend `needs` to cover what the code does, or take the effectful calls out"))]
pub struct NeedsExceeded {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the page declares {declared} here")]
    pub at: SourceSpan,
    pub declared: String,
    pub missing: String,
}

/// A fn's inferred built-in effects escape its own `needs { … }`.
// r[impl lina.fx.fn-needs]
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` does {missing} beyond its declared `needs {declared}`")]
#[diagnostic(help(
    "name the effect in the fn's `needs`, name a pact whose handlers do it, or take the call out"
))]
pub struct FnNeedsExceeded {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{name}` declares {declared} here")]
    pub at: SourceSpan,
    pub name: String,
    pub declared: String,
    pub missing: String,
}

/// A call to a fn or method whose `needs` names a pact, with no handler for
/// that pact in scope at the call.
// r[impl lina.fx.with-discharge]
#[derive(Error, Debug, Diagnostic)]
#[error("`{pact}` not in needs: `{callee}` needs a `{pact}` handler")]
#[diagnostic(help(
    "add `{pact}` to this fn's `needs {{ … }}`, or wrap the call in `with {pact} = … {{ … }}`"
))]
pub struct PactNotInNeeds {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this call needs a `{pact}` handler")]
    pub at: SourceSpan,
    pub pact: String,
    pub callee: String,
}

/// `P::m()` names a pact member with no `P` handler in scope: the pact is
/// not in the enclosing fn's `needs`, and no `with P = …` wraps the call.
// r[impl lina.fx.pact-effect]
#[derive(Error, Debug, Diagnostic)]
#[error("`{pact}` not in needs: `{pact}::{member}` has no `{pact}` handler here")]
#[diagnostic(help(
    "add `{pact}` to this fn's `needs {{ … }}`, or wrap the call in `with {pact} = … {{ … }}`"
))]
pub struct PactEffectNotInNeeds {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("no `{pact}` handler in scope")]
    pub at: SourceSpan,
    pub pact: String,
    pub member: String,
}

/// A spliced-in page has a fn that needs a pact its `use` did not grant.
// r[impl lina.fx.grant-pact]
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` needs pact `{pact}` in `{fn_name}`, but the `use` grants only {granted}")]
#[diagnostic(help("add the pact to the `granting {{ … }}` clause, or keep the kit off that pact"))]
pub struct PactGrantDenied {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the grant is written here")]
    pub at: SourceSpan,
    pub name: String,
    pub fn_name: String,
    pub pact: String,
    pub granted: String,
}

/// A `granting` clause hands down a pact the including page does not hold.
// r[impl lina.fx.grant-pact]
#[derive(Error, Debug, Diagnostic)]
#[error("`use \"{name}\"` grants pact `{pact}`, which this page's `needs` does not name")]
#[diagnostic(help("grants narrow, never widen: name the pact in the page's `needs` first"))]
pub struct PactGrantExceeded {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("grants `{pact}` here")]
    pub at: SourceSpan,
    pub name: String,
    pub pact: String,
}

/// A `granting` clause asks for more than the page that wrote it holds.
#[derive(Error, Debug, Diagnostic)]
#[error("`use \"{name}\" granting {granted}` exceeds this page's own authority {authority}")]
#[diagnostic(help(
    "grants narrow, never widen -- the page can only pass on effects its `needs` \
     declared (ambient authority is every audited effect when it declares none)"
))]
pub struct GrantExceeded {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("grants {granted} here")]
    pub at: SourceSpan,
    pub name: String,
    pub granted: String,
    pub authority: String,
}

/// The spliced-in page's inferred set escapes the grant its `use` declared.
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` needs {missing} beyond the granted {granted}")]
#[diagnostic(help(
    "widen the `granting` set, or the include must lose the calls producing {missing}"
))]
pub struct IncludeGrantDenied {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the grant is declared here")]
    pub at: SourceSpan,
    pub name: String,
    pub missing: String,
    pub granted: String,
}

/// A fn the spliced-in page declares needs effects beyond the grant its
/// `use` declared (r[impl lina.use.page.grant-check]).
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}`'s `fn {fn_name}` needs {missing} beyond the granted {granted}")]
#[diagnostic(help(
    "widen the `granting` set, or `{name}` must lose the calls in `{fn_name}` producing {missing}"
))]
pub struct IncludeFnGrantDenied {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the grant is declared here")]
    pub at: SourceSpan,
    pub name: String,
    pub fn_name: String,
    pub missing: String,
    pub granted: String,
}

/// A bounded type param (`fn f<T: Draw>`) was filled by a type that doesn't implement the
/// pact -- found once every use has settled, reported at the use that filled it.
#[derive(Error, Debug, Diagnostic)]
#[error("`{ty}` does not implement `{pact}`")]
#[diagnostic(help(
    "the type parameter this fills is bounded by `{pact}` -- add `impl {pact} for {ty}`, or pass a type that has one"
))]
pub struct BoundNotSatisfied {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{ty}` is held to `{pact}` here")]
    pub at: SourceSpan,
    pub ty: String,
    pub pact: String,
}

/// A member read on an unbounded type param: `x.draw()` with `x: T` and no `T: Draw`. A
/// bare `T` is any type at all, so there's nothing to look the member up on.
#[derive(Error, Debug, Diagnostic)]
#[error("`{param}` has no bound to reach `{member}` through")]
#[diagnostic(help(
    "bound the parameter by the pact that declares `{member}`: `<{param}: SomePact>`"
))]
pub struct ParamHasNoBound {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{param}` could be any type here")]
    pub at: SourceSpan,
    pub param: String,
    pub member: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("{message}")]
pub struct SubscriptUse {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this accessor use is unsupported")]
    pub at: SourceSpan,
    pub message: String,
}

/// `inout` written off a parameter's annotation. It is a call convention,
/// not a type, so fields, returns, lets and bounds cannot hold it.
#[derive(Error, Debug, Diagnostic)]
#[error("`inout` is a call convention, not a type")]
pub struct InoutPosition {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("only a parameter's type can be `inout` — `fn f(x: inout int)`")]
    pub at: SourceSpan,
}

/// A plain value where an `inout` parameter wants a place: the call must
/// mark the argument `&` so the callee reads and writes the caller's slot.
#[derive(Error, Debug, Diagnostic)]
#[error("`{param}` is an `inout` parameter — lend it a place")]
pub struct InoutArgument {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("write `&` in front — `&` lends a place, a bare value has none")]
    pub at: SourceSpan,
    pub param: String,
}

/// Two arguments share one root binding where `&` loans must be exclusive:
/// the lent places could alias the same slot.
#[derive(Error, Debug, Diagnostic)]
#[error("`&` arguments overlap at `{root}`")]
pub struct InoutAlias {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("another argument loans from the same `{root}` binding")]
    pub at: SourceSpan,
    pub root: String,
}

/// A lent place leaving its call: captured by a closure or returned, so the
/// descriptor could outlive the loan.
#[derive(Error, Debug, Diagnostic)]
#[error("the `{name}` place is lent for this call only")]
#[diagnostic(help(
    "a closure shares what it captures and may run after the call returns, and a returned place would outlive the loan. Copy the value into a local first (`let v = {name};`), use `v`, and write it back with `{name} = v` before the call returns"
))]
pub struct InoutEscape {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("an inout parameter cannot be {via}")]
    pub at: SourceSpan,
    pub name: String,
    pub via: String,
}

/// `x: inout T = v` — a loan has no value to default to; the caller must
/// always lend its own place.
#[derive(Error, Debug, Diagnostic)]
#[error("an `inout` parameter takes no default value")]
pub struct InoutDefault {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("the caller supplies the place with `&`; there is nothing to default to")]
    pub at: SourceSpan,
}

/// A post (`Post<T>`, a point: a position, an instant, an index) or a
/// stream of posts used where only a panel (a difference) has a meaning:
/// `p + q`, `k * p`, `-p`, `∫ ps`, a stream of posts with no start, or two
/// streams of different lengths zipped. r[impl lina.group.affine.errors]
#[derive(Error, Debug, Diagnostic)]
#[error("{msg}")]
#[diagnostic(code(affine))]
pub struct AffineMisuse {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub msg: String,
    pub label: String,
    #[help]
    pub help: String,
}

/// `#Wedd` where a declared enum is expected and has no such variant
/// (r[impl lina.atom.enum.missing]).
#[derive(Error, Debug, Diagnostic)]
#[error("`{atom}` is not a variant of `{enum_name}`")]
pub struct AtomNotInEnum {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("`{enum_name}` has {variants}")]
    pub at: SourceSpan,
    pub atom: String,
    pub enum_name: String,
    pub variants: String,
    #[help]
    pub help: Option<String>,
}

/// `#Num("x")` where the enum's `Num` takes other values, or an atom made
/// with a payload its other sites don't give it.
#[derive(Error, Debug, Diagnostic)]
#[error("`{atom}` takes another payload")]
pub struct AtomPayloadMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{why}")]
    pub at: SourceSpan,
    pub atom: String,
    pub why: String,
}

/// An atom arm naming an atom that no code in the program makes
/// (r[impl lina.atom.match.unknown]).
#[derive(Error, Debug, Diagnostic)]
#[error("no code makes `{atom}`")]
pub struct UnknownAtom {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this arm can never match")]
    pub at: SourceSpan,
    pub atom: String,
    #[help]
    pub help: Option<String>,
}

/// An atom arm naming an atom outside the scrutinee's inferred set
/// (r[impl lina.atom.match.unknown]).
#[derive(Error, Debug, Diagnostic)]
#[error("`{atom}` can't reach this match")]
pub struct AtomOutsideSet {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("this value is one of {set}")]
    pub at: SourceSpan,
    pub atom: String,
    pub set: String,
    #[help]
    pub help: Option<String>,
}

/// A pact's type arguments that do not fit its parameters: too many, one
/// missing with no default, or arguments on a pact that declares none
/// (r[impl lina.pact.params]).
#[derive(Error, Debug, Diagnostic)]
#[error("{msg}")]
#[diagnostic(code(pact_args))]
pub struct PactArgs {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub msg: String,
    pub label: String,
}

/// A call or an operator on a type with several impls of one pact, where
/// the argument's type does not pick one (r[impl lina.pact.params.pick]).
#[derive(Error, Debug, Diagnostic)]
#[error("`{member}` on `{ty}` could be any of {count} impls: {impls}")]
#[diagnostic(help("give the argument a type that picks one, for example with `let x: T = …`"))]
pub struct AmbiguousImpl {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("which impl's `{member}`?")]
    pub at: SourceSpan,
    pub member: String,
    pub ty: String,
    pub count: usize,
    pub impls: String,
}

/// A bare `Text` where enum `Img` is expected, while `Text` also names
/// something else visible there (a struct, a const, a fn, a local): never
/// resolved silently either way (r[impl lina.enum.bare.clash]).
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` is both `{enum_name}::{name}` and {other} here")]
#[diagnostic(help("write `{enum_name}::{name}` for the variant"))]
pub struct AmbiguousBareVariant {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("which `{name}`?")]
    pub at: SourceSpan,
    pub name: String,
    pub enum_name: String,
    pub other: String,
}

/// A `@grade(x, "lo..hi")` parameter whose pure body observes a different
/// exact-use count. r[impl grade.phase1]
#[derive(Error, Debug, Diagnostic)]
#[error("`{name}` is annotated `{budget}`, but this body uses it {observed} times")]
#[diagnostic(help(
    "adjust the annotation or the body; sequential uses add, alternative branches join, and each direct variable occurrence is one use"
))]
pub struct ExactUseMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("declared exact-use budget `{budget}` here")]
    pub at: SourceSpan,
    pub name: String,
    pub budget: String,
    pub observed: String,
}

/// A construct outside the small pure-local phase-one checker.
#[derive(Error, Debug, Diagnostic)]
#[error("`@grade` cannot check {construct} yet")]
#[diagnostic(help("{why}"))]
pub struct ExactUseUnsupported {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("outside the implemented pure-local fragment")]
    pub at: SourceSpan,
    pub construct: String,
    pub why: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("invalid usage grade `{spec}`")]
#[diagnostic(help(
    "write a natural number (`0`, `1`, `2`), an interval (`0..1`, `1..1`, `1..∞`, `0..inf`), or a shorthand (`linear`, `affine`, `relevant`, `unrestricted`)"
))]
pub struct InvalidUsageGrade {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("malformed usage grade")]
    pub at: SourceSpan,
    pub spec: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("use of moved binding `{name}` (grade `{grade}`)")]
#[diagnostic(help(
    "`{name}` has single-use grade `{grade}` and was already moved; pass or rebind it at most once"
))]
pub struct UseAfterMove {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("used again here after move")]
    pub at: SourceSpan,
    pub name: String,
    pub grade: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("loop body captures outer graded binding `{name}` (grade `{grade}`)")]
#[diagnostic(help(
    "a loop executes dynamically and cannot consume an outer single-use or finite-use binding; create and consume `{name}` inside the loop body, or widen its grade to `0..∞`"
))]
pub struct LinearLoopCapture {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot consume outer `{name}` inside a loop")]
    pub at: SourceSpan,
    pub name: String,
    pub grade: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("value from region `{region}` cannot escape its scope")]
#[diagnostic(help(
    "values allocated in `region {region}` are freed in O(1) when the block exits; return a scalar or `value struct` copy instead"
))]
pub struct RegionEscape {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{reason}")]
    pub at: SourceSpan,
    pub region: String,
    pub reason: String,
}

#[derive(Error, Debug, Diagnostic)]
#[error("`value struct {name}` field `{field}` has non-scalar type `{ty}`")]
#[diagnostic(help(
    "`value struct` fields must be unboxed scalars (`int`, `float`, `bool`, `dec`) so the struct lives inline without GC allocation"
))]
pub struct InvalidValueStructField {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cannot live inline in a `value struct`")]
    pub at: SourceSpan,
    pub name: String,
    pub field: String,
    pub ty: String,
}

/// Rattle/AnTT contract ladder violation (`@never_panics` / `@total`).
// r[impl lina.contracts.ladder]
#[derive(Error, Debug, Diagnostic)]
#[error("{contract} contract violated in `{fn_name}`: {reason}")]
pub struct ContractViolation {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{reason}")]
    pub at: SourceSpan,
    pub contract: String,
    pub fn_name: String,
    pub reason: String,
    #[help]
    pub help: String,
}

/// Blood #4: reusing or moving a `linear` value after it was already moved.
// r[impl lina.blood4.consumption]
#[derive(Error, Debug, Diagnostic)]
#[error("`linear` value `{name}` was already moved")]
#[diagnostic(help(
    "a `linear` value (grade = 1) must be consumed exactly once; borrow it with `&{name}` (`inout`) for non-consuming operations before moving it once"
))]
pub struct LinearDoubleUse {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("used or moved again here")]
    pub at: SourceSpan,
    #[label("previously moved here")]
    pub prior_move: Option<SourceSpan>,
    pub name: String,
}

/// Blood #4: dropping a `linear` value without consuming it.
// r[impl lina.blood4.consumption]
#[derive(Error, Debug, Diagnostic)]
#[error("`linear` value `{name}` is not consumed before {context}")]
#[diagnostic(help(
    "consume `{name}` exactly once with `move {name}`, `match move {name} {{ ... }}`, or a consuming call before leaving this scope"
))]
pub struct LinearUnconsumed {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("linear binding `{name}` declared here is never consumed")]
    pub at: SourceSpan,
    pub name: String,
    pub context: String,
}

/// Blood #4: consuming a `linear` value on some branches but not others.
// r[impl lina.blood4.consumption]
#[derive(Error, Debug, Diagnostic)]
#[error("`linear` value `{name}` is consumed on some branches but not others")]
#[diagnostic(help(
    "every control-flow path must agree on consuming `{name}` (grade = 1): consume it in every branch or in none"
))]
pub struct LinearBranchMismatch {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("linear binding `{name}` must be consumed on every path")]
    pub at: SourceSpan,
    #[label("consumed on this branch")]
    pub consumed_at: Option<SourceSpan>,
    pub name: String,
}

/// Blood #4: moving an outer `linear` binding inside a loop or closure.
// r[impl lina.blood4.consumption]
#[derive(Error, Debug, Diagnostic)]
#[error("cannot move outer `linear` value `{name}` {context}")]
#[diagnostic(help(
    "this scope may run zero or many times, so moving outer `{name}` breaks grade = 1 linearity; pass `&{name}` (`inout`) or bind and consume `{name}` locally"
))]
pub struct LinearLoopMove {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("outer linear binding `{name}` moved {context}")]
    pub at: SourceSpan,
    #[label("declared outside here")]
    pub declared_at: Option<SourceSpan>,
    pub name: String,
    pub context: &'static str,
}

/// Invalid `Upgrade<From>` implementation (self-upgrade or wrong signature).
// r[impl lina.cinch5.upgrade]
#[derive(Error, Debug, Diagnostic)]
#[error("invalid `Upgrade` implementation on `{target}`: {reason}")]
pub struct InvalidUpgrade {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{reason}")]
    pub at: SourceSpan,
    pub target: String,
    pub reason: String,
    #[help]
    pub help: String,
}

/// Cycle detected in `Upgrade<From>` migration graph (for example `V1 -> V2 -> V1`).
// r[impl lina.cinch5.upgrade]
#[derive(Error, Debug, Diagnostic)]
#[error("cyclic `Upgrade` migration chain: {chain}")]
#[diagnostic(help(
    "keep `Upgrade<From>` edges acyclic so versioned schemas have a unique forward path"
))]
pub struct UpgradeCycle {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("cycle closes here")]
    pub at: SourceSpan,
    pub chain: String,
}

/// Struct-to-struct `Upgrade<From>` omits a field from `From` without reading it.
// r[impl lina.cinch5.upgrade]
#[derive(Error, Debug, Diagnostic)]
#[error("`Upgrade<{from_name}>` for `{target_name}` silently drops field `{field}`")]
pub struct UpgradeDroppedField {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("field `{field}` from `{from_name}` is absent from `{target_name}` and never read")]
    pub at: SourceSpan,
    pub from_name: String,
    pub target_name: String,
    pub field: String,
    #[help]
    pub help: String,
}

/// Invalid target for deep functional record update (`s with { a.b = v }`).
// r[impl lina.cinch5.deep-update]
#[derive(Error, Debug, Diagnostic)]
#[error("cannot apply `with {{ ... }}` record update to `{ty}`")]
#[diagnostic(help("`with {{ a.b = v }}` updates struct values without mutating them"))]
pub struct InvalidDeepUpdate {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{reason}")]
    pub at: SourceSpan,
    pub ty: String,
    pub reason: String,
}

/// Failure during bounded dependent elaboration (shape index, external zero-copy schema/layout,
/// or grouped relational query output schema).
#[derive(Error, Debug, Diagnostic)]
#[error("{msg}")]
pub struct DependentError {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{label}")]
    pub at: SourceSpan,
    pub msg: String,
    pub label: String,
    #[help]
    pub help: String,
}
