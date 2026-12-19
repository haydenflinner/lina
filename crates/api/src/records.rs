use shared::{
    AdtId, Fx, Literal, Ty,
    units::{Dim, DimTree},
};

/// A per-native literal checker, submitted via `vm::api::NativeValidator` and joined by Rust
/// path (same mechanism as `NativeDoc`). The solver calls it when *every* call argument is a
/// literal: `Ok(())` proves the call can't raise, so a `T!` return narrows to `T`; an `Err`
/// becomes a compile error at the call site -- or inside the offending string argument when
/// the [`LitFault`] says where. Non-literal calls are never validated and keep the honest
/// `T!`.
pub type LitValidator = fn(&[Literal]) -> Result<(), LitFault>;

// r[impl lina.lit.validate]
/// What a literal validator reports: the message, which argument it is about (an index into
/// the literal list the validator saw) and, for a string argument, the char span inside that
/// string the message points at. A bare `String`/`&str` converts (`.into()`, `?`) and points
/// at the call as a whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LitFault {
    pub msg: String,
    pub arg: Option<usize>,
    pub span: Option<(usize, usize)>,
}

impl LitFault {
    /// A fault at char span `span` of string argument `arg`.
    pub fn span(msg: impl Into<String>, arg: usize, span: (usize, usize)) -> Self {
        LitFault {
            msg: msg.into(),
            arg: Some(arg),
            span: Some(span),
        }
    }

    /// A fault at char `at` of the string argument `arg` whose text is `s` -- one char wide,
    /// clamped into the string so a fault at its end (`missing ]`) lands on the last char.
    pub fn in_str(msg: impl Into<String>, arg: usize, s: &str, at: usize) -> Self {
        let n = s.chars().count();
        let a = at.min(n.saturating_sub(1));
        Self::span(msg, arg, (a, (a + 1).min(n.max(1))))
    }

    /// The same fault, attributed to argument `arg` (no span: the whole argument).
    pub fn arg(mut self, arg: usize) -> Self {
        self.arg = Some(arg);
        self
    }

    /// The same fault with its span moved `by` chars to the right -- for a validator that
    /// checks the pieces of a joined spec one at a time.
    pub fn shifted(mut self, by: usize) -> Self {
        if let Some((a, b)) = self.span {
            self.span = Some((a + by, b + by));
        }
        self
    }
}

impl From<String> for LitFault {
    fn from(msg: String) -> Self {
        LitFault {
            msg,
            arg: None,
            span: None,
        }
    }
}

impl From<&str> for LitFault {
    fn from(msg: &str) -> Self {
        msg.to_string().into()
    }
}

/// `(file!(), CARGO_MANIFEST_DIR, line!())` captured at a native's definition site, joined by
/// Rust path the same way `NativeDoc` is (see `vm::api::NativeSrc`). `file` is relative to the
/// workspace root the defining crate compiled under; `manifest` pins that workspace down so a
/// host can reconstruct the absolute path and link the built-in's symbol menu to its source
/// instead of shrugging "no source here".
pub type NativeSrc = (&'static str, &'static str, u32);

pub struct ApiFunction<C> {
    pub name: String,
    pub module: Vec<String>,
    pub parameters: Vec<Option<Ty>>,
    /// Per-slot dimension the checker enforces at call sites, parallel to `parameters`
    /// (`None` = unchecked). Populated from unit-carrying `LinaType`s like `Secs`/`Hz`;
    /// a `DimTree` nests inside container params — `Vec<Px>` checks as `[px]`,
    /// `Vec<(PxX, PxY)>` as `(px↔, px↕)` element-wise.
    pub param_dims: Vec<Option<DimTree>>,
    /// The identifiers the Rust signature gave each parameter, parallel to `parameters`.
    /// Synthesized `arg{i}` names fill in for natives whose signature isn't on record
    /// (`add_described`, or a pruned `NativeMeta` submission -- see `vm::api::NativeMeta`).
    pub param_names: Vec<String>,
    pub return_ty: Option<Ty>,
    /// Dimension of the return value, when it measures something — a
    /// `DimTree` so a `(PxX, PxY)` return can claim `(px↔, px↕)`.
    pub return_dim: Option<DimTree>,
    /// The native's declared side-effect footprint, from a `#[effects(...)]` submission
    /// joined like `doc`. `None` = nobody said — effect inference treats the call as
    /// `Fx::unknown()` so gating peer code fails closed.
    pub effects: Option<Fx>,
    /// Parallel to `parameters` — a `#[consumes(name)]` slot *consumes* the binding
    /// passed to it: the grades pass kills that `DecId` and every later resolve
    /// errors (`x was consumed by f at …`). Only root bindings can be consumed
    /// (fields/elements, globals, and closure-captured or loop-outer decs refuse).
    pub consumes: Vec<bool>,
    /// `#[must_use]` — discarding the return (a bare call statement) warns.
    pub must_use: bool,
    pub doc: String,
    pub validate: Option<LitValidator>,
    pub src: Option<NativeSrc>,
    pub call: C,
}

pub struct ApiMethod<C> {
    pub recv_ty: Ty,
    pub name: String,
    pub parameters: Vec<Option<Ty>>,
    /// Per-slot dimension the checker enforces at call sites, parallel to `parameters`.
    /// Same deal as [`ApiFunction::param_dims`].
    pub param_dims: Vec<Option<DimTree>>,
    /// Same deal as [`ApiFunction::param_names`].
    pub param_names: Vec<String>,
    pub return_ty: Option<Ty>,
    /// Dimension of the return value, when it measures something.
    /// Same deal as [`ApiFunction::return_dim`].
    pub return_dim: Option<DimTree>,
    pub takes_self: bool,
    /// The receiver is mutated by the call -- a `&mut` first param on the Rust side. Set by
    /// matching the registered fn's path against `vm::api::NativeMutates` submissions, the
    /// same way `doc` is joined. The solver reads this to reject mutating a collection while
    /// a `for` loop is iterating it.
    pub mutates_recv: bool,
    /// See [`ApiFunction::effects`] — `None` fails closed in effect inference.
    pub effects: Option<Fx>,
    /// See [`ApiFunction::consumes`] — indices into `parameters` (the receiver
    /// lives in `consumes_recv` instead).
    pub consumes: Vec<bool>,
    /// `#[consumes(self)]` on an `#[lina]` impl method (or a `#[native]`
    /// receiver-param) — `x.close()` kills `x`.
    pub consumes_recv: bool,
    /// See [`ApiFunction::must_use`].
    pub must_use: bool,
    /// The associated fn is a *field constructor*: `Some(map)` where
    /// `map[i]` is the parameter supplying the receiver adt's field `i`
    /// (declared order), so the call *is* the struct literal. The usual
    /// case is inferred — the `#[native]`/`#[lina]` macro sees a body
    /// that only packs its params (`Self { x, y }`) — while `#[ctor]`
    /// declares the positional contract (`map[i] = i`) for a fn whose
    /// body it can't see. A `T::f(const…)` call then reduces at solve
    /// to the struct literal, so a `const` may hold one. Never a fn
    /// that computes — `Spline::new` re-solves its knots and stays a
    /// runtime call.
    pub ctor: Option<Vec<u8>>,
    pub doc: String,
    pub validate: Option<LitValidator>,
    pub src: Option<NativeSrc>,
    pub call: C,
}

pub struct ApiConstant {
    pub name: String,
    pub module: Vec<String>,
    /// `Some` makes this an associated constant on that receiver instead of a free one.
    pub recv_ty: Option<Ty>,
    pub ty: Ty,
    pub value: Literal,
    /// A quantity the constant measures (`PI` is `rad`), independent of `ty`:
    /// the runtime value stays a bare count, the solver reads the dimension.
    pub dim: Option<shared::units::Dim>,
    pub doc: String,
}

/// Target of a compiler-native `@alias("...")` or `@glyph("...")` link.
#[derive(Debug, Clone, PartialEq)]
pub enum NameLinkTarget {
    /// Free function or constant inside `module` (empty = prelude/top-level).
    Free { module: Vec<String>, name: String },
    /// Method or associated item on `recv_ty`.
    Method { recv_ty: Ty, name: String },
}

/// One registered weak `@alias("...")` or peer `@glyph("...")` pointing
/// directly at a canonical library declaration (zero wrapper functions).
#[derive(Debug, Clone, PartialEq)]
pub struct NameLink {
    /// Alternate spelling (VS-16 preserved for display; normalized on lookup).
    pub spelling: String,
    /// `true` for peer `@glyph("...")`; `false` for weak directional `@alias("...")`.
    pub is_glyph: bool,
    /// Canonical target in the library.
    pub target: NameLinkTarget,
}

pub enum ApiEntry<C> {
    Function(ApiFunction<C>),
    Method(ApiMethod<C>),
    Constant(ApiConstant),
}

pub struct ApiAdt {
    pub name: String,
    pub module: Vec<String>,
    pub kind: ApiAdtKind,
    pub adt_id: AdtId,
    pub doc: String,
    pub variants: Vec<ApiVariant>,
    /// `Api::add_bin_op`/`add_unary_op` set this — the solver accepts infix
    /// and unary ops on the type and defers the operand shapes to runtime.
    pub op_overloads: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ApiAdtKind {
    Enum,
    Struct,
}

pub struct ApiVariant {
    pub name: String,
    pub layout_id: AdtId,
    pub doc: String,
    pub fields: ApiVariantFields,
}

pub enum ApiVariantFields {
    Unit,
    Tuple(Vec<Ty>),
    /// `(name, ty, dim)` — `dim` carries the field's dimension for the
    /// units pass (`None` = unchecked), populated from unit-carrying
    /// `LinaType`s like `Secs`/`Px` the same way `param_dims` is.
    Named(Vec<(String, Ty, Option<Dim>)>),
}
