use crate::{AdtId, UsageGrade};
use indexmap::IndexMap;
use itertools::Itertools;

crate::id!(pub Vid, pub PactId, pub ParamId, pub AliasId);

impl Vid {
    pub const UNKNOWN: Vid = Vid(u32::MAX);
}

/// Prefix used by the Display impls for [Ty::Vid] and [Ty::Anon]. Diagnostic emitters scan rendered
/// messages for this token; if they see it, an unresolved/internal type leaked into something
/// user-facing -- a real mimas bug, not the user's fault. See [INTERNAL_TY_LEAK_NOTE].
pub const INTERNAL_TY_MARKER: &str = "?mimas<";

/// Every type that mimas works off of. Check the [book](https://mim.as/reference/basic-types.html)
/// for more details.
#[derive(Debug, Clone, Default)]
pub enum Ty {
    /// The unit type, written `()`: truly nothing, the result of an expression that was never
    /// going to hand back a value. An empty block, a `for` loop, and a function with no return all
    /// yield `()`. This is not [Ty::Null], where there _could_ be a value but right now there
    /// isn't.
    ///
    /// ```mimas
    /// let a = {}; // `{}` yields nothing, so `a` is `()`.
    /// ```
    ///
    /// See more in the [book](https://mim.as/reference/special-types.html#unit--).
    #[default]
    Unit,
    /// The never type, written `!`: the type of an expression that diverges, meaning no code can
    /// run after it. It arises from `return`, `panic`, `todo`, and a `loop {}` that never breaks.
    /// Because a diverging branch can never actually supply a value, `!` coerces into any type.
    ///
    /// ```mimas
    /// let a: int = if foo() {
    ///     1
    /// } else {
    ///     return; // `return` is `!`, so it fits where an `int` is expected
    /// };
    /// ```
    ///
    /// See more in the [book](https://mim.as/reference/special-types.html#never--).
    Never,
    /// The type of `null`: there _could_ be a value, but right now there isn't. It only lives
    /// behind a [Ty::Option] -- where it meets another type, the two settle on that type's option,
    /// so `[0, null]` is `[int?]`.
    ///
    /// See more in the [book](https://mim.as/reference/options.html#creating-options).
    Null,
    /// `true` or `false`. Comparisons and logical operators produce `bool`s, and conditions in
    /// `if`, `while`, and friends must be `bool`.
    ///
    /// See more in the [book](https://mim.as/reference/basic-types.html#booleans).
    Bool,
    /// A 64-bit signed integer, an `i64` at runtime. Arithmetic is checked: overflowing the range
    /// is a runtime error rather than silently wrapping.
    ///
    /// See more in the [book](https://mim.as/reference/basic-types.html#integers).
    Int,
    /// A 64-bit IEEE-754 floating-point number, an `f64` at runtime. An `int` combined with a
    /// `float` is promoted, so the result is a `float`, and `/` yields a `float` even between two
    /// `int`s.
    ///
    /// See more in the [book](https://mim.as/reference/basic-types.html#floats).
    Float,
    /// Text is always `str`. There's no split between Rust's `&str` and `String`, and no separate
    /// character type -- a single character is a one-character `str`. All strings are interned in
    /// the garbage collector.
    ///
    /// See more in the [book](https://mim.as/reference/basic-types.html#strings).
    Str,
    /// A value of statically unknown shape — the payload side of a `raise`
    /// (`absolve`'s handler binds `e: any` since a `raise` can carry
    /// anything). `T` fulfills `any`; `any` fulfills only `any` — `match`
    /// narrows it with runtime probes before treating it as something
    /// concrete.
    Any,
    /// A type variable: a type the solver hasn't narrowed yet. None should remain by the end of a
    /// successful compilation.
    Vid(Vid),
    /// A slot in a native signature that stands for one type, whichever it turns out to be at each
    /// call. Native signatures can't declare [Ty::Param]s, but still need to express things like
    /// "the value pushed must match the array's element type." Scripts can't write these; the host
    /// does, through `vm::anon`, whose `T`, `U`, `V`, and `W` are slots 0 through 3.
    ///
    /// ```rust,ignore
    /// #[mimas]
    /// fn push(arr: &mut Vec<anon::T<'gc>>, value: anon::T<'gc>) {
    ///     arr.push(value);
    /// }
    /// ```
    ///
    /// Notice that both the inner type of the `Vec` and the type of `value` are `anon::T`. This is
    /// what makes it different from an any-type -- the `T` enforces that they are the _same_ type,
    /// regardless of what they may be. Slots are local to their call: the solver swaps each one for
    /// a fresh [Ty::Vid], so an `anon::T` in one function has no relation to one in another.
    ///
    /// See more in the [book](https://mim.as/extension/working-with-types.html#anonymous-types).
    Anon(u32),
    /// A declared type parameter of a generic `fn`/`struct`/`enum`/`impl` -- the `T` in
    /// `fn map<T>(xs: [T]) -> [T]`. Params are rigid: inside the generic body one only unifies
    /// with itself (a [Ty::Vid] may still bind to it), which is what makes `fn f<T>(x: T) -> int
    /// { x }` an error. At every *use* of the generic item the checker substitutes each param
    /// with a fresh vid, so two call sites can instantiate it differently. Each `ParamId` is
    /// globally unique to one declared parameter, so `T` in `map` can never collide with `T`
    /// somewhere else.
    Param(ParamId),
    /// An ordered sequence of values that all share one type, like a `Vec` in Rust.
    /// Written `[T]` when the [Len] is `Unknown` (a growable list), or `[T; n]` when
    /// it's `Const` (an exact-length value -- pushing to one is a compile error).
    ///
    /// See more in the [book](https://mim.as/reference/collections/arrays.html).
    Array(Box<Ty>, Len),
    /// A hash map from keys of one type to values of one type, like a `HashMap<K, V>` in Rust:
    /// the key type first, then the value type. Written `{V}` for string keys, `{K: V}` for any
    /// other key type (an int, bool, dec, float, tuple or plain struct; the checker refuses a
    /// list, dict, function or `()` as a key). Any key might be absent, so indexing one yields `V?`.
    ///
    /// See more in the [book](https://mim.as/reference/collections/dictionaries.html).
    Dict(Box<Ty>, Box<Ty>),
    /// A fixed-length, heterogeneous sequence. Written as a parenthesized list, like `(int, str)`.
    ///
    /// See more in the [book](https://mim.as/reference/collections/tuples.html).
    Tuple(Vec<Ty>),
    /// Anything callable: a top-level `fn`, a method or associated function from an `impl` block,
    /// a closure, a native, or a tuple struct's constructor. Written `(A, B) -> R`.
    ///
    /// See more in the [book](https://mim.as/reference/functions.html).
    Fn(FnHeader),
    /// A user-defined type: a `struct` (a product type) or an `enum` (a sum type). Modules are
    /// adts internally too, flagged `IS_MODULE`. The `Vec<Ty>` is the adt's type arguments --
    /// empty for non-generic types, or the instantiation of a generic one (`List<int>`). A
    /// generic adt *definition* is stored with its own [Ty::Param]s as the args.
    ///
    /// See more in the [book](https://mim.as/reference/types.html).
    Adt(AdtId, Vec<Ty>),
    /// A value that is either `T` or `null`, written `T?`. There's no option of an option: a `T??`
    /// flattens to `T?`.
    ///
    /// See more in the [book](https://mim.as/reference/options.html).
    Option(Box<Ty>),
    /// A recoverable failure, written `T!`: either a success carrying `T`, or an error produced by
    /// `raise`. The error is always a `str` for now.
    ///
    /// See more in the [book](https://mim.as/reference/error-handling.html#results).
    Result(Box<Ty>),
    /// `Self` inside an `impl` block: the adt being implemented. References to an adt within its
    /// own impl items are rewritten to this by `filter_adt`, and it's otherwise interchangeable
    /// with a [Ty::Adt] of the same id. Carries type args exactly like `Adt`, so `Self` inside
    /// `impl List` is `List<T>`.
    ///
    /// See more in the [book](https://mim.as/reference/types/structs.html#methods-and-associated-items).
    Identity(AdtId, Vec<Ty>),
    /// A pact bound: any value whose type implements every pact listed. Written as a pact's name,
    /// or several joined with `+` (`Named + Aged`). The concrete type isn't known statically, so
    /// method calls through a bound dispatch at runtime.
    ///
    /// See more in the [book](https://mim.as/reference/pacts.html).
    Pacts(Vec<PactId>),
    /// A closed union of runtime-distinguishable member types. A value is stored
    /// exactly as its member is stored; the union itself has no runtime wrapper.
    Union(Vec<Ty>),
    /// A recursive type-alias reference. Aliases are transparent: this node only
    /// remains where expanding it at once would recurse forever, and the solver
    /// unfolds it lazily while checking.
    Alias(AliasId, Vec<Ty>),
    /// `Self` inside a pact: the implementing type, whichever one it turns out to be. Unlike
    /// `Pacts`, two skolems of the same pact are known to be the *same* type, which is what lets
    /// `fn plus(self, other: Self)` mean "same type as the receiver" rather than "any implementer".
    /// It never leaves the pact it belongs to: impl checks substitute the impl target, and calls
    /// through a bound widen it back to the bound.
    Skolem(PactId),
    /// Higher-kinded type application `F<A>` or `Self<A>`, where the head is a
    /// type-constructor parameter (`Ty::Param`), higher-kinded pact `Self`
    /// (`Ty::Skolem`), or an unresolved constructor variable (`Ty::Vid`). Beta-
    /// reduces to `Ty::Adt(id, args)` via [`Ty::apply`] once the head settles to
    /// a concrete type constructor.
    App(Box<Ty>, Vec<Ty>),
    /// Granule quantitative usage-graded type (`T use 1`, `T use 0..1`, `□r T`).
    /// Carries an opt-in usage interval `lo..hi` directly inside `Ty`; unannotated
    /// types remain unwrapped (`0..∞` unrestricted).
    Graded(Box<Ty>, UsageGrade),
}

/// What the type knows about an array's length. `Unknown` is the growable `[T]` a
/// literal or bare annotation produces; `Const(n)` is the exact-length `[T; n]` an
/// annotation pins. The checker uses the distinction to accept
/// `f([[1, 2], [3, 4]])` into `f(m: [int; 2, 2])` statically, to reject `push`/`pop`
/// on a fixed array, and to emit a runtime check wherever a growable value meets a
/// sized slot it can't prove.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Len {
    /// A growable `[T]`, or a length the checker doesn't know.
    #[default]
    Unknown,
    /// Exactly this many elements; the length is part of the type's contract.
    Const(usize),
}

impl PartialEq for Ty {
    fn eq(&self, other: &Self) -> bool {
        match (self, other) {
            (Self::Vid(l), Self::Vid(r)) => l == r,
            (Self::Anon(l), Self::Anon(r)) => l == r,
            (Self::Array(l, ll), Self::Array(r, rl)) => l == r && ll == rl,
            (Self::Dict(lk, l), Self::Dict(rk, r)) => lk == rk && l == r,
            (Self::Tuple(l), Self::Tuple(r)) => l == r,
            (Self::Fn(l), Self::Fn(r)) => l == r,
            (Self::Option(l), Self::Option(r)) => l == r,
            (Self::Result(l), Self::Result(r)) => l == r,
            (Self::Adt(l, la), Self::Adt(r, ra)) => l == r && la == ra,
            (Self::Identity(l, la), Self::Identity(r, ra)) => l == r && la == ra,
            (Self::Pacts(l), Self::Pacts(r)) => l == r,
            (Self::Skolem(l), Self::Skolem(r)) => l == r,
            (Self::App(lh, la), Self::App(rh, ra)) => lh == rh && la == ra,
            (Self::Graded(lt, lg), Self::Graded(rt, rg)) => lt == rt && lg == rg,
            (Self::Param(l), Self::Param(r)) => l == r,
            (Self::Alias(l, la), Self::Alias(r, ra)) => l == r && la == ra,
            (Self::Union(l), Self::Union(r)) => {
                l.len() == r.len() && l.iter().all(|m| r.contains(m))
            }
            _ => core::mem::discriminant(self) == core::mem::discriminant(other),
        }
    }
}

impl From<Vid> for Ty {
    fn from(value: Vid) -> Self {
        Ty::Vid(value)
    }
}

impl Ty {
    /// Builds a union, flattening nested unions and dropping repeated members.
    /// A one-member union is that member: no wrapper type exists to preserve.
    pub fn union(members: Vec<Ty>) -> Ty {
        let mut flat = Vec::new();
        for member in members {
            match member {
                Ty::Union(inner) => flat.extend(inner),
                other => flat.push(other),
            }
        }
        let mut out: Vec<Ty> = Vec::new();
        for member in flat {
            if !out.contains(&member) {
                out.push(member);
            }
        }
        match out.len() {
            0 => Ty::Union(out),
            1 => out.pop().unwrap(),
            _ => Ty::Union(out),
        }
    }

    /// Builds a pact bound, normalized to a sorted, deduped set so equality is order-insensitive.
    pub fn pacts(mut pacts: Vec<PactId>) -> Ty {
        pacts.sort_by_key(|p| p.index());
        pacts.dedup();
        Ty::Pacts(pacts)
    }

    /// Wrap `inner` with an opt-in usage grade. Unrestricted (`0..∞`) erases to
    /// `inner`; nested graded types flatten by semiring multiplication
    /// (`grade.necessity.flatten`).
    pub fn graded(inner: Ty, grade: UsageGrade) -> Ty {
        if grade.is_unrestricted() {
            return inner;
        }
        match inner {
            Ty::Graded(base, inner_grade) => Ty::Graded(base, grade.mul(inner_grade)),
            other => Ty::Graded(Box::new(other), grade),
        }
    }

    /// Strip any outer [`Ty::Graded`] wrapper to reach the underlying value type.
    pub fn ungraded(&self) -> &Ty {
        let mut cur = self;
        while let Ty::Graded(inner, _) = cur {
            cur = inner;
        }
        cur
    }

    /// Return the outer usage grade attached to this type, if any.
    pub fn usage_grade(&self) -> Option<UsageGrade> {
        match self {
            Ty::Graded(_, g) => Some(*g),
            _ => None,
        }
    }

    /// The pacts a value of this type is known to implement without knowing its concrete type: a
    /// bound's pacts, or the one pact a `Self` belongs to.
    pub fn as_pacts(&self) -> Option<Vec<PactId>> {
        match self.ungraded() {
            Ty::Pacts(pacts) => Some(pacts.clone()),
            Ty::Skolem(pact) => Some(vec![*pact]),
            _ => None,
        }
    }

    pub fn as_single_pact(&self) -> Option<PactId> {
        match self.ungraded() {
            Ty::Pacts(pacts) if pacts.len() == 1 => Some(pacts[0]),
            _ => None,
        }
    }

    /// A non-generic adt reference: `Ty::adt(id)` is `Ty::Adt(id, vec![])`.
    pub fn adt(id: AdtId) -> Ty {
        Ty::Adt(id, vec![])
    }

    /// A growable `[elem]` -- the array type any unsized context wants.
    /// `{V}`: string keys to `value`.
    pub fn dict(value: Ty) -> Ty {
        Ty::Dict(Box::new(Ty::Str), Box::new(value))
    }

    /// `{K: V}`.
    pub fn dict_of(key: Ty, value: Ty) -> Ty {
        Ty::Dict(Box::new(key), Box::new(value))
    }

    pub fn array(elem: Ty) -> Ty {
        Ty::Array(Box::new(elem), Len::Unknown)
    }

    /// A fixed `[elem; n]`.
    pub fn sized_array(elem: Ty, n: usize) -> Ty {
        Ty::Array(Box::new(elem), Len::Const(n))
    }

    /// The fixed extent at each array level, outermost first, stopping where the
    /// type stops being an array. `[f32; 4, 8]` is `[Some(4), Some(8)]`, `[f32]` is
    /// `[None]`, and `[[f32; 8]]` is `[None, Some(8)]` -- a `None` level is a
    /// growable layer between pinned ones.
    pub fn fixed_dims(&self) -> Vec<Option<usize>> {
        let mut dims = vec![];
        let mut ty = self.ungraded();
        while let Ty::Array(inner, len) = ty {
            dims.push(match len {
                Len::Const(n) => Some(*n),
                Len::Unknown => None,
            });
            ty = inner.ungraded();
        }
        dims
    }

    /// A generic adt applied to `args`: `Ty::Adt(id, args)`.
    pub fn app(id: AdtId, args: Vec<Ty>) -> Ty {
        Ty::Adt(id, args)
    }

    /// Apply a higher-kinded type constructor `head` to `args`, beta-reducing
    /// immediately when `head` is a bare `Adt` or `Identity`.
    pub fn apply(head: Ty, args: Vec<Ty>) -> Ty {
        if args.is_empty() {
            return head;
        }
        match head {
            Ty::Adt(id, existing) if existing.is_empty() => Ty::Adt(id, args),
            Ty::Identity(id, existing) if existing.is_empty() => Ty::Identity(id, args),
            other => Ty::App(Box::new(other), args),
        }
    }

    pub fn as_adt(&self) -> Option<&AdtId> {
        match self.ungraded() {
            Ty::Identity(adt, _) | Ty::Adt(adt, _) => Some(adt),
            _ => None,
        }
    }

    /// The adt and its type arguments, for sites that substitute them into field/variant types.
    pub fn applied(&self) -> Option<(AdtId, &[Ty])> {
        match self.ungraded() {
            Ty::Identity(adt, args) | Ty::Adt(adt, args) => Some((*adt, args)),
            _ => None,
        }
    }

    pub fn is_numeric(&self) -> bool {
        matches!(self.ungraded(), Ty::Float | Ty::Int)
    }

    /// Whether `self` mentions a declared type parameter (`Ty::Param`) anywhere. Used to skip
    /// the instantiation pass on non-generic types -- most types short-circuit immediately.
    pub fn contains_params(&self) -> bool {
        match self {
            Ty::Param(_) => true,
            Ty::Array(inner, _)
            | Ty::Option(inner)
            | Ty::Result(inner)
            | Ty::Graded(inner, _) => inner.contains_params(),
            Ty::Dict(k, v) => k.contains_params() || v.contains_params(),
            Ty::Tuple(members) => members.iter().any(Ty::contains_params),
            Ty::Fn(h) => {
                h.parameters.iter().any(|p| p.ty.contains_params()) || h.return_ty.contains_params()
            }
            Ty::Adt(_, args) | Ty::Identity(_, args) | Ty::Alias(_, args) => {
                args.iter().any(Ty::contains_params)
            }
            Ty::App(head, args) => head.contains_params() || args.iter().any(Ty::contains_params),
            Ty::Union(members) => members.iter().any(Ty::contains_params),
            _ => false,
        }
    }

    /// Whether a pact's `Self` appears anywhere in this type, however deeply nested.
    pub fn contains_skolem(&self) -> bool {
        match self {
            Ty::Skolem(_) => true,
            Ty::Array(inner, _)
            | Ty::Option(inner)
            | Ty::Result(inner)
            | Ty::Graded(inner, _) => inner.contains_skolem(),
            Ty::Dict(k, v) => k.contains_skolem() || v.contains_skolem(),
            Ty::Tuple(members) => members.iter().any(Ty::contains_skolem),
            Ty::Fn(h) => {
                h.parameters.iter().any(|p| p.ty.contains_skolem()) || h.return_ty.contains_skolem()
            }
            Ty::Adt(_, args) | Ty::Identity(_, args) | Ty::Alias(_, args) => {
                args.iter().any(Ty::contains_skolem)
            }
            Ty::App(head, args) => head.contains_skolem() || args.iter().any(Ty::contains_skolem),
            Ty::Union(members) => members.iter().any(Ty::contains_skolem),
            Ty::Unit
            | Ty::Never
            | Ty::Null
            | Ty::Bool
            | Ty::Int
            | Ty::Float
            | Ty::Str
            | Ty::Any
            | Ty::Vid(_)
            | Ty::Anon(_)
            | Ty::Param(_)
            | Ty::Pacts(_) => false,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Pact {
    pub name: String,
    /// Pacts this one requires (`pact A: B`): every implementer of `A` must
    /// also implement each entry, and their members are reachable through an
    /// `A` bound. Filled by `resolve_pending_impls`, so empty until then.
    pub requires: Vec<PactId>,
    /// Higher-kinded `Self` arity: `0` for ordinary pacts, `1` for `pact Functor<_>`.
    pub self_arity: usize,
    pub functions: IndexMap<String, (FnHeader, Option<Ty>)>,
    pub constants: IndexMap<String, Ty>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct FnParam {
    /// Source-level name when available (fn definitions). `None` for closures, natives,
    /// and types derived purely by inference where there's no declaration to read.
    pub name: Option<String>,
    pub ty: Ty,
    pub has_default: bool,
    /// Optional usage grade declared on this parameter (from `x: T use r` or
    /// `#[grade(x, "r")]`). `None` means unrestricted (`0..∞`).
    pub grade: Option<UsageGrade>,
}

impl FnParam {
    pub fn new(name: Option<String>, ty: Ty, has_default: bool) -> Self {
        let grade = ty.usage_grade();
        Self {
            name,
            ty,
            has_default,
            grade,
        }
    }

    pub fn with_grade(
        name: Option<String>,
        ty: Ty,
        has_default: bool,
        grade: Option<UsageGrade>,
    ) -> Self {
        let grade = grade.or_else(|| ty.usage_grade());
        Self {
            name,
            ty,
            has_default,
            grade,
        }
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct FnHeader {
    pub parameters: Vec<FnParam>,
    pub return_ty: Box<Ty>,
    pub is_method: bool,
    /// Synthesized by the solver when a tuple-struct name is used as a value (`let make = Foo;`).
    /// IR consults it to lower calls to `NewInstance` instead of `CallDirect` on a body that
    /// doesn't exist.
    pub is_ctor: bool,
}

impl FnHeader {
    pub fn new(parameters: Vec<FnParam>, return_ty: Ty, is_method: bool) -> Self {
        Self {
            parameters,
            return_ty: Box::new(return_ty),
            is_method,
            is_ctor: false,
        }
    }

    pub fn ctor(self) -> Self {
        Self {
            is_ctor: true,
            ..self
        }
    }
}

impl FnHeader {
    /// The header as a type, e.g. `(int, str) -> bool`.
    pub fn display(&self, names: &dyn TyNames) -> String {
        let params = self
            .parameters
            .iter()
            .map(|p| p.ty.display(names))
            .join(", ");
        format!("({params}) -> {}", self.return_ty.display(names))
    }

    /// The header as it would be declared, e.g. `fn bar(self, fizz: int) -> Self`. `takes_self`
    /// covers natives, whose receiver isn't in their parameters.
    pub fn signature(&self, name: &str, takes_self: bool, names: &dyn TyNames) -> String {
        let mut parameters = Vec::new();
        if takes_self && !self.is_method {
            parameters.push("self".to_owned());
        }
        for (i, param) in self.parameters.iter().enumerate() {
            if i == 0 && self.is_method {
                parameters.push("self".to_owned());
                continue;
            }
            let name = param.name.as_deref().unwrap_or("_");
            parameters.push(format!("{name}: {}", param.ty.display(names)));
        }
        let mut text = format!("fn {name}({})", parameters.join(", "));
        if *self.return_ty != Ty::Unit {
            text.push_str(&format!(" -> {}", self.return_ty.display(names)));
        }
        text
    }
}

#[mutants::skip]
impl std::fmt::Display for FnHeader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(&self.display(&ThreadNames))
    }
}

/// Where adt, pact and type-param names come from when a type is printed. The solver's tables
/// implement this, as do the names it registered on the current thread (what `Display` uses).
pub trait TyNames {
    fn adt(&self, id: AdtId) -> Option<String>;
    fn pact(&self, id: PactId) -> Option<String>;
    fn param(&self, id: ParamId) -> Option<String>;
    fn alias(&self, _id: AliasId) -> Option<String> {
        None
    }
}

/// The names the solver registered on this thread.
pub struct ThreadNames;

impl TyNames for ThreadNames {
    fn alias(&self, id: AliasId) -> Option<String> {
        TY_NAMES
            .with_borrow(|(_, _, _, aliases)| aliases.get(id.index()).filter(|n| !n.is_empty()).cloned())
    }
    fn adt(&self, id: AdtId) -> Option<String> {
        TY_NAMES.with_borrow(|(adts, _, _, _)| adts.get(id.index()).filter(|n| !n.is_empty()).cloned())
    }

    fn pact(&self, id: PactId) -> Option<String> {
        TY_NAMES
            .with_borrow(|(_, pacts, _, _)| pacts.get(id.index()).filter(|n| !n.is_empty()).cloned())
    }

    fn param(&self, id: ParamId) -> Option<String> {
        TY_NAMES
            .with_borrow(|(_, _, params, _)| params.get(&id.index()).filter(|n| !n.is_empty()).cloned())
    }
}

// `Display` has no way to reach the solver's tables, so the solver mirrors adt/pact/param names
// into this thread-local as it allocates them -- the alternative is `<adt>` placeholders in
// every type error. Adt and pact ids are small dense indices. A param id is its ident's
// `NodeId`, which a process-wide counter mints and never resets, so params are keyed sparsely:
// a dense `Vec` indexed by it grew to the counter's value (24 bytes per node ever parsed on
// any thread), 3 GB per thread after a few thousand compiles in one process.
thread_local! {
    static TY_NAMES: std::cell::RefCell<(Vec<String>, Vec<String>, std::collections::HashMap<usize, String>, Vec<String>)> =
        std::cell::RefCell::new((Vec::new(), Vec::new(), std::collections::HashMap::new(), Vec::new()));
}

pub fn name_adt(index: usize, name: &str) {
    TY_NAMES.with_borrow_mut(|(adts, _, _, _)| {
        if adts.len() <= index {
            adts.resize(index + 1, String::new());
        }
        adts[index] = name.to_string();
    });
}

pub fn name_pact(index: usize, name: &str) {
    TY_NAMES.with_borrow_mut(|(_, pacts, _, _)| {
        if pacts.len() <= index {
            pacts.resize(index + 1, String::new());
        }
        pacts[index] = name.to_string();
    });
}

pub fn name_alias(index: usize, name: &str) {
    TY_NAMES.with_borrow_mut(|(_, _, _, aliases)| {
        if aliases.len() <= index {
            aliases.resize(index + 1, String::new());
        }
        aliases[index] = name.to_string();
    });
}

pub fn name_param(index: usize, name: &str) {
    TY_NAMES.with_borrow_mut(|(_, _, params, _)| {
        params.insert(index, name.to_string());
    });
}

impl Ty {
    /// The type as the user would write it, with adt and pact names looked up in `names`.
    pub fn display(&self, names: &dyn TyNames) -> String {
        match self {
            Ty::Unit => "()".into(),
            Ty::Never => "!".into(),
            Ty::Null => "null".into(),
            Ty::Bool => "bool".into(),
            Ty::Int => "int".into(),
            Ty::Float => "float".into(),
            Ty::Str => "str".into(),
            Ty::Any => "any".into(),
            Ty::Array(ty, Len::Unknown) => format!("[{}]", ty.display(names)),
            // adjacent fixed levels flatten back to the `[f32; 4, 8]` spelling
            Ty::Array(ty, Len::Const(n)) => {
                let mut dims = vec![*n];
                let mut elem = ty.as_ref();
                while let Ty::Array(inner, Len::Const(d)) = elem {
                    dims.push(*d);
                    elem = inner;
                }
                format!("[{}; {}]", elem.display(names), dims.iter().join(", "))
            }
            Ty::Dict(k, v) if **k == Ty::Str => format!("{{{}}}", v.display(names)),
            Ty::Dict(k, v) => format!("{{{}: {}}}", k.display(names), v.display(names)),
            Ty::Tuple(members) => {
                format!("({})", members.iter().map(|v| v.display(names)).join(", "))
            }
            Ty::Fn(h) => h.display(names),
            // both vids and anons mark "an internal type slot that should have been resolved
            // before reaching a user-visible message". the shared `?mimas<...>` prefix lets the
            // diag emitter recognize either as a leak and attach an explanatory note.
            Ty::Vid(vid) => format!("{INTERNAL_TY_MARKER}T{}>", vid.index()),
            Ty::Anon(n) => format!("{INTERNAL_TY_MARKER}A{n}>"),
            Ty::Param(id) => names
                .param(*id)
                .unwrap_or_else(|| format!("T{}", id.index())),
            // `Identity` prints `Self` only for the bare self type -- `LL<T>`
            // vs `LL<int>` must not collapse to `Self` vs `Self`.
            Ty::Identity(aid, args) if args.is_empty() => "Self".into(),
            Ty::Identity(aid, args) => match names.adt(*aid) {
                Some(name) => format!(
                    "{name}<{}>",
                    args.iter().map(|a| a.display(names)).join(", ")
                ),
                None => format!("Self<{}>", args.iter().map(|a| a.display(names)).join(", ")),
            },
            Ty::Skolem(_) => "Self".into(),
            Ty::App(head, args) => format!(
                "{}<{}>",
                head.display(names),
                args.iter().map(|a| a.display(names)).join(", ")
            ),
            Ty::Adt(id, args) => match names.adt(*id) {
                // module adts are spelled `<module:foo>` internally
                Some(name) => match name
                    .strip_prefix("<module:")
                    .and_then(|r| r.strip_suffix('>'))
                {
                    Some(module) => format!("module `{module}`"),
                    None if args.is_empty() => name,
                    None => format!(
                        "{name}<{}>",
                        args.iter().map(|a| a.display(names)).join(", ")
                    ),
                },
                None => "<adt>".into(),
            },
            Ty::Union(members) => members.iter().map(|m| m.display(names)).join(" | "),
            Ty::Alias(id, args) => match names.alias(*id) {
                Some(name) if args.is_empty() => name,
                Some(name) => format!("{name}<{}>", args.iter().map(|a| a.display(names)).join(", ")),
                None => "<type>".into(),
            },
            Ty::Option(inner) if matches!(inner.as_ref(), Ty::Union(_)) => {
                format!("({})?", inner.display(names))
            }
            Ty::Option(inner) => format!("{}?", inner.display(names)),
            Ty::Result(inner) => format!("{}!", inner.display(names)),
            Ty::Graded(inner, grade) => format!("{} use {}", inner.display(names), grade),
            Ty::Pacts(ids) => ids
                .iter()
                .map(|p| names.pact(*p))
                .collect::<Option<Vec<_>>>()
                .map(|names| names.join(" + "))
                .unwrap_or_else(|| "<pacts>".into()),
        }
    }
}

#[mutants::skip]
impl std::fmt::Display for Ty {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.pad(&self.display(&ThreadNames))
    }
}

#[cfg(test)]
mod thread_names_tests {
    use super::*;

    /// A param id is a `NodeId`, minted by a counter that only grows in a
    /// long-lived process (an eval worker, a fuzzer). Naming one must cost
    /// its own entry, not a table as long as the id.
    #[test]
    fn a_param_name_at_a_huge_node_id_is_one_entry() {
        // a dense table indexed by this id is 1.2 GB of `String`s; panic_fuzz
        // reached ids past 100 million in one process
        let id: u32 = 50_000_000;
        name_param(id as usize, "T");
        assert_eq!(ThreadNames.param(ParamId::from(id)).as_deref(), Some("T"));
        TY_NAMES.with_borrow(|(_, _, params, _)| assert!(params.len() < 1000, "{} entries", params.len()));
    }
}
