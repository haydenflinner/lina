use crate::{
    Error, Solver,
    components::{AdtFlags, Len, Ty, TyExt, Vid},
    errors::{NullMismatch, OptionMismatch, TypeMismatch},
};
use shared::Location;

/// `null` against a settled, definitely-non-optional type — the
/// mismatch gets its own `?`-advice wording wherever it can appear
/// (bind, argument, return, pattern).
fn never_null(nullish: &Ty, other: &Ty) -> Option<String> {
    (matches!(nullish, Ty::Null)
        && !matches!(
            other,
            Ty::Option(_) | Ty::Null | Ty::Any | Ty::Never | Ty::Vid(_)
        ))
    .then(|| other.to_string())
}

/// `T?` found where a settled non-optional type was required — the
/// writer has an option they never unwrapped, so the mismatch names
/// the `!`/`?` spellings instead of only the two types.
// r[impl lina.option.access]
fn unwrapped_option(found: &Ty, expected: &Ty) -> Option<String> {
    (matches!(found, Ty::Option(_))
        && !matches!(
            expected,
            Ty::Option(_) | Ty::Null | Ty::Any | Ty::Never | Ty::Vid(_)
        ))
    .then(|| found.to_string())
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Mode {
    /// A value flowing into a written slot: union members may inject into a
    /// union. Type-constructor arguments use `Exact` so `[Car]` is not a
    /// `[Car | Truck]` merely because `Car` is a member.
    Inject,
    Exact,
}

pub(crate) struct Unification;
impl Unification {
    pub(crate) fn unify(
        ty: &mut Ty,
        rule: &mut Ty,
        solver: &Solver,
    ) -> Result<Substitution, UnificationError> {
        #[cfg(feature = "logging")]
        println!("{}", crate::utils::Printer::ty_unification(ty, rule));

        // The mismatch's text renders both types, which a successful unify
        // (the vast majority, recursing through every type argument) must
        // not pay for: the match below reports a bare `()` and the text is
        // written only once it is an error.
        match Self::unify_inner(ty, rule, solver) {
            Ok(sub) => Ok(sub),
            Err(()) => Err(UnificationError {
                found: ty.to_string(),
                expected: rule.to_string(),
                never_null: never_null(ty, rule).or_else(|| never_null(rule, ty)),
                option: unwrapped_option(ty, rule),
            }),
        }
    }

    /// Every member of `found` fits one member of the expected union. The
    /// independent member proofs still return their substitutions: a generic
    /// union member (`Box<T>` in `Box<T> | str`) otherwise accepted the value
    /// while leaving `T` unbound.
    fn union_fits(found: &Ty, expected: &[Ty], solver: &Solver) -> Option<Substitution> {
        let found_members: Vec<Ty> = match found {
            Ty::Union(ms) => ms.clone(),
            other => vec![other.clone()],
        };
        let mut out = Substitution::None;
        for found in found_members {
            // An erased injection must not infer different types when a
            // union is reordered. Prefer a proof requiring no bindings. If
            // all paths constrain inference, require agreement before commit.
            if expected.contains(&found) {
                continue;
            }
            let mut winner = None;
            let mut ambiguous = false;
            for target in expected {
                let Ok(proof) = Self::unify_mode(
                    &mut found.clone(), &mut target.clone(), solver, Mode::Inject,
                ) else { continue };
                let bindings = match proof {
                    Substitution::None => vec![],
                    Substitution::Single(v, ty) => vec![(v, ty)],
                    Substitution::Multi(bs) => bs,
                };
                if bindings.is_empty() {
                    winner = Some(bindings);
                    ambiguous = false;
                    break;
                }
                if let Some(previous) = &winner {
                    ambiguous |= previous != &bindings;
                } else {
                    winner = Some(bindings);
                }
            }
            if ambiguous {
                return None;
            }
            out = out.combo(Substitution::Multi(winner?));
        }
        Some(out)
    }

    fn unify_inner(ty: &mut Ty, rule: &mut Ty, solver: &Solver) -> Result<Substitution, ()> {
        Self::unify_mode(ty, rule, solver, Mode::Inject)
    }

    /// Whether one closed union member directly implements `pid`, part of
    /// accepting a union through a pact slot. r[impl lina.union.method]
    ///
    /// This is deliberately conservative in unification: parameterized sibling impls
    /// still go through the solver's richer obligation path, while the common
    /// non-parameterized pact case can accept a union slot here.
    fn member_implements(ty: &Ty, pid: shared::PactId, solver: &Solver) -> bool {
        let owner = match ty.clone().normalized(solver) {
            Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
                if solver.pact_impls.contains(&(pid, aid)) {
                    return true;
                }
                solver.enum_parent(aid)
            }
            other => solver.builtin_adt(&other),
        };
        owner.is_some_and(|aid| solver.pact_impls.contains(&(pid, aid)))
    }

    fn union_implements(ty: &Ty, pids: &[shared::PactId], solver: &Solver) -> bool {
        let Ty::Union(members) = ty else {
            return false;
        };
        members.iter().all(|member| {
            solver.closed_members(member).iter().all(|member| {
                pids.iter()
                    .all(|pid| Self::member_implements(member, *pid, solver))
            })
        })
    }

    fn unify_mode(
        ty: &mut Ty,
        rule: &mut Ty,
        solver: &Solver,
        mode: Mode,
    ) -> Result<Substitution, ()> {
        if mode == Mode::Inject && !matches!(ty, Ty::Vid(_)) {
            // A union slot reads as its members. So does an enum slot when the
            // found side is a union: `E` is the union of its variant types, so
            // `E::A | E::B` injects back into `E` when those are the union's
            // only members. r[impl lina.enum.variant-type]
            let expected_members = match &*rule {
                Ty::Union(expected) => Some(expected.clone()),
                Ty::Adt(aid, _) | Ty::Identity(aid, _)
                    if matches!(ty, Ty::Union(_))
                        && solver.adts[*aid].flags.contains(AdtFlags::IS_ENUM) =>
                {
                    Some(solver.closed_members(rule))
                }
                _ => None,
            };
            if let Some(expected) = expected_members
                && let Some(sub) = Self::union_fits(ty, &expected, solver)
            {
                return Ok(sub);
            }
        }
        match (ty, rule) {
            // Directly equal types
            (ty, rule) if ty == rule => Ok(Substitution::None),

            // Unbound Vid unification
            (Ty::Vid(vid), other) | (other, Ty::Vid(vid)) => {
                Ok(Substitution::Single(*vid, other.clone()))
            }

            // Never is never checked
            (Ty::Never, _) | (_, Ty::Never) => Ok(Substitution::None),

            // Graded types unify structurally on their underlying value types;
            // exact usage compatibility is enforced by `exact_grades`. Note that
            // the `Ty::Vid` arm above runs first so `let y = x` preserves `Ty::Graded`.
            (Ty::Graded(a, _), Ty::Graded(b, _)) => Self::unify_mode(a, b, solver, mode),
            (Ty::Graded(a, _), b) => Self::unify_mode(a, b, solver, mode),
            (a, Ty::Graded(b, _)) => Self::unify_mode(a, b, solver, mode),

            // `any` accepts everything as an *expected* type — a `raise`
            // payload lands in `absolve`'s handler with no statically-known
            // shape. It never fulfills a concrete type itself (the arm below
            // deliberately doesn't exist): `match` narrows it.
            (_, Ty::Any) => Ok(Substitution::None),

            // Adts (or Identities) must point to the same definition, and every type argument
            // must unify pairwise -- `List<int>` vs `List<str>` is a mismatch, `List<?x>` binds.
            // arity mismatches on the same adt (`Adt(id, [])` vs `Adt(id, [T])`) fall through
            // to a mismatch rather than silently passing.
            (Ty::Adt(lhs_adt, lhs_args), Ty::Adt(rhs_adt, rhs_args))
            | (Ty::Identity(lhs_adt, lhs_args), Ty::Adt(rhs_adt, rhs_args))
            | (Ty::Identity(lhs_adt, lhs_args), Ty::Identity(rhs_adt, rhs_args))
            | (Ty::Adt(lhs_adt, lhs_args), Ty::Identity(rhs_adt, rhs_args))
                if lhs_adt == rhs_adt && lhs_args.len() == rhs_args.len() =>
            {
                lhs_args
                    .iter_mut()
                    .zip(rhs_args.iter_mut())
                    .try_fold(Substitution::None, |sub, (l, r)| {
                        Self::unify_mode(l, r, solver, Mode::Exact).map(|v| sub.combo(v))
                    })
                    .map_err(|_| ())
            }

            // Higher-kinded application `F<A>` vs `G<B>`: unify heads and arguments pairwise.
            (Ty::App(lh, la), Ty::App(rh, ra)) if la.len() == ra.len() => {
                let mut sub = Self::unify_mode(lh, rh, solver, Mode::Exact)?;
                for (l, r) in la.iter_mut().zip(ra.iter_mut()) {
                    sub = sub.combo(Self::unify_mode(l, r, solver, Mode::Exact)?);
                }
                Ok(sub)
            }

            // Higher-kinded application `?f<A>` against a concrete generic ADT `ExprF<int>`:
            // bind `?f = ExprF` (bare constructor) and unify args pairwise.
            (Ty::App(head, args), Ty::Adt(aid, adt_args))
            | (Ty::Adt(aid, adt_args), Ty::App(head, args))
            | (Ty::App(head, args), Ty::Identity(aid, adt_args))
            | (Ty::Identity(aid, adt_args), Ty::App(head, args))
                if args.len() == adt_args.len() && matches!(head.as_ref(), Ty::Vid(_)) =>
            {
                let mut ctor = Ty::Adt(*aid, vec![]);
                let mut sub = Self::unify_mode(head, &mut ctor, solver, Mode::Exact)?;
                for (l, r) in args.iter_mut().zip(adt_args.iter_mut()) {
                    sub = sub.combo(Self::unify_mode(l, r, solver, Mode::Exact)?);
                }
                Ok(sub)
            }

            // a variant's layout is-a its enum: a `V::Num`-typed value (`x:
            // V::Num`, what a `method` arm's param carries) fulfills `V`, but
            // `V` never fulfills `V::Num` -- direction matters, so this arm
            // fires on the found side only. The expected side is an Identity
            // when a recursive enum member mentions the enum itself (`filter_adt`
            // rewrites that self-reference). r[impl lina.multi]
            //
            // Value injection, so Inject-only: under `Exact` (the element of a
            // shared `[T]`/`{K: T}`, tuple slots, fn params) `[V::Num]` must not
            // alias as `[V]` -- `push(V::Other)` through the wide name corrupts
            // the narrow one's element invariant. r[impl lina.union.invariant]
            (Ty::Adt(lhs_adt, lhs_args), Ty::Adt(rhs_adt, rhs_args))
            | (Ty::Adt(lhs_adt, lhs_args), Ty::Identity(rhs_adt, rhs_args))
            | (Ty::Identity(lhs_adt, lhs_args), Ty::Adt(rhs_adt, rhs_args))
            | (Ty::Identity(lhs_adt, lhs_args), Ty::Identity(rhs_adt, rhs_args))
                if lhs_args.len() == rhs_args.len()
                    && mode == Mode::Inject
                    && solver.enum_parent(*lhs_adt) == Some(*rhs_adt) =>
            {
                lhs_args
                    .iter_mut()
                    .zip(rhs_args.iter_mut())
                    .try_fold(Substitution::None, |sub, (l, r)| {
                        Self::unify_mode(l, r, solver, Mode::Exact).map(|v| sub.combo(v))
                    })
                    .map_err(|_| ())
            }

            // `Self` fulfills its own pact's bound (it's some implementer), but a bound never
            // fulfills `Self`, as the value could be any implementer, not necessarily the
            // receiver's type. Inject-only: under `Exact` (mutable containers, fn params),
            // concrete/bound injection does not fire.
            // `Self` fulfills its own pact's bound -- including the pacts it
            // requires (`pact A: B` makes `Self: A` a `B` too)
            (Ty::Skolem(pid), Ty::Pacts(pids))
                if mode == Mode::Inject
                    && pids.iter().all(|p| solver.pact_closure(*pid).contains(p)) =>
            {
                Ok(Substitution::None)
            }

            (u @ Ty::Union(_), Ty::Pacts(pids))
                if mode == Mode::Inject && Self::union_implements(u, pids, solver) =>
            {
                Ok(Substitution::None)
            }

            // Concrete-to-existential coercion is strictly one-way (found -> expected) and
            // Inject-only: a pact-typed value holds *some* implementer and must never unify
            // back into a concrete ADT, nor may `[Foo]` alias as `[Named]`.
            (Ty::Adt(aid, _), Ty::Pacts(pids)) | (Ty::Identity(aid, _), Ty::Pacts(pids))
                if mode == Mode::Inject =>
            {
                if pids
                    .iter()
                    .all(|pid| solver.pact_impls.contains(&(*pid, *aid)))
                {
                    Ok(Substitution::None)
                } else {
                    Err(())
                }
            }

            // a primitive fulfills a pact its library adt implements (`impl Opp for
            // bool`, `impl Num for float`: the value goes wherever the pact is
            // expected, and the dispatch chain tests its kind through a sentinel
            // id -- `AdtId::PRIM_FLOAT`) r[impl lina.pact.primitive]
            (prim @ (Ty::Bool | Ty::Int | Ty::Float | Ty::Str), Ty::Pacts(pids))
                if mode == Mode::Inject =>
            {
                let aid = solver.builtin_adt(prim);
                if aid.is_some_and(|aid| {
                    pids.iter()
                        .all(|pid| solver.pact_impls.contains(&(*pid, aid)))
                }) {
                    Ok(Substitution::None)
                } else {
                    Err(())
                }
            }

            // fn types unify structurally -- param names and the synthesized is_ctor flag
            // don't affect compatibility, only the per-position param types + return type.
            // Params stay `Exact` (an `fn(T::New)` must not serve an `fn(T)` slot — the
            // caller can hand it `T::Old`); the return is covariant — a function value
            // is immutable, so `|_| null` legitimately serves an `(any) -> T?` slot.
            (Ty::Fn(lhs), Ty::Fn(rhs)) if lhs.parameters.len() == rhs.parameters.len() => {
                let mut sub = Substitution::None;
                for (l, r) in lhs.parameters.iter_mut().zip(rhs.parameters.iter_mut()) {
                    sub =
                        sub.combo(Self::unify_mode(&mut l.ty, &mut r.ty, solver, Mode::Exact).map_err(|_| ())?);
                }
                sub = sub.combo(
                    Self::unify_mode(lhs.return_ty.as_mut(), rhs.return_ty.as_mut(), solver, Mode::Inject)
                        .map_err(|_| ())?,
                );
                Ok(sub)
            }

            // Collections. Two pinned lengths must agree exactly; `Const` vs `Unknown`
            // unifies either way -- the size contract is enforced where a value is
            // produced (`Query::fulfill_ty` on the expr), not here in the type merge.
            (Ty::Array(ty, lhs_len), Ty::Array(exp_ty, rhs_len)) => {
                if let (Len::Const(a), Len::Const(b)) = (lhs_len, rhs_len)
                    && a != b
                {
                    return Err(());
                }
                Self::unify_mode(ty, exp_ty, solver, Mode::Exact).map_err(|_| ())
            }
            (Ty::Dict(key, ty), Ty::Dict(exp_key, exp_ty)) => {
                let sub = Self::unify_mode(key, exp_key, solver, Mode::Exact).map_err(|_| ())?;
                Self::unify_mode(ty, exp_ty, solver, Mode::Exact)
                    .map(|v| sub.combo(v))
                    .map_err(|_| ())
            }
            (Ty::Tuple(lhs), Ty::Tuple(rhs)) if lhs.len() == rhs.len() => lhs
                .iter_mut()
                .zip(rhs.iter_mut())
                .try_fold(Substitution::None, |sub, (l, r)| {
                    Self::unify_mode(l, r, solver, Mode::Exact).map(|v| sub.combo(v))
                })
                .map_err(|_| ()),
            // `opt`/`result` propagate the caller's mode into their payload:
            // an option of `V::Num` may read as an option of `V` (options are
            // values, the read is covariant), but inside a shared container's
            // `Exact` argument the payloads must match exactly, or the same
            // aliasing hole as `[V::Num]` -> `[V]` reopens one level down.
            (Ty::Option(ty), Ty::Option(exp)) => {
                Self::unify_mode(ty, exp, solver, mode).or(Err(()))
            }
            (Ty::Result(ty), Ty::Result(exp)) => {
                Self::unify_mode(ty, exp, solver, mode).or(Err(()))
            }

            // `null` fulfills `T?` -- value injection, so Inject-only (the
            // shared-container argument above applies to `[null]` vs `[T?]`).
            // The converse is deliberately absent: `null` is meant to be an
            // unboxable singleton, so a `T?` value must not fulfill a `null`
            // slot. `o == null` and `match o { null => }` keep working through
            // their own paths (the equality arms and the literal pattern's
            // `pattern <= scrutinee` direction in `solve_match_pat`).
            (Ty::Null, Ty::Option(_)) if mode == Mode::Inject => Ok(Substitution::None),

            // T fulfills T? -- value injection, Inject-only.
            (ty, Ty::Option(rule)) if mode == Mode::Inject => {
                Self::unify_inner(ty, rule.as_mut(), solver)
            }

            // T fulfills T! (auto-wrap as ok) -- value injection, Inject-only.
            (ty, Ty::Result(rule)) if mode == Mode::Inject => {
                Self::unify_inner(ty, rule.as_mut(), solver)
            }

            // Anything else is a mismatch
            _ => Err(()),
        }
    }
}

#[derive(Debug)]
#[must_use]
pub(crate) enum Substitution {
    Single(Vid, Ty),
    Multi(Vec<(Vid, Ty)>),
    None,
}
impl Substitution {
    pub(crate) fn combo(self, other: Self) -> Self {
        let mut vec = match other {
            Substitution::Single(vid, ty) => vec![(vid, ty)],
            Substitution::Multi(vec) => vec,
            Substitution::None => vec![],
        };
        match self {
            Substitution::Single(vid, ty) => vec.push((vid, ty)),
            Substitution::Multi(mut other) => vec.append(&mut other),
            Substitution::None => {}
        }
        Substitution::Multi(vec)
    }

    pub(crate) fn commit(self, solver: &mut Solver) -> Result<(), UnificationError> {
        match self {
            Substitution::Single(vid, ty) => solver.register_sub(vid, ty),
            Substitution::Multi(multi) => multi
                .into_iter()
                .try_for_each(|(vid, ty)| solver.register_sub(vid, ty)),
            Substitution::None => Ok(()),
        }
    }
}

#[derive(Debug, Clone)]
pub struct UnificationError {
    found: String,
    expected: String,
    /// The never-null type when a bare `null` met a settled
    /// non-optional — gets the `?`-advice `NullMismatch` wording.
    never_null: Option<String>,
    /// The `T?` when the found type was an option a settled
    /// non-optional wouldn't take — gets `OptionMismatch` wording.
    option: Option<String>,
}
impl UnificationError {
    pub(crate) fn recursive(vid: Vid, ty: &Ty) -> Self {
        Self {
            found: ty.to_string(),
            expected: format!(
                "a non-recursive type (`{}` occurs within it)",
                crate::utils::Printer::vid(&vid)
            ),
            never_null: None,
            option: None,
        }
    }

    pub(crate) fn into_type_mismatch(self, solver: &Solver, location: Location) -> Error {
        if let Some(found) = self.option {
            return OptionMismatch {
                src: solver.src(location),
                at: location.into(),
                expected: crate::errors::elide(self.expected),
                found: crate::errors::elide(found),
            }
            .into();
        }
        if let Some(ty) = self.never_null {
            return NullMismatch {
                src: solver.src(location),
                at: location.into(),
                expected: crate::errors::elide(self.expected),
                found: crate::errors::elide(self.found),
                ty: crate::errors::elide(ty),
            }
            .into();
        }
        // r[impl lina.group.affine.from]
        if let Some(e) = crate::affine::mismatch(solver, &self.expected, &self.found, location) {
            return e;
        }
        let expected = crate::errors::elide(self.expected);
        let found = crate::errors::elide(self.found);
        if expected == "int" && found == "float" {
            let src = solver.src(location);
            let span = location.span();
            let snippet = src.inner().get(span.start()..span.end()).unwrap_or("");
            if snippet.contains('/') && !snippet.contains("~/") {
                return crate::errors::FloatDivForInt {
                    src,
                    at: location.into(),
                    expected,
                    found,
                }
                .into();
            }
        }
        TypeMismatch {
            src: solver.src(location),
            at: location.into(),
            expected,
            found,
        }
        .into()
    }
}

#[cfg(test)]
mod coherence_tests {
    use super::*;

    #[test]
    fn exact_injection_wins_in_both_orders_and_ambiguous_constraints_fail() {
        let mut s = Solver::new();
        let a = s.vid();
        let b = s.vid();
        for members in [[Ty::Int, Ty::Vid(a)], [Ty::Vid(a), Ty::Int]] {
            Unification::union_fits(&Ty::Int, &members, &s).unwrap().commit(&mut s).unwrap();
            assert!(s.sub(a).is_none());
        }
        for members in [[Ty::Vid(a), Ty::Vid(b)], [Ty::Vid(b), Ty::Vid(a)]] {
            assert!(Unification::union_fits(&Ty::Int, &members, &s).is_none());
        }
    }
}
