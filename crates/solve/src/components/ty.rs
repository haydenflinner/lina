use crate::{
    Result, Solver, Unification, UnificationError,
    components::AdtFlags,
    errors::{FieldNotFound, NotAPact, NotAStruct, TypeHasNoFields, UnknownUnit},
    traits::Query,
};
use parse::{components::Annotation, lex::TyKw};
pub use shared::{AdtId, FnHeader, FnParam, Len, PactId, Ty, Vid};

fn annotation_location(annotation: &Annotation) -> shared::Location {
    match annotation {
        Annotation::Union(members) => members.first().map(annotation_location).unwrap_or_default(),
        Annotation::Difference(left, _) => annotation_location(left),
        Annotation::Atom(ident) => ident.location,
        Annotation::Graded(_, _, loc) => *loc,
        _ => shared::Location::default(),
    }
}

pub trait TyExt: Sized {
    fn occurs(&self, other: Vid, solver: &Solver) -> bool;
    fn from_annotation(annotation: Annotation, solver: &mut Solver) -> Result<Ty>;
    /// Does `annotation` name a quantity (`kW`, `usd/kWh`) rather than an ordinary type?
    fn is_unit_annotation(annotation: &Annotation, solver: &Solver) -> bool;
    fn coerce_option(a: Ty, b: Ty, solver: &mut Solver) -> Option<Ty>;
    fn coerce_pacts(a: Ty, b: Ty, solver: &mut Solver) -> Option<Ty>;
    fn fulfill_ty(
        &mut self,
        other: &mut Ty,
        solver: &mut Solver,
    ) -> std::result::Result<(), UnificationError>;
    fn normalized(self, solver: &Solver) -> Ty;
    fn filter_adt(&self, adt: AdtId) -> Ty;
}

impl TyExt for Ty {
    fn occurs(&self, other: Vid, solver: &Solver) -> bool {
        match self {
            Ty::Vid(vid) if *vid == other => true,
            Ty::Vid(vid) => solver.sub(*vid).is_some_and(|v| v.occurs(other, solver)),
            Ty::Array(ty, _) => ty.occurs(other, solver),
            Ty::Dict(k, v) => k.occurs(other, solver) || v.occurs(other, solver),
            Ty::Fn(fn_data) => {
                fn_data
                    .parameters
                    .iter()
                    .any(|p| p.ty.occurs(other, solver))
                    || fn_data.return_ty.occurs(other, solver)
            }
            Ty::Tuple(members) | Ty::Union(members) => members.iter().any(|v| v.occurs(other, solver)),
            // adt bodies are nominal: the type args are part of the *head*, so `X = List<X>`
            // must fail the occurs check (it would form an infinite type), while a vid inside a
            // field type can never form one -- the adt itself doesn't unfold.
            Ty::Adt(_, args) | Ty::Identity(_, args) | Ty::Alias(_, args) => {
                args.iter().any(|a| a.occurs(other, solver))
            }
            Ty::App(head, args) => {
                head.occurs(other, solver) || args.iter().any(|a| a.occurs(other, solver))
            }
            Ty::Option(inner) | Ty::Result(inner) | Ty::Graded(inner, _) => {
                inner.occurs(other, solver)
            }
            Ty::Anon(_)
            | Ty::Param(_)
            | Ty::Pacts(_) // annotations always required, never holds vids
            | Ty::Skolem(_)
            | Ty::Unit
            | Ty::Never
            | Ty::Null
            | Ty::Bool
            | Ty::Int
            | Ty::Float
            | Ty::Str
            | Ty::Any => false,
        }
    }

    fn coerce_option(a: Ty, b: Ty, solver: &mut Solver) -> Option<Ty> {
        match (a, b) {
            (Ty::Null, ty) | (ty, Ty::Null) => {
                if ty.clone().normalized(solver) != Ty::Null {
                    Some(Ty::Option(Box::new(ty)))
                } else {
                    None
                }
            }
            // one branch is `T?` and the other a plain `T`: the join is `T?`, the same
            // widening a literal `null` branch gets. Without it `match b { true => 1,
            // false => o }` with `o: int?` was refused in a fn returning `int?`, while
            // `false => null` passed.
            (a, b) => {
                let (a, b) = (a.normalized(solver), b.normalized(solver));
                let (inner, plain) = match (&a, &b) {
                    (Ty::Option(_), Ty::Option(_)) => return None,
                    (Ty::Option(inner), plain) | (plain, Ty::Option(inner)) => {
                        ((**inner).clone(), plain.clone())
                    }
                    _ => return None,
                };
                let (mut want, mut got) = (inner.clone(), plain);
                got.fulfill_ty(&mut want, solver).ok()?;
                Some(Ty::Option(Box::new(inner)))
            }
        }
    }

    /// Widen two otherwise-incompatible types to the pacts they share, if any. Without
    /// generics, this is the only way to build a collection of "things that implement X":
    /// `[Square, Circle]` settles on `[Draw]` rather than forcing every element into the
    /// first one's concrete type. Only consulted after unification has already failed, so
    /// it can turn an error into a success but never change a program that already checked.
    fn coerce_pacts(a: Ty, b: Ty, solver: &mut Solver) -> Option<Ty> {
        fn bounds(ty: &Ty, solver: &Solver) -> Option<Vec<PactId>> {
            match ty {
                Ty::Adt(aid, _) | Ty::Identity(aid, _) => Some(
                    solver
                        .pact_impls
                        .iter()
                        .filter(|(_, impl_adt)| impl_adt == aid)
                        .map(|(pid, _)| *pid)
                        .collect(),
                ),
                _ => ty.as_pacts(),
            }
        }

        let a = a.normalized(solver);
        let b = b.normalized(solver);
        let (lhs, rhs) = (bounds(&a, solver)?, bounds(&b, solver)?);
        let shared: Vec<_> = lhs.into_iter().filter(|pid| rhs.contains(pid)).collect();
        // `Ty::pacts` sorts and dedups -- `Ty::Pacts` compares as a plain Vec, so that
        // normalization is what lets two independently derived bounds come out equal
        (!shared.is_empty()).then(|| Ty::pacts(shared))
    }

    /// A quantity annotation means "a number in this dimension" -- the dims pass owns
    /// that check -- so its number type isn't pinned to `float`: `5.5kg.to_int()` is an
    /// `int` in kg. Mirrors the unit-vs-type resolution inside `from_annotation`.
    fn is_unit_annotation(annotation: &Annotation, solver: &Solver) -> bool {
        match annotation {
            Annotation::Ty(ident) => {
                solver.type_param(ident).is_none()
                    && solver.ribs.resolve(ident).is_none()
                    && shared::units::lookup(&ident.lexeme).is_some()
            }
            Annotation::Quantity(_) => true,
            _ => false,
        }
    }

    fn from_annotation(annotation: Annotation, solver: &mut Solver) -> Result<Ty> {
        match annotation {
            // `inout` parses anywhere a type can appear but means a parameter's
            // call convention -- `bind_parameter` peels it before this sees it.
            // r[impl lina.inout.param]
            Annotation::Inout(kw, _) => Err(crate::errors::InoutPosition {
                src: solver.src(kw.location),
                at: kw.location.into(),
            }
            .into()),
            Annotation::Graded(inner, spec, loc) => {
                let Some(grade) = shared::UsageGrade::parse(&spec) else {
                    return Err(crate::errors::InvalidUsageGrade {
                        src: solver.src(loc),
                        at: loc.into(),
                        spec,
                    }
                    .into());
                };
                let inner_ty = Ty::from_annotation(*inner, solver)?;
                Ok(Ty::graded(inner_ty, grade))
            }
            Annotation::Union(members) => {
                let at = annotation_location(&Annotation::Union(members.clone()));
                let members = members
                    .into_iter()
                    .map(|m| Ty::from_annotation(m, solver))
                    .collect::<Result<Vec<_>>>()?;
                solver.make_union(members, at)
            }
            Annotation::Difference(left, right) => {
                let at = annotation_location(&left);
                solver.make_difference(*left, *right, at)
            }
            // `#In` names the closed atom type for that one atom. Atom layouts
            // are nominal adts, so the existing runtime tag test applies.
            // r[impl lina.union.atoms]
            Annotation::Atom(ident) => {
                let ty =
                    Ty::adt(solver.atom_variant(&ident.lexeme, None, ident.location, false)?);
                // A closed-set annotation is a legitimate way to introduce
                // the atom's name: arms over that set may name every member
                // even before a call site in this file makes the value.
                solver
                    .atoms
                    .made
                    .entry(ident.lexeme.clone())
                    .or_insert(ident.location);
                solver.note(&ident, ty.clone(), None);
                Ok(ty)
            }
            Annotation::Unit => Ok(Ty::Unit),
            Annotation::Poison(poison) => poison.escaped(),
            Annotation::Kw(kw) => Ok(ty_from_kw(kw)),
            Annotation::Option(ty) => Ok(Ty::Option(Box::new(Ty::from_annotation(*ty, solver)?))),
            Annotation::Result(ty) => Ok(Ty::Result(Box::new(Ty::from_annotation(*ty, solver)?))),
            Annotation::Array(ty, dims) => {
                let mut elem = Ty::from_annotation(*ty, solver)?;
                // `[f32; 4, 8]` nests outermost-first into `[ [f32; 8]; 4 ]`
                for d in dims.iter().rev() {
                    elem = Ty::Array(Box::new(elem), Len::Const(*d));
                }
                Ok(if dims.is_empty() {
                    Ty::Array(Box::new(elem), Len::Unknown)
                } else {
                    elem
                })
            }
            Annotation::Dictionary(ty) => Ok(Ty::dict(Ty::from_annotation(*ty, solver)?)),
            // r[impl lina.dict.key.type]
            Annotation::Map(key, value, at) => {
                let key = Ty::from_annotation(*key, solver)?;
                if let Some(why) = solver.key_problem(&key) {
                    return Err(crate::errors::InvalidDictKey {
                        src: solver.src(at),
                        at: at.into(),
                        ty: key.to_string(),
                        why,
                    }
                    .into());
                }
                Ok(Ty::dict_of(key, Ty::from_annotation(*value, solver)?))
            }
            Annotation::Function(params, ret) => {
                let parameters = params
                    .into_iter()
                    .map(|p| Ty::from_annotation(p, solver).map(|t| FnParam::new(None, t, false)))
                    .collect::<Result<_>>()?;
                let return_ty = Ty::from_annotation(*ret, solver)?;
                Ok(Ty::Fn(FnHeader::new(parameters, return_ty, false)))
            }
            Annotation::Tuple(members) => Ok(Ty::Tuple(
                members
                    .into_iter()
                    .map(|v| Ty::from_annotation(v, solver))
                    .collect::<Result<_>>()?,
            )),
            Annotation::Ty(ident) if ident.lexeme == "null" => Ok(Ty::Null),
            // a declared type param (`fn map<T>`, `struct Pair<A>`) -- looked up before
            // anything else so a param named like a unit or a builtin still wins
            // an associated type named in its pact or impl (`Item`)
            // r[impl lina.pact.assoc-type]
            Annotation::Ty(ident)
                if solver
                    .assoc_scope
                    .iter()
                    .rev()
                    .any(|s| s.contains_key(&ident.lexeme)) =>
            {
                Ok(solver
                    .assoc_scope
                    .iter()
                    .rev()
                    .find_map(|s| s.get(&ident.lexeme).cloned())
                    .unwrap())
            }
            Annotation::Ty(ident) if solver.type_param(&ident).is_some() => {
                let ty = Ty::Param(solver.type_param(&ident).unwrap());
                solver.note(&ident, ty.clone(), None);
                Ok(ty)
            }
            // `any`: a value of statically unknown shape, the type an
            // `absolve` handler already binds. Every `T` fulfills it, `==`
            // and `x?` probe it at run time, and `match` narrows it. A type
            // the program declares as `any` still wins.
            // r[impl lina.type.any]
            Annotation::Ty(ident) if ident.lexeme == "any" && !names_a_type(solver, &ident) => {
                Ok(Ty::Any)
            }
            // a unit written where a type goes (`kW`, `usd`) is a float whose dimension the
            // checker tracks -- unless the program declares a type by that name, which wins.
            // An integer unit (`index`, `row`, `col`, `unit node: int;`) is the exception:
            // its numbers are ints, or `xs[i]` could never take one (r[impl lina.unit.integer])
            Annotation::Ty(ident)
                if !names_a_type(solver, &ident)
                    && shared::units::lookup(&ident.lexeme).is_some() =>
            {
                Ok(
                    // `r: ↓` types an index position (r[impl lina.index.arrow.param])
                    if shared::units::lookup(&ident.lexeme).unwrap().0.is_integer()
                        || shared::units::is_arrow(&ident.lexeme)
                    {
                        Ty::Int
                    } else {
                        Ty::Float
                    },
                )
            }
            // `Pair<int, str>` (or `mod::Pair<int, str>`) applies a generic adt;
            // `Interval<kW>` is an `Interval` to the type checker -- the unit is the
            // dimension pass's
            Annotation::Applied(ty, args) => {
                if ty.len() == 1 && solver.alias_of_ident(&ty[0]).is_some() {
                    let aid = solver.alias_of_ident(&ty[0]).unwrap();
                    let arg_tys = args
                        .into_iter()
                        .map(|a| Ty::from_annotation(a, solver))
                        .collect::<Result<Vec<_>>>()?;
                    let out = solver.expand_alias(aid, Some(arg_tys), ty[0].location)?;
                    solver.note(&ty[0], out.clone(), solver.ribs.resolve(&ty[0]));
                    return Ok(out);
                }
                let head_ann = if ty.len() == 1 {
                    Annotation::Ty(ty[0].clone())
                } else {
                    Annotation::Path(ty.clone())
                };
                let name_ident = ty.last().expect("applied annotation has a head");
                // the head resolves bare (`Adt(id, [])`) -- the `Annotation::Ty`
                // self-fill must not give it the impl's params. Also check in-scope
                // higher-kinded type params (`F<A>`) and HKT pact `Self<A>`.
                let head = match &head_ann {
                    Annotation::Ty(ident) => {
                        if let Some(pid) = solver.type_param(ident) {
                            let ty = Ty::Param(pid);
                            solver.note(ident, ty.clone(), None);
                            ty
                        } else {
                            ident.query(solver)?.normalized(solver)
                        }
                    }
                    _ => Ty::from_annotation(head_ann, solver)?.normalized(solver),
                };
                // Higher-kinded parameter (`F<A>`) or HKT pact `Self` (`Self<A>`).
                match &head {
                    Ty::Param(pid) => {
                        let expected = solver.param_arities.get(pid).copied().unwrap_or(0);
                        if expected == 0 {
                            Err(crate::errors::NotGeneric {
                                src: solver.src(name_ident.location),
                                at: name_ident.location.into(),
                                name: name_ident.lexeme.clone(),
                            })?
                        }
                        if args.len() != expected {
                            Err(crate::errors::GenericArity {
                                src: solver.src(name_ident.location),
                                at: name_ident.location.into(),
                                name: name_ident.lexeme.clone(),
                                expected,
                                found: args.len(),
                            })?
                        }
                        let arg_tys = args
                            .into_iter()
                            .map(|a| Ty::from_annotation(a, solver))
                            .collect::<Result<Vec<_>>>()?;
                        return Ok(Ty::apply(head, arg_tys));
                    }
                    Ty::Skolem(pact_id) if solver.pacts[*pact_id].self_arity > 0 => {
                        let expected = solver.pacts[*pact_id].self_arity;
                        if args.len() != expected {
                            Err(crate::errors::GenericArity {
                                src: solver.src(name_ident.location),
                                at: name_ident.location.into(),
                                name: "Self".into(),
                                expected,
                                found: args.len(),
                            })?
                        }
                        let arg_tys = args
                            .into_iter()
                            .map(|a| Ty::from_annotation(a, solver))
                            .collect::<Result<Vec<_>>>()?;
                        return Ok(Ty::apply(head, arg_tys));
                    }
                    _ => {}
                }
                let Some((aid, head_args)) = head.applied() else {
                    Err(crate::errors::NotGeneric {
                        src: solver.src(name_ident.location),
                        at: name_ident.location.into(),
                        name: name_ident.lexeme.clone(),
                    })?
                };
                let expected = solver.adts[aid].type_params.len();
                if expected == 0 {
                    // a `<...>` on a non-generic type is the old unit-annotation syntax --
                    // only allowed when every argument is a unit (`Interval<kW>`), not a type
                    let all_units = args.iter().all(|a| match a {
                        Annotation::Ty(ident) => {
                            !names_a_type(solver, ident)
                                && shared::units::lookup(&ident.lexeme).is_some()
                        }
                        Annotation::Quantity(_) => true,
                        _ => false,
                    });
                    if all_units {
                        return Ok(head);
                    }
                    Err(crate::errors::NotGeneric {
                        src: solver.src(name_ident.location),
                        at: name_ident.location.into(),
                        name: name_ident.lexeme.clone(),
                    })?
                }
                if args.len() != expected || !head_args.is_empty() {
                    Err(crate::errors::GenericArity {
                        src: solver.src(name_ident.location),
                        at: name_ident.location.into(),
                        name: solver.adts[aid].name.clone(),
                        expected,
                        found: args.len(),
                    })?
                }
                let param_arities: Vec<usize> = solver.adts[aid]
                    .type_params
                    .iter()
                    .map(|(_, pid)| solver.param_arities.get(pid).copied().unwrap_or(0))
                    .collect();
                let mut arg_tys = Vec::with_capacity(args.len());
                for (a, want_arity) in args.into_iter().zip(param_arities) {
                    if want_arity > 0 {
                        // Type-constructor slot (`Fix<ExprF>` or `Fix<F>`): accept a bare
                        // generic ADT or higher-kinded type param of matching arity.
                        let ctor_ty = match a {
                            Annotation::Ty(ident) => {
                                if let Some(pid) = solver.type_param(&ident) {
                                    let got = solver.param_arities.get(&pid).copied().unwrap_or(0);
                                    if got != want_arity {
                                        Err(crate::errors::GenericArity {
                                            src: solver.src(ident.location),
                                            at: ident.location.into(),
                                            name: ident.lexeme.clone(),
                                            expected: want_arity,
                                            found: got,
                                        })?
                                    }
                                    let ty = Ty::Param(pid);
                                    solver.note(&ident, ty.clone(), None);
                                    ty
                                } else {
                                    let raw = ident.query(solver)?.normalized(solver);
                                    match &raw {
                                        Ty::Adt(arg_aid, existing) if existing.is_empty() => {
                                            let got = solver.adts[*arg_aid].type_params.len();
                                            if got != want_arity {
                                                Err(crate::errors::GenericArity {
                                                    src: solver.src(ident.location),
                                                    at: ident.location.into(),
                                                    name: solver.adts[*arg_aid].name.clone(),
                                                    expected: want_arity,
                                                    found: got,
                                                })?
                                            }
                                            let dec = solver.ribs.resolve(&ident);
                                            solver.note(&ident, raw.clone(), dec);
                                            raw
                                        }
                                        Ty::Skolem(pact_id)
                                            if solver.pacts[*pact_id].self_arity == want_arity =>
                                        {
                                            raw
                                        }
                                        _ => Err(crate::errors::NotGeneric {
                                            src: solver.src(ident.location),
                                            at: ident.location.into(),
                                            name: ident.lexeme.clone(),
                                        })?,
                                    }
                                }
                            }
                            other => Ty::from_annotation(other, solver)?,
                        };
                        arg_tys.push(ctor_ty);
                    } else {
                        arg_tys.push(Ty::from_annotation(a, solver)?);
                    }
                }
                Ok(Ty::Adt(aid, arg_tys))
            }
            Annotation::Quantity(parts) => {
                for (unit, _) in &parts {
                    if shared::units::lookup(&unit.lexeme).is_none() {
                        Err(UnknownUnit {
                            src: solver.src(unit.location),
                            at: unit.location.into(),
                            name: unit.lexeme.clone(),
                        })?;
                    }
                }
                Ok(Ty::Float)
            }
            // `atom`: the built-in type of every bare atom, an open set (r[impl lina.atom.type])
            Annotation::Ty(ident)
                if ident.lexeme == "atom" && solver.ribs.resolve(&ident).is_none() =>
            {
                Ok(Ty::adt(solver.atom_adt()))
            }
            Annotation::Ty(ident) if solver.alias_of_ident(&ident).is_some() => {
                let aid = solver.alias_of_ident(&ident).unwrap();
                let ty = solver.expand_alias(aid, None, ident.location)?;
                solver.note(&ident, ty.clone(), solver.ribs.resolve(&ident));
                Ok(ty)
            }
            Annotation::Ty(ident) => {
                let mut ty = ident.query(solver)?;
                // `-> LL` inside `impl LL` reads as `Self` -- the adt applied to
                // its own in-scope params. bare `List` anywhere else is the
                // missing-`<T>` slip: the arity error names it.
                if let Ty::Adt(aid, args) = &ty
                    && args.is_empty()
                    && !solver.adts[*aid].type_params.is_empty()
                {
                    if solver.impl_target() == Some(*aid) {
                        ty = solver.impl_target_ty().unwrap();
                    } else {
                        Err(crate::errors::GenericArity {
                            src: solver.src(ident.location),
                            at: ident.location.into(),
                            name: solver.adts[*aid].name.clone(),
                            expected: solver.adts[*aid].type_params.len(),
                            found: 0,
                        })?
                    }
                }
                let dec = solver.ribs.resolve(&ident);
                solver.note(&ident, ty.clone(), dec);
                Ok(ty)
            }
            // `T::Item`: a bounded param's associated type, opaque here
            // (r[impl lina.pact.assoc-path])
            Annotation::Path(segments)
                if segments.len() == 2
                    && let Some(owner) = solver.type_param(&segments[0])
                    && let Some(item) = solver.assoc_named(owner, &segments[1].lexeme) =>
            {
                Ok(solver
                    .assoc_for(item, &Ty::Param(owner))
                    .expect("a bounded param always reads its associated type"))
            }
            Annotation::Path(segments) => {
                let mut iter = segments.into_iter();
                let head = iter
                    .next()
                    .expect("path annotation has at least two segments");
                let mut ty = head.query(solver)?;
                let dec = solver.ribs.resolve(&head);
                solver.note(&head, ty.clone(), dec);
                for segment in iter {
                    let adt = match ty.clone().normalized(solver) {
                        Ty::Adt(adt, _) | Ty::Identity(adt, _) => adt,
                        other => Err(TypeHasNoFields {
                            src: solver.src(segment.location),
                            at: segment.location.into(),
                            ty: other.to_string(),
                        })?,
                    };
                    // `x: V::Num` -- one enum variant's layout type, the key a
                    // `method` arm writes to dispatch on a single variant.
                    // r[impl lina.multi]
                    if solver.adts[adt].flags.contains(AdtFlags::IS_ENUM)
                        && let Some((layout, vdec)) = solver.adts[adt]
                            .variants
                            .get(&segment.lexeme)
                            .map(|v| (v.layout(), v.dec()))
                    {
                        let lty = layout.map(Ty::adt).unwrap_or(ty);
                        solver.note(&segment, lty.clone(), vdec);
                        ty = lty;
                        continue;
                    }
                    if !solver.adts[adt].flags.contains(AdtFlags::IS_MODULE) {
                        Err(NotAStruct {
                            src: solver.src(segment.location),
                            at: segment.location.into(),
                            ty: solver.adts[adt].name.clone(),
                        })?
                    }
                    let field = solver.adts[adt]
                        .as_struct()
                        .fields
                        .get(&segment.lexeme)
                        .cloned()
                        .ok_or_else(|| FieldNotFound {
                            src: solver.src(segment.location),
                            at: segment.location.into(),
                            field_name: segment.lexeme.clone(),
                        })?;
                    solver.note(&segment, field.ty.clone(), Some(field.dec));
                    ty = field.ty;
                }
                Ok(ty.normalized(solver))
            }
            Annotation::Bounds(idents) => {
                let mut pacts = Vec::with_capacity(idents.len());
                for ident in idents {
                    let ty = ident.query(solver)?;
                    let dec = solver.ribs.resolve(&ident);
                    solver.note(&ident, ty.clone(), dec);
                    let Some(pid) = ty.as_single_pact() else {
                        return Err(NotAPact {
                            src: solver.src(ident.location),
                            at: ident.location.into(),
                            ty: ty.to_string(),
                        }
                        .into());
                    };
                    pacts.push(pid);
                }
                Ok(Ty::pacts(pacts))
            }
        }
    }

    fn fulfill_ty(
        &mut self,
        other: &mut Ty,
        solver: &mut Solver,
    ) -> std::result::Result<(), UnificationError> {
        Unification::unify(self, other, solver).and_then(|v| v.commit(solver))
    }

    fn normalized(mut self, solver: &Solver) -> Ty {
        /// Rewrite substitutions in place. The export pass normalizes every
        /// solved node type on every compile; most are already ground, so
        /// rebuilding each box and vector was the cost, not the lookup.
        fn at(ty: &mut Ty, solver: &Solver) {
            match ty {
                Ty::Unit
                | Ty::Never
                | Ty::Null
                | Ty::Bool
                | Ty::Int
                | Ty::Float
                | Ty::Str
                | Ty::Any
                | Ty::Pacts(_)
                | Ty::Skolem(_)
                | Ty::Anon(_)
                | Ty::Param(_) => {}
                Ty::Vid(vid) => {
                    if let Some(sub) = solver.sub(*vid).cloned() {
                        *ty = sub;
                        at(ty, solver);
                    }
                }
                Ty::Array(inner, _) => at(inner, solver),
                Ty::Dict(k, v) => {
                    at(k, solver);
                    at(v, solver);
                }
                Ty::Tuple(members) | Ty::Alias(_, members) => {
                    for member in members {
                        at(member, solver);
                    }
                }
                Ty::Union(members) => {
                    for member in members.iter_mut() {
                        at(member, solver);
                    }
                    let members = std::mem::take(members);
                    *ty = Ty::union(members);
                }
                Ty::Fn(f) => {
                    for param in &mut f.parameters {
                        at(&mut param.ty, solver);
                    }
                    at(&mut f.return_ty, solver);
                }
                Ty::Adt(_, args) | Ty::Identity(_, args) => {
                    for arg in args {
                        at(arg, solver);
                    }
                }
                Ty::App(head, args) => {
                    at(head, solver);
                    for arg in args.iter_mut() {
                        at(arg, solver);
                    }
                    let head = std::mem::replace(head.as_mut(), Ty::Unit);
                    let args = std::mem::take(args);
                    *ty = Ty::apply(head, args);
                }
                Ty::Option(inner) => {
                    at(inner, solver);
                    if matches!(**inner, Ty::Option(_)) {
                        let nested = std::mem::replace(&mut **inner, Ty::Unit);
                        if let Ty::Option(innermost) = nested {
                            *ty = Ty::Option(innermost);
                        }
                    }
                }
                Ty::Result(inner) | Ty::Graded(inner, _) => at(inner, solver),
            }
        }
        at(&mut self, solver);
        self
    }

    fn filter_adt(&self, adt: AdtId) -> Ty {
        match self {
            Ty::Array(ty, len) => Ty::Array(Box::new(ty.filter_adt(adt)), *len),
            Ty::Dict(k, v) => Ty::dict_of(k.filter_adt(adt), v.filter_adt(adt)),
            Ty::Tuple(members) => Ty::Tuple(members.iter().map(|m| m.filter_adt(adt)).collect()),
            Ty::Union(members) => Ty::union(members.iter().map(|m| m.filter_adt(adt)).collect()),
            Ty::Alias(id, args) => Ty::Alias(*id, args.iter().map(|m| m.filter_adt(adt)).collect()),
            Ty::Adt(this_adt, args) if *this_adt == adt => {
                Ty::Identity(adt, args.iter().map(|a| a.filter_adt(adt)).collect())
            }
            Ty::Adt(id, args) => Ty::Adt(*id, args.iter().map(|a| a.filter_adt(adt)).collect()),
            Ty::Identity(id, args) => {
                Ty::Identity(*id, args.iter().map(|a| a.filter_adt(adt)).collect())
            }
            Ty::App(head, args) => Ty::apply(
                head.filter_adt(adt),
                args.iter().map(|a| a.filter_adt(adt)).collect(),
            ),
            Ty::Fn(f) => {
                let parameters: Vec<FnParam> = f
                    .parameters
                    .iter()
                    .map(|p| {
                        FnParam::with_grade(
                            p.name.clone(),
                            p.ty.filter_adt(adt),
                            p.has_default,
                            p.grade,
                        )
                    })
                    .collect();
                let mut h = FnHeader::new(parameters, f.return_ty.filter_adt(adt), f.is_method);
                h.is_ctor = f.is_ctor;
                Ty::Fn(h)
            }
            Ty::Option(inner) => Ty::Option(Box::new(inner.filter_adt(adt))),
            Ty::Result(inner) => Ty::Result(Box::new(inner.filter_adt(adt))),
            Ty::Graded(inner, grade) => Ty::graded(inner.filter_adt(adt), *grade),
            Ty::Pacts(_)
            | Ty::Skolem(_)
            | Ty::Anon(_)
            | Ty::Param(_)
            | Ty::Vid(_)
            | Ty::Unit
            | Ty::Never
            | Ty::Null
            | Ty::Bool
            | Ty::Int
            | Ty::Float
            | Ty::Str
            | Ty::Any => self.clone(),
        }
    }
}

pub(crate) fn ty_from_kw(kw: TyKw) -> Ty {
    match kw {
        TyKw::Int => Ty::Int,
        TyKw::Float => Ty::Float,
        TyKw::Str => Ty::Str,
        TyKw::Bool => Ty::Bool,
    }
}

/// Does `ident` name a *type* in scope -- a struct/enum/pact (imported or declared), so
/// `x: S` means that type -- rather than a value binding like a `fn` or `let`? Units and
/// type params are checked separately; this is what decides whether `-> inch` reads as
/// the unit or `fn inch` leaks its `Ty::Fn` into annotation position.
fn names_a_type(solver: &Solver, ident: &parse::Ident) -> bool {
    let Some(dec) = solver.ribs.resolve(ident) else {
        return false;
    };
    matches!(
        Ty::Vid(solver.decs[dec].vid).normalized(solver),
        Ty::Adt(..) | Ty::Identity(..) | Ty::Pacts(_)
    )
}
