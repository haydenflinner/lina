//! Union types and transparent type aliases.
//!
//! Stage 1 keeps injection explicit: a union is read only where the program
//! wrote one, and its values keep the member value's representation.

use crate::{
    Result, Solver,
    components::{AdtFlags, AdtId, DecId, DecKind, Ty, TyExt, Vis},
    errors::{InvalidUnionMember, RecursiveAlias, UnionArity, UnionOverlap},
    traits::HoistCtx,
};
use parse::{Ident, components::Annotation};
use shared::{AliasId, Location};

/// One transparent `type` declaration. The stored expansion keeps the alias's
/// own `Ty::Param`s; each use substitutes its arguments.
#[derive(Clone, Debug)]
pub(crate) struct IsNarrow {
    pub dec: crate::components::DecId,
    pub positive: Ty,
    pub negative: Ty,
}

#[derive(Clone, Debug)]
pub(crate) struct TypeAlias {
    pub name: String,
    pub type_params: Vec<(String, shared::ParamId)>,
    pub annotation: Annotation,
    pub wheres: Vec<parse::Expr>,
    pub expansion: Option<Ty>,
}

pub(crate) fn hoist_alias(alias: &parse::item::TypeAlias, mut ctx: HoistCtx<'_>) -> Result<()> {
    let params = ctx.solver.declare_type_params(&alias.type_params);
    let rec = TypeAlias {
        name: alias.name.lexeme.clone(),
        type_params: params,
        annotation: alias.annotation.clone(),
        wheres: alias.wheres.clone(),
        expansion: None,
    };
    let aid = ctx.solver.type_aliases.push(rec);
    shared::name_alias(aid.index(), &alias.name.lexeme);
    let placeholder: Ty = ctx.solver.vid().into();
    let dec = ctx.solver.dec_id(
        &alias.name,
        placeholder,
        DecKind::TypeAlias(aid),
        if ctx.vis() { Vis::Public } else { Vis::Private },
    );
    ctx.solver.alias_decs.insert(dec, aid);
    ctx.solver.ribs.module_mut().insert(alias.name.clone(), dec);
    ctx.solver.export_item(
        &alias.name.lexeme,
        &crate::components::regions::of(alias.name.location),
        dec,
    );
    ctx.note_dec(dec)?;
    Ok(())
}

impl Solver {
    pub(crate) fn alias_of_ident(&self, ident: &Ident) -> Option<AliasId> {
        self.ribs
            .resolve(ident)
            .and_then(|d| self.alias_decs.get(&d).copied())
    }

    pub(crate) fn alias_of_dec(&self, dec: DecId) -> Option<AliasId> {
        self.alias_decs.get(&dec).copied()
    }

    fn alias_param_args(&self, aid: AliasId) -> Vec<Ty> {
        self.type_aliases[aid]
            .type_params
            .iter()
            .map(|(_, p)| Ty::Param(*p))
            .collect()
    }

    /// Expand alias `aid` at `at`. `args == None` is the alias's own generic
    /// parameters, used while reading its declaration.
    pub(crate) fn expand_alias(
        &mut self,
        aid: AliasId,
        args: Option<Vec<Ty>>,
        at: Location,
    ) -> Result<Ty> {
        if self.alias_resolving.contains(&aid) {
            // A self-reference is legal only underneath a type constructor.
            // r[impl lina.union.alias.cycle]
            if self.alias_ctor_depth == 0 {
                return Err(RecursiveAlias {
                    src: self.src(at),
                    at: at.into(),
                    name: self.type_aliases[aid].name.clone(),
                }
                .into());
            }
            return Ok(Ty::Alias(
                aid,
                args.unwrap_or_else(|| self.alias_param_args(aid)),
            ));
        }

        if self.type_aliases[aid].expansion.is_none() {
            let rec = self.type_aliases[aid].clone();
            self.alias_resolving.push(aid);
            self.type_params
                .push(rec.type_params.iter().cloned().collect());
            let annotation = rec.annotation.clone();
            let found = Ty::from_annotation(annotation, self);
            self.type_params.pop();
            self.alias_resolving.pop();
            let expansion = found?;
            self.type_aliases[aid].expansion = Some(expansion);
        }

        let template = self.type_aliases[aid].expansion.clone().unwrap();
        let params: Vec<_> = self.type_aliases[aid]
            .type_params
            .iter()
            .map(|(_, p)| *p)
            .collect();
        let args = args.unwrap_or_else(|| self.alias_param_args(aid));
        if args.len() != params.len() {
            return Err(UnionArity {
                src: self.src(at),
                at: at.into(),
                name: self.type_aliases[aid].name.clone(),
                expected: params.len(),
                found: args.len(),
            }
            .into());
        }
        let mut map = params.into_iter().zip(args).collect();
        Ok(self.substitute_params(&template, &mut map))
    }

    /// One expansion step of a recursive alias marker. Other types return unchanged.
    /// r[impl lina.union.alias.generic]
    pub(crate) fn dealias(&mut self, ty: &Ty, at: Location) -> Result<Ty> {
        match ty {
            Ty::Alias(aid, args) => self.expand_alias(*aid, Some(args.clone()), at),
            _ => Ok(ty.clone()),
        }
    }

    /// Expand an alias when `ident` names one; otherwise ordinary name resolution.
    pub(crate) fn type_or_alias(&mut self, ident: &Ident) -> Result<Option<Ty>> {
        let Some(aid) = self.alias_of_ident(ident) else {
            return Ok(None);
        };
        self.expand_alias(aid, None, ident.location).map(Some)
    }

    /// The runtime ids `ty` tests positive for. Enum types expand to their
    /// variant layouts. Quantities are floats because `Ty` carries no unit.
    pub(crate) fn runtime_ids(&self, ty: &Ty) -> Vec<AdtId> {
        match ty.clone().normalized(self) {
            Ty::Bool => vec![AdtId::PRIM_BOOL],
            Ty::Int => vec![AdtId::PRIM_INT],
            Ty::Float => vec![AdtId::PRIM_FLOAT],
            Ty::Str => vec![AdtId::PRIM_STR],
            Ty::Array(..) | Ty::Tuple(_) => vec![AdtId::PRIM_LIST],
            Ty::Dict(..) => vec![AdtId::PRIM_DICT],
            Ty::Adt(aid, _) | Ty::Identity(aid, _) => {
                if self.adts[aid].name == "dec" {
                    vec![AdtId::PRIM_DEC]
                } else if self.adts[aid].flags.contains(AdtFlags::IS_ENUM) {
                    self.adts[aid]
                        .variants
                        .values()
                        .filter_map(|v| v.layout())
                        .collect()
                } else {
                    vec![aid]
                }
            }
            _ => vec![],
        }
    }

    /// Validate and build a union. Members must be pairwise distinguishable
    /// through the runtime tags `IsInstance` already knows.
    /// r[impl lina.union.disjoint] r[impl lina.union.option]
    pub(crate) fn make_union(&self, members: Vec<Ty>, at: Location) -> Result<Ty> {
        let mut flat = Vec::new();
        for member in members {
            match member {
                Ty::Union(inner) => flat.extend(inner),
                other => flat.push(other),
            }
        }
        // `T | null` is `T?`, including when several members are optional.
        let mut optional = false;
        let mut plain = Vec::new();
        for member in flat {
            match member {
                Ty::Null => optional = true,
                Ty::Option(inner) => {
                    optional = true;
                    match *inner {
                        Ty::Union(ms) => plain.extend(ms),
                        inner => plain.push(inner),
                    }
                }
                other => plain.push(other),
            }
        }
        let mut dedup: Vec<Ty> = Vec::new();
        for member in plain {
            if !dedup.contains(&member) {
                dedup.push(member);
            }
        }
        for (i, member) in dedup.iter().enumerate() {
            if matches!(
                member,
                Ty::Any | Ty::Pacts(_) | Ty::Param(_) | Ty::Result(_) | Ty::Never | Ty::Unit
            ) {
                return Err(InvalidUnionMember {
                    src: self.src(at),
                    at: at.into(),
                    member: member.to_string(),
                }
                .into());
            }
            let ids = self.runtime_ids(member);
            if ids.is_empty() {
                return Err(InvalidUnionMember {
                    src: self.src(at),
                    at: at.into(),
                    member: member.to_string(),
                }
                .into());
            }
            for prior in &dedup[..i] {
                let prior_ids = self.runtime_ids(prior);
                if ids.iter().any(|id| prior_ids.contains(id)) {
                    return Err(UnionOverlap {
                        src: self.src(at),
                        at: at.into(),
                        left: prior.to_string(),
                        right: member.to_string(),
                    }
                    .into());
                }
            }
        }
        let union = Ty::union(dedup);
        Ok(if optional {
            Ty::Option(Box::new(union))
        } else {
            union
        })
    }
    /// Expand a closed type into the runtime-distinguishable members narrowing
    /// can remove one at a time. r[impl lina.enum.variant-type] A union member
    /// that is itself an enum expands
    /// to that enum's variant layouts; every other type is its own member set.
    /// This is the stage-1 difference-type domain too.
    pub(crate) fn closed_members(&self, ty: &Ty) -> Vec<Ty> {
        match ty.clone().normalized(self) {
            Ty::Union(ms) => ms
                .into_iter()
                .flat_map(|member| self.closed_members(&member))
                .collect(),
            Ty::Adt(aid, args) | Ty::Identity(aid, args)
                if self.adts[aid].flags.contains(AdtFlags::IS_ENUM) =>
            {
                self.adts[aid]
                    .variants
                    .values()
                    .filter_map(|v| v.layout())
                    .map(|layout| Ty::Adt(layout, args.clone()))
                    .collect()
            }
            other => vec![other],
        }
    }

    // r[impl lina.union.difference]
    pub(crate) fn make_difference(
        &mut self,
        left: Annotation,
        right: Annotation,
        at: Location,
    ) -> Result<Ty> {
        let left_ident = match &left {
            Annotation::Ty(i) => Some(i.lexeme.clone()),
            Annotation::Path(ps) => ps.last().map(|p| p.lexeme.clone()),
            _ => None,
        };
        let left_ty = Ty::from_annotation(left, self)?;
        let mut members = self.closed_members(&left_ty);

        // A bare right-hand name first means a member/variant of the left, so
        // `Vehicle - Bike` need not resolve `Bike` as an independent item.
        let right_ty = if let Annotation::Ty(ident) = &right {
            members
                .iter()
                .find(|m| {
                    let name = match (*m).clone().normalized(self) {
                        Ty::Adt(aid, _) | Ty::Identity(aid, _) => self.adts[aid].name.clone(),
                        _ => String::new(),
                    };
                    name == ident.lexeme
                        || name.rsplit("::").next() == Some(ident.lexeme.as_str())
                        || left_ident
                            .as_deref()
                            .and_then(|l| name.strip_prefix(&format!("{l}::")))
                            == Some(ident.lexeme.as_str())
                })
                .cloned()
                .map(Ok)
                .unwrap_or_else(|| Ty::from_annotation(right.clone(), self))?
        } else {
            Ty::from_annotation(right.clone(), self)?
        };
        let removals = self.closed_members(&right_ty);
        for removal in &removals {
            if !members.iter().any(|m| m == removal) {
                return Err(crate::errors::DifferenceNotMember {
                    src: self.src(at),
                    at: at.into(),
                    left: left_ty.to_string(),
                    right: removal.to_string(),
                }
                .into());
            }
        }
        members.retain(|m| !removals.contains(m));
        if members.is_empty() {
            return Err(crate::errors::EmptyDifference {
                src: self.src(at),
                at: at.into(),
            }
            .into());
        }
        Ok(Ty::union(members))
    }

    /// Keep only the values of `scrut` that can answer `test`. r[impl lina.union.narrow]
    /// Runtime tags
    /// are the stage-1 discrimination mechanism. An option's positive half is
    /// its inner type: the successful test already proves the value non-null.
    pub(crate) fn narrow_in(&self, scrut: &Ty, test: &Ty) -> Ty {
        let scrut = scrut.clone().normalized(self);
        if let Ty::Option(inner) = scrut {
            return self.narrow_in(&inner, test);
        }
        if matches!(scrut, Ty::Any) {
            return test.clone();
        }
        let test_ids = self.runtime_ids(test);
        let kept: Vec<_> = self
            .closed_members(&scrut)
            .into_iter()
            .filter(|m| {
                let ids = self.runtime_ids(m);
                ids.iter().any(|id| test_ids.contains(id))
            })
            .collect();
        if kept.is_empty() {
            Ty::Never
        } else {
            Ty::union(kept)
        }
    }

    /// Remove values answering `test` from `scrut`. Null remains possible on
    /// an option: `(Car | Truck)?` minus `Car` is `Truck?`, not `Never`.
    pub(crate) fn narrow_out(&self, scrut: &Ty, test: &Ty) -> Ty {
        let scrut = scrut.clone().normalized(self);
        if let Ty::Option(inner) = scrut {
            return match self.narrow_out(&inner, test) {
                Ty::Never => Ty::Null,
                inner => Ty::Option(Box::new(inner)),
            };
        }
        if matches!(scrut, Ty::Any) {
            return scrut;
        }
        let test_ids = self.runtime_ids(test);
        let kept: Vec<_> = self
            .closed_members(&scrut)
            .into_iter()
            .filter(|m| {
                let ids = self.runtime_ids(m);
                !ids.iter().any(|id| test_ids.contains(id))
            })
            .collect();
        if kept.is_empty() {
            Ty::Never
        } else {
            Ty::union(kept)
        }
    }
}
