//! Module-enforced `opaque struct` and `opaque enum` privacy checking.
//!
//! An `opaque` type exposes its name and methods outside its defining module,
//! while keeping struct/enum constructors, enum variants, fields, and
//! destructuring patterns private to that defining module.
//!
//! r[impl lina.gleam4.opaque-types]

use crate::{
    FxHashMap, FxHashSet, Result, Solver,
    components::{Adt, AdtFlags, AdtId, DecKind, Ty, TyExt, Variant},
    errors::{OpaqueAccess, OpaqueDeclaredHere},
};
use parse::{
    Access, Ast, Expr, ExprKind, Item, ItemKind, Literal, NodeId, Visitor,
    components::{Pat, PatKind},
    walk_stmts,
};
use shared::{FileId, Located, Location};

/// Defining module ownership for one `opaque` ADT.
#[derive(Debug, Clone)]
struct OpaqueOwner {
    name: String,
    decl_loc: Location,
    module_name: Option<String>,
    file_id: FileId,
}

impl OpaqueOwner {
    fn allows(&self, current_module: Option<&str>, current_file: FileId) -> bool {
        match (&self.module_name, current_module) {
            (Some(owner_mod), Some(cur_mod)) => owner_mod == cur_mod,
            (None, None) => self.file_id == current_file,
            _ => false,
        }
    }
}

/// Marks `AdtFlags::IS_OPAQUE` on every `opaque struct` / `opaque enum` (`@opaque`).
// r[impl lina.gleam4.opaque-types]
struct OpaqueAdtMarker<'a> {
    solver: &'a mut Solver,
    module_name: Option<String>,
    owners: &'a mut FxHashMap<AdtId, OpaqueOwner>,
}

impl<'a> Visitor for OpaqueAdtMarker<'a> {
    fn item(&mut self, item: &Item) {
        if parse::gleam4::has_opaque_attr(item.attrs()) {
            let (name_id, name, decl_loc) = match item.kind() {
                ItemKind::Struct(s) => (s.name.id, s.name.lexeme.clone(), s.name.location),
                ItemKind::Enum(e) => (e.head.id, e.head.lexeme.clone(), e.head.location),
                _ => return,
            };
            if let Some(&dec) = self.solver.node_decs.get(&name_id)
                && let DecKind::Adt(aid) = self.solver.decs[dec].kind
            {
                self.solver.adts[aid].flags |= AdtFlags::IS_OPAQUE;
                self.owners.insert(
                    aid,
                    OpaqueOwner {
                        name,
                        decl_loc,
                        module_name: self.module_name.clone(),
                        file_id: item.location().file_id(),
                    },
                );
            }
        }
    }
}

/// Checks every constructor, field access, variant reference, and destructuring
/// pattern against `opaque` ADT ownership.
// r[impl lina.gleam4.opaque-types]
pub fn check(solver: &mut Solver, asts: &[&Ast]) -> Result<()> {
    let mut owners: FxHashMap<AdtId, OpaqueOwner> = FxHashMap::default();
    let mut ast_modules: Vec<Option<String>> = Vec::with_capacity(asts.len());
    for ast in asts {
        let mod_name = ast.module_name()?;
        ast_modules.push(mod_name.clone());
        let mut marker = OpaqueAdtMarker {
            solver,
            module_name: mod_name,
            owners: &mut owners,
        };
        walk_stmts(ast.stmts(), &mut marker);
    }
    if owners.is_empty() {
        return Ok(());
    }

    for (ast, mod_name) in asts.iter().zip(ast_modules.iter()) {
        let current_file = ast
            .own_stmts()
            .first()
            .map_or(0, |s| s.location().file_id());
        let mut checker = OpaqueChecker {
            solver,
            owners: &owners,
            current_module: mod_name.as_deref(),
            current_file,
            call_callees: FxHashSet::default(),
            error: None,
        };
        walk_stmts(ast.stmts(), &mut checker);
        if let Some(err) = checker.error {
            return Err(err);
        }
    }
    Ok(())
}

struct OpaqueChecker<'a> {
    solver: &'a Solver,
    owners: &'a FxHashMap<AdtId, OpaqueOwner>,
    current_module: Option<&'a str>,
    current_file: FileId,
    /// `NodeId` of expressions directly in call-callee position so `x.method()`
    /// stays permitted even if a method shares a name with a private field.
    call_callees: FxHashSet<NodeId>,
    error: Option<crate::Error>,
}

impl<'a> OpaqueChecker<'a> {
    fn adt_of_ty(&self, ty: &Ty) -> Option<AdtId> {
        match ty.clone().normalized(self.solver) {
            Ty::Adt(id, _) | Ty::Identity(id, _) => Some(id),
            _ => None,
        }
    }

    fn opaque_owner(&self, aid: AdtId) -> Option<&'a OpaqueOwner> {
        if !self.solver.adts[aid].flags.contains(AdtFlags::IS_OPAQUE) {
            return None;
        }
        self.owners.get(&aid)
    }

    fn deny(&mut self, owner: &OpaqueOwner, what: &str, access_at: Location) {
        if self.error.is_some() || owner.allows(self.current_module, self.current_file) {
            return;
        }
        self.error = Some(
            OpaqueAccess {
                src: self.solver.src(access_at),
                access_at: access_at.into(),
                what: what.to_string(),
                name: owner.name.clone(),
                declaration: vec![OpaqueDeclaredHere {
                    src: self.solver.src(owner.decl_loc),
                    at: owner.decl_loc.into(),
                    name: owner.name.clone(),
                }],
            }
            .into(),
        );
    }

    fn check_dec_constructor(&mut self, node_id: NodeId, what: &str, at: Location) {
        let Some(&dec) = self.solver.node_decs.get(&node_id) else {
            return;
        };
        match self.solver.decs[dec].kind {
            DecKind::Variant { parent, .. } => {
                if let Some(owner) = self.opaque_owner(parent) {
                    self.deny(owner, what, at);
                }
            }
            DecKind::Adt(aid) => {
                if let Some(owner) = self.opaque_owner(aid) {
                    self.deny(owner, what, at);
                }
            }
            _ => {}
        }
    }

    fn is_method_name(&self, aid: AdtId, name: &str) -> bool {
        let adt = &self.solver.adts[aid];
        adt.impls.contains_key(name)
            || adt.native_overloads.contains_key(name)
            || adt.overloads.contains_key(name)
    }

    fn has_struct_field(&self, aid: AdtId, name: &str) -> bool {
        matches!(
            self.solver.adts[aid].variants.get(Adt::STRUCT_VARIANT_NAME),
            Some(Variant::Struct(sv)) if sv.fields.0.contains_key(name)
        )
    }
}

impl<'a> Visitor for OpaqueChecker<'a> {
    fn expr(&mut self, expr: &Expr) {
        if self.error.is_some() {
            return;
        }
        match expr.kind() {
            ExprKind::Call(call) => {
                self.call_callees.insert(call.left.id());
                self.check_dec_constructor(call.left.id(), "constructor", expr.location());
            }
            ExprKind::Literal(Literal::Struct(sl)) => {
                let target = self
                    .solver
                    .node_ty(expr.id())
                    .and_then(|ty| self.adt_of_ty(&ty))
                    .or_else(|| {
                        self.solver
                            .node_decs
                            .get(&sl.name.id())
                            .and_then(|&d| self.solver.decs[d].kind.as_adt())
                    });
                if let Some(aid) = target
                    && let Some(owner) = self.opaque_owner(aid)
                {
                    self.deny(owner, "constructor", expr.location());
                    return;
                }
            }
            ExprKind::Access(Access::Dot { left, right, .. }) => {
                if let ExprKind::Ident(field) = right.kind()
                    && let Some(ty) = self.solver.node_ty(left.id())
                    && let Some(aid) = self.adt_of_ty(&ty)
                    && let Some(owner) = self.opaque_owner(aid)
                {
                    let is_method_call = self.call_callees.contains(&expr.id())
                        && self.is_method_name(aid, &field.lexeme);
                    if !is_method_call && self.has_struct_field(aid, &field.lexeme) {
                        self.deny(owner, &format!("field `{}`", field.lexeme), expr.location());
                        return;
                    }
                }
            }
            ExprKind::Access(Access::DoubleColon { .. }) => {
                self.check_dec_constructor(expr.id(), "variant", expr.location());
            }
            _ => {}
        }
    }

    fn pat(&mut self, pat: &Pat) {
        if self.error.is_some() {
            return;
        }
        match pat.kind() {
            PatKind::Struct(path, _) => {
                self.check_dec_constructor(pat.id(), "pattern", pat.location());
                self.check_dec_constructor(path.id(), "pattern", pat.location());
                if let Some(ty) = self.solver.node_ty(pat.id())
                    && let Some(aid) = self.adt_of_ty(&ty)
                    && let Some(owner) = self.opaque_owner(aid)
                {
                    self.deny(owner, "pattern", pat.location());
                    return;
                }
            }
            PatKind::TupleVariant(path, _) | PatKind::Variant(path) => {
                self.check_dec_constructor(pat.id(), "variant pattern", pat.location());
                self.check_dec_constructor(path.id(), "variant pattern", pat.location());
            }
            _ => {}
        }
    }
}
