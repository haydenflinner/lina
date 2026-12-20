//! Schema-evolution checks for `pact Upgrade<From>`.
//!
//! Enforces three static invariants over `impl Upgrade<Old> for New` blocks:
//! 1. No self-upgrade (`impl Upgrade<T> for T`) and exact unary `upgrade(old)` arity.
//! 2. No cycles across the directed `Old -> New` migration graph.
//! 3. No silent field drops in struct-to-struct upgrades unless the body reads
//!    `old.<field>` or passes `old` whole to a helper.
//!
//! r[impl lina.cinch5.upgrade]

use crate::{
    FxHashMap, FxHashSet, Result, Solver,
    components::{AdtFlags, AdtId, Ty, TyExt},
    errors::{InvalidUpgrade, UpgradeCycle, UpgradeDroppedField},
};
use parse::{
    Access, Ast, Expr, ExprKind, Impl, ItemKind, NodeId, StmtKind, Visitor, components::Annotation,
    components::PatKind, walk_expr,
};
use shared::{Located, Location};

/// One verified directed migration edge `from -> target`.
// r[impl lina.cinch5.upgrade]
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UpgradeEdge {
    pub from: AdtId,
    pub target: AdtId,
    pub from_name: String,
    pub target_name: String,
    pub location: Location,
}

/// Collects all `Upgrade<From>` edges recorded on the solver in deterministic order.
// r[impl lina.cinch5.upgrade]
pub fn upgrade_edges(solver: &Solver) -> Vec<UpgradeEdge> {
    let mut pairs: Vec<(shared::PactId, AdtId)> = solver.pact_impls.iter().copied().collect();
    pairs.sort_by_key(|(pid, aid)| (aid.index(), pid.index()));

    let mut edges = Vec::new();
    for (pid, target_id) in pairs {
        let Some((base_pid, args)) = solver.inst_of.get(&pid) else {
            continue;
        };
        if solver.pacts[*base_pid].name != "Upgrade" {
            continue;
        }
        let Some(from_ty) = args.first() else {
            continue;
        };
        let norm_from = from_ty.clone().normalized(solver);
        let from_id = match &norm_from {
            Ty::Skolem(p) if *p == pid || *p == *base_pid => target_id,
            other => match adt_of_ty(other) {
                Some(id) => id,
                None => continue,
            },
        };
        let loc = upgrade_method_loc(solver, target_id);
        edges.push(UpgradeEdge {
            from: from_id,
            target: target_id,
            from_name: solver.adts[from_id].name.clone(),
            target_name: solver.adts[target_id].name.clone(),
            location: loc,
        });
    }
    edges
}

/// Checks every `impl Upgrade<From> for Target` in the solved program.
// r[impl lina.cinch5.upgrade]
pub fn check(solver: &mut Solver, asts: &[&Ast]) -> Result<()> {
    let mut ast_impls: Vec<(&Impl, Location)> = Vec::new();
    for ast in asts {
        for stmt in ast.stmts() {
            if let StmtKind::Item(item) = stmt.kind()
                && let ItemKind::Impl(imp) = item.kind()
                && imp.pact.as_ref().is_some_and(|p| p.lexeme == "Upgrade")
            {
                ast_impls.push((imp, item.location()));
            }
        }
    }

    // Validate syntactic shape on every `impl Upgrade<...>` block.
    for &(imp, loc) in &ast_impls {
        if imp.pact_args.len() != 1 {
            return Err(InvalidUpgrade {
                src: solver.src(loc),
                at: loc.into(),
                target: imp.target.lexeme.clone(),
                reason: format!(
                    "`Upgrade` expects exactly 1 source type argument, got {}",
                    imp.pact_args.len()
                ),
                help: format!(
                    "write `impl Upgrade<Old{}> for {}` with a single source type",
                    imp.target.lexeme, imp.target.lexeme
                ),
            }
            .into());
        }
        if let Some(upgrade_fn) = find_upgrade_fn(imp)
            && upgrade_fn.parameters.len() != 1
        {
            return Err(InvalidUpgrade {
                src: solver.src(upgrade_fn.name.location),
                at: upgrade_fn.name.location.into(),
                target: imp.target.lexeme.clone(),
                reason: format!(
                    "`upgrade` must take exactly 1 parameter (`old: From`), got {}",
                    upgrade_fn.parameters.len()
                ),
                help: format!(
                    "change the signature to `fn upgrade(old: {}) -> {}`",
                    imp.pact_args[0], imp.target.lexeme
                ),
            }
            .into());
        }
    }

    let edges = upgrade_edges(solver);
    let mut graph: FxHashMap<AdtId, Vec<(AdtId, Location)>> = FxHashMap::default();

    for edge in &edges {
        if edge.from == edge.target {
            return Err(InvalidUpgrade {
                src: solver.src(edge.location),
                at: edge.location.into(),
                target: edge.target_name.clone(),
                reason: format!("`{}` cannot upgrade from itself", edge.target_name),
                help: "implement `Upgrade<OldType>` between two distinct schema versions".into(),
            }
            .into());
        }
        graph
            .entry(edge.from)
            .or_default()
            .push((edge.target, edge.location));
    }

    check_cycles(solver, &graph)?;

    // Check struct-to-struct migrations for silently dropped fields.
    for &(imp, loc) in &ast_impls {
        let Some(upgrade_fn) = find_upgrade_fn(imp) else {
            continue;
        };
        let Some(param_name) = upgrade_fn
            .parameters
            .first()
            .and_then(|b| match b.left.kind() {
                PatKind::Ident(ident) => Some(ident.lexeme.clone()),
                _ => None,
            })
        else {
            continue;
        };
        let Some(from_name) = annotation_leaf_name(&imp.pact_args[0]) else {
            continue;
        };
        let Some((from_id, target_id)) = resolve_edge_pair(&edges, from_name, &imp.target.lexeme)
        else {
            continue;
        };

        let old_adt = &solver.adts[from_id];
        let new_adt = &solver.adts[target_id];
        if old_adt.flags.contains(AdtFlags::IS_ENUM)
            || old_adt.flags.contains(AdtFlags::IS_MODULE)
            || new_adt.flags.contains(AdtFlags::IS_ENUM)
            || new_adt.flags.contains(AdtFlags::IS_MODULE)
        {
            continue;
        }
        let (Some(old_struct), Some(new_struct)) =
            (old_adt.try_as_struct(), new_adt.try_as_struct())
        else {
            continue;
        };

        let new_field_names: FxHashSet<&str> = new_struct
            .fields
            .0
            .iter()
            .filter(|(_, field)| !field.constant)
            .map(|(name, _)| name.as_str())
            .collect();

        let missing: Vec<String> = old_struct
            .fields
            .0
            .iter()
            .filter(|(name, field)| !field.constant && !new_field_names.contains(name.as_str()))
            .map(|(name, _)| name.clone())
            .collect();
        if missing.is_empty() {
            continue;
        }

        let scan = scan_old_fields(&upgrade_fn.body, &param_name);
        if scan.escaped {
            continue;
        }
        for field in missing {
            if !scan.read_fields.contains(&field) {
                return Err(UpgradeDroppedField {
                    src: solver.src(loc),
                    at: loc.into(),
                    from_name: old_adt.name.clone(),
                    target_name: new_adt.name.clone(),
                    field: field.clone(),
                    help: format!(
                        "read `{param_name}.{field}` to map it into `{}`, or bind `let _ = {param_name}.{field}` to drop it explicitly",
                        new_adt.name
                    ),
                }
                .into());
            }
        }
    }

    Ok(())
}

fn find_upgrade_fn(imp: &Impl) -> Option<&parse::Function> {
    imp.items.iter().find_map(|item| match item.kind() {
        ItemKind::Function(func) if func.name.lexeme == "upgrade" => Some(func),
        _ => None,
    })
}

fn annotation_leaf_name(ann: &Annotation) -> Option<&str> {
    match ann {
        Annotation::Ty(ident) => Some(ident.lexeme.as_str()),
        Annotation::Path(parts) => parts.last().map(|id| id.lexeme.as_str()),
        Annotation::Applied(parts, _) => parts.last().map(|id| id.lexeme.as_str()),
        _ => None,
    }
}

fn resolve_edge_pair(
    edges: &[UpgradeEdge],
    from_leaf: &str,
    target_leaf: &str,
) -> Option<(AdtId, AdtId)> {
    edges.iter().find_map(|edge| {
        let from_match = edge.from_name == from_leaf
            || edge
                .from_name
                .rsplit("::")
                .next()
                .is_some_and(|tail| tail == from_leaf);
        let target_match = edge.target_name == target_leaf
            || edge
                .target_name
                .rsplit("::")
                .next()
                .is_some_and(|tail| tail == target_leaf);
        (from_match && target_match).then_some((edge.from, edge.target))
    })
}

fn adt_of_ty(ty: &Ty) -> Option<AdtId> {
    match ty {
        Ty::Adt(id, _) | Ty::Identity(id, _) => Some(*id),
        _ => None,
    }
}

fn upgrade_method_loc(solver: &Solver, target_id: AdtId) -> Location {
    let impls = &solver.adts[target_id].impls;
    impls
        .get("upgrade")
        .or_else(|| impls.get("upgrade@Upgrade"))
        .map_or_else(Location::default, |field| field.declaration_location)
}

fn check_cycles(solver: &Solver, graph: &FxHashMap<AdtId, Vec<(AdtId, Location)>>) -> Result<()> {
    let mut nodes: Vec<AdtId> = graph.keys().copied().collect();
    nodes.sort_by_key(|id| id.index());

    // 0 = unvisited, 1 = on current DFS stack, 2 = finished
    let mut state: FxHashMap<AdtId, u8> = FxHashMap::default();
    let mut stack: Vec<AdtId> = Vec::new();

    for start in nodes {
        if state.get(&start).copied().unwrap_or(0) == 0 {
            dfs_cycle(solver, graph, start, &mut state, &mut stack)?;
        }
    }
    Ok(())
}

fn dfs_cycle(
    solver: &Solver,
    graph: &FxHashMap<AdtId, Vec<(AdtId, Location)>>,
    node: AdtId,
    state: &mut FxHashMap<AdtId, u8>,
    stack: &mut Vec<AdtId>,
) -> Result<()> {
    state.insert(node, 1);
    stack.push(node);

    if let Some(neighbors) = graph.get(&node) {
        for &(next, loc) in neighbors {
            match state.get(&next).copied().unwrap_or(0) {
                1 => {
                    let start_idx = stack.iter().position(|&id| id == next).unwrap_or(0);
                    let mut parts: Vec<String> = stack[start_idx..]
                        .iter()
                        .map(|&id| solver.adts[id].name.clone())
                        .collect();
                    parts.push(solver.adts[next].name.clone());
                    return Err(UpgradeCycle {
                        src: solver.src(loc),
                        at: loc.into(),
                        chain: parts.join(" -> "),
                    }
                    .into());
                }
                0 => dfs_cycle(solver, graph, next, state, stack)?,
                _ => {}
            }
        }
    }

    stack.pop();
    state.insert(node, 2);
    Ok(())
}

#[derive(Default)]
struct OldFieldScan {
    param: String,
    read_fields: FxHashSet<String>,
    dot_base_ids: FxHashSet<NodeId>,
    escaped: bool,
}

impl Visitor for OldFieldScan {
    fn expr(&mut self, expr: &Expr) {
        match expr.kind() {
            ExprKind::Access(Access::Dot { left, right, .. }) => {
                if let ExprKind::Ident(ident) = left.kind()
                    && ident.lexeme == self.param
                {
                    self.dot_base_ids.insert(ident.id);
                    if let Some(field) = right.as_ident() {
                        self.read_fields.insert(field.lexeme.clone());
                    }
                }
            }
            ExprKind::Ident(ident)
                if ident.lexeme == self.param && !self.dot_base_ids.contains(&ident.id) =>
            {
                self.escaped = true;
            }
            _ => {}
        }
    }
}

fn scan_old_fields(body: &Expr, param: &str) -> OldFieldScan {
    let mut scan = OldFieldScan {
        param: param.to_string(),
        ..Default::default()
    };
    walk_expr(body, &mut scan);
    scan
}
