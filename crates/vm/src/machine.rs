// r[impl lina.machine.explore]
// r[impl lina.machine.counterexample]
//! Bounded BFS state-space model checker with shortest safety counterexamples,
//! liveness lasso-cycle detection, and explicit search-cap reporting.

use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

use compile::MachineSpec;

use crate::{Ctx, DictMap, Fields, Inspect, Val, Vm};

/// Outcome of exploring one `machine` specification.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MachineStatus {
    /// Exhaustively explored within bounds; all invariants and liveness checks held.
    Passed,
    /// A safety invariant returned `false` on a reachable state.
    InvariantViolated,
    /// A reachable cycle (including stuttering/self-loop deadlocks) never
    /// satisfied an `eventually` liveness property.
    EventuallyViolated,
    /// The state or depth bound was reached before finishing exhaustive search.
    /// Never silently reported as `Passed`.
    Capped,
}

impl MachineStatus {
    /// Stable lowercase identifier for `--json` output.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Passed => "passed",
            Self::InvariantViolated => "invariant_violated",
            Self::EventuallyViolated => "eventually_violated",
            Self::Capped => "capped",
        }
    }

    /// True only when the search completed exhaustively with no violations.
    pub fn is_ok(&self) -> bool {
        matches!(self, Self::Passed)
    }
}

/// One field that changed between consecutive states in a counterexample trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineFieldDiff {
    pub field: String,
    pub before: String,
    pub after: String,
}

/// One step in a shortest counterexample or lasso-cycle trace.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineTraceStep {
    pub index: usize,
    pub action: String,
    pub state: String,
    pub state_fields: BTreeMap<String, String>,
    pub diffs: Vec<MachineFieldDiff>,
}

/// Complete verification report for one `machine` declaration.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MachineReport {
    pub name: String,
    pub status: MachineStatus,
    pub states_explored: usize,
    pub max_depth_reached: usize,
    pub max_states_cap: u64,
    pub max_depth_cap: u64,
    pub capped: bool,
    pub cap_reason: Option<String>,
    pub property: Option<String>,
    pub property_kind: Option<String>,
    /// Index into `steps` where a liveness lasso cycle closes back onto itself.
    pub cycle_start: Option<usize>,
    pub steps: Vec<MachineTraceStep>,
    pub error: Option<String>,
}

impl MachineReport {
    /// Render a readable multi-line report including the shortest counterexample
    /// trace, field diffs, lasso-cycle marker, or cap-hit warning.
    pub fn format_human(&self) -> String {
        let mut out = String::new();
        out.push_str(&format!(
            "machine `{}`: {} ({} states, max depth {})",
            self.name,
            self.status.as_str(),
            self.states_explored,
            self.max_depth_reached
        ));
        if let (Some(kind), Some(prop)) = (&self.property_kind, &self.property) {
            out.push_str(&format!(" — {kind} `{prop}` failed"));
        }
        if let Some(reason) = &self.cap_reason {
            out.push_str(&format!(" — search capped at {reason}"));
        }
        if let Some(err) = &self.error {
            out.push_str(&format!(" — error: {err}"));
        }
        for step in &self.steps {
            let cycle_tag = if self.cycle_start == Some(step.index) {
                " [cycle start]"
            } else {
                ""
            };
            out.push_str(&format!(
                "\n  [{}] {} -> {}{cycle_tag}",
                step.index, step.action, step.state
            ));
            for diff in &step.diffs {
                out.push_str(&format!(
                    "\n      {}: {} -> {}",
                    diff.field, diff.before, diff.after
                ));
            }
        }
        if let Some(cs) = self.cycle_start {
            out.push_str(&format!("\n  ... loops back to step [{cs}]"));
        }
        out
    }
}

/// Pure-Rust graph node used by the bounded BFS explorer and lasso detector.
#[derive(Debug, Clone)]
pub struct StateNode<S> {
    pub state: S,
    pub fingerprint: String,
    pub rendered: String,
    pub fields: BTreeMap<String, String>,
    pub depth: usize,
    pub parent: Option<usize>,
    pub action: String,
    /// Outgoing edges `(action_name, target_state_index)`.
    pub edges: Vec<(String, usize)>,
}

/// Generic bounded BFS explorer over any transition function with an explicit
/// mutable context (avoiding aliasing or `unsafe` when driving a live [`Vm`]).
#[allow(clippy::too_many_arguments)]
pub fn explore_bounded_ctx<C, S, FInit, FStep, FPred, FRender, FFields>(
    ctx: &mut C,
    name: &str,
    max_states: u64,
    max_depth: u64,
    init_states: FInit,
    mut step_fns: Vec<(String, FStep)>,
    mut invariants: Vec<(String, FPred)>,
    mut eventually: Vec<(String, FPred)>,
    render: FRender,
    extract_fields: FFields,
) -> MachineReport
where
    S: Clone,
    FInit: FnOnce(&mut C) -> Result<Vec<(String, S)>, String>,
    FStep: FnMut(&mut C, &S) -> Result<S, String>,
    FPred: FnMut(&mut C, &S) -> Result<bool, String>,
    FRender: Fn(&S) -> String,
    FFields: Fn(&S) -> BTreeMap<String, String>,
{
    let cap_states = max_states.max(1) as usize;
    let cap_depth = max_depth as usize;

    let inits = match init_states(ctx) {
        Ok(list) => list,
        Err(err) => {
            return MachineReport {
                name: name.to_string(),
                status: MachineStatus::InvariantViolated,
                states_explored: 0,
                max_depth_reached: 0,
                max_states_cap: max_states,
                max_depth_cap: max_depth,
                capped: false,
                cap_reason: None,
                property: None,
                property_kind: None,
                cycle_start: None,
                steps: Vec::new(),
                error: Some(err),
            };
        }
    };

    let mut nodes: Vec<StateNode<S>> = Vec::new();
    let mut visited: HashMap<String, usize> = HashMap::new();
    let mut queue: VecDeque<usize> = VecDeque::new();
    let mut max_depth_reached: usize = 0;
    let mut cap_reason: Option<String> = None;

    for (label, state) in inits {
        let rendered = render(&state);
        let fingerprint = rendered.clone();
        if visited.contains_key(&fingerprint) {
            continue;
        }
        if nodes.len() >= cap_states {
            cap_reason = Some(format!("max_states={max_states}"));
            break;
        }
        let idx = nodes.len();
        let fields = extract_fields(&state);
        visited.insert(fingerprint.clone(), idx);
        nodes.push(StateNode {
            state,
            fingerprint,
            rendered,
            fields,
            depth: 0,
            parent: None,
            action: label,
            edges: Vec::new(),
        });
        queue.push_back(idx);

        // Safety check on initial states before expanding transitions.
        for (inv_name, pred) in invariants.iter_mut() {
            match pred(ctx, &nodes[idx].state) {
                Ok(true) => {}
                Ok(false) => {
                    return MachineReport {
                        name: name.to_string(),
                        status: MachineStatus::InvariantViolated,
                        states_explored: nodes.len(),
                        max_depth_reached,
                        max_states_cap: max_states,
                        max_depth_cap: max_depth,
                        capped: false,
                        cap_reason: None,
                        property: Some(inv_name.clone()),
                        property_kind: Some("invariant".to_string()),
                        cycle_start: None,
                        steps: build_trace(&nodes, idx, None),
                        error: None,
                    };
                }
                Err(err) => {
                    return MachineReport {
                        name: name.to_string(),
                        status: MachineStatus::InvariantViolated,
                        states_explored: nodes.len(),
                        max_depth_reached,
                        max_states_cap: max_states,
                        max_depth_cap: max_depth,
                        capped: false,
                        cap_reason: None,
                        property: Some(inv_name.clone()),
                        property_kind: Some("invariant".to_string()),
                        cycle_start: None,
                        steps: build_trace(&nodes, idx, None),
                        error: Some(err),
                    };
                }
            }
        }
    }

    // Standard BFS guarantees the first invariant violation found has minimum depth.
    while let Some(cur) = queue.pop_front() {
        let cur_depth = nodes[cur].depth;
        if cur_depth > max_depth_reached {
            max_depth_reached = cur_depth;
        }
        if cur_depth >= cap_depth {
            if !step_fns.is_empty() && cap_reason.is_none() {
                // Only flag max_depth cap if a step actually yields an unvisited state.
                let cur_state = nodes[cur].state.clone();
                for (_action, step_fn) in step_fns.iter_mut() {
                    if let Ok(next_state) = step_fn(ctx, &cur_state) {
                        let next_fp = render(&next_state);
                        if !visited.contains_key(&next_fp) {
                            cap_reason = Some(format!("max_depth={max_depth}"));
                            break;
                        }
                    }
                }
            }
            continue;
        }

        let cur_state = nodes[cur].state.clone();
        for (action_name, step_fn) in step_fns.iter_mut() {
            let next_state = match step_fn(ctx, &cur_state) {
                Ok(s) => s,
                Err(err) => {
                    return MachineReport {
                        name: name.to_string(),
                        status: MachineStatus::InvariantViolated,
                        states_explored: nodes.len(),
                        max_depth_reached,
                        max_states_cap: max_states,
                        max_depth_cap: max_depth,
                        capped: false,
                        cap_reason: None,
                        property: None,
                        property_kind: Some("step".to_string()),
                        cycle_start: None,
                        steps: build_trace(&nodes, cur, None),
                        error: Some(format!("step `{action_name}` failed: {err}")),
                    };
                }
            };
            let next_rendered = render(&next_state);
            if let Some(&existing) = visited.get(&next_rendered) {
                nodes[cur].edges.push((action_name.clone(), existing));
                continue;
            }
            if nodes.len() >= cap_states {
                if cap_reason.is_none() {
                    cap_reason = Some(format!("max_states={max_states}"));
                }
                break;
            }
            let next_idx = nodes.len();
            let next_depth = cur_depth + 1;
            if next_depth > max_depth_reached {
                max_depth_reached = next_depth;
            }
            let fields = extract_fields(&next_state);
            visited.insert(next_rendered.clone(), next_idx);
            nodes.push(StateNode {
                state: next_state,
                fingerprint: next_rendered.clone(),
                rendered: next_rendered,
                fields,
                depth: next_depth,
                parent: Some(cur),
                action: action_name.clone(),
                edges: Vec::new(),
            });
            nodes[cur].edges.push((action_name.clone(), next_idx));
            queue.push_back(next_idx);

            for (inv_name, pred) in invariants.iter_mut() {
                match pred(ctx, &nodes[next_idx].state) {
                    Ok(true) => {}
                    Ok(false) => {
                        return MachineReport {
                            name: name.to_string(),
                            status: MachineStatus::InvariantViolated,
                            states_explored: nodes.len(),
                            max_depth_reached,
                            max_states_cap: max_states,
                            max_depth_cap: max_depth,
                            capped: false,
                            cap_reason: None,
                            property: Some(inv_name.clone()),
                            property_kind: Some("invariant".to_string()),
                            cycle_start: None,
                            steps: build_trace(&nodes, next_idx, None),
                            error: None,
                        };
                    }
                    Err(err) => {
                        return MachineReport {
                            name: name.to_string(),
                            status: MachineStatus::InvariantViolated,
                            states_explored: nodes.len(),
                            max_depth_reached,
                            max_states_cap: max_states,
                            max_depth_cap: max_depth,
                            capped: false,
                            cap_reason: None,
                            property: Some(inv_name.clone()),
                            property_kind: Some("invariant".to_string()),
                            cycle_start: None,
                            steps: build_trace(&nodes, next_idx, None),
                            error: Some(err),
                        };
                    }
                }
            }
        }
    }

    // Liveness checking: find a reachable cycle in which `eventually` never holds.
    for (evt_name, pred) in eventually.iter_mut() {
        let mut satisfies = vec![false; nodes.len()];
        for (i, node) in nodes.iter().enumerate() {
            match pred(ctx, &node.state) {
                Ok(v) => satisfies[i] = v,
                Err(err) => {
                    return MachineReport {
                        name: name.to_string(),
                        status: MachineStatus::EventuallyViolated,
                        states_explored: nodes.len(),
                        max_depth_reached,
                        max_states_cap: max_states,
                        max_depth_cap: max_depth,
                        capped: false,
                        cap_reason: None,
                        property: Some(evt_name.clone()),
                        property_kind: Some("eventually".to_string()),
                        cycle_start: None,
                        steps: build_trace(&nodes, i, None),
                        error: Some(err),
                    };
                }
            }
        }

        if let Some((lasso_nodes, lasso_actions, cycle_start)) = find_bad_lasso(&nodes, &satisfies)
        {
            let steps = build_lasso_trace(&nodes, &lasso_nodes, &lasso_actions);
            return MachineReport {
                name: name.to_string(),
                status: MachineStatus::EventuallyViolated,
                states_explored: nodes.len(),
                max_depth_reached,
                max_states_cap: max_states,
                max_depth_cap: max_depth,
                capped: false,
                cap_reason: None,
                property: Some(evt_name.clone()),
                property_kind: Some("eventually".to_string()),
                cycle_start: Some(cycle_start),
                steps,
                error: None,
            };
        }
    }

    if let Some(reason) = cap_reason {
        return MachineReport {
            name: name.to_string(),
            status: MachineStatus::Capped,
            states_explored: nodes.len(),
            max_depth_reached,
            max_states_cap: max_states,
            max_depth_cap: max_depth,
            capped: true,
            cap_reason: Some(reason),
            property: None,
            property_kind: None,
            cycle_start: None,
            steps: Vec::new(),
            error: None,
        };
    }

    MachineReport {
        name: name.to_string(),
        status: MachineStatus::Passed,
        states_explored: nodes.len(),
        max_depth_reached,
        max_states_cap: max_states,
        max_depth_cap: max_depth,
        capped: false,
        cap_reason: None,
        property: None,
        property_kind: None,
        cycle_start: None,
        steps: Vec::new(),
        error: None,
    }
}

/// Generic bounded BFS explorer over any transition function, testable with
/// pure Rust state machines as well as live VM-compiled `MachineSpec`s.
#[allow(clippy::too_many_arguments)]
pub fn explore_bounded<S, FInit, FStep, FPred, FRender, FFields>(
    name: &str,
    max_states: u64,
    max_depth: u64,
    init_states: FInit,
    step_fns: Vec<(String, FStep)>,
    invariants: Vec<(String, FPred)>,
    eventually: Vec<(String, FPred)>,
    render: FRender,
    extract_fields: FFields,
) -> MachineReport
where
    S: Clone,
    FInit: FnOnce() -> Result<Vec<(String, S)>, String>,
    FStep: FnMut(&S) -> Result<S, String>,
    FPred: FnMut(&S) -> Result<bool, String>,
    FRender: Fn(&S) -> String,
    FFields: Fn(&S) -> BTreeMap<String, String>,
{
    let mut unit = ();
    let steps = step_fns
        .into_iter()
        .map(|(n, mut f)| {
            let w: Box<dyn FnMut(&mut (), &S) -> Result<S, String>> =
                Box::new(move |_: &mut (), s: &S| f(s));
            (n, w)
        })
        .collect();
    let invs = invariants
        .into_iter()
        .map(|(n, mut f)| {
            let w: Box<dyn FnMut(&mut (), &S) -> Result<bool, String>> =
                Box::new(move |_: &mut (), s: &S| f(s));
            (n, w)
        })
        .collect();
    let evts = eventually
        .into_iter()
        .map(|(n, mut f)| {
            let w: Box<dyn FnMut(&mut (), &S) -> Result<bool, String>> =
                Box::new(move |_: &mut (), s: &S| f(s));
            (n, w)
        })
        .collect();
    explore_bounded_ctx(
        &mut unit,
        name,
        max_states,
        max_depth,
        move |_: &mut ()| init_states(),
        steps,
        invs,
        evts,
        render,
        extract_fields,
    )
}

/// Find a shortest-prefix lasso cycle `(prefix + cycle, actions, cycle_start)`
/// among nodes where `satisfies[i] == false`.
fn find_bad_lasso<S>(
    nodes: &[StateNode<S>],
    satisfies: &[bool],
) -> Option<(Vec<usize>, Vec<String>, usize)> {
    // Only search from root nodes (depth == 0) that do not already satisfy the property.
    let mut visited = HashSet::new();
    let mut stack: Vec<usize> = Vec::new();
    let mut actions: Vec<String> = Vec::new();
    let mut on_stack: HashMap<usize, usize> = HashMap::new();

    for (root, node) in nodes.iter().enumerate() {
        if node.depth != 0 || satisfies[root] {
            continue;
        }
        if let Some(found) = dfs_lasso(
            root,
            nodes,
            satisfies,
            &mut visited,
            &mut stack,
            &mut actions,
            &mut on_stack,
        ) {
            return Some(found);
        }
    }
    None
}

fn dfs_lasso<S>(
    cur: usize,
    nodes: &[StateNode<S>],
    satisfies: &[bool],
    visited: &mut HashSet<usize>,
    stack: &mut Vec<usize>,
    actions: &mut Vec<String>,
    on_stack: &mut HashMap<usize, usize>,
) -> Option<(Vec<usize>, Vec<String>, usize)> {
    on_stack.insert(cur, stack.len());
    stack.push(cur);

    for (act, next) in &nodes[cur].edges {
        if satisfies[*next] {
            continue;
        }
        if let Some(&pos) = on_stack.get(next) {
            let mut path = stack.clone();
            let mut path_actions = actions.clone();
            path_actions.push(act.clone());
            // Record the closing transition label on the final cycle step.
            path.push(*next);
            return Some((path, path_actions, pos));
        }
        if !visited.contains(next) {
            actions.push(act.clone());
            if let Some(found) =
                dfs_lasso(*next, nodes, satisfies, visited, stack, actions, on_stack)
            {
                return Some(found);
            }
            actions.pop();
        }
    }

    stack.pop();
    on_stack.remove(&cur);
    visited.insert(cur);
    None
}

fn compute_diffs(
    before: &BTreeMap<String, String>,
    after: &BTreeMap<String, String>,
) -> Vec<MachineFieldDiff> {
    let mut diffs = Vec::new();
    for (k, v_after) in after {
        match before.get(k) {
            Some(v_before) if v_before == v_after => {}
            Some(v_before) => diffs.push(MachineFieldDiff {
                field: k.clone(),
                before: v_before.clone(),
                after: v_after.clone(),
            }),
            None => diffs.push(MachineFieldDiff {
                field: k.clone(),
                before: "<none>".to_string(),
                after: v_after.clone(),
            }),
        }
    }
    diffs
}

fn build_trace<S>(
    nodes: &[StateNode<S>],
    target: usize,
    _cycle_start: Option<usize>,
) -> Vec<MachineTraceStep> {
    let mut indices = Vec::new();
    let mut cur = Some(target);
    while let Some(idx) = cur {
        indices.push(idx);
        cur = nodes[idx].parent;
    }
    indices.reverse();

    let mut steps: Vec<MachineTraceStep> = Vec::with_capacity(indices.len());
    for (pos, idx) in indices.into_iter().enumerate() {
        let node = &nodes[idx];
        let diffs = if pos == 0 {
            Vec::new()
        } else {
            let prev = &steps[pos - 1];
            compute_diffs(&prev.state_fields, &node.fields)
        };
        steps.push(MachineTraceStep {
            index: pos,
            action: node.action.clone(),
            state: node.rendered.clone(),
            state_fields: node.fields.clone(),
            diffs,
        });
    }
    steps
}

fn build_lasso_trace<S>(
    nodes: &[StateNode<S>],
    path: &[usize],
    actions: &[String],
) -> Vec<MachineTraceStep> {
    let mut steps: Vec<MachineTraceStep> = Vec::with_capacity(path.len());
    for (pos, &idx) in path.iter().enumerate() {
        let node = &nodes[idx];
        let action = if pos == 0 {
            node.action.clone()
        } else {
            actions
                .get(pos - 1)
                .cloned()
                .unwrap_or_else(|| node.action.clone())
        };
        let diffs = if pos == 0 {
            Vec::new()
        } else {
            let prev = &steps[pos - 1];
            compute_diffs(&prev.state_fields, &node.fields)
        };
        steps.push(MachineTraceStep {
            index: pos,
            action,
            state: node.rendered.clone(),
            state_fields: node.fields.clone(),
            diffs,
        });
    }
    steps
}

/// Deterministic canonical string rendering for an [`Inspect`] state value.
pub fn format_inspect_canonical(val: &Inspect) -> String {
    match val {
        Inspect::Null => "null".to_string(),
        Inspect::Bool(b) => b.to_string(),
        Inspect::Int(i) => i.to_string(),
        Inspect::Float(f) => {
            if f.is_nan() {
                "NaN".to_string()
            } else if *f == 0.0 {
                "0.0".to_string()
            } else {
                format!("{f}")
            }
        }
        Inspect::Dec(d) => d.clone(),
        Inspect::Str(s) => format!("{s:?}"),
        Inspect::Array(items) => {
            let parts: Vec<String> = items.iter().map(format_inspect_canonical).collect();
            format!("[{}]", parts.join(", "))
        }
        Inspect::Ints(items) => {
            let parts: Vec<String> = items.iter().map(i64::to_string).collect();
            format!("[{}]", parts.join(", "))
        }
        Inspect::Floats(items) => {
            let parts: Vec<String> = items.iter().map(|f| format!("{f}")).collect();
            format!("[{}]", parts.join(", "))
        }
        Inspect::Dict(entries) => {
            let mut sorted: Vec<(&str, &Inspect)> =
                entries.iter().map(|(k, v)| (k.as_str(), v)).collect();
            sorted.sort_by_key(|(k, _)| *k);
            let parts: Vec<String> = sorted
                .into_iter()
                .map(|(k, v)| format!("{k:?}: {}", format_inspect_canonical(v)))
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        Inspect::Instance {
            type_name, fields, ..
        } => {
            if fields.is_empty() {
                type_name.clone()
            } else {
                let parts: Vec<String> = fields
                    .iter()
                    .map(|(k, v)| format!("{k} = {}", format_inspect_canonical(v)))
                    .collect();
                format!("{type_name} {{ {} }}", parts.join(", "))
            }
        }
        Inspect::Fn(bid) => format!("<fn {:?}>", bid),
        Inspect::Raised(inner) => format!("raised({})", format_inspect_canonical(inner)),
        Inspect::Table { cols, rows, .. } => format!("<table {}x{}>", rows.len(), cols.len()),
        Inspect::Other => "<other>".to_string(),
        Inspect::Cycle => "<cycle>".to_string(),
    }
}

/// Extract displayable field key-value pairs from an [`Inspect`] state value.
pub fn extract_inspect_fields(val: &Inspect) -> BTreeMap<String, String> {
    let mut map = BTreeMap::new();
    match val {
        Inspect::Instance {
            type_name, fields, ..
        } => {
            if fields.is_empty() {
                map.insert("variant".to_string(), type_name.clone());
            } else {
                for (k, v) in fields {
                    map.insert(k.clone(), format_inspect_canonical(v));
                }
            }
        }
        Inspect::Dict(entries) => {
            for (k, v) in entries {
                map.insert(k.clone(), format_inspect_canonical(v));
            }
        }
        other => {
            map.insert("value".to_string(), format_inspect_canonical(other));
        }
    }
    map
}

/// Reconstruct a live GC [`Val`] from a gc-free [`Inspect`] snapshot using the
/// loaded program's struct and field metadata.
pub(crate) fn inspect_to_val<'gc>(ctx: Ctx<'gc>, val: &Inspect) -> Result<Val<'gc>, String> {
    match val {
        Inspect::Null => Ok(Val::Null),
        Inspect::Bool(b) => Ok(Val::Bool(*b)),
        Inspect::Int(i) => Ok(Val::Int(*i)),
        Inspect::Float(f) => Ok(Val::Float(*f)),
        Inspect::Dec(text) => text
            .parse::<f64>()
            .ok()
            .and_then(|f| shared::dec::Dec::from_f64(f).ok())
            .map(Val::Dec)
            .ok_or_else(|| format!("cannot reconstruct decimal `{text}`")),
        Inspect::Str(s) => Ok(Val::Str(ctx.intern(s))),
        Inspect::Array(items) => {
            let mut vals = Vec::with_capacity(items.len());
            for item in items {
                vals.push(inspect_to_val(ctx, item)?);
            }
            Ok(ctx.array_val(vals))
        }
        Inspect::Ints(items) => Ok(Val::IntArray(ctx.new_int_array(items.as_ref().clone()))),
        Inspect::Floats(items) => Ok(Val::FloatArray(ctx.new_float_array(items.as_ref().clone()))),
        Inspect::Dict(entries) => {
            let mut map = DictMap::new();
            for (k, v) in entries {
                let key = ctx.intern(k);
                let vv = inspect_to_val(ctx, v)?;
                map.insert(key, vv);
            }
            Ok(Val::Dict(ctx.new_dict(map)))
        }
        Inspect::Instance {
            type_name, fields, ..
        } => {
            let struct_names = ctx.state().struct_names.borrow();
            let struct_id = struct_names
                .iter()
                .position(|n| n == type_name)
                .ok_or_else(|| format!("unknown struct or variant `{type_name}`"))?
                as u32;
            drop(struct_names);

            let field_names_all = ctx.state().field_names.borrow();
            let expected_fields = field_names_all
                .get(struct_id as usize)
                .ok_or_else(|| format!("missing field metadata for `{type_name}`"))?;
            let mut slot_vals = Vec::with_capacity(expected_fields.len());
            for fname in expected_fields {
                let found = fields.iter().find(|(k, _)| k == fname);
                let fv = match found {
                    Some((_, v)) => inspect_to_val(ctx, v)?,
                    None => Val::Null,
                };
                slot_vals.push(fv);
            }
            drop(field_names_all);
            Ok(Val::Instance(
                ctx.new_instance(struct_id, Fields::new(slot_vals)),
            ))
        }
        other => Err(format!(
            "unsupported state value in model checker: {other:?}"
        )),
    }
}

impl Vm {
    /// The compiled `machine` specs loaded into this VM.
    pub fn machines(&self) -> &[MachineSpec] {
        &self.machines
    }

    /// Check all loaded `machine` specifications using bounded BFS.
    pub fn run_machines(&mut self, filter: Option<&str>) -> Vec<MachineReport> {
        let specs = self.machines.clone();
        let mut reports = Vec::new();
        for spec in specs {
            if let Some(target) = filter
                && spec.name != target
                && !spec.steps.iter().any(|e| e.name == target)
                && !spec.invariants.iter().any(|e| e.name == target)
                && !spec.eventually.iter().any(|e| e.name == target)
            {
                continue;
            }
            reports.push(self.run_machine(&spec));
        }
        reports
    }

    /// Model-check one compiled [`MachineSpec`] via bounded BFS + lasso detection.
    pub fn run_machine(&mut self, spec: &MachineSpec) -> MachineReport {
        let init_entries = spec.inits.clone();
        let step_fns: Vec<(
            String,
            Box<dyn FnMut(&mut Vm, &Inspect) -> Result<Inspect, String>>,
        )> = spec
            .steps
            .iter()
            .map(|entry| {
                let body = entry.body;
                let name = entry.name.clone();
                let f: Box<dyn FnMut(&mut Vm, &Inspect) -> Result<Inspect, String>> =
                    Box::new(move |vm: &mut Vm, s: &Inspect| {
                        vm.call_body_inspect(body, std::slice::from_ref(s))
                            .map_err(|e| e.to_string())
                    });
                (name, f)
            })
            .collect();

        let invariants: Vec<(
            String,
            Box<dyn FnMut(&mut Vm, &Inspect) -> Result<bool, String>>,
        )> = spec
            .invariants
            .iter()
            .map(|entry| {
                let body = entry.body;
                let name = entry.name.clone();
                let f: Box<dyn FnMut(&mut Vm, &Inspect) -> Result<bool, String>> =
                    Box::new(move |vm: &mut Vm, s: &Inspect| {
                        match vm.call_body_inspect(body, std::slice::from_ref(s)) {
                            Ok(Inspect::Bool(b)) => Ok(b),
                            Ok(other) => {
                                Err(format!("invariant returned {other:?}, expected bool"))
                            }
                            Err(e) => Err(e.to_string()),
                        }
                    });
                (name, f)
            })
            .collect();

        let eventually: Vec<(
            String,
            Box<dyn FnMut(&mut Vm, &Inspect) -> Result<bool, String>>,
        )> = spec
            .eventually
            .iter()
            .map(|entry| {
                let body = entry.body;
                let name = entry.name.clone();
                let f: Box<dyn FnMut(&mut Vm, &Inspect) -> Result<bool, String>> =
                    Box::new(move |vm: &mut Vm, s: &Inspect| {
                        match vm.call_body_inspect(body, std::slice::from_ref(s)) {
                            Ok(Inspect::Bool(b)) => Ok(b),
                            Ok(other) => {
                                Err(format!("eventually returned {other:?}, expected bool"))
                            }
                            Err(e) => Err(e.to_string()),
                        }
                    });
                (name, f)
            })
            .collect();

        explore_bounded_ctx(
            self,
            &spec.name,
            spec.max_states,
            spec.max_depth,
            move |vm: &mut Vm| {
                let mut out = Vec::with_capacity(init_entries.len());
                for entry in init_entries {
                    let val = vm
                        .call_body_inspect(entry.body, &[])
                        .map_err(|e| e.to_string())?;
                    out.push((entry.name, val));
                }
                Ok(out)
            },
            step_fns,
            invariants,
            eventually,
            format_inspect_canonical,
            extract_inspect_fields,
        )
    }
}
