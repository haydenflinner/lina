//! Pure graph planning for std::ecs. Names are only resolved once, at compile.
// r[impl lina.std.ecs.schedule]
use macros::native;
use serde_json::{Value, json};
use vm::{Ctx, anon, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add(__ecs_graph);
    api.add(__ecs_cast);
    api.add(__ecs_keep);
    api.add(__ecs_us);
}

/// `__ecs_cast(v)`: a stored `any` back at the type its key names. The
/// world keys each column by the static type that filled it, so the value
/// already has that shape and the cast moves no data.
// r[impl lina.std.ecs.native-values]
#[native]
fn __ecs_cast<'gc>(v: anon::T<'gc>) -> anon::U<'gc> {
    anon::Anon(v.0)
}

/// `__ecs_keep(v)`: freeze a value the world keeps, as a `const` is frozen.
/// World versions then share it without a copy, and a system that tries to
/// change its by-value argument in place fails instead of editing history.
#[native]
fn __ecs_keep<'gc>(ctx: Ctx<'gc>, v: anon::T<'gc>) -> anon::T<'gc> {
    ctx.freeze(v.0);
    v
}

#[native]
fn __ecs_us<'gc>(ctx: Ctx<'gc>) -> Result<i64, vm::RtErr> {
    ctx.fixture::<vm::Seal>().require_host("__ecs_us")?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        use std::{sync::OnceLock, time::Instant};
        static START: OnceLock<Instant> = OnceLock::new();
        Ok(START.get_or_init(Instant::now).elapsed().as_micros() as i64)
    }
    #[cfg(target_arch = "wasm32")]
    {
        Ok(0)
    }
}

#[native]
fn __ecs_graph(raw: &str) -> Raisable<String> {
    plan(raw).map(|g| g.to_string()).into()
}

fn list<'a>(v: &'a Value, field: &str) -> Result<&'a [Value], String> {
    v[field]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("expected list {field}"))
}
fn name<'a>(v: &'a Value, field: &str) -> Result<&'a str, String> {
    v[field]
        .as_str()
        .ok_or_else(|| format!("expected name {field}"))
}

fn path(edges: &[Vec<usize>], start: usize, goal: usize) -> Option<Vec<usize>> {
    let mut parent = vec![None; edges.len()];
    parent[start] = Some(start);
    let mut stack = vec![start];
    while let Some(i) = stack.pop() {
        if i == goal {
            let mut p = vec![i];
            let mut at = i;
            while at != start {
                at = parent[at]?;
                p.push(at)
            }
            p.reverse();
            return Some(p);
        }
        for &j in &edges[i] {
            if parent[j].is_none() {
                parent[j] = Some(i);
                stack.push(j)
            }
        }
    }
    None
}

// One system's own parameters obey the `inout` exclusivity rule: a lent
// value has no second name in the same call, and a value has one writer.
// r[impl lina.std.ecs.inout-system]
fn exclusive(n: &str, s: &Value) -> Result<(), String> {
    const KINDS: [&str; 8] = [
        "entity",
        "component",
        "optional",
        "res",
        "event",
        "view",
        "inout",
        "inout_res",
    ];
    let mut lent = vec![];
    let mut read = vec![];
    for input in list(s, "inputs")? {
        let text = input.as_str().ok_or("expected input name")?;
        let (kind, key) = text.split_once(':').ok_or("expected input kind")?;
        if !KINDS.contains(&kind) {
            return Err(match kind.strip_prefix("inout_") {
                Some(other) => {
                    format!("system {n}: inout lends a component or a Res<T>, not {other} {key}")
                }
                None => format!("system {n}: unknown input {text}"),
            });
        }
        if matches!(kind, "entity" | "event") {
            continue;
        }
        let store = if kind.ends_with("res") {
            "res"
        } else {
            "component"
        };
        for k in key.split('+') {
            let k = format!("{store}:{k}");
            if kind.starts_with("inout") {
                lent.push(k)
            } else {
                read.push(k)
            }
        }
    }
    for (i, k) in lent.iter().enumerate() {
        let shown = k.split_once(':').map_or(k.as_str(), |p| p.1);
        if lent[..i].contains(k) {
            return Err(format!("system {n} lends {shown} twice"));
        }
        if read.contains(k) {
            return Err(format!("system {n} reads {shown} while it lends it"));
        }
    }
    // A value has one writer: a lend or a returned value. Commands may
    // repeat a type, as two spawned bundles that both hold `Pos` do.
    let store = if s["per_entity"].as_bool().unwrap_or(false) {
        "component"
    } else {
        "res"
    };
    let mut owned = lent;
    for out in list(s, "outputs")? {
        let out = out.as_str().ok_or("expected output name")?;
        if matches!(out, "commands" | "cmd") {
            continue;
        }
        owned.extend(out.split('+').map(|k| format!("{store}:{k}")));
    }
    for (i, w) in owned.iter().enumerate() {
        if owned[..i].contains(w) {
            let shown = w.split_once(':').map_or(w.as_str(), |p| p.1);
            return Err(format!("system {n} writes {shown} twice"));
        }
    }
    Ok(())
}

fn plan(raw: &str) -> Result<Value, String> {
    let g: Value = serde_json::from_str(raw).map_err(|e| e.to_string())?;
    let nodes = list(&g, "systems")?;
    let stages = list(&g, "stages")?;
    let mut names = vec![];
    let mut phase = vec![];
    for s in nodes {
        let n = name(s, "name")?;
        if names.contains(&n) {
            return Err(format!("duplicate system {n}"));
        }
        exclusive(n, s)?;
        names.push(n);
        let stage = name(s, "stage")?;
        phase.push(
            stages
                .iter()
                .position(|x| x == stage)
                .ok_or_else(|| format!("unknown stage {stage}"))?,
        );
    }
    let count = nodes.len();
    let mut edges = vec![Vec::new(); count];
    let link = |edges: &mut Vec<Vec<usize>>, a: usize, b: usize| -> Result<(), String> {
        if let Some(mut p) = path(edges, b, a) {
            p.push(b);
            return Err(format!(
                "cycle: {}",
                p.into_iter()
                    .map(|i| names[i])
                    .collect::<Vec<_>>()
                    .join(" -> ")
            ));
        }
        if !edges[a].contains(&b) {
            edges[a].push(b)
        }
        Ok(())
    };
    // Each occupied stage waits for the preceding occupied stage.
    for i in 0..count {
        if let Some(next) = phase.iter().filter(|&&s| s > phase[i]).min() {
            for j in 0..count {
                if phase[j] == *next {
                    link(&mut edges, i, j)?
                }
            }
        }
    }
    for e in list(&g, "links")? {
        let index = |s: &str| {
            names
                .iter()
                .position(|&n| n == s)
                .ok_or_else(|| format!("unknown system {s}"))
        };
        link(
            &mut edges,
            index(name(e, "source")?)?,
            index(name(e, "target")?)?,
        )?;
    }
    // Check all writers against explicit reachability before adding any
    // inferred edges. A read elsewhere cannot silently settle a write race.
    for infer in [false, true] {
        for i in 0..count {
            let writes = list(&nodes[i], "writes")?;
            for j in 0..count {
                if i == j
                    || phase[i] != phase[j]
                    || path(&edges, i, j).is_some()
                    || path(&edges, j, i).is_some()
                {
                    continue;
                }
                let other = list(&nodes[j], if infer { "reads" } else { "writes" })?;
                if let Some(k) = writes.iter().find(|v| other.contains(v)) {
                    if !infer {
                        return Err(format!(
                            "unordered writes: {} and {} write {k}",
                            names[i], names[j]
                        ));
                    }
                    link(&mut edges, i, j)?;
                }
            }
        }
    }
    let mut links = vec![];
    let mut incoming = vec![0; count];
    for (i, row) in edges.iter().enumerate() {
        for &j in row {
            incoming[j] += 1;
            links.push(json!({"source":names[i],"target":names[j]}));
        }
    }
    let mut waves = vec![];
    let mut ready: Vec<_> = (0..count).filter(|&i| incoming[i] == 0).collect();
    while !ready.is_empty() {
        let mut next = vec![];
        for &i in &ready {
            for &j in &edges[i] {
                incoming[j] -= 1;
                if incoming[j] == 0 {
                    next.push(j)
                }
            }
        }
        waves.push(ready);
        next.sort_unstable();
        ready = next;
    }
    Ok(json!({"systems":nodes,"links":links,"groups":waves}))
}
