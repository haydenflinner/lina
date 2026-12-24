//! In-process dispatch. Only owned data crosses the two GC arenas.
use super::{json, process::SpawnOpts, template};
use macros::{LinaStruct, native};
use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::path::PathBuf;
use vm::{
    Ctx, DispatchLimits, LocatedRtErr, RtErr, Val, Vm,
    api::Api,
    conversion::{NeverReturn, Raisable},
};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::vm");
    m.add_adt::<RunOpts>();
    m.add_adt::<RunEvent>();
    m.add_adt::<RunCheck>();
    m.add_adt::<RunDiagnostic>();
    m.add_adt::<RunOutcome>();
    m.add(options);
    m.add(run_source);
    m.add(run_file);
}

#[derive(Default, LinaStruct)]
struct RunOpts {
    args: Option<Vec<String>>,
    stdin: Option<String>,
    env: Option<HashMap<String, String>>,
    cwd: Option<String>,
    allow_effects: Option<Vec<String>>,
    max_ops: Option<i64>,
    max_depth: Option<i64>,
    max_output_bytes: Option<i64>,
    run_checks: Option<bool>,
}

#[native]
#[effects()]
fn options() -> RunOpts {
    RunOpts::default()
}

#[derive(Default, LinaStruct)]
struct RunOutcome {
    ok: bool,
    exit_code: i64,
    stdout: String,
    stderr: String,
    value_json: Option<String>,
    events: Vec<RunEvent>,
    checks_passed: i64,
    checks_failed: i64,
    checks: Vec<RunCheck>,
    diagnostics: Vec<RunDiagnostic>,
    ops_used: i64,
    truncated: bool,
}

#[derive(Default, LinaStruct)]
struct RunEvent {
    kind: String,
    text: String,
    value_json: Option<String>,
    strings: Vec<String>,
    exprs: Vec<String>,
    values_json: Vec<String>,
}

#[derive(LinaStruct)]
struct RunCheck {
    label: String,
    line: i64,
    passed: bool,
    reached: bool,
    message: Option<String>,
}

#[derive(Default, LinaStruct)]
struct RunDiagnostic {
    stage: String,
    code: String,
    message: String,
    line: i64,
    col: i64,
}

impl RunOutcome {
    fn fail(stage: &str, code: &str, message: impl Into<String>) -> Self {
        Self {
            exit_code: 1,
            diagnostics: vec![RunDiagnostic {
                stage: stage.into(),
                code: code.into(),
                message: message.into(),
                ..Default::default()
            }],
            ..Default::default()
        }
    }
}

fn diagnostic(stage: &str, code: &str, error: &shared::Error) -> RunDiagnostic {
    let span = shared::span_from_miette(error.as_ref());
    RunDiagnostic {
        stage: stage.into(),
        code: code.into(),
        message: error.to_string(),
        line: span.as_ref().map_or(0, |s| s.line as i64),
        col: span.as_ref().map_or(0, |s| s.col as i64),
    }
}

/// A host may set a narrower ceiling before running a trusted root.
/// An Fx gate still applies to this ceiling. No child can change it.
#[derive(Clone, Copy, Default)]
pub struct ChildGrants {
    pub fs_read: bool,
    pub net: bool,
    pub process: bool,
    pub env: bool,
}

#[derive(Default)]
struct Frame {
    depth: u8,
    limit: u8,
    grants: ChildGrants,
    cwd: PathBuf,
    env: HashMap<String, String>,
    input: RefCell<String>,
    denied: Cell<Option<&'static str>>,
    remaining: Cell<usize>,
    checking: Cell<bool>,
    run_checks: bool,
    result: RefCell<RunOutcome>,
}

type Slot = std::cell::OnceCell<Frame>;
fn current(ctx: Ctx<'_>) -> &Frame {
    ctx.fixture::<Slot>()
        .get()
        .expect("installed only in child VMs")
}

// r[impl lina.std.vm.attenuation]
fn ceiling(ctx: Ctx<'_>) -> ChildGrants {
    if let Some(frame) = ctx.fixture::<Slot>().get() {
        return frame.grants;
    }
    let mut caps = ctx
        .fixture::<Cell<Option<ChildGrants>>>()
        .get()
        .unwrap_or(ChildGrants {
            fs_read: true,
            net: true,
            process: true,
            env: true,
        });
    if let Some(fx) = ctx.fixture::<DispatchLimits>().allowed.get() {
        caps.net &= fx.contains(shared::Fx::NET);
        // The broad IO grade includes print. A gated embedder must also
        // opt in to each OS resource through the explicit host fixture.
        let io = fx.contains(shared::Fx::IO)
            && ctx.fixture::<Cell<Option<ChildGrants>>>().get().is_some();
        caps.fs_read &= io;
        caps.process &= io;
        caps.env &= io;
    }
    caps
}

fn attenuate(parent: ChildGrants, requested: Vec<String>) -> Result<ChildGrants, RunOutcome> {
    let mut child = ChildGrants::default();
    for name in requested {
        match name.as_str() {
            "FsRead" | "fs_read" if parent.fs_read => child.fs_read = true,
            "Net" | "net" if parent.net => child.net = true,
            "Process" | "process" if parent.process => child.process = true,
            "Env" | "env" if parent.env => child.env = true,
            _ => {
                return Err(RunOutcome::fail(
                    "effect",
                    "denied",
                    format!("cannot grant {name}"),
                ));
            }
        }
    }
    Ok(child)
}

#[native]
#[effects(io)]
fn run_source<'gc>(ctx: Ctx<'gc>, source: &str, opts: Option<RunOpts>) -> RunOutcome {
    dispatch(ctx, source, false, opts.unwrap_or_default())
}

#[native]
#[effects(io)]
fn run_file<'gc>(ctx: Ctx<'gc>, path: &str, opts: Option<RunOpts>) -> RunOutcome {
    dispatch(ctx, path, true, opts.unwrap_or_default())
}

// r[impl lina.std.vm.run]
fn dispatch(ctx: Ctx<'_>, input: &str, file: bool, opts: RunOpts) -> RunOutcome {
    let units = shared::units::snapshot();
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        execute(ctx, input, file, opts)
    }));
    shared::units::install(&units);
    result.unwrap_or_else(|_| RunOutcome::fail("runtime", "internal", "child interpreter failed"))
}

fn execute(ctx: Ctx<'_>, input: &str, file: bool, opts: RunOpts) -> RunOutcome {
    let parent = ctx.fixture::<Slot>().get();
    let depth = parent.map_or(1, |p| p.depth + 1);
    let inherited = parent.map_or(8, |p| p.limit);
    let limit = opts.max_depth.unwrap_or(inherited.into()).clamp(0, 32) as u8;
    let limit = limit.min(parent.map_or(32, |p| p.limit));
    if depth > limit {
        return RunOutcome::fail("limit", "depth", "child nesting limit reached");
    }
    let budget = (opts.max_ops.unwrap_or(1_000_000).max(0) as u64)
        .min(ctx.fixture::<DispatchLimits>().remaining.get());
    if budget == 0 {
        return RunOutcome::fail("limit", "ops", "no operations left");
    }
    let caps = ceiling(ctx);
    let grants = match attenuate(caps, opts.allow_effects.unwrap_or_default()) {
        Ok(caps) => caps,
        Err(error) => return error,
    };
    let mut cwd = parent.map_or_else(PathBuf::new, |p| p.cwd.clone());
    if let Some(dir) = opts.cwd {
        cwd.push(dir);
    }
    let mut name = String::from("<child>");
    let contents;
    let source = if file {
        if !caps.fs_read {
            return RunOutcome::fail("effect", "denied", "run_file requires FsRead");
        }
        let path = cwd.join(input);
        name = path.to_string_lossy().into_owned();
        contents = match load(path) {
            Ok(s) => s,
            Err(error) => return error,
        };
        contents.as_str()
    } else {
        input
    };

    let mut child = match Vm::compile_isolated(&[(&name, source)], |api| {
        crate::install(api, true);
        api.module("std::fs").add(read);
        api.module("std::net").add(free_port);
        api.module("std::net").add(tcp_reachable);
        let mut process = api.module("std::process");
        process.add_adt::<SpawnOpts>();
        process.add(run);
        crate::structured_output(api)
    }) {
        Ok(vm) => vm,
        Err(e) => {
            return RunOutcome {
                exit_code: 1,
                diagnostics: vec![diagnostic("compile", "compile", &e.0)],
                ..Default::default()
            };
        }
    };
    child.fixture::<vm::Seal>().inherit(ctx.fixture::<vm::Seal>());
    let mut env = opts.env.unwrap_or_default();
    if grants.env {
        let inherited = parent.map_or_else(host_env, |p| p.env.clone());
        for (k, v) in inherited {
            env.entry(k).or_insert(v);
        }
    }
    let mut args = vec![name];
    args.extend(opts.args.unwrap_or_default());
    child.fixture::<crate::ScriptArgs>().set(args);
    let slot = child.fixture::<Slot>();
    let frame = slot.get_or_init(|| Frame {
        grants,
        depth,
        limit,
        cwd,
        env,
        input: RefCell::new(opts.stdin.unwrap_or_default()),
        run_checks: opts.run_checks.unwrap_or(true),
        remaining: Cell::new(
            usize::try_from(opts.max_output_bytes.unwrap_or(1_048_576).max(0))
                .unwrap_or(usize::MAX),
        ),
        ..Default::default()
    });
    child.fixture::<vm::Out>().set(|_| {});
    child.set_op_budget(budget);
    child.set_mem_budget(64 * 1024 * 1024);
    let ran = child.run();
    frame.checking.set(true);
    let tests = if ran.is_ok() && frame.run_checks {
        child.run_tests()
    } else {
        Vec::new()
    };
    let mut result = frame.result.take();
    if result
        .value_json
        .as_ref()
        .is_some_and(|s| s.len() > frame.remaining.get())
    {
        result.value_json = None;
        result.truncated = true;
    }
    let used = budget.saturating_sub(child.ops_left());
    result.ops_used = used as i64;
    ctx.charge_ops(used);
    let exit = child.fixture::<DispatchLimits>().exit.get();
    for test in tests {
        result.checks_passed += i64::from(test.passed());
        result.checks_failed += i64::from(test.failed());
        result.checks.push(RunCheck {
            line: child.item_line(&test.name).unwrap_or(0) as i64,
            passed: test.passed(),
            reached: !test.not_reached,
            label: test.name,
            message: test.error,
        });
    }
    if let Some(effect) = frame.denied.get() {
        let mut d = ran
            .as_ref()
            .err()
            .map(|e| diagnostic("effect", "denied", e))
            .unwrap_or_default();
        d.stage = "effect".into();
        d.code = "denied".into();
        d.message = format!("child requires {effect}");
        result.diagnostics.push(d);
    } else if let Some(code) = exit {
        result.exit_code = code.into();
    } else if let Err(e) = ran {
        let code = e
            .downcast_ref::<LocatedRtErr>()
            .map(|e| e.kind.code())
            .unwrap_or("runtime");
        result.diagnostics.push(diagnostic("runtime", code, &e));
    } else if result.checks_failed > 0 && child.ops_left() == 0 {
        result.diagnostics.push(RunDiagnostic {
            stage: "limit".into(),
            code: "ops".into(),
            message: "check exhausted the operation budget".into(),
            ..Default::default()
        });
    }
    if !result.diagnostics.is_empty() || result.checks_failed > 0 {
        result.exit_code = 1;
    }
    result.ok = result.exit_code == 0;
    result.diagnostics.extend(
        child
            .warnings()
            .iter()
            .map(|e| diagnostic("compile", "warning", e)),
    );
    result
}

fn host_env() -> HashMap<String, String> {
    #[cfg(target_arch = "wasm32")]
    {
        HashMap::new()
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::vars_os()
            .filter_map(|(k, v)| Some((k.into_string().ok()?, v.into_string().ok()?)))
            .collect()
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn load(path: PathBuf) -> Result<String, RunOutcome> {
    std::fs::read_to_string(path).map_err(|e| RunOutcome::fail("load", "read", e.to_string()))
}
#[cfg(target_arch = "wasm32")]
fn load(_: PathBuf) -> Result<String, RunOutcome> {
    Err(RunOutcome::fail(
        "load",
        "unsupported",
        "files are unavailable on wasm32",
    ))
}

fn require(frame: &Frame, granted: bool, name: &'static str) -> Result<(), RtErr> {
    if granted && !cfg!(target_arch = "wasm32") {
        return Ok(());
    }
    frame.denied.set(Some(name));
    Err(RtErr::Custom(format!("child requires {name}")))
}

#[native]
#[effects(io)]
fn read<'gc>(ctx: Ctx<'gc>, path: &str) -> Result<Raisable<String>, RtErr> {
    let frame = current(ctx);
    require(frame, frame.grants.fs_read, "FsRead")?;
    Ok(load(frame.cwd.join(path))
        .map_err(|e| {
            e.diagnostics
                .into_iter()
                .next()
                .map(|d| d.message)
                .unwrap_or_default()
        })
        .into())
}

#[native]
#[effects(net)]
fn free_port<'gc>(ctx: Ctx<'gc>) -> Result<Raisable<i64>, RtErr> {
    let frame = current(ctx);
    require(frame, frame.grants.net, "Net")?;
    Ok(super::net::free_port(ctx))
}

#[native]
#[effects(net)]
fn tcp_reachable<'gc>(
    ctx: Ctx<'gc>,
    host: &str,
    port: i64,
    timeout_ms: Option<i64>,
) -> Result<bool, RtErr> {
    let frame = current(ctx);
    require(frame, frame.grants.net, "Net")?;
    Ok(super::net::tcp_reachable(ctx, host, port, timeout_ms))
}

#[native]
#[effects(io)]
fn run<'gc>(
    ctx: Ctx<'gc>,
    cmd: &str,
    args: Vec<&str>,
    stdin: Option<&str>,
    opts: Option<SpawnOpts>,
) -> Result<Raisable<String>, RtErr> {
    let frame = current(ctx);
    require(frame, frame.grants.process, "Process")?;
    #[cfg(not(target_arch = "wasm32"))]
    {
        let mut opts = opts.unwrap_or_default();
        let mut env = frame.env.clone();
        env.extend(opts.env.take().unwrap_or_default());
        opts.env = Some(env);
        let cwd = frame.cwd.join(opts.cwd.take().unwrap_or_default());
        if !cwd.as_os_str().is_empty() {
            opts.cwd = Some(cwd.to_string_lossy().into_owned());
        }
        Ok(super::process::run_command(
            cmd,
            args,
            stdin,
            Some(opts),
            true,
        ))
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (cmd, args, stdin, opts);
        Err(RtErr::Custom("processes are unavailable on wasm32".into()))
    }
}

#[native]
#[effects(io)]
pub(super) fn exit<'gc>(ctx: Ctx<'gc>, code: i32) -> Result<NeverReturn, RtErr> {
    ctx.fixture::<DispatchLimits>().exit.set(Some(code));
    Err(RtErr::Custom("child exited".into()))
}

#[native]
#[effects(io)]
pub(super) fn env<'gc>(ctx: Ctx<'gc>, name: &str) -> Option<String> {
    current(ctx).env.get(name).cloned()
}

#[native]
#[effects(io)]
pub(super) fn envs<'gc>(ctx: Ctx<'gc>) -> HashMap<String, String> {
    current(ctx).env.clone()
}

#[native]
#[effects(io)]
pub(super) fn stdin<'gc>(ctx: Ctx<'gc>) -> Raisable<String> {
    Raisable::Ok(current(ctx).input.take())
}

#[native]
#[effects(io)]
pub(super) fn stdin_lines<'gc>(ctx: Ctx<'gc>) -> Raisable<Vec<String>> {
    Raisable::Ok(
        current(ctx)
            .input
            .take()
            .lines()
            .map(str::to_owned)
            .collect(),
    )
}

#[native]
#[effects(io)]
pub(super) fn eprint<'gc>(ctx: Ctx<'gc>, msg: Val<'gc>) -> Result<(), RtErr> {
    crate::prelude::output(ctx, "stderr", msg, &ctx.to_string(msg)?, None);
    Ok(())
}

pub(crate) fn checks_enabled(ctx: Ctx<'_>) -> bool {
    ctx.fixture::<Slot>()
        .get()
        .is_none_or(|frame| frame.run_checks)
}

fn encoded<'gc>(ctx: Ctx<'gc>, value: Val<'gc>, limit: usize) -> Option<String> {
    let mut data = String::new();
    if json::encode_into(ctx, value, &mut data, 0, limit).is_err() && data.len() <= limit {
        return None;
    }
    // An oversized prefix only signals overflow. Both consumers drop
    // it and set truncated before returning any JSON to the parent.
    Some(data)
}

pub(crate) fn echo<'gc>(ctx: Ctx<'gc>, value: Val<'gc>) {
    let Some(frame) = ctx.fixture::<Slot>().get() else {
        return;
    };
    if frame.checking.get() || matches!(value, Val::Null) {
        return;
    }
    let mut out = frame.result.borrow_mut();
    let left = frame.remaining.get();
    let json = encoded(ctx, value, left);
    if json.as_ref().is_some_and(|s| s.len() > left) {
        out.truncated = true;
        out.value_json = None;
    } else {
        out.value_json = json;
    }
}

// r[impl lina.std.vm.structured-output]
pub(crate) fn capture<'gc>(ctx: Ctx<'gc>, kind: &str, line: &str, value: Val<'gc>, parts: Option<&crate::prelude::OutputParts<'gc>>) -> bool {
    let Some(frame) = ctx.fixture::<Slot>().get() else {
        return false;
    };
    let mut out = frame.result.borrow_mut();
    let left = frame.remaining.get();
    let mut end = line.len().min(left);
    while !line.is_char_boundary(end) {
        end -= 1;
    }
    let stream = if kind == "stderr" {
        &mut out.stderr
    } else {
        &mut out.stdout
    };
    stream.push_str(&line[..end]);
    if left <= line.len() {
        out.truncated = true;
        frame.remaining.set(0);
        return true;
    }
    stream.push('\n');
    let left = left - line.len() - 1;
    frame.remaining.set(left);
    // Only publish complete events. Count metadata even for empty lines.
    let mut event = RunEvent {
        kind: kind.into(),
        text: line.into(),
        value_json: encoded(ctx, value, left),
        ..Default::default()
    };
    let template = parts.is_none().then(|| template::output_parts(ctx, value)).flatten();
    if let Some((pattern, names, values)) = parts.or(template.as_ref()) {
        // The CLI pattern doubles literal braces. Skip each known hole
        // whole, including any braces inside its expression.
        let mut rest = pattern.as_str();
        let mut chunk = String::new();
        while let Some(c) = rest.chars().next() {
            rest = &rest[c.len_utf8()..];
            if matches!(c, '{' | '}') && rest.starts_with(c) {
                rest = &rest[1..];
            } else if c == '{' && let Some(name) = names.get(event.strings.len()) {
                event.strings.push(std::mem::take(&mut chunk));
                rest = rest.get(name.len() + 1..).unwrap_or_default();
                continue;
            }
            chunk.push(c);
        }
        event.strings.push(chunk);
        event.exprs.clone_from(names);
        let mut available = left;
        for &v in values {
            let data = encoded(ctx, v, available).unwrap_or_else(|| "null".into());
            if data.len() > available {
                out.truncated = true;
                return true;
            }
            available -= data.len();
            event.values_json.push(data);
        }
    }
    let bytes = kind.len()
        + line.len()
        + event.value_json.as_ref().map_or(0, String::len)
        + event
            .strings
            .iter()
            .chain(&event.exprs)
            .chain(&event.values_json)
            .map(|s| s.len() + 1)
            .sum::<usize>();
    if bytes <= left {
        frame.remaining.set(left - bytes);
        out.events.push(event);
    } else {
        out.truncated = true;
    }
    true
}
