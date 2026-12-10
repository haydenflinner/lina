use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::process::Stdio;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use macros::{LinaEnum, LinaStruct, native};
use vm::conversion::{LinaType, Raisable};
use vm::{Ctx, RtErr, Val, api::Api};

use super::path::Path;
use super::sys::{subscribe_signals, unsubscribe_signals};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut m = api.module("std::process");
        m.add_adt::<SpawnOpts>();
        m.add_adt::<ExitStatus>();
        m.add_adt::<Child>();
        m.add_adt::<ProcEvent>();
        m.add_adt::<Output>();
        m.add(run);
        m.add(output);
        m.add(run_attached);
        m.add(spawn);
        m.add(poll_events);
        m.add(kill_pid);
        m.add(pid_alive);
    }

    // SpawnOpts builder methods
    api.add_assoc_of::<SpawnOpts, _, _>("new", opts_new);
    api.add_method_named("cwd", opts_cwd);
    api.add_method_named("env", opts_env);
    api.add_method_named("detached", opts_detached);
    api.add_method_named("stdin", opts_stdin);
    api.add_method_named("stdout", opts_stdout);
    api.add_method_named("stderr", opts_stderr);

    // Child handle methods
    api.add_method_named("pid", child_pid);
    api.add_method_named("kill", child_kill);
    api.add_method_named("try_wait", child_try_wait);
    api.add_method_named("wait", child_wait);
    api.add_method_named("write_stdin", child_write_stdin);
    api.add_method_named("close_stdin", child_close_stdin);
}

/// Configuration for [`spawn`], [`run`], and [`run_attached`].
///
/// Construct with `SpawnOpts::new()` and chain `.cwd(...)`, `.env(...)`,
/// `.detached(true)`, `.stdin("pipe"|"inherit"|"ignore")`,
/// `.stdout("pipe"|"inherit"|"ignore")`, `.stderr("pipe"|"inherit"|"ignore")`.
#[derive(Debug, Clone, LinaStruct)]
pub struct SpawnOpts {
    pub cwd: Option<String>,
    pub env: Option<HashMap<String, String>>,
    pub detached: bool,
    pub stdin: String,
    pub stdout: String,
    pub stderr: String,
}

impl Default for SpawnOpts {
    fn default() -> Self {
        Self {
            cwd: None,
            env: None,
            detached: false,
            stdin: "ignore".into(),
            stdout: "pipe".into(),
            stderr: "pipe".into(),
        }
    }
}

/// Exit outcome of a spawned child process.
#[derive(Debug, Clone, LinaStruct)]
pub struct ExitStatus {
    pub code: Option<i64>,
    pub signal: Option<String>,
}

/// What a finished program left behind: its exit code and everything it wrote.
///
/// Returned by [`output`], which never raises on a non-zero exit. `code` is `-1` when a signal
/// killed the program.
#[derive(Debug, Clone, LinaStruct)]
pub struct Output {
    pub code: i64,
    pub stdout: String,
    pub stderr: String,
}

/// Handle to a running (or recently exited) child process created by [`spawn`].
///
/// Use `.id` to correlate events returned by [`poll_events`], `.pid()` for the OS PID,
/// `.kill(sig)`, `.try_wait()`, `.wait()`, `.write_stdin(s)`, and `.close_stdin()`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct Child {
    pub id: i64,
}

/// Structured event emitted by [`poll_events`].
#[derive(Debug, Clone, LinaEnum)]
pub enum ProcEvent {
    Stdout {
        id: i64,
        line: String,
    },
    Stderr {
        id: i64,
        line: String,
    },
    Exited {
        id: i64,
        code: Option<i64>,
        signal: Option<String>,
    },
    Signal {
        name: String,
    },
}

// ── VM-scoped ProcessHub fixture ──────────────────────────────────────────────

struct ChildEntry {
    pid: u32,
    detached: bool,
    stdin: Option<std::process::ChildStdin>,
    exit_state: Arc<(Mutex<Option<ExitStatus>>, Condvar)>,
}

struct ProcessHubInner {
    next_id: i64,
    tx: mpsc::Sender<ProcEvent>,
    rx: mpsc::Receiver<ProcEvent>,
    buffered: VecDeque<ProcEvent>,
    children: HashMap<i64, ChildEntry>,
    sig_sub_id: Option<u64>,
}

impl ProcessHubInner {
    fn new() -> Self {
        let (tx, rx) = mpsc::channel();
        let sig_tx = tx.clone();
        let sig_sub_id = Some(subscribe_signals(move |name| {
            sig_tx.send(ProcEvent::Signal { name }).is_ok()
        }));
        Self {
            next_id: 1,
            tx,
            rx,
            buffered: VecDeque::new(),
            children: HashMap::new(),
            sig_sub_id,
        }
    }
}

impl Drop for ProcessHubInner {
    fn drop(&mut self) {
        if let Some(sub_id) = self.sig_sub_id.take() {
            unsubscribe_signals(sub_id);
        }
        // Best-effort cleanup of non-detached children if a VM drops while children are live.
        for entry in self.children.values() {
            if entry.detached {
                continue;
            }
            let exited = entry
                .exit_state
                .0
                .lock()
                .map(|g| g.is_some())
                .unwrap_or(true);
            if !exited {
                let _ = send_os_signal(entry.pid, "SIGKILL");
            }
        }
    }
}

pub(crate) struct ProcessHub(RefCell<ProcessHubInner>);

impl Default for ProcessHub {
    fn default() -> Self {
        Self(RefCell::new(ProcessHubInner::new()))
    }
}

fn parse_stdio(mode: &str, which: &str) -> Result<Stdio, String> {
    match mode {
        "pipe" | "piped" => Ok(Stdio::piped()),
        "inherit" => Ok(Stdio::inherit()),
        "ignore" | "null" => Ok(Stdio::null()),
        other => Err(format!(
            "invalid {which} mode {other:?}: expected \"pipe\", \"inherit\", or \"ignore\""
        )),
    }
}

fn apply_common_opts(command: &mut std::process::Command, opts: &SpawnOpts) {
    if let Some(ref cwd) = opts.cwd {
        command.current_dir(cwd);
    }
    if let Some(ref env) = opts.env {
        command.envs(env);
    }
    #[cfg(unix)]
    if opts.detached {
        use std::os::unix::process::CommandExt;
        unsafe {
            command.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
    }
}

fn exit_status_from_std(status: std::process::ExitStatus) -> ExitStatus {
    let code = status.code().map(i64::from);
    #[cfg(unix)]
    let signal = {
        use std::os::unix::process::ExitStatusExt;
        status.signal().map(|sig| match sig {
            libc::SIGHUP => "SIGHUP".into(),
            libc::SIGINT => "SIGINT".into(),
            libc::SIGQUIT => "SIGQUIT".into(),
            libc::SIGKILL => "SIGKILL".into(),
            libc::SIGTERM => "SIGTERM".into(),
            libc::SIGUSR1 => "SIGUSR1".into(),
            libc::SIGUSR2 => "SIGUSR2".into(),
            libc::SIGPIPE => "SIGPIPE".into(),
            libc::SIGALRM => "SIGALRM".into(),
            libc::SIGABRT => "SIGABRT".into(),
            libc::SIGSEGV => "SIGSEGV".into(),
            other => format!("SIG{other}"),
        })
    };
    #[cfg(not(unix))]
    let signal = None;
    ExitStatus { code, signal }
}

fn send_os_signal_raw(pid: i64, sig: &str) -> Result<bool, String> {
    #[cfg(unix)]
    {
        let signum: libc::c_int = match sig.to_ascii_uppercase().as_str() {
            "SIGTERM" | "TERM" => libc::SIGTERM,
            "SIGKILL" | "KILL" => libc::SIGKILL,
            "SIGINT" | "INT" => libc::SIGINT,
            "SIGHUP" | "HUP" => libc::SIGHUP,
            "SIGUSR1" | "USR1" => libc::SIGUSR1,
            "SIGUSR2" | "USR2" => libc::SIGUSR2,
            "SIGQUIT" | "QUIT" => libc::SIGQUIT,
            "0" => 0,
            other => other
                .parse::<libc::c_int>()
                .map_err(|_| format!("unsupported signal {sig:?}"))?,
        };
        let rc = unsafe { libc::kill(pid as libc::pid_t, signum) };
        if rc == 0 {
            return Ok(true);
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::ESRCH) {
            return Ok(false);
        }
        Err(format!("kill({pid}, {sig}): {err}"))
    }
    #[cfg(not(unix))]
    {
        let _ = (pid, sig);
        Err("process signals are only supported on Unix targets".into())
    }
}

fn send_os_signal(pid: u32, sig: &str) -> Result<(), String> {
    send_os_signal_raw(i64::from(pid), sig).map(|_| ())
}

fn spawn_line_reader<R: std::io::Read + Send + 'static>(
    id: i64,
    reader: R,
    is_stderr: bool,
    tx: mpsc::Sender<ProcEvent>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut br = BufReader::new(reader);
        let mut buf = Vec::with_capacity(256);
        loop {
            buf.clear();
            match br.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {
                    while matches!(buf.last(), Some(b'\n' | b'\r')) {
                        buf.pop();
                    }
                    let line = String::from_utf8_lossy(&buf).into_owned();
                    let ev = if is_stderr {
                        ProcEvent::Stderr { id, line }
                    } else {
                        ProcEvent::Stdout { id, line }
                    };
                    if tx.send(ev).is_err() {
                        break;
                    }
                }
                Err(_) => break,
            }
        }
    })
}

fn event_matches(ev: &ProcEvent, wanted: &HashSet<i64>) -> bool {
    match ev {
        ProcEvent::Signal { .. } => true,
        ProcEvent::Stdout { id, .. }
        | ProcEvent::Stderr { id, .. }
        | ProcEvent::Exited { id, .. } => wanted.contains(id),
    }
}

// ── SpawnOpts constructors & builders ─────────────────────────────────────────

/// Returns default spawn options (`stdin: "ignore"`, `stdout: "pipe"`, `stderr: "pipe"`, `detached: false`).
#[native]
fn opts_new() -> SpawnOpts {
    SpawnOpts::default()
}

/// Sets the working directory (`Path` or `str`) for the spawned command.
#[native]
fn opts_cwd<'gc>(ctx: Ctx<'gc>, mut opts: SpawnOpts, dir: Val<'gc>) -> Result<SpawnOpts, RtErr> {
    let s = match Path::from_value(ctx, dir) {
        Ok(p) => p.0,
        Err(_) => match dir.as_str() {
            Some(s) => s.as_str().to_string(),
            None => {
                return Err(RtErr::InvalidArgument(
                    "SpawnOpts::cwd expects a Path or str".into(),
                ));
            }
        },
    };
    opts.cwd = Some(s);
    Ok(opts)
}

/// Merges environment variables onto the child's inherited environment.
#[native]
fn opts_env(mut opts: SpawnOpts, vars: HashMap<String, String>) -> SpawnOpts {
    match opts.env {
        Some(ref mut existing) => existing.extend(vars),
        None => opts.env = Some(vars),
    }
    opts
}

/// Runs the child in its own session (`setsid`) when `true`.
#[native]
fn opts_detached(mut opts: SpawnOpts, v: bool) -> SpawnOpts {
    opts.detached = v;
    opts
}

/// Sets stdin mode: `"ignore"` (default), `"pipe"`, or `"inherit"`.
#[native]
fn opts_stdin(mut opts: SpawnOpts, mode: &str) -> SpawnOpts {
    opts.stdin = mode.to_string();
    opts
}

/// Sets stdout mode: `"pipe"` (default), `"inherit"`, or `"ignore"`.
#[native]
fn opts_stdout(mut opts: SpawnOpts, mode: &str) -> SpawnOpts {
    opts.stdout = mode.to_string();
    opts
}

/// Sets stderr mode: `"pipe"` (default), `"inherit"`, or `"ignore"`.
#[native]
fn opts_stderr(mut opts: SpawnOpts, mode: &str) -> SpawnOpts {
    opts.stderr = mode.to_string();
    opts
}

// ── Blocking helpers (`run`, `run_attached`) ──────────────────────────────────

/// Runs the program `cmd` with `args`, waits for it to finish, and returns what it wrote to
/// standard output. When `stdin` is given, it's written to the program's standard input.
/// Optional `opts` (`SpawnOpts`) configures `cwd` and `env`.
#[native]
#[effects(io)]
fn run<'gc>(
    cmd: &str,
    args: Vec<&str>,
    stdin: Option<&str>,
    opts: Option<SpawnOpts>,
) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let mut command = std::process::Command::new(cmd);
        command.args(args);
        if let Some(ref o) = opts {
            apply_common_opts(&mut command, o);
        }
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());
        if stdin.is_some() {
            command.stdin(Stdio::piped());
        }

        let mut child = command.spawn().map_err(|e| format!("spawn {cmd:?}: {e}"))?;

        if let Some(input) = stdin {
            let mut sin = child
                .stdin
                .take()
                .expect("stdin pipe requested but missing");
            sin.write_all(input.as_bytes())
                .map_err(|e| format!("stdin write: {e}"))?;
        }

        let output = child
            .wait_with_output()
            .map_err(|e| format!("wait_with_output: {e}"))?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(format!(
                "{cmd:?} exited with {}: {}",
                output.status,
                stderr.trim()
            ));
        }

        String::from_utf8(output.stdout).map_err(|e| format!("non-utf8 stdout: {e}"))
    };

    inner().into()
}

/// Runs the program `cmd` with `args`, waits for it to finish, and returns its exit code and
/// both output streams as an [`Output`]. Unlike [`run`], a non-zero exit is not an error: the
/// call raises only when the program cannot be started (or `stdin` cannot be written). Invalid
/// UTF-8 in either stream is replaced, never raised. Optional `opts` sets `cwd` and `env`.
// r[impl lina.std.process.output]
#[native]
#[effects(io)]
fn output<'gc>(
    cmd: &str,
    args: Vec<&str>,
    stdin: Option<&str>,
    opts: Option<SpawnOpts>,
) -> Raisable<Output> {
    let inner = || -> Result<Output, String> {
        let mut command = std::process::Command::new(cmd);
        command.args(args);
        if let Some(ref o) = opts {
            apply_common_opts(&mut command, o);
        }
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());
        command.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() });
        let mut child = command.spawn().map_err(|e| format!("spawn {cmd:?}: {e}"))?;
        if let Some(input) = stdin {
            let mut sin = child
                .stdin
                .take()
                .expect("stdin pipe requested but missing");
            // A program that exits without reading its input closes the pipe; that is its
            // business, not a spawn failure.
            let _ = sin.write_all(input.as_bytes());
        }
        let out = child
            .wait_with_output()
            .map_err(|e| format!("wait_with_output: {e}"))?;
        Ok(Output {
            code: out.status.code().map(i64::from).unwrap_or(-1),
            stdout: String::from_utf8_lossy(&out.stdout).into_owned(),
            stderr: String::from_utf8_lossy(&out.stderr).into_owned(),
        })
    };
    inner().into()
}

/// Runs the program `cmd` with `args`, waits for it to finish, and returns its exit code.
/// Optional `opts` (`SpawnOpts`) configures `cwd` and `env`.
#[native]
#[effects(io)]
fn run_attached<'gc>(cmd: &str, args: Vec<&str>, opts: Option<SpawnOpts>) -> Raisable<i64> {
    let inner = || -> Result<i64, String> {
        let mut command = std::process::Command::new(cmd);
        command.args(args);
        if let Some(ref o) = opts {
            apply_common_opts(&mut command, o);
        }
        let status = command
            .status()
            .map_err(|e| format!("spawn {cmd:?}: {e}"))?;
        status
            .code()
            .map(i64::from)
            .ok_or_else(|| format!("{cmd:?} was killed by a signal"))
    };

    inner().into()
}

// ── Non-blocking supervisor API (`spawn`, `Child`, `poll_events`) ─────────────

/// Spawns `cmd` with `args` and optional `SpawnOpts` without blocking, returning a [`Child`]
/// handle whose piped stdout/stderr lines and exit status stream through [`poll_events`].
#[native]
#[effects(io)]
fn spawn<'gc>(
    ctx: Ctx<'gc>,
    cmd: &str,
    args: Vec<&str>,
    opts: Option<SpawnOpts>,
) -> Raisable<Child> {
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, cmd, args, opts);
        return Raisable::Raised("std::process::spawn is not supported on wasm32".into());
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<Child, String> {
            let opts = opts.unwrap_or_default();
            let mut command = std::process::Command::new(cmd);
            command.args(args);
            apply_common_opts(&mut command, &opts);
            command.stdin(parse_stdio(&opts.stdin, "stdin")?);
            command.stdout(parse_stdio(&opts.stdout, "stdout")?);
            command.stderr(parse_stdio(&opts.stderr, "stderr")?);

            let mut std_child = command.spawn().map_err(|e| format!("spawn {cmd:?}: {e}"))?;
            let pid = std_child.id();
            let stdin = std_child.stdin.take();
            let stdout = std_child.stdout.take();
            let stderr = std_child.stderr.take();

            let hub = ctx.fixture::<ProcessHub>();
            let mut hub_inner = hub.0.borrow_mut();
            let id = hub_inner.next_id;
            hub_inner.next_id += 1;

            let tx = hub_inner.tx.clone();
            let stdout_handle = stdout.map(|r| spawn_line_reader(id, r, false, tx.clone()));
            let stderr_handle = stderr.map(|r| spawn_line_reader(id, r, true, tx.clone()));

            let exit_state = Arc::new((Mutex::new(None), Condvar::new()));
            let exit_state_bg = Arc::clone(&exit_state);

            std::thread::spawn(move || {
                let status = match std_child.wait() {
                    Ok(st) => exit_status_from_std(st),
                    Err(_) => ExitStatus {
                        code: None,
                        signal: None,
                    },
                };
                // Wait for stdout/stderr readers to drain before delivering `Exited`,
                // guaranteeing output lines arrive before the exit event.
                if let Some(h) = stdout_handle {
                    let _ = h.join();
                }
                if let Some(h) = stderr_handle {
                    let _ = h.join();
                }
                {
                    let (lock, cvar) = &*exit_state_bg;
                    if let Ok(mut guard) = lock.lock() {
                        *guard = Some(status.clone());
                        cvar.notify_all();
                    }
                }
                let _ = tx.send(ProcEvent::Exited {
                    id,
                    code: status.code,
                    signal: status.signal,
                });
            });

            hub_inner.children.insert(
                id,
                ChildEntry {
                    pid,
                    detached: opts.detached,
                    stdin,
                    exit_state,
                },
            );

            Ok(Child { id })
        };
        inner().into()
    }
}

/// Polls for structured [`ProcEvent`]s from `children` (and any trapped OS signals),
/// waiting up to `timeout_ms` milliseconds (default `100` ms) if no event is immediately ready.
#[native]
#[effects(io)]
fn poll_events<'gc>(
    ctx: Ctx<'gc>,
    children: Vec<Child>,
    timeout_ms: Option<i64>,
) -> Vec<ProcEvent> {
    let wanted: HashSet<i64> = children.into_iter().map(|c| c.id).collect();
    let hub = ctx.fixture::<ProcessHub>();
    let mut inner = hub.0.borrow_mut();

    let mut out = Vec::new();
    let mut keep = VecDeque::new();

    // 1. Drain matching events from the backlog buffer first.
    while let Some(ev) = inner.buffered.pop_front() {
        if event_matches(&ev, &wanted) {
            out.push(ev);
        } else {
            keep.push_back(ev);
        }
    }
    inner.buffered = keep;

    // 2. Drain any immediately queued events from the unified channel.
    while let Ok(ev) = inner.rx.try_recv() {
        if event_matches(&ev, &wanted) {
            out.push(ev);
        } else {
            inner.buffered.push_back(ev);
        }
    }

    if !out.is_empty() {
        return out;
    }

    // 3. Block until a matching event arrives or `timeout_ms` elapses.
    let wait_ms = timeout_ms.unwrap_or(100).max(0) as u64;
    if wait_ms == 0 {
        return out;
    }
    let deadline = Instant::now() + Duration::from_millis(wait_ms);
    loop {
        let now = Instant::now();
        if now >= deadline {
            break;
        }
        let rem = deadline - now;
        match inner.rx.recv_timeout(rem) {
            Ok(ev) => {
                if event_matches(&ev, &wanted) {
                    out.push(ev);
                    // Sweep any additional events that arrived simultaneously.
                    while let Ok(more) = inner.rx.try_recv() {
                        if event_matches(&more, &wanted) {
                            out.push(more);
                        } else {
                            inner.buffered.push_back(more);
                        }
                    }
                    break;
                } else {
                    inner.buffered.push_back(ev);
                }
            }
            Err(mpsc::RecvTimeoutError::Timeout) | Err(mpsc::RecvTimeoutError::Disconnected) => {
                break;
            }
        }
    }

    out
}

// ── Child handle methods ──────────────────────────────────────────────────────

/// Returns the OS PID of this child process.
#[native]
#[effects(io)]
fn child_pid<'gc>(ctx: Ctx<'gc>, child: Child) -> i64 {
    let hub = ctx.fixture::<ProcessHub>();
    hub.0
        .borrow()
        .children
        .get(&child.id)
        .map(|e| i64::from(e.pid))
        .unwrap_or(0)
}

/// Sends a POSIX signal (default `"SIGTERM"`) to this child process.
/// Succeeds silently if the child has already exited.
#[native]
#[effects(io)]
fn child_kill<'gc>(ctx: Ctx<'gc>, child: Child, sig: Option<&str>) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let hub = ctx.fixture::<ProcessHub>();
        let borrow = hub.0.borrow();
        let entry = borrow
            .children
            .get(&child.id)
            .ok_or_else(|| format!("unknown child handle {}", child.id))?;
        let already_exited = entry
            .exit_state
            .0
            .lock()
            .map(|g| g.is_some())
            .unwrap_or(false);
        if already_exited {
            return Ok(());
        }
        send_os_signal(entry.pid, sig.unwrap_or("SIGTERM"))
    };
    inner().into()
}

/// Returns the child's [`ExitStatus`] if it has exited, or `null` if it is still running.
#[native]
#[effects(io)]
fn child_try_wait<'gc>(ctx: Ctx<'gc>, child: Child) -> Option<ExitStatus> {
    let hub = ctx.fixture::<ProcessHub>();
    let borrow = hub.0.borrow();
    let entry = borrow.children.get(&child.id)?;
    entry.exit_state.0.lock().ok()?.clone()
}

/// Blocks until the child process exits and returns its [`ExitStatus`].
#[native]
#[effects(io)]
fn child_wait<'gc>(ctx: Ctx<'gc>, child: Child) -> Raisable<ExitStatus> {
    let inner = || -> Result<ExitStatus, String> {
        let exit_state = {
            let hub = ctx.fixture::<ProcessHub>();
            let borrow = hub.0.borrow();
            let entry = borrow
                .children
                .get(&child.id)
                .ok_or_else(|| format!("unknown child handle {}", child.id))?;
            Arc::clone(&entry.exit_state)
        };
        let (lock, cvar) = &*exit_state;
        let mut guard = lock
            .lock()
            .map_err(|_| "exit_state poisoned".to_string())?;
        while guard.is_none() {
            guard = cvar
                .wait(guard)
                .map_err(|_| "exit_state poisoned".to_string())?;
        }
        Ok(guard.clone().unwrap())
    };
    inner().into()
}

/// Writes `data` to the child's piped standard input and flushes it.
#[native]
#[effects(io)]
fn child_write_stdin<'gc>(ctx: Ctx<'gc>, child: Child, data: &str) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let hub = ctx.fixture::<ProcessHub>();
        let mut borrow = hub.0.borrow_mut();
        let entry = borrow
            .children
            .get_mut(&child.id)
            .ok_or_else(|| format!("unknown child handle {}", child.id))?;
        let stdin = entry
            .stdin
            .as_mut()
            .ok_or_else(|| format!("child {} does not have an open piped stdin", child.id))?;
        stdin
            .write_all(data.as_bytes())
            .map_err(|e| format!("write_stdin: {e}"))?;
        stdin.flush().map_err(|e| format!("flush stdin: {e}"))?;
        Ok(())
    };
    inner().into()
}

/// Closes the child's piped standard input so the child observes EOF.
#[native]
#[effects(io)]
fn child_close_stdin<'gc>(ctx: Ctx<'gc>, child: Child) {
    let hub = ctx.fixture::<ProcessHub>();
    if let Some(entry) = hub.0.borrow_mut().children.get_mut(&child.id) {
        entry.stdin.take();
    }
}

/// Sends a POSIX signal (default `"SIGTERM"`) to an arbitrary OS `pid` (negative `pid`
/// signals a process group `-pid`). Returns `true` if delivered, `false` if the process
/// does not exist (`ESRCH`), or raises on invalid signal / permission error.
#[native]
#[effects(io)]
fn kill_pid(pid: i64, sig: Option<&str>) -> Raisable<bool> {
    send_os_signal_raw(pid, sig.unwrap_or("SIGTERM")).into()
}

/// Returns `true` if an OS process with `pid` currently exists (`kill(pid, 0)`).
#[native]
#[effects(io)]
fn pid_alive(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    #[cfg(unix)]
    {
        let rc = unsafe { libc::kill(pid as libc::pid_t, 0) };
        if rc == 0 {
            return true;
        }
        let err = std::io::Error::last_os_error();
        err.raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(not(unix))]
    {
        false
    }
}
