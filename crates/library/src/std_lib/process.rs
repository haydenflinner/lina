use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, Write};
use std::process::Stdio;
use std::sync::{Arc, Condvar, Mutex, mpsc};
use std::time::{Duration, Instant};

use macros::{LinaEnum, LinaStruct, native};
use vm::conversion::{ByteBuf, LinaType, Raisable};
use vm::{Bytes, Ctx, RtErr, Val, api::Api};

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
        m.add_adt::<ProcOutput>();
        m.add(run);
        m.add(output);
        m.add(output_bytes);
        m.add(run_attached);
        m.add(spawn);
        m.add(poll_events);
        m.add(kill_pid);
        m.add(pid_alive);
        m.add(group_cpu_ms);
        m.glyph("spawn", "🐣");
        m.glyph("kill_pid", "🛑");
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
    api.add_method_named("write_stdin_bytes", child_write_stdin_bytes);
    api.add_method_named("read_stdout_bytes", child_read_stdout_bytes);
    api.add_method_named("read_stderr_bytes", child_read_stderr_bytes);
    api.add_method_named("close_stdin", child_close_stdin);
}

/// Configuration for [`spawn`], [`run`], and [`run_attached`].
///
/// Construct with `SpawnOpts::new()` and chain `.cwd(...)`, `.env(...)`,
/// `.detached(true)`, `.stdin("pipe"|"inherit"|"ignore")`,
/// `.stdout("pipe"|"bytes"|"inherit"|"ignore")`, `.stderr("pipe"|"bytes"|"inherit"|"ignore")`.
/// `"pipe"` delivers output as text lines through [`poll_events`]; `"bytes"` keeps it raw for
/// `child.read_stdout_bytes()` / `child.read_stderr_bytes()` (video frames, images).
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
    stdout_bytes: Option<Arc<ByteStream>>,
    stderr_bytes: Option<Arc<ByteStream>>,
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

/// Raw output a `"bytes"`-mode pipe has produced and nobody has read yet, and whether the pipe
/// has closed.
#[derive(Default)]
struct ByteStream {
    state: Mutex<(Vec<u8>, bool)>,
    ready: Condvar,
}

impl ByteStream {
    /// Everything buffered now. When nothing is, waits up to `timeout` for the first bytes.
    /// `None` once the pipe has closed and the buffer is empty.
    fn take(&self, timeout: Duration) -> Option<Vec<u8>> {
        let deadline = Instant::now() + timeout;
        let mut st = self.state.lock().ok()?;
        while st.0.is_empty() && !st.1 {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                break;
            }
            st = self.ready.wait_timeout(st, left).ok()?.0;
        }
        if st.0.is_empty() && st.1 {
            return None;
        }
        Some(std::mem::take(&mut st.0))
    }
}

fn spawn_byte_reader<R: std::io::Read + Send + 'static>(
    mut reader: R,
    stream: Arc<ByteStream>,
) -> std::thread::JoinHandle<()> {
    std::thread::spawn(move || {
        let mut buf = vec![0u8; 64 * 1024];
        loop {
            let n = reader.read(&mut buf).unwrap_or(0);
            let Ok(mut st) = stream.state.lock() else { return };
            if n == 0 {
                st.1 = true;
                stream.ready.notify_all();
                return;
            }
            st.0.extend_from_slice(&buf[..n]);
            stream.ready.notify_all();
        }
    })
}

fn parse_stdio(mode: &str, which: &str) -> Result<Stdio, String> {
    match mode {
        "pipe" | "piped" => Ok(Stdio::piped()),
        "bytes" if which != "stdin" => Ok(Stdio::piped()),
        "inherit" => Ok(Stdio::inherit()),
        "ignore" | "null" => Ok(Stdio::null()),
        other => Err(format!(
            "invalid {which} mode {other:?}: expected \"pipe\", \"bytes\", \"inherit\", or \"ignore\""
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
    #[cfg(windows)]
    {
        // Windows has no signals for another process: every stop signal
        // ends it with TerminateProcess and the exit code a shell gives
        // for that signal (TERM 143, KILL 137, ...). "0" asks if it lives.
        let code: u32 = match sig.to_ascii_uppercase().as_str() {
            "0" => return Ok(win_pid::alive(pid)),
            "SIGTERM" | "TERM" => 143,
            "SIGKILL" | "KILL" => 137,
            "SIGINT" | "INT" => 130,
            "SIGHUP" | "HUP" => 129,
            "SIGQUIT" | "QUIT" => 131,
            _ => return Err(format!("unsupported signal {sig:?} on Windows")),
        };
        if pid < 0 {
            return win_group::terminate(-pid, code).map_err(|e| format!("kill({pid}, {sig}): {e}"));
        }
        if pid == 0 {
            return Err(format!("kill(0, {sig}): no such process"));
        }
        win_pid::terminate(pid, code).map_err(|e| format!("kill({pid}, {sig}): {e}"))
    }
    #[cfg(not(any(unix, windows)))]
    {
        let _ = (pid, sig);
        Err("process signals are only supported on Unix and Windows targets".into())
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
    run_command(cmd, args, stdin, opts, false)
}

pub(super) fn run_command(
    cmd: &str, args: Vec<&str>, stdin: Option<&str>, opts: Option<SpawnOpts>, isolated: bool,
) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let mut command = std::process::Command::new(cmd);
        if isolated {
            command.env_clear().stdin(Stdio::null());
        }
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

/// What [`output_bytes`] collected from a finished program: its exit `code` (`-1` when a signal
/// ended it; `signal` names the signal then) and everything it wrote to standard output and
/// standard error, as raw bytes.
#[derive(Debug, Clone, LinaStruct)]
pub struct ProcOutput {
    pub code: i64,
    pub signal: Option<String>,
    pub stdout: ByteBuf,
    pub stderr: ByteBuf,
}

/// Runs the program `cmd` with `args`, feeds it the raw bytes of `stdin` (if given), waits for
/// it to finish and returns a [`ProcOutput`] with its exit code and its standard output and
/// standard error as [`Bytes`](std::bytes). Nothing is decoded as text, so a binary pipe
/// (`ffmpeg ... pipe:1`, `convert png:- jpg:-`) arrives byte for byte. A non-zero exit is
/// returned in `code`, not raised; a program that cannot start raises. Optional `opts`
/// (`SpawnOpts`) sets `cwd` and `env`.
///
/// ```lina
/// use std::process;
/// use std::bytes;
///
/// let out = process::output_bytes("cat", [], bytes::from_list([0, 255, 0xD8])!)!;
/// // out.code == 0, out.stdout.to_hex() == "00ffd8"
/// ```
#[native]
#[effects(io)]
fn output_bytes<'gc>(
    cmd: &str,
    args: Vec<&str>,
    stdin: Option<Bytes<'gc>>,
    opts: Option<SpawnOpts>,
) -> Raisable<ProcOutput> {
    let inner = || -> Result<ProcOutput, String> {
        let mut command = std::process::Command::new(cmd);
        command.args(args);
        if let Some(ref o) = opts {
            apply_common_opts(&mut command, o);
        }
        command.stdout(Stdio::piped());
        command.stderr(Stdio::piped());
        command.stdin(if stdin.is_some() { Stdio::piped() } else { Stdio::null() });
        let mut child = command.spawn().map_err(|e| format!("spawn {cmd:?}: {e}"))?;
        // Feed stdin on its own thread: a child that writes a full pipe of output before it
        // reads all its input would otherwise deadlock against this write.
        let feeder = match (stdin, child.stdin.take()) {
            (Some(data), Some(mut pipe)) => {
                let data = data.as_slice().to_vec();
                Some(std::thread::spawn(move || {
                    // a child that exits without reading its input closes the pipe: not an error
                    let _ = pipe.write_all(&data);
                }))
            }
            _ => None,
        };
        let output = child
            .wait_with_output()
            .map_err(|e| format!("wait_with_output: {e}"))?;
        if let Some(f) = feeder {
            let _ = f.join();
        }
        let status = exit_status_from_std(output.status);
        Ok(ProcOutput {
            code: status.code.unwrap_or(-1),
            signal: status.signal,
            stdout: ByteBuf(output.stdout),
            stderr: ByteBuf(output.stderr),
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
            // A detached child leads its own process group: on Windows a job
            // object that every later descendant joins, whatever its parent.
            #[cfg(windows)]
            if opts.detached {
                if let Err(e) = win_group::adopt(pid, &std_child) {
                    let _ = std_child.kill();
                    let _ = std_child.wait();
                    return Err(format!("spawn {cmd:?}: {e}"));
                }
            }
            let stdin = std_child.stdin.take();
            let stdout = std_child.stdout.take();
            let stderr = std_child.stderr.take();

            let hub = ctx.fixture::<ProcessHub>();
            let mut hub_inner = hub.0.borrow_mut();
            let id = hub_inner.next_id;
            hub_inner.next_id += 1;

            let tx = hub_inner.tx.clone();
            let stdout_bytes = (opts.stdout == "bytes").then(|| Arc::new(ByteStream::default()));
            let stderr_bytes = (opts.stderr == "bytes").then(|| Arc::new(ByteStream::default()));
            let stdout_handle = stdout.map(|r| match &stdout_bytes {
                Some(bs) => spawn_byte_reader(r, Arc::clone(bs)),
                None => spawn_line_reader(id, r, false, tx.clone()),
            });
            let stderr_handle = stderr.map(|r| match &stderr_bytes {
                Some(bs) => spawn_byte_reader(r, Arc::clone(bs)),
                None => spawn_line_reader(id, r, true, tx.clone()),
            });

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
                    stdout_bytes,
                    stderr_bytes,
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

/// Writes the raw bytes of `data` to the child's piped standard input and flushes it: an HEVC
/// access unit into `ffmpeg -i pipe:0`, a PNG into a converter. Blocks while the pipe is full.
#[native]
#[effects(io)]
fn child_write_stdin_bytes<'gc>(ctx: Ctx<'gc>, child: Child, data: Bytes<'gc>) -> Raisable<()> {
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
            .write_all(data.as_slice())
            .map_err(|e| format!("write_stdin_bytes: {e}"))?;
        stdin.flush().map_err(|e| format!("flush stdin: {e}"))?;
        Ok(())
    };
    inner().into()
}

fn read_bytes_of<'gc>(
    ctx: Ctx<'gc>,
    child: Child,
    timeout_ms: Option<i64>,
    which: &str,
) -> Result<Option<Bytes<'gc>>, String> {
    let stream = {
        let hub = ctx.fixture::<ProcessHub>();
        let borrow = hub.0.borrow();
        let entry = borrow
            .children
            .get(&child.id)
            .ok_or_else(|| format!("unknown child handle {}", child.id))?;
        let s = if which == "stdout" { &entry.stdout_bytes } else { &entry.stderr_bytes };
        s.clone().ok_or_else(|| {
            format!("child {} was not spawned with .{which}(\"bytes\")", child.id)
        })?
    };
    let wait = Duration::from_millis(timeout_ms.unwrap_or(100).max(0) as u64);
    Ok(stream.take(wait).map(|v| ctx.new_bytes(v)))
}

/// Takes every byte the child has written to standard output since the last read, as
/// [`Bytes`](std::bytes). When none are waiting it blocks up to `timeout_ms` (default `100`)
/// for the first ones and returns an empty buffer if none come. Returns `null` once the child
/// has closed its standard output and every byte has been read. Needs
/// `SpawnOpts::new().stdout("bytes")`; a child spawned without it is a runtime error.
///
/// ```lina
/// use std::bytes;
/// use std::process;
/// use std::process::SpawnOpts;
///
/// let child = process::spawn("printf", ["\\377\\330"], SpawnOpts::new().stdout("bytes"))!;
/// let out = bytes::zeros(0);
/// while true {
///     let chunk = child.read_stdout_bytes(1000);
///     if chunk == null { break; }
///     out = out.concat(chunk!);
/// }
/// // out.to_hex() == "ffd8"
/// ```
#[native]
#[effects(io)]
fn child_read_stdout_bytes<'gc>(
    ctx: Ctx<'gc>,
    child: Child,
    timeout_ms: Option<i64>,
) -> Result<Option<Bytes<'gc>>, RtErr> {
    read_bytes_of(ctx, child, timeout_ms, "stdout").map_err(RtErr::Custom)
}

/// The standard-error twin of [`child_read_stdout_bytes`]; needs `.stderr("bytes")`.
#[native]
#[effects(io)]
fn child_read_stderr_bytes<'gc>(
    ctx: Ctx<'gc>,
    child: Child,
    timeout_ms: Option<i64>,
) -> Result<Option<Bytes<'gc>>, RtErr> {
    read_bytes_of(ctx, child, timeout_ms, "stderr").map_err(RtErr::Custom)
}

/// Sends a POSIX signal (default `"SIGTERM"`) to an arbitrary OS `pid` (negative `pid`
/// signals a process group `-pid`). Returns `true` if delivered, `false` if the process
/// does not exist (`ESRCH`), or raises on invalid signal / permission error. On Windows a
/// stop signal (TERM, KILL, INT, HUP, QUIT) ends the process with `TerminateProcess` and the
/// shell's exit code for that signal (143 for TERM). A negative `pid` there ends the job
/// object of a child that this process spawned with `detached(true)`, and every process in it.
#[native]
#[effects(io)]
fn kill_pid(pid: i64, sig: Option<&str>) -> Raisable<bool> {
    send_os_signal_raw(pid, sig.unwrap_or("SIGTERM")).into()
}

/// Process groups on Windows. A child spawned with `detached(true)` goes into
/// a new job object, and every process it starts later joins that job, even
/// when its parent has exited (a Git Bash fork leaves such orphans). A
/// signal to `-pid` ends the whole job. The job does not end when this
/// process exits, so a detached child outlives its parent as on Unix. A
/// process the child starts before it joins the job (within microseconds of
/// the spawn) stays outside.
#[cfg(windows)]
mod win_group {
    use std::collections::HashMap;
    use std::ffi::c_void;
    use std::os::windows::io::AsRawHandle;
    use std::sync::{Mutex, OnceLock};

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn CreateJobObjectW(lp_job_attributes: *mut c_void, lp_name: *const u16) -> *mut c_void;
        fn AssignProcessToJobObject(h_job: *mut c_void, h_process: *mut c_void) -> i32;
        fn TerminateJobObject(h_job: *mut c_void, u_exit_code: u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
        fn OpenJobObjectW(dw_desired_access: u32, b_inherit_handle: i32, lp_name: *const u16) -> *mut c_void;
    }

    const JOB_OBJECT_QUERY: u32 = 0x0004;
    const JOB_OBJECT_TERMINATE: u32 = 0x0008;

    /// The name of the group led by `pid`, so that another process (a
    /// watcher that outlives the spawner) can open it.
    fn group_name(pid: i64) -> Vec<u16> {
        format!("Local\\lina-group-{pid}").encode_utf16().chain(std::iter::once(0)).collect()
    }

    /// The job object handle of each group, by the leader's pid.
    fn groups() -> &'static Mutex<HashMap<i64, usize>> {
        static GROUPS: OnceLock<Mutex<HashMap<i64, usize>>> = OnceLock::new();
        GROUPS.get_or_init(|| Mutex::new(HashMap::new()))
    }

    /// Puts `child` into a new job object, its group.
    pub(super) fn adopt(pid: u32, child: &std::process::Child) -> Result<(), String> {
        let name = group_name(i64::from(pid));
        let mut job = unsafe { CreateJobObjectW(std::ptr::null_mut(), name.as_ptr()) };
        if !job.is_null() && std::io::Error::last_os_error().raw_os_error() == Some(183) {
            // ERROR_ALREADY_EXISTS: an old group of a reused pid still has a
            // handle open. This group goes without a name.
            let _ = unsafe { CloseHandle(job) };
            job = unsafe { CreateJobObjectW(std::ptr::null_mut(), std::ptr::null()) };
        }
        if job.is_null() {
            return Err(format!("CreateJobObject: {}", std::io::Error::last_os_error()));
        }
        if unsafe { AssignProcessToJobObject(job, child.as_raw_handle() as *mut c_void) } == 0 {
            let err = std::io::Error::last_os_error();
            let _ = unsafe { CloseHandle(job) };
            return Err(format!("AssignProcessToJobObject: {err}"));
        }
        let mut table = groups().lock().map_err(|_| "the process group table is poisoned".to_string())?;
        if let Some(old) = table.insert(i64::from(pid), job as usize) {
            let _ = unsafe { CloseHandle(old as *mut c_void) };
        }
        Ok(())
    }

    #[repr(C)]
    #[derive(Default)]
    struct BasicAccounting {
        total_user_time: i64,
        total_kernel_time: i64,
        this_period_total_user_time: i64,
        this_period_total_kernel_time: i64,
        total_page_fault_count: u32,
        total_processes: u32,
        active_processes: u32,
        total_terminated_processes: u32,
    }

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn QueryInformationJobObject(
            h_job: *mut c_void,
            info_class: i32,
            info: *mut c_void,
            info_len: u32,
            return_len: *mut u32,
        ) -> i32;
    }

    /// The group's handle: the one this process made, or the named group
    /// opened now and kept, so that this process can still stop the group
    /// after its spawner ends.
    fn job_of(pid: i64) -> Result<usize, String> {
        let mut table = groups().lock().map_err(|_| "the process group table is poisoned".to_string())?;
        if let Some(job) = table.get(&pid) {
            return Ok(*job);
        }
        let name = group_name(pid);
        let job = unsafe { OpenJobObjectW(JOB_OBJECT_QUERY | JOB_OBJECT_TERMINATE, 0, name.as_ptr()) };
        if job.is_null() {
            return Err(format!(
                "no process group {pid}: on Windows a group is a child spawned with detached(true), while some process still holds it"
            ));
        }
        table.insert(pid, job as usize);
        Ok(job as usize)
    }

    /// Drops this process's own entry for the group and keeps its handle
    /// open, as if another process looked the group up.
    #[cfg(test)]
    pub(super) fn forget(pid: i64) -> bool {
        groups().lock().map(|mut t| t.remove(&pid).is_some()).unwrap_or(false)
    }

    /// The CPU time of every process that was ever in the group, in ms.
    pub(super) fn cpu_ms(pid: i64) -> Result<i64, String> {
        let job = job_of(pid)?;
        let mut info = BasicAccounting::default();
        let ok = unsafe {
            QueryInformationJobObject(
                job as *mut c_void,
                1, // JobObjectBasicAccountingInformation
                (&mut info as *mut BasicAccounting).cast(),
                std::mem::size_of::<BasicAccounting>() as u32,
                std::ptr::null_mut(),
            )
        };
        if ok == 0 {
            return Err(format!("group_cpu_ms({pid}): {}", std::io::Error::last_os_error()));
        }
        // 100 ns units.
        Ok((info.total_user_time + info.total_kernel_time) / 10_000)
    }

    /// Ends every process of the group led by `pid` with `code`.
    pub(super) fn terminate(pid: i64, code: u32) -> Result<bool, String> {
        let job = job_of(pid)?;
        if unsafe { TerminateJobObject(job as *mut c_void, code) } == 0 {
            return Err(std::io::Error::last_os_error().to_string());
        }
        Ok(true)
    }
}

#[cfg(windows)]
mod win_pid {
    use std::ffi::c_void;

    const PROCESS_QUERY_LIMITED_INFORMATION: u32 = 0x1000;
    const PROCESS_TERMINATE: u32 = 0x0001;
    const STILL_ACTIVE: u32 = 259;
    const ERROR_ACCESS_DENIED: i32 = 5;
    const ERROR_INVALID_PARAMETER: i32 = 87;

    #[link(name = "kernel32")]
    unsafe extern "system" {
        fn OpenProcess(
            dw_desired_access: u32,
            b_inherit_handle: i32,
            dw_process_id: u32,
        ) -> *mut c_void;
        fn GetExitCodeProcess(h_process: *mut c_void, lp_exit_code: *mut u32) -> i32;
        fn TerminateProcess(h_process: *mut c_void, u_exit_code: u32) -> i32;
        fn CloseHandle(h_object: *mut c_void) -> i32;
    }

    /// Ends the process `pid` with `code`: true when it was running, false
    /// when no such process runs, an error when it cannot be ended.
    pub(super) fn terminate(pid: i64, code: u32) -> Result<bool, String> {
        let Ok(pid_u32) = u32::try_from(pid) else {
            return Ok(false);
        };
        let handle = unsafe { OpenProcess(PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION, 0, pid_u32) };
        if handle.is_null() {
            let err = std::io::Error::last_os_error();
            if err.raw_os_error() == Some(ERROR_INVALID_PARAMETER) {
                return Ok(false);
            }
            return Err(err.to_string());
        }
        let mut exit_code: u32 = 0;
        let running = unsafe { GetExitCodeProcess(handle, &mut exit_code) } != 0 && exit_code == STILL_ACTIVE;
        let result = if !running {
            Ok(false)
        } else if unsafe { TerminateProcess(handle, code) } != 0 {
            Ok(true)
        } else {
            Err(std::io::Error::last_os_error().to_string())
        };
        let _ = unsafe { CloseHandle(handle) };
        result
    }

    pub(super) fn alive(pid: i64) -> bool {
        let Ok(pid_u32) = u32::try_from(pid) else {
            return false;
        };
        let handle = unsafe { OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, 0, pid_u32) };
        if handle.is_null() {
            return std::io::Error::last_os_error().raw_os_error() == Some(ERROR_ACCESS_DENIED);
        }
        let mut exit_code: u32 = 0;
        let ok = unsafe { GetExitCodeProcess(handle, &mut exit_code) };
        let _ = unsafe { CloseHandle(handle) };
        ok != 0 && exit_code == STILL_ACTIVE
    }
}

/// Returns the CPU time in ms that the process group led by `pid` has used,
/// counting the processes of the group that ended. On Windows the group is
/// the job object of a child that this process spawned with
/// `detached(true)`; on Linux it is the processes whose process group is
/// `pid`, with the time of the children they waited for. Raises on other
/// systems, and on Windows for a pid that leads no group of this process.
///
/// A watcher reads it twice to see whether a job still works, even when the
/// work runs in processes too short-lived to see in a process table. On
/// Windows the first call from another process opens the group and keeps it,
/// so that process can still stop the group with `kill_pid(-pid, ...)` after
/// the spawner ends.
#[native]
#[effects(io)]
fn group_cpu_ms(pid: i64) -> Raisable<i64> {
    group_cpu_ms_raw(pid).into()
}

fn group_cpu_ms_raw(pid: i64) -> Result<i64, String> {
    #[cfg(windows)]
    {
        win_group::cpu_ms(pid)
    }
    #[cfg(target_os = "linux")]
    {
        linux_group_cpu_ms(pid)
    }
    #[cfg(not(any(windows, target_os = "linux")))]
    {
        let _ = pid;
        Err("group_cpu_ms: no process accounting on this system".into())
    }
}

/// utime + stime + cutime + cstime of every process whose group is `pgid`.
#[cfg(target_os = "linux")]
fn linux_group_cpu_ms(pgid: i64) -> Result<i64, String> {
    let ticks_per_s = unsafe { libc::sysconf(libc::_SC_CLK_TCK) };
    let ticks_per_s = if ticks_per_s > 0 { ticks_per_s as i64 } else { 100 };
    let dir = std::fs::read_dir("/proc").map_err(|e| format!("group_cpu_ms: /proc: {e}"))?;
    let mut ticks: i64 = 0;
    for entry in dir.flatten() {
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        if !name.bytes().all(|b| b.is_ascii_digit()) {
            continue;
        }
        let Ok(stat) = std::fs::read_to_string(format!("/proc/{name}/stat")) else { continue };
        // Fields after the ")" of the command name: state is field 3, pgrp 5,
        // utime 14, stime 15, cutime 16, cstime 17.
        let Some((_, rest)) = stat.rsplit_once(')') else { continue };
        let f: Vec<&str> = rest.split_whitespace().collect();
        if f.len() < 15 || f[2].parse::<i64>().ok() != Some(pgid) {
            continue;
        }
        for i in 11..15 {
            ticks += f[i].parse::<i64>().unwrap_or(0);
        }
    }
    Ok(ticks * 1000 / ticks_per_s)
}

fn pid_alive_raw(pid: i64) -> bool {
    if pid <= 0 {
        return false;
    }
    #[cfg(unix)]
    {
        let Ok(p) = libc::pid_t::try_from(pid) else {
            return false;
        };
        let rc = unsafe { libc::kill(p, 0) };
        if rc == 0 {
            return true;
        }
        let err = std::io::Error::last_os_error();
        err.raw_os_error() == Some(libc::EPERM)
    }
    #[cfg(windows)]
    {
        win_pid::alive(pid)
    }
    #[cfg(not(any(unix, windows)))]
    {
        false
    }
}

/// Returns `true` if an OS process with `pid` currently exists
/// (`kill(pid, 0)` on Unix; `OpenProcess` + `GetExitCodeProcess` on Windows).
#[native]
#[effects(io)]
fn pid_alive(pid: i64) -> bool {
    pid_alive_raw(pid)
}

#[cfg(all(test, any(unix, windows)))]
mod tests {
    use super::{pid_alive_raw, send_os_signal_raw};
    use std::process::{Command, Stdio};

    #[test]
    fn pid_alive_current_and_invalid() {
        assert!(pid_alive_raw(std::process::id() as i64));
        assert!(!pid_alive_raw(0));
        assert!(!pid_alive_raw(-1));
        assert!(!pid_alive_raw(i64::MAX));
        assert!(!pid_alive_raw(999_999_997));
    }

    #[test]
    fn pid_alive_spawned_child_lifecycle() {
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("ping");
            c.args(["-n", "30", "127.0.0.1"]);
            c
        };
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("sleep");
            c.arg("30");
            c
        };

        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn child process");
        let child_pid = child.id() as i64;
        assert!(
            pid_alive_raw(child_pid),
            "spawned child {child_pid} should be alive while running"
        );

        child.kill().expect("kill child process");
        let _ = child.wait().expect("reap child process");

        assert!(
            !pid_alive_raw(child_pid),
            "reaped child {child_pid} should no longer be alive"
        );
    }

    /// kill_pid ends a running process on Unix and on Windows, and says
    /// false for one that is gone.
    #[test]
    fn kill_pid_stops_a_child_and_reports_a_gone_one() {
        #[cfg(windows)]
        let mut cmd = {
            let mut c = Command::new("ping");
            c.args(["-n", "30", "127.0.0.1"]);
            c
        };
        #[cfg(unix)]
        let mut cmd = {
            let mut c = Command::new("sleep");
            c.arg("30");
            c
        };
        let mut child = cmd
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn child process");
        let pid = child.id() as i64;
        assert_eq!(send_os_signal_raw(pid, "SIGTERM"), Ok(true));
        let status = child.wait().expect("reap child process");
        assert!(!status.success());
        #[cfg(windows)]
        assert_eq!(status.code(), Some(143));
        assert_eq!(send_os_signal_raw(pid, "SIGKILL"), Ok(false));
        assert!(send_os_signal_raw(pid, "NOPE").is_err());
    }

    /// On Windows a signal to `-pid` ends the job object of a detached child,
    /// with a grandchild that a parent chain would not find.
    #[cfg(windows)]
    #[test]
    fn a_windows_group_ends_with_every_descendant() {
        use std::io::BufRead;
        let script = "$p = Start-Process ping -ArgumentList '-n','60','127.0.0.1' -WindowStyle Hidden -PassThru; Write-Output $p.Id; Start-Sleep 60";
        let mut child = Command::new("powershell")
            .args(["-NoProfile", "-Command", script])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .expect("spawn powershell");
        super::win_group::adopt(child.id(), &child).expect("put the child in a group");
        let mut line = String::new();
        std::io::BufReader::new(child.stdout.take().expect("stdout"))
            .read_line(&mut line)
            .expect("read the grandchild pid");
        let grandchild: i64 = line.trim().parse().expect("a pid");
        assert!(pid_alive_raw(grandchild));
        assert!(super::group_cpu_ms_raw(i64::from(child.id())).expect("group cpu") > 0);
        // A process that did not spawn the group finds it by name.
        assert!(super::win_group::forget(i64::from(child.id())));
        assert!(super::group_cpu_ms_raw(i64::from(child.id())).expect("group cpu by name") > 0);
        assert_eq!(send_os_signal_raw(-i64::from(child.id()), "SIGKILL"), Ok(true));
        let _ = child.wait();
        std::thread::sleep(std::time::Duration::from_millis(300));
        assert!(!pid_alive_raw(grandchild), "grandchild {grandchild} outlived its group");
        assert!(send_os_signal_raw(-424242, "SIGKILL").is_err());
        assert!(super::group_cpu_ms_raw(424242).is_err());
    }

    /// On Linux the group's CPU time counts a child that ended and was waited for.
    #[cfg(target_os = "linux")]
    #[test]
    fn linux_group_cpu_counts_ended_children() {
        use std::os::unix::process::CommandExt;
        let mut cmd = Command::new("sh");
        cmd.args(["-c", "i=0; while [ $i -lt 300000 ]; do i=$((i+1)); done; sleep 5"])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null());
        unsafe {
            cmd.pre_exec(|| {
                libc::setsid();
                Ok(())
            });
        }
        let mut child = cmd.spawn().expect("spawn sh");
        let pgid = i64::from(child.id());
        let mut seen = 0;
        for _ in 0..100 {
            seen = super::group_cpu_ms_raw(pgid).expect("group cpu");
            if seen > 50 {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(50));
        }
        let _ = child.kill();
        let _ = child.wait();
        assert!(seen > 50, "group cpu {seen} ms");
    }
}
