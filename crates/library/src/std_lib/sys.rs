use std::collections::{HashMap, VecDeque};
use std::sync::{LazyLock, Mutex};
use std::cell::RefCell;

use macros::native;
use vm::{
    Ctx, RtErr, Val,
    api::Api,
    conversion::{NeverReturn, Raisable},
};

pub(crate) fn install_child<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::sys");
    m.add(arg);
    m.add(args);
    m.add(os);
    m.add(super::child::env);
    m.add(super::child::envs);
    m.add(super::child::stdin);
    m.add(super::child::stdin_lines);
    m.add(super::child::exit);
    m.add(super::child::eprint);
    let file = m.add(file);
    api.mark_intrinsic(file, api::Intrinsic::File);
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::sys");
    m.add(arg);
    m.add(args);
    m.add(env);
    m.add(envs);
    m.add(exit);
    m.add(stdin);
    m.add(stdin_lines);
    m.add(pid);
    m.add(os);
    m.add(trap_signals);
    m.add(eprint);
    let file = m.add(file);
    api.mark_intrinsic(file, api::Intrinsic::File);
}

/// Returns the command-line argument at `index`, or `null` if there isn't one. When the script is
/// run with the `mimas` command, index `0` is the script's path as it was typed, and the arguments
/// after `--` start at index `1`.
///
/// ```lina
/// use std::sys;
///
/// // run as `mimas tool.mim -- input.txt`
/// let path = sys::arg(1) ?? "default.txt"; // "input.txt"
/// ```
#[native]
#[effects(io)]
fn arg<'gc>(ctx: Ctx<'gc>, index: usize) -> Option<String> {
    ctx.fixture::<ScriptArgs>().get(index)
}

/// Returns all command-line arguments passed after the script path (indices `1..`) as a list of
/// strings. Returns `[]` when no arguments were supplied.
#[native]
#[effects(io)]
fn args<'gc>(ctx: Ctx<'gc>) -> Vec<String> {
    ctx.fixture::<ScriptArgs>().tail()
}

/// Returns the environment variable `name`, or `null` if it is unset or not valid UTF-8.
#[native]
#[effects(io)]
fn env<'gc>(name: &str) -> Option<String> {
    std::env::var(name).ok()
}

/// Returns all UTF-8 environment variables of the current process as a dictionary.
#[native]
#[effects(io)]
fn envs<'gc>() -> HashMap<String, String> {
    std::env::vars().collect()
}

/// Ends the program immediately with the exit code `code`. Nothing after the call runs.
///
/// ```lina
/// use std::sys;
///
/// if sys::arg(1) == null {
///     print("usage: tool <file>");
///     sys::exit(1);
/// }
/// ```
///
/// `exit` ends the whole process. When mimas is embedded in a larger program, that program exits
/// as well.
#[native]
#[effects(io)]
fn exit<'gc>(ctx: Ctx<'gc>, code: i32) -> Result<NeverReturn, RtErr> {
    if ctx.fixture::<ExitTrap>().enabled() {
        return Err(RtErr::Custom(format!("sys::exit({code})")));
    }
    std::process::exit(code)
}

/// Reads standard input until it ends and returns all of it as one string. Raises if the input
/// can't be read or isn't valid UTF-8.
///
/// Input piped in from another program ends when that program finishes. In a terminal, it ends
/// when you press Ctrl+D (Ctrl+Z then Enter on Windows).
///
/// ```lina
/// use std::sys;
///
/// // run as `echo "a b c" | mimas count.mim`
/// let words = sys::stdin()!.trim().split(" ");
/// print(words.len()); // 3
/// ```
#[native]
#[effects(io)]
fn stdin<'gc>() -> Raisable<String> {
    read_input().into()
}

fn read_input() -> std::io::Result<String> {
    std::io::read_to_string(std::io::stdin())
}

/// Read UTF-8 standard input through EOF and strip LF or CRLF endings.
#[native]
#[effects(io)]
fn stdin_lines<'gc>() -> Raisable<Vec<String>> {
    read_input().map(|s| s.lines().map(String::from).collect::<Vec<_>>()).into()
}

/// Returns the OS process identifier of the current process.
#[native]
#[effects(io)]
fn pid() -> i64 {
    i64::from(std::process::id())
}

/// Returns the operating system name (`"macos"`, `"linux"`, `"windows"`, ...).
#[native]
#[effects()]
fn os() -> String {
    std::env::consts::OS.to_string()
}

/// Writes `msg` to standard error followed by a newline.
#[native]
#[effects(io)]
fn eprint<'gc>(ctx: Ctx<'gc>, msg: Val<'gc>) -> Result<(), RtErr> {
    let line = ctx.to_string(msg)?;
    crate::prelude::output(ctx, "eprint", msg, &line, None);
    Ok(())
}

/// Traps the named POSIX signals (e.g. `["SIGINT", "SIGTERM"]`) so they are delivered
/// asynchronously as `ProcEvent::Signal { name }` events from `std::process::poll_events`
/// instead of terminating the process immediately.
#[native]
#[effects(io)]
fn trap_signals<'gc>(ctx: Ctx<'gc>, names: Vec<&str>) -> Raisable<()> {
    // Ensure this VM's ProcessHub is subscribed to the signal hub before arming traps.
    let _ = ctx.fixture::<super::process::ProcessHub>();
    install_signal_traps(&names).into()
}

/// Returns the absolute path of the source file that contains the call. For a script compiled
/// from a string instead of a file, it's the name the host gave that source. On Windows the
/// path has `/` separators and no `\\?\` prefix (`D:/game/main.mim`).
///
/// Use it to find files stored next to the script (relative paths in `std::fs` start from the
/// working directory instead).
///
/// ```lina
/// use std::sys;
///
/// print(sys::file()); // /home/ada/projects/game/main.mim
/// ```
#[native]
#[effects()]
fn file() -> String {
    "<unknown>".into()
}

/// When enabled, `std::sys::exit` and `std::cli::parse_or_exit` return a runtime
/// error instead of terminating the host process (used by `lina test --mutate`).
#[derive(Default)]
pub struct ExitTrap(std::cell::Cell<bool>);

impl ExitTrap {
    pub fn enable(&self) {
        self.0.set(true);
    }

    pub fn enabled(&self) -> bool {
        self.0.get()
    }
}

/// The arguments `std::sys::arg` reads. The `mimas` command fills it with the script's path
/// followed by its arguments. A host that embeds mimas can set its own before running a script,
/// with `vm.fixture::<ScriptArgs>().set(args)`.
#[derive(Default)]
pub struct ScriptArgs(RefCell<Vec<String>>);

impl ScriptArgs {
    /// Replaces the arguments. Index `0` is conventionally the script's path.
    pub fn set(&self, args: Vec<String>) {
        *self.0.borrow_mut() = args;
    }

    fn get(&self, idx: usize) -> Option<String> {
        self.0.borrow().get(idx).cloned()
    }

    fn tail(&self) -> Vec<String> {
        let borrow = self.0.borrow();
        if borrow.len() <= 1 {
            Vec::new()
        } else {
            borrow[1..].to_vec()
        }
    }
}

// ── Async-signal-safe POSIX self-pipe signal hub ──────────────────────────────

struct SignalHub {
    next_sub_id: u64,
    subscribers: Vec<(u64, Box<dyn Fn(String) -> bool + Send + 'static>)>,
    pending: VecDeque<String>,
}

static SIGNAL_HUB: LazyLock<Mutex<SignalHub>> = LazyLock::new(|| {
    Mutex::new(SignalHub {
        next_sub_id: 1,
        subscribers: Vec::new(),
        pending: VecDeque::new(),
    })
});

pub(crate) fn subscribe_signals(cb: impl Fn(String) -> bool + Send + 'static) -> u64 {
    let mut hub = SIGNAL_HUB.lock().unwrap_or_else(|e| e.into_inner());
    let id = hub.next_sub_id;
    hub.next_sub_id += 1;
    let boxed: Box<dyn Fn(String) -> bool + Send + 'static> = Box::new(cb);
    // Drain any signals that arrived before the first subscriber attached.
    let mut alive = true;
    while let Some(name) = hub.pending.pop_front() {
        if !boxed(name) {
            alive = false;
            break;
        }
    }
    if alive {
        hub.subscribers.push((id, boxed));
    }
    id
}

pub(crate) fn unsubscribe_signals(id: u64) {
    let mut hub = SIGNAL_HUB.lock().unwrap_or_else(|e| e.into_inner());
    hub.subscribers.retain(|(sub_id, _)| *sub_id != id);
}

#[cfg(unix)]
mod unix_signals {
    use super::SIGNAL_HUB;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicI32, Ordering};

    static SIGNAL_PIPE_WRITE: AtomicI32 = AtomicI32::new(-1);
    static PIPE_INIT: OnceLock<Result<(), String>> = OnceLock::new();

    pub(super) fn parse_signal(name: &str) -> Result<libc::c_int, String> {
        match name.to_ascii_uppercase().as_str() {
            "SIGINT" | "INT" => Ok(libc::SIGINT),
            "SIGTERM" | "TERM" => Ok(libc::SIGTERM),
            "SIGHUP" | "HUP" => Ok(libc::SIGHUP),
            "SIGUSR1" | "USR1" => Ok(libc::SIGUSR1),
            "SIGUSR2" | "USR2" => Ok(libc::SIGUSR2),
            "SIGQUIT" | "QUIT" => Ok(libc::SIGQUIT),
            other => Err(format!("unsupported signal name {other:?}")),
        }
    }

    fn signal_name(sig: libc::c_int) -> String {
        match sig {
            libc::SIGINT => "SIGINT".into(),
            libc::SIGTERM => "SIGTERM".into(),
            libc::SIGHUP => "SIGHUP".into(),
            libc::SIGUSR1 => "SIGUSR1".into(),
            libc::SIGUSR2 => "SIGUSR2".into(),
            libc::SIGQUIT => "SIGQUIT".into(),
            other => format!("SIG{other}"),
        }
    }

    extern "C" fn signal_handler(sig: libc::c_int) {
        let fd = SIGNAL_PIPE_WRITE.load(Ordering::Relaxed);
        if fd >= 0 {
            let byte = sig as u8;
            // `write` on a non-blocking pipe fd is async-signal-safe per POSIX.
            unsafe {
                let _ = libc::write(fd, (&byte as *const u8).cast::<libc::c_void>(), 1);
            }
        }
    }

    fn ensure_pipe() -> Result<(), String> {
        PIPE_INIT
            .get_or_init(|| {
                let mut fds = [0i32; 2];
                if unsafe { libc::pipe(fds.as_mut_ptr()) } != 0 {
                    return Err(format!("pipe: {}", std::io::Error::last_os_error()));
                }
                let rfd = fds[0];
                let wfd = fds[1];
                unsafe {
                    let _ = libc::fcntl(rfd, libc::F_SETFD, libc::FD_CLOEXEC);
                    let _ = libc::fcntl(wfd, libc::F_SETFD, libc::FD_CLOEXEC);
                    let flags = libc::fcntl(wfd, libc::F_GETFL);
                    if flags >= 0 {
                        let _ = libc::fcntl(wfd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                    }
                }
                SIGNAL_PIPE_WRITE.store(wfd, Ordering::Release);
                std::thread::Builder::new()
                    .name("mimas-signal-hub".into())
                    .spawn(move || {
                        let mut buf = [0u8; 64];
                        loop {
                            let n = unsafe {
                                libc::read(
                                    rfd,
                                    buf.as_mut_ptr().cast::<libc::c_void>(),
                                    buf.len(),
                                )
                            };
                            if n < 0 {
                                let err = std::io::Error::last_os_error();
                                if err.kind() == std::io::ErrorKind::Interrupted {
                                    continue;
                                }
                                break;
                            }
                            if n == 0 {
                                break;
                            }
                            for &b in &buf[..n as usize] {
                                let name = signal_name(i32::from(b));
                                let mut hub =
                                    SIGNAL_HUB.lock().unwrap_or_else(|e| e.into_inner());
                                if hub.subscribers.is_empty() {
                                    if hub.pending.len() < 64 {
                                        hub.pending.push_back(name);
                                    }
                                } else {
                                    hub.subscribers
                                        .retain(|(_, cb)| cb(name.clone()));
                                }
                            }
                        }
                    })
                    .map_err(|e| format!("spawn signal hub thread: {e}"))?;
                Ok(())
            })
            .clone()
    }

    pub(super) fn install(names: &[&str]) -> Result<(), String> {
        ensure_pipe()?;
        for &name in names {
            let sig = parse_signal(name)?;
            unsafe {
                let mut sa: libc::sigaction = std::mem::zeroed();
                sa.sa_sigaction = signal_handler as *const () as usize;
                sa.sa_flags = libc::SA_RESTART;
                libc::sigemptyset(&mut sa.sa_mask);
                if libc::sigaction(sig, &sa, std::ptr::null_mut()) != 0 {
                    return Err(format!(
                        "sigaction({name}): {}",
                        std::io::Error::last_os_error()
                    ));
                }
            }
        }
        Ok(())
    }
}

fn install_signal_traps(names: &[&str]) -> Result<(), String> {
    #[cfg(unix)]
    {
        unix_signals::install(names)
    }
    #[cfg(not(unix))]
    {
        let _ = names;
        Err("sys::trap_signals is only supported on Unix targets".into())
    }
}
