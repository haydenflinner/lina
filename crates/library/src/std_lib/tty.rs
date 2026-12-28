//! `std::tty`: thin OS terminal syscall layer (`termios` raw mode,
//! `TIOCGWINSZ`, `poll(2)` + signal self-pipe for `0.0%` idle CPU, atomic stdout
//! writes, and process-wide panic/`atexit` terminal restore guard).

use macros::{LinaEnum, LinaStruct, native};
use vm::{Bytes, Ctx, api::Api, conversion::Raisable};

/// Terminal grid dimensions in character cells.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaStruct)]
pub struct TtySize {
    pub cols: i64,
    pub rows: i64,
}

/// Signal delivered through the async-signal-safe self-pipe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaEnum)]
pub enum TtySignal {
    None,
    Resize,
    Interrupt,
    Terminate,
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::tty");
    m.add_adt::<TtySize>();
    m.add_adt::<TtySignal>();
    m.add(is_tty_stdin);
    m.add(is_tty_stdout);
    m.add(size);
    m.add(enable_raw_mode);
    m.add(disable_raw_mode);
    m.add(restore_terminal);
    m.add(poll_stdin_bytes);
    m.add(take_signal);
    m.add(stdin_eof);
    m.add(write_stdout_bytes);
}

#[cfg(unix)]
mod sys {
    use super::{TtySignal, TtySize};
    use std::io;
    use std::sync::atomic::{AtomicBool, AtomicI32, AtomicU8, Ordering};
    use std::sync::{Mutex, Once};

    static ORIG_TERMIOS: Mutex<Option<libc::termios>> = Mutex::new(None);
    static RAW_ACTIVE: AtomicBool = AtomicBool::new(false);
    static STDIN_EOF: AtomicBool = AtomicBool::new(false);
    static SIG_PIPE_RD: AtomicI32 = AtomicI32::new(-1);
    static SIG_PIPE_WR: AtomicI32 = AtomicI32::new(-1);
    static PENDING_SIGNAL: AtomicU8 = AtomicU8::new(0);
    static GUARD_ONCE: Once = Once::new();
    static PIPE_ONCE: Once = Once::new();

    const SIG_NONE: u8 = 0;
    const SIG_RESIZE: u8 = 1;
    const SIG_INTERRUPT: u8 = 2;
    const SIG_TERMINATE: u8 = 3;

    // Reset DEC 2026 sync mode, Kitty keyboard stack, mouse tracking, alt screen, and cursor visibility.
    const RESTORE_SEQ: &[u8] =
        b"\x1b[?2026l\x1b[<u\x1b[?1006l\x1b[?1002l\x1b[?1000l\x1b[?1049l\x1b[?25h";

    extern "C" fn signal_handler(sig: libc::c_int) {
        let code = match sig {
            libc::SIGWINCH => SIG_RESIZE,
            libc::SIGINT => SIG_INTERRUPT,
            libc::SIGTERM | libc::SIGHUP => SIG_TERMINATE,
            _ => return,
        };
        // Prioritize termination/interrupt over resize if multiple signals coalesce.
        let prev = PENDING_SIGNAL.load(Ordering::Relaxed);
        if code >= prev {
            PENDING_SIGNAL.store(code, Ordering::Release);
        }
        let wr = SIG_PIPE_WR.load(Ordering::Relaxed);
        if wr >= 0 {
            let byte = [code];
            // SAFETY: `write` on a non-blocking pipe FD is async-signal-safe.
            unsafe {
                let _ = libc::write(wr, byte.as_ptr().cast(), 1);
            }
        }
    }

    extern "C" fn atexit_restore() {
        restore_terminal_now();
    }

    fn ensure_signal_pipe() {
        PIPE_ONCE.call_once(|| {
            let mut fds = [0i32; 2];
            // SAFETY: POSIX `pipe` initializes a valid 2-FD pair.
            if unsafe { libc::pipe(fds.as_mut_ptr()) } == 0 {
                for fd in fds {
                    // SAFETY: Setting CLOEXEC and NONBLOCK on newly opened pipe FDs.
                    unsafe {
                        let flags = libc::fcntl(fd, libc::F_GETFL);
                        if flags >= 0 {
                            let _ = libc::fcntl(fd, libc::F_SETFL, flags | libc::O_NONBLOCK);
                        }
                        let fd_flags = libc::fcntl(fd, libc::F_GETFD);
                        if fd_flags >= 0 {
                            let _ = libc::fcntl(fd, libc::F_SETFD, fd_flags | libc::FD_CLOEXEC);
                        }
                    }
                }
                SIG_PIPE_RD.store(fds[0], Ordering::Release);
                SIG_PIPE_WR.store(fds[1], Ordering::Release);

                for sig in [libc::SIGWINCH, libc::SIGINT, libc::SIGTERM, libc::SIGHUP] {
                    // SAFETY: Registering an async-signal-safe C handler writing 1 byte to a self-pipe.
                    unsafe {
                        let mut sa: libc::sigaction = std::mem::zeroed();
                        sa.sa_sigaction = signal_handler as *const () as usize;
                        libc::sigemptyset(&mut sa.sa_mask);
                        sa.sa_flags = libc::SA_RESTART;
                        let _ = libc::sigaction(sig, &sa, std::ptr::null_mut());
                    }
                }
            }
        });
    }

    fn ensure_restore_guard() {
        GUARD_ONCE.call_once(|| {
            // SAFETY: `atexit` takes a valid extern "C" function pointer with no args.
            unsafe {
                libc::atexit(atexit_restore);
            }
            let prev = std::panic::take_hook();
            std::panic::set_hook(Box::new(move |info| {
                restore_terminal_now();
                prev(info);
            }));
        });
    }

    pub fn is_tty_stdin() -> bool {
        // SAFETY: `isatty` is thread-safe for standard FD 0.
        unsafe { libc::isatty(libc::STDIN_FILENO) != 0 }
    }

    pub fn is_tty_stdout() -> bool {
        // SAFETY: `isatty` is thread-safe for standard FD 1.
        unsafe { libc::isatty(libc::STDOUT_FILENO) != 0 }
    }

    pub fn size() -> Result<TtySize, String> {
        for fd in [libc::STDOUT_FILENO, libc::STDIN_FILENO, libc::STDERR_FILENO] {
            let mut ws: libc::winsize = unsafe { std::mem::zeroed() };
            // SAFETY: `TIOCGWINSZ` writes terminal geometry into `ws`.
            if unsafe { libc::ioctl(fd, libc::TIOCGWINSZ, &mut ws) } == 0
                && ws.ws_col > 0
                && ws.ws_row > 0
            {
                return Ok(TtySize {
                    cols: i64::from(ws.ws_col),
                    rows: i64::from(ws.ws_row),
                });
            }
        }
        Err("std::tty::size: stdout/stdin is not a TTY or reported 0x0 size".into())
    }

    pub fn enable_raw_mode() -> Result<(), String> {
        ensure_restore_guard();
        ensure_signal_pipe();
        let mut guard = ORIG_TERMIOS
            .lock()
            .map_err(|_| "std::tty: termios lock poisoned".to_string())?;
        let mut orig: libc::termios = unsafe { std::mem::zeroed() };
        // SAFETY: Reading current termios settings on STDIN_FILENO.
        if unsafe { libc::tcgetattr(libc::STDIN_FILENO, &mut orig) } != 0 {
            return Err(format!(
                "std::tty::enable_raw_mode: tcgetattr failed: {}",
                io::Error::last_os_error()
            ));
        }
        if guard.is_none() {
            *guard = Some(orig);
        }
        let mut raw = orig;
        // SAFETY: `cfmakeraw` configures raw terminal input/output flags in-place.
        unsafe {
            libc::cfmakeraw(&mut raw);
        }
        raw.c_cc[libc::VMIN] = 0;
        raw.c_cc[libc::VTIME] = 0;
        // SAFETY: Applying raw mode to STDIN_FILENO.
        if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &raw) } != 0 {
            return Err(format!(
                "std::tty::enable_raw_mode: tcsetattr failed: {}",
                io::Error::last_os_error()
            ));
        }
        RAW_ACTIVE.store(true, Ordering::Release);
        STDIN_EOF.store(false, Ordering::Release);
        Ok(())
    }

    pub fn disable_raw_mode() -> Result<(), String> {
        let orig = ORIG_TERMIOS
            .lock()
            .map_err(|_| "std::tty: termios lock poisoned".to_string())?
            .take();
        RAW_ACTIVE.store(false, Ordering::Release);
        if let Some(orig) = orig {
            // SAFETY: Restoring saved original termios settings.
            if unsafe { libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &orig) } != 0 {
                return Err(format!(
                    "std::tty::disable_raw_mode: tcsetattr failed: {}",
                    io::Error::last_os_error()
                ));
            }
        }
        Ok(())
    }

    pub fn restore_terminal_now() {
        let was_raw = RAW_ACTIVE.swap(false, Ordering::AcqRel);
        if let Ok(mut guard) = ORIG_TERMIOS.try_lock()
            && let Some(orig) = guard.take()
        {
            // SAFETY: Best-effort termios restore on exit/panic.
            unsafe {
                let _ = libc::tcsetattr(libc::STDIN_FILENO, libc::TCSAFLUSH, &orig);
            }
        }
        if was_raw {
            let _ = write_all_fd(libc::STDOUT_FILENO, RESTORE_SEQ);
        }
    }

    fn drain_signal_pipe() {
        let rd = SIG_PIPE_RD.load(Ordering::Acquire);
        if rd < 0 {
            return;
        }
        let mut buf = [0u8; 64];
        loop {
            // SAFETY: Non-blocking drain of self-pipe bytes.
            let n = unsafe { libc::read(rd, buf.as_mut_ptr().cast(), buf.len()) };
            if n <= 0 {
                break;
            }
        }
    }

    pub fn take_signal() -> TtySignal {
        drain_signal_pipe();
        match PENDING_SIGNAL.swap(SIG_NONE, Ordering::AcqRel) {
            SIG_RESIZE => TtySignal::Resize,
            SIG_INTERRUPT => TtySignal::Interrupt,
            SIG_TERMINATE => TtySignal::Terminate,
            _ => TtySignal::None,
        }
    }

    pub fn stdin_eof() -> bool {
        STDIN_EOF.load(Ordering::Acquire)
    }

    pub fn poll_stdin_bytes(timeout_ms: i64, max_bytes: i64) -> Result<Vec<u8>, String> {
        ensure_signal_pipe();
        let cap = max_bytes.clamp(1, 65_536) as usize;
        let timeout = if timeout_ms < 0 {
            -1
        } else {
            timeout_ms.min(i32::MAX as i64) as libc::c_int
        };
        let sig_rd = SIG_PIPE_RD.load(Ordering::Acquire);
        let mut pfds = [
            libc::pollfd {
                fd: libc::STDIN_FILENO,
                events: libc::POLLIN,
                revents: 0,
            },
            libc::pollfd {
                fd: sig_rd,
                events: libc::POLLIN,
                revents: 0,
            },
        ];
        let nfds = if sig_rd >= 0 { 2 } else { 1 };
        // SAFETY: `poll` blocks with 0% CPU until stdin data, signal self-pipe, or timeout.
        let ready = unsafe { libc::poll(pfds.as_mut_ptr(), nfds, timeout) };
        if ready < 0 {
            let err = io::Error::last_os_error();
            if err.kind() == io::ErrorKind::Interrupted {
                return Ok(Vec::new());
            }
            return Err(format!("std::tty::poll_stdin_bytes: poll failed: {err}"));
        }
        if ready == 0 {
            return Ok(Vec::new());
        }
        if nfds == 2 && (pfds[1].revents & libc::POLLIN) != 0 {
            drain_signal_pipe();
        }
        if (pfds[0].revents & (libc::POLLIN | libc::POLLHUP)) != 0 {
            let mut buf = vec![0u8; cap];
            // SAFETY: Reading available stdin bytes after poll indicated readability.
            let n = unsafe { libc::read(libc::STDIN_FILENO, buf.as_mut_ptr().cast(), cap) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if matches!(
                    err.kind(),
                    io::ErrorKind::WouldBlock | io::ErrorKind::Interrupted
                ) {
                    return Ok(Vec::new());
                }
                return Err(format!("std::tty::poll_stdin_bytes: read failed: {err}"));
            }
            if n == 0 {
                STDIN_EOF.store(true, Ordering::Release);
                return Ok(Vec::new());
            }
            buf.truncate(n as usize);
            return Ok(buf);
        }
        Ok(Vec::new())
    }

    fn write_all_fd(fd: libc::c_int, mut data: &[u8]) -> Result<(), String> {
        while !data.is_empty() {
            // SAFETY: Writing slice bytes to STDOUT_FILENO with EINTR retry.
            let n = unsafe { libc::write(fd, data.as_ptr().cast(), data.len()) };
            if n < 0 {
                let err = io::Error::last_os_error();
                if err.kind() == io::ErrorKind::Interrupted {
                    continue;
                }
                return Err(format!("std::tty::write_stdout_bytes: write failed: {err}"));
            }
            if n == 0 {
                return Err("std::tty::write_stdout_bytes: short write (0 bytes)".into());
            }
            data = &data[n as usize..];
        }
        Ok(())
    }

    pub fn write_stdout_bytes(data: &[u8]) -> Result<(), String> {
        write_all_fd(libc::STDOUT_FILENO, data)
    }
}

#[cfg(not(unix))]
mod sys {
    use super::{TtySignal, TtySize};
    use std::io::Write;

    pub fn is_tty_stdin() -> bool {
        false
    }
    pub fn is_tty_stdout() -> bool {
        false
    }
    pub fn size() -> Result<TtySize, String> {
        Err("std::tty::size: non-Unix console size not yet wired".into())
    }
    pub fn enable_raw_mode() -> Result<(), String> {
        Ok(())
    }
    pub fn disable_raw_mode() -> Result<(), String> {
        Ok(())
    }
    pub fn restore_terminal_now() {}
    pub fn take_signal() -> TtySignal {
        TtySignal::None
    }
    pub fn stdin_eof() -> bool {
        false
    }
    pub fn poll_stdin_bytes(_timeout_ms: i64, _max_bytes: i64) -> Result<Vec<u8>, String> {
        Ok(Vec::new())
    }
    pub fn write_stdout_bytes(data: &[u8]) -> Result<(), String> {
        let mut out = std::io::stdout().lock();
        out.write_all(data).map_err(|e| format!("{e}"))?;
        out.flush().map_err(|e| format!("{e}"))
    }
}

#[native]
#[effects()]
fn is_tty_stdin<'gc>() -> bool {
    sys::is_tty_stdin()
}

#[native]
#[effects()]
fn is_tty_stdout<'gc>() -> bool {
    sys::is_tty_stdout()
}

#[native]
#[effects(io)]
fn size<'gc>() -> Raisable<TtySize> {
    sys::size().into()
}

#[native]
#[effects(io)]
fn enable_raw_mode<'gc>() -> Raisable<()> {
    sys::enable_raw_mode().into()
}

#[native]
#[effects(io)]
fn disable_raw_mode<'gc>() -> Raisable<()> {
    sys::disable_raw_mode().into()
}

#[native]
#[effects(io)]
fn restore_terminal<'gc>() {
    sys::restore_terminal_now();
}

#[native]
#[effects(io)]
fn poll_stdin_bytes<'gc>(ctx: Ctx<'gc>, timeout_ms: i64, max_bytes: i64) -> Raisable<Bytes<'gc>> {
    sys::poll_stdin_bytes(timeout_ms, max_bytes)
        .map(|b| ctx.new_bytes(b))
        .into()
}

#[native]
#[effects(io)]
fn take_signal<'gc>() -> TtySignal {
    sys::take_signal()
}

#[native]
#[effects(io)]
fn stdin_eof<'gc>() -> bool {
    sys::stdin_eof()
}

#[native]
#[effects(io)]
fn write_stdout_bytes<'gc>(data: Bytes<'gc>) -> Raisable<()> {
    sys::write_stdout_bytes(data.as_slice()).into()
}
