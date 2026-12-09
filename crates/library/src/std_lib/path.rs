//! Flat `std::Path` (Python `pathlib`-style) and RAII `FileLock` (`flock(2)`).
//!
//! All path constructors live on `std::Path` (`Path(s)`, `Path::here()`, `Path::cwd()`,
//! `Path::home()`, `Path::temp()`, `Path::mkdtemp(prefix)`), paths join with `/`
//! (`Path / str`, `Path / Path`, `str / Path`), and single-path filesystem operations
//! are methods directly on `Path`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::io::Write as _;
use std::path::{Path as StdPath, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};

use macros::{MimasStruct, native};
use vm::conversion::{MimasType, Raisable};
use vm::{BinOp, Ctx, RtErr, RtResult, Val, api::Api};

use super::crypto::{encode_base64_bytes, sha256_bytes_hex};

/// A filesystem path value (`std::Path`).
///
/// Construct with `Path("/tmp")`, `Path::here()`, `Path::cwd()`, `Path::home()`,
/// `Path::temp()`, or `Path::mkdtemp("prefix-")`, and join segments with `/`.
#[derive(Debug, Clone, PartialEq, Eq, MimasStruct)]
pub struct Path(pub String);

/// An exclusive advisory OS file lock (`flock(2)`).
///
/// Held open by the VM until `.unlock()` is called or the process exits
/// (including `SIGKILL`), so a crashed process can never leave a stale lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, MimasStruct)]
pub struct FileLock {
    pub id: i64,
}

#[derive(Default)]
pub(crate) struct FileLockTable {
    next_id: Cell<i64>,
    files: RefCell<HashMap<i64, std::fs::File>>,
}

impl FileLockTable {
    fn insert(&self, file: std::fs::File) -> FileLock {
        let id = self.next_id.get() + 1;
        self.next_id.set(id);
        self.files.borrow_mut().insert(id, file);
        FileLock { id }
    }

    fn remove(&self, id: i64) {
        self.files.borrow_mut().remove(&id);
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut std_mod = api.module("std");
        std_mod.add_adt::<Path>();
    }
    {
        let mut fs_mod = api.module("std::fs");
        fs_mod.add_adt::<FileLock>();
    }

    // Static constructors on `std::Path`
    api.add_assoc_of::<Path, _, _>("new", path_new);
    let here_id = api.add_assoc_of::<Path, _, _>("here", path_here);
    api.mark_intrinsic(here_id, api::Intrinsic::Here);
    api.add_assoc_of::<Path, _, _>("cwd", path_cwd);
    api.add_assoc_of::<Path, _, _>("home", path_home);
    api.add_assoc_of::<Path, _, _>("temp", path_temp);
    api.add_assoc_of::<Path, _, _>("mkdtemp", path_mkdtemp);

    // Operator `/` for joining paths (`Path / str`, `Path / Path`, `str / Path`)
    api.add_bin_op::<Path, _>(path_bin);

    // Pure path methods
    api.add_method_named("parent", path_parent);
    api.add_method_named("name", path_name);
    api.add_method_named("stem", path_stem);
    api.add_method_named("suffix", path_suffix);
    api.add_method_named("with_name", path_with_name);
    api.add_method_named("with_suffix", path_with_suffix);
    api.add_method_named("is_absolute", path_is_absolute);
    api.add_method_named("relative_to", path_relative_to);
    api.add_method_named("to_string", path_to_string);

    // Filesystem methods on `Path`
    api.add_method_named("resolve", path_resolve);
    api.add_method_named("exists", path_exists);
    api.add_method_named("is_file", path_is_file);
    api.add_method_named("is_dir", path_is_dir);
    api.add_method_named("read_text", path_read_text);
    api.add_method_named("write_text", path_write_text);
    api.add_method_named("append_text", path_append_text);
    api.add_method_named("copy_to", path_copy_to);
    api.add_method_named("mtime_ms", path_mtime_ms);
    api.add_method_named("size", path_size);
    api.add_method_named("read_base64", path_read_base64);
    api.add_method_named("sha256", path_sha256);
    api.add_method_named("mkdir", path_mkdir);
    api.add_method_named("remove", path_remove);
    api.add_method_named("list_dir", path_list_dir);
    api.add_method_named("lock_exclusive", path_lock_exclusive);
    api.add_method_named("try_lock_exclusive", path_try_lock_exclusive);

    // FileLock methods
    api.add_method_named("unlock", lock_unlock);
}

fn trim_trailing_sep(mut s: String) -> String {
    while s.len() > 1 && s.ends_with('/') {
        s.pop();
    }
    s
}

pub(crate) fn join_path_str(lhs: &str, rhs: &str) -> String {
    if rhs.is_empty() {
        return trim_trailing_sep(lhs.to_string());
    }
    let joined: PathBuf = StdPath::new(lhs).join(rhs);
    trim_trailing_sep(joined.to_string_lossy().into_owned())
}

pub(crate) fn create_mkdtemp(prefix: &str) -> Result<String, String> {
    static COUNTER: AtomicU64 = AtomicU64::new(0);
    let base = std::env::temp_dir();
    let pid = std::process::id();
    for _ in 0..128 {
        let n = COUNTER.fetch_add(1, Ordering::Relaxed);
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let candidate = base.join(format!("{prefix}{pid}-{n}-{:x}", nanos & 0xffff_ffff));
        match std::fs::create_dir(&candidate) {
            Ok(()) => return Ok(trim_trailing_sep(candidate.to_string_lossy().into_owned())),
            Err(e) if e.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(e) => return Err(format!("mkdtemp {prefix:?}: {e}")),
        }
    }
    Err(format!("mkdtemp {prefix:?}: exhausted unique attempts"))
}

pub(crate) fn acquire_lock_exclusive<'gc>(
    ctx: Ctx<'gc>,
    path: &str,
) -> Result<Option<FileLock>, String> {
    #[cfg(unix)]
    {
        use std::os::unix::io::AsRawFd;
        let file = std::fs::OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|e| format!("open lock file {path:?}: {e}"))?;
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc == 0 {
            let lock = ctx.fixture::<FileLockTable>().insert(file);
            return Ok(Some(lock));
        }
        let err = std::io::Error::last_os_error();
        if err.raw_os_error() == Some(libc::EWOULDBLOCK)
            || err.kind() == std::io::ErrorKind::WouldBlock
        {
            return Ok(None);
        }
        Err(format!("flock {path:?}: {err}"))
    }
    #[cfg(not(unix))]
    {
        let _ = (ctx, path);
        Err("lock_exclusive is only supported on Unix targets".into())
    }
}

fn path_bin<'gc>(ctx: Ctx<'gc>, a: Val<'gc>, b: Val<'gc>, op: BinOp) -> RtResult<Val<'gc>> {
    if op != BinOp::Div {
        return Err(RtErr::invalid_bin(a, op, b));
    }
    let lhs = match Path::from_value(ctx, a) {
        Ok(p) => p.0,
        Err(_) => match a.as_str() {
            Some(s) => s.as_str().to_string(),
            None => return Err(RtErr::invalid_bin(a, op, b)),
        },
    };
    let rhs = match Path::from_value(ctx, b) {
        Ok(p) => p.0,
        Err(_) => match b.as_str() {
            Some(s) => s.as_str().to_string(),
            None => return Err(RtErr::invalid_bin(a, op, b)),
        },
    };
    Ok(Path(join_path_str(&lhs, &rhs)).into_value(ctx))
}

/// Creates a `Path` from a string (`Path::new(s)` or `Path(s)`).
#[native]
fn path_new(s: &str) -> Path {
    Path(s.to_string())
}

/// Returns the canonical (`realpath`-resolved) `Path` to the directory of the
/// currently executing source file, falling back cleanly to `Path::cwd()` when
/// evaluated interactively or from a source with no backing file.
#[native]
#[effects(io)]
fn path_here() -> Path {
    std::env::current_dir()
        .map(|p| Path(trim_trailing_sep(p.to_string_lossy().into_owned())))
        .unwrap_or_else(|_| Path(".".into()))
}

/// Returns the current working directory as a `Path`.
#[native]
#[effects(io)]
fn path_cwd() -> Raisable<Path> {
    std::env::current_dir()
        .map(|p| Path(trim_trailing_sep(p.to_string_lossy().into_owned())))
        .into()
}

/// Returns the user's home directory (`$HOME` / `$USERPROFILE`), or `null` if unset.
#[native]
#[effects(io)]
fn path_home() -> Option<Path> {
    std::env::var("HOME")
        .or_else(|_| std::env::var("USERPROFILE"))
        .ok()
        .filter(|s| !s.is_empty())
        .map(|s| Path(trim_trailing_sep(s)))
}

/// Returns the OS temporary directory as a `Path`.
#[native]
#[effects(io)]
fn path_temp() -> Path {
    Path(trim_trailing_sep(
        std::env::temp_dir().to_string_lossy().into_owned(),
    ))
}

/// Creates a new unique temporary directory whose name starts with `prefix`
/// under `Path::temp()` and returns its `Path`.
#[native]
#[effects(io)]
fn path_mkdtemp(prefix: &str) -> Raisable<Path> {
    create_mkdtemp(prefix).map(Path).into()
}

/// Returns the parent directory of this path, or `null` at the root (`"/"`, `"."`, `""`).
#[native]
fn path_parent(p: Path) -> Option<Path> {
    let trimmed = trim_trailing_sep(p.0);
    if trimmed.is_empty() || trimmed == "/" || trimmed == "." {
        return None;
    }
    match StdPath::new(&trimmed).parent() {
        None => None,
        Some(par) if par.as_os_str().is_empty() => Some(Path(".".into())),
        Some(par) => Some(Path(trim_trailing_sep(
            par.to_string_lossy().into_owned(),
        ))),
    }
}

/// Returns the final path component (file or directory name), or `""` if none.
#[native]
fn path_name(p: Path) -> String {
    StdPath::new(&p.0)
        .file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Returns the final path component without its last suffix (extension), or `""` if none.
#[native]
fn path_stem(p: Path) -> String {
    StdPath::new(&p.0)
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_default()
}

/// Returns the file extension including its leading dot (e.g. `".mimas"`), or `""` if none.
#[native]
fn path_suffix(p: Path) -> String {
    StdPath::new(&p.0)
        .extension()
        .map(|s| format!(".{}", s.to_string_lossy()))
        .unwrap_or_default()
}

/// Returns a new `Path` with the final component replaced by `name`.
#[native]
fn path_with_name(p: Path, name: &str) -> Raisable<Path> {
    let inner = || -> Result<Path, String> {
        if name.is_empty()
            || name == "."
            || name == ".."
            || name.contains('/')
            || name.contains('\\')
        {
            return Err(format!("invalid path name {name:?}"));
        }
        let sp = StdPath::new(&p.0);
        if sp.file_name().is_none() {
            return Err(format!("path {:?} has no name to replace", p.0));
        }
        Ok(Path(trim_trailing_sep(
            sp.with_file_name(name).to_string_lossy().into_owned(),
        )))
    };
    inner().into()
}

/// Returns a new `Path` with its extension replaced by `suffix` (e.g. `".rs"` or `""` to remove).
#[native]
fn path_with_suffix(p: Path, suffix: &str) -> Raisable<Path> {
    let inner = || -> Result<Path, String> {
        let sp = StdPath::new(&p.0);
        if sp.file_name().is_none() {
            return Err(format!("path {:?} has no name for suffix", p.0));
        }
        let ext = if suffix.is_empty() {
            ""
        } else if let Some(rest) = suffix.strip_prefix('.') {
            if rest.is_empty() || rest.contains('/') || rest.contains('\\') {
                return Err(format!("invalid suffix {suffix:?}"));
            }
            rest
        } else {
            return Err(format!(
                "invalid suffix {suffix:?}: must start with '.' or be empty"
            ));
        };
        Ok(Path(trim_trailing_sep(
            sp.with_extension(ext).to_string_lossy().into_owned(),
        )))
    };
    inner().into()
}

/// Returns `true` if this path is absolute.
#[native]
fn path_is_absolute(p: Path) -> bool {
    StdPath::new(&p.0).is_absolute()
}

/// Returns a version of this path relative to `base` (`Path` or `str`), raising if `base`
/// is not a prefix of this path.
#[native]
fn path_relative_to<'gc>(ctx: Ctx<'gc>, p: Path, base: Val<'gc>) -> Raisable<Path> {
    let inner = || -> Result<Path, String> {
        let base_str = match Path::from_value(ctx, base) {
            Ok(bp) => bp.0,
            Err(_) => match base.as_str() {
                Some(s) => s.as_str().to_string(),
                None => return Err("relative_to expects a Path or str".into()),
            },
        };
        let rel = StdPath::new(&p.0)
            .strip_prefix(&base_str)
            .map_err(|_| format!("path {:?} is not relative to {:?}", p.0, base_str))?;
        let s = rel.to_string_lossy().into_owned();
        if s.is_empty() {
            Ok(Path(".".into()))
        } else {
            Ok(Path(trim_trailing_sep(s)))
        }
    };
    inner().into()
}

/// Returns the underlying string representation of this path.
#[native]
fn path_to_string(p: Path) -> String {
    p.0
}

/// Canonicalizes this path (`realpath`), resolving symlinks and `..` segments.
#[native]
#[effects(io)]
fn path_resolve(p: Path) -> Raisable<Path> {
    std::fs::canonicalize(&p.0)
        .map(|canon| Path(trim_trailing_sep(canon.to_string_lossy().into_owned())))
        .into()
}

/// Returns `true` if a file or directory exists at this path.
#[native]
#[effects(io)]
fn path_exists(p: Path) -> bool {
    StdPath::new(&p.0).exists()
}

/// Returns `true` if this path exists and is a regular file.
#[native]
#[effects(io)]
fn path_is_file(p: Path) -> bool {
    StdPath::new(&p.0).is_file()
}

/// Returns `true` if this path exists and is a directory.
#[native]
#[effects(io)]
fn path_is_dir(p: Path) -> bool {
    StdPath::new(&p.0).is_dir()
}

/// Reads the entire file at this path as UTF-8 text.
#[native]
#[effects(io)]
fn path_read_text(p: Path) -> Raisable<String> {
    std::fs::read_to_string(&p.0).into()
}

/// Writes UTF-8 `contents` to this path, creating or truncating the file.
#[native]
#[effects(io)]
fn path_write_text(p: Path, contents: &str) -> Raisable<()> {
    std::fs::write(&p.0, contents).into()
}

/// Appends UTF-8 `contents` to this path, creating the file if it does not exist.
#[native]
#[effects(io)]
fn path_append_text(p: Path, contents: &str) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let mut f = std::fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&p.0)
            .map_err(|e| format!("append_text {:?}: {e}", p.0))?;
        f.write_all(contents.as_bytes())
            .map_err(|e| format!("append_text {:?}: {e}", p.0))
    };
    inner().into()
}

/// Copies this file to `dest` (`Path` or `str`).
#[native]
#[effects(io)]
fn path_copy_to<'gc>(ctx: Ctx<'gc>, p: Path, dest: Val<'gc>) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let dest_str = match Path::from_value(ctx, dest) {
            Ok(dp) => dp.0,
            Err(_) => match dest.as_str() {
                Some(s) => s.as_str().to_string(),
                None => return Err("copy_to expects a Path or str".into()),
            },
        };
        std::fs::copy(&p.0, &dest_str)
            .map(|_| ())
            .map_err(|e| format!("copy_to {:?} -> {:?}: {e}", p.0, dest_str))
    };
    inner().into()
}

/// Returns this path's modification time in Unix epoch milliseconds.
#[native]
#[effects(io)]
fn path_mtime_ms(p: Path) -> Raisable<i64> {
    let inner = || -> Result<i64, String> {
        let meta = std::fs::metadata(&p.0).map_err(|e| format!("mtime_ms {:?}: {e}", p.0))?;
        let modified = meta
            .modified()
            .map_err(|e| format!("mtime_ms {:?}: {e}", p.0))?;
        let dur = modified
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap_or_default();
        Ok(dur.as_millis() as i64)
    };
    inner().into()
}

/// Returns this file's size in bytes.
#[native]
#[effects(io)]
fn path_size(p: Path) -> Raisable<i64> {
    std::fs::metadata(&p.0)
        .map(|m| m.len() as i64)
        .map_err(|e| format!("size {:?}: {e}", p.0))
        .into()
}

/// Reads arbitrary binary file bytes at this path and returns standard RFC 4648 base64.
#[native]
#[effects(io)]
fn path_read_base64(p: Path) -> Raisable<String> {
    std::fs::read(&p.0)
        .map(|bytes| encode_base64_bytes(&bytes))
        .map_err(|e| format!("read_base64 {:?}: {e}", p.0))
        .into()
}

/// Computes the lowercase-hex SHA-256 digest of the raw bytes of this file.
#[native]
#[effects(io)]
fn path_sha256(p: Path) -> Raisable<String> {
    std::fs::read(&p.0)
        .map(|bytes| sha256_bytes_hex(&bytes))
        .map_err(|e| format!("sha256 {:?}: {e}", p.0))
        .into()
}

/// Creates this directory and any missing parent directories (`mkdir -p`).
#[native]
#[effects(io)]
fn path_mkdir(p: Path) -> Raisable<()> {
    std::fs::create_dir_all(&p.0).into()
}

/// Removes a file, symlink, or directory tree at this path.
#[native]
#[effects(io)]
fn path_remove(p: Path) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let meta = std::fs::symlink_metadata(&p.0).map_err(|e| format!("remove {:?}: {e}", p.0))?;
        if meta.is_dir() {
            std::fs::remove_dir_all(&p.0).map_err(|e| format!("remove {:?}: {e}", p.0))
        } else {
            std::fs::remove_file(&p.0).map_err(|e| format!("remove {:?}: {e}", p.0))
        }
    };
    inner().into()
}

/// Lists direct child entries of this directory as `[Path]`.
#[native]
#[effects(io)]
fn path_list_dir(p: Path) -> Raisable<Vec<Path>> {
    let inner = || -> Result<Vec<Path>, String> {
        let rd = std::fs::read_dir(&p.0).map_err(|e| format!("list_dir {:?}: {e}", p.0))?;
        let mut out = Vec::new();
        for entry in rd {
            let entry = entry.map_err(|e| format!("list_dir {:?}: {e}", p.0))?;
            out.push(Path(trim_trailing_sep(
                entry.path().to_string_lossy().into_owned(),
            )));
        }
        Ok(out)
    };
    inner().into()
}

/// Acquires a non-blocking exclusive advisory lock (`flock(2)`) on this file path.
/// Returns a [`FileLock`] on success, or raises `"busy: ..."` if another process holds the lock
/// (or an I/O error if the file cannot be opened).
#[native]
#[effects(io)]
fn path_lock_exclusive<'gc>(ctx: Ctx<'gc>, p: Path) -> Raisable<FileLock> {
    match acquire_lock_exclusive(ctx, &p.0) {
        Ok(Some(lock)) => Raisable::Ok(lock),
        Ok(None) => Raisable::Raised(format!("busy: lock already held on {:?}", p.0)),
        Err(e) => Raisable::Raised(e),
    }
}

/// Non-blocking exclusive lock (`flock(2)`) returning `FileLock` on success or `null` if busy.
#[native]
#[effects(io)]
fn path_try_lock_exclusive<'gc>(ctx: Ctx<'gc>, p: Path) -> Option<FileLock> {
    acquire_lock_exclusive(ctx, &p.0).ok().flatten()
}

/// Releases the OS file lock immediately.
#[native]
#[effects(io)]
fn lock_unlock<'gc>(ctx: Ctx<'gc>, lock: FileLock) {
    ctx.fixture::<FileLockTable>().remove(lock.id);
}
