//! Flat `std::Path` (Python `pathlib`-style) and RAII `FileLock` (`flock(2)` on Unix,
//! `LockFileEx` on Windows).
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

use macros::{LinaStruct, native};
use vm::conversion::{LinaType, Raisable};
use vm::{BinOp, Ctx, RtErr, RtResult, Val, api::Api};

use super::crypto::{encode_base64_bytes, sha256_bytes_hex};

/// A filesystem path value (`std::Path`).
///
/// Construct with `Path("/tmp")`, `Path::here()`, `Path::cwd()`, `Path::home()`,
/// `Path::temp()`, or `Path::mkdtemp("prefix-")`, and join segments with `/`.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct Path(pub String);

/// An advisory OS file lock (`flock(2)` on Unix, `LockFileEx` on Windows), exclusive or shared.
///
/// Held open by the VM until `.unlock()` is called or the process exits
/// (including `SIGKILL`), so a crashed process can never leave a stale lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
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
    api.add_assoc_of::<Path, _, _>("glob", path_glob_static);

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
    api.add_method_named("glob", path_glob);
    api.add_method_named("lines", path_lines);
    api.add_method_named("grep", path_grep);
    api.add_method_named("sed", path_sed);
    api.add_method_named("sed_first", path_sed_first);
    api.add_method_named("lock_exclusive", path_lock_exclusive);
    api.add_method_named("try_lock_exclusive", path_try_lock_exclusive);
    api.add_method_named("try_lock_shared", path_try_lock_shared);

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

/// The mode of an advisory file lock.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LockMode {
    /// One holder; it excludes every other holder.
    Exclusive,
    /// Many holders at once; they exclude an exclusive holder.
    Shared,
}

/// Takes an advisory lock on `path` without waiting. `Ok(Some)` holds the lock, `Ok(None)`
/// means another holder has it, and `Err` is every other failure, with the reason.
///
/// The lock is `flock(2)` on Unix and `LockFileEx` on Windows (`std::fs::File::try_lock`). A
/// platform with no file locks returns `Err`: it never looks like a busy lock, so a caller that
/// waits for a free lock cannot wait forever.
pub(crate) fn acquire_lock<'gc>(
    ctx: Ctx<'gc>,
    path: &str,
    mode: LockMode,
) -> Result<Option<FileLock>, String> {
    let file = std::fs::OpenOptions::new()
        .read(true)
        .write(true)
        .create(true)
        .truncate(false)
        .open(path)
        .map_err(|e| format!("open lock file {path:?}: {e}"))?;
    let taken = match mode {
        LockMode::Exclusive => file.try_lock(),
        LockMode::Shared => file.try_lock_shared(),
    };
    match taken {
        Ok(()) => Ok(Some(ctx.fixture::<FileLockTable>().insert(file))),
        Err(std::fs::TryLockError::WouldBlock) => Ok(None),
        Err(std::fs::TryLockError::Error(e)) if e.kind() == std::io::ErrorKind::Unsupported => {
            Err(format!(
                "lock {path:?}: file locks are not supported on {}: {e}",
                std::env::consts::OS
            ))
        }
        Err(std::fs::TryLockError::Error(e)) => Err(format!("lock {path:?}: {e}")),
    }
}

/// [`acquire_lock`] in exclusive mode.
pub(crate) fn acquire_lock_exclusive<'gc>(
    ctx: Ctx<'gc>,
    path: &str,
) -> Result<Option<FileLock>, String> {
    acquire_lock(ctx, path, LockMode::Exclusive)
}

/// The `try_lock_*` result: the lock, `null` when another holder has it, or a raised error.
pub(crate) fn try_lock_result(taken: Result<Option<FileLock>, String>) -> Raisable<Option<FileLock>> {
    match taken {
        Ok(lock) => Raisable::Ok(lock),
        Err(e) => Raisable::Raised(e),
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

/// Finds all paths matching a glob `pattern` (supporting `*`, `?`, `[abc]`, `**`, and `{a,b}`)
/// relative to the current working directory (or from `/` when `pattern` is absolute),
/// returned in sorted order.
#[native]
#[effects(io)]
fn path_glob_static(pattern: &str) -> Raisable<Vec<Path>> {
    run_glob(None, pattern).into()
}

/// Finds all paths under this directory matching a glob `pattern` (supporting `*`, `?`, `[abc]`,
/// `**`, and `{a,b}`), returned in sorted order.
#[native]
#[effects(io)]
fn path_glob(p: Path, pattern: &str) -> Raisable<Vec<Path>> {
    run_glob(Some(StdPath::new(&p.0)), pattern).into()
}

/// Reads this file as UTF-8 text and splits it into lines (without trailing `\n` / `\r\n`).
#[native]
#[effects(io)]
fn path_lines(p: Path) -> Raisable<Vec<String>> {
    std::fs::read_to_string(&p.0)
        .map(|s| s.lines().map(str::to_string).collect())
        .map_err(|e| format!("lines {:?}: {e}", p.0))
        .into()
}

/// Reads this file as UTF-8 text and returns all lines matching regular expression `pattern`.
#[native]
#[effects(io)]
fn path_grep(p: Path, pattern: &str) -> Raisable<Vec<String>> {
    let inner = || -> Result<Vec<String>, String> {
        let re = regex::Regex::new(pattern).map_err(|e| e.to_string())?;
        let text = std::fs::read_to_string(&p.0).map_err(|e| format!("grep {:?}: {e}", p.0))?;
        Ok(text
            .lines()
            .filter(|line| re.is_match(line))
            .map(str::to_string)
            .collect())
    };
    inner().into()
}

/// Reads this file as UTF-8 text and replaces every match of regular expression `pattern`
/// with `replacement` (supports `$1`, `$2`, `${name}` capture groups). Does not modify the file.
#[native]
#[effects(io)]
fn path_sed(p: Path, pattern: &str, replacement: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let re = regex::Regex::new(pattern).map_err(|e| e.to_string())?;
        let text = std::fs::read_to_string(&p.0).map_err(|e| format!("sed {:?}: {e}", p.0))?;
        Ok(re.replace_all(&text, replacement).into_owned())
    };
    inner().into()
}

/// Reads this file as UTF-8 text and replaces the first match of regular expression `pattern`
/// with `replacement` (supports `$1`, `$2`, `${name}` capture groups). Does not modify the file.
#[native]
#[effects(io)]
fn path_sed_first(p: Path, pattern: &str, replacement: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let re = regex::Regex::new(pattern).map_err(|e| e.to_string())?;
        let text =
            std::fs::read_to_string(&p.0).map_err(|e| format!("sed_first {:?}: {e}", p.0))?;
        Ok(re.replace(&text, replacement).into_owned())
    };
    inner().into()
}

const MAX_BRACE_EXPANSIONS: usize = 1024;

fn expand_braces(pattern: &str) -> Result<Vec<String>, String> {
    let bytes = pattern.as_bytes();
    let mut in_class = false;
    let mut open = None;
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'[' if !in_class => in_class = true,
            b']' if in_class => in_class = false,
            b'{' if !in_class => {
                open = Some(i);
                break;
            }
            _ => {}
        }
        i += 1;
    }
    let Some(start) = open else {
        return Ok(vec![pattern.to_string()]);
    };

    let mut depth = 0usize;
    let mut alts = Vec::new();
    let mut seg_start = start + 1;
    let mut close = None;
    in_class = false;
    let mut j = start;
    while j < bytes.len() {
        match bytes[j] {
            b'[' if !in_class => in_class = true,
            b']' if in_class => in_class = false,
            b'{' if !in_class => depth += 1,
            b'}' if !in_class => {
                depth -= 1;
                if depth == 0 {
                    alts.push(&pattern[seg_start..j]);
                    close = Some(j);
                    break;
                }
            }
            b',' if !in_class && depth == 1 => {
                alts.push(&pattern[seg_start..j]);
                seg_start = j + 1;
            }
            _ => {}
        }
        j += 1;
    }
    let Some(end) = close else {
        return Err(format!("unclosed '{{' in glob pattern {pattern:?}"));
    };

    let prefix = &pattern[..start];
    let suffix = &pattern[end + 1..];
    let mut out = Vec::new();
    for alt in alts {
        let candidate = format!("{prefix}{alt}{suffix}");
        let expanded = expand_braces(&candidate)?;
        if out.len().saturating_add(expanded.len()) > MAX_BRACE_EXPANSIONS {
            return Err(format!(
                "glob brace expansion exceeded {MAX_BRACE_EXPANSIONS} patterns"
            ));
        }
        out.extend(expanded);
    }
    Ok(out)
}

#[derive(Clone, Debug)]
enum GlobToken {
    Star,
    AnyChar,
    Lit(char),
    Class { negated: bool, ranges: Vec<(char, char)> },
}

fn parse_glob_segment(seg: &str) -> Result<Vec<GlobToken>, String> {
    let chars: Vec<char> = seg.chars().collect();
    let mut tokens = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '*' => {
                if !matches!(tokens.last(), Some(GlobToken::Star)) {
                    tokens.push(GlobToken::Star);
                }
                i += 1;
            }
            '?' => {
                tokens.push(GlobToken::AnyChar);
                i += 1;
            }
            '[' => {
                i += 1;
                let negated = if i < chars.len() && (chars[i] == '!' || chars[i] == '^') {
                    i += 1;
                    true
                } else {
                    false
                };
                let mut ranges = Vec::new();
                let mut closed = false;
                let first_pos = i;
                while i < chars.len() {
                    if chars[i] == ']' && i > first_pos {
                        closed = true;
                        i += 1;
                        break;
                    }
                    let lo = chars[i];
                    if i + 2 < chars.len() && chars[i + 1] == '-' && chars[i + 2] != ']' {
                        let hi = chars[i + 2];
                        ranges.push((lo, hi));
                        i += 3;
                    } else {
                        ranges.push((lo, lo));
                        i += 1;
                    }
                }
                if !closed {
                    return Err(format!("unclosed '[' in glob pattern {seg:?}"));
                }
                tokens.push(GlobToken::Class { negated, ranges });
            }
            c => {
                tokens.push(GlobToken::Lit(c));
                i += 1;
            }
        }
    }
    Ok(tokens)
}

fn match_segment_tokens(tokens: &[GlobToken], text: &str) -> bool {
    let chars: Vec<char> = text.chars().collect();
    let (mut ti, mut ci) = (0usize, 0usize);
    let mut star_ti: Option<usize> = None;
    let mut star_ci = 0usize;

    while ci < chars.len() {
        if ti < tokens.len() {
            match &tokens[ti] {
                GlobToken::Star => {
                    star_ti = Some(ti);
                    star_ci = ci;
                    ti += 1;
                    continue;
                }
                GlobToken::AnyChar => {
                    ti += 1;
                    ci += 1;
                    continue;
                }
                GlobToken::Lit(expected) if *expected == chars[ci] => {
                    ti += 1;
                    ci += 1;
                    continue;
                }
                GlobToken::Class { negated, ranges } => {
                    let ch = chars[ci];
                    let in_set = ranges.iter().any(|&(lo, hi)| ch >= lo && ch <= hi);
                    if in_set != *negated {
                        ti += 1;
                        ci += 1;
                        continue;
                    }
                }
                GlobToken::Lit(_) => {}
            }
        }
        if let Some(st) = star_ti {
            star_ci += 1;
            ci = star_ci;
            ti = st + 1;
        } else {
            return false;
        }
    }
    while ti < tokens.len() && matches!(tokens[ti], GlobToken::Star) {
        ti += 1;
    }
    ti == tokens.len()
}

enum CompiledSeg {
    DoubleStar,
    Pattern(Vec<GlobToken>),
}

fn match_compiled_segments(pat: &[CompiledSeg], segs: &[&str]) -> bool {
    let m = pat.len();
    let n = segs.len();
    // DP table: dp[j] = whether pat[i..] matches segs[j..]
    let mut next = vec![false; n + 1];
    next[n] = true;
    for i in (0..m).rev() {
        let mut cur = vec![false; n + 1];
        match &pat[i] {
            CompiledSeg::DoubleStar => {
                // `**` matches 0 segments (next[j]) or >=1 segments (cur[j + 1])
                cur[n] = next[n];
                for j in (0..n).rev() {
                    cur[j] = next[j] || cur[j + 1];
                }
            }
            CompiledSeg::Pattern(tokens) => {
                for j in (0..n).rev() {
                    if next[j + 1] && match_segment_tokens(tokens, segs[j]) {
                        cur[j] = true;
                    }
                }
            }
        }
        next = cur;
    }
    next[0]
}

fn has_glob_meta(seg: &str) -> bool {
    seg == "**" || seg.contains('*') || seg.contains('?') || seg.contains('[')
}

fn run_glob(base: Option<&StdPath>, pattern: &str) -> Result<Vec<Path>, String> {
    if pattern.is_empty() {
        return Ok(Vec::new());
    }
    let expanded = expand_braces(pattern)?;
    let mut results = Vec::new();
    for pat in expanded {
        run_single_glob(base, &pat, &mut results)?;
    }
    results.sort();
    results.dedup();
    Ok(results.into_iter().map(Path).collect())
}

fn run_single_glob(
    base: Option<&StdPath>,
    pattern: &str,
    out: &mut Vec<String>,
) -> Result<(), String> {
    if pattern.is_empty() {
        return Ok(());
    }
    let dirs_only = pattern.ends_with('/') && pattern != "/";
    let is_abs = pattern.starts_with('/');
    let root_base = if is_abs {
        PathBuf::from("/")
    } else if let Some(b) = base {
        b.to_path_buf()
    } else {
        PathBuf::new()
    };

    let raw_segs: Vec<&str> = pattern
        .trim_start_matches('/')
        .split('/')
        .filter(|s| !s.is_empty() && *s != ".")
        .collect();

    let mut literal_count = 0usize;
    while literal_count < raw_segs.len() && !has_glob_meta(raw_segs[literal_count]) {
        literal_count += 1;
    }

    let mut compiled = Vec::with_capacity(raw_segs.len() - literal_count);
    let mut has_double_star = false;
    for &seg in &raw_segs[literal_count..] {
        if seg == "**" {
            has_double_star = true;
            if !matches!(compiled.last(), Some(CompiledSeg::DoubleStar)) {
                compiled.push(CompiledSeg::DoubleStar);
            }
        } else {
            compiled.push(CompiledSeg::Pattern(parse_glob_segment(seg)?));
        }
    }

    let mut walk_root = root_base;
    for &seg in &raw_segs[..literal_count] {
        walk_root.push(seg);
    }
    let walk_fs_root = if walk_root.as_os_str().is_empty() {
        PathBuf::from(".")
    } else {
        walk_root.clone()
    };

    if compiled.is_empty() {
        if walk_fs_root.exists() && (!dirs_only || walk_fs_root.is_dir()) {
            let rendered = if walk_root.as_os_str().is_empty() {
                ".".to_string()
            } else {
                trim_trailing_sep(walk_root.to_string_lossy().into_owned())
            };
            out.push(rendered);
        }
        return Ok(());
    }

    if !walk_fs_root.is_dir() {
        return Ok(());
    }

    let mut walker = walkdir::WalkDir::new(&walk_fs_root).min_depth(1);
    if !has_double_star {
        walker = walker.max_depth(compiled.len());
    }

    for entry in walker.into_iter().filter_map(Result::ok) {
        if dirs_only && !entry.file_type().is_dir() {
            continue;
        }
        let Ok(rel) = entry.path().strip_prefix(&walk_fs_root) else {
            continue;
        };
        let mut segs: Vec<String> = Vec::new();
        for comp in rel.components() {
            segs.push(comp.as_os_str().to_string_lossy().into_owned());
        }
        let seg_refs: Vec<&str> = segs.iter().map(String::as_str).collect();
        if match_compiled_segments(&compiled, &seg_refs) {
            let rendered = if walk_root.as_os_str().is_empty() {
                trim_trailing_sep(rel.to_string_lossy().into_owned())
            } else {
                trim_trailing_sep(walk_root.join(rel).to_string_lossy().into_owned())
            };
            out.push(rendered);
        }
    }

    Ok(())
}

/// Acquires a non-blocking exclusive advisory lock on this file path.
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

/// Non-blocking exclusive lock on this file path. Returns the `FileLock`, `null` when another
/// holder has the lock, or raises when the lock cannot be taken at all (the file cannot be
/// opened, or the platform has no file locks).
#[native]
#[effects(io)]
fn path_try_lock_exclusive<'gc>(ctx: Ctx<'gc>, p: Path) -> Raisable<Option<FileLock>> {
    try_lock_result(acquire_lock(ctx, &p.0, LockMode::Exclusive))
}

/// Non-blocking shared lock on this file path. Many shared holders can have it at once; an
/// exclusive holder excludes them all. Returns the `FileLock`, `null` while an exclusive holder
/// has the lock, or raises when the lock cannot be taken at all.
#[native]
#[effects(io)]
fn path_try_lock_shared<'gc>(ctx: Ctx<'gc>, p: Path) -> Raisable<Option<FileLock>> {
    try_lock_result(acquire_lock(ctx, &p.0, LockMode::Shared))
}

/// Releases the OS file lock immediately.
#[native]
#[effects(io)]
fn lock_unlock<'gc>(ctx: Ctx<'gc>, lock: FileLock) {
    ctx.fixture::<FileLockTable>().remove(lock.id);
}
