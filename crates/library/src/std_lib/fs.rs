use camino::Utf8PathBuf;
use itertools::Itertools;
use macros::native;
use sha2::{Digest, Sha256};
use vm::{Bytes, Ctx, api::Api, conversion::Raisable};

use super::path::{FileLock, LockMode, acquire_lock, acquire_lock_exclusive, create_mkdtemp, try_lock_result};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::fs");
    m.add(read);
    m.add(write);
    m.add(write_base64);
    m.add(read_bytes);
    m.add(write_bytes);
    m.add(append_bytes);
    m.add(read_range);
    m.add(size);
    m.add(list_dir);
    m.add(walk);
    m.add(remove);
    m.add(rename);
    m.add(remove_dir);
    m.add(make_dir);
    m.add(cwd);
    m.add(exists);
    m.add(is_dir);
    m.add(is_file);
    m.add(realpath);
    m.add(mkdtemp);
    m.add(lock_exclusive);
    m.add(try_lock_exclusive);
    m.add(try_lock_shared);
    m.add(sha256);
    m.add(sha256_manifest);
    m.glyph("read", "📂");
    m.glyph("write", "💾");
    m.glyph("list_dir", "🗂️");
    m.glyph("remove", "🚮");
    m.glyph("lock_exclusive", "🔒");
}

/// Returns the contents of the file at `path` as a string. Raises if the file can't be read, such
/// as when it doesn't exist or isn't valid UTF-8.
///
/// ```lina
/// use std::fs;
///
/// let notes = fs::read("notes.txt")!;
/// let config = fs::read("config.txt") absolve |err| "";
/// ```
#[native]
#[effects(io)]
fn read<'gc>(path: &str) -> Raisable<String> {
    std::fs::read_to_string(path).into()
}

// todo, we're returning a bool because Raisable<()> yields Raisable<Null> and an unwrap on it will
// panic!
/// Writes `contents` to the file at `path`, replacing anything the file held before, and returns
/// `true`. The file is created if it doesn't exist, but the directory it goes in has to exist
/// already (see [`make_dir`](#make_dir)). Raises if the file can't be written.
///
/// ```lina
/// use std::fs;
///
/// fs::write("scores.txt", "ada 3\nbob 5\n")!;
/// ```
#[native]
#[effects(io)]
// r[impl lina.fs.unit-result]
fn write<'gc>(path: &str, contents: &str) -> Raisable<()> {
    std::fs::write(path, contents).into()
}

/// Returns the contents of the file at `path` as [`Bytes`](std::bytes), every byte as it is on
/// disk. Use this for binary files (images, video, Parquet, archives), where [`read`](#read)
/// would refuse bytes that are not UTF-8. Raises if the file can't be read.
///
/// ```lina
/// use std::fs;
///
/// let png = fs::read_bytes("shot.png")!;
/// let is_png = png.slice(1, 4).to_utf8()! == "PNG";
/// ```
#[native]
#[effects(io)]
fn read_bytes<'gc>(ctx: Ctx<'gc>, path: &str) -> Raisable<Bytes<'gc>> {
    std::fs::read(path)
        .map(|v| ctx.new_bytes(v))
        .map_err(|e| format!("fs::read_bytes {path:?}: {e}"))
        .into()
}

/// Writes the bytes of `data` to the file at `path`, replacing anything the file held before.
/// The directory has to exist already. Raises if the file can't be written.
///
/// ```lina
/// use std::fs;
/// use std::bytes;
///
/// fs::write_bytes("frame.bin", bytes::from_list([0xFF, 0xD8, 0xFF, 0xD9])!)!;
/// ```
#[native]
#[effects(io)]
fn write_bytes<'gc>(path: &str, data: Bytes<'gc>) -> Raisable<()> {
    std::fs::write(path, data.as_slice())
        .map_err(|e| format!("fs::write_bytes {path:?}: {e}"))
        .into()
}

/// Appends the bytes of `data` to the end of the file at `path`, creating the file if it doesn't
/// exist. Raises if the file can't be written.
#[native]
#[effects(io)]
fn append_bytes<'gc>(path: &str, data: Bytes<'gc>) -> Raisable<()> {
    use std::io::Write as _;
    std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
        .and_then(|mut f| f.write_all(data.as_slice()))
        .map_err(|e| format!("fs::append_bytes {path:?}: {e}"))
        .into()
}

/// Returns up to `len` bytes of the file at `path`, starting at byte `offset`, without reading
/// the rest of the file: a Parquet footer or one column chunk out of a large file. A range that
/// runs past the end gives the bytes up to the end (an offset at or past the end gives none).
/// Raises on a negative `offset` or `len`, or if the file can't be read.
///
/// ```lina
/// use std::fs;
///
/// let n = fs::size("data.parquet")!;
/// let tail = fs::read_range("data.parquet", n - 8, 8)!;
/// let footer_len = tail.read_u32_le(0)!;
/// ```
#[native]
#[effects(io)]
fn read_range<'gc>(ctx: Ctx<'gc>, path: &str, offset: i64, len: i64) -> Raisable<Bytes<'gc>> {
    let inner = || -> Result<Bytes<'gc>, String> {
        use std::io::{Read as _, Seek as _, SeekFrom};
        if offset < 0 || len < 0 {
            return Err(format!(
                "fs::read_range {path:?}: offset {offset} and len {len} must not be negative"
            ));
        }
        let mut f = std::fs::File::open(path).map_err(|e| format!("fs::read_range {path:?}: {e}"))?;
        f.seek(SeekFrom::Start(offset as u64))
            .map_err(|e| format!("fs::read_range {path:?}: seek {offset}: {e}"))?;
        let mut buf = Vec::with_capacity((len as usize).min(64 << 20));
        f.take(len as u64)
            .read_to_end(&mut buf)
            .map_err(|e| format!("fs::read_range {path:?}: {e}"))?;
        Ok(ctx.new_bytes(buf))
    };
    inner().into()
}

/// Returns the size in bytes of the file at `path`. Raises if there is no such file.
#[native]
#[effects(io)]
fn size<'gc>(path: &str) -> Raisable<i64> {
    std::fs::metadata(path)
        .map(|m| m.len() as i64)
        .map_err(|e| format!("fs::size {path:?}: {e}"))
        .into()
}

/// Decodes the base64 text `b64` and writes the bytes to the file at `path`, replacing anything the
/// file held before. For binary payloads that arrive as base64, such as a CDP screenshot. Raises
/// on malformed base64 or if the file can't be written.
///
/// ```lina
/// use std::fs;
///
/// fs::write_base64("shot.png", png_b64)!;
/// ```
#[native]
#[effects(io)]
fn write_base64<'gc>(path: &str, b64: &str) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let bytes = super::crypto::decode_base64_bytes(b64)?;
        std::fs::write(path, bytes).map_err(|e| format!("fs::write_base64 {path:?}: {e}"))
    };
    inner().into()
}

/// Deletes the file at `path` and returns `true`. Raises if it can't, including when `path` is a
/// directory ([`remove_dir`](#remove_dir) deletes those).
///
/// ```lina
/// use std::fs;
///
/// fs::remove("scores.txt")!;
/// ```
#[native]
#[effects(io)]
fn remove<'gc>(path: &str) -> Raisable<()> {
    std::fs::remove_file(path).into()
}

/// Moves the file or directory at `from` to `to` in one step, and replaces a file at `to`. On
/// one filesystem a reader sees the old `to` or the new one, never a part of it, so a file written
/// to a temporary name and renamed into place is never read half written. Raises if it can't,
/// such as when `from` doesn't exist or `to` is on another filesystem.
///
/// ```lina
/// use std::fs;
///
/// fs::write("scores.txt.tmp", "1,234")!;
/// fs::rename("scores.txt.tmp", "scores.txt")!;
/// ```
#[native]
#[effects(io)]
fn rename<'gc>(from: &str, to: &str) -> Raisable<()> {
    std::fs::rename(from, to)
        .map_err(|e| format!("rename {from:?} to {to:?}: {e}"))
        .into()
}

/// Deletes the directory at `path` and everything inside it, then returns `true`. Raises if it
/// can't, such as when the directory doesn't exist.
///
/// ```lina
/// use std::fs;
///
/// fs::remove_dir("saves")!;
/// ```
#[native]
#[effects(io)]
fn remove_dir<'gc>(path: &str) -> Raisable<()> {
    std::fs::remove_dir_all(path).into()
}

/// Creates a directory at `path`, along with any parent directories that are missing, and returns
/// `true`. A directory that already exists is left as it is. Raises if the directory can't be
/// created.
///
/// ```lina
/// use std::fs;
///
/// fs::make_dir("saves/slot1")!;
/// fs::write("saves/slot1/state.txt", "level 3")!;
/// ```
#[native]
#[effects(io)]
fn make_dir<'gc>(path: &str) -> Raisable<()> {
    std::fs::create_dir_all(path).into()
}

/// Returns the paths of the files and directories directly inside the directory at `path`. Each
/// path starts with `path` itself, and their order depends on the operating system. Raises if the
/// directory can't be read.
///
/// ```lina
/// use std::fs;
///
/// for entry in fs::list_dir("saves")! {
///     print(entry); // saves/slot1, saves/slot2, ...
/// }
/// ```
///
/// [`walk`](#walk) goes into subdirectories as well.
#[native]
#[effects(io)]
fn list_dir<'gc>(_ctx: Ctx<'gc>, path: &str) -> Raisable<Vec<String>> {
    let read_dir = match Utf8PathBuf::from(path).read_dir_utf8() {
        Ok(it) => it,
        Err(e) => return Raisable::Raised(e.to_string()),
    };
    read_dir
        .map_ok(|v| join_slash(path, v.file_name()))
        .collect::<Result<Vec<_>, _>>()
        .into()
}

/// `dir` and `rel` joined with `/`, on every platform. Windows accepts `/`,
/// and a caller that splits a listed path on `/` then works there too
/// (Rust's own join puts `\` after a `/`-style `dir`).
fn join_slash(dir: &str, rel: &str) -> String {
    let head = dir.trim_end_matches(['/', '\\']);
    if head.is_empty() && dir.starts_with(['/', '\\']) {
        format!("/{rel}")
    } else {
        format!("{head}/{rel}")
    }
}

/// Returns the path of every file and directory under `path` at any depth, starting with `path`
/// itself. A directory's contents come right after it, and their order within the directory
/// depends on the operating system. Raises if anything under `path` can't be read.
///
/// ```lina
/// use std::fs;
///
/// for path in fs::walk("assets")! {
///     if path.ends_with(".png") {
///         print(path);
///     }
/// }
/// ```
// todo, i want a walk_files version of this
#[native]
#[effects(io)]
fn walk<'gc>(_ctx: Ctx<'gc>, path: &str) -> Raisable<Vec<String>> {
    walkdir::WalkDir::new(path)
        .into_iter()
        .filter_map_ok(|v| {
            let rel = v.path().strip_prefix(path).ok()?;
            let parts = rel
                .components()
                .map(|c| c.as_os_str().to_str())
                .collect::<Option<Vec<_>>>()?;
            if parts.is_empty() {
                Some(path.to_string())
            } else {
                Some(join_slash(path, &parts.join("/")))
            }
        })
        .collect::<Result<Vec<String>, _>>()
        .into()
}

/// Returns the absolute path of the current working directory. Raises if it can't be read, such
/// as when the directory has been deleted.
///
/// Relative paths given to `std::fs` start from this directory, which is where the program was
/// launched from. That isn't necessarily where the script is: `std::sys::file()` gives the
/// script's own path.
///
/// ```lina
/// use std::fs;
///
/// print(fs::cwd()!); // /home/ada/projects/game
/// ```
#[native]
#[effects(io)]
fn cwd<'gc>() -> Raisable<String> {
    std::env::current_dir()
        .map(|v| v.display().to_string())
        .into()
}

/// Returns `true` if a file or directory exists at `path`.
#[native]
#[effects(io)]
fn exists<'gc>(path: &str) -> bool {
    std::path::Path::new(path).exists()
}

/// Returns `true` if `path` exists and is a directory.
#[native]
#[effects(io)]
fn is_dir<'gc>(path: &str) -> bool {
    std::path::Path::new(path).is_dir()
}

/// Returns `true` if `path` exists and is a regular file.
#[native]
#[effects(io)]
fn is_file<'gc>(path: &str) -> bool {
    std::path::Path::new(path).is_file()
}

/// Resolves symlinks and relative segments in `path`, returning its canonical path.
/// On Windows the path has `/` separators and no `\\?\` prefix (`D:/work/x`), the
/// same form `list_dir` gives.
#[native]
#[effects(io)]
fn realpath<'gc>(path: &str) -> Raisable<String> {
    std::fs::canonicalize(path)
        .map(|p| plain_path(p.to_string_lossy().into_owned()))
        .into()
}

/// A canonical path in the form a script can compare and split on `/`. On
/// Windows, `canonicalize` gives the verbatim form (`\\?\D:\x`, `\\?\UNC\h\s`).
fn plain_path(p: String) -> String {
    if cfg!(windows) {
        let p = if let Some(rest) = p.strip_prefix(r"\\?\UNC\") {
            format!(r"\\{rest}")
        } else if let Some(rest) = p.strip_prefix(r"\\?\") {
            rest.to_string()
        } else {
            p
        };
        p.replace('\\', "/")
    } else {
        p
    }
}

/// Creates a unique temporary directory under the OS temp dir starting with `prefix`.
#[native]
#[effects(io)]
fn mkdtemp<'gc>(prefix: &str) -> Raisable<String> {
    create_mkdtemp(prefix).into()
}

/// Acquires a non-blocking exclusive advisory lock on `path` (`flock(2)` on Unix, `LockFileEx`
/// on Windows).
/// Returns `FileLock` on success, or raises `"busy: ..."` if currently held by another process.
#[native]
#[effects(io)]
fn lock_exclusive<'gc>(ctx: Ctx<'gc>, path: &str) -> Raisable<FileLock> {
    match acquire_lock_exclusive(ctx, path) {
        Ok(Some(lock)) => Raisable::Ok(lock),
        Ok(None) => Raisable::Raised(format!("busy: lock already held on {path:?}")),
        Err(e) => Raisable::Raised(e),
    }
}

/// Non-blocking exclusive advisory lock on `path` (`flock(2)` on Unix, `LockFileEx` on
/// Windows). Returns the `FileLock`, `null` when another holder has the lock, or raises when the
/// lock cannot be taken at all: the file cannot be opened, or the platform has no file locks.
#[native]
#[effects(io)]
fn try_lock_exclusive<'gc>(ctx: Ctx<'gc>, path: &str) -> Raisable<Option<FileLock>> {
    try_lock_result(acquire_lock(ctx, path, LockMode::Exclusive))
}

/// Non-blocking shared advisory lock on `path`. Many shared holders can have it at once; an
/// exclusive holder excludes them all. Returns the `FileLock`, `null` while an exclusive holder
/// has the lock, or raises when the lock cannot be taken at all.
#[native]
#[effects(io)]
fn try_lock_shared<'gc>(ctx: Ctx<'gc>, path: &str) -> Raisable<Option<FileLock>> {
    try_lock_result(acquire_lock(ctx, path, LockMode::Shared))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0xf) as usize] as char);
    }
    out
}

/// Pure lowercase-hex SHA-256 of UTF-8 `text`.
#[native]
fn sha256<'gc>(text: &str) -> String {
    let mut h = Sha256::new();
    h.update(text.as_bytes());
    hex_lower(&h.finalize())
}

/// Content-addressed SHA-256 over a manifest of `(label, path)` pairs sorted
/// lexicographically by `label`: for each entry feeds `label + "\0" + raw_bytes + "\0"`.
/// Matches `host/web/scripts/wasm-stamp.mjs` bit-for-bit.
#[native]
#[effects(io)]
fn sha256_manifest<'gc>(labels: Vec<&str>, paths: Vec<&str>) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        if labels.len() != paths.len() {
            return Err(format!(
                "sha256_manifest: labels length {} != paths length {}",
                labels.len(),
                paths.len()
            ));
        }
        let mut entries: Vec<(&str, &str)> = labels.into_iter().zip(paths).collect();
        entries.sort_by(|a, b| a.0.cmp(b.0));
        let mut h = Sha256::new();
        for (label, path) in entries {
            let bytes = std::fs::read(path).map_err(|e| format!("read {path}: {e}"))?;
            h.update(label.as_bytes());
            h.update([0u8]);
            h.update(&bytes);
            h.update([0u8]);
        }
        Ok(hex_lower(&h.finalize()))
    };
    inner().into()
}
