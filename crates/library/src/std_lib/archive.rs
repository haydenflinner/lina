//! `std::archive` — ZIP, gzip and Zstandard over [`Bytes`](std::bytes).
//!
//! Anki `.apkg` packages, compressed SQLite snapshots, `.gz` logs and zip
//! bundles open in pure Lina. Every payload is `Bytes`, so binary entries
//! round-trip without loss.

use std::collections::HashMap;
use std::io::{Read, Write};

use macros::native;
use vm::conversion::{LinaType, Raisable};
use vm::{Ctx, Val, api::Api};

use vm::Bytes;

use super::path::Path;

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::archive");
    m.add(zip_list);
    m.add(zip_read);
    m.add(zip_read_text);
    m.add(zip_write);
    m.add(zstd_decompress);
    m.add(zstd_compress);
    m.add(gzip_compress);
    m.add(gzip_decompress);
    m.glyph("zstd_compress", "🗜️");
    m.glyph("zip_write", "📦");
}

fn extract_path<'gc>(ctx: Ctx<'gc>, v: Val<'gc>, fn_name: &str) -> Result<String, String> {
    if let Ok(p) = Path::from_value(ctx, v) {
        return Ok(p.0);
    }
    if let Some(s) = v.as_str() {
        return Ok(s.as_str().to_string());
    }
    Err(format!("{fn_name} expects a Path or str"))
}

/// Lists entry names inside the ZIP archive at `path` (`Path` or `str`).
#[native]
#[effects(io)]
fn zip_list<'gc>(ctx: Ctx<'gc>, path: Val<'gc>) -> Raisable<Vec<String>> {
    let inner = || -> Result<Vec<String>, String> {
        let p = extract_path(ctx, path, "archive::zip_list")?;
        let file =
            std::fs::File::open(&p).map_err(|e| format!("archive::zip_list({p:?}): {e}"))?;
        let mut zip = zip::ZipArchive::new(file)
            .map_err(|e| format!("archive::zip_list({p:?}): invalid zip: {e}"))?;
        let mut names = Vec::with_capacity(zip.len());
        for i in 0..zip.len() {
            let entry = zip
                .by_index(i)
                .map_err(|e| format!("archive::zip_list({p:?}) entry {i}: {e}"))?;
            names.push(entry.name().to_string());
        }
        Ok(names)
    };
    inner().into()
}

/// Reads `entry` from the ZIP archive at `path` and returns its bytes.
///
/// ```lina
/// use std::Path;
/// use std::archive;
/// use std::bytes;
///
/// let dir = Path::mkdtemp("zip-doc-")!;
/// archive::zip_write(dir / "deck.zip", {"blob.bin": bytes::from_list([0, 255])!})!;
/// let blob = archive::zip_read(dir / "deck.zip", "blob.bin")!; // 00 ff
/// dir.remove()!;
/// ```
#[native]
#[effects(io)]
fn zip_read<'gc>(ctx: Ctx<'gc>, path: Val<'gc>, entry: &str) -> Raisable<Bytes<'gc>> {
    let inner = || -> Result<Bytes<'gc>, String> {
        let p = extract_path(ctx, path, "archive::zip_read")?;
        let file =
            std::fs::File::open(&p).map_err(|e| format!("archive::zip_read({p:?}): {e}"))?;
        let mut zip = zip::ZipArchive::new(file)
            .map_err(|e| format!("archive::zip_read({p:?}): invalid zip: {e}"))?;
        let mut f = zip
            .by_name(entry)
            .map_err(|e| format!("archive::zip_read({p:?}, {entry:?}): {e}"))?;
        let mut buf = Vec::new();
        f.read_to_end(&mut buf)
            .map_err(|e| format!("archive::zip_read({p:?}, {entry:?}) read: {e}"))?;
        Ok(ctx.new_bytes(buf))
    };
    inner().into()
}

/// Reads `entry` from the ZIP archive at `path` as UTF-8 text.
#[native]
#[effects(io)]
fn zip_read_text<'gc>(ctx: Ctx<'gc>, path: Val<'gc>, entry: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let p = extract_path(ctx, path, "archive::zip_read_text")?;
        let file =
            std::fs::File::open(&p).map_err(|e| format!("archive::zip_read_text({p:?}): {e}"))?;
        let mut zip = zip::ZipArchive::new(file)
            .map_err(|e| format!("archive::zip_read_text({p:?}): invalid zip: {e}"))?;
        let mut f = zip
            .by_name(entry)
            .map_err(|e| format!("archive::zip_read_text({p:?}, {entry:?}): {e}"))?;
        let mut s = String::new();
        f.read_to_string(&mut s)
            .map_err(|e| format!("archive::zip_read_text({p:?}, {entry:?}) read: {e}"))?;
        Ok(s)
    };
    inner().into()
}

/// Writes a deflate-compressed ZIP archive at `path` from `{entry_name: bytes}`, entries in
/// name order.
#[native]
#[effects(io)]
fn zip_write<'gc>(
    ctx: Ctx<'gc>,
    path: Val<'gc>,
    entries: HashMap<String, Bytes<'gc>>,
) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let p = extract_path(ctx, path, "archive::zip_write")?;
        let file =
            std::fs::File::create(&p).map_err(|e| format!("archive::zip_write({p:?}): {e}"))?;
        let mut zip = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        let mut sorted: Vec<(String, Bytes<'gc>)> = entries.into_iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, bytes) in sorted {
            zip.start_file(&name, opts)
                .map_err(|e| format!("archive::zip_write({name:?}) start: {e}"))?;
            zip.write_all(bytes.as_slice())
                .map_err(|e| format!("archive::zip_write({name:?}) write: {e}"))?;
        }
        zip.finish()
            .map_err(|e| format!("archive::zip_write({p:?}) finish: {e}"))?;
        Ok(())
    };
    inner().into()
}

/// Decompresses one or more Zstandard frames. Raises on a corrupt or truncated frame.
#[native]
fn zstd_decompress<'gc>(ctx: Ctx<'gc>, data: Bytes<'gc>) -> Raisable<Bytes<'gc>> {
    zstd::stream::decode_all(data.as_slice())
        .map(|v| ctx.new_bytes(v))
        .map_err(|e| format!("archive::zstd_decompress: {e}"))
        .into()
}

/// Compresses `data` as one Zstandard frame at `level` (`1..=22`, default `3`).
///
/// ```lina
/// use std::archive;
/// use std::bytes;
///
/// let raw = bytes::zeros(4096);
/// let z = archive::zstd_compress(raw, 19)!;
/// let back = archive::zstd_decompress(z)!; // == raw
/// ```
#[native]
fn zstd_compress<'gc>(ctx: Ctx<'gc>, data: Bytes<'gc>, level: Option<i64>) -> Raisable<Bytes<'gc>> {
    let lvl = level.unwrap_or(3).clamp(1, 22) as i32;
    zstd::stream::encode_all(data.as_slice(), lvl)
        .map(|v| ctx.new_bytes(v))
        .map_err(|e| format!("archive::zstd_compress: {e}"))
        .into()
}

/// Compresses `data` as a gzip (RFC 1952) member at `level` (`0..=9`, default `6`), the format
/// of a `.gz` file and of `Content-Encoding: gzip`.
///
/// ```lina
/// use std::archive;
/// use std::bytes;
///
/// let gz = archive::gzip_compress(bytes::from_utf8("hello hello hello"))!;
/// let text = archive::gzip_decompress(gz)!.to_utf8()!;
/// ```
#[native]
fn gzip_compress<'gc>(ctx: Ctx<'gc>, data: Bytes<'gc>, level: Option<i64>) -> Raisable<Bytes<'gc>> {
    let lvl = level.unwrap_or(6).clamp(0, 9) as u32;
    let mut enc = flate2::write::GzEncoder::new(Vec::new(), flate2::Compression::new(lvl));
    enc.write_all(data.as_slice())
        .and_then(|_| enc.finish())
        .map(|v| ctx.new_bytes(v))
        .map_err(|e| format!("archive::gzip_compress: {e}"))
        .into()
}

/// Decompresses gzip data, every member when there are several (as `gunzip` does). Raises on a
/// corrupt or truncated stream.
#[native]
fn gzip_decompress<'gc>(ctx: Ctx<'gc>, data: Bytes<'gc>) -> Raisable<Bytes<'gc>> {
    let mut out = Vec::new();
    flate2::read::MultiGzDecoder::new(data.as_slice())
        .read_to_end(&mut out)
        .map(|_| ctx.new_bytes(out))
        .map_err(|e| format!("archive::gzip_decompress: {e}"))
        .into()
}
