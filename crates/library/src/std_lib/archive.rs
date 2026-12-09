//! `std::archive` — lightweight ZIP and Zstandard primitives.
//!
//! Designed to pair with `std::Sqlite::from_bytes`: Anki `.apkg` packages,
//! compressed SQLite snapshots, and zip bundles open cleanly in pure Mimas.

use std::collections::HashMap;
use std::io::{Read, Write};

use macros::native;
use vm::conversion::{MimasType, Raisable};
use vm::{Ctx, Val, api::Api};

use super::crypto::{decode_base64_bytes, encode_base64_bytes};
use super::path::Path;

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::archive");
    m.add(zip_list);
    m.add(zip_read);
    m.add(zip_read_text);
    m.add(zip_write);
    m.add(zstd_decompress);
    m.add(zstd_decompress_text);
    m.add(zstd_compress);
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

/// Reads `entry` from the ZIP archive at `path` and returns its raw bytes encoded as base64.
#[native]
#[effects(io)]
fn zip_read<'gc>(ctx: Ctx<'gc>, path: Val<'gc>, entry: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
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
        Ok(encode_base64_bytes(&buf))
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

/// Writes a deflate-compressed ZIP archive at `path` from `{entry_name: base64_bytes}`.
#[native]
#[effects(io)]
fn zip_write<'gc>(
    ctx: Ctx<'gc>,
    path: Val<'gc>,
    entries: HashMap<String, String>,
) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let p = extract_path(ctx, path, "archive::zip_write")?;
        let file =
            std::fs::File::create(&p).map_err(|e| format!("archive::zip_write({p:?}): {e}"))?;
        let mut zip = zip::ZipWriter::new(file);
        let opts = zip::write::SimpleFileOptions::default()
            .compression_method(zip::CompressionMethod::Deflated);
        let mut sorted: Vec<(String, String)> = entries.into_iter().collect();
        sorted.sort_by(|a, b| a.0.cmp(&b.0));
        for (name, b64) in sorted {
            let bytes = decode_base64_bytes(&b64)
                .map_err(|e| format!("archive::zip_write({name:?}) base64: {e}"))?;
            zip.start_file(&name, opts)
                .map_err(|e| format!("archive::zip_write({name:?}) start: {e}"))?;
            zip.write_all(&bytes)
                .map_err(|e| format!("archive::zip_write({name:?}) write: {e}"))?;
        }
        zip.finish()
            .map_err(|e| format!("archive::zip_write({p:?}) finish: {e}"))?;
        Ok(())
    };
    inner().into()
}

/// Decompresses a base64-encoded Zstandard frame and returns the raw bytes encoded as base64.
#[native]
fn zstd_decompress(b64: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let compressed = decode_base64_bytes(b64)
            .map_err(|e| format!("archive::zstd_decompress: invalid base64: {e}"))?;
        let raw = zstd::stream::decode_all(&compressed[..])
            .map_err(|e| format!("archive::zstd_decompress: {e}"))?;
        Ok(encode_base64_bytes(&raw))
    };
    inner().into()
}

/// Decompresses a base64-encoded Zstandard frame and returns its UTF-8 text.
#[native]
fn zstd_decompress_text(b64: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let compressed = decode_base64_bytes(b64)
            .map_err(|e| format!("archive::zstd_decompress_text: invalid base64: {e}"))?;
        let raw = zstd::stream::decode_all(&compressed[..])
            .map_err(|e| format!("archive::zstd_decompress_text: {e}"))?;
        String::from_utf8(raw)
            .map_err(|e| format!("archive::zstd_decompress_text: invalid utf-8: {e}"))
    };
    inner().into()
}

/// Compresses base64-encoded bytes using Zstandard (optional `level`, default `3`) and returns base64.
#[native]
fn zstd_compress(b64: &str, level: Option<i64>) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let raw = decode_base64_bytes(b64)
            .map_err(|e| format!("archive::zstd_compress: invalid base64: {e}"))?;
        let lvl = level.unwrap_or(3).clamp(1, 22) as i32;
        let compressed = zstd::stream::encode_all(&raw[..], lvl)
            .map_err(|e| format!("archive::zstd_compress: {e}"))?;
        Ok(encode_base64_bytes(&compressed))
    };
    inner().into()
}
