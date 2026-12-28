//! Standalone zero-Memex native builds and Rust crate ejection:
//!
//! - `lina build --bin <out> <entry>`: multi-file `LINABDL2` executable layered on `lina-rt`
//! - `lina build --eject-rust <dir> <entry>`: standalone Cargo crate with `bcgen`-specialized
//!   native Rust bodies, `default-features = false` on `lina-vm`/`lina-library`, `lto = "fat"`,
//!   and `strip = "symbols"` (zero Memex dependencies).

use std::{
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use serde_json::json;
use sha2::{Digest, Sha256};
use shared::codec::hash_bytes_128;

pub const BUNDLE_V2_MAGIC: &[u8; 8] = b"LINABDL2";
const FOOTER_LEN: usize = 8 + 16 + 8;

struct ResolvedFile {
    logical_name: String,
    source: String,
    sha256: String,
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    let mut out = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write as _;
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn relative_logical_name(root_dir: &Path, display: &str) -> String {
    let p = Path::new(display);
    if let Ok(rel) = p.strip_prefix(root_dir) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    if let (Ok(cr), Ok(cp)) = (fs::canonicalize(root_dir), fs::canonicalize(p))
        && let Ok(rel) = cp.strip_prefix(&cr)
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| display.replace('\\', "/"))
}

fn resolve_multi_file(entry: &Path) -> Result<Vec<ResolvedFile>, String> {
    let src = fs::read_to_string(entry)
        .map_err(|e| format!("failed to read `{}`: {e}", entry.display()))?;
    let included = solve::file_uses::include_files(entry, src)
        .map_err(|e| format!("failed to resolve imports for `{}`: {e}", entry.display()))?;
    let root_dir = entry
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let mut out = Vec::with_capacity(included.len());
    for f in included {
        let logical_name = relative_logical_name(root_dir, &f.display_name);
        let sha256 = sha256_hex(f.source.as_bytes());
        out.push(ResolvedFile {
            logical_name,
            source: f.source,
            sha256,
        });
    }
    Ok(out)
}

fn find_v2_bundle_offset(bytes: &[u8]) -> Option<usize> {
    if bytes.len() < FOOTER_LEN {
        return None;
    }
    let footer = &bytes[bytes.len() - FOOTER_LEN..];
    if &footer[24..32] != BUNDLE_V2_MAGIC {
        return None;
    }
    let payload_len = u64::from_le_bytes(footer[0..8].try_into().ok()?) as usize;
    let h0 = u64::from_le_bytes(footer[8..16].try_into().ok()?);
    let h1 = u64::from_le_bytes(footer[16..24].try_into().ok()?);
    let start = bytes.len().checked_sub(FOOTER_LEN + payload_len)?;
    if hash_bytes_128(&bytes[start..start + payload_len]) == [h0, h1] {
        Some(start)
    } else {
        None
    }
}

/// If the current executable carries a verified `LINABDL2` footer, load its precompiled program bytes.
pub fn load_self_bundle_v2() -> Option<Result<Vec<u8>, String>> {
    let exe_path = std::env::current_exe().ok()?;
    let mut file = File::open(exe_path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len < FOOTER_LEN as u64 {
        return None;
    }
    file.seek(SeekFrom::End(-(FOOTER_LEN as i64))).ok()?;
    let mut footer = [0u8; FOOTER_LEN];
    file.read_exact(&mut footer).ok()?;
    if &footer[24..32] != BUNDLE_V2_MAGIC {
        return None;
    }
    let payload_len = u64::from_le_bytes(footer[0..8].try_into().ok()?);
    let h0 = u64::from_le_bytes(footer[8..16].try_into().ok()?);
    let h1 = u64::from_le_bytes(footer[16..24].try_into().ok()?);
    let total_tail = payload_len.checked_add(FOOTER_LEN as u64)?;
    if total_tail > file_len {
        return Some(Err("corrupt LINABDL2 bundle footer length".into()));
    }
    file.seek(SeekFrom::Start(file_len - total_tail)).ok()?;
    let mut payload = vec![0u8; payload_len as usize];
    if let Err(e) = file.read_exact(&mut payload) {
        return Some(Err(format!("failed to read LINABDL2 payload: {e}")));
    }
    if hash_bytes_128(&payload) != [h0, h1] {
        return Some(Err("corrupt LINABDL2 payload hash mismatch".into()));
    }
    Some(Ok(payload))
}

fn locate_runtime_binary(rt_override: Option<&Path>) -> Result<(PathBuf, bool), String> {
    if let Some(p) = rt_override {
        if !p.is_file() {
            return Err(format!("specified --rt binary not found: {}", p.display()));
        }
        return Ok((p.to_path_buf(), true));
    }
    let exe = std::env::current_exe()
        .map_err(|e| format!("failed to locate current lina executable: {e}"))?;
    if let Some(dir) = exe.parent() {
        let sibling = dir.join(if cfg!(windows) { "lina-rt.exe" } else { "lina-rt" });
        if sibling.is_file() {
            return Ok((sibling, true));
        }
        if let Some(target_dir) = dir.parent() {
            for profile in ["dist", "release", "debug"] {
                let cand = target_dir
                    .join(profile)
                    .join(if cfg!(windows) { "lina-rt.exe" } else { "lina-rt" });
                if cand.is_file() {
                    return Ok((cand, true));
                }
            }
        }
    }
    Ok((exe, false))
}

fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create dir `{}`: {e}", parent.display()))?;
    }
    let tmp = path.with_extension(format!("tmp.{}", std::process::id()));
    fs::write(&tmp, bytes)
        .map_err(|e| format!("failed to write `{}`: {e}", tmp.display()))?;
    fs::rename(&tmp, path)
        .map_err(|e| format!("failed to move `{}` into `{}`: {e}", tmp.display(), path.display()))?;
    Ok(())
}

/// Build a standalone single-file `LINABDL2` multi-file executable.
pub fn cmd_build_bin(
    entry: &Path,
    out_exe: &Path,
    rt_override: Option<&Path>,
    json: bool,
) -> i32 {
    let run = || -> Result<(usize, usize, bool, Vec<ResolvedFile>), String> {
        let files = resolve_multi_file(entry)?;
        let refs: Vec<(&str, &str)> = files
            .iter()
            .map(|f| (f.logical_name.as_str(), f.source.as_str()))
            .collect();
        // Compile multi-file program into a compact precompiled LINAPRG1 payload.
        let (program, _sources) = vm::Vm::compile_parts(&refs, library::std)
            .map_err(|e| format!("compile failed: {e:?}"))?;
        let payload = program.encode_runtime();
        let hash = hash_bytes_128(&payload);

        let (rt_path, is_minimal_rt) = locate_runtime_binary(rt_override)?;
        let mut exe_bytes = fs::read(&rt_path)
            .map_err(|e| format!("failed to read runtime `{}`: {e}", rt_path.display()))?;
        if let Some(pos) = find_v2_bundle_offset(&exe_bytes) {
            exe_bytes.truncate(pos);
        }
        exe_bytes.extend_from_slice(&payload);
        exe_bytes.extend_from_slice(&(payload.len() as u64).to_le_bytes());
        exe_bytes.extend_from_slice(&hash[0].to_le_bytes());
        exe_bytes.extend_from_slice(&hash[1].to_le_bytes());
        exe_bytes.extend_from_slice(BUNDLE_V2_MAGIC);

        write_atomic(out_exe, &exe_bytes)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(out_exe)
                .map_err(|e| format!("failed to stat output: {e}"))?
                .permissions();
            perms.set_mode(0o755);
            fs::set_permissions(out_exe, perms)
                .map_err(|e| format!("failed to chmod output: {e}"))?;
        }
        Ok((exe_bytes.len(), payload.len(), is_minimal_rt, files))
    };

    match run() {
        Ok((total_bytes, payload_bytes, is_minimal_rt, files)) => {
            if json {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "mode": "linabdl2",
                        "out": out_exe.to_string_lossy(),
                        "total_bytes": total_bytes,
                        "payload_bytes": payload_bytes,
                        "minimal_rt": is_minimal_rt,
                        "file_count": files.len(),
                        "files": files.iter().map(|f| json!({
                            "logical_name": f.logical_name,
                            "bytes": f.source.len(),
                            "sha256": f.sha256,
                        })).collect::<Vec<_>>(),
                    })
                );
            } else {
                println!(
                    "built {} ({} bytes, {} file(s), minimal_rt={})",
                    out_exe.display(),
                    total_bytes,
                    files.len(),
                    is_minimal_rt
                );
            }
            0
        }
        Err(e) => {
            if json {
                println!("{}", json!({"ok": false, "error": e}));
            } else {
                eprintln!("error: {e}");
            }
            1
        }
    }
}

fn sanitize_crate_name(entry: &Path) -> String {
    let raw = entry
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("lina_app");
    let mut out = String::new();
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() {
            out.push(ch.to_ascii_lowercase());
        } else if ch == '-' || ch == '_' {
            out.push('-');
        }
    }
    if out.is_empty() || out.chars().next().is_some_and(|c| c.is_ascii_digit()) {
        format!("lina-{out}")
    } else {
        out
    }
}

fn default_lina_crates_dir() -> Option<PathBuf> {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    manifest_dir.parent().map(Path::to_path_buf)
}

/// Emit a standalone zero-Memex Cargo project with `bcgen`-specialized native Rust bodies.
pub fn cmd_eject_rust(
    entry: &Path,
    out_dir: &Path,
    lina_crates_override: Option<&Path>,
    json: bool,
) -> i32 {
    let run = || -> Result<(String, Vec<ResolvedFile>), String> {
        let files = resolve_multi_file(entry)?;
        let refs: Vec<(&str, &str)> = files
            .iter()
            .map(|f| (f.logical_name.as_str(), f.source.as_str()))
            .collect();
        // Verify compile and also validate bcgen emission succeeds.
        let (program, _sources) = vm::Vm::compile_parts(&refs, library::std)
            .map_err(|e| format!("compile failed: {e:?}"))?;
        let _preview_bc = bcgen::emit_compact(&program, "vm", 24);

        let pkg_name = sanitize_crate_name(entry);
        let crates_dir = lina_crates_override
            .map(PathBuf::from)
            .or_else(default_lina_crates_dir)
            .ok_or_else(|| "could not determine lina/crates path; pass --lina-crates".to_string())?;
        let crates_canon = fs::canonicalize(&crates_dir).unwrap_or(crates_dir);
        let vm_path = crates_canon.join("vm").to_string_lossy().replace('\\', "/");
        let lib_path = crates_canon.join("library").to_string_lossy().replace('\\', "/");
        let compile_path = crates_canon.join("compile").to_string_lossy().replace('\\', "/");
        let bcgen_path = crates_canon.join("bcgen").to_string_lossy().replace('\\', "/");

        let sources_dir = out_dir.join("sources");
        let src_dir = out_dir.join("src");
        fs::create_dir_all(&sources_dir)
            .map_err(|e| format!("failed to create `{}`: {e}", sources_dir.display()))?;
        fs::create_dir_all(&src_dir)
            .map_err(|e| format!("failed to create `{}`: {e}", src_dir.display()))?;

        let mut manifest_entries = String::new();
        for (idx, f) in files.iter().enumerate() {
            let safe_stem: String = f
                .logical_name
                .chars()
                .map(|c| if c.is_ascii_alphanumeric() { c } else { '_' })
                .collect();
            let rel_file = format!("f{idx:03}_{safe_stem}.lina");
            fs::write(sources_dir.join(&rel_file), &f.source)
                .map_err(|e| format!("failed to write source `{rel_file}`: {e}"))?;
            manifest_entries.push_str(&format!(
                "    ({:?}, include_str!(\"../sources/{rel_file}\")),\n",
                f.logical_name
            ));
        }

        let cargo_toml = format!(
            r#"[workspace]

[package]
name = "{pkg_name}"
version = "0.1.0"
edition = "2024"
publish = false

[dependencies]
compile = {{ package = "lina-compile", path = "{compile_path}" }}
vm = {{ package = "lina-vm", path = "{vm_path}", default-features = false }}
library = {{ package = "lina-library", path = "{lib_path}", default-features = false }}

[build-dependencies]
vm = {{ package = "lina-vm", path = "{vm_path}", default-features = false }}
library = {{ package = "lina-library", path = "{lib_path}", default-features = false }}
bcgen = {{ package = "lina-bcgen", path = "{bcgen_path}" }}

[profile.release]
opt-level = "z"
lto = "fat"
codegen-units = 1
panic = "abort"
strip = "symbols"
"#
        );
        fs::write(out_dir.join("Cargo.toml"), cargo_toml)
            .map_err(|e| format!("failed to write Cargo.toml: {e}"))?;

        let sources_manifest_rs = format!(
            "// Embedded multi-file Lina sources in topological dependency order.\n\
             pub const SOURCES: &[(&str, &str)] = &[\n\
             {manifest_entries}\
             ];\n"
        );
        fs::write(src_dir.join("sources_manifest.rs"), sources_manifest_rs)
            .map_err(|e| format!("failed to write sources_manifest.rs: {e}"))?;

        let build_rs = r#"mod sources_manifest {
    include!("src/sources_manifest.rs");
}

use std::{env, fs, path::PathBuf};

fn main() {
    println!("cargo:rerun-if-changed=sources");
    println!("cargo:rerun-if-changed=src/sources_manifest.rs");
    let out = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR"));
    let (program, _sources) =
        vm::Vm::compile_parts(sources_manifest::SOURCES, library::std)
            .unwrap_or_else(|e| panic!("ejected Lina compile failed in build.rs: {e:?}"));
    let generated = bcgen::emit_compact(&program, "vm", 24);
    fs::write(out.join("generated_bodies.rs"), generated)
        .expect("failed to write generated_bodies.rs");
    let prog_bytes = program.encode_runtime();
    fs::write(out.join("program.bin"), prog_bytes)
        .expect("failed to write program.bin");
}
"#;
        fs::write(out_dir.join("build.rs"), build_rs)
            .map_err(|e| format!("failed to write build.rs: {e}"))?;

        let main_rs = r#"mod generated {
    include!(concat!(env!("OUT_DIR"), "/generated_bodies.rs"));
}

const PROGRAM_BYTES: &[u8] = include_bytes!(concat!(env!("OUT_DIR"), "/program.bin"));

fn main() {
    let program = compile::Program::decode_runtime(PROGRAM_BYTES)
        .unwrap_or_else(|e| {
            eprintln!("error: failed to decode embedded Lina program: {e}");
            std::process::exit(1);
        });
    let mut vm = vm::Vm::new();
    vm.load_prebuilt_runtime(program, library::std_runtime);
    if let Err(e) = vm.install_bc_for(generated::fingerprint(), generated::bodies()) {
        eprintln!("error: bcgen fingerprint mismatch: {e:?}");
        std::process::exit(1);
    }
    let args: Vec<String> = std::env::args().collect();
    vm.fixture::<library::ScriptArgs>().set(args);
    if let Err(e) = vm.run() {
        eprintln!("runtime error: {e:?}");
        std::process::exit(1);
    }
}
"#;
        fs::write(src_dir.join("main.rs"), main_rs)
            .map_err(|e| format!("failed to write src/main.rs: {e}"))?;

        let entry_logical = files
            .last()
            .map(|f| f.logical_name.as_str())
            .unwrap_or("main.lina");
        let provenance = serde_json::to_string_pretty(&json!({
            "schema": "lina-eject-v1",
            "package": pkg_name,
            "entry": entry_logical,
            "bcgen_specialized": true,
            "zero_memex": true,
            "files": files.iter().map(|f| json!({
                "logical_name": f.logical_name,
                "bytes": f.source.len(),
                "sha256": f.sha256,
            })).collect::<Vec<_>>(),
        }))
        .map_err(|e| format!("failed to serialize provenance: {e}"))?;
        fs::write(out_dir.join("provenance.json"), format!("{provenance}\n"))
            .map_err(|e| format!("failed to write provenance.json: {e}"))?;

        let readme = format!(
            "# {pkg_name}\n\nStandalone zero-Memex native binary ejected from Lina (`{entry_logical}`).\n\nBuild:\n```sh\ncargo build --release\n```\n"
        );
        fs::write(out_dir.join("README.md"), readme)
            .map_err(|e| format!("failed to write README.md: {e}"))?;

        Ok((pkg_name, files))
    };

    match run() {
        Ok((pkg_name, files)) => {
            if json {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "mode": "eject_rust",
                        "package": pkg_name,
                        "out_dir": out_dir.to_string_lossy(),
                        "file_count": files.len(),
                        "files": files.iter().map(|f| json!({
                            "logical_name": f.logical_name,
                            "bytes": f.source.len(),
                            "sha256": f.sha256,
                        })).collect::<Vec<_>>(),
                    })
                );
            } else {
                println!(
                    "ejected standalone Rust crate `{pkg_name}` to {} ({} file(s), bcgen specialized)",
                    out_dir.display(),
                    files.len()
                );
            }
            0
        }
        Err(e) => {
            if json {
                println!("{}", json!({"ok": false, "error": e}));
            } else {
                eprintln!("error: {e}");
            }
            1
        }
    }
}
