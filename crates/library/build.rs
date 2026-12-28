use std::path::PathBuf;
use std::process::Command;

use parse::built_decls::{BuiltDeclIndex, hash_bytes_128, index_source};

const BUILTIN_NAME: &str = "<builtin>";
const BASE_FILE_ID: usize = 1 << 20;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    // Track prelude.lina and builtin.lina across sibling crates so edits always
    // invalidate the generated declaration/body-span index.
    let prelude_path = manifest_dir.join("../parse/src/prelude.lina");
    let builtin_path = manifest_dir.join("../solve/src/builtin.lina");
    if prelude_path.exists() {
        println!("cargo:rerun-if-changed={}", prelude_path.display());
    }
    if builtin_path.exists() {
        println!("cargo:rerun-if-changed={}", builtin_path.display());
    }
    println!("cargo:rerun-if-changed=build.rs");

    let mut sources: Vec<(&'static str, PathBuf)> = vec![
        ("<std::opp>", manifest_dir.join("src/opp.lina")),
        ("<std::approx>", manifest_dir.join("src/approx.lina")),
        ("<std::protocols>", manifest_dir.join("src/protocols.lina")),
        ("<std::template>", manifest_dir.join("src/template.lina")),
        ("<std::path>", manifest_dir.join("src/path.lina")),
        ("<std::moment>", manifest_dir.join("src/moment.lina")),
        ("<std::log>", manifest_dir.join("src/log.lina")),
        ("<std::build>", manifest_dir.join("src/build.lina")),
        ("<std::tui>", manifest_dir.join("src/tui.lina")),
        ("<std::arb>", manifest_dir.join("src/arb.lina")),
        ("<std::group>", manifest_dir.join("src/group.lina")),
        ("<std::incremental>", manifest_dir.join("src/incremental.lina")),
        ("<std::autodiff>", manifest_dir.join("src/autodiff.lina")),
        ("<std::array_ops>", manifest_dir.join("src/array_ops.lina")),
        ("<std::dsu>", manifest_dir.join("src/dsu.lina")),
        ("<std::cuckoo>", manifest_dir.join("src/cuckoo.lina")),
        ("<ui>", manifest_dir.join("src/ui.lina")),
        ("<std::ecs>", manifest_dir.join("src/ecs.lina")),
        ("<std::meta>", manifest_dir.join("src/meta.lina")),
        ("<std::vocab>", manifest_dir.join("src/vocab.lina")),
        ("<std::vocab_impls>", manifest_dir.join("src/vocab_impls.lina")),
    ];
    if builtin_path.exists() {
        sources.insert(0, (BUILTIN_NAME, builtin_path));
    }
    if std::env::var_os("CARGO_FEATURE_SQLITE").is_some() {
        sources.push(("<std::sqlite>", manifest_dir.join("src/sqlite.lina")));
    }
    if std::env::var_os("CARGO_FEATURE_DATAFRAME").is_some() {
        sources.push(("<std::df::opp>", manifest_dir.join("src/df_opp.lina")));
        sources.push(("<std::zset>", manifest_dir.join("src/zset.lina")));
    }
    if std::env::var_os("CARGO_FEATURE_SQLITE").is_some()
        && std::env::var_os("CARGO_FEATURE_DATAFRAME").is_some()
    {
        sources.push(("<std::rel>", manifest_dir.join("src/rel.lina")));
    }
    if std::env::var_os("CARGO_FEATURE_TENSOR").is_some() {
        sources.push(("<std::tensor::opp>", manifest_dir.join("src/tensor_opp.lina")));
    }

    // Bind build fingerprint to compiler version, target triple, profile,
    // enabled features, and prelude content so cross-compilation and feature
    // toggles stay cleanly separated and auditable.
    let mut fp_input = Vec::new();
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".to_string());
    let rustc_ver = Command::new(rustc)
        .arg("--version")
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .unwrap_or_default();
    for key in ["CARGO_PKG_VERSION", "TARGET", "PROFILE"] {
        fp_input.extend_from_slice(key.as_bytes());
        fp_input.push(b'=');
        fp_input.extend_from_slice(std::env::var(key).unwrap_or_default().as_bytes());
        fp_input.push(b'\n');
    }
    fp_input.extend_from_slice(rustc_ver.trim().as_bytes());
    fp_input.push(b'\n');
    for feat in [
        "CARGO_FEATURE_SQLITE",
        "CARGO_FEATURE_DATAFRAME",
        "CARGO_FEATURE_TENSOR",
    ] {
        fp_input.extend_from_slice(feat.as_bytes());
        fp_input.push(b'=');
        fp_input.push(if std::env::var_os(feat).is_some() { b'1' } else { b'0' });
        fp_input.push(b'\n');
    }
    let prelude_bytes = std::fs::read(&prelude_path).unwrap_or_default();
    if !prelude_bytes.is_empty() {
        fp_input.extend_from_slice(&prelude_bytes);
    }
    let prelude_hash = hash_bytes_128(&prelude_bytes);

    let mut index = BuiltDeclIndex {
        build_fingerprint: hash_bytes_128(&fp_input)[0],
        prelude_hash,
        files: Vec::with_capacity(sources.len()),
    };

    for (i, (name, path)) in sources.into_iter().enumerate() {
        println!("cargo:rerun-if-changed={}", path.display());
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("failed to read bundled source {}: {e}", path.display()));
        // Normalize CRLF only if checked out with CRLF? No: `include_str!` keeps
        // exact repository bytes, so index the exact same bytes `include_str!` sees.
        let mut entry = index_source(name, &text, BASE_FILE_ID + i);
        // Never stub `<builtin>`: it is small and always prepared eagerly.
        if name == BUILTIN_NAME {
            entry.stub_bodies.clear();
        }
        index.files.push(entry);
    }

    let encoded = index.encode();
    let out_path = out_dir.join("bundled_decls.bin");
    std::fs::write(&out_path, &encoded)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}
