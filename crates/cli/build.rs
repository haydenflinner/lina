use std::path::PathBuf;
use std::process::Command;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let out_dir = PathBuf::from(std::env::var("OUT_DIR").unwrap());

    println!("cargo:rerun-if-changed=build.rs");
    for rel in [
        "../parse/src/prelude.lina",
        "../solve/src/builtin.lina",
        "../solve/src/stdlib_image.rs",
        "../solve/src/resolutions.rs",
        "../solve/src/lazy_std.rs",
        "../solve/src/load.rs",
        "../shared/src/codec.rs",
        "../library/src/lib.rs",
        "../library/src/prelude.rs",
    ] {
        let p = manifest_dir.join(rel);
        if p.exists() {
            println!("cargo:rerun-if-changed={}", p.display());
        }
    }
    let lib_src = manifest_dir.join("../library/src");
    if let Ok(entries) = std::fs::read_dir(&lib_src) {
        for entry in entries.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("lina") {
                println!("cargo:rerun-if-changed={}", p.display());
            }
        }
    }

    let mut features_mask: u64 = 0;
    for (env_name, bit) in [
        ("CARGO_FEATURE_DATAFRAME", solve::stdlib_image::FEAT_DATAFRAME),
        ("CARGO_FEATURE_DARKLY", solve::stdlib_image::FEAT_DARKLY),
        ("CARGO_FEATURE_XLSX", solve::stdlib_image::FEAT_XLSX),
        ("CARGO_FEATURE_PARQUET", solve::stdlib_image::FEAT_PARQUET),
        ("CARGO_FEATURE_TENSOR", solve::stdlib_image::FEAT_TENSOR),
        ("CARGO_FEATURE_HTTP", solve::stdlib_image::FEAT_HTTP),
        ("CARGO_FEATURE_SQLITE", solve::stdlib_image::FEAT_SQLITE),
        ("CARGO_FEATURE_ARCHIVE", solve::stdlib_image::FEAT_ARCHIVE),
        ("CARGO_FEATURE_LOGGING", solve::stdlib_image::FEAT_LOGGING),
    ] {
        if std::env::var_os(env_name).is_some() {
            features_mask |= bit;
        }
    }

    // Bind build fingerprint to compiler version, target triple, profile,
    // package version, enabled features, and prelude content.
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
    fp_input.extend_from_slice(&features_mask.to_le_bytes());
    let prelude_bytes =
        std::fs::read(manifest_dir.join("../parse/src/prelude.lina")).unwrap_or_default();
    fp_input.extend_from_slice(&prelude_bytes);
    let build_fp = parse::built_decls::hash_bytes_128(&fp_input)[0];

    println!("cargo:rustc-env=LINA_STDLIB_IMAGE_BUILD_FP={build_fp}");
    println!("cargo:rustc-env=LINA_STDLIB_IMAGE_FEATURES_MASK={features_mask}");

    let out_path = out_dir.join("stdlib_image.bin");
    // Only embed the core (`--no-default-features`) stdlib image when no
    // optional payload features are enabled; feature builds fall back cleanly
    // to canonical `Prepared::new` until build-dep features are forwarded.
    if features_mask != 0 {
        std::fs::write(&out_path, []).unwrap();
        return;
    }

    let mut vm = vm::Vm::new();
    let lib = vm.install_library(|api| {
        library::std(api);
    });
    let prepared = solve::Prepared::new(&lib)
        .unwrap_or_else(|e| panic!("canonical stdlib Prepared::new failed in build.rs: {e:?}"));
    let bytes = solve::stdlib_image::encode_prepared(&prepared, build_fp, features_mask)
        .unwrap_or_else(|e| panic!("stdlib image encode failed in build.rs: {e}"));
    std::fs::write(&out_path, &bytes)
        .unwrap_or_else(|e| panic!("failed to write {}: {e}", out_path.display()));
}
