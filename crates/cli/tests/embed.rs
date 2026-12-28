//! End-to-end tests for general typed build-time computation and embedding (`LINAEAV1`).

use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

fn tmp_dir(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lina-embed-test-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

fn lina(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(lina_bin())
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8_lossy(&out.stdout).into_owned(),
        String::from_utf8_lossy(&out.stderr).into_owned(),
    )
}

fn repo_root() -> PathBuf {
    let manifest = std::env::var_os("CARGO_MANIFEST_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_MANIFEST_DIR")));
    manifest
        .parent()
        .unwrap()
        .parent()
        .unwrap()
        .to_path_buf()
}

fn copy_example_csv(dest: &Path) {
    let src = repo_root().join("examples/embed-csv");
    for f in ["prices.csv", "csv_helper.lina", "transform.lina", "app.lina"] {
        fs::copy(src.join(f), dest.join(f)).unwrap();
    }
}

#[test]
fn deterministic_artifact_bytes_across_clean_roots_and_input_order() {
    let a = tmp_dir("det-root-alpha-12345");
    let b = tmp_dir("det-root-beta-99999");
    let helper = r#"
pub fn combine(x: str, y: str) -> {str} {
    let d: {str} = {:};
    d["a"] = x.trim();
    d["b"] = y.trim();
    d
}
"#;
    let transform = r#"
use "./helper";
pub fn build(inputs: {str}) -> {str} {
    combine(inputs["first"]!, inputs["second"]!)
}
"#;
    for dir in [&a, &b] {
        fs::write(dir.join("helper.lina"), helper).unwrap();
        fs::write(dir.join("transform.lina"), transform).unwrap();
        fs::write(dir.join("one.txt"), "hello\n").unwrap();
        fs::write(dir.join("two.txt"), "world\n").unwrap();
    }

    let art_a = a.join("out.lna");
    let art_b = b.join("out.lna");
    let (ca, sa, ea) = lina(
        &a,
        &[
            "embed",
            "build",
            a.join("transform.lina").to_str().unwrap(),
            "--input",
            &format!("first={}", a.join("one.txt").display()),
            "--input",
            &format!("second={}", a.join("two.txt").display()),
            "--out",
            art_a.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(ca, 0, "stdout={sa}\nstderr={ea}");

    // Reverse declaration order AND use a completely different root path.
    let (cb, sb, eb) = lina(
        &b,
        &[
            "embed",
            "build",
            b.join("transform.lina").to_str().unwrap(),
            "--input",
            &format!("second={}", b.join("two.txt").display()),
            "--input",
            &format!("first={}", b.join("one.txt").display()),
            "--out",
            art_b.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(cb, 0, "stdout={sb}\nstderr={eb}");

    let bytes_a = fs::read(&art_a).unwrap();
    let bytes_b = fs::read(&art_b).unwrap();
    assert_eq!(bytes_a, bytes_b, "artifacts must be byte-identical across clean roots");

    // Must not leak either root's absolute path.
    let raw_a = String::from_utf8_lossy(&bytes_a);
    assert!(!raw_a.contains("det-root-alpha"));
    assert!(!raw_a.contains("det-root-beta"));

    let _ = fs::remove_dir_all(&a);
    let _ = fs::remove_dir_all(&b);
}

#[test]
fn invalidation_tracks_inputs_code_transitive_deps_schema_and_corruption() {
    let dir = tmp_dir("invalidate");
    copy_example_csv(&dir);
    let art = dir.join("prices.lna");
    let t = dir.join("transform.lina");
    let h = dir.join("csv_helper.lina");
    let csv = dir.join("prices.csv");

    let (c, s, e) = lina(
        &dir,
        &[
            "embed",
            "build",
            t.to_str().unwrap(),
            "--input",
            &format!("prices={}", csv.display()),
            "--out",
            art.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(c, 0, "stdout={s}\nstderr={e}");

    let check = || {
        let (code, stdout, stderr) = lina(
            &dir,
            &[
                "embed",
                "check",
                t.to_str().unwrap(),
                "--input",
                &format!("prices={}", csv.display()),
                "--artifact",
                art.to_str().unwrap(),
                "--json",
            ],
        );
        let v: Value = serde_json::from_str(stdout.trim())
            .unwrap_or_else(|_| panic!("bad json: {stdout}\n{stderr}"));
        (code, v)
    };

    // Fresh right after build.
    let (code, v) = check();
    assert_eq!(code, 0, "{v}");
    assert_eq!(v["fresh"], true);

    // 1. Input bytes changed.
    let orig_csv = fs::read_to_string(&csv).unwrap();
    fs::write(&csv, format!("{orig_csv}fig,410\n")).unwrap();
    let (code, v) = check();
    assert_eq!(code, 1, "{v}");
    assert_eq!(v["fresh"], false);
    fs::write(&csv, &orig_csv).unwrap();
    assert_eq!(check().0, 0);

    // 2. Transform code changed.
    let orig_t = fs::read_to_string(&t).unwrap();
    fs::write(&t, format!("{orig_t}// touched\n")).unwrap();
    let (code, v) = check();
    assert_eq!(code, 1, "{v}");
    assert_eq!(v["fresh"], false);
    fs::write(&t, &orig_t).unwrap();
    assert_eq!(check().0, 0);

    // 3. Transitive `use` dependency changed.
    let orig_h = fs::read_to_string(&h).unwrap();
    fs::write(&h, format!("{orig_h}// helper touched\n")).unwrap();
    let (code, v) = check();
    assert_eq!(code, 1, "{v}");
    assert_eq!(v["fresh"], false);
    fs::write(&h, &orig_h).unwrap();
    assert_eq!(check().0, 0);

    // 4. Schema changed (`{int}` -> `[(str, int)]`).
    let orig_art_bytes = fs::read(&art).unwrap();
    fs::write(
        &t,
        r#"
use "./csv_helper";
pub fn build(inputs: {str}) -> [(str, int)] {
    let m = parse_price_table(inputs["prices"]!)!;
    let out: [(str, int)] = [];
    for k in m.keys() {
        out.push((k, m[k]!));
    }
    out
}
"#,
    )
    .unwrap();
    let (code, v) = check();
    assert_eq!(code, 1, "{v}");
    assert_eq!(v["fresh"], false);
    fs::write(&t, &orig_t).unwrap();

    // 5. Corrupt payload byte rejected by check, inspect, and run --embed.
    let mut corrupt = orig_art_bytes.clone();
    let last = corrupt.len() - 1;
    corrupt[last] ^= 0xff;
    let corrupt_path = dir.join("corrupt.lna");
    fs::write(&corrupt_path, &corrupt).unwrap();
    assert_eq!(
        lina(
            &dir,
            &[
                "embed",
                "check",
                t.to_str().unwrap(),
                "--input",
                &format!("prices={}", csv.display()),
                "--artifact",
                corrupt_path.to_str().unwrap(),
                "--json",
            ]
        )
        .0,
        1
    );
    assert_eq!(lina(&dir, &["embed", "inspect", corrupt_path.to_str().unwrap(), "--json"]).0, 1);
    assert_eq!(
        lina(
            &dir,
            &[
                "run",
                "--embed",
                &format!("prices={}", corrupt_path.display()),
                dir.join("app.lina").to_str().unwrap(),
            ]
        )
        .0,
        1
    );

    // 6. Compiler/target fingerprint mismatch in header (offset 9..17) rejected.
    let mut wrong_fp = orig_art_bytes.clone();
    wrong_fp[9] ^= 0x01;
    let wrong_fp_path = dir.join("wrong_fp.lna");
    fs::write(&wrong_fp_path, &wrong_fp).unwrap();
    let (c, s, _) = lina(
        &dir,
        &[
            "embed",
            "check",
            t.to_str().unwrap(),
            "--input",
            &format!("prices={}", csv.display()),
            "--artifact",
            wrong_fp_path.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(c, 1);
    assert!(s.contains("compiler/target fingerprint changed"), "{s}");
    let (c, _, e) = lina(
        &dir,
        &[
            "run",
            "--embed",
            &format!("prices={}", wrong_fp_path.display()),
            dir.join("app.lina").to_str().unwrap(),
        ],
    );
    assert_eq!(c, 1);
    assert!(e.contains("fingerprint mismatch"), "{e}");

    // 7. Feature mask mismatch in header (offset 17..25) rejected.
    let mut wrong_mask = orig_art_bytes;
    wrong_mask[17] ^= 0x01;
    let wrong_mask_path = dir.join("wrong_mask.lna");
    fs::write(&wrong_mask_path, &wrong_mask).unwrap();
    let (c, s, _) = lina(
        &dir,
        &[
            "embed",
            "check",
            t.to_str().unwrap(),
            "--input",
            &format!("prices={}", csv.display()),
            "--artifact",
            wrong_mask_path.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(c, 1);
    assert!(s.contains("feature mask changed"), "{s}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn malformed_inputs_produce_diagnostics_and_write_no_artifact() {
    let dir = tmp_dir("malformed");
    copy_example_csv(&dir);
    let t = dir.join("transform.lina");

    let cases = [
        ("bad_header", "wrong,header\napple,1\n"),
        ("bad_cols", "item,cents\napple,1,extra\n"),
        ("neg_price", "item,cents\napple,-5\n"),
        ("bad_int", "item,cents\napple,notanint\n"),
        ("empty_csv", "   \n\n"),
    ];
    for (name, body) in cases {
        let csv = dir.join(format!("{name}.csv"));
        let art = dir.join(format!("{name}.lna"));
        fs::write(&csv, body).unwrap();
        let (code, stdout, stderr) = lina(
            &dir,
            &[
                "embed",
                "build",
                t.to_str().unwrap(),
                "--input",
                &format!("prices={}", csv.display()),
                "--out",
                art.to_str().unwrap(),
                "--json",
            ],
        );
        assert_ne!(code, 0, "expected failure for {name}: {stdout}\n{stderr}");
        assert!(!art.exists(), "must not emit artifact on failure for {name}");
        let v: Value = serde_json::from_str(stdout.trim()).unwrap();
        assert_eq!(v["ok"], false);
        assert!(!v["error"].as_str().unwrap_or("").is_empty());
    }

    let _ = fs::remove_dir_all(&dir);
}

fn escape_lina_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c => out.push(c),
        }
    }
    out
}

fn lina_path_literal(path: &Path) -> String {
    escape_lina_str(&path.to_string_lossy())
}

#[test]
fn sandbox_rejects_undeclared_effects_and_resource_limits() {
    let dir = tmp_dir("sandbox");
    let secret = dir.join("secret.txt");
    fs::write(&secret, "TOP_SECRET").unwrap();
    let input = dir.join("in.txt");
    fs::write(&input, "ok").unwrap();

    let bad_transforms = [
        (
            "undeclared_read",
            format!(
                "pub fn build(inputs: {{str}}) -> str {{ std::fs::read(\"{}\")! }}",
                lina_path_literal(&secret)
            ),
        ),
        (
            "caught_undeclared_read",
            format!(
                "pub fn build(inputs: {{str}}) -> str {{ let r = std::fs::read(\"{}\") ?? \"fallback\"; r }}",
                lina_path_literal(&secret)
            ),
        ),
        (
            "clock",
            "pub fn build(inputs: {str}) -> int { std::time::now_ms() }".into(),
        ),
        (
            "network",
            "pub fn build(inputs: {str}) -> str { let c = std::net::tcp_connect(\"127.0.0.1:1\")!; \"bad\" }".into(),
        ),
        (
            "randomness",
            "pub fn build(inputs: {str}) -> int { int::random(10) }".into(),
        ),
        (
            "env_read",
            "pub fn build(inputs: {str}) -> str { std::sys::env(\"PATH\") ?? \"\" }".into(),
        ),
        (
            "args_read",
            "pub fn build(inputs: {str}) -> int { std::sys::args().len() }".into(),
        ),
        (
            "io_print",
            "pub fn build(inputs: {str}) -> int { print(\"side effect\"); 1 }".into(),
        ),
        (
            "nan_float",
            "pub fn build(inputs: {str}) -> float { 0.0 / 0.0 }".into(),
        ),
        (
            "op_budget",
            "pub fn build(inputs: {str}) -> int { let s = 0; let i = 0; while i < 100000 { s += i; i += 1; } s }".into(),
        ),
    ];

    for (name, src) in bad_transforms {
        let t = dir.join(format!("{name}.lina"));
        let out = dir.join(format!("{name}.lna"));
        fs::write(&t, src).unwrap();
        let (code, stdout, stderr) = lina(
            &dir,
            &[
                "embed",
                "build",
                t.to_str().unwrap(),
                "--input",
                &format!("x={}", input.display()),
                "--out",
                out.to_str().unwrap(),
                "--max-ops",
                "2000",
                "--json",
            ],
        );
        assert_ne!(code, 0, "sandbox must reject {name}: stdout={stdout}\nstderr={stderr}");
        assert!(!out.exists(), "must not emit artifact for {name}");
    }

    // Input byte limit.
    let ok_t = dir.join("ok.lina");
    fs::write(&ok_t, "pub fn build(inputs: {str}) -> str { inputs[\"x\"]! }").unwrap();
    let big_in = dir.join("big.txt");
    fs::write(&big_in, "a".repeat(128)).unwrap();
    let (c, s, _) = lina(
        &dir,
        &[
            "embed",
            "build",
            ok_t.to_str().unwrap(),
            "--input",
            &format!("x={}", big_in.display()),
            "--out",
            dir.join("big.lna").to_str().unwrap(),
            "--max-input-bytes",
            "32",
            "--json",
        ],
    );
    assert_ne!(c, 0);
    assert!(s.contains("max_input_bytes"), "{s}");

    // Output byte limit.
    let (c, s, _) = lina(
        &dir,
        &[
            "embed",
            "build",
            ok_t.to_str().unwrap(),
            "--input",
            &format!("x={}", big_in.display()),
            "--out",
            dir.join("bigout.lna").to_str().unwrap(),
            "--max-output-bytes",
            "32",
            "--json",
        ],
    );
    assert_ne!(c, 0);
    assert!(s.contains("max_output_bytes"), "{s}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn runtime_parity_empty_collections_and_struct_embedding() {
    let dir = tmp_dir("parity");
    copy_example_csv(&dir);
    let art = dir.join("prices.lna");
    let t = dir.join("transform.lina");
    let csv = dir.join("prices.csv");

    assert_eq!(
        lina(
            &dir,
            &[
                "embed",
                "build",
                t.to_str().unwrap(),
                "--input",
                &format!("prices={}", csv.display()),
                "--out",
                art.to_str().unwrap(),
            ]
        )
        .0,
        0
    );

    // Direct runtime computation using the exact same helper module.
    let direct_script = dir.join("direct.lina");
    fs::write(
        &direct_script,
        format!(
            r#"
use "./csv_helper";
let prices = parse_price_table(std::fs::read("{}")!)!;
let total = 0;
let count = 0;
for k in prices.keys() {{
    total += prices[k]!;
    count += 1;
}}
let apple = prices["apple"]!;
print(f"count={{count}} total={{total}} apple={{apple}}");
"#,
            lina_path_literal(&csv)
        ),
    )
    .unwrap();
    let (cd, sd, ed) = lina(&dir, &["run", direct_script.to_str().unwrap()]);
    assert_eq!(cd, 0, "stderr={ed}");

    let (ce, se, ee) = lina(
        &dir,
        &[
            "run",
            "--embed",
            &format!("prices={}", art.display()),
            dir.join("app.lina").to_str().unwrap(),
        ],
    );
    assert_eq!(ce, 0, "stderr={ee}");
    assert_eq!(sd.trim(), se.trim());

    // Empty dict, empty list, negative zero, and option null/some.
    let edge_t = dir.join("edge_t.lina");
    let edge_art = dir.join("edge.lna");
    let edge_app = dir.join("edge_app.lina");
    fs::write(
        &edge_t,
        r#"
pub fn build(inputs: {str}) -> ({int}, [int], float, int?, int?) {
    ({:}, [], -0.0, null, 42)
}
"#,
    )
    .unwrap();
    fs::write(
        &edge_app,
        r#"
let (d, xs, z, none_v, some_v) = edge;
print(f"{d.len()}|{xs.len()}|{z}|{none_v ?? -1}|{some_v ?? -1}");
"#,
    )
    .unwrap();
    let (c, s, e) = lina(
        &dir,
        &["embed", "build", edge_t.to_str().unwrap(), "--out", edge_art.to_str().unwrap()],
    );
    assert_eq!(c, 0, "stdout={s}\nstderr={e}");
    let (c, s, e) = lina(
        &dir,
        &[
            "run",
            "--embed",
            &format!("edge={}", edge_art.display()),
            edge_app.to_str().unwrap(),
        ],
    );
    assert_eq!(c, 0, "stdout={s}\nstderr={e}");
    assert_eq!(s.trim(), "0|0|0.0|-1|42");

    // User-defined struct embedding.
    let st_t = dir.join("st_t.lina");
    let st_art = dir.join("st.lna");
    let st_app = dir.join("st_app.lina");
    fs::write(
        &st_t,
        r#"
struct PriceRow { item: str, cents: int }
pub fn build(inputs: {str}) -> [PriceRow] {
    [PriceRow { item = "pear", cents = 180 }, PriceRow { item = "plum", cents = 210 }]
}
"#,
    )
    .unwrap();
    fs::write(
        &st_app,
        r#"
struct PriceRow { item: str, cents: int }
let total = rows.map(|r| r.cents).sum();
print(f"{rows.len()}|{rows[0].item}|{total}");
"#,
    )
    .unwrap();
    let (c, s, e) = lina(
        &dir,
        &["embed", "build", st_t.to_str().unwrap(), "--out", st_art.to_str().unwrap()],
    );
    assert_eq!(c, 0, "stdout={s}\nstderr={e}");
    let (c, s, e) = lina(
        &dir,
        &[
            "run",
            "--embed",
            &format!("rows={}", st_art.display()),
            st_app.to_str().unwrap(),
        ],
    );
    assert_eq!(c, 0, "stdout={s}\nstderr={e}");
    assert_eq!(s.trim(), "2|pear|390");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn standalone_bundle_executes_with_all_source_assets_absent() {
    let stage = tmp_dir("bundle-stage-UNIQUE");
    let empty = tmp_dir("bundle-empty");
    copy_example_csv(&stage);
    let exe_out = stage.join("price-lookup");

    let (c, s, e) = lina(
        &stage,
        &[
            "embed",
            "bundle",
            stage.join("transform.lina").to_str().unwrap(),
            "--input",
            &format!("prices={}", stage.join("prices.csv").display()),
            "--name",
            "prices",
            "--runtime",
            stage.join("app.lina").to_str().unwrap(),
            "--out",
            exe_out.to_str().unwrap(),
            "--json",
        ],
    );
    assert_eq!(c, 0, "stdout={s}\nstderr={e}");

    // Ensure staging path is NOT embedded anywhere inside the bundle payload.
    let bundle_bytes = fs::read(&exe_out).unwrap();
    let tail_slice = &bundle_bytes[bundle_bytes.len().saturating_sub(4096)..];
    assert!(
        !String::from_utf8_lossy(tail_slice).contains("bundle-stage-UNIQUE"),
        "bundle payload must not reference source asset paths"
    );

    let isolated_exe = empty.join("price-lookup");
    fs::copy(&exe_out, &isolated_exe).unwrap();
    // Delete the entire staging directory before executing the standalone binary.
    fs::remove_dir_all(&stage).unwrap();

    let out1 = Command::new(&isolated_exe).current_dir(&empty).output().unwrap();
    assert_eq!(out1.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out1.stderr));
    assert_eq!(String::from_utf8_lossy(&out1.stdout).trim(), "count=5 total=1350 apple=125");

    let out2 = Command::new(&isolated_exe)
        .current_dir(&empty)
        .arg("banana")
        .output()
        .unwrap();
    assert_eq!(out2.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out2.stderr));
    assert_eq!(String::from_utf8_lossy(&out2.stdout).trim(), "banana=75");

    let _ = fs::remove_dir_all(&empty);
}

#[test]
fn stdlib_image_uses_shared_linaeav1_envelope() {
    let build_dir = repo_root().join("target/release/build");
    let Ok(entries) = fs::read_dir(&build_dir) else {
        return;
    };
    let mut found = None;
    for entry in entries.flatten() {
        let name = entry.file_name();
        if name.to_string_lossy().starts_with("lina-cli-") {
            let candidate = entry.path().join("out/stdlib_image.bin");
            if candidate.is_file() {
                found = Some(candidate);
            }
        }
    }
    let Some(img) = found else {
        return;
    };
    let (c, s, e) = lina(&repo_root(), &["embed", "inspect", img.to_str().unwrap(), "--json"]);
    assert_eq!(c, 0, "stdout={s}\nstderr={e}");
    let v: Value = serde_json::from_str(s.trim()).unwrap();
    assert_eq!(v["ok"], true);
    assert_eq!(v["kind"], "stdlib_image");
    assert!(v["inputs"].as_array().unwrap().len() >= 10);
}

#[test]
fn backslash_paths_escape_cleanly_in_lina_source() {
    let win_path = Path::new(r"C:\Users\runner\AppData\Local\Temp\prices.csv");
    assert_eq!(
        lina_path_literal(win_path),
        r"C:\\Users\\runner\\AppData\\Local\\Temp\\prices.csv"
    );

    let dir = tmp_dir("backslash-path");
    let script = dir.join("print_path.lina");
    fs::write(
        &script,
        format!("print(\"{}\");\n", lina_path_literal(win_path)),
    )
    .unwrap();
    let (code, stdout, stderr) = lina(&dir, &["run", script.to_str().unwrap()]);
    assert_eq!(code, 0, "stderr={stderr}");
    assert_eq!(stdout.trim(), r"C:\Users\runner\AppData\Local\Temp\prices.csv");

    // On Unix, backslash is a valid filename character: verify std::fs::read
    // reads a real file whose path contains backslashes when escaped.
    #[cfg(unix)]
    {
        let bs_file = dir.join(r"win\style\prices.csv");
        fs::write(&bs_file, "apple,125\n").unwrap();
        let read_script = dir.join("read_bs.lina");
        fs::write(
            &read_script,
            format!(
                "print(std::fs::read(\"{}\")!.trim());\n",
                lina_path_literal(&bs_file)
            ),
        )
        .unwrap();
        let (rc, out, err) = lina(&dir, &["run", read_script.to_str().unwrap()]);
        assert_eq!(rc, 0, "stderr={err}");
        assert_eq!(out.trim(), "apple,125");
    }

    let _ = fs::remove_dir_all(&dir);
}
