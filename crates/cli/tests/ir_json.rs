use serde_json::Value;
use std::{path::PathBuf, process::Command};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

#[test]
fn build_dump_ir_json_includes_symbols_and_native_names() {
    let dir = std::env::temp_dir().join(format!("lina-ir-json-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    let src = dir.join("sample.lina");
    std::fs::write(
        &src,
        "pub fn zqx_p1(xs: [int]) -> int {\n\
             let acc = 0;\n\
             for x in xs { acc = acc + x; }\n\
             acc\n\
         }\n\
         pub fn call_sum(xs: [int]) -> int { xs.sum() }\n\
         pub fn call_sum_rows(xs: [[int]]) -> [int] { xs.sum() }\n\
         pub fn call_sum_float(xs: [float]) -> float { xs.sum() }\n",
    )
    .unwrap();

    let out = Command::new(lina_bin())
        .args(["build", "--dump-ir", "--json"])
        .arg(&src)
        .output()
        .unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let doc: Value = serde_json::from_slice(&out.stdout).expect("valid JSON");
    assert_eq!(doc["schema"], "lina.ir.v1");
    assert!(
        doc["std_body_end"].is_u64(),
        "expected std_body_end to separate std bodies from user bodies"
    );
    let natives = doc["natives"].as_array().unwrap();
    let sum_natives: Vec<&Value> = natives
        .iter()
        .filter(|n| n["symbol"] == "array::sum")
        .collect();
    assert!(
        sum_natives.len() >= 3,
        "expected overloaded array::sum entries with owner=array, got: {sum_natives:?}"
    );
    assert!(
        sum_natives.iter().all(|n| n["signature"].is_string()),
        "expected signature on every native entry: {sum_natives:?}"
    );
    let distinct_sigs: std::collections::HashSet<&str> = sum_natives
        .iter()
        .filter_map(|n| n["signature"].as_str())
        .collect();
    assert!(
        distinct_sigs.len() >= 3,
        "expected distinct signatures across array::sum overloads: {distinct_sigs:?}"
    );
    let bodies = doc["bodies"].as_array().unwrap();
    assert!(
        bodies.iter().any(|b| b["symbol"] == "zqx_p1" && b["is_test"] == false && b["is_std"] == false),
        "expected zqx_p1 user body with symbol and is_std=false"
    );
    let call_sum = bodies
        .iter()
        .find(|b| b["symbol"] == "call_sum")
        .expect("call_sum body");
    let has_named_sum = call_sum["blocks"]
        .as_array()
        .unwrap()
        .iter()
        .flat_map(|blk| blk["insts"].as_array().unwrap().iter())
        .any(|inst| inst["op"] == "call_native" && inst["native_name"].is_string());
    assert!(has_named_sum, "expected call_native with native_name");
}
