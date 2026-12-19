// r[verify lina.meta.iface]
// r[verify lina.meta.tables]
// r[verify lina.meta.lint]
use serde_json::Value;
use std::{
    fs,
    path::{Path, PathBuf},
    process::Command,
};

const KIT: &str = "// r[impl demo.kit.step]\n\
                   pub fn step(n: int) -> int {\n    let bump = 1\n    n + bump\n}\n\
                   pub struct Point { x: int, y: int }\n";
const MAIN: &str = "use \"./kit\";\n\
                    pub fn price() -> int { step(2) }\n\
                    fn eval_js(code: str) -> int { code.len() }\n\
                    fn title() -> int { eval_js(\"document.title\") }\n\
                    check price() == 3\n";
const RULES: &str = "use std::meta;\n\
                     pub fn rules() -> [meta::Rule] {\n    \
                     [meta::deny_calls(\"main-not-kit\", \"main.lina\", \"kit.lina\")]\n}\n";

fn project(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("lina-meta-cli-{}-{name}", std::process::id()));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    fs::write(dir.join("kit.lina"), KIT).unwrap();
    fs::write(dir.join("main.lina"), MAIN).unwrap();
    dir
}

fn lina(dir: &Path, args: &[&str]) -> (i32, String, String) {
    let out = Command::new(env!("CARGO_BIN_EXE_lina"))
        .current_dir(dir)
        .args(args)
        .output()
        .unwrap();
    (
        out.status.code().unwrap_or(-1),
        String::from_utf8(out.stdout).unwrap(),
        String::from_utf8(out.stderr).unwrap(),
    )
}

fn json(dir: &Path, args: &[&str]) -> (i32, Value) {
    let (code, stdout, stderr) = lina(dir, args);
    let last = stdout.lines().last().unwrap_or_default();
    let value = serde_json::from_str(last).unwrap_or_else(|e| panic!("{e}: {stdout} {stderr}"));
    (code, value)
}

fn named<'a>(rows: &'a Value, key: &str, name: &str) -> &'a Value {
    rows.as_array()
        .and_then(|rows| rows.iter().find(|row| row[key] == name))
        .unwrap_or_else(|| panic!("no {key} {name} in {rows}"))
}

#[test]
fn iface_prints_the_same_contract_each_time() {
    let dir = project("iface");
    let (code, first, _) = lina(&dir, &["iface", ".", "--json"]);
    assert_eq!(code, 0, "{first}");
    let (_, second, _) = lina(&dir, &["iface", ".", "--json"]);
    assert_eq!(first, second);
    assert_eq!(first.lines().count(), 1, "{first}");

    let value: Value = serde_json::from_str(&first).unwrap();
    assert_eq!(value["schema"], "lina.iface.v1");
    assert_eq!(value["solved"], true, "{value}");
    let kit = named(&value["modules"], "module", "kit.lina");
    let main = named(&value["modules"], "module", "main.lina");
    let step = named(&kit["fns"], "id", "kit.lina::step");
    assert_eq!(step["public"], true);
    assert_eq!(step["sig"], "pub fn step(n: int) -> int");
    assert_eq!(step["alpha"].as_str().unwrap().len(), 64);
    assert_eq!(step["attrs"][0]["name"], "r.impl");
    assert_eq!(step["attrs"][0]["args"], "demo.kit.step");
    let point = named(&kit["types"], "name", "Point");
    assert_eq!(point["kind"], "struct");
    assert_eq!(point["fields"][0]["name"], "x");
    assert_eq!(point["fields"][0]["type"], "int");
    let price = named(&main["fns"], "id", "main.lina::price");
    assert_eq!(price["calls"][0], "kit.lina::step");
    assert_eq!(main["imports"][0], "kit.lina");
    assert_eq!(main["checks"].as_array().unwrap().len(), 1);

    // A comment and a local rename keep the structural ID. A body edit
    // changes it.
    let renamed = KIT
        .replace("bump", "extra")
        .replace("pub fn step", "// add\npub fn step");
    fs::write(dir.join("kit.lina"), renamed).unwrap();
    let (_, after) = json(&dir, &["iface", "kit.lina", "--json"]);
    let same = named(&after["modules"][0]["fns"], "id", "kit.lina::step");
    assert_eq!(same["alpha"], step["alpha"]);
    fs::write(dir.join("kit.lina"), KIT.replace("n + bump", "bump + n")).unwrap();
    let (_, after) = json(&dir, &["iface", "kit.lina", "--json"]);
    let edited = named(&after["modules"][0]["fns"], "id", "kit.lina::step");
    assert_ne!(edited["alpha"], step["alpha"]);
    assert_eq!(edited["sig_hash"], step["sig_hash"]);

    // The text form names each module and each signature.
    let (code, text, _) = lina(&dir, &["iface", "main.lina"]);
    assert_eq!(code, 0);
    assert!(text.contains("module main.lina"), "{text}");
    assert!(text.contains("pub fn price() -> int"), "{text}");
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn meta_tables_and_query_read_the_rows() {
    let dir = project("query");
    let (code, tables) = json(&dir, &["meta", "tables", "."]);
    assert_eq!(code, 0);
    assert_eq!(tables["schema"], "lina.meta.v1");
    for table in [
        "modules", "fns", "structs", "fields", "calls", "effects", "attrs",
    ] {
        assert!(tables[table].is_array(), "{table}: {tables}");
    }
    let call = named(&tables["calls"], "callee", "step");
    assert_eq!(call["caller"], "main.lina::price");
    assert_eq!(call["callee_id"], "kit.lina::step");
    assert_eq!(call["resolved"], true);

    let (code, rows) = json(
        &dir,
        &[
            "meta",
            "query",
            "fns",
            "--where",
            "public=true",
            "--where",
            "kind=fn",
            "--select",
            "id,line",
            ".",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{rows}");
    assert_eq!(rows["count"], 2, "{rows}");
    assert_eq!(rows["rows"][0]["id"], "kit.lina::step");
    assert_eq!(rows["rows"][0]["line"], 2);
    assert_eq!(rows["rows"][1]["id"], "main.lina::price");
    assert_eq!(rows["rows"][0].as_object().unwrap().len(), 2);

    // The text form is one header line and one line per row.
    let (code, text, _) = lina(
        &dir,
        &["meta", "query", "structs", "--select", "name,kind", "."],
    );
    assert_eq!(code, 0);
    assert_eq!(text, "name\tkind\nPoint\tstruct\n");

    // Parse only: the same definitions, and a call resolves by its name.
    let (_, parsed) = json(&dir, &["meta", "tables", "--no-solve", "."]);
    assert_eq!(parsed["solved"], false);
    let call = named(&parsed["calls"], "callee", "step");
    assert_eq!(call["callee_id"], "kit.lina::step");

    let (code, bad) = json(&dir, &["meta", "query", "nope", ".", "--json"]);
    assert_eq!(code, 2);
    assert_eq!(bad["ok"], false);
    assert!(bad["error"].as_str().unwrap().contains("no table `nope`"));
    let (code, bad) = json(
        &dir,
        &[
            "meta",
            "query",
            "fns",
            "--where",
            "colour=red",
            ".",
            "--json",
        ],
    );
    assert_eq!(code, 2);
    assert!(
        bad["error"]
            .as_str()
            .unwrap()
            .contains("no column `colour`")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn meta_lint_applies_rules_and_a_baseline() {
    let dir = project("lint");
    // The default rule finds the call that takes JavaScript in a string.
    let (code, found) = json(&dir, &["meta", "lint", ".", "--json"]);
    assert_eq!(code, 1, "{found}");
    assert_eq!(found["ok"], false);
    // One finding for the call and one for the function that holds the text.
    assert_eq!(found["new_count"], 2, "{found}");
    let finding = &found["findings"][0];
    assert_eq!(finding["rule"], "raw-js");
    assert_eq!(finding["file"], "main.lina");
    assert_eq!(finding["line"], 4);
    assert_eq!(finding["def"], "main.lina::title");

    let (code, text, _) = lina(&dir, &["meta", "lint", "."]);
    assert_eq!(code, 1);
    assert!(text.starts_with("main.lina:4:"), "{text}");
    assert!(text.contains("[raw-js]"), "{text}");

    // A baseline keeps the count of each file. When the count grows, the
    // findings of that file are new.
    let (code, written) = json(
        &dir,
        &[
            "meta",
            "lint",
            ".",
            "--baseline",
            "js.baseline",
            "--write-baseline",
            "--json",
        ],
    );
    assert_eq!(code, 0, "{written}");
    assert_eq!(written["baseline_written"], true);
    assert_eq!(
        fs::read_to_string(dir.join("js.baseline")).unwrap(),
        "main.lina\t2\n"
    );
    let (code, kept) = json(
        &dir,
        &["meta", "lint", ".", "--baseline", "js.baseline", "--json"],
    );
    assert_eq!(code, 0, "{kept}");
    assert_eq!(kept["count"], 2);
    assert_eq!(kept["new_count"], 0);
    let more = format!("{MAIN}fn other() -> int {{ eval_js(\"window.name\") }}\n");
    fs::write(dir.join("main.lina"), more).unwrap();
    let (code, grown) = json(
        &dir,
        &["meta", "lint", ".", "--baseline", "js.baseline", "--json"],
    );
    assert_eq!(code, 1, "{grown}");
    assert_eq!(grown["new_count"], 4, "{grown}");

    // A rules file gives the list. Here main.lina must not call kit.lina.
    fs::write(dir.join("main.lina"), MAIN).unwrap();
    fs::create_dir_all(dir.join("rules")).unwrap();
    fs::write(dir.join("rules/layers.lina"), RULES).unwrap();
    let (code, layered) = json(
        &dir,
        &[
            "meta",
            "lint",
            "main.lina",
            "kit.lina",
            "--rules",
            "rules/layers.lina",
            "--json",
        ],
    );
    assert_eq!(code, 1, "{layered}");
    let rules: Vec<_> = layered["findings"]
        .as_array()
        .unwrap()
        .iter()
        .map(|f| f["rule"].as_str().unwrap())
        .collect();
    assert!(rules.contains(&"main-not-kit"), "{layered}");
    assert!(!rules.contains(&"raw-js"), "{layered}");

    let (code, missing) = json(
        &dir,
        &["meta", "lint", ".", "--rules", "rules/none.lina", "--json"],
    );
    assert_eq!(code, 2);
    assert_eq!(missing["ok"], false);
    let _ = fs::remove_dir_all(&dir);
}
