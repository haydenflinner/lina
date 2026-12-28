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
        "modules",
        "fns",
        "structs",
        "fields",
        "calls",
        "effects",
        "attrs",
        "machines",
        "machine_members",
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

const GATE: &str = "pub fn allow(n: int) -> bool { n < 1 }\n\
                    pub fn pick(xs: [int]) -> int! { xs[0] }\n";
const MODEL: &str = "use \"../core/gate\";\n\
                     use \"../core/gate\" as g;\n\
                     struct S { n: int }\n\
                     fn accepts(s: S) -> bool { g::allow(s.n - 5) }\n\
                     // r[verify demo.gate]\n\
                     machine Gate {\n    state: S\n    max_states: 8\n    \
                     init { S { n = 0 } }\n    \
                     step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                     invariant safe(s: S) -> bool { accepts(s) }\n    \
                     invariant hole(s: S) -> bool { f\"{allow(s.n - 5)}\" == \"true\" }\n    \
                     invariant sized(s: S) -> bool { [s.n].len() == 1 }\n    \
                     invariant idle(s: S) -> bool {\n        let x = pick([s.n])!\n        true\n    }\n}\n";
/// The swap file of the records review: the first `M` is in a block
/// comment for Lina, and the second `M` is code.
const SWAP: &str = "use \"../core/gate\";\nstruct S { n: int }\n# \"\n/* \"\n\
                    machine M {\n    state: S\n    init { S { n = 0 } }\n    \
                    step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                    invariant p(s: S) -> bool {\n        allow(s.n)\n    }\n}\n*/\n# /*\n\
                    machine M {\n    state: S\n    init { S { n = 0 } }\n    \
                    step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                    invariant p(s: S) -> bool {\n        true\n    }\n}\n# */\n";

// r[verify lina.meta.machines]
#[test]
fn meta_tables_list_each_machine_and_its_members() {
    let dir = project("machines");
    fs::create_dir_all(dir.join("core")).unwrap();
    fs::create_dir_all(dir.join("models")).unwrap();
    fs::write(dir.join("core/gate.lina"), GATE).unwrap();
    fs::write(dir.join("models/gate.test.lina"), MODEL).unwrap();
    fs::write(dir.join("models/swap.test.lina"), SWAP).unwrap();

    // One file: the paths are relative to the working folder.
    let (code, tables) = json(&dir, &["meta", "tables", "models/gate.test.lina"]);
    assert_eq!(code, 0);
    assert_eq!(tables["solved"], true);
    let machine = named(&tables["machines"], "name", "Gate");
    assert_eq!(machine["id"], "models/gate.test.lina::Gate");
    assert_eq!(machine["file"], "models/gate.test.lina");
    assert_eq!(machine["line"], 6);
    assert_eq!(machine["state"], "S");
    assert_eq!(machine["max_states"], 8);
    assert_eq!(machine["max_states_declared"], true);
    // No `max_depth:` clause: the default of Lina, and never 0.
    assert_eq!(machine["max_depth"], 64);
    assert_eq!(machine["max_depth_declared"], false);
    assert_eq!(machine["solved"], true);
    let members = tables["machine_members"].as_array().unwrap();
    let ids: Vec<&str> = members.iter().map(|m| m["id"].as_str().unwrap()).collect();
    assert_eq!(
        ids,
        [
            "models/gate.test.lina::Gate::init::init",
            "models/gate.test.lina::Gate::step::up",
            "models/gate.test.lina::Gate::invariant::safe",
            "models/gate.test.lina::Gate::invariant::hole",
            "models/gate.test.lina::Gate::invariant::sized",
            "models/gate.test.lina::Gate::invariant::idle",
        ]
    );
    for member in members {
        assert_eq!(member["machine"], "models/gate.test.lina::Gate");
    }
    let idle = named(&tables["machine_members"], "name", "idle");
    // The last line is the result, after a line that ends with `!`.
    assert_eq!(idle["constant_true"], true);
    assert_eq!(idle["reads_state"], true);
    assert_eq!(named(&tables["machine_members"], "name", "safe")["constant_true"], false);
    let callee = |caller: &str, name: &str| -> Value {
        let id = format!("models/gate.test.lina::{caller}");
        tables["calls"]
            .as_array()
            .unwrap()
            .iter()
            .find(|c| c["caller"] == id.as_str() && c["callee"] == name)
            .unwrap_or_else(|| panic!("no call {caller} -> {name}: {}", tables["calls"]))
            .clone()
    };
    // The member calls the helper, and the helper calls the production
    // function through an alias.
    assert_eq!(
        callee("Gate::invariant::safe", "accepts")["callee_id"],
        "models/gate.test.lina::accepts"
    );
    assert_eq!(callee("accepts", "g::allow")["callee_id"], "core/gate.lina::allow");
    // A call in the hole of an f-string is a call.
    assert_eq!(
        callee("Gate::invariant::hole", "allow")["callee_id"],
        "core/gate.lina::allow"
    );
    assert_eq!(
        callee("Gate::invariant::idle", "pick")["callee_id"],
        "core/gate.lina::pick"
    );
    // A method of the library is no definition of the workspace.
    assert_eq!(callee("Gate::invariant::sized", "len")["resolved"], false);

    // The text is the same each time.
    let (_, first, _) = lina(&dir, &["meta", "tables", "models"]);
    let (_, second, _) = lina(&dir, &["meta", "tables", "models"]);
    assert_eq!(first, second);

    let (code, rows) = json(
        &dir,
        &[
            "meta",
            "query",
            "machine_members",
            "--where",
            "kind=invariant",
            "--where",
            "constant_true=true",
            "--select",
            "id,reads_state",
            "models",
            "--json",
        ],
    );
    assert_eq!(code, 0);
    assert_eq!(rows["solved"], true);
    let ids: Vec<&str> = rows["rows"]
        .as_array()
        .unwrap()
        .iter()
        .map(|row| row["id"].as_str().unwrap())
        .collect();
    assert_eq!(
        ids,
        [
            "models/gate.test.lina::Gate::invariant::idle",
            "models/swap.test.lina::M::invariant::p",
        ]
    );

    // The swap file gives the machine that Lina runs, and no other.
    let (code, rows) = json(
        &dir,
        &["meta", "query", "machines", "models/swap.test.lina", "--json"],
    );
    assert_eq!(code, 0);
    assert_eq!(rows["count"], 1);
    assert_eq!(rows["rows"][0]["line"], 15);
    assert_eq!(rows["rows"][0]["solved"], true);
    let (_, calls) = json(
        &dir,
        &["meta", "query", "calls", "models/swap.test.lina", "--json"],
    );
    assert_eq!(calls["count"], 0, "{calls}");
    let (code, run) = json(&dir, &["test", "models/swap.test.lina", "--json"]);
    assert_eq!(code, 0, "{run}");

    // The tables read with no solve too, and say so.
    let (code, rows) = json(
        &dir,
        &["meta", "query", "machines", "models", "--no-solve", "--json"],
    );
    assert_eq!(code, 0);
    assert_eq!(rows["count"], 2);
    assert_eq!(rows["rows"][0]["solved"], false);

    // `std::meta` reads the printed text into typed rows.
    let (_, text, _) = lina(&dir, &["meta", "tables", "models"]);
    fs::write(
        dir.join("read.lina"),
        "use std::meta;\nuse std::sys;\n\
         let m = meta::load(sys::arg(1) ?? \"\")!\n\
         let gate = \"models/gate.test.lina::Gate\"\n\
         print(m.machines_of(gate)[0].max_states)\n\
         print(m.members(gate).len())\n\
         print(m.member(gate, \"invariant\", \"idle\")?.constant_true)\n\
         print(m.members_reaching(gate, \"core/gate.lina::allow\").join(\" \"))\n",
    )
    .unwrap();
    let (code, stdout, stderr) = lina(&dir, &["run", "read.lina", "--", text.trim()]);
    assert_eq!(code, 0, "{stdout} {stderr}");
    assert_eq!(
        stdout.lines().collect::<Vec<_>>(),
        [
            "8",
            "6",
            "true",
            "models/gate.test.lina::Gate::invariant::safe models/gate.test.lina::Gate::invariant::hole",
        ]
    );
    fs::remove_dir_all(dir).unwrap();
}

/// A model file in which a function has the name of the machine and
/// carries the spec link. `lina check` finds no error in it.
const CLASH: &str = "struct S { n: int }\n\
                     fn allow(n: int) -> bool { n < 9 }\n\
                     // r[verify model.sync]\n\
                     fn M() -> int { 1 }\n\n\
                     machine M {\n    state: S\n    max_states: 8\n    max_depth: 4\n    \
                     init { S { n = 0 } }\n    \
                     step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                     invariant p(s: S) -> bool { allow(s.n) }\n}\n";

// r[verify lina.meta.machines]
#[test]
fn meta_tables_give_the_kind_of_the_definition_of_a_spec_link() {
    let dir = project("def-kind");
    let links = |text: &str| -> Vec<(String, String, i64)> {
        fs::write(dir.join("clash.test.lina"), text).unwrap();
        let (code, _, stderr) = lina(&dir, &["check", "clash.test.lina"]);
        assert_eq!(code, 0, "{stderr}");
        let (code, tables) = json(&dir, &["meta", "tables", "clash.test.lina"]);
        assert_eq!(code, 0);
        assert_eq!(tables["solved"], true);
        assert_eq!(named(&tables["machines"], "name", "M")["id"], "clash.test.lina::M");
        tables["attrs"]
            .as_array()
            .unwrap()
            .iter()
            .filter(|a| a["name"] == "r.verify")
            .map(|a| {
                (
                    a["def"].as_str().unwrap().to_owned(),
                    a["def_kind"].as_str().unwrap().to_owned(),
                    a["line"].as_i64().unwrap(),
                )
            })
            .collect()
    };
    let id = "clash.test.lina::M".to_owned();
    // The function and the machine have one ID. The kind parts them.
    assert_eq!(links(CLASH), [(id.clone(), "fn".to_owned(), 3)]);
    let on_machine = CLASH
        .replace("// r[verify model.sync]\n", "")
        .replace("machine M {", "// r[verify model.sync]\nmachine M {");
    assert_eq!(links(&on_machine), [(id.clone(), "machine".to_owned(), 5)]);
    for (kind, item) in [("struct", "struct M { k: int }"), ("enum", "enum M { A, B }")] {
        let text = CLASH.replace("fn M() -> int { 1 }", item);
        assert_eq!(links(&text), [(id.clone(), kind.to_owned(), 3)], "{kind}");
    }
    // Each row of the table has the column.
    let (_, tables) = json(&dir, &["meta", "tables", "kit.lina"]);
    let step = named(&tables["attrs"], "name", "r.impl");
    assert_eq!(step["def"], "kit.lina::step");
    assert_eq!(step["def_kind"], "fn");
    let (_, rows) = json(
        &dir,
        &["meta", "query", "attrs", "--where", "def_kind=machine", "clash.test.lina", "--json"],
    );
    assert_eq!(rows["rows"].as_array().unwrap().len(), 0);
}
