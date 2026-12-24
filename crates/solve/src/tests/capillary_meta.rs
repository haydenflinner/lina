//! The relational tables over a checked workspace, and the module contract
//! archive that groups the same rows.

use crate::query::{
    QueryDb, Report,
    meta::{Cell, Filter, IFACE_SCHEMA, META_SCHEMA, TABLES, Tables, effect_names, looks_like_js},
};
use std::{collections::BTreeMap, path::PathBuf};

const TOOL: &str = "capillary-meta-test";

const KIT: &str = "// r[impl demo.kit.step]\n\
                   pub fn step(n: int) -> int {\n    let bump = 1\n    n + bump\n}\n\
                   fn fetch() -> int { net_get(); 7 }\n\
                   /// A point.\n\
                   pub struct Point { x: int, y: int }\n\
                   pub enum Shape { Dot, Box(int, int) }\n\
                   pact Area {\n    fn area(self) -> int;\n}\n\
                   impl Point {\n    pub fn sum(self) -> int { self.x + self.y }\n}\n";

const CLIENT: &str = "use \"kit\";\n\
                      pub fn price() -> int { step(2) }\n\
                      fn load() -> int { fetch() }\n\
                      fn probe(code: str, n: int) -> int { if code == \"\" { 0 } else { n } }\n\
                      fn page() -> int { probe(\"document.title\", 4) }\n\
                      const BASE: int = step(1);\n\
                      check price() == 3\n\
                      check load() == 7\n\
                      check page() == 4\n\
                      check BASE == 2\n";

/// The kit after a comment, a blank line and a local rename.
const KIT_RENAMED: &str = "// fees\npub fn step(n: int) -> int {\n    let extra = 1\n    \
                           n + extra\n}\n\nfn fetch() -> int { net_get(); 7 }\n";
/// A body edit that keeps the signature.
const KIT_BODY: &str = "pub fn step(n: int) -> int {\n    let bump = 1\n    bump + n\n}\n\
                        fn fetch() -> int { net_get(); 7 }\n";
const KIT_SHORT: &str = "pub fn step(n: int) -> int {\n    let bump = 1\n    n + bump\n}\n\
                         fn fetch() -> int { net_get(); 7 }\n";

/// The kit with a `needs` clause on the function that reaches the network.
fn kit_needs() -> String {
    KIT.replace("fn fetch() -> int {", "fn fetch() -> int needs { net } {")
}

fn native(
    name: &str,
    arity: usize,
    ret: Option<shared::Ty>,
    fx: shared::Fx,
) -> api::ApiFunction<()> {
    api::ApiFunction {
        name: name.into(),
        module: vec![],
        parameters: vec![Some(shared::Ty::Anon(0)); arity],
        param_dims: vec![None; arity],
        param_names: vec!["val".into(); arity],
        return_ty: ret,
        return_dim: None,
        effects: Some(fx),
        consumes: vec![false; arity],
        must_use: false,
        doc: String::new(),
        validate: None,
        src: None,
        call: (),
    }
}

fn test_library() -> api::Library<()> {
    let mut lib = api::Library::new();
    lib.function(native("__check_operand", 1, None, shared::Fx::empty()));
    lib.function(native(
        "panic",
        1,
        Some(shared::Ty::Never),
        shared::Fx::empty(),
    ));
    lib.function(native(
        "todo",
        0,
        Some(shared::Ty::Never),
        shared::Fx::empty(),
    ));
    lib.function(native(
        "net_get",
        0,
        Some(shared::Ty::Unit),
        shared::Fx::NET,
    ));
    lib
}

fn run(db: &mut QueryDb, kit: &str, client: &str) -> Report {
    let pages = BTreeMap::from([
        ("kit".to_string(), kit.to_string()),
        ("client".to_string(), client.to_string()),
    ]);
    db.pages(&["client".into()], &pages, &test_library(), 1)
}

fn tables(kit: &str, client: &str) -> (QueryDb, Tables) {
    let mut db = QueryDb::default();
    let report = run(&mut db, kit, client);
    assert!(report.artifact.is_some(), "{report:?}");
    let tables = db.meta(true);
    (db, tables)
}

fn store(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("capillary-meta-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir.join("cache").join("capillary.v1")
}

fn text(row: &[(&'static str, Cell)], column: &str) -> String {
    row.iter()
        .find(|(name, _)| *name == column)
        .map(|(_, cell)| cell.text())
        .unwrap_or_else(|| panic!("no column {column}"))
}

// r[verify lina.meta.tables]
#[test]
fn the_tables_list_modules_definitions_and_types() {
    let (db, t) = tables(KIT, CLIENT);
    assert!(t.solved);
    let files: Vec<_> = t.modules.iter().map(|m| m.file.as_str()).collect();
    assert_eq!(files, ["client", "kit"]);
    assert_eq!(t.modules[0].imports, ["kit"]);
    assert!(t.modules.iter().all(|m| m.solved && m.hash.len() == 64));

    let ids: Vec<_> = t
        .fns
        .iter()
        .filter(|f| f.kind != "check")
        .map(|f| f.id())
        .collect();
    assert_eq!(
        ids,
        [
            "client::load",
            "client::page",
            "client::price",
            "client::probe",
            "kit::Point::sum",
            "kit::fetch",
            "kit::step",
        ]
    );
    let price = t.fns.iter().find(|f| f.id() == "client::price").unwrap();
    assert!(price.public);
    assert_eq!((price.kind, price.line, price.col), ("fn", 2, 8));
    assert_eq!(price.ret, "int");
    assert_eq!(price.sig, "pub fn price() -> int");
    let probe = t.fns.iter().find(|f| f.id() == "client::probe").unwrap();
    assert!(!probe.public);
    assert_eq!(probe.params, "code: str, n: int");
    let sum = t.fns.iter().find(|f| f.id() == "kit::Point::sum").unwrap();
    assert_eq!(
        (sum.kind, sum.owner.as_str(), sum.name.as_str()),
        ("impl", "Point", "sum")
    );

    // The hash columns are the hashes of the session.
    let step = t.fns.iter().find(|f| f.id() == "kit::step").unwrap();
    assert_eq!(Some(step.alpha.clone()), db.structural_id("kit::step"));
    assert_eq!(step.sig_hash.len(), 64);
    assert_ne!(step.sig_hash, step.body_hash);

    let checks: Vec<_> = t.fns.iter().filter(|f| f.kind == "check").collect();
    assert_eq!(checks.len(), 4);
    assert!(
        checks
            .iter()
            .all(|c| c.file == "client" && c.key.starts_with("check@"))
    );
    assert!(checks.iter().any(|c| c.line == 7));

    let types: Vec<_> = t
        .structs
        .iter()
        .map(|s| (s.name.as_str(), s.kind, s.public))
        .collect();
    assert_eq!(
        types,
        [
            ("Area", "pact", false),
            ("Point", "struct", true),
            ("Shape", "enum", true)
        ]
    );
    let fields: Vec<_> = t
        .fields
        .iter()
        .map(|f| (f.owner.as_str(), f.name.as_str(), f.kind))
        .collect();
    assert_eq!(
        fields,
        [
            ("Area", "area", "fn"),
            ("Point", "x", "field"),
            ("Point", "y", "field"),
            ("Shape", "Dot", "variant"),
            ("Shape", "Box", "variant"),
        ]
    );
    let x = t.fields.iter().find(|f| f.name == "x").unwrap();
    assert_eq!(x.ty, "int");
    let boxed = t.fields.iter().find(|f| f.name == "Box").unwrap();
    assert_eq!(boxed.ty, "int, int");
}

// r[verify lina.meta.tables]
#[test]
fn the_call_table_has_the_edges_of_the_solver() {
    let (_, t) = tables(KIT, CLIENT);
    let edge = |caller: &str, callee: &str| {
        t.calls
            .iter()
            .find(|c| c.file == "client" && c.caller == caller && c.callee == callee)
            .unwrap_or_else(|| panic!("no call {caller} -> {callee}: {:?}", t.calls))
    };
    let step = edge("price", "step");
    assert!(step.resolved);
    assert_eq!(step.callee_id(), "kit::step");
    assert_eq!((step.line, step.col), (2, 25));
    assert_eq!(edge("load", "fetch").callee_id(), "kit::fetch");
    let probe = edge("page", "probe");
    assert_eq!(probe.callee_id(), "client::probe");
    assert_eq!(probe.str_args, 1);
    // The initializer of a constant is a call from the top level.
    let top = edge("", "step");
    assert_eq!(top.callee_id(), "kit::step");
    // A check calls the definition it reads.
    assert!(t.calls.iter().any(|c| {
        c.caller.starts_with("check@") && c.callee == "price" && c.callee_id() == "client::price"
    }));
    // A native is a call that no definition of the workspace resolves.
    let native = t
        .calls
        .iter()
        .find(|c| c.callee == "net_get")
        .expect("the call of the native");
    assert!(!native.resolved);
    assert_eq!(native.callee_id(), "");
}

// r[verify lina.meta.tables]
#[test]
fn the_effect_and_tag_tables_join_on_the_definition() {
    let rows = |t: &Tables| -> Vec<(String, String, &'static str, String)> {
        t.effects
            .iter()
            .map(|e| (e.file.clone(), e.def.clone(), e.kind, e.effect.clone()))
            .collect()
    };
    let row = |file: &str, def: &str, kind: &'static str| {
        (file.to_owned(), def.to_owned(), kind, "net".to_owned())
    };
    let (_, t) = tables(KIT, CLIENT);
    assert_eq!(
        rows(&t),
        [
            row("client", "load", "inferred"),
            row("kit", "fetch", "inferred")
        ]
    );
    let (_, t) = tables(&kit_needs(), CLIENT);
    assert_eq!(
        rows(&t),
        [
            row("client", "load", "inferred"),
            row("kit", "fetch", "declared"),
            row("kit", "fetch", "inferred"),
        ]
    );
    let link = t
        .attrs
        .iter()
        .find(|a| a.name == "r.impl")
        .expect("the spec link");
    assert_eq!(
        (
            link.file.as_str(),
            link.def.as_str(),
            link.args.as_str(),
            link.line
        ),
        ("kit", "step", "demo.kit.step", 1)
    );
    // The `needs` clause is in the effect table only.
    assert!(t.attrs.iter().all(|a| a.name != "needs"));
    let page = t.fns.iter().find(|f| f.id() == "client::page").unwrap();
    assert_eq!(page.js_strings, 1);
    let price = t.fns.iter().find(|f| f.id() == "client::price").unwrap();
    assert_eq!(price.js_strings, 0);
}

// r[verify lina.meta.iface]
#[test]
fn a_rename_keeps_the_structural_id_and_a_body_edit_changes_it() {
    let (_, base) = tables(KIT_SHORT, CLIENT);
    let (_, renamed) = tables(KIT_RENAMED, CLIENT);
    let (_, body) = tables(KIT_BODY, CLIENT);
    let step = |t: &Tables| {
        t.fns
            .iter()
            .find(|f| f.id() == "kit::step")
            .unwrap()
            .clone()
    };
    assert_eq!(step(&base).alpha, step(&renamed).alpha);
    assert_eq!(step(&base).line + 1, step(&renamed).line);
    assert_eq!(step(&base).sig_hash, step(&body).sig_hash);
    assert_ne!(step(&base).body_hash, step(&body).body_hash);
    assert_ne!(step(&base).alpha, step(&body).alpha);
    // A comment and a blank line keep the content hash of the module.
    let hash = |t: &Tables| {
        t.modules
            .iter()
            .find(|m| m.file == "kit")
            .unwrap()
            .hash
            .clone()
    };
    assert_ne!(hash(&base), hash(&body));
}

// r[verify lina.meta.iface]
#[test]
fn the_json_is_the_same_for_the_same_sources() {
    let (_, first) = tables(&kit_needs(), CLIENT);
    let (_, second) = tables(&kit_needs(), CLIENT);
    assert_eq!(first.json(), second.json());
    assert_eq!(first.iface_json(), second.iface_json());

    let json = first.json();
    assert!(
        json.starts_with(&format!(
            "{{\"schema\":\"{META_SCHEMA}\",\"solved\":true,\"modules\":["
        )),
        "{json}"
    );
    for table in TABLES {
        assert!(json.contains(&format!("\"{table}\":[")), "{table}: {json}");
    }
    assert!(!json.contains('\n'));
    assert!(json.contains("\"id\":\"kit::step\""));
    assert!(json.contains("\"callee_id\":\"kit::step\""));

    let iface = first.iface_json();
    assert!(
        iface.starts_with(&format!(
            "{{\"schema\":\"{IFACE_SCHEMA}\",\"solved\":true,\"modules\":["
        )),
        "{iface}"
    );
    assert!(iface.contains("\"module\":\"kit\""));
    assert!(iface.contains("\"needs\":[\"net\"]"), "{iface}");
    assert!(iface.contains("\"effects\":[\"net\"]"), "{iface}");
    assert!(iface.contains("\"calls\":[\"kit::step\"]"), "{iface}");
    assert!(
        iface.contains("\"name\":\"r.impl\",\"args\":\"demo.kit.step\""),
        "{iface}"
    );
    assert!(
        iface.contains("\"name\":\"Point\",\"kind\":\"struct\",\"public\":true"),
        "{iface}"
    );
    assert!(!iface.contains('\n'));
}

// r[verify lina.meta.tables]
#[test]
fn a_query_filters_rows_and_selects_columns() {
    let (_, t) = tables(KIT, CLIENT);
    let filters = [
        Filter::parse("file=kit").unwrap(),
        Filter::parse("public = true").unwrap(),
        Filter::parse("kind!=impl").unwrap(),
    ];
    let rows = t
        .query("fns", &filters, &["name".into(), "line".into()])
        .unwrap();
    assert_eq!(rows.len(), 1, "{rows:?}");
    assert_eq!(
        rows[0],
        [("name", Cell::Text("step".into())), ("line", Cell::Int(2))]
    );

    let near = t
        .query("calls", &[Filter::parse("callee_id~kit::").unwrap()], &[])
        .unwrap();
    assert!(near.len() >= 3, "{near:?}");
    assert!(near.iter().all(|row| text(row, "resolved") == "true"));
    assert_eq!(text(&near[0], "file"), "client");

    assert!(
        t.query("nope", &[], &[])
            .unwrap_err()
            .contains("no table `nope`")
    );
    let unknown = t.query("fns", &[Filter::parse("colour=red").unwrap()], &[]);
    assert!(unknown.unwrap_err().contains("no column `colour`"));
    let select = t.query("fns", &[], &["colour".into()]);
    assert!(select.unwrap_err().contains("no column `colour`"));
    assert!(Filter::parse("public").is_err());
    assert!(Filter::parse("=true").is_err());
    for table in TABLES {
        assert!(t.rows(table).is_some());
    }
}

// r[verify lina.meta.tables]
#[test]
fn a_failed_solve_keeps_the_syntactic_rows() {
    let mut db = QueryDb::default();
    let broken = "use \"kit\";\npub fn price() -> int { \"three\" }\n";
    let report = run(&mut db, KIT, broken);
    assert!(report.artifact.is_none(), "{report:?}");
    let t = db.meta(report.artifact.is_some());
    assert!(!t.solved);
    assert!(t.json().contains("\"solved\":false"));
    let price = t.fns.iter().find(|f| f.id() == "client::price").unwrap();
    assert_eq!(price.ret, "int");
    assert!(
        t.effects.iter().all(|e| e.kind == "declared"),
        "{:?}",
        t.effects
    );
}

// r[verify lina.meta.tables]
#[test]
fn a_warm_session_keeps_the_inferred_effects() {
    let path = store("effects");
    let (mut db, _) = QueryDb::load(&path, TOOL);
    let report = run(&mut db, KIT, CLIENT);
    assert!(report.artifact.is_some(), "{report:?}");
    let cold = db.meta(true);
    db.save(&path, TOOL).unwrap();

    let (mut db, state) = QueryDb::load(&path, TOOL);
    assert!(state.hit);
    let report = run(&mut db, KIT, CLIENT);
    assert!(report.stats.checked.is_empty(), "{report:?}");
    let warm = db.meta(report.artifact.is_some());
    assert_eq!(warm.effects, cold.effects);
    assert_eq!(warm.calls, cold.calls);
    assert_eq!(warm.json(), cold.json());
    let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
}

// r[verify lina.meta.lint]
#[test]
fn a_javascript_string_is_recognized() {
    assert!(looks_like_js("document.title"));
    assert!(looks_like_js("window.__lit.page()"));
    assert!(looks_like_js("() => { return 1 }"));
    assert!(looks_like_js("async () => { await tick() }"));
    assert!(!looks_like_js("#save"));
    assert!(!looks_like_js("a => b"));
    assert!(!looks_like_js("the window is open"));
}

#[test]
fn effect_names_follow_the_bit_order() {
    assert!(effect_names(shared::Fx::empty()).is_empty());
    assert_eq!(
        effect_names(shared::Fx::NET | shared::Fx::DOC),
        ["doc", "net"]
    );
    assert!(effect_names(shared::Fx::all()).contains(&"unaudited"));
}

#[test]
fn rows_of_other_modules_can_be_dropped_and_renamed() {
    let (_, mut t) = tables(KIT, CLIENT);
    t.retain_files(|file| file == "client");
    assert_eq!(t.modules.len(), 1);
    assert!(t.fns.iter().all(|f| f.file == "client"));
    assert!(t.structs.is_empty());
    t.rename_files(|file| format!("src/{file}.lina"));
    assert_eq!(t.modules[0].file, "src/client.lina");
    assert_eq!(t.modules[0].imports, ["src/kit.lina"]);
    let step = t.calls.iter().find(|c| c.caller == "price").unwrap();
    assert_eq!(step.callee_id(), "src/kit.lina::step");
    let mut both = Tables {
        solved: true,
        ..Tables::default()
    };
    both.merge(t.clone());
    both.merge(t);
    both.sort();
    assert_eq!(both.modules.len(), 1);
    assert_eq!(both.fns.iter().filter(|f| f.key == "price").count(), 1);
}

const FILE_KIT: &str = "fn step(n: int) -> int {\n    let bump = 1\n    n + bump\n}\n\
                        fn double(n: int) -> int { n * 2 }\n";
const FILE_MAIN: &str = "use \"./kit\";\nfn price() -> int { step(2) }\n\
                         fn fee() -> int { double(3) }\n\
                         check price() == 3\ncheck fee() == 6\n";

/// A folder with `kit.lina` and `main.lina`, and the two paths.
fn workspace(name: &str) -> (PathBuf, PathBuf, PathBuf) {
    let dir = std::env::temp_dir().join(format!("capillary-meta-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(dir.join("kit.lina"), FILE_KIT).unwrap();
    std::fs::write(dir.join("main.lina"), FILE_MAIN).unwrap();
    let dir = dir.canonicalize().unwrap();
    (dir.clone(), dir.join("kit.lina"), dir.join("main.lina"))
}

fn named<'a>(names: &'a [String], part: &str) -> Vec<&'a String> {
    names.iter().filter(|n| n.contains(part)).collect()
}

// r[verify lina.test.mutate]
#[test]
fn an_overlay_is_one_mutant_and_only_the_reached_checks_run_again() {
    let (dir, kit, main) = workspace("overlay");
    let lib = test_library();
    let mut db = QueryDb::default();
    let base = db.files(std::slice::from_ref(&main), &lib, 1);
    assert!(base.artifact.is_some(), "{base:?}");
    assert_eq!(base.stats.rerun_checks.len(), 2, "{base:?}");
    db.record_checks(base.stats.rerun_checks.iter().map(|n| (n.as_str(), true)));

    // A mutant of the kit: only the check that reaches `step` runs again.
    let mutant = FILE_KIT.replace("n + bump", "n - bump");
    db.set_overlay(&kit, Some(mutant)).unwrap();
    let report = db.files(std::slice::from_ref(&main), &lib, 1);
    assert!(report.artifact.is_some(), "{report:?}");
    assert_eq!(report.stats.rerun_checks.len(), 1, "{report:?}");
    assert_eq!(named(&report.stats.rerun_checks, "price").len(), 1);
    assert_eq!(named(&report.stats.reused_checks, "fee").len(), 1);
    // The file on disk did not change.
    assert_eq!(std::fs::read_to_string(&kit).unwrap(), FILE_KIT);

    // A mutant of the entry file, after the kit is the file again.
    db.set_overlay(&kit, None).unwrap();
    let mutant = FILE_MAIN.replace("double(3)", "double(4)");
    db.set_overlay(&main, Some(mutant)).unwrap();
    let report = db.files(std::slice::from_ref(&main), &lib, 1);
    assert_eq!(
        named(&report.stats.rerun_checks, "fee").len(),
        1,
        "{report:?}"
    );
    assert_eq!(
        named(&report.stats.reused_checks, "price").len(),
        1,
        "{report:?}"
    );

    // A mutant that does not check has no artifact.
    let broken = FILE_MAIN.replace("double(3)", "\"three\"");
    db.set_overlay(&main, Some(broken)).unwrap();
    assert!(
        db.files(std::slice::from_ref(&main), &lib, 1)
            .artifact
            .is_none()
    );

    // Without an overlay each pass is valid again.
    db.set_overlay(&main, None).unwrap();
    let report = db.files(std::slice::from_ref(&main), &lib, 1);
    assert!(report.stats.rerun_checks.is_empty(), "{report:?}");
    assert_eq!(report.stats.reused_checks.len(), 2, "{report:?}");
    assert!(db.set_overlay(&dir.join("none.lina"), None).is_err());
    let _ = std::fs::remove_dir_all(dir);
}

// r[verify lina.meta.tables]
#[test]
fn a_scan_follows_imports_without_a_solve() {
    let (dir, kit, main) = workspace("scan");
    let mut db = QueryDb::default();
    let report = db.scan(std::slice::from_ref(&main));
    assert!(report.diagnostics.is_empty(), "{report:?}");
    let t = db.meta(false);
    let name = |path: &PathBuf| path.to_string_lossy().into_owned();
    let files: Vec<_> = t.modules.iter().map(|m| m.file.clone()).collect();
    assert_eq!(files, [name(&kit), name(&main)]);
    let entry = t.modules.iter().find(|m| m.file == name(&main)).unwrap();
    assert_eq!(entry.imports, [name(&kit)]);
    let call = t.calls.iter().find(|c| c.callee == "step").unwrap();
    assert_eq!(call.callee_id(), format!("{}::step", name(&kit)));
    assert!(t.effects.is_empty());
    assert!(!db.scan(&[dir.join("none.lina")]).diagnostics.is_empty());
    let _ = std::fs::remove_dir_all(dir);
}

// r[verify lina.test.deny-todo]
#[test]
fn a_hole_is_a_call_of_todo_that_no_definition_resolves() {
    let kit = "pub fn later(n: int) -> int { todo() }\npub fn step(n: int) -> int { n + 1 }\n";
    let client = "use \"kit\";\npub fn price() -> int { step(2) }\n";
    let mut db = QueryDb::default();
    let pages = BTreeMap::from([
        ("kit".to_string(), kit.to_string()),
        ("client".to_string(), client.to_string()),
    ]);
    let report = db.pages(&["client".into(), "kit".into()], &pages, &test_library(), 1);
    assert!(report.artifact.is_some(), "{report:?}");
    let t = db.meta(true);
    let holes = t.holes();
    assert_eq!(holes.len(), 1, "{holes:?}");
    assert_eq!(
        (
            holes[0].file.as_str(),
            holes[0].caller.as_str(),
            holes[0].callee.as_str()
        ),
        ("kit", "later", "todo")
    );
    assert_eq!((holes[0].line, holes[0].col), (1, 31));

    // A snippet with no file. A function of the source named `todo` is
    // not a hole, and `unimplemented` is one.
    let mut db = QueryDb::default();
    db.scan_source(
        "<eval>",
        "fn todo() -> int { 1 }\nfn a() -> int { todo() }\nfn b() -> int {\n    unimplemented()\n}\n",
    );
    let t = db.meta(false);
    let holes = t.holes();
    assert_eq!(holes.len(), 1, "{holes:?}");
    assert_eq!(
        (holes[0].callee.as_str(), holes[0].line, holes[0].col),
        ("unimplemented", 4, 5)
    );
    assert_eq!(holes[0].file, "<eval>");
}

// r[verify lina.test.only]
#[test]
fn the_checks_that_reach_a_function_are_found_through_the_call_table() {
    let (_, t) = tables(KIT, CLIENT);
    let names = |name: &str| -> Vec<String> {
        t.checks_reaching(name)
            .unwrap_or_else(|| panic!("no function {name}"))
            .into_iter()
            .collect()
    };
    assert_eq!(names("step"), ["price() == 3"]);
    assert_eq!(names("fetch"), ["load() == 7"]);
    assert_eq!(names("kit::fetch"), ["load() == 7"]);
    assert_eq!(names("probe"), ["page() == 4"]);
    // No check calls the method.
    assert!(names("Point::sum").is_empty());
    assert!(t.checks_reaching("nope").is_none());
    assert!(t.checks_reaching("check@7:7").is_none());
    let price = t.named("price");
    assert_eq!(price.len(), 1);
    assert_eq!((price[0].line, price[0].end_line), (2, 2));
    let step = t.named("kit::step");
    assert_eq!((step[0].line, step[0].end_line), (2, 5));
}

/// Production code for a model: a function, and a method that calls it.
const GATE: &str = "pub fn allow(n: int) -> bool { n < 1 }\n\
                    pub struct Gate { limit: int }\n\
                    impl Gate {\n    pub fn open(self, n: int) -> bool { allow(n - self.limit) }\n}\n";

const STATE: &str = "struct S { n: int, x: bool, y: bool, a: bool, b: bool }\n";

const START: &str = "S { n = 0, x = false, y = true, a = false, b = false }";

/// A model file with one machine `M`. Each property is an invariant with
/// the state parameter `s`.
fn model(head: &str, props: &[(&str, &str)]) -> String {
    let mut out = format!(
        "{head}{STATE}machine M {{\n    state: S\n    init {{ {START} }}\n    \
         step up(s: S) -> S {{ if s.n < 2 {{ s.n += 1; }} s }}\n"
    );
    for (name, body) in props {
        out.push_str(&format!(
            "    invariant {name}(s: S) -> bool {{ {body} }}\n"
        ));
    }
    out.push_str("}\n");
    out
}

fn member<'a>(t: &'a Tables, name: &str) -> &'a crate::query::meta::MemberRow {
    t.machine_members
        .iter()
        .find(|m| m.name == name)
        .unwrap_or_else(|| panic!("no member {name}: {:?}", t.machine_members))
}

/// The callee IDs of the calls of one member, in the order of the rows.
/// An unresolved call is the name with a `?`.
fn member_calls(t: &Tables, name: &str) -> Vec<String> {
    let key = member(t, name).key();
    t.calls
        .iter()
        .filter(|c| c.caller == key)
        .map(|c| {
            if c.resolved {
                c.callee_id()
            } else {
                format!("{}?", c.callee)
            }
        })
        .collect()
}

// r[verify lina.meta.machines]
#[test]
fn a_machine_is_a_row_and_each_member_is_a_row() {
    let client = "use \"kit\";\n\
                  struct S { n: int }\n\
                  // r[verify demo.gate]\n\
                  machine Bounded {\n    state: S\n    max_states: 32\n    max_depth: 12\n    \
                  init { S { n = 0 } }\n    init { S { n = 1 } }\n    init high { S { n = 2 } }\n    \
                  step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                  invariant safe(s: S) -> bool { allow(s.n - 5) }\n    \
                  eventually done(s: S) -> bool { s.n >= 2 }\n}\n\
                  machine Free {\n    state: S\n    init { S { n = 0 } }\n    \
                  step up(s: S) -> S { if s.n < 1 { s.n += 1; } s }\n    \
                  step safe(s: S) -> S { s }\n    \
                  invariant safe(s: S) -> bool { s.n <= 1 }\n}\n";
    let (db, t) = tables(GATE, client);
    assert!(db.solve_passed());
    let rows = t.rows("machines").unwrap();
    assert_eq!(rows.len(), 2);
    let bounded = &rows[0];
    assert_eq!(text(bounded, "id"), "client::Bounded");
    assert_eq!(text(bounded, "file"), "client");
    assert_eq!(text(bounded, "name"), "Bounded");
    assert_eq!((text(bounded, "line"), text(bounded, "col")), ("4".into(), "9".into()));
    assert_eq!(text(bounded, "state"), "S");
    assert_eq!(text(bounded, "max_states"), "32");
    assert_eq!(text(bounded, "max_depth"), "12");
    assert_eq!(text(bounded, "max_states_declared"), "true");
    assert_eq!(text(bounded, "max_depth_declared"), "true");
    assert_eq!(text(bounded, "solved"), "true");
    // A machine with no bound has the bounds that Lina uses, and never 0.
    let free = &rows[1];
    assert_eq!(text(free, "max_states"), parse::DEFAULT_MAX_STATES.to_string());
    assert_eq!(text(free, "max_depth"), parse::DEFAULT_MAX_DEPTH.to_string());
    assert_eq!(text(free, "max_states"), "4096");
    assert_eq!(text(free, "max_depth"), "64");
    assert_eq!(text(free, "max_states_declared"), "false");
    assert_eq!(text(free, "max_depth_declared"), "false");

    let members = t.query(
        "machine_members",
        &[Filter::parse("machine=client::Bounded").unwrap()],
        &[],
    );
    let members = members.unwrap();
    let ids: Vec<_> = members.iter().map(|row| text(row, "id")).collect();
    // An init with no label has the name that Lina gives it.
    assert_eq!(
        ids,
        [
            "client::Bounded::init::init",
            "client::Bounded::init::init_1",
            "client::Bounded::init::high",
            "client::Bounded::step::up",
            "client::Bounded::invariant::safe",
            "client::Bounded::eventually::done",
        ]
    );
    let kinds: Vec<_> = members.iter().map(|row| text(row, "kind")).collect();
    assert_eq!(kinds, ["init", "init", "init", "step", "invariant", "eventually"]);
    let safe = &members[4];
    assert_eq!(text(safe, "name"), "safe");
    assert_eq!((text(safe, "line"), text(safe, "col")), ("12".into(), "15".into()));
    assert_eq!(text(safe, "reads_state"), "true");
    assert_eq!(text(safe, "constant_true"), "false");
    // An init has no state parameter.
    assert_eq!(text(&members[0], "reads_state"), "false");
    // A step and a property of one name are two members with two IDs.
    let free: Vec<_> = t
        .machine_members
        .iter()
        .filter(|m| m.machine == "Free" && m.name == "safe")
        .map(|m| m.id())
        .collect();
    assert_eq!(free, ["client::Free::step::safe", "client::Free::invariant::safe"]);
    // The call of a member is a row of `calls` with the member as caller.
    let call = t
        .calls
        .iter()
        .find(|c| c.caller == "Bounded::invariant::safe")
        .expect("the call of the invariant");
    assert_eq!(call.callee_id(), "kit::allow");
    assert_eq!((call.line, call.col), (12, 36));
    // The spec link before the machine is a tag of the machine.
    assert!(t.attrs.iter().any(|a| {
        a.def == "Bounded" && a.name == "r.verify" && a.args == "demo.gate"
    }));
    let json = t.json();
    assert!(json.contains("\"machines\":[{\"id\":\"client::Bounded\""), "{json}");
    assert!(json.contains("\"machine\":\"client::Bounded\",\"id\":\"client::Bounded::init::init\""));
    for table in ["machines", "machine_members"] {
        assert!(TABLES.contains(&table));
    }
}

// r[verify lina.meta.machines]
#[test]
fn a_member_call_has_the_edge_of_the_solver() {
    let head = "use \"kit\";\nuse \"kit\" as k;\n\
                fn helper(s: S) -> bool { k::allow(s.n) }\n\
                fn twice(s: S) -> bool { helper(s) && helper(s) }\n";
    let client = model(
        head,
        &[
            ("direct", "allow(s.n) || s.n > 0"),
            ("alias", "k::allow(s.n) || s.n > 0"),
            ("through", "twice(s) || s.n > 0"),
            ("method", "Gate { limit = 5 }.open(s.n)"),
            // A local with the name of the production function is not it.
            ("local", "let allow = |n: int| n >= 0; allow(s.n)"),
            ("in_text", "\"allow(s.n)\" != \"\" && s.n >= 0"),
            ("native", "net_get(); s.n >= 0"),
        ],
    );
    let (_, t) = tables(GATE, &client);
    assert!(t.machines[0].solved);
    assert_eq!(member_calls(&t, "direct"), ["kit::allow"]);
    assert_eq!(member_calls(&t, "alias"), ["kit::allow"]);
    assert_eq!(member_calls(&t, "through"), ["client::twice"]);
    assert_eq!(member_calls(&t, "method"), ["kit::Gate::open"]);
    assert_eq!(member_calls(&t, "local"), ["allow?"]);
    assert_eq!(member_calls(&t, "in_text"), Vec::<String>::new());
    assert_eq!(member_calls(&t, "native"), ["net_get?"]);
    // The path from a member goes on through the rows of the functions.
    let callees = |caller: &str| -> Vec<String> {
        let mut out: Vec<_> = t
            .calls
            .iter()
            .filter(|c| c.caller == caller && c.resolved)
            .map(|c| c.callee_id())
            .collect();
        out.dedup();
        out
    };
    assert_eq!(callees("twice"), ["client::helper"]);
    assert_eq!(callees("helper"), ["kit::allow"]);
    // The rows of the functions did not change: no function has a row for
    // a member, and a member is no row of `fns`.
    assert!(t.fns.iter().all(|f| !f.key.starts_with("M::")));
}

// r[verify lina.meta.machines]
#[test]
fn reads_state_is_the_parameter_and_not_a_local_of_its_name() {
    let client = model(
        "use \"kit\";\nfn fixed(n: int) -> bool { n >= 0 }\n",
        &[
            ("field", "s.n >= 0"),
            ("passed", "allow(s.n) || true"),
            ("whole", "s == s"),
            ("in_closure", "let low = |n: int| n <= s.n; low(0)"),
            ("none", "fixed(3)"),
            ("shadow", &format!("let s = {START}; s.n == 0")),
            ("closure_param", "let low = |s: int| s >= 0; low(3)"),
            ("before_shadow", &format!("let n = s.n; let s = {START}; s.n == n")),
        ],
    );
    let (_, t) = tables(GATE, &client);
    assert!(t.machines[0].solved);
    for name in ["field", "passed", "whole", "in_closure", "before_shadow"] {
        assert!(member(&t, name).reads_state, "{name}");
    }
    for name in ["none", "shadow", "closure_param"] {
        assert!(!member(&t, name).reads_state, "{name}");
    }
    assert!(member(&t, "up").reads_state);
    assert!(!member(&t, "init").reads_state);
}

/// The `constant_true` of one property body, from the parser alone.
fn constant_true(body: &str) -> bool {
    let mut db = QueryDb::default();
    db.scan_source("model", &model("", &[("p", body)]));
    let t = db.meta(false);
    assert_eq!(t.machines.len(), 1, "{body}");
    member(&t, "p").constant_true
}

// r[verify lina.meta.machines]
#[test]
fn constant_true_reads_the_tree_of_the_parser() {
    for body in [
        "true",
        "(true)",
        "!false",
        "not false",
        "!!true",
        "true || s.x",
        "s.x || true",
        "s.x || !s.x",
        "!s.x || s.x",
        "s.x or not s.x",
        "s.y || s.x || !s.y",
        "(s.x) || !(s.x)",
        "s.a == s.a",
        "s.n <= s.n",
        "s.n >= s.n",
        "s.t.b == s.t.b",
        "s.xs[0] == s.xs[0]",
        "1 < 2",
        "3 == 3",
        "true && !false",
        "if s.x { true } else { !false }",
        "if true { true } else { s.x }",
        "{ true }",
        "return true",
        "let x = s.n; return true;",
        "let x = s.n; true",
        // A line end parts the statements: the result is the last line.
        "let x = s.n\n        true",
        "let x = s.n\n        !false",
        "let x = pick([s.n])!\n        true",
        "let x = pick([s.n])?\n        !false",
        "if s.n > 5 { return true; } true",
    ] {
        assert!(constant_true(body), "`{body}` is constant true");
    }
    for body in [
        "false",
        "!true",
        "s.x",
        "s.n >= 0",
        "false || s.a",
        "true && s.x",
        "s.x || !s.y",
        "s.x && !s.x",
        "s.a != s.a",
        "s.n < s.n",
        "2 < 1",
        "1.5 == 1.5",
        // `!` binds to the operand after it, and `&&` binds before `||`.
        "(!s.x && s.y) || (s.x && s.y)",
        "!s.x && s.y || s.x && s.y",
        "not s.x and s.y or s.x and s.y",
        "!s.a == s.b || s.a == s.b",
        "!s.a.b || s.a",
        "!s.ok(1) || s.ok(1) && s.y",
        // A call can change the state, so two calls are not one operand.
        "s.ok(1) || !s.ok(1)",
        "allow(s.n) == allow(s.n)",
        // No binding is followed.
        "let t = s.n >= 0 || true; t",
        // Each `return` must show the constant too.
        "if s.n > 5 { return false; } true",
        "if s.n > 5 { return s.x; } true",
        "s.xs.all(|v| { return false; }) || true",
        "if s.x { true } else { false }",
        "if s.x { true }",
        "let x = s.n; true;",
        "match s.x { true => true, false => true }",
    ] {
        assert!(!constant_true(body), "`{body}` is not constant true");
    }
    // A step and an init are not properties.
    let mut db = QueryDb::default();
    db.scan_source("model", "machine M {\n    state: bool\n    init { true }\n    \
                             step keep(s: bool) -> bool { true }\n}\n");
    let t = db.meta(false);
    assert!(t.machine_members.iter().all(|m| !m.constant_true));
}

/// The swap file of the records review: Lina reads `#` to the end of the
/// line as a comment, so the first `M` is in a block comment and the second
/// `M` is code.
const SWAP: &str = "use \"kit\";\nstruct S { n: int }\n// r[verify demo.swap]\n# \"\n/* \"\n\
                    machine M {\n    state: S\n    max_states: 8\n    max_depth: 4\n    \
                    init { S { n = 0 } }\n    \
                    step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                    invariant p(s: S) -> bool {\n        allow(s.n)\n    }\n}\n*/\n# /*\n\
                    machine M {\n    state: S\n    max_states: 8\n    max_depth: 4\n    \
                    init { S { n = 0 } }\n    \
                    step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                    invariant p(s: S) -> bool {\n        true\n    }\n}\n# */\n";

// r[verify lina.meta.machines]
#[test]
fn only_the_machine_that_lina_runs_is_a_row() {
    let (_, t) = tables(GATE, SWAP);
    assert_eq!(t.machines.len(), 1, "{:?}", t.machines);
    let m = &t.machines[0];
    assert_eq!((m.name.as_str(), m.line), ("M", 18));
    assert!(m.solved);
    let p = member(&t, "p");
    assert_eq!(p.line, 24);
    assert!(p.constant_true && !p.reads_state);
    assert_eq!(member_calls(&t, "p"), Vec::<String>::new());
    // The model file has no call of the production function.
    assert!(t.calls.iter().all(|c| c.file != "client"), "{:?}", t.calls);

    // A machine in a line comment, a block comment, a string or an island
    // of prose is text and no row.
    let hidden = "struct S { n: int }\n\
                  // machine InLine { state: S init { S { n = 0 } } }\n\
                  /* machine InBlock { state: S init { S { n = 0 } } } /* nested */ */\n\
                  # machine InHash { state: S init { S { n = 0 } } }\n\
                  const TEXT: str = \"machine InText { state: S }\";\n\
                  ```\nmachine InProse { state: S init { S { n = 0 } } }\n```\n\
                  machine Real {\n    state: S\n    init { S { n = 0 } }\n    \
                  step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n}\n";
    for solve in [false, true] {
        let mut db = QueryDb::default();
        if solve {
            let report = run(&mut db, GATE, hidden);
            assert!(report.artifact.is_some(), "{report:?}");
        } else {
            db.scan_source("client", hidden);
        }
        let t = db.meta(db.solve_passed());
        let names: Vec<_> = t.machines.iter().map(|m| m.name.as_str()).collect();
        assert_eq!(names, ["Real"], "solve={solve}");
        assert_eq!(t.machines[0].solved, solve);
    }
}

// r[verify lina.meta.machines]
#[test]
fn a_failed_solve_gives_the_syntax_reading_and_says_so() {
    let good = model(
        "use \"kit\";\n",
        &[
            ("local", "let allow = |n: int| n >= 0; allow(s.n)"),
            ("shadow", &format!("let s = {START}; s.n == 0")),
        ],
    );
    let mut db = QueryDb::default();
    assert!(run(&mut db, GATE, &good).artifact.is_some());
    let t = db.meta(db.solve_passed());
    assert!(t.solved && t.machines[0].solved);
    assert_eq!(member_calls(&t, "local"), ["allow?"]);
    assert!(!member(&t, "shadow").reads_state);

    // The same machine with a property that does not check.
    let broken = good.replace("s.n == 0", "s.n == 0 && s.n");
    assert_ne!(broken, good);
    let report = run(&mut db, GATE, &broken);
    assert!(report.artifact.is_none(), "{report:?}");
    assert!(!db.solve_passed());
    let t = db.meta(db.solve_passed());
    assert!(!t.solved);
    assert!(!t.machines[0].solved);
    assert!(t.json().contains("\"solved\":false}],\"machine_members\""));
    // The rows are whole, and they read names: the facts of the older
    // solve do not stand in for them.
    assert_eq!(member_calls(&t, "local"), ["kit::allow"]);
    assert!(member(&t, "shadow").reads_state);

    // A scan has no solve.
    let mut db = QueryDb::default();
    db.scan_source("client", &good);
    assert!(!db.solve_passed());
    assert!(!db.meta(false).machines[0].solved);

    // The repair is solved again.
    let mut db = QueryDb::default();
    assert!(run(&mut db, GATE, &broken).artifact.is_none());
    assert!(run(&mut db, GATE, &good).artifact.is_some());
    assert!(db.meta(db.solve_passed()).machines[0].solved);
}

// r[verify lina.meta.machines]
// r[verify lina.meta.tables]
#[test]
fn a_function_that_calls_itself_keeps_the_rows_of_the_solve() {
    // `depth` calls itself. The session gives no artifact for that, and
    // the program checks.
    let head = "use \"kit\";\n\
                fn depth(n: int) -> int { if n <= 0 { 0 } else { 1 + depth(n - 1) } }\n\
                fn ok(s: S) -> bool { let allow = |n: int| n >= 0; allow(depth(s.n)) }\n\
                fn load() -> int { fetch(); depth(1) }\n";
    let client = model(
        head,
        &[
            ("p", "ok(s)"),
            ("q", "allow(depth(s.n)) || s.n > 0"),
            ("local", "let allow = |n: int| n >= 0; allow(s.n)"),
        ],
    );
    let kit = format!("{GATE}pub fn fetch() -> int {{ net_get(); 7 }}\n");
    let mut db = QueryDb::default();
    let report = run(&mut db, &kit, &client);
    assert!(report.artifact.is_none(), "{report:?}");
    assert!(report.diagnostics.iter().all(|d| d.code == "definition-cycle"));
    assert_eq!(report.stats.cycles, 1);
    assert!(db.solve_passed());
    let t = db.meta(db.solve_passed());
    assert!(t.solved && t.machines[0].solved);
    assert_eq!(member_calls(&t, "p"), ["client::ok"]);
    assert_eq!(member_calls(&t, "q"), ["kit::allow", "client::depth"]);
    assert_eq!(member_calls(&t, "local"), ["allow?"]);
    // The rows of the functions are the edges of the solver too: the
    // local `allow` of `ok` is not the production function.
    let edge = |caller: &str, callee: &str| {
        t.calls
            .iter()
            .find(|c| c.caller == caller && c.callee == callee)
            .unwrap_or_else(|| panic!("no call {caller} -> {callee}"))
    };
    assert!(!edge("ok", "allow").resolved);
    assert_eq!(edge("ok", "depth").callee_id(), "client::depth");
    assert_eq!(edge("depth", "depth").callee_id(), "client::depth");
    assert!(t.effects.iter().any(|e| {
        e.def == "load" && e.kind == "inferred" && e.effect == "net"
    }));

    // The next revision with no cycle publishes as before.
    let plain = client.replace("1 + depth(n - 1)", "1");
    let report = run(&mut db, &kit, &plain);
    assert!(report.artifact.is_some(), "{report:?}");
    let t = db.meta(db.solve_passed());
    assert!(t.solved && t.machines[0].solved);
    assert!(t.calls.iter().all(|c| !(c.caller == "depth" && c.callee == "depth")));
    assert!(!edge_resolved(&t, "ok", "allow"));
}

fn edge_resolved(t: &Tables, caller: &str, callee: &str) -> bool {
    t.calls
        .iter()
        .any(|c| c.caller == caller && c.callee == callee && c.resolved)
}

// r[verify lina.meta.machines]
#[test]
fn a_warm_session_keeps_the_machine_rows() {
    let client = model(
        "use \"kit\";\n",
        &[
            ("direct", "allow(s.n) || s.n > 0"),
            ("local", "let allow = |n: int| n >= 0; allow(s.n)"),
            ("shadow", &format!("let s = {START}; s.n == 0")),
        ],
    );
    let path = store("machines");
    let (mut db, _) = QueryDb::load(&path, TOOL);
    assert!(run(&mut db, GATE, &client).artifact.is_some());
    let cold = db.meta(db.solve_passed());
    assert!(cold.machines[0].solved);
    db.save(&path, TOOL).unwrap();

    let (mut db, state) = QueryDb::load(&path, TOOL);
    assert!(state.hit);
    // A store is no solve of this revision.
    assert!(!db.solve_passed());
    let report = run(&mut db, GATE, &client);
    assert!(report.stats.checked.is_empty(), "{report:?}");
    let warm = db.meta(db.solve_passed());
    assert_eq!(warm.machines, cold.machines);
    assert_eq!(warm.machine_members, cold.machine_members);
    assert_eq!(warm.calls, cold.calls);
    assert_eq!(member_calls(&warm, "local"), ["allow?"]);
    assert!(!member(&warm, "shadow").reads_state);
    // A comment and a blank line move the text and keep the rows solved.
    let moved = format!("// a note\n\n{client}");
    let report = run(&mut db, GATE, &moved);
    assert!(report.artifact.is_some(), "{report:?}");
    let t = db.meta(db.solve_passed());
    assert!(t.machines[0].solved);
    assert_eq!(member_calls(&t, "direct"), ["kit::allow"]);
    assert_eq!(member_calls(&t, "local"), ["allow?"]);
    assert_eq!(member(&t, "direct").line, member(&cold, "direct").line + 2);
    let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
}

// r[verify lina.meta.machines]
#[test]
fn machine_rows_follow_the_files_of_the_tables() {
    let client = model("use \"kit\";\n", &[("direct", "allow(s.n) || s.n > 0")]);
    let (_, mut t) = tables(GATE, &client);
    t.rename_files(|name| format!("src/{name}.lina"));
    assert_eq!(t.machines[0].id(), "src/client.lina::M");
    assert_eq!(member(&t, "direct").id(), "src/client.lina::M::invariant::direct");
    assert_eq!(member_calls(&t, "direct"), ["src/kit.lina::allow"]);
    let mut other = t.clone();
    other.retain_files(|name| name == "src/kit.lina");
    assert!(other.machines.is_empty() && other.machine_members.is_empty());
    t.retain_files(|name| name == "src/client.lina");
    assert_eq!(t.machines.len(), 1);
    let mut merged = Tables { solved: true, ..Tables::default() };
    merged.merge(t.clone());
    merged.merge(t.clone());
    merged.sort();
    assert_eq!(merged.machines, t.machines);
    assert_eq!(merged.machine_members, t.machine_members);
}

/// The tag rows of one spec link, as `(def, def_kind)`.
fn link_defs(t: &Tables, spec: &str) -> Vec<(String, &'static str)> {
    t.attrs
        .iter()
        .filter(|a| a.name == "r.verify" && a.args == spec)
        .map(|a| (a.def.clone(), a.def_kind))
        .collect()
}

// A function, a type and a machine of one file can share a name, and then
// they share the ID. The kind of the tag row says which one carries a link.
// r[verify lina.meta.machines]
#[test]
fn a_spec_link_names_the_kind_of_its_definition() {
    let machine = "machine M {\n    state: S\n    init { S { n = 0 } }\n    \
                   step up(s: S) -> S { if s.n < 2 { s.n += 1; } s }\n    \
                   invariant p(s: S) -> bool { s.n < 9 }\n}\n";
    let state = "struct S { n: int }\n";
    // The link is on the function `M`. The machine `M` has none.
    let on_fn = format!("{state}// r[verify demo.sync]\nfn M() -> int {{ 1 }}\n\n{machine}");
    let (db, t) = tables(GATE, &on_fn);
    assert!(db.solve_passed());
    assert_eq!(t.machines.len(), 1);
    assert_eq!(t.machines[0].id(), "client::M");
    assert!(t.fns.iter().any(|f| f.id() == "client::M" && f.kind == "fn"));
    assert_eq!(link_defs(&t, "demo.sync"), [("M".to_string(), "fn")]);
    let row = t.rows("attrs").unwrap();
    let link = row.iter().find(|r| text(r, "name") == "r.verify").unwrap();
    assert_eq!(text(link, "def"), "client::M");
    assert_eq!(text(link, "def_kind"), "fn");
    assert!(t.json().contains("\"def\":\"client::M\",\"def_kind\":\"fn\""), "{}", t.json());

    // The same file with the link on the machine.
    let on_machine = format!("{state}fn M() -> int {{ 1 }}\n\n// r[verify demo.sync]\n{machine}");
    let (_, t) = tables(GATE, &on_machine);
    assert_eq!(link_defs(&t, "demo.sync"), [("M".to_string(), "machine")]);

    // A struct and an enum with the name of the machine.
    for (kind, item) in [("struct", "struct M { k: int }"), ("enum", "enum M { A, B }")] {
        let client = format!("{state}// r[verify demo.sync]\n{item}\n\n{machine}");
        let (_, t) = tables(GATE, &client);
        assert_eq!(t.machines.len(), 1, "{kind}");
        assert_eq!(link_defs(&t, "demo.sync"), [("M".to_string(), kind)], "{kind}");
    }

    // A link inside the body of the machine is a tag of the machine, and a
    // link after the last definition is a tag of the module.
    let inside = format!(
        "{state}fn M() -> int {{ 1 }}\nmachine M {{\n    state: S\n    init {{ S {{ n = 0 }} }}\n    \
         step up(s: S) -> S {{ s }}\n    // r[verify demo.sync]\n    \
         invariant p(s: S) -> bool {{ s.n < 9 }}\n}}\n// r[verify demo.tail]\n"
    );
    let (_, t) = tables(GATE, &inside);
    assert_eq!(link_defs(&t, "demo.sync"), [("M".to_string(), "machine")]);
    assert_eq!(link_defs(&t, "demo.tail"), [(String::new(), "module")]);

    // Each kind that a row has is one of the list.
    for a in &t.attrs {
        assert!(crate::query::meta::DEF_KINDS.contains(&a.def_kind), "{a:?}");
    }
}

// The contract of a module gives a definition the tags of its own kind.
// r[verify lina.meta.iface]
#[test]
fn the_contract_parts_the_tags_of_a_function_and_a_machine_of_one_name() {
    let client = "struct S { n: int }\n// r[impl demo.fn]\nfn M() -> int { 1 }\n\n\
                  // r[verify demo.machine]\nmachine M {\n    state: S\n    \
                  init { S { n = 0 } }\n    step up(s: S) -> S { s }\n    \
                  invariant p(s: S) -> bool { s.n < 9 }\n}\n";
    let (_, t) = tables(GATE, client);
    let iface = t.iface_json();
    assert!(iface.contains("demo.fn"), "{iface}");
    // The contract lists functions and types. The tag of the machine is
    // not a tag of the function.
    assert!(!iface.contains("demo.machine"), "{iface}");
}
