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
