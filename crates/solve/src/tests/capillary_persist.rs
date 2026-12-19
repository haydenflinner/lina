use crate::query::{QueryDb, Report, SCHEMA, Tier};
use std::{collections::BTreeMap, path::PathBuf};

const TOOL: &str = "capillary-test";

const KIT: &str = "fn step(n: int) -> int {\n    let bump = 1\n    n + bump\n}\n\
                   fn double(n: int) -> int { n * 2 }\n";
const CLIENT: &str = "use \"kit\";\nfn price() -> int { step(2) }\nfn fee() -> int { double(3) }\n\
                      check price() == 3\ncheck fee() == 6\n";

/// The same program after a comment, a blank line and a local rename.
const KIT_RENAMED: &str = "// fees\nfn step(n: int) -> int {\n    let extra = 1\n    \
                           n + extra\n}\n\nfn double(n: int) -> int {  n * 2  }\n";
/// A body edit that keeps the signature.
const KIT_BODY: &str = "fn step(n: int) -> int {\n    let bump = 1\n    bump + n\n}\n\
                        fn double(n: int) -> int { n * 2 }\n";
/// A signature edit: the parameter name is part of the signature.
const KIT_SIG: &str = "fn step(value: int) -> int {\n    let bump = 1\n    value + bump\n}\n\
                       fn double(n: int) -> int { n * 2 }\n";

fn store(name: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!("capillary-store-{}-{name}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    dir.join("cache").join("capillary.v1")
}

fn test_library() -> api::Library<()> {
    let mut lib = api::Library::new();
    lib.function(api::ApiFunction {
        name: "__check_operand".into(),
        module: vec![],
        parameters: vec![Some(shared::Ty::Anon(0))],
        param_dims: vec![None],
        param_names: vec!["val".into()],
        return_ty: None,
        return_dim: None,
        effects: Some(shared::Fx::empty()),
        consumes: vec![false],
        must_use: false,
        doc: String::new(),
        validate: None,
        src: None,
        call: (),
    });
    lib.function(api::ApiFunction {
        name: "panic".into(),
        module: vec![],
        parameters: vec![Some(shared::Ty::Anon(0))],
        param_dims: vec![None],
        param_names: vec!["msg".into()],
        return_ty: Some(shared::Ty::Never),
        return_dim: None,
        effects: Some(shared::Fx::empty()),
        consumes: vec![false],
        must_use: false,
        doc: String::new(),
        validate: None,
        src: None,
        call: (),
    });
    lib
}

fn run(db: &mut QueryDb, kit: &str) -> Report {
    let pages = BTreeMap::from([
        ("kit".to_string(), kit.to_string()),
        ("client".to_string(), CLIENT.to_string()),
    ]);
    db.pages(&["client".into()], &pages, &test_library(), 1)
}

/// One fresh session per step, as one command line process each.
fn session(path: &PathBuf, kit: &str, pass: bool) -> (Report, bool) {
    let (mut db, state) = QueryDb::load(path, TOOL);
    let report = run(&mut db, kit);
    assert!(report.artifact.is_some(), "{report:?}");
    if pass {
        db.record_checks(report.stats.rerun_checks.iter().map(|n| (n.as_str(), true)));
    }
    db.save(path, TOOL).unwrap();
    (report, state.hit)
}

fn named<'a>(names: &'a [String], part: &str) -> Vec<&'a String> {
    names.iter().filter(|n| n.contains(part)).collect()
}

// r[verify lina.capillary.persist]
// r[verify lina.capillary.affected-checks]
#[test]
fn fresh_sessions_reuse_definitions_and_reached_checks() {
    let path = store("sessions");
    let (cold, hit) = session(&path, KIT, true);
    assert!(!hit);
    assert_eq!(cold.stats.checked.len(), 4, "{cold:?}");
    assert_eq!(cold.stats.rerun_checks.len(), 2, "{cold:?}");
    assert!(cold.stats.reused_checks.is_empty());

    let (warm, hit) = session(&path, KIT, true);
    assert!(hit);
    assert_eq!(warm.artifact, cold.artifact);
    assert!(warm.stats.checked.is_empty(), "{warm:?}");
    assert!(warm.stats.hits > 0);
    assert_eq!(warm.stats.reused_defs, 4);
    assert_eq!(warm.stats.reused_checks.len(), 2, "{warm:?}");
    assert!(warm.stats.rerun_checks.is_empty());

    let (renamed, hit) = session(&path, KIT_RENAMED, true);
    assert!(hit);
    assert!(renamed.stats.checked.is_empty(), "{renamed:?}");
    assert!(renamed.stats.cutoffs > 0);
    assert_eq!(renamed.stats.reused_checks.len(), 2, "{renamed:?}");

    let (body, _) = session(&path, KIT_BODY, true);
    assert_eq!(body.stats.checked, ["kit::step"]);
    assert_eq!(
        named(&body.stats.rerun_checks, "price").len(),
        1,
        "{body:?}"
    );
    assert_eq!(named(&body.stats.reused_checks, "fee").len(), 1, "{body:?}");
    assert_eq!(body.stats.rerun_checks.len(), 1);

    let (sig, _) = session(&path, KIT_SIG, true);
    assert_eq!(sig.stats.checked, ["client::price", "kit::step"]);
    assert_eq!(named(&sig.stats.rerun_checks, "price").len(), 1, "{sig:?}");
    assert_eq!(named(&sig.stats.reused_checks, "fee").len(), 1, "{sig:?}");
    let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
}

#[test]
fn a_failed_check_runs_again() {
    let path = store("failed");
    let (cold, _) = session(&path, KIT, false);
    let (mut db, _) = QueryDb::load(&path, TOOL);
    let report = run(&mut db, KIT);
    assert_eq!(report.stats.rerun_checks, cold.stats.rerun_checks);
    let price = named(&report.stats.rerun_checks, "price")[0].clone();
    let fee = named(&report.stats.rerun_checks, "fee")[0].clone();
    db.record_checks([(price.as_str(), false), (fee.as_str(), true)]);
    db.save(&path, TOOL).unwrap();
    let (next, _) = session(&path, KIT, false);
    assert_eq!(next.stats.rerun_checks, [price]);
    assert_eq!(next.stats.reused_checks, [fee]);
    let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
}

// r[verify lina.capillary.persist]
#[test]
fn bad_stores_start_cold_without_panicking() {
    let path = store("bad");
    let (cold, _) = session(&path, KIT, true);
    let text = std::fs::read_to_string(&path).unwrap();
    assert!(text.starts_with(SCHEMA));

    let other_schema = {
        let body = text.replacen(SCHEMA, "capillary.v0", 1);
        let body = &body[..body.rfind("sum\t").unwrap()];
        format!("{body}sum\t{}\n", blake3::hash(body.as_bytes()).to_hex())
    };
    let cases = [
        ("garbage", b"\x00\xffnot a store".to_vec()),
        ("truncated", text.as_bytes()[..text.len() / 2].to_vec()),
        ("flipped", text.replacen("memo", "memx", 1).into_bytes()),
        ("schema", other_schema.into_bytes()),
    ];
    for (name, bytes) in cases {
        std::fs::write(&path, bytes).unwrap();
        let (mut db, state) = QueryDb::load(&path, TOOL);
        assert!(!state.hit, "{name}");
        assert!(state.reset.is_some(), "{name}");
        assert!(!path.exists(), "{name}: a bad store is removed");
        let report = run(&mut db, KIT);
        assert_eq!(report.artifact, cold.artifact, "{name}");
        assert_eq!(report.stats.checked.len(), 4, "{name}");
        db.save(&path, TOOL).unwrap();
    }
    let (_, state) = QueryDb::load(&path, "another-binary");
    assert_eq!(state.reset.as_deref(), Some("tool mismatch"));
    let (_, state) = QueryDb::load(&path, TOOL);
    assert!(
        !state.hit && state.reset.is_none(),
        "a missing store is a cold start"
    );
    let _ = std::fs::remove_dir_all(path.parent().unwrap().parent().unwrap());
}

// r[verify lina.capillary.alpha-id]
#[test]
fn renames_keep_structural_ids_and_codegen_keys() {
    let mut db = QueryDb::default();
    assert!(run(&mut db, KIT).artifact.is_some());
    let id = db.structural_id("kit::step").unwrap();
    let key = db.codegen_key("client::price", Tier::Bytecode).unwrap();
    assert_ne!(
        key.hex(),
        db.codegen_key("client::price", Tier::Jit).unwrap().hex()
    );
    assert_eq!(key.callee_sigs.len(), 1);
    let renamed = run(&mut db, KIT_RENAMED);
    assert!(renamed.stats.checked.is_empty(), "{renamed:?}");
    assert_eq!(db.structural_id("kit::step").unwrap(), id);
    assert_eq!(
        db.codegen_key("client::price", Tier::Bytecode).unwrap(),
        key
    );
    let all_bc = db.codegen_keys(Tier::Bytecode);
    let all_jit = db.codegen_keys(Tier::Jit);
    assert!(all_bc.contains_key("client::price"));
    assert_eq!(all_bc.len(), all_jit.len());
    assert_ne!(
        all_bc["client::price"].hex(),
        all_jit["client::price"].hex()
    );
    assert!(run(&mut db, KIT_BODY).artifact.is_some());
    assert_ne!(db.structural_id("kit::step").unwrap(), id);
}

#[test]
fn renaming_a_definition_leaves_unrelated_bodies_cached() {
    let mut db = QueryDb::default();
    let client = "use \"kit\";\nfn price() -> int { step(2) }\nfn fee() -> int { 6 }\n";
    let kit = "fn step(n: int) -> int { n + 1 }\nfn spare(n: int) -> int { n }\n";
    let pages = |kit: &str| {
        BTreeMap::from([
            ("kit".to_string(), kit.to_string()),
            ("client".to_string(), client.to_string()),
        ])
    };
    let lib = api::Library::default();
    // Two roots: one root would slice the unused helper away.
    let roots = ["kit".to_string(), "client".to_string()];
    let first = db.pages(&roots, &pages(kit), &lib, 1);
    assert!(first.artifact.is_some(), "{first:?}");
    let renamed = kit.replace("spare", "unused");
    let report = db.pages(&roots, &pages(&renamed), &lib, 1);
    assert!(report.artifact.is_some(), "{report:?}");
    assert_eq!(report.stats.checked, ["kit::unused"]);
}
