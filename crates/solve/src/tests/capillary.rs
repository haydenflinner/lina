use crate::query::{QueryDb, Report};
use std::collections::BTreeMap;

const KIT: &str = "fn step(n: int) -> int { n + 1 }";
const CLIENT: &str = "use \"kit\";\nfn price() -> int { step(2) }\nfn total() -> int { price() }\nfn other() -> int { 7 }";

fn run(db: &mut QueryDb, kit: &str, client: &str, workers: usize) -> Report {
    let pages = BTreeMap::from([
        ("kit".to_string(), kit.to_string()), ("client".to_string(), client.to_string()),
        ("unreachable".into(), "fn !!!".into()),
    ]);
    db.pages(&["client".into()], &pages, &api::Library::default(), workers)
}

// r[verify lina.capillary.cutoff]
#[test]
fn body_boundary_and_signature_fanout() {
    let mut db = QueryDb::default();
    let first = run(&mut db, KIT, CLIENT, 1);
    assert!(first.artifact.is_some(), "{first:?}");
    assert_eq!(first.stats.checked.len(), 4);
    let comment = run(&mut db, &format!("// price\n{KIT}  "), CLIENT, 1);
    assert_eq!(comment.artifact, first.artifact);
    assert!(comment.stats.cutoffs > 0 && comment.stats.checked.is_empty());
    let body = run(&mut db, &KIT.replace("+ 1", "+ 3"), CLIENT, 1);
    assert!(body.artifact.is_some(), "{body:?}");
    assert_ne!(body.artifact, first.artifact);
    assert_eq!(body.stats.checked, ["kit::step"]);
    assert!(body.stats.cutoffs > 0);
    let renamed = "fn step(value: int) -> int { value + 3 }";
    let sig = run(&mut db, renamed, CLIENT, 1);
    assert!(sig.artifact.is_some(), "{sig:?}");
    assert_eq!(sig.stats.checked, ["client::price", "kit::step"]);
    let hit = run(&mut db, renamed, CLIENT, 1);
    assert_eq!(hit.stats.executed, 0);
    assert!(hit.stats.hits > 0);
    assert_eq!(db.revision().0, 5);
}

#[test]
fn edges_change_and_failed_revisions_do_not_publish() {
    let mut db = QueryDb::default();
    assert!(run(&mut db, KIT, CLIENT, 1).artifact.is_some());
    let bad = "fn step(n: int) -> bool { true }";
    for _ in 0..2 {
        let report = run(&mut db, bad, CLIENT, 1);
        assert!(report.artifact.is_none());
        assert!(report.stats.checked.contains(&"client::price".into()));
    }
    let detached = CLIENT.replace("step(2)", "9");
    assert!(run(&mut db, KIT, &detached, 1).artifact.is_some());
    let report = run(&mut db, bad, &detached, 1);
    assert!(report.artifact.is_some(), "{report:?}");
    assert_eq!(report.stats.checked, ["kit::step"]);
}

// r[verify lina.capillary.cycle]
#[test]
fn cycles_recover_with_stable_paths() {
    for (kit, client) in [
        ("use \"client\";", "use \"kit\";"),
        ("embed \"client\";", "embed \"kit\";"),
        (KIT, "fn again() -> int { again() }"),
        (KIT, "fn first() -> int { second() }\nfn second() -> int { first() }"),
        (KIT, "const A: int = B\nconst B: int = A"),
    ] {
        let mut db = QueryDb::default();
        let failed = run(&mut db, kit, client, 4);
        assert!(failed.artifact.is_none() && failed.stats.cycles > 0, "{failed:?}");
        let cycle = failed.diagnostics.iter().find(|d| !d.path.is_empty()).unwrap();
        assert_eq!(cycle.path.first(), cycle.path.last());
        assert!(run(&mut db, kit, client, 1).diagnostics.contains(cycle));
        assert!(run(&mut db, KIT, CLIENT, 2).artifact.is_some());
    }
}

// r[verify lina.capillary.parallel]
// r[verify lina.capillary.workspace]
#[test]
fn parallel_matches_serial_and_cold_solve() {
    let lib = api::Library::default();
    let roots = vec!["kit".to_string(), "client".to_string()];
    let mut one = QueryDb::default();
    let mut four = QueryDb::default();
    for kit in [KIT, "fn step(n: int) -> int { n - 1 }", "fn step(n: int) -> bool { true }", KIT] {
        let pages = BTreeMap::from([(roots[0].clone(), kit.into()), (roots[1].clone(), CLIENT.into())]);
        let serial = one.pages(&roots, &pages, &lib, 1);
        let parallel = four.pages(&roots, &pages, &lib, 4);
        assert_eq!(serial, parallel);
        let cold = crate::load_files([("kit", kit), ("client", CLIENT)], &lib);
        assert_eq!(serial.artifact.is_some(), cold.errors.is_empty(), "{serial:?}");
    }
}

#[test]
fn changing_a_private_helper_leaves_the_importer_valid() {
    let mut db = QueryDb::default();
    let client = "use \"kit\" as fees;\nfn due() -> int { fees::price(7) }";
    let kit = "fn private_fee(n: int) -> int { n + 1 }\npub fn price(n: int) -> int { private_fee(n) }";
    let first = run(&mut db, kit, client, 2);
    assert!(first.artifact.is_some(), "{first:?}");
    let edited = run(&mut db, &kit.replace("+ 1", "+ 2"), client, 2);
    assert!(edited.artifact.is_some(), "{edited:?}");
    assert_eq!(edited.stats.checked, ["kit as fees::private_fee"]);
    assert!(edited.stats.cutoffs > 0);
}

#[test]
fn changes_in_an_independent_workspace_cannot_supply_old_edges() {
    let mut db = QueryDb::default();
    let saved = run(&mut db, KIT, CLIENT, 2);
    let replacement = run(&mut db, "fn unused() -> int { 1 }", "fn other() -> int { 3 }", 1);
    assert!(replacement.artifact.is_some(), "{replacement:?}");
    let restored = run(&mut db, KIT, CLIENT, 2);
    assert_eq!(saved.artifact, restored.artifact);
    let bad = run(&mut db, "fn step(n: int) -> bool { false }", CLIENT, 2);
    assert!(bad.artifact.is_none());
}
