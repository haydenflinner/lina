//! Solver and Capillary tests for `Upgrade<From>`, `.a.b` field paths,
//! deep functional record updates (`s with { a.b.c = v }`), and
//! `FromList<T>` / `FromMap<K, V>` literal overloading.
// r[verify lina.cinch5.upgrade]
// r[verify lina.cinch5.field-paths]
// r[verify lina.cinch5.deep-update]
// r[verify lina.cinch5.from-literals]

use crate::{BUILTIN_SRC, Result, Solver, components::Ty};
use parse::{Parser, lex::Lexer};

fn solve_src(src: &str) -> Result<Solver> {
    let full = format!("{BUILTIN_SRC}\n{src}");
    let leaked: &'static str = Box::leak(full.into_boxed_str());
    let mut sources = std::collections::HashMap::new();
    sources.insert(
        0,
        miette::NamedSource::new("cinch5.lina", std::sync::Arc::<str>::from(leaked)),
    );
    let mut solver = Solver::new();
    let mut lib = api::Library::new();
    let arr_t = Ty::array(Ty::Anon(0));
    let pred_fn = Ty::Fn(crate::components::FnHeader::new(
        vec![crate::components::FnParam::new(None, Ty::Anon(0), false)],
        Ty::Bool,
        false,
    ));
    let key_fn = Ty::Fn(crate::components::FnHeader::new(
        vec![crate::components::FnParam::new(None, Ty::Anon(0), false)],
        Ty::Anon(1),
        false,
    ));
    for (name, param_ty, ret_ty) in [
        ("filter", pred_fn, arr_t.clone()),
        ("sort_by", key_fn.clone(), arr_t.clone()),
        ("map", key_fn, Ty::array(Ty::Anon(1))),
    ] {
        lib.method(api::ApiMethod {
            recv_ty: arr_t.clone(),
            name: name.into(),
            parameters: vec![Some(param_ty)],
            param_dims: vec![None],
            param_names: vec!["f".into()],
            return_ty: Some(ret_ty),
            return_dim: None,
            takes_self: true,
            mutates_recv: false,
            effects: Some(shared::Fx::empty()),
            consumes: vec![false],
            consumes_recv: false,
            must_use: false,
            ctor: None,
            doc: String::new(),
            validate: None,
            src: None,
            call: (),
        });
    }
    solver.install_library(&lib);
    solver.set_sources(sources);
    let ast = Parser::new(Lexer::new(leaked, 0, "cinch5.lina".to_string()))
        .try_into_ast()
        .expect("parse error in test source");
    solver.solve(&ast)?;
    Ok(solver)
}

// ---- Upgrade<From> ------------------------------------------------------------------

#[test]
fn upgrade_single_and_chained_versions_solve() {
    let src = r#"
struct DocV1 { title: str }
struct DocV2 { title: str, rev: int }
struct DocV3 { title: str, rev: int, archived: bool }

impl Upgrade<DocV1> for DocV2 {
    fn upgrade(old: DocV1) -> DocV2 {
        DocV2 { title = old.title, rev = 1 }
    }
}

impl Upgrade<DocV2> for DocV3 {
    fn upgrade(old: DocV2) -> DocV3 {
        DocV3 { title = old.title, rev = old.rev, archived = false }
    }
}

let d1 = DocV1 { title = "notes" };
let d2 = DocV2::upgrade(d1);
let d3 = DocV3::upgrade(d2);
"#;
    let solver = solve_src(src).expect("chained Upgrade<From> should solve");
    assert_eq!(crate::upgrade::upgrade_edges(&solver).len(), 2);
}

#[test]
fn upgrade_rejects_self_loop() {
    let src = r#"
struct Doc { title: str }
impl Upgrade<Doc> for Doc {
    fn upgrade(old: Doc) -> Doc { old }
}
"#;
    assert!(solve_src(src).is_err(), "self-upgrade must be rejected");
}

#[test]
fn upgrade_rejects_cycle() {
    let src = r#"
struct A { n: int }
struct B { n: int }
impl Upgrade<A> for B {
    fn upgrade(old: A) -> B { B { n = old.n } }
}
impl Upgrade<B> for A {
    fn upgrade(old: B) -> A { A { n = old.n } }
}
"#;
    assert!(solve_src(src).is_err(), "cyclic upgrade must be rejected");
}

#[test]
fn upgrade_rejects_silent_dropped_field() {
    let src = r#"
struct UserV1 { name: str, legacy_note: str }
struct UserV2 { name: str }
impl Upgrade<UserV1> for UserV2 {
    fn upgrade(old: UserV1) -> UserV2 {
        UserV2 { name = old.name }
    }
}
"#;
    assert!(
        solve_src(src).is_err(),
        "silently dropping `legacy_note` must be rejected"
    );
}

#[test]
fn upgrade_allows_explicit_drop_read() {
    let src = r#"
struct UserV1 { name: str, legacy_note: str }
struct UserV2 { name: str }
impl Upgrade<UserV1> for UserV2 {
    fn upgrade(old: UserV1) -> UserV2 {
        let _ = old.legacy_note;
        UserV2 { name = old.name }
    }
}
"#;
    assert!(
        solve_src(src).is_ok(),
        "explicit read of dropped field should pass"
    );
}

#[test]
fn upgrade_rejects_type_mismatch() {
    let src = r#"
struct A { n: int }
struct B { n: int }
struct C { label: str }
impl Upgrade<A> for B {
    fn upgrade(old: A) -> B { B { n = old.n } }
}
let bad = B::upgrade(C { label = "wrong" });
"#;
    assert!(
        solve_src(src).is_err(),
        "wrong source type passed to B::upgrade must fail"
    );
}

// ---- Leading .a.b field-path selector lambdas ---------------------------------------

#[test]
fn field_paths_work_in_map_filter_and_sort_by() {
    let src = r#"
struct Profile { name: str, score: int, active: bool }
struct Row { profile: Profile }

fn run(rows: [Row]) -> [str] {
    let active = rows.filter(.profile.active);
    let ordered = active.sort_by(.profile.score);
    ordered.map(.profile.name)
}
"#;
    solve_src(src).expect(".a.b paths in map/filter/sort_by should solve");
}

// ---- Deep functional record updates -------------------------------------------------

#[test]
fn deep_with_update_preserves_type_and_immutability() {
    let src = r#"
struct Leaf { count: int }
struct Mid { leaf: Leaf, tag: str }
struct Root { mid: Mid }

fn bump(r: Root) -> Root {
    r with { mid.leaf.count = r.mid.leaf.count + 1, mid.tag = "next" }
}
"#;
    assert!(
        solve_src(src).is_ok(),
        "deep functional record update should solve"
    );
}

#[test]
fn deep_with_update_rejects_field_type_mismatch() {
    let src = r#"
struct Leaf { count: int }
struct Root { leaf: Leaf }
let r = Root { leaf = Leaf { count = 1 } };
let bad = r with { leaf.count = "nope" };
"#;
    assert!(
        solve_src(src).is_err(),
        "type mismatch in deep with update must fail"
    );
}

#[test]
fn deep_with_update_rejects_non_struct_target() {
    let src = r#"
let x = 5;
let bad = x with { a = 1 };
"#;
    assert!(
        solve_src(src).is_err(),
        "deep with update on primitive must fail"
    );
}

// ---- FromList<T> and FromMap<K, V> literal overloading ------------------------------

#[test]
fn from_list_and_from_map_overload_literals() {
    let src = r#"
struct IntBag { items: [int] }
impl FromList<int> for IntBag {
    fn from_list(items: [int]) -> IntBag { IntBag { items } }
}

struct StrPairs { entries: [(str, int)] }
impl FromMap<str, int> for StrPairs {
    fn from_map(entries: [(str, int)]) -> StrPairs { StrPairs { entries } }
}

let bag: IntBag = [1, 2, 3];
let pairs: StrPairs = { alpha: 10, beta: 20 };
"#;
    let solver = solve_src(src).expect("FromList/FromMap literal overloading should solve");
    let bag_ty = solver
        .decs
        .iter()
        .find(|(_, d)| d.name == "bag")
        .map(|(_, d)| Ty::Vid(d.vid).to_string());
    assert!(bag_ty.is_some());
}

#[test]
fn from_list_rejects_wrong_element_type() {
    let src = r#"
struct IntBag { items: [int] }
impl FromList<int> for IntBag {
    fn from_list(items: [int]) -> IntBag { IntBag { items } }
}
let bad: IntBag = ["not-an-int"];
"#;
    assert!(
        solve_src(src).is_err(),
        "wrong element type in FromList literal must fail"
    );
}

// ---- Capillary structural hash sensitivity ------------------------------------------

#[cfg(feature = "capillary")]
#[test]
fn capillary_hash_changes_when_upgrade_or_schema_changes() {
    use crate::query::QueryDb;
    use std::collections::BTreeMap;

    let v1 = r#"
struct ItemV1 { name: str }
struct ItemV2 { name: str, count: int }
impl Upgrade<ItemV1> for ItemV2 {
    fn upgrade(old: ItemV1) -> ItemV2 { ItemV2 { name = old.name, count = 0 } }
}
fn migrate(x: ItemV1) -> ItemV2 { ItemV2::upgrade(x) }
"#;
    let v2 = v1.replace("count = 0", "count = 1");

    let mut db = QueryDb::default();
    let lib = api::Library::default();
    let first = db.pages(
        &["schema".into()],
        &BTreeMap::from([("schema".into(), format!("{BUILTIN_SRC}\n{v1}"))]),
        &lib,
        1,
    );
    let second = db.pages(
        &["schema".into()],
        &BTreeMap::from([("schema".into(), format!("{BUILTIN_SRC}\n{v2}"))]),
        &lib,
        1,
    );
    assert!(first.artifact.is_some() && second.artifact.is_some());
    assert_ne!(
        first.artifact, second.artifact,
        "Capillary artifact hash must change when Upgrade body changes"
    );
}
