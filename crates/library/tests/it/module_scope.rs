//! A `use` belongs to the module that writes it. A page's `use std::bytes;`
//! must not change what a name means inside a kit the page includes: a
//! kit's pattern field `bytes` binds a value with or without that import,
//! and a kit that never imported `bytes` cannot call `bytes::` through it.
//! The includer of a flat `use "kit";` still sees the kit's imports, as it
//! sees the kit's items (the flat splice).

use vm::{Captured, Vm};

/// The kit from the arena runner: a pattern field and a struct shorthand
/// named `bytes`, and a local of that name.
const KIT: &str = r#"
pub enum Evidence { Artifact { port: str, bytes: int } }
pub struct Blind { port: str, bytes: int }
pub fn size(e: Evidence) -> int {
    match e { Evidence::Artifact { bytes, .. } => bytes }
}
pub fn blind(e: Evidence) -> Blind {
    match e { Evidence::Artifact { port, bytes } => Blind { port, bytes } }
}
pub fn total(n: int) -> int { let bytes = n * 2; bytes + 1 }
"#;

const MAIN: &str = r#"
let e = Evidence::Artifact { port = "r", bytes = 5 };
let got = [size(e), blind(e).bytes, total(3)];
"#;

fn got(files: &[(&str, &str)]) -> Captured {
    let mut vm = Vm::compile_files(files, library::std).expect("compiled");
    vm.run().expect("ran");
    vm.resolve_name("got").expect("got was bound")
}

fn refusal(files: &[(&str, &str)]) -> String {
    match Vm::compile_files(files, library::std) {
        Ok(_) => panic!("expected a compile refusal for {files:?}"),
        Err(e) => e.to_string(),
    }
}

fn ints(xs: &[i64]) -> Captured {
    Captured::Array(xs.iter().map(|&x| Captured::Int(x)).collect())
}

// r[verify lina.use.local]
#[test]
fn a_kit_binds_bytes_with_and_without_the_callers_import() {
    let want = ints(&[5, 5, 7]);
    let plain = format!("use \"./kit\";\n{MAIN}");
    assert_eq!(got(&[("kit", KIT), ("main", &plain)]), want);
    let with_bytes = format!("use std::bytes;\nuse \"./kit\";\n{MAIN}\nlet n = bytes::from_utf8(\"ab\").len();");
    assert_eq!(got(&[("kit", KIT), ("main", &with_bytes)]), want);
    // `use "kit" as k;` loads the kit as `module k;`
    let module = format!("module k;\n{KIT}");
    let aliased = "use std::bytes;\nuse \"./k\";\nlet e = k::Evidence::Artifact { port = \"r\", bytes = 5 };\nlet got = [k::size(e), k::blind(e).bytes, k::total(3)];\n";
    assert_eq!(got(&[("k", &module), ("main", aliased)]), want);
}

// r[verify lina.use.local]
#[test]
fn a_kit_cannot_read_its_callers_import() {
    let kit = "pub fn n() -> int { bytes::from_utf8(\"abc\").len() }\n";
    for main in ["use std::bytes;\nuse \"./kit\";\nlet got = n();", "use \"./kit\";\nlet got = n();"] {
        let e = refusal(&[("kit", kit), ("main", main)]);
        assert!(e.contains("could not find a value for 'bytes' in scope"), "{e}");
    }
    // its own import serves it, and the flat includer sees that import too
    let own = "use std::bytes;\npub fn n() -> int { bytes::from_utf8(\"abc\").len() }\n";
    let main = "use \"./kit\";\nlet got = [n(), bytes::from_utf8(\"xy\").len()];";
    assert_eq!(got(&[("kit", own), ("main", main)]), ints(&[3, 2]));
}

// r[verify lina.use.local]
#[test]
fn a_spliced_kit_region_does_not_see_the_pages_import() {
    // the page host's splice: the kit's text in its `//# page:` region
    // ahead of the page's own
    let spliced = format!("//# page: kit\n{KIT}//# page: \nuse std::bytes;\n{MAIN}\nlet n = bytes::from_utf8(\"ab\").len();\n");
    let mut vm = Vm::execute(&spliced, library::std).expect("compiled");
    assert_eq!(vm.resolve_name("got").expect("got"), ints(&[5, 5, 7]));
    let reads = "//# page: kit\nfn n() -> int { bytes::from_utf8(\"abc\").len() }\n//# page: \nuse std::bytes;\nlet got = n();\n";
    let e = Vm::execute(reads, library::std).map(|_| ()).expect_err("the kit read the page's import");
    assert!(e.to_string().contains("could not find a value for 'bytes' in scope"), "{e}");
}

// r[verify lina.use.local]
#[test]
fn a_pattern_named_like_an_imported_module_binds() {
    let src = "use std::bytes;
enum Evidence { Artifact { port: str, bytes: int } }
fn size(e: Evidence) -> int { match e { Evidence::Artifact { bytes, .. } => bytes } }
let got = [size(Evidence::Artifact { port = \"r\", bytes = 5 }), bytes::from_utf8(\"abc\").len()];
";
    let mut vm = Vm::execute(src, library::std).expect("compiled");
    assert_eq!(vm.resolve_name("got").expect("got"), ints(&[5, 3]));
}

// Host libraries added via `Library::add_source` (e.g. Memex's `<host>` file)
// use top-level `pub use` to expose ambient host vocabulary like `Vec2`/`Vec3`,
// while private `use` items inside shipped sources must stay isolated from user
// pages and kits.
// r[verify lina.use.local]
#[test]
fn shipped_host_pub_use_is_ambient_while_private_use_stays_isolated() {
    const HOST: &str = r#"
pub use std::math::{Vec2, Vec3};
use std::bytes;
pub fn host_len(s: str) -> int { bytes::from_utf8(s).len() }
"#;
    fn with_host<'gc>(api: &mut vm::api::Api<'_, 'gc>) {
        library::std(api);
        api.library.add_source("<host>", HOST);
    }

    // 1. User pages and spliced kits see `pub use` re-exports (`Vec2`, `Vec3`)
    //    without writing `use std::math::...`, and can call host fns that rely
    //    on the host's private `use std::bytes;`.
    let spliced = r#"//# page: kit
fn origin() -> Vec2 { Vec2::new(3.0, 4.0) }
//# page: 
let p = origin();
let q = Vec3::new(3.0, 4.0, 12.0);
let got = [host_len("abcd"), if p.len() > 4.0 && q.length() > 12.0 { 1 } else { 0 }];
"#;
    let mut vm = Vm::execute(spliced, with_host).expect("host pub use must reach kit and page");
    assert_eq!(vm.resolve_name("got").expect("got"), ints(&[4, 1]));

    // 2. Private `use std::bytes;` inside `<host>` must NOT leak to user code.
    let leak = "let got = bytes::from_utf8(\"ab\").len();\n";
    let err = Vm::execute(leak, with_host)
        .map(|_| ())
        .expect_err("private use in shipped host source must not leak into user code");
    assert!(
        err.to_string()
            .contains("could not find a value for 'bytes' in scope"),
        "{err}"
    );

    // 3. User declarations still shadow ambient host `pub use` names.
    let shadow = r#"
struct Vec2 { tag: int }
let v = Vec2 { tag = 9 };
let got = [v.tag, host_len("xy")];
"#;
    let mut vm = Vm::execute(shadow, with_host).expect("user decl must shadow ambient host pub use");
    assert_eq!(vm.resolve_name("got").expect("got"), ints(&[9, 2]));
}
