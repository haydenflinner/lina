//! Multi-file Odin-style directory package tests:
//! - 1 directory = 1 flat package namespace (zero `mod.rs` ceremony)
//! - same-package sibling visibility without explicit re-exports
//! - cross-package explicit imports (`use "./math";`, `use math::...`)
//! - private visibility boundary across packages
//! - cyclic package import rejection (direct and transitive)

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use api::Library;

use crate::packages::{PackageError, load_package_dir, solve_package_dir};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempPkg(PathBuf);

impl TempPkg {
    fn new(tag: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "mimas-odin-pkg-{tag}-{}-{id}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, rel: &str, content: &str) {
        let full = self.0.join(rel);
        if let Some(parent) = full.parent() {
            std::fs::create_dir_all(parent).unwrap();
        }
        std::fs::write(full, content).unwrap();
    }
}

impl Drop for TempPkg {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[test]
fn same_package_siblings_visible_without_reexport_or_mod_rs() {
    let pkg = TempPkg::new("siblings");
    // Root directory has two sibling `.mimas` files and ZERO mod.rs / index files.
    pkg.write(
        "helpers.mimas",
        "struct Pair { a: int, b: int }\nfn private_add(p: Pair) -> int { p.a + p.b }\n",
    );
    pkg.write(
        "main.mimas",
        "fn run() -> int { let p = Pair { a = 19, b = 23 }; private_add(p) }\n",
    );

    let lib = Library::new();
    let loaded = solve_package_dir(&pkg.0, &lib).unwrap();
    assert!(
        loaded.errors.is_empty(),
        "expected clean solve, got: {:?}",
        loaded.errors
    );
}

#[test]
fn cross_package_explicit_import_and_multi_file_imported_package() {
    let pkg = TempPkg::new("cross");
    // Imported `math/` package has TWO files (`vec.mimas` and `ops.mimas`).
    // `ops.mimas` directly uses `Vec2` and private `raw_dot` from `vec.mimas`
    // without any `use` or `mod.rs`!
    pkg.write(
        "math/vec.mimas",
        "pub struct Vec2 { pub x: float, pub y: float }\n\
         fn raw_dot(a: Vec2, b: Vec2) -> float { a.x * b.x + a.y * b.y }\n",
    );
    pkg.write(
        "math/ops.mimas",
        "pub fn dot(a: Vec2, b: Vec2) -> float { raw_dot(a, b) }\n\
         pub fn scale(v: Vec2, k: float) -> Vec2 { Vec2 { x = v.x * k, y = v.y * k } }\n",
    );
    pkg.write(
        "main.mimas",
        "use \"./math\";\n\
         use math::Vec2;\n\
         pub fn compute() -> float {\n\
             let a = Vec2 { x = 3.0, y = 4.0 };\n\
             let b = math::scale(a, 2.0);\n\
             math::dot(a, b)\n\
         }\n",
    );

    let lib = Library::new();
    let graph = load_package_dir(&pkg.0).unwrap();
    assert_eq!(graph.packages.len(), 2);
    assert_eq!(graph.packages[0], "math");

    let loaded = solve_package_dir(&pkg.0, &lib).unwrap();
    assert!(
        loaded.errors.is_empty(),
        "expected clean cross-package solve, got: {:?}",
        loaded.errors
    );
}

#[test]
fn private_symbol_in_imported_package_stays_hidden_externally() {
    let pkg = TempPkg::new("privacy");
    pkg.write(
        "secret/a.mimas",
        "fn hidden() -> int { 99 }\n",
    );
    pkg.write(
        "secret/b.mimas",
        "pub fn exposed() -> int { hidden() }\n",
    );
    pkg.write(
        "main.mimas",
        "use \"./secret\";\nfn bad() -> int { secret::hidden() }\n",
    );

    let lib = Library::new();
    let loaded = solve_package_dir(&pkg.0, &lib).unwrap();
    assert!(
        !loaded.errors.is_empty(),
        "calling private `secret::hidden()` from outside package must fail"
    );
}

#[test]
fn cyclic_package_import_direct_rejected() {
    let pkg = TempPkg::new("cycle2");
    pkg.write("main.mimas", "use \"./a\";\nfn run() -> int { a::x() }\n");
    pkg.write("a/a.mimas", "use \"../b\";\npub fn x() -> int { b::y() }\n");
    pkg.write("b/b.mimas", "use \"../a\";\npub fn y() -> int { a::x() }\n");

    let err = load_package_dir(&pkg.0).unwrap_err();
    match &err {
        PackageError::Cycle(chain) => {
            assert_eq!(chain, &vec!["a".to_string(), "b".to_string(), "a".to_string()]);
        }
        other => panic!("expected PackageError::Cycle, got {other:?}"),
    }
    assert!(err.to_string().contains("cyclic package import: a -> b -> a"));
}

#[test]
fn cyclic_package_import_transitive_three_way_rejected() {
    let pkg = TempPkg::new("cycle3");
    pkg.write("main.mimas", "use \"./alpha\";\nfn run() -> int { alpha::f() }\n");
    pkg.write(
        "alpha/f.mimas",
        "use \"../beta\";\npub fn f() -> int { beta::g() }\n",
    );
    pkg.write(
        "beta/g.mimas",
        "use \"../gamma\";\npub fn g() -> int { gamma::h() }\n",
    );
    pkg.write(
        "gamma/h.mimas",
        "use \"../alpha\";\npub fn h() -> int { alpha::f() }\n",
    );

    let err = load_package_dir(&pkg.0).unwrap_err();
    let msg = err.to_string();
    assert!(
        msg.contains("cyclic package import: alpha -> beta -> gamma -> alpha"),
        "unexpected error: {msg}"
    );
}
