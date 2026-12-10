//! File-relative `use "…"` for single-file runs (`crate::file_uses`).

use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use api::Library;

use crate::file_uses::{IncludeError, include_files};

static TEMP_SEQ: AtomicU64 = AtomicU64::new(1);

struct TempDir(PathBuf);

impl TempDir {
    fn new(tag: &str) -> Self {
        let id = TEMP_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!("lina-file-uses-{tag}-{}-{id}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, rel: &str, content: &str) -> PathBuf {
        let full = self.0.join(rel);
        std::fs::create_dir_all(full.parent().unwrap()).unwrap();
        std::fs::write(&full, content).unwrap();
        full
    }
}

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

/// Includes `entry`, solves the result, and returns the error messages.
fn solve_errors(entry: &PathBuf) -> Vec<String> {
    let src = std::fs::read_to_string(entry).unwrap();
    let files = include_files(entry, src).unwrap();
    let lib = Library::new();
    let loaded = crate::load_files(files.iter().map(|f| (f.display_name.as_str(), f.source.as_str())), &lib);
    loaded.errors.iter().map(|e| format!("{e:?}")).collect()
}

// r[verify lina.use.file]
#[test]
fn flat_and_aliased_includes_resolve_next_to_the_file() {
    let dir = TempDir::new("resolve");
    dir.write("flat.lina", "fn twice(n: int) -> int { n * 2 }\n");
    dir.write("lib/strs.lina", "pub fn answer() -> int { helper() + 1 }\nfn helper() -> int { 41 }\n");
    let main = dir.write(
        "main.lina",
        "use \"flat\";\nuse \"lib/strs\" as s;\nuse \"img\";\nfn run() -> int { twice(s::answer()) }\n",
    );
    let files = include_files(&main, std::fs::read_to_string(&main).unwrap()).unwrap();
    // dependencies first, the entry last; `img` names no file and stays the host's
    let names: Vec<_> = files.iter().map(|f| f.path.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(names, ["flat.lina", "strs.lina", "main.lina"]);
    assert!(files[1].source.starts_with("module s; "));
    assert_eq!(solve_errors(&main), Vec::<String>::new());
}

// r[verify lina.use.file]
#[test]
fn an_aliased_kit_keeps_its_private_items() {
    let dir = TempDir::new("private");
    dir.write("kit.lina", "pub fn api() -> int { 1 }\nfn inner() -> int { 2 }\n");
    let main = dir.write("main.lina", "use \"kit\" as k;\nfn run() -> int { k::inner() }\n");
    let errors = solve_errors(&main);
    assert!(errors.iter().any(|e| e.contains("is private to its module")), "{errors:?}");
}

// r[verify lina.use.file]
#[test]
fn a_shared_dependency_loads_once() {
    let dir = TempDir::new("diamond");
    dir.write("base.lina", "fn base() -> int { 1 }\n");
    dir.write("left.lina", "use \"base\";\nfn left() -> int { base() }\n");
    dir.write("right.lina", "use \"./base\";\nfn right() -> int { base() }\n");
    let main = dir.write("main.lina", "use \"left\";\nuse \"right\";\nfn run() -> int { left() + right() }\n");
    let files = include_files(&main, std::fs::read_to_string(&main).unwrap()).unwrap();
    assert_eq!(files.iter().filter(|f| f.path.ends_with("base.lina")).count(), 1);
    assert_eq!(solve_errors(&main), Vec::<String>::new());
}

// r[verify lina.use.file]
#[test]
fn an_include_cycle_names_its_files() {
    let dir = TempDir::new("cycle");
    let a = dir.write("a.lina", "use \"b\";\n");
    dir.write("b.lina", "use \"c\";\n");
    dir.write("c.lina", "use \"./a\";\n");
    let err = include_files(&a, std::fs::read_to_string(&a).unwrap()).unwrap_err();
    let IncludeError::Cycle(chain) = &err else { panic!("{err}") };
    let names: Vec<_> = chain.iter().map(|p| p.file_name().unwrap().to_string_lossy().into_owned()).collect();
    assert_eq!(names, ["a.lina", "b.lina", "c.lina", "a.lina"]);
}

// r[verify lina.use.file]
#[test]
fn a_missing_relative_include_is_an_error() {
    let dir = TempDir::new("missing");
    let main = dir.write("main.lina", "use \"./nope\";\n");
    let err = include_files(&main, std::fs::read_to_string(&main).unwrap()).unwrap_err();
    assert!(matches!(err, IncludeError::Missing { .. }), "{err}");
}
