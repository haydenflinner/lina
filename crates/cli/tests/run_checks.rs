// `mimas run` runs a program's checks after its top level, and a failing
// check fails the run. r[verify check.run.fails]
use std::{path::PathBuf, process::Command};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

fn run(src: &str, name: &str) -> std::process::Output {
    let dir = std::env::temp_dir().join(format!("mimas-run-checks-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let file = dir.join(name);
    std::fs::write(&file, src).unwrap();
    Command::new(lina_bin()).arg("run").arg(&file).output().unwrap()
}

#[test]
fn a_failing_check_fails_the_run() {
    let out = run("let w = 20px\nlet xs = [1, 2, 3]\ncheck xs.len() == 3\ncheck w == 30px\n", "fail.lina");
    let err = String::from_utf8_lossy(&out.stderr);
    assert_eq!(out.status.code(), Some(1), "{err}");
    assert!(err.contains("20px == 30px"), "{err}");
    assert!(err.contains("1 of 2 checks failed"), "{err}");
}

#[test]
fn passing_checks_pass_the_run() {
    let out = run("let xs = [1, 2, 3]\ncheck xs.len() == 3\ncheck xs[2] == 3\n", "pass.lina");
    assert!(out.status.success(), "{}", String::from_utf8_lossy(&out.stderr));
}

#[test]
fn odin_directory_package_runs_and_rejects_cycles() {
    let root = std::env::temp_dir().join(format!("mimas-cli-odin-pkg-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("math")).unwrap();
    std::fs::write(
        root.join("math/vec.lina"),
        "pub struct Vec2 { pub x: float, pub y: float }\nfn raw_sum(v: Vec2) -> float { v.x + v.y }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("math/ops.lina"),
        "pub fn sum(v: Vec2) -> float { raw_sum(v) }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("sibling.lina"),
        "fn bonus() -> float { 5.0 }\n",
    )
    .unwrap();
    std::fs::write(
        root.join("main.lina"),
        "use \"./math\";\nuse math::Vec2;\nlet v = Vec2 { x = 10.0, y = 27.0 };\ncheck math::sum(v) + bonus() == 42.0\n",
    )
    .unwrap();

    let out = Command::new(lina_bin())
        .arg("run")
        .arg(&root)
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // Cyclic package directory must fail `mimas check` with a clear cycle diagnostic.
    let cyc = std::env::temp_dir().join(format!("mimas-cli-odin-cycle-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&cyc);
    std::fs::create_dir_all(cyc.join("a")).unwrap();
    std::fs::create_dir_all(cyc.join("b")).unwrap();
    std::fs::write(cyc.join("main.lina"), "use \"./a\";\nlet x = a::f();\n").unwrap();
    std::fs::write(cyc.join("a/a.lina"), "use \"../b\";\npub fn f() -> int { b::g() }\n").unwrap();
    std::fs::write(cyc.join("b/b.lina"), "use \"../a\";\npub fn g() -> int { a::f() }\n").unwrap();

    let out_cyc = Command::new(lina_bin())
        .arg("check")
        .arg(&cyc)
        .output()
        .unwrap();
    assert!(!out_cyc.status.success(), "cyclic package must fail check");
    let combined = format!(
        "{}{}",
        String::from_utf8_lossy(&out_cyc.stdout),
        String::from_utf8_lossy(&out_cyc.stderr)
    );
    assert!(
        combined.contains("cyclic package import: a -> b -> a"),
        "expected cycle diagnostic, got:\n{combined}"
    );
    let _ = std::fs::remove_dir_all(&root);
    let _ = std::fs::remove_dir_all(&cyc);
}

// A `()!` fn whose last statement is a raising native with `!`, called
// with `!` from another `()!` fn. The cleaner's `uses()` left out
// `UnwrapUnit`, so the call's result register was never kept and codegen
// panicked in `i2r` (found writing tools/memex-key).
#[test]
fn unit_result_propagates_through_two_fns() {
    let out = run(
        "fn save() -> ()! { std::fs::write(\"/dev/null\", \"x\")!; return; }\nfn rem() -> ()! { save()!; print(\"after\"); return; }\nrem() absolve |e| print(f\"{e}\")\ncheck true\n",
        "unit_unwrap.lina",
    );
    let err = String::from_utf8_lossy(&out.stderr);
    assert!(out.status.success(), "{err}");
    assert!(String::from_utf8_lossy(&out.stdout).contains("after"), "{err}");
}

// A single-file script pulls a library in with `use "path";`, relative to the
// file that wrote the line; includes chain, load once, and a `./` path with
// no file fails before the run. r[verify lina.use.file]
#[test]
fn single_file_use_includes_a_relative_file() {
    let root = std::env::temp_dir().join(format!("lina-cli-use-file-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("lib")).unwrap();
    std::fs::create_dir_all(root.join("suite")).unwrap();
    std::fs::write(root.join("lib/base.lina"), "fn base() -> int { 40 }\n").unwrap();
    // `kit` includes `base` as a sibling; the script reaches `kit` by a `../` path
    // and also names `base` again, which must not load it twice.
    std::fs::write(root.join("lib/kit.lina"), "use \"base\";\nfn kit() -> int { base() + 1 }\n").unwrap();
    std::fs::write(
        root.join("suite/main.lina"),
        "use \"../lib/kit\";\nuse \"../lib/base.lina\";\nuse \"some-page\";\ncheck kit() + 1 == 42\ncheck base() == 40\n",
    )
    .unwrap();
    let out = Command::new(lina_bin())
        .arg("run")
        .arg(root.join("suite/main.lina"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    std::fs::write(root.join("suite/broken.lina"), "use \"./missing\";\ncheck true\n").unwrap();
    let out = Command::new(lina_bin())
        .arg("run")
        .arg(root.join("suite/broken.lina"))
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("use \"./missing\"") && text.contains("names no file"), "{text}");
    let _ = std::fs::remove_dir_all(&root);
}

// A `.memex` page imports as a module: its code cards concat, prose and
// other card kinds stay on the page, and the page's own `check` lines are
// the page's tests, not the importer's. `use "page:<name>"` finds the page
// in MEMEX_PAGES_DIR or a `lessons`/`host/web/lessons` dir on the
// importing file's or the working directory's ancestor walk.
// r[verify lina.use.memex.module]
#[test]
fn memex_page_imports_as_a_module() {
    let root = std::env::temp_dir().join(format!("lina-cli-use-memex-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&root);
    std::fs::create_dir_all(root.join("pages")).unwrap();
    std::fs::create_dir_all(root.join("suite")).unwrap();
    std::fs::write(
        root.join("pages/kit-page.memex"),
        "A heading for the page, in Typst prose, not code.\n\n\
         ```data\nscratch\na,b\n1,2\n```\n\n\
         ```lina\nfn answer() -> int { 42 }\n\n// the page's own tests stay on the page\ncheck answer() == 42\ncheck 1 == 2\n```\n\n\
         More prose, still not code.\n",
    )
    .unwrap();
    std::fs::write(
        root.join("suite/main.lina"),
        "use \"page:kit-page\";\ncheck answer() == 42\n",
    )
    .unwrap();
    let out = Command::new(lina_bin())
        .env("MEMEX_PAGES_DIR", root.join("pages"))
        .arg("run")
        .arg(root.join("suite/main.lina"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "the page's `check 1 == 2` must not leak into the import\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );

    // `use "./x.memex"` names the file next to the script; a bare
    // `use "x"` falls through to `x.memex` after the script suffixes.
    std::fs::write(
        root.join("suite/sibling.memex"),
        "```lina\nfn near() -> int { 7 }\ncheck near() == 0\n```\n",
    )
    .unwrap();
    std::fs::write(
        root.join("suite/near.lina"),
        "use \"./sibling.memex\";\ncheck near() == 7\n",
    )
    .unwrap();
    std::fs::write(
        root.join("suite/near2.lina"),
        "use \"sibling\";\ncheck near() == 7\n",
    )
    .unwrap();
    for name in ["near.lina", "near2.lina"] {
        let out = Command::new(lina_bin())
            .arg("run")
            .arg(root.join("suite").join(name))
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{name}\nstdout: {}\nstderr: {}",
            String::from_utf8_lossy(&out.stdout),
            String::from_utf8_lossy(&out.stderr)
        );
    }

    // `page:` is a strong name: missing pages fail like missing files.
    std::fs::write(root.join("suite/nopage.lina"), "use \"page:ghost\";\ncheck true\n").unwrap();
    let out = Command::new(lina_bin())
        .env("MEMEX_PAGES_DIR", root.join("pages"))
        .arg("run")
        .arg(root.join("suite/nopage.lina"))
        .output()
        .unwrap();
    let text = format!("{}{}", String::from_utf8_lossy(&out.stdout), String::from_utf8_lossy(&out.stderr));
    assert!(!out.status.success(), "{text}");
    assert!(text.contains("`use \"page:ghost\"` names no file"), "{text}");
    let _ = std::fs::remove_dir_all(&root);
}

// r[verify lina.use.memex.module] r[verify lina.use.file]
#[test]
fn import_graph_preserves_units() {
    let root = std::env::temp_dir().join(format!("lina-units-{}", std::process::id()));
    std::fs::create_dir_all(root.join("parts")).unwrap();
    let write = |name: &str, text: &str| std::fs::write(root.join(name), text).unwrap();
    write("parts/base.lina", "pub const LOAD = 1kg; unit tile; unit pairtile = 2tile; pub fn beam(w: N/m) -> N/m { w }");
    write("parts/model.memex", r#"A page
```lina
use "./base.lina";
unit rack = 3pairtile;
check 1tile == 2tile
let example = 1kg + 1s;
check {
    let bad = 2kg;
    bad == 1s
}
```
```lina
fn tiles(x: rack) -> tile { x }
```
"#);
    write("left.lina", "use \"page:parts/model\";\nfn width() -> tile { tiles(2rack) }");
    let run = |src: &str, ok: bool, needle: &str| {
        write("main.lina", src);
        let out = Command::new(lina_bin())
            .env("MEMEX_PAGES_DIR", &root).arg("run").arg(root.join("main.lina")).output().unwrap();
        let msg = String::from_utf8_lossy(&out.stderr);
        let msg = format!("{}{msg}", String::from_utf8_lossy(&out.stdout));
        assert!(out.status.success() == ok && msg.contains(needle), "{src}\n{msg}");
    };
    run("use \"./left.lina\";\nuse \"./parts/model.memex\";\ncheck width().to(1tile) == 12.0\ncheck beam(320kg/m * 9.81m/s^2) > 0N/m", true, "");
    run("use \"./left.lina\";\nlet a = beam(320kg/m);", false, "argument `w`");
    run("use \"./parts/base.lina\" as k;\nlet a = k::beam(320kg/m);", false, "argument `w`");
    run("use \"./parts/base.lina\" as k;\nlet a = k::LOAD + 1s;", false, "cannot add");
    run("use \"page:parts/model\";\nlet a = tiles(1s);", false, "argument `x`");
    run("use \"absent.lina\";", false, "names no file");
    write("parts/base.lina", "use \"../left.lina\";");
    run("use \"./left.lina\";", false, "cyclic `use`");
    std::fs::remove_dir_all(root).unwrap();
}
