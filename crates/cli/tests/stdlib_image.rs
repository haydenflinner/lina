//! Test the CLI binary itself, including the build script's feature selection.
//! Equal output alone would also pass if every image silently fell back.
use std::{path::PathBuf, process::Command};

fn lina_bin() -> PathBuf {
    std::env::var_os("NEXTEST_BIN_EXE_lina")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from(env!("CARGO_BIN_EXE_lina")))
}

fn compare(source: &str, expected_exit: i32, requires_source: bool) -> String {
    let run = |image| {
        Command::new(lina_bin())
            .args(["run", "-e", source])
            .env("LINA_STDLIB_IMAGE", image)
            .env("LINA_BUILT_DECLS", "1")
            .env("LINA_LAZY_STD", "1")
            .env("LINA_SOLVE_TIMING", "1")
            .output()
            .unwrap()
    };
    let image = run("1");
    let canonical = run("0");
    let log = String::from_utf8(image.stderr).unwrap();
    let baseline = String::from_utf8(canonical.stderr).unwrap();
    assert_eq!(canonical.status.code(), Some(expected_exit), "{baseline}");
    assert_eq!(image.status, canonical.status, "{log}");
    assert_eq!(image.stdout, canonical.stdout);
    assert_eq!(log.matches("PREPARE_IMAGE decode:").count(), 1, "{log}");
    assert_eq!(
        log.contains("PREPARE_NEW shadows:"),
        requires_source,
        "{log}"
    );
    assert!(!baseline.contains("PREPARE_IMAGE"));
    assert!(baseline.contains("PREPARE_NEW shadows:"));
    log
}

#[test]
fn scalar_const_and_impl_without_laws_stay_on_image() {
    compare(
        r#"
        pact Size { fn size(self) -> int; }
        struct Cell { n: int }
        const WHO = "guest";
        impl Size for Cell { fn size(self) -> int { self.n } }
        check Cell { n = 3 }.size() == 3
        print(WHO)
    "#,
        0,
        false,
    );
}

#[cfg(feature = "dataframe")]
#[test]
fn full_image_runs_frame_operations() {
    compare(
        r#"
        use std::polars::*;
        let df = table { a, b
            1, -2.5
            (1 + 2), 0.5
        };
        check df.pull("a")!.len() == 2
        print(df.pull("a")![1])
    "#,
        0,
        false,
    );
}

#[test]
fn shipped_pact_laws_still_run() {
    let log = compare(
        "
        struct Token { n: int }
        impl Add for Token {
            type Out = Token;
            fn add(self, o: Token) -> Token { self }
        }
    ",
        1,
        true,
    );
    assert!(log.contains("commutative"), "{log}");
}
