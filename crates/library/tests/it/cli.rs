//! Exercise the full parse → solve → emit → native path with Lina programs.
const CONFIG: &str = r#"
use std::cli;
use std::sys;
enum Mode { Fast, VerySlow }
struct Model { hidden_size: int = 9, lr: float = 0.1 }
struct Common { dry_run: bool = true @short("d") }
struct Args {
    model: Model = Model { hidden_size = 12 },
    common: Common @flatten,
    steps: int = 2 + 3 @short("s") @help("Step count"),
    mode: Mode = Mode::Fast,
    title: str? = "start" @name("label"),
    memo: str?,
    tags: [str] = ["base"],
    internal: str = "private" @hidden,
    source: str @positional,
    rest: [str] = [] @positional,
}
fn round(cfg: Args) -> bool {
    let back: Args = cli::parse(cli::to_args(cfg))!
    back == cfg
}
"#;

// r[verify lina.std.cli.parse]
test_run!(
    defaults_and_tags,
    CONFIG,
    r#"fields!(Args)[2].attrs.keys.map(|m| m.name)"# => r#"["short", "help"]"#,
    r#"{ let a: Args = cli::parse(["here"])!; (a.model.hidden_size, a.steps, a.title, a.memo, a.common.dry_run, a.tags) }"# => r#"[12, 5, "start", null, true, ["base"]]"#,
    r#"{ let a: Args = cli::parse(["here","-s","-42","--model.lr=-0.5","--dry-run=false","--label","-v","--tags","a","--tags=b","--mode","very-slow","--internal=z","--","--help"])!; a.steps == -42 && a.model.lr == -0.5 && !a.common.dry_run && a.title == "-v" && a.tags == ["a","b"] && a.mode == Mode::VerySlow && a.internal == "z" && a.rest == ["--help"] }"# => "true",
    r#"{ let a: Args = cli::parse(["-d","--no-tags","--no-label","here"])!; a.common.dry_run && a.tags.len() == 0 && a.title == null }"# => "true",
);

// r[verify lina.std.cli.to-args]
test_run!(
    pipeline,
    CONFIG,
    r#"{ let a: Args = cli::parse(["--memo=--help","--label=","--tags=-v","--","--help"])!; round(a) }"# => "true",
    r#"round(Args { common = Common {}, memo = null, source = "" })"# => "true",
    r#"round(Args { common = Common { dry_run = false }, steps = -42, model = Model { lr = -0.5 }, mode = Mode::VerySlow, title = null, memo = "", tags = [], source = "-v", rest = ["", "two words","--help","--"] })"# => "true",
    r#"round(Args { common = Common {}, internal = "--help", memo = "--no-tags", tags = ["a","a","-v",""," x "], title = "a=b", source = "--", rest = ["-3"] })"# => "true",
    r#"{ let a: Args = cli::parse(["--steps=-42","--no-dry-run","--no-tags","--no-label","--","-v"])!; let xs = cli::to_args(a); xs == cli::to_args(a) && "--steps=-42" in xs && "--no-dry-run" in xs && "--no-tags" in xs && "--no-label" in xs && "--" in xs }"# => "true",
);

const COMMANDS: &str = r#"
use std::cli;
struct Copy { file: str @positional, times: int = 1 }
enum Action { ListAll, CopyFile(Copy), Add { key: str @positional, count: int } }
struct Job { verbose: bool = false, action: Action }
fn same(words: [str]) -> bool {
    let job: Job = cli::parse(words)!
    let back: Job = cli::parse(cli::to_args(job))!
    back == job
}
"#;
// r[verify lina.std.cli.parse]
// r[verify lina.std.cli.to-args]
test_run!(
    commands,
    COMMANDS,
    r#"same(["list-all"])"# => "true",
    r#"same(["--verbose","copy-file","--times=2","--","-v"])"# => "true",
    r#"same(["add","--count=-2","two words"])"# => "true",
);

// r[verify lina.std.cli.schema]
test_run!(
    descriptions,
    CONFIG,
    r#"{ let s = cli::help("fit","Train"); s.contains("Step count") && s.contains("--model.hidden-size") && s.contains("-s") && !s.contains("internal") }"# => "true",
    r#"{ let s = cli::schema("fit","Train"); s.contains("\"hidden\":true") && s.contains("internal") && s.contains("--label") && s.contains("\"default\":12") }"# => "true",
    r#"{ let a: Args = cli::parse(["x"])!; cli::schema("fit","Train",a) == cli::schema("fit","Train") }"# => "true",
);

// r[verify lina.std.cli.parse]
test_run!(
    options_and_env,
    r#"use std::cli; use std::sys;
    struct Config { path: str = "fallback" @env("PATH") }
    struct Settings { allow_env: bool, prog: str = "demo", about: str = "Test", version: str = "1", json_errors: bool = true }"#,
    r#"{ let a: Config = cli::parse([])!; a.path == (sys::env("PATH") ?? "fallback") }"# => "true",
    r#"{ let a: Config = cli::parse(["--path=direct"])!; a.path }"# => r#""direct""#,
    r#"{ let a: Config = cli::parse_with(Settings { allow_env = false }, [])!; a.path }"# => r#""fallback""#,
    r#"{ let a: Config = cli::parse_with(Settings { allow_env = false }, ["--bad"]) absolve |e| Config { path = f"{e}" }; a.path.contains("\"error\"") }"# => "true",
);

// r[verify lina.std.cli.parse]
test_run!(
    diagnostics,
    r#"use std::cli;
    enum Mode { Fast, Slow }
    struct Bad { a: int @short("x"), b: int @short("x") }
    struct Test { steps: int, mode: Mode = Mode::Fast, message: str = "" }
    fn error(words: [str]) -> str {
        let a: Test = cli::parse(words) absolve |e| Test { steps = 0, message = f"{e}" }
        a.message
    }"#,
    r#"error([])"# => r#""missing required --steps""#,
    r#"error(["--step"]).contains("did you mean --steps")"# => "true",
    r#"error(["--steps"]).contains("missing value")"# => "true",
    r#"error(["--steps=bad"]).contains("expected int")"# => "true",
    r#"error(["--steps=2","--mode=bad"]).contains("fast|slow")"# => "true",
    r#"error(["--steps=1","extra"]).contains("unexpected positional")"# => "true",
    r#"{ let b: Bad = cli::parse([]) absolve |e| Bad { a = if f"{e}".contains("duplicate flag -x") { 1 } else { 0 }, b = 0 }; b.a }"# => "1",
);

// r[verify lina.std.cli.to-args]
test_run!(
    nested_and_resets,
    r#"use std::cli;
    struct Limits { low: int = -1 }
    struct Bounds { limits: Limits }
    struct Request {
        bounds: Bounds,
        switches: [bool] = [true],
        note: str? = null,
        rest: [str] = ["seed"] @positional,
    }"#,
    r#"{ let v: Request = cli::parse(["--bounds.limits.low=-8","--no-rest","--switches=false","--switches=true"])!; let again: Request = cli::parse(cli::to_args(v))!; v.bounds.limits.low == -8 && v.rest.len() == 0 && v.switches == [false,true] && v == again }"# => "true",
);

// Run the process-exit native only in a child of this test binary.
// r[verify lina.std.cli.schema]
#[test]
fn exit_contract() {
    const CASE: &str = "LINA_CLI_EXIT_CASE";
    if let Ok(args) = std::env::var(CASE) {
        super::test_runner::try_execute(&format!(
            r#"use std::cli; struct Args {{ x: int @help("Count") }}
               let cfg: Args = cli::parse_or_exit("count", "Demo", {args});"#
        ))
        .unwrap();
        panic!("expected an exit");
    }
    for (args, status, needle) in [
        (r#"["--help"]"#, 0, "Count"),
        (r#"["-h"]"#, 0, "Usage: count"),
        (r#"["--help-json"]"#, 0, r#""prog":"count""#),
        (r#"["--json"]"#, 2, r#""error":"missing required --x""#),
        (r#"["--bad"]"#, 2, "unknown flag --bad"),
        (r#"["--bad","--json"]"#, 2, r#""error":"unknown flag --bad"#),
    ] {
        let out = std::process::Command::new(std::env::current_exe().unwrap())
            .args(["--exact", "cli::exit_contract", "--nocapture"])
            .env(CASE, args)
            .output()
            .unwrap();
        assert_eq!(out.status.code(), Some(status), "{out:?}");
        let bytes = if status == 0 { out.stdout } else { out.stderr };
        assert!(String::from_utf8_lossy(&bytes).contains(needle), "{args}");
    }
}
