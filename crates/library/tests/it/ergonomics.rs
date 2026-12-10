//! The ergonomics wave (Item 59): `re"…"`, `process::output`, `json`, int→float
//! widening, the collection prelude, format specs, flow typing, derived enum
//! names, unit lifts, `≈ ± tol`, `rem`/`wrap` and the aliasing lint. One
//! section per feature; each case runs a whole program through the std VM.

// ── `re"…"`: a checked regex literal with infallible methods ──────────────

// r[verify lina.str.re]
test_run!(
    re_literal_methods,
    r#"re"^v(\d+)\.(\d+)$".is_match("v1.2")"# => "true",
    r#"re"^v(\d+)\.(\d+)$".captures("v12.3")"# => r#"["v12.3", "12", "3"]"#,
    r#"re"^v(\d+)$".captures("x")"# => "[]",
    r#"re"\d+".find("ab")"# => "null",
    r#"re"\d+".find("a42b")"# => r#""42""#,
    r#"re"\d+".find_all("a1 b22 c333")"# => r#"["1", "22", "333"]"#,
    r#"re"(\w)(\d)".captures_all("a1 b2")"# => r#"[["a1", "a", "1"], ["b2", "b", "2"]]"#,
    r#"re"(\w)=(\d)".replace("a=1 b=2", "$2$1")"# => r#""1a b=2""#,
    r#"re"(\w)=(\d)".replace_all("a=1 b=2", "$2$1")"# => r#""1a 2b""#,
    r#"re"\s*,\s*".split("a , b,c")"# => r#"["a", "b", "c"]"#,
);

// the JavaScript `/pattern/flags` body the lifter writes keeps its meaning:
// `i`, `m` and `s` become inline groups, `g` changes nothing
// r[verify lina.str.re]
test_run!(
    re_literal_js_form,
    r#"re"/HELLO/gi".is_match("say hello")"# => "true",
    r#"re"/HELLO/g".is_match("say hello")"# => "false",
    r#"re"/a.b/s".is_match("a\nb")"# => "true",
    r#"re"/[ymd]/".source()"# => r#""[ymd]""#,
);

// a runtime pattern goes through `regex::new`, which raises on a bad one;
// a literal argument is validated like `re"…"` and so cannot raise
// r[verify lina.str.re]
test_run!(
    re_dynamic_new,
    "use std::regex;",
    r#"{ let p = "(" + ""; (regex::new(p) absolve |_| regex::new("none")).source() }"# => r#""none""#,
    r#"{ let p = "x+" + ""; regex::new(p)!.find("axxb") }"# => r#""xx""#,
    r#"{ let r: regex::Regex = regex::new("b"); r.is_match("abc") }"# => "true",
);

// r[verify lina.str.re]
test_fail!(
    re_literal_bad_pattern_is_a_compile_error,
    r#"let r = re"a(b";"#,
    r#"let r = re"[z-a]";"#,
    "use std::regex;\nlet r = regex::new(\"(\");",
);

// ── `process::output`: exit code and both streams, never raised ───────────

// r[verify lina.std.process.output]
#[cfg(unix)]
test_run!(
    process_output_keeps_failing_runs,
    "use std::process;",
    r#"process::output("sh", ["-c", "echo hi; echo err >&2; exit 3"])!.code"# => "3",
    r#"process::output("sh", ["-c", "echo hi; exit 3"])!.stdout"# => r#""hi\n""#,
    r#"process::output("sh", ["-c", "echo err >&2"])!.stderr"# => r#""err\n""#,
    r#"process::output("cat", [], "piped")!.stdout"# => r#""piped""#,
    r#"(process::output("definitely-not-a-binary-xyz", []) absolve |_| process::Output { code: -9, stdout: "", stderr: "" }).code"# => "-9",
);

// ── a failed write dropped by `absolve |_| {}` warns ──────────────────────

fn warnings_matching(src: &str, needle: &str) -> usize {
    let audit = vm::Vm::audit_files(&[("main", src)], library::std).unwrap();
    audit.warnings.iter().filter(|w| w.to_string().contains(needle)).count()
}

// r[verify lina.lint.dropped-write]
#[test]
fn dropped_write_warns() {
    let src = r#"use std::fs;
        fs::write("/nonexistent/a", "x") absolve |_| {};
        fs::write("/nonexistent/a", "x") absolve |_| ();
        fs::make_dir("/nonexistent/b") absolve |_| {};
        fs::remove("/nonexistent/c") absolve |_| {};"#;
    assert_eq!(warnings_matching(src, "dropped without a trace"), 4);
}

// a named binding says the drop is on purpose; reads and handlers that do
// something stay quiet
// r[verify lina.lint.dropped-write]
#[test]
fn dropped_write_opt_outs_stay_quiet() {
    let src = r#"use std::fs;
        fs::write("/nonexistent/a", "x") absolve |_why| {};
        fs::write("/nonexistent/a", "x") absolve |e| warn(e);
        let s = fs::read("/nonexistent/c") absolve |_| "";
        print(s);"#;
    assert_eq!(warnings_matching(src, "dropped without a trace"), 0);
}
