test_run!(
    path_glob_recursive_braces_and_pipeline,
    r#"{
        use std::Path;

        let root = Path::mkdtemp("mimas-glob-it-")!;
        (root / "sub" / "deep").mkdir()!;
        (root / "empty").mkdir()!;

        (root / "top.mimas").write_text("print(1)\n")!;
        (root / "sub" / "a.mimas").write_text("// TODO fix a\nlet x = 1\n")!;
        (root / "sub" / "deep" / "b.mimas").write_text("")!;
        (root / "sub" / "note.lit").write_text("hello\n")!;
        (root / "sub" / "c1.txt").write_text("c1\n")!;
        (root / "sub" / "c2.txt").write_text("c2\n")!;
        (root / "sub" / "c9.txt").write_text("c9\n")!;

        // Recursive **/*.mimas matches depth 0, 1, and 2 in sorted order
        let mimas_names = root
            .glob("**/*.mimas")!
            .where(|p| p.size()! > 0)
            .each(|p| p.name());

        // Brace expansion {mimas,lit}
        let both_count = root.glob("**/*.{mimas,lit}")!.len();

        // Single-level ? and [1-2] character class
        let digit_names = (root / "sub")
            .glob("c[1-2].txt")!
            .each(|p| p.stem());

        // Negated character class [!1-2]
        let neg_names = (root / "sub")
            .glob("c[!1-2].txt")!
            .each(|p| p.stem());

        // Trailing slash matches directories only
        let dir_names = root.glob("*/")!.each(|p| p.name());

        // Static Path::glob with absolute pattern
        let abs_pat = f"{root}/sub/*.mimas";
        let static_hits = Path::glob(abs_pat)!.each(|p| p.name());

        // Non-existent subdir returns empty list rather than raising
        let missing_hits = (root / "nope").glob("**/*")!;

        // Invalid glob pattern raises cleanly
        let bad = root.glob("[unclosed") absolve |e| {
            if f"{e}".contains("unclosed") { [] } else { [root] }
        };

        // Ord on Path allows .sorted()
        let rev = [root / "z", root / "a"].sorted().each(|p| p.name());

        root.remove()!;
        mimas_names == ["a.mimas", "top.mimas"]
            && both_count == 4
            && digit_names == ["c1", "c2"]
            && neg_names == ["c9"]
            && dir_names == ["empty", "sub"]
            && static_hits == ["a.mimas"]
            && missing_hits.is_empty()
            && bad.is_empty()
            && rev == ["a", "z"]
    }"# => "true"
);

test_run!(
    str_and_list_grep_sed_lines_pipelines,
    r#"{
        let text = "ok port=5173\nFAIL port=5199 host=local\nok port=3340\nFAIL port=8080 host=dev\n";

        // Literal regex narrows directly to str / [str] without `!`
        let fails_direct = text.grep("^FAIL");
        let fails_piped = text.lines().grep("^FAIL");
        let swapped = "a=1 b=22".sed("(\\w+)=(\\d+)", "$2:$1");
        let first_only = "foo foo foo".sed_first("foo", "bar");
        let list_sed = text
            .lines()
            .grep("^FAIL")
            .sed("port=(\\d+)", "p:$1")
            .sed_first("FAIL ", "");

        // Dynamic pattern keeps honest `T!` raising on bad regex
        let dyn_pat = "port=(\\d+)";
        let dyn_res = "port=42".sed(dyn_pat, "[$1]")!;
        let bad_pat = "[unclosed";
        let raised = "abc".sed(bad_pat, "x") absolve |_| "caught";

        fails_direct == fails_piped
            && fails_direct.len() == 2
            && swapped == "1:a 22:b"
            && first_only == "bar foo foo"
            && list_sed == ["p:5199 host=local", "p:8080 host=dev"]
            && dyn_res == "[42]"
            && raised == "caught"
    }"# => "true"
);

test_run!(
    path_lines_grep_sed_and_iter_where_each,
    r#"{
        use std::Path;

        let dir = Path::mkdtemp("mimas-path-pipe-")!;
        let f = dir / "log.txt";
        f.write_text("v1: ok\nv2: WARN disk\nv3: WARN mem\n")!;

        let ls = f.lines()!;
        let warns = f.grep("WARN")!;
        let bumped = f.sed("v(\\d+)", "r$1")!;
        let first = f.sed_first("v(\\d+)", "head$1")!;

        // Lazy Iter also supports terse `where` and `each`
        let lazy = [1, 2, 3, 4, 5]
            .iter()
            .where(|x| x % 2 == 1)
            .each(|x| x * 10)
            .to_list();

        dir.remove()!;
        ls.len() == 3
            && warns == ["v2: WARN disk", "v3: WARN mem"]
            && bumped == "r1: ok\nr2: WARN disk\nr3: WARN mem\n"
            && first == "head1: ok\nv2: WARN disk\nv3: WARN mem\n"
            && lazy == [10, 30, 50]
    }"# => "true"
);

#[test]
fn invalid_literal_regex_rejected_at_compile_time() {
    let err = format!(
        "{:?}",
        crate::test_runner::try_execute(r#"let _ = "abc".sed("[unclosed", "x");"#)
            .expect_err("expected compile error on invalid sed regex")
    );
    assert!(
        err.contains("unclosed") || err.contains("regex") || err.contains("BadLiteralArg"),
        "expected regex compile error, got: {err}"
    );
    let err2 = format!(
        "{:?}",
        crate::test_runner::try_execute(r#"let _ = ["abc"].grep("(");"#)
            .expect_err("expected compile error on invalid [str].grep regex")
    );
    assert!(
        err2.contains("unclosed") || err2.contains("regex") || err2.contains("BadLiteralArg"),
        "expected regex compile error on [str].grep, got: {err2}"
    );
}
