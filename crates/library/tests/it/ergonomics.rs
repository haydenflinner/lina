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

// ── `std::json`: typed encode/decode and RFC 8259 quoting ─────────────────

const JSON_DECLS: &str = "use std::json;
use std::parse;
struct Hero { name: str, hp: int, title: str? }
enum Shape { Dot, Circle(float), Rect { w: float, h: float } }
struct Node { v: int, next: Node? }
struct Box<T> { item: T }";

// r[verify lina.std.json]
test_run!(
    json_quote_escapes_controls,
    "use std::json;\nuse std::parse;",
    r#"json::quote("a\"b\\c")"# => r#""\"a\\\"b\\\\c\"""#,
    r#"json::quote("\u{1b}[0m\u{0}")"# => r#""\"\\u001b[0m\\u0000\"""#,
    r#"json::quote("t\tn\nr\rb\u{8}f\u{c}")"# => r#""\"t\\tn\\nr\\rb\\bf\\f\"""#,
    r#"parse::from_json(json::quote("\u{1}\u{1f}é"))!.as_str()!"# => r#""\u{1}\u{1f}é""#,
);

// r[verify lina.std.json]
test_run!(
    json_encode_any_value,
    JSON_DECLS,
    r#"json::encode(Hero { name: "ada", hp: 3, title: null })!"# => r#""{\"name\":\"ada\",\"hp\":3,\"title\":null}""#,
    r#"json::encode([Shape::Dot, Shape::Circle(1.5), Shape::Rect { w: 2.0, h: 3.0 }])!"# => r#""[\"Dot\",{\"Circle\":1.5},{\"Rect\":{\"w\":2.0,\"h\":3.0}}]""#,
    r#"json::encode({a: 1, b: 2})!"# => r#""{\"a\":1,\"b\":2}""#,
    r#"json::encode((1, "x"))!"# => r#""[1,\"x\"]""#,
    r#"json::encode([1.5, 0.0 / 0.0])!"# => r#""[1.5,null]""#,
    r#"json::encode("q\"")!"# => r#""\"q\\\"\"""#,
);

// r[verify lina.std.json]
test_run!(
    json_decode_into_the_expected_type,
    JSON_DECLS,
    r#"{ let h: Hero = json::decode("{\"name\":\"ada\",\"hp\":30,\"extra\":1}")!; (h.name, h.hp, h.title) }"# => r#"["ada", 30, null]"#,
    r#"{ let hs: [Hero] = json::decode("[{\"name\":\"b\",\"hp\":1,\"title\":\"Dr\"}]")!; hs[0].title }"# => r#""Dr""#,
    r#"{ let ss: [Shape] = json::decode("[\"Dot\",{\"Circle\":2.5},{\"Rect\":{\"w\":1,\"h\":2}}]")!; ss == [Shape::Dot, Shape::Circle(2.5), Shape::Rect { w: 1.0, h: 2.0 }] }"# => "true",
    r#"{ let n: Node = json::decode("{\"v\":1,\"next\":{\"v\":2,\"next\":null}}")!; n.next!.v }"# => "2",
    r#"{ let d: {int} = json::decode("{\"a\":1,\"b\":2}")!; d["b"] }"# => "2",
    r#"{ let t: (int, str) = json::decode("[1, \"a\"]")!; t.1 }"# => r#""a""#,
    r#"{ let f: float = json::decode("3")!; f }"# => "3.0",
    r#"{ let b: Box<[int]> = json::decode("{\"item\":[1,2]}")!; b.item }"# => "[1, 2]",
    r#"{ let v: parse::Value = json::decode("{\"x\":[1,2]}")!; v.get("x").at(1).float_or(0.0) }"# => "2.0",
);

// a round trip through text gives the same value back
// r[verify lina.std.json]
test_run!(
    json_round_trip,
    JSON_DECLS,
    r#"{ let s = [Shape::Rect { w: 1.0, h: 2.0 }, Shape::Dot]; let back: [Shape] = json::decode(json::encode(s)!)!; back == s }"# => "true",
    r#"{ let h = Hero { name: "x\ny", hp: -4, title: "t" }; let back: Hero = json::decode(json::encode(h)!)!; back == h }"# => "true",
);

// the wrong kind, a missing required field and a bad variant raise with a path
// r[verify lina.std.json]
test_run!(
    json_decode_errors_name_the_path,
    &(JSON_DECLS.to_string() + "
     fn hero(raw: str) -> str { let h: Hero = json::decode(raw) absolve |e| Hero { name: f\"{e}\", hp: 0, title: null }; h.name }
     fn heroes(raw: str) -> str { let hs: [Hero] = json::decode(raw) absolve |e| [Hero { name: f\"{e}\", hp: 0, title: null }]; hs[0].name }
     fn shape(raw: str) -> str { let s: Shape = json::decode(raw) absolve |e| Shape::Dot; f\"{s}\" }
     fn int_of(raw: str) -> int { let n: int = json::decode(raw) absolve |_| -1; n }"),
    r#"hero("{\"name\":\"ada\"}")"# => r#""json::decode: missing field .hp""#,
    r#"heroes("[{\"name\":1,\"hp\":2}]")"# => r#""json::decode: expected a string at [0].name, found a number""#,
    r#"shape("\"Tri\"")"# => r#""Shape::Dot""#,
    r#"int_of("1.5")"# => "-1",
    r#"int_of("7")"# => "7",
);

// `?` passes a decode failure on from a fallible function
// r[verify lina.std.json]
test_run!(
    json_decode_propagates,
    "use std::json;
     struct P { x: int }
     fn load(raw: str) -> P! { let p: P = json::decode(raw)?; p }",
    r#"load("{\"x\":2}")!.x"# => "2",
    r#"(load("nope") absolve |_| P { x: -1 }).x"# => "-1",
);

// ── int → float widening at every typed sink ──────────────────────────────

// r[verify lina.num.widen]
test_run!(
    int_widens_at_every_sink,
    "struct P { x: float }
     fn ret(i: int) -> float { i }
     fn take(x: float) -> float { x * 2.0 }
     let n = 3;",
    "{ let x: float = n; x }" => "3.0",
    "P { x: n }.x" => "3.0",
    "{ let xs: [float] = [n, 2.0]; xs }" => "[3.0, 2.0]",
    "[n, 2.5]" => "[3.0, 2.5]",
    "ret(4)" => "4.0",
    "take(n)" => "6.0",
    "{ let o: float? = n; o }" => "3.0",
    "{ let ys: [float] = []; ys.push(n); ys }" => "[3.0]",
    "{ let x: float = n * 2; x }" => "6.0",
);

// a method `int` lacks and `float` has widens the receiver; one `int` has stays
// r[verify lina.num.widen]
test_run!(
    int_receiver_widens_for_float_methods,
    "let n = 16;",
    "n.sqrt()" => "4.0",
    "(0).sin()" => "0.0",
    "n.abs()" => "16",
    "(-2).abs()" => "2",
);

// a float never narrows to an int
// r[verify lina.num.widen]
test_fail!(
    float_never_narrows,
    "let x: int = 1.5;",
    "fn f(x: float) -> int { x }",
    "struct Q { n: int }\nlet q = Q { n: 2.0 };",
);

// r[verify lina.num.widen]
#[test]
fn big_literal_in_float_slot_warns() {
    assert_eq!(warnings_matching("let x: float = 9007199254740993;", "past 2^53"), 1);
    assert_eq!(warnings_matching("let x: float = 9007199254740992;", "past 2^53"), 0);
}

// ── the everyday collection prelude (shipped Lina, `array_ops.lina`) ──────

// r[verify lina.list.prelude]
test_run!(
    list_prelude_methods,
    "let xs = [3, 1, 4, 1, 5, 9, 2, 6];\nlet none: [int] = [];",
    "xs.first()" => "3",
    "xs.last()" => "6",
    "none.last()" => "null",
    "none.first()" => "null",
    "xs.count(|x| x > 3)" => "4",
    "xs.take(3)" => "[3, 1, 4]",
    "xs.take(99).len()" => "8",
    "xs.drop(5)" => "[9, 2, 6]",
    "xs.drop(99)" => "[]",
    "xs.unique()" => "[3, 1, 4, 5, 9, 2, 6]",
    "xs.group_by(|x| x mod 2)[0]" => "[4, 2, 6]",
    "xs.count_by(|x| x mod 3)[0]" => "3",
    "xs.position(|x| x == 5)" => "4",
    "xs.position(|x| x == 7)" => "null",
    "[1, 2, 3].windows(2)" => "[[1, 2], [2, 3]]",
    "[1, 2, 3, 4, 5].chunks(2)" => "[[1, 2], [3, 4], [5]]",
    "xs.sort_by_cmp(|a, b| b - a)" => "[9, 6, 5, 4, 3, 2, 1, 1]",
    r#"["bb", "a", "ccc"].sort_by_cmp(|a, b| a.len() - b.len())"# => r#"["a", "bb", "ccc"]"#,
);

// a copy is a new list or dict: writing it leaves the original alone
// r[verify lina.list.prelude]
test_run!(
    list_and_dict_copy,
    "{ let a = [1, 2]; let c = a.copy(); c.push(3); (a.len(), c.len()) }" => "[2, 3]",
    "{ let a = [1]; let b = a + []; b.push(2); a.len() }" => "1",
    "{ let d = {a: 1}; let e = d.copy(); e[\"b\"] = 2; (d.len(), e.len()) }" => "[1, 2]",
);

// tuples order item by item, so a list of pairs sorts out of the box
// r[verify lina.list.tuple-ord]
test_run!(
    tuples_sort_lexicographically,
    r#"[(2, "b"), (1, "z"), (1, "a")].sorted()"# => r#"[[1, "a"], [1, "z"], [2, "b"]]"#,
    "[(2, 1), (1, 3)].max()" => "[2, 1]",
    "[(2, 1), (1, 3)].min()" => "[1, 3]",
    "[(1.5, 2), (1.0, 9)].sorted()" => "[[1.0, 9], [1.5, 2]]",
    "[((1, 2), 0), ((1, 1), 5)].sorted()[0].1" => "5",
);

// `d[k] += v` on a dict of numbers starts a missing key at zero
// r[verify lina.dict.compound-zero]
test_run!(
    numeric_dict_compound_from_zero,
    r#"{ let d: {int} = {:}; d["x"] += 1; d["x"] += 2; d["y"] -= 1; (d["x"], d["y"]) }"# => "[3, -1]",
    r#"{ let f: {float} = {:}; f["a"] *= 2.0; f["b"] += 0.5; (f["a"], f["b"]) }"# => "[0.0, 0.5]",
    r#"{ let words = ["a", "b", "a"]; let n: {int} = {:}; for w in words { n[w] += 1; } n["a"] }"# => "2",
    r#"{ let m: {int: int} = {:}; m[7] += 10; m[7] }"# => "10",
);

// ── f-string format specs and string padding ──────────────────────────────

// r[verify lina.fstring.spec]
test_run!(
    fstring_format_specs,
    "use std::fmt;\nlet x = 3.14159;\nlet n = 42;\nlet big = 1234567;",
    r#"f"{x:.2}""# => r#""3.14""#,
    r#"f"[{n:>6}]""# => r#""[    42]""#,
    r#"f"[{n:<6}]""# => r#""[42    ]""#,
    r#"f"[{n:^6}]""# => r#""[  42  ]""#,
    r#"f"{n:06}""# => r#""000042""#,
    r#"f"{-n:05}""# => r#""-0042""#,
    r#"f"{big:,}""# => r#""1,234,567""#,
    r#"f"{1234.5:,.2}""# => r#""1,234.50""#,
    r#"f"{255:x}/{255:X}/{5:b}""# => r#""ff/FF/101""#,
    r#"f"{0.256:.1%}""# => r#""25.6%""#,
    r#"f"{n:+}""# => r#""+42""#,
    r#"f"{n:.1}""# => r#""42.0""#,
    r#"f"[{"ab":>4}][{"ab":*<4}]""# => r#""[  ab][ab**]""#,
    r#"fmt::spec(255, "x")"# => r#""ff""#,
);

// a colon that is not a spec leaves the hole alone
// r[verify lina.fstring.spec]
test_run!(
    fstring_colons_that_are_not_specs,
    "struct P { a: int }\nenum E { A }\nfn f(a: int) -> int { a }",
    r#"f"{P { a: 1 }.a}""# => r#""1""#,
    r#"f"{E::A}""# => r#""E::A""#,
    r#"f"{[1].map(|x: int| f(x + 1))}""# => r#""[2]""#,
);

// r[verify lina.str.pad]
test_run!(
    str_padding,
    r#""5".pad_start(3, "0")"# => r#""005""#,
    r#""abc".pad_start(2, "0")"# => r#""abc""#,
    r#""ab".pad_end(4, ".")"# => r#""ab..""#,
    r#""é".pad_start(3, "-")"# => r#""--é""#,
    r#""x".pad_end(4, "ab")"# => r#""xaba""#,
);

// ── Flow typing: loop exits, stable paths, `in`, `x?` loops ───────────────

// r[verify lina.union.narrow.loop-exit]
test_run!(
    narrows_after_continue_and_break,
    "fn sum(xs: [int?]) -> int { let t = 0; for x in xs { if x == null { continue; } t += x; } t }
fn upto(xs: [int?]) -> [int] { let out: [int] = []; for x in xs { if x == null { break } out.push(x!) } out }",
    "sum([1, null, 3])" => "4",
    "upto([1, 2, null, 4])" => "[1, 2]",
);

// r[verify lina.union.narrow.path]
test_run!(
    narrows_stable_paths,
    "struct P { a: int?, kids: [P] }
fn bump(p: P) -> int { if p.a != null { p.a + 1 } else { 0 } }
fn guard(p: P) -> int { if p.a == null { return -1; } p.a * 10 }
fn deep(p: P) -> int { if p.kids[0].a != null { p.kids[0].a } else { 0 } }
fn look(d: {int}, k: str) -> int { if d[k] != null && d[k] > 2 { d[k] } else { 0 } }
fn old_style(d: {int}, k: str) -> int { if d[k] != null { d[k]! + (d[k] ?? 0) } else { 0 } }",
    "bump(P { a: 4, kids: [] })" => "5",
    "guard(P { a: 4, kids: [] })" => "40",
    "deep(P { a: null, kids: [P { a: 7, kids: [] }] })" => "7",
    r#"look({"k": 3}, "k")"# => "3",
    r#"old_style({"k": 3}, "k")"# => "6",
);

// r[verify lina.union.narrow.in]
test_run!(
    in_narrows_the_index,
    "fn get(d: {int}, k: str) -> int { if k in d { d[k] + 1 } else { 0 } }",
    r#"get({"a": 1}, "a")"# => "2",
    r#"get({"a": 1}, "b")"# => "0",
);

// a write, or a call that can write, ends a path's narrowing
// r[verify lina.union.narrow.path]
test_fail!(
    path_narrowing_ends_at_a_write,
    "struct P { a: int? }\nfn f(p: P) -> int { if p.a != null { p.a = null; p.a + 1 } else { 0 } }",
    "struct P { a: int? }\nfn clear(p: P) { p.a = null; }\nfn f(p: P) -> int { if p.a != null { clear(p); p.a + 1 } else { 0 } }",
    "fn f(d: {int}, k: str) -> int { if k in d { d.remove(k); d[k] + 1 } else { 0 } }",
    "struct P { a: int? }\nfn f(p: P, c: bool) -> int { if p.a != null { if c { p.a = null; } p.a + 1 } else { 0 } }",
);

// r[verify lina.for.nullbind] r[verify lina.while.nullbind]
test_run!(
    null_binding_loops,
    "fn sum(xs: [int?]) -> int { let t = 0; for x? in xs { t += x; } t }
fn next(i: int) -> int? { if i < 3 { i } else { null } }
fn drain() -> [int] { let out: [int] = []; let i = 0; while let v? = next(i) { out.push(v * 10); i += 1; } out }",
    "sum([1, null, 3, null])" => "4",
    "drain()" => "[0, 10, 20]",
);

// ── Data-free enums round-trip through text ──────────────────────────────

// r[verify lina.enum.text]
test_run!(
    enum_parse_and_name,
    "enum Color { Red, DarkGreen }
#[ts(string_union, snake_case)]
enum Kind { PathItem, Line }
#[ts(string_union, kebab_case)]
enum Mode { DryRun }
fn pick(s: str) -> str { (Color::parse(s) ?? Color::Red).name() }",
    r#"Color::parse("DarkGreen") == Color::DarkGreen"# => "true",
    r#"Color::parse("darkgreen")"# => "null",
    "Color::DarkGreen.name()" => r#""DarkGreen""#,
    r#"Kind::parse("path_item") == Kind::PathItem"# => "true",
    "Kind::Line.name()" => r#""line""#,
    "Mode::DryRun.name()" => r#""dry-run""#,
    r#"pick("nope")"# => r#""Red""#,
);

// an enum's own `parse`/`name` wins; a payload enum derives neither
test_run!(
    enum_own_methods_win,
    "enum C { A, B }
impl C { fn name(self) -> str { \"mine\" } }",
    "C::A.name()" => r#""mine""#,
);
test_fail!(
    payload_enums_derive_no_text,
    "enum S { Circle(float), Dot }\nlet s = S::parse(\"Dot\");",
    "enum S { Circle(float), Dot }\nlet n = S::Dot.name();",
);

// ── Units: `v.in(px)` lifts a plain number ────────────────────────────────

// r[verify lina.unit.in]
test_run!(
    in_lifts_into_a_unit,
    "fn up(v: float) -> px↕ { v.in(px↕) }",
    "(3.0).in(px).to(1px)" => "3.0",
    "up(2.5).to(1px)" => "2.5",
    "(2.0 * 3.0).in(px↔).to(1px)" => "6.0",
    "1.5.in(s).to(1s)" => "1.5",
);
test_fail!(
    in_needs_a_unit,
    "let z = 2.0.in(furlongz);",
    "let p: px↕ = 2.0.in(px↔);",
);

// ── `check a ≈ b ± tol` ───────────────────────────────────────────────────

// r[verify lina.check.approx-tol]
test_run!(
    approx_with_tolerance,
    "1.0000001 ≈ 1.0 ± 1e-6" => "true",
    "1.1 ≈ 1.0 ± 1e-6" => "false",
    "100.05 ≈ 100.0 ± 0.1%" => "true",
    "3 ≈ 3.05 ± 0.1" => "true",
    "1.0.approx_within(1.0000001, 1e-6)" => "true",
);

// r[verify lina.check.approx-tol]
#[test]
fn approx_check_failure_says_how_far_off() {
    let text = crate::test_runner::try_execute("assert!(1.0 ≈ 1.5 ± 0.1);").unwrap_err().to_string();
    assert!(text.contains("1.0 ≈ 1.5 ± 0.1 (off by 0.5)"), "{text}");
}

// ── `rem`, `x.wrap(n)`, and the signed `mod` warning ──────────────────────

// r[verify lina.op.rem] r[verify lina.op.wrap]
test_run!(
    rem_and_wrap,
    "-7 rem 3" => "-1",
    "-7 mod 3" => "-1",
    "(-1).wrap(4)" => "3",
    "9.wrap(4)" => "1",
    "(-9).wrap(-4)" => "-1",
    "(-0.5).wrap(2.0)" => "1.5",
    "2 + 7 rem 4 * 1" => "5",
);
test_fail!(wrap_by_zero_raises, "let z = 3.wrap(0);");

// r[verify lina.op.mod-sign]
#[test]
fn signed_mod_warns_and_rem_stays_quiet() {
    let loud = "fn f(a: int, b: int) -> int { (a - b) mod 4 }\nfn g(a: int) -> int { -a % 3 }";
    assert_eq!(warnings_matching(loud, "keeps the sign"), 2);
    let quiet = "fn f(a: int, b: int, n: int) -> int { (a - b) rem 4 + (a + n - 1) mod n + (n - 1) mod 26 + ((a - b) mod n + n) mod n + (a - b).wrap(4) }";
    assert_eq!(warnings_matching(quiet, "keeps the sign"), 1, "only the inner `(a - b) mod n` of the double-mod");
    // `rem` stays a plain name everywhere a name stands
    assert_eq!(warnings_matching("struct T { rem: int }\nlet rem = T { rem: 3 }.rem + 1;", "keeps the sign"), 0);
}

// ── A mutated alias of a shared value warns ───────────────────────────────

// r[verify lina.lint.alias]
#[test]
fn mutated_alias_warns_when_the_source_is_read_later() {
    let loud = "struct P { x: int }
fn f() -> int { let a = P { x: 1 }; let b = a; b.x = 9; a.x }
fn g() -> [int] { let xs = [1]; let ys = xs; ys.push(2); xs }
fn h() -> int { let d = {\"k\": 1}; let e = d; e[\"k\"] = 2; d[\"k\"] ?? 0 }";
    assert_eq!(warnings_matching(loud, "under a second name"), 3);
    let quiet = "struct P { x: int }
fn copy_first() -> int { let a = P { x: 1 }; let b = P { ..a }; b.x = 9; a.x }
fn only_alias() -> int { let a = P { x: 1 }; let b = a; b.x = 9; b.x }
fn read_before() -> int { let a = P { x: 1 }; let n = a.x; let b = a; b.x = 9; n }
fn rebound() -> int { let a = P { x: 1 }; let b = a; b.x = 9; let a = P { x: 2 }; a.x }
fn scalar() -> int { let a = 1; let b = a; b += 1; a }";
    assert_eq!(warnings_matching(quiet, "under a second name"), 0);
}
