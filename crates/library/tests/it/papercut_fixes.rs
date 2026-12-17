//! Papercuts from `docs/lina-papercuts.memex`, each run through the std VM:
//! `+` on two lists whose element types meet, the float total order and
//! tuple keys for `sorted_by`, `find_index`, `while let v? = …` over an
//! option and a result, an `if` expression as a call argument, `x!` after a
//! null test on an open type, a pact call that returns `Self`, `f()?.x`,
//! `@scans` on a method, and the small std helpers.

// ── `+` on two lists unifies their element types ─────────────────────────

/// A generic view type in the shape of `ui::View<T>`: a leaf such as
/// `text(s)` is a `V<?T>` until something says which model it serves.
const VIEW: &str = "struct V<T> { name: str, kids: [V<T>] }
fn text<T>(s: str) -> V<T> { V { name = s, kids = [] } }
fn row<T>(kids: [V<T>]) -> V<T> { V { name = \"row\", kids } }
struct M { n: int }
fn btn(s: str) -> V<M> { V { name = s, kids = [] } }
fn lead(bs: [V<M>]) -> V<M> { row([text(\"Why?\")] + bs) }
fn tail(bs: [V<M>], h: str) -> V<M> { row(bs + [text(h)]) }
fn tags(ts: [str], bs: [V<M>]) -> [V<M>] { ts.map(|t: str| text(t)) + bs }
fn only_tags(ts: [str]) -> V<M> { row(ts.map(|t: str| text(t))) }
fn grow(bs: [V<M>]) -> [V<M>] { let kids: [V<M>] = []; kids += [text(\"a\")]; kids += bs; kids }";

// r[verify lina.list.concat.unify]
test_run!(
    list_plus_unifies_generic_elements,
    VIEW,
    // `[ui::text("Why?")] + buttons`: the literal's `V<?T>` takes `V<M>`
    "lead([btn(\"go\")]).kids.map(|k| k.name)" => r#"["Why?", "go"]"#,
    // `buttons + [ui::heading(h)]`: the same from the right
    "tail([btn(\"go\")], \"h\").kids.map(|k| k.name)" => r#"["go", "h"]"#,
    // an unannotated `map` to generic leaves, joined to typed ones
    "tags([\"a\", \"b\"], [btn(\"go\")]).map(|k| k.name)" => r#"["a", "b", "go"]"#,
    // and passed where `[V<M>]` is expected
    "only_tags([\"a\"]).kids.len()" => "1",
    // `+=` joins the same way
    "grow([btn(\"go\")]).map(|k| k.name)" => r#"["a", "go"]"#,
);

// r[verify lina.list.concat.unify]
test_run!(
    list_plus_with_an_empty_literal,
    "[1, 2] + []" => "[1, 2]",
    // `[] + xs` joins too: it is no longer a list of one list
    "[] + [1, 2]" => "[1, 2]",
    "{ let a = [1]; let b: [int] = [] + a; b.push(2); a.len() }" => "1",
    "{ let a = [1, 2]; let b = a + []; b }" => "[1, 2]",
    // a right side that is not a list of the left's elements still appends one item
    "[[1], [2]] + [3]" => "[[1], [2], [3]]",
    "[1, 2] + 3" => "[1, 2, 3]",
    "[[1], [2]] + [[3]]" => "[[1], [2], [3]]",
    "[1, 2, 3] - [2]" => "[1, 3]",
);

// two lists whose elements cannot be one type are still refused
// r[verify lina.list.concat.unify]
test_fail!(
    list_plus_with_unrelated_elements,
    "let x = [1] + [\"a\"];",
    "let x = [\"a\"] + [[1]];",
);

// ── float total order and tuple keys ─────────────────────────────────────

// r[verify lina.float.total-order]
test_run!(
    float_total_order,
    "1.0.total_cmp(2.0)" => "-1",
    "2.0.total_cmp(2.0)" => "0",
    "(-0.0).total_cmp(0.0)" => "-1",
    "float::NAN.total_cmp(float::INF)" => "1",
    "float::NAN.total_cmp(float::NAN)" => "0",
    "float::NEG_INF.total_cmp(-1.0e300)" => "-1",
    // `Ord for float` is the total order
    "(1.5).cmp(2.0)" => "-1",
    "(-0.0).cmp(0.0)" => "-1",
);

// a sort by a float key gives one answer, the one `sorted()` gives, also
// with a `NAN` and a negative zero in the list
// r[verify lina.float.total-order]
test_run!(
    float_keys_sort_totally,
    "let xs = [3.0, float::NAN, -1.0, 0.0, -0.0];",
    "xs.sorted_by(|x| x).map(|x| x.is_nan())" => "[false, false, false, false, true]",
    "xs.sorted_by(|x| x).map(|x| x.total_cmp(0.0))" => "[-1, -1, 0, 1, 1]",
    "xs.sorted().map(|x| x.total_cmp(0.0))" => "[-1, -1, 0, 1, 1]",
    "xs.max_by(|x| x)!.is_nan()" => "true",
    "xs.min_by(|x| x)!" => "-1.0",
    // a tuple of floats orders its items in the same total order
    "[(0.0, 1), (-0.0, 2)].sorted()[0].1" => "2",
);

const ROWS: &str = "struct R { id: int, score: float, name: str }
let rs = [R { id = 3, score = 2.0, name = \"c\" }, R { id = 1, score = 2.0, name = \"a\" }, R { id = 2, score = 1.0, name = \"b\" }];";

// r[verify lina.list.tuple-key]
test_run!(
    sorted_by_a_tuple_key,
    ROWS,
    "rs.sorted_by(|r| (r.score, r.id)).map(|r| r.id)" => "[2, 1, 3]",
    // a float key alone: ties keep their order
    "rs.sorted_by(|r| r.score).map(|r| r.id)" => "[2, 3, 1]",
    "rs.sorted_by(|r: R| (0.0 - r.score, r.id)).map(|r| r.id)" => "[1, 3, 2]",
    "rs.sorted_by(|r| (r.name, (r.score, r.id))).map(|r| r.id)" => "[1, 2, 3]",
    "rs.max_by(|r| (r.score, r.id))!.id" => "3",
    "rs.min_by(|r| (r.score, r.name))!.id" => "2",
    "{ let none: [R] = []; none.max_by(|r| (r.score, r.id)) }" => "null",
    // the list itself is unchanged
    "rs.map(|r| r.id)" => "[3, 1, 2]",
);

// a tuple key with an item that has no order is still refused
// r[verify lina.list.tuple-key]
test_fail!(
    tuple_key_needs_orderable_items,
    "struct R { id: int }
let rs = [R { id = 1 }];
let x = rs.sorted_by(|r| (r.id, [r.id]));",
);

// ── `find_index`: the first index of one item ────────────────────────────

// r[verify lina.list.find-index]
test_run!(
    find_index_finds_one_item,
    "[3, 1, 3].find_index(3)" => "0",
    "[3, 1, 3].find_index(1)" => "1",
    "[3, 1].find_index(9)" => "null",
    "[\"a\", \"b\"].find_index(\"b\")" => "1",
    "[(1, 2), (3, 4)].find_index((3, 4))" => "1",
    "{ let e: [int] = []; e.find_index(1) }" => "null",
    "[5, 6].find_index(6) ?? -1" => "1",
    // `index_of` keeps its list-of-probes form
    "[3, 1, 3].index_of([3, 9])" => "[0, 3]",
);

// the item must have the list's element type; a predicate is `position`'s job
// r[verify lina.list.find-index]
test_fail!(
    find_index_wants_an_item,
    "let x = [1, 2].find_index(\"a\");",
    "let x = [1, 2].find_index(|v: int| v > 1);",
    "let x = [1, 2].find_index([2]);",
);

// ── `while let v? = …` reads like `if let v? = …` ─────────────────────────

const STEPS: &str = "fn opt(i: int) -> int? { if i < 3 { i } else { null } }
fn step(i: int) -> int! { if i < 3 { i } else { raise \"done\" } }";

// r[verify lina.while.nullbind]
test_run!(
    while_let_nullbind_option_and_result,
    STEPS,
    "{ let out: [int] = []; let i = 0; while let v? = opt(i) { out.push(v); i += 1; } out }" => "[0, 1, 2]",
    "{ let out: [int] = []; let i = 0; while let v? = step(i) { out.push(v); i += 1; } out }" => "[0, 1, 2]",
    // the older form still unwraps an option itself
    "{ let out: [int] = []; let i = 0; while let v = opt(i) { out.push(v); i += 1; } out }" => "[0, 1, 2]",
    // and `if let` agrees on both
    "if let v? = step(1) { v } else { -1 }" => "1",
    "if let v? = step(5) { v } else { -1 }" => "-1",
    "if let v? = opt(5) { v } else { -1 }" => "-1",
);

// ── an `if` expression as a call argument ────────────────────────────────

const NET: &str = "struct Net { m: {str: str} }
struct W { net: Net }
impl Net { fn set(self, k: str, v: str) { self.m[k] = v; } }
fn add(a: int, b: int) -> int { a + b }
fn winner(alive_n: int, last: str) -> str {
    let w = W { net = Net { m = {:} } };
    w.net.set(\"winner\", if alive_n == 1 { last } else { \"nobody\" });
    w.net.m[\"winner\"]!
}";

// snake-royale's `w.net.set("winner", if alive_n == 1 { last.nick } else { "nobody" })`
test_run!(
    if_expression_as_an_argument,
    NET,
    "winner(1, \"ann\")" => r#""ann""#,
    "winner(2, \"ann\")" => r#""nobody""#,
    "add(if 1 < 2 { 10 } else { 20 }, 1)" => "11",
    "add(1, if false { 10 } else { 20 })" => "21",
    "[1, 2].map(|x: int| if x > 1 { x * 10 } else { x })" => "[1, 20]",
);

// ── `x!` after a null test while the payload type is still open ─────────────

const LAST: &str =
    "fn last<T>(xs: [T]) -> T? { if xs.len() == 0 { null } else { xs[xs.len() - 1] } }
fn seen_if() -> int {
    let xs = [];
    let seen = 0;
    for i in 0..3 {
        let x = last(xs);
        let v = if x == null { 0 } else { x! };
        seen += v;
        xs.push(i + 10);
    }
    seen
}";

// the literate-eval sim test's `if x == null { 0 } else { x! }` on `l.get("x")`
// r[verify lina.union.narrow.open-payload]
test_run!(
    unwrap_after_a_null_test_on_an_open_type,
    LAST,
    "seen_if()" => "21",
);

// ── a pact call answers the receiver's own type for `Self` ──────────────────

const GAME: &str = "pact Game {
    fn tick(self, dt: float) -> Self;
    fn score(self) -> int;
}
struct W { n: int }
impl Game for W {
    fn tick(self, dt: float) -> W { W { n = self.n + 1 } }
    fn score(self) -> int { self.n * 10 }
}
fn run(steps: int) -> int {
    let w = W { n = 0 };
    for _i in 0..steps { w = Game::tick(w, 0.1); }
    w.n + Game::score(w)
}";

// literate-eval's game driver: `w = Game::tick(w, ..)` with `w: W`
// r[verify lina.pact.member-self]
test_run!(
    a_pact_call_keeps_the_receiver_type,
    GAME,
    "run(3)" => "33",
    "Game::tick(W { n = 5 }, 0.1).n" => "6",
);

// ── `f(x)?.field` and `f(x)?.method()` on a result ──────────────────────────

const CHAIN: &str = "struct P { x: int, xs: [int] }
impl P { fn dbl(self) -> int { self.x * 2 } }
fn f(n: int) -> P! { if n > 0 { P { x = n, xs = [n, n + 1] } } else { raise \"no\" } }
fn field(n: int) -> int! { f(n)?.x }
fn method(n: int) -> int! { f(n)?.dbl() }
fn second(n: int) -> int! { f(n)?.xs[1] }
fn quiet(n: int) -> int? { f(n)?.x }
fn each(ns: [int]) -> [int?] { ns.map(|n: int| -> int? { f(n)?.x }) }
fn opt(p: P?) -> int? { p?.x }";

// r[verify lina.propagate.result-chain]
test_run!(
    result_chain_propagates_then_reads,
    CHAIN,
    "field(3)!" => "3",
    "method(3)!" => "6",
    "second(3)!" => "4",
    "field(0) absolve |e| { -1 }" => "-1",
    "method(0) absolve |e| { -1 }" => "-1",
    // a raise in an option function drops to null
    "quiet(0)" => "null",
    // the closure returns from itself, not from `each`
    "each([1, 0, 2])" => "[1, null, 2]",
    // on an option `?.` is still the chain
    "opt(null)" => "null",
    "opt(P { x = 5, xs = [] })" => "5",
);

// ── small std helpers ───────────────────────────────────────────────────────

const RAISES: &str =
    "fn half(n: int) -> int! { if n mod 2 == 0 { n ~/ 2 } else { raise \"odd\" } }";

// r[verify lina.result.ok]
test_run!(
    a_result_gives_its_value_or_null,
    RAISES,
    "half(4).ok()" => "2",
    "half(3).ok()" => "null",
    "half(3).ok() ?? -1" => "-1",
    "[2, 3, 6].map(|n: int| half(n).ok())" => "[1, null, 3]",
);

// r[verify lina.str.index-of]
test_run!(
    str_index_of_counts_characters,
    r#""hello".index_of("ll")"# => "2",
    r#""héllo".index_of("l")"# => "2",
    r#""hello".index_of("z")"# => "null",
    r#""hello".index_of("")"# => "0",
    // a list keeps its own `index_of`, which takes a list of items
    "[4, 5, 6].index_of([5])" => "[1]",
);

// r[verify lina.str.trim-end-matches]
test_run!(
    str_trim_end_matches_removes_every_copy,
    r#""a.txt.txt".trim_end_matches(".txt")"# => r#""a""#,
    r#""1.500".trim_end_matches("0")"# => r#""1.5""#,
    r#""abc".trim_end_matches("x")"# => r#""abc""#,
    r#""abc".trim_end_matches("")"# => r#""abc""#,
);

// r[verify lina.float.log10]
test_run!(
    float_log10,
    "1000.0.log10()" => "3.0",
    "1.0.log10()" => "0.0",
);

// r[verify lina.bytes.index]
test_run!(
    bytes_index_reads_one_byte,
    "use std::bytes;\nlet bs = bytes::from_list([80, 65, 82])!;",
    "bs[0]" => "80",
    "bs[2] + bs[1]" => "147",
    "bs.get(1)!" => "65",
);
