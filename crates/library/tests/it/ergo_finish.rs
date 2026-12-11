//! The rest of the Lina ergonomics wave (Item 61): `use "kit" as k;` on a
//! spliced page, list spread in the VM, and enum-typed data-card columns.

use crate::test_runner::try_execute;

// Two kits that both declare `struct Op` and `fn helper`, spliced the way
// `literate_page::splice` writes `use "kit-a" as a; use "kit-b" as b;`:
// each region opens with `module k;` on its first line.
const TWO_KITS: &str = "//# page: kit-a
module a; pub struct Op { n: int }
pub fn helper() -> int { 1 }
fn secret() -> int { 9 }
pub fn make(n: int) -> Op { Op { n } }
pub fn twice(o: Op) -> int { o.n * 2 + secret() - 9 }
pub enum Kind { Red, Blue }

//# page: kit-b
module b; pub struct Op { s: str }
pub fn helper() -> int { 2 }
pub fn make(s: str) -> Op { Op { s } }
pub enum Kind { Red, Green }

//# page: 
use \"kit-a\" as a;
use \"kit-b\" as b;
fn both() -> int { a::helper() + b::helper() }
let x: a::Op = a::make(3)
let y: b::Op = b::make(\"q\")
fn named(k: b::Kind) -> str { k.name() }
";

test_run!(
    // r[verify lina.use.page.as]
    two_kits_with_one_struct_name_do_not_collide,
    TWO_KITS,
    "both()" => "3",
    "x.n" => "3",
    "y.s" => "\"q\"",
    "a::twice(x)" => "6",
    "a::Op { n: 5 }.n" => "5",
    "named(b::Kind::Green)" => "\"Green\"",
    "a::Kind::parse(\"Blue\") == a::Kind::Blue" => "true",
);

#[test]
// r[verify lina.use.page.as]
fn an_aliased_kit_keeps_its_private_items_and_its_bare_names() {
    let private = format!("{TWO_KITS}\nlet TEST_VALUE = a::secret();");
    assert!(try_execute(&private).is_err(), "a private fn of an `as` kit is not reachable");
    let bare = format!("{TWO_KITS}\nlet TEST_VALUE = helper();");
    assert!(try_execute(&bare).is_err(), "an `as` kit's names are not bare");
}

// A kit used bare and a kit used `as k` side by side: the bare kit stays
// flat, and the module kit can call the flat kit's items.
test_run!(
    // r[verify lina.use.page.as]
    a_bare_kit_and_an_aliased_kit_side_by_side,
    "//# page: base
fn base_n() -> int { 40 }

//# page: kit-a
module a; pub fn n() -> int { base_n() + 2 }

//# page: 
use \"base\";
use \"kit-a\" as a;
",
    "a::n()" => "42",
    "base_n()" => "40",
);

// A source with no `module` region solves exactly as before.
test_run!(
    // r[verify lina.use.page.as]
    a_page_without_aliases_is_unchanged,
    "//# page: kit-a
fn helper() -> int { 7 }
//# page: 
",
    "helper() + kit_a::helper()" => "14",
);

test_run!(
    // r[verify lina.list.spread]
    list_spread_runs_in_the_vm,
    "let xs = [1, 2]
let ys = [5, 6]
let nested = [[1], [2]]
fn join<T>(a: [T], b: [T]) -> [T] { [...a, ...b] }
fn copied() -> [int] { let c = [...xs]; c.push(9); c }
",
    "[...xs, 3]" => "[1, 2, 3]",
    "[0, ...xs, ...ys, 7]" => "[0, 1, 2, 5, 6, 7]",
    "[...xs]" => "[1, 2]",
    "copied()" => "[1, 2, 9]",
    "xs" => "[1, 2]",
    "[...nested, [3]]" => "[[1], [2], [3]]",
    "[...nested, ...nested].len()" => "4",
    "join([\"a\"], [\"b\", \"c\"])" => "[\"a\", \"b\", \"c\"]",
    "[...ys.map(|v| v * 10), 1]" => "[50, 60, 1]",
);

const STATUS: &str = "#[ts(string_union, snake_case)]
enum Status { Open, InProgress, Done }
fn col(cells: [str?]) -> [Status]! { enum_column(cells, |s| Status::parse(s), \"data card `todo`, column `state: Status`\") }
fn opt(cells: [str?]) -> [Status?]! { enum_column_opt(cells, |s| Status::parse(s), \"data card `todo`, column `state: Status?`\") }
fn col_n(cells: [str?]) -> int! { let c = col(cells)?; c.len() }
fn opt_n(cells: [str?]) -> int! { let c = opt(cells)?; c.len() }
fn err_of(cells: [str?]) -> str { let n = col_n(cells) absolve |e| { -1 }; if n >= 0 { \"ok\" } else { col_msg(cells) } }
fn col_msg(cells: [str?]) -> str { let m = \"\"; let _ = col_n(cells) absolve |e| { m = f\"{e}\"; 0 }; m }
fn opt_err(cells: [str?]) -> str { let m = \"ok\"; let _ = opt_n(cells) absolve |e| { m = f\"{e}\"; 0 }; m }
";

test_run!(
    // r[verify data.table.enum]
    an_enum_column_reads_each_cell_through_parse,
    STATUS,
    "col([\"open\", \" in_progress \", \"done\"])!.map(|s| s.name())" => "[\"open\", \"in_progress\", \"done\"]",
    "opt([\"open\", null, \"  \", \"done\"])!.map(|s| if s == null { \"-\" } else { s!.name() })" => "[\"open\", \"-\", \"-\", \"done\"]",
    "err_of([\"open\", \"\"])" => "\"data card `todo`, column `state: Status`, row 2: the cell is blank; declare the column with `?` to allow blank cells\"",
    "err_of([\"open\", null])" => "\"data card `todo`, column `state: Status`, row 2: the cell is blank; declare the column with `?` to allow blank cells\"",
    "err_of([\"Opn\"])" => "\"data card `todo`, column `state: Status`, row 1: \\\"Opn\\\" is not one of its names\"",
    "opt_err([null, \"dnoe\"])" => "\"data card `todo`, column `state: Status?`, row 2: \\\"dnoe\\\" is not one of its names\"",
);

// The accessor the data-card generator (host/web/memex/datakit.lina
// `columnAccessor`) writes for a header `state: Status` or `state: Status?`,
// over a CSV whose second row leaves the cell blank.
const CARD: &str = "use std::polars::*;
#[ts(string_union, snake_case)]
enum Status { Open, Done }
fn __card_data(name: str) -> DataFrame! { from_csv(\"id,state\\n1,open\\n2,\\n3,done\\n\") }
fn __typo_data(name: str) -> DataFrame! { from_csv(\"id,state\\n1,open\\n2,dnoe\\n\") }
fn todo_state() -> [Status?]! { enum_column_opt(__card_data(\"todo\")!.pull(\"state\")!, |s| Status::parse(s), \"data card `todo`, column `state: Status?`\")? }
fn todo_strict() -> [Status]! { enum_column(__card_data(\"todo\")!.pull(\"state\")!, |s| Status::parse(s), \"data card `todo`, column `state: Status`\")? }
fn typo_state() -> [Status?]! { enum_column_opt(__typo_data(\"typo\")!.pull(\"state\")!, |s| Status::parse(s), \"data card `typo`, column `state: Status?`\")? }
fn msg_strict() -> str { let m = \"ok\"; let _ = todo_strict() absolve |e| { m = f\"{e}\"; [] }; m }
fn msg_typo() -> str { let m = \"ok\"; let _ = typo_state() absolve |e| { m = f\"{e}\"; [] }; m }
";

test_run!(
    // r[verify data.table.enum]
    a_data_card_enum_column_reads_through_from_csv,
    CARD,
    "todo_state()!.map(|s| if s == null { \"-\" } else { s!.name() })" => "[\"open\", \"-\", \"done\"]",
    "msg_strict()" => "\"data card `todo`, column `state: Status`, row 2: the cell is blank; declare the column with `?` to allow blank cells\"",
    "msg_typo()" => "\"data card `typo`, column `state: Status?`, row 2: \\\"dnoe\\\" is not one of its names\"",
);

// ta/hw2 (2026-12-10): a defensive `prev!` after flow typing narrowed `prev`
// to `Node` (on the right of `prev == null ||`, and after the early return)
// compiles and runs; the pin's older checker called it "attempted to unwrap
// Node, which is not an option". `!` on a value that was never optional
// stays an error.
test_run!(
    // r[verify lina.union.narrow.path]
    a_defensive_unwrap_after_narrowing_compiles,
    "struct Node { val: int, next: Node? }
struct L { head: Node?, count: int }
impl L {
    fn at(self, i: int) -> Node? {
        let n = self.head;
        let k = 0;
        while n != null && k < i { n = n!.next; k += 1; }
        n
    }
    fn remove_at(self, i: int) -> int? {
        let prev = self.at(i - 1);
        if prev == null || prev!.next == null { return null; }
        let p = prev!;
        let v = p.next!.val;
        p.next = p.next!.next;
        self.count -= 1;
        v
    }
}
fn two() -> L { L { head: Node { val: 1, next: Node { val: 2, next: null } }, count: 2 } }
",
    "two().remove_at(1)" => "2",
    "two().remove_at(5)" => "null",
);

test_fail!(
    // r[verify lina.union.narrow.path]
    an_unwrap_of_a_value_never_optional_is_an_error,
    "let n = 3;\nlet TEST_VALUE = n!;",
);
