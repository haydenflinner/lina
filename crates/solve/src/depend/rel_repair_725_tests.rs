//! Focused regression tests for repair-725 (Blocker #5 — all three SQLite invalidation & scoping gaps):
//! 1. Forward-defined free functions and `impl` methods (direct, transitive, local-alias, and in loops)
//!    mutating outer SQLite handles invalidate affected schemas without breaking uncalled/local-DB/read-only positives.
//! 2. Diverging `let ... else { ... }` branches isolate SQLite DDL from the fallthrough path while
//!    still checking errors inside `else` and recording outer function effects when `else` returns early.
//! 3. `Sqlite::query`, `query_one`, and `scalar` route static DDL and dynamic SQL through `SqlTableState`,
//!    preserving static checks across read-only `SELECT` queries and rejecting multi-statement schema fabrication.

use super::*;
use crate::{BUILTIN_SRC, Result, Solver};
use parse::{Parser, lex::Lexer};

const STUB_STD_REL_725: &str = r#"
module std::rel;

pub struct DataFrame {}
pub struct Sqlite {}
pub enum Relation { Frame(DataFrame), Database(Sqlite, str) }
pub enum Predicate { TextEq(str, str), IntEq(str, int), AtLeast(str, int) }
pub struct Scoped { source: Relation, scope: Predicate }
pub struct Metric { name: str, op: str, column: str }

impl DataFrame {
    pub fn pull(self, name: str) -> [int]! { [] }
}

impl Sqlite {
    pub fn memory() -> Sqlite! { Sqlite {} }
    pub fn open(path: str) -> Sqlite! { Sqlite {} }
    pub fn exec(self, sql: str) -> int! { 0 }
    pub fn exec_batch(self, sql: str) -> ()! { () }
    pub fn query(self, sql: str, params: int?) -> [int]! { [] }
    pub fn query_one(self, sql: str, params: int?) -> int! { 0 }
    pub fn scalar(self, sql: str, params: int?) -> int! { 0 }
}

pub fn __rel_metric(name: str, op: str, column: str) -> Metric {
    Metric { name, op, column }
}

pub fn __rel_query(
    input: Scoped,
    extra: [Predicate],
    key: str,
    label: str,
    metrics: [Metric],
    order: [str],
    down: [bool],
) -> DataFrame! {
    DataFrame {}
}
"#;

fn solve_with_rel_stub_725(caller_src: &str) -> Result<Solver> {
    let builtin_leaked: &'static str = BUILTIN_SRC;
    let rel_leaked: &'static str = STUB_STD_REL_725;
    let caller_leaked: &'static str = Box::leak(caller_src.to_string().into_boxed_str());
    let mut sources = std::collections::HashMap::new();
    sources.insert(
        0,
        miette::NamedSource::new("builtin.lina", std::sync::Arc::<str>::from(builtin_leaked)),
    );
    sources.insert(
        1,
        miette::NamedSource::new("std_rel.lina", std::sync::Arc::<str>::from(rel_leaked)),
    );
    sources.insert(
        2,
        miette::NamedSource::new("caller.lina", std::sync::Arc::<str>::from(caller_leaked)),
    );
    let mut solver = Solver::new();
    solver.set_sources(sources);
    let ast_builtin = Parser::new(Lexer::new(builtin_leaked, 0, "builtin.lina".to_string()))
        .try_into_ast()
        .expect("parse error in builtin source");
    let ast_rel = Parser::new(Lexer::new(rel_leaked, 1, "std_rel.lina".to_string()))
        .try_into_ast()
        .expect("parse error in std::rel stub");
    let ast_caller = Parser::new(Lexer::new(caller_leaked, 2, "caller.lina".to_string()))
        .try_into_ast()
        .expect("parse error in caller source");
    solver.solve_all([&ast_builtin, &ast_rel, &ast_caller])?;
    Ok(solver)
}

fn assert_solve_err_725(caller_src: &str, needle: &str) {
    match solve_with_rel_stub_725(caller_src) {
        Ok(_) => panic!("expected compile failure containing `{needle}` for:\n{caller_src}"),
        Err(err) => {
            let rendered = format!("{err:?}");
            assert!(
                rendered.contains(needle),
                "expected error containing `{needle}`, got:\n{rendered}"
            );
        }
    }
}

// ── 5a: Forward-defined functions and `impl` methods ─────────────────────────

#[test]
fn repair_725_forward_fn_and_method_invalidate_outer_sqlite() {
    // g1_02: forward-defined free fn upgrades `amount` from TEXT to INTEGER.
    let fwd_upgrade = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        upgrade()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;

        fn upgrade() -> ()! {
            db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            ()
        }
        "#,
    )
    .expect("forward fn DDL invalidates stale TEXT schema instead of false-rejecting");
    assert!(
        fwd_upgrade.depend_stats().constraints_deferred >= 1,
        "expected deferred runtime check after forward fn DDL: {:?}",
        fwd_upgrade.depend_stats()
    );

    // g1_03: forward-defined free fn renames `amount` -> must defer to runtime, not prove static.
    let fwd_break = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        break_it()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;

        fn break_it() -> ()! {
            db.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")?;
            ()
        }
        "#,
    )
    .expect("forward fn ALTER TABLE degrades to checked dynamic fallback");
    assert!(
        fwd_break.depend_stats().constraints_deferred >= 1
            && fwd_break.depend_stats().constraints_proved == 0,
        "forward fn ALTER TABLE must defer rather than claim static proof: {:?}",
        fwd_break.depend_stats()
    );

    // g1_13: forward-defined `impl` method mutates `self.db`.
    let fwd_method = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        struct Repo { db: Sqlite }

        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        let repo = Repo { db = db };
        repo.migrate()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;

        impl Repo {
            fn migrate(self: Repo) -> ()! {
                self.db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
                ()
            }
        }
        "#,
    )
    .expect("forward impl method on Repo invalidates stale schema");
    assert!(fwd_method.depend_stats().constraints_deferred >= 1);

    // Forward-defined `impl` method on unrelated receiver mutating outer global `db`.
    let fwd_method_global = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        struct Runner {}

        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        let r = Runner {};
        r.run()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;

        impl Runner {
            fn run(self: Runner) -> ()! {
                db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
                ()
            }
        }
        "#,
    )
    .expect("forward impl method mutating global db invalidates stale schema");
    assert!(fwd_method_global.depend_stats().constraints_deferred >= 1);

    // Transitive forward call (`outer -> inner -> db.exec_batch`) and local alias inside forward fn.
    let fwd_trans = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        outer()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;

        fn outer() -> ()! {
            inner()?;
            ()
        }
        fn inner() -> ()! {
            let alias = db;
            alias.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            ()
        }
        "#,
    )
    .expect("transitive forward call + local alias invalidates stale schema");
    assert!(fwd_trans.depend_stats().constraints_deferred >= 1);

    // Forward wrapper passing outer `db` to param-taking helper.
    let fwd_wrap_param = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        wrap()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;

        fn wrap() -> ()! {
            alter_param(db)?;
            ()
        }
        fn alter_param(conn: Sqlite) -> ()! {
            conn.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            ()
        }
        "#,
    )
    .expect("forward wrapper passing outer db to helper invalidates db");
    assert!(fwd_wrap_param.depend_stats().constraints_deferred >= 1);
}

#[test]
fn repair_725_loop_forward_fn_and_method_pre_invalidate() {
    // g1_14: forward fn called inside `while` loop after `query rel` must pre-invalidate `sales`.
    let loop_fwd = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let i = 0;
        while i < 2 {
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
            let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
            if i == 0 {
                break_sales()!;
            }
            i = i + 1;
        }

        fn break_sales() -> ()! {
            db.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")?;
            ()
        }
        "#,
    )
    .expect("loop calling forward fn pre-invalidates sales");
    assert!(
        loop_fwd.depend_stats().constraints_deferred >= 1
            && loop_fwd.depend_stats().constraints_proved == 0,
        "loop forward fn must defer query rel to runtime: {:?}",
        loop_fwd.depend_stats()
    );

    // Forward `impl` method called inside `while` loop must also pre-invalidate `sales`.
    let loop_fwd_method = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        struct Repo { db: Sqlite }
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let repo = Repo { db = db };
        let i = 0;
        while i < 2 {
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
            let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
            repo.break_sales()!;
            i = i + 1;
        }

        impl Repo {
            fn break_sales(self: Repo) -> ()! {
                self.db.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")?;
                ()
            }
        }
        "#,
    )
    .expect("loop calling forward impl method pre-invalidates sales");
    assert!(
        loop_fwd_method.depend_stats().constraints_deferred >= 1
            && loop_fwd_method.depend_stats().constraints_proved == 0,
        "loop forward method must defer query rel to runtime: {:?}",
        loop_fwd_method.depend_stats()
    );
}

#[test]
fn repair_725_forward_fn_preserves_positives_and_real_static_negatives() {
    // Uncalled forward fn must NOT leak onto outer `db` (real static negative preserved).
    assert_solve_err_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;

        fn never_called() -> ()! {
            db.exec_batch("DROP TABLE sales;")?;
            ()
        }
        "#,
        "requires an `int` column",
    );

    // Called forward fn mutating ONLY a fresh local `Sqlite::memory()` must NOT invalidate outer `db`.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        local_only()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;

        fn local_only() -> ()! {
            let tmp = Sqlite::memory()?;
            tmp.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")?;
            ()
        }
        "#,
        "requires an `int` column",
    );

    // Called forward fn executing read-only `SELECT` on outer `db` must NOT invalidate `sales`.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        read_only()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;

        fn read_only() -> ()! {
            let _ = db.query("SELECT * FROM sales", null)?;
            ()
        }
        "#,
        "requires an `int` column",
    );

    // Called forward fn mutating unrelated table `other` must NOT invalidate `sales`.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        touch_other()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;

        fn touch_other() -> ()! {
            db.exec_batch("CREATE TABLE other(x INTEGER);")?;
            ()
        }
        "#,
        "requires an `int` column",
    );
}

// ── 5b: Diverging `let ... else` branch state ────────────────────────────────

#[test]
fn repair_725_let_else_isolates_diverging_ddl_and_preserves_static_checks() {
    // g1_04: diverging `let v? = opt else { ... return 0; }` must NOT leak `amount TEXT` to fallthrough.
    let ok = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        fn run_ok(opt: int?) -> int! {
            let db = Sqlite::memory()?;
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            let v? = opt else {
                db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")?;
                return 0;
            };
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", v) };
            let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }?;
            v
        }
        "#,
    )
    .expect("diverging let-else DDL must not leak onto fallthrough path");
    assert!(
        ok.depend_stats().constraints_proved >= 1 && ok.depend_stats().constraints_deferred == 0,
        "fallthrough path after diverging let-else should still prove statically: {:?}",
        ok.depend_stats()
    );

    // Real static negative on fallthrough path is preserved after diverging `let ... else`.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        fn run_bad_fallthrough(opt: int?) -> int! {
            let db = Sqlite::memory()?;
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            let v? = opt else {
                db.exec_batch("DROP TABLE sales;")?;
                return 0;
            };
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", v) };
            let _ = query rel { s group label = region { aggregate { total = sum(region) } } }?;
            v
        }
        "#,
        "requires an `int` column",
    );

    // Real static negative INSIDE the `else` branch itself is still caught statically.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        fn run_bad_in_else(opt: int?) -> int! {
            let db = Sqlite::memory()?;
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            let v? = opt else {
                db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")?;
                let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
                let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }?;
                return 0;
            };
            v
        }
        "#,
        "requires an `int` column",
    );

    // Diverging `let ... else` inside a function mutating outer `db` before `return` MUST still
    // record the function's outer SQL effect for callers of that function.
    let caller_invalidated = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        fn maybe_upgrade(opt: int?) -> int! {
            let v? = opt else {
                db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
                return 0;
            };
            v
        }
        let _ = maybe_upgrade(null)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("outer db mutation inside diverging let-else still propagates to callers of enclosing fn");
    assert!(caller_invalidated.depend_stats().constraints_deferred >= 1);
}

// ── 5c: `Sqlite::query`, `query_one`, and `scalar` DDL ───────────────────────

#[test]
fn repair_725_sqlite_query_query_one_and_scalar_ddl() {
    // g1_05: `db.query("DROP TABLE sales;", null)` + `db.query("CREATE TABLE sales(... amount INTEGER);", null)`
    // updates static schema cleanly (proves `sum(amount)` statically and still rejects `sum(region)`).
    let query_recreate = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        let _ = db.query("DROP TABLE sales;", null)!;
        let _ = db.query("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);", null)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("Sqlite::query DROP + CREATE updates static schema");
    assert!(
        query_recreate.depend_stats().constraints_proved >= 1
            && query_recreate.depend_stats().constraints_deferred == 0,
        "expected static proof after query CREATE TABLE: {:?}",
        query_recreate.depend_stats()
    );

    // Real static negative caught against schema created via `db.query("CREATE TABLE ...")`.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        let _ = db.query("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);", null)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
        "requires an `int` column",
    );

    // Read-only `SELECT` via `query`, `query_one`, `scalar` preserves static schema & real negatives.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let _ = db.query("SELECT * FROM sales", null)!;
        let _ = db.query_one("SELECT amount FROM sales LIMIT 1", null)!;
        let _ = db.scalar("SELECT COUNT(*) FROM sales", null)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
        "requires an `int` column",
    );

    // `query_one` ALTER TABLE and `scalar` DROP TABLE invalidate cached schema -> dynamic fallback.
    let query_one_alter = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let _ = db.query_one("ALTER TABLE sales RENAME COLUMN amount TO price;", null)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("query_one ALTER TABLE invalidates sales schema");
    assert!(query_one_alter.depend_stats().constraints_deferred >= 1);

    let scalar_drop = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let _ = db.scalar("DROP TABLE sales;", null)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("scalar DROP TABLE invalidates sales schema");
    assert!(scalar_drop.depend_stats().constraints_deferred >= 1);

    // Dynamic SQL passed to `query`, `query_one`, or `scalar` invalidates conservatively.
    let dyn_query = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        fn run_dyn(sql: str) -> ()! {
            let db = Sqlite::memory()?;
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            let _ = db.query(sql, null)?;
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
            let _ = query rel { s group label = region { aggregate { total = sum(region) } } }?;
            ()
        }
        "#,
    )
    .expect("dynamic SQL in Sqlite::query degrades to checked dynamic fallback");
    assert!(dyn_query.depend_stats().constraints_deferred >= 1);

    // Multi-statement SQL in single-statement `query` must NOT fabricate static schema from trailing CREATE.
    let multi_stmt_query = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        let _ = db.query("SELECT 1; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);", null)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("multi-statement Sqlite::query must not fabricate static schema from trailing statement");
    assert!(multi_stmt_query.depend_stats().constraints_deferred >= 1);

    // `db.query` DDL inside a `while` loop pre-invalidates `sales`.
    let loop_query_ddl = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let i = 0;
        while i < 2 {
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
            let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
            let _ = db.query("ALTER TABLE sales RENAME COLUMN amount TO price;", null)!;
            i = i + 1;
        }
        "#,
    )
    .expect("loop Sqlite::query ALTER TABLE pre-invalidates sales");
    assert!(
        loop_query_ddl.depend_stats().constraints_deferred >= 1
            && loop_query_ddl.depend_stats().constraints_proved == 0,
        "loop query DDL must defer to runtime: {:?}",
        loop_query_ddl.depend_stats()
    );
}

#[test]
fn non_inline_absolve_handlers_and_diverging_catch_closures_track_sqlite_effects_precisely() {
    // v01: named function handler in `absolve fix_db` invalidates `sales`.
    let v01 = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        fn maybe_fail() -> int! { raise "boom"; 0 }
        fn fix_db(_e: any) -> int {
            db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
            0
        }
        let _ = maybe_fail() absolve fix_db;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("named fn absolve handler must invalidate sales schema");
    assert!(
        v01.depend_stats().constraints_deferred >= 1
            && v01.depend_stats().constraints_proved == 0,
        "v01 must defer instead of keeping stale schema: {:?}",
        v01.depend_stats()
    );

    // v02: stored closure variable in `absolve fix_cl` invalidates `sales`.
    let v02 = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        fn maybe_fail() -> int! { raise "boom"; 0 }
        let fix_cl = |_e: any| -> int {
            db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
            0
        };
        let _ = maybe_fail() absolve fix_cl;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("stored closure absolve handler must invalidate sales schema");
    assert!(
        v02.depend_stats().constraints_deferred >= 1
            && v02.depend_stats().constraints_proved == 0,
        "v02 must defer instead of keeping stale schema: {:?}",
        v02.depend_stats()
    );

    // v03: forward-defined function in `absolve fix_db_later` invalidates `sales`.
    let v03 = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        fn maybe_fail() -> int! { raise "boom"; 0 }
        let _ = maybe_fail() absolve fix_db_later;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        fn fix_db_later(_e: any) -> int {
            db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
            0
        }
        "#,
    )
    .expect("forward fn absolve handler must invalidate sales schema");
    assert!(
        v03.depend_stats().constraints_deferred >= 1
            && v03.depend_stats().constraints_proved == 0,
        "v03 must defer instead of keeping stale schema: {:?}",
        v03.depend_stats()
    );

    // v18: stale-schema twin — `absolve break_db` (ALTER TABLE) must defer (`constraints_proved == 0`)
    // rather than falsely proving `sum(amount)` against the pre-ALTER schema.
    let v18 = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        fn maybe_fail() -> int! { raise "boom"; 0 }
        fn break_db(_e: any) -> int {
            db.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")!;
            0
        }
        let _ = maybe_fail() absolve break_db;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("v18 absolve break_db must degrade to dynamic");
    assert!(
        v18.depend_stats().constraints_deferred >= 1
            && v18.depend_stats().constraints_proved == 0,
        "v18 must not keep stale pre-ALTER schema: {:?}",
        v18.depend_stats()
    );

    // v07: closure whose diverging `catch` mutates outer `db` preserves `active_fn_effects`.
    let v07 = solve_with_rel_stub_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        fn maybe_fail() -> int! { raise "boom"; 0 }
        let run_cl = || -> int {
            let _ = maybe_fail() catch {
                db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
                return 0;
            };
            1
        };
        let _ = run_cl();
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("closure with diverging catch mutating outer db must invalidate sales for callers");
    assert!(
        v07.depend_stats().constraints_deferred >= 1
            && v07.depend_stats().constraints_proved == 0,
        "v07 must defer instead of keeping stale schema: {:?}",
        v07.depend_stats()
    );

    // Valid unchanged schema control 1: read-only/noop named, forward, and closure `absolve`
    // handlers do NOT invalidate `sales`, so `sum(region)` is still rejected statically.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        fn maybe_fail() -> int! { raise "boom"; 0 }
        fn noop_named(_e: any) -> int { 0 }
        let noop_cl = |_e: any| -> int { 0 };
        let _ = maybe_fail() absolve noop_named;
        let _ = maybe_fail() absolve noop_cl;
        let _ = maybe_fail() absolve noop_forward;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        fn noop_forward(_e: any) -> int { 0 }
        "#,
        "requires an `int` column",
    );

    // Valid unchanged schema control 2: DDL inside a diverging `catch` branch does NOT leak
    // onto the fallthrough path inside the same function/closure.
    assert_solve_err_725(
        r#"
        use std::rel::*;
        fn maybe_fail() -> int! { raise "boom"; 0 }
        fn check_fallthrough() -> int! {
            let db = Sqlite::memory()?;
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            let _ = maybe_fail() catch {
                db.exec_batch("DROP TABLE sales; CREATE TABLE sales(owner INTEGER, region INTEGER, amount TEXT);")?;
                return 0;
            };
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
            let _ = query rel { s group label = region { aggregate { total = sum(region) } } }?;
            1
        }
        "#,
        "requires an `int` column",
    );
}
