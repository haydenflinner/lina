//! Focused regression tests for repair-702:
//! - `frames.rs`: genuine `std::rel::__rel_query` identity & checked output schema stamping
//! - `depend/rel.rs`: quote/comment-aware SQLite DDL parsing, type classification, ordered effects
//! - `depend/mod.rs` SQL state: `sql_tables` scope rollback/join across `if`/`match`/functions/loops,
//!   alias tracking (`let db2 = db`), delayed `Scoped` invalidation, and dynamic SQL invalidation.

use super::*;
use crate::{BUILTIN_SRC, Result, Solver};
use parse::{Parser, lex::Lexer};

const STUB_STD_REL: &str = r#"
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
    pub fn scalar(self, sql: str) -> int! { 0 }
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

fn solve_with_rel_stub(caller_src: &str) -> Result<Solver> {
    let builtin_leaked: &'static str = BUILTIN_SRC;
    let rel_leaked: &'static str = STUB_STD_REL;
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

fn assert_solve_err(caller_src: &str, needle: &str) {
    match solve_with_rel_stub(caller_src) {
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

// ── SQLite DDL parser tests ──────────────────────────────────────────────────

#[test]
fn sqlite_ddl_parses_default_paren_commas_comments_and_ignores_string_literals() {
    let sql = r#"
        -- CREATE TABLE fake_comment(owner TEXT);
        /* CREATE TABLE fake_block(owner TEXT); */
        INSERT INTO logs VALUES ('CREATE TABLE fake_lit(owner TEXT);');
        CREATE   TEMP
        TABLE IF NOT EXISTS [sales](
            owner INTEGER PRIMARY KEY,
            note TEXT DEFAULT ')',
            tag VARCHAR(64) DEFAULT 'a,b,it''s)',
            /* comment ) , */
            region CHARACTER VARYING(32) NOT NULL,
            pos POINT,
            ratio DOUBLE PRECISION,
            active BOOLEAN,
            amount BIGINT
        );
    "#;
    let tables = parse_sqlite_create_tables(sql);
    assert_eq!(tables.len(), 1, "unexpected tables: {tables:?}");
    let (name, schema) = &tables[0];
    assert_eq!(name, "sales");
    assert!(schema.closed);
    assert_eq!(schema.cols.get("owner"), Some(&RelColKind::Int));
    assert_eq!(schema.cols.get("note"), Some(&RelColKind::Str));
    assert_eq!(schema.cols.get("tag"), Some(&RelColKind::Str));
    assert_eq!(schema.cols.get("region"), Some(&RelColKind::Str));
    assert_eq!(
        schema.cols.get("pos"),
        Some(&RelColKind::Unknown),
        "POINT must not match INT substring"
    );
    assert_eq!(schema.cols.get("ratio"), Some(&RelColKind::Float));
    assert_eq!(schema.cols.get("active"), Some(&RelColKind::Bool));
    assert_eq!(schema.cols.get("amount"), Some(&RelColKind::Int));
}

#[test]
fn sqlite_ddl_ordered_effects_cover_drop_alter_view_ctas_and_attach() {
    let effects = parse_sqlite_ddl_effects(
        "DROP TABLE IF EXISTS sales;
         CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);
         ALTER TABLE sales RENAME COLUMN amount TO price;
         ALTER TABLE sales RENAME TO archived_sales;
         CREATE VIEW guarded AS SELECT 1;
         CREATE TABLE copy_sales AS SELECT * FROM archived_sales;
         ATTACH DATABASE ':memory:' AS aux;",
    );
    assert!(matches!(effects[0], SqlDdlEffect::InvalidateTable(ref n) if n == "sales"));
    assert!(matches!(effects[1], SqlDdlEffect::CreateTable { ref name, .. } if name == "sales"));
    assert!(matches!(effects[2], SqlDdlEffect::InvalidateTable(ref n) if n == "sales"));
    assert!(matches!(effects[3], SqlDdlEffect::InvalidateTable(ref n) if n == "sales"));
    assert!(matches!(effects[4], SqlDdlEffect::InvalidateTable(ref n) if n == "archived_sales"));
    assert!(matches!(effects[5], SqlDdlEffect::InvalidateTable(ref n) if n == "guarded"));
    assert!(matches!(effects[6], SqlDdlEffect::InvalidateTable(ref n) if n == "copy_sales"));
    assert!(matches!(effects[7], SqlDdlEffect::InvalidateAll));

    // Unclosed CREATE TABLE must invalidate rather than fabricate a truncated schema.
    let broken = parse_sqlite_ddl_effects("CREATE TABLE broken(owner INTEGER, region TEXT");
    assert_eq!(broken, vec![SqlDdlEffect::InvalidateTable("broken".into())]);
}

// ── frames.rs checked schema & module identity tests ─────────────────────────

#[test]
fn infer_rel_output_schema_checked_rejects_invalid_and_duplicate_outputs() {
    assert!(infer_rel_output_schema_checked("", &[("t".into(), "sum".into(), "a".into())]).is_none());
    assert!(infer_rel_output_schema_checked("label", &[]).is_none());
    assert!(
        infer_rel_output_schema_checked("label", &[("LABEL".into(), "sum".into(), "a".into())])
            .is_none()
    );
    assert!(
        infer_rel_output_schema_checked("label", &[("t".into(), "avg".into(), "a".into())])
            .is_none()
    );
    let ok = infer_rel_output_schema_checked("label", &[("total".into(), "sum".into(), "amount".into())])
        .expect("valid output schema");
    assert!(ok.closed);
    assert_eq!(ok.cols.get("label").and_then(|c| c.ty.as_ref()), Some(&Ty::Str));
    assert_eq!(ok.cols.get("total").and_then(|c| c.ty.as_ref()), Some(&Ty::Int));
}

#[test]
fn frames_stamps_schema_only_for_genuine_std_rel_query() {
    // Genuine `std::rel::__rel_query` catches typo'd output column statically.
    assert_solve_err(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let rows = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        let _ = rows.pull("totla")!;
        "#,
        "totla",
    );

    // Genuine `std::rel::__rel_query` types `pull("label")` as `[str]!` and `pull("total")` as `[int]!`.
    solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let rows = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        let ls: [str] = rows.pull("label")!;
        let xs: [int] = rows.pull("total")!;
        let _ = (ls, xs);
        "#,
    )
    .expect("valid std::rel::__rel_query pull types should solve");

    // User-defined `__rel_query` outside `std::rel` must NOT inherit a fake FrameSchema.
    solve_with_rel_stub(
        r#"
        use std::rel::{DataFrame, Metric, Predicate, Relation, Scoped, Sqlite, __rel_metric};
        fn __rel_query(
            _s: Scoped,
            _e: [Predicate],
            _k: str,
            _l: str,
            _m: [Metric],
            _o: [str],
            _d: [bool],
        ) -> DataFrame! {
            DataFrame {}
        }
        let db = Sqlite::memory()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let rows = __rel_query(s, [], "region", "label", [__rel_metric("total", "sum", "amount")], [], [])!;
        let xs: [int] = rows.pull("arbitrary_unlisted_col")!;
        let _ = xs;
        "#,
    )
    .expect("user-defined __rel_query must not get std::rel FrameSchema stamped");
}

// ── sql_tables scope & alias invalidation tests ──────────────────────────────

#[test]
fn sql_tables_does_not_leak_from_dead_if_branch_or_uncalled_function() {
    // Report P1 Repro 3a: dead `if false` branch must not leak `amount TEXT`.
    solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        if false {
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")!;
        }
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("if false branch must not leak schema into outer scope");

    // Report P1 Repro 3b: uncalled `fn` must not leak `amount TEXT` onto module-level `db`.
    solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        fn never_called() -> ()! {
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount TEXT);")?;
            ()
        }
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("uncalled function must not leak schema onto outer db");

    // Unrelated DDL inside a branch preserves outer `sales` static checking.
    assert_solve_err(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        if false {
            db.exec_batch("CREATE TABLE other(x INTEGER);")!;
        }
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
        "requires an `int` column",
    );
}

#[test]
fn sql_tables_invalidates_on_alias_alter_drop_helper_call_delayed_scoped_and_loop() {
    // Report P1 Repro 4: `let db2 = db; db2.exec_batch("ALTER TABLE sales ...")` invalidates `db`.
    // Querying `sum(region)` proves the stale `{ region: str }` schema was actually dropped (it
    // would fail statically if stale) and degraded honestly to `Evidence::Dynamic`.
    let solver = solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let db2 = db;
        db2.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("invalidated schema degrades honestly to dynamic instead of using stale static schema");
    assert!(
        solver.depend_stats().constraints_deferred >= 1,
        "expected alias ALTER TABLE to defer check to runtime: {:?}",
        solver.depend_stats()
    );

    // Transitive alias (`db3 = db2 = db`) and conditional alias (`if flag { db1 } else { db2 }`).
    let trans = solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db1 = Sqlite::memory()!;
        let db2 = Sqlite::memory()!;
        db1.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        db2.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let alias_a = db1;
        let alias_b = alias_a;
        alias_b.exec_batch("DROP TABLE sales;")!;
        let s1 = Scoped { source = Relation::Database(db1, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s1 group label = region { aggregate { total = sum(region) } } }!;
        let picked = if true { db1 } else { db2 };
        picked.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")!;
        let s2 = Scoped { source = Relation::Database(db2, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s2 group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("transitive and conditional aliases must invalidate");
    assert!(trans.depend_stats().constraints_deferred >= 2);

    // Delayed mutation AFTER `let s = Scoped { ... }` also invalidates `s`.
    let delayed = solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let db2 = db;
        db2.exec_batch("DROP TABLE sales;")!;
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("delayed DROP TABLE via alias degrades to dynamic");
    assert!(delayed.depend_stats().constraints_deferred >= 1);

    // Passing `db` to a helper function invalidates `db`.
    let helper = solve_with_rel_stub(
        r#"
        use std::rel::*;
        fn alter_it(conn: Sqlite) -> ()! {
            conn.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")?;
            ()
        }
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        alter_it(db)!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("passing db to helper degrades to dynamic");
    assert!(helper.depend_stats().constraints_deferred >= 1);

    // Calling a function that mutates captured module-level `db` invalidates `db`.
    let captured = solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        fn drop_sales() -> ()! {
            db.exec_batch("DROP TABLE sales;")?;
            ()
        }
        drop_sales()!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
    )
    .expect("calling outer-db-mutating fn degrades to dynamic");
    assert!(captured.depend_stats().constraints_deferred >= 1);

    // Dynamic SQL invalidates cached tables on `db`.
    let dyn_sql = solve_with_rel_stub(
        r#"
        use std::rel::*;
        fn run_dyn(ddl: str) -> ()! {
            let db = Sqlite::memory()?;
            db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")?;
            db.exec_batch(ddl)?;
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
            let _ = query rel { s group label = region { aggregate { total = sum(region) } } }?;
            ()
        }
        "#,
    )
    .expect("dynamic SQL degrades to dynamic");
    assert!(dyn_sql.depend_stats().constraints_deferred >= 1);

    // Loop DDL pre-invalidates `sales` before checking the loop body.
    let loop_mut = solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, region TEXT, amount INTEGER);")!;
        let i = 0;
        while i < 2 {
            let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
            let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
            db.exec_batch("ALTER TABLE sales RENAME COLUMN amount TO price;")!;
            i = i + 1;
        }
        "#,
    )
    .expect("loop ALTER TABLE pre-invalidates sales");
    assert!(loop_mut.depend_stats().constraints_deferred >= 1);

    // Report P2 Repro 5: DEFAULT ')' parses all columns and still checks types statically.
    solve_with_rel_stub(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, note TEXT DEFAULT ')', region TEXT, amount INTEGER);")!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(amount) } } }!;
        "#,
    )
    .expect("DEFAULT ')' must not truncate CREATE TABLE schema");

    assert_solve_err(
        r#"
        use std::rel::*;
        let db = Sqlite::memory()!;
        db.exec_batch("CREATE TABLE sales(owner INTEGER, note TEXT DEFAULT ')', region TEXT, amount INTEGER);")!;
        let s = Scoped { source = Relation::Database(db, "sales"), scope = Predicate::IntEq("owner", 1) };
        let _ = query rel { s group label = region { aggregate { total = sum(region) } } }!;
        "#,
        "requires an `int` column",
    );
}
