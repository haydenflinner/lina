//! `std::meta`: the compiler's tables as rows, and architecture rules
//! over them. The rules are Lina source, so their tests are Lina too:
//! `tests/meta.lina` holds them as `check` lines.

// r[verify lina.meta.tables]
// r[verify lina.meta.lint]
#[test]
fn the_meta_checks_pass() {
    let source = include_str!("../meta.lina");
    let mut vm = vm::Vm::compile(source, library::std)
        .unwrap_or_else(|e| panic!("tests/meta.lina did not compile: {e:?}"));
    let results = vm.run_tests();
    assert!(results.len() >= 30, "only {} checks ran", results.len());
    let failed: Vec<_> = results.iter().filter(|r| !r.passed()).collect();
    assert!(failed.is_empty(), "{failed:?}");
}

const WORKSPACE: &str = r#"
    use std::meta;
    let m = meta::workspace(
        [meta::module_row("app/page.lina"), meta::module_row("core/kit.lina")],
        [
            meta::fn_row("app/page.lina", "price", public = true, line = 2),
            meta::check_row("app/page.lina", "price() == 3", 4),
            meta::fn_row("core/kit.lina", "step", public = true, line = 1),
        ],
        [
            meta::call_row("app/page.lina::price", "core/kit.lina::step"),
            meta::call_row("app/page.lina::check@4:1", "app/page.lina::price"),
        ],
    )
"#;

test_run!(
    reach_follows_resolved_calls,
    WORKSPACE,
    "m.reach(\"app/page.lina::check@4:1\").len()" => "3",
    "m.dependents(\"core/kit.lina::step\").len()" => "3",
    "m.affected_checks(\"core/kit.lina::step\").len()" => "1",
    "m.callers(\"app/page.lina::check@4:1\").len()" => "0",
);

test_run!(
    a_layer_rule_reads_the_call_table,
    WORKSPACE,
    "meta::lint(m, [meta::deny_calls(\"up\", \"core/**\", \"app/**\")]).len()" => "0",
    "meta::lint(m, [meta::deny_calls(\"down\", \"app/**\", \"core/**\")]).len()" => "1",
    "meta::lint(m, [meta::require_spec(\"spec\")]).len()" => "2",
    "meta::lint(m, meta::default_rules()).len()" => "0",
    "meta::glob(\"**/*.lina\", \"core/kit.lina\")" => "true",
    "meta::glob(\"core/*\", \"core/deep/kit.lina\")" => "false",
);

// The tables are JSON with scalar columns: a missing column is an error,
// so a reader never sees half a row.
test_fail!(
    a_row_without_a_column_does_not_load,
    "use std::meta;\nlet m = meta::load(\"{\\\"fns\\\":[{\\\"id\\\":\\\"a\\\"}]}\")!"
);
