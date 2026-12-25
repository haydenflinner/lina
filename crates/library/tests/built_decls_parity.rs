use parse::{
    ItemKind, Parser, StmtKind,
    built_decls::{BuiltDeclIndex, parse_body_slice, parse_file_with_built_index},
    lex::{Lexer, file_uses, shadowed_words},
};
use shared::Located;

fn item_summary(item: &parse::Item) -> (String, bool, Vec<String>, usize, usize) {
    let name = match item.kind() {
        ItemKind::Function(f) => format!("fn {}", f.name.lexeme),
        ItemKind::Struct(s) => format!("struct {}", s.name.lexeme),
        ItemKind::Enum(e) => format!("enum {}", e.head.lexeme),
        ItemKind::Pact(p) => format!("pact {}", p.name.lexeme),
        ItemKind::Impl(i) => format!("impl {:?} for {}", i.pact.as_ref().map(|p| &p.lexeme), i.target.lexeme),
        ItemKind::TypeAlias(a) => format!("type {}", a.name.lexeme),
        ItemKind::Use(u) => format!("use {u}"),
        ItemKind::Const(c) => format!("const {}", c.left),
        other => format!("{other}"),
    };
    let attrs = item
        .attrs()
        .iter()
        .map(|a| format!("@{}({:?})", a.name.lexeme, a.args))
        .collect();
    let sp = item.location().span;
    (name, item.public(), attrs, sp.start(), sp.end())
}

#[test]
fn bundled_index_matches_canonical_parse_and_body_slices() {
    let index = BuiltDeclIndex::decode(library::BUILT_DECLS_BYTES)
        .expect("bundled_decls.bin must decode cleanly");

    let mut vm = vm::Vm::new();
    let installed = vm.install_library(|api| {
        library::std(api);
    });

    let mut all_sources: Vec<(&str, &str)> = vec![(solve::BUILTIN_NAME, solve::BUILTIN_SRC)];
    all_sources.extend(installed.sources().iter().copied());

    let mut total_stubbed = 0usize;
    let mut total_stubbed_bytes = 0usize;

    for (i, &(name, text)) in all_sources.iter().enumerate() {
        let file_id = solve::SHIPPED_FILE_BASE + i;
        let entry = index
            .find(name, text)
            .unwrap_or_else(|| panic!("missing or mismatched built index entry for {name}"));

        assert_eq!(entry.own_shadow, shadowed_words(text), "shadow mismatch for {name}");
        assert_eq!(entry.uses, file_uses(text), "uses mismatch for {name}");

        if name == solve::BUILTIN_NAME {
            assert!(entry.stub_bodies.is_empty(), "<builtin> must not be stubbed");
            continue;
        }
        assert!(entry.stub_safe, "expected bundled source {name} to be stub_safe");

        shared::units::clear();
        parse::clear_macros();
        let lexer = Lexer::new(text, file_id, name.to_string());
        let (full_ast, full_errs) = Parser::new_extending(lexer).into_ast();
        assert!(full_errs.is_empty(), "full parse errors in {name}: {full_errs:?}");

        shared::units::clear();
        parse::clear_macros();
        let (stub_ast, stub_errs, used_stub) =
            parse_file_with_built_index(text, file_id, name, [false; 3], entry);
        assert!(stub_errs.is_empty(), "stub parse errors in {name}: {stub_errs:?}");
        if entry.stub_bodies.is_empty() {
            continue;
        }
        assert!(used_stub, "expected stub path to run for {name}");

        // Exact prelude preservation and own-statement counts
        assert_eq!(
            stub_ast.own_stmts().len(),
            full_ast.own_stmts().len(),
            "own_stmts len mismatch in {name}"
        );
        assert_eq!(
            stub_ast.stmts().len(),
            full_ast.stmts().len(),
            "total stmts (including prelude) len mismatch in {name}"
        );

        // Every top-level item keeps exact name, visibility, attrs, and byte span
        for (full_s, stub_s) in full_ast.own_stmts().iter().zip(stub_ast.own_stmts()) {
            assert_eq!(full_s.location().span, stub_s.location().span, "stmt span mismatch in {name}");
            if let (StmtKind::Item(fi), StmtKind::Item(si)) = (full_s.kind(), stub_s.kind()) {
                assert_eq!(item_summary(&fi), item_summary(&si), "item summary mismatch in {name}");
                if let (ItemKind::Impl(fimp), ItemKind::Impl(simp)) = (fi.kind(), si.kind()) {
                    assert_eq!(fimp.items.len(), simp.items.len(), "impl items len mismatch in {name}");
                    for (fm, sm) in fimp.items.iter().zip(&simp.items) {
                        assert_eq!(item_summary(fm), item_summary(sm), "impl method mismatch in {name}");
                    }
                }
            }
        }

        // Every skipped body re-parses cleanly on demand and matches full AST display + span
        for b in &entry.stub_bodies {
            total_stubbed += 1;
            total_stubbed_bytes += (b.byte_end - b.byte_start) as usize;
            let parsed = parse_body_slice(text, b, file_id, name, [false; 3]);
            assert!(
                parsed.errors.is_empty(),
                "on-demand body parse error for {name}::{}: {:?}",
                b.item_name,
                parsed.errors
            );
            let full_stmt = &full_ast.own_stmts()[b.stmt_index as usize];
            let StmtKind::Item(full_item) = full_stmt.kind() else {
                panic!("expected item at stmt_index {} in {name}", b.stmt_index);
            };
            let full_body = match (b.impl_item_index, full_item.kind()) {
                (None, ItemKind::Function(f)) => {
                    assert_eq!(f.name.lexeme, b.item_name);
                    &f.body
                }
                (Some(mi), ItemKind::Impl(imp)) => {
                    let ItemKind::Function(f) = imp.items[mi as usize].kind() else {
                        panic!("expected method at {mi} in {name}");
                    };
                    assert_eq!(f.name.lexeme, b.item_name);
                    &f.body
                }
                _ => panic!("mismatched stub entry {b:?} in {name}"),
            };
            assert_eq!(
                parsed.expr.location().span,
                full_body.location().span,
                "body span mismatch for {name}::{}",
                b.item_name
            );
            assert_eq!(
                parsed.expr.to_string(),
                full_body.to_string(),
                "body AST display mismatch for {name}::{}",
                b.item_name
            );
        }
    }

    assert!(
        total_stubbed > 200,
        "expected many stubbed stdlib bodies, got {total_stubbed}"
    );
    assert!(
        total_stubbed_bytes > 50_000,
        "expected >50 KB of skippable stdlib bodies, got {total_stubbed_bytes}"
    );
}

#[test]
fn tampered_source_and_corrupt_index_fall_back_safely() {
    // SAFETY: runs sequentially inside one test.
    unsafe {
        std::env::set_var("LINA_LAZY_STD", "1");
        std::env::set_var("LINA_BUILT_DECLS", "1");
    }

    let mut bad_lib: api::Library<()> = api::Library::new();
    bad_lib.set_built_decls(b"NOT_A_VALID_INDEX");
    bad_lib.add_stdlib_source("<std::custom>", "pub fn add_one(x: int) -> int { x + 1 }");
    let loaded = solve::load_files([("<test>", "let v = add_one(41);")], &bad_lib);
    assert!(loaded.errors.is_empty(), "corrupt index must fall back: {:?}", loaded.errors);

    // Same name as a bundled file, different bytes: hash check rejects the index entry.
    let mut tampered: api::Library<()> = api::Library::new();
    tampered.set_built_decls(library::BUILT_DECLS_BYTES);
    tampered.add_stdlib_source("<std::opp>", "pub fn custom_opp(x: int) -> int { x * 2 }");
    let loaded2 = solve::load_files([("<test>", "let v = custom_opp(21);")], &tampered);
    assert!(
        loaded2.errors.is_empty(),
        "tampered source must fall back cleanly: {:?}",
        loaded2.errors
    );
}

fn run_capture(src: &str, install: fn(&mut vm::api::Api<'_, '_>)) -> Result<Vec<String>, String> {
    let mut vm = vm::Vm::compile(src, install).map_err(|e| format!("compile: {e:?}"))?;
    let out = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
    let cap = out.clone();
    vm.fixture::<vm::fixtures::Out>().set(move |line| {
        cap.borrow_mut().push(line.to_string());
    });
    vm.run().map_err(|e| format!("run: {e:?}"))?;
    let checks = vm.run_tests();
    let failed: Vec<_> = checks.into_iter().filter(|r| r.error.is_some()).collect();
    if !failed.is_empty() {
        return Err(format!("checks failed: {failed:?}"));
    }
    Ok(out.borrow().clone())
}

#[vm::native]
fn host_mul_add(a: i64, b: i64, c: i64) -> i64 {
    a * b + c
}

fn install_with_host<'gc>(api: &mut vm::api::Api<'_, 'gc>) {
    library::std(api);
    api.add(host_mul_add);
}

#[test]
fn differential_execution_built_vs_lazy_vs_eager() {
    let cases: Vec<(&str, &str, fn(&mut vm::api::Api<'_, '_>), bool)> = vec![
        ("trivial_print", r#"print("hi");"#, library::std, true),
        (
            "protocols_and_arrays",
            r#"
            let xs = [5, 1, 4, 2, 3];
            let s = xs.sorted();
            let ev = s.filter(|x| x mod 2 == 0);
            print(s);
            print(ev);
            "#,
            library::std,
            true,
        ),
        (
            "approx_and_opp",
            r#"
            print(!LightDark::Light);
            print((0.1 + 0.2) ≈ 0.3);
            "#,
            library::std,
            true,
        ),
        (
            "show_implicit_vocab",
            r#"
            use std::Severity;
            print(f"{Severity::Warn}");
            "#,
            library::std,
            true,
        ),
        (
            "log_effect_pact",
            r#"
            use std::Severity;
            let sink = MemLog::new();
            with Log = sink {
                let v = log_fallback(7, "oops", "bad");
                print(v);
            }
            print(sink.len());
            "#,
            library::std,
            true,
        ),
        (
            "ecs_generator",
            r#"
            use std::ecs::*;
            struct Pos { x: int }
            let w = World::new().spawn(Pos { x = 10 }).spawn(Pos { x = 20 });
            print(w.table(|p: Pos| p).len());
            print(w.query(|p: Pos| p).ids.len());
            "#,
            library::std,
            true,
        ),
        (
            "group_stream_integrate",
            r#"
            let s = stream([1, 2, 3, 4]).integrate();
            print(s.list());
            print(s.last());
            "#,
            library::std,
            true,
        ),
        (
            "reflection_forces_all",
            r#"
            struct Pair { x: int, y: int }
            fn double(n: int) -> int { n * 2 }
            let s = sig!(double);
            let fs = fields!(Pair);
            print(s.name);
            print(fs.len());
            "#,
            library::std,
            true,
        ),
        (
            "host_native_binding",
            r#"print(host_mul_add(6, 7, 3));"#,
            install_with_host,
            true,
        ),
        (
            "without_ecs_variant",
            r#"print([1, 2, 3].map(|x| x + 1));"#,
            library::std_without_ecs,
            true,
        ),
        (
            "type_error_parity",
            r#"let x: int = "nope"; print(x);"#,
            library::std,
            false,
        ),
        (
            "user_shadows_builtin_name",
            r#"
            enum PosNeg { Up, Down }
            print(PosNeg::Up);
            "#,
            library::std,
            true,
        ),
    ];

    let modes = [("built", "1", "1"), ("lazy", "1", "0"), ("eager", "0", "0")];
    for (name, src, install, expect_ok) in cases {
        let mut baseline: Option<Result<Vec<String>, String>> = None;
        for (mode, lazy, built) in modes {
            unsafe {
                std::env::set_var("LINA_LAZY_STD", lazy);
                std::env::set_var("LINA_BUILT_DECLS", built);
            }
            let got = run_capture(src, install);
            assert_eq!(
                got.is_ok(),
                expect_ok,
                "unexpected status on {name} (mode={mode}): {got:?}"
            );
            if let Some(ref exp) = baseline {
                assert_eq!(
                    got.is_ok(),
                    exp.is_ok(),
                    "status mismatch on {name} (mode={mode}): got={got:?} vs built={exp:?}"
                );
                if got.is_ok() {
                    assert_eq!(&got, exp, "output mismatch on {name} (mode={mode})");
                }
            } else {
                baseline = Some(got);
            }
        }
    }
    unsafe {
        std::env::remove_var("LINA_LAZY_STD");
        std::env::remove_var("LINA_BUILT_DECLS");
    }
}
