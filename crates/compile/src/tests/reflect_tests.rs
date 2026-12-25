use crate::{Ir, ReflectedOperands};

fn reflect_src(src: &str) -> crate::IrReflection {
    let lexer = parse::lex::Lexer::new(src, 0, "sample.lina".into());
    let ast = parse::Parser::new(lexer).try_into_ast().unwrap();
    let mut solver = solve::Solver::new();
    solver.solve(&ast).unwrap();
    let resolutions = solver.into();
    let mut ir = Ir::new(resolutions, Default::default());
    ir.lower(&ast.unpack());
    ir.reflect()
}

#[test]
fn reflection_records_symbols_locals_and_direct_calls() {
    let r = reflect_src(
        "fn helper(v: int) -> int { v * 2 }\n\
         fn entry_fn(xs: int) -> int { helper(xs) + 1 }\n",
    );
    assert_eq!(r.schema, "lina.ir.v1");
    assert_eq!(r.entry_body, 0);

    let helper = r
        .bodies
        .iter()
        .find(|b| b.symbol.as_deref() == Some("helper"))
        .expect("helper body must carry its symbol");
    assert!(!helper.is_entry);
    assert!(!helper.is_test);
    assert!(helper.locals.iter().any(|l| l.name.as_deref() == Some("v")));

    let entry_fn = r
        .bodies
        .iter()
        .find(|b| b.symbol.as_deref() == Some("entry_fn"))
        .expect("entry_fn body must carry its symbol");
    let saw_direct = entry_fn.blocks.iter().flat_map(|blk| &blk.insts).any(|i| {
        matches!(
            &i.operands,
            ReflectedOperands::CallDirect {
                target_symbol: Some(sym),
                ..
            } if sym == "helper"
        )
    });
    assert!(saw_direct, "CallDirect must include target_symbol");
}

#[test]
fn opaque_indirect_calls_stay_unattributed() {
    let r = reflect_src("fn apply(f: (int) -> int, x: int) -> int { f(x) }\n");
    let apply = r
        .bodies
        .iter()
        .find(|b| b.symbol.as_deref() == Some("apply"))
        .expect("apply body");
    let saw_opaque = apply
        .blocks
        .iter()
        .flat_map(|blk| &blk.insts)
        .any(|i| i.op == "call" && matches!(i.operands, ReflectedOperands::Call { .. }));
    assert!(saw_opaque, "indirect call must remain op=call");
}

#[test]
fn json_output_escapes_strings_and_has_schema() {
    let r = reflect_src("fn greet() -> str { \"hi\\n\\\"world\\\"\" }\n");
    let json = r.to_json();
    assert!(json.starts_with("{\"schema\":\"lina.ir.v1\""));
    assert!(json.contains("\"symbol\":\"greet\""));
    assert!(json.contains("hi\\n\\\"world\\\""));
}
