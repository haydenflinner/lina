//! The JSON type grammar plus per-layout field marks and typed default values.
// r[impl lina.std.cli.schema]
use super::{Constant, InstId, Ir};
use api::{Intrinsic, NativeId};
use parse::{Call, NodeId};
use shared::Located;
use solve::{ResolvedDeclKind, components::Ty};

fn string(ir: &mut Ir, s: &str) -> InstId {
    let id = ir.intern_str(s);
    ir.current().constant(Constant::Str(id))
}

pub(super) fn emit(
    ir: &mut Ir,
    op: Intrinsic,
    native: NativeId,
    args: &[InstId],
    call: &Call,
    id: NodeId,
) -> InstId {
    let res = &ir.resolutions;
    let argument = |n: usize| res.node_ty(&call.arguments.get(n)?.value.id()).cloned();
    let (arity, ty) = match op {
        Intrinsic::CliParse(n) => (n, res.node_ty(&id).cloned()),
        Intrinsic::CliArgs => (1, argument(0)),
        // A string result has no expected config type. Accept a witness or the
        // conventional file-local Args declaration for the two-argument form.
        Intrinsic::CliDescribe => (
            3,
            argument(2).or_else(|| {
                res.decs.iter().find_map(|(_, d)| match &d.kind {
                    ResolvedDeclKind::Adt(a)
                        if d.name == "Args"
                            && d.location.file_id == call.left.location().file_id =>
                    {
                        Some(Ty::Adt(*a, vec![]))
                    }
                    _ => None,
                })
            }),
        ),
        _ => unreachable!(),
    };
    let ty = match ty {
        Some(Ty::Result(t) | Ty::Option(t)) => *t,
        Some(t) => t,
        None => Ty::Any,
    };
    let mut layouts = vec![];
    let shape = super::json_shape::describe(res, &ty, Some(&mut layouts));
    let descriptor = ir.current().new_array();
    let head = string(ir, &shape);
    ir.current().push(descriptor, head);
    layouts.sort_by_key(|a| a.index());
    layouts.dedup();
    for aid in layouts {
        let layout = ir.current().new_array();
        let sid = ir.current().constant(Constant::Int(aid.index() as i64));
        ir.current().push(layout, sid);
        let adt = &ir.resolutions.adts[aid];
        let owner = adt.name.replace("::", "_");
        let module = ir
            .resolutions
            .adts
            .iter()
            .find_map(|(_, a)| {
                (a.dispatch_ids.contains(&aid) && a.name == adt.name.split("::").next()?)
                    .then_some(a.module)
            })
            .unwrap_or(adt.module);
        let fields = adt.fields.clone();
        let tags = adt.member_tags.clone();
        for (name, marks) in fields.iter().zip(tags) {
            let field = ir.current().new_array();
            for (key, values) in marks {
                let mark = string(
                    ir,
                    &format!("{key}={}", values.first().map_or("", String::as_str)),
                );
                ir.current().push(field, mark);
            }
            // Use the very same zero-argument function as an omitted field
            // in a struct literal. A null default is distinct from no default.
            if op != Intrinsic::CliArgs {
                let function = format!("__dflt_{owner}_{name}");
                let dec = ir.resolutions.decs.iter().find_map(|(id, d)| {
                    (d.module == module
                        && d.name == function
                        && matches!(d.kind, ResolvedDeclKind::Item { native: None, .. }))
                    .then_some(id)
                });
                if let Some(dec) = dec {
                    let marker = ir.current().constant(Constant::Null);
                    ir.current().push(field, marker);
                    let body = ir.item_body_for(dec);
                    let value = ir.current().call_direct(body, vec![]);
                    ir.current().push(field, value);
                }
            }
            ir.current().push(layout, field);
        }
        ir.current().push(descriptor, layout);
    }
    let mut actual = args[..arity].to_vec();
    actual.push(descriptor);
    ir.current().call_native(native, actual)
}
