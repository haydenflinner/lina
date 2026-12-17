//! System adapters are ordinary VM closures. The schedule can carry functions
//! of different arities without a dynamic cast or a nested VM invocation.
// r[impl lina.std.ecs.pure-system]
use super::{Body, Constant, InstId, Ir, json_shape::shape_of};
use api::{Intrinsic, NativeId};
use parse::{Access, AccessKind, Call, Expr, ExprKind, ItemKind, Stmt, StmtKind};
use solve::{
    Resolutions,
    components::{DecId, Ty},
};
use std::borrow::Borrow;

fn key(r: &Resolutions, t: &Ty) -> String {
    match t {
        Ty::Tuple(ts) => ts.iter().map(|t| key(r, t)).collect::<Vec<_>>().join("+"),
        Ty::Adt(a, args) | Ty::Identity(a, args) if args.is_empty() => r.adt_path(*a),
        _ => t.display(r),
    }
}

fn input(r: &Resolutions, t: &Ty) -> String {
    if let Ty::Option(t) = t {
        return format!("optional:{}", key(r, t));
    }
    if let Ty::Adt(a, args) = t {
        let kind = match r.adts[*a].name.as_str() {
            "Entity" => return "entity:id".into(),
            "Res" => "res",
            "Events" => "event",
            "View" => "view",
            _ => "component",
        };
        if kind != "component" && args.len() == 1 {
            return format!("{kind}:{}", key(r, &args[0]));
        }
    }
    format!("component:{}", key(r, t))
}

fn output(r: &Resolutions, t: &Ty) -> String {
    match t {
        Ty::Tuple(ts) => ts
            .iter()
            .map(|t| output(r, t))
            .collect::<Vec<_>>()
            .join(";"),
        Ty::Option(t) => output(r, t),
        Ty::Array(t, _) if output(r, t) == "cmd" => "commands".into(),
        Ty::Adt(a, _) if r.adts[*a].name == "Cmd" => "cmd".into(),
        Ty::Unit => "".into(),
        _ => key(r, t),
    }
}

// Record marks before lowering bodies, including forward references.
// Direct command constructors contribute to scheduling dependencies.
pub(super) fn collect<S: Borrow<Stmt>>(ir: &mut Ir, stmts: &[S]) {
    struct Writes<'a>(&'a Resolutions, Vec<String>);
    impl parse::Visitor for Writes<'_> {
        fn expr(&mut self, e: &Expr) {
            let ExprKind::Call(c) = e.kind() else { return };
            let ExprKind::Access(Access::DoubleColon { left, right }) = c.left.kind() else {
                return;
            };
            if !left.as_ident().is_some_and(|i| i.lexeme == "Cmd") {
                return;
            }
            let kind = match right.lexeme.as_str() {
                "send_event" => "event",
                "set_res" => "res",
                "insert" | "remove" | "spawn" => "component",
                _ => return,
            };
            let Some(t) = c
                .arguments
                .last()
                .and_then(|a| self.0.node_ty(&a.value.id()))
            else {
                return;
            };
            let t = match t {
                Ty::Fn(h) => h.return_ty.as_ref(),
                _ => t,
            };
            for k in key(self.0, t).split('+') {
                self.1.push(format!("write:{kind}:{k}"));
            }
        }
    }
    for stmt in stmts {
        let StmtKind::Item(item) = stmt.borrow().kind() else {
            continue;
        };
        let ItemKind::Function(f) = item.kind() else {
            continue;
        };
        let Some(d) = ir.try_node_dec(item.id()) else {
            continue;
        };
        let mut marks = Vec::new();
        for a in item.attrs() {
            if matches!(
                a.name.lexeme.as_str(),
                "with" | "without" | "changed" | "added"
            ) && a.args.len() == 1
            {
                marks.push(format!("{}:{}", a.name.lexeme, a.args[0]));
            }
        }
        if let Ty::Fn(h) = &ir.resolutions.decs[d].ty {
            if output(&ir.resolutions, &h.return_ty)
                .split(';')
                .any(|x| matches!(x, "cmd" | "commands"))
            {
                let mut w = Writes(&ir.resolutions, marks);
                parse::walk_expr(&f.body, &mut w);
                marks = w.1;
            }
        }
        if !marks.is_empty() {
            ir.ecs_marks.insert(d, marks);
        }
    }
}

fn literal(ir: &mut Ir, s: &str) -> InstId {
    let id = ir.intern_str(s);
    ir.current().constant(Constant::Str(id))
}

fn native(ir: &Ir, kind: Intrinsic) -> NativeId {
    *ir.intrinsics
        .iter()
        .find(|(_, i)| **i == kind)
        .expect("std::ecs requires std::json")
        .0
}

fn decode(ir: &mut Ir, raw: InstId, t: &Ty) -> InstId {
    let shape = shape_of(&ir.resolutions, t);
    let shape = literal(ir, &shape);
    let nid = native(ir, Intrinsic::JsonDecode);
    let result = ir.current().call_native(nid, vec![raw, shape]);
    // Optional components legitimately decode to null. Only trap raised values.
    let _ = ir.current().unwrap_unit(result);
    result
}

fn adapter(ir: &mut Ir, callee: InstId, types: &[Ty]) -> InstId {
    let body = ir.bodies.push(Body::new());
    ir.in_body(body, |ir| {
        let args = ir.synthetic_local("$ecs_args");
        let f = ir.synthetic_local("$ecs_system");
        ir.current_body_mut().params = vec![args];
        ir.current_body_mut().captures = vec![f];
        let args = ir.current().get_local(args);
        let f = ir.current().get_local(f);
        let mut decoded = vec![];
        for (i, t) in types.iter().enumerate() {
            let index = ir.current().constant(Constant::Int(i as i64));
            let raw = ir.current().get_index(args, index, AccessKind::Direct);
            decoded.push(decode(ir, raw, t));
        }
        let out = ir.current().call(f, decoded);
        let nid = native(ir, Intrinsic::JsonEncode);
        let json = ir.current().call_native(nid, vec![out]);
        let json = ir.current().unwrap(json);
        ir.current().ret(json);
    });
    ir.current().make_closure(body, vec![callee])
}

pub(super) fn attach(ir: &mut Ir, dec: DecId, c: &Call, args: &mut [InstId]) {
    let d = &ir.resolutions.decs[dec];
    let Ty::Fn(h) = &d.ty else { return };
    let Some(marker) = h.parameters.last().and_then(|p| p.name.as_deref()) else {
        return;
    };
    if !marker.starts_with("__ecs_")
        || !ir
            .resolutions
            .sources
            .get(&d.location.file_id)
            .is_some_and(|s| s.name() == "<std::ecs>")
    {
        return;
    }
    let Some(arg) = c.arguments.last() else {
        return;
    };
    let id = arg.value.id();
    let Some(t) = ir.resolutions.node_ty(&id).cloned() else {
        return;
    };
    let last = args.len() - 1;
    match marker {
        "__ecs_value" => {
            let k = key(&ir.resolutions, &t);
            args[last] = literal(ir, &k);
        }
        "__ecs_key" | "__ecs_reader" => {
            let Ty::Fn(witness) = t else { return };
            let ty = *witness.return_ty;
            let read = marker == "__ecs_reader";
            let k = key(&ir.resolutions, &ty);
            args[last - usize::from(read)] = literal(ir, &k);
            if read {
                let body = ir.bodies.push(Body::new());
                ir.in_body(body, |ir| {
                    let raw = ir.synthetic_local("$ecs_json");
                    ir.current_body_mut().params = vec![raw];
                    let raw = ir.current().get_local(raw);
                    let value = decode(ir, raw, &ty);
                    ir.current().ret(value);
                });
                args[last] = ir.current().ref_body(body);
            }
        }
        "__ecs_target" | "__ecs_invoke" => {
            let Ty::Fn(h) = t else { return };
            let system = ir.try_node_dec(id);
            let name = system
                .map(|d| ir.resolutions.decs[d].name.clone())
                .unwrap_or_else(|| format!("lambda_{id:?}"));
            if marker == "__ecs_target" {
                args[last] = literal(ir, &name);
                return;
            }
            let ts = h.parameters.into_iter().map(|p| p.ty).collect::<Vec<_>>();
            let inputs = ts
                .iter()
                .map(|t| input(&ir.resolutions, t))
                .collect::<Vec<_>>()
                .join(";");
            let outputs = output(&ir.resolutions, &h.return_ty);
            let marks = system
                .and_then(|d| ir.ecs_marks.get(&d))
                .map(|m| m.join(";"))
                .unwrap_or_default();
            args[last - 1] = literal(ir, &format!("{name}|{inputs}|{outputs}|{marks}"));
            args[last] = adapter(ir, args[last - 2], &ts);
        }
        _ => {}
    }
}
