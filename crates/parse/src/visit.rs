use crate::{
    Access, Expr, ExprKind, FStringPart, FieldKey, Ident, Item, ItemKind, Literal, Member,
    PactItem, Stmt, StmtKind, StructField, Use,
    components::{Annotation, Binding, Pat, PatKind},
};

pub trait Visitor {
    fn stmt(&mut self, _stmt: &Stmt) {}
    fn item(&mut self, _item: &Item) {}
    fn expr(&mut self, _expr: &Expr) {}
    fn pat(&mut self, _pat: &Pat) {}
    fn ident(&mut self, _ident: &Ident) {}
}

pub fn walk_stmts(stmts: &[Stmt], visitor: &mut impl Visitor) {
    for stmt in stmts {
        walk_stmt(stmt, visitor);
    }
}

pub fn walk_stmt(stmt: &Stmt, visitor: &mut impl Visitor) {
    visitor.stmt(stmt);
    match stmt.kind() {
        StmtKind::Let(l) => {
            walk_pat(&l.left, visitor);
            if let Some(annotation) = &l.annotation {
                walk_annotation(annotation, visitor);
            }
            walk_expr(&l.right, visitor);
            if let Some(else_branch) = &l.else_branch {
                walk_expr(else_branch, visitor);
            }
        }
        StmtKind::Module(_) => {}
        StmtKind::Assignment(assignment) => {
            walk_expr(&assignment.left, visitor);
            walk_expr(&assignment.right, visitor);
        }
        StmtKind::Expr(expr) => walk_expr(expr, visitor),
        StmtKind::Item(item) => walk_item(item, visitor),
        // a `unit` decl's spec is written text, not an expr — only the name visits
        StmtKind::Unit(unit) => visitor.ident(&unit.name),
        StmtKind::Needs(needs) => {
            for name in &needs.names {
                visitor.ident(name);
            }
        }
    }
}

pub fn walk_item(item: &Item, visitor: &mut impl Visitor) {
    visitor.item(item);
    match item.kind() {
        ItemKind::Function(function) => {
            visitor.ident(&function.name);
            for param in &function.type_params {
                visitor.ident(&param.name);
                for bound in &param.bounds {
                    visitor.ident(bound);
                }
            }
            for parameter in &function.parameters {
                walk_binding(parameter, visitor);
            }
            if let Some(return_type) = &function.return_type {
                walk_annotation(return_type, visitor);
            }
            walk_expr(&function.body, visitor);
        }
        ItemKind::Impl(imp) => {
            visitor.ident(&imp.target);
            if let Some(pact) = &imp.pact {
                visitor.ident(pact);
            }
            for item in &imp.items {
                walk_item(item, visitor);
            }
        }
        ItemKind::Pact(pact) => {
            visitor.ident(&pact.name);
            for item in &pact.items {
                match item {
                    PactItem::Type { name, .. } => visitor.ident(name),
                    PactItem::Const {
                        name, annotation, ..
                    } => {
                        visitor.ident(name);
                        walk_annotation(annotation, visitor);
                    }
                    PactItem::Fn {
                        name,
                        parameters,
                        return_type,
                        default,
                        ..
                    } => {
                        visitor.ident(name);
                        for parameter in parameters {
                            walk_binding(parameter, visitor);
                        }
                        if let Some(return_type) = return_type {
                            walk_annotation(return_type, visitor);
                        }
                        if let Some(default) = default {
                            walk_expr(default, visitor);
                        }
                    }
                }
            }
        }
        ItemKind::Const(con) => {
            walk_pat(&con.left, visitor);
            if let Some(annotation) = &con.annotation {
                walk_annotation(annotation, visitor);
            }
            walk_expr(&con.right, visitor);
        }
        ItemKind::Struct(struc) => {
            visitor.ident(&struc.name);
            for param in &struc.type_params {
                visitor.ident(&param.name);
                for bound in &param.bounds {
                    visitor.ident(bound);
                }
            }
            walk_fields(&struc.fields, visitor);
        }
        ItemKind::Enum(en) => {
            visitor.ident(&en.head);
            for param in &en.type_params {
                visitor.ident(&param.name);
                for bound in &param.bounds {
                    visitor.ident(bound);
                }
            }
            for (name, member) in &en.members {
                visitor.ident(name);
                match member {
                    Member::Struct(fields) => walk_fields(fields, visitor),
                    Member::Tuple(annotations) => {
                        for annotation in annotations {
                            walk_annotation(annotation, visitor);
                        }
                    }
                }
            }
        }
        ItemKind::Use(us) => {
            let (path, items): (&[Ident], &[Ident]) = match us {
                Use::Singular(path, item) => (path, std::slice::from_ref(item)),
                Use::Multi(path, items) => (path, items),
                Use::All(path) => (path, &[]),
                Use::Host(h) => (&[], h.grants.as_deref().unwrap_or(&[])),
            };
            for ident in path.iter().chain(items) {
                visitor.ident(ident);
            }
        }
        ItemKind::Tests(tests) => {
            for case in &tests.cases {
                visitor.ident(&case.name);
                walk_expr(&case.expr, visitor);
            }
        }
        ItemKind::TypeAlias(alias) => {
            visitor.ident(&alias.name);
            for param in &alias.type_params {
                visitor.ident(&param.name);
            }
            walk_annotation(&alias.annotation, visitor);
            for pred in &alias.wheres {
                walk_expr(pred, visitor);
            }
        }
        ItemKind::Machine(machine) => {
            visitor.ident(&machine.name);
            walk_annotation(&machine.state_ty, visitor);
            for init in &machine.inits {
                visitor.ident(&init.name);
                walk_expr(&init.body, visitor);
            }
            for step in &machine.steps {
                visitor.ident(&step.name);
                walk_pat(&step.param.left, visitor);
                if let Some(ann) = &step.param.annotation {
                    walk_annotation(ann, visitor);
                }
                if let Some(ret) = &step.return_type {
                    walk_annotation(ret, visitor);
                }
                walk_expr(&step.body, visitor);
            }
            for prop in &machine.properties {
                visitor.ident(&prop.name);
                walk_pat(&prop.param.left, visitor);
                if let Some(ann) = &prop.param.annotation {
                    walk_annotation(ann, visitor);
                }
                if let Some(ret) = &prop.return_type {
                    walk_annotation(ret, visitor);
                }
                walk_expr(&prop.body, visitor);
            }
        }
        ItemKind::Refines(r) => {
            visitor.ident(&r.fast_fn);
            visitor.ident(&r.ref_fn);
        }
        ItemKind::Poison(_) => {}
    }
}

fn walk_fields(fields: &[StructField], visitor: &mut impl Visitor) {
    for field in fields {
        if let FieldKey::Ident(name) = &field.name {
            visitor.ident(name);
        }
        walk_annotation(&field.annotation, visitor);
        for pred in &field.wheres {
            walk_expr(pred, visitor);
        }
    }
}

pub fn walk_expr(expr: &Expr, visitor: &mut impl Visitor) {
    visitor.expr(expr);
    match expr.kind() {
        ExprKind::Absolve(absolve) => {
            walk_expr(&absolve.left, visitor);
            walk_expr(&absolve.handler, visitor);
        }
        ExprKind::Catch(catch) => {
            walk_expr(&catch.body, visitor);
            if let Some(binding) = &catch.binding {
                visitor.ident(binding);
            }
            walk_expr(&catch.handler, visitor);
        }
        ExprKind::Access(access) => match access {
            Access::Identity { right } => visitor.ident(right),
            Access::Dot { left, right, .. } => {
                walk_expr(left, visitor);
                walk_expr(right, visitor);
            }
            Access::DoubleColon { left, right } => {
                walk_expr(left, visitor);
                visitor.ident(right);
            }
            Access::Square { left, key, .. } => {
                walk_expr(left, visitor);
                walk_expr(key, visitor);
            }
        },
        ExprKind::Block(block) => {
            walk_stmts(&block.body, visitor);
            if let Some(yielded) = &block.yielded_expr {
                walk_expr(yielded, visitor);
            }
        }
        ExprKind::Break(brk) => {
            if let Some(value) = &brk.value {
                walk_expr(value, visitor);
            }
        }
        ExprKind::Call(call) => {
            walk_expr(&call.left, visitor);
            for argument in &call.arguments {
                if let Some(name) = &argument.name {
                    visitor.ident(name);
                }
                walk_expr(&argument.value, visitor);
            }
        }
        ExprKind::Closure(closure) => {
            for parameter in &closure.parameters {
                walk_binding(parameter, visitor);
            }
            if let Some(return_type) = &closure.return_type {
                walk_annotation(return_type, visitor);
            }
            walk_expr(&closure.body, visitor);
        }
        ExprKind::Collect(collect) => walk_expr(&collect.value, visitor),
        ExprKind::Equality(equality) => {
            walk_expr(&equality.left, visitor);
            walk_expr(&equality.right, visitor);
        }
        ExprKind::Evaluation(evaluation) => {
            walk_expr(&evaluation.left, visitor);
            walk_expr(&evaluation.right, visitor);
        }
        ExprKind::For(fo) => {
            walk_pat(&fo.binding, visitor);
            walk_expr(&fo.iterator, visitor);
            walk_expr(&fo.body, visitor);
        }
        ExprKind::FString(fstring) => {
            for part in &fstring.parts {
                if let FStringPart::Expr(expr) = part {
                    walk_expr(expr, visitor);
                }
            }
        }
        ExprKind::Grouping(grouping) => walk_expr(&grouping.inner, visitor),
        ExprKind::If(i) => {
            if let Some(binding) = &i.binding {
                walk_pat(binding, visitor);
            }
            walk_expr(&i.condition, visitor);
            walk_expr(&i.main_body, visitor);
            if let Some(else_expr) = &i.else_expr {
                walk_expr(else_expr, visitor);
            }
        }
        ExprKind::In(i) => {
            walk_expr(&i.left, visitor);
            walk_expr(&i.right, visitor);
        }
        ExprKind::Is(i) => {
            walk_expr(&i.left, visitor);
            walk_annotation(&i.ty, visitor);
        }
        ExprKind::Literal(literal) => match literal {
            Literal::Array(exprs) | Literal::Tuple(exprs) => {
                for expr in exprs {
                    walk_expr(expr, visitor);
                }
            }
            Literal::Record(fields) => {
                for (key, value) in fields {
                    visitor.ident(key);
                    walk_expr(value, visitor);
                }
            }
            Literal::Struct(struc) => {
                walk_expr(&struc.name, visitor);
                for (key, value) in &struc.fields {
                    if let FieldKey::Ident(key) = key {
                        visitor.ident(key);
                    }
                    walk_expr(value, visitor);
                }
                if let Some(base) = &struc.base {
                    walk_expr(base, visitor);
                }
            }
            _ => {}
        },
        ExprKind::Logical(logical) => {
            walk_expr(&logical.left, visitor);
            walk_expr(&logical.right, visitor);
        }
        ExprKind::Loop(lop) => walk_expr(&lop.body, visitor),
        ExprKind::Match(mat) => {
            walk_expr(&mat.identity, visitor);
            for case in &mat.cases {
                walk_pat(case.pat(), visitor);
                if let Some(guard) = case.guard() {
                    walk_expr(guard, visitor);
                }
                walk_expr(case.body(), visitor);
            }
        }
        ExprKind::Coalescence(coalescence) => {
            walk_expr(&coalescence.left, visitor);
            walk_expr(&coalescence.right, visitor);
        }
        ExprKind::Raise(raise) => walk_expr(&raise.value, visitor),
        // an atom's name refers to no declaration, so it is not an ident
        ExprKind::Atom(atom) => {
            for value in atom.payload.values() {
                walk_expr(value, visitor);
            }
        }
        ExprKind::Range(range) => {
            walk_expr(&range.start, visitor);
            walk_expr(&range.end, visitor);
        }
        ExprKind::Return(ret) => {
            if let Some(value) = &ret.value {
                walk_expr(value, visitor);
            }
        }
        ExprKind::Unary(unary) => walk_expr(&unary.right, visitor),
        ExprKind::Unwrap(unwrap) => walk_expr(&unwrap.expr, visitor),
        ExprKind::Propagate(propagate) => walk_expr(&propagate.expr, visitor),
        ExprKind::While(whil) => {
            if let Some(binding) = &whil.binding {
                walk_pat(binding, visitor);
            }
            walk_expr(&whil.header, visitor);
            walk_expr(&whil.body, visitor);
        }
        ExprKind::Ident(ident) => visitor.ident(ident),
        ExprKind::Continue(_) | ExprKind::Poison(_) => {}
    }
}

pub fn walk_pat(pat: &Pat, visitor: &mut impl Visitor) {
    visitor.pat(pat);
    match pat.kind() {
        PatKind::Tuple(pats) | PatKind::Or(pats) => {
            for pat in pats {
                walk_pat(pat, visitor);
            }
        }
        PatKind::Struct(expr, fields) => {
            walk_expr(expr, visitor);
            for pat in fields.values() {
                walk_pat(pat, visitor);
            }
        }
        PatKind::TupleVariant(expr, pats) => {
            walk_expr(expr, visitor);
            for pat in pats {
                walk_pat(pat, visitor);
            }
        }
        PatKind::Variant(expr) => walk_expr(expr, visitor),
        PatKind::NullBind(pat) => walk_pat(pat, visitor),
        PatKind::Ident(ident) => visitor.ident(ident),
        PatKind::Literal(_) | PatKind::Poison(_) => {}
    }
}

pub fn walk_binding(binding: &Binding, visitor: &mut impl Visitor) {
    walk_pat(&binding.left, visitor);
    if let Some(annotation) = &binding.annotation {
        walk_annotation(annotation, visitor);
    }
    if let Some(right) = &binding.right {
        walk_expr(right, visitor);
    }
}

pub fn walk_annotation(annotation: &Annotation, visitor: &mut impl Visitor) {
    match annotation {
        Annotation::Ty(ident) => visitor.ident(ident),
        Annotation::Path(idents) | Annotation::Bounds(idents) => {
            for ident in idents {
                visitor.ident(ident);
            }
        }
        Annotation::Option(inner)
        | Annotation::Result(inner)
        | Annotation::Array(inner, _)
        | Annotation::Dictionary(inner)
        | Annotation::Inout(_, inner)
        | Annotation::Graded(inner, _, _) => walk_annotation(inner, visitor),
        Annotation::Map(key, value, _) => {
            walk_annotation(key, visitor);
            walk_annotation(value, visitor);
        }
        Annotation::Tuple(members) => {
            for member in members {
                walk_annotation(member, visitor);
            }
        }
        Annotation::Function(params, ret) => {
            for param in params {
                walk_annotation(param, visitor);
            }
            walk_annotation(ret, visitor);
        }
        // unit names aren't names in scope; nothing to visit
        Annotation::Quantity(_) => {}
        Annotation::Applied(ty, args) => {
            for segment in ty {
                visitor.ident(segment);
            }
            for arg in args {
                walk_annotation(arg, visitor);
            }
        }
        Annotation::Union(members) => {
            for member in members {
                walk_annotation(member, visitor);
            }
        }
        Annotation::Difference(left, right) => {
            walk_annotation(left, visitor);
            walk_annotation(right, visitor);
        }
        Annotation::Unit | Annotation::Kw(_) | Annotation::Atom(_) | Annotation::Poison(_) => {}
    }
}
