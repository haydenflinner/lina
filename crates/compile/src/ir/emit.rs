use crate::{
    OperandKind,
    ir::{
        BinOp, BlockId, BodyId, Constant, FormatPart, Inst, InstId, Ir, Local, LoopCtx, Place,
        UnaryOp,
    },
};
use api::NativeId;
use parse::{
    Absolve, Access, AccessKind, Block, Break, Call, Catch, Closure, Coalescence, Collect,
    Continue, Equality, Evaluation, Expr, ExprKind, FString, FStringPart, For, Grouping, Ident, If,
    In, Literal, Logical, Loop, Match, MatchCase, NodeId, Propagate, Raise, Range, Return, Stmt,
    StmtKind, Unary, Unwrap, While,
    components::{Binding, Pat, PatKind},
};
use shared::{Located, PactId, ParamId};
use solve::{
    OpDispatch, Propagation, ResolvedDeclKind,
    components::{AdtId, DecId, FnHeader, Ty},
};
use std::borrow::Borrow;

// per-kind worker -- mirrors `Solve`. source location is ambient on `Ir.current_loc`,
// set by `Lower for Expr` / `Ir::stmt` / `Ir::pattern` before dispatch.
pub(crate) trait Emit {
    #[must_use]
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId>;
}

// Expr-level entry -- mirrors `Query`; owns the id and feeds it to the kind
pub(crate) trait Lower {
    #[must_use]
    fn lower(&self, ir: &mut Ir) -> Option<InstId>;
    fn lower_regular(&self, ir: &mut Ir) -> Option<InstId>;
}

impl Ir {
    /// Allocate the bodies that lowering the shipped prefix's items always
    /// allocates, without lowering their contents or any entry statements.
    /// The program still lowers in its ordinary source order afterward; this
    /// pass only fixes std body ids before user bodies begin. Lazy native
    /// and multi trampolines are deliberately not reserved: whether they
    /// exist is input-dependent, so they stay outside the stable prefix.
    pub fn reserve_item_bodies<S: Borrow<Stmt>>(&mut self, stmts: &[S]) {
        for stmt in stmts {
            match stmt.borrow().kind() {
                StmtKind::Item(item) => self.reserve_item_body(item),
                StmtKind::Let(s) => self.reserve_entry_pattern(&s.left),
                _ => {}
            }
        }
    }

    fn reserve_entry_pattern(&mut self, pat: &parse::components::Pat) {
        for leaf in pat.bound_leaves() {
            if let Some(&dec) = self.resolutions.node_decs.get(&leaf.id()) {
                self.local_in(dec, BodyId::ZERO);
            }
        }
    }

    fn reserve_item_body(&mut self, item: &parse::Item) {
        match item.kind() {
            parse::ItemKind::Function(f) if is_generic_law(&f.name.lexeme) => {}
            parse::ItemKind::Function(_) => {
                let dec = self.node_dec(item.id());
                if !self.resolutions.skipped_std_bodies.contains(&dec) {
                    self.item_body_for(dec);
                }
            }
            parse::ItemKind::Const(con) => {
                if let Some(&dec) = self.resolutions.node_decs.get(&item.id()) {
                    self.local_in(dec, BodyId::ZERO);
                }
                self.reserve_entry_pattern(&con.left);
            }
            parse::ItemKind::Tests(tests) => {
                for case in &tests.cases {
                    self.item_body_for(self.node_dec(case.id));
                }
            }
            parse::ItemKind::Machine(machine) => {
                crate::machine::reserve_machine_bodies(self, machine);
            }
            parse::ItemKind::Impl(imp) => {
                for inner in &imp.items {
                    if matches!(inner.kind(), parse::ItemKind::Function(_)) {
                        let dec = self.node_dec(inner.id());
                        if !self.resolutions.skipped_std_bodies.contains(&dec) {
                            self.item_body_for(dec);
                        }
                    }
                }
            }
            parse::ItemKind::Pact(pact) => {
                for inner in &pact.items {
                    if let parse::PactItem::Fn {
                        default: Some(body),
                        ..
                    } = inner
                    {
                        let dec = self.node_dec(body.id());
                        if !self.resolutions.skipped_std_bodies.contains(&dec) {
                            self.item_body_for(dec);
                        }
                    }
                }
            }
            _ => {}
        }
    }

    pub(crate) fn stmt(&mut self, stmt: &Stmt) -> Option<()> {
        self.stmt_depth += 1;
        let done = self.stmt_at(stmt);
        self.stmt_depth -= 1;
        done
    }

    fn stmt_at(&mut self, stmt: &Stmt) -> Option<()> {
        if let Some(rewritten) = self.resolutions.rewrites.get(&stmt.id()).cloned() {
            rewritten.lower(self)?;
            return Some(());
        }
        self.with_loc(stmt.location(), |ir| match stmt.kind() {
            StmtKind::Let(s) => {
                let value = s.right.lower(ir)?;
                match s.else_branch.as_ref() {
                    None => {
                        ir.pattern(&s.left, Some(value))?;
                        // A top-level `let NAME = …` hands its bound value to `echo` too, at
                        // the let's line: a host shows a number beside the `let` that made
                        // it, the way a bare expression shows its value. A `let` in a test
                        // body echoes at any depth instead — the rerun of a failed check
                        // tapes every statement it ran.
                        // r[impl lina.echo.let]
                        // r[impl check.tape]
                        if ir.inlined_depth == 0
                            && (ir.current_body == crate::ir::BodyId::ZERO && ir.stmt_depth == 1
                                || ir.test_bodies.contains(&ir.current_body))
                            && !ir.is_terminated()
                            && matches!(s.left.kind(), PatKind::Ident(_))
                            && let Some(nid) = ir.resolutions.echo_native
                        {
                            let display = match ir
                                .resolutions
                                .node_ty(&s.right.id())
                                .and_then(|ty| ty.applied())
                            {
                                Some((aid, _))
                                    if matches!(
                                        ir.resolutions.adts[aid].name.as_str(),
                                        "__Place" | "__RemovablePlace"
                                    ) =>
                                {
                                    let read = ir.current().get_field(value, 0, AccessKind::Direct);
                                    ir.current().call(read, vec![])
                                }
                                _ => value,
                            };
                            ir.current().call_native(nid, vec![display]);
                        }
                    }
                    Some(else_expr) => {
                        let otherwise = ir.push_block("let_else");
                        let cont = ir.push_block("let_cont");
                        ir.test_binding(&s.left, s.right.id(), value, otherwise)?;
                        ir.current().jump(cont);
                        ir.target(otherwise);
                        let _ = else_expr.lower(ir);
                        // else must diverge; cap the block if it didn't terminate itself (e.g. a
                        // `panic` call emits no terminator of its own).
                        if !ir.is_terminated() {
                            let null = ir.current().constant(Constant::Null);
                            ir.finish_cleanup_scopes(0);
                            ir.current().ret(null);
                        }
                        ir.target(cont);
                    }
                }
                Some(())
            }
            StmtKind::Module(_) | StmtKind::Unit(_) | StmtKind::Needs(_) => Some(()),
            StmtKind::Item(item) => {
                match item.kind() {
                    parse::ItemKind::Poison(poison) => poison.escaped(),
                    parse::ItemKind::Machine(machine) => {
                        crate::machine::lower_machine(ir, machine);
                    }
                    parse::ItemKind::Refines(_) => {}
                    // solve refuses the alias's annotation before emission in this checkpoint
                    parse::ItemKind::TypeAlias(_) => {}
                    // function bodies need to be lowered into their own Body
                    // a pact law's generic function (`__law_<Pact>_<i>`) is
                    // there so the solver checks the law against the pact;
                    // each impl's check runs its own typed copy
                    // (`__law_impl_…`), so nothing calls it and it needs no body
                    parse::ItemKind::Function(f) if is_generic_law(&f.name.lexeme) => {}
                    parse::ItemKind::Function(f) => {
                        let dec = ir.node_dec(item.id());
                        if ir.resolutions.skipped_std_bodies.contains(&dec) {
                            return Some(());
                        }
                        if item.attrs().is_empty()
                            && f.ensures.is_empty()
                            && f.role == parse::FnRole::Fn
                            && fresh_result(&f.body)
                        {
                            ir.fresh_results.insert(dec);
                        }
                        if item.is_test() {
                            ir.tests.push(f.name.lexeme.clone());
                            let bid = ir.item_body_for(ir.node_dec(item.id()));
                            ir.test_bodies.insert(bid);
                        }
                        let _ = f.emit(item.id(), ir);
                    }
                    parse::ItemKind::Tests(tests) => {
                        for case in &tests.cases {
                            let dec = ir.node_dec(case.id);
                            let bid = ir.item_body_for(dec);
                            // Synthetic `ensures <fn_name>: ...` property checks skip
                            // functions whose postconditions were all statically discharged
                            // or whose inferred effect footprint is non-pure (never fire
                            // IO/Net/Inference during automatic property checks). Keep a
                            // trivial `return true` body for `root.items` link integrity,
                            // without registering it in `ir.tests`.
                            let skip_ensures = case
                                .name
                                .lexeme
                                .strip_prefix("ensures ")
                                .and_then(|rest| rest.split(':').next().map(str::trim))
                                .is_some_and(|target_fn| {
                                    ir.discharged_ensures_fns.contains(target_fn)
                                        || ir
                                            .resolutions
                                            .decs
                                            .iter()
                                            .find(|(_, d)| d.name == target_fn)
                                            .and_then(|(dec_id, _)| {
                                                ir.resolutions.fn_effects.get(&dec_id)
                                            })
                                            .is_some_and(|fx| !fx.is_pure())
                                });
                            if skip_ensures {
                                ir.in_body(bid, |ir| {
                                    let t = ir.current().constant(Constant::Bool(true));
                                    ir.current().ret(t);
                                });
                                continue;
                            }
                            ir.tests.push(case.name.lexeme.clone());
                            ir.test_bodies.insert(bid);
                            ir.in_body(bid, |ir| ir.lower_fn_body(&[], &[], &case.expr));
                        }
                    }
                    // impl walks its inner items
                    parse::ItemKind::Impl(i) => {
                        let _ = i.emit(item.id(), ir);
                    }
                    // defaulted method bodies lower once into the shared default dec's
                    // body -- every impl that omits the method grafts a field pointing at
                    // that dec (see solve's hoist for Impl)
                    parse::ItemKind::Pact(p) => {
                        for item in &p.items {
                            if let parse::PactItem::Fn {
                                parameters,
                                default: Some(body),
                                ..
                            } = item
                            {
                                let dec = ir.node_dec(body.id());
                                if ir.resolutions.skipped_std_bodies.contains(&dec) {
                                    continue;
                                }
                                let bid = ir.item_body_for(dec);
                                ir.in_body(bid, |ir| ir.lower_fn_body(parameters, &[], body));
                            }
                        }
                    }
                    // these have no runtime presence
                    parse::ItemKind::Struct(_)
                    | parse::ItemKind::Enum(_)
                    | parse::ItemKind::Const(_)
                    | parse::ItemKind::Use(_) => {}
                }
                Some(())
            }
            StmtKind::Assignment(ass) => {
                let place = ass.left.place(ir)?;
                // A read followed by a write would lose repeated contributions.
                if matches!(BinOp::from(ass.op), BinOp::Add)
                    && let super::PlaceTarget::Index { array, index } = place
                    && let ExprKind::Access(Access::Square { left, key, .. }) = ass.left.kind()
                    && matches!(ir.resolutions.node_ty(&left.id()), Some(Ty::Array(..)))
                    && matches!(ir.resolutions.node_ty(&key.id()), Some(Ty::Array(..)))
                    && let Some(native) = ir.resolutions.scatter_add_native
                {
                    let rhs = ass.right.lower(ir)?;
                    ir.current().call_native(native, vec![array, index, rhs]);
                    return Some(());
                }
                let value = match ass.op.into() {
                    BinOp::Identity => ass.right.lower(ir)?,
                    op => {
                        if let Some(&d) = ir.resolutions.op_decs.get(&stmt.id()) {
                            // `x <op>= v` desugared to `x.<op>(v)` — or
                            // `v.r<op>(x)` when the right side owns the impl
                            let lhs = place.clone().load(ir);
                            let rhs = ass.right.lower(ir)?;
                            let (recv, arg) = if d.swap { (rhs, lhs) } else { (lhs, rhs) };
                            emit_op_call(ir, d, vec![recv, arg])?
                        } else {
                            // the compound op's result type is the place's type (a typed lvalue); a
                            // mismatched runtime operand falls back to the generic op.
                            let kind = num_kind(ir, stmt.id(), &ass.left, &ass.right);
                            let lhs = place.clone().load(ir);
                            let rhs = ass.right.lower(ir)?;
                            ir.current().bin(op, lhs, rhs, kind)
                        }
                    }
                };
                place.store(ir, value);

                Some(())
            }
            StmtKind::Expr(expr) => {
                // the result of this emit is tossed out beyond whatever knock on effects it did --
                // nothing can consume it. At the top level it first goes to `echo`, the
                // stdlib native that records it for a host (off unless the host asks):
                // a notebook's cell shows its last expression. r[impl lina.echo]
                let value = expr.lower(ir);
                // r[impl check.tape]
                if ir.inlined_depth == 0
                    && (ir.current_body == crate::ir::BodyId::ZERO
                        || ir.test_bodies.contains(&ir.current_body))
                    && !ir.is_terminated()
                    && let (Some(value), Some(nid)) = (value, ir.resolutions.echo_native)
                {
                    ir.current().call_native(nid, vec![value]);
                }

                // what we actually care about is our _state_, regardless of what the expr yielded.
                // if we're terminated, we can return None here. this lets us not inject synthetic
                // nulls in functions
                if ir.is_terminated() { None } else { Some(()) }
            }
        })
    }

    /// Binds parameters as locals of the current body and lowers `body`, emitting a trailing
    /// null-return if control flow reached the end without an explicit terminator. Used by both
    /// function and closure emit; the caller picks the body id and any captures.
    pub(crate) fn lower_fn_body(&mut self, parameters: &[Binding], wheres: &[Expr], body: &Expr) {
        let params: Vec<_> = parameters
            .iter()
            .map(|b| {
                let dec = self.node_dec(b.left.id());
                self.local_for(dec)
            })
            .collect();
        self.current_body_mut().params = params.clone();
        self.emit_entry_checks(parameters, &params, wheres);
        // a param in a capture cell moves into a fresh cell before the body runs
        // r[impl lina.closure.capture-cell]
        for (b, &local) in parameters.iter().zip(&params) {
            if let Some(dec) = self.try_node_dec(b.left.id())
                && self.is_cell(dec)
            {
                let value = self.current().get_local(local);
                let cell = self.new_cell(value);
                self.current().set_local(local, cell);
            }
        }

        // check termination *before* synthesizing a null -- a return-terminated body already
        // emitted its return; don't add a dead const + second ret
        let body_value = body.lower(self);
        if !self.is_terminated() {
            let value = body_value.unwrap_or_else(|| self.current().constant(Constant::Null));
            self.emit_return_ensures(value);
            self.current().ret(value);
        }
    }

    /// Lower any active non-discharged `ensures` postconditions against return `value`,
    /// storing `value` into the synthetic `result` local and trapping on failure.
    // r[impl lina.contract.ensures]
    pub(crate) fn emit_return_ensures(&mut self, value: InstId) {
        let Some(active) = self.active_ensures.clone() else {
            return;
        };
        self.current().set_local(active.result_local, value);
        for pred in &active.predicates {
            self.with_loc(pred.location(), |ir| {
                if let Some(cond) = pred.lower(ir) {
                    ir.emit_ensures_check(cond, &active.fn_name, &format!("{pred}"), value);
                }
            });
        }
    }

    /// `if !(cond) { __ensures_fail(fn_name, predicate, got) }` — falls back to
    /// `__contract_fail` or `panic` in minimal embeddings without the full stdlib.
    fn emit_ensures_check(&mut self, cond: InstId, fn_name: &str, predicate: &str, got: InstId) {
        let ok = self.push_block("ensures_ok");
        let fail = self.push_block("ensures_fail");
        self.current().jump_if_false(cond, fail);
        self.current().jump(ok);

        self.target(fail);
        match (
            self.resolutions.ensures_native,
            self.resolutions.contract_native,
            self.resolutions.panic_native,
        ) {
            (Some(nid), _, _) => {
                let fn_s = self.intern_str(fn_name);
                let fn_c = self.current().constant(Constant::Str(fn_s));
                let pred_s = self.intern_str(predicate);
                let pred_c = self.current().constant(Constant::Str(pred_s));
                self.current().call_native(nid, vec![fn_c, pred_c, got]);
                self.current().panic();
            }
            (None, Some(nid), _) => {
                let msg = self.intern_str(&format!("ensures `{predicate}` failed in `{fn_name}`"));
                let msg_c = self.current().constant(Constant::Str(msg));
                self.current().call_native(nid, vec![msg_c, got]);
                self.current().panic();
            }
            (None, None, Some(nid)) => {
                let msg = self.intern_str(&format!("ensures `{predicate}` failed in `{fn_name}`"));
                let msg_c = self.current().constant(Constant::Str(msg));
                self.current().call_native(nid, vec![msg_c]);
                self.current().panic();
            }
            (None, None, None) => {
                self.current().panic();
            }
        }
        self.target(ok);
    }

    /// The function's contract prologue: `[T; n]` params re-assert their lengths
    /// (unification admits unknown-length arguments against them) and each `where`
    /// predicate runs its check. Failures go through the `panic` native when it's
    /// installed, falling back to a bare `Panic` inst otherwise.
    fn emit_entry_checks(&mut self, parameters: &[Binding], locals: &[Local], wheres: &[Expr]) {
        for (binding, &local) in parameters.iter().zip(locals) {
            let Some(dec) = self.try_node_dec(binding.left.id()) else {
                continue;
            };
            let dims = self.resolutions.decs[dec].ty.fixed_dims();
            if dims.iter().any(Option::is_some) {
                let value = self.current().get_local(local);
                // failure underlines the parameter it was pinned on
                self.with_loc(binding.location(), |ir| {
                    ir.emit_dim_contract(value, &dims, 0)
                });
            }
        }
        for w in wheres {
            // the failing check underlines the predicate's own source text
            self.with_loc(w.location(), |ir| {
                if let Some(cond) = w.lower(ir) {
                    ir.emit_contract_check(cond, &format!("where `{w}` failed"), None);
                }
            });
        }
    }

    /// `if !(cond) { __contract_fail(msg, got) }` at the current point. `got` is
    /// the runtime value that broke the check (the length that arrived, say) --
    /// the native appends it to the message when present.
    fn emit_contract_check(&mut self, cond: InstId, msg: &str, got: Option<InstId>) {
        let ok = self.push_block("contract_ok");
        let fail = self.push_block("contract_fail");
        self.current().jump_if_false(cond, fail);
        self.current().jump(ok);

        self.target(fail);
        let msg = self.intern_str(msg);
        let msg = self.current().constant(Constant::Str(msg));
        // `__contract_fail` renders the message as the diagnostic title itself;
        // `panic` (one-arg) is the fallback for pre-contract stdlibs, `Panic`
        // for no-stdlib embeds
        match (
            self.resolutions.contract_native,
            self.resolutions.panic_native,
        ) {
            (Some(nid), _) => {
                let got = got.unwrap_or_else(|| self.current().constant(Constant::Null));
                self.current().call_native(nid, vec![msg, got]);
                // the native never returns -- the terminator only exists for the
                // IR's sake; codegen never reaches it past the call
                self.current().panic();
            }
            (None, Some(nid)) => {
                self.current().call_native(nid, vec![msg]);
                self.current().panic();
            }
            (None, None) => {
                self.current().panic();
            }
        }
        self.target(ok);
    }

    /// Re-asserts a value's `Some(n)` dims at runtime -- the outer level by a
    /// direct `len` check, deeper levels by walking elements recursively.
    /// `depth` names the dimension in the message so a matrix's wrong row reads
    /// as such, and the actual length goes along so the user sees what arrived.
    fn emit_dim_contract(&mut self, value: InstId, dims: &[Option<usize>], depth: usize) {
        let Some((first, rest)) = dims.split_first() else {
            return;
        };
        if let Some(n) = first {
            let len = self.current().len(value);
            let want = self.current().constant(*n);
            let right_len = self
                .current()
                .bin(BinOp::Identity, len, want, OperandKind::Int);
            let msg = match depth {
                0 => format!("expected an array of length {n}"),
                d => format!("expected an array of length {n} at dimension {d}"),
            };
            self.emit_contract_check(right_len, &msg, Some(len));
        }
        if rest.iter().any(Option::is_some) {
            let exit = emit_array_walk(self, value, |ir, elem, _i, _latch| {
                ir.emit_dim_contract(elem, rest, depth + 1);
            });
            self.target(exit);
        }
    }

    pub(crate) fn pattern(&mut self, pat: &Pat, value: Option<InstId>) -> Option<()> {
        self.with_loc(pat.location(), |ir| match pat.kind() {
            PatKind::Ident(_ident) => {
                let dec = ir.node_dec(pat.id());
                match value {
                    Some(value) => ir.bind_binding(dec, value),
                    None => {
                        ir.local_for(dec);
                    }
                }
                Some(())
            }
            PatKind::Tuple(pats) => {
                for (i, pat) in pats.iter().enumerate() {
                    let index = ir.current().constant(i);
                    let value = value.map(|v| ir.current().get_index(v, index, AccessKind::Direct));

                    ir.pattern(pat, value)?; // todo: how could this actually return none?
                }
                Some(())
            }
            // `let P { x, y = b } = p` (C10) r[impl lina.struct.let-pattern]
            PatKind::Struct(head, fields) => {
                let adt = match ir.resolutions.node_ty(&head.id()) {
                    Some(Ty::Adt(adt, _) | Ty::Identity(adt, _)) => *adt,
                    _ => unreachable!("the solver typed a let struct pattern's head"),
                };
                for (name, sub) in fields {
                    let slot = ir.resolutions.adts[adt]
                        .fields
                        .iter()
                        .position(|f| f == name)
                        .expect("the solver checked the field")
                        as u32;
                    let value = value.map(|v| ir.current().get_field(v, slot, AccessKind::Direct));
                    ir.pattern(sub, value)?;
                }
                Some(())
            }
            PatKind::NullBind(inner) => ir.pattern(inner, value),
            PatKind::TupleVariant(_, _)
            | PatKind::Variant(_)
            | PatKind::Or(_)
            | PatKind::Literal(_)
            | PatKind::Poison(_) => {
                unreachable!(
                    "refutable or poison pattern {:?} cannot reach irrefutable binding lowering; rejected by solver",
                    pat.kind()
                )
            }
        })
    }

    // test a refutable `pat` against a lowered scrutinee, routing every failure to `fail`; on
    // success the bindings are set and control falls through. `if let` / `let else` over a `T?`
    // implicitly null-test + unwrap unless the pattern is an explicit `?` (which tests itself).
    pub(crate) fn test_binding(
        &mut self,
        pat: &Pat,
        scrut: NodeId,
        value: InstId,
        fail: BlockId,
    ) -> Option<()> {
        if implicit_null_test(self, scrut, pat) {
            self.current().jump_if_null(value, fail);
        }
        self.current().test_pattern(pat, value, fail)
    }
}

/// Lower a union common-field read. The union is unwrapped at runtime, so
/// each member layout owns a possibly different field slot; test the tags in
/// solver order and merge the per-member reads.
fn emit_union_field_access(
    ir: &mut Ir,
    recv: InstId,
    accesses: Vec<(AdtId, u32)>,
    kind: AccessKind,
) -> Option<InstId> {
    let merge = ir.push_block("union_field_merge");
    let fallthrough = ir.push_block("union_field_fallback");
    let cases: Vec<BlockId> = accesses
        .iter()
        .enumerate()
        .map(|(i, _)| ir.push_block(&format!("union_field_{i}")))
        .collect();
    ir.current().jump(*cases.first()?);

    let mut branches = Vec::new();
    for (i, ((layout, slot), block)) in accesses.iter().zip(&cases).enumerate() {
        let next = cases.get(i + 1).copied().unwrap_or(fallthrough);
        ir.in_block(*block, |b| {
            let tag = b.is_instance(recv, *layout);
            b.jump_if_false(tag, next);
            let value = b.get_field(recv, *slot, AccessKind::Direct);
            let end = b.id();
            b.jump(merge);
            branches.push((end, value));
        });
    }

    ir.in_block(fallthrough, |b| {
        if kind == AccessKind::Option {
            let null = b.constant(Constant::Null);
            let end = b.id();
            b.jump(merge);
            branches.push((end, null));
        } else {
            b.panic();
        }
    });
    merge_branches(ir, merge, branches)
}

impl Emit for Access {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        match self {
            Access::Identity { right: _ } => {
                unreachable!("Access::Identity is never produced by the parser")
            }
            Access::Dot { left, right, kind } => {
                // associated-const access: solver resolved this to a Constant dec.
                // emit the receiver for side effects, then load the folded value.
                if let Some(dec) = ir.try_node_dec(id)
                    && let ResolvedDeclKind::Constant(_) = &ir.resolutions.decs[dec].kind
                {
                    let _ = left.lower(ir)?;
                    return Constant::emit_const_dec(ir, dec, id);
                }

                // A field of a const. The const's literal is known here, so emit the
                // one field's initializer: `WELL.rows` is `20`, and the `Lattice` around
                // it is never built. A const used whole is still built at each use: it
                // is a fresh value there, and the program may change it.
                if *kind == AccessKind::Direct
                    && !left.taints_chain()
                    && let ExprKind::Ident(field) = right.kind()
                {
                    // only a plain value is folded: a field that is a struct or a
                    // list is read from the stored const, so it is the same frozen
                    // value at every use
                    if let Some(part) = Constant::field_of(ir, left, &field.lexeme)
                        && Constant::is_plain(ir, &part)
                    {
                        return part.lower(ir);
                    }
                    // `MENU[i].row`: that field of every element is one stored list
                    if let ExprKind::Access(Access::Square {
                        left: list,
                        key,
                        kind: AccessKind::Direct,
                    }) = left.kind()
                        && !list.taints_chain()
                        && let Some(column) = Constant::column(ir, list, &field.lexeme)
                    {
                        let column = ir.current().constant(column);
                        let key = key.lower(ir)?;
                        return Some(ir.current().get_index(column, key, AccessKind::Direct));
                    }
                }

                // struct fields and tuple indices are positional and known at IR time, so
                // we go directly to a slotted GetField instead of synthesizing a const + GetIndex.
                let kind = if *kind == AccessKind::Option || left.taints_chain() {
                    AccessKind::Option
                } else {
                    AccessKind::Direct
                };
                let recv = left.id();
                let left = left.lower(ir)?;
                if let Some(accesses) = ir.resolutions.union_field_accesses.get(&id).cloned() {
                    return emit_union_field_access(ir, left, accesses, kind);
                }
                let slot = match right.kind() {
                    ExprKind::Literal(Literal::Int(i)) => u32::try_from(*i).unwrap(),
                    ExprKind::Ident(ident) => {
                        u32::try_from(ir.field_index(recv, &ident.lexeme)).unwrap()
                    }
                    _ => unreachable!(),
                };
                Some(ir.current().get_field(left, slot, kind))
            }
            Access::DoubleColon { .. } => {
                let dec = ir.node_dec(id);
                match &ir.resolutions.decs[dec].kind {
                    ResolvedDeclKind::Variant { layout, .. } => {
                        let layout = *layout;
                        Some(ir.current().new_instance(layout, vec![]))
                    }
                    ResolvedDeclKind::Item { .. } => {
                        let body = ir.item_body_for(dec);
                        Some(ir.current().ref_body(body))
                    }
                    ResolvedDeclKind::Constant(_) => Constant::emit_const_dec(ir, dec, id),
                    ResolvedDeclKind::Adt(_) => unreachable!(
                        "`::` resolved to an adt-dec directly -- should only be possible for variants"
                    ),
                    ResolvedDeclKind::Local | ResolvedDeclKind::Global => {
                        unreachable!("`::` never resolves to a local")
                    }
                    ResolvedDeclKind::Pact(_) | ResolvedDeclKind::TypeAlias => {
                        unreachable!("solver rejects a type-only name in value position")
                    }
                }
            }
            Access::Square { left, key, kind } => {
                // `s[i]` on a struct that declares `fn index(self, i)`: that method
                // r[impl lina.op.index]
                if let Some(&d) = ir.resolutions.op_decs.get(&id) {
                    let left = left.lower(ir)?;
                    let key = key.lower(ir)?;
                    return emit_op_call(ir, d, vec![left, key]);
                }
                // tainted plain accesses ride an upstream `?`, so they must null-check at runtime
                // just like an explicit `?[i]` -- else a mid-chain null faults instead of flowing
                // through. same effective-kind rule the solver types against.
                // r[impl lina.array.mask]
                // An empty key has no first lane to tell masks from gathers.
                let optional = *kind == AccessKind::Option || left.taints_chain();
                let mask = matches!(
                    ir.resolutions.node_ty(&key.id()),
                    Some(Ty::Array(inner, _)) if **inner == Ty::Bool
                );
                let kind = match (optional, mask) {
                    (false, false) => AccessKind::Direct,
                    (true, false) => AccessKind::Option,
                    (false, true) => AccessKind::Mask,
                    (true, true) => AccessKind::OptionalMask,
                };
                let left = left.lower(ir)?;
                let mut key = key.lower(ir)?;
                // `xs[0↑]`, `xs[0←]`: the index counts from the far edge
                // (r[impl lina.index.arrow])
                if ir.resolutions.index_from_end.contains(&id) {
                    let len = ir.current().len(left);
                    let one = ir.current().constant(Constant::Int(1));
                    let last = ir.current().bin(BinOp::Sub, len, one, OperandKind::Int);
                    key = ir.current().bin(BinOp::Sub, last, key, OperandKind::Int);
                }
                Some(ir.current().get_index(left, key, kind))
            }
        }
    }
}

fn allocates_array(expr: &Expr) -> bool {
    match expr.kind() {
        ExprKind::Literal(Literal::Array(_)) => true,
        ExprKind::For(f) => loop_collects(&f.body),
        ExprKind::Block(b) => b.yielded_expr.as_ref().is_some_and(allocates_array),
        ExprKind::If(i) => {
            allocates_array(&i.main_body) && i.else_expr.as_ref().is_some_and(allocates_array)
        }
        _ => false,
    }
}

// A producer can certify ownership only if every successful exit returns
// the allocation itself. An early return can hand a caller its own input.
fn fresh_result(body: &Expr) -> bool {
    let ExprKind::Block(block) = body.kind() else {
        return false;
    };
    if !block.yielded_expr.as_ref().is_some_and(allocates_array) {
        return false;
    }
    struct EarlyExit(bool);
    impl parse::Visitor for EarlyExit {
        fn expr(&mut self, e: &Expr) {
            self.0 |= matches!(e.kind(), ExprKind::Return(_) | ExprKind::Break(_));
        }
    }
    let mut exit = EarlyExit(false);
    parse::walk_expr(body, &mut exit);
    !exit.0
}

// r[impl lina.array.final-read]
// GC handles are Copy. Prove exclusive ownership at the allocation site:
// a fresh local flows straight into a lane operation and has no other reads or
// writes, including in the callback. Never move an outer allocation
// across a control-flow edge or into a delayed computation.
fn final_arrays(block: &Block, ir: &mut Ir) {
    if ir.test_bodies.contains(&ir.current_body) || ir.active_ensures.is_some() {
        return;
    }
    for (i, stmt) in block.body.iter().enumerate() {
        let StmtKind::Let(binding) = stmt.kind() else {
            continue;
        };
        let rhs_eff = ir
            .resolutions
            .rewrites
            .get(&binding.right.id())
            .unwrap_or(&binding.right);
        let (_, pipeline) = peel_stream_chain(ir, rhs_eff);
        let fresh = allocates_array(&binding.right)
            || (!pipeline.is_empty()
                && pipeline.iter().all(|s| matches!(s, StreamStageAst::Map(_))))
            || matches!(ir.resolutions.rewrites.get(&binding.right.id()).map(Expr::kind),
                Some(ExprKind::Call(c)) if c.left.as_ident().is_some_and(|n|
                    matches!(n.lexeme.as_str(), "__axis_into" | "__axis_collect" | "__broadcast_pair")))
            || matches!(binding.right.kind(), ExprKind::Call(c)
                if c.left.as_ident().is_some() && !ir.resolutions.rewrites.contains_key(&binding.right.id())
                && ir.try_node_dec(c.left.id()).is_some_and(|d| ir.fresh_results.contains(&d)));
        if !fresh
            || binding.else_branch.is_some()
            || !matches!(binding.left.kind(), PatKind::Ident(_))
        {
            continue;
        }
        let Some(dec) = ir.try_node_dec(binding.left.id()) else {
            continue;
        };
        // Search for the first reference by declaration, including references
        // in closures. A reference inside a branch or loop ends the proof.
        let j = block.body[i + 1..]
            .iter()
            .position(|s| dec_used_in_tail(ir, dec, std::slice::from_ref(s), None))
            .map_or(block.body.len(), |offset| i + 1 + offset);
        let next = match block.body.get(j).map(|s| s.kind()) {
            Some(StmtKind::Let(next)) if next.else_branch.is_none() => &next.right,
            None => match &block.yielded_expr {
                Some(v) => v,
                None => continue,
            },
            _ => continue,
        };
        if j < block.body.len()
            && dec_used_in_tail(ir, dec, &block.body[j + 1..], block.yielded_expr.as_ref())
        {
            continue;
        }
        if let Some(rewrite) = ir.resolutions.rewrites.get(&next.id())
            && let ExprKind::Call(c) = rewrite.kind()
            && c.left.as_ident().is_some_and(|n| n.lexeme == "__axis_into")
            && let [dst, flag, _, _] = c.arguments.as_slice()
            && ir.try_node_dec(dst.value.id()) == Some(dec)
        {
            // Count the original operands before expansion into length
            // checks and a closure. Never reuse a repeated operand.
            struct Count<'a>(&'a Ir, DecId, usize);
            impl parse::Visitor for Count<'_> {
                fn expr(&mut self, e: &Expr) {
                    if self.0.try_node_dec(e.id()) == Some(self.1) {
                        self.2 += 1
                    }
                }
            }
            let mut count = Count(ir, dec, 0);
            parse::walk_expr(next, &mut count);
            if count.2 == 1 {
                ir.final_arrays.insert(flag.value.id());
            }
            continue;
        }
        let next_eff = ir.resolutions.rewrites.get(&next.id()).unwrap_or(next);
        let (StreamSource::Array(source), stages) = peel_stream_chain(ir, next_eff) else {
            continue;
        };
        if stages.is_empty()
            || !stages.iter().all(|s| matches!(s, StreamStageAst::Map(_)))
            || source.as_ident().is_none()
            || ir.try_node_dec(source.id()) != Some(dec)
        {
            continue;
        }
        if stages
            .iter()
            .any(|s| matches!(s, StreamStageAst::Map(f) if dec_used_in_tail(ir, dec, &[], Some(f))))
        {
            continue;
        }
        ir.final_arrays.insert(source.id());
    }
}

impl Emit for Block {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        // plumbing (entry/continuation jumps, implicit-null yield) inherits the
        // enclosing Expr's Real loc set by `Lower for Expr` -- good enough for any
        // runtime fault attribution here, and Lower::lower / Ir::stmt restore precise
        // locs during recursion.
        let block_id = ir.push_block("block");
        ir.current().jump(block_id);
        ir.target(block_id);

        let is_region = ir.resolutions.region_blocks.contains(&id);
        if is_region {
            ir.current().enter_region();
            ir.current_body_mut().region_depth += 1;
        }

        // r[impl lina.generator.place]
        // `yield &self[i]` (`__yield_place`) can lend an accessor's `inout`
        // arm, and that arm's tail must run when the block ends after the
        // pull resumes. Without a scope the tail would never run.
        struct CleanupUse(bool);
        impl parse::Visitor for CleanupUse {
            fn expr(&mut self, e: &Expr) {
                if let ExprKind::Call(c) = e.kind()
                    && c.left.as_ident().is_some_and(|i| {
                        matches!(
                            i.lexeme.as_str(),
                            "__borrow_place"
                                | "__yield_place"
                                | "__cleanup_register"
                                | "__cleanup_promote"
                        )
                    })
                {
                    self.0 = true;
                }
            }
        }
        let mut needs = CleanupUse(false);
        parse::walk_stmts(&self.body, &mut needs);
        if let Some(value) = &self.yielded_expr {
            parse::walk_expr(value, &mut needs);
        }
        let scoped = needs.0 && ir.begin_cleanup_scope();
        final_arrays(self, ir);
        let result = (|| {
            for stmt in &self.body {
                ir.stmt(stmt)?;
            }
            match &self.yielded_expr {
                Some(expr) => expr.lower(ir),
                None => Some(ir.current().constant(Constant::Null)),
            }
        })();
        if scoped {
            let floor = ir.current_body().cleanup_scopes.len() - 1;
            if result.is_some() {
                ir.finish_cleanup_scopes(floor);
            }
            ir.current_body_mut().cleanup_scopes.pop();
        }
        if is_region {
            if result.is_some() {
                ir.current().exit_region();
            }
            ir.current_body_mut().region_depth -= 1;
        }
        let value = result?;

        let continuation = ir.push_block("continuation");
        ir.current().jump(continuation);
        ir.target(continuation);

        Some(value)
    }
}

impl Emit for Break {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let value = match self.value.as_ref() {
            Some(value) => value.lower(ir)?,
            None => ir.current().constant(Constant::Null),
        };

        let floor = ir.current_body().loop_stack.last().unwrap().cleanup_depth;
        let rfloor = ir.current_body().loop_stack.last().unwrap().region_depth;
        ir.finish_cleanup_scopes(floor);
        ir.exit_regions_to(rfloor);
        let block = ir.current_block_id();
        let this_loop = ir
            .loop_stack_mut()
            .last_mut()
            .expect("attempted to emit break outside of a loop");
        let exit = this_loop.exit;
        this_loop.breaks.push((block, value));

        ir.current().jump(exit);

        None
    }
}

impl Emit for Call {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        fn fill_call_args(
            ir: &mut Ir,
            fn_ty: &FnHeader,
            defaults: &[Option<parse::Literal>],
            arguments: &[parse::Argument],
            receiver: Option<InstId>,
        ) -> Option<Vec<InstId>> {
            let extra = (receiver.is_some() && !fn_ty.is_method) as usize;
            let total = fn_ty.parameters.len() + extra;
            let mut slots: Vec<Option<InstId>> = vec![None; total];
            let mut cursor = 0;
            if let Some(recv) = receiver {
                slots[0] = Some(recv);
                cursor = 1;
            }
            for arg in arguments {
                let slot = match &arg.name {
                    Some(name) => fn_ty
                        .parameters
                        .iter()
                        .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))
                        .map(|i| i + extra)
                        .expect("solver validated this named arg maps to a slot"),
                    None => {
                        let s = cursor;
                        cursor += 1;
                        s
                    }
                };
                slots[slot] = Some(arg.value.lower(ir)?);
            }
            Some(
                (0..total)
                    .map(|i| match slots[i] {
                        Some(inst) => inst,
                        None => {
                            // no literal default means this is a native's omitted trailing
                            // Option param (fog fn defaults always carry a literal) -- fill
                            // with null, which marshals to None
                            let lit = defaults
                                .get(i)
                                .cloned()
                                .flatten()
                                .unwrap_or(parse::Literal::Null);
                            let constant = Constant::from_literal(ir, lit);
                            ir.current().constant(constant)
                        }
                    })
                    .collect(),
            )
        }

        fn dec_defaults(ir: &Ir, dec: Option<DecId>) -> Vec<Option<parse::Literal>> {
            dec.and_then(|d| match &ir.resolutions.decs[d].kind {
                ResolvedDeclKind::Item { defaults, .. } => Some(defaults.clone()),
                _ => None,
            })
            .unwrap_or_default()
        }

        fn emit_intrinsic(
            ir: &mut Ir,
            intrinsic: api::Intrinsic,
            nid: NativeId,
            args: &[InstId],
            call: &Call,
            call_id: NodeId,
        ) -> InstId {
            match intrinsic {
                api::Intrinsic::Len => ir.current().len(args[0]),
                api::Intrinsic::In => ir.current().check_in(args[1], args[0], true),
                api::Intrinsic::Push => {
                    ir.current().push(args[0], args[1]);
                    ir.current().constant(Constant::Null)
                }
                api::Intrinsic::ToFloat => ir.current().to_float(args[0]),
                api::Intrinsic::ToInt => ir.current().to_int(args[0]),
                api::Intrinsic::Sqrt => ir.current().sqrt(args[0]),
                api::Intrinsic::File => {
                    let name = ir
                        .resolutions
                        .sources
                        .get(&call.left.location().file_id)
                        .unwrap()
                        .name()
                        .to_string();
                    let path = std::fs::canonicalize(&name)
                        .map_or(name, |path| shared::plain_path(&path));
                    let path = ir.intern_str(&path);
                    ir.current().constant(Constant::Str(path))
                }
                api::Intrinsic::Here => {
                    let name = ir
                        .resolutions
                        .sources
                        .get(&call.left.location().file_id)
                        .unwrap()
                        .name()
                        .to_string();
                    let dir = std::fs::canonicalize(&name).ok().map(|canon| {
                        if canon.is_dir() {
                            canon
                        } else {
                            canon
                                .parent()
                                .map(std::path::Path::to_path_buf)
                                .unwrap_or(canon)
                        }
                    });
                    if let Some(dir) = dir
                        && let Some(Ty::Adt(adt, _) | Ty::Identity(adt, _)) =
                            ir.resolutions.node_ty(&call_id).cloned()
                    {
                        let dir_str = ir.intern_str(&shared::plain_path(&dir));
                        let inst = ir.current().constant(Constant::Str(dir_str));
                        ir.current().new_instance(adt, vec![inst])
                    } else {
                        ir.current().call_native(nid, vec![])
                    }
                }
                api::Intrinsic::CliParse(_)
                | api::Intrinsic::CliArgs
                | api::Intrinsic::CliDescribe => {
                    crate::ir::cli_shape::emit(ir, intrinsic, nid, args, call, call_id)
                }
                api::Intrinsic::JsonDecode => {
                    // r[impl lina.std.json]
                    let want = match ir.resolutions.node_ty(&call_id).cloned() {
                        Some(Ty::Result(inner)) => *inner,
                        Some(t) => t,
                        None => Ty::Any,
                    };
                    let shape = crate::ir::json_shape::shape_of(&ir.resolutions, &want);
                    let shape = ir.intern_str(&shape);
                    let shape = ir.current().constant(Constant::Str(shape));
                    let mut args = args.to_vec();
                    args.truncate(1);
                    args.push(shape);
                    ir.current().call_native(nid, args)
                }
                // the higher-order array methods can't be `#[native]` bodies (a native runs
                // synchronously and can't call back into the VM), so the intrinsic lowers the
                // call to a generated loop that `Call`s the closure per element. args is
                // [receiver, ..declared params]: map/filter/find/any/all take `f` at [1],
                // fold takes `init, f` at [1], [2].
                api::Intrinsic::Map => {
                    let out = ir.current().new_array();
                    let exit = emit_array_walk(ir, args[0], |ir, elem, _i, _latch| {
                        let mapped = ir.current().call(args[1], vec![elem]);
                        ir.current().push(out, mapped);
                    });
                    ir.target(exit);
                    out
                }
                api::Intrinsic::Filter => {
                    let out = ir.current().new_array();
                    let exit = emit_array_walk(ir, args[0], |ir, elem, _i, latch| {
                        let keep = ir.current().call(args[1], vec![elem]);
                        ir.current().jump_if_false(keep, latch);
                        ir.current().push(out, elem);
                    });
                    ir.target(exit);
                    out
                }
                api::Intrinsic::Fold => {
                    let acc = ir.synthetic_local("$fold_acc");
                    ir.current().set_local(acc, args[1]);
                    let exit = emit_array_walk(ir, args[0], |ir, elem, _i, _latch| {
                        let cur = ir.current().get_local(acc);
                        let next = ir.current().call(args[2], vec![cur, elem]);
                        ir.current().set_local(acc, next);
                    });
                    ir.target(exit);
                    ir.current().get_local(acc)
                }
                api::Intrinsic::Find => {
                    let merge = ir.push_block("find_merge");
                    let mut branches = Vec::new();
                    let exit = emit_array_walk(ir, args[0], |ir, elem, _i, latch| {
                        let hit = ir.current().call(args[1], vec![elem]);
                        ir.current().jump_if_false(hit, latch);
                        let end = ir.current_block_id();
                        ir.current().jump(merge);
                        branches.push((end, elem));
                    });
                    ir.target(exit);
                    let null = ir.current().constant(Constant::Null);
                    let end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((end, null));
                    merge_branches(ir, merge, branches)
                        .expect("find always emits hit and exhausted edges")
                }
                api::Intrinsic::Any => {
                    let merge = ir.push_block("any_merge");
                    let mut branches = Vec::new();
                    let exit = emit_array_walk(ir, args[0], |ir, elem, _i, latch| {
                        let hit = ir.current().call(args[1], vec![elem]);
                        ir.current().jump_if_false(hit, latch);
                        let yes = ir.current().constant(true);
                        let end = ir.current_block_id();
                        ir.current().jump(merge);
                        branches.push((end, yes));
                    });
                    ir.target(exit);
                    let no = ir.current().constant(false);
                    let end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((end, no));
                    merge_branches(ir, merge, branches)
                        .expect("any always emits hit and exhausted edges")
                }
                api::Intrinsic::All => {
                    let miss = ir.push_block("all_miss");
                    let merge = ir.push_block("all_merge");
                    let mut branches = Vec::new();
                    let exit = emit_array_walk(ir, args[0], |ir, elem, _i, _latch| {
                        let ok = ir.current().call(args[1], vec![elem]);
                        ir.current().jump_if_false(ok, miss);
                    });
                    ir.target(miss);
                    let no = ir.current().constant(false);
                    let end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((end, no));
                    ir.target(exit);
                    let yes = ir.current().constant(true);
                    let end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((end, yes));
                    merge_branches(ir, merge, branches)
                        .expect("all always emits miss and exhausted edges")
                }
                api::Intrinsic::FlatMap => {
                    let out = ir.current().new_array();
                    let exit = emit_array_walk(ir, args[0], |ir, elem, _i, _latch| {
                        let inner = ir.current().call(args[1], vec![elem]);
                        let inner_exit = emit_array_walk(ir, inner, |ir, ielem, _ii, _ilatch| {
                            ir.current().push(out, ielem);
                        });
                        ir.target(inner_exit);
                    });
                    ir.target(exit);
                    out
                }
                api::Intrinsic::MapI => {
                    let out = ir.current().new_array();
                    let exit = emit_array_walk(ir, args[0], |ir, elem, i, _latch| {
                        let mapped = ir.current().call(args[1], vec![i, elem]);
                        ir.current().push(out, mapped);
                    });
                    ir.target(exit);
                    out
                }
                api::Intrinsic::FoldI => {
                    let acc = ir.synthetic_local("$fold_acc");
                    ir.current().set_local(acc, args[1]);
                    let exit = emit_array_walk(ir, args[0], |ir, elem, i, _latch| {
                        let cur = ir.current().get_local(acc);
                        let next = ir.current().call(args[2], vec![i, cur, elem]);
                        ir.current().set_local(acc, next);
                    });
                    ir.target(exit);
                    ir.current().get_local(acc)
                }
                // `under(t, f, x)` — transform `x` forward through `t`, apply `f`,
                // then map back through `t`'s inverse/update. `t`'s slot 0 tag picks
                // the convention: iso (`from(f(to(x)))`) or lens
                // (`undo(ctx, f(focus))` where `do(x)` returned `(focus, ctx)`).
                // The curried `under(t, f)` synthesizes `|x| under(t, f, x)`.
                api::Intrinsic::Under => {
                    let t = args[0];
                    let f = args[1];
                    if call.arguments.len() == 3 {
                        emit_under_apply(ir, t, f, args[2])
                    } else {
                        let bid = ir.bodies.push(crate::ir::Body::new());
                        ir.in_body(bid, |ir| {
                            let x = ir.synthetic_local("$under_x");
                            let t_cap = ir.synthetic_local("$under_t");
                            let f_cap = ir.synthetic_local("$under_f");
                            ir.current_body_mut().params = vec![x];
                            ir.current_body_mut().captures = vec![t_cap, f_cap];
                            let x = ir.current().get_local(x);
                            let t = ir.current().get_local(t_cap);
                            let f = ir.current().get_local(f_cap);
                            let r = emit_under_apply(ir, t, f, x);
                            ir.current().ret(r);
                        });
                        ir.current().make_closure(bid, vec![t, f])
                    }
                }
                // `at(i)` — the index lens: synthesize `do: |src| (src[i], src)` and
                // `undo: |ctx, focus| shallow_copy(ctx) with [i] = focus`, then build
                // the `Iso` instance directly. Fields are [kind=1, do, undo] — see
                // `std_lib::iso`'s layout doc.
                api::Intrinsic::At => {
                    let iso_adt = match ir.resolutions.node_ty(&call_id) {
                        Some(Ty::Adt(id, _)) => *id,
                        other => panic!("`at`'s return type isn't an `Iso`: {other:?}"),
                    };
                    let idx = args[0];

                    let do_bid = ir.bodies.push(crate::ir::Body::new());
                    ir.in_body(do_bid, |ir| {
                        let src = ir.synthetic_local("$at_src");
                        let i = ir.synthetic_local("$at_i");
                        ir.current_body_mut().params = vec![src];
                        ir.current_body_mut().captures = vec![i];
                        let src = ir.current().get_local(src);
                        let i = ir.current().get_local(i);
                        let focus = ir.current().get_index(src, i, AccessKind::Direct);
                        let pair = ir.current().new_array();
                        ir.current().push(pair, focus);
                        ir.current().push(pair, src);
                        ir.current().ret(pair);
                    });
                    let do_clo = ir.current().make_closure(do_bid, vec![idx]);

                    // undo: |ctx, focus| -- copy ctx element-wise (shallow: a lens
                    // rebuilds the container, it doesn't deep-copy the world), then
                    // `out[i] = focus`.
                    let undo_bid = ir.bodies.push(crate::ir::Body::new());
                    ir.in_body(undo_bid, |ir| {
                        let ctx = ir.synthetic_local("$at_ctx");
                        let focus = ir.synthetic_local("$at_focus");
                        let i = ir.synthetic_local("$at_i");
                        ir.current_body_mut().params = vec![ctx, focus];
                        ir.current_body_mut().captures = vec![i];
                        let ctx = ir.current().get_local(ctx);
                        let focus = ir.current().get_local(focus);
                        let i = ir.current().get_local(i);
                        let out = ir.current().new_array();
                        let exit = emit_array_walk(ir, ctx, |ir, elem, _i, _latch| {
                            ir.current().push(out, elem);
                        });
                        ir.target(exit);
                        ir.current().set_index(out, i, focus);
                        ir.current().ret(out);
                    });
                    let undo_clo = ir.current().make_closure(undo_bid, vec![idx]);

                    let kind = ir.current().constant(1);
                    ir.current()
                        .new_instance(iso_adt, vec![kind, do_clo, undo_clo])
                }
                // `sim::seeds(n, prop)` — property-check loop: `prop(i)` for i in
                // 0..n. First `false` raises "sim seed i failed"; a Raised out of
                // `prop` itself re-raises unchanged so run errors keep their own
                // message.
                api::Intrinsic::SimSeeds => {
                    let n = args[0];
                    let prop = args[1];

                    let header = ir.push_block("seeds_header");
                    let pass = ir.push_block("seeds_pass");
                    let latch = ir.push_block("seeds_latch");
                    let prop_err = ir.push_block("seeds_prop_err");
                    let fail = ir.push_block("seeds_fail");
                    let done = ir.push_block("seeds_done");

                    let idx = ir.synthetic_local("$seed_idx");
                    let zero = ir.current().constant(0);
                    ir.current().set_local(idx, zero);
                    let entered = ir.current().bin(BinOp::LessThan, zero, n, OperandKind::Int);
                    ir.current().jump_if_false(entered, done);
                    ir.current().jump(header);

                    ir.target(header);
                    let i = ir.current().get_local(idx);
                    let r = ir.current().call(prop, vec![i]);
                    let raised = ir.current().is_raised(r);
                    ir.current().jump_if_false(raised, pass);
                    ir.current().jump(prop_err);

                    ir.target(pass);
                    ir.current().jump_if_false(r, fail);
                    ir.current().jump(latch);

                    ir.target(latch);
                    let i = ir.current().get_local(idx);
                    ir.current().for_next(i, n, header);
                    ir.current().jump(done);

                    ir.target(prop_err);
                    let err = ir.current().unwrap_raised(r);
                    ir.current().raise(err);
                    ir.current().jump(done);

                    ir.target(fail);
                    let i = ir.current().get_local(idx);
                    let pre = ir.intern_str("sim seed ");
                    let post = ir.intern_str(" failed");
                    let msg = ir.current().format(vec![
                        FormatPart::Literal(pre),
                        FormatPart::Value(i),
                        FormatPart::Literal(post),
                    ]);
                    ir.current().raise(msg);
                    ir.current().jump(done);

                    ir.target(done);
                    ir.current().constant(Constant::Bool(true))
                }
            }
        }

        // pact-typed receiver dispatch: a runtime IsInstance chain over implementors of the bound,
        // each arm CallDirect-ing that adt's body for the method. one implementor => skip the test.
        fn emit_pact_dispatch(
            ir: &mut Ir,
            fn_ty: &FnHeader,
            receiver: &Expr,
            arguments: &[parse::Argument],
            pids: &[PactId],
            method: &str,
        ) -> Option<InstId> {
            let recv = receiver.lower(ir)?;
            // lower args once -- fill_call_args evaluates them, so per-arm calls re-run side
            // effects.
            let args = fill_call_args(ir, fn_ty, &[], arguments, fn_ty.is_method.then_some(recv))?;

            dispatch_pact_method(ir, recv, args, pids, method)
        }

        fn emit_union_inherent_dispatch(
            ir: &mut Ir,
            fn_ty: &FnHeader,
            receiver: &Expr,
            arguments: &[parse::Argument],
            cases: Vec<(AdtId, DecId)>,
        ) -> Option<InstId> {
            let recv = receiver.lower(ir)?;
            let args = fill_call_args(ir, fn_ty, &[], arguments, fn_ty.is_method.then_some(recv))?;
            dispatch_union_inherent_method(ir, recv, args, cases)
        }

        // `S::default()` — the implicit memberwise-default constructor:
        // no callee, no args, just a `NewInstance` of defaults.
        if ir.resolutions.default_ctors.contains_key(&id) {
            return default_instance(ir, id);
        }

        let callee_ty = ir.resolutions.node_ty(&self.left.id());
        if let Some(Ty::Adt(adt, _) | Ty::Identity(adt, _)) = callee_ty {
            let adt = *adt;
            let mut args = Vec::with_capacity(self.arguments.len());
            for arg in &self.arguments {
                args.push(arg.value.lower(ir)?);
            }
            // a named-field struct: the arguments ran in source order, the
            // instance takes them in field order (r[impl lina.struct.positional])
            if let Some(slots) = ir.resolutions.ctor_slots.get(&id).cloned() {
                let mut fields = vec![None; slots.len()];
                for (arg, slot) in args.into_iter().zip(slots) {
                    fields[slot] = Some(arg);
                }
                args = fields.into_iter().collect::<Option<Vec<_>>>()?;
            }
            return Some(ir.current().new_instance(adt, args));
        }
        // tuple-struct ctor used as a value (`let make = Wrap; make(1)`): the callee's `Ty::Fn`
        // carries `is_ctor` from `Ident::solve`. lower to `NewInstance` directly -- the body
        // it'd otherwise dispatch through doesn't exist.
        if let Some(Ty::Fn(header)) = callee_ty
            && header.is_ctor
            && let Ty::Adt(adt, _) | Ty::Identity(adt, _) = header.return_ty.as_ref()
        {
            let adt = *adt;
            let mut args = Vec::with_capacity(self.arguments.len());
            for arg in &self.arguments {
                debug_assert!(
                    arg.name.is_none(),
                    "solver rejects named args on tuple-ctor Fn value"
                );
                args.push(arg.value.lower(ir)?);
            }
            return Some(ir.current().new_instance(adt, args));
        }

        let fn_ty = match callee_ty {
            Some(Ty::Fn(h)) => h.clone(),
            _ => unreachable!("solver typed callee as something other than Adt or Fn"),
        };

        if let ExprKind::Access(Access::Dot {
            left,
            right,
            kind: access_kind,
        }) = self.left.kind()
        {
            // an inherent method every union member answers at one signature
            // dispatches to that member's own impl by runtime tag.
            if let Some(cases) = ir.resolutions.union_inherent_calls.get(&id).cloned() {
                return emit_union_inherent_dispatch(ir, &fn_ty, left, &self.arguments, cases);
            }

            // a union receiver whose members share one pact method likewise
            // has no single concrete callee. r[impl lina.union.method] dispatch over the shared pact at
            // runtime; the union type has already bounded the receiver.
            if let Some(dispatch) = ir.resolutions.union_method_calls.get(&id).cloned() {
                return emit_pact_dispatch(
                    ir,
                    &fn_ty,
                    left,
                    &self.arguments,
                    &dispatch.pids,
                    &dispatch.method,
                );
            }

            // pact-typed receiver (`g: Greet`): no single concrete callee, so dispatch at runtime
            // over every implementor of the bound. a grafted default lands in each impl's table,
            // so default methods dispatch here for free.
            // `self` inside a default body counts too: one implementer, decided at runtime
            // a bounded type param (`x: T` under `<T: Draw>`) dispatches the same way:
            // its bounds are the pacts to search r[impl lina.generic.bound]
            let pact_pids = ir.resolutions.node_ty(&left.id()).and_then(|ty| match ty {
                Ty::Param(pid) => ir.resolutions.param_bounds.get(pid).cloned(),
                Ty::App(head, _) => match head.as_ref() {
                    Ty::Param(pid) => ir.resolutions.param_bounds.get(pid).cloned(),
                    other => other.as_pacts(),
                },
                other => other.as_pacts(),
            });
            if let Some(pids) = pact_pids {
                let ident = right.as_ident().expect("method name is an ident");
                // the solver noted the member it chose — an overload's key
                // (`mul#1`) differs from the name written r[impl lina.pact.overload]
                let method = ir
                    .resolutions
                    .node_decs
                    .get(&ident.id)
                    .map(|d| ir.resolutions.decs[*d].name.clone())
                    .unwrap_or_else(|| ident.lexeme.clone());
                return emit_pact_dispatch(ir, &fn_ty, left, &self.arguments, &pids, &method);
            }

            let access_id = self.left.id();
            if let Some(&dec) = ir.resolutions.node_decs.get(&access_id)
                && let ResolvedDeclKind::Item {
                    native, takes_self, ..
                } = ir.resolutions.decs[dec].kind
            {
                let native_id = native;
                let body = (native_id.is_none()).then(|| ir.item_body_for(dec));
                let defaults = dec_defaults(ir, Some(dec));

                if *access_kind != AccessKind::Option
                    && !left.taints_chain()
                    && ir.resolutions.self_place_mints.get(&id).is_none()
                    && let Some(consumer) =
                        native_id.and_then(|nid| ir.intrinsics.get(&nid).copied())
                    && let Some(fused) = try_emit_fused_pipeline(
                        ir,
                        consumer,
                        left,
                        &fn_ty,
                        &defaults,
                        &self.arguments,
                    )
                {
                    return fused;
                }

                // `inout self` lends the receiver's slot: arg-0 is the place
                // descriptor minted at solve, not the receiver's value.
                // r[impl lina.inout.self]
                let receiver = match ir.resolutions.self_place_mints.get(&id).cloned() {
                    Some(marker) => marker.lower(ir)?,
                    None => left.lower(ir)?,
                };

                let do_call = |ir: &mut Ir, receiver: InstId| -> Option<InstId> {
                    let receiver = takes_self.then_some(receiver);
                    let mut args =
                        fill_call_args(ir, &fn_ty, &defaults, &self.arguments, receiver)?;
                    super::ecs_shape::attach(ir, dec, self, &mut args);
                    Some(match (native_id, body) {
                        (Some(nid), _) => match ir.intrinsics.get(&nid) {
                            Some(&i) => emit_intrinsic(ir, i, nid, &args, self, id),
                            None => ir.current().call_native(nid, args),
                        },
                        (None, Some(body)) => ir.current().call_direct(body, args),
                        _ => unreachable!(),
                    })
                };

                // for `obj?.method(...)`: emit a runtime null-check on the receiver. if null,
                // the call's result is null without invoking the method (matches the solver's
                // Option-wrapped return type). if non-null, do the call. otherwise lower as-is.
                // a tainted receiver (an upstream `?` in the chain) null-checks the same way.
                if *access_kind == AccessKind::Option || left.taints_chain() {
                    let null_lit = ir.current().constant(Constant::Null);
                    let is_null =
                        ir.current()
                            .bin(BinOp::Identity, receiver, null_lit, OperandKind::Generic);
                    let call_block = ir.push_block("opt_call");
                    let null_block = ir.push_block("opt_call_null");
                    let merge = ir.push_block("opt_call_merge");

                    ir.in_current(|block| {
                        block.jump_if_false(is_null, call_block);
                        block.jump(null_block);
                    });

                    ir.target(null_block);
                    let null_value = ir.current().constant(Constant::Null);
                    let null_end = ir.current_block_id();
                    ir.current().jump(merge);

                    ir.target(call_block);
                    let call_value = do_call(ir, receiver)?;
                    let call_end = ir.current_block_id();
                    ir.current().jump(merge);

                    return merge_branches(
                        ir,
                        merge,
                        vec![(null_end, null_value), (call_end, call_value)],
                    );
                }

                return do_call(ir, receiver);
            }
        }

        enum StaticCallee {
            Body(BodyId),
            Native(NativeId),
        }
        let (static_callee, callee_dec) = match self.left.kind() {
            ExprKind::Ident(_) | ExprKind::Access(Access::DoubleColon { .. }) => {
                let dec = ir.node_dec(self.left.id());
                match &ir.resolutions.decs[dec].kind {
                    ResolvedDeclKind::Item {
                        native: Some(id), ..
                    } => (Some(StaticCallee::Native(*id)), Some(dec)),
                    ResolvedDeclKind::Item { native: None, .. } => {
                        (Some(StaticCallee::Body(ir.item_body_for(dec))), Some(dec))
                    }
                    _ => (None, None),
                }
            }
            _ => (None, None),
        };

        if let Some(StaticCallee::Body(_)) = static_callee
            && let Some(dec) = callee_dec
            && let Some(fused) = try_emit_fused_rec_combinator(ir, id, dec, &fn_ty, &self.arguments)
        {
            return fused;
        }

        // Lower lifted pure scalar broadcast (`__broadcast_pair`) and fused `lane_tree`
        // (`__axis_collect` / `__axis_into`) calls into a single typed `BulkEval` op.
        if let Some(StaticCallee::Body(_)) = static_callee
            && let Some(dec) = callee_dec
            && {
                let fid = ir.resolutions.decs[dec].location.file_id;
                fid == shared::PRELUDE_FILE
                    || ir
                        .resolutions
                        .sources
                        .get(&fid)
                        .is_some_and(|s| s.name().starts_with("<std"))
            }
            && self.arguments.iter().all(|a| a.name.is_none())
        {
            match (
                ir.resolutions.decs[dec].name.as_str(),
                self.arguments.as_slice(),
            ) {
                ("__broadcast_pair", [a, b, f]) => {
                    if let Some(bulk) = super::bulk::try_lower_bulk_broadcast(
                        ir, id, &a.value, &b.value, &f.value,
                    ) {
                        return Some(bulk);
                    }
                }
                ("__axis_collect", [size_e, cl_e]) => {
                    if let Some(bulk) =
                        super::bulk::try_lower_bulk_axis(ir, id, None, &size_e.value, &cl_e.value)
                    {
                        return Some(bulk);
                    }
                }
                ("__axis_into", [dst_e, flag_e, size_e, cl_e]) => {
                    let reuse = ir.final_arrays.contains(&flag_e.value.id());
                    if let Some(bulk) = super::bulk::try_lower_bulk_axis(
                        ir,
                        id,
                        Some((&dst_e.value, reuse)),
                        &size_e.value,
                        &cl_e.value,
                    ) {
                        return Some(bulk);
                    }
                }
                _ => {}
            }
        }

        let defaults = dec_defaults(ir, callee_dec);
        let mut args = fill_call_args(ir, &fn_ty, &defaults, &self.arguments, None)?;
        if let Some(dec) = callee_dec {
            super::ecs_shape::attach(ir, dec, self, &mut args);
        }

        // a `multi fn` call: first-match dispatch over its `method` arms,
        // the generic's own body as the final fallback. r[impl lina.multi]
        if let Some(&gdec) = ir.resolutions.multi_calls.get(&id) {
            return dispatch_multi(ir, gdec, args);
        }

        Some(match static_callee {
            Some(StaticCallee::Body(body)) => ir.current().call_direct(body, args),
            Some(StaticCallee::Native(nid)) => match ir.intrinsics.get(&nid) {
                Some(&i) => emit_intrinsic(ir, i, nid, &args, self, id),
                None => ir.current().call_native(nid, args),
            },
            None => {
                let callee = self.left.lower(ir)?;
                ir.current().call(callee, args)
            }
        })
    }
}

impl Emit for Closure {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        // each closure expr emits exactly once, so take ownership rather than cloning
        let captured_decs: Vec<DecId> = ir
            .resolutions
            .closure_captures
            .swap_remove(&id)
            .unwrap_or_default();

        // read captures from the outer body's locals first -- `in_body` swaps context away from it.
        // A local in a capture cell passes the cell itself, so the closure and the body (and
        // every other closure made here) hold one cell. r[impl lina.closure.capture-shared]
        let capture_insts: Vec<InstId> = captured_decs
            .iter()
            .map(|&dec| {
                let local = ir.local_for(dec);
                ir.current().get_local(local)
            })
            .collect();

        let bid = ir.bodies.push(crate::ir::Body::new());
        ir.closure_bodies.insert(bid, id);

        ir.in_body(bid, |ir| {
            let capture_locals: Vec<_> = captured_decs.iter().map(|&d| ir.local_for(d)).collect();
            ir.current_body_mut().captures = capture_locals;
            ir.lower_fn_body(&self.parameters, &[], &self.body);
        });

        Some(ir.current().make_closure(bid, capture_insts))
    }
}

impl Emit for Coalescence {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        // `??` short-circuits: the rhs only evaluates when the lhs is null. a non-null
        // option's runtime value IS its inner value, so the keep branch passes the lhs
        // straight through.
        let rhs_block = ir.push_block("rhs");
        let keep_block = ir.push_block("keep");
        let merge_block = ir.push_block("merge");

        let lhs = self.left.lower(ir)?;
        ir.in_current(|block| {
            block.jump_if_null(lhs, rhs_block);
            block.jump(keep_block);
        });

        let rhs_branch = ir.in_block(rhs_block, |block| {
            let value = block.emit_expr(&self.right)?;
            let end = block.id();
            block.jump(merge_block);
            Some((end, value))
        });

        let keep_branch = ir.in_block(keep_block, |block| {
            let end = block.id();
            block.jump(merge_block);
            Some((end, lhs))
        });

        let branches: Vec<_> = [rhs_branch, keep_branch].into_iter().flatten().collect();
        merge_branches(ir, merge_block, branches)
    }
}

impl Emit for Collect {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let value = self.value.lower(ir)?;
        let floor = ir.current_body().loop_stack.last().unwrap().cleanup_depth;
        let rfloor = ir.current_body().loop_stack.last().unwrap().region_depth;
        ir.finish_cleanup_scopes(floor);
        ir.exit_regions_to(rfloor);
        let block = ir.current_block_id();
        let this_loop = ir
            .loop_stack_mut()
            .last_mut()
            .expect("attempted to emit collect outside of a loop");
        let continuation = this_loop.continuation;
        let collection = this_loop
            .collection
            .expect("attempted to emit collect in a non-collecting loop");
        this_loop.collects.push(block);

        ir.in_current(|block| {
            block.push(collection, value);
            block.jump(continuation);
        });

        None
    }
}

impl Emit for Continue {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let floor = ir.current_body().loop_stack.last().unwrap().cleanup_depth;
        let rfloor = ir.current_body().loop_stack.last().unwrap().region_depth;
        ir.finish_cleanup_scopes(floor);
        ir.exit_regions_to(rfloor);
        let block = ir.current_block_id();
        let this_loop = ir
            .loop_stack_mut()
            .last_mut()
            .expect("attempted to emit continue outside of a loop");
        let continuation = this_loop.continuation;
        this_loop.continues.push(block);

        ir.current().jump(continuation);

        None
    }
}

impl Emit for Equality {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        emit_bin_op(ir, id, &self.left, self.op, &self.right)
    }
}

impl Emit for Evaluation {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let out = emit_bin_op(ir, id, &self.left, self.op, &self.right)?;
        // a `dec` product of page units that don't compose to the result's:
        // the correction, as a `dec` (r[impl lina.dec.units])
        match ir
            .resolutions
            .dec_scales
            .get(&id)
            .and_then(|k| shared::dec::Dec::from_f64(*k).ok())
        {
            Some(k) => {
                let k = ir.current().constant(Constant::Dec(k.to_bits()));
                Some(ir.current().bin(BinOp::Mult, out, k, OperandKind::Generic))
            }
            None => Some(out),
        }
    }
}

// r[impl lina.cli.run-jsonl]
// Keep the ordinary Format instruction and any Show calls. Their original
// operands are already SSA values, so reusing them costs no second evaluation.
fn structured_call(expr: &Expr, ir: &mut Ir) -> Option<Option<InstId>> {
    let native = ir.structured_output.as_ref()?.0;
    let ExprKind::Call(call) = expr.kind() else {
        return None;
    };
    let [arg] = call.arguments.as_slice() else {
        return None;
    };
    let warn = match call.left.as_ident()?.lexeme.as_str() {
        "print" => false,
        "warn" => true,
        _ => return None,
    };
    let dec = ir.try_node_dec(call.left.id())?;
    if !matches!(
        &ir.resolutions.decs[dec].kind,
        ResolvedDeclKind::Item {
            native: Some(_),
            ..
        }
    ) {
        return None;
    }
    let mut inner = &arg.value;
    while let ExprKind::Grouping(g) = inner.kind() {
        inner = &g.inner;
    }
    let mut template = String::new();
    let mut holes = Vec::new();
    let rendered = if let ExprKind::FString(f) = inner.kind() {
        for part in &f.parts {
            match part {
                FStringPart::Literal(s) => {
                    template.push_str(&s.replace('{', "{{").replace('}', "}}"))
                }
                FStringPart::Expr(e) => {
                    let loc = e.location();
                    let src = ir
                        .structured_output
                        .as_ref()?
                        .1
                        .get(&loc.file_id)?
                        .get(loc.span.start..loc.span.end)?
                        .trim();
                    template.push('{');
                    template.push_str(src);
                    template.push('}');
                    holes.push((e.id(), src.to_owned()));
                }
            }
        }
        arg.value.clone()
    } else {
        // print(x) rewritten to print(x.show()) keeps x as its typed value.
        let rewritten = ir.resolutions.rewrites.get(&expr.id())?;
        let ExprKind::Call(shown) = rewritten.kind() else {
            return None;
        };
        holes.push((arg.value.id(), String::new()));
        shown.arguments.first()?.value.clone()
    };
    Some(ir.with_loc(expr.location(), |ir| {
        for (id, _) in &holes {
            ir.capture_values.insert(*id, None);
        }
        let text = rendered.lower(ir);
        let values: Vec<_> = holes
            .iter()
            .map(|(id, _)| ir.capture_values.remove(id).flatten())
            .collect();
        let text = text?;
        let names = ir.current().new_array();
        let args = ir.current().new_array();
        for ((_, name), value) in holes.iter().zip(values) {
            if !name.is_empty() {
                let s = ir.intern_str(name);
                let s = ir.current().constant(Constant::Str(s));
                ir.current().push(names, s);
            }
            let value = value.unwrap_or(text);
            ir.current().push(args, value);
        }
        let pattern = ir.intern_str(&template);
        let pattern = ir.current().constant(Constant::Str(pattern));
        let warning = ir.current().constant(Constant::Bool(warn));
        Some(
            ir.current()
                .call_native(native, vec![text, pattern, names, args, warning]),
        )
    }))
}

impl Lower for Expr {
    fn lower(&self, ir: &mut Ir) -> Option<InstId> {
        if ir.structured_output.is_none() {
            return self.lower_regular(ir);
        }
        let value = structured_call(self, ir).unwrap_or_else(|| self.lower_regular(ir))?;
        if let Some(slot) = ir.capture_values.get_mut(&self.id()) {
            *slot = Some(value);
        }
        Some(value)
    }

    fn lower_regular(&self, ir: &mut Ir) -> Option<InstId> {
        let id = self.id();
        if let Some(rewritten) = ir.resolutions.rewrites.get(&id).cloned() {
            return rewritten.lower(ir);
        }
        if matches!(self.kind(), ExprKind::Literal(Literal::False)) && ir.final_arrays.contains(&id)
        {
            return Some(ir.current().constant(Constant::Bool(true)));
        }
        let out = ir.with_loc(self.location(), |ir| match self.kind() {
            ExprKind::Poison(poison) => poison.escaped(),
            ExprKind::Absolve(absolve) => absolve.emit(id, ir),
            ExprKind::Catch(catch) => catch.emit(id, ir),
            ExprKind::Propagate(propagate) => propagate.emit(id, ir),
            ExprKind::Access(access) => access.emit(id, ir),
            ExprKind::Block(block) => block.emit(id, ir),
            ExprKind::Break(b) => b.emit(id, ir),
            ExprKind::Call(call) => {
                // `f(&g[i])` lends the place for the call only: the borrow's
                // pending cleanup drains when the callee returns, ahead of the
                // block scope a `let p = &g[i]` alias would keep.
                // r[impl lina.inout.param]
                let scoped = ir.resolutions.inout_calls.contains(&id) && ir.begin_cleanup_scope();
                let out = call.emit(id, ir);
                if scoped {
                    let floor = ir.current_body().cleanup_scopes.len() - 1;
                    if out.is_some() {
                        ir.finish_cleanup_scopes(floor);
                    }
                    ir.current_body_mut().cleanup_scopes.pop();
                }
                // a `&binding` arg loans a one-slot cell: the callee's writes
                // land in the cell, so the loan stores `cell[0]` back into
                // the binding when the call returns. r[impl lina.inout.binding]
                if let Some(writebacks) = ir.resolutions.inout_writebacks.get(&id) {
                    for &(root, cell) in writebacks.clone().iter() {
                        let array = ir.read_binding(cell);
                        let zero = ir.current().constant(Constant::Int(0));
                        let v = ir.current().get_index(array, zero, AccessKind::Direct);
                        let local = ir.local_for(root);
                        if ir.body_for_dec(root) != ir.current_body {
                            ir.current().set_entry(local, v);
                        } else if ir.is_cell(root) {
                            // a captured `c` writes back into its capture cell
                            // r[impl lina.closure.capture-inout]
                            let c = ir.current().get_local(local);
                            ir.current().set_field(c, 0, v);
                        } else {
                            ir.current().set_local(local, v);
                        }
                    }
                }
                out
            }
            ExprKind::Closure(closure) => closure.emit(id, ir),
            ExprKind::Coalescence(coalescence) => coalescence.emit(id, ir),
            ExprKind::Collect(collect) => collect.emit(id, ir),
            ExprKind::Continue(c) => c.emit(id, ir),
            ExprKind::Equality(equality) => equality.emit(id, ir),
            ExprKind::Evaluation(evaluation) => evaluation.emit(id, ir),
            ExprKind::For(for_expr) => for_expr.emit(id, ir),
            ExprKind::FString(f) => f.emit(id, ir),
            ExprKind::Grouping(g) => g.emit(id, ir),
            ExprKind::Ident(i) => i.emit(id, ir),
            ExprKind::If(if_expr) => if_expr.emit(id, ir),
            ExprKind::In(i) => i.emit(id, ir),
            ExprKind::Is(is) => {
                let value = is.left.lower(ir)?;
                let ids = ir
                    .resolutions
                    .is_tests
                    .get(&id)
                    .expect("solve records every `is` test")
                    .clone();
                let mut out: Option<InstId> = None;
                for adt in ids {
                    let test = ir.current().is_instance(value, adt);
                    out = Some(match out {
                        None => test,
                        Some(prev) => ir.current().bin(BinOp::Or, prev, test, OperandKind::Bool),
                    });
                }
                out
            }
            ExprKind::Literal(lit) => lit.emit(id, ir),
            ExprKind::Logical(logical) => logical.emit(id, ir),
            ExprKind::Loop(loop_expr) => loop_expr.emit(id, ir),
            ExprKind::Match(m) => m.emit(id, ir),
            ExprKind::Raise(raise) => raise.emit(id, ir),
            // r[impl lina.atom.literal] an instance of the variant the
            // checker picked: the `atom` one, or the declared enum's it fits
            ExprKind::Atom(atom) => {
                let layout = *ir
                    .resolutions
                    .atom_layouts
                    .get(&id)
                    .expect("the checker gives every atom literal a layout");
                let values: Option<Vec<InstId>> = match &atom.payload {
                    parse::AtomPayload::None => Some(vec![]),
                    parse::AtomPayload::Positional(values) => {
                        values.iter().map(|v| v.lower(ir)).collect()
                    }
                    parse::AtomPayload::Named(fields) => {
                        let supplied: Vec<(String, Option<InstId>)> = fields
                            .iter()
                            .map(|(k, v)| (k.lexeme.clone(), v.lower(ir)))
                            .collect();
                        let names = ir.resolutions.adts[layout].fields.clone();
                        names
                            .iter()
                            .map(|n| supplied.iter().find(|(k, _)| k == n).and_then(|(_, v)| *v))
                            .collect()
                    }
                };
                Some(ir.current().new_instance(layout, values?))
            }
            ExprKind::Range(_) => {
                unreachable!("ranges aren't currently supported as independent exprs")
            }
            ExprKind::Return(ret) => ret.emit(id, ir),
            ExprKind::Unary(unary) => unary.emit(id, ir),
            ExprKind::Unwrap(un) => un.emit(id, ir),
            ExprKind::While(while_expr) => while_expr.emit(id, ir),
        });
        // a quantity crossing to the opposite axis convention where it
        // lands — `40px↓` into a `wpx↑` slot, `x↓ + y↑` — negates at the
        // seam the dims pass marked (r[impl lina.unit.direction.signed])
        let out = match out {
            Some(v) if ir.resolutions.sign_negs.contains(&id) => {
                Some(ir.current().unary(UnaryOp::Negative, v))
            }
            _ => out,
        };
        // the from-end position a synthesized `xs.remove(k)` carries:
        // remove `xs[len - 1 - k]`, as a read or write at `xs[k]` would
        // (r[impl lina.index.arrow.remove])
        let out = match (out, ir.resolutions.flip_args.get(&id).cloned()) {
            (Some(k), Some(list)) => {
                let xs = list.lower(ir)?;
                let len = ir.current().len(xs);
                let one = ir.current().constant(Constant::Int(1));
                let last = ir.current().bin(BinOp::Sub, len, one, OperandKind::Int);
                Some(ir.current().bin(BinOp::Sub, last, k, OperandKind::Int))
            }
            _ => out,
        };
        if let Some(iid) = out {
            if ir.resolutions.proved_ops.contains(&id) {
                ir.current_body_mut().proved_insts.insert(iid);
            }
            let kind = num_kind_of(ir, id);
            let slot = ir.current_body_mut().kinds.entry(iid).or_insert(kind);
            if *slot == OperandKind::Generic {
                *slot = kind;
            }
            if let Some(k) = ok_kind_of(ir, id) {
                ir.current_body_mut().ok_kinds.entry(iid).or_insert(k);
            }
        }
        // the solver marked this expr as fulfilling a `[T; n]` slot it couldn't
        // prove -- re-assert the dims on the value now (see lens.rs). Inside the
        // expr's own loc so a failure underlines the argument, not the caller.
        if let Some(v) = out
            && let Some(dims) = ir.resolutions.len_checks.get(&id)
        {
            let dims = dims.clone();
            ir.with_loc(self.location(), |ir| ir.emit_dim_contract(v, &dims, 0));
        }
        out
    }
}

impl Emit for For {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let collects = loop_collects(&self.body);
        if collects
            && !ir.in_step_fallback
            && let Some(lowered) = super::bulk::try_lower_bulk_for_collect(ir, id, self)
        {
            if !lowered.inlined_user_call || ir.current_body != super::BodyId::ZERO {
                return Some(lowered.inst);
            }
            // Entry-body `for ... collect` that inlined a direct user helper call:
            // execute `Inst::BulkEval` straight-line on the hot path (O(1) ops in
            // `Vm::run`), and attach a cold scalar fallback loop reusing the
            // already-evaluated iterator so `Vm::debug_step` redirects to real
            // callee frames and scoped locals without re-evaluating the iterator.
            let fast_block = ir.current_body().current_block;
            let join_block = ir.push_block("bulk_step_join");
            let cold_block = ir.push_block("bulk_step_fallback");
            ir.current().jump(join_block);

            ir.target(cold_block);
            ir.in_step_fallback = true;
            let cold_val = emit_scalar_for(self, ir, true, Some(lowered.driver));
            ir.in_step_fallback = false;
            let Some(cold_val) = cold_val else {
                ir.target(join_block);
                return Some(lowered.inst);
            };
            let cold_exit = ir.current_body().current_block;
            ir.current().jump(join_block);

            ir.current_body_mut()
                .step_fallbacks
                .push((lowered.inst, cold_block));

            ir.target(join_block);
            let merged = ir
                .current()
                .phi(vec![(fast_block, lowered.inst), (cold_exit, cold_val)]);
            return Some(merged);
        }
        emit_scalar_for(self, ir, collects, None)
    }
}

fn emit_scalar_for(
    for_expr: &For,
    ir: &mut Ir,
    collects: bool,
    pre_driver: Option<super::bulk::BulkForDriver>,
) -> Option<InstId> {
    let collection = collects.then(|| ir.current().new_array());
    // r[impl lina.generator.for]
    if pre_driver.is_none()
        && matches!(
            ir.resolutions.node_ty(&for_expr.iterator.id()),
            Some(Ty::Fn(_))
        )
    {
        let generator = for_expr.iterator.lower(ir)?;
        let header = ir.push_block("generator_next");
        let body = ir.push_block("generator_body");
        let empty = ir.push_block("generator_done");
        let exit = ir.push_block("generator_exit");
        let null = ir.current().constant(Constant::Null);
        ir.current().jump(header);
        ir.target(header);
        let value = ir.current().call(generator, vec![]);
        let done = ir
            .current()
            .bin(BinOp::Identity, value, null, OperandKind::Generic);
        ir.current().jump_if_false(done, body);
        ir.current().jump(empty);
        ir.target(empty);
        ir.current().jump(exit);
        ir.target(body);
        ir.pattern(&for_expr.binding, Some(value))?;
        let cleanup_depth = ir.current_body().cleanup_scopes.len();
        let region_depth = ir.current_body().region_depth;
        ir.loop_stack_mut().push(
            LoopCtx::new(header, exit, collection, cleanup_depth).with_region_depth(region_depth),
        );
        for_expr.body.lower(ir).map(|_| ir.current().jump(header));
        let LoopCtx {
            mut breaks,
            collection,
            ..
        } = ir.loop_stack_mut().pop().unwrap();
        breaks.push((empty, null));
        ir.target(exit);
        return if let Some(collection) = collection {
            Some(collection)
        } else {
            loop_result(ir, exit, breaks)
        };
    }

    // r[impl lina.dict.key.for]
    // a dict walks its entries by position, a kind of read its own (`d[i]` on a dict
    // looks up the key `i`)
    let walk = if matches!(
        ir.resolutions.node_ty(&for_expr.iterator.id()),
        Some(Ty::Dict(..))
    ) {
        AccessKind::Entry
    } else {
        AccessKind::Direct
    };
    let (idx_local, start, frozen_bound, seq, check_len) = match pre_driver {
        Some(super::bulk::BulkForDriver::Range {
            start: start_v,
            end: end_v,
            inclusive,
        }) => {
            let var = match ir.try_node_dec(for_expr.binding.id()) {
                Some(d) => ir.local_for(d),
                None => ir.synthetic_local("$fidx"),
            };
            let bound = if inclusive {
                let one = ir.current().constant(1);
                ir.current().bin(BinOp::Add, end_v, one, OperandKind::Int)
            } else {
                end_v
            };
            (var, start_v, Some(bound), None, false)
        }
        Some(super::bulk::BulkForDriver::Count { bound }) => {
            let var = match ir.try_node_dec(for_expr.binding.id()) {
                Some(d) => ir.local_for(d),
                None => ir.synthetic_local("$fidx"),
            };
            let zero = ir.current().constant(0);
            (var, zero, Some(bound), None, false)
        }
        Some(super::bulk::BulkForDriver::Seq { seq: target }) => {
            let zero = ir.current().constant(0);
            let frozen = ir.current().len(target);
            (
                ir.synthetic_local("$fidx"),
                zero,
                Some(frozen),
                Some(target),
                false,
            )
        }
        None => match for_expr.iterator.kind() {
            ExprKind::Range(Range {
                start,
                end,
                inclusive,
            }) => {
                let var = match ir.try_node_dec(for_expr.binding.id()) {
                    Some(d) => ir.local_for(d),
                    None => ir.synthetic_local("$fidx"),
                };
                let start_v = start.lower(ir)?;
                let end_v = end.lower(ir)?;
                let bound = if *inclusive {
                    let one = ir.current().constant(1);
                    ir.current().bin(BinOp::Add, end_v, one, OperandKind::Int)
                } else {
                    end_v
                };
                (var, start_v, Some(bound), None, false)
            }
            _ => {
                let int_iter = match for_expr.iterator.kind() {
                    ExprKind::Literal(Literal::Int(_)) => true,
                    ExprKind::Literal(Literal::String(_)) => false,
                    _ => matches!(
                        ir.resolutions.node_ty(&for_expr.iterator.id()),
                        Some(Ty::Int)
                    ),
                };
                let target = for_expr.iterator.lower(ir)?;
                let zero = ir.current().constant(0);
                if int_iter {
                    let var = match ir.try_node_dec(for_expr.binding.id()) {
                        Some(d) => ir.local_for(d),
                        None => ir.synthetic_local("$fidx"),
                    };
                    (var, zero, Some(target), None, false)
                } else {
                    let dict_iter = matches!(
                        ir.resolutions.node_ty(&for_expr.iterator.id()),
                        Some(Ty::Dict(..))
                    );
                    // the bound is always frozen at entry: a body that may
                    // touch len (`ys.push`, `f(xs)`, a dict add) re-checks
                    // it in the latch and faults instead of silently
                    // growing the walk. r[impl lina.for.iter-mutate]
                    let may_mutate = body_may_mutate_len(&for_expr.body, dict_iter);
                    let frozen = ir.current().len(target);
                    (
                        ir.synthetic_local("$fidx"),
                        zero,
                        Some(frozen),
                        Some(target),
                        may_mutate,
                    )
                }
            }
        },
    };

    let header = ir.push_block("for_header");
    let latch = ir.push_block("for_latch");
    let empty = ir.push_block("for_empty");
    let exit = ir.push_block("for_exit");

    let null = ir.current().constant(Constant::Null);
    ir.current().set_local(idx_local, start);
    let bound = frozen_bound.unwrap_or_else(|| ir.current().len(seq.unwrap()));
    let entered = ir
        .current()
        .bin(BinOp::LessThan, start, bound, OperandKind::Int);
    ir.current().jump_if_false(entered, empty);
    ir.current().jump(header);

    ir.target(empty);
    ir.current().jump(exit);

    ir.target(header);
    if let Some(seq) = seq {
        let i = ir.current().get_local(idx_local);
        let elem = ir.current().get_index(seq, i, walk);
        ir.pattern(&for_expr.binding, Some(elem))?;
    }

    let cleanup_depth = ir.current_body().cleanup_scopes.len();
    let region_depth = ir.current_body().region_depth;
    ir.loop_stack_mut().push(
        LoopCtx::new(latch, exit, collection, cleanup_depth).with_region_depth(region_depth),
    );
    for_expr.body.lower(ir).map(|_| ir.current().jump(latch));
    let LoopCtx {
        mut breaks,
        collection,
        ..
    } = ir.loop_stack_mut().pop().unwrap();

    ir.target(latch);
    let i = ir.current().get_local(idx_local);
    let bound = frozen_bound.unwrap_or_else(|| ir.current().len(seq.unwrap()));
    // the freeze the solver gives `for x in xs` covers only writes it
    // can see -- an aliased binding (`let ys = xs`) or a call into a
    // body that mutates len slips past it; catch the change here so
    // the loop faults rather than walking a shifted or endless list.
    // r[impl lina.for.iter-mutate]
    if check_len && let Some(seq) = seq {
        let live = ir.current().len(seq);
        let same = ir
            .current()
            .bin(BinOp::Identity, live, bound, OperandKind::Int);
        ir.emit_contract_check(
            same,
            "the iterated collection's length changed mid-loop -- an alias or a call mutated it",
            Some(live),
        );
    }
    ir.current().for_next(i, bound, header);
    ir.current().jump(exit);

    breaks.push((empty, null));
    breaks.push((latch, null));
    if let Some(collection) = collection {
        ir.target(exit);
        Some(collection)
    } else {
        loop_result(ir, exit, breaks)
    }
}

impl Emit for FString {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let mut parts = Vec::new();
        for part in self.parts.iter() {
            match part {
                FStringPart::Literal(literal) => {
                    let literal = ir.intern_str(literal);
                    parts.push(FormatPart::Literal(literal));
                }
                FStringPart::Expr(expr) if ir.resolutions.check_texts.contains_key(&expr.id()) => {
                    let text = ir.resolutions.check_texts[&expr.id()].clone();
                    parts.push(FormatPart::Literal(ir.intern_str(&text)));
                }
                FStringPart::Expr(expr) => {
                    let value = expr.lower(ir)?;
                    // a failing check names a quantity in the unit the page wrote
                    // (r[impl check.report.units])
                    // through `__in_unit`, so a `dec` converts exactly and a float
                    // reads as its echo does (`20 px`)
                    match (
                        ir.resolutions.check_units.get(&expr.id()).cloned(),
                        ir.resolutions.in_unit_native,
                    ) {
                        (Some(shown), Some(nid)) => {
                            let k = ir.current().constant(Constant::Float(shown.scale));
                            let name = ir.intern_str(&shown.name);
                            let name = ir.current().constant(Constant::Str(name));
                            let text = ir.current().call_native(nid, vec![value, k, name]);
                            parts.push(FormatPart::Value(text));
                        }
                        // a hole inside `T`'s own `show` renders with `T`'s
                        // `show` held off (r[impl lina.show.self])
                        _ if let (Some(adt), Some(nid)) = (
                            ir.resolutions.built_in_holes.get(&expr.id()).copied(),
                            ir.resolutions.shown_as_native,
                        ) =>
                        {
                            let shape = ir
                                .resolutions
                                .hole_shapes
                                .get(&expr.id())
                                .cloned()
                                .unwrap_or_default();
                            let i = match ir.hole_shapes.iter().position(|s| *s == shape) {
                                Some(i) => i,
                                None => {
                                    ir.hole_shapes.push(shape);
                                    ir.hole_shapes.len() - 1
                                }
                            } as i64;
                            let k = ir.current().constant(Constant::Int(i));
                            let a = ir.current().constant(Constant::Int(adt.index() as i64));
                            let text = ir.current().call_native(nid, vec![value, k, a]);
                            parts.push(FormatPart::Value(text));
                        }
                        // a hole whose static shape says more than its value
                        // (a tuple, a unit) renders through `__shown`
                        // (r[impl lina.display.one])
                        _ => match (
                            ir.resolutions.hole_shapes.get(&expr.id()).cloned(),
                            ir.resolutions.shown_native,
                        ) {
                            (Some(shape), Some(nid)) => {
                                // one entry per distinct shape: an edit that adds a
                                // hole above moves no other body's index, so the body
                                // cache keeps hitting
                                let i = match ir.hole_shapes.iter().position(|s| *s == shape) {
                                    Some(i) => i,
                                    None => {
                                        ir.hole_shapes.push(shape);
                                        ir.hole_shapes.len() - 1
                                    }
                                } as i64;
                                let k = ir.current().constant(Constant::Int(i));
                                let text = ir.current().call_native(nid, vec![value, k]);
                                parts.push(FormatPart::Value(text));
                            }
                            _ => parts.push(FormatPart::Value(value)),
                        },
                    }
                }
            }
        }

        Some(ir.current().format(parts))
    }
}

impl Emit for parse::Function {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let dec = ir.node_dec(id);
        let bid = ir.item_body_for(dec);
        let pending_ensures: Vec<parse::Expr> = self
            .ensures
            .iter()
            .filter(|e| !ir.resolutions.discharged_ensures.contains(&e.id()))
            .cloned()
            .collect();
        if !self.ensures.is_empty() && pending_ensures.is_empty() {
            ir.discharged_ensures_fns.insert(self.name.lexeme.clone());
        }
        let result_dec = ir.resolutions.ensures_result_decs.get(&id).copied();
        ir.in_body(bid, |ir| {
            if !pending_ensures.is_empty()
                && let Some(rdec) = result_dec
            {
                let result_local = ir.local_for(rdec);
                ir.active_ensures = Some(super::ActiveEnsures {
                    fn_name: self.name.lexeme.clone(),
                    result_local,
                    predicates: pending_ensures,
                });
            }
            ir.lower_fn_body(&self.parameters, &self.wheres, &self.body)
        });
        None
    }
}

impl Emit for parse::Impl {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        for item in &self.items {
            match item.kind() {
                parse::ItemKind::Function(f) => {
                    let dec = ir.node_dec(item.id());
                    if ir.resolutions.skipped_std_bodies.contains(&dec) {
                        continue;
                    }
                    // r[impl check.test.impl] `#[test]` on a self-less
                    // member registers under the qualified `Type::name`
                    // the items map flattens it to
                    if item.is_test() {
                        ir.tests
                            .push(format!("{}::{}", self.target.lexeme, f.name.lexeme));
                        let bid = ir.item_body_for(ir.node_dec(item.id()));
                        ir.test_bodies.insert(bid);
                    }
                    let _ = f.emit(item.id(), ir);
                }
                // associated consts are compile-time; nothing to lower
                parse::ItemKind::Const(_) => {}
                _ => unreachable!("parser only allows fn/const in impl bodies"),
            }
        }
        None
    }
}

impl Emit for Grouping {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        self.inner.lower(ir)
    }
}

impl Emit for Ident {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let dec = ir.node_dec(id);
        match &ir.resolutions.decs[dec].kind {
            ResolvedDeclKind::Local | ResolvedDeclKind::Global => Some(ir.read_binding(dec)),
            ResolvedDeclKind::Item { .. } => {
                // a `multi fn` as a value dispatches through a trampoline --
                // the dec's own body is only its fallback. r[impl lina.multi]
                let body = if ir.resolutions.multis.contains_key(&dec) {
                    ir.multi_trampoline(dec)
                } else {
                    ir.item_body_for(dec)
                };
                Some(ir.current().ref_body(body))
            }
            ResolvedDeclKind::Adt(adt) => {
                let adt = *adt;
                if ir.resolutions.adts[adt].fields.is_empty() {
                    return Some(ir.current().new_instance(adt, vec![]));
                }
                let body = ir.item_body_for(dec);
                Some(ir.current().ref_body(body))
            }
            ResolvedDeclKind::Pact(_) | ResolvedDeclKind::TypeAlias => {
                unreachable!("solver rejects a type-only name in value position")
            }
            ResolvedDeclKind::Constant(_) => Constant::emit_const_dec(ir, dec, id),
            ResolvedDeclKind::Variant { .. } => unreachable!(
                "bare-ident reference to a variant -- variants are reached via `Foo::Bar`, not bare names"
            ),
        }
    }
}

impl Emit for If {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let then_block = ir.push_block("then");
        let else_block = ir.push_block("else");
        let merge_block = ir.push_block("merge");

        let condition = if let Some(binding) = self.binding.as_ref() {
            let value = self.condition.lower(ir)?;
            ir.test_binding(binding, self.condition.id(), value, else_block)?;
            ir.current().constant(true)
        } else {
            self.condition.lower(ir)?
        };

        ir.in_current(|block| {
            block.jump_if_false(condition, else_block);
            block.jump(then_block);
        });

        let then_branch = ir.in_block(then_block, |block| {
            let value = block.emit_expr(&self.main_body)?;
            let end = block.id();
            block.jump(merge_block);
            Some((end, value))
        });

        let else_branch = ir.in_block(else_block, |block| {
            let value = match self.else_expr.as_ref() {
                Some(expr) => block.emit_expr(expr)?,
                None => block.constant(Constant::Null),
            };
            let end = block.id();
            block.jump(merge_block);
            Some((end, value))
        });

        let branches: Vec<_> = [then_branch, else_branch].into_iter().flatten().collect();
        merge_branches(ir, merge_block, branches)
    }
}

impl Emit for In {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let needle = self.left.lower(ir)?;
        let target = self.right.lower(ir)?;
        // `x ∈ t` through `t.contains(x)` (r[impl lina.query.zset.member])
        if let Some(&d) = ir.resolutions.op_decs.get(&id) {
            let hit = emit_op_call(ir, d, vec![target, needle])?;
            if self.condition {
                return Some(hit);
            }
            return Some(ir.current().unary(UnaryOp::Not, hit));
        }
        Some(ir.current().check_in(needle, target, self.condition))
    }
}

impl Emit for Literal {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let constant = match self {
            Literal::True => Constant::Bool(true),
            Literal::False => Constant::Bool(false),
            Literal::Null => Constant::Null,
            Literal::Unit => Constant::Null,
            Literal::String(s) => Constant::Str(ir.intern_str(s)),
            // r[impl lina.num.literal]
            // r[impl lina.dec.literal]
            Literal::Int(i) if ir.resolutions.dec_literals.contains(&id) => Constant::Dec(
                shared::dec::Dec::from_int(*i)
                    .map(|d| d.to_bits())
                    .unwrap_or(0),
            ),
            // from the text as written, so `3.50` keeps its scale
            Literal::Float(f) if ir.resolutions.dec_literals.contains(&id) => {
                let written = ir
                    .resolutions
                    .dec_texts
                    .get(&id)
                    .map(|t| t.replace(['_', ','], ""));
                let d = written
                    .and_then(|t| dec_of_written(&t, ir.resolutions.dec_scales.get(&id).copied()));
                let d = d.or_else(|| shared::dec::Dec::from_f64(*f).ok());
                Constant::Dec(d.map(|d| d.to_bits()).unwrap_or(0))
            }
            Literal::Int(i) if ir.resolutions.int_as_float.contains(&id) => {
                Constant::Float(*i as f64)
            }
            Literal::Int(i) => Constant::Int(*i),
            Literal::Float(f) => Constant::Float(*f),
            Literal::Hex(h) => Constant::Int(i64::from_str_radix(h, 16).unwrap()),
            // a tuple filling a named-field struct's slot: the struct, fields
            // in declaration order (r[impl lina.struct.positional])
            Literal::Tuple(a)
                if matches!(
                    ir.resolutions.node_ty(&id).map(|t| match t {
                        Ty::Option(inner) => inner.as_ref(),
                        t => t,
                    }),
                    Some(Ty::Adt(..) | Ty::Identity(..))
                ) =>
            {
                let adt = match ir.resolutions.node_ty(&id) {
                    Some(Ty::Option(inner)) => match inner.as_ref() {
                        Ty::Adt(adt, _) | Ty::Identity(adt, _) => *adt,
                        _ => unreachable!(),
                    },
                    Some(Ty::Adt(adt, _) | Ty::Identity(adt, _)) => *adt,
                    _ => unreachable!(),
                };
                let values: Option<Vec<InstId>> = a.iter().map(|e| e.lower(ir)).collect();
                return Some(ir.current().new_instance(adt, values?));
            }
            Literal::Array(a) | Literal::Tuple(a) => {
                return ir.in_current(|block| {
                    let array = block.new_array();
                    for expr in a.iter() {
                        let value = block.emit_expr(expr)?;
                        block.push(array, value);
                    }
                    Some(array)
                });
            }
            // r[impl lina.record.context] the solver typed a bare `{ … }` as
            // the struct its slot expects, or left it a dict
            Literal::Record(fields) => {
                let struct_ty = match ir.resolutions.node_ty(&id) {
                    Some(Ty::Option(inner)) => Some(&**inner),
                    other => other,
                };
                if let Some(Ty::Adt(adt, _) | Ty::Identity(adt, _)) = struct_ty {
                    let adt = *adt;
                    let supplied: Vec<(String, Option<InstId>)> = fields
                        .iter()
                        .map(|(key, expr)| (key.lexeme.clone(), expr.lower(ir)))
                        .collect();
                    let names: Vec<String> = ir.resolutions.adts[adt].fields.clone();
                    let values: Option<Vec<InstId>> = names
                        .iter()
                        .map(|name| {
                            supplied
                                .iter()
                                .find(|(k, _)| k == name)
                                .and_then(|(_, v)| *v)
                        })
                        .collect();
                    return Some(ir.current().new_instance(adt, values?));
                }
                let dict = ir.current().new_dict();
                for (key, value) in fields.iter() {
                    let key = ir.intern_str(&key.lexeme);
                    let value = value.lower(ir)?;
                    ir.current().insert(dict, key, value);
                }
                return Some(dict);
            }
            Literal::Struct(s) => {
                // a const-folded unit variant arrives as an empty struct
                // literal naming the `E::V` access — lower the access, not a
                // struct instance
                if s.fields.is_empty()
                    && s.base.is_none()
                    && matches!(
                        ir.resolutions
                            .node_decs
                            .get(&s.name.id())
                            .map(|&d| &ir.resolutions.decs[d].kind),
                        Some(solve::ResolvedDeclKind::Variant { .. })
                    )
                {
                    return s.name.lower(ir);
                }
                let adt = match ir
                    .resolutions
                    .node_ty(&s.name.id())
                    .or_else(|| ir.resolutions.node_ty(&id))
                {
                    Some(Ty::Adt(adt, _) | Ty::Identity(adt, _)) => *adt,
                    // synthesized literals (const folds reified to exprs)
                    // carry untyped nodes — the name's dec is the adt itself
                    _ => match ir
                        .resolutions
                        .node_decs
                        .get(&s.name.id())
                        .map(|&d| &ir.resolutions.decs[d].kind)
                    {
                        Some(solve::ResolvedDeclKind::Adt(adt)) => *adt,
                        _ => unreachable!("struct literal emits without a typed or declared name"),
                    },
                };

                // todo, wonder if we can avoid double alloc here

                let supplied: Vec<_> = s
                    .fields
                    .iter()
                    .map(|(key, expr)| (key.to_string(), expr.lower(ir)))
                    .collect();
                // r[impl lina.struct.update]
                // `..base` is evaluated once; every field not listed is a
                // slotted load from it (the solver proved it's this struct)
                let base = match &s.base {
                    Some(b) => Some(b.lower(ir)?),
                    None => None,
                };

                let names: Vec<String> = ir.resolutions.adts[adt].fields.clone();
                let fields: Option<Vec<_>> = names
                    .iter()
                    .enumerate()
                    .map(|(slot, name)| {
                        supplied
                            .iter()
                            .find(|(k, _)| k == name)
                            .map(|(_, v)| *v)
                            .or_else(|| {
                                base.map(|b| {
                                    Some(ir.current().get_field(
                                        b,
                                        u32::try_from(slot).unwrap(),
                                        AccessKind::Direct,
                                    ))
                                })
                            })
                            .unwrap()
                    })
                    .collect();

                let fields = fields?;

                return Some(ir.current().new_instance(adt, fields));
            }
        };

        Some(ir.current().constant(constant))
    }
}

impl Emit for Logical {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        // `&&`/`||` short-circuit: the rhs only evaluates when the lhs doesn't decide the
        // result, so its side effects must not run otherwise. the short branch's value is
        // just the lhs (false for a short `&&`, true for a short `||`).
        let rhs_block = ir.push_block("rhs");
        let short_block = ir.push_block("short");
        let merge_block = ir.push_block("merge");

        let lhs = self.left.lower(ir)?;
        let is_and = matches!(self.op, parse::LogicalOp::And);
        ir.in_current(|block| {
            if is_and {
                block.jump_if_false(lhs, short_block);
                block.jump(rhs_block);
            } else {
                block.jump_if_false(lhs, rhs_block);
                block.jump(short_block);
            }
        });

        let rhs_branch = ir.in_block(rhs_block, |block| {
            let value = block.emit_expr(&self.right)?;
            let end = block.id();
            block.jump(merge_block);
            Some((end, value))
        });

        let short_branch = ir.in_block(short_block, |block| {
            let end = block.id();
            block.jump(merge_block);
            Some((end, lhs))
        });

        let branches: Vec<_> = [rhs_branch, short_branch].into_iter().flatten().collect();
        merge_branches(ir, merge_block, branches)
    }
}

impl Emit for Loop {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let body_block = ir.push_block("body");
        let exit_block = ir.push_block("exit");
        let collection = loop_collects(&self.body).then(|| ir.current().new_array());
        ir.current().jump(body_block);

        let cleanup_depth = ir.current_body().cleanup_scopes.len();
        let region_depth = ir.current_body().region_depth;
        ir.loop_stack_mut().push(
            LoopCtx::new(body_block, exit_block, collection, cleanup_depth)
                .with_region_depth(region_depth),
        );

        ir.in_block(body_block, |block| {
            if block.emit_expr(&self.body).is_some() {
                block.jump(body_block);
            }
        });

        let this_loop = ir.loop_stack_mut().pop().unwrap();
        if let Some(collection) = this_loop.collection {
            ir.target(exit_block);
            Some(collection)
        } else {
            loop_result(ir, exit_block, this_loop.breaks)
        }
    }
}

fn emit_match_dispatch(
    m: &Match,
    ir: &mut Ir,
    mut on_branch: impl FnMut(&mut Ir, Option<&Expr>),
) -> Option<()> {
    let scrut_val = m.identity.lower(ir)?;

    if m.cases.is_empty() && !m.panic_terminator {
        on_branch(ir, None);
        return Some(());
    }

    let cases: Vec<(usize, BlockId, &MatchCase)> = m
        .cases
        .iter()
        .enumerate()
        .map(|(i, c)| (i, ir.push_block(&format!("case_{i}")), c))
        .collect();

    let fallthrough = ir.push_block("fallthrough");

    // when possible we want to avoid long chains for matches, so if our scrutinee is something
    // finite that we can reason wtih, we'll instead do a switch (jump table)
    //
    // for enums, this is pretty obvious -- one entry for each variant. but we can also do this
    // with integers. while they're not finite, the space _between_ them is, therefor our base
    // can be relative to its lowest and highest entry.
    //
    // we don't use char's, but in theory if all patterns are single char strings we could do it
    // anyway. not today though!
    //
    // many things can "go wrong" that will make us fall back to a linear chain: for
    // example, the moment an if-guard gets introduced we're (as usual) screwed. when those
    // happen we'll just bail 'plan with a None and move on to our standard chain.
    //
    // a dynamic (`any`) scrutinee always bails: `Switch` indexes `Val::Int`
    // payloads and instance struct ids into the *same* table, so `match e
    // { 5 => .., AscDesc::Asc => .. }` could send a raised `5` to the variant
    // arm. the linear chain's per-pattern `is_instance`/eq probes are
    // kind-correct on any payload.
    let switched: Option<(u32, Vec<BlockId>, BlockId)> = 'plan: {
        if matches!(
            ir.resolutions.node_ty(&m.identity.id()),
            Some(Ty::Any | Ty::Union(_))
        ) {
            // A union's tags mix instance ids with primitive sentinels and
            // literal arms may still be integers. The linear probe chain is
            // the kind-correct emission for that mixed space in stage 1.
            break 'plan None;
        }
        /// identifies the tag we can use to represent this variant -- be it an adt variant or
        /// an integer
        fn variant_arm(ir: &Ir, pat: &Pat) -> Option<(u32, Vec<(u32, DecId)>)> {
            let path = match pat.kind() {
                PatKind::Literal(Literal::Int(i)) => {
                    // integers are nice and simple -- as long as they're u32 friendly, we'll
                    // take it. they have no binds to deal with
                    if (0..u32::MAX as i64).contains(i) {
                        return Some((*i as u32, vec![]));
                    }
                    return None;
                }
                PatKind::Variant(p) | PatKind::TupleVariant(p, _) | PatKind::Struct(p, _) => p,
                _ => return None,
            };
            let layout = match ir.resolutions.node_ty(&path.id())? {
                Ty::Adt(adt, _) | Ty::Identity(adt, _) => *adt,
                _ => return None,
            };
            let ident_dec = |sub: &Pat| match sub.kind() {
                PatKind::Ident(_) => Some(ir.node_dec(sub.id())),
                _ => None,
            };
            let mut binds = match pat.kind() {
                PatKind::Variant(_) => vec![],
                PatKind::TupleVariant(_, subs) => subs
                    .iter()
                    .enumerate()
                    .map(|(i, sub)| Some((i as u32, ident_dec(sub)?)))
                    .collect::<Option<Vec<_>>>()?,
                PatKind::Struct(_, fields) => {
                    let order = &ir.resolutions.adts[layout].fields;
                    fields
                        .iter()
                        .map(|(name, sub)| {
                            Some((
                                order.iter().position(|f| f == name)? as u32,
                                ident_dec(sub)?,
                            ))
                        })
                        .collect::<Option<Vec<_>>>()?
                }
                _ => unreachable!(),
            };

            binds.sort_by_key(|&(slot, _)| slot);
            Some((layout.index() as u32, binds))
        }

        let mut tagged: Vec<(u32, BlockId)> = Vec::new();
        let mut default: Option<BlockId> = None;
        let mut seen = std::collections::HashSet::new();

        for (_, block, case) in &cases {
            // if we're entering another case while we've already hit a bare ident then, for
            // some reason, the user has more than one catch-all -- we can't handle that since
            // we must honor every arm, so get outta here
            if default.is_some() {
                break 'plan None;
            }
            if case.guard().is_some() {
                break 'plan None;
            }
            // a bare ident is the catch-all default.
            if matches!(case.pat().kind(), PatKind::Ident(_)) {
                default = Some(*block);
                continue;
            }
            // otherwise one variant pattern, or the several of an `A | B`, all binding the same
            // (slot, dec) set so the single body bind serves whichever tag matched.
            let alts = match case.pat().kind() {
                PatKind::Or(alts) => alts.as_slice(),
                _ => std::slice::from_ref(case.pat()),
            };
            let mut binds: Option<Vec<(u32, DecId)>> = None;
            for alt in alts {
                let Some((tag, alt_binds)) = variant_arm(ir, alt) else {
                    break 'plan None;
                };
                match &binds {
                    Some(b) if *b != alt_binds => break 'plan None,
                    _ => binds = Some(alt_binds),
                }
                if !seen.insert(tag) {
                    break 'plan None;
                }
                tagged.push((tag, *block));
            }
        }
        if tagged.is_empty() {
            break 'plan None;
        }

        let base = tagged.iter().map(|(t, _)| *t).min().unwrap();
        let max = tagged.iter().map(|(t, _)| *t).max().unwrap();
        let span = (max - base + 1) as usize;
        // same hueristic as rust/c to decide whether or not the table is worth it
        // if its enormous, we're going to be creating way more ops than is helpful. if its
        // big but not covering much of all the variants we have to map, its also a waste
        if span > 256 || (span <= tagged.len() * 4 && span > 64) {
            break 'plan None;
        }

        let default = default.unwrap_or(fallthrough);
        let mut table = vec![default; span];
        for (tag, block) in tagged {
            table[(tag - base) as usize] = block;
        }
        Some((base, table, default))
    };

    let is_switched = switched.is_some();
    // An exhaustive enum switch still needs a default target. No valid tag
    // reaches it, so it must not feed a synthetic null into a scalar phi.
    let mut exhaustive = false;
    if let Some((base, table, default)) = switched {
        if default == fallthrough
            && let Some(Ty::Adt(adt, _)) = ir.resolutions.node_ty(&m.identity.id())
        {
            let tags = &ir.resolutions.adts[*adt].dispatch_ids;
            exhaustive = !tags.is_empty()
                && tags.iter().all(|tag| {
                    (tag.index() as u32)
                        .checked_sub(base)
                        .and_then(|i| table.get(i as usize))
                        .is_some_and(|&target| target != fallthrough)
                });
        }
        ir.current().switch(scrut_val, base, table, default);
    } else {
        ir.current()
            .jump(cases.first().map_or(fallthrough, |(_, v, _)| *v));
    }

    for (i, block, case) in cases.iter() {
        let next_block = cases.get(i + 1).map_or(fallthrough, |(_, v, _)| *v);
        let old = ir.current_block_id();
        ir.target(*block);
        let matched = if is_switched {
            // the switch already proved the tag -- just bind the variant's fields.
            ir.current().bind_pattern(case.pat(), scrut_val);
            true
        } else if ir
            .current()
            .test_pattern(case.pat(), scrut_val, next_block)
            .is_some()
        {
            if let Some(guard) = case.guard() {
                if let Some(guard_val) = guard.lower(ir) {
                    ir.current().jump_if_false(guard_val, next_block);
                    true
                } else {
                    false
                }
            } else {
                true
            }
        } else {
            false
        };
        if matched {
            on_branch(ir, Some(case.body()));
        }
        ir.target(old);
    }

    let old = ir.current_block_id();
    ir.target(fallthrough);
    if exhaustive {
        ir.current().panic();
    } else {
        on_branch(ir, None);
    }
    ir.target(old);

    Some(())
}

impl Emit for Match {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        if self.cases.is_empty() && !self.panic_terminator {
            let _ = self.identity.lower(ir)?;
            // Exhaustive empty match (uninhabited enum / Never) is unreachable if
            // the scrutinee ever returns a value.
            ir.current().panic();
            return None;
        }

        let merge = ir.push_block("match_merge");
        let mut branches: Vec<(BlockId, InstId)> = vec![];

        emit_match_dispatch(self, ir, |ir, body| match body {
            Some(body) => {
                // a body that terminates (`return`, `break`, ...) has nothing to feed into
                // the phi at `merge` -- skip pushing it as a branch and move on to the next
                // arm. propagating the None here would abort emit for every later arm.
                if let Some(val) = body.lower(ir) {
                    let end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((end, val));
                }
            }
            None => {
                if self.panic_terminator {
                    ir.current().panic();
                } else {
                    let null = ir.current().constant(Constant::Null);
                    let end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((end, null));
                }
            }
        })?;

        merge_branches(ir, merge, branches)
    }
}

impl Emit for Return {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let value = match &self.value {
            Some(expr) => expr.lower(ir)?,
            None => ir.current().constant(Constant::Null),
        };
        ir.emit_return_ensures(value);
        ir.finish_cleanup_scopes(0);
        ir.exit_regions_to(0);
        ir.current().ret(value);
        None
    }
}

impl Emit for Unary {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let right = self.right.lower(ir)?;
        if let Some(&d) = ir.resolutions.op_decs.get(&id) {
            return emit_op_call(ir, d, vec![right]);
        }
        if let Some(p) = ir.resolutions.pact_ops.get(&id).cloned() {
            return dispatch_pact_method(ir, right, vec![right], &p.pids, &p.method);
        }
        Some(ir.current().unary(self.op.into(), right))
    }
}

impl Emit for Unwrap {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let value = self.expr.lower(ir)?;
        // `()!` unwraps against Null-as-unit: `()`'s repr is Val::Null, so the
        // ordinary null check would fault on success. Raised still faults.
        if matches!(
            ir.resolutions.node_ty(&self.expr.id()),
            Some(Ty::Result(inner)) if matches!(inner.as_ref(), Ty::Unit)
        ) {
            return Some(ir.current().unwrap_unit(value));
        }
        Some(ir.current().unwrap(value))
    }
}

impl Emit for Raise {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let value = self.value.lower(ir)?;
        if let Some((catch_block, floor, rfloor)) = ir
            .current_body()
            .try_stack
            .last()
            .map(|t| (t.catch_block, t.cleanup_depth, t.region_depth))
        {
            ir.finish_cleanup_scopes(floor);
            ir.exit_regions_to(rfloor);
            let from = ir.current_block_id();
            ir.current_body_mut()
                .try_stack
                .last_mut()
                .unwrap()
                .errs
                .push((from, value));
            ir.current().jump(catch_block);
            return None;
        }
        ir.current().raise(value);
        None
    }
}

// r[impl lina.propagate]
impl Emit for Propagate {
    fn emit(&self, id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let value = self.expr.lower(ir)?;
        let how = ir
            .resolutions
            .propagates
            .get(&id)
            .cloned()
            .expect("the checker decides every `?`");
        let raised = matches!(ir.resolutions.node_ty(&self.expr.id()), Some(Ty::Result(_)));

        let fail_block = ir.push_block("propagate_fail");
        let ok_block = ir.push_block("propagate_ok");
        if raised {
            let is_raised = ir.current().is_raised(value);
            ir.in_current(|b| {
                b.jump_if_false(is_raised, ok_block);
                b.jump(fail_block);
            });
        } else {
            ir.in_current(|b| {
                b.jump_if_null(value, fail_block);
                b.jump(ok_block);
            });
        }

        // the early exit: nothing after it in this block
        let msg = match &how {
            Propagation::RaiseNull(m) => Some(ir.intern_str(m)),
            _ => None,
        };
        ir.target(fail_block);
        if let Some((catch_block, floor, rfloor)) = ir
            .current_body()
            .try_stack
            .last()
            .map(|t| (t.catch_block, t.cleanup_depth, t.region_depth))
        {
            ir.finish_cleanup_scopes(floor);
            ir.exit_regions_to(rfloor);
            let payload = match how {
                Propagation::Reraise => ir.current().unwrap_raised(value),
                Propagation::RaiseNull(_) => ir.current().constant(Constant::Str(msg.unwrap())),
                Propagation::ReturnNull => unreachable!("in_try never records ReturnNull"),
            };
            let from = ir.current_block_id();
            ir.current_body_mut()
                .try_stack
                .last_mut()
                .unwrap()
                .errs
                .push((from, payload));
            ir.current().jump(catch_block);
        } else {
            ir.finish_cleanup_scopes(0);
            ir.exit_regions_to(0);
            match how {
                Propagation::ReturnNull => {
                    let null = ir.current().constant(Constant::Null);
                    ir.current().ret(null);
                }
                Propagation::Reraise => {
                    let payload = ir.current().unwrap_raised(value);
                    ir.current().raise(payload);
                }
                Propagation::RaiseNull(_) => {
                    let m = ir.current().constant(Constant::Str(msg.unwrap()));
                    ir.current().raise(m);
                }
            }
        }

        // a non-null option's runtime value is its inner value, and so is an
        // unraised result's
        ir.target(ok_block);
        Some(value)
    }
}

impl Emit for Absolve {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let value = self.left.lower(ir)?;
        let handler = self.handler.lower(ir)?;

        let err_block = ir.push_block("absolve_err");
        let ok_block = ir.push_block("absolve_ok");
        let merge = ir.push_block("absolve_merge");

        let is_raised = ir.current().is_raised(value);
        ir.in_current(|b| {
            b.jump_if_false(is_raised, ok_block);
            b.jump(err_block);
        });

        let err_branch = ir.in_block(err_block, |b| {
            // the handler's param is `any` — hand it the payload itself;
            // narrowing happens in the handler's `match`, not here.
            let err = b.unwrap_raised(value);
            let r = b.call(handler, vec![err]);
            let end = b.id();
            b.jump(merge);
            (end, r)
        });

        let ok_end = ir.in_block(ok_block, |b| {
            let end = b.id();
            b.jump(merge);
            end
        });

        ir.target(merge);
        Some(ir.current().phi(vec![err_branch, (ok_end, value)]))
    }
}

impl Emit for Catch {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let merge = ir.push_block("catch_merge");
        let mut branches: Vec<(BlockId, InstId)> = Vec::new();

        if self.is_try {
            let catch_block = ir.push_block("catch");
            let cleanup_depth = ir.current_body().cleanup_scopes.len();
            let region_depth = ir.current_body().region_depth;
            ir.current_body_mut().try_stack.push(crate::ir::TryCtx {
                catch_block,
                cleanup_depth,
                region_depth,
                errs: Vec::new(),
            });
            let body_val = self.body.lower(ir);
            let mut try_ctx = ir.current_body_mut().try_stack.pop().unwrap();

            if let Some(val) = body_val {
                let body_is_result =
                    matches!(ir.resolutions.node_ty(&self.body.id()), Some(Ty::Result(_)));
                if body_is_result {
                    let ok_block = ir.push_block("try_ok");
                    let err_block = ir.push_block("try_err");
                    let is_raised = ir.current().is_raised(val);
                    ir.in_current(|b| {
                        b.jump_if_false(is_raised, ok_block);
                        b.jump(err_block);
                    });

                    ir.target(err_block);
                    let err = ir.current().unwrap_raised(val);
                    let from = ir.current_block_id();
                    try_ctx.errs.push((from, err));
                    ir.current().jump(catch_block);

                    ir.target(ok_block);
                    let ok_end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((ok_end, val));
                } else {
                    let ok_end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((ok_end, val));
                }
            }

            if !try_ctx.errs.is_empty() {
                ir.target(catch_block);
                let err = ir.current().phi(try_ctx.errs);
                if let Some(binding) = &self.binding {
                    let dec = ir.node_dec(binding.id);
                    ir.bind_binding(dec, err);
                }
                if let Some(hval) = self.handler.lower(ir) {
                    let end = ir.current_block_id();
                    ir.current().jump(merge);
                    branches.push((end, hval));
                }
            }
        } else {
            let value = self.body.lower(ir)?;
            let err_block = ir.push_block("catch_err");
            let ok_block = ir.push_block("catch_ok");

            let is_raised = ir.current().is_raised(value);
            ir.in_current(|b| {
                b.jump_if_false(is_raised, ok_block);
                b.jump(err_block);
            });

            ir.target(err_block);
            if let Some(binding) = &self.binding {
                let err = ir.current().unwrap_raised(value);
                let dec = ir.node_dec(binding.id);
                ir.bind_binding(dec, err);
            }
            if let Some(hval) = self.handler.lower(ir) {
                let end = ir.current_block_id();
                ir.current().jump(merge);
                branches.push((end, hval));
            }

            ir.target(ok_block);
            let ok_end = ir.current_block_id();
            ir.current().jump(merge);
            branches.push((ok_end, value));
        }

        merge_branches(ir, merge, branches)
    }
}

impl Emit for While {
    fn emit(&self, _id: NodeId, ir: &mut Ir) -> Option<InstId> {
        let condition_block = ir.push_block("condition");
        let body_block = ir.push_block("body");
        let condition_exit = ir.push_block("condition_exit");
        let exit = ir.push_block("exit");

        let collection = loop_collects(&self.body).then(|| ir.current().new_array());
        ir.current().jump(condition_block);

        let cleanup_depth = ir.current_body().cleanup_scopes.len();
        let region_depth = ir.current_body().region_depth;
        ir.loop_stack_mut().push(
            LoopCtx::new(condition_block, exit, collection, cleanup_depth)
                .with_region_depth(region_depth),
        );

        let needs_null_test = self
            .binding
            .as_ref()
            .is_some_and(|binding| implicit_null_test(ir, self.header.id(), binding));

        let condition_reachable = ir.in_block(condition_block, |block| {
            let value = block.emit_expr(&self.header)?;
            match self.binding.as_ref() {
                // `while let`: stop when the option goes null, else bind the unwrapped value.
                Some(binding) => {
                    if needs_null_test {
                        block.jump_if_null(value, condition_exit);
                    }
                    block.test_pattern(binding, value, condition_exit)?;
                }
                None => {
                    block.jump_if_false(value, condition_exit);
                }
            }
            block.jump(body_block);
            Some(())
        });

        ir.in_block(body_block, |block| {
            if block.emit_expr(&self.body).is_some() {
                block.jump(condition_block);
            }
        });

        let normal_exit = condition_reachable.map(|()| {
            ir.in_block(condition_exit, |block| {
                let value = block.constant(Constant::Null);
                block.jump(exit);
                (condition_exit, value)
            })
        });

        let LoopCtx {
            mut breaks,
            collection,
            ..
        } = ir.loop_stack_mut().pop().unwrap();
        breaks.extend(normal_exit);

        if let Some(collection) = collection {
            ir.target(exit);
            Some(collection)
        } else {
            loop_result(ir, exit, breaks)
        }
    }
}

/// Runtime dispatch for an inherent method shared by every member of a
/// closed union. `cases` is `(runtime tag, member method)` in solver order;
/// arguments already hold the receiver first and are evaluated once. A
/// single shared method (usually an impl on the parent enum) needs no tag
/// chain at all. r[impl lina.union.method]
fn dispatch_union_inherent_method(
    ir: &mut Ir,
    recv: InstId,
    args: Vec<InstId>,
    cases: Vec<(AdtId, DecId)>,
) -> Option<InstId> {
    let run = |ir: &mut Ir, dec: DecId, args: &[InstId]| -> InstId {
        match ir.resolutions.decs[dec].kind {
            ResolvedDeclKind::Item {
                native: Some(nid), ..
            } => match ir.intrinsics.get(&nid) {
                Some(api::Intrinsic::Len) => ir.current().len(args[0]),
                Some(api::Intrinsic::In) => ir.current().check_in(args[1], args[0], true),
                Some(api::Intrinsic::Push) => {
                    ir.current().push(args[0], args[1]);
                    ir.current().constant(Constant::Null)
                }
                Some(api::Intrinsic::ToFloat) => ir.current().to_float(args[0]),
                Some(api::Intrinsic::ToInt) => ir.current().to_int(args[0]),
                Some(api::Intrinsic::Sqrt) => ir.current().sqrt(args[0]),
                Some(other) => panic!("union inherent method cannot lower intrinsic {other:?}"),
                None => ir.current().call_native(nid, args.to_vec()),
            },
            _ => {
                let body = ir.item_body_for(dec);
                ir.current().call_direct(body, args.to_vec())
            }
        }
    };
    let Some((_, first_dec)) = cases.first().copied() else {
        return None;
    };
    if cases.iter().all(|(_, dec)| *dec == first_dec) {
        return Some(run(ir, first_dec, &args));
    }

    let merge = ir.push_block("union_method_merge");
    let mut branches = Vec::new();
    for (tag, dec) in cases {
        let hit = ir.push_block("union_method_hit");
        let next = ir.push_block("union_method_next");
        let is_inst = ir.current().is_instance(recv, tag);
        ir.in_current(|block| {
            block.jump_if_false(is_inst, next);
            block.jump(hit);
        });
        ir.target(hit);
        let value = run(ir, dec, &args);
        let end = ir.current_block_id();
        ir.current().jump(merge);
        branches.push((end, value));
        ir.target(next);
    }
    // unreachable: the union type proves the receiver is one of these tags.
    ir.current().panic();
    merge_branches(ir, merge, branches)
}

/// `a <op> b` the checker desugared to an operator method — `a.add(b)`, or
/// `b.rsub(a)` when the right operand owns the impl (`swap`). Emits the method
/// call the solver's `op_dispatch` already vetted: source `fn`s go `call_direct`
/// like any method, `#[native]`s `call_native` with the receiver first.
/// O(1) vtable/dictionary dispatch for pact-typed receivers and bounded generics
/// (r[impl lina.pact.operator] r[impl lina.union.runtime] r[impl lina.pact.primitive]
/// r[impl lina.pact.member-key] r[impl lina.pact.own-method] r[impl lina.op.pact-std]).
/// Registers `(pids, method)` into `ir.pact_slots` and emits a single `Inst::CallPact`
/// without scanning `ir.resolutions.adts`, keeping generic/std IR closed-world-free;
/// `Ir::build_pact_vtables` populates the O(1) dispatch table once at link time.
fn dispatch_pact_method(
    ir: &mut Ir,
    recv: InstId,
    args: Vec<InstId>,
    pids: &[PactId],
    method: &str,
) -> Option<InstId> {
    let table = ir.intern_pact_slot(pids, method);
    Some(ir.current().call_pact(table, recv, args))
}

/// A `multi fn` call: each `method` arm tests AND over its positions, an OR of
/// `is_instance` per position's key set (`None` keys match anything, so an arm
/// of wildcards is unconditional). First match wins; the generic's own body is
/// the mandatory fallback arm. r[impl lina.multi]
pub(crate) fn dispatch_multi(ir: &mut Ir, dec: DecId, args: Vec<InstId>) -> Option<InstId> {
    let multi = ir.resolutions.multis.get(&dec)?.clone();
    let merge = ir.push_block("multi_merge");
    let mut branches = Vec::new();
    for method in &multi.methods {
        let body = ir.item_body_for(method.dec);
        let hit = ir.push_block("multi_hit");
        let next = ir.push_block("multi_next");
        let mut cond: Option<InstId> = None;
        for (i, ids) in method.keys.iter().enumerate() {
            let Some(ids) = ids else { continue };
            // a position's key set is a union: an enum's variants, a pact's
            // implementers, or one concrete id -- the arg matches when it's an
            // instance of ANY of them. Positions AND together.
            let mut pos: Option<InstId> = None;
            for &id in ids {
                let test = ir.current().is_instance(args[i], id);
                pos = Some(match pos {
                    None => test,
                    Some(c) => ir.current().bin(BinOp::Or, c, test, OperandKind::Bool),
                });
            }
            if let Some(p) = pos {
                cond = Some(match cond {
                    None => p,
                    Some(c) => ir.current().bin(BinOp::And, c, p, OperandKind::Bool),
                });
            }
        }
        match cond {
            Some(c) => ir.in_current(|block| {
                block.jump_if_false(c, next);
                block.jump(hit);
            }),
            None => {
                ir.current().jump(hit);
            }
        }
        ir.target(hit);
        let value = ir.current().call_direct(body, args.clone());
        let end = ir.current_block_id();
        ir.current().jump(merge);
        branches.push((end, value));
        ir.target(next);
    }
    // the `multi fn`'s own body -- the required fallback -- always runs last
    let fallback = ir.item_body_for(dec);
    let value = ir.current().call_direct(fallback, args);
    let end = ir.current_block_id();
    ir.current().jump(merge);
    branches.push((end, value));
    merge_branches(ir, merge, branches)
}

fn emit_op_call(ir: &mut Ir, d: OpDispatch, args: Vec<InstId>) -> Option<InstId> {
    let ResolvedDeclKind::Item { native, .. } = ir.resolutions.decs[d.dec].kind else {
        return None;
    };
    let body = (native.is_none()).then(|| ir.item_body_for(d.dec));
    Some(match (native, body) {
        (Some(nid), _) => ir.current().call_native(nid, args),
        (None, Some(b)) => ir.current().call_direct(b, args),
        _ => unreachable!(),
    })
}

fn emit_bin_op(
    ir: &mut Ir,
    id: NodeId,
    left: &Expr,
    op: impl Into<BinOp>,
    right: &Expr,
) -> Option<InstId> {
    if let Some(&d) = ir.resolutions.op_decs.get(&id) {
        // operands keep source order — only the call's receiver flips
        let left = left.lower(ir)?;
        let right = right.lower(ir)?;
        let (recv, arg) = if d.swap { (right, left) } else { (left, right) };
        return emit_op_call(ir, d, vec![recv, arg]);
    }
    // an operator on a pact-typed operand: the pact's method, dispatched over
    // the bound's implementers at runtime r[impl lina.pact.binary]
    if let Some(p) = ir.resolutions.pact_ops.get(&id).cloned() {
        let left = left.lower(ir)?;
        let right = right.lower(ir)?;
        let (recv, arg) = if p.swap { (right, left) } else { (left, right) };
        return dispatch_pact_method(ir, recv, vec![recv, arg], &p.pids, &p.method);
    }
    let kind = num_kind(ir, id, left, right);
    let left = left.lower(ir)?;
    let right = right.lower(ir)?;
    Some(ir.current().bin(op.into(), left, right, kind))
}

fn num_kind(ir: &Ir, id: NodeId, left: &Expr, right: &Expr) -> OperandKind {
    match num_kind_of(ir, id) {
        // a Bool result is a comparison/equality (`==`, `<`, ...); the specialization comes from
        // the operands (int/float/str/bool), not the always-Bool result, so fall through
        // like Generic.
        OperandKind::Generic | OperandKind::Bool => {
            let l = num_kind_of(ir, left.id());
            if l != OperandKind::Generic {
                l
            } else {
                num_kind_of(ir, right.id())
            }
        }
        k => k,
    }
}
fn num_kind_of(ir: &Ir, id: NodeId) -> OperandKind {
    match ir.resolutions.node_ty(&id) {
        Some(Ty::Bool) => OperandKind::Bool,
        Some(Ty::Int) => OperandKind::Int,
        Some(Ty::Float) => OperandKind::Float,
        Some(Ty::Str) => OperandKind::Str,
        _ => OperandKind::Generic,
    }
}

/// The class of a `T!` expr's value when it holds no raise: `T` when it
/// is a bool, an int or a float (see `Body::ok_kinds`).
fn ok_kind_of(ir: &Ir, id: NodeId) -> Option<OperandKind> {
    let Some(Ty::Result(inner)) = ir.resolutions.node_ty(&id) else {
        return None;
    };
    match **inner {
        Ty::Bool => Some(OperandKind::Bool),
        Ty::Int => Some(OperandKind::Int),
        Ty::Float => Some(OperandKind::Float),
        _ => None,
    }
}

fn merge_branches(
    ir: &mut Ir,
    merge_block: BlockId,
    branches: Vec<(BlockId, InstId)>,
) -> Option<InstId> {
    if branches.is_empty() {
        return None;
    }
    ir.target(merge_block);
    Some(ir.current().phi(branches))
}

/// The generated-loop skeleton behind the higher-order array intrinsics (`map`, `filter`,
/// `fold`, `find`, `any`, `all`). Mirrors `For::emit`: an index local, a header that loads
/// `arr[i]` into `per_elem`, a latch that increments and compares against `len arr`, and an
/// `empty` shortcut so a zero-length receiver skips the header entirely.
///
/// The bound is *frozen* up front, like `for`'s `frozen_bound` path: a callback that grows
/// the receiver mid-walk can't extend the iteration (that would loop forever on a `push`
/// per element), and one that shrinks it faults cleanly -- `get_index` on a stale index is
/// an ordinary out-of-bounds `RtErr`, not a silent skip.
///
/// `per_elem` emits the per-element logic into the header block, given the loaded element and
/// the latch's `BlockId` for "skip to next iteration" edges. If it leaves the current block
/// without a terminating `Jump` the helper wires the fall-through into the latch -- a body
/// that exits early (find/any/all) caps its own edge with `Jump` to its merge block instead.
/// Returns the exit block, left untargeted for the caller to fill (e.g. an exhausted edge).
fn emit_array_walk(
    ir: &mut Ir,
    arr: InstId,
    per_elem: impl FnOnce(&mut Ir, InstId, InstId, BlockId),
) -> BlockId {
    let header = ir.push_block("hof_header");
    let latch = ir.push_block("hof_latch");
    let empty = ir.push_block("hof_empty");
    let exit = ir.push_block("hof_exit");

    let idx = ir.synthetic_local("$hof_idx");
    let zero = ir.current().constant(0);
    ir.current().set_local(idx, zero);
    let bound = ir.current().len(arr);
    let entered = ir
        .current()
        .bin(BinOp::LessThan, zero, bound, OperandKind::Int);
    ir.current().jump_if_false(entered, empty);
    ir.current().jump(header);

    ir.target(empty);
    ir.current().jump(exit);

    ir.target(header);
    let i = ir.current().get_local(idx);
    let elem = ir.current().get_index(arr, i, AccessKind::Direct);
    per_elem(ir, elem, i, latch);
    let capped = matches!(
        ir.current_body()
            .current_stream()
            .last()
            .map(|iid| &ir.current_body().instructions[*iid]),
        Some(Inst::Jump { .. } | Inst::Return { .. } | Inst::Switch { .. })
    );
    if !capped {
        ir.current().jump(latch);
    }

    ir.target(latch);
    let i = ir.current().get_local(idx);
    ir.current().for_next(i, bound, header);
    ir.current().jump(exit);

    exit
}

/// `MIMAS_FUSE=0` disables array pipeline and `tail_recurse` IR fusion for A/B benchmarking.
fn fusion_enabled() -> bool {
    std::env::var("LINA_FUSE")
        .or_else(|_| std::env::var("MIMAS_FUSE"))
        .map_or(true, |v| v != "0")
}

/// True when `cl` can be inlined directly into the enclosing `Body` without
/// changing control-flow, error-propagation, contract, or cleanup semantics.
fn can_inline_closure(ir: &Ir, cl: &Closure, expected_arity: usize) -> bool {
    if cl.parameters.len() != expected_arity {
        return false;
    }
    for b in &cl.parameters {
        if !matches!(b.left.kind(), PatKind::Ident(_)) || b.right.is_some() {
            return false;
        }
        let Some(dec) = ir.try_node_dec(b.left.id()) else {
            return false;
        };
        if ir.resolutions.decs[dec]
            .ty
            .fixed_dims()
            .iter()
            .any(Option::is_some)
        {
            return false;
        }
    }

    struct Check<'a> {
        safe: bool,
        rewrites: &'a solve::FxIndexMap<parse::NodeId, Expr>,
    }
    impl parse::Visitor for Check<'_> {
        fn stmt(&mut self, stmt: &Stmt) {
            match stmt.kind() {
                StmtKind::Let(s) if s.else_branch.is_some() => self.safe = false,
                StmtKind::Item(_) => self.safe = false,
                _ => {}
            }
        }
        fn expr(&mut self, e: &Expr) {
            match e.kind() {
                ExprKind::Return(_) | ExprKind::Raise(_) | ExprKind::Propagate(_) => {
                    self.safe = false;
                }
                // `r?.x` and `r?.m()` on a result: the solver rewrote the `?.` to the
                // propagate operator, an early exit (r[impl lina.propagate.result-chain])
                ExprKind::Access(
                    Access::Dot {
                        kind: AccessKind::Option,
                        ..
                    }
                    | Access::Square {
                        kind: AccessKind::Option,
                        ..
                    },
                ) if self.rewrites.contains_key(&e.id()) => self.safe = false,
                ExprKind::Call(c)
                    if matches!(
                        c.left.kind(),
                        ExprKind::Access(Access::Dot {
                            kind: AccessKind::Option,
                            ..
                        })
                    ) && self.rewrites.contains_key(&e.id()) =>
                {
                    self.safe = false;
                }
                ExprKind::Call(c)
                    if c.left.as_ident().is_some_and(|i| {
                        matches!(
                            i.lexeme.as_str(),
                            "__borrow_place"
                                | "__yield_place"
                                | "__cleanup_register"
                                | "__cleanup_promote"
                        )
                    }) =>
                {
                    self.safe = false;
                }
                _ => {}
            }
        }
    }

    let mut check = Check {
        safe: true,
        rewrites: &ir.resolutions.rewrites,
    };
    parse::walk_expr(&cl.body, &mut check);
    check.safe
}

#[derive(Clone, Copy)]
enum StreamFn<'a> {
    Inlined(&'a Closure),
    Value(InstId),
}

fn lower_stream_fn<'a>(ir: &mut Ir, expr: &'a Expr, arity: usize) -> Option<StreamFn<'a>> {
    if let ExprKind::Closure(cl) = expr.kind()
        && can_inline_closure(ir, cl, arity)
    {
        return Some(StreamFn::Inlined(cl));
    }
    expr.lower(ir).map(StreamFn::Value)
}

fn call_stream_fn(ir: &mut Ir, f: StreamFn<'_>, args: &[InstId]) -> Option<InstId> {
    match f {
        StreamFn::Value(fv) => Some(ir.current().call(fv, args.to_vec())),
        StreamFn::Inlined(cl) => {
            ir.inlined_depth += 1;
            for (b, &arg) in cl.parameters.iter().zip(args) {
                let dec = ir.node_dec(b.left.id());
                ir.bind_binding(dec, arg);
            }
            let val = cl.body.lower(ir);
            ir.inlined_depth -= 1;
            val
        }
    }
}

fn is_fusible_consumer(i: api::Intrinsic) -> bool {
    matches!(
        i,
        api::Intrinsic::Map
            | api::Intrinsic::Filter
            | api::Intrinsic::Fold
            | api::Intrinsic::FoldI
            | api::Intrinsic::Find
            | api::Intrinsic::Any
            | api::Intrinsic::All
            | api::Intrinsic::FlatMap
            | api::Intrinsic::MapI
    )
}

fn consumer_callback_slot(i: api::Intrinsic) -> (usize, usize) {
    match i {
        api::Intrinsic::Map
        | api::Intrinsic::Filter
        | api::Intrinsic::FlatMap
        | api::Intrinsic::Find
        | api::Intrinsic::Any
        | api::Intrinsic::All => (0, 1),
        api::Intrinsic::MapI => (0, 2),
        api::Intrinsic::Fold => (1, 2),
        api::Intrinsic::FoldI => (1, 3),
        _ => unreachable!("is_fusible_consumer checked above"),
    }
}

enum StreamSource<'a> {
    Array(&'a Expr),
    Zip(&'a Expr, &'a Expr),
    Unfold(&'a Expr, &'a Expr),
}

enum LoweredSource<'a> {
    Array(InstId),
    Zip(InstId, InstId),
    Unfold(InstId, StreamFn<'a>),
}

/// If `expr` is a direct call `unfold(seed, step)` returning `[A]` where `step`
/// has signature `(S) -> (A, S)?` (or `(S) -> (A, S)` widened to optional),
/// return `(seed_expr, step_expr)`.
fn match_unfold_call<'a>(ir: &Ir, expr: &'a Expr) -> Option<(&'a Expr, &'a Expr)> {
    let ExprKind::Call(call) = expr.kind() else {
        return None;
    };
    if call.arguments.len() != 2 {
        return None;
    }
    if !matches!(
        call.left.kind(),
        ExprKind::Ident(_) | ExprKind::Access(Access::DoubleColon { .. })
    ) {
        return None;
    }
    let &dec = ir.resolutions.node_decs.get(&call.left.id())?;
    let ResolvedDeclKind::Item {
        native: None,
        takes_self: false,
        ..
    } = ir.resolutions.decs[dec].kind
    else {
        return None;
    };
    if ir.resolutions.decs[dec].name != "unfold" {
        return None;
    }
    let Ty::Fn(fn_ty) = ir.resolutions.node_ty(&call.left.id())? else {
        return None;
    };
    if fn_ty.is_method || fn_ty.parameters.len() != 2 {
        return None;
    }
    if !matches!(ir.resolutions.node_ty(&expr.id()), Some(Ty::Array(_, _))) {
        return None;
    }
    let mut slots: [Option<&Expr>; 2] = [None, None];
    let mut cursor = 0;
    for arg in &call.arguments {
        let slot = match &arg.name {
            Some(name) => fn_ty
                .parameters
                .iter()
                .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))?,
            None => {
                let s = cursor;
                cursor += 1;
                s
            }
        };
        if slot >= 2 {
            return None;
        }
        slots[slot] = Some(&arg.value);
    }
    let (seed_expr, step_expr) = (slots[0]?, slots[1]?);
    let Ty::Fn(step_fn) = ir.resolutions.node_ty(&step_expr.id())? else {
        return None;
    };
    if step_fn.parameters.len() != 1 {
        return None;
    }
    let returns_opt_pair = match step_fn.return_ty.as_ref() {
        Ty::Option(inner) => matches!(inner.as_ref(), Ty::Tuple(ts) if ts.len() == 2),
        Ty::Tuple(ts) => ts.len() == 2,
        _ => false,
    };
    if !returns_opt_pair {
        return None;
    }
    Some((seed_expr, step_expr))
}

enum StreamStageAst<'a> {
    Map(&'a Expr),
    Filter(&'a Expr),
    MapI(&'a Expr),
    FlatMap(&'a Expr),
}

enum LoweredStage<'a> {
    Map(StreamFn<'a>),
    Filter(StreamFn<'a>),
    MapI(StreamFn<'a>, Local),
    FlatMap(StreamFn<'a>),
}

/// Peel chained pure array producers (`map`, `filter`, `mapi`, `flat_map`,
/// `zip`, `unfold`) off a receiver expression, returning the innermost source
/// and the producer stages in evaluation order (innermost first).
fn peel_stream_chain<'a>(
    ir: &Ir,
    mut expr: &'a Expr,
) -> (StreamSource<'a>, Vec<StreamStageAst<'a>>) {
    let mut rev_stages = Vec::new();
    loop {
        let ExprKind::Call(call) = expr.kind() else {
            break;
        };
        let ExprKind::Access(Access::Dot {
            left,
            right,
            kind: AccessKind::Direct,
        }) = call.left.kind()
        else {
            break;
        };
        if left.taints_chain()
            || ir.resolutions.self_place_mints.contains_key(&expr.id())
            || call.arguments.len() != 1
            || call.arguments[0].name.is_some()
        {
            break;
        }
        let Some(&dec) = ir.resolutions.node_decs.get(&call.left.id()) else {
            break;
        };
        let ResolvedDeclKind::Item {
            native: Some(nid),
            takes_self: true,
            ..
        } = ir.resolutions.decs[dec].kind
        else {
            break;
        };
        match ir.intrinsics.get(&nid).copied() {
            Some(api::Intrinsic::Map) => {
                rev_stages.push(StreamStageAst::Map(&call.arguments[0].value));
                expr = left;
            }
            Some(api::Intrinsic::Filter) => {
                rev_stages.push(StreamStageAst::Filter(&call.arguments[0].value));
                expr = left;
            }
            Some(api::Intrinsic::MapI) => {
                rev_stages.push(StreamStageAst::MapI(&call.arguments[0].value));
                expr = left;
            }
            Some(api::Intrinsic::FlatMap) => {
                rev_stages.push(StreamStageAst::FlatMap(&call.arguments[0].value));
                expr = left;
            }
            None if right.as_ident().is_some_and(|i| i.lexeme == "zip")
                && call.arguments.len() == 1
                && matches!(ir.resolutions.node_ty(&left.id()), Some(Ty::Array(_, _)))
                && matches!(
                    ir.resolutions.node_ty(&call.arguments[0].value.id()),
                    Some(Ty::Array(_, _))
                ) =>
            {
                rev_stages.reverse();
                return (
                    StreamSource::Zip(left, &call.arguments[0].value),
                    rev_stages,
                );
            }
            _ => break,
        }
    }
    rev_stages.reverse();
    if let Some((seed, step)) = match_unfold_call(ir, expr) {
        return (StreamSource::Unfold(seed, step), rev_stages);
    }
    (StreamSource::Array(expr), rev_stages)
}

fn emit_zip_walk(
    ir: &mut Ir,
    a: InstId,
    b: InstId,
    per_elem: impl FnOnce(&mut Ir, InstId, BlockId),
) -> BlockId {
    let header = ir.push_block("zip_header");
    let latch = ir.push_block("zip_latch");
    let empty = ir.push_block("zip_empty");
    let exit = ir.push_block("zip_exit");
    let len_ok = ir.push_block("zip_len_ok");
    let len_fail = ir.push_block("zip_len_fail");

    // Equal-length invariant enforced even if reached past static proof; never silently truncate.
    // r[impl lina.zip.no-silent-truncation]
    let len_a = ir.current().len(a);
    let len_b = ir.current().len(b);
    let eq_lens = ir
        .current()
        .bin(BinOp::Identity, len_a, len_b, OperandKind::Int);
    ir.current().jump_if_false(eq_lens, len_fail);
    ir.current().jump(len_ok);

    ir.target(len_fail);
    ir.current().panic();

    ir.target(len_ok);
    let idx = ir.synthetic_local("$zip_idx");
    let zero = ir.current().constant(0);
    ir.current().set_local(idx, zero);
    let entered = ir
        .current()
        .bin(BinOp::LessThan, zero, len_a, OperandKind::Int);
    ir.current().jump_if_false(entered, empty);
    ir.current().jump(header);

    ir.target(empty);
    ir.current().jump(exit);

    ir.target(header);
    let i = ir.current().get_local(idx);
    let ea = ir.current().get_index(a, i, AccessKind::Direct);
    let eb = ir.current().get_index(b, i, AccessKind::Direct);
    let pair = ir.current().new_array();
    ir.current().push(pair, ea);
    ir.current().push(pair, eb);
    per_elem(ir, pair, latch);
    let capped = matches!(
        ir.current_body()
            .current_stream()
            .last()
            .map(|iid| &ir.current_body().instructions[*iid]),
        Some(Inst::Jump { .. } | Inst::Return { .. } | Inst::Switch { .. })
    );
    if !capped {
        ir.current().jump(latch);
    }

    ir.target(latch);
    let i = ir.current().get_local(idx);
    ir.current().for_next(i, len_a, header);
    ir.current().jump(exit);

    exit
}

fn all_tails_unfold_opt_pair(ir: &Ir, expr: &Expr) -> bool {
    match expr.kind() {
        ExprKind::Grouping(g) => all_tails_unfold_opt_pair(ir, &g.inner),
        ExprKind::Block(b) => b
            .yielded_expr
            .as_ref()
            .is_some_and(|y| all_tails_unfold_opt_pair(ir, y)),
        ExprKind::If(i) => {
            all_tails_unfold_opt_pair(ir, &i.main_body)
                && i.else_expr
                    .as_ref()
                    .is_some_and(|e| all_tails_unfold_opt_pair(ir, e))
        }
        ExprKind::Match(m) => {
            !m.cases.is_empty()
                && m.cases
                    .iter()
                    .all(|c| all_tails_unfold_opt_pair(ir, c.body()))
        }
        ExprKind::Literal(Literal::Null) => true,
        ExprKind::Literal(Literal::Tuple(es)) => {
            es.len() == 2 && matches!(ir.resolutions.node_ty(&expr.id()), Some(Ty::Tuple(_)))
        }
        _ => false,
    }
}

fn emit_unfold_step_expr(
    ir: &mut Ir,
    expr: &Expr,
    item_loc: Local,
    state_loc: Local,
    body_blk: BlockId,
    exit_blk: BlockId,
) {
    ir.with_loc(expr.location(), |ir| match expr.kind() {
        ExprKind::Grouping(g) => {
            emit_unfold_step_expr(ir, &g.inner, item_loc, state_loc, body_blk, exit_blk)
        }
        ExprKind::Block(blk) => {
            for stmt in &blk.body {
                if ir.stmt(stmt).is_none() {
                    return;
                }
            }
            if let Some(y) = &blk.yielded_expr {
                emit_unfold_step_expr(ir, y, item_loc, state_loc, body_blk, exit_blk);
            }
        }
        ExprKind::If(if_expr) => {
            let then_block = ir.push_block("unfold_then");
            let else_block = ir.push_block("unfold_else");
            let cond = if let Some(binding) = if_expr.binding.as_ref() {
                let Some(val) = if_expr.condition.lower(ir) else {
                    return;
                };
                if ir
                    .test_binding(binding, if_expr.condition.id(), val, else_block)
                    .is_none()
                {
                    return;
                }
                ir.current().constant(true)
            } else {
                let Some(c) = if_expr.condition.lower(ir) else {
                    return;
                };
                c
            };
            ir.in_current(|b| {
                b.jump_if_false(cond, else_block);
                b.jump(then_block);
            });
            ir.target(then_block);
            emit_unfold_step_expr(
                ir,
                &if_expr.main_body,
                item_loc,
                state_loc,
                body_blk,
                exit_blk,
            );
            ir.target(else_block);
            if let Some(else_e) = if_expr.else_expr.as_ref() {
                emit_unfold_step_expr(ir, else_e, item_loc, state_loc, body_blk, exit_blk);
            } else {
                ir.current().jump(exit_blk);
            }
        }
        ExprKind::Match(m) => {
            let _ = emit_match_dispatch(m, ir, |ir, branch| match branch {
                Some(body) => {
                    emit_unfold_step_expr(ir, body, item_loc, state_loc, body_blk, exit_blk)
                }
                None => {
                    if m.panic_terminator {
                        ir.current().panic();
                    } else {
                        ir.current().jump(exit_blk);
                    }
                }
            });
        }
        ExprKind::Literal(Literal::Null) => {
            ir.current().jump(exit_blk);
        }
        ExprKind::Literal(Literal::Tuple(es)) if es.len() == 2 => {
            let Some(item_v) = es[0].lower(ir) else {
                return;
            };
            let Some(next_v) = es[1].lower(ir) else {
                return;
            };
            ir.current().set_local(item_loc, item_v);
            ir.current().set_local(state_loc, next_v);
            ir.current().jump(body_blk);
        }
        _ => unreachable!("all_tails_unfold_opt_pair pre-checked null or 2-tuple literal"),
    });
}

fn emit_unfold_walk(
    ir: &mut Ir,
    seed: InstId,
    step: StreamFn<'_>,
    per_elem: impl FnOnce(&mut Ir, InstId, BlockId),
) -> BlockId {
    let header = ir.push_block("unfold_header");
    let body = ir.push_block("unfold_body");
    let latch = ir.push_block("unfold_latch");
    let exit = ir.push_block("unfold_exit");

    let cur = ir.synthetic_local("$unfold_cur");
    let item_loc = ir.synthetic_local("$unfold_item");
    ir.current().set_local(cur, seed);
    ir.current().jump(header);

    ir.target(header);
    let s = ir.current().get_local(cur);
    let scalarized = if let StreamFn::Inlined(cl) = step
        && all_tails_unfold_opt_pair(ir, &cl.body)
    {
        let param_dec = ir.node_dec(cl.parameters[0].left.id());
        ir.inlined_depth += 1;
        ir.bind_binding(param_dec, s);
        emit_unfold_step_expr(ir, &cl.body, item_loc, cur, body, exit);
        ir.inlined_depth -= 1;
        true
    } else {
        false
    };

    if !scalarized {
        if let Some(pair) = call_stream_fn(ir, step, &[s]) {
            let unpack = ir.push_block("unfold_unpack");
            ir.current().jump_if_null(pair, exit);
            ir.current().jump(unpack);

            ir.target(unpack);
            let zero = ir.current().constant(0);
            let one = ir.current().constant(1);
            let item = ir.current().get_index(pair, zero, AccessKind::Direct);
            let next = ir.current().get_index(pair, one, AccessKind::Direct);
            ir.current().set_local(item_loc, item);
            ir.current().set_local(cur, next);
            ir.current().jump(body);
        }
    }

    ir.target(body);
    let elem = ir.current().get_local(item_loc);
    per_elem(ir, elem, latch);
    let capped = matches!(
        ir.current_body()
            .current_stream()
            .last()
            .map(|iid| &ir.current_body().instructions[*iid]),
        Some(Inst::Jump { .. } | Inst::Return { .. } | Inst::Switch { .. })
    );
    if !capped {
        ir.current().jump(latch);
    }

    ir.target(latch);
    ir.current().jump(header);

    exit
}

fn emit_stream_stages(
    stages: &[LoweredStage<'_>],
    ir: &mut Ir,
    elem: InstId,
    latch: BlockId,
    consume: &mut dyn FnMut(&mut Ir, InstId, BlockId),
) {
    let Some((first, rest)) = stages.split_first() else {
        consume(ir, elem, latch);
        return;
    };
    match *first {
        LoweredStage::Map(f) => {
            let Some(mapped) = call_stream_fn(ir, f, &[elem]) else {
                return;
            };
            emit_stream_stages(rest, ir, mapped, latch, consume);
        }
        LoweredStage::Filter(pred) => {
            let Some(keep) = call_stream_fn(ir, pred, &[elem]) else {
                return;
            };
            let pass = ir.push_block("fuse_pass");
            ir.current().jump_if_false(keep, latch);
            ir.current().jump(pass);
            ir.target(pass);
            emit_stream_stages(rest, ir, elem, latch, consume);
        }
        LoweredStage::MapI(f, idx_loc) => {
            let i = ir.current().get_local(idx_loc);
            let Some(mapped) = call_stream_fn(ir, f, &[i, elem]) else {
                return;
            };
            let i2 = ir.current().get_local(idx_loc);
            let one = ir.current().constant(1);
            let next_i = ir.current().bin(BinOp::Add, i2, one, OperandKind::Int);
            ir.current().set_local(idx_loc, next_i);
            emit_stream_stages(rest, ir, mapped, latch, consume);
        }
        LoweredStage::FlatMap(f) => {
            let Some(inner) = call_stream_fn(ir, f, &[elem]) else {
                return;
            };
            let inner_exit = emit_array_walk(ir, inner, |ir, ielem, _ii, inner_latch| {
                emit_stream_stages(rest, ir, ielem, inner_latch, consume);
            });
            ir.target(inner_exit);
        }
    }
}

/// Fuse a chain of array producers (`map`/`filter`/`mapi`/`flat_map`/`zip`)
/// directly into a consuming higher-order array intrinsic (`fold`/`foldi`/
/// `find`/`any`/`all`/`map`/`filter`/`flat_map`/`mapi`) with zero intermediate
/// array allocations, and inline literal stage/consumer closures directly into
/// the loop body. Returns `None` when there is nothing to fuse or inline.
fn try_emit_fused_pipeline(
    ir: &mut Ir,
    consumer: api::Intrinsic,
    receiver: &Expr,
    fn_ty: &FnHeader,
    defaults: &[Option<parse::Literal>],
    arguments: &[parse::Argument],
) -> Option<Option<InstId>> {
    if !fusion_enabled() || !is_fusible_consumer(consumer) {
        return None;
    }
    let (source, ast_stages) = peel_stream_chain(ir, receiver);

    // Map consumer's non-self arguments to slots first (without lowering yet)
    // so we know whether the consumer callback itself is an inlinable closure.
    let start = fn_ty.is_method as usize;
    let param_count = fn_ty.parameters.len();
    let (cb_rel_slot, cb_arity) = consumer_callback_slot(consumer);
    let cb_abs_slot = start + cb_rel_slot;
    let mut arg_exprs: Vec<Option<&Expr>> = vec![None; param_count];
    let mut cursor = start;
    for arg in arguments {
        let slot = match &arg.name {
            Some(name) => fn_ty
                .parameters
                .iter()
                .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))
                .expect("solver validated this named arg maps to a slot"),
            None => {
                let s = cursor;
                cursor += 1;
                s
            }
        };
        arg_exprs[slot] = Some(&arg.value);
    }
    let consumer_inlinable = arg_exprs.get(cb_abs_slot).and_then(|o| *o).is_some_and(
        |e| matches!(e.kind(), ExprKind::Closure(cl) if can_inline_closure(ir, cl, cb_arity)),
    );

    if ast_stages.is_empty() && matches!(source, StreamSource::Array(_)) && !consumer_inlinable {
        return None;
    }

    // r[impl lina.array.view]
    // A literal creates a fresh buffer that cannot escape before the map.
    // Only a chain of one-to-one stages can overwrite its input lane.
    let reuse = matches!(consumer, api::Intrinsic::Map)
        && ast_stages
            .iter()
            .all(|s| matches!(s, StreamStageAst::Map(_)))
        && matches!(&source, StreamSource::Array(e)
            if (matches!(e.kind(), ExprKind::Literal(Literal::Array(_))) || ir.final_arrays.contains(&e.id()))
            && matches!(ir.resolutions.node_ty(&e.id()), Some(Ty::Array(t, _))
                if matches!(**t, Ty::Int | Ty::Float | Ty::Bool)
                && matches!(arg_exprs[cb_abs_slot].map(|e| e.kind()), Some(ExprKind::Closure(cl))
                    if ir.resolutions.node_ty(&cl.body.id()) == Some(t.as_ref()))));

    // Lower unary lifted scalar calls (`add1(xs)`, `f(g(xs))`) and pure numeric `.map`
    // chains into a single O(1)-dispatch `BulkEval` op when every stage is pure scalar math.
    if matches!(consumer, api::Intrinsic::Map)
        && ast_stages
            .iter()
            .all(|s| matches!(s, StreamStageAst::Map(_)))
        && let StreamSource::Array(src_expr) = source
        && let Some(consumer_cb) = arg_exprs.get(cb_abs_slot).and_then(|o| *o)
    {
        let stage_cbs: Vec<&Expr> = ast_stages
            .iter()
            .map(|s| match s {
                StreamStageAst::Map(cb) => *cb,
                _ => unreachable!(),
            })
            .collect();
        if let Some(bulk) =
            super::bulk::try_lower_bulk_map(ir, src_expr, &stage_cbs, consumer_cb, reuse)
        {
            return Some(Some(bulk));
        }
    }

    // Lower source, non-inlined stage closures, and consumer arguments once
    // before the fused loop in left-to-right source order.
    let lowered_source = match source {
        StreamSource::Array(e) => match e.lower(ir) {
            Some(v) => LoweredSource::Array(v),
            None => return Some(None),
        },
        StreamSource::Zip(a, b) => {
            let Some(va) = a.lower(ir) else {
                return Some(None);
            };
            let Some(vb) = b.lower(ir) else {
                return Some(None);
            };
            LoweredSource::Zip(va, vb)
        }
        StreamSource::Unfold(seed, step) => {
            let Some(sv) = seed.lower(ir) else {
                return Some(None);
            };
            let Some(sf) = lower_stream_fn(ir, step, 1) else {
                return Some(None);
            };
            LoweredSource::Unfold(sv, sf)
        }
    };

    let mut stages = Vec::with_capacity(ast_stages.len());
    for st in ast_stages {
        match st {
            StreamStageAst::Map(f) => {
                let Some(fv) = lower_stream_fn(ir, f, 1) else {
                    return Some(None);
                };
                stages.push(LoweredStage::Map(fv));
            }
            StreamStageAst::Filter(p) => {
                let Some(pv) = lower_stream_fn(ir, p, 1) else {
                    return Some(None);
                };
                stages.push(LoweredStage::Filter(pv));
            }
            StreamStageAst::MapI(f) => {
                let Some(fv) = lower_stream_fn(ir, f, 2) else {
                    return Some(None);
                };
                let idx_loc = ir.synthetic_local("$fuse_mapi_idx");
                let zero = ir.current().constant(0);
                ir.current().set_local(idx_loc, zero);
                stages.push(LoweredStage::MapI(fv, idx_loc));
            }
            StreamStageAst::FlatMap(f) => {
                let Some(fv) = lower_stream_fn(ir, f, 1) else {
                    return Some(None);
                };
                stages.push(LoweredStage::FlatMap(fv));
            }
        }
    }

    // Lower consumer arguments in source order; keep the callback as `StreamFn`
    // so literal closures inline without `MakeClosure` or `Call`.
    let mut lowered_vals: Vec<Option<InstId>> = vec![None; param_count];
    let mut lowered_cb: Option<StreamFn<'_>> = None;
    let mut cursor = start;
    for arg in arguments {
        let slot = match &arg.name {
            Some(name) => fn_ty
                .parameters
                .iter()
                .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))
                .expect("solver validated this named arg maps to a slot"),
            None => {
                let s = cursor;
                cursor += 1;
                s
            }
        };
        if slot == cb_abs_slot {
            let Some(sf) = lower_stream_fn(ir, &arg.value, cb_arity) else {
                return Some(None);
            };
            lowered_cb = Some(sf);
        } else {
            let Some(v) = arg.value.lower(ir) else {
                return Some(None);
            };
            lowered_vals[slot] = Some(v);
        }
    }
    let arg_val = |ir: &mut Ir, rel: usize| -> InstId {
        let abs = start + rel;
        match lowered_vals[abs] {
            Some(inst) => inst,
            None => {
                let lit = defaults
                    .get(abs)
                    .cloned()
                    .flatten()
                    .unwrap_or(parse::Literal::Null);
                let constant = Constant::from_literal(ir, lit);
                ir.current().constant(constant)
            }
        }
    };
    let cb = lowered_cb.unwrap_or_else(|| StreamFn::Value(arg_val(ir, cb_rel_slot)));

    let run_walk = |ir: &mut Ir, consume: &mut dyn FnMut(&mut Ir, InstId, BlockId)| -> BlockId {
        match lowered_source {
            LoweredSource::Array(arr) => emit_array_walk(ir, arr, |ir, elem, _i, latch| {
                emit_stream_stages(&stages, ir, elem, latch, consume);
            }),
            LoweredSource::Zip(a, b) => emit_zip_walk(ir, a, b, |ir, pair, latch| {
                emit_stream_stages(&stages, ir, pair, latch, consume);
            }),
            LoweredSource::Unfold(seed, step) => {
                emit_unfold_walk(ir, seed, step, |ir, elem, latch| {
                    emit_stream_stages(&stages, ir, elem, latch, consume);
                })
            }
        }
    };

    let result = match consumer {
        api::Intrinsic::Map if reuse => {
            let LoweredSource::Array(out) = lowered_source else {
                unreachable!()
            };
            let exit = emit_array_walk(ir, out, |ir, elem, i, latch| {
                emit_stream_stages(&stages, ir, elem, latch, &mut |ir, lane, _| {
                    if let Some(mapped) = call_stream_fn(ir, cb, &[lane]) {
                        ir.current().set_index(out, i, mapped);
                    }
                });
            });
            ir.target(exit);
            out
        }
        api::Intrinsic::Map => {
            let out = ir.current().new_array();
            let exit = run_walk(ir, &mut |ir, elem, _latch| {
                let Some(mapped) = call_stream_fn(ir, cb, &[elem]) else {
                    return;
                };
                ir.current().push(out, mapped);
            });
            ir.target(exit);
            out
        }
        api::Intrinsic::Filter => {
            let out = ir.current().new_array();
            let exit = run_walk(ir, &mut |ir, elem, latch| {
                let Some(keep) = call_stream_fn(ir, cb, &[elem]) else {
                    return;
                };
                ir.current().jump_if_false(keep, latch);
                ir.current().push(out, elem);
            });
            ir.target(exit);
            out
        }
        api::Intrinsic::Fold => {
            let init = arg_val(ir, 0);
            let acc = ir.synthetic_local("$fold_acc");
            ir.current().set_local(acc, init);
            let exit = run_walk(ir, &mut |ir, elem, _latch| {
                let cur = ir.current().get_local(acc);
                let Some(next) = call_stream_fn(ir, cb, &[cur, elem]) else {
                    return;
                };
                ir.current().set_local(acc, next);
            });
            ir.target(exit);
            ir.current().get_local(acc)
        }
        api::Intrinsic::FoldI => {
            let init = arg_val(ir, 0);
            let acc = ir.synthetic_local("$fold_acc");
            ir.current().set_local(acc, init);
            let fidx = ir.synthetic_local("$fuse_foldi_idx");
            let zero = ir.current().constant(0);
            ir.current().set_local(fidx, zero);
            let exit = run_walk(ir, &mut |ir, elem, _latch| {
                let i = ir.current().get_local(fidx);
                let cur = ir.current().get_local(acc);
                let Some(next) = call_stream_fn(ir, cb, &[i, cur, elem]) else {
                    return;
                };
                ir.current().set_local(acc, next);
                let i2 = ir.current().get_local(fidx);
                let one = ir.current().constant(1);
                let next_i = ir.current().bin(BinOp::Add, i2, one, OperandKind::Int);
                ir.current().set_local(fidx, next_i);
            });
            ir.target(exit);
            ir.current().get_local(acc)
        }
        api::Intrinsic::MapI => {
            let out = ir.current().new_array();
            let midx = ir.synthetic_local("$fuse_c_mapi_idx");
            let zero = ir.current().constant(0);
            ir.current().set_local(midx, zero);
            let exit = run_walk(ir, &mut |ir, elem, _latch| {
                let i = ir.current().get_local(midx);
                let Some(mapped) = call_stream_fn(ir, cb, &[i, elem]) else {
                    return;
                };
                ir.current().push(out, mapped);
                let i2 = ir.current().get_local(midx);
                let one = ir.current().constant(1);
                let next_i = ir.current().bin(BinOp::Add, i2, one, OperandKind::Int);
                ir.current().set_local(midx, next_i);
            });
            ir.target(exit);
            out
        }
        api::Intrinsic::FlatMap => {
            let out = ir.current().new_array();
            let exit = run_walk(ir, &mut |ir, elem, _latch| {
                let Some(inner) = call_stream_fn(ir, cb, &[elem]) else {
                    return;
                };
                let inner_exit = emit_array_walk(ir, inner, |ir, ielem, _ii, _ilatch| {
                    ir.current().push(out, ielem);
                });
                ir.target(inner_exit);
            });
            ir.target(exit);
            out
        }
        api::Intrinsic::Find => {
            let merge = ir.push_block("find_merge");
            let mut branches = Vec::new();
            let exit = run_walk(ir, &mut |ir, elem, latch| {
                let Some(hit) = call_stream_fn(ir, cb, &[elem]) else {
                    return;
                };
                let found = ir.push_block("find_hit");
                ir.current().jump_if_false(hit, latch);
                ir.current().jump(found);
                ir.target(found);
                let end = ir.current_block_id();
                ir.current().jump(merge);
                branches.push((end, elem));
            });
            ir.target(exit);
            let null = ir.current().constant(Constant::Null);
            let end = ir.current_block_id();
            ir.current().jump(merge);
            branches.push((end, null));
            merge_branches(ir, merge, branches).expect("find always emits hit and exhausted edges")
        }
        api::Intrinsic::Any => {
            let merge = ir.push_block("any_merge");
            let mut branches = Vec::new();
            let exit = run_walk(ir, &mut |ir, elem, latch| {
                let Some(hit) = call_stream_fn(ir, cb, &[elem]) else {
                    return;
                };
                let found = ir.push_block("any_hit");
                ir.current().jump_if_false(hit, latch);
                ir.current().jump(found);
                ir.target(found);
                let yes = ir.current().constant(true);
                let end = ir.current_block_id();
                ir.current().jump(merge);
                branches.push((end, yes));
            });
            ir.target(exit);
            let no = ir.current().constant(false);
            let end = ir.current_block_id();
            ir.current().jump(merge);
            branches.push((end, no));
            merge_branches(ir, merge, branches).expect("any always emits hit and exhausted edges")
        }
        api::Intrinsic::All => {
            let miss = ir.push_block("all_miss");
            let merge = ir.push_block("all_merge");
            let mut branches = Vec::new();
            let exit = run_walk(ir, &mut |ir, elem, _latch| {
                let Some(ok) = call_stream_fn(ir, cb, &[elem]) else {
                    return;
                };
                ir.current().jump_if_false(ok, miss);
            });
            ir.target(miss);
            let no = ir.current().constant(false);
            let end = ir.current_block_id();
            ir.current().jump(merge);
            branches.push((end, no));
            ir.target(exit);
            let yes = ir.current().constant(true);
            let end = ir.current_block_id();
            ir.current().jump(merge);
            branches.push((end, yes));
            merge_branches(ir, merge, branches).expect("all always emits miss and exhausted edges")
        }
        _ => unreachable!("is_fusible_consumer checked above"),
    };

    Some(Some(result))
}

enum TailState {
    Single { dec: DecId },
    TupleSra { locals: Vec<Local> },
}

struct TailRecurseCtx {
    next_layout: AdtId,
    done_layout: AdtId,
    loop_head: BlockId,
    loop_exit: BlockId,
    state: TailState,
    done_branches: Vec<(BlockId, InstId)>,
}

fn dec_used_in_tail(ir: &Ir, target: DecId, stmts: &[Stmt], yielded: Option<&Expr>) -> bool {
    struct Used<'a> {
        ir: &'a Ir,
        target: DecId,
        used: bool,
    }
    impl parse::Visitor for Used<'_> {
        fn ident(&mut self, ident: &Ident) {
            if self.ir.try_node_dec(ident.id) == Some(self.target) {
                self.used = true;
            }
        }
        fn expr(&mut self, e: &Expr) {
            if self.ir.try_node_dec(e.id()) == Some(self.target) {
                self.used = true;
            }
        }
    }
    let mut u = Used {
        ir,
        target,
        used: false,
    };
    parse::walk_stmts(stmts, &mut u);
    if let Some(y) = yielded {
        parse::walk_expr(y, &mut u);
    }
    u.used
}

fn ctor_layout(ir: &Ir, callee: &Expr) -> Option<AdtId> {
    match ir.resolutions.node_ty(&callee.id()) {
        Some(Ty::Adt(l, _) | Ty::Identity(l, _)) => Some(*l),
        Some(Ty::Fn(h)) if h.is_ctor => match h.return_ty.as_ref() {
            Ty::Adt(l, _) | Ty::Identity(l, _) => Some(*l),
            _ => None,
        },
        _ => None,
    }
}

fn all_tails_tuple_next_or_done(
    ir: &Ir,
    expr: &Expr,
    next_layout: AdtId,
    done_layout: AdtId,
    arity: usize,
) -> bool {
    match expr.kind() {
        ExprKind::Grouping(g) => {
            all_tails_tuple_next_or_done(ir, &g.inner, next_layout, done_layout, arity)
        }
        ExprKind::Block(b) => b
            .yielded_expr
            .as_ref()
            .is_some_and(|y| all_tails_tuple_next_or_done(ir, y, next_layout, done_layout, arity)),
        ExprKind::If(i) => {
            all_tails_tuple_next_or_done(ir, &i.main_body, next_layout, done_layout, arity)
                && i.else_expr.as_ref().is_some_and(|e| {
                    all_tails_tuple_next_or_done(ir, e, next_layout, done_layout, arity)
                })
        }
        ExprKind::Match(m) => {
            !m.cases.is_empty()
                && m.cases.iter().all(|c| {
                    all_tails_tuple_next_or_done(ir, c.body(), next_layout, done_layout, arity)
                })
        }
        ExprKind::Call(c) if c.arguments.len() == 1 && c.arguments[0].name.is_none() => {
            match ctor_layout(ir, &c.left) {
                Some(l) if l == done_layout => true,
                Some(l) if l == next_layout => {
                    let arg = &c.arguments[0].value;
                    matches!(arg.kind(), ExprKind::Literal(Literal::Tuple(es)) if es.len() == arity)
                        && matches!(ir.resolutions.node_ty(&arg.id()), Some(Ty::Tuple(_)))
                }
                _ => false,
            }
        }
        _ => false,
    }
}

fn emit_tail_recurse_expr(ir: &mut Ir, expr: &Expr, ctx: &mut TailRecurseCtx) {
    ir.with_loc(expr.location(), |ir| match expr.kind() {
        ExprKind::Grouping(g) => emit_tail_recurse_expr(ir, &g.inner, ctx),
        ExprKind::Block(blk) => {
            for stmt in &blk.body {
                if ir.stmt(stmt).is_none() {
                    return;
                }
            }
            if let Some(y) = &blk.yielded_expr {
                emit_tail_recurse_expr(ir, y, ctx);
            }
        }
        ExprKind::If(if_expr) => {
            let then_block = ir.push_block("tr_then");
            let else_block = ir.push_block("tr_else");
            let cond = if let Some(binding) = if_expr.binding.as_ref() {
                let Some(val) = if_expr.condition.lower(ir) else {
                    return;
                };
                if ir
                    .test_binding(binding, if_expr.condition.id(), val, else_block)
                    .is_none()
                {
                    return;
                }
                ir.current().constant(true)
            } else {
                let Some(c) = if_expr.condition.lower(ir) else {
                    return;
                };
                c
            };
            ir.in_current(|b| {
                b.jump_if_false(cond, else_block);
                b.jump(then_block);
            });

            ir.target(then_block);
            emit_tail_recurse_expr(ir, &if_expr.main_body, ctx);

            ir.target(else_block);
            if let Some(else_e) = if_expr.else_expr.as_ref() {
                emit_tail_recurse_expr(ir, else_e, ctx);
            } else {
                ir.current().panic();
            }
        }
        ExprKind::Match(m) => {
            let _ = emit_match_dispatch(m, ir, |ir, branch| match branch {
                Some(body) => emit_tail_recurse_expr(ir, body, ctx),
                None => {
                    ir.current().panic();
                }
            });
        }
        ExprKind::Call(c)
            if c.arguments.len() == 1
                && c.arguments[0].name.is_none()
                && ctor_layout(ir, &c.left)
                    .is_some_and(|l| l == ctx.next_layout || l == ctx.done_layout) =>
        {
            let layout = ctor_layout(ir, &c.left).unwrap();
            let arg = &c.arguments[0].value;
            if layout == ctx.done_layout {
                let Some(val) = arg.lower(ir) else {
                    return;
                };
                let end = ir.current_block_id();
                ir.current().jump(ctx.loop_exit);
                ctx.done_branches.push((end, val));
            } else {
                match &ctx.state {
                    TailState::TupleSra { locals } => {
                        let ExprKind::Literal(Literal::Tuple(elems)) = arg.kind() else {
                            unreachable!("SRA pre-checked tuple literal in Recur::Next")
                        };
                        let mut next_vals = Vec::with_capacity(elems.len());
                        for e in elems {
                            let Some(v) = e.lower(ir) else {
                                return;
                            };
                            next_vals.push(v);
                        }
                        for (&loc, val) in locals.iter().zip(next_vals) {
                            ir.current().set_local(loc, val);
                        }
                        ir.current().jump(ctx.loop_head);
                    }
                    TailState::Single { dec } => {
                        let Some(val) = arg.lower(ir) else {
                            return;
                        };
                        ir.bind_binding(*dec, val);
                        ir.current().jump(ctx.loop_head);
                    }
                }
            }
        }
        _ => {
            // Non-literal `Recur` tail expression (non-SRA mode only): inspect tag.
            let TailState::Single { dec } = ctx.state else {
                unreachable!("SRA pre-checked all tails are Recur::Next(tuple) or Recur::Done")
            };
            let Some(val) = expr.lower(ir) else {
                return;
            };
            let is_next = ir.current().is_instance(val, ctx.next_layout);
            let next_blk = ir.push_block("tr_next");
            let done_blk = ir.push_block("tr_done");
            ir.current().jump_if_false(is_next, done_blk);
            ir.current().jump(next_blk);

            ir.target(next_blk);
            let next_state = ir.current().get_field(val, 0, AccessKind::Direct);
            ir.bind_binding(dec, next_state);
            ir.current().jump(ctx.loop_head);

            ir.target(done_blk);
            let result = ir.current().get_field(val, 0, AccessKind::Direct);
            let end = ir.current_block_id();
            ir.current().jump(ctx.loop_exit);
            ctx.done_branches.push((end, result));
        }
    });
}

/// Lower `tail_recurse(seed, |st| body)` directly into an inlined loop with
/// zero closure calls and zero `Recur::Next`/`Recur::Done` allocations. When
/// `seed` is a tuple literal unpacked immediately via `let (a, b, ...) = st;`
/// and every `Recur::Next` supplies a matching tuple literal, scalar-replace
/// the tuple into separate locals so the loop also allocates zero tuples.
fn try_emit_fused_tail_recurse(
    ir: &mut Ir,
    callee_dec: DecId,
    fn_ty: &FnHeader,
    arguments: &[parse::Argument],
) -> Option<Option<InstId>> {
    if !fusion_enabled()
        || fn_ty.is_method
        || fn_ty.parameters.len() != 2
        || arguments.len() != 2
        || ir.resolutions.decs[callee_dec].name != "tail_recurse"
    {
        return None;
    }

    // Map positional or named arguments to `(seed_expr, step_expr)`.
    let mut slots: [Option<&Expr>; 2] = [None, None];
    let mut cursor = 0;
    for arg in arguments {
        let slot = match &arg.name {
            Some(name) => fn_ty
                .parameters
                .iter()
                .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))?,
            None => {
                let s = cursor;
                cursor += 1;
                s
            }
        };
        if slot >= 2 {
            return None;
        }
        slots[slot] = Some(&arg.value);
    }
    let (seed_expr, step_expr) = (slots[0]?, slots[1]?);

    let ExprKind::Closure(cl) = step_expr.kind() else {
        return None;
    };
    if !can_inline_closure(ir, cl, 1) {
        return None;
    }

    // Verify `step` returns `Recur<S, R>` with `Next(1)` and `Done(1)` variants.
    let Ty::Fn(step_fn) = ir.resolutions.node_ty(&step_expr.id())? else {
        return None;
    };
    let recur_adt = match step_fn.return_ty.as_ref() {
        Ty::Adt(adt, args) | Ty::Identity(adt, args) if args.len() == 2 => *adt,
        _ => return None,
    };
    if ir.resolutions.adts[recur_adt].name != "Recur" {
        return None;
    }
    let mut next_layout = None;
    let mut done_layout = None;
    for (_, dec) in ir.resolutions.decs.iter() {
        if let ResolvedDeclKind::Variant { parent, layout } = dec.kind
            && parent == recur_adt
            && ir.resolutions.adts[layout].fields.len() == 1
        {
            let short = dec.name.rsplit("::").next().unwrap_or(&dec.name);
            if short == "Next" {
                next_layout = Some(layout);
            } else if short == "Done" {
                done_layout = Some(layout);
            }
        }
    }
    let (next_layout, done_layout) = (next_layout?, done_layout?);

    let param_dec = ir.node_dec(cl.parameters[0].left.id());

    // Check Tuple Scalar Replacement (SRA) eligibility:
    // `tail_recurse((s0, ..., sk), |st| { let (a0, ..., ak) = st; ... })`
    let sra_plan: Option<(&[Expr], Vec<DecId>, &[Stmt], &Expr)> = (|| {
        let ExprKind::Literal(Literal::Tuple(seed_elems)) = seed_expr.kind() else {
            return None;
        };
        if seed_elems.len() < 2
            || !matches!(ir.resolutions.node_ty(&seed_expr.id()), Some(Ty::Tuple(_)))
        {
            return None;
        }
        let ExprKind::Block(blk) = cl.body.kind() else {
            return None;
        };
        let (first_stmt, rest_stmts) = blk.body.split_first()?;
        let yielded = blk.yielded_expr.as_ref()?;
        let StmtKind::Let(let_stmt) = first_stmt.kind() else {
            return None;
        };
        if let_stmt.else_branch.is_some()
            || !matches!(let_stmt.right.kind(), ExprKind::Ident(_))
            || ir.try_node_dec(let_stmt.right.id()) != Some(param_dec)
        {
            return None;
        }
        let PatKind::Tuple(sub_pats) = let_stmt.left.kind() else {
            return None;
        };
        if sub_pats.len() != seed_elems.len() {
            return None;
        }
        let mut sub_decs = Vec::with_capacity(sub_pats.len());
        for p in sub_pats {
            if !matches!(p.kind(), PatKind::Ident(_)) {
                return None;
            }
            let d = ir.try_node_dec(p.id())?;
            if ir.is_cell(d) {
                return None;
            }
            sub_decs.push(d);
        }
        if dec_used_in_tail(ir, param_dec, rest_stmts, Some(yielded)) {
            return None;
        }
        if !all_tails_tuple_next_or_done(ir, yielded, next_layout, done_layout, seed_elems.len()) {
            return None;
        }
        Some((seed_elems.as_slice(), sub_decs, rest_stmts, yielded))
    })();

    let loop_head = ir.push_block("tr_head");
    let loop_exit = ir.push_block("tr_exit");

    if let Some((seed_elems, sub_decs, rest_stmts, yielded)) = sra_plan {
        let mut seed_vals = Vec::with_capacity(seed_elems.len());
        for e in seed_elems {
            let Some(v) = e.lower(ir) else {
                return Some(None);
            };
            seed_vals.push(v);
        }
        let locals: Vec<Local> = sub_decs.iter().map(|&d| ir.local_for(d)).collect();
        for (&loc, val) in locals.iter().zip(seed_vals) {
            ir.current().set_local(loc, val);
        }
        ir.current().jump(loop_head);

        let mut ctx = TailRecurseCtx {
            next_layout,
            done_layout,
            loop_head,
            loop_exit,
            state: TailState::TupleSra { locals },
            done_branches: Vec::new(),
        };

        ir.target(loop_head);
        ir.inlined_depth += 1;
        let mut diverged = false;
        for stmt in rest_stmts {
            if ir.stmt(stmt).is_none() {
                diverged = true;
                break;
            }
        }
        if !diverged {
            emit_tail_recurse_expr(ir, yielded, &mut ctx);
        }
        ir.inlined_depth -= 1;

        return Some(merge_branches(ir, loop_exit, ctx.done_branches));
    }

    let Some(seed_val) = seed_expr.lower(ir) else {
        return Some(None);
    };
    ir.bind_binding(param_dec, seed_val);
    ir.current().jump(loop_head);

    let mut ctx = TailRecurseCtx {
        next_layout,
        done_layout,
        loop_head,
        loop_exit,
        state: TailState::Single { dec: param_dec },
        done_branches: Vec::new(),
    };

    ir.target(loop_head);
    ir.inlined_depth += 1;
    emit_tail_recurse_expr(ir, &cl.body, &mut ctx);
    ir.inlined_depth -= 1;

    Some(merge_branches(ir, loop_exit, ctx.done_branches))
}

/// Lower `fixpoint(seed, step, done)` directly into an inlined loop with zero
/// closure calls and zero `Recur` allocations when `step` or `done` is an
/// inlinable closure literal.
fn try_emit_fused_fixpoint(
    ir: &mut Ir,
    callee_dec: DecId,
    fn_ty: &FnHeader,
    arguments: &[parse::Argument],
) -> Option<Option<InstId>> {
    if !fusion_enabled()
        || fn_ty.is_method
        || fn_ty.parameters.len() != 3
        || arguments.len() != 3
        || ir.resolutions.decs[callee_dec].name != "fixpoint"
    {
        return None;
    }

    let mut slots: [Option<&Expr>; 3] = [None, None, None];
    let mut cursor = 0;
    for arg in arguments {
        let slot = match &arg.name {
            Some(name) => fn_ty
                .parameters
                .iter()
                .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))?,
            None => {
                let s = cursor;
                cursor += 1;
                s
            }
        };
        if slot >= 3 {
            return None;
        }
        slots[slot] = Some(&arg.value);
    }
    let (seed_expr, step_expr, done_expr) = (slots[0]?, slots[1]?, slots[2]?);

    let Ty::Fn(step_fn) = ir.resolutions.node_ty(&step_expr.id())? else {
        return None;
    };
    let Ty::Fn(done_fn) = ir.resolutions.node_ty(&done_expr.id())? else {
        return None;
    };
    if step_fn.parameters.len() != 1
        || done_fn.parameters.len() != 2
        || *done_fn.return_ty != Ty::Bool
    {
        return None;
    }

    let step_inlinable = matches!(
        step_expr.kind(),
        ExprKind::Closure(cl) if can_inline_closure(ir, cl, 1)
    );
    let done_inlinable = matches!(
        done_expr.kind(),
        ExprKind::Closure(cl) if can_inline_closure(ir, cl, 2)
    );
    if !step_inlinable && !done_inlinable {
        return None;
    }

    let Some(seed_val) = seed_expr.lower(ir) else {
        return Some(None);
    };
    let Some(step_cb) = lower_stream_fn(ir, step_expr, 1) else {
        return Some(None);
    };
    let Some(done_cb) = lower_stream_fn(ir, done_expr, 2) else {
        return Some(None);
    };

    let cur = ir.synthetic_local("$fix_cur");
    let res = ir.synthetic_local("$fix_res");
    ir.current().set_local(cur, seed_val);

    let loop_head = ir.push_block("fix_head");
    let loop_cont = ir.push_block("fix_cont");
    let loop_exit = ir.push_block("fix_exit");
    ir.current().jump(loop_head);

    ir.target(loop_head);
    let prev = ir.current().get_local(cur);
    let Some(next) = call_stream_fn(ir, step_cb, &[prev]) else {
        return Some(None);
    };
    let Some(stop) = call_stream_fn(ir, done_cb, &[prev, next]) else {
        return Some(None);
    };
    ir.current().set_local(res, next);
    ir.current().jump_if_false(stop, loop_cont);
    ir.current().jump(loop_exit);

    ir.target(loop_cont);
    let next_again = ir.current().get_local(res);
    ir.current().set_local(cur, next_again);
    ir.current().jump(loop_head);

    ir.target(loop_exit);
    Some(Some(ir.current().get_local(res)))
}

/// Lower standalone `unfold(seed, |s| ...)` directly into an inlined loop with
/// zero closure calls and (when tails are `null` or `(item, next)`) zero tuple
/// allocations.
fn try_emit_fused_unfold(
    ir: &mut Ir,
    call_id: NodeId,
    callee_dec: DecId,
    fn_ty: &FnHeader,
    arguments: &[parse::Argument],
) -> Option<Option<InstId>> {
    if !fusion_enabled()
        || fn_ty.is_method
        || fn_ty.parameters.len() != 2
        || arguments.len() != 2
        || ir.resolutions.decs[callee_dec].name != "unfold"
        || !matches!(ir.resolutions.node_ty(&call_id), Some(Ty::Array(_, _)))
    {
        return None;
    }

    let mut slots: [Option<&Expr>; 2] = [None, None];
    let mut cursor = 0;
    for arg in arguments {
        let slot = match &arg.name {
            Some(name) => fn_ty
                .parameters
                .iter()
                .position(|p| p.name.as_deref() == Some(name.lexeme.as_str()))?,
            None => {
                let s = cursor;
                cursor += 1;
                s
            }
        };
        if slot >= 2 {
            return None;
        }
        slots[slot] = Some(&arg.value);
    }
    let (seed_expr, step_expr) = (slots[0]?, slots[1]?);

    let ExprKind::Closure(cl) = step_expr.kind() else {
        return None;
    };
    if !can_inline_closure(ir, cl, 1) {
        return None;
    }
    let Ty::Fn(step_fn) = ir.resolutions.node_ty(&step_expr.id())? else {
        return None;
    };
    let returns_opt_pair = match step_fn.return_ty.as_ref() {
        Ty::Option(inner) => matches!(inner.as_ref(), Ty::Tuple(ts) if ts.len() == 2),
        Ty::Tuple(ts) => ts.len() == 2,
        _ => false,
    };
    if !returns_opt_pair {
        return None;
    }

    let Some(seed_val) = seed_expr.lower(ir) else {
        return Some(None);
    };
    let out = ir.current().new_array();
    let exit = emit_unfold_walk(ir, seed_val, StreamFn::Inlined(cl), |ir, item, _latch| {
        ir.current().push(out, item);
    });
    ir.target(exit);
    Some(Some(out))
}

fn try_emit_fused_rec_combinator(
    ir: &mut Ir,
    call_id: NodeId,
    callee_dec: DecId,
    fn_ty: &FnHeader,
    arguments: &[parse::Argument],
) -> Option<Option<InstId>> {
    match ir.resolutions.decs[callee_dec].name.as_str() {
        "tail_recurse" => try_emit_fused_tail_recurse(ir, callee_dec, fn_ty, arguments),
        "fixpoint" => try_emit_fused_fixpoint(ir, callee_dec, fn_ty, arguments),
        "unfold" => try_emit_fused_unfold(ir, call_id, callee_dec, fn_ty, arguments),
        _ => None,
    }
}

fn loop_result(ir: &mut Ir, exit: BlockId, branches: Vec<(BlockId, InstId)>) -> Option<InstId> {
    ir.target(exit);
    Some(ir.current().phi(branches))
}

/// The applied half of `Intrinsic::Under`: `under(t, f, x)`. Slot 0 of `t` tags the
/// convention -- iso (0) stores `to`/`from` and computes `from(f(to(x)))`; lens (1)
/// stores `do`/`undo` and computes `undo(ctx, f(focus))` from `do(x)`'s
/// `(focus, ctx)` pair. `t`'s declared `Iso` param type means the solver has already
/// rejected non-`Iso` callers, so the fields are trusted.
fn emit_under_apply(ir: &mut Ir, t: InstId, f: InstId, x: InstId) -> InstId {
    let kind = ir.current().get_field(t, 0, AccessKind::Direct);
    let a = ir.current().get_field(t, 1, AccessKind::Direct);
    let b = ir.current().get_field(t, 2, AccessKind::Direct);
    let zero = ir.current().constant(0);
    let is_iso = ir
        .current()
        .bin(BinOp::Identity, kind, zero, OperandKind::Int);

    let iso_blk = ir.push_block("under_iso");
    let lens_blk = ir.push_block("under_lens");
    let merge = ir.push_block("under_merge");
    ir.in_current(|block| {
        block.jump_if_false(is_iso, lens_blk);
        block.jump(iso_blk);
    });

    ir.target(iso_blk);
    let to_x = ir.current().call(a, vec![x]);
    let edited = ir.current().call(f, vec![to_x]);
    let r_iso = ir.current().call(b, vec![edited]);
    let iso_end = ir.current_block_id();
    ir.current().jump(merge);

    ir.target(lens_blk);
    let pair = ir.current().call(a, vec![x]);
    let zero = ir.current().constant(0);
    let one = ir.current().constant(1);
    let focus = ir.current().get_index(pair, zero, AccessKind::Direct);
    let ctx = ir.current().get_index(pair, one, AccessKind::Direct);
    let edited = ir.current().call(f, vec![focus]);
    let r_lens = ir.current().call(b, vec![ctx, edited]);
    let lens_end = ir.current_block_id();
    ir.current().jump(merge);

    merge_branches(ir, merge, vec![(iso_end, r_iso), (lens_end, r_lens)])
        .expect("under always emits iso and lens edges")
}

/// whether an `if let` / `while let` binding needs the implicit null short-circuit: true when the
/// scrutinee is option-typed and the pattern doesn't already do its own null/raised test (`?`).
fn implicit_null_test(ir: &Ir, scrut: NodeId, binding: &Pat) -> bool {
    matches!(ir.resolutions.node_ty(&scrut), Some(Ty::Option(_)))
        && !matches!(binding.kind(), PatKind::NullBind(_))
}

fn loop_collects(expr: &Expr) -> bool {
    match expr.kind() {
        ExprKind::Collect(_) => true,
        ExprKind::Block(block) => {
            block.body.iter().any(|stmt| match stmt.kind() {
                StmtKind::Expr(expr) => loop_collects(expr),
                _ => false,
            }) || block.yielded_expr.as_ref().is_some_and(loop_collects)
        }
        ExprKind::If(if_expr) => {
            loop_collects(&if_expr.main_body)
                || if_expr.else_expr.as_ref().is_some_and(loop_collects)
        }
        ExprKind::Loop(_) | ExprKind::While(_) | ExprKind::For(_) => false,
        _ => false,
    }
}

/// Conservative guard for the Len-hoist: true if the loop body might change the iterated
/// collection's length. We currently bail on _any_ call, which is enormously limiting, but it's a
/// pretty big lift to do more intelligent scanning and the performance we're leaving on the table
/// is real, but not worth this much work in the compiler (at least for now). Direct mid-loop
/// mutation is rejected earlier, in solve (`MutateWhileIterating`) -- this heuristic only has to
/// stay honest about the aliased/indirect writes that check can't see.
fn body_may_mutate_len(expr: &Expr, dict_iter: bool) -> bool {
    let see = |e| body_may_mutate_len(e, dict_iter);
    match expr.kind() {
        ExprKind::Call(_) => true,
        ExprKind::Block(b) => {
            b.body.iter().any(|s| stmt_may_mutate_len(s, dict_iter))
                || b.yielded_expr.as_ref().is_some_and(see)
        }
        ExprKind::If(i) => {
            see(&i.condition) || see(&i.main_body) || i.else_expr.as_ref().is_some_and(see)
        }
        ExprKind::In(i) => see(&i.left) || see(&i.right),
        ExprKind::Is(i) => see(&i.left),
        ExprKind::Evaluation(e) => see(&e.left) || see(&e.right),
        ExprKind::Equality(e) => see(&e.left) || see(&e.right),
        ExprKind::Logical(l) => see(&l.left) || see(&l.right),
        ExprKind::Coalescence(c) => see(&c.left) || see(&c.right),
        ExprKind::Unary(u) => see(&u.right),
        ExprKind::Unwrap(u) => see(&u.expr),
        ExprKind::Propagate(d) => see(&d.expr),
        ExprKind::Grouping(g) => see(&g.inner),
        ExprKind::Access(Access::Dot { left, right, .. }) => see(left) || see(right),
        ExprKind::Access(Access::Square { left, key, .. }) => see(left) || see(key),
        ExprKind::Ident(_) | ExprKind::Literal(_) => false,
        _ => true,
    }
}

fn stmt_may_mutate_len(stmt: &Stmt, dict_iter: bool) -> bool {
    let see = |e| body_may_mutate_len(e, dict_iter);
    match stmt.kind() {
        StmtKind::Expr(e) => see(e),
        StmtKind::Let(l) => see(&l.right),
        StmtKind::Assignment(a) => {
            // `d[newkey] = v` grows a dict's length (unlike array index-assignment, which is
            // length-preserving), so when iterating a dict any indexed assignment may mutate len.
            (dict_iter && matches!(a.left.kind(), ExprKind::Access(Access::Square { .. })))
                || see(&a.left)
                || see(&a.right)
        }
        _ => true,
    }
}

/// `S::default()` — implicit memberwise-default construction. The call's
/// solved type carries the concrete instantiation (`Pair<int>`); member
/// types are read off the adt's declaration with `Ty::Param`s swapped
/// for those args. The solver already vetted every member for
/// defaultability — a `None` here is an emit gap, not a user error.
fn default_instance(ir: &mut Ir, call: NodeId) -> Option<InstId> {
    let (adt, args) = match ir.resolutions.node_ty(&call) {
        Some(Ty::Adt(adt, args)) | Some(Ty::Identity(adt, args)) => (*adt, args.clone()),
        _ => (ir.resolutions.default_ctors[&call], Vec::new()),
    };
    default_adt(ir, adt, &args)
}

/// `NewInstance` of `adt` whose members are each type's default. `args`
/// is the call's instantiation, substituted for the declared params.
fn default_adt(ir: &mut Ir, adt: AdtId, args: &[Ty]) -> Option<InstId> {
    let (member_tys, params) = {
        let resolved = &ir.resolutions.adts[adt];
        (resolved.member_tys.clone(), resolved.type_params.clone())
    };
    let mut insts = Vec::with_capacity(member_tys.len());
    for member in &member_tys {
        insts.push(default_inst(ir, &subst_params(member, &params, args))?);
    }
    Some(ir.current().new_instance(adt, insts))
}

/// A `Ty::Param` stands for the declaring adt's own param — swap it for
/// the call site's arg (positionally); anything unmapped stays a param.
fn subst_params(ty: &Ty, params: &[ParamId], args: &[Ty]) -> Ty {
    match ty {
        Ty::Param(pid) => params
            .iter()
            .position(|p| p == pid)
            .and_then(|i| args.get(i).cloned())
            .unwrap_or_else(|| ty.clone()),
        Ty::Array(inner, len) => Ty::Array(Box::new(subst_params(inner, params, args)), *len),
        Ty::Dict(k, v) => Ty::dict_of(subst_params(k, params, args), subst_params(v, params, args)),
        Ty::Option(inner) => Ty::Option(Box::new(subst_params(inner, params, args))),
        Ty::Result(inner) => Ty::Result(Box::new(subst_params(inner, params, args))),
        Ty::Tuple(members) => Ty::Tuple(
            members
                .iter()
                .map(|m| subst_params(m, params, args))
                .collect(),
        ),
        Ty::Adt(adt, tys) => Ty::Adt(
            *adt,
            tys.iter().map(|t| subst_params(t, params, args)).collect(),
        ),
        Ty::Identity(adt, tys) => Ty::Identity(
            *adt,
            tys.iter().map(|t| subst_params(t, params, args)).collect(),
        ),
        _ => ty.clone(),
    }
}

/// One member's default value: `0`, `""`, `[]`, `dict::new()`, `null`, or a
/// nested default instance.
fn default_inst(ir: &mut Ir, ty: &Ty) -> Option<InstId> {
    Some(match ty {
        Ty::Unit | Ty::Null | Ty::Option(_) => ir.current().constant(Constant::Null),
        Ty::Bool => ir.current().constant(Constant::Bool(false)),
        Ty::Int => ir.current().constant(Constant::Int(0)),
        Ty::Float => ir.current().constant(Constant::Float(0.0)),
        Ty::Str => {
            let s = ir.intern_str("");
            ir.current().constant(Constant::Str(s))
        }
        Ty::Array(..) => ir.current().new_array(),
        Ty::Dict(..) => ir.current().new_dict(),
        Ty::Tuple(members) => {
            let tuple = ir.current().new_array();
            for member in members {
                let v = default_inst(ir, member)?;
                ir.current().push(tuple, v);
            }
            tuple
        }
        Ty::Adt(inner, iargs) | Ty::Identity(inner, iargs) => default_adt(ir, *inner, iargs)?,
        _ => return None,
    })
}

/// Whether `name` is a pact law's generic function (`__law_Flip_0`), not
/// one of the per-impl checks the law pass writes (`__law_impl_…`,
/// `__law_check_…`).
pub(crate) fn is_generic_law(name: &str) -> bool {
    name.starts_with("__law_")
        && !name.starts_with("__law_impl_")
        && !name.starts_with("__law_check_")
}

/// A `dec` literal from its text: `3.50` keeps its scale, and a quantity
/// (`12lb`, `3.50usd/lb`) is its number in the page's unit for its
/// dimension, `factor` times the number written, exact when the units
/// agree (r[impl lina.dec.units]).
fn dec_of_written(text: &str, factor: Option<f64>) -> Option<shared::dec::Dec> {
    use shared::dec::Dec;
    let split = text
        .find(|c: char| !(c.is_ascii_digit() || c == '.' || c == '-' || c == '+'))
        .unwrap_or(text.len());
    let n: Dec = text[..split].parse().ok()?;
    match factor {
        None => Some(n),
        Some(k) => n
            .mul(Dec::from_f64(k).ok()?)
            .or_else(|_| Dec::from_f64(n.to_f64() * k))
            .ok(),
    }
}
