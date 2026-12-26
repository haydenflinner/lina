use api::{Intrinsic, NativeId};
use itertools::Itertools;
use parse::NodeId;
use shared::{IdVec, Location, StrId, StrInterner};
use solve::{
    Resolutions,
    components::{DecId, Ty},
};
use std::borrow::Borrow;
use std::collections::HashMap;

use crate::{
    IrDisplay,
    ir::{Block, BlockId, BlockWriter},
};

use super::{Body, BodyId, Inst, InstId, Local};

/// Non-discharged `ensures` clauses attached to the function body currently being lowered.
#[derive(Clone)]
pub(crate) struct ActiveEnsures {
    pub fn_name: String,
    pub result_local: Local,
    pub predicates: Vec<parse::Expr>,
}

pub struct Ir {
    /// Only a host requesting structured prints supplies the output native
    /// and source slices. Other targets keep their original call ABI.
    pub structured_output: Option<(NativeId, HashMap<usize, std::sync::Arc<str>>)>,
    pub(crate) capture_values: HashMap<NodeId, Option<InstId>>,
    /// What `specialize_with` did, once it has run on these bodies. A second
    /// run reads it back and makes no new clones (r[impl lina.fx.mono]).
    pub mono: Option<crate::MonoReport>,
    pub bodies: IdVec<BodyId, Body>,
    pub str_interner: StrInterner,
    pub item_bodies: HashMap<DecId, BodyId>,
    /// Names of functions marked `@test`, in source order -- the inspector (and anything else
    /// that wants to run tests) looks these up in `Program::items` after compile.
    pub tests: Vec<String>,
    pub(crate) ecs_marks: HashMap<DecId, Vec<String>>,
    pub closure_bodies: HashMap<BodyId, NodeId>,
    pub(crate) resolutions: Resolutions,
    pub(crate) intrinsics: HashMap<NativeId, Intrinsic>,

    pub(crate) current_body: BodyId,
    body_stack: Vec<BodyId>,
    pub(crate) current_loc: Location,
    /// How many statements deep the lowering is: 1 for a statement written directly in a
    /// file's top level, more inside a block, loop or fn body. A `let` echoes only at 1.
    pub(crate) stmt_depth: u32,
    pub(crate) final_arrays: std::collections::HashSet<NodeId>,
    pub(crate) fresh_results: std::collections::HashSet<DecId>,
    /// Nesting depth of closures inlined into the current body (stream fusion,
    /// `tail_recurse`). Non-zero suppresses top-level/test `echo` calls so
    /// inlining preserves closure echo semantics identically.
    pub(crate) inlined_depth: u32,
    /// Bodies holding a test case (`check` lines, `@tests` exprs, `@test` fns): their
    /// statements echo at any depth, so a host that re-runs a failing check with `Echoes`
    /// on gets the tape of what it computed. The calls cost one no-op native entry while
    /// recording stays off. r[impl check.tape]
    pub(crate) test_bodies: std::collections::HashSet<BodyId>,
    /// The entry-frame slot of each stored `const`: a top-level const whose value is
    /// a list, a tuple, a struct or a record. Its value is built once, at the start
    /// of the program, and frozen. Every use reads the slot (`mimas.const.shared`).
    pub(crate) const_slots: HashMap<DecId, Local>,
    /// `multi fn` dec → the synthesized dispatch trampoline `ref_body` hands
    /// out when the generic is used as a value. r[impl lina.multi]
    pub(crate) multi_tramps: HashMap<DecId, BodyId>,
    /// Active function's non-discharged `ensures` postconditions, lowered before every
    /// explicit or tail `return`. Cleared across `in_body` so nested closures do not
    /// inherit an enclosing function's postconditions.
    pub(crate) active_ensures: Option<ActiveEnsures>,
    /// Names of functions whose `ensures` postconditions were all statically discharged
    /// at solve time (used to skip redundant synthetic `ensures` property tests).
    pub(crate) discharged_ensures_fns: std::collections::HashSet<String>,
    /// The shapes f-string holes render by (`__shown(value, i)` names the
    /// `i`th), shipped on `Program::hole_shapes` (r[impl lina.display.one]).
    pub hole_shapes: Vec<shared::units::Shape>,
    /// The builtin `__Cell<T>` struct a capture cell is an instance of.
    pub(crate) cell_adt: Option<solve::components::AdtId>,
    /// Fingerprint of the library whose shipped prefix was lowered first,
    /// when this IR is part of a checkpointed compile.
    pub checkpoint_key: Option<u64>,
    /// One past the last body belonging to the shipped prefix. Std bodies
    /// are then exactly `1..std_body_end`; body zero is the mixed entry.
    pub std_body_end: Option<usize>,
    /// Registered pact dispatch slots `(pids, method)` -> dense table index for
    /// `Inst::CallPact`. Populated without scanning `resolutions.adts` so
    /// generic/std bodies stay closed-world-free; resolved once into O(1)
    /// `PactVtable`s at program link time (and in wasmgen).
    pub pact_slots: Vec<(Vec<solve::components::PactId>, String)>,
    pub(crate) pact_slot_map: HashMap<(Vec<solve::components::PactId>, String), u32>,
    /// Compiled typed bulk-execution kernels indexed by `Inst::BulkEval::plan`.
    pub bulk_plans: Vec<super::BulkPlan>,
    pub(crate) bulk_plan_map: HashMap<super::BulkPlan, u32>,
    /// Pure scalar user functions collected before body lowering for bulk execution.
    pub(crate) bulk_fns: HashMap<DecId, super::BulkScalarFn>,
    /// Compiled `machine` declarations for bounded BFS model checking.
    pub machines: Vec<crate::MachineSpec>,
    /// Compiled `@refines` / `law refines` obligations for differential checks.
    pub refines: Vec<crate::CompiledRefinesSpec>,
    /// Compiling for a step debugger (`Vm::compile_debug` /
    /// `Vm::compile_files_opts(..., true)`): bypasses opaque `Inst::BulkEval`
    /// lowering so loop variables, block locals, and callee frames remain
    /// visible in exact source stepping order.
    pub debug: bool,
    /// Guard set while lowering a cold step-fallback scalar loop inside
    /// `For::emit` so nested loops do not recursively attach fallbacks.
    pub(crate) in_step_fallback: bool,
}

impl Ir {
    /// How many fields each adt's instances carry, indexed by adt id. A
    /// backend that compares instances by value (wasmgen's `__key_eq`)
    /// reads it, since an instance in its heap does not store its length.
    pub fn adt_field_counts(&self) -> Vec<u32> {
        self.resolutions.adts.iter().map(|(_, a)| a.fields.len() as u32).collect()
    }

    pub fn new(resolutions: Resolutions, intrinsics: HashMap<NativeId, Intrinsic>) -> Self {
        let root = Body::new();
        let mut bodies = IdVec::new();
        bodies.push(root);
        let cell_adt = resolutions.cell_adt;
        Self {
            cell_adt,
            bodies,
            resolutions,
            intrinsics,
            str_interner: StrInterner::new(),
            current_body: BodyId::ZERO,
            body_stack: Vec::new(),
            item_bodies: HashMap::new(),
            tests: Vec::new(),
            ecs_marks: HashMap::new(),
            hole_shapes: Vec::new(),
            structured_output: None,
            capture_values: HashMap::new(),
            mono: None,
            closure_bodies: HashMap::new(),
            current_loc: Location::SYNTHETIC,
            stmt_depth: 0,
            final_arrays: std::collections::HashSet::new(),
            fresh_results: std::collections::HashSet::new(),
            inlined_depth: 0,
            test_bodies: std::collections::HashSet::new(),
            const_slots: HashMap::new(),
            multi_tramps: HashMap::new(),
            active_ensures: None,
            discharged_ensures_fns: std::collections::HashSet::new(),
            checkpoint_key: None,
            std_body_end: None,
            pact_slots: Vec::new(),
            pact_slot_map: HashMap::new(),
            bulk_plans: Vec::new(),
            bulk_plan_map: HashMap::new(),
            bulk_fns: HashMap::new(),
            machines: Vec::new(),
            refines: Vec::new(),
            debug: false,
            in_step_fallback: false,
        }
    }

    /// Intern `(pids, method)` into a dense `Inst::CallPact` vtable slot without
    /// scanning `resolutions.adts`.
    pub(crate) fn intern_pact_slot(
        &mut self,
        pids: &[solve::components::PactId],
        method: &str,
    ) -> u32 {
        let key = (pids.to_vec(), method.to_string());
        if let Some(&idx) = self.pact_slot_map.get(&key) {
            return idx;
        }
        let idx = self.pact_slots.len() as u32;
        self.pact_slots.push(key.clone());
        self.pact_slot_map.insert(key, idx);
        idx
    }

    /// Intern a [`super::BulkPlan`] into a dense `Inst::BulkEval` table slot.
    pub(crate) fn intern_bulk_plan(&mut self, plan: super::BulkPlan) -> u32 {
        if let Some(&idx) = self.bulk_plan_map.get(&plan) {
            return idx;
        }
        let idx = self.bulk_plans.len() as u32;
        self.bulk_plans.push(plan.clone());
        self.bulk_plan_map.insert(plan, idx);
        idx
    }

    /// Resolve every registered pact dispatch slot into an O(1) [`crate::PactVtable`].
    /// Runs once per compiled program (at link time in `Compiler::compile`, and in
    /// `wasmgen`), replacing closed-world per-call-site `IsInstance` scans.
    pub fn build_pact_vtables(&self) -> Vec<crate::PactVtable> {
        let builtin = |m: &str| -> Option<crate::PactTarget> {
            let m = m.split('@').next().unwrap_or(m);
            Some(match m {
                "add" => crate::PactTarget::BinOp(crate::BinOp::Add),
                "sub" => crate::PactTarget::BinOp(crate::BinOp::Sub),
                "neg" => crate::PactTarget::UnaryOp(crate::UnaryOp::Negative),
                "mul" => crate::PactTarget::BinOp(crate::BinOp::Mult),
                "div" => crate::PactTarget::BinOp(crate::BinOp::Div),
                "rem" => crate::PactTarget::BinOp(crate::BinOp::Mod),
                _ => return None,
            })
        };
        let adt_count = self.resolutions.adts.len();
        self.pact_slots
            .iter()
            .map(|(pids, method)| {
                let mut vt = crate::PactVtable {
                    adts: vec![None; adt_count],
                    prims: [None; crate::PACT_PRIM_COUNT],
                };
                for (_, adt) in self.resolutions.adts.iter() {
                    if !pids.iter().all(|p| adt.implements.contains(p)) {
                        continue;
                    }
                    let keyed = pids.iter().find_map(|p| {
                        adt.methods
                            .get(&format!("{method}@{}", self.resolutions.pact_names[*p]))
                            .copied()
                    });
                    let plain = method.split('@').next().unwrap_or(method);
                    let target = match keyed
                        .or_else(|| adt.methods.get(method).copied())
                        .or_else(|| adt.methods.get(plain).copied())
                    {
                        Some(dec) => match self.resolutions.decs[dec].kind {
                            solve::ResolvedDeclKind::Item {
                                native: Some(nid), ..
                            } => crate::PactTarget::Native(nid),
                            _ => match self.item_bodies.get(&dec).copied() {
                                Some(bid) => crate::PactTarget::Body(bid),
                                None => continue,
                            },
                        },
                        None => match builtin(method) {
                            Some(op) => op,
                            None => continue,
                        },
                    };
                    if let Some(pidx) = crate::pact_prim_index(&adt.name) {
                        vt.prims[pidx] = Some(target);
                    } else {
                        for &did in &adt.dispatch_ids {
                            if let Some(slot) = vt.adts.get_mut(did.index()) {
                                *slot = Some(target);
                            }
                        }
                    }
                }
                vt
            })
            .collect()
    }

    pub(crate) fn exit_regions_to(&mut self, floor: usize) {
        let depth = self.current_body().region_depth;
        for _ in floor..depth {
            self.current().exit_region();
        }
    }

    pub(crate) fn begin_cleanup_scope(&mut self) -> bool {
        let Some((mark, _)) = self.resolutions.cleanup_natives else {
            return false;
        };
        let value = self.current().call_native(mark, vec![]);
        self.current_body_mut().cleanup_scopes.push(value);
        true
    }

    pub(crate) fn finish_cleanup_scopes(&mut self, floor: usize) {
        let Some((_, take)) = self.resolutions.cleanup_natives else {
            return;
        };
        let Some(&mark) = self.current_body().cleanup_scopes.get(floor) else {
            return;
        };
        let next = self.push_block("cleanup_next");
        let invoke = self.push_block("cleanup_invoke");
        let done = self.push_block("cleanup_done");
        self.current().jump(next);
        self.target(next);
        let action = self.current().call_native(take, vec![mark]);
        self.current().jump_if_null(action, done);
        self.current().jump(invoke);
        self.target(invoke);
        self.current().call(action, vec![]);
        self.current().jump(next);
        self.target(done);
    }

    pub(crate) fn with_loc<R>(&mut self, loc: Location, f: impl FnOnce(&mut Self) -> R) -> R {
        let prev = std::mem::replace(&mut self.current_loc, loc);
        let r = f(self);
        self.current_loc = prev;
        r
    }

    pub fn lower<S: Borrow<parse::Stmt>>(&mut self, stmts: &[S]) {
        super::ecs_shape::collect(self, stmts);
        super::bulk::collect(self, stmts);
        use super::Lower;
        use shared::Located;
        // r[impl lina.const.computed]
        // a const the checker couldn't fold is computed first, in source order,
        // into the global its name reads: it is ready before any code uses it
        for stmt in stmts {
            let stmt = stmt.borrow();
            if let parse::StmtKind::Item(item) = stmt.kind()
                && let parse::ItemKind::Const(con) = item.kind()
            {
                if self.resolutions.computed_consts.contains(&item.id()) {
                    let value = self.with_loc(con.right.location(), |ir| con.right.lower(ir));
                    if let Some(value) = value {
                        self.pattern(&con.left, Some(value));
                    }
                } else {
                    self.store_const(item.id(), con);
                }
            }
        }
        for stmt in stmts {
            self.stmt(stmt.borrow());
        }
        crate::refines::collect(self, stmts);
        // the entry body implicitly returns null; emit it explicitly so its final block ends in a
        // terminator like every other body -- codegen no longer synthesizes one.
        if !self.is_terminated() {
            let null = self.current().constant(crate::Constant::Null);
            self.current().ret(null);
        }
    }

    // r[impl lina.const.shared]
    /// A top-level `const` whose value is a list, a tuple, a struct or a record is
    /// built here, once, frozen, and kept in a slot of the entry frame. Every use of
    /// it reads that slot: one value for the whole program, which nothing can change.
    /// Without the `__freeze` native (no std) nothing is stored, and each use builds
    /// its own value as before.
    fn store_const(&mut self, item: parse::NodeId, con: &parse::Const) {
        use shared::Located;
        if self.resolutions.freeze_native.is_none() {
            return;
        }
        let Some(dec) = self.resolutions.node_decs.get(&item).copied() else {
            return; // a destructuring const: its names are plain values
        };
        let solve::ResolvedDeclKind::Constant(lit) = &self.resolutions.decs[dec].kind else {
            return;
        };
        if !matches!(
            lit,
            parse::Literal::Array(_)
                | parse::Literal::Tuple(_)
                | parse::Literal::Struct(_)
                | parse::Literal::Record(_)
        ) {
            return;
        }
        // with no slot yet, this builds the value and freezes it
        let value = self.with_loc(con.right.location(), |ir| {
            crate::Constant::emit_const_dec(ir, dec, con.right.id())
        });
        if let Some(value) = value {
            let local = self.local_in(dec, BodyId::ZERO);
            // the slot's name says what it is: a live reload carries a `let` over to
            // the edited program by its name, and must not carry a const (`rebind`)
            let name = format!("const {}", self.resolutions.decs[dec].name);
            self.bodies[BodyId::ZERO].artifacts.insert(local, name);
            self.current().set_local(local, value);
            self.const_slots.insert(dec, local);
        }
    }

    // pub fn ir_display(&self) -> String {
    //     self.functions
    //         .iter()
    //         .map(|f| f.ir_display(self))
    //         .collect::<Vec<_>>()
    //         .join("\n")
    // }

    pub(crate) fn is_terminated(&self) -> bool {
        let inst = self
            .current_body()
            .current_stream()
            .last()
            .map(|v| &self.current_body().instructions[v]);

        matches!(
            inst,
            Some(Inst::Jump { .. })
                | Some(Inst::JumpIfFalse { .. })
                | Some(Inst::Return { .. })
                | Some(Inst::Switch { .. })
        )
    }

    pub(crate) fn in_body<T>(&mut self, body: BodyId, emit: impl FnOnce(&mut Ir) -> T) -> T {
        self.body_stack.push(self.current_body);
        let saved_ensures = self.active_ensures.take();
        self.current_body = body;
        let out = emit(self);
        self.active_ensures = saved_ensures;
        self.current_body = self.body_stack.pop().unwrap();
        out
    }

    pub(crate) fn push_block(&mut self, name: &str) -> BlockId {
        let block = Block::new();
        let id = self.current_body_mut().blocks.push(block);

        cfg_select! {
            feature = "logging" => {
                self.current_body_mut().block_names.insert(id, name.into());
            }

            _ => {
                let _name = name;
            }
        }

        id
    }

    pub(crate) fn target(&mut self, id: BlockId) {
        self.current_body_mut().current_block = id;
    }

    pub(crate) fn current_block_id(&self) -> BlockId {
        self.current_body().current_block
    }

    pub(crate) fn in_block<T>(
        &mut self,
        block: BlockId,
        emit: impl FnOnce(&mut BlockWriter<'_>) -> T,
    ) -> T {
        let old = self.current_block_id();
        self.target(block);
        let out = self.in_current(emit);
        self.target(old);
        out
    }

    pub(crate) fn in_current<T>(&mut self, emit: impl FnOnce(&mut BlockWriter<'_>) -> T) -> T {
        emit(&mut BlockWriter { ir: self })
    }

    pub(crate) fn current(&mut self) -> BlockWriter<'_> {
        BlockWriter { ir: self }
    }

    pub(super) fn loop_stack_mut(&mut self) -> &mut Vec<LoopCtx> {
        &mut self.current_body_mut().loop_stack
    }

    pub(super) fn push_inst(&mut self, inst: impl Into<Inst>) -> InstId {
        let loc = self.current_loc;
        let body = self.current_body_mut();
        let iid = body.instructions.push(inst.into());
        body.locs.push(loc);
        body.current_stream_mut().push(iid);
        iid
    }

    pub(crate) fn str(&self, id: StrId) -> &str {
        self.str_interner.get(id)
    }

    pub(super) fn intern_str(&mut self, s: &str) -> StrId {
        self.str_interner.intern(s)
    }

    pub(crate) fn try_node_dec(&self, node: NodeId) -> Option<DecId> {
        self.resolutions.node_decs.get(&node).copied()
    }

    pub(crate) fn node_dec(&self, node: NodeId) -> DecId {
        self.try_node_dec(node).unwrap_or_else(|| {
            panic!(
                "no resolved DecId for node {node:?} while lowering {:?}",
                self.current_loc
            )
        })
    }

    // struct fields are positional (declaration order, matching how instances are built);
    // resolve a named field on `receiver`'s type to its slot. unwraps an option layer if the
    // access was an optional `?.` -- the solver typed it that way but the slot lookup needs the
    // inner adt.
    pub(crate) fn field_index(&self, receiver: NodeId, field: &str) -> usize {
        let adt = match self.resolutions.node_ty(&receiver) {
            Some(Ty::Adt(adt, _)) | Some(Ty::Identity(adt, _)) => *adt,
            Some(Ty::Option(inner)) => match inner.as_ref() {
                Ty::Adt(adt, _) | Ty::Identity(adt, _) => *adt,
                other => panic!("field access on option of non-adt type: {other:?}"),
            },
            // axis names spell tuple slots: `pt.x`/`pt.y`/`pt.z`/`pt.t` are the
            // positions `.0`..`.3` index — the solver admits no other ident here.
            // r[impl lina.tuple.axis]
            Some(Ty::Tuple(_)) => {
                return match field {
                    "x" => 0,
                    "y" => 1,
                    "z" => 2,
                    "t" => 3,
                    other => unreachable!("solver admitted `{other}` on a tuple"),
                };
            }
            other => panic!("field access on non-adt type: {other:?}"),
        };
        self.resolutions.adts[adt]
            .fields
            .iter()
            .position(|n| n == field)
            .unwrap_or_else(|| panic!("no field `{field}` on adt"))
    }

    // allocate-or-fetch this binding's slot within its home body: the entry body for
    // globals (a top-level `let` stores there no matter which body asks), the current body
    // for everything else.
    pub(crate) fn local_for(&mut self, dec: DecId) -> Local {
        self.local_in(dec, self.body_for_dec(dec))
    }

    /// The body that owns a dec's storage: globals live in the entry frame.
    pub(crate) fn body_for_dec(&self, dec: DecId) -> BodyId {
        match self.resolutions.decs[dec].kind {
            solve::ResolvedDeclKind::Global => BodyId::ZERO,
            _ => self.current_body,
        }
    }

    pub(crate) fn local_in(&mut self, dec: DecId, body_id: BodyId) -> Local {
        if let Some(&local) = self.bodies[body_id].dec_to_local.get(&dec) {
            return local;
        }
        let name = self.resolutions.decs[dec].name.to_string();
        let body = &mut self.bodies[body_id];
        let local = body.locals.push(dec);
        body.dec_to_local.insert(dec, local);
        body.artifacts.insert(local, name);
        local
    }

    /// Emits a read of `dec` in the current body. Globals reached from a non-entry body go
    /// through the entry frame's registers; a local in a capture cell reads the cell's one
    /// slot; everything else is an ordinary local read.
    pub(crate) fn read_binding(&mut self, dec: DecId) -> InstId {
        let local = self.local_for(dec);
        if self.body_for_dec(dec) != self.current_body {
            return self.current().get_entry(local);
        }
        let value = self.current().get_local(local);
        if self.is_cell(dec) {
            return self.current().get_field(value, 0, parse::AccessKind::Direct);
        }
        value
    }

    /// Does `dec` live in a capture cell (`Resolutions::capture_cells`). Its register holds
    /// the cell, an instance of the builtin `__Cell<T>`, and every body that names `dec`
    /// (its home and each closure that captures it) holds the same instance.
    /// r[impl lina.closure.capture-cell]
    pub(crate) fn is_cell(&self, dec: DecId) -> bool {
        self.resolutions.capture_cells.contains(&dec)
    }

    /// Binds `dec` to `value` where it is declared: a `let`, a pattern, a match arm. A
    /// local in a capture cell gets a fresh cell here, so a `let` inside a loop body makes
    /// one cell per pass. r[impl lina.closure.capture-loop]
    pub(crate) fn bind_binding(&mut self, dec: DecId, value: InstId) {
        let local = self.local_for(dec);
        let value = if self.is_cell(dec) { self.new_cell(value) } else { value };
        self.current().set_local(local, value);
    }

    /// A capture cell holding `value`: a `__Cell` instance, so its reads and writes are the
    /// struct field ops std's `Cell` uses, with no bound check.
    pub(crate) fn new_cell(&mut self, value: InstId) -> InstId {
        let adt = self.cell_adt.expect("builtin.mim declares `__Cell`");
        self.current().new_instance(adt, vec![value])
    }

    pub(crate) fn synthetic_local(&mut self, name: &str) -> Local {
        let body = &mut self.bodies[self.current_body];
        let local = body.locals.push(DecId::DANGLING);
        body.artifacts.insert(local, name.to_string());
        local
    }

    /// Exposed solely for regression tests asserting skipped stdlib bodies
    /// fail loudly instead of allocating empty stub bodies.
    #[doc(hidden)]
    pub fn lower_single_item_body_for_test(&mut self, dec: DecId) -> BodyId {
        self.item_body_for(dec)
    }

    // allocate-or-fetch the body associated with this dec. A native has no lowered
    // body, but `ref_body` still needs one when the native is used as a value
    // (`let f = from_json`) -- synthesize a trampoline that forwards its params to
    // CallNative. Call sites don't go through this (they emit CallNative directly).
    pub(crate) fn item_body_for(&mut self, dec: DecId) -> BodyId {
        if let Some(&bid) = self.item_bodies.get(&dec) {
            return bid;
        }
        assert!(
            !self.resolutions.skipped_std_bodies.contains(&dec),
            "skipped stdlib body `{}` was referenced during IR lowering",
            self.resolutions.decs[dec].name
        );
        let bid = self.bodies.push(Body::new());
        self.item_bodies.insert(dec, bid);
        if let solve::ResolvedDeclKind::Item {
            native: Some(native),
            ..
        } = &self.resolutions.decs[dec].kind
        {
            let native = *native;
            let Ty::Fn(header) = &self.resolutions.decs[dec].ty else {
                panic!("a native dec's ty is always a Ty::Fn")
            };
            let arity = header.parameters.len();
            self.in_body(bid, |ir| {
                let params: Vec<Local> = (0..arity)
                    .map(|i| ir.synthetic_local(&format!("$trampoline_arg{i}")))
                    .collect();
                ir.current_body_mut().params = params.clone();
                let args: Vec<InstId> = params.iter().map(|&p| ir.current().get_local(p)).collect();
                let ret = ir.current().call_native(native, args);
                ir.current().ret(ret);
            });
        }
        bid
    }

    /// A `multi fn` used as a value (`let f = combine`): the dec's own body is
    /// only the fallback, so `ref_body` needs a trampoline that forwards its
    /// params through the same first-match dispatch a call site emits.
    /// r[impl lina.multi]
    pub(crate) fn multi_trampoline(&mut self, dec: DecId) -> BodyId {
        if let Some(&bid) = self.multi_tramps.get(&dec) {
            return bid;
        }
        let bid = self.bodies.push(Body::new());
        self.multi_tramps.insert(dec, bid);
        let Ty::Fn(header) = &self.resolutions.decs[dec].ty else {
            panic!("a multi fn's dec ty is always a Ty::Fn")
        };
        let arity = header.parameters.len();
        self.in_body(bid, |ir| {
            let params: Vec<Local> = (0..arity)
                .map(|i| ir.synthetic_local(&format!("$trampoline_arg{i}")))
                .collect();
            ir.current_body_mut().params = params.clone();
            let args: Vec<InstId> = params.iter().map(|&p| ir.current().get_local(p)).collect();
            let ret = crate::ir::emit::dispatch_multi(ir, dec, args)
                .expect("a registered multi dispatches");
            ir.current().ret(ret);
        });
        bid
    }

    pub(super) fn current_body(&self) -> &Body {
        &self.bodies[self.current_body]
    }

    pub(super) fn current_body_mut(&mut self) -> &mut Body {
        &mut self.bodies[self.current_body]
    }
}

#[derive(Debug, Clone)]
pub struct LoopCtx {
    pub(crate) continuation: BlockId,
    pub(crate) exit: BlockId,
    pub(crate) breaks: Vec<(BlockId, InstId)>,
    pub(crate) continues: Vec<BlockId>,
    pub(crate) collection: Option<InstId>,
    pub(crate) cleanup_depth: usize,
    pub(crate) region_depth: usize,
    pub(crate) collects: Vec<BlockId>,
}

impl LoopCtx {
    pub(super) fn new(
        continuation: BlockId,
        exit: BlockId,
        collection: Option<InstId>,
        cleanup_depth: usize,
    ) -> Self {
        Self {
            continuation,
            exit,
            breaks: Vec::new(),
            continues: Vec::new(),
            collection,
            cleanup_depth,
            region_depth: 0,
            collects: Vec::new(),
        }
    }

    pub(super) fn with_region_depth(mut self, region_depth: usize) -> Self {
        self.region_depth = region_depth;
        self
    }
}

#[mutants::skip]
impl std::fmt::Display for Ir {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        // look upon my power
        write!(
            f,
            "{}",
            self.bodies
                .iter()
                .map(|(body_id, body)| {
                    std::iter::once(
                        (body_id != BodyId::ZERO).then(|| format!("body @{}", body_id.index())),
                    )
                    .flatten()
                    .chain(body.blocks.iter().map(|(block_id, block)| {
                        let instructions = block
                            .stream
                            .iter()
                            .map(|iid| {
                                format!(
                                    "    [ i{} ] {}",
                                    iid.index(),
                                    body.instructions[iid].ir_display(self),
                                )
                            })
                            .join("\n");

                        cfg_select! {
                            feature = "logging" => {
                                let name = body.block_names.get(&block_id).unwrap();
                            }
                            _ => {
                                let name = format!("b{}", block_id.index());
                            }
                        };

                        if instructions.is_empty() {
                            format!("{name}:")
                        } else {
                            format!("{name}:\n{instructions}")
                        }
                    }))
                    .join("\n")
                })
                .join("\n")
        )
    }
}

// impl IrDisplay for Body {
//     fn ir_display(&self, ir: &Ir) -> String {
//         let header = match self.name {
//             Some(n) => format!("fn @{} {}:", self.id.index(), ir.str(n)),
//             None if self.id.index() == 0 => String::new(), // for the root
//             None => format!("fn @{}:", self.id.index()),
//         };
//         let blocks = self
//             .blocks
//             .iter()
//             .map(|block| block.ir_display(ir))
//             .collect::<Vec<_>>()
//             .join("\n");
//         if header.is_empty() {
//             blocks
//         } else {
//             format!("{header}\n{blocks}")
//         }
//     }
// }
