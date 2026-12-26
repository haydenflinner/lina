//! Demand-driven checking and lowering for bundled standard library bodies.
//!
//! `Prepared::new` hoists and resolves all shipped declarations, pact impls,
//! bounds, `via` forwards, type members, defaults, and signatures eagerly.
//! Function and method bodies inside sources registered with
//! `Library::add_stdlib_source` that are pure declarations with explicit
//! return types are deferred until a user program actually reaches them
//! (directly, via operators/pact ops/`multi` calls, via implicit protocols
//! such as `Show`/`Ord`/`Approx`/`Opp`/`Cyclic`/`Arbitrary`, or transitively
//! from another materialized stdlib body).
//!
//! Set `LINA_LAZY_STD=0` to force eager checking of all stdlib bodies.

use std::collections::VecDeque;

use parse::{Ast, Item, ItemKind, NodeId, Stmt, StmtKind};
use shared::{AdtId, FileId, Located, PactId};

use crate::{
    FxHashMap, FxHashSet, Result, Solver,
    components::{DecId, Ribs, Ty, TyExt},
    traits::Solve,
};

/// Whether demand-driven stdlib body checking is enabled.
pub(crate) fn enabled() -> bool {
    !matches!(
        std::env::var("LINA_LAZY_STD"),
        Ok(v) if v == "0" || v.is_empty()
    )
}

/// Pointer back to one deferred stdlib function/method inside `shipped_asts`.
#[derive(Clone, Debug)]
pub(crate) struct LazyStdBody {
    pub(crate) ast_idx: usize,
    pub(crate) stmt_idx: usize,
    pub(crate) impl_item_idx: Option<usize>,
    pub(crate) file_id: FileId,
    pub(crate) impl_adt: Option<AdtId>,
    /// Present when this body was skipped at parse time using a build-time
    /// declaration/body-span index and must be parsed on demand from
    /// `LazyStdIndex::stub_sources[ast_idx]`.
    pub(crate) stub: Option<parse::built_decls::StubBodySpan>,
}

/// Immutable index produced once by `Prepared::new` and shared (`Arc`) across
/// every `Solver` cloned from that preparation.
#[derive(Clone, Default)]
pub(crate) struct LazyStdIndex {
    pub(crate) file_ribs: FxHashMap<FileId, Ribs>,
    pub(crate) entries: FxHashMap<DecId, LazyStdBody>,
    pub(crate) item_ids: FxHashSet<NodeId>,
    /// `(file_name, source_text, inherited_shadow)` indexed by `ast_idx` for
    /// files with stubbed bodies (empty when `built_decls` did not stub any).
    pub(crate) stub_sources: Vec<(String, String, [bool; 3])>,
    /// Lazy methods implementing implicit `Show`, keyed by target ADT.
    pub(crate) adt_implicit_methods: FxHashMap<AdtId, Vec<DecId>>,
    /// All lazy methods belonging to `(pact, member_name)` for pact-op dispatch.
    pub(crate) pact_methods: FxHashMap<(PactId, String), Vec<DecId>>,
    /// Reverse map from a pact's abstract member `DecId` (used by generic/bounded
    /// calls such as `T::cmp` or `T::iter`) to `(pact, member_name)` so all
    /// concrete lazy impls of that member materialize when the member is reached.
    pub(crate) member_dec_to_pact: FxHashMap<DecId, (PactId, String)>,
    /// All lazy methods implementing `Arbitrary` (needed when laws expand).
    pub(crate) arb_methods: Vec<DecId>,
    /// Map lengths right after `Prepared::new` finished so `materialize_lazy_std`
    /// seeds strictly from user code (never from hoisted stdlib decls themselves).
    pub(crate) base_node_decs_len: usize,
    pub(crate) base_op_decs_len: usize,
    pub(crate) base_multi_calls_len: usize,
    pub(crate) base_pact_ops_len: usize,
    /// Roots for unconditional IR lowering and eager operator dispatch.
    pub(crate) eager_std_refs: Vec<DecId>,
    /// Transitive callees recorded while solving each eager stdlib body
    /// (top-level fn, impl method, or pact default), so reaching an eager
    /// body also materializes any lazy helpers it calls.
    pub(crate) eager_body_deps: FxHashMap<DecId, Vec<DecId>>,
    /// Pact-op dispatches seen inside eager stdlib bodies, resolved into
    /// `eager_body_deps` during `finalize_lazy_std_index` once `pact_methods`
    /// is built.
    pub(crate) eager_pact_ops: Vec<(DecId, PactId, String)>,
    /// Eager bodies (unit-returning methods, pact defaults) inside lazy
    /// stdlib files: skipped at IR lowering unless transitively reached so
    /// unreached pact defaults never reference skipped `__pull_*` helpers.
    pub(crate) eager_std_bodies: FxHashSet<DecId>,
}

impl LazyStdIndex {
    pub(crate) fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Mutable cursor used only while `Prepared::new` runs `solve_bodies`.
#[derive(Clone, Default)]
pub(crate) struct LazyPrepareState {
    pub(crate) active: bool,
    pub(crate) lazy_files: FxHashSet<FileId>,
    pub(crate) file_ast_idx: FxHashMap<FileId, usize>,
    pub(crate) cur_file_id: FileId,
    pub(crate) cur_ast_idx: usize,
    pub(crate) cur_prelude: usize,
    pub(crate) cur_stmt_idx: usize,
    pub(crate) cur_impl_has_const: bool,
    pub(crate) stub_spans:
        FxHashMap<(usize, usize, Option<usize>), parse::built_decls::StubBodySpan>,
    pub(crate) index: LazyStdIndex,
}

/// Returns `true` when every top-level statement in `ast` is a pure declaration
/// (no executable statements, no `const`s, no `tests`, no `machine`, no
/// `refines`, no `poison`) so deferring its function bodies cannot skip any
/// initialization or compile-time evaluation.
pub(crate) fn file_is_lazy_safe(ast: &Ast) -> bool {
    ast.own_stmts().iter().all(|stmt| match stmt.kind() {
        StmtKind::Module(_) => true,
        StmtKind::Item(item) => matches!(
            item.kind(),
            ItemKind::Struct(_)
                | ItemKind::Enum(_)
                | ItemKind::TypeAlias(_)
                | ItemKind::Pact(_)
                | ItemKind::Impl(_)
                | ItemKind::Function(_)
                | ItemKind::Use(_)
        ),
        _ => false,
    })
}

/// Whether a top-level or impl `Function` item may have its body deferred.
pub(crate) fn fn_is_lazy_eligible(item: &Item, f: &parse::Function) -> bool {
    f.return_type.is_some()
        && f.ensures.is_empty()
        && !item.is_test()
        && !item
            .attrs()
            .iter()
            .any(|a| a.name.lexeme == "refines")
}

/// Build filtered ASTs for `Prepared::new`'s post-body passes: keep all
/// prelude and non-lazy statements, omitting only deferred function/method
/// bodies so the 11 post-body checkers never inspect unsolved ASTs.
/// Returns `Some(filtered)` only for ASTs that actually dropped at least one
/// deferred item, avoiding clones of unchanged ASTs.
pub(crate) fn filter_eager_asts(asts: &[&Ast], lazy_item_ids: &FxHashSet<NodeId>) -> Vec<Option<Ast>> {
    if lazy_item_ids.is_empty() {
        return vec![None; asts.len()];
    }
    let mut out = Vec::with_capacity(asts.len());
    for ast in asts {
        let prelude = ast.stmts().len().saturating_sub(ast.own_stmts().len());
        let mut changed = false;
        let mut stmts = Vec::with_capacity(ast.stmts().len());
        for (i, stmt) in ast.stmts().iter().enumerate() {
            if i < prelude {
                stmts.push(stmt.clone());
                continue;
            }
            if let StmtKind::Item(item) = stmt.kind() {
                if lazy_item_ids.contains(&item.id()) {
                    changed = true;
                    continue;
                }
                if let ItemKind::Impl(imp) = item.kind() {
                    if imp.items.iter().any(|m| lazy_item_ids.contains(&m.id())) {
                        changed = true;
                        if imp.items.iter().all(|m| lazy_item_ids.contains(&m.id())) {
                            continue;
                        }
                        let mut filtered = imp.clone();
                        filtered
                            .items
                            .retain(|m| !lazy_item_ids.contains(&m.id()));
                        stmts.push(Stmt::new(
                            StmtKind::Item(item.clone().with_kind(ItemKind::Impl(filtered))),
                            stmt.id(),
                            stmt.location(),
                        ));
                        continue;
                    }
                }
            }
            stmts.push(stmt.clone());
        }
        if changed {
            out.push(Some(ast.with_stmts(stmts, prelude)));
        } else {
            out.push(None);
        }
    }
    out
}

fn user_needs_all_std_bodies(user_asts: &[&Ast]) -> bool {
    user_asts.iter().any(|ast| {
        let text = ast.source_text();
        text.contains("sig!")
            || text.contains("fns!")
            || text.contains("graph!")
            || text.contains("fields!")
            || text.contains("variants!")
            || text.contains("std::meta")
    })
}

fn collect_adts_in_ty(ty: &Ty, out: &mut FxHashSet<AdtId>) {
    match ty {
        Ty::Adt(aid, args) | Ty::Identity(aid, args) => {
            out.insert(*aid);
            for a in args {
                collect_adts_in_ty(a, out);
            }
        }
        Ty::Array(inner, _) | Ty::Option(inner) | Ty::Result(inner) => {
            collect_adts_in_ty(inner, out);
        }
        Ty::Tuple(ts) | Ty::Union(ts) => {
            for t in ts {
                collect_adts_in_ty(t, out);
            }
        }
        Ty::Dict(k, v) => {
            collect_adts_in_ty(k, out);
            collect_adts_in_ty(v, out);
        }
        Ty::Fn(f) => {
            for p in &f.parameters {
                collect_adts_in_ty(&p.ty, out);
            }
            collect_adts_in_ty(&f.return_ty, out);
        }
        _ => {}
    }
}

impl Solver {
    /// Snapshot table cursors before solving an eager stdlib body during
    /// `Prepared::new` so its direct callee edges can be recorded.
    pub(crate) fn lazy_eager_mark(&self) -> Option<(usize, usize, usize, usize)> {
        let prep = self.lazy_prepare.as_ref()?;
        if !prep.active {
            return None;
        }
        Some((
            self.node_decs.len(),
            self.op_decs.len(),
            self.multi_calls.len(),
            self.pact_ops.len(),
        ))
    }

    /// Record callee edges added since `mark` under `caller_dec`.
    pub(crate) fn lazy_eager_finish(
        &mut self,
        caller_dec: Option<DecId>,
        mark: (usize, usize, usize, usize),
    ) {
        let Some(caller) = caller_dec else {
            return;
        };
        if self.lazy_prepare.is_none() {
            return;
        }
        let (nd0, od0, mc0, po0) = mark;
        let mut deps = Vec::new();
        for (_, &d) in self.node_decs.iter().skip(nd0) {
            if !deps.contains(&d) {
                deps.push(d);
            }
        }
        for (_, op) in self.op_decs.iter().skip(od0) {
            if !deps.contains(&op.dec) {
                deps.push(op.dec);
            }
        }
        for (_, &d) in self.multi_calls.iter().skip(mc0) {
            if !deps.contains(&d) {
                deps.push(d);
            }
        }
        if let Some(prep) = self.lazy_prepare.as_mut() {
            if prep.lazy_files.contains(&prep.cur_file_id) {
                prep.index.eager_std_bodies.insert(caller);
            }
            let entry = prep.index.eager_body_deps.entry(caller).or_default();
            for d in deps {
                if !entry.contains(&d) {
                    entry.push(d);
                }
            }
            for (_, pop) in self.pact_ops.iter().skip(po0) {
                for &pid in &pop.pids {
                    prep.index
                        .eager_pact_ops
                        .push((caller, pid, pop.method.clone()));
                }
            }
        }
    }

    /// Register a deferred stdlib function/method during `Prepared::new`.
    /// Returns `true` when the caller should skip solving its body now.
    pub(crate) fn maybe_defer_lazy_std_fn(
        &mut self,
        item: &Item,
        f: &parse::Function,
        impl_item_idx: Option<usize>,
        impl_ctx: Option<(AdtId, bool)>,
    ) -> bool {
        let Some(prep) = self.lazy_prepare.as_mut() else {
            return false;
        };
        if !prep.active || !prep.lazy_files.contains(&prep.cur_file_id) {
            return false;
        }
        if prep.cur_stmt_idx < prep.cur_prelude {
            return false;
        }
        if impl_item_idx.is_some() && prep.cur_impl_has_const {
            return false;
        }
        if !fn_is_lazy_eligible(item, f) {
            return false;
        }
        let Some(&dec) = self.node_decs.get(&item.id()) else {
            return false;
        };
        let stub = prep
            .stub_spans
            .remove(&(prep.cur_ast_idx, prep.cur_stmt_idx, impl_item_idx));
        let entry = LazyStdBody {
            ast_idx: prep.cur_ast_idx,
            stmt_idx: prep.cur_stmt_idx,
            impl_item_idx,
            file_id: prep.cur_file_id,
            impl_adt: impl_ctx.map(|(aid, _)| aid),
            stub,
        };
        prep.index.item_ids.insert(item.id());
        prep.index.entries.insert(dec, entry);
        true
    }

    /// Finalize `lazy_prepare` into the shared immutable `LazyStdIndex` after
    /// `Prepared::new` finishes solving eager items and before freezing.
    pub(crate) fn finalize_lazy_std_index(&mut self) {
        let Some(mut prep) = self.lazy_prepare.take() else {
            return;
        };
        assert!(
            prep.stub_spans.is_empty(),
            "build-time stubbed stdlib body was not deferred: {:?}",
            prep.stub_spans.keys().collect::<Vec<_>>()
        );
        let show_pact: Option<PactId> = self
            .pacts
            .iter()
            .find(|(_, p)| p.name == "Show")
            .map(|(pid, _)| pid);
        let arb_pact: Option<PactId> = self
            .pacts
            .iter()
            .find(|(_, p)| p.name == "Arbitrary")
            .map(|(pid, _)| pid);

        for (&dec, entry) in &prep.index.entries {
            if let Some(aid) = entry.impl_adt {
                // `Show::show` is dispatched implicitly by runtime `print`,
                // `dbg`, `warn`, `echo`, and f-strings without a direct
                // `node_dec`, so index it by target ADT.
                if let Some(show) = show_pact
                    && self.pact_impls.contains(&(show, aid))
                    && self.impl_member.get(&dec).is_some_and(|members| {
                        members.iter().any(|m| {
                            self.pacts[show].functions.contains_key(&self.decs[*m].name)
                        })
                    })
                {
                    prep.index
                        .adt_implicit_methods
                        .entry(aid)
                        .or_default()
                        .push(dec);
                }
                if let Some(arb) = arb_pact
                    && self.pact_impls.contains(&(arb, aid))
                    && self.impl_member.get(&dec).is_some_and(|members| {
                        members.iter().any(|m| {
                            self.pacts[arb].functions.contains_key(&self.decs[*m].name)
                        })
                    })
                {
                    prep.index.arb_methods.push(dec);
                }
            }
        }
        // Populate `pact_methods` and `member_dec_to_pact` from `pact_members`
        // for dynamic pact-op and bounded-generic method dispatch.
        let mut by_member_name: FxHashMap<&str, Vec<DecId>> = FxHashMap::default();
        for &dec in prep
            .index
            .entries
            .keys()
            .chain(prep.index.eager_std_bodies.iter())
        {
            if let Some(ms) = self.impl_member.get(&dec) {
                for m in ms {
                    let list = by_member_name
                        .entry(self.decs[*m].name.as_str())
                        .or_default();
                    if !list.contains(&dec) {
                        list.push(dec);
                    }
                }
            }
        }
        for (&(pid, ref name), &member_dec) in self.pact_members.iter() {
            prep.index
                .member_dec_to_pact
                .insert(member_dec, (pid, name.clone()));
            let member_name = self.decs[member_dec].name.as_str();
            if let Some(decs) = by_member_name.get(member_name) {
                let list = prep
                    .index
                    .pact_methods
                    .entry((pid, name.clone()))
                    .or_default();
                for &dec in decs {
                    if !list.contains(&dec) {
                        list.push(dec);
                    }
                }
            }
        }
        for (caller, pid, method) in std::mem::take(&mut prep.index.eager_pact_ops) {
            if let Some(list) = prep.index.pact_methods.get(&(pid, method)) {
                let entry = prep.index.eager_body_deps.entry(caller).or_default();
                for &d in list {
                    if !entry.contains(&d) {
                        entry.push(d);
                    }
                }
            }
        }
        prep.index.base_node_decs_len = self.node_decs.len();
        prep.index.base_op_decs_len = self.op_decs.len();
        prep.index.base_multi_calls_len = self.multi_calls.len();
        prep.index.base_pact_ops_len = self.pact_ops.len();
        // Record any lazy stdlib bodies called by eager stdlib code (e.g.
        // unit-returning helpers or `prelude.lina`), skipping hoisted item
        // self-entries and `impl` declarations.
        let mut eager_refs = FxHashSet::default();
        // Bodies outside lazy files are always lowered, even when user code
        // never calls them (e.g. zset::tally_table calls Tally::items).
        // Start the existing transitive walk at those callers. Eager bodies
        // inside lazy files still wait for an actual use.
        for &caller in prep.index.eager_body_deps.keys() {
            if !prep.index.eager_std_bodies.contains(&caller) {
                eager_refs.insert(caller);
            }
        }
        for op in self.op_decs.values() {
            if prep.index.entries.contains_key(&op.dec) {
                eager_refs.insert(op.dec);
            }
        }
        for &d in self.multi_calls.values() {
            if prep.index.entries.contains_key(&d) {
                eager_refs.insert(d);
            }
        }
        prep.index.eager_std_refs = eager_refs.into_iter().collect();
        self.lazy_std = crate::Shared::new(prep.index);
    }

    /// Transitively solve every deferred stdlib body reachable from user code
    /// (and return filtered ASTs containing only those materialized items so
    /// the post-body passes check them alongside the user ASTs).
    pub(crate) fn materialize_lazy_std(&mut self, user_asts: &[&Ast]) -> Result<Vec<Ast>> {
        if self.lazy_std.is_empty() && !self.from_stdlib_image {
            return Ok(Vec::new());
        }
        let index = self.lazy_std.clone();
        let force_all = user_needs_all_std_bodies(user_asts);
        let has_law_checks = user_asts.iter().any(|ast| {
            ast.stmts()
                .iter()
                .any(|s| s.location().file_id >= parse::LAW_FILE_BASE)
        });
        // Soundness check for image-loaded solves (which skip parsing `shipped_asts`):
        // if user code reaches ANY non-native shipped stdlib item (eager or lazy,
        // including `<builtin>`), law check, or reflection, trigger canonical fallback.
        if self.shipped_asts.is_none() && self.from_stdlib_image {
            let touches_shipped_body = force_all
                || has_law_checks
                || self
                    .node_decs
                    .iter()
                    .skip(index.base_node_decs_len)
                    .any(|(_, &dec)| {
                        !self.dec_to_native.contains_key(&dec)
                            && matches!(
                                self.decs.get(dec).map(|d| (&d.kind, d.location.file_id)),
                                Some((crate::components::DecKind::Item { .. }, fid))
                                    if fid >= crate::SHIPPED_FILE_BASE && fid != shared::PRELUDE_FILE
                            )
                    })
                || self
                    .op_decs
                    .iter()
                    .skip(index.base_op_decs_len)
                    .any(|(_, op)| {
                        !self.dec_to_native.contains_key(&op.dec)
                            && matches!(
                                self.decs.get(op.dec).map(|d| (&d.kind, d.location.file_id)),
                                Some((crate::components::DecKind::Item { .. }, fid))
                                    if fid >= crate::SHIPPED_FILE_BASE && fid != shared::PRELUDE_FILE
                            )
                    })
                || self
                    .multi_calls
                    .iter()
                    .skip(index.base_multi_calls_len)
                    .any(|(_, &dec)| !self.dec_to_native.contains_key(&dec))
                || self
                    .pact_ops
                    .iter()
                    .skip(index.base_pact_ops_len)
                    .any(|(_, pop)| {
                        pop.pids
                            .iter()
                            .any(|&pid| index.pact_methods.contains_key(&(pid, pop.method.clone())))
                    });
            if touches_shipped_body {
                self.needs_shipped_asts = true;
                return Ok(Vec::new());
            }
            // Also check implicit `Show` methods on user-visible ADTs.
            let mut seen_adts = FxHashSet::default();
            for (_, vid) in self.node_to_vid.local_iter() {
                let ty = Ty::Vid(*vid).normalized(self);
                collect_adts_in_ty(&ty, &mut seen_adts);
            }
            if seen_adts
                .iter()
                .any(|aid| index.adt_implicit_methods.contains_key(aid))
            {
                self.needs_shipped_asts = true;
                return Ok(Vec::new());
            }
            return Ok(Vec::new());
        }
        let Some(shipped_asts) = self.shipped_asts.clone() else {
            return Ok(Vec::new());
        };

        let mut queue: VecDeque<DecId> = VecDeque::new();
        let mut enqueued: FxHashSet<DecId> = FxHashSet::default();
        let mut eager_queue: VecDeque<DecId> = VecDeque::new();
        let mut seen_eager: FxHashSet<DecId> = FxHashSet::default();
        let enqueue = |dec: DecId,
                       q: &mut VecDeque<DecId>,
                       seen: &mut FxHashSet<DecId>,
                       eq: &mut VecDeque<DecId>,
                       seen_e: &mut FxHashSet<DecId>| {
            if index.entries.contains_key(&dec) {
                if seen.insert(dec) {
                    q.push_back(dec);
                }
            } else if (index.eager_std_bodies.contains(&dec)
                || index.eager_body_deps.contains_key(&dec))
                && seen_e.insert(dec)
            {
                eq.push_back(dec);
            }
            if let Some(key) = index.member_dec_to_pact.get(&dec)
                && let Some(list) = index.pact_methods.get(key)
            {
                for &impl_dec in list {
                    if index.entries.contains_key(&impl_dec) {
                        if seen.insert(impl_dec) {
                            q.push_back(impl_dec);
                        }
                    } else if index.eager_std_bodies.contains(&impl_dec) && seen_e.insert(impl_dec) {
                        eq.push_back(impl_dec);
                    }
                }
            }
        };
        let drain_eager = |eq: &mut VecDeque<DecId>,
                           q: &mut VecDeque<DecId>,
                           seen: &mut FxHashSet<DecId>,
                           seen_e: &mut FxHashSet<DecId>| {
            while let Some(edec) = eq.pop_front() {
                if let Some(deps) = index.eager_body_deps.get(&edec) {
                    for &d in deps {
                        if index.entries.contains_key(&d) {
                            if seen.insert(d) {
                                q.push_back(d);
                            }
                        } else if (index.eager_std_bodies.contains(&d)
                            || index.eager_body_deps.contains_key(&d))
                            && seen_e.insert(d)
                        {
                            eq.push_back(d);
                        }
                        if let Some(key) = index.member_dec_to_pact.get(&d)
                            && let Some(list) = index.pact_methods.get(key)
                        {
                            for &impl_dec in list {
                                if index.entries.contains_key(&impl_dec) {
                                    if seen.insert(impl_dec) {
                                        q.push_back(impl_dec);
                                    }
                                } else if index.eager_std_bodies.contains(&impl_dec)
                                    && seen_e.insert(impl_dec)
                                {
                                    eq.push_back(impl_dec);
                                }
                            }
                        }
                    }
                }
            }
        };

        if force_all {
            for &dec in index.entries.keys() {
                enqueue(dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
            }
            for &dec in &index.eager_std_bodies {
                seen_eager.insert(dec);
            }
        } else {
            if has_law_checks {
                for &dec in &index.arb_methods {
                    enqueue(dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                }
            }
            for &dec in &index.eager_std_refs {
                enqueue(dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
            }
            for (_, &dec) in self.node_decs.iter().skip(index.base_node_decs_len) {
                enqueue(dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
            }
            for (_, op) in self.op_decs.iter().skip(index.base_op_decs_len) {
                enqueue(op.dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
            }
            for (_, &dec) in self.multi_calls.iter().skip(index.base_multi_calls_len) {
                enqueue(dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
            }
            for (_, pop) in self.pact_ops.iter().skip(index.base_pact_ops_len) {
                for &pid in &pop.pids {
                    if let Some(list) = index.pact_methods.get(&(pid, pop.method.clone())) {
                        for &dec in list {
                            enqueue(dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                        }
                    }
                }
            }
            let mut seen_adts = FxHashSet::default();
            for (_, vid) in self.node_to_vid.local_iter() {
                let ty = Ty::Vid(*vid).normalized(self);
                collect_adts_in_ty(&ty, &mut seen_adts);
            }
            for aid in &seen_adts {
                if let Some(list) = index.adt_implicit_methods.get(aid) {
                    for &dec in list {
                        enqueue(dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                    }
                }
            }
            drain_eager(&mut eager_queue, &mut queue, &mut enqueued, &mut seen_eager);
        }

        if queue.is_empty() {
            self.reached_eager_std_bodies = seen_eager;
            return Ok(Vec::new());
        }

        let mut node_decs_cursor = self.node_decs.len();
        let mut op_decs_cursor = self.op_decs.len();
        let mut multi_calls_cursor = self.multi_calls.len();
        let mut pact_ops_cursor = self.pact_ops.len();
        let mut checked_adts: FxHashSet<AdtId> = FxHashSet::default();

        let saved_ribs = self.ribs.clone();
        let saved_in_prelude = self.in_prelude;
        let saved_show_self = self.show_self;
        let saved_fn_stack = std::mem::take(&mut self.fn_stack);
        let saved_loop_stack = std::mem::take(&mut self.loop_stack);
        let saved_cf = std::mem::take(&mut self.control_flow);

        self.in_prelude = true;
        let mut solve_res: Result<()> = Ok(());
        let mut materialized_by_ast: FxHashMap<usize, Vec<LazyStdBody>> = FxHashMap::default();
        let mut parsed_bodies: FxHashMap<(usize, usize, Option<usize>), parse::Expr> =
            FxHashMap::default();
        let mut parsed_meta: FxHashMap<usize, Vec<parse::built_decls::ParsedBodySliceMeta>> =
            FxHashMap::default();

        loop {
            // Each body can constrain earlier type variables. Scan all local
            // types once at the end of a wave of direct dependencies instead
            // of once per function. Implicit methods can themselves introduce
            // new types, so keep going until both dependency sets are closed.
            if queue.is_empty() && !force_all {
                let mut newly_seen = FxHashSet::default();
                for (_, vid) in self.node_to_vid.local_iter() {
                    let ty = Ty::Vid(*vid).normalized(self);
                    collect_adts_in_ty(&ty, &mut newly_seen);
                }
                for aid in newly_seen {
                    if checked_adts.insert(aid)
                        && let Some(list) = index.adt_implicit_methods.get(&aid)
                    {
                        for &d in list {
                            enqueue(d, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                        }
                    }
                }
                drain_eager(&mut eager_queue, &mut queue, &mut enqueued, &mut seen_eager);
            }
            let Some(dec) = queue.pop_front() else { break };
            if !self.materialized_std_bodies.insert(dec) {
                continue;
            }
            let entry = index.entries[&dec].clone();
            if let Some(ref stub_span) = entry.stub {
                let (ref file_name, ref source_text, inherited) =
                    index.stub_sources[entry.ast_idx];
                let parsed = parse::built_decls::parse_body_slice(
                    source_text,
                    stub_span,
                    entry.file_id,
                    file_name,
                    inherited,
                );
                if let Some(err) = parsed.errors.into_iter().next() {
                    solve_res = Err(err.into());
                    break;
                }
                self.ast_quantities
                    .extend(parsed.quantities.iter().map(|(&k, &v)| (k, v)));
                self.exact_literals
                    .extend(parsed.exact_literals.iter().copied());
                self.region_blocks
                    .extend(parsed.region_blocks.iter().map(|(&k, v)| (k, v.clone())));
                self.ast_quantity_units
                    .extend(parsed.quantity_units.iter().map(|(&k, v)| (k, v.clone())));
                parsed_meta
                    .entry(entry.ast_idx)
                    .or_default()
                    .push(parse::built_decls::ParsedBodySliceMeta {
                        quantities: parsed.quantities,
                        quantity_units: parsed.quantity_units,
                        exact_literals: parsed.exact_literals,
                        directions: parsed.directions,
                        region_blocks: parsed.region_blocks,
                        linear_meta: parsed.linear_meta,
                        echo_meta: parsed.echo_meta,
                    });
                parsed_bodies.insert(
                    (entry.ast_idx, entry.stmt_idx, entry.impl_item_idx),
                    parsed.expr,
                );
            }
            let body_override = parsed_bodies.get(&(entry.ast_idx, entry.stmt_idx, entry.impl_item_idx));
            materialized_by_ast
                .entry(entry.ast_idx)
                .or_default()
                .push(entry.clone());
            if let Some(file_ribs) = index.file_ribs.get(&entry.file_id) {
                self.ribs = file_ribs.clone();
            }
            let r = self.solve_lazy_std_entry(&shipped_asts, &entry, body_override);
            if let Err(err) = r {
                solve_res = Err(err);
                break;
            }
            if !force_all {
                for (_, &d) in self.node_decs.iter().skip(node_decs_cursor) {
                    enqueue(d, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                }
                node_decs_cursor = self.node_decs.len();

                for (_, op) in self.op_decs.iter().skip(op_decs_cursor) {
                    enqueue(op.dec, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                }
                op_decs_cursor = self.op_decs.len();

                for (_, &d) in self.multi_calls.iter().skip(multi_calls_cursor) {
                    enqueue(d, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                }
                multi_calls_cursor = self.multi_calls.len();

                for (_, pop) in self.pact_ops.iter().skip(pact_ops_cursor) {
                    for &pid in &pop.pids {
                        if let Some(list) = index.pact_methods.get(&(pid, pop.method.clone())) {
                            for &d in list {
                                enqueue(d, &mut queue, &mut enqueued, &mut eager_queue, &mut seen_eager);
                            }
                        }
                    }
                }
                pact_ops_cursor = self.pact_ops.len();

                drain_eager(&mut eager_queue, &mut queue, &mut enqueued, &mut seen_eager);
            }
        }

        self.ribs = saved_ribs;
        self.in_prelude = saved_in_prelude;
        self.show_self = saved_show_self;
        self.fn_stack = saved_fn_stack;
        self.loop_stack = saved_loop_stack;
        self.control_flow = saved_cf;
        self.reached_eager_std_bodies = seen_eager;
        solve_res?;

        let mut ast_idxs: Vec<usize> = materialized_by_ast.keys().copied().collect();
        ast_idxs.sort_unstable();
        let mut updated_shipped = (!parsed_bodies.is_empty()).then(|| (*shipped_asts).clone());
        let mut out = Vec::with_capacity(ast_idxs.len());
        for ast_idx in ast_idxs {
            let ast = &shipped_asts[ast_idx];
            let entries = &materialized_by_ast[&ast_idx];
            let mut top_fns: FxHashSet<usize> = FxHashSet::default();
            let mut impl_methods: FxHashMap<usize, FxHashSet<usize>> = FxHashMap::default();
            for e in entries {
                match e.impl_item_idx {
                    None => {
                        top_fns.insert(e.stmt_idx);
                    }
                    Some(mi) => {
                        impl_methods.entry(e.stmt_idx).or_default().insert(mi);
                    }
                }
            }
            let mut stmts = Vec::new();
            for (stmt_idx, stmt) in ast.stmts().iter().enumerate() {
                if top_fns.contains(&stmt_idx) {
                    if let Some(body) = parsed_bodies.get(&(ast_idx, stmt_idx, None))
                        && let StmtKind::Item(item) = stmt.kind()
                        && let ItemKind::Function(f) = item.kind()
                    {
                        let mut nf = f.clone();
                        nf.body = body.clone();
                        let patched = Stmt::new(
                            StmtKind::Item(item.clone().with_kind(ItemKind::Function(nf))),
                            stmt.id(),
                            stmt.location(),
                        );
                        if let Some(shipped) = updated_shipped.as_mut() {
                            shipped[ast_idx].stmts_mut()[stmt_idx] = patched.clone();
                        }
                        stmts.push(patched);
                    } else {
                        stmts.push(stmt.clone());
                    }
                } else if let Some(keep_methods) = impl_methods.get(&stmt_idx)
                    && let StmtKind::Item(item) = stmt.kind()
                    && let ItemKind::Impl(imp) = item.kind()
                {
                    let mut filtered = imp.clone();
                    let mut shipped_imp = updated_shipped.as_ref().map(|_| imp.clone());
                    filtered.items = imp
                        .items
                        .iter()
                        .enumerate()
                        .filter(|(mi, _)| keep_methods.contains(mi))
                        .map(|(mi, m)| {
                            if let Some(body) = parsed_bodies.get(&(ast_idx, stmt_idx, Some(mi)))
                                && let ItemKind::Function(f) = m.kind()
                            {
                                let mut nf = f.clone();
                                nf.body = body.clone();
                                let patched = m.clone().with_kind(ItemKind::Function(nf));
                                if let Some(si) = shipped_imp.as_mut() {
                                    si.items[mi] = patched.clone();
                                }
                                patched
                            } else {
                                m.clone()
                            }
                        })
                        .collect();
                    if let Some(si) = shipped_imp
                        && let Some(shipped) = updated_shipped.as_mut()
                    {
                        shipped[ast_idx].stmts_mut()[stmt_idx] = Stmt::new(
                            StmtKind::Item(item.clone().with_kind(ItemKind::Impl(si))),
                            stmt.id(),
                            stmt.location(),
                        );
                    }
                    stmts.push(Stmt::new(
                        StmtKind::Item(item.clone().with_kind(ItemKind::Impl(filtered))),
                        stmt.id(),
                        stmt.location(),
                    ));
                }
            }
            if !stmts.is_empty() {
                let mut post_ast = ast.with_stmts(stmts, 0);
                if let Some(metas) = parsed_meta.remove(&ast_idx) {
                    for m in metas {
                        post_ast.merge_body_meta(
                            m.quantities.clone(),
                            m.quantity_units.clone(),
                            m.exact_literals.clone(),
                            m.directions.clone(),
                            m.region_blocks.clone(),
                            m.linear_meta.clone(),
                            m.echo_meta.clone(),
                        );
                        if let Some(shipped) = updated_shipped.as_mut() {
                            shipped[ast_idx].merge_body_meta(
                                m.quantities,
                                m.quantity_units,
                                m.exact_literals,
                                m.directions,
                                m.region_blocks,
                                m.linear_meta,
                                m.echo_meta,
                            );
                        }
                    }
                }
                out.push(post_ast);
            }
        }
        if let Some(shipped) = updated_shipped {
            self.materialized_shipped_asts = Some(std::rc::Rc::new(shipped));
        }
        Ok(out)
    }

    fn solve_lazy_std_entry(
        &mut self,
        shipped_asts: &[Ast],
        entry: &LazyStdBody,
        body_override: Option<&parse::Expr>,
    ) -> Result<()> {
        let stmt = &shipped_asts[entry.ast_idx].stmts()[entry.stmt_idx];
        let StmtKind::Item(item) = stmt.kind() else {
            return Ok(());
        };
        match (entry.impl_item_idx, item.kind()) {
            (None, ItemKind::Function(f)) => {
                if self.touch_node(item.id()) {
                    let ty = if let Some(body) = body_override {
                        let mut nf = f.clone();
                        nf.body = body.clone();
                        nf.solve(item.id(), item.location(), self)?
                    } else {
                        f.solve(item.id(), item.location(), self)?
                    };
                    let vid = self.node_vid(item.id());
                    self.register_sub(vid, ty)
                        .map_err(|e| e.into_type_mismatch(self, item.location()))?;
                }
                Ok(())
            }
            (Some(mi), ItemKind::Impl(imp)) => {
                if let Some(body) = body_override
                    && let ItemKind::Function(f) = imp.items[mi].kind()
                {
                    let mut nf = f.clone();
                    nf.body = body.clone();
                    let patched = imp.items[mi].clone().with_kind(ItemKind::Function(nf));
                    crate::traits::solve_lazy_impl_method(imp, &patched, self)
                } else {
                    crate::traits::solve_lazy_impl_method(imp, &imp.items[mi], self)
                }
            }
            _ => Ok(()),
        }
    }
}
