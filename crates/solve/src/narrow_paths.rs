//! Narrowing on stable paths: `p.a`, `d["k"]`, `d[k]`, `p.items[i].name`.
//!
//! A null test on a local narrows the local's dec. A path has no dec of its own, so each
//! stable path gets a synthetic one from a reserved range, and the existing narrow stack
//! (`active_narrows`: push, truncate, early-exit carry, `&&`) works on it unchanged.
//!
//! A write can make a narrowed path null again, so a path is re-keyed (given a fresh
//! synthetic dec) when a statement assigns to it or to a prefix of it, or when a call can
//! mutate its container: a method call whose receiver is the root or a strict prefix, a
//! call that takes the root as an argument, or any call at all when the root is a top-level
//! `let` (a function body reaches it directly). A re-keyed path keeps no narrowing from before
//! the write, even after the scope that wrote it ends.
// r[impl lina.union.narrow.path]

use crate::{FxHashMap, components::*, solver::Solver};
use parse::{Access, AccessKind, Expr, ExprKind, Literal, Stmt, StmtKind};

/// The first synthetic dec. Real decs never reach it; the primitive sentinels sit above it.
const PATH_DEC_BASE: u32 = 0xF000_0000;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
pub(crate) enum PathSeg {
    Field(String),
    Key(String),
}

pub(crate) type PathKey = (DecId, Vec<PathSeg>);

#[derive(Default, Clone)]
pub(crate) struct PathNarrows {
    keys: FxHashMap<PathKey, DecId>,
    next: u32,
    /// Open payload types of options that a null test proved non-null (`let x = l.get(k)`
    /// before `l`'s value type is known). `x!` on one of them passes through.
    payloads: Vec<shared::Vid>,
}

impl Solver {
    /// `e` as a stable path: a local (or `self`) root, then fields and pure keys.
    pub(crate) fn stable_path(&self, e: &Expr) -> Option<PathKey> {
        match e.kind() {
            ExprKind::Grouping(g) => self.stable_path(&g.inner),
            ExprKind::Ident(ident) => {
                let dec = self.ribs.resolve(ident)?;
                let stable = matches!(self.decs.get(dec).map(|d| &d.kind), Some(DecKind::Local | DecKind::LoopVar | DecKind::Global))
                    || ident.lexeme == "self";
                stable.then(|| (dec, Vec::new()))
            }
            ExprKind::Access(Access::Dot { left, right, kind: AccessKind::Direct }) => {
                let ExprKind::Ident(field) = right.kind() else { return None };
                let (root, mut segs) = self.stable_path(left)?;
                segs.push(PathSeg::Field(field.lexeme.clone()));
                Some((root, segs))
            }
            ExprKind::Access(Access::Square { left, key, kind: AccessKind::Direct }) => {
                let seg = match key.kind() {
                    ExprKind::Literal(Literal::String(s)) => PathSeg::Key(format!("s:{s}")),
                    ExprKind::Literal(Literal::Int(n)) => PathSeg::Key(format!("i:{n}")),
                    ExprKind::Ident(_) => {
                        let (kd, ks) = self.stable_path(key)?;
                        if !ks.is_empty() {
                            return None;
                        }
                        PathSeg::Key(format!("d:{}", kd.index()))
                    }
                    _ => return None,
                };
                let (root, mut segs) = self.stable_path(left)?;
                segs.push(seg);
                Some((root, segs))
            }
            _ => None,
        }
    }

    /// The synthetic dec standing for a path of one segment or more.
    pub(crate) fn path_dec(&mut self, e: &Expr) -> Option<DecId> {
        let key = self.stable_path(e)?;
        if key.1.is_empty() {
            return None;
        }
        if let Some(&dec) = self.path_narrows.keys.get(&key) {
            return Some(dec);
        }
        let dec = self.fresh_path_dec();
        self.path_narrows.keys.insert(key, dec);
        Some(dec)
    }

    fn fresh_path_dec(&mut self) -> DecId {
        let dec = DecId::from(PATH_DEC_BASE + self.path_narrows.next);
        self.path_narrows.next += 1;
        dec
    }

    /// The narrowed type of a path read, when a test proved one.
    pub(crate) fn path_narrowed(&self, e: &Expr) -> Option<Ty> {
        let key = self.stable_path(e)?;
        let dec = *self.path_narrows.keys.get(&key)?;
        self.active_narrows.iter().rev().find(|(d, _)| *d == dec).map(|(_, ty)| ty.clone())
    }

    /// Records `ty` as the payload of an option that a test proved non-null. Only an open
    /// payload needs the record: a closed one already reads as a non-option type.
    pub(crate) fn note_nonnull_payload(&mut self, ty: &Ty) {
        if let Ty::Vid(v) = ty {
            self.path_narrows.payloads.push(*v);
        }
    }

    /// True when `v` is still the open payload of an option that a test proved non-null.
    fn is_nonnull_payload(&self, v: shared::Vid) -> bool {
        self.path_narrows
            .payloads
            .iter()
            .any(|p| Ty::Vid(*p).normalized(self) == Ty::Vid(v))
    }

    /// `inner!`, `inner?` or `inner ?? x` where a test already proved the path or local
    /// `inner` non-null: the operator has nothing left to do, so the node reads as `inner`
    /// itself. Code written before this narrowing keeps its `d[k]!` after `if k in d` and its
    /// `v!` after `if v == null { break }`. The narrowed type can still be open (`x` came from
    /// `l.get(k)` before `l`'s value type was known): when the test recorded that open type as
    /// an option's payload, the operator passes through too.
    // r[impl lina.union.narrow.open-payload]
    pub(crate) fn narrowed_passthrough(&mut self, id: parse::NodeId, inner: &Expr, inner_ty: &Ty) -> Option<Ty> {
        match inner_ty {
            Ty::Option(_) | Ty::Result(_) | Ty::Null => return None,
            Ty::Vid(v) if !self.is_nonnull_payload(*v) => return None,
            _ => {}
        }
        let narrowed_local = inner.as_ident().and_then(|i| self.ribs.resolve(i)).is_some_and(|dec| self.active_narrows.iter().any(|(d, _)| *d == dec));
        if !narrowed_local {
            self.path_narrowed(inner)?;
        }
        self.rewrites.insert(id, inner.clone());
        Some(inner_ty.clone())
    }

    pub(crate) fn path_keys_snapshot(&self) -> FxHashMap<PathKey, DecId> {
        self.path_narrows.keys.clone()
    }

    /// Puts `keys` in place and hands back the keys that were there.
    pub(crate) fn path_keys_swap(&mut self, keys: FxHashMap<PathKey, DecId>) -> FxHashMap<PathKey, DecId> {
        std::mem::replace(&mut self.path_narrows.keys, keys)
    }

    /// After both arms of an `if`: a path either arm re-keyed stays re-keyed.
    pub(crate) fn path_keys_join(&mut self, before: &FxHashMap<PathKey, DecId>, other: FxHashMap<PathKey, DecId>) {
        for (key, dec) in other {
            match (before.get(&key), self.path_narrows.keys.get(&key)) {
                (Some(old), Some(now)) if *old == dec || *now != *old => {}
                (Some(_), _) => {
                    let fresh = self.fresh_path_dec();
                    self.path_narrows.keys.insert(key, fresh);
                }
                (None, Some(_)) => {}
                (None, None) => {
                    self.path_narrows.keys.insert(key, dec);
                }
            }
        }
    }

    /// Ends the narrowing of every path under `root` that starts with `prefix`
    /// (`strict`: and is longer than it).
    fn rekey_paths(&mut self, root: DecId, prefix: &[PathSeg], strict: bool) {
        let hit: Vec<PathKey> = self
            .path_narrows
            .keys
            .keys()
            .filter(|(r, segs)| *r == root && segs.starts_with(prefix) && (!strict || segs.len() > prefix.len()))
            .cloned()
            .collect();
        for key in hit {
            let dec = self.fresh_path_dec();
            self.path_narrows.keys.insert(key, dec);
        }
    }

    /// Before an assignment: the target path and everything under it lose their narrowing.
    pub(crate) fn paths_before_stmt(&mut self, stmt: &Stmt) {
        if self.path_narrows.keys.is_empty() {
            return;
        }
        if let StmtKind::Assignment(a) = stmt.kind()
            && let Some((root, segs)) = self.stable_path(&a.left)
        {
            self.rekey_paths(root, &segs, false);
        }
    }

    /// After a statement: a call that can mutate a container ends the narrowing below it.
    pub(crate) fn paths_after_stmt(&mut self, stmt: &Stmt) {
        if self.path_narrows.keys.is_empty() {
            return;
        }
        let mut hits = Vec::new();
        let exprs: Vec<&Expr> = match stmt.kind() {
            StmtKind::Expr(e) => vec![e],
            StmtKind::Assignment(a) => vec![&a.right],
            StmtKind::Let(l) => vec![&l.right],
            _ => vec![],
        };
        for e in exprs {
            self.mutating_calls(e, &mut hits);
        }
        for (root, segs, strict) in hits {
            self.rekey_paths(root, &segs, strict);
        }
    }

    fn mutating_calls(&self, e: &Expr, hits: &mut Vec<(DecId, Vec<PathSeg>, bool)>) {
        if let ExprKind::Call(call) = e.kind() {
            // a function body reaches a top-level `let` directly: any call may write it
            for (root, _) in self.path_narrows.keys.keys() {
                if matches!(self.decs.get(*root).map(|d| &d.kind), Some(DecKind::Global)) {
                    hits.push((*root, Vec::new(), false));
                }
            }
            if let ExprKind::Access(Access::Dot { left, .. }) = call.left.kind()
                && let Some((root, segs)) = self.stable_path(left)
            {
                hits.push((root, segs, true));
            }
            for arg in &call.arguments {
                if let Some((root, segs)) = self.stable_path(&arg.value)
                    && segs.is_empty()
                {
                    hits.push((root, segs, false));
                }
            }
        }
        for child in crate::atoms::children(e) {
            self.mutating_calls(child, hits);
        }
    }
}
