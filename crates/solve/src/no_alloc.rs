//! Static zero-GC-allocation verification for `@no_alloc` functions and methods.
//!
//! Functions and methods annotated with `@no_alloc` are statically verified to
//! perform zero GC heap allocations:
//! - Allowed: scalar arithmetic/comparisons, control flow, reading/writing
//!   existing variables and pre-allocated buffers via indexing or `inout`,
//!   unboxed `value struct`s (`AdtFlags::IS_VALUE`, up to 4 inline scalars),
//!   unit enum variants, calls to other `@no_alloc` functions/methods, and
//!   calls to `@no_alloc`-verified stdlib natives.
//! - Rejected: GC string construction (`f"..."`, string concatenation `+`),
//!   list/dict/tuple literals, comprehensions (`collect`), closures, boxed
//!   struct/enum allocations, dynamic function calls, and calls to functions
//!   or natives not verified as `@no_alloc`.

use crate::{
    Result, Solver,
    components::{AdtFlags, DecKind, Ty, TyExt},
    errors::ContractViolation,
};
use parse::{
    Ast, EvaluationOp, Expr, ExprKind, Function, Item, ItemKind, Literal, Stmt, StmtKind,
    errors::Misdirection,
    expr::Access,
    no_alloc::validate_no_alloc_attrs,
};
use shared::{Located, Location};

/// Check every `@no_alloc` attribute and body across all solved ASTs.
pub(crate) fn check(solver: &Solver, asts: &[&Ast]) -> Result<()> {
    for ast in asts {
        for stmt in ast.stmts() {
            check_stmt_items(solver, stmt)?;
        }
    }
    Ok(())
}

fn check_stmt_items(solver: &Solver, stmt: &Stmt) -> Result<()> {
    if let StmtKind::Item(item) = stmt.kind() {
        check_item(solver, item)?;
    }
    Ok(())
}

fn check_item(solver: &Solver, item: &Item) -> Result<()> {
    match item.kind() {
        ItemKind::Function(f) => {
            let is_no_alloc = validate_no_alloc_attrs(item.attrs()).map_err(|err| {
                Misdirection {
                    src: solver.src(err.at),
                    at: err.at.into(),
                    msg: err.msg.into(),
                    label: err.label.into(),
                }
            })?;
            if is_no_alloc {
                check_fn_body(solver, f)?;
            }
        }
        ItemKind::Impl(imp) => {
            for member in &imp.items {
                check_item(solver, member)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn check_fn_body(solver: &Solver, f: &Function) -> Result<()> {
    let mut ctx = BodyCheck {
        solver,
        fn_name: &f.name.lexeme,
    };
    ctx.expr(&f.body)
}

/// Returns true when a stdlib native is verified to allocate zero GC objects.
fn is_no_alloc_native(name: &str) -> bool {
    matches!(
        name,
        // Scalar & numeric methods / std::math
        "abs"
            | "min"
            | "max"
            | "clamp"
            | "floor"
            | "ceil"
            | "round"
            | "trunc"
            | "signum"
            | "to_float"
            | "to_int"
            | "is_nan"
            | "is_infinite"
            | "is_finite"
            | "sqrt"
            | "sin"
            | "cos"
            | "tan"
            | "asin"
            | "acos"
            | "atan"
            | "atan2"
            | "exp"
            | "ln"
            | "log2"
            | "log10"
            | "pow"
            | "hypot"
            // std::bits (all scalar / inline U128 bit ops)
            | "wrapping_add"
            | "wrapping_sub"
            | "wrapping_mul"
            | "wrapping_neg"
            | "ushr"
            | "shl"
            | "rotl"
            | "rotr"
            | "ctz"
            | "clz"
            | "popcnt"
            | "bswap"
            | "bit_reverse"
            | "mul_wide_lo"
            | "mul_wide_hi"
            | "mul_wide"
            | "add_carry"
            | "sub_borrow"
            | "f64_to_bits"
            | "f64_from_bits"
            | "f32_to_bits"
            | "f32_from_bits"
            // Zero-alloc collection/str/Bytes queries & fixed-width readers
            | "len"
            | "is_empty"
            | "contains"
            | "starts_with"
            | "ends_with"
            | "index_of"
            | "ord"
            | "get"
            | "byte_at"
            | "read_u16_le"
            | "read_u16_be"
            | "read_u32_le"
            | "read_u32_be"
            | "read_i32_le"
            | "read_u64_le"
            | "read_u64_be"
            | "read_i64_le"
            | "read_f32_le"
            | "read_f64_le"
            | "view_offset"
            | "view_len"
            | "backing_len"
            | "shares_backing"
            // std::cuckoo zero-alloc filter operations
            | "cuckoo_insert_str"
            | "cuckoo_insert_bytes"
            | "cuckoo_insert_hash"
            | "cuckoo_insert_unique_str"
            | "cuckoo_insert_unique_hash"
            | "cuckoo_insert_overwrite_str"
            | "cuckoo_insert_overwrite_hash"
            | "cuckoo_contains_str"
            | "cuckoo_contains_bytes"
            | "cuckoo_contains_hash"
            | "cuckoo_delete_str"
            | "cuckoo_delete_bytes"
            | "cuckoo_delete_hash"
            | "cuckoo_clear"
            | "cuckoo_len"
            | "cuckoo_capacity"
            | "cuckoo_bucket_count"
            | "cuckoo_memory_bytes"
            | "cuckoo_load_factor"
            | "cuckoo_drop"
            | "insert"
            | "insert_bytes"
            | "insert_hash"
            | "insert_unique"
            | "insert_unique_hash"
            | "insert_overwrite"
            | "insert_overwrite_hash"
            | "contains_bytes"
            | "contains_hash"
            | "delete"
            | "delete_bytes"
            | "delete_hash"
            | "clear"
            | "capacity"
            | "bucket_count"
            | "memory_bytes"
            | "load_factor"
            | "hash_str"
            | "hash_bytes"
            | "close"
            // std::fs::Mmap zero-alloc read/search operations
            | "find_byte"
            | "rfind_byte"
            | "find_bytes"
            | "rfind_bytes"
            | "find_str"
            | "rfind_str"
            // std::unicode zero-alloc width/classification operations
            | "char_width"
            | "display_width"
            | "is_control"
            | "sanitized_width"
            | "codepoint_at"
            // std::tty zero-alloc queries
            | "is_tty_stdin"
            | "is_tty_stdout"
    )
}

/// Returns true when constructing a value of `ty` does not allocate on the GC heap
/// (unboxed `value struct` or zero-field unit enum variant).
fn is_unboxed_adt(solver: &Solver, ty: &Ty) -> bool {
    let norm = ty.clone().normalized(solver);
    let Some(aid) = norm.as_adt().copied() else {
        return false;
    };
    let adt = &solver.adts[aid];
    if adt.flags.contains(AdtFlags::IS_VALUE) || adt.name == "dec" {
        return true;
    }
    // Zero-field unit structs and unit enum variants carry no heap payload.
    !adt.variants.is_empty() && adt.variants.values().all(|v| v.is_empty())
}

struct BodyCheck<'a> {
    solver: &'a Solver,
    fn_name: &'a str,
}

impl<'a> BodyCheck<'a> {
    fn fail(&self, at: Location, reason: impl Into<String>, help: impl Into<String>) -> Result<()> {
        Err(ContractViolation {
            src: self.solver.src(at),
            at: at.into(),
            contract: "@no_alloc".into(),
            fn_name: self.fn_name.to_string(),
            reason: reason.into(),
            help: help.into(),
        }
        .into())
    }

    fn stmt(&mut self, stmt: &Stmt) -> Result<()> {
        match stmt.kind() {
            StmtKind::Expr(e) => self.expr(e),
            StmtKind::Let(l) => {
                self.expr(&l.right)?;
                if let Some(el) = &l.else_branch {
                    self.expr(el)?;
                }
                Ok(())
            }
            StmtKind::Assignment(a) => {
                self.expr(&a.left)?;
                self.expr(&a.right)
            }
            _ => Ok(()),
        }
    }

    fn expr(&mut self, expr: &Expr) -> Result<()> {
        match expr.kind() {
            ExprKind::FString(_) => self.fail(
                expr.location(),
                "format string allocates a new GC string inside `@no_alloc` function",
                "format strings outside `@no_alloc` or write into a pre-allocated buffer",
            ),
            ExprKind::Collect(_) => self.fail(
                expr.location(),
                "comprehension (`collect`) allocates a new GC collection inside `@no_alloc` function",
                "mutate a pre-allocated buffer via `inout` instead of collecting a new list",
            ),
            ExprKind::Closure(_) => self.fail(
                expr.location(),
                "closure literal allocates a GC closure object inside `@no_alloc` function",
                "call a named `@no_alloc` function directly instead of creating a closure",
            ),
            ExprKind::Literal(lit) => self.check_literal(expr, lit),
            ExprKind::Evaluation(e) => {
                self.expr(&e.left)?;
                self.expr(&e.right)?;
                if matches!(e.op, EvaluationOp::Plus) {
                    if let Some(ty) = self.solver.node_ty(expr.id()) {
                        let norm = ty.normalized(self.solver);
                        if matches!(norm, Ty::Str | Ty::Array(_, _)) {
                            return self.fail(
                                expr.location(),
                                format!(
                                    "`+` on `{norm}` allocates a new GC buffer inside `@no_alloc` function"
                                ),
                                "write into a pre-allocated `inout` buffer or move concatenation outside `@no_alloc`",
                            );
                        }
                    }
                }
                Ok(())
            }
            ExprKind::Call(call) => {
                self.expr(&call.left)?;
                for arg in &call.arguments {
                    self.expr(&arg.value)?;
                }
                let callee_dec = self
                    .solver
                    .node_decs
                    .get(&call.left.id())
                    .copied()
                    .or_else(|| match call.left.kind() {
                        ExprKind::Ident(id) => self.solver.node_decs.get(&id.id).copied(),
                        _ => None,
                    });
                if let Some(dec) = callee_dec {
                    match &self.solver.decs[dec].kind {
                        DecKind::Item { .. } => {
                            let callee_name = self.solver.decs[dec].name.clone();
                            // Tuple struct or enum variant constructor call.
                            if let Some(res_ty) = self.solver.node_ty(expr.id()) {
                                let callee_ty = self
                                    .solver
                                    .node_ty(call.left.id())
                                    .map(|t| t.normalized(self.solver));
                                if !matches!(callee_ty, Some(Ty::Fn(_))) {
                                    if is_unboxed_adt(self.solver, &res_ty) {
                                        return Ok(());
                                    }
                                    return self.fail(
                                        expr.location(),
                                        format!(
                                            "constructing `{callee_name}` allocates a boxed GC object inside `@no_alloc` function"
                                        ),
                                        "use a `value struct` (<= 4 scalar fields) or unit enum variant, or remove `@no_alloc`",
                                    );
                                }
                            }
                            if self.solver.dec_to_native.contains_key(&dec) {
                                if !is_no_alloc_native(&callee_name) {
                                    return self.fail(
                                        expr.location(),
                                        format!(
                                            "native `{callee_name}` may allocate on the GC heap inside `@no_alloc` function"
                                        ),
                                        "call only `@no_alloc`-verified natives or move allocation outside `@no_alloc`",
                                    );
                                }
                                return Ok(());
                            }
                            let callee_no_alloc = self
                                .solver
                                .fn_contracts
                                .get(&dec)
                                .is_some_and(|c| c.no_alloc);
                            if !callee_no_alloc {
                                return self.fail(
                                    expr.location(),
                                    format!(
                                        "callee `{callee_name}` is not declared `@no_alloc`"
                                    ),
                                    format!(
                                        "mark `{callee_name}` as `@no_alloc` or remove `@no_alloc` from `{}`",
                                        self.fn_name
                                    ),
                                );
                            }
                            Ok(())
                        }
                        _ => self.fail(
                            expr.location(),
                            "indirect call through a local/closure value is not statically proven `@no_alloc`",
                            "call a named `@no_alloc` function directly",
                        ),
                    }
                } else {
                    // Check if this is an enum variant or value-struct constructor without a fn dec.
                    if let Some(res_ty) = self.solver.node_ty(expr.id())
                        && is_unboxed_adt(self.solver, &res_ty)
                    {
                        return Ok(());
                    }
                    self.fail(
                        expr.location(),
                        "callee cannot be statically verified as `@no_alloc`",
                        "call a named `@no_alloc` function or `@no_alloc`-verified native",
                    )
                }
            }
            ExprKind::Block(b) => {
                for s in &b.body {
                    self.stmt(s)?;
                }
                if let Some(tail) = &b.yielded_expr {
                    self.expr(tail)?;
                }
                Ok(())
            }
            ExprKind::If(i) => {
                self.expr(&i.condition)?;
                self.expr(&i.main_body)?;
                if let Some(el) = &i.else_expr {
                    self.expr(el)?;
                }
                Ok(())
            }
            ExprKind::While(w) => {
                self.expr(&w.header)?;
                self.expr(&w.body)
            }
            ExprKind::Loop(l) => self.expr(&l.body),
            ExprKind::For(fo) => {
                self.expr(&fo.iterator)?;
                self.expr(&fo.body)
            }
            ExprKind::Match(m) => {
                self.expr(&m.identity)?;
                for case in &m.cases {
                    if let Some(g) = case.guard() {
                        self.expr(g)?;
                    }
                    self.expr(case.body())?;
                }
                Ok(())
            }
            ExprKind::Grouping(g) => self.expr(&g.inner),
            ExprKind::Unary(u) => self.expr(&u.right),
            ExprKind::Equality(e) => {
                self.expr(&e.left)?;
                self.expr(&e.right)
            }
            ExprKind::Logical(l) => {
                self.expr(&l.left)?;
                self.expr(&l.right)
            }
            ExprKind::Coalescence(c) => {
                self.expr(&c.left)?;
                self.expr(&c.right)
            }
            ExprKind::Range(r) => {
                self.expr(&r.start)?;
                self.expr(&r.end)
            }
            ExprKind::Return(r) => {
                if let Some(v) = &r.value {
                    self.expr(v)?;
                }
                Ok(())
            }
            ExprKind::Break(b) => {
                if let Some(v) = &b.value {
                    self.expr(v)?;
                }
                Ok(())
            }
            ExprKind::Raise(r) => self.expr(&r.value),
            ExprKind::Propagate(p) => self.expr(&p.expr),
            ExprKind::Unwrap(u) => self.expr(&u.expr),
            ExprKind::Absolve(a) => {
                self.expr(&a.left)?;
                self.expr(&a.handler)
            }
            ExprKind::Catch(c) => {
                self.expr(&c.body)?;
                self.expr(&c.handler)
            }
            ExprKind::In(i) => {
                self.expr(&i.left)?;
                self.expr(&i.right)
            }
            ExprKind::Is(i) => self.expr(&i.left),
            ExprKind::Access(Access::Dot { left, .. }) => self.expr(left),
            ExprKind::Access(Access::Square { left, key, .. }) => {
                self.expr(left)?;
                self.expr(key)
            }
            ExprKind::Access(Access::DoubleColon { .. })
            | ExprKind::Access(Access::Identity { .. }) => Ok(()),
            ExprKind::Ident(_) | ExprKind::Continue(_) | ExprKind::Atom(_) | ExprKind::Poison(_) => Ok(()),
        }
    }

    fn check_literal(&mut self, expr: &Expr, lit: &Literal) -> Result<()> {
        match lit {
            Literal::True
            | Literal::False
            | Literal::Null
            | Literal::Unit
            | Literal::Int(_)
            | Literal::Float(_)
            | Literal::Hex(_)
            | Literal::String(_) => Ok(()),
            Literal::Array(_) => self.fail(
                expr.location(),
                "list literal `[...]` allocates on the GC heap inside `@no_alloc` function",
                "pass a pre-allocated buffer via `inout` instead of allocating a new list",
            ),
            Literal::Tuple(elems) => {
                if elems.is_empty() {
                    return Ok(());
                }
                self.fail(
                    expr.location(),
                    "tuple literal allocates on the GC heap inside `@no_alloc` function",
                    "return a `value struct` (<= 4 scalar fields) or write into an `inout` parameter",
                )
            }
            Literal::Record(fields) => {
                for (_, val) in fields {
                    self.expr(val)?;
                }
                if let Some(ty) = self.solver.node_ty(expr.id())
                    && is_unboxed_adt(self.solver, &ty)
                {
                    return Ok(());
                }
                self.fail(
                    expr.location(),
                    "dict/record literal allocates on the GC heap inside `@no_alloc` function",
                    "construct an unboxed `value struct` (<= 4 scalar fields) or pre-allocate outside `@no_alloc`",
                )
            }
            Literal::Struct(st) => {
                for (_, val) in &st.fields {
                    self.expr(val)?;
                }
                if let Some(base) = &st.base {
                    self.expr(base)?;
                }
                if let Some(ty) = self.solver.node_ty(expr.id())
                    && is_unboxed_adt(self.solver, &ty)
                {
                    return Ok(());
                }
                self.fail(
                    expr.location(),
                    format!(
                        "struct literal `{}` allocates a boxed GC object inside `@no_alloc` function",
                        st.name
                    ),
                    "declare it as `value struct` (<= 4 scalar fields) or mutate an existing buffer via `inout`",
                )
            }
        }
    }
}
