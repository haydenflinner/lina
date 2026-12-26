//! Dataframe schemas: `table { … }` literals, `df.schema("…")` assertions and `query { … }`
//! pipelines give the solver a column→type map, so `df.pull("fare")` returns a concrete
//! `[float]` instead of the unresolved generic the `pull` signature declares, and so a
//! misspelled column is a check-time error instead of a runtime raise.
//!
//! Schemas are tracked beside the type system, not in it: a frame's `Ty` stays the plain
//! nominal `DataFrame`, while [`Solver::frame_schemas`] / [`Solver::frame_decs`] carry the
//! column map for producing exprs and `let` bindings. `closed = false` marks frames that
//! may hold columns the checker can't see (a `$expr` splice among `derive` items, a join
//! with an opaque partner) -- `pull` misses there stay generic instead of erroring.

use std::rc::Rc;

use crate::FxIndexMap;
use parse::{
    Access, Call, Evaluation, Expr, ExprKind, Literal, NodeId,
    components::{Pat, PatKind},
    expr::{EqualityOp, EvaluationOp, UnaryOp},
};
use shared::{Located, Location, Ty, units::Dim};

use crate::{
    Error, Result, Solver,
    components::{AdtId, TyExt},
    errors::{
        BadLiteralArg, BadSchemaSpec, DimensionMismatch, NoSuchColumn, UnknownDataSource,
        FrameItemColumns, ZsetColumnsDiffer, ZsetKindMix, ZsetScaleNotInt, ZsetWeightNotInt,
    },
    traits::Query,
};

/// What the checker knows about one column of a frame.
#[derive(Debug, Clone)]
pub(crate) struct FrameCol {
    /// The element type `pull("name")` returns. `None` for columns whose type isn't
    /// tracked (a `$expr` splice, an op the walker doesn't know) -- those keep the
    /// generic pull, exactly like an unschema'd frame.
    pub ty: Option<Ty>,
    /// The column's unit dimension, when it's a quantity column (`kwh:kWh`, or a
    /// `table {}` literal whose cells are unit literals). The dims pass reads this.
    pub dim: Option<Dim>,
}

impl FrameCol {
    fn known(ty: Ty) -> Self {
        Self {
            ty: Some(ty),
            dim: None,
        }
    }

    fn unknown() -> Self {
        Self {
            ty: None,
            dim: None,
        }
    }
}

/// A dataframe's columns as the solver sees them.
#[derive(Debug, Clone)]
pub(crate) struct FrameSchema {
    pub cols: FxIndexMap<String, FrameCol>,
    /// `false` when unseen columns may also be present (splices, opaque mixed sources).
    /// `pull` on an unlisted name only errors when closed.
    pub closed: bool,
}

/// A `group_by` result's provenance: the input schema plus its key columns.
pub(crate) type GroupInfo = Rc<(Rc<FrameSchema>, Vec<String>)>;

impl FrameSchema {
    fn empty() -> Self {
        Self {
            cols: FxIndexMap::default(),
            closed: true,
        }
    }

    /// The `name` column, or a `NoSuchColumn` error when the schema is closed and lacks it.
    fn col(&self, solver: &Solver, at: &Expr, name: &str) -> Result<FrameCol> {
        match self.cols.get(name) {
            Some(col) => Ok(col.clone()),
            None if !self.closed => Ok(FrameCol::unknown()),
            None => Err(solver.no_such_column(at, name, self)),
        }
    }
}

/// The weight column of a frame (`shared::weights::WEIGHT_COL`).
const ZSET_W: &str = shared::weights::WEIGHT_COL;

use shared::weights::{Kind, USER_W};

/// The weight kind a schema shows: from its weight column's type, or a
/// plain table when a closed schema has none. `None` when the checker
/// cannot tell, and the runtime checks instead.
/// r[impl lina.query.zset.kinds]
fn schema_kind(schema: &FrameSchema) -> Option<Kind> {
    match schema.cols.get(ZSET_W) {
        Some(c) => match c.ty.as_ref()? {
            Ty::Bool => Some(Kind::Set),
            Ty::Int => Some(Kind::ZSet),
            Ty::Float => Some(Kind::Weighted),
            _ => None,
        },
        None if schema.closed => Some(Kind::Plain),
        None => None,
    }
}

/// The weight column's type for a kind.
fn kind_ty(kind: Kind) -> Option<Ty> {
    match kind {
        Kind::Plain => None,
        Kind::Set => Some(Ty::Bool),
        Kind::ZSet => Some(Ty::Int),
        Kind::Weighted => Some(Ty::Float),
    }
}

/// A column type that can't hold weights: a concrete scalar that is not a
/// number. Ints are a Z-set's weights and floats a weighted table's. An
/// untracked or generic type passes, and the runtime checks it.
fn not_whole(ty: &Ty) -> bool {
    let scalar = |t: &Ty| matches!(t, Ty::Str | Ty::Bool);
    match ty {
        Ty::Option(inner) => scalar(inner),
        t => scalar(t),
    }
}

/// The column names other than `w` that only one side has, as `(left, right)`
/// (`library::zset::column_difference`).
fn zset_column_difference(left: &[String], right: &[String]) -> (Vec<String>, Vec<String>) {
    let only = |a: &[String], b: &[String]| {
        a.iter()
            .filter(|n| n.as_str() != ZSET_W && !b.contains(n))
            .cloned()
            .collect::<Vec<_>>()
    };
    (only(left, right), only(right, left))
}

/// "only the left side has `a`, and only the right side has `b`"
/// (`library::zset::columns_differ_message`).
fn zset_difference_text(left_only: &[String], right_only: &[String]) -> String {
    let list = |names: &[String]| {
        names
            .iter()
            .map(|n| format!("`{n}`"))
            .collect::<Vec<_>>()
            .join(", ")
    };
    let mut parts = vec![];
    if !left_only.is_empty() {
        parts.push(format!("only the left side has {}", list(left_only)));
    }
    if !right_only.is_empty() {
        parts.push(format!("only the right side has {}", list(right_only)));
    }
    parts.join(", and ")
}

fn numeric(ty: &Ty) -> bool {
    matches!(ty, Ty::Int | Ty::Float)
}

/// `x <op> y` column arithmetic promotes like scalar mimas: `int/int` is still float
/// division (`/`), `~/` keeps ints, floats absorb ints, `str + _` concatenates.
fn numeric_join(op: EvaluationOp, a: &Option<Ty>, b: &Option<Ty>) -> Option<Ty> {
    let (Some(a), Some(b)) = (a, b) else {
        return None;
    };
    match op {
        EvaluationOp::Divide => (numeric(a) || numeric(b)).then_some(Ty::Float),
        EvaluationOp::Div | EvaluationOp::Obelus | EvaluationOp::Modulo => match (a, b) {
            (Ty::Int, Ty::Int) => Some(Ty::Int),
            _ if numeric(a) && numeric(b) => Some(Ty::Float),
            _ => None,
        },
        EvaluationOp::Plus => match (a, b) {
            (Ty::Str, _) | (_, Ty::Str) => Some(Ty::Str),
            (Ty::Int, Ty::Int) => Some(Ty::Int),
            _ if numeric(a) && numeric(b) => Some(Ty::Float),
            _ => None,
        },
        EvaluationOp::Minus | EvaluationOp::Multiply => match (a, b) {
            (Ty::Int, Ty::Int) => Some(Ty::Int),
            _ if numeric(a) && numeric(b) => Some(Ty::Float),
            _ => None,
        },
        EvaluationOp::And | EvaluationOp::Or => match (a, b) {
            (Ty::Bool, Ty::Bool) => Some(Ty::Bool),
            _ => None,
        },
        EvaluationOp::Nand | EvaluationOp::Nor => match (a, b) {
            (Ty::Bool, Ty::Bool) => Some(Ty::Bool),
            (Ty::Int, Ty::Int) => Some(Ty::Int),
            _ => None,
        },
        EvaluationOp::BitShiftLeft | EvaluationOp::BitShiftRight | EvaluationOp::Xor => {
            Some(Ty::Int)
        }
        // the named operators have no meaning on a column
        EvaluationOp::Wedge
        | EvaluationOp::Vee
        | EvaluationOp::Dot
        | EvaluationOp::Cross
        | EvaluationOp::Compose
        | EvaluationOp::Tensor
        | EvaluationOp::Odot
        | EvaluationOp::Intersect
        | EvaluationOp::Union
        | EvaluationOp::Ominus
        | EvaluationOp::Uplus
        | EvaluationOp::Boxplus
        | EvaluationOp::Boxminus
        | EvaluationOp::Approx
        | EvaluationOp::Pow => None,
    }
}

/// How certainly a column expression's dimension is known. `Q` is a unit-carrying column
/// or literal, `Plain` is definitely a plain number (a bare literal, a `float`/`int`
/// column, `count()`), and `Any` can't be told (a `$` splice, an opaque call) -- `Any`
/// never causes an error, same as the dims pass.
#[derive(Debug, Clone, Copy, PartialEq)]
enum CDim {
    Any,
    Plain,
    Q(Dim),
}

impl CDim {
    /// The unit a column carries, for the schema it ends up in (`Any`/`Plain` carry none).
    fn dim(self) -> Option<Dim> {
        match self {
            CDim::Q(d) => Some(d),
            _ => None,
        }
    }
}

/// A column's dimension status: a declared unit is `Q`, a numeric column with no unit is
/// `Plain`, and anything else is out of the checker's reach.
fn cdim(col: &FrameCol) -> CDim {
    match (&col.ty, col.dim) {
        (_, Some(d)) => CDim::Q(d),
        (Some(Ty::Int) | Some(Ty::Float), _) => CDim::Plain,
        _ => CDim::Any,
    }
}

/// `a` and `b` side by side where the dims pass demands the same dimension (`+ - %`,
/// comparisons, `??`, `if` arms): two *known* sides that disagree. `Plain` counts as
/// `Dim::NONE`, so `kg_col + 3` is caught while `kg_col + $x` stays permissive.
fn dim_clash(a: CDim, b: CDim) -> Option<(Dim, Dim)> {
    match (a, b) {
        (CDim::Q(x), CDim::Q(y)) if x != y => Some((x, y)),
        (CDim::Q(x), CDim::Plain) if !x.is_none() => Some((x, Dim::NONE)),
        (CDim::Plain, CDim::Q(y)) if !y.is_none() => Some((Dim::NONE, y)),
        _ => None,
    }
}

/// The [`CDim`] `a <op> b` computes, after `dim_clash` has had its say on `+ - %`.
/// `*`/`/` compose dims like the dims pass (`kg * usd/kg` is `usd`), a `Plain` operand
/// scales without changing the dimension, and `Any` defers to the known side.
fn cdim_join(op: EvaluationOp, a: CDim, b: CDim) -> CDim {
    match op {
        EvaluationOp::Multiply => match (a, b) {
            (CDim::Q(x), CDim::Q(y)) => CDim::Q(x.mul(y)),
            (CDim::Q(x), _) | (_, CDim::Q(x)) => CDim::Q(x),
            (CDim::Plain, CDim::Plain) => CDim::Plain,
            _ => CDim::Any,
        },
        EvaluationOp::Divide | EvaluationOp::Div | EvaluationOp::Obelus => match (a, b) {
            (CDim::Q(x), CDim::Q(y)) => CDim::Q(x.div(y)),
            (CDim::Q(x), _) => CDim::Q(x),
            (CDim::Plain, CDim::Q(y)) => CDim::Q(Dim::NONE.div(y)),
            (CDim::Plain, CDim::Plain) => CDim::Plain,
            _ => CDim::Any,
        },
        // `+ - %` only reach here without a clash: an agreed dimension, a plain pair, or
        // something unknown -- the known side wins where there is one
        EvaluationOp::Plus | EvaluationOp::Minus | EvaluationOp::Modulo => match (a, b) {
            (CDim::Q(x), CDim::Q(_)) | (CDim::Q(x), CDim::Any) | (CDim::Any, CDim::Q(x)) => {
                CDim::Q(x)
            }
            (CDim::Plain, CDim::Plain) => CDim::Plain,
            _ => CDim::Any,
        },
        _ => CDim::Any,
    }
}

/// A literal `0`, which dims allows on either side of a comparison (`mass > 0`).
fn is_zero(e: &Expr) -> bool {
    match e.kind() {
        ExprKind::Literal(Literal::Int(0)) => true,
        ExprKind::Literal(Literal::Float(f)) => *f == 0.0,
        ExprKind::Grouping(g) => is_zero(&g.inner),
        _ => false,
    }
}

/// The column an aggregation/`PlExpr` method produces from `base`.
fn apply_result_col(f: &str, base: FrameCol) -> FrameCol {
    match f {
        "count" | "n" | "n_unique" | "len" | "arg_min" | "arg_max" | "rank" => {
            FrameCol::known(Ty::Int)
        }
        // a cast changes the storage, not what the numbers measure: `cast_int` is an
        // int quantity (like `.to_int()`), `cast_float` keeps whatever unit it had
        "cast_int" => FrameCol {
            ty: Some(Ty::Int),
            dim: base.dim,
        },
        // `__z_median` is `median` in a `query z` aggregate, the weighted median
        "mean" | "average" | "median" | "unweighted_median" | "__z_median" | "quantile" | "std"
        | "var" | "cast_float" => FrameCol {
            ty: Some(Ty::Float),
            dim: match f {
                "mean" | "average" | "median" | "unweighted_median" | "__z_median" | "quantile"
                | "std" | "cast_float" => base.dim,
                "var" => base.dim.map(|d| d.mul(d)),
                _ => None,
            },
        },
        "is_null" | "is_not_null" | "contains" | "contains_many" | "starts_with" | "ends_with"
        | "is_in" | "is_between" | "eq" | "neq" => FrameCol::known(Ty::Bool),
        "to_upper" | "to_lower" | "strip" | "cast_str" | "str_slice" | "str_replace" => {
            FrameCol::known(Ty::Str)
        }
        "unique" | "sort" | "sort_desc" | "reverse" => FrameCol {
            ty: base.ty.clone().map(|t| Ty::array(t)),
            dim: base.dim,
        },
        // sum/min/max/first/last/fill_null and anything unlisted: same shape out as in
        _ => base,
    }
}

impl Solver {
    /// The schema of the frame `e` evaluates to, when tracked.
    pub(crate) fn frame_schema_of(&self, e: &Expr) -> Option<Rc<FrameSchema>> {
        match e.kind() {
            ExprKind::Grouping(g) => self.frame_schema_of(&g.inner),
            ExprKind::Unwrap(u) => self.frame_schema_of(&u.expr),
            ExprKind::Propagate(d) => self.frame_schema_of(&d.expr),
            ExprKind::Absolve(a) => self.frame_schema_of(&a.left),
            ExprKind::Catch(c) => self.frame_schema_of(&c.body),
            ExprKind::Ident(ident) => self
                .node_decs
                .get(&e.id())
                .or_else(|| self.node_decs.get(&ident.id))
                .and_then(|dec| self.frame_decs.get(dec))
                .cloned(),
            _ => self.frame_schemas.get(&e.id()).cloned(),
        }
    }

    /// The `(input schema, keys)` of a `group_by`/`__q_group` result.
    fn group_schema_of(&self, e: &Expr) -> Option<Rc<(Rc<FrameSchema>, Vec<String>)>> {
        match e.kind() {
            ExprKind::Grouping(g) => self.group_schema_of(&g.inner),
            ExprKind::Unwrap(u) => self.group_schema_of(&u.expr),
            ExprKind::Propagate(d) => self.group_schema_of(&d.expr),
            ExprKind::Absolve(a) => self.group_schema_of(&a.left),
            ExprKind::Catch(c) => self.group_schema_of(&c.body),
            ExprKind::Ident(ident) => self
                .node_decs
                .get(&e.id())
                .or_else(|| self.node_decs.get(&ident.id))
                .and_then(|dec| self.group_decs.get(dec))
                .cloned(),
            _ => self.group_schemas.get(&e.id()).cloned(),
        }
    }

    /// Called from the `let` handler: propagate the RHS's frame/groupby schema onto the
    /// declared binding, so `let df = table {…}` makes `df.pull` typed by name.
    pub(crate) fn propagate_frame_schemas(&mut self, pat: &Pat, rhs: &Expr) {
        let frame = self.frame_schema_of(rhs);
        let group = self.group_schema_of(rhs);
        if frame.is_none() && group.is_none() {
            return;
        }
        match pat.kind() {
            PatKind::Ident(ident) => {
                let dec = self
                    .node_decs
                    .get(&pat.id())
                    .or_else(|| self.node_decs.get(&ident.id))
                    .copied();
                if let Some(dec) = dec {
                    if let Some(s) = frame {
                        self.frame_decs.insert(dec, s);
                    }
                    if let Some(g) = group {
                        self.group_decs.insert(dec, g);
                    }
                }
            }
            PatKind::NullBind(inner) => self.propagate_frame_schemas(inner, rhs),
            _ => {}
        }
    }

    /// A `"lit"` string argument at `call.arguments[n]`.
    fn str_arg(call: &Call, n: usize) -> Option<&str> {
        match call.arguments.get(n).map(|a| a.value.kind()) {
            Some(ExprKind::Literal(Literal::String(s))) => Some(s.as_str()),
            _ => None,
        }
    }

    /// A `["a","b"]` string-array argument (the `q_str_list` the parser emits for verb keys).
    fn str_list_arg(call: &Call, n: usize) -> Option<Vec<&str>> {
        match call.arguments.get(n).map(|a| a.value.kind()) {
            Some(ExprKind::Literal(Literal::Array(items))) => items
                .iter()
                .map(|i| match i.kind() {
                    ExprKind::Literal(Literal::String(s)) => Some(s.as_str()),
                    _ => None,
                })
                .collect(),
            _ => None,
        }
    }

    pub(crate) fn schema_columns(schema: &FrameSchema) -> String {
        // the weight column shows as `w`, the name a page writes for it
        schema
            .cols
            .keys()
            .map(|k| if k == ZSET_W { "w (the weights)".to_string() } else { k.clone() })
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub(crate) fn no_such_column(&self, at: &Expr, name: &str, schema: &FrameSchema) -> Error {
        // `w` outside `query z` on a table with weights: the weights are not a
        // column there
        if name == USER_W && schema.cols.contains_key(ZSET_W) {
            let kind = schema_kind(schema).unwrap_or(Kind::ZSet);
            return ZsetKindMix {
                src: self.src(at.location()),
                at: at.location().into(),
                msg: format!(
                    "this {} keeps its weights apart from its columns, so a plain query has no \
                     column `w`: read them inside `query z {{ … }}`, or make them a column \
                     with `.weights_as(\"w\")`",
                    kind.name()
                ),
                label: "the weights are not a column here".into(),
            }
            .into();
        }
        NoSuchColumn {
            src: self.src(at.location()),
            at: at.location().into(),
            name: name.to_string(),
            columns: Self::schema_columns(schema),
        }
        .into()
    }

    /// The adt whose declared fields are exactly `schema`'s columns, when the schema
    /// is closed and exactly one non-generic record shape matches. Generic and
    /// enum-parent adts can't be instantiated by name alone, so they don't qualify;
    /// enum-variant *layouts* are their own adt entries and match like any struct.
    /// `None` on ambiguity too -- the runtime raises the same condition.
    fn record_adt_for(&self, schema: &FrameSchema) -> Option<AdtId> {
        if !schema.closed {
            return None;
        }
        let mut found = None;
        for (id, adt) in self.adts.iter() {
            if adt.is_generic() {
                continue;
            }
            let Some(variant) = adt.try_as_struct() else {
                continue;
            };
            if variant.fields.len() == schema.cols.len()
                && variant.fields.keys().all(|f| schema.cols.contains_key(f))
            {
                if found.is_some() {
                    return None;
                }
                found = Some(id);
            }
        }
        found
    }

    /// `df.schema("fare:float kwh:kWh")` -- parse the spec into a schema; the runtime
    /// casts/checks the same spec so check-time and run-time agree.
    fn schema_from_spec(&self, spec: &str, at: &Expr) -> Result<FrameSchema> {
        let entries = shared::schema::parse_schema(spec).map_err(|msg| BadSchemaSpec {
            src: self.src(at.location()),
            at: at.location().into(),
            msg,
        })?;
        let mut cols = FxIndexMap::default();
        for (name, ty) in entries {
            let (ty, dim) = match ty {
                shared::schema::SchemaTy::Int => (Ty::Int, None),
                shared::schema::SchemaTy::Float => (Ty::Float, None),
                shared::schema::SchemaTy::Str => (Ty::Str, None),
                shared::schema::SchemaTy::Bool => (Ty::Bool, None),
                shared::schema::SchemaTy::Unit(d) => (Ty::Float, Some(d)),
            };
            cols.insert(name, FrameCol { ty: Some(ty), dim });
        }
        Ok(FrameSchema { cols, closed: true })
    }

    /// A `cannot <verb> X and Y`-style dimension error inside a column expression -- the
    /// same `DimensionMismatch` the dims pass gives scalars.
    fn dim_err(&self, at: &Expr, what: String, label: String, help: &str) -> Error {
        DimensionMismatch {
            src: self.src(at.location()),
            at: at.location().into(),
            what,
            label,
            help: help.to_string(),
        }
        .into()
    }

    /// `d` described with the unit as written when `e` is a quantity literal (`5ft` reads
    /// `length (ft)`); computed values fall back to the coherent unit.
    fn describe_operand(&self, e: &Expr, d: &Dim) -> String {
        let inner = match e.kind() {
            ExprKind::Unary(u) if matches!(u.op, UnaryOp::Negative | UnaryOp::Positive) => &u.right,
            _ => e,
        };
        match self.ast_quantity_units.get(&inner.id()) {
            Some(unit) => d.describe_unit(unit),
            None => d.describe(),
        }
    }

    /// The column a query/derive/agg column-expression computes, given the input schema.
    /// Handles the `__q_*`/`col()`/`lit()`/`n()` forms, `| alias` / `.alias()`, method
    /// chains on `col(…)`, and arithmetic between them. A bare `Ident` here is a `$expr`
    /// splice (or a plain value in the method api) -- an outer-scope value, so its solved
    /// type broadcasts to the column.
    fn col_expr_col(&mut self, e: &Expr, input: &FrameSchema) -> Result<FrameCol> {
        self.col_expr(e, input).map(|(col, _)| col)
    }

    /// `col_expr_col` plus the expression's [`CDim`], so compound column expressions can
    /// enforce the dims pass's same-dimension rules inside `filter`/`derive`/friends:
    /// `mass > 2kg` is a fine predicate on a `kg` column, `mass > 2s` is a check-time
    /// error, and `derive cost = price * n` gives `cost` the composed dimension.
    fn col_expr(&mut self, e: &Expr, input: &FrameSchema) -> Result<(FrameCol, CDim)> {
        let opaque = |this: &mut Self, e: &Expr| -> Result<(FrameCol, CDim)> {
            // a splice escape or a plain call -- an ordinary value in scope whose solved
            // ty broadcasts to every row of the column, with a dim we can't see
            Ok((
                FrameCol {
                    ty: Some(e.query(this)?.normalized(this)),
                    dim: None,
                },
                CDim::Any,
            ))
        };
        match e.kind() {
            ExprKind::Grouping(g) => self.col_expr(&g.inner, input),
            ExprKind::Unwrap(u) => self.col_expr(&u.expr, input),
            ExprKind::Propagate(d) => self.col_expr(&d.expr, input),
            ExprKind::Absolve(a) => self.col_expr(&a.left, input),
            ExprKind::Catch(c) => self.col_expr(&c.body, input),
            ExprKind::Literal(Literal::Int(_)) => Ok((FrameCol::known(Ty::Int), CDim::Plain)),
            ExprKind::Literal(Literal::Float(_)) => {
                let d = self
                    .ast_quantities
                    .get(&e.id())
                    .map_or(CDim::Plain, |d| CDim::Q(*d));
                Ok((
                    FrameCol {
                        ty: Some(Ty::Float),
                        dim: d.dim(),
                    },
                    d,
                ))
            }
            ExprKind::Literal(Literal::String(_)) => Ok((FrameCol::known(Ty::Str), CDim::Any)),
            ExprKind::Literal(Literal::True) | ExprKind::Literal(Literal::False) => {
                Ok((FrameCol::known(Ty::Bool), CDim::Any))
            }
            ExprKind::Call(c) => {
                if let Some(ident) = c.left.as_ident() {
                    return match ident.lexeme.as_str() {
                        "__q_col" | "col" => match Self::str_arg(c, 0) {
                            Some(col) => {
                                let col = input.col(self, e, col)?;
                                let d = cdim(&col);
                                Ok((col, d))
                            }
                            None => Ok((FrameCol::unknown(), CDim::Any)),
                        },
                        "__q_n" | "n" => Ok((FrameCol::known(Ty::Int), CDim::Plain)),
                        // `lit(2kg)` keeps the literal's own type and unit
                        "lit" => match c.arguments.first() {
                            Some(a) => self.col_expr(&a.value, input),
                            None => Ok((FrameCol::unknown(), CDim::Any)),
                        },
                        "__q_when" => {
                            if let Some(cond) = c.arguments.first() {
                                self.col_expr(&cond.value, input)?;
                            }
                            let (t, t_d) = match c.arguments.get(1) {
                                Some(a) => self.col_expr(&a.value, input)?,
                                None => (FrameCol::unknown(), CDim::Any),
                            };
                            let (f, f_d) = match c.arguments.get(2) {
                                Some(a) => self.col_expr(&a.value, input)?,
                                None => (FrameCol::unknown(), CDim::Any),
                            };
                            // `if c { mass } else { 3s }` -- the arms are a column each,
                            // so they share the dims pass's branches-agree rule
                            if let Some((x, y)) = dim_clash(t_d, f_d) {
                                return Err(self.dim_err(
                                    e,
                                    format!(
                                        "branches disagree: {} and {}",
                                        x.describe(),
                                        y.describe()
                                    ),
                                    format!("this branch is {}", y.describe()),
                                    "both arms of an `if` column have to give the same dimension",
                                ));
                            }
                            let d = match (t_d, f_d) {
                                (CDim::Q(x), CDim::Q(y)) if x == y => CDim::Q(x),
                                (CDim::Plain, CDim::Plain) => CDim::Plain,
                                _ => CDim::Any,
                            };
                            Ok((
                                FrameCol {
                                    ty: t.ty.or(f.ty),
                                    dim: d.dim(),
                                },
                                d,
                            ))
                        }
                        "__q_apply" => {
                            let (base, base_d) = match c.arguments.first() {
                                Some(a) => self.col_expr(&a.value, input)?,
                                None => (FrameCol::unknown(), CDim::Any),
                            };
                            let func = Self::str_arg(c, 1).unwrap_or("");
                            if let Some(extra) = c.arguments.get(2) {
                                match func {
                                    // `eq(mass, 2s)` is a comparison against the column
                                    "eq" | "neq" => {
                                        let (_, arg_d) = self.col_expr(&extra.value, input)?;
                                        if !is_zero(&extra.value)
                                            && let Some((x, y)) = dim_clash(base_d, arg_d)
                                        {
                                            return Err(self.dim_err(
                                                &extra.value,
                                                format!(
                                                    "cannot compare {} and {}",
                                                    x.describe(),
                                                    y.describe()
                                                ),
                                                format!(
                                                    "{} against {}",
                                                    x.describe(),
                                                    y.describe()
                                                ),
                                                "quantities are only comparable in the same dimension; convert one side with `.to(unit)`",
                                            ));
                                        }
                                    }
                                    // `is_in(mass, [2kg, 5kg])` compares each listed
                                    // cell against the column
                                    "is_in" => {
                                        if let ExprKind::Literal(Literal::Array(items)) =
                                            extra.value.kind()
                                        {
                                            for item in items {
                                                let (_, item_d) = self.col_expr(item, input)?;
                                                if let Some((x, y)) = dim_clash(base_d, item_d) {
                                                    return Err(self.dim_err(
                                                        item,
                                                        format!(
                                                            "cannot compare {} and {}",
                                                            x.describe(),
                                                            y.describe()
                                                        ),
                                                        format!(
                                                            "{} against {}",
                                                            x.describe(),
                                                            y.describe()
                                                        ),
                                                        "`is_in` cells are compared to the column, so they share its dimension",
                                                    ));
                                                }
                                            }
                                        } else {
                                            self.col_expr(&extra.value, input)?;
                                        }
                                    }
                                    // `is_in(discount, $codes)`-style extras can hold
                                    // outer values
                                    _ => {
                                        self.col_expr(&extra.value, input)?;
                                    }
                                }
                            }
                            let col = apply_result_col(func, base);
                            let d = cdim(&col);
                            Ok((col, d))
                        }
                        "__q_named" => match c.arguments.first() {
                            Some(a) => self.col_expr(&a.value, input),
                            None => Ok((FrameCol::unknown(), CDim::Any)),
                        },
                        _ => opaque(self, e),
                    };
                }
                if let ExprKind::Access(Access::Dot {
                    left: recv, right, ..
                }) = c.left.kind()
                    && let Some(m) = right.as_ident().map(|i| i.lexeme.as_str())
                {
                    if m == "alias" {
                        return self.col_expr(recv, input);
                    }
                    let (base, base_d) = self.col_expr(recv, input)?;
                    // `mass.is_in([2kg, 3s])` -- the listed cells compare against the column
                    if m == "is_in"
                        && let Some(arg) = c.arguments.first()
                        && let ExprKind::Literal(Literal::Array(items)) = arg.value.kind()
                    {
                        for item in items {
                            let (_, item_d) = self.col_expr(item, input)?;
                            if let Some((x, y)) = dim_clash(base_d, item_d) {
                                return Err(self.dim_err(
                                    item,
                                    format!(
                                        "cannot compare {} and {}",
                                        x.describe(),
                                        y.describe()
                                    ),
                                    format!("{} against {}", x.describe(), y.describe()),
                                    "`is_in` cells are compared to the column, so they share its dimension",
                                ));
                            }
                        }
                    }
                    // `col("kwh").cast("int")` is an int quantity column; other casts
                    // that rename the storage keep whatever it measured
                    if m == "cast" {
                        let col = match Self::str_arg(c, 0) {
                            Some("int") => FrameCol {
                                ty: Some(Ty::Int),
                                dim: base_d.dim(),
                            },
                            Some("float") => FrameCol {
                                ty: Some(Ty::Float),
                                dim: base_d.dim(),
                            },
                            _ => base,
                        };
                        let d = cdim(&col);
                        return Ok((col, d));
                    }
                    let col = apply_result_col(m, base);
                    let d = cdim(&col);
                    return Ok((col, d));
                }
                Ok((FrameCol::unknown(), CDim::Any))
            }
            ExprKind::Evaluation(ev) => {
                let (a, a_d) = self.col_expr(&ev.left, input)?;
                let (b, b_d) = self.col_expr(&ev.right, input)?;
                if matches!(
                    ev.op,
                    EvaluationOp::Plus | EvaluationOp::Minus | EvaluationOp::Modulo
                ) && let Some((x, y)) = dim_clash(a_d, b_d)
                {
                    let verb = match ev.op {
                        EvaluationOp::Plus => "add",
                        EvaluationOp::Minus => "subtract",
                        _ => "combine",
                    };
                    let (dx, dy) = (
                        self.describe_operand(&ev.left, &x),
                        self.describe_operand(&ev.right, &y),
                    );
                    return Err(self.dim_err(
                        e,
                        format!("cannot {verb} {dx} and {dy}"),
                        format!("{dx} with {dy}"),
                        "quantities only add and subtract in the same dimension -- convert one with `.to(unit)`, or multiply/divide to make a new quantity",
                    ));
                }
                let d = cdim_join(ev.op, a_d, b_d);
                Ok((
                    FrameCol {
                        ty: numeric_join(ev.op, &a.ty, &b.ty),
                        dim: d.dim(),
                    },
                    d,
                ))
            }
            // `a > 10`, `x & y`: the result is bool, but the operands' column refs still
            // need checking -- descend for errors, apply the same-dimension rule
            ExprKind::Equality(eq) => {
                let (_, a_d) = self.col_expr(&eq.left, input)?;
                let (_, b_d) = self.col_expr(&eq.right, input)?;
                if !is_zero(&eq.left)
                    && !is_zero(&eq.right)
                    && let Some((x, y)) = dim_clash(a_d, b_d)
                {
                    let verb = match eq.op {
                        EqualityOp::Equal | EqualityOp::NotEqual => "compare",
                        _ => "order",
                    };
                    let (dx, dy) = (
                        self.describe_operand(&eq.left, &x),
                        self.describe_operand(&eq.right, &y),
                    );
                    return Err(self.dim_err(
                        e,
                        format!("cannot {verb} {dx} and {dy}"),
                        format!("{dx} against {dy}"),
                        "quantities are only comparable in the same dimension; convert one side with `.to(unit)`",
                    ));
                }
                Ok((FrameCol::known(Ty::Bool), CDim::Any))
            }
            ExprKind::Logical(l) => {
                self.col_expr(&l.left, input)?;
                self.col_expr(&l.right, input)?;
                Ok((FrameCol::known(Ty::Bool), CDim::Any))
            }
            ExprKind::Coalescence(co) => {
                let (l, l_d) = self.col_expr(&co.left, input)?;
                let (_, r_d) = self.col_expr(&co.right, input)?;
                if let Some((x, y)) = dim_clash(l_d, r_d) {
                    return Err(self.dim_err(
                        &co.right,
                        format!(
                            "`??` fallback has a different dimension: {} vs {}",
                            x.describe(),
                            y.describe()
                        ),
                        format!("this is {}", y.describe()),
                        "the fallback of `??` has to measure the same thing as the value it's replacing",
                    ));
                }
                Ok((l, l_d))
            }
            ExprKind::Unary(u) => match u.op {
                UnaryOp::Negative | UnaryOp::Positive => self.col_expr(&u.right, input),
                UnaryOp::Not => {
                    self.col_expr(&u.right, input)?;
                    Ok((FrameCol::known(Ty::Bool), CDim::Any))
                }
                UnaryOp::BitwiseNot => {
                    self.col_expr(&u.right, input)?;
                    Ok((FrameCol::known(Ty::Int), CDim::Plain))
                }
            },
            // a bare ident in a column expr is an outer-scope value (all column-name reads
            // were already rewritten to `__q_col`), so its own type broadcasts
            ExprKind::Ident(_) => opaque(self, e),
            _ => Ok((FrameCol::unknown(), CDim::Any)),
        }
    }

    /// The name a select/derive/agg item produces: `__q_named(_, "n")`, `.alias("n")`,
    /// or the root name polars keeps (`col("n")`, `col("n").sum()` → `n`).
    fn col_expr_name(&self, e: &Expr) -> Option<String> {
        match e.kind() {
            ExprKind::Call(c) => {
                if let Some(ident) = c.left.as_ident() {
                    return match ident.lexeme.as_str() {
                        "__q_named" => Self::str_arg(c, 1).map(str::to_string),
                        "__q_col" | "col" => Self::str_arg(c, 0).map(str::to_string),
                        "__q_n" | "n" => Some("n".into()),
                        _ => None,
                    };
                }
                if let ExprKind::Access(Access::Dot { left, right, .. }) = c.left.kind() {
                    if right.as_ident().is_some_and(|i| i.lexeme == "alias") {
                        return Self::str_arg(c, 0).map(str::to_string);
                    }
                    return self.col_expr_name(left);
                }
                None
            }
            ExprKind::Grouping(g) => self.col_expr_name(&g.inner),
            _ => None,
        }
    }

    /// The schema `__q_agg`/`gb.agg(…)` produces: group keys in input order, then the
    /// named aggregates -- polars's output column order. `at` locates key errors.
    fn agg_schema(
        &mut self,
        input: &FrameSchema,
        keys: &[String],
        list: Option<&Expr>,
        at: &Expr,
    ) -> Result<FrameSchema> {
        let mut cols = FxIndexMap::default();
        for key in keys {
            cols.insert(key.clone(), input.col(self, at, key)?);
        }
        // a list we can't enumerate (a splice, a variable) may grow columns we
        // can't name -- keep what we derived but stay open
        let mut closed = match list {
            Some(list) if matches!(list.kind(), ExprKind::Literal(Literal::Array(_))) => {
                input.closed
            }
            _ => false,
        };
        if let Some(list) = list
            && let ExprKind::Literal(Literal::Array(items)) = list.kind()
        {
            for item in items {
                match self.col_expr_name(item) {
                    Some(name) => {
                        cols.insert(name, self.col_expr_col(item, input)?);
                    }
                    None => closed = false,
                }
            }
        }
        Ok(FrameSchema { cols, closed })
    }

    /// Post-solve hook for calls (runs at the tail of `Call::solve`, after arguments are
    /// fulfilled): record propagated schemas, refine `pull`'s generic return into the
    /// column's known `[T]`, and run the callee's literal validator if it has one.
    pub(crate) fn frame_call(&mut self, id: NodeId, call: &Call, ty: Ty) -> Result<Ty> {
        let ty = self.frame_call_shapes(id, call, ty)?;
        self.narrow_validated(call, ty)
    }

    /// The literal-validator seam: a native can declare `validate` (see `api::LitValidator`).
    /// When every argument is a literal, `Ok` proves the raise branch unreachable so `T!`
    /// narrows to `T`; `Err` is a compile error. Non-literal calls keep the honest `T!` --
    /// `s.find(re)` on a variable `re` stays `[str]?!`.
    fn narrow_validated(&mut self, call: &Call, ty: Ty) -> Result<Ty> {
        let dec = match call.left.kind() {
            // method calls: `method_intercept` records the *chosen* overload's dec on the
            // callee expr, so `x.find(..)` on a `str` gets the str::find validator, not a
            // same-named method's.
            ExprKind::Access(Access::Dot { .. }) => self.node_decs.get(&call.left.id()),
            // `music::pat("…")`: a module item resolves on the access node too
            ExprKind::Access(Access::DoubleColon { .. }) => self.node_decs.get(&call.left.id()),
            ExprKind::Ident(callee) => self.node_decs.get(&callee.id),
            _ => None,
        };
        let Some(validate) = dec
            .and_then(|d| self.dec_to_native.get(d))
            .and_then(|b| b.validate)
        else {
            return Ok(ty);
        };
        let Some(lits) = call
            .arguments
            .iter()
            .map(|a| self.lit_arg(&a.value))
            .collect::<Option<Vec<_>>>()
        else {
            return Ok(ty);
        };
        match validate(&lits) {
            Ok(()) => Ok(match ty {
                Ty::Result(inner) => *inner,
                ty => ty,
            }),
            Err(fault) => {
                let at =
                    Self::fault_span(call, &fault).unwrap_or_else(|| call.left.location().into());
                Err(BadLiteralArg {
                    src: self.src(call.left.location()),
                    at,
                    msg: fault.msg,
                })?
            }
        }
    }

    // r[impl lina.lit.validate]
    /// Where a validator's fault lands: the callee unless the fault names an argument, that
    /// argument when it does, and the char span inside it when the fault gives one and the
    /// argument is a string literal. The literal's token covers its quotes, so byte offsets
    /// into the source start one past the opening quote; chars map to bytes over the
    /// unescaped text (an escape before the span shifts it by the escape's width).
    fn fault_span(call: &Call, f: &api::LitFault) -> Option<miette::SourceSpan> {
        let arg = &call.arguments.get(f.arg?)?.value;
        let loc = arg.location();
        let Some((a, b)) = f.span else {
            return Some(loc.into());
        };
        let ExprKind::Literal(Literal::String(s)) = arg.kind() else {
            return Some(loc.into());
        };
        let byte = |ci: usize| s.char_indices().nth(ci).map_or(s.len(), |(bi, _)| bi);
        let (ba, bb) = (byte(a), byte(b.max(a)));
        let start = loc.span.start + 1 + ba;
        Some(miette::SourceSpan::from((start, (bb - ba).max(1))))
    }

    /// A call argument as a `shared::Literal` for a validator -- scalar literals only. Any
    /// array/tuple/non-literal makes the whole call unvalidated (validators see a flat
    /// `&[Literal]`, so partial conversion would misalign positions). A bare unit name
    /// (`kWh`), a `const` (`KWH`), and constant folds of them (`deg / s`, `usd/kWh`)
    /// count as literal -- `reduce_const_expr` already does that work.
    fn lit_arg(&self, e: &Expr) -> Option<shared::Literal> {
        match e.kind() {
            ExprKind::Literal(l) => Self::lit_literal(l),
            _ => self
                .reduce_const_expr(e)
                .ok()
                .flatten()
                .and_then(|l| Self::lit_literal(&l)),
        }
    }

    fn lit_literal(l: &Literal) -> Option<shared::Literal> {
        match l {
            Literal::Int(i) => Some(shared::Literal::Int(*i)),
            Literal::Float(f) => Some(shared::Literal::Float(*f)),
            Literal::String(s) => Some(shared::Literal::Str(s.clone())),
            Literal::True => Some(shared::Literal::Bool(true)),
            Literal::False => Some(shared::Literal::Bool(false)),
            Literal::Null => Some(shared::Literal::Null),
            _ => None,
        }
    }

    /// Returns `true` only when `call` resolves to `std::rel::<expected_name>`.
    /// Prevents user-defined functions named `__rel_query` / `__rel_metric` from
    /// inheriting the runtime-enforced `{ label: str, metrics: int }` output schema.
    fn is_std_rel_fn(&self, call: &Call, expected_name: &str) -> bool {
        let dec = match call.left.kind() {
            ExprKind::Ident(callee) => self
                .node_decs
                .get(&call.left.id())
                .or_else(|| self.node_decs.get(&callee.id)),
            ExprKind::Access(Access::DoubleColon { .. }) => self.node_decs.get(&call.left.id()),
            _ => None,
        };
        let Some(&dec_id) = dec else {
            return false;
        };
        let d = &self.decs[dec_id];
        if d.name != expected_name {
            return false;
        }
        let Some(&std_adt) = self.library.get("std") else {
            return false;
        };
        let Some(&rel_adt) = self.adts[std_adt]
            .try_as_struct()
            .and_then(|s| s.fields.get("rel"))
            .and_then(|f| f.ty.as_adt())
        else {
            return false;
        };
        d.module == rel_adt
    }

    /// Record the closed `{ label: str, metrics: int }` output schema for a genuine
    /// `std::rel::__rel_query` call whose output columns are statically valid.
    /// Runtime validation in `std::rel` (`frame_query` and SQLite's `sql_query`/`__rel_frame`)
    /// enforces these exact column types on every returned `DataFrame`.
    fn record_rel_query_schema(&mut self, id: NodeId, call: &Call) {
        if call.arguments.len() != 7 || !self.is_std_rel_fn(call, "__rel_query") {
            return;
        }
        let Some(label) = Self::str_arg(call, 3) else {
            return;
        };
        let Some(m_arg) = call.arguments.get(4).map(|a| &a.value) else {
            return;
        };
        let ExprKind::Literal(Literal::Array(items)) = m_arg.kind() else {
            return;
        };
        let mut metrics = Vec::with_capacity(items.len());
        let mut ok = !items.is_empty();
        for item in items {
            if let ExprKind::Call(mc) = item.kind()
                && mc.arguments.len() == 3
                && self.is_std_rel_fn(mc, "__rel_metric")
                && let (Some(n), Some(op), Some(col)) = (
                    Self::str_arg(mc, 0),
                    Self::str_arg(mc, 1),
                    Self::str_arg(mc, 2),
                )
            {
                metrics.push((n.to_string(), op.to_string(), col.to_string()));
            } else {
                ok = false;
            }
        }
        if ok && let Some(out) = crate::depend::rel::infer_rel_output_schema_checked(label, &metrics)
        {
            self.frame_schemas.insert(id, Rc::new(out));
        }
    }

    fn frame_call_shapes(&mut self, id: NodeId, call: &Call, ty: Ty) -> Result<Ty> {
        match call.left.kind() {
            // `df.pull("x")`, `df.schema("…")`, `df.filter(…)`, `gb.agg(…)`
            ExprKind::Access(Access::Dot {
                left: recv, right, ..
            }) => {
                let Some(method) = right.as_ident().map(|i| i.lexeme.clone()) else {
                    return Ok(ty);
                };
                self.frame_method_call(id, call, recv, &method, ty)
            }
            // module-qualified `std::rel::__rel_query(...)` / `rel::__rel_query(...)`
            ExprKind::Access(Access::DoubleColon { right, .. }) => {
                if right.lexeme == "__rel_query" {
                    self.record_rel_query_schema(id, call);
                }
                Ok(ty)
            }
            // query-mode natives: `__q_filter(df, …)`, `__table_col(df, "x", […])`
            ExprKind::Ident(callee) => {
                let arg = |n: usize| call.arguments.get(n).map(|a| &a.value);
                match callee.lexeme.as_str() {
                    "__table_new" => {
                        self.frame_schemas.insert(id, Rc::new(FrameSchema::empty()));
                    }
                    "__table_col" => self.table_col(id, call)?,
                    "__data" => self.data_source_call(id, call)?,
                    "__rel_query" => {
                        self.record_rel_query_schema(id, call);
                    }
                    "__q_filter" => {
                        if let Some(schema) = arg(0).and_then(|a| self.frame_schema_of(a)) {
                            if let Some(cond) = arg(1) {
                                self.col_expr_col(cond, &schema)?;
                            }
                            self.frame_schemas.insert(id, schema);
                        }
                    }
                    // keys checked when they're a literal list; all keep every column
                    "__q_sort" | "__q_distinct" => {
                        if let Some(schema) = arg(0).and_then(|a| self.frame_schema_of(a)) {
                            if let (Some(names), Some(at)) = (Self::str_list_arg(call, 1), arg(1)) {
                                for n in names {
                                    schema.col(self, at, n)?;
                                }
                            }
                            self.frame_schemas.insert(id, schema);
                        }
                    }
                    "__q_take" => {
                        if let Some(schema) = arg(0).and_then(|a| self.frame_schema_of(a)) {
                            self.frame_schemas.insert(id, schema);
                        }
                    }
                    "__q_select" => self.q_select(id, call)?,
                    "__q_rename" => self.q_rename(id, call)?,
                    "__q_mutate" => self.q_mutate(id, call)?,
                    "__q_group" => self.q_group(id, call)?,
                    "__q_agg" => self.q_agg(id, call)?,
                    "__q_join" | "__q_join_on" => {
                        // a plain query joins plain tables (r[impl lina.query.zset.kind-mix])
                        if let Some(other) = arg(1)
                            && let Some(kind) = self.frame_kind(other)
                            && kind != Kind::Plain
                        {
                            Err(ZsetKindMix {
                                src: self.src(other.location()),
                                at: other.location().into(),
                                msg: shared::weights::plain_join_message(kind),
                                label: format!("a {}", kind.name()),
                            })?;
                        }
                        if callee.lexeme == "__q_join" {
                            self.q_join(id, call)?;
                        } else {
                            self.join_on_schemas(id, call)?;
                        }
                    }
                    // `query z { … }`: the same columns plus the `w` weight
                    "__z_in" => self.z_weighed(id, call, false)?,
                    "__z_cons" | "changes" => self.z_weighed(id, call, true)?,
                    "__z_distinct" => {
                        if let (Some(schema), Some(names), Some(at)) = (
                            arg(0).and_then(|a| self.frame_schema_of(a)),
                            Self::str_list_arg(call, 1),
                            arg(1),
                        ) {
                            for n in names {
                                schema.col(self, at, n)?;
                            }
                        }
                        self.z_weighed(id, call, true)?;
                    }
                    "__z_join" | "__z_join_on" => {
                        if callee.lexeme == "__z_join" {
                            self.q_join(id, call)?;
                        } else {
                            self.join_on_schemas(id, call)?;
                        }
                        // the right weight folds into `w`, real when either side's is
                        if let Some(schema) = self.frame_schemas.get(&id).cloned() {
                            let mut out = schema.as_ref().clone();
                            let right = out.cols.shift_remove("w_right");
                            if right.and_then(|c| c.ty).is_some_and(|t| t == Ty::Float) {
                                if let Some(w) = out.cols.get_mut(ZSET_W) {
                                    w.ty = Some(Ty::Float);
                                }
                            }
                            self.frame_schemas.insert(id, Rc::new(out));
                        }
                    }
                    _ => {}
                }
                Ok(ty)
            }
            _ => Ok(ty),
        }
    }

    /// `df.<method>(…)` schema handling.
    fn frame_method_call(
        &mut self,
        id: NodeId,
        call: &Call,
        recv: &Expr,
        method: &str,
        ty: Ty,
    ) -> Result<Ty> {
        match method {
            "pull" => {
                let (Some(schema), Some(name)) =
                    (self.frame_schema_of(recv), Self::str_arg(call, 0))
                else {
                    return Ok(ty);
                };
                // `pull("w")` reads the weights (r[impl lina.query.zset.pull-w])
                let name = if name == USER_W
                    && !schema.cols.contains_key(USER_W)
                    && schema.cols.contains_key(ZSET_W)
                {
                    ZSET_W
                } else {
                    name
                };
                match schema.col(self, &call.arguments[0].value, name)? {
                    FrameCol { ty: Some(t), .. } => Ok(Ty::Result(Box::new(Ty::array(t)))),
                    _ => Ok(ty),
                }
            }
            // `df.row(i)`/`df.rows()`: a closed schema names the record type outright --
            // the check-time twin of `row`'s runtime field-name match. No schema or no
            // unique match keeps the native's anonymous return, which still resolves at
            // runtime.
            "row" | "rows" => {
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                let Some(adt) = self.record_adt_for(&schema) else {
                    return Ok(ty);
                };
                let record = Ty::adt(adt);
                Ok(Ty::Result(Box::new(if method == "row" {
                    record
                } else {
                    Ty::array(record)
                })))
            }
            // a unit column pulled as a unit is still `[float]` at the Ty layer
            "pull_as" => Ok(match self.frame_schema_of(recv) {
                Some(_) => Ty::Result(Box::new(Ty::array(Ty::Float))),
                None => ty,
            }),
            "schema" => self.apply_schema_spec(id, call, recv, ty),
            "filter" => {
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                for arg in &call.arguments {
                    self.col_expr_col(&arg.value, &schema)?;
                }
                self.frame_schemas.insert(id, schema);
                Ok(ty)
            }
            "sort" | "arrange" | "distinct" | "drop_nulls" => {
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                for i in 0..call.arguments.len() {
                    if let Some(names) = Self::str_list_arg(call, i) {
                        for n in names {
                            schema.col(self, &call.arguments[i].value, n)?;
                        }
                    }
                }
                self.frame_schemas.insert(id, schema);
                Ok(ty)
            }
            // Z-set parts: the receiver's columns with its weights last
            // r[impl lina.query.zset.parts]
            "added" | "removed" => {
                self.check_has_weights("taking a part of", recv)?;
                let kind = self.frame_kind(recv).map(|k| shared::weights::joined(k, k));
                self.z_kind_result(id, recv, kind);
                Ok(ty)
            }
            // presence: the receiver's columns with `bool` weights
            // r[impl lina.query.zset.as_set]
            "as_set" => {
                self.z_kind_result(id, recv, Some(Kind::Set));
                Ok(ty)
            }
            // up to real weights, and down to counts
            // r[impl lina.query.zset.weighted] r[impl lina.query.zset.counts]
            "weighted" | "counts" => {
                self.check_has_weights(
                    if method == "weighted" { "`.weighted()` on" } else { "`.counts()` on" },
                    recv,
                )?;
                let kind = if method == "weighted" { Kind::Weighted } else { Kind::ZSet };
                self.z_kind_result(id, recv, Some(kind));
                Ok(ty)
            }
            // a plain table again: each row by its count
            // r[impl lina.query.zset.expand]
            "expand" => {
                self.z_kind_result(id, recv, Some(Kind::Plain));
                Ok(ty)
            }
            // the weights as an ordinary column called `name`
            // r[impl lina.query.zset.weights-as]
            "weights_as" => {
                self.check_has_weights("`.weights_as()` on", recv)?;
                let (Some(schema), Some(name)) =
                    (self.frame_schema_of(recv), Self::str_arg(call, 0))
                else {
                    return Ok(ty);
                };
                let mut out = schema.as_ref().clone();
                let mut w = out.cols.shift_remove(ZSET_W).unwrap_or_else(FrameCol::unknown);
                if let Some(k) = schema_kind(&schema) {
                    w.ty = kind_ty(shared::weights::joined(k, k)).or(w.ty);
                    if k == Kind::Set {
                        w.ty = Some(Ty::Bool);
                    }
                }
                out.cols.insert(name.to_string(), w);
                self.frame_schemas.insert(id, Rc::new(out));
                Ok(ty)
            }
            // `a ⋈ b`: weights on both sides, of kinds that meet
            // r[impl lina.query.zset.join-op]
            "natural_join" => {
                if let Some(arg) = call.arguments.first() {
                    self.check_kind_mix("⋈", recv, &arg.value, call.left.location())?;
                }
                Ok(ty)
            }
            // `‖z‖`: an `int` for a Z-set, a `float` for a weighted table
            // r[impl lina.query.zset.size] r[impl lina.query.zset.real]
            "size" => {
                self.check_has_weights("the size of", recv)?;
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                Ok(match schema.cols.get(ZSET_W).and_then(|c| c.ty.clone()) {
                    Some(Ty::Float) => Ty::Float,
                    Some(Ty::Int | Ty::Bool) | None => Ty::Int,
                    Some(_) => ty,
                })
            }
            // `t.item()`: the type of the one column that is not `w`
            // r[impl lina.query.item]
            "item" => {
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                let cols: Vec<(&String, &FrameCol)> =
                    schema.cols.iter().filter(|(n, _)| n.as_str() != ZSET_W).collect();
                if cols.len() != 1 && schema.closed {
                    let names = cols.iter().map(|(n, _)| format!("`{n}`")).collect::<Vec<_>>();
                    Err(FrameItemColumns {
                        src: self.src(recv.location()),
                        at: recv.location().into(),
                        count: cols.len(),
                        columns: if names.is_empty() { "none".into() } else { names.join(", ") },
                    })?;
                }
                Ok(match cols.as_slice() {
                    [(_, FrameCol { ty: Some(t), .. })] => t.clone(),
                    _ => ty,
                })
            }
            // `a ∪ b`, `a ∩ b`, `a ⊎ b`, `k ⋅ z`: the receiver's columns with `w` last
            // r[impl lina.query.zset.bag-ops] r[impl lina.query.zset.cdot]
            "union" | "intersect" | "uplus" | "dot" | "rdot" => {
                let arg = call.arguments.first().map(|a| a.value.clone());
                if let Some(arg) = &arg {
                    if matches!(method, "dot" | "rdot") {
                        self.check_scale(recv, self.expr_ty_is_float(arg), call.left.location())?;
                    } else {
                        let op = match method {
                            "union" => "∪",
                            "intersect" => "∩",
                            _ => "⊎",
                        };
                        self.check_kind_mix(op, recv, arg, call.left.location())?;
                    }
                }
                // two sets give a set under ∪ and ∩
                let sets = matches!(method, "union" | "intersect")
                    && self.frame_kind(recv) == Some(Kind::Set)
                    && arg.as_ref().and_then(|a| self.frame_kind(a)) == Some(Kind::Set);
                self.z_result(id, recv, false)?;
                if sets {
                    self.z_kind_result(id, recv, Some(Kind::Set));
                    return Ok(ty);
                }
                if let Some(s) = self.frame_schemas.get(&id).cloned()
                    && s.cols.get(ZSET_W).and_then(|c| c.ty.clone()) == Some(Ty::Bool)
                {
                    self.z_kind_result(id, recv, Some(Kind::ZSet));
                }
                let real_arg = call.arguments.first().is_some_and(|a| {
                    self.expr_ty_is_float(&a.value)
                        || self
                            .frame_schema_of(&a.value)
                            .and_then(|s| s.cols.get(ZSET_W).and_then(|c| c.ty.clone()))
                            .is_some_and(|t| t == Ty::Float)
                });
                if real_arg {
                    self.mark_real(id);
                }
                Ok(ty)
            }
            // the weights dropped: the receiver's columns without `w`
            // r[impl lina.query.zset.unweighted]
            "unweighted" => {
                self.z_result(id, recv, true)?;
                Ok(ty)
            }
            "head" | "tail" | "slice" | "take" | "sample" => {
                if let Some(s) = self.frame_schema_of(recv) {
                    self.frame_schemas.insert(id, s);
                }
                Ok(ty)
            }
            "select_names" => self.q_select_names(id, call, recv, ty),
            "rename" => {
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                let (Some(from), Some(to)) = (Self::str_arg(call, 0), Self::str_arg(call, 1))
                else {
                    return Ok(ty);
                };
                let col = schema.col(self, &call.arguments[0].value, from)?;
                let mut cols = schema.cols.clone();
                if let Some(idx) = cols.get_index_of(from) {
                    cols.shift_remove(from);
                    cols.insert_before(idx.min(cols.len()), to.to_string(), col);
                }
                self.frame_schemas.insert(
                    id,
                    Rc::new(FrameSchema {
                        cols,
                        closed: schema.closed,
                    }),
                );
                Ok(ty)
            }
            "select" => self.select_exprs(id, call, recv, ty),
            "mutate" | "with_columns" => {
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                let mut out = schema.as_ref().clone();
                if let Some(ExprKind::Literal(Literal::Array(items))) =
                    call.arguments.first().map(|a| a.value.kind())
                {
                    for item in items {
                        match self.col_expr_name(item) {
                            Some(name) => {
                                out.cols.insert(name, self.col_expr_col(item, &schema)?);
                            }
                            None => {
                                self.col_expr_col(item, &schema)?;
                                out.closed = false;
                            }
                        }
                    }
                }
                self.frame_schemas.insert(id, Rc::new(out));
                Ok(ty)
            }
            "group_by" => {
                let Some(schema) = self.frame_schema_of(recv) else {
                    return Ok(ty);
                };
                let keys: Vec<String> = Self::str_list_arg(call, 0)
                    .map(|v| v.into_iter().map(str::to_string).collect())
                    .unwrap_or_default();
                if let Some(at) = call.arguments.first().map(|a| &a.value) {
                    for k in &keys {
                        schema.col(self, at, k)?;
                    }
                }
                self.group_schemas.insert(id, Rc::new((schema, keys)));
                Ok(ty)
            }
            "agg" | "aggregate" => {
                let Some(grouped) = self.group_schema_of(recv) else {
                    return Ok(ty);
                };
                let (input, keys) = grouped.as_ref().clone();
                let schema = self.agg_schema(
                    &input,
                    &keys,
                    call.arguments.first().map(|a| &a.value),
                    &call.left,
                )?;
                self.frame_schemas.insert(id, Rc::new(schema));
                Ok(ty)
            }
            "join" => {
                self.join_schemas(
                    id,
                    call,
                    Some(recv),
                    call.arguments.first().map(|a| &a.value),
                    1,
                )?;
                Ok(ty)
            }
            _ => Ok(ty),
        }
    }

    /// `df.select([col("a"), (col("b") * 2).alias("c")])` -- project to the named items;
    /// an item we can't name still gets its column refs checked.
    fn select_exprs(&mut self, id: NodeId, call: &Call, recv: &Expr, ty: Ty) -> Result<Ty> {
        let Some(schema) = self.frame_schema_of(recv) else {
            return Ok(ty);
        };
        let Some(ExprKind::Literal(Literal::Array(items))) =
            call.arguments.first().map(|a| a.value.kind())
        else {
            return Ok(ty);
        };
        let mut cols = FxIndexMap::default();
        let mut closed = schema.closed;
        for item in items {
            match self.col_expr_name(item) {
                Some(name) => {
                    cols.insert(name, self.col_expr_col(item, &schema)?);
                }
                // a splice may add columns we can't name
                None => {
                    self.col_expr_col(item, &schema)?;
                    closed = false;
                }
            }
        }
        self.frame_schemas
            .insert(id, Rc::new(FrameSchema { cols, closed }));
        Ok(ty)
    }

    /// `df.select_names(["a","b"])` -- project by name list.
    fn q_select_names(&mut self, id: NodeId, call: &Call, recv: &Expr, ty: Ty) -> Result<Ty> {
        let Some(schema) = self.frame_schema_of(recv) else {
            return Ok(ty);
        };
        let Some(names) = Self::str_list_arg(call, 0) else {
            return Ok(ty);
        };
        let mut cols = FxIndexMap::default();
        for n in names {
            cols.insert(
                n.to_string(),
                schema.col(self, &call.arguments[0].value, n)?,
            );
        }
        self.frame_schemas.insert(
            id,
            Rc::new(FrameSchema {
                cols,
                closed: schema.closed,
            }),
        );
        Ok(ty)
    }

    /// `df.schema("…")` -- parse the spec, error against a closed receiver schema when it
    /// names a missing column, and record the schema on the call's result.
    fn apply_schema_spec(&mut self, id: NodeId, call: &Call, recv: &Expr, ty: Ty) -> Result<Ty> {
        let inner = match &ty {
            Ty::Result(inner) => inner.as_ref(),
            other => other,
        };
        if !matches!(inner, Ty::Adt(a, _) | Ty::Identity(a, _) if self.adts[*a].name == "DataFrame")
        {
            return Ok(ty);
        }
        let Some(spec) = Self::str_arg(call, 0) else {
            return Ok(ty);
        };
        let at = &call.arguments[0].value;
        let schema = self.schema_from_spec(spec, at)?;
        if let Some(recv_schema) = self.frame_schema_of(recv)
            && recv_schema.closed
        {
            for name in schema.cols.keys() {
                if !recv_schema.cols.contains_key(name) {
                    return Err(self.no_such_column(at, name, &recv_schema));
                }
            }
        }
        self.frame_schemas.insert(id, Rc::new(schema));
        Ok(ty)
    }

    /// `__table_col(df, "name", [cells])` -- extend the schema with the literal's element
    /// type (and the unit, when the cells are `5kWh`-style literals).
    fn table_col(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let Some(schema) = call
            .arguments
            .first()
            .and_then(|a| self.frame_schema_of(&a.value))
        else {
            return Ok(());
        };
        let mut out = schema.as_ref().clone();
        let Some(name) = Self::str_arg(call, 1) else {
            out.closed = false;
            self.frame_schemas.insert(id, Rc::new(out));
            return Ok(());
        };
        let (ty, dim) = match call.arguments.get(2).map(|a| &a.value) {
            Some(e) => {
                let dim = match e.kind() {
                    ExprKind::Literal(Literal::Array(items)) => items
                        .iter()
                        .find_map(|i| self.ast_quantities.get(&i.id()).copied()),
                    _ => self.ast_quantities.get(&e.id()).copied(),
                };
                let ty = match e.query(self)?.normalized(self) {
                    Ty::Array(inner, _) => Some(*inner),
                    _ => None,
                };
                (ty, dim)
            }
            None => (None, None),
        };
        out.cols.insert(name.to_string(), FrameCol { ty, dim });
        self.frame_schemas.insert(id, Rc::new(out));
        Ok(())
    }

    /// `data "name"` (`__data`) -- an external data source. The host's
    /// resolver answers the name with a `df.schema("…")`-style spec and
    /// the frame becomes closed-schema, so `pull`/query verbs check its
    /// columns by name and `derive`/`join` propagate its types. A
    /// resolver-installed miss is a check error on the name; no resolver
    /// (a bare `mimas check`, or the source answered `Opaque`) leaves the
    /// frame permissive, like `use "…"` with no splice.
    fn data_source_call(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let (Some(resolver), Some(name)) = (self.data_resolver.clone(), Self::str_arg(call, 0))
        else {
            return Ok(());
        };
        let at = &call.arguments[0].value;
        match resolver(name) {
            Some(crate::DataSchema::Opaque) => Ok(()),
            Some(crate::DataSchema::Spec(spec)) => {
                let schema = self.schema_from_spec(&spec, at)?;
                self.frame_schemas.insert(id, Rc::new(schema));
                Ok(())
            }
            None => Err(UnknownDataSource {
                src: self.src(at.location()),
                at: at.location().into(),
                name: name.to_string(),
            }
            .into()),
        }
    }

    /// `__q_select(t, ["a","b"])` -- project in the listed order.
    fn q_select(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let Some(schema) = call
            .arguments
            .first()
            .and_then(|a| self.frame_schema_of(&a.value))
        else {
            return Ok(());
        };
        let (Some(names), Some(at)) = (
            Self::str_list_arg(call, 1),
            call.arguments.get(1).map(|a| &a.value),
        ) else {
            return Ok(());
        };
        let mut cols = FxIndexMap::default();
        for n in names {
            cols.insert(n.to_string(), schema.col(self, at, n)?);
        }
        self.frame_schemas.insert(
            id,
            Rc::new(FrameSchema {
                cols,
                closed: schema.closed,
            }),
        );
        Ok(())
    }

    /// `__q_rename(t, "old", "new")`.
    fn q_rename(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let Some(schema) = call
            .arguments
            .first()
            .and_then(|a| self.frame_schema_of(&a.value))
        else {
            return Ok(());
        };
        let Some((from, to)) = Self::str_arg(call, 1).zip(Self::str_arg(call, 2)) else {
            return Ok(());
        };
        let col = schema.col(self, &call.arguments[1].value, from)?;
        let mut cols = schema.cols.clone();
        if let Some(idx) = cols.get_index_of(from) {
            cols.shift_remove(from);
            cols.insert_before(idx.min(cols.len()), to.to_string(), col);
        }
        self.frame_schemas.insert(
            id,
            Rc::new(FrameSchema {
                cols,
                closed: schema.closed,
            }),
        );
        Ok(())
    }

    /// `__q_mutate(t, [__q_named(expr, "name")…])` -- the `derive` verb.
    fn q_mutate(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let Some(schema) = call
            .arguments
            .first()
            .and_then(|a| self.frame_schema_of(&a.value))
        else {
            return Ok(());
        };
        let mut out = schema.as_ref().clone();
        if let Some(ExprKind::Literal(Literal::Array(items))) =
            call.arguments.get(1).map(|a| a.value.kind())
        {
            for item in items {
                match self.col_expr_name(item) {
                    Some(name) => {
                        out.cols.insert(name, self.col_expr_col(item, &schema)?);
                    }
                    None => {
                        self.col_expr_col(item, &schema)?;
                        out.closed = false;
                    }
                }
            }
        }
        self.frame_schemas.insert(id, Rc::new(out));
        Ok(())
    }

    /// `__q_group(t, ["k1","k2"])` -- stash `(schema, keys)` for the `__q_agg` that follows.
    fn q_group(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let Some(schema) = call
            .arguments
            .first()
            .and_then(|a| self.frame_schema_of(&a.value))
        else {
            return Ok(());
        };
        let keys: Vec<String> = Self::str_list_arg(call, 1)
            .map(|v| v.into_iter().map(str::to_string).collect())
            .unwrap_or_default();
        if let Some(at) = call.arguments.get(1).map(|a| &a.value) {
            for k in &keys {
                schema.col(self, at, k)?;
            }
        }
        self.group_schemas.insert(id, Rc::new((schema, keys)));
        Ok(())
    }

    /// `__q_agg(grouped, [__q_named(col_expr, "name")…])`.
    fn q_agg(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let Some(grouped) = call
            .arguments
            .first()
            .and_then(|a| self.group_schema_of(&a.value))
        else {
            return Ok(());
        };
        let (input, keys) = grouped.as_ref().clone();
        let schema = self.agg_schema(
            &input,
            &keys,
            call.arguments.get(1).map(|a| &a.value),
            &call.left,
        )?;
        self.frame_schemas.insert(id, Rc::new(schema));
        Ok(())
    }

    /// A Z-set's schema: the first argument's columns and an `int` `w`. With `last`
    /// the weight moves to the end, where consolidation puts it at run time. A frame
    /// argument whose `w` is known to hold something other than whole numbers can't
    /// carry weights, so it is an error here (the runtime faults on it too).
    // r[impl lina.query.zset.reject]
    fn z_weighed(&mut self, id: NodeId, call: &Call, last: bool) -> Result<()> {
        for arg in &call.arguments {
            let Some(schema) = self.frame_schema_of(&arg.value) else {
                continue;
            };
            // a plain table's own `w` becomes the weights when `query z` lifts it
            let ty = if schema.cols.contains_key(ZSET_W) {
                None
            } else {
                schema.cols.get(USER_W).and_then(|c| c.ty.clone())
            };
            if let Some(ty) = ty.filter(not_whole) {
                Err(ZsetWeightNotInt {
                    src: self.src(arg.value.location()),
                    at: arg.value.location().into(),
                    ty: ty.to_string(),
                })?;
            }
        }
        let Some(schema) = call
            .arguments
            .first()
            .and_then(|a| self.frame_schema_of(&a.value))
        else {
            return Ok(());
        };
        let mut out = schema.as_ref().clone();
        let lifted = !out.cols.contains_key(ZSET_W);
        if lifted && let Some(idx) = out.cols.get_index_of(USER_W) {
            let c = out.cols.shift_remove(USER_W).unwrap_or_else(FrameCol::unknown);
            out.cols.insert_before(idx.min(out.cols.len()), ZSET_W.into(), c);
        }
        if last || !out.cols.contains_key(ZSET_W) {
            let mut w = out
                .cols
                .shift_remove(ZSET_W)
                .unwrap_or_else(|| FrameCol::known(Ty::Int));
            // a set's presence counts 1
            if w.ty == Some(Ty::Bool) {
                w.ty = Some(Ty::Int);
            }
            out.cols.insert(ZSET_W.into(), w);
        }
        self.frame_schemas.insert(id, Rc::new(out));
        Ok(())
    }

    /// The kind of the frame `e` evaluates to, when the checker knows it.
    pub(crate) fn frame_kind(&self, e: &Expr) -> Option<Kind> {
        self.frame_schema_of(e).and_then(|s| schema_kind(&s))
    }

    /// An error when the frames `a` and `b` have weight kinds that `op`
    /// cannot mix without a written conversion. Silent when the checker does
    /// not know both kinds: the runtime checks them then.
    /// r[impl lina.query.zset.kind-mix]
    pub(crate) fn check_kind_mix(
        &self,
        op: &str,
        a: &Expr,
        b: &Expr,
        location: Location,
    ) -> Result<()> {
        let (Some(ka), Some(kb)) = (self.frame_kind(a), self.frame_kind(b)) else {
            return Ok(());
        };
        if op == "==" && ka == Kind::Plain && kb == Kind::Plain {
            return Ok(());
        }
        if shared::weights::compatible(ka, kb) {
            return Ok(());
        }
        Err(ZsetKindMix {
            src: self.src(location),
            at: location.into(),
            msg: shared::weights::mix_message(op, ka, kb),
            label: format!("a {} and a {}", ka.name(), kb.name()),
        })?
    }

    /// An error when `e` is known to be a plain table, for an operation that
    /// reads weights (`what`: "negating", "scaling", …).
    fn check_has_weights(&self, what: &str, e: &Expr) -> Result<()> {
        if self.frame_kind(e) == Some(Kind::Plain) {
            Err(ZsetKindMix {
                src: self.src(e.location()),
                at: e.location().into(),
                msg: shared::weights::plain_message(what),
                label: "a plain table".into(),
            })?
        }
        Ok(())
    }

    /// The schema at `id`: `src`'s columns with the weight column of `kind`
    /// last, or without one for a plain table.
    fn z_kind_result(&mut self, id: NodeId, src: &Expr, kind: Option<Kind>) {
        let Some(schema) = self.frame_schema_of(src) else {
            return;
        };
        let mut out = schema.as_ref().clone();
        let w = out.cols.shift_remove(ZSET_W);
        match kind {
            Some(Kind::Plain) => {}
            Some(k) => {
                let mut w = w.unwrap_or_else(FrameCol::unknown);
                w.ty = kind_ty(k);
                out.cols.insert(ZSET_W.into(), w);
            }
            None => {
                out.cols.insert(ZSET_W.into(), w.unwrap_or_else(FrameCol::unknown));
            }
        }
        self.frame_schemas.insert(id, Rc::new(out));
    }

    /// The schema of a Z-set operation on `src`: its columns with an `int` `w` last,
    /// or without `w` when `drop_w`. A `w` known to hold something other than whole
    /// numbers is an error, as at `query z`.
    fn z_result(&mut self, id: NodeId, src: &Expr, drop_w: bool) -> Result<()> {
        let Some(schema) = self.frame_schema_of(src) else {
            return Ok(());
        };
        if let Some(ty) = schema.cols.get(ZSET_W).and_then(|c| c.ty.clone()).filter(|t| *t == Ty::Str) {
            Err(ZsetWeightNotInt {
                src: self.src(src.location()),
                at: src.location().into(),
                ty: ty.to_string(),
            })?;
        }
        let mut out = schema.as_ref().clone();
        let mut w = out
            .cols
            .shift_remove(ZSET_W)
            .unwrap_or_else(|| FrameCol::known(Ty::Int));
        // a set's presence counts 1 once weights are read
        if w.ty == Some(Ty::Bool) {
            w.ty = Some(Ty::Int);
        }
        if !drop_w {
            out.cols.insert(ZSET_W.into(), w);
        }
        self.frame_schemas.insert(id, Rc::new(out));
        Ok(())
    }

    /// `-z` or `+z` on a `DataFrame`: the Z-set negated, or consolidated. The result
    /// has `z`'s columns with an `int` `w` last. `None` when the operand is not a frame.
    // r[impl lina.query.zset.negate]
    pub(crate) fn frame_unary(
        &mut self,
        id: NodeId,
        op: UnaryOp,
        operand: &Expr,
        ty: &Ty,
    ) -> Result<Option<Ty>> {
        let is_frame = matches!(ty, Ty::Adt(a, _) | Ty::Identity(a, _) if self.adts[*a].name == "DataFrame");
        if !is_frame || !matches!(op, UnaryOp::Negative | UnaryOp::Positive) {
            return Ok(None);
        }
        self.check_has_weights("negating", operand)?;
        let kind = self.frame_kind(operand).map(|k| shared::weights::joined(k, k));
        self.z_kind_result(id, operand, kind);
        Ok(Some(ty.clone()))
    }

    /// `a + b` or `a - b` with a `DataFrame` on both sides: the Z-set sum or difference
    /// (`library::zset::add`). The result has the left side's columns and an `int` `w`
    /// last, and both sides must have the same column names when their schemas are
    /// known. `None` when this is not such an expression.
    // r[impl lina.query.zset.add]
    pub(crate) fn frame_evaluation(
        &mut self,
        id: NodeId,
        ev: &Evaluation,
        lhs: &Ty,
        rhs: &Ty,
        location: Location,
    ) -> Result<Option<Ty>> {
        let is_frame = |t: &Ty| matches!(t, Ty::Adt(a, _) | Ty::Identity(a, _) if self.adts[*a].name == "DataFrame");
        // the named operators on frames dispatch to their methods (`op_dispatch`);
        // here they get the kind checks and the result's schema first
        // r[impl lina.query.zset.kind-mix]
        let named = match ev.op {
            EvaluationOp::Union => Some("∪"),
            EvaluationOp::Intersect => Some("∩"),
            EvaluationOp::Uplus => Some("⊎"),
            EvaluationOp::Approx => Some("≈"),
            _ => None,
        };
        if let Some(op) = named
            && is_frame(lhs)
            && is_frame(rhs)
        {
            self.check_kind_mix(op, &ev.left, &ev.right, location)?;
            if op != "≈" {
                let (ka, kb) = (self.frame_kind(&ev.left), self.frame_kind(&ev.right));
                let kind = match (ka, kb) {
                    (Some(Kind::Set), Some(Kind::Set)) if op != "⊎" => Some(Kind::Set),
                    (Some(a), Some(b)) => Some(shared::weights::joined(a, b)),
                    _ => None,
                };
                let left = ev.left.clone();
                self.z_kind_result(id, &left, kind);
            }
            return Ok(None);
        }
        if matches!(ev.op, EvaluationOp::Dot) && (is_frame(lhs) != is_frame(rhs)) {
            let (frame, factor) = if is_frame(lhs) { (&ev.left, rhs) } else { (&ev.right, lhs) };
            let real = *factor == Ty::Float;
            let frame = frame.clone();
            self.check_scale(&frame, real, location)?;
            let kind = self.frame_kind(&frame).map(|k| {
                if real { Kind::Weighted } else { shared::weights::joined(k, k) }
            });
            self.z_kind_result(id, &frame, kind);
            return Ok(None);
        }
        // `k * z` and `z * k`: the Z-set scaled by a whole number
        // r[impl lina.query.zset.scale]
        if matches!(ev.op, EvaluationOp::Multiply) && (is_frame(lhs) != is_frame(rhs)) {
            let (frame, factor, frame_ty) = if is_frame(lhs) {
                (&ev.left, rhs, lhs)
            } else {
                (&ev.right, lhs, rhs)
            };
            match factor {
                Ty::Int | Ty::Float => {}
                Ty::Option(_) | Ty::Str | Ty::Bool => Err(ZsetScaleNotInt {
                    src: self.src(location),
                    at: location.into(),
                    ty: factor.to_string(),
                })?,
                Ty::Adt(a, _) if self.adts[*a].name == "dec" => Err(ZsetScaleNotInt {
                    src: self.src(location),
                    at: location.into(),
                    ty: factor.to_string(),
                })?,
                _ => return Ok(None),
            }
            let frame = frame.clone();
            let real = *factor == Ty::Float;
            self.check_scale(&frame, real, location)?;
            self.z_result(id, &frame, false)?;
            if real {
                self.mark_real(id);
            }
            return Ok(Some(frame_ty.clone()));
        }
        if !matches!(ev.op, EvaluationOp::Plus | EvaluationOp::Minus)
            || !is_frame(lhs)
            || !is_frame(rhs)
        {
            return Ok(None);
        }
        self.check_kind_mix(&ev.op.to_string(), &ev.left, &ev.right, location)?;
        let left = self.frame_schema_of(&ev.left);
        let right = self.frame_schema_of(&ev.right);
        if let (Some(l), Some(r)) = (&left, &right) {
            let names = |s: &FrameSchema| s.cols.keys().cloned().collect::<Vec<String>>();
            let (left_only, right_only) = zset_column_difference(&names(l), &names(r));
            if !left_only.is_empty() || !right_only.is_empty() {
                Err(ZsetColumnsDiffer {
                    src: self.src(location),
                    at: location.into(),
                    op: ev.op.to_string(),
                    detail: zset_difference_text(&left_only, &right_only),
                })?;
            }
        }
        for side in [&left, &right].into_iter().flatten() {
            if let Some(ty) = side
                .cols
                .get(ZSET_W)
                .and_then(|c| c.ty.clone())
                .filter(|t| *t == Ty::Str)
            {
                Err(ZsetWeightNotInt {
                    src: self.src(location),
                    at: location.into(),
                    ty: ty.to_string(),
                })?;
            }
        }
        let real = [&left, &right].into_iter().flatten().any(|s| {
            s.cols.get(ZSET_W).and_then(|c| c.ty.clone()).is_some_and(|t| t == Ty::Float)
        });
        if let Some(l) = left {
            let mut out = l.as_ref().clone();
            let mut w = out
                .cols
                .shift_remove(ZSET_W)
                .unwrap_or_else(|| FrameCol::known(Ty::Int));
            // a set beside weights counts 1, and two sets add as counts
            if real {
                w.ty = Some(Ty::Float);
            } else if w.ty == Some(Ty::Bool) {
                w.ty = Some(Ty::Int);
            }
            out.cols.insert(ZSET_W.into(), w);
            self.frame_schemas.insert(id, Rc::new(out));
        }
        Ok(Some(lhs.clone()))
    }

    /// `k * z`: an error on a plain table, and on a Z-set when `k` is real.
    /// r[impl lina.query.zset.scale-real]
    fn check_scale(&self, frame: &Expr, real: bool, location: Location) -> Result<()> {
        self.check_has_weights("scaling", frame)?;
        if real && self.frame_kind(frame) == Some(Kind::ZSet) {
            Err(ZsetKindMix {
                src: self.src(location),
                at: location.into(),
                msg: shared::weights::float_scale_message(),
                label: "a Z-set times a float".into(),
            })?
        }
        Ok(())
    }

    /// The schema at `id` with its `w` made `float`: a weighted table.
    fn mark_real(&mut self, id: NodeId) {
        if let Some(schema) = self.frame_schemas.get(&id).cloned() {
            let mut out = schema.as_ref().clone();
            if let Some(w) = out.cols.get_mut(ZSET_W) {
                w.ty = Some(Ty::Float);
            }
            self.frame_schemas.insert(id, Rc::new(out));
        }
    }

    /// Whether the checker has typed `e` as a `float`.
    fn expr_ty_is_float(&self, e: &Expr) -> bool {
        self.node_ty(e.id()).is_some_and(|t| t == Ty::Float)
    }

    /// `__q_join_on(t, other, ["a"], ["x"], "kind")`: `join other (a == x)`. Each
    /// left key must be a column of `t` and each right key a column of `other`.
    /// The output is the left schema plus the right's columns other than its keys.
    // r[impl lina.query.join-on]
    fn join_on_schemas(&mut self, id: NodeId, call: &Call) -> Result<()> {
        let arg = |n: usize| call.arguments.get(n).map(|a| &a.value);
        let (Some(l), Some(r)) = (arg(0), arg(1)) else {
            return Ok(());
        };
        let (Some(a), Some(b)) = (self.frame_schema_of(l), self.frame_schema_of(r)) else {
            return Ok(());
        };
        let (Some(lk), Some(rk), Some(at)) =
            (Self::str_list_arg(call, 2), Self::str_list_arg(call, 3), arg(2))
        else {
            return Ok(());
        };
        for k in &lk {
            a.col(self, at, k)?;
        }
        for k in &rk {
            b.col(self, at, k)?;
        }
        let mut cols = a.cols.clone();
        for (name, col) in &b.cols {
            if rk.contains(&name.as_str()) {
                continue;
            }
            if cols.contains_key(name) {
                cols.insert(format!("{name}_right"), col.clone());
            } else {
                cols.insert(name.clone(), col.clone());
            }
        }
        self.frame_schemas.insert(
            id,
            Rc::new(FrameSchema {
                cols,
                closed: a.closed && b.closed,
            }),
        );
        Ok(())
    }

    /// `__q_join(t, other, ["key"], "kind")` -- left cols + the right's non-key cols.
    fn q_join(&mut self, id: NodeId, call: &Call) -> Result<()> {
        self.join_schemas(
            id,
            call,
            call.arguments.first().map(|a| &a.value),
            call.arguments.get(1).map(|a| &a.value),
            2,
        )
    }

    /// Shared join logic: keys are the str-list arg at `keys_arg` and must exist on the
    /// left; the output is the left schema plus the right's non-key columns.
    fn join_schemas(
        &mut self,
        id: NodeId,
        call: &Call,
        left: Option<&Expr>,
        right: Option<&Expr>,
        keys_arg: usize,
    ) -> Result<()> {
        let (Some(l), Some(r)) = (left, right) else {
            return Ok(());
        };
        let (Some(a), Some(b)) = (self.frame_schema_of(l), self.frame_schema_of(r)) else {
            return Ok(());
        };
        let (Some(keys), Some(at)) = (
            Self::str_list_arg(call, keys_arg),
            call.arguments.get(keys_arg).map(|a| &a.value),
        ) else {
            return Ok(());
        };
        for k in &keys {
            a.col(self, at, k)?;
            b.col(self, at, k)?;
        }
        let mut cols = a.cols.clone();
        for (name, col) in &b.cols {
            if keys.contains(&name.as_str()) {
                continue;
            }
            // polars suffixes a duplicated non-key column with `_right`
            if cols.contains_key(name) {
                cols.insert(format!("{name}_right"), col.clone());
            } else {
                cols.insert(name.clone(), col.clone());
            }
        }
        self.frame_schemas.insert(
            id,
            Rc::new(FrameSchema {
                cols,
                closed: a.closed && b.closed,
            }),
        );
        Ok(())
    }
}
