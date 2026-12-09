//! `std::polars` -- a thin, fluent-method-chain surface over a real `polars::frame::DataFrame`.
//! `DataFrame`/`PlExpr` are genuine `Val` variants (see `vm::val::DataFrame`/`vm::val::PlExpr`),
//! not `#[mimas] struct`s decomposed into `Val::Instance` fields -- `vm`'s own operator dispatch
//! (`bin()` in `crates/vm/src/val.rs`) already knows how to build a `polars::prelude::Expr` tree
//! out of `col("age") > 30 & col("city") == "SF"`, so this module only needs to wire up the
//! DataFrame-shaped verbs (`filter`/`select`/`sort`/`group_by`+`agg`/`join`/`pivot`) plus the two
//! ways to get a `DataFrame` in the first place: `to_dataframe` (array-of-structs -> columns) and
//! `from_csv` (an in-memory CSV string -> columns, via polars' own reader).

use macros::native;
use vm::{
    Ctx, Val,
    api::Api,
    conversion::{DataFrameTy, GroupByTy, PlExprTy, Raisable},
};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    // must run before any `add`/`add_method` below whose signature mentions these types --
    // field/parameter types resolve eagerly through the registry.
    api.add_adt::<DataFrameTy>();
    api.add_adt::<PlExprTy>();
    api.add_adt::<GroupByTy>();
    // `arrange`'s `[bool]` direction flags get an `AscDesc` spelling —
    // shipped as library source so `DataFrame` (registered above) resolves.
    // r[impl mimas.std.order-arrange]
    api.library.add_source(
        "<std::df::opp>",
        r#"// `AscDesc::Desc.arrange(df, ["elapsed", "name"])` sorts every key in
// this order — the `[bool]` form stays for mixed directions.
use std::polars::DataFrame;

impl AscDesc {
    /// `df` sorted by `by`, every key in this order.
    fn arrange(self, df: DataFrame, by: [str]) -> DataFrame {
        df.arrange(by, [self == AscDesc::Desc])!
    }
}
"#,
    );
    // the `table { … }` literal lowers to these (see `Parser::table_literal`); prelude-level so
    // the desugaring needs no `use`
    api.add(__table_new);
    api.add(__table_col);
    // the `query { … }` block lowers to these (see `Parser::query_literal`)
    api.add(__q_col);
    api.add(__q_n);
    api.add(__q_named);
    api.add(__q_apply);
    api.add(__q_when);
    api.add(__q_filter);
    api.add(__q_mutate);
    api.add(__q_select);
    api.add(__q_sort);
    api.add(__q_take);
    api.add(__q_group);
    api.add(__q_agg);
    api.add(__q_rename);
    api.add(__q_distinct);
    api.add(__q_join);
    api.add(__q_join_on);
    api.add(__q_splice);
    // `query z { … }` lowers to the `__q_*` verbs plus these, where a verb
    // must see the row weights (see `crate::zset`)
    api.add(__z_in);
    api.add(__z_cons);
    api.add(__z_distinct);
    api.add(__z_join);
    api.add(__z_join_on);
    api.add(__z_approx);
    // `z1 + z2`, `z1 - z2`, `k * z` and `-z`: the abelian group (and
    // Z-module) operations on Z-sets
    api.add_frame_bin_op(frame_bin);
    api.add_frame_unary_op(frame_unary);
    // `z1 == z2` on two Z-sets: the same Z-set, whatever the row order
    let _ = vm::FRAME_EQ.set(frame_eq);
    // streams of Z-sets, the stream glyphs' methods, `incremental` (`q^Δ`)
    // and the `⋈` method on streams, written in mimas (`zset.mim`)
    api.library.add_source("<std::zset>", crate::ZSET_SRC);
    api.add(__data);
    {
        let mut m = api.module("std::polars");
        m.add(col);
        m.add(lit);
        m.add(when);
        m.add(n);
        m.add(to_dataframe);
        m.add(from_csv);
        m.add(from_json);
        // the verbs are also free functions so `filter(df, ..)` works
        // next to the method spelling `df.filter(..)`.
        m.add(filter);
        m.add(select);
        m.add(select_names);
        m.add(sort);
        m.add(arrange);
        m.add(mutate);
        m.add(distinct);
        m.add(drop_nulls);
        m.add(head);
        m.add(tail);
        m.add(take);
        m.add(slice);
        m.add(rename);
        m.add(col_names);
        m.add(pull);
        m.add(pull_as);
        m.add(row);
        m.add(rows);
        m.add(schema);
        m.add(group_by);
        m.add(agg);
        m.add(join);
        m.add(pivot);
        m.add(unpivot);
        m.add(changes);
        // Z-sets: abelian group operations on weighted tables (see `crate::zset`)
        m.add(added);
        m.add(removed);
        m.add(size);
        m.add(unweighted);
        m.add(as_set);
        m.add(integrate);
        m.add(differentiate);
        m.add(delay);
        m.add(natural_join);
        m.add(union);
        m.add(intersect);
        m.add(uplus);
        m.add(item);
        m.add(weighted);
        m.add(counts);
        m.add(expand);
        m.add(weights_as);
    }
    api.add_method(weighted);
    api.add_method(counts);
    api.add_method(expand);
    api.add_method(weights_as);
    api.add_method(contains);
    api.add_method(union);
    api.add_method(intersect);
    api.add_method(uplus);
    api.add_method(item);
    api.add_method(added);
    api.add_method(removed);
    api.add_method(size);
    api.add_method(unweighted);
    api.add_method(as_set);
    api.add_method(integrate);
    api.add_method(differentiate);
    api.add_method(delay);
    api.add_method(natural_join);
    api.add_method(dot);
    api.add_method(rdot);
    api.add_method(filter);
    api.add_method(select);
    api.add_method(select_names);
    api.add_method(sort);
    api.add_method(arrange);
    api.add_method(mutate);
    api.add_method(distinct);
    api.add_method(drop_nulls);
    api.add_method(head);
    api.add_method(tail);
    api.add_method(take);
    api.add_method(slice);
    api.add_method(rename);
    api.add_method(col_names);
    api.add_method(pull);
    api.add_method(pull_as);
    api.add_method(row);
    api.add_method(rows);
    api.add_method(schema);
    api.add_method(group_by);
    api.add_method(agg);
    api.add_method(join);
    api.add_method(pivot);
    // Expr aggregation/naming methods -- `col("age").mean().alias("avg_age")`, used inside
    // `agg([..])`. Like `col()`, none of these can fail (they build a plan, they don't run one).
    api.add_method(sum);
    api.add_method(mean);
    api.add_method(median);
    api.add_method(min);
    api.add_method(max);
    api.add_method(count);
    api.add_method(n_unique);
    api.add_method(first);
    api.add_method(last);
    api.add_method(alias);
    api.add_method(shift);
    api.add_method(diff);
    api.add_method(is_null);
    api.add_method(is_not_null);
    api.add_method(fill_null);
    api.add_method(unpivot);
    api.add_method(str_to_upper);
    api.add_method(str_to_lower);
    api.add_method(str_contains);
    api.add_method(str_starts_with);
    api.add_method(str_ends_with);
    api.add_method(str_len);
    api.add_method(cast);
    api.add_method(is_in);
    // temporal -- `col("t").to_datetime("ms").dt_year()` reads an epoch column as a date
    api.add_method(to_datetime);
    api.add_method(dt_year);
    api.add_method(dt_month);
    api.add_method(dt_day);
    api.add_method(dt_ordinal_day);
    api.add_method(dt_weekday);
    api.add_method(dt_days_in_month);
    api.add_method(dt_hour);
    api.add_method(dt_minute);
    api.add_method(dt_second);
    api.add_method(dt_date);
    api.add_method(dt_month_start);
    api.add_method(dt_month_end);
    api.add_method(dt_epoch_ms);
    api.add_method(dt_strftime);
    api.add_method(dt_truncate);
    api.add_method(dt_round);
    // list cells (from_json's nested arrays) and a few numeric extras
    api.add_method(list_len);
    api.add_method(list_get);
    api.add_method(list_first);
    api.add_method(list_last);
    api.add_method(list_sum);
    api.add_method(list_mean);
    api.add_method(explode);
    api.add_method(abs);
    api.add_method(floor);
    api.add_method(ceil);
}

/// `col("age")` -- an expression naming a column. Exprs are the verbs of
/// `filter`/`select`/`mutate`/`agg`: `df.filter(col("age") > 30)`.
#[native]
fn col<'gc>(ctx: Ctx<'gc>, name: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(polars::prelude::col(name))
}

/// `n()` -- the row-count expr for `agg`/`summarise`: `gb.agg([n().alias("n")])`
/// (polars `len()`; dplyr's `n()`).
#[native]
fn n<'gc>(ctx: Ctx<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(polars::prelude::len())
}

// every query built here is a small in-memory transform -- `collect_with_engine(InMemory)`
// instead of plain `collect()` sidesteps `Engine::Auto` reaching for the streaming engine, which
// needs a polars feature this workspace doesn't enable (see the comment on the `polars`
// dependency in Cargo.toml).
fn collect_in_memory(
    lazy: polars::prelude::LazyFrame,
) -> polars::prelude::PolarsResult<polars::frame::DataFrame> {
    // `collect()`'s `Engine::Auto` picks `InMemory` whenever `opt_state.eager()` is set --
    // `_with_eager` is the only public way to set that flag (`QueryResult`/`Engine::InMemory`
    // aren't reachable through the `polars` umbrella crate's public API).
    lazy._with_eager(true).collect()
}

/// `df.filter(col("age") > 30)` -- the rows where `predicate` is true.
#[native]
fn filter<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    predicate: vm::PlExpr<'gc>,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::IntoLazy;
    let lazy = df.0.borrow().0.clone().lazy();
    collect_in_memory(lazy.filter(predicate.0.0.clone()))
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.select([col("name"), col("age")])` -- keep only the columns the
/// exprs produce, in that order.
#[native]
fn select<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    cols: Vec<vm::PlExpr<'gc>>,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::IntoLazy;
    let exprs: Vec<polars::prelude::Expr> = cols.into_iter().map(|e| e.0.0.clone()).collect();
    let lazy = df.0.borrow().0.clone().lazy();
    collect_in_memory(lazy.select(exprs))
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.sort(["last", "first"])` -- rows ordered by those columns, ascending.
#[native]
fn sort<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    by: Vec<String>,
) -> Raisable<vm::DataFrame<'gc>> {
    let opts = polars::prelude::SortMultipleOptions::new();
    df.0.borrow()
        .0
        .sort(by, opts)
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.select_names(["name", "age"])` -- `select` by bare column names, no `col()`
/// exprs needed (the tidy layer's name-driven `select`).
#[native]
fn select_names<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    names: Vec<String>,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::{IntoLazy, col};
    let exprs: Vec<polars::prelude::Expr> = names.iter().map(|n| col(n.as_str())).collect();
    let lazy = df.0.borrow().0.clone().lazy();
    collect_in_memory(lazy.select(exprs))
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.arrange(["laps", "elapsed"], [true, false])` -- multi-key sort with a
/// per-key direction; a single-element `desc` broadcasts to every key.
#[native]
fn arrange<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    by: Vec<String>,
    desc: Vec<bool>,
) -> Raisable<vm::DataFrame<'gc>> {
    if desc.len() != by.len() && desc.len() != 1 {
        return Raisable::Raised(format!(
            "arrange: expected {} or 1 direction flags, got {}",
            by.len(),
            desc.len()
        ));
    }
    let opts = polars::prelude::SortMultipleOptions::new().with_order_descending_multi(desc);
    df.0.borrow()
        .0
        .sort(by, opts)
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.mutate([col("price") * col("qty") | alias "gross"])` -- append or replace
/// columns without dropping the rest (polars `with_columns`, dplyr's `mutate`).
#[native]
fn mutate<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    exprs: Vec<vm::PlExpr<'gc>>,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::IntoLazy;
    let exprs: Vec<polars::prelude::Expr> = exprs.into_iter().map(|e| e.0.0.clone()).collect();
    let lazy = df.0.borrow().0.clone().lazy();
    collect_in_memory(lazy.with_columns(exprs))
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.distinct(["dept"])` -- first row per unique key combination; an empty
/// `by` dedups whole rows.
#[native]
fn distinct<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    by: Vec<String>,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::UniqueKeepStrategy;
    let subset = if by.is_empty() {
        None
    } else {
        Some(by.as_slice())
    };
    df.0.borrow()
        .0
        .unique_stable(subset, UniqueKeepStrategy::First, None)
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.drop_nulls(["age"])` -- drop rows with nulls in the named columns; an
/// empty `by` drops rows with a null anywhere.
#[native]
fn drop_nulls<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    by: Vec<String>,
) -> Raisable<vm::DataFrame<'gc>> {
    let subset = if by.is_empty() {
        None
    } else {
        Some(by.as_slice())
    };
    df.0.borrow()
        .0
        .drop_nulls(subset)
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.head(n)` -- the first `n` rows.
#[native]
fn head<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, n: i64) -> vm::DataFrame<'gc> {
    ctx.new_dataframe(df.0.borrow().0.head(Some(n.max(0) as usize)))
}

/// `df.tail(n)` -- the last `n` rows.
#[native]
fn tail<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, n: i64) -> vm::DataFrame<'gc> {
    ctx.new_dataframe(df.0.borrow().0.tail(Some(n.max(0) as usize)))
}

/// `df.take(n)` -- the first n rows, same as `head` under the name the
/// domain uses ("take the podium" reads better than "head the podium").
#[native]
fn take<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, n: i64) -> vm::DataFrame<'gc> {
    ctx.new_dataframe(df.0.borrow().0.head(Some(n.max(0) as usize)))
}

/// `df.slice(offset, len)` -- the `len` rows starting at `offset`.
#[native]
fn slice<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, offset: i64, len: i64) -> vm::DataFrame<'gc> {
    ctx.new_dataframe(df.0.borrow().0.slice(offset, len.max(0) as usize))
}

/// `df.rename("old", "new")` -- rename one column, non-destructively.
#[native]
fn rename<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    from: &str,
    to: &str,
) -> Raisable<vm::DataFrame<'gc>> {
    let mut out = df.0.borrow().0.clone();
    out.rename(from, to.into())
        .map(|d| ctx.new_dataframe(d.clone()))
        .into()
}

/// `df.col_names()` -- the column names, in order, as a mimas `[str]` (for
/// inspection and for driving table renderers/query UIs).
#[native]
fn col_names<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>) -> vm::Array<'gc> {
    let names: Vec<Val<'gc>> = {
        let d = df.0.borrow();
        // the weights read as `w`, as the display shows them
        d.0.get_column_names()
            .iter()
            .map(|n| {
                let n = if n.as_str() == crate::zset::W { crate::zset::USER_W } else { n.as_str() };
                Val::Str(ctx.intern(n))
            })
            .collect()
    };
    ctx.new_array(names)
}

/// `df.pull("name")` -- one column as a plain mimas array (ints, floats, bools
/// and strings come through natively; anything else raises).
#[native]
fn pull<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, name: &str) -> Raisable<vm::Array<'gc>> {
    let col = {
        let d = df.0.borrow();
        // `pull("w")` on a table with weights reads the weights, the column a
        // page names `w` (r[impl mimas.query.zset.pull-w])
        let name = if name == crate::zset::USER_W && d.0.column(name).is_err() {
            crate::zset::W
        } else {
            name
        };
        match d.0.column(name) {
            Ok(c) => c.clone(),
            Err(e) => return Raisable::Raised(format!("pull: {e}")),
        }
    };
    let s = col.as_materialized_series();
    let mut out = Vec::with_capacity(s.len());
    for v in s.iter() {
        match cell_val(ctx, v, "pull", name) {
            Ok(v) => out.push(v),
            Err(e) => return Raisable::Raised(e),
        }
    }
    Raisable::Ok(ctx.new_array(out))
}

/// AnyValue -> Val, the cell conversion `pull`/`row`/`rows` share. `what` names the
/// verb the user typed so error text points at the right call.
fn cell_val<'gc>(
    ctx: Ctx<'gc>,
    v: polars::prelude::AnyValue,
    what: &str,
    col: &str,
) -> Result<Val<'gc>, String> {
    use polars::prelude::AnyValue;
    Ok(match v {
        AnyValue::Null => Val::Null,
        AnyValue::Boolean(b) => Val::Bool(b),
        AnyValue::Int8(x) => Val::Int(x as i64),
        AnyValue::Int16(x) => Val::Int(x as i64),
        AnyValue::Int32(x) => Val::Int(x as i64),
        AnyValue::Int64(x) => Val::Int(x),
        AnyValue::UInt8(x) => Val::Int(x as i64),
        AnyValue::UInt16(x) => Val::Int(x as i64),
        AnyValue::UInt32(x) => Val::Int(x as i64),
        AnyValue::UInt64(x) => match i64::try_from(x) {
            Ok(x) => Val::Int(x),
            Err(_) => return Err(format!("{what}: {x} overflows int")),
        },
        AnyValue::Float32(x) => Val::Float(x as f64),
        AnyValue::Float64(x) => Val::Float(x),
        AnyValue::String(x) => Val::Str(ctx.intern(x)),
        AnyValue::StringOwned(x) => Val::Str(ctx.intern(x.as_str())),
        // a datetime is its epoch instant in milliseconds -- mimas has no
        // temporal Val, and ms int is what `epoch_ms`/`to_datetime(_, "ms")`
        // round-trip through
        AnyValue::Datetime(x, tu, _) | AnyValue::DatetimeOwned(x, tu, _) => {
            Val::Int(epoch_ms(x, tu))
        }
        AnyValue::Date(_) | AnyValue::Time(_) => Val::Str(ctx.intern(&v.to_string())),
        AnyValue::Duration(x, tu) => Val::Float(epoch_ms(x, tu) as f64 / 1000.0),
        AnyValue::List(s) | AnyValue::Array(s, _) => {
            let mut vals = Vec::with_capacity(s.len());
            for cell in s.iter() {
                vals.push(cell_val(ctx, cell, what, col)?);
            }
            ctx.array_val(vals)
        }
        other => {
            return Err(format!(
                "{what}: column {col:?} has an unsupported dtype ({other:?})"
            ));
        }
    })
}

/// an instant/duration stored in `tu` units, as plain milliseconds
fn epoch_ms(x: i64, tu: polars::prelude::TimeUnit) -> i64 {
    use polars::prelude::TimeUnit;
    match tu {
        TimeUnit::Nanoseconds => x / 1_000_000,
        TimeUnit::Microseconds => x / 1_000,
        TimeUnit::Milliseconds => x,
    }
}

/// The struct_id whose declared fields are exactly `cols` (order-free), i.e. the
/// record shape a row of this frame becomes. `field_names`/`struct_names` are
/// indexed by `struct_id` and filled at `load_program` from every adt the program
/// compiled -- including enum-variant layouts, whose fields match too.
fn record_struct(ctx: Ctx, cols: &[String], what: &str) -> Result<u32, String> {
    let field_names = ctx.state().field_names.borrow();
    let mut want: Vec<&str> = cols.iter().map(String::as_str).collect();
    want.sort_unstable();
    let mut found = vec![];
    for (id, fields) in field_names.iter().enumerate() {
        let mut have: Vec<&str> = fields.iter().map(String::as_str).collect();
        have.sort_unstable();
        if have == want {
            found.push(id as u32);
        }
    }
    match found.as_slice() {
        [id] => Ok(*id),
        [] => Err(format!(
            "{what}: no declared struct has fields [{}] -- declare one for the row shape first",
            cols.join(", ")
        )),
        ids => {
            let names = ctx.state().struct_names.borrow();
            let list: Vec<String> = ids
                .iter()
                .map(|&i| {
                    names
                        .get(i as usize)
                        .cloned()
                        .unwrap_or_else(|| format!("#{i}"))
                })
                .collect();
            Err(format!(
                "{what}: columns [{}] match more than one declared struct ({})",
                cols.join(", "),
                list.join(", ")
            ))
        }
    }
}

/// The struct a frame's rows record into, plus one materialized column per field in
/// the struct's declared order, so a row fills its fields by name.
fn record_cols(
    ctx: Ctx,
    df: &polars::frame::DataFrame,
    what: &str,
) -> Result<(u32, Vec<(String, polars::prelude::Series)>), String> {
    let cols: Vec<String> = df
        .get_column_names()
        .iter()
        .map(|n| n.as_str().to_string())
        .collect();
    let sid = record_struct(ctx, &cols, what)?;
    let fields = ctx.state().field_names.borrow()[sid as usize].clone();
    let mut out = Vec::with_capacity(fields.len());
    for name in fields {
        let series = df
            .column(&name)
            .map_err(|e| format!("{what}: {e}"))?
            .as_materialized_series()
            .clone();
        out.push((name, series));
    }
    Ok((sid, out))
}

/// Row `i` of a frame as an instance of `struct_id`, fields filled from `cols`.
fn record_at<'gc>(
    ctx: Ctx<'gc>,
    struct_id: u32,
    cols: &[(String, polars::prelude::Series)],
    i: usize,
    what: &str,
) -> Result<Val<'gc>, String> {
    let mut vals = Vec::with_capacity(cols.len());
    for (name, col) in cols {
        let v = col.get(i).map_err(|e| format!("{what}: {e}"))?;
        vals.push(cell_val(ctx, v, what, name)?);
    }
    Ok(Val::Instance(
        ctx.new_instance(struct_id, vm::Fields::new(vals)),
    ))
}

/// `df.row(2)` -- row `i` as a record: an instance of the declared struct whose
/// fields are exactly this frame's columns, filled by name. Missing cells come
/// through as `null`. Raises when no declared struct matches the columns (or when
/// several do), and on an out-of-bounds index.
#[native]
fn row<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, i: i64) -> Raisable<vm::anon::Anon<'gc, 0>> {
    let d = df.0.borrow();
    (|| {
        let (sid, cols) = record_cols(ctx, &d.0, "row")?;
        let n = d.0.height();
        if i < 0 || i as usize >= n {
            return Err(format!("row: index {i} out of bounds ({n} rows)"));
        }
        record_at(ctx, sid, &cols, i as usize, "row")
    })()
    .map(vm::anon::Anon)
    .into()
}

/// `df.rows()` -- every row as a record, resolved the same way as [`row`].
#[native]
fn rows<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>) -> Raisable<vm::anon::ArrayOf<'gc, 0>> {
    let d = df.0.borrow();
    (|| {
        let (sid, cols) = record_cols(ctx, &d.0, "rows")?;
        let mut out = Vec::with_capacity(d.0.height());
        for i in 0..d.0.height() {
            out.push(record_at(ctx, sid, &cols, i, "rows")?);
        }
        Ok::<_, String>(ctx.new_array(out))
    })()
    .map(vm::anon::ArrayOf)
    .into()
}

/// `df.pull_as("kwh", "kWh")` -- a numeric column read as quantities in `unit`. The table holds
/// bare numbers; this says what they measure. Each value is scaled into base units, exactly as
/// `25kW` would be, so the result is a `[float]` the dimension checker sees as a list of
/// quantities (and it checks nothing else about the column). Ints come through as floats.
#[native]
fn pull_as<'gc>(
    _ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    name: &str,
    unit: &str,
) -> Raisable<Vec<f64>> {
    use polars::prelude::AnyValue;
    let Some((_, scale)) = shared::units::parse(unit) else {
        return Raisable::Raised(format!("pull_as: `{unit}` isn't a unit"));
    };
    let col = {
        let d = df.0.borrow();
        match d.0.column(name) {
            Ok(c) => c.clone(),
            Err(e) => return Raisable::Raised(format!("pull_as: {e}")),
        }
    };
    let s = col.as_materialized_series();
    let mut out = Vec::with_capacity(s.len());
    for v in s.iter() {
        let x = match v {
            AnyValue::Int8(x) => x as f64,
            AnyValue::Int16(x) => x as f64,
            AnyValue::Int32(x) => x as f64,
            AnyValue::Int64(x) => x as f64,
            AnyValue::UInt8(x) => x as f64,
            AnyValue::UInt16(x) => x as f64,
            AnyValue::UInt32(x) => x as f64,
            AnyValue::UInt64(x) => x as f64,
            AnyValue::Float32(x) => x as f64,
            AnyValue::Float64(x) => x,
            other => {
                return Raisable::Raised(format!(
                    "pull_as: column {name:?} isn't numeric ({other:?})"
                ));
            }
        };
        out.push(x * scale);
    }
    Raisable::Ok(out)
}

/// `df.schema("zone:int pay:int fare:float kwh:kWh")` -- declare the column types you
/// expect. Unknown columns and cells that can't convert raise; entries that already match
/// are free. A unit (`kwh:kWh`) means "floats in that dimension" -- the runtime checks
/// numeric, and the checker tracks the unit for you from then on. More than validation:
/// the solver reads the same spec, so `df.pull("fare")` after this is a plain `[float]`
/// with no annotation.
#[native]
fn schema<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, spec: &str) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::{DataType, IntoLazy, col};
    let entries = match shared::schema::parse_schema(spec) {
        Ok(entries) => entries,
        Err(e) => return Raisable::Raised(format!("schema: {e}")),
    };
    let frame = df.0.borrow().0.clone();
    let mut casts = vec![];
    for (name, ty) in &entries {
        let want = match ty {
            shared::schema::SchemaTy::Int => DataType::Int64,
            shared::schema::SchemaTy::Float | shared::schema::SchemaTy::Unit(_) => {
                DataType::Float64
            }
            shared::schema::SchemaTy::Str => DataType::String,
            shared::schema::SchemaTy::Bool => DataType::Boolean,
        };
        match frame.column(name) {
            Ok(existing) if existing.dtype() == &want => {}
            Ok(_) => casts.push(col(name).cast(want)),
            Err(_) => {
                let have = frame
                    .get_column_names()
                    .iter()
                    .map(|n| n.as_str())
                    .collect::<Vec<_>>()
                    .join(", ");
                return Raisable::Raised(format!(
                    "schema: no column {name:?} (this dataframe's columns: {have})"
                ));
            }
        }
    }
    if casts.is_empty() {
        return Raisable::Ok(df);
    }
    collect_in_memory(frame.lazy().with_columns(casts))
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.group_by(["dept"]).agg([col("age").mean().alias("avg_age")])`. `group_by` alone can't
/// fail -- like `col()`, it just builds a plan -- `agg` is what actually runs it.
#[native]
fn group_by<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, by: Vec<String>) -> vm::GroupBy<'gc> {
    use polars::prelude::{IntoLazy, col};
    let by: Vec<polars::prelude::Expr> = by.iter().map(|n| col(n.as_str())).collect();
    let lazy = df.0.borrow().0.clone().lazy();
    ctx.new_group_by(lazy.group_by(by))
}

/// `gb.agg([col("x").sum().alias("total")])` -- collapse each group to one
/// row, one expr per output column.
#[native]
fn agg<'gc>(
    ctx: Ctx<'gc>,
    gb: vm::GroupBy<'gc>,
    aggs: Vec<vm::PlExpr<'gc>>,
) -> Raisable<vm::DataFrame<'gc>> {
    let exprs: Vec<polars::prelude::Expr> = aggs.into_iter().map(|e| e.0.0.clone()).collect();
    collect_in_memory(gb.0.0.clone().agg(exprs))
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.join(other, ["id"], "inner")` -- the join key(s) must share a name on both sides (the
/// common case); for differently-named keys, `select`/`alias` one side to match first.
#[native]
fn join<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    other: vm::DataFrame<'gc>,
    on: Vec<String>,
    how: &str,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::{IntoLazy, JoinArgs, JoinType, col};
    let join_type = match how {
        "inner" => JoinType::Inner,
        "left" => JoinType::Left,
        "right" => JoinType::Right,
        "full" | "outer" => JoinType::Full,
        other => {
            return Raisable::Raised(format!(
                "join: unknown join type {other:?} (expected \"inner\", \"left\", \"right\", or \"full\")"
            ));
        }
    };
    let on: Vec<polars::prelude::Expr> = on.iter().map(|n| col(n.as_str())).collect();
    let left = df.0.borrow().0.clone().lazy();
    let right = other.0.borrow().0.clone().lazy();
    let joined = match left.join(right, on.clone(), on, JoinArgs::new(join_type)) {
        Ok(lf) => lf,
        Err(e) => return Raisable::Raised(e.to_string()),
    };
    collect_in_memory(joined)
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `df.pivot(["quarter"], ["region"], ["revenue"], "sum")` -- wide-format table: one row per
/// distinct `index` combination, one column per distinct `on` value, cells filled by aggregating
/// matching `values` with `agg` ("sum"/"mean"/"median"/"min"/"max"/"count"/"n_unique"). `agg`
/// takes a function name rather than a `PlExpr` (unlike `group_by`'s `agg`) because pivot's
/// aggregate expression isn't allowed to reference a column by name at all -- it runs against an
/// anonymous per-group "element" placeholder polars builds internally (`values` already says
/// which column). `on`'s distinct values must be known up front to name the output columns
/// (pivot's own requirement, same as Python polars' `DataFrame.pivot`), so this computes them
/// eagerly (`select(on).unique()`) before building the pivot itself.
#[native]
fn pivot<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    on: Vec<String>,
    index: Vec<String>,
    values: Vec<String>,
    agg: &str,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::{
        frame::PivotColumnNaming,
        prelude::{IntoLazy, UniqueKeepStrategy, cols, element},
    };
    let agg_expr = match agg {
        "sum" => element().sum(),
        "mean" => element().mean(),
        "median" => element().median(),
        "min" => element().min(),
        "max" => element().max(),
        "count" => element().count(),
        "n_unique" => element().n_unique(),
        other => {
            return Raisable::Raised(format!(
                "pivot: unknown aggregate function {other:?} (expected \"sum\", \"mean\", \"median\", \"min\", \"max\", \"count\", or \"n_unique\")"
            ));
        }
    };
    let on_selector = cols(on);
    let base = df.0.borrow().0.clone();
    // `unique` (unlike `unique_stable`) doesn't maintain row order, which would make the pivot's
    // output *column* order nondeterministic between runs -- `on_columns`' row order is what
    // decides it.
    let on_columns = match collect_in_memory(
        base.clone()
            .lazy()
            .select([on_selector.clone().into()])
            .unique_stable(None, UniqueKeepStrategy::First),
    ) {
        Ok(d) => std::sync::Arc::new(d),
        Err(e) => return Raisable::Raised(e.to_string()),
    };
    let pivoted = base.lazy().pivot(
        on_selector,
        on_columns,
        cols(index),
        cols(values),
        agg_expr,
        false,
        "_".into(),
        PivotColumnNaming::default(),
    );
    collect_in_memory(pivoted)
        .map(|d| ctx.new_dataframe(d))
        .into()
}

macro_rules! pl_expr_reducer {
    ($($name:ident : $doc:literal),+ $(,)?) => {$(
        #[doc = $doc]
        #[native]
        fn $name<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
            ctx.new_plexpr(e.0.0.clone().$name())
        }
    )+};
}
pl_expr_reducer! {
    sum: "`col(\"x\").sum()` -- the cells added up: one row per group inside `agg`, a single roll-up in `select`/`mutate`.",
    mean: "`col(\"x\").mean()` -- the arithmetic mean of the cells.",
    median: "`col(\"x\").median()` -- the middle cell value (average of the two middle values for an even count).",
    min: "`col(\"x\").min()` -- the smallest cell value.",
    max: "`col(\"x\").max()` -- the largest cell value.",
    count: "`col(\"x\").count()` -- how many cells hold a value (nulls don't count -- `n()` counts rows).",
    n_unique: "`col(\"x\").n_unique()` -- how many distinct values the column holds.",
    first: "`col(\"x\").first()` -- the first cell in row order (sort first when order matters).",
    last: "`col(\"x\").last()` -- the last cell in row order.",
}

/// `col("x").sum().alias("total")` -- name an expr's output column.
#[native]
fn alias<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, name: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().alias(name))
}

/// `col("t").shift(1)` -- the value `n` rows above (a lag); negative `n`
/// reaches the rows below (a lead). The shifted-in cells are null.
/// Sort first: "the row above" is only meaningful in row order.
#[native]
fn shift<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, n: i64) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().shift(polars::prelude::lit(n)))
}

/// `col("t").diff(1)` -- each cell minus the cell `n` rows above; the
/// first `n` cells are null (polars' `NullBehavior::Ignore`).
#[native]
fn diff<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, n: i64) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().diff(
        polars::prelude::lit(n),
        polars::series::ops::NullBehavior::Ignore,
    ))
}

fn struct_id_and_fields<'gc>(v: Val<'gc>) -> Option<(u32, Vec<Val<'gc>>)> {
    match v {
        Val::Instance(i) => {
            let b = i.0.borrow();
            Some((b.struct_id, b.fields.as_slice().to_vec()))
        }
        Val::InlineStruct(s) => Some((s.struct_id(), s.to_vals())),
        _ => None,
    }
}

/// An array of same-shaped struct instances -> a `DataFrame` whose columns are named after the
/// struct's declared fields, in declaration order. Column dtype is inferred per-field from the
/// first row's value (int/float/bool/str only -- nested structs/arrays/dicts aren't flattened).
#[native]
fn to_dataframe<'gc>(ctx: Ctx<'gc>, rows: Vec<Val<'gc>>) -> Raisable<vm::DataFrame<'gc>> {
    let Some((struct_id, _)) = rows.first().copied().and_then(struct_id_and_fields) else {
        return Raisable::Raised(
            "to_dataframe: expected a non-empty array of struct instances".into(),
        );
    };
    let field_names = {
        let all = ctx.state().field_names.borrow();
        match all.get(struct_id as usize) {
            Some(names) => names.clone(),
            None => {
                return Raisable::Raised("to_dataframe: no declared fields for this struct".into());
            }
        }
    };

    let mut columns: Vec<Vec<Val<'gc>>> = vec![Vec::with_capacity(rows.len()); field_names.len()];
    for &row in &rows {
        let Some((row_sid, row_fields)) = struct_id_and_fields(row) else {
            return Raisable::Raised(
                "to_dataframe: every element must be a struct instance".into(),
            );
        };
        if row_sid != struct_id {
            return Raisable::Raised(
                "to_dataframe: every element must be the same struct type".into(),
            );
        }
        for (slot, v) in row_fields.into_iter().enumerate() {
            columns[slot].push(v);
        }
    }

    let mut pl_columns = Vec::with_capacity(field_names.len());
    for (name, vals) in field_names.iter().zip(columns) {
        match column_from_vals(name, &vals) {
            Ok(c) => pl_columns.push(c),
            Err(e) => return Raisable::Raised(e),
        }
    }
    polars::frame::DataFrame::new_infer_height(pl_columns)
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// Parses an in-memory CSV string (header row required) into a `DataFrame`, inferring each
/// column's dtype from its values the same way polars' own file-based CSV reader does.
#[native]
fn from_csv<'gc>(ctx: Ctx<'gc>, csv: &str) -> Raisable<vm::DataFrame<'gc>> {
    use polars_io::prelude::{CsvReadOptions, SerReader};
    CsvReadOptions::default()
        .with_has_header(true)
        .into_reader_with_file_handle(std::io::Cursor::new(csv.as_bytes()))
        .finish()
        .map(|d| ctx.new_dataframe(d))
        .into()
}

/// `from_json(text)` / `from_json(text, "games")` -- a JSON document into a `DataFrame`.
/// The rows are an array of objects: a top-level array, or `key`'s array when the
/// document is an envelope like `{"total": 43, "games": […]}` (when exactly one field
/// holds an array it's picked automatically; several arrays need `key`). Each field
/// becomes a column typed by its values -- ints, floats, bools, strs, `null` cells.
/// A field whose values are scalar arrays flattens into `field_0`, `field_1`, …
/// (`"s": [900, 800]` -> `s_0`, `s_1`); deeper arrays become list columns
/// (`"moves": [[…], …]` -> a list you can `list_len`/`explode`), and mixed or
/// object values come through as their JSON text.
#[native]
fn from_json<'gc>(ctx: Ctx<'gc>, text: &str, key: Option<String>) -> Raisable<vm::DataFrame<'gc>> {
    (|| {
        let doc: serde_json::Value =
            serde_json::from_str(text).map_err(|e| format!("from_json: {e}"))?;
        let rows = json_rows(&doc, key.as_deref())?;
        let df = json_columns(rows)?;
        Ok::<_, String>(ctx.new_dataframe(df))
    })()
    .into()
}

/// the array-of-objects `from_json` reads rows from
fn json_rows<'a>(
    doc: &'a serde_json::Value,
    key: Option<&str>,
) -> Result<&'a Vec<serde_json::Value>, String> {
    use serde_json::Value;
    let rows = match (doc, key) {
        (Value::Array(rows), None) => rows,
        (Value::Object(map), Some(k)) => match map.get(k) {
            Some(Value::Array(rows)) => rows,
            Some(_) => return Err(format!("from_json: `{k}` isn't an array")),
            None => {
                return Err(format!("from_json: no field `{k}` in the document"));
            }
        },
        (Value::Object(map), None) => {
            let arrays: Vec<&String> = map
                .iter()
                .filter(|(_, v)| matches!(v, Value::Array(_)))
                .map(|(k, _)| k)
                .collect();
            match arrays.as_slice() {
                [k] => match map.get(k.as_str()) {
                    Some(Value::Array(rows)) => rows,
                    _ => unreachable!(),
                },
                [] => return Err("from_json: the document has no array of rows".into()),
                keys => {
                    return Err(format!(
                        "from_json: the document has several arrays ({}); pass one by name",
                        keys.iter()
                            .map(|k| format!("`{k}`"))
                            .collect::<Vec<_>>()
                            .join(", ")
                    ));
                }
            }
        }
        (Value::Array(_), Some(_)) => {
            return Err("from_json: the document is already an array; drop the key".into());
        }
        _ => return Err("from_json: expected an array of objects or an object holding one".into()),
    };
    if let Some(bad) = rows.iter().position(|r| !r.is_object()) {
        return Err(format!("from_json: row {bad} isn't an object"));
    }
    Ok(rows)
}

/// field name -> one column, following the rules `from_json`'s doc describes
fn json_columns(rows: &[serde_json::Value]) -> Result<polars::frame::DataFrame, String> {
    use polars::prelude::Column;
    use serde_json::Value;
    // field names in first-seen order
    let mut names: Vec<&str> = vec![];
    for row in rows {
        for k in row.as_object().expect("checked").keys() {
            if !names.contains(&k.as_str()) {
                names.push(k.as_str());
            }
        }
    }
    let mut cols: Vec<Column> = vec![];
    for name in names {
        let cells: Vec<Option<&Value>> = rows
            .iter()
            .map(|r| r.as_object().unwrap().get(name))
            .collect();
        json_field(&mut cols, name, &cells)?;
    }
    polars::frame::DataFrame::new_infer_height(cols).map_err(|e| format!("from_json: {e}"))
}

/// classify one JSON cell for dtype inference
#[derive(Clone, Copy, PartialEq)]
enum JKind {
    Int,
    Float,
    Bool,
    Str,
    ArrScalar, // an array whose elements are all scalars
    ArrDeep,   // an array holding arrays/objects
    Obj,
}

fn jkind(v: &serde_json::Value) -> Option<JKind> {
    use serde_json::Value;
    Some(match v {
        Value::Null => return None,
        Value::Bool(_) => JKind::Bool,
        Value::Number(n) => {
            if n.is_i64() || n.is_u64() {
                JKind::Int
            } else {
                JKind::Float
            }
        }
        Value::String(_) => JKind::Str,
        Value::Array(items) => {
            if items
                .iter()
                .all(|i| !matches!(i, Value::Array(_) | Value::Object(_)))
            {
                JKind::ArrScalar
            } else {
                JKind::ArrDeep
            }
        }
        Value::Object(_) => JKind::Obj,
    })
}

/// merge the cell kinds of one field into the dtype decision `from_json` documents:
/// like kinds stay, int+float widens to float, anything else renders as text.
fn merge_kinds(kinds: impl Iterator<Item = JKind>) -> Option<JKind> {
    kinds.fold(None, |acc, k| match (acc, k) {
        (None, k) => Some(k),
        (Some(JKind::Int), JKind::Float) | (Some(JKind::Float), JKind::Int) => Some(JKind::Float),
        (Some(JKind::ArrScalar), JKind::ArrDeep)
        | (Some(JKind::ArrDeep), JKind::ArrScalar)
        | (Some(JKind::ArrDeep), JKind::ArrDeep) => Some(JKind::ArrDeep),
        (Some(a), b) if a == b => acc.or(Some(a)),
        (Some(_), _) => Some(JKind::Str), // mixed scalars render as text
    })
}

fn json_field<'a>(
    cols: &mut Vec<polars::prelude::Column>,
    name: &'a str,
    cells: &[Option<&'a serde_json::Value>],
) -> Result<(), String> {
    use polars::prelude::Column;
    use serde_json::Value;
    let merged = merge_kinds(cells.iter().flatten().filter_map(|v| jkind(v)));
    let name_pl: polars::prelude::PlSmallStr = name.into();
    let col = match merged {
        // every cell null (or the field never appears) -- an all-null str column
        None => Column::new(name_pl, vec![Option::<&str>::None; cells.len()]),
        Some(JKind::Int) => {
            let v: Vec<Option<i64>> = cells.iter().map(|c| c.and_then(|v| v.as_i64())).collect();
            Column::new(name_pl, v)
        }
        Some(JKind::Float) => {
            let v: Vec<Option<f64>> = cells.iter().map(|c| c.and_then(|v| v.as_f64())).collect();
            Column::new(name_pl, v)
        }
        Some(JKind::Bool) => {
            let v: Vec<Option<bool>> = cells.iter().map(|c| c.and_then(|v| v.as_bool())).collect();
            Column::new(name_pl, v)
        }
        // strings, objects and mixed values all land here -- objects keep
        // their JSON text so nothing is dropped
        Some(JKind::Str) | Some(JKind::Obj) => {
            let v: Vec<Option<String>> = cells
                .iter()
                .map(|c| {
                    c.map(|v| match v {
                        Value::String(s) => s.clone(),
                        other => other.to_string(),
                    })
                })
                .collect();
            Column::new(name_pl, v)
        }
        Some(JKind::ArrScalar) => {
            // `[blue, red]` -> `p_0`, `p_1`; a short array leaves nulls
            let width = cells
                .iter()
                .flatten()
                .filter_map(|v| v.as_array())
                .map(|a| a.len())
                .max()
                .unwrap_or(0);
            if width == 0 {
                cols.push(Column::new(
                    name_pl.clone(),
                    vec![Option::<&str>::None; cells.len()],
                ));
                return Ok(());
            }
            for i in 0..width {
                let inner: Vec<Option<&Value>> = cells
                    .iter()
                    .map(|c| {
                        c.and_then(|v| v.as_array())
                            .and_then(|a| a.get(i))
                            .filter(|v| !v.is_null())
                    })
                    .collect();
                json_field(cols, &format!("{name}_{i}"), &inner)?;
            }
            return Ok(());
        }
        Some(JKind::ArrDeep) => {
            // `[[seat, fx, fy, tx, ty, ms], …]` -> a nested list column; each
            // row's array becomes the element series of a `List(…)` cell. The
            // builder asserts one element dtype: empty arrays come back
            // Null-dtype and get retyped to the column's, and a genuinely
            // heterogeneous run stringifies every cell to its JSON text.
            use polars::prelude::{DataType, NamedFrom, Series};
            let mut items: Vec<Option<Series>> = cells
                .iter()
                .map(|c| {
                    c.and_then(|v| v.as_array())
                        .map(|inner| json_elem_series(inner))
                })
                .collect();
            if let Some(dt) = items
                .iter()
                .flatten()
                .map(|s| s.dtype().clone())
                .find(|d| *d != DataType::Null)
            {
                let mut uniform = true;
                for e in items.iter_mut().flatten() {
                    if *e.dtype() == DataType::Null {
                        *e = Series::new_empty("".into(), &dt);
                    } else if *e.dtype() != dt {
                        uniform = false;
                    }
                }
                if !uniform {
                    items = cells
                        .iter()
                        .map(|c| {
                            c.and_then(|v| v.as_array()).map(|inner| {
                                Series::new(
                                    "".into(),
                                    vec![Value::Array(inner.clone()).to_string()],
                                )
                            })
                        })
                        .collect();
                }
            }
            Column::new(name_pl, items)
        }
    };
    cols.push(col);
    Ok(())
}

/// one row's nested array -> the `Series` its `List` cell is made of. All-array
/// elements recurse one level deeper (the element series of the inner `List`);
/// scalar elements collect typed; anything else renders JSON text. A mixed run
/// of element dtypes is stringified element-wise so the `List` builder always
/// sees one dtype.
fn json_elem_series(items: &[serde_json::Value]) -> polars::prelude::Series {
    use polars::prelude::{NamedFrom, Series};
    use serde_json::Value;
    let name: polars::prelude::PlSmallStr = "".into();
    if items.iter().any(|v| matches!(v, Value::Array(_)))
        && items
            .iter()
            .all(|v| matches!(v, Value::Array(_) | Value::Null))
    {
        let elems: Vec<Option<Series>> = items
            .iter()
            .map(|v| v.as_array().map(|a| json_scalar_series(a.as_slice())))
            .collect();
        // polars' list builder asserts one element dtype -- a mixed run
        // (say one float element in an int run) stringifies everything
        let dt = elems.iter().flatten().next().map(|s| s.dtype().clone());
        if let Some(dt) = dt {
            let uniform = elems.iter().flatten().all(|s| *s.dtype() == dt);
            if uniform {
                return Series::new(name, elems);
            }
            return Series::new(
                name,
                elems
                    .into_iter()
                    .map(|e| e.and_then(|s| s.cast(&polars::prelude::DataType::String).ok()))
                    .collect::<Vec<_>>(),
            );
        }
        return Series::new_empty(name, &polars::prelude::DataType::Null);
    }
    json_scalar_series(items)
}

/// a flat run of JSON values (one nested array's elements) as a typed `Series`:
/// ints/floats/bools/strs keep their kind, mixed kinds and objects render text.
fn json_scalar_series(items: &[serde_json::Value]) -> polars::prelude::Series {
    use polars::prelude::{NamedFrom, Series};
    use serde_json::Value;
    let name: polars::prelude::PlSmallStr = "".into();
    let merged = merge_kinds(items.iter().filter_map(jkind));
    match merged {
        Some(JKind::Int) => Series::new(name, items.iter().map(|v| v.as_i64()).collect::<Vec<_>>()),
        Some(JKind::Float) => {
            Series::new(name, items.iter().map(|v| v.as_f64()).collect::<Vec<_>>())
        }
        Some(JKind::Bool) => {
            Series::new(name, items.iter().map(|v| v.as_bool()).collect::<Vec<_>>())
        }
        _ => Series::new(
            name,
            items
                .iter()
                .map(|v| match v {
                    Value::Null => None,
                    Value::String(s) => Some(s.clone()),
                    other => Some(other.to_string()),
                })
                .collect::<Vec<Option<String>>>(),
        ),
    }
}

fn column_from_vals(name: &str, vals: &[Val<'_>]) -> Result<polars::prelude::Column, String> {
    use polars::prelude::Column;
    let name: polars::prelude::PlSmallStr = name.into();
    let mismatch = || format!("to_dataframe: column {name:?} has a mix of incompatible types");
    match vals.first() {
        None => Err(format!("to_dataframe: column {name:?} has no rows")),
        Some(Val::Int(_)) => {
            let v: Vec<i64> = vals
                .iter()
                .map(|v| v.as_int().ok_or_else(mismatch))
                .collect::<Result<_, _>>()?;
            Ok(Column::new(name, v))
        }
        Some(Val::Float(_)) => {
            let v: Vec<f64> = vals
                .iter()
                .map(|v| v.as_float().ok_or_else(mismatch))
                .collect::<Result<_, _>>()?;
            Ok(Column::new(name, v))
        }
        Some(Val::Bool(_)) => {
            let v: Vec<bool> = vals
                .iter()
                .map(|v| v.as_bool().ok_or_else(mismatch))
                .collect::<Result<_, _>>()?;
            Ok(Column::new(name, v))
        }
        Some(Val::Str(_)) => {
            let v: Vec<String> = vals
                .iter()
                .map(|v| {
                    v.as_str()
                        .map(|s| s.as_str().to_string())
                        .ok_or_else(mismatch)
                })
                .collect::<Result<_, _>>()?;
            Ok(Column::new(name, v))
        }
        Some(other) => Err(format!(
            "to_dataframe: column {name:?} has an unsupported field type: {other:?}"
        )),
    }
}

/// `lit(3)` / `lit("x")` -- a constant as an expression, for the places a scalar isn't
/// auto-promoted (`when(..).then` arms, `fill_null`).
#[native]
fn lit<'gc>(ctx: Ctx<'gc>, v: Val<'gc>) -> Result<vm::PlExpr<'gc>, vm::RtErr> {
    use polars::prelude::lit;
    let e = match v {
        Val::Int(i) => lit(i),
        Val::Float(f) => lit(f),
        Val::Bool(b) => lit(b),
        Val::Str(s) => lit(s.as_str()),
        _ => {
            return Err(vm::RtErr::Custom(
                "lit: expected an int, float, bool or str".into(),
            ));
        }
    };
    Ok(ctx.new_plexpr(e))
}

/// `when(cond, then, otherwise)` -- polars' conditional column: `then` where `cond` holds,
/// `otherwise` elsewhere (dplyr's `if_else`). Arms are expressions; wrap constants in `lit`.
#[native]
fn when<'gc>(
    ctx: Ctx<'gc>,
    cond: vm::PlExpr<'gc>,
    then: vm::PlExpr<'gc>,
    otherwise: vm::PlExpr<'gc>,
) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(
        polars::prelude::when(cond.0.0.clone())
            .then(then.0.0.clone())
            .otherwise(otherwise.0.0.clone()),
    )
}

/// `col("x").is_null()` -- an expr that is true where the cell is missing.
#[native]
fn is_null<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().is_null())
}

/// `col("x").is_not_null()` -- an expr that is true where the cell holds a value.
#[native]
fn is_not_null<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().is_not_null())
}

/// `col("discount").fill_null(lit("none"))` -- replace missing cells.
#[native]
fn fill_null<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, with: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().fill_null(with.0.0.clone()))
}

/// `df.unpivot(["region"], ["q1", "q2"])` -- wide to tall: the `index` columns stay, every `on`
/// column becomes rows of `variable` (its name) and `value` (its cell). The inverse of `pivot`.
#[native]
fn unpivot<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    index: Vec<String>,
    on: Vec<String>,
) -> Raisable<vm::DataFrame<'gc>> {
    use polars::prelude::{IntoLazy, UnpivotArgsDSL, cols};
    let args = UnpivotArgsDSL {
        on: Some(cols(on)),
        index: cols(index),
        variable_name: Some("variable".into()),
        value_name: Some("value".into()),
    };
    let lf = df.0.borrow().0.clone().lazy().unpivot(args);
    collect_in_memory(lf).map(|d| ctx.new_dataframe(d)).into()
}

// text operations on a string column, as expressions (`col("email").str_ends_with(".org")`)
/// `col("name").str_to_upper()` -- uppercase each string cell.
#[native]
fn str_to_upper<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().str().to_uppercase())
}

/// `col("name").str_to_lower()` -- lowercase each string cell.
#[native]
fn str_to_lower<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().str().to_lowercase())
}

/// does the cell contain this literal text (not a pattern)?
#[native]
fn str_contains<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, text: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(
        e.0.0
            .clone()
            .str()
            .contains_literal(polars::prelude::lit(text)),
    )
}

/// `col("path").str_starts_with("/tmp")` -- cells beginning with `text`.
#[native]
fn str_starts_with<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, text: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().str().starts_with(polars::prelude::lit(text)))
}

/// `col("file").str_ends_with(".png")` -- cells ending with `text`.
#[native]
fn str_ends_with<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, text: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().str().ends_with(polars::prelude::lit(text)))
}

/// number of characters in each cell
#[native]
fn str_len<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().str().len_chars())
}

/// `col("numtix").cast("int")` -- convert a column's type: "int", "float", "str" or "bool".
/// A cell that can't convert becomes null (strict conversion is a later refinement).
#[native]
fn cast<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, to: &str) -> Result<vm::PlExpr<'gc>, vm::RtErr> {
    use polars::prelude::DataType;
    let dt = match to {
        "int" => DataType::Int64,
        "float" => DataType::Float64,
        "str" => DataType::String,
        "bool" => DataType::Boolean,
        other => {
            return Err(vm::RtErr::Custom(format!(
                "cast: unknown type {other:?} (expected \"int\", \"float\", \"str\" or \"bool\")"
            )));
        }
    };
    Ok(ctx.new_plexpr(e.0.0.clone().cast(dt)))
}

/// `col("discount").is_in(["birthday", "student"])` -- is the cell one of these values?
#[native]
fn is_in<'gc>(
    ctx: Ctx<'gc>,
    e: vm::PlExpr<'gc>,
    values: Vec<Val<'gc>>,
) -> Result<vm::PlExpr<'gc>, vm::RtErr> {
    use polars::prelude::lit;
    let mut out = lit(false);
    for v in values {
        let one = match v {
            Val::Int(i) => lit(i),
            Val::Float(f) => lit(f),
            Val::Bool(b) => lit(b),
            Val::Str(s) => lit(s.as_str()),
            _ => {
                return Err(vm::RtErr::Custom(
                    "is_in: expected ints, floats, bools or strs".into(),
                ));
            }
        };
        out = out.or(e.0.0.clone().eq(one));
    }
    Ok(ctx.new_plexpr(out))
}

// ---- temporal & nested expressions -----------------------------------------------
// `to_datetime` + the `dt_*` methods are the fluent mirror of the `query { }` column
// functions of the same name (`__q_apply` below); `list_*`/`explode` unpack the list
// columns `from_json` builds out of nested JSON arrays.

/// a `to_datetime`/unit argument -> the `TimeUnit` polars stores ("s" scales to ms)
fn parse_time_unit(u: &str) -> Result<(polars::prelude::TimeUnit, i64), vm::RtErr> {
    use polars::prelude::TimeUnit;
    Ok(match u {
        "s" | "sec" | "secs" | "seconds" => (TimeUnit::Milliseconds, 1000),
        "ms" | "millis" | "milliseconds" => (TimeUnit::Milliseconds, 1),
        "us" | "micros" | "microseconds" => (TimeUnit::Microseconds, 1),
        "ns" | "nanos" | "nanoseconds" => (TimeUnit::Nanoseconds, 1),
        other => {
            return Err(vm::RtErr::Custom(format!(
                "unknown time unit {other:?} (expected \"s\", \"ms\", \"us\" or \"ns\")"
            )));
        }
    })
}

/// `col("endedAt").to_datetime("ms")` -- epoch counts become a real datetime column;
/// `unit` says what the ints count ("s", "ms", "us" or "ns"). Take it apart with
/// `dt_year`/`dt_month`/…, render it with `dt_strftime`, or go back to ints with
/// `dt_epoch_ms`.
#[native]
fn to_datetime<'gc>(
    ctx: Ctx<'gc>,
    e: vm::PlExpr<'gc>,
    unit: &str,
) -> Result<vm::PlExpr<'gc>, vm::RtErr> {
    use polars::prelude::{DataType, lit};
    let (tu, scale) = parse_time_unit(unit)?;
    let e = e.0.0.clone();
    let e = if scale == 1 { e } else { e * lit(scale) };
    Ok(ctx.new_plexpr(e.cast(DataType::Datetime(tu, None))))
}

macro_rules! pl_expr_dt_accessor {
    ($($name:ident => $method:ident : $doc:literal),+ $(,)?) => {$(
        #[doc = $doc]
        #[native]
        fn $name<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
            ctx.new_plexpr(e.0.0.clone().dt().$method())
        }
    )+};
}
pl_expr_dt_accessor! {
    dt_year => year: "`col(\"t\").dt_year()` -- the calendar year of each datetime cell.",
    dt_month => month: "`col(\"t\").dt_month()` -- the calendar month (1–12) of each datetime cell.",
    dt_day => day: "`col(\"t\").dt_day()` -- the day of the month (1–31).",
    dt_ordinal_day => ordinal_day: "`col(\"t\").dt_ordinal_day()` -- the day of the year (1–366).",
    dt_weekday => weekday: "`col(\"t\").dt_weekday()` -- the day of the week as a number.",
    dt_days_in_month => days_in_month: "`col(\"t\").dt_days_in_month()` -- how many days that cell's month has (28–31).",
    dt_hour => hour: "`col(\"t\").dt_hour()` -- the hour of the day (0–23).",
    dt_minute => minute: "`col(\"t\").dt_minute()` -- the minute within the hour (0–59).",
    dt_second => second: "`col(\"t\").dt_second()` -- the second within the minute (0–59).",
    dt_date => date: "`col(\"t\").dt_date()` -- the calendar date, dropping the time of day.",
    dt_month_start => month_start: "`col(\"t\").dt_month_start()` -- each datetime snapped to the first day of its month.",
    dt_month_end => month_end: "`col(\"t\").dt_month_end()` -- each datetime snapped to the last day of its month.",
}

/// `col("t").dt_epoch_ms()` -- a datetime column back to plain milliseconds.
#[native]
fn dt_epoch_ms<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(
        e.0.0
            .clone()
            .dt()
            .timestamp(polars::prelude::TimeUnit::Milliseconds),
    )
}

/// `col("t").dt_strftime("%Y-%m-%d")` -- render each cell with a strftime format.
#[native]
fn dt_strftime<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, fmt: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().dt().strftime(fmt))
}

/// `col("t").dt_truncate("1d")` -- snap each cell down to a boundary
/// ("1h", "1d", "1w", "1mo", …) -- the bucketing step of a time-series group-by.
#[native]
fn dt_truncate<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, every: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().dt().truncate(polars::prelude::lit(every)))
}

/// `col("t").dt_round("1h")` -- round each cell to the nearest boundary.
#[native]
fn dt_round<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, every: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().dt().round(polars::prelude::lit(every)))
}

// list cells (the ones `from_json` builds out of nested arrays) as expressions
/// `col("moves").list_len()` -- the number of elements in each list cell.
#[native]
fn list_len<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().list().len())
}

/// `col("moves").list_get(0)` -- the `i`th element of each list cell
/// (null when the list is shorter).
#[native]
fn list_get<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>, i: i64) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().list().get(polars::prelude::lit(i), true))
}

macro_rules! pl_expr_list {
    ($($name:ident => $method:ident : $doc:literal),+ $(,)?) => {$(
        #[doc = $doc]
        #[native]
        fn $name<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
            ctx.new_plexpr(e.0.0.clone().list().$method())
        }
    )+};
}
pl_expr_list! {
    list_first => first: "`col(\"moves\").list_first()` -- the first element of each list cell (null when the list is empty).",
    list_last => last: "`col(\"moves\").list_last()` -- the last element of each list cell.",
    list_sum => sum: "`col(\"scores\").list_sum()` -- the elements of each list cell added up.",
    list_mean => mean: "`col(\"scores\").list_mean()` -- the mean of each list cell's elements.",
}

/// `col("moves").explode()` -- one row per list element (`select` it to see
/// the exploded rows; keep the other columns to have them repeated).
#[native]
fn explode<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(e.0.0.clone().explode(polars::prelude::ExplodeOptions {
        empty_as_null: true,
        keep_nulls: true,
    }))
}

macro_rules! pl_expr_numeric {
    ($($name:ident : $doc:literal),+ $(,)?) => {$(
        #[doc = $doc]
        #[native]
        fn $name<'gc>(ctx: Ctx<'gc>, e: vm::PlExpr<'gc>) -> vm::PlExpr<'gc> {
            ctx.new_plexpr(e.0.0.clone().$name())
        }
    )+};
}
pl_expr_numeric! {
    abs: "`col(\"x\").abs()` -- each cell's absolute value.",
    floor: "`col(\"x\").floor()` -- each cell rounded down to a whole number.",
    ceil: "`col(\"x\").ceil()` -- each cell rounded up to a whole number.",
}

/// `table { … }`'s starting point: a table with no columns.
#[native]
fn __table_new<'gc>(ctx: Ctx<'gc>) -> vm::DataFrame<'gc> {
    ctx.new_dataframe(polars::frame::DataFrame::empty())
}

/// Adds one column (its dtype inferred from the values) to a table under construction. A
/// problem (ragged columns, mixed types) is a runtime error, so `table { … }` is a plain
/// `DataFrame`, not a result.
#[native]
fn __table_col<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    name: &str,
    values: Vec<Val<'gc>>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let column = column_from_vals(name, &values)
        .map_err(|e| vm::RtErr::Custom(e.replacen("to_dataframe", "table", 1)))?;
    let mut columns = df.0.borrow().0.columns().to_vec();
    columns.push(column);
    let out = polars::frame::DataFrame::new_infer_height(columns)
        .map_err(|e| vm::RtErr::Custom(format!("table: {e}")))?;
    Ok(ctx.new_dataframe(out))
}

// ---- the `query { … }` block ---------------------------------------------------------------
// PRQL-flavored: bare names are columns, verbs read top to bottom. Every native here reports a
// problem as a runtime error (not a result), so a whole query is one plain `DataFrame`.

fn q_err(e: impl std::fmt::Display) -> vm::RtErr {
    let msg = e.to_string();
    // a plain query that reads `w` on a table with weights: the weights are
    // not a column there (`shared::weights::WEIGHT_COL`)
    if msg.contains("\"w\" not found") {
        return vm::RtErr::Custom(format!(
            "query: {msg}. If this table has weights, read them inside `query z {{ … }}`, \
             or make them a column with `.weights_as(\"w\")`"
        ));
    }
    vm::RtErr::Custom(format!("query: {msg}"))
}

/// A scalar or an expression, as an expression (`lit` for scalars).
fn q_expr<'gc>(v: Val<'gc>) -> Result<polars::prelude::Expr, vm::RtErr> {
    use polars::prelude::lit;
    Ok(match v {
        Val::PlExpr(e) => e.0.0.clone(),
        Val::Int(i) => lit(i),
        Val::Float(f) => lit(f),
        Val::Bool(b) => lit(b),
        Val::Str(s) => lit(s.as_str()),
        other => {
            return Err(q_err(format!(
                "expected a column expression or a value, got {other:?}"
            )));
        }
    })
}

fn q_run<'gc>(
    ctx: Ctx<'gc>,
    lazy: polars::prelude::LazyFrame,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    collect_in_memory(lazy)
        .map(|d| ctx.new_dataframe(d))
        .map_err(q_err)
}

/// a column, by name
#[native]
fn __q_col<'gc>(ctx: Ctx<'gc>, name: &str) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(polars::prelude::col(name))
}

/// the row count (`count()`)
#[native]
fn __q_n<'gc>(ctx: Ctx<'gc>) -> vm::PlExpr<'gc> {
    ctx.new_plexpr(polars::prelude::len())
}

/// name a computed column (`derive total = price * qty`)
#[native]
fn __q_named<'gc>(
    ctx: Ctx<'gc>,
    value: Val<'gc>,
    name: &str,
) -> Result<vm::PlExpr<'gc>, vm::RtErr> {
    Ok(ctx.new_plexpr(q_expr(value)?.alias(name)))
}

/// Function-call syntax on columns: `sum(x)`, `to_lower(name)`, `contains(name, "a")`, …
/// `arg` is the extra argument (or null).
#[native]
fn __q_apply<'gc>(
    ctx: Ctx<'gc>,
    value: Val<'gc>,
    func: &str,
    arg: Val<'gc>,
) -> Result<vm::PlExpr<'gc>, vm::RtErr> {
    let e = q_expr(value)?;
    let text = |a: Val<'gc>| match a {
        Val::Str(s) => Ok(s.as_str().to_string()),
        _ => Err(q_err(format!("{func} needs a text argument"))),
    };
    let out = match func {
        "sum" => e.sum(),
        "mean" | "average" => e.mean(),
        "median" | "unweighted_median" => e.median(),
        "min" => e.min(),
        "max" => e.max(),
        "count" => e.count(),
        "n_unique" => e.n_unique(),
        "first" => e.first(),
        "last" => e.last(),
        // `query z`: a non-linear aggregate reads only the rows of positive weight
        crate::zset::POSITIVE => crate::zset::positive(e),
        crate::zset::MEDIAN => crate::zset::weighted_median(e),
        "is_null" => e.is_null(),
        "is_not_null" => e.is_not_null(),
        "to_upper" => e.str().to_uppercase(),
        "to_lower" => e.str().to_lowercase(),
        "len" => e.str().len_chars(),
        "contains" => e.str().contains_literal(polars::prelude::lit(text(arg)?)),
        "starts_with" => e.str().starts_with(polars::prelude::lit(text(arg)?)),
        "ends_with" => e.str().ends_with(polars::prelude::lit(text(arg)?)),
        "fill_null" => e.fill_null(q_expr(arg)?),
        "is_in" => {
            let Some(items) = arg.as_untyped_array(ctx) else {
                return Err(q_err("is_in needs a list of values"));
            };
            let mut out = polars::prelude::lit(false);
            for v in items.0.borrow().iter() {
                let one = match v {
                    Val::Int(i) => polars::prelude::lit(*i),
                    Val::Float(f) => polars::prelude::lit(*f),
                    Val::Bool(b) => polars::prelude::lit(*b),
                    Val::Str(s) => polars::prelude::lit(s.as_str()),
                    _ => return Err(q_err("is_in: expected ints, floats, bools or strs")),
                };
                out = out.or(e.clone().eq(one));
            }
            out
        }
        "cast_int" => e.cast(polars::prelude::DataType::Int64),
        "cast_float" => e.cast(polars::prelude::DataType::Float64),
        "cast_str" => e.cast(polars::prelude::DataType::String),
        // `lag(x)`, `lead(x)`, `difference(x)` -- the row `n` above/below
        // or the gap to it (`n` defaults to 1); first/last cells come
        // back null. Order-sensitive: `sort` first.
        "lag" | "lead" | "difference" => {
            let n = match arg {
                Val::Null => 1,
                Val::Int(i) => i,
                _ => return Err(q_err(format!("{func} takes an optional int step"))),
            };
            if func == "lag" {
                e.shift(polars::prelude::lit(n))
            } else if func == "lead" {
                e.shift(polars::prelude::lit(-n))
            } else {
                e.diff(
                    polars::prelude::lit(n),
                    polars::series::ops::NullBehavior::Ignore,
                )
            }
        }
        // `eq(a, b)` compares two columns; for a column against an outside
        // value write `a == $who` (the `$` splice) or `eq(a, $who)`
        "eq" => e.eq(q_expr(arg)?),
        "neq" => e.neq(q_expr(arg)?),
        "abs" => e.abs(),
        "floor" => e.floor(),
        "ceil" => e.ceil(),
        // `round(t, "1d")` rounds a datetime to a boundary ("1h", "1d", …)
        "round" => e.dt().round(polars::prelude::lit(text(arg)?)),
        // temporal -- `to_datetime(ms_col, "ms")` makes a real datetime; the rest
        // read or reshape it. (`epoch_ms` is the way back to ints.)
        "to_datetime" => {
            let (tu, scale) = parse_time_unit(&text(arg)?)?;
            let e = if scale == 1 {
                e
            } else {
                e * polars::prelude::lit(scale)
            };
            e.cast(polars::prelude::DataType::Datetime(tu, None))
        }
        "epoch_ms" => e.dt().timestamp(polars::prelude::TimeUnit::Milliseconds),
        "year" => e.dt().year(),
        "month" => e.dt().month(),
        "day" => e.dt().day(),
        "hour" => e.dt().hour(),
        "minute" => e.dt().minute(),
        "second" => e.dt().second(),
        "weekday" => e.dt().weekday(),
        "ordinal_day" => e.dt().ordinal_day(),
        "days_in_month" => e.dt().days_in_month(),
        "date" => e.dt().date(),
        "month_start" => e.dt().month_start(),
        "month_end" => e.dt().month_end(),
        "strftime" => e.dt().strftime(&text(arg)?),
        "truncate" => e.dt().truncate(polars::prelude::lit(text(arg)?)),
        // list cells (`from_json` builds them out of nested arrays)
        "list_len" => e.list().len(),
        "list_get" => {
            let i = match arg {
                Val::Int(i) => i,
                _ => return Err(q_err("list_get takes an int index")),
            };
            e.list().get(polars::prelude::lit(i), true)
        }
        "list_first" => e.list().first(),
        "list_last" => e.list().last(),
        "list_sum" => e.list().sum(),
        "list_mean" => e.list().mean(),
        "explode" => e.explode(polars::prelude::ExplodeOptions {
            empty_as_null: true,
            keep_nulls: true,
        }),
        other => return Err(q_err(format!("unknown column function `{other}`"))),
    };
    Ok(ctx.new_plexpr(out))
}

/// `$expr` outside a `query { }` -- `q_lower` unwraps the marker inside one,
/// so reaching this call means the escape ran where it isn't an escape.
#[native]
fn __q_splice<'gc>(_ctx: Ctx<'gc>, _value: Val<'gc>) -> Result<Val<'gc>, vm::RtErr> {
    Err(q_err(
        "`$` names an outside value only inside `query { … }`",
    ))
}

/// `data "name"` -- an external data source's frame. This prelude binding
/// is the fallback: the host that answers `data "…"` names (the web host
/// generates a `fn __data` per page, over its fetched card payloads) is
/// the real provider, so reaching here means the name isn't bound -- a
/// fault like a `use "…"` whose page the host didn't splice.
#[native]
fn __data<'gc>(_ctx: Ctx<'gc>, name: &str) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    Err(q_err(format!(
        "data: no source named `{name}` is bound -- the host provides `data \"…\"` frames"
    )))
}

/// `if c { a } else { b }` inside a query
#[native]
fn __q_when<'gc>(
    ctx: Ctx<'gc>,
    cond: Val<'gc>,
    then: Val<'gc>,
    otherwise: Val<'gc>,
) -> Result<vm::PlExpr<'gc>, vm::RtErr> {
    Ok(ctx.new_plexpr(
        polars::prelude::when(q_expr(cond)?)
            .then(q_expr(then)?)
            .otherwise(q_expr(otherwise)?),
    ))
}

/// query-DSL plumbing — `df | filter …` lowers here.
#[native]
fn __q_filter<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    pred: Val<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    use polars::prelude::IntoLazy;
    let lazy = df.0.borrow().0.clone().lazy().filter(q_expr(pred)?);
    q_run(ctx, lazy)
}

/// query-DSL plumbing — `df | derive x = …` lowers here.
#[native]
fn __q_mutate<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    exprs: Vec<vm::PlExpr<'gc>>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    use polars::prelude::IntoLazy;
    let exprs: Vec<_> = exprs.into_iter().map(|e| e.0.0.clone()).collect();
    q_run(ctx, df.0.borrow().0.clone().lazy().with_columns(exprs))
}

/// query-DSL plumbing — `df | select a, b` lowers here.
#[native]
fn __q_select<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    names: Vec<String>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    use polars::prelude::{IntoLazy, col};
    let exprs: Vec<_> = names.iter().map(|n| col(n.as_str())).collect();
    q_run(ctx, df.0.borrow().0.clone().lazy().select(exprs))
}

/// query-DSL plumbing — `df | sort a, -b` lowers here.
#[native]
fn __q_sort<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    names: Vec<String>,
    descending: Vec<bool>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let opts = polars::prelude::SortMultipleOptions::new().with_order_descending_multi(descending);
    df.0.borrow()
        .0
        .sort(names, opts)
        .map(|d| ctx.new_dataframe(d))
        .map_err(q_err)
}

/// query-DSL plumbing — `df | take n` lowers here.
#[native]
fn __q_take<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, n: i64) -> vm::DataFrame<'gc> {
    ctx.new_dataframe(df.0.borrow().0.head(Some(n.max(0) as usize)))
}

/// query-DSL plumbing — `df | group a` lowers here.
#[native]
fn __q_group<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>, names: Vec<String>) -> vm::GroupBy<'gc> {
    use polars::prelude::{IntoLazy, col};
    let by: Vec<_> = names.iter().map(|n| col(n.as_str())).collect();
    ctx.new_group_by(df.0.borrow().0.clone().lazy().group_by(by))
}

/// query-DSL plumbing — `… | aggregate …` lowers here.
#[native]
fn __q_agg<'gc>(
    ctx: Ctx<'gc>,
    gb: vm::GroupBy<'gc>,
    aggs: Vec<vm::PlExpr<'gc>>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let exprs: Vec<_> = aggs.into_iter().map(|e| e.0.0.clone()).collect();
    q_run(ctx, gb.0.0.clone().agg(exprs))
}

/// query-DSL plumbing — `df | rename a = b` lowers here.
#[native]
fn __q_rename<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    from: &str,
    to: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let mut out = df.0.borrow().0.clone();
    out.rename(from, to.into()).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// query-DSL plumbing — `df | distinct a last` lowers here. `keep` is
/// `first`, `last` or `any` (see `crate::zset::Keep`).
#[native]
fn __q_distinct<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    names: Vec<String>,
    keep: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let keep = crate::zset::Keep::of_arg(keep).map_err(q_err)?;
    crate::zset::unique_by(&df.0.borrow().0, &names, keep)
        .map(|d| ctx.new_dataframe(d))
        .map_err(q_err)
}

/// `query z { … }` plumbing: the source table, and the right side of a
/// `join`, get weight 1 on each row unless they carry an integer `w`
/// already. A `w` of another type faults.
#[native]
fn __z_in<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::weigh(&df.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `query z { … }` plumbing: identical rows merged, weights summed, zero
/// weights dropped. Runs before `sort`/`take` and on the block's result.
#[native]
fn __z_cons<'gc>(ctx: Ctx<'gc>, df: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::consolidate(&df.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `query z { … }` plumbing: `distinct`, the positive rows at weight 1,
/// one row per key chosen by `keep`.
#[native]
fn __z_distinct<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    names: Vec<String>,
    keep: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let keep = crate::zset::Keep::of_arg(keep).map_err(q_err)?;
    let out = crate::zset::distinct(&df.0.borrow().0, &names, keep).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `query z { … }` plumbing: `join`, each pair weighing the product of its
/// two rows' weights.
#[native]
fn __z_join<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    other: vm::DataFrame<'gc>,
    on: Vec<String>,
    how: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let Some(how) = crate::zset::join_type(how) else {
        return Err(q_err(format!("unknown join type {how:?}")));
    };
    let out = crate::zset::join(&df.0.borrow().0, &other.0.borrow().0, &on, how)
        .map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `a + b` and `a - b` on two frames: the Z-set sum and difference (see
/// `crate::zset::add`). `k * z` and `z * k` with an int `k`: the Z-set
/// scaled by `k` (`crate::zset::scale`). A float `k` scales the weights as
/// reals, so the result is a weighted table (`crate::zset::scale_real`).
/// Any other operator, or a frame against another kind of value, is the
/// usual operator error.
/// r[impl mimas.query.zset.scale]
/// r[impl mimas.query.zset.real]
fn frame_bin<'gc>(
    ctx: Ctx<'gc>,
    a: Val<'gc>,
    b: Val<'gc>,
    op: vm::BinOp,
) -> Result<Val<'gc>, vm::RtErr> {
    let out = match (a, b, op) {
        (Val::DataFrame(x), Val::DataFrame(y), vm::BinOp::Add) => {
            crate::zset::add(&x.0.borrow().0, &y.0.borrow().0)
        }
        (Val::DataFrame(x), Val::DataFrame(y), vm::BinOp::Sub) => {
            crate::zset::sub(&x.0.borrow().0, &y.0.borrow().0)
        }
        (Val::Int(k), Val::DataFrame(z), vm::BinOp::Mult)
        | (Val::DataFrame(z), Val::Int(k), vm::BinOp::Mult) => {
            crate::zset::scale(&z.0.borrow().0, k)
        }
        (Val::Float(k), Val::DataFrame(z), vm::BinOp::Mult)
        | (Val::DataFrame(z), Val::Float(k), vm::BinOp::Mult) => {
            crate::zset::scale_real(&z.0.borrow().0, k)
        }
        _ => return Err(vm::RtErr::invalid_bin(a, op, b)),
    };
    Ok(Val::DataFrame(ctx.new_dataframe(out.map_err(q_err)?)))
}

/// `-z` on a frame: every weight negated (`crate::zset::negate`). `+z` is
/// `z` as a Z-set, consolidated. Other unary operators are the usual error.
/// r[impl mimas.query.zset.negate]
fn frame_unary<'gc>(ctx: Ctx<'gc>, a: Val<'gc>, op: vm::UnaryOp) -> Result<Val<'gc>, vm::RtErr> {
    let Val::DataFrame(z) = a else {
        return Err(vm::RtErr::InvalidUnaryOperand);
    };
    let out = match op {
        vm::UnaryOp::Negative => crate::zset::negate(&z.0.borrow().0),
        vm::UnaryOp::Positive => crate::zset::consolidate(&z.0.borrow().0),
        _ => return Err(vm::RtErr::InvalidUnaryOperand),
    };
    Ok(Val::DataFrame(ctx.new_dataframe(out.map_err(q_err)?)))
}

/// `z.added()`: the positive part of a Z-set, Z⁺, at its weights.
/// r[impl mimas.query.zset.parts]
#[native]
fn added<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::added(&z.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `z.removed()`: the negative part of a Z-set, Z⁻, at positive weights,
/// so `z == z.added() - z.removed()`.
/// r[impl mimas.query.zset.parts]
#[native]
fn removed<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::removed(&z.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// A weight as a value: an `int` for a Z-set, a `float` for a weighted table.
fn weight_val<'gc>(w: crate::zset::Weight) -> vm::anon::Anon<'gc, 0> {
    vm::anon::Anon(match w {
        crate::zset::Weight::Int(i) => Val::Int(i),
        crate::zset::Weight::Float(f) => Val::Float(f),
    })
}

/// `z.size()`, `‖z‖`: the sum of the absolute weights, the size of a change.
/// An `int` for a Z-set and a `float` for a weighted table: the checker
/// reads which from the table's `w` when it knows it.
/// r[impl mimas.query.zset.size]
#[native]
fn size<'gc>(_ctx: Ctx<'gc>, z: vm::DataFrame<'gc>) -> Result<vm::anon::Anon<'gc, 0>, vm::RtErr> {
    crate::zset::norm(&z.0.borrow().0).map(weight_val).map_err(q_err)
}

/// `t.item()`: the one value of a one-row, one-column table. Any other
/// shape faults with what the table holds (`crate::zset::item`).
/// r[impl mimas.query.item]
#[native]
fn item<'gc>(ctx: Ctx<'gc>, t: vm::DataFrame<'gc>) -> Result<vm::anon::Anon<'gc, 0>, vm::RtErr> {
    let (v, name) = {
        let d = t.0.borrow();
        let v = crate::zset::item(&d.0).map_err(q_err)?;
        let name = d
            .0
            .get_column_names()
            .iter()
            .map(|n| n.to_string())
            .find(|n| n != crate::zset::W)
            .unwrap_or_default();
        (v, name)
    };
    cell_val(ctx, v, "item", &name)
        .map(vm::anon::Anon)
        .map_err(vm::RtErr::Custom)
}

/// `a ∪ b`, `a.union(b)`: the bag union, the larger weight of each row.
/// r[impl mimas.query.zset.bag-ops]
#[native]
fn union<'gc>(
    ctx: Ctx<'gc>,
    a: vm::DataFrame<'gc>,
    b: vm::DataFrame<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::union(&a.0.borrow().0, &b.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `a ∩ b`, `a.intersect(b)`: the bag intersection, the smaller weight of
/// each row.
/// r[impl mimas.query.zset.bag-ops]
#[native]
fn intersect<'gc>(
    ctx: Ctx<'gc>,
    a: vm::DataFrame<'gc>,
    b: vm::DataFrame<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::intersect(&a.0.borrow().0, &b.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `a ⊎ b`, `a.uplus(b)`: the additive union, `a + b`.
/// r[impl mimas.query.zset.bag-ops]
#[native]
fn uplus<'gc>(
    ctx: Ctx<'gc>,
    a: vm::DataFrame<'gc>,
    b: vm::DataFrame<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::add(&a.0.borrow().0, &b.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `a ≈ b` on two weighted tables (`zset.mim`'s `Approx` impl): the same
/// rows at weights equal within float rounding.
/// r[impl mimas.query.zset.approx]
#[native]
fn __z_approx<'gc>(
    _ctx: Ctx<'gc>,
    a: vm::DataFrame<'gc>,
    b: vm::DataFrame<'gc>,
) -> Result<bool, vm::RtErr> {
    crate::zset::approx_equal(&a.0.borrow().0, &b.0.borrow().0).map_err(q_err)
}

/// `z.unweighted()`: the rows of positive weight, each once, with no `w`.
/// r[impl mimas.query.zset.unweighted]
#[native]
fn unweighted<'gc>(
    ctx: Ctx<'gc>,
    z: vm::DataFrame<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::unweighted(&z.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `z.as_set()`: the rows of positive weight at weight 1, the method
/// spelling of the `query z` verb `distinct`.
/// r[impl mimas.query.zset.as_set]
#[native]
fn as_set<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::as_set(&z.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

fn frames_of(zs: &[vm::DataFrame<'_>]) -> Vec<polars::frame::DataFrame> {
    zs.iter().map(|z| z.0.borrow().0.clone()).collect()
}

/// `zs.integrate()`: the running sums of a list of Z-sets, DBSP's I.
/// r[impl mimas.query.zset.integrate]
#[native]
fn integrate<'gc>(
    ctx: Ctx<'gc>,
    zs: Vec<vm::DataFrame<'gc>>,
) -> Result<Vec<vm::DataFrame<'gc>>, vm::RtErr> {
    let out = crate::zset::integrate(&frames_of(&zs)).map_err(q_err)?;
    Ok(out.into_iter().map(|d| ctx.new_dataframe(d)).collect())
}

/// `zs.delay()`: the list one step late, starting with the empty Z-set,
/// DBSP's z⁻¹.
/// r[impl mimas.query.zset.delay]
#[native]
fn delay<'gc>(
    ctx: Ctx<'gc>,
    zs: Vec<vm::DataFrame<'gc>>,
) -> Result<Vec<vm::DataFrame<'gc>>, vm::RtErr> {
    let out = crate::zset::delay(&frames_of(&zs)).map_err(q_err)?;
    Ok(out.into_iter().map(|d| ctx.new_dataframe(d)).collect())
}

/// `zs.differentiate()`: the differences of a list of Z-sets, each item
/// minus the one before it, DBSP's D.
/// r[impl mimas.query.zset.differentiate]
#[native]
fn differentiate<'gc>(
    ctx: Ctx<'gc>,
    zs: Vec<vm::DataFrame<'gc>>,
) -> Result<Vec<vm::DataFrame<'gc>>, vm::RtErr> {
    let out = crate::zset::differentiate(&frames_of(&zs)).map_err(q_err)?;
    Ok(out.into_iter().map(|d| ctx.new_dataframe(d)).collect())
}

/// `==` on two frames that are both Z-sets (an int `w` each): equal as
/// Z-sets (`crate::zset::equal`). `None` for any other pair, which keeps
/// the row-by-row comparison.
/// r[impl mimas.query.zset.equal]
fn frame_eq(
    a: &polars::frame::DataFrame,
    b: &polars::frame::DataFrame,
) -> Result<Option<bool>, String> {
    crate::zset::frame_eq(a, b)
}

/// `z.weighted()`: real weights; a Z-set's counts become floats.
/// r[impl mimas.query.zset.weighted]
#[native]
fn weighted<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::weighted(&z.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `w.counts()`: whole-number weights; a weight that is not whole faults.
/// r[impl mimas.query.zset.counts]
#[native]
fn counts<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::counts(&z.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `z.expand()`: a plain table, each row repeated by its count.
/// r[impl mimas.query.zset.expand]
#[native]
fn expand<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::expand(&z.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `z.weights_as("rank")`: a plain table with the weights in a column.
/// r[impl mimas.query.zset.weights-as]
#[native]
fn weights_as<'gc>(
    ctx: Ctx<'gc>,
    z: vm::DataFrame<'gc>,
    name: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::weights_as(&z.0.borrow().0, name).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `x ∈ t`, `t.contains(x)`: whether the row `x` is present, with weight
/// above 0. A record gives a value for each column by field name; a plain
/// value asks about a table of one column.
/// r[impl mimas.query.zset.member]
#[native]
fn contains<'gc>(ctx: Ctx<'gc>, t: vm::DataFrame<'gc>, x: Val<'gc>) -> Result<bool, vm::RtErr> {
    let cell = |name: &str, v: Val<'gc>| -> Result<polars::prelude::AnyValue<'static>, vm::RtErr> {
        let c = column_from_vals(name, &[v]).map_err(vm::RtErr::Custom)?;
        c.as_materialized_series().get(0).map(|a| a.into_static()).map_err(q_err)
    };
    if let Some((sid, fields)) = struct_id_and_fields(x) {
        let names = {
            let all = ctx.state().field_names.borrow();
            all.get(sid as usize).cloned().unwrap_or_default()
        };
        let mut row = vec![];
        for (name, v) in names.iter().zip(fields.into_iter()) {
            row.push((name.to_string(), cell(name, v)?));
        }
        return crate::zset::contains(&t.0.borrow().0, &row).map_err(q_err);
    }
    let v = cell("x", x)?;
    crate::zset::contains_value(&t.0.borrow().0, v).map_err(q_err)
}

/// `a ⋈ b`, `a.natural_join(b)`: the Z-set join on every column both
/// tables have except `w`, weights multiplied.
/// r[impl mimas.query.zset.join-op]
#[native]
fn natural_join<'gc>(
    ctx: Ctx<'gc>,
    a: vm::DataFrame<'gc>,
    b: vm::DataFrame<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::natural_join(&a.0.borrow().0, &b.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// `k * z` for `⋅`: an `int` scales as a Z-set, a `float` as a weighted
/// table, and anything else is the scale error.
fn scale_by<'gc>(
    ctx: Ctx<'gc>,
    z: vm::DataFrame<'gc>,
    k: Val<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = match k {
        Val::Int(k) => crate::zset::scale(&z.0.borrow().0, k),
        Val::Float(k) => crate::zset::scale_real(&z.0.borrow().0, k),
        _ => return Err(vm::RtErr::Custom(crate::zset::scale_not_int_message("not a number"))),
    };
    Ok(ctx.new_dataframe(out.map_err(q_err)?))
}

/// `z ⋅ k`: the named-operator spelling of `z * k`, the Z-set scaled by
/// `k`, an `int` or a `float`.
/// r[impl mimas.query.zset.cdot]
#[native]
fn dot<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>, k: Val<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    scale_by(ctx, z, k)
}

/// `k ⋅ z` (also typed `k · z`): `k * z`, the Z-set scaled by `k`, an
/// `int` or a `float`. `⋅` is a named operator, so a number on its left
/// reaches this reflected method on the frame.
/// r[impl mimas.query.zset.cdot]
#[native]
fn rdot<'gc>(ctx: Ctx<'gc>, z: vm::DataFrame<'gc>, k: Val<'gc>) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    scale_by(ctx, z, k)
}

/// `changes(new, old)`: what changed from `old` to `new`, as a Z-set. The
/// rows of `new` keep their weights, the rows of `old` count negated, and
/// rows in both cancel. Each row has a `w` weight: positive for a row
/// that `new` added, negative for a row it took away.
/// r[impl mimas.query.zset.changes]
#[native]
fn changes<'gc>(
    ctx: Ctx<'gc>,
    new: vm::DataFrame<'gc>,
    old: vm::DataFrame<'gc>,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let out = crate::zset::changes(&new.0.borrow().0, &old.0.borrow().0).map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// query-DSL plumbing — `join other (a == x)`: keys named differently on
/// the two sides. The right's key columns drop out.
/// r[impl mimas.query.join-on]
#[native]
fn __q_join_on<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    other: vm::DataFrame<'gc>,
    left_on: Vec<String>,
    right_on: Vec<String>,
    how: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    use polars::prelude::{IntoLazy, JoinArgs, col};
    let Some(join_type) = crate::zset::join_type(how) else {
        return Err(q_err(format!("unknown join type {how:?}")));
    };
    if left_on.len() != right_on.len() {
        return Err(q_err(crate::zset::join_keys_message(left_on.len(), right_on.len())));
    }
    plain_join_side(&other.0.borrow().0)?;
    let lk: Vec<_> = left_on.iter().map(|n| col(n.as_str())).collect();
    let rk: Vec<_> = right_on.iter().map(|n| col(n.as_str())).collect();
    let left = df.0.borrow().0.clone().lazy();
    let right = other.0.borrow().0.clone().lazy();
    let joined = left.join(right, lk, rk, JoinArgs::new(join_type));
    q_run(ctx, joined.map_err(q_err)?)
}

/// `query z { … }` plumbing: `join other (a == x)`, keys named differently
/// on the two sides, each pair weighing the product of its rows' weights.
/// r[impl mimas.query.join-on]
#[native]
fn __z_join_on<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    other: vm::DataFrame<'gc>,
    left_on: Vec<String>,
    right_on: Vec<String>,
    how: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    let Some(how) = crate::zset::join_type(how) else {
        return Err(q_err(format!("unknown join type {how:?}")));
    };
    if left_on.len() != right_on.len() {
        return Err(q_err(crate::zset::join_keys_message(left_on.len(), right_on.len())));
    }
    let out = crate::zset::join_on(&df.0.borrow().0, &other.0.borrow().0, &left_on, &right_on, how)
        .map_err(q_err)?;
    Ok(ctx.new_dataframe(out))
}

/// query-DSL plumbing — `df | join side=other (key)` lowers here.
#[native]
fn __q_join<'gc>(
    ctx: Ctx<'gc>,
    df: vm::DataFrame<'gc>,
    other: vm::DataFrame<'gc>,
    on: Vec<String>,
    how: &str,
) -> Result<vm::DataFrame<'gc>, vm::RtErr> {
    use polars::prelude::{IntoLazy, JoinArgs, JoinType, col};
    let join_type = match how {
        "inner" => JoinType::Inner,
        "left" => JoinType::Left,
        "right" => JoinType::Right,
        "full" | "outer" => JoinType::Full,
        other => return Err(q_err(format!("unknown join type {other:?}"))),
    };
    plain_join_side(&other.0.borrow().0)?;
    let on: Vec<_> = on.iter().map(|n| col(n.as_str())).collect();
    let left = df.0.borrow().0.clone().lazy();
    let right = other.0.borrow().0.clone().lazy();
    let joined = left.join(right, on.clone(), on, JoinArgs::new(join_type));
    q_run(ctx, joined.map_err(q_err)?)
}

/// A plain query's `join` partner must be a plain table: a partner with
/// weights would bring them into a result that reads none. The solver
/// gives the same error at check time (`frames::plain_join_message`).
/// r[impl mimas.query.zset.kind-mix]
fn plain_join_side(other: &polars::frame::DataFrame) -> Result<(), vm::RtErr> {
    let kind = crate::zset::kind_of(other);
    if kind == crate::zset::Kind::Plain {
        return Ok(());
    }
    Err(q_err(shared::weights::plain_join_message(kind)))
}
