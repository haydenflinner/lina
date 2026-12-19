use macros::native;
use vm::conversion::Raisable;
use vm::{
    Ctx, RtErr, Val,
    anon::{self},
    api::Api,
    conversion::NeverReturn,
    fixtures::{BlockChecks, DebugInfo, DisplayShapes, Echoes, JsonOut, Out, PrintDims, Prints, Witnesses},
};

/// The ` {unit}` a `print`/`dbg`/`warn` appends when the dims pass proved the value's
/// dimension (`print(25kW)` writes `25000 W`). Empty for plain numbers, for
/// sites the checker couldn't follow, and when there's no call-site loc.
fn unit_suffix(ctx: Ctx<'_>, loc: Option<shared::Location>) -> String {
    loc.and_then(|loc| ctx.fixture::<PrintDims>().at(loc))
        .filter(|d| !d.is_none())
        .map(|d| format!(" {}", d.name()))
        .unwrap_or_default()
}

/// The value shown at a display site `loc` by its static shape, as text
/// (`quote` false) or display (`quote` true); `None` when the dims pass
/// recorded no shape there, so the caller keeps its plain path
/// (r[impl lina.display.one]).
fn shaped_at<'gc>(ctx: Ctx<'gc>, loc: Option<shared::Location>, v: Val<'gc>, quote: bool) -> Option<Result<String, RtErr>> {
    let shape = ctx.fixture::<DisplayShapes>().at(loc?);
    (!shape.is_plain()).then(|| ctx.render_shaped(v, &shape, quote))
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add(print);
    api.add(warn);
    api.add(panic);
    api.add_glyph_free("", "panic", "💥");
    api.add(todo);
    api.add_glyph_free("", "todo", "🚧");
    api.add(unimplemented);
    api.add(dbg);
    api.add(echo);
    api.add_glyph_free("", "echo", "👁️");
    api.add(__in_unit);
    api.add(__shown);
    api.add(__shown_as);
    api.add(__val_cmp);
    api.add(__contract_fail);
    api.add(__ensures_fail);
    api.add(__ensures_witness);
    api.add(__check_operand);
    api.add(__check_miss);
    api.add(__check_hit);
    api.add(__check_verdict);
    api.add(sum);
    api.add_named("mean", avg);
    api.add_alias_free("", "mean", "avg");
    api.add_glyph_free("", "mean", "μ");
    api.add(count);
    api.add(sum_by);
    api.add_named("mean_by", avg_by);
    api.add_alias_free("", "mean_by", "avg_by");
    api.add(count_by);
    api.add(filled);
}

#[native]
/// A list of `n` copies of `v`: `filled(3, 0)` is `[0, 0, 0]`. A
/// non-positive `n` gives an empty list. r[impl lina.list.filled]
fn filled<'gc>(ctx: Ctx<'gc>, n: i64, v: anon::T<'gc>) -> Result<Vec<anon::T<'gc>>, RtErr> {
    let len = usize::try_from(n.max(0)).unwrap_or(usize::MAX);
    ctx.check_alloc_n(len, std::mem::size_of::<Val>())?;
    Ok(vec![v; len])
}

pub(crate) type OutputParts<'gc> = (String, Vec<String>, Vec<Val<'gc>>);

pub(crate) fn output<'gc>(
    ctx: Ctx<'gc>,
    kind: &str,
    value: Val<'gc>,
    text: &str,
    parts: Option<OutputParts<'gc>>,
) {
    use crate::std_lib::{json::output_value, template::output_parts};
    use shared::json_string as quote;
    if crate::std_lib::child::capture(ctx, kind, text, value, parts.as_ref()) {
        return;
    }
    let sink = ctx.fixture::<JsonOut>();
    if sink.0.borrow().is_none() {
        if kind == "eprint" {
            eprintln!("{text}");
        } else if kind == "warn" {
            ctx.warn(text);
        } else {
            ctx.fixture::<Out>().write(text);
        }
        return;
    }
    if kind == "warn"
        && let Some(loc) = ctx.fixture::<DebugInfo>().top_loc()
        && !ctx.fixture::<Prints>().push_warn(loc, text.to_owned())
    {
        return;
    }
    let fields = match parts.or_else(|| output_parts(ctx, value)) {
        Some((pattern, names, values)) => {
            let values = values
                .into_iter()
                .map(|v| output_value(ctx, v))
                .collect::<Vec<_>>()
                .join(",");
            let names = names.iter().map(|s| quote(s)).collect::<Vec<_>>().join(",");
            format!(
                r#""template":{},"values":[{values}],"exprs":[{names}]"#,
                quote(&pattern)
            )
        }
        None => format!(r#""value":{}"#, output_value(ctx, value)),
    };
    let line = format!(r#"{{"kind":"{kind}",{fields},"text":{}}}"#, quote(text));
    if let Some(write) = sink.0.borrow_mut().as_mut() {
        write(&line);
    }
}

#[native]
#[effects(io)]
pub fn __structured_output<'gc>(
    ctx: Ctx<'gc>,
    text: &str,
    pattern: &str,
    names: Vec<String>,
    values: Vec<Val<'gc>>,
    warning: bool,
) {
    let rendered = Val::Str(ctx.intern(text));
    // A Show receiver contributes one typed value and no interpolation.
    let (value, parts) = if names.is_empty() && values.len() == 1 {
        (values[0], None)
    } else {
        (rendered, Some((pattern.to_owned(), names, values)))
    };
    output(
        ctx,
        if warning { "warn" } else { "print" },
        value,
        text,
        parts,
    );
    if !warning && let Some(loc) = ctx.fixture::<DebugInfo>().top_loc() {
        ctx.fixture::<Prints>().push(
            loc,
            ctx.display(rendered).unwrap_or_else(|_| text.to_owned()),
        );
    }
}

#[native]
#[effects(io)]
/// Writes `value` to standard output, followed by a newline. A string prints as its plain text,
/// and any other value prints the same way it would inside an f-string.
///
/// A quantity prints with its unit, in the unit the page wrote for it —
/// `print(25kW)` writes `25 kW`. A tuple prints in parentheses, a struct
/// with its field names.
///
/// ```lina
/// print("hello");           // hello
/// print([1, 2, 3]);         // [1, 2, 3]
/// print(f"{1 + 2} apples"); // 3 apples
/// ```
fn print<'gc>(ctx: Ctx<'gc>, msg: Val<'gc>) -> Result<(), RtErr> {
    let loc = ctx.fixture::<DebugInfo>().top_loc();
    if let Some(line) = shaped_at(ctx, loc, msg, false) {
        let line = line?;
        output(ctx, "print", msg, &line, None);
        if let Some(loc) = loc {
            let text = shaped_at(ctx, Some(loc), msg, true).and_then(Result::ok).unwrap_or(line);
            ctx.fixture::<Prints>().push(loc, text);
        }
        return Ok(());
    }
    // a `dec` quantity is held in the page's unit, so it prints with that
    // unit's name, not the coherent one (r[impl lina.dec.units])
    let suffix = match (msg, loc.and_then(|l| ctx.fixture::<PrintDims>().shown(l))) {
        (Val::Dec(_), Some(shown)) => format!(" {}", shown.name),
        _ => unit_suffix(ctx, loc),
    };
    let line = ctx.to_string(msg)?;
    output(ctx, "print", msg, &format!("{line}{suffix}"), None);
    // `display` (quoted strings, structured values) is the richer read
    // a host tooltip wants; the plain line above is all `print` is
    // without one.
    if let Some(loc) = loc {
        let text = ctx.display(msg).unwrap_or(line);
        ctx.fixture::<Prints>().push(loc, format!("{text}{suffix}"));
    }
    Ok(())
}

/// A non-fatal diagnostic: the host marks this call site with the message,
/// `warning: …` reaches the out sink, and the run continues — the reporting
/// side of "skip the bit that's in err". Repeats from the same site are
/// suppressed, so `warn` inside a loop doesn't flood.
///
/// A quantity warns with its unit — `warn(25kW)` writes `warning: 25 kW`.
#[native]
#[effects(io)]
fn warn<'gc>(ctx: Ctx<'gc>, msg: Val<'gc>) -> Result<(), RtErr> {
    let loc = ctx.fixture::<DebugInfo>().top_loc();
    if let Some(line) = shaped_at(ctx, loc, msg, false) {
        output(ctx, "warn", msg, &line?, None);
        return Ok(());
    }
    let suffix = unit_suffix(ctx, loc);
    let line = ctx.to_string(msg)?;
    output(ctx, "warn", msg, &format!("{line}{suffix}"), None);
    Ok(())
}

#[native]
/// Stops the script with a runtime error. The error reads `panic: ` followed by `msg`, or
/// `explicit panic` when there's no message.
///
/// `panic` never returns, and its [never type](../reference/special-types.md) lets it stand in for
/// a value of any type:
///
/// ```lina
/// let config = { port : 8080 };
/// let port = config["port"] ?? panic("no port configured");
/// ```
///
/// For a failure the caller should be able to recover from, return a
/// [result](../reference/error-handling.md#results) and `raise` instead.
#[effects()]
fn panic<'gc>(ctx: Ctx<'gc>, msg: Option<anon::T<'gc>>) -> Result<NeverReturn, RtErr> {
    let text = match msg {
        Some(msg) => format!("panic: {}", ctx.to_string(msg.0)?),
        None => "explicit panic".to_string(),
    };
    Err(RtErr::Custom(text))
}

#[native]
/// Stops the script with a runtime error that marks unfinished code. The error reads `todo: `
/// followed by `msg`, or just `todo` when there's no message.
///
/// Like [`panic`](#panic), it never returns, and it can stand in for a body you haven't written
/// yet:
///
/// ```lina
/// fn load_save(path: str) -> {int} {
///     todo("read the save format")
/// }
/// ```
#[effects()]
fn todo<'gc>(ctx: Ctx<'gc>, msg: Option<anon::T<'gc>>) -> Result<NeverReturn, RtErr> {
    Err(match msg {
        Some(m) => RtErr::Custom(format!("todo: {}", ctx.to_string(m.0)?)),
        None => RtErr::Custom("todo".into()),
    })
}

#[native]
/// Stops the script with a runtime error that marks code that is not written. The error reads
/// `unimplemented: ` followed by `msg`, or just `unimplemented` when there is no message.
///
/// It is the same kind of hole as [`todo`](#todo): it never returns, so it can stand in for a
/// body. `lina check --deny-todo` refuses both.
///
/// ```lina
/// fn export(path: str) -> bool {
///     unimplemented("no export format yet")
/// }
/// ```
// r[impl lina.test.deny-todo]
#[effects()]
fn unimplemented<'gc>(ctx: Ctx<'gc>, msg: Option<anon::T<'gc>>) -> Result<NeverReturn, RtErr> {
    Err(match msg {
        Some(m) => RtErr::Custom(format!("unimplemented: {}", ctx.to_string(m.0)?)),
        None => RtErr::Custom("unimplemented".into()),
    })
}

/// Compiler-emitted contract check (`[T; n]` dims, `where` predicates). Its message is the
/// diagnostic title as authored at emit -- no `panic:`-style prefix -- carried on
/// `RtErr::Contract`. Not for user code; the `__` marks it internal.
#[native]
#[effects()]
/// The value of a bare expression at a file's top level: the compiler hands
/// every top-level expression statement's value here, and while a host has
/// turned `Echoes` on this records the value's display text and structure at
/// the statement's line — what a notebook cell shows under itself. Statements
/// inside test bodies (`check`, `#[test]`) call it too, at any depth, so a
/// host that re-runs a failing check with recording on gets its tape. Off
/// (the default) it does nothing, so a plain run formats nothing. Unit is
/// skipped, so a call made for its effect stays silent, and nothing reaches
/// the out sink.
/// r[impl lina.echo]
fn echo<'gc>(ctx: Ctx<'gc>, val: anon::T<'gc>) -> Result<(), RtErr> {
    crate::std_lib::child::echo(ctx, val.0);
    let echoes = ctx.fixture::<Echoes>();
    if !echoes.on.get() || matches!(val.0, Val::Null) {
        return Ok(());
    }
    if let Some(loc) = ctx.fixture::<DebugInfo>().top_loc() {
        // A value heavier than the host's limit is bulk data: its echo is a
        // stub, and nothing here walks its items.
        // r[impl lina.echo.heavy]
        let max = echoes.max_items.get();
        if max != 0 && val.0.holds_more_than(max) {
            let text = match val.0 {
                Val::Array(a) => format!("[… {} items]", a.0.borrow().len()),
                Val::IntArray(a) | Val::FloatArray(a) => format!("[… {} items]", a.0.borrow().len()),
                Val::Dict(d) => format!("{{… {} entries}}", d.0.borrow().len()),
                _ => "…".to_string(),
            };
            echoes.push(loc, text, vm::Inspect::Other);
            return Ok(());
        }
        // r[impl lina.echo.unit]
        let text = match ctx.fixture::<PrintDims>().shown(loc) {
            Some(shown) => shown_text(ctx, val.0, &shown)?,
            None => match shaped_at(ctx, Some(loc), val.0, true) {
                Some(text) => text?,
                None => format!("{}{}", ctx.display(val.0)?, unit_suffix(ctx, Some(loc))),
            },
        };
        echoes.push(loc, text, ctx.inspect(val.0));
    }
    Ok(())
}

/// An echo of a quantity in the unit the program wrote for it: `12 lb`, a list
/// as `[12, 8, 3] lb`, a grouped result (`sum_by`) as `{grain : 15, veg : 3} lb`.
/// Anything else falls back to the plain display with the unit appended.
fn shown_text<'gc>(ctx: Ctx<'gc>, v: Val<'gc>, shown: &shared::units::Shown) -> Result<String, RtErr> {
    use shared::units::shown_number;
    let num = |x: f64| shown_number(x / shown.scale);
    let unit = &shown.name;
    if !shown.list {
        if let Some(x) = v.as_float() {
            return Ok(format!("{} {unit}", num(x)));
        }
        // a `dec` quantity is already in the page's unit (r[impl lina.dec.units])
        if let Val::Dec(d) = v {
            return Ok(format!("{d} {unit}"));
        }
    } else if let Some(d) = v.as_dict() {
        let pairs: Vec<(String, Val<'gc>)> =
            d.0.borrow().iter().map(|(k, x)| (vm::key_label(k), *x)).collect();
        let mut parts = Vec::with_capacity(pairs.len());
        for (k, x) in pairs {
            match x.as_float() {
                Some(f) => parts.push(format!("{k}: {}", num(f))),
                None => parts.push(format!("{k}: {}", ctx.display(x)?)),
            }
        }
        return Ok(format!("{{{}}} {unit}", parts.join(", ")));
    } else if let Ok(xs) = <Vec<f64> as vm::conversion::LinaType>::from_value(ctx, v) {
        let parts: Vec<String> = xs.into_iter().map(num).collect();
        return Ok(format!("[{}] {unit}", parts.join(", ")));
    }
    Ok(format!("{} {unit}", ctx.display(v)?))
}

/// The elements of a list as numbers, for the aggregates below; `what` names
/// the caller in the error a non-number raises.
fn numbers<'gc>(xs: &[anon::T<'gc>], what: &str) -> Result<(Vec<f64>, bool), RtErr> {
    let mut out = Vec::with_capacity(xs.len());
    let mut ints = true;
    for x in xs {
        match x.0 {
            Val::Int(i) => out.push(i as f64),
            Val::Float(f) => {
                ints = false;
                out.push(f)
            }
            _ => {
                return Err(RtErr::InvalidArgument(format!(
                    "`{what}` works on numbers, and this list holds something else"
                )));
            }
        }
    }
    Ok((out, ints))
}

#[native]
#[effects()]
/// Adds up a list of numbers. A list of quantities sums in their unit, so
/// `sum([12lb, 8lb])` is `20lb`; an empty list sums to `0`.
///
/// ```lina
/// let qty = [12lb, 8lb, 3lb];
/// let total = sum(qty); // 23 lb
/// ```
/// r[impl lina.agg.free]
fn sum<'gc>(xs: Vec<anon::T<'gc>>) -> Result<anon::T<'gc>, RtErr> {
    Ok(anon::Anon(sum_vals(&xs, "sum")?))
}

fn sum_vals<'gc>(xs: &[anon::T<'gc>], what: &str) -> Result<Val<'gc>, RtErr> {
    let (ns, ints) = numbers(xs, what)?;
    Ok(if ints && !ns.is_empty() {
        Val::Int(ns.iter().map(|n| *n as i64).sum())
    } else {
        Val::Float(crate::fsum(ns.iter().copied()))
    })
}

#[native]
#[effects()]
/// The mean of a list of numbers, in the list's unit. An empty list has no
/// mean and raises.
///
/// ```lina
/// let price = [1.10usd, 1.40usd, 0.90usd];
/// let typical = avg(price)!; // 1.1333 usd
/// ```
/// r[impl lina.agg.free]
fn avg<'gc>(xs: Vec<anon::T<'gc>>) -> Result<Raisable<f64>, RtErr> {
    let (ns, _) = numbers(&xs, "avg")?;
    if ns.is_empty() {
        return Ok(Raisable::Raised("avg of no values".into()));
    }
    Ok(Raisable::Ok(crate::fsum(ns.iter().copied()) / ns.len() as f64))
}

#[native]
#[effects()]
/// How many: the number of `true`s in a list of `bool`s, otherwise the
/// list's length.
///
/// ```lina
/// let low = [true, false, true];
/// let n = count(low);        // 2
/// let rows = count(["a", "b"]); // 2
/// ```
/// r[impl lina.agg.free]
fn count<'gc>(xs: Vec<anon::T<'gc>>) -> i64 {
    count_vals(&xs)
}

fn count_vals<'gc>(xs: &[anon::T<'gc>]) -> i64 {
    if !xs.is_empty() && xs.iter().all(|x| matches!(x.0, Val::Bool(_))) {
        xs.iter().filter(|x| matches!(x.0, Val::Bool(true))).count() as i64
    } else {
        xs.len() as i64
    }
}

/// `vals` bucketed by the text of the matching `keys` entry, in the order each
/// key first appears.
fn groups<'gc>(
    ctx: Ctx<'gc>,
    vals: &[anon::T<'gc>],
    keys: &[anon::U<'gc>],
    what: &str,
) -> Result<Vec<(String, Vec<anon::T<'gc>>)>, RtErr> {
    if vals.len() != keys.len() {
        return Err(RtErr::InvalidArgument(format!(
            "`{what}` needs a key per value: {} values, {} keys",
            vals.len(),
            keys.len()
        )));
    }
    let mut out: Vec<(String, Vec<anon::T<'gc>>)> = Vec::new();
    for (v, k) in vals.iter().zip(keys) {
        let k = ctx.to_string(k.0)?;
        match out.iter_mut().find(|(g, _)| *g == k) {
            Some((_, xs)) => xs.push(*v),
            None => out.push((k, vec![*v])),
        }
    }
    Ok(out)
}

fn group_map<'gc>(ctx: Ctx<'gc>, rows: Vec<(String, Val<'gc>)>) -> vm::Dict<'gc> {
    let mut map = vm::DictMap::new();
    for (k, v) in rows {
        map.insert(ctx.intern(&k), v);
    }
    ctx.new_dict(map)
}

fn group_dict<'gc>(ctx: Ctx<'gc>, rows: Vec<(String, Val<'gc>)>) -> anon::StrDictOf<'gc, 0> {
    anon::StrDictOf(group_map(ctx, rows))
}

/// A grouped result whose values are all of one primitive type (`count_by` is
/// `{int}`, `avg_by` is `{float}`), kept in key order — a `HashMap` would lose it.
struct Grouped<'gc, const FLOAT: bool>(vm::Dict<'gc>);

impl<'gc, const FLOAT: bool> vm::conversion::LinaType<'gc> for Grouped<'gc, FLOAT> {
    fn lina_ty(_: &vm::Registry) -> Option<shared::Ty> {
        Some(shared::Ty::dict(if FLOAT { shared::Ty::Float } else { shared::Ty::Int }))
    }
    fn from_value(_ctx: Ctx<'gc>, v: Val<'gc>) -> Result<Self, vm::conversion::TypeError> {
        v.as_dict().map(Grouped).ok_or_else(|| vm::conversion::TypeError {
            expected: "dict".into(),
            got: format!("{v:?}"),
        })
    }
    fn into_value(self, _ctx: Ctx<'gc>) -> Val<'gc> {
        Val::Dict(self.0)
    }
}

#[native]
#[effects()]
/// `sum` per group: `vals` added up for each distinct entry of `keys` (its
/// text), in the order the keys first appear. Quantities keep their unit.
///
/// ```lina
/// let qty = [12lb, 8lb, 3lb];
/// let kind = ["grain", "bean", "grain"];
/// let by_kind = sum_by(qty, kind); // {grain : 15, bean : 8} lb
/// ```
/// r[impl lina.agg.by]
fn sum_by<'gc>(
    ctx: Ctx<'gc>,
    vals: Vec<anon::T<'gc>>,
    keys: Vec<anon::U<'gc>>,
) -> Result<anon::StrDictOf<'gc, 0>, RtErr> {
    let mut rows = Vec::new();
    for (k, xs) in groups(ctx, &vals, &keys, "sum_by")? {
        rows.push((k, sum_vals(&xs, "sum_by")?));
    }
    Ok(group_dict(ctx, rows))
}

#[native]
#[effects()]
/// `avg` per group, like [`sum_by`](#sum_by). Every group has at least one
/// value, so no group raises.
/// r[impl lina.agg.by]
fn avg_by<'gc>(
    ctx: Ctx<'gc>,
    vals: Vec<anon::T<'gc>>,
    keys: Vec<anon::U<'gc>>,
) -> Result<Grouped<'gc, true>, RtErr> {
    let mut rows = Vec::new();
    for (k, xs) in groups(ctx, &vals, &keys, "avg_by")? {
        let (ns, _) = numbers(&xs, "avg_by")?;
        rows.push((k, Val::Float(crate::fsum(ns.iter().copied()) / ns.len() as f64)));
    }
    Ok(Grouped(group_map(ctx, rows)))
}

#[native]
#[effects()]
/// `count` per group, like [`sum_by`](#sum_by): the `true`s among each
/// group's `bool`s, otherwise how many values the group has.
/// r[impl lina.agg.by]
fn count_by<'gc>(
    ctx: Ctx<'gc>,
    vals: Vec<anon::T<'gc>>,
    keys: Vec<anon::U<'gc>>,
) -> Result<Grouped<'gc, false>, RtErr> {
    let rows = groups(ctx, &vals, &keys, "count_by")?
        .into_iter()
        .map(|(k, xs)| (k, Val::Int(count_vals(&xs))))
        .collect();
    Ok(Grouped(group_map(ctx, rows)))
}

#[native]
fn __contract_fail<'gc>(
    ctx: Ctx<'gc>,
    msg: Option<anon::T<'gc>>,
    got: Option<anon::T<'gc>>,
) -> Result<NeverReturn, RtErr> {
    let mut text = match msg {
        Some(msg) => ctx.to_string(msg.0)?,
        None => "contract failed".to_string(),
    };
    // the value that broke the check, when the check has one -- the length that
    // arrived against the one that was pinned, say
    if let Some(got) = got {
        text = format!("{text}, got {}", ctx.to_string(got.0)?);
    }
    Err(RtErr::Contract(text))
}

#[native]
#[effects()]
/// Internal: records the active input counterexample witness while an `ensures`
/// property-test check calls a function, so a trapping postcondition names both the
/// failing inputs and the returned value.
fn __ensures_witness<'gc>(ctx: Ctx<'gc>, witness: String) {
    *ctx.fixture::<vm::fixtures::EnsuresWitness>()
        .current
        .borrow_mut() = witness;
}

#[native]
#[effects()]
/// Internal: raises [`RtErr::PostconditionFailed`] with `spec_ref` and backtrace when
/// a non-discharged `ensures` postcondition fails at runtime (r[impl lina.contract.ensures]).
fn __ensures_fail<'gc>(
    ctx: Ctx<'gc>,
    fn_name: String,
    predicate: String,
    got: anon::T<'gc>,
) -> Result<NeverReturn, RtErr> {
    let got_text = ctx.to_string(got.0)?;
    let witness_str = ctx
        .fixture::<vm::fixtures::EnsuresWitness>()
        .current
        .borrow_mut()
        .drain(..)
        .collect::<String>();
    let witness = (!witness_str.is_empty()).then_some(witness_str);
    Err(RtErr::PostconditionFailed {
        fn_name,
        predicate,
        got: got_text,
        witness,
        spec_ref: "lina.contract.ensures",
    })
}

#[native]
#[effects(io)]
/// Prints `value` to standard output in its debug form, then returns it. The line starts with
/// `dbg value:`, and strings keep their quotes.
///
/// Since it returns its argument, `dbg` can wrap any expression without changing the result:
///
/// ```lina
/// let total = dbg(2 + 3) * 10; // prints `dbg value: 5`, and total is 50
/// let name = dbg("ada");       // prints `dbg value: "ada"`
/// ```
fn dbg<'gc>(ctx: Ctx<'gc>, val: anon::T<'gc>) -> Result<anon::T<'gc>, RtErr> {
    let loc = ctx.fixture::<DebugInfo>().top_loc();
    let text = match shaped_at(ctx, loc, val.0, true) {
        Some(shown) => format!("dbg value: {}", shown?),
        None => format!("dbg value: {}{}", ctx.display(val.0)?, unit_suffix(ctx, loc)),
    };
    output(ctx, "dbg", val.0, &text, None);
    if let Some(loc) = loc {
        ctx.fixture::<Prints>().push(loc, text);
    }
    Ok(val)
}

#[native]
#[effects()]
/// One operand of a failing `check`/`assert!`, recorded for the host:
/// the assert desugar emits this call inside the failure branch — once
/// per operand, just before `panic` unwinds — so a check runner shows
/// the values the message names, an inspectable example object rather
/// than text alone. One call per operand, not one `[…]` argument list:
/// each call keeps the operand's own type where a list would force them
/// to share one. The value lands as its `Inspect` tree plus a live
/// handle a host can draw through (see `Witnesses`). Not for user code;
/// the `__` marks it internal.
fn __check_operand<'gc>(ctx: Ctx<'gc>, val: anon::T<'gc>) -> Result<(), RtErr> {
    let loc = ctx.fixture::<DebugInfo>().top_loc();
    ctx.fixture::<Witnesses>()
        .push(loc, ctx.inspect(val.0), ctx.stash(val.0));
    Ok(())
}

#[native]
#[effects()]
/// A `check` inside a block failed: `name` is the check's source text (its
/// entry in the run's check list), `within` the enclosing `fn`'s name (empty
/// at the top level), `message` what the failure says. The run goes on; the
/// check's entry and the test that ran it report the failure
/// (r[impl check.block]). Not for user code; the `check` desugar calls it.
fn __check_miss<'gc>(ctx: Ctx<'gc>, name: &str, within: &str, message: &str) -> Result<(), RtErr> {
    let message = if within.is_empty() {
        message.to_string()
    } else {
        format!("in {within}: {message}")
    };
    ctx.fixture::<BlockChecks>().miss(name, message);
    Ok(())
}

#[native]
#[effects()]
/// A `check` inside a block ran (r[impl check.block.unreached]): its entry
/// then reports pass or fail, never "not reached". Not for user code; the
/// `check` desugar calls it.
fn __check_hit<'gc>(ctx: Ctx<'gc>, name: &str) -> Result<bool, RtErr> {
    if !crate::std_lib::child::checks_enabled(ctx) {
        return Ok(false);
    }
    ctx.fixture::<BlockChecks>().hit(name);
    Ok(true)
}

#[native]
#[effects()]
/// The entry of a `check` inside a block: `true` when every run of it
/// passed (or none ran), else the first failure as a panic
/// (r[impl check.block]). Not for user code; the `check` desugar registers
/// it.
fn __check_verdict<'gc>(ctx: Ctx<'gc>, name: &str) -> Result<bool, RtErr> {
    match ctx.fixture::<BlockChecks>().verdict(name) {
        Some(message) => Err(RtErr::Custom(format!("panic: {message}"))),
        None => Ok(true),
    }
}

#[native]
#[effects()]
/// An f-string hole inside `impl Show for T`'s `show`: rendered with `T`'s
/// `show` held off, so a `T` (`self` or another) writes its built-in form
/// (r[impl lina.show.self]). `adt` is `T`'s adt index. Not for user code.
fn __shown_as<'gc>(ctx: Ctx<'gc>, val: anon::T<'gc>, shape: i64, adt: i64) -> Result<String, RtErr> {
    let shapes = ctx.fixture::<DisplayShapes>();
    let shape = shapes.hole(shape as usize);
    let body = shapes.show_bodies.borrow().get(adt as usize).copied().flatten();
    let calls = ctx.fixture::<vm::fixtures::ShowCalls>();
    if let Some(b) = body {
        calls.running.borrow_mut().push(b);
    }
    let out = ctx.render_shaped(val.0, &shape, false);
    if body.is_some() {
        calls.running.borrow_mut().pop();
    }
    out
}

#[native]
#[effects()]
/// An f-string hole whose static shape says more than its value: a tuple's
/// parentheses, a quantity's unit (`f"{w}"` with `w = 3.5px` gives
/// `3.5 px`). `shape` indexes the program's hole shapes. Not for user code;
/// the compiler calls it (r[impl lina.display.one]).
fn __shown<'gc>(ctx: Ctx<'gc>, val: anon::T<'gc>, shape: i64) -> Result<String, RtErr> {
    let shape = ctx.fixture::<DisplayShapes>().hole(shape as usize);
    ctx.render_shaped(val.0, &shape, false)
}

#[native]
#[effects()]
/// A quantity as a failing check names it: `value` (in base units) shown
/// in a unit `scale` base units large and called `name`, written as a
/// literal (`20px`), so both sides of `20px == 30px` read the same way
/// as the code. Not for user code; the compiler calls it
/// (r[impl check.report.units]).
fn __in_unit<'gc>(ctx: Ctx<'gc>, val: anon::T<'gc>, scale: f64, name: &str) -> Result<String, RtErr> {
    if let Some(x) = val.0.as_float() {
        return Ok(format!("{}{name}", shared::units::shown_number(x / scale)));
    }
    if let Val::Dec(d) = val.0 {
        return Ok(format!("{d}{name}"));
    }
    let shown = shared::units::Shown { name: name.to_string(), scale, list: false };
    shown_text(ctx, val.0, &shown)
}

/// Lexicographic order over plain values: numbers by value (an `int` against a `float` too,
/// two floats in the IEEE total order), strings by code point, `false` before `true`, `null`
/// first, and lists, tuples and struct fields item by item, a shorter prefix first. Backs
/// `sorted`, `max` and `min` on a list of tuples (`lina.list.tuple-ord`) and a tuple key of
/// `sorted_by`, `max_by` and `min_by` (`lina.list.tuple-key`).
// r[impl lina.list.tuple-ord]
#[native]
fn __val_cmp<'gc>(a: vm::anon::T<'gc>, b: vm::anon::T<'gc>) -> i64 {
    match val_order(a.0, b.0) {
        std::cmp::Ordering::Less => -1,
        std::cmp::Ordering::Equal => 0,
        std::cmp::Ordering::Greater => 1,
    }
}

fn val_order<'gc>(a: Val<'gc>, b: Val<'gc>) -> std::cmp::Ordering {
    use std::cmp::Ordering;
    let num = |v: &Val| match v {
        Val::Int(i) => Some(*i as f64),
        Val::Float(f) => Some(*f),
        _ => None,
    };
    let rank = |v: &Val| match v {
        Val::Null => 0,
        Val::Bool(_) => 1,
        Val::Int(_) | Val::Float(_) => 2,
        Val::Str(_) => 3,
        Val::Array(_) | Val::IntArray(_) | Val::FloatArray(_) => 4,
        Val::Instance(_) | Val::InlineStruct(_) => 5,
        _ => 6,
    };
    match (&a, &b) {
        (Val::Int(x), Val::Int(y)) => x.cmp(y),
        (Val::Bool(x), Val::Bool(y)) => x.cmp(y),
        (Val::Str(x), Val::Str(y)) => x.as_str().cmp(y.as_str()),
        // floats in the IEEE total order (r[impl lina.float.total-order]); an
        // `int` against a `float` by value, and a `NAN` beside it in that order too
        (Val::Float(x), Val::Float(y)) => x.total_cmp(y),
        _ if num(&a).is_some() && num(&b).is_some() => {
            let (x, y) = (num(&a).unwrap(), num(&b).unwrap());
            x.partial_cmp(&y).unwrap_or_else(|| x.total_cmp(&y))
        }
        _ if a.is_seq() && b.is_seq() => {
            let (n, m) = (a.seq_len().unwrap_or(0), b.seq_len().unwrap_or(0));
            for i in 0..n.min(m) {
                let o = val_order(
                    a.seq_get(i).unwrap_or(Val::Null),
                    b.seq_get(i).unwrap_or(Val::Null),
                );
                if o != Ordering::Equal {
                    return o;
                }
            }
            n.cmp(&m)
        }
        (Val::Instance(x), Val::Instance(y)) => {
            let xs: Vec<Val> = x.0.borrow().fields.iter().copied().collect();
            let ys: Vec<Val> = y.0.borrow().fields.iter().copied().collect();
            for (p, q) in xs.iter().zip(&ys) {
                let o = val_order(*p, *q);
                if o != Ordering::Equal {
                    return o;
                }
            }
            xs.len().cmp(&ys.len())
        }
        _ => rank(&a).cmp(&rank(&b)),
    }
}
