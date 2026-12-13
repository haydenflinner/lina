use crate::test_runner;

// a quantity is a float in base units; `to` reads it back in any unit of the same kind
test_run!(
    // r[verify lina.unit.literal]
    unit_literals_are_base_unit_floats,
    "",
    "25kW.to(\"W\")" => "25000.0",
    "(25kW * 4h).to(\"kWh\")" => "100.0",
    "(25kW * 4h).to(\"J\")" => "360000000.0",
    "(0.14usd/kWh * 100kWh).to(\"usd\")" => "14.0",
    "90deg.to(\"rad\") > 1.57" => "true",
    "((6pct * 200.0) * 100.0).round()" => "1200.0",
    "(0.7prob * 100.0).round()" => "70.0",
    "(25bp * 200.0 * 100.0).round()" => "50.0",
    "(2.2logit > 2.0 && 2.2logit < 2.5)" => "true",
    "(3km / 2h).to(\"m/s\") < 0.42" => "true",
    "5kW.to(\"W\") == 5000.0" => "true",
);

test_run!(
    quantities_flow_through_functions,
    "fn energy(p: kW, t: h) -> kWh { p * t }
     fn cost(e: kWh, price: usd/kWh) -> usd { e * price }
     struct Plan { load: kW, tariff: usd/kWh }
     const LOAD = 25kW
     let plan = Plan { load = LOAD, tariff = 0.14usd/kWh };",
    "cost(energy(plan.load, 8h), plan.tariff).to(\"usd\") < 28.01" => "true",
    "cost(energy(plan.load, 8h), plan.tariff).to(\"usd\") > 27.99" => "true",
    "(plan.load * 2.0).to(\"kW\")" => "50.0",
);

// `x.to(unit)`: a literal unit the checker knows can't raise — plain `float`.
// A computed unit string keeps the honest `float!` — `?`/`absolve`/`!` apply.
test_run!(
    // r[verify lina.unit.to]
    to_returns_plain_float_for_literal_units,
    "let u = \"W\";
     let bad = \"watt?\";",
    "25kW.to(\"W\")" => "25000.0",
    "25kW.to(u)!" => "25000.0",
    "25kW.to(bad) absolve |_| -1.0" => "-1.0",
);

// `x.to(1unit)`: the argument itself is a quantity and `to` divides by its scale —
// the whole unit grammar (`deg/s`, `usd/kWh`) without a string. A literal quantity
// proves the same non-raising `float`; a computed one stays `float!`.
test_run!(
    // r[verify lina.unit.to]
    to_accepts_a_quantity_unit,
    "let deg_s = 1deg/s;",
    "90deg.to(1deg)" => "90.0",
    "(1turn / 1s).to(1deg/s)" => "360.0",
    "(0.14usd/kWh * 100kWh).to(1usd)" => "14.0",
    "(3km / 2h).to(1m/s) < 0.42" => "true",
    "(1turn / 1s).to(deg_s)!" => "360.0",
);

// r[verify lina.unit.constant]
// a bare unit name is the quantity `1` of it: `kWh` reads `1kWh`, so `e / kWh` is
// the conversion, `e.to(kWh)` its friendly spelling, and `deg / s`, `usd / kWh`,
// `2.5 * m` compose through ordinary quantity arithmetic. Everything declared —
// bindings, natives, pacts — shadows the fallback.
test_run!(
    unit_names_are_constants,
    "const RATE = 720deg/s;",
    "(25kW * 4h).to(kWh)" => "100.0",
    "(25kW * 4h) / kWh" => "100.0",
    "(1turn / 1s).to(deg/s)" => "360.0",
    "((1turn / 1s) / (deg/s))" => "360.0",
    "(0.14usd/kWh * 100kWh) / usd" => "14.0",
    "((0.14usd/kWh).to(usd/kWh) - 0.14).abs() < 1e-12" => "true",
    "(2.5 * m).to(cm)" => "250.0",
    "(deg / s == 1deg / 1s)" => "true",
    "(kWh == 1kWh)" => "true",
    "pct == 0.01" => "true",
    "RATE.to(deg/s)" => "720.0",
    "{ let u = kWh; (25kW * 4h).to(u)! }" => "100.0",
    "(m * m).to(m*m)" => "1.0",
);

#[test]
fn unit_constants_are_checked_and_shadowable() {
    // the fallback still knows the dimension: wrong-kind conversions fail
    rejected("let a = 5kW.to(s);", "cannot express");
    rejected("let a = 5s + m;", "cannot add");
    // units are constants: you can read them but not write them
    rejected("m = 5;", "defined as a constant");
    // declared bindings shadow unit names everywhere
    test_runner::try_execute("let m = 5; let a = m;").unwrap();
    test_runner::try_execute("let s = \"secs\"; let a = s;").unwrap();
    test_runner::try_execute("fn f(s: int) -> int { s + 1 }\nlet a = f(1);").unwrap();
    test_runner::try_execute("for m in [1, 2] { m * 2; };").unwrap();
}

// r[verify lina.unit.angle]
// r[verify lina.unit.trig]
test_run!(
    angles_are_a_dimension,
    "",
    "(90deg.to(\"rad\") * 2.0 - std::math::PI).abs() < 1.0e-12" => "true",
    "(0.5turn.to(\"deg\") - 180.0).abs() < 1.0e-9" => "true",
    "(100grad.to(\"deg\") - 90.0).abs() < 1.0e-9" => "true",
    "(60arcmin.to(\"deg\") - 1.0).abs() < 1.0e-9" => "true",
    "(3600arcsec.to(\"deg\") - 1.0).abs() < 1.0e-9" => "true",
    "(1000mrad.to(\"rad\") - 1.0).abs() < 1.0e-9" => "true",
    // same unit spelled two ways
    "(1rev.to(\"deg\") - 360.0).abs() < 1.0e-9" => "true",
    "(200gon.to(\"turn\") - 0.5).abs() < 1.0e-9" => "true",
    // trig eats angles and plain radians alike; inverses give angles back
    "((90deg).sin() - 1.0).abs() < 1.0e-12" => "true",
    "(std::math::PI / 2.0).sin() - (90deg).sin()" => "0.0",
    "(1.0).atan2(0.0).to(\"deg\") - 90.0" => "0.0",
    "(0.0).asin().to(\"deg\")" => "0.0",
    // angles compose: add across units, divide by time for angular velocity
    "(90deg + 0.25turn).to(\"deg\")" => "180.0",
    "(90deg + 0.25turn).to(\"turn\")" => "0.5",
    "((1turn / 1s) * 2s).to(\"deg\")" => "720.0",
);

// r[verify lina.unit.trig]
test_run!(
    angles_mix_with_plain_numbers_as_radians,
    "let theta = 0.0;
     theta = theta + (1.0).atan2(0.0);
     let as_float: float = 90deg;",
    // `theta + atan2(..)` stays a plain radian count — no `.to("rad")` needed
    "(theta - std::math::PI / 2.0).abs() < 1.0e-12" => "true",
    "as_float > 1.5" => "true",
    "90deg + 0.5 > 2.0" => "true",
    "1.57 < 90deg" => "true",
    "(if true { 1.0 } else { 90deg }) > 0.9" => "true",
);

// r[verify lina.unit.trig]
test_run!(
    math_constants_are_angles,
    "let theta = std::math::PI;",
    // `theta = PI` stays an angle — `.to("deg")` reads it back
    "theta.to(\"deg\") - 180.0" => "0.0",
    "std::math::TAU.to(\"turn\") - 1.0" => "0.0",
    "(2.0 * std::math::PI - std::math::TAU).abs() < 1.0e-12" => "true",
    "theta + 1.0 > std::math::PI" => "true",
);

fn rejected(src: &str, needle: &str) {
    let err = test_runner::try_execute(src).expect_err(&format!("`{src}` should be rejected"));
    let text = format!("{err:?}");
    assert!(
        text.contains(needle),
        "`{src}`: expected `{needle}` in:\n{text}"
    );
}

// r[verify lina.unit.dimension]
#[test]
fn nonsense_arithmetic_is_rejected() {
    rejected("let a = 5kW + 3s;", "cannot add");
    rejected("let a = 5kW - 3s;", "cannot subtract");
    rejected("let a = 5kW > 3s;", "cannot order");
    rejected("let a = 5kW == 3m;", "cannot compare");
    rejected("let a = [5kW, 3s];", "a list mixes");
    rejected("let a = if true { 5kW } else { 3s };", "branches disagree");
    // rad mixes with plain numbers only — a quantity still clashes
    rejected("let a = 90deg + 3px;", "cannot add");
    rejected("let a = 90deg == 3s;", "cannot compare");
    // inside an f-string interpolation too
    rejected("let a = f\"{5kW + 3s}\";", "cannot add");
}

#[test]
fn null_list_items_preserve_units() {
    rejected("let a: [s?] = [null, 12usd];", "declared type doesn't match");
    rejected("let a = [500ms, null, 12usd];", "a list mixes");
}

test_run!(
    optional_time_list_accepts_milliseconds,
    "let a: [s?] = [null, 500ms];",
    "a[0] == null" => "true",
    "(a[1] ?? 0s).to(\"s\")" => "0.5",
);

// r[verify lina.unit.graphics]
#[test]
fn mismatches_name_the_written_unit() {
    // `5ft` says `ft`, not the coherent `m`
    rejected(
        "let a = 2px + 5ft;",
        "cannot add pixels (px) and length (ft)",
    );
    rejected(
        "let a = 5kWh == 3usd;",
        "cannot compare energy (kWh) and money (usd)",
    );
    // a computed value still falls back to the coherent unit
    rejected("let x = 5s * 2; let a = x + 3m;", "time (s)");
    // a negated literal keeps its written unit too
    rejected("let a = 2px + -5ft;", "length (ft)");
}

// r[verify lina.unit.declared]
// r[verify lina.unit.to]
#[test]
fn declared_dimensions_are_enforced() {
    // a plain float is dimensionless: a power isn't one
    rejected("let a: float = 5kW;", "declared type doesn't match");
    rejected(
        "fn f(x: float) -> float { x }\nlet a = f(5kW);",
        "argument `x` of `f`",
    );
    rejected(
        "fn f(p: kW) -> kW { p }\nlet a = f(5s);",
        "argument `p` of `f`",
    );
    rejected("fn f(p: kW) -> s { p }", "returns the wrong dimension");
    rejected("struct S { p: kW }\nlet a = S { p = 5s };", "field `p`");
    rejected("let a: kW = 5.0;", "declared type doesn't match");
    rejected("let a = 5kW;\nlet b = a.to(\"s\");", "cannot express");
    // `to` with a quantity argument divides, so it must measure the same thing
    rejected("let a = 5kW.to(1s);", "cannot express");
    rejected("let a = 5kW.to(1deg);", "cannot express");
    rejected("let a = 5.0.to(1deg);", "cannot express");
    // r[verify lina.unit.trig]
    rejected("let a = 5kW.sin();", "needs an angle or a plain number");
    rejected("let a = 5kW.asin();", "needs a plain number");
    rejected("let a = (1.0px).atan2(1.0);", "same dimension");
    rejected("let a = 5m.sqrt();", "square root");
}

// r[verify lina.lit.validate]
#[test]
fn unknown_units_are_named() {
    // a lone unknown name is just an unknown type, as ever
    rejected("fn f(x: bogus) {}", "bogus");
    rejected("fn f(x: m/bogus) {}", "isn't a unit");
}

#[test]
fn plain_numbers_scale_and_units_combine() {
    let fine = [
        "let a = 2.0 * 5kW;",
        "let a = 5kW / 2;",
        "let a: kWh = 5kW * 2h;",
        "let a: usd = 2kWh * 0.14usd/kWh;",
        "let a: m = (3m * 3m / 1m) + 2m;",
        "let a: m = (4m * 4m).sqrt();",
        "let a = 5kW > 0;",
        "let a = 5kW * 0 == 0;",
        "let a: float = 5kW / 2kW;",
        "let a: kW = 5kW.abs().max(2kW).min(9kW);",
        "let a: usd/kWh = 1usd / 1kWh;",
        "let a: m/s^2 = 9.81m / 1s / 1s;",
        // untyped code is unaffected
        "fn f(x: float) -> float { x * 2.0 } let a = f(3.0);",
        "let a = [1.0, 2.0].sum();",
    ];
    for src in fine {
        test_runner::try_execute(src).unwrap_or_else(|e| panic!("`{src}` should pass: {e:?}"));
    }
}

#[test]
fn a_declared_type_named_like_a_unit_wins() {
    // programs that already have a `struct W` keep it
    test_runner::try_execute(
        "struct W { x: int }\nfn f(w: W) -> int { w.x }\nlet a = f(W { x = 1 });",
    )
    .unwrap();
}

// ---- intervals keep their units

test_run!(
    interval_arithmetic_carries_units,
    "fn saved() -> Interval<usd> { Interval::pm(30000.0usd, 0.1) * 1.0 }
     let g = Interval::pm(2kW, 0.5) * Interval::pm(4h, 0.25);",
    "saved().lo.to(\"usd\")" => "27000.0",
    "g.mid.to(\"kWh\")" => "8.0",
    "g.hi.to(\"kWh\") > 11.2" => "true",
    "(g * 2.0).width().to(\"kWh\") > 0.0" => "true",
);

#[test]
fn intervals_are_dimension_checked() {
    let fine = [
        "let a: Interval<kW> = Interval::pm(5kW, 0.1);",
        "let a: Interval<kWh> = Interval::pm(5kW, 0.1) * Interval::pm(2h, 0.1);",
        "let a: Interval<usd> = Interval::span(1usd, 3usd) + 2usd;",
        "let a: kW = Interval::pm(5kW, 0.1).hi;",
        "let a: kW = Interval::pm(5kW, 0.1).sample(0.5);",
        "let a = Interval::pm(5kW, 0.1) < 9kW;",
        "let a: Interval<m> = Interval::of(1m, 2m, 4m);",
        // an unannotated Interval is unchecked, as ever
        "let a = Interval::pm(10.0, 0.1) + Interval::pm(3.0, 0.1);",
    ];
    for src in fine {
        test_runner::try_execute(src).unwrap_or_else(|e| panic!("`{src}` should pass: {e:?}"));
    }
    rejected(
        "let a = Interval::pm(5kW, 0.1) + Interval::pm(3s, 0.1);",
        "cannot add",
    );
    rejected("let a = Interval::pm(5kW, 0.1) + 3s;", "cannot add");
    rejected(
        "let a: Interval<s> = Interval::pm(5kW, 0.1);",
        "declared type doesn't match",
    );
    rejected(
        "let a: s = Interval::pm(5kW, 0.1).hi;",
        "declared type doesn't match",
    );
    rejected("let a = Interval::pm(5kW, 0.1) < 3s;", "cannot order");
    rejected("let a = Interval::span(1m, 2s);", "need the same dimension");
    rejected("let a = Interval::pm(5kW, 3s);", "plain fraction");
    rejected(
        "fn f(x: Interval<kW>) {}\nlet a = f(Interval::pm(5s, 0.1));",
        "argument `x` of `f`",
    );
}

// ---- data columns with units
#[cfg(feature = "dataframe")]
test_run!(
    pulled_columns_are_quantities,
    "use std::polars::*;
     let df = from_csv(\"month,kwh\\njan,7400\\nfeb,6900\\n\")!;
     let xs = df.pull_as(\"kwh\", \"kWh\")!;
     let total: kWh = xs.sum();",
    "total.to(\"kWh\")" => "14300.0",
    "xs[0].to(\"MJ\")" => "26640.0",
);

#[cfg(feature = "dataframe")]
#[test]
fn pulled_columns_are_dimension_checked() {
    let head = "use std::polars::*;\nlet df = from_csv(\"a,b\\n1,2\\n\")!;\n";
    let ok = format!(
        "{head}let e: kWh = df.pull_as(\"a\", \"kWh\")![0]; let p: [kW] = df.pull_as(\"b\", \"kW\")!;"
    );
    test_runner::try_execute(&ok).unwrap_or_else(|e| panic!("should pass: {e:?}"));
    rejected(
        &format!("{head}let t = df.pull_as(\"a\", \"kW\")![0] + 3s;"),
        "cannot add",
    );
    rejected(
        &format!("{head}let t = df.pull_as(\"a\", \"bogus\")!;"),
        "isn't a unit",
    );
    rejected(
        &format!("{head}let t: [s] = df.pull_as(\"a\", \"kW\")!;"),
        "declared type doesn't match",
    );
}

// ---- `.to_int()` keeps the unit ------------------------------------------------------
// `5.5kg.to_int()` is an `int` that still measures mass: a unit annotation accepts it
// (a quantity's number may be an `int` as well as a `float`), int's own `.to(unit)`
// reads it back in any unit of the same kind, and the dims pass still checks it.

test_run!(
    to_int_keeps_the_unit,
    "let q = 5.5kg.to_int();
     let x: kg = q;",
    "q" => "5",
    "x.to(\"g\")" => "5000.0",
    "q.to(\"kg\")" => "5.0",
    // a plain float's to_int is untouched -- still a dimensionless int
    "3.7.to_int() + 1" => "4",
);

#[test]
fn to_int_quantities_are_still_dimension_checked() {
    rejected("let a: s = 5.5kg.to_int();", "declared type doesn't match");
    rejected("let a = 5.5kg.to_int().to(\"s\");", "cannot express");
    rejected("let a = 5.5kg.to_int() + 3s;", "cannot add");
    // an int quantity can't smuggle into a plain `int` slot either
    rejected(
        "fn f(x: int) -> int { x }\nlet a = f(5.5kg.to_int());",
        "argument `x` of `f`",
    );
    // and a unit annotation still refuses a non-numeric rhs the ordinary way
    rejected("let a: kg = \"nope\";", "expected float but found str");
}

// ---- studio units: beats, measures, pitch, data --------------------------------------
// `beat` is musical time, a dimension apart from `s` until a tempo converts it; `meas`/
// `phrase`/`bpm`/`cpm` are the band-facing spellings and `st`/`oct` measure pitch. `b` is
// the bit — it never moonlights as a beat in real code, whatever the music strings say.

test_run!(
    studio_units,
    "",
    "4b.to(\"bit\")" => "4.0",
    "2meas.to(\"beat\")" => "8.0",
    "(1phrase).to(\"beat\")" => "16.0",
    "(120bpm * 30s).to(\"beat\")" => "60.0",
    "(30cpm * 1min).to(\"meas\")" => "30.0",
    "132bpm.to(\"beat/s\")" => "2.2",
    "(1oct).to(\"st\")" => "12.0",
    "(1KiB).to(\"bit\")" => "8192.0",
    "(1B).to(\"bit\")" => "8.0",
);

#[test]
fn studio_units_are_dimension_checked() {
    rejected("let a = 4beat + 2s;", "cannot add");
    rejected("let a = 120bpm + 2Hz;", "cannot add");
    rejected("let a = 4b + 2beat;", "cannot add");
    rejected("let a = 2meas + 3st;", "cannot add");
    rejected("let a: beat = 3s;", "declared type doesn't match");
    rejected("let a: Hz = 4b;", "declared type doesn't match");
}

// ---- `index`/`idx`: an `int` position into a collection -------------------
// Its own dimension, so a quantity can never pass for one -- but unlike every
// other unit it annotates as `int` (`xs[i]` needs one) and plain numbers
// interconvert freely (`i += 1`, `i < xs.len()`, `f(i)` with a plain `3`).

test_run!(
    // r[verify lina.unit.index]
    index_vars_behave_like_ints,
    "let xs = [\"a\", \"b\", \"c\"]
     let i: index = 1index
     let j: index = 0
     j += 1
     struct Cur { i: index, xs: [str] }
     let c = Cur { i = 2, xs = xs }",
    "xs[i]" => "\"b\"",
    "xs[0index]" => "\"a\"",
    "xs[0idx]" => "\"a\"",
    "xs[0_i]" => "\"a\"",
    "xs[2_i]" => "\"c\"",
    "c.xs[c.i]" => "\"c\"",
    // plain ints step, compare and bind as indexes
    "i + 1" => "2",
    "j" => "1",
    "i < xs.len()" => "true",
    // index arithmetic keeps the dim; a ratio of indexes is a plain number
    "(i * 2).to(\"idx\")" => "2.0",
    "i / i" => "1.0",
    // reading one back as a plain number
    "i.to(\"index\")" => "1.0",
);

test_run!(
    plain_numbers_convert_to_index,
    "fn at(xs: [int], i: index) -> int { xs[i] }
     let xs = [10, 20]
     let i: index = 0",
    "at(xs, 1)" => "20",
    "at(xs, 0index)" => "10",
    // `len()` is a plain int -- comparing against it is the point
    "at(xs, xs.len() - 1)" => "20",
    "if i == 0 { 1 } else { 0 }" => "1",
);

test_run!(
    subscript_suffix_is_the_index_unit,
    "let xs = [10, 20]
     let i: _i = 0_i
     let x_i = 5
     let _i = 99
     struct Cur { i: _i }",
    "i" => "0",
    "xs[1_i]" => "20",
    "i + 1_i" => "1",
    // `_i`/`x_i` as names are untouched — the suffix only rides numbers
    "x_i" => "5",
    "_i" => "99",
    // the dim is still `index` — `_i` is a spelling, not a new unit
    "i.to(\"index\")" => "0.0",
);

#[test]
fn index_never_mixes_with_quantities() {
    // a quantity literal isn't even an `int` -- the type check fires first
    rejected("let i: index = 5kg;", "expected int but found float");
    rejected("let i = 1index + 3px;", "cannot add");
    // `2s` isn't even an int -- the type check fires before the dim one
    rejected(
        "let i: index = 0;\ni += 2s;",
        "expected int but found float",
    );
    rejected("let i = 1index == 3usd;", "cannot compare");
    rejected("let i = [0index, 2m.to_int()];", "a list mixes");
    rejected("let a: index = 5kW;", "expected int but found float");
    rejected(
        "fn f(i: index) -> int { i }\nlet a = f(3px);",
        "expected int but found float",
    );
    // an int *quantity* passes the type check but is still not an index
    rejected(
        "fn f(i: index) -> int { i }\nlet a = f(3px.to_int());",
        "argument `i` of `f`",
    );
    rejected(
        "struct S { i: index }\nlet s = S { i = 2m };",
        "expected int but found float",
    );
    // an index can't flow into a quantity slot either
    rejected(
        "let i: index = 0;\nlet p: px = i;",
        "declared type doesn't match",
    );
}

#[test]
fn index_stays_int_or_nothing() {
    // `index` annotates as `int`: a float rhs is a type error, not a dim one
    rejected("let i: index = 1.5;", "expected int but found float");
    // and a fractional literal can't pretend -- `xs[2.5index]` is a float key
    rejected("let xs = [1];\nlet a = xs[2.5index];", "cannot be indexed");
}

// ---- integer units: `row`, `col`, `unit node: int;` ------------------------------------
// A grid position is a whole number in a unit of its own: `3row`, `2col`. Like `index`
// it is an `int` (`g.cells[r][c]` needs no unwrap) and a plain number mixes freely
// (`r + 1`, `r < rows`), but a `col` never sits in a `row` slot. Not axes: a row
// counts down a grid and never meets `px↑`.

const GRID: &str = "struct Grid { cells: [[int]] }
     fn cell(g: Grid, r: row, c: col) -> int { g.cells[r][c] }
     fn below(r: row) -> row { r + 1 }
     let g = Grid { cells = [[1, 2], [3, 4]] }
     let r = 0row
     let c: col = 1";

test_run!(
    // r[verify lina.unit.row-col] r[verify lina.unit.integer]
    row_and_col_index_a_grid,
    GRID,
    "cell(g, 0row, 1col)" => "2",
    "cell(g, r, c)" => "2",
    "cell(g, below(r), c)" => "4",
    "g.cells[1row][0col]" => "3",
    "g.cells[r][c]" => "2",
    // `~/` keeps the unit, so a halved row still fills a row slot
    "cell(g, 3row ~/ 2, c)" => "4",
    // a position shows as its number
    "f\"{below(r)}\"" => "\"1\"",
);

test_run!(
    // r[verify lina.unit.integer.plain]
    plain_numbers_mix_with_rows,
    GRID,
    // a plain number makes no claim, so it passes for either
    "cell(g, 1, 0)" => "3",
    "r + 1 < g.cells.len()" => "true",
    "{ let n: int = c; n }" => "1",
    "{ let k: row = 1; cell(g, k, c) }" => "4",
);

// r[verify lina.unit.integer.apart]
#[test]
fn row_and_col_never_meet() {
    let swapped = format!("{GRID}\nlet x = cell(g, 1col, 0row);");
    // one error names both slots and says to swap them (r[verify lina.unit.swapped])
    rejected(&swapped, "`r` and `c` look swapped");
    rejected(&swapped, "`r` takes row");
    rejected(&swapped, "swap the two arguments");
    rejected(
        &format!("{GRID}\nlet x = cell(g, 1col, 1col);"),
        "argument `r` of `cell`: expected row, found col",
    );
    rejected(
        &format!("{GRID}\nlet x = cell(g, 1col, 1col);"),
        "a row and a col never mix",
    );
    rejected("let a = 1row + 2col;", "cannot add");
    rejected("let a = 1row < 2col;", "cannot order");
    rejected("let a = [1row, 2col];", "a list mixes");
    rejected("let a: row = 2col;", "declared type doesn't match");
    rejected("let a: row = 2index;", "declared type doesn't match");
    rejected("let a = 1row + 3px.to_int();", "cannot add");
    rejected("fn f(i: index) -> int { i }\nlet a = f(2row);", "argument `i` of `f`");
    // a row is an `int`: a fractional one can't index
    rejected("let a: row = 1.5;", "expected int but found float");
}

// a swapped call of any two units reads the same way
// r[verify lina.unit.swapped]
#[test]
fn swapped_quantities_say_swap() {
    rejected(
        "fn cost(p: kW, t: h) -> kWh { p * t }\nlet a = cost(2h, 5kW);",
        "`p` and `t` look swapped",
    );
}

test_run!(
    // r[verify lina.unit.int-decl]
    a_page_declares_an_integer_unit,
    "unit node: int;
     unit edge: int;
     let names = [\"a\", \"b\", \"c\"]
     fn name(n: node) -> str { names[n] }
     let n = 2node",
    "name(n)" => "\"c\"",
    "name(n - 1)" => "\"b\"",
    "names[0node]" => "\"a\"",
    "name(1)" => "\"b\"",
);

// r[verify lina.unit.int-decl]
#[test]
fn declared_integer_units_stay_apart() {
    rejected("unit node: int; unit edge: int; let a = 1node + 1edge;", "cannot add");
    rejected(
        "unit node: int; unit edge: int; fn f(n: node) -> int { n }\nlet a = f(2edge);",
        "argument `n` of `f`: expected node, found edge",
    );
    rejected("unit node: int; let a: node = 1.5;", "expected int but found float");
    rejected("unit node: int;\nunit node;", "already declared as a different unit");
    rejected("unit node: int = 3row;", "is a unit of its own");
    rejected("unit node: float;", "takes `int`");
    rejected("unit row;", "builtin unit already");
}

// ---- user units: `unit` declarations -------------------------------------------------
// `unit tile;` claims a base dimension of its own -- a quantity that can't mix with `m`
// or `px` or `s`; `unit league = 3mi;` names a scale of units that already exist.
// Declarations are top-level statements and apply to the whole program.

test_run!(
    declared_units_carry_and_convert,
    "unit tile;
     unit league = 3mi;
     unit sprint = 2tile;
     unit dozen = 12;
     const W = 18tile;",
    "W" => "18.0",
    "(W + 2tile)" => "20.0",
    "(3league).to(\"mi\")" => "9.0",
    "((1league).to(\"m\") > 4828 && (1league).to(\"m\") < 4829)" => "true",
    "(W / 2.0).to(\"tile\")" => "9.0",
    "(1sprint).to(\"tile\")" => "2.0",
    // a custom unit converts between its own spellings
    "(9mi).to(\"league\")" => "3.0",
    "2dozen" => "24.0",
);

#[test]
fn declared_units_are_dimension_checked() {
    // two fresh dims don't mix, and neither mixes with builtins
    rejected(
        "unit tile; unit elixir; let a = 4tile + 2elixir;",
        "cannot add",
    );
    rejected("unit tile; let a = 4tile + 2px;", "cannot add");
    rejected("unit tile; let a = 4tile + 2.0;", "cannot add");
    rejected(
        "unit tile; let a: tile = 5px;",
        "declared type doesn't match",
    );
    rejected(
        "unit tile; let a: px = 5tile;",
        "declared type doesn't match",
    );
    rejected(
        "unit tile; fn f(x: tile) -> tile { x }\nlet a = f(3s);",
        "argument `x` of `f`",
    );
    // a derived unit is exactly its dimension
    rejected("unit league = 3mi; let a = 1league + 1s;", "cannot add");
    rejected("unit tile; let a = 2tile.to(\"px\");", "cannot express");
    rejected("unit tile; let a = 2tile.to(\"bogus\");", "isn't a unit");
}

#[test]
fn declared_units_flow_through_types() {
    let fine = [
        "unit tile; let a: tile = 18tile;",
        "unit tile; fn f(x: tile) -> tile { x * 2.0 }\nlet a = f(9tile);",
        "unit tile; struct S { w: tile }\nlet a = S { w = 3tile };",
        "unit tile; unit elixir; let a = 4tile / 2elixir;",
        "unit tile; let a: tile = (2tile * 3tile / 1tile);",
        // the same declaration twice is a no-op, not an error
        "unit tile;\nunit tile;\nlet a = 3tile;",
        // products and powers of customs
        "unit tile; let a: tile^2 = 3tile * 4tile;",
        "unit tile; let a = (3tile * 3tile).sqrt();",
        // custom spec spelled with `*` and `/` and `^`
        "unit speed = 1tile/s;\nunit tile;\nlet a = 3speed;",
        "unit tile;\nunit speed = 1tile/s;\nlet a = 3speed;",
        "unit tile;\nunit speed = 1 tile / s;\nlet a = 3speed;",
        "unit dozen = 12;\nlet a = 2dozen;",
    ];
    for src in fine {
        test_runner::try_execute(src).unwrap_or_else(|e| panic!("`{src}` should pass: {e:?}"));
    }
}

#[test]
fn declared_units_compose_in_derived_decls() {
    test_runner::try_execute("unit tile;\nunit speed = 1tile/s;\nlet a: speed = 3tile / 1s;")
        .unwrap();
    test_runner::try_execute("unit tile;\nunit room = 1tile*tile;\nlet a: room = 3tile * 2tile;")
        .unwrap();
}

#[test]
fn unit_decl_errors() {
    // builtins can't be redeclared
    rejected("unit m;", "builtin unit already");
    rejected("unit s = 2m;", "builtin unit already");
    // conflicting redeclarations
    rejected("unit tile; unit tile = 3m;", "already declared");
    rejected("unit tile = 3m; unit tile = 4m;", "already declared");
    // a bad spec is a bad spec
    rejected("unit tile = bogus;", "isn't a quantity");
    rejected("unit tile =;", "isn't a quantity");
    // only nine fresh dims fit
    rejected(
        "unit a; unit b2; unit c2; unit d2; unit e2; unit f2; unit g2; unit h2; unit i2;",
        "at most 8",
    );
    // not inside a block or an interpolation
    rejected("if true { unit tile; }", "top-level");
    rejected("fn f() { unit tile; }", "top-level");
}

#[test]
fn unit_keyword_stays_contextual() {
    // `unit` is still an ordinary name everywhere else
    let fine = [
        "let unit = 5; let a = unit + 1;",
        "fn unit(x: int) -> int { x } let a = unit(3);",
        "let unit = [1,2]; let a = unit[0];",
        "let unit = 4; unit = 5; let a = unit;",
    ];
    for src in fine {
        test_runner::try_execute(src).unwrap_or_else(|e| panic!("`{src}` should pass: {e:?}"));
    }
}

// ---- arrows on indexes: a position counted from an edge -----------------------------
// `4↓` is 4 down from the top, `0↑` the last row, `6→` 6 from the left, `0←` the last
// column. A list of lists is row-major: the vertical arrows index the outer list. A
// position never converts by negation: `0↑` and `0↓` are different rows.

const ARROWS: &str = "let xs = [10, 20, 30, 40]
     let g = [[1, 2, 3], [4, 5, 6]]
     fn cell(g: [[int]], r: ↓, c: →) -> int { g[r][c] }
     fn bottom(g: [[int]], r: ↑) -> [int] { g[r] }";

test_run!(
    // r[verify lina.index.arrow] r[verify lina.index.arrow.param]
    an_arrow_names_the_edge_an_index_counts_from,
    ARROWS,
    "xs[0↓]" => "10",
    "xs[0↑]" => "40",
    "xs[1←]" => "30",
    "xs[2→]" => "30",
    "g[0↑][0←]" => "6",
    "g[1↓][0→]" => "4",
    "cell(g, 1↓, 2→)" => "6",
    "bottom(g, 0↑)" => "[4, 5, 6]",
    // a plain number counts the way the position does
    "{ let r = 0↑; xs[r + 1] }" => "30",
    "{ let i = 0←; xs[i] = 99; xs[3] }" => "99",
    // a loop names its edge once: from the end, no `len - 1 - i`
    "{ let out: [int] = []; for i in 0← .. xs.len() { out.push(xs[i]); } out }" => "[40, 30, 20, 10]",
);

test_run!(
    // `xs[k].remove()` is rewritten to `xs.remove(k)`; a from-end position
    // still removes from the far edge, as a read or write at `xs[k]` does
    // r[verify lina.index.arrow.remove]
    removing_at_an_arrow_counts_from_its_edge,
    ARROWS,
    "{ let ys = [1, 2, 3, 4]; ys[0←].remove(); ys }" => "[1, 2, 3]",
    "{ let ys = [1, 2, 3, 4]; ys[1←].remove(); ys }" => "[1, 2, 4]",
    "{ let ys = [1, 2, 3, 4]; let k = 2; ys[k←].remove(); ys }" => "[1, 3, 4]",
    "{ let ys = [1, 2, 3, 4]; ys[0→].remove(); ys }" => "[2, 3, 4]",
    "{ let h = [[1], [2], [3]]; h[0↑].remove(); h }" => "[[1], [2]]",
);

// r[verify lina.index.arrow.edges] r[verify lina.index.arrow.rows]
#[test]
fn arrows_keep_their_axes_and_edges() {
    let pre = format!("{ARROWS}\n");
    // a swapped call names both slots
    rejected(&format!("{pre}let a = cell(g, 2→, 1↓);"), "`r` and `c` look swapped");
    // a position from the other edge is refused, not negated
    rejected(&format!("{pre}let a = cell(g, 0↑, 0→);"), "expected a position counted ↓");
    rejected("let a = 4↓ + 1↑;", "positions counted from opposite edges");
    rejected("let r = 0↑;\nlet s = (r)↓;", "cannot be re-read");
    // row-major: the outer list holds rows
    rejected(&format!("{pre}let a = g[0→][1↓];"), "the outer list of a list of lists holds rows");
    rejected(&format!("{pre}let a = g[0↓][1↓];"), "a row of a list of lists holds columns");
}

// ---- the three measurement axes: space, time, cost ---------------------
// The axes-kit decls (`host/web/lessons/axes-kit.mimas`): work, order and
// attention as integer dims of their own, residency as `B*s`. Nothing
// crosses a boundary without a named rate — the refusals below are the
// ones the `parts/three-axes` page quotes.
// r[verify lina.unit.dimension]

const AXES: &str = "unit jiffy: int;
     unit tick: int;
     unit attn: int;
     unit Bs = 1B*1s;
     fn wall(work: jiffy, period: s/jiffy) -> s { work * period }
     fn billed(time: s, wage: usd/h) -> usd { time * wage }
     fn metered(energy: J, price: usd/kWh) -> usd { energy * price }
     fn residency(cap: B, time: s) -> Bs { cap * time }";

test_run!(
    // r[verify lina.unit.declared] r[verify lina.unit.dimension]
    measurement_axes_cross_only_through_rates,
    AXES,
    "wall(18jiffy, 0.25s/jiffy)" => "4.5",
    "wall(18jiffy, 0.25s/jiffy).to(\"ms\")" => "4500.0",
    "billed(4.5s, 3600usd/h)" => "4.5",
    "(metered(4kWh, 0.25usd/kWh) - 1usd).abs() < 1e-9usd" => "true",
    "residency(32kB, 15s).to(\"Bs\")" => "480000.0",
    "(19tick * 32kB).to(\"kB*tick\")" => "608.0",
    // a tick rate lands residency in wall-time units
    "(19tick * 32kB * 0.5s/tick).to(\"Bs\")" => "304000.0",
);

#[test]
fn measurement_axes_refuse_silent_conversion() {
    let pre = format!("{AXES}\n");
    // inside an axis, between dims
    rejected(&format!("{pre}let a = 3jiffy + 2s;"), "cannot add jiffy and time (s)");
    rejected(&format!("{pre}let a = (3jiffy).to(\"s\");"), "cannot express jiffy in s");
    rejected(&format!("{pre}let a = 3tick + 2s;"), "cannot add tick and time (s)");
    rejected(&format!("{pre}let a = 3tick + 2jiffy;"), "cannot add tick and jiffy");
    // across axes
    rejected(&format!("{pre}let a = 5usd + 3s;"), "cannot add money (usd) and time (s)");
    rejected(&format!("{pre}let a = 3attn + 2usd;"), "cannot add attn and money (usd)");
    rejected(&format!("{pre}let a = 5usd + 3J;"), "cannot add money (usd) and energy (J)");
    rejected(&format!("{pre}let a = 3B + 4s;"), "cannot add data (B) and time (s)");
    // a tick is an ordering, not an index and not a duration
    rejected(&format!("{pre}let a = 2tick + 1index;"), "cannot add tick and index");
    // a rate written the wrong way round can't accidentally invert
    rejected(&format!("{pre}let a = wall(18jiffy, 0.25jiffy/s);"), "argument `period` of `wall`");
}

#[test]
fn imported_constants_fields_and_returns_keep_their_dimensions() {
    let mut vm = vm::Vm::new();
    let library = vm.install_library(library::std);
    let kit = "unit stride = 2m; const STEP = 3stride; struct Track { length: m }
               fn distance() -> m { STEP }";
    for value in ["STEP", "distance()", "Track { length = STEP }.length"] {
        let main = format!("let bad = {value} + 1s;");
        let errors = solve::load_files([("kit", kit), ("main", &main)], &library).errors;
        let msg = format!("{errors:?}");
        assert!(msg.contains("cannot add"), "{value}: {msg}");
    }
}
