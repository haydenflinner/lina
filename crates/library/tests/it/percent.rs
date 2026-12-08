//! First-class `Percent` ratio type (`10%`, `x%`).
//! r[verify mimas.num.percent]

test_run!(
    percent_arithmetic_display_and_ratios,
    "let tax = 10%;
     let discount = 20%;
     let iv = 100.0 ± tax;",
    // exact percentage-point addition (no 0.1 + 0.2 float drift)
    "(10% + 20%) == 30%" => "true",
    "(100% - 20%) == 80%" => "true",
    "(10% * 50%) == 5%" => "true",
    "20% / 10%" => "2.0",
    "(10% / 2) == 5%" => "true",
    "(-10%).abs() == 10%" => "true",
    "10% < 20%" => "true",
    "20% < 10%" => "false",
    "100 * 10%" => "10.0",
    "10% * 100" => "10.0",
    "100 * (100% + tax)" => "110.0",
    "100 * (100% - discount)" => "80.0",
    "tax.ratio()" => "0.1",
    "Percent::from_ratio(0.25) == 25%" => "true",
    "f\"{10%}\"" => "\"10%\"",
    "f\"{12.5%}\"" => "\"12.5%\"",
    "iv.lo" => "90.0",
    "iv.hi" => "110.0",
    "(iv * 50%).mid" => "50.0",
    "(50% * iv).hi" => "55.0",
);

test_run!(
    percent_preserves_units_and_intervals,
    "fn apply_tax(price: usd, rate: Percent) -> usd { price * (100% + rate) }
     fn tol_kw(base: kW, tol: Percent) -> Interval<kW> { base ± tol }",
    "apply_tax(100usd, 10%)" => "110.0",
    "tol_kw(30kW, 10%).lo" => "27000.0",
    "tol_kw(30kW, 10%).hi" => "33000.0",
);

test_fail!(
    percent_rejects_bare_addition_comparison_and_measured_percent,
    "let bad = 100 + 10%;",
    "let bad = 10% + 100;",
    "let bad = 100usd - 10%;",
    "let bad = 50% < 4;",
    "let bad = (100 ± 5) + 10%;",
    "let bad = (10px)%;",
);
