// `Col*`/`Row*` — oriented vectors: a `Col` is a coordinate list read
// top-to-bottom, a `Row` is the transpose read left-to-right. They're
// nominal types, so a `Row` can never be passed where a `Col` is wanted
// — the only door between them is `v.t()`.
test_run!(
    colrow_constructors_and_fields,
    "let v = Col2 { x = 1.0, y = 2.0 };",
    "v.x" => "1.0",
    "v.y" => "2.0",
    "Col3::new(1.0, 2.0, 3.0).z" => "3.0",
    "Col4::new(1.0, 2.0, 3.0, 4.0).w" => "4.0",
    "Row2::new(5.0, 6.0).x" => "5.0",
);

test_run!(
    colrow_transpose_flips_orientation,
    "let v = Col3::new(1.0, 2.0, 3.0);",
    "v.t().x" => "1.0",
    "v.t().z" => "3.0",
    "v.t().t().y" => "2.0",
    "Row2::new(7.0, 8.0).t().y" => "8.0",
);

test_run!(
    colrow_arithmetic_is_component_wise,
    "let a = Col2::new(1.0, 2.0); let b = Col2::new(10.0, 20.0);",
    "(a + b).y" => "22.0",
    "(b - a).x" => "9.0",
    "(a * b).y" => "40.0",
    "(b / a).x" => "10.0",
    "(a + 1.0).x" => "2.0",
    "(1.0 + a).y" => "3.0",
    "(a * 2.0).x" => "2.0",
    "(10.0 - b).y" => "-10.0",
    "(-a).x" => "-1.0",
    "(+a).y" => "2.0",
);

// `row.inner(col)` is the inner product — a scalar. `col.outer(row)`
// is the outer product — a `[[float]]` matrix's rows.
test_run!(
    colrow_orientation_products,
    "let c = Col2::new(1.0, 2.0); let r = Row2::new(3.0, 4.0);",
    "r.inner(c)" => "11.0",
    "c.outer(r)[0][1]" => "4.0",
    "c.outer(r)[1][0]" => "6.0",
    "Row3::new(1.0, 0.0, 1.0).inner(Col3::new(2.0, 5.0, 3.0))" => "5.0",
);

test_run!(
    colrow_vector_methods,
    "let v = Col2::new(3.0, 4.0);",
    "v.len()" => "5.0",
    "v.norm().x" => "0.6",
    "v.dist(Col2::new(0.0, 0.0))" => "5.0",
    "v.dot(Col2::new(0.0, 2.0))" => "8.0",
    "v.lerp(Col2::new(0.0, 0.0), 0.5).x" => "1.5",
    "v.arr()[1]" => "4.0",
    "v.neg().y" => "-4.0",
);

// The whole point: a `Row` can't sneak into `Col` arithmetic, and a
// signature that wants a `Col` rejects a `Row` — compile- or run-time.
test_fail!(
    colrow_rejects_mixed_orientation,
    "Col2::new(1.0, 2.0) + Row2::new(3.0, 4.0)",
    "Col2::new(1.0, 2.0) - Row2::new(3.0, 4.0)",
    "Col2::new(1.0, 2.0) * Row2::new(3.0, 4.0)",
    "Row2::new(1.0, 2.0) * Col2::new(3.0, 4.0)",
    "fn f(p: Col2) -> float { p.x } let _y = f(Row2::new(1.0, 2.0));",
    "fn g(r: Row3) -> float { r.z } let _y = g(Col3::new(1.0, 2.0, 3.0));",
);

test_fail!(
    colrow_rejects_mismatched_arity,
    "Row2::new(1.0, 2.0).inner(Col3::new(1.0, 2.0, 3.0))",
    "Col2::new(1.0, 2.0).outer(Row3::new(1.0, 2.0, 3.0))",
    "Col2::new(1.0, 2.0) + Col4::new(1.0, 2.0, 3.0, 4.0)",
);

// `Axis::row`/`Axis::col` are the bare atoms, and `==`/`!=` come free —
// structural on ADTs. A table *position* is a unit, `3row` or `2col`
// (units.rs), so the old `Row { ix }`/`Col { ix }` newtypes are gone.
test_run!(
    axes_atoms,
    "let a = Axis::row;",
    "a.other() == Axis::col" => "true",
    "Axis::row.name()" => "\"row\"",
    "Axis::col.name()" => "\"col\"",
    "Axis::row == Axis::row" => "true",
    "Axis::row == Axis::col" => "false",
    "match a { Axis::row => 1, Axis::col => 2 }" => "1",
);

test_fail!(
    axes_keep_their_slots,
    "fn cell(r: row, c: col) -> int { r + c } let _y = cell(0col, 3row);",
    "fn take_axis(a: Axis) -> str { a.name() } let _y = take_axis(1row);",
    "1row + 2col",
    "1row == 1col",
    // the newtypes are gone, and nothing answers to their old spelling
    "let r = Row { ix = 3 };",
    "let r = Row::new(3);",
);
