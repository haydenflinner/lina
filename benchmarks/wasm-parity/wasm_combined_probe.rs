use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use lina_api as api;
use lina_compile::{BinOp, Inst, Ir};
use lina_library as library;
use lina_vm::{BodyId, Captured, DebugEvent, Vm};
use lina_wasmgen::{MathNatives, Opts, wfull::emit_waffle_ir};

#[derive(Clone, Copy, Debug)]
enum ElemKind {
    Int,
    Float,
}

#[derive(Clone, Copy, Debug)]
enum RunTarget {
    /// Execute entry body `b0` (populating top-level `OUT` in entry_locals),
    /// then on the same instance verify both `read_out` (direct TAG_ARRAY memory)
    /// and `emit_out` (clean echo stream without top-level auto-echo noise).
    EntryBoth(ElemKind),
    /// Execute both `emit_all` (echo) and `run_case` (direct linear memory `TAG_ARRAY`).
    FnBoth(ElemKind),
    /// Execute entry body `b0` expecting a trap matching native VM fault needle.
    EntryTrap(&'static str),
    /// Execute `run_case` expecting a trap matching native VM fault needle.
    FnTrap(&'static str),
}

struct CaseSpec {
    name: &'static str,
    group: &'static str,
    target: RunTarget,
    /// When Some((fn_name, exact_or_min_calls)), also run `Vm::debug_step_events()`
    /// on the same compiled bytecode to confirm cold fallback frame observation
    /// and exact output/fault parity with `Vm::run()`.
    step_check_fn: Option<(&'static str, usize)>,
    src: &'static str,
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn count_bulk_total(ir: &Ir) -> usize {
    ir.bodies
        .iter()
        .flat_map(|(_, b)| b.instructions.iter())
        .filter(|(_, inst)| matches!(inst, Inst::BulkEval { .. }))
        .count()
}

fn count_bulk_in_body(ir: &Ir, bid: BodyId) -> usize {
    ir.bodies[bid]
        .instructions
        .iter()
        .filter(|(_, inst)| matches!(inst, Inst::BulkEval { .. }))
        .count()
}

fn count_proved_mods(ir: &Ir) -> usize {
    ir.bodies
        .iter()
        .flat_map(|(_, b)| {
            b.instructions.iter().filter(move |(iid, inst)| {
                matches!(inst, Inst::BinOp { op: BinOp::Mod, .. }) && b.checked_op(*iid).is_proved()
            })
        })
        .count()
}

fn body_label(program: &lina_compile::Program, body_idx: usize) -> String {
    if body_idx == program.entry.index() {
        return "<top>".to_string();
    }
    for (name, f) in &program.root.functions {
        if f.body.index() == body_idx {
            return name.to_string();
        }
    }
    format!("b{body_idx}")
}

fn capture_array(val: Captured, elem_kind: ElemKind) -> Vec<String> {
    let Captured::Array(items) = val else {
        panic!("expected Captured::Array for OUT, got {val:?}");
    };
    items
        .into_iter()
        .map(|item| match (elem_kind, item) {
            (ElemKind::Int, Captured::Int(i)) => format!("\"{i}\""),
            (ElemKind::Float, Captured::Float(f)) => {
                if f.is_nan() {
                    "\"NaN\"".to_string()
                } else if f.is_infinite() {
                    if f.is_sign_positive() {
                        "\"Infinity\"".to_string()
                    } else {
                        "\"-Infinity\"".to_string()
                    }
                } else {
                    format!("{{\"v\":{f:?},\"bits\":\"{:016x}\"}}", f.to_bits())
                }
            }
            other => panic!("unexpected element kind/value: {other:?}"),
        })
        .collect()
}

fn cases() -> Vec<CaseSpec> {
    vec![
        // =====================================================================
        // GROUP 1: Top-level user helper `keep_in` fallback
        // =====================================================================
        CaseSpec {
            name: "top_keep_in_range_small",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 8)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let OUT = for x in -3..5 collect keep_in(x, 0, 3);
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_n1000_pure",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 1000)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let OUT = for x in -500..500 collect keep_in(x, 0, 10);
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_n1000_loop_sum",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 1000)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let clamped = for x in -500..500 collect keep_in(x, 0, 10);
let total = 0;
for v in clamped { total += v; }
let OUT = [clamped.len(), clamped[0], clamped[505], clamped[999], total];
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_n1000_method_sum_import_ctrl",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let clamped = for x in -500..500 collect keep_in(x, 0, 10);
let total = clamped.sum();
let OUT = [total];
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_count_and_seq_drivers",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 11)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let src = [-10, 0, 2, 7, 15];
let a = for i in 6 collect keep_in(i, 1, 4);
let b = for x in src collect keep_in(x, 0, 10);
let OUT: [int] = [];
for v in a { OUT.push(v); }
for v in b { OUT.push(v); }
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_empty_drivers",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 0)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let empty_xs: [int] = [];
let e1 = for x in 5..2 collect keep_in(x, 0, 10);
let e2 = for x in 5..=4 collect keep_in(x, 0, 10);
let e3 = for x in -2 collect keep_in(x, 0, 10);
let e4 = for x in empty_xs collect keep_in(x, 0, 10);
let OUT = [101, e1.len(), e2.len(), e3.len(), e4.len(), 202];
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_inclusive_range",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 7)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let OUT = for x in -2..=4 collect keep_in(x, 0, 2);
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_side_effect_iter_once",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("bump", 4)),
            src: r#"
let calls = 0;
fn bump(x: int) -> int { x + 1 }
fn mk_start() -> int { calls += 1; 1 }
fn mk_end() -> int { calls += 10; 5 }
let ys = for j in mk_start()..mk_end() collect bump(j);
let OUT = [calls];
for y in ys { OUT.push(y); }
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_two_loops_same_entry",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 5)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
fn bump(x: int) -> int { x + 10 }
let a = for x in -2..3 collect keep_in(x, 0, 1);
let b = for y in a collect bump(y);
let OUT: [int] = [];
for v in a { OUT.push(v); }
for v in b { OUT.push(v); }
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "top_keep_in_trap_inclusive_overflow",
            group: "top_keep_in",
            target: RunTarget::EntryTrap("overflow"),
            step_check_fn: Some(("id", 0)),
            src: r#"
fn id(x: int) -> int { x }
let ys = for i in 5..=9223372036854775807 collect id(i);
echo(ys.len());
"#,
        },
        CaseSpec {
            name: "top_keep_in_trap_div_zero",
            group: "top_keep_in",
            target: RunTarget::EntryTrap("zero"),
            step_check_fn: Some(("inv", 1)),
            src: r#"
fn inv(x: int) -> int { 10 ÷ x }
let ys = for i in 0..3 collect inv(i);
echo(ys.len());
"#,
        },
        CaseSpec {
            name: "wrapped_keep_in_non_entry_control",
            group: "top_keep_in",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
fn run_case() -> [int] {
    for x in -4..6 collect keep_in(x, 0, 3)
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "top_lifted_unary_add1_control",
            group: "top_keep_in",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn add1(x: int) -> int { x + 1 }
let OUT = add1([10, 20, 30]);
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "lifted_binary_broadcast_skip_control",
            group: "top_keep_in",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn add2(x: int, y: int) -> int { x + y }
fn run_case() -> [int] {
    add2([1, 2, 3], [10, 20, 30])
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // GROUP 2: Nested binding cases
        // =====================================================================
        CaseSpec {
            name: "nested_2d_int_direct_fn",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let coords = [[1, 2], [3, 4], [5, 6]];
    let nc = 10;
    for rc in coords collect rc[0] * nc + rc[1]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_2d_int_direct_top",
            group: "nested_binding",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
let coords = [[1, 2], [3, 4]];
let nc = 10;
let OUT = for rc in coords collect rc[0] * nc + rc[1];
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "nested_block_local_array_let",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let pair = [999, 999];
    let a = for i in 0..4 collect {
        let pair = [i, i * 10];
        pair[0] + pair[1] + pair.len()
    };
    let out: [int] = [];
    for x in a { out.push(x); }
    out.push(pair[0]);
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_2d_list_comp",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let coords = [[1, 2], [3, 4]];
    [rc[0] * 10 + rc[1] for rc in coords]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_2d_float_direct",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Float),
            step_check_fn: None,
            src: r#"
fn run_case() -> [float] {
    let pts = [[1.5, 2.5], [3.5, 4.5], [-1.25, 0.75]];
    for p in pts collect p[0] + p[1]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_2d_bool_direct",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let flags = [[true, false], [false, true], [true, true]];
    for f in flags collect if f[0] { if f[1] { 3 } else { 1 } } else { 0 }
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_2d_indirect_lut_and_self",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let lut = [100, 200, 300];
    let c1 = [[2, 0], [1, 2]];
    let a = for rc in c1 collect lut[rc[0]] + lut[rc[1]];
    let idx = [1, 0];
    let c2 = [[10, 20], [30, 40]];
    let b = for rc in c2 collect rc[idx[0]] - rc[idx[1]];
    let c3 = [[1, 42], [2, 7, 99]];
    let c = for rc in c3 collect rc[rc[0]];
    let out: [int] = [];
    for x in a { out.push(x); }
    for x in b { out.push(x); }
    for x in c { out.push(x); }
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_2d_len_empty_ragged",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rows = [[1, 2], [3], []];
    let a = for r in rows collect r.len();
    let empty_coords: [[int]] = [];
    let b = for rc in empty_coords collect rc[0] * 10 + rc[1];
    let c = for rc in empty_coords collect rc.len();
    let ragged = [[10], [20, 30, 40], []];
    let d = for r in ragged collect if r.len() > 1 { r[1] } else if r.len() == 1 { r[0] } else { -1 };
    let out: [int] = [];
    for x in a { out.push(x); }
    out.push(b.len());
    out.push(c.len());
    for x in d { out.push(x); }
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_seqlen_unused_keeps_bulk",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let coords = [[1, 2], [3, 4], [5, 6]];
    let a = for _rc in coords collect 7;
    let b = for _rc in coords collect coords.len();
    let empty_coords: [[int]] = [];
    let c = for _rc in empty_coords collect coords.len();
    let out: [int] = [];
    for x in a { out.push(x); }
    for x in b { out.push(x); }
    out.push(c.len());
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_inner_bulk_over_outer_row",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rows = [[1], [2, 3, 4], []];
    let scale = 10;
    let doubled = for r in rows collect (for i in 0..r.len() collect r[i] * 2);
    let shifted = for r in rows collect (for x in r collect x + scale);
    let empty_rows: [[int]] = [];
    let empty_nested = for r in empty_rows collect (for i in 0..r.len() collect r[i] * 2);
    let out: [int] = [];
    for r in doubled {
        for x in r { out.push(x); }
        out.push(-1);
    }
    for r in shifted {
        for x in r { out.push(x); }
        out.push(-2);
    }
    out.push(empty_nested.len());
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_inner_bulk_with_top_helper",
            group: "nested_binding",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: Some(("keep_in", 4)),
            src: r#"
fn keep_in(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
let rows = [[-5, 2], [0, 99], []];
let clamped = for r in rows collect (for x in r collect keep_in(x, 0, 10));
let OUT: [int] = [];
for r in clamped {
    for x in r { OUT.push(x); }
    OUT.push(-1);
}
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "nested_shadow_outer_and_self",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rc = [99, 99];
    let rows = [[1, 2], [3, 4]];
    let a = for rc in rows collect rc[0] + rc[1];
    let x = [[5, 6], [7, 8]];
    let b = for x in x collect x[0] + x[1];
    let out: [int] = [];
    for v in a { out.push(v); }
    for v in b { out.push(v); }
    out.push(rc[0]);
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_3d_cube_loop",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let cube = [[[1, 2], [3]], [[4, 5, 6]]];
    for mat in cube collect {
        let vals = for row in mat collect row[0] + row.len();
        let s = 0;
        for v in vals { s += v; }
        s
    }
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_closure_immut_capture",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let coords = [[1, 2], [3, 4]];
    let f = || for rc in coords collect rc[0] * 10 + rc[1];
    f()
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_closure_mut_capture_cell",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let coords = [[1, 2]];
    let swap = || { coords = [[3, 4], [5, 6]] };
    let f = || for rc in coords collect rc[0] + rc[1];
    swap();
    f()
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "nested_inner_closure_captures_loop_local",
            group: "nested_binding",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let coords = [[10, 20], [30, 40]];
    for rc in coords collect {
        let g = || rc[0] + rc[1];
        g()
    }
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_nested_ragged_oob",
            group: "nested_binding",
            target: RunTarget::FnTrap("bounds"),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rows = [[1, 2], [3]];
    for rc in rows collect rc[1]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_nested_neg_oob",
            group: "nested_binding",
            target: RunTarget::FnTrap("bounds"),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rows = [[1, 2]];
    for rc in rows collect rc[-1]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_nested_inner_bulk_oob",
            group: "nested_binding",
            target: RunTarget::FnTrap("bounds"),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rows = [[1, 2], [3]];
    let nested = for r in rows collect (for i in 0..2 collect r[i]);
    let out: [int] = [];
    for r in nested { for x in r { out.push(x); } }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_nested_error_order_div_before_oob",
            group: "nested_binding",
            target: RunTarget::FnTrap("zero"),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rows = [[1]];
    for rc in rows collect (10 ÷ 0) + rc[5]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_nested_error_order_oob_before_div",
            group: "nested_binding",
            target: RunTarget::FnTrap("bounds"),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let rows = [[1]];
    for rc in rows collect rc[5] + (10 ÷ 0)
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // GROUP 3: Alias cases (#735 / #754 / #758)
        // =====================================================================
        CaseSpec {
            name: "alias_outer_1d_bulk_unaliased_out_fn",
            group: "alias",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let a = [1, 2, 3];
    let b = a;
    let cp = for i in 0..a.len() collect a[i] + b[i];
    cp[0] = 99;
    b[1] = 20;
    let out: [int] = [];
    for x in cp { out.push(x); }
    for x in a { out.push(x); }
    for x in b { out.push(x); }
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_outer_1d_bulk_unaliased_out_top",
            group: "alias",
            target: RunTarget::EntryBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
let a = [1, 2, 3];
let b = a;
let cp = for i in 0..a.len() collect a[i] + b[i];
cp[0] = 99;
b[1] = 20;
let OUT: [int] = [];
for x in cp { OUT.push(x); }
for x in a { OUT.push(x); }
for x in b { OUT.push(x); }
fn read_out() -> [int] { OUT }
fn emit_out() { for v in OUT { echo(v); } }
"#,
        },
        CaseSpec {
            name: "alias_rebound_outer_1d_bulk",
            group: "alias",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let a = [1, 2, 3];
    let b = a;
    a = [10, 20, 30];
    let sum = for i in 0..a.len() collect a[i] + b[i];
    b[0] = 5;
    let out: [int] = [];
    for x in sum { out.push(x); }
    out.push(a[0]);
    out.push(b[0]);
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_bulk_copy_unaliased_and_ref_alias",
            group: "alias",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let src = [10, 20, 30];
    let alias = src;
    let cp = for x in alias collect x;
    alias[0] = 77;
    cp[1] = 88;
    let out: [int] = [];
    for x in src { out.push(x); }
    for x in cp { out.push(x); }
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_inner_rows_2d_pre_and_post_mutation",
            group: "alias",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let a = [1, 2];
    let rows = [a, a];
    a[0] = 5;
    let res = for rc in rows collect rc[0] * 10 + rc[1];
    a[0] = 9;
    let out: [int] = [];
    for x in res { out.push(x); }
    out.push(rows[0][0]);
    out.push(rows[1][0]);
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_immut_closure_capture_1d_bulk",
            group: "alias",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let xs = [10, 20, 30];
    let f = || for i in 0..xs.len() collect xs[i] + 1;
    xs.push(40);
    f()
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_mut_closure_capture_cell_1d",
            group: "alias",
            target: RunTarget::FnBoth(ElemKind::Int),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let xs = [10, 20, 30];
    let rep = || { xs = [100, 200] };
    let f = || for i in 0..xs.len() collect xs[i] + 1;
    rep();
    f()
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_reassigned_rem_min_neg1_trap",
            group: "alias",
            target: RunTarget::FnTrap("overflow"),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let a = 1;
    let b = a;
    a = -9223372036854775807 - 1;
    [b, a mod -1]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_reassigned_rem_zero_trap",
            group: "alias",
            target: RunTarget::FnTrap("zero"),
            step_check_fn: None,
            src: r#"
fn run_case() -> [int] {
    let d = 2;
    let alias = d;
    d = 0;
    [alias, 10 mod d]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "alias_iter_length_mutation_trap",
            group: "alias",
            target: RunTarget::FnTrap("length changed"),
            step_check_fn: None,
            src: r#"
fn append_one(xs: [int], v: int) {
    xs.push(v);
}
fn run_case() -> [int] {
    let a = [1, 2, 3];
    let b = a;
    let out: [int] = [];
    for x in a {
        append_one(b, x);
        out.push(x);
    }
    out
}
let OUT = run_case();
"#,
        },
    ]
}

fn run_step_check(
    src: &str,
    fn_name: &str,
    expected_calls: usize,
    expect_trap: Option<&str>,
) -> (String, usize, Option<Vec<String>>, Option<String>) {
    let mut step_vm = Vm::compile(src, |api| library::std(api)).expect("step compile failed");
    let mut calls = 0usize;
    let mut step_err: Option<String> = None;
    loop {
        match step_vm.debug_step_events() {
            Ok((done, events)) => {
                for e in events {
                    if let DebugEvent::Called {
                        function_name: Some(name),
                        ..
                    } = e
                        && name == fn_name
                    {
                        calls += 1;
                    }
                }
                if done {
                    break;
                }
            }
            Err(e) => {
                step_err = Some(e.to_string());
                break;
            }
        }
    }
    if let Some(needle) = expect_trap {
        let ok = step_err
            .as_deref()
            .is_some_and(|e| e.to_lowercase().contains(needle))
            && calls == expected_calls;
        let status = if ok { "PASS" } else { "FAIL" }.to_string();
        (
            status,
            calls,
            None,
            step_err.map(|e| e.lines().next().unwrap_or("").to_string()),
        )
    } else {
        let out_val = step_vm.resolve_name("OUT");
        let elems = out_val.map(|v| capture_array(v, ElemKind::Int));
        let ok = step_err.is_none() && calls == expected_calls && elems.is_some();
        let status = if ok { "PASS" } else { "FAIL" }.to_string();
        (
            status,
            calls,
            elems,
            step_err.map(|e| e.lines().next().unwrap_or("").to_string()),
        )
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_dir = args
        .windows(2)
        .find(|w| w[0] == "--out-dir")
        .map(|w| PathBuf::from(&w[1]))
        .expect("usage: wasm_combined_probe --out-dir <DIR>");
    fs::create_dir_all(&out_dir).expect("create out_dir");

    let lib = Vm::new().install_library(library::std);
    let echo_id = lib
        .natives()
        .find_map(|(id, e)| match e {
            api::ApiEntry::Function(f) if f.module.is_empty() && f.name == "echo" => {
                Some(id.index() as u32)
            }
            _ => None,
        })
        .expect("echo native");

    let mut math = MathNatives::new();
    let mut native_names: BTreeMap<u32, String> = BTreeMap::new();
    for (id, e) in lib.natives() {
        let (name, ret) = match e {
            api::ApiEntry::Method(m) => {
                (format!("{}::{}", m.recv_ty, m.name), m.return_ty.as_ref())
            }
            api::ApiEntry::Function(f) => (f.name.clone(), f.return_ty.as_ref()),
            _ => continue,
        };
        let nid = id.index() as u32;
        if let Some(op) = lina_wasmgen::math_op(&name) {
            math.insert(nid, op);
        }
        math.declare(nid, ret);
        native_names.insert(nid, name);
    }

    let mut case_json = Vec::new();
    let mut total_cases = 0usize;
    let mut emitted_targets = 0usize;
    let mut skipped_targets = 0usize;

    for spec in cases() {
        total_cases += 1;
        let (program, ir, sources) = Vm::compile_parts_ir(&[("<probe>", spec.src)], library::std)
            .unwrap_or_else(|e| panic!("compile `{}` failed: {e:?}", spec.name));

        let bulk_total = count_bulk_total(&ir);
        let bulk_entry = count_bulk_in_body(&ir, BodyId::ZERO);
        let entry_step_fallbacks = ir.bodies[BodyId::ZERO].step_fallbacks.len();
        let proved_mods = count_proved_mods(&ir);

        let w = emit_waffle_ir(
            &ir,
            &program.strs,
            &Opts::default(),
            None,
            Some(&math),
            0,
            0,
        )
        .unwrap_or_else(|e| panic!("emit_waffle_ir `{}` failed: {e:?}", spec.name));

        let valid_err = wasmparser::validate(&w.bytes).err().map(|e| e.to_string());
        let wasm_valid = valid_err.is_none();

        let all_skips: Vec<String> = w
            .skipped
            .iter()
            .map(|s| format!("{}: {}", body_label(&program, s.body), s.reason))
            .collect();

        let emitted_set: std::collections::HashSet<usize> =
            w.bodies.iter().map(|b| b.body).collect();

        let entry_idx = program.entry.index();
        let entry_export = format!("b{}", entry_idx);
        let read_out_body = program
            .root
            .functions
            .get("read_out")
            .map(|f| f.body.index());
        let emit_out_body = program
            .root
            .functions
            .get("emit_out")
            .map(|f| f.body.index());
        let run_case_body = program
            .root
            .functions
            .get("run_case")
            .map(|f| f.body.index());
        let emit_all_body = program
            .root
            .functions
            .get("emit_all")
            .map(|f| f.body.index());

        let (target_emitted, target_skip_reason) = match spec.target {
            RunTarget::EntryBoth(_) => {
                let r_idx = read_out_body.expect("read_out");
                let e_idx = emit_out_body.expect("emit_out");
                let mut missing = Vec::new();
                for (lbl, idx) in [
                    ("<top>", entry_idx),
                    ("read_out", r_idx),
                    ("emit_out", e_idx),
                ] {
                    if !emitted_set.contains(&idx) {
                        let r = w
                            .skipped
                            .iter()
                            .find(|s| s.body == idx)
                            .map(|s| s.reason.clone())
                            .unwrap_or_else(|| "not emitted".into());
                        missing.push(format!("{lbl}: {r}"));
                    }
                }
                if missing.is_empty() {
                    (true, None)
                } else {
                    (false, Some(missing.join("; ")))
                }
            }
            RunTarget::EntryTrap(_) => {
                if emitted_set.contains(&entry_idx) {
                    (true, None)
                } else {
                    let r = w
                        .skipped
                        .iter()
                        .find(|s| s.body == entry_idx)
                        .map(|s| s.reason.clone())
                        .unwrap_or_else(|| "not emitted".into());
                    (false, Some(format!("<top>: {r}")))
                }
            }
            RunTarget::FnBoth(_) => {
                let r_idx = run_case_body.expect("run_case");
                let e_idx = emit_all_body.expect("emit_all");
                let mut missing = Vec::new();
                for (lbl, idx) in [("run_case", r_idx), ("emit_all", e_idx)] {
                    if !emitted_set.contains(&idx) {
                        let r = w
                            .skipped
                            .iter()
                            .find(|s| s.body == idx)
                            .map(|s| s.reason.clone())
                            .unwrap_or_else(|| "not emitted".into());
                        missing.push(format!("{lbl}: {r}"));
                    }
                }
                if missing.is_empty() {
                    (true, None)
                } else {
                    (false, Some(missing.join("; ")))
                }
            }
            RunTarget::FnTrap(_) => {
                let r_idx = run_case_body.expect("run_case");
                if emitted_set.contains(&r_idx) {
                    (true, None)
                } else {
                    let r = w
                        .skipped
                        .iter()
                        .find(|s| s.body == r_idx)
                        .map(|s| s.reason.clone())
                        .unwrap_or_else(|| "not emitted".into());
                    (false, Some(format!("run_case: {r}")))
                }
            }
        };

        if target_emitted {
            emitted_targets += 1;
        } else {
            skipped_targets += 1;
        }

        let wasm_file = format!("{}.wasm", spec.name);
        fs::write(out_dir.join(&wasm_file), &w.bytes).expect("write wasm");

        // Run matched native VM (recording op count too).
        let mut vm = Vm::new();
        vm.load_prebuilt(program, sources, library::std);
        vm.set_op_budget(u64::MAX);
        let vm_res = vm.run();
        let vm_ops = u64::MAX - vm.ops_left();

        // Optional debug_step_events() verification for top-level fallback cases.
        let step_json = if let Some((fn_name, expected_calls)) = spec.step_check_fn {
            let trap_needle = match spec.target {
                RunTarget::EntryTrap(n) | RunTarget::FnTrap(n) => Some(n),
                _ => None,
            };
            let (st, calls, step_elems, step_err) =
                run_step_check(spec.src, fn_name, expected_calls, trap_needle);
            let out_match = match (&vm_res, &step_elems, &step_err) {
                (Ok(()), Some(se), None) => {
                    let vm_elems = capture_array(
                        vm.resolve_name("OUT").expect("OUT for step compare"),
                        ElemKind::Int,
                    );
                    *se == vm_elems
                }
                (Err(_), None, Some(_)) => true,
                _ => false,
            };
            format!(
                "{{\"fn\":{},\"expected_calls\":{},\"observed_calls\":{},\"status\":{},\"matches_vm_run\":{},\"error\":{}}}",
                json_escape(fn_name),
                expected_calls,
                calls,
                json_escape(&st),
                out_match,
                step_err
                    .as_deref()
                    .map(json_escape)
                    .unwrap_or_else(|| "null".into()),
            )
        } else {
            "null".to_string()
        };

        let skips_json = all_skips
            .iter()
            .map(|s| json_escape(s))
            .collect::<Vec<_>>()
            .join(", ");

        let target_skip_json = target_skip_reason
            .as_deref()
            .map(json_escape)
            .unwrap_or_else(|| "null".into());
        let valid_err_json = valid_err
            .as_deref()
            .map(json_escape)
            .unwrap_or_else(|| "null".into());

        match spec.target {
            RunTarget::EntryBoth(ek) => {
                vm_res.unwrap_or_else(|e| panic!("VM `{}` errored: {e}", spec.name));
                let out_val = vm
                    .resolve_name("OUT")
                    .unwrap_or_else(|| panic!("VM `{}` missing OUT", spec.name));
                let elems = capture_array(out_val, ek);
                let ek_str = match ek {
                    ElemKind::Int => "int",
                    ElemKind::Float => "float",
                };
                let read_export = format!("b{}", read_out_body.unwrap());
                let emit_export = format!("b{}", emit_out_body.unwrap());
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"group\": {},\n",
                        "      \"mode\": \"entry_both\",\n",
                        "      \"elem_kind\": {},\n",
                        "      \"wasm_file\": {},\n",
                        "      \"entry_export\": {},\n",
                        "      \"read_out_export\": {},\n",
                        "      \"emit_out_export\": {},\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"entry_bulk_eval_in_ir\": {},\n",
                        "      \"entry_step_fallbacks\": {},\n",
                        "      \"proved_mods\": {},\n",
                        "      \"vm_ops\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {},\n",
                        "      \"wasm_valid\": {},\n",
                        "      \"wasm_valid_error\": {},\n",
                        "      \"target_emitted\": {},\n",
                        "      \"target_skip_reason\": {},\n",
                        "      \"all_skips\": [{}],\n",
                        "      \"debug_step\": {},\n",
                        "      \"expected\": [{}]\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(spec.group),
                    json_escape(ek_str),
                    json_escape(&wasm_file),
                    json_escape(&entry_export),
                    json_escape(&read_export),
                    json_escape(&emit_export),
                    bulk_total,
                    bulk_entry,
                    entry_step_fallbacks,
                    proved_mods,
                    vm_ops,
                    w.bodies.len(),
                    w.bytes.len(),
                    wasm_valid,
                    valid_err_json,
                    target_emitted,
                    target_skip_json,
                    skips_json,
                    step_json,
                    elems.join(", "),
                ));
            }
            RunTarget::FnBoth(ek) => {
                vm_res.unwrap_or_else(|e| panic!("VM `{}` errored: {e}", spec.name));
                let out_val = vm
                    .resolve_name("OUT")
                    .unwrap_or_else(|| panic!("VM `{}` missing OUT", spec.name));
                let elems = capture_array(out_val, ek);
                let ek_str = match ek {
                    ElemKind::Int => "int",
                    ElemKind::Float => "float",
                };
                let run_export = format!("b{}", run_case_body.unwrap());
                let emit_export = format!("b{}", emit_all_body.unwrap());
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"group\": {},\n",
                        "      \"mode\": \"fn_both\",\n",
                        "      \"elem_kind\": {},\n",
                        "      \"wasm_file\": {},\n",
                        "      \"run_case_export\": {},\n",
                        "      \"emit_all_export\": {},\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"entry_bulk_eval_in_ir\": {},\n",
                        "      \"entry_step_fallbacks\": {},\n",
                        "      \"proved_mods\": {},\n",
                        "      \"vm_ops\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {},\n",
                        "      \"wasm_valid\": {},\n",
                        "      \"wasm_valid_error\": {},\n",
                        "      \"target_emitted\": {},\n",
                        "      \"target_skip_reason\": {},\n",
                        "      \"all_skips\": [{}],\n",
                        "      \"debug_step\": {},\n",
                        "      \"expected\": [{}]\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(spec.group),
                    json_escape(ek_str),
                    json_escape(&wasm_file),
                    json_escape(&run_export),
                    json_escape(&emit_export),
                    bulk_total,
                    bulk_entry,
                    entry_step_fallbacks,
                    proved_mods,
                    vm_ops,
                    w.bodies.len(),
                    w.bytes.len(),
                    wasm_valid,
                    valid_err_json,
                    target_emitted,
                    target_skip_json,
                    skips_json,
                    step_json,
                    elems.join(", "),
                ));
            }
            RunTarget::EntryTrap(needle) | RunTarget::FnTrap(needle) => {
                let err_str = vm_res
                    .expect_err(&format!("VM `{}` expected error `{needle}`", spec.name))
                    .to_string();
                assert!(
                    err_str.to_lowercase().contains(needle),
                    "VM `{}` expected `{needle}`, got `{err_str}`",
                    spec.name
                );
                let (mode, target_export) = match spec.target {
                    RunTarget::EntryTrap(_) => ("entry_trap", entry_export.clone()),
                    RunTarget::FnTrap(_) => ("fn_trap", format!("b{}", run_case_body.unwrap())),
                    _ => unreachable!(),
                };
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"group\": {},\n",
                        "      \"mode\": {},\n",
                        "      \"expected_vm_needle\": {},\n",
                        "      \"vm_error\": {},\n",
                        "      \"wasm_file\": {},\n",
                        "      \"target_export\": {},\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"entry_bulk_eval_in_ir\": {},\n",
                        "      \"entry_step_fallbacks\": {},\n",
                        "      \"proved_mods\": {},\n",
                        "      \"vm_ops\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {},\n",
                        "      \"wasm_valid\": {},\n",
                        "      \"wasm_valid_error\": {},\n",
                        "      \"target_emitted\": {},\n",
                        "      \"target_skip_reason\": {},\n",
                        "      \"all_skips\": [{}],\n",
                        "      \"debug_step\": {}\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(spec.group),
                    json_escape(mode),
                    json_escape(needle),
                    json_escape(err_str.lines().next().unwrap_or("")),
                    json_escape(&wasm_file),
                    json_escape(&target_export),
                    bulk_total,
                    bulk_entry,
                    entry_step_fallbacks,
                    proved_mods,
                    vm_ops,
                    w.bodies.len(),
                    w.bytes.len(),
                    wasm_valid,
                    valid_err_json,
                    target_emitted,
                    target_skip_json,
                    skips_json,
                    step_json,
                ));
            }
        }
    }

    let natives_json: Vec<String> = native_names
        .iter()
        .map(|(k, v)| format!("    \"{}\": {}", k, json_escape(v)))
        .collect();

    let manifest = format!(
        concat!(
            "{{\n",
            "  \"echo_id\": {},\n",
            "  \"native_names\": {{\n{}\n  }},\n",
            "  \"cases\": [\n{}\n  ]\n",
            "}}\n"
        ),
        echo_id,
        natives_json.join(",\n"),
        case_json.join(",\n"),
    );

    fs::write(out_dir.join("manifest.json"), manifest).expect("write manifest.json");
    println!(
        "EMITTED {} focused control cases (emitted_targets={}, skipped_targets={}) into {}",
        total_cases,
        emitted_targets,
        skipped_targets,
        out_dir.display()
    );
}
