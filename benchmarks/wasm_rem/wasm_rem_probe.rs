//! Standalone reproducible Wasm emission + matched native VM oracle probe
//! for signed integer remainder (`mod`) parity in `lina-wasmgen` (#758).
//!
//! Compares native VM `#749` checked remainder semantics (`RtErr::ModByZero` on
//! `b == 0`, `RtErr::IntegerOverflow` on `i64::MIN mod -1`) against real Node.js
//! WebAssembly execution (`wasm_rem_run.mjs`) across:
//! - Valid scalar and collected (`for..collect` BulkEval) remainders with both
//!   dynamic and immediate divisors (including `-1` on valid dividends, `-2`,
//!   `1`, `2`, `7`, `-7`, `i64::MAX`, `i64::MIN`).
//! - Dependent octagon proved-safe cases (`d > 0`, `d <= -2`, `x >= 0 && d < 0`,
//!   `x >= -100` with `mod -1`).
//! - Untaken-branch and empty-loop controls containing `MIN mod -1` and `x mod 0`.
//! - `i64::MIN mod -1` traps across dynamic, immediate, constant-LHS, BulkEval,
//!   discarded-result, dependent `where` / `if` octagon cases (`d < 0`,
//!   `-5 <= d <= -1`, `d == -1`), and reassigned/shadowed locals.
//! - Divisor-zero traps across dynamic, immediate, BulkEval, reassigned `d = 0`,
//!   and `while`-decremented `d` hitting `0`.
//! - Trap-order side-effect prefix controls.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use lina_api as api;
use lina_compile::{BinOp, Inst, Ir};
use lina_library as library;
use lina_vm::{Captured, Vm};
use lina_wasmgen::{MathNatives, Opts, wfull::emit_waffle_ir};

#[derive(Clone, Copy)]
enum CaseKind {
    Value,
    Trap {
        needle: &'static str,
        check_scalar_control: bool,
        expected_prefix_echoes: &'static [&'static str],
    },
}

struct CaseSpec {
    name: &'static str,
    category: &'static str,
    min_bulk: usize,
    max_bulk: Option<usize>,
    /// Optional expectation on proved `BinOp::Mod` insts inside the program's IR
    /// (checked only when `--check-proofs` is passed, so pre-fix baseline capture
    /// can record the unsound proof count without aborting).
    expected_proved_mods: Option<usize>,
    kind: CaseKind,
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

fn count_bulk(ir: &Ir) -> usize {
    ir.bodies
        .iter()
        .flat_map(|(_, b)| b.instructions.iter())
        .filter(|(_, inst)| matches!(inst, Inst::BulkEval { .. }))
        .count()
}

fn count_proved_mods(ir: &Ir) -> usize {
    ir.bodies
        .iter()
        .flat_map(|(_, b)| {
            b.instructions
                .iter()
                .filter(move |(iid, inst)| {
                    matches!(inst, Inst::BinOp { op: BinOp::Mod, .. })
                        && b.checked_op(*iid).is_proved()
                })
        })
        .count()
}

fn own_skips(
    program: &lina_compile::Program,
    w: &lina_wasmgen::Wasmgen,
    names: &[&str],
) -> Vec<String> {
    let mut own: Vec<(usize, String)> = program
        .root
        .functions
        .iter()
        .filter(|(n, _)| names.contains(&n.as_str()))
        .map(|(n, f)| (f.body.index(), n.to_string()))
        .collect();
    own.push((program.entry.index(), "<top>".into()));
    w.skipped
        .iter()
        .filter_map(|s| {
            let (_, n) = own.iter().find(|(b, _)| *b == s.body)?;
            Some(format!("{n}: {}", s.reason))
        })
        .collect()
}

fn capture_int_array(val: Captured) -> Vec<String> {
    let Captured::Array(items) = val else {
        panic!("expected Captured::Array for OUT, got {val:?}");
    };
    items
        .into_iter()
        .map(|item| match item {
            Captured::Int(i) => format!("\"{i}\""),
            other => panic!("expected Captured::Int element, got {other:?}"),
        })
        .collect()
}

fn cases() -> Vec<CaseSpec> {
    vec![
        // =====================================================================
        // 1. VALID SCALAR & IMMEDIATE REMAINDERS
        // =====================================================================
        CaseSpec {
            name: "valid_scalar_dyn_matrix",
            category: "valid_scalar",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Value,
            src: r#"
fn do_mod(a: int, b: int) -> int { a mod b }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mn1 = -9223372036854775807;
    let mx = 9223372036854775807;
    let lhs = [0, 1, -1, 7, -7, 42, -42, mx, mn1, mn];
    let rhs = [1, 2, -2, 3, -3, 7, -7, mx, mn];
    let out: [int] = [];
    for a in lhs {
        for b in rhs {
            out.push(do_mod(a, b));
        }
    }
    for a in [0, 1, -1, 7, -7, 42, -42, mx, mn1] {
        out.push(do_mod(a, -1));
    }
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
            name: "valid_scalar_imm_matrix",
            category: "valid_scalar_imm",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(5),
            kind: CaseKind::Value,
            src: r#"
const MIN_I64: int = -9223372036854775807 - 1;
const MAX_I64: int = 9223372036854775807;
fn mod_m1(x: int) -> int { x mod -1 }
fn mod_1(x: int) -> int { x mod 1 }
fn mod_2(x: int) -> int { x mod 2 }
fn mod_m2(x: int) -> int { x mod -2 }
fn mod_7(x: int) -> int { x mod 7 }
fn mod_m7(x: int) -> int { x mod -7 }
fn mod_max(x: int) -> int { x mod MAX_I64 }
fn mod_min(x: int) -> int { x mod MIN_I64 }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mn1 = -9223372036854775807;
    let mx = 9223372036854775807;
    let all = [0, 1, -1, 7, -7, 42, -42, mx, mn1, mn];
    let out: [int] = [];
    for a in all {
        out.push(mod_1(a));
        out.push(mod_2(a));
        out.push(mod_m2(a));
        out.push(mod_7(a));
        out.push(mod_m7(a));
        out.push(mod_max(a));
        out.push(mod_min(a));
    }
    for a in [0, 1, -1, 7, -7, 42, -42, mx, mn1] {
        out.push(mod_m1(a));
    }
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 2. VALID COLLECTED (BulkEval) REMAINDERS
        // =====================================================================
        CaseSpec {
            name: "valid_bulk_collect_mod_dyn_and_imm",
            category: "valid_bulk",
            min_bulk: 2,
            max_bulk: None,
            expected_proved_mods: None,
            kind: CaseKind::Value,
            src: r#"
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mn1 = -9223372036854775807;
    let mx = 9223372036854775807;
    let xs = [0, 1, -1, 7, -7, 42, -42, mx, mn1, mn];
    let d = -3;
    let a = for x in xs collect (x mod d);
    let b = for x in xs collect (x mod -2);
    let safe_xs = [0, 1, -1, 42, -42, mx, mn1];
    let c = for x in safe_xs collect (x mod -1);
    let out: [int] = [];
    for v in a { out.push(v); }
    for v in b { out.push(v); }
    for v in c { out.push(v); }
    out
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 3. DEPENDENT OCTAGON PROVED-SAFE CONTROLS
        // =====================================================================
        CaseSpec {
            name: "valid_octagon_proved_safe_controls",
            category: "valid_octagon",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(4),
            kind: CaseKind::Value,
            src: r#"
fn mod_pos(x: int, d: int where it > 0) -> int { x mod d }
fn mod_le_neg2(x: int, d: int where it <= -2) -> int { x mod d }
fn mod_nonneg_neg(x: int where it >= 0, d: int where it < 0) -> int { x mod d }
fn mod_bounded_imm_m1(x: int where it >= -100) -> int { x mod -1 }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mx = 9223372036854775807;
    [
        mod_pos(mn, 1),
        mod_pos(mn, 2),
        mod_pos(mn, 7),
        mod_pos(mn, mx),
        mod_pos(-7, 3),
        mod_le_neg2(mn, -2),
        mod_le_neg2(mn, -7),
        mod_le_neg2(mn, mn),
        mod_le_neg2(7, -3),
        mod_nonneg_neg(0, -1),
        mod_nonneg_neg(42, -1),
        mod_nonneg_neg(mx, -1),
        mod_nonneg_neg(42, -5),
        mod_bounded_imm_m1(-100),
        mod_bounded_imm_m1(0),
        mod_bounded_imm_m1(42),
        mod_bounded_imm_m1(mx),
    ]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 4. UNTAKEN BRANCH & EMPTY LOOP CONTROLS
        // =====================================================================
        CaseSpec {
            name: "valid_untaken_branch_and_empty_loop_controls",
            category: "valid_control",
            min_bulk: 1,
            max_bulk: None,
            expected_proved_mods: Some(0),
            kind: CaseKind::Value,
            src: r#"
fn guarded_imm_zero(flag: bool, x: int) -> int {
    if flag { x mod 0 } else { x + 1 }
}
fn guarded_imm_m1(flag: bool, x: int) -> int {
    if flag { x mod -1 } else { x + 2 }
}
fn guarded_dyn(flag: bool, x: int, d: int) -> int {
    if flag { x mod d } else { x + 3 }
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let empty: [int] = [];
    let e1 = for x in empty collect (x mod 0);
    let e2 = for x in empty collect (x mod -1);
    [
        guarded_imm_zero(false, mn),
        guarded_imm_m1(false, mn),
        guarded_dyn(false, mn, -1),
        guarded_dyn(false, mn, 0),
        e1.len(),
        e2.len(),
    ]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 5. MIN % -1 TRAPS (DYNAMIC, IMMEDIATE, CONST-LHS, BULK, DISCARDED)
        // =====================================================================
        CaseSpec {
            name: "trap_min_mod_neg1_dyn_scalar",
            category: "min_neg1",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn do_mod(a: int, b: int) -> int { a mod b }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let d = -1;
    [do_mod(mn, d)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_min_mod_neg1_imm_scalar",
            category: "min_neg1_imm",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_m1(a: int) -> int { a mod -1 }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_m1(mn)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_min_const_lhs_dyn_neg1",
            category: "min_neg1",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
const MIN_I64: int = -9223372036854775807 - 1;
fn mod_from_min(d: int) -> int { MIN_I64 mod d }
fn run_case() -> [int] {
    [mod_from_min(-1)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_min_mod_neg1_runtime_const_expr",
            category: "min_neg1_imm",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
const MIN_I64: int = -9223372036854775807 - 1;
fn run_case() -> [int] {
    [MIN_I64 mod -1]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_min_mod_neg1_bulk_dyn",
            category: "min_neg1_bulk",
            min_bulk: 1,
            max_bulk: None,
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let xs = [0, 1, -1, mn, 2];
    let d = -1;
    for x in xs collect (x mod d)
}
fn scalar_control() -> [int] {
    let mn = -9223372036854775807 - 1;
    let xs = [0, 1, -1, mn, 2];
    let d = -1;
    let out: [int] = [];
    for x in xs { out.push(x mod d); }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_min_mod_neg1_bulk_imm",
            category: "min_neg1_bulk",
            min_bulk: 1,
            max_bulk: None,
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let xs = [0, 42, mn, 7];
    for x in xs collect (x mod -1)
}
fn scalar_control() -> [int] {
    let mn = -9223372036854775807 - 1;
    let xs = [0, 42, mn, 7];
    let out: [int] = [];
    for x in xs { out.push(x mod -1); }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_min_mod_neg1_discarded_stmt",
            category: "min_neg1_imm",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int {
    let _ = x mod -1;
    42
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [f(mn)]
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 6. DEPENDENT OCTAGON TRAP CONTROLS (MUST NOT ELIDE OVERFLOW TRAP!)
        // =====================================================================
        CaseSpec {
            name: "trap_octagon_where_d_lt_0_min_neg1",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_neg(x: int, d: int where it < 0) -> int { x mod d }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_neg(mn, -1)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_octagon_where_d_range_neg5_neg1_min_neg1",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_neg_range(x: int, d: int where -5 <= it <= -1) -> int { x mod d }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_neg_range(mn, -1)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_octagon_where_d_eq_neg1_min_neg1",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_eq_neg1(x: int, d: int where it == -1) -> int { x mod d }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_eq_neg1(mn, -1)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_octagon_if_d_lt_0_min_neg1",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_if_neg(x: int, d: int) -> int {
    if d < 0 { x mod d } else { 0 }
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_if_neg(mn, -1)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_octagon_reassigned_lhs_min_neg1",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_reassigned_lhs(x: int) -> int {
    let a = 1;
    a = x;
    a mod -1
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_reassigned_lhs(mn)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_octagon_shadowed_lhs_min_neg1",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_shadowed_lhs(x: int) -> int {
    let a = 1;
    let a = x;
    a mod -1
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_shadowed_lhs(mn)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_octagon_if_mutated_lhs_min_neg1",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_if_mutated_lhs(flag: bool, x: int) -> int {
    let a = 1;
    if flag { a = x; }
    a mod -1
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_if_mutated_lhs(true, mn)]
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 7. DIVISOR ZERO TRAPS (DYNAMIC, IMMEDIATE, BULK, REASSIGNED, LOOP)
        // =====================================================================
        CaseSpec {
            name: "trap_div_zero_dyn_pos",
            category: "div_zero",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn do_mod(a: int, b: int) -> int { a mod b }
fn run_case() -> [int] { [do_mod(42, 0)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_zero_dyn_min",
            category: "div_zero",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn do_mod(a: int, b: int) -> int { a mod b }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [do_mod(mn, 0)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_zero_imm_scalar",
            category: "div_zero_imm",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_zero(a: int) -> int { a mod 0 }
fn run_case() -> [int] { [mod_zero(42)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_zero_imm_min",
            category: "div_zero_imm",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_zero(a: int) -> int { a mod 0 }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [mod_zero(mn)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_zero_bulk_dyn",
            category: "div_zero_bulk",
            min_bulk: 1,
            max_bulk: None,
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let xs = [1, 2, 3];
    let d = 0;
    for x in xs collect (x mod d)
}
fn scalar_control() -> [int] {
    let xs = [1, 2, 3];
    let d = 0;
    let out: [int] = [];
    for x in xs { out.push(x mod d); }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_zero_bulk_imm",
            category: "div_zero_bulk",
            min_bulk: 1,
            max_bulk: None,
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let xs = [1, 2, 3];
    for x in xs collect (x mod 0)
}
fn scalar_control() -> [int] {
    let xs = [1, 2, 3];
    let out: [int] = [];
    for x in xs { out.push(x mod 0); }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_zero_reassigned_divisor",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_reassigned_zero(x: int) -> int {
    let d = 2;
    d = 0;
    x mod d
}
fn run_case() -> [int] { [mod_reassigned_zero(42)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_zero_while_decrement",
            category: "octagon_trap",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn mod_while_zero(x: int) -> int {
    let d = 2;
    let acc = 0;
    while d > 0 {
        d = d - 1;
        acc = acc + (x mod d);
    }
    acc
}
fn run_case() -> [int] { [mod_while_zero(42)] }
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 8. TRAP-ORDER & SIDE-EFFECT PREFIX CONTROLS
        // =====================================================================
        CaseSpec {
            name: "trap_order_min_mod_neg1_imm_side_effect",
            category: "trap_order",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &["-9223372036854775808"],
            },
            src: r#"
fn side(v: int) -> int { echo(v); v }
fn emit_all() {
    let mn = -9223372036854775807 - 1;
    echo(side(mn) mod -1);
    echo(999);
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [side(mn) mod -1]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_order_min_mod_neg1_dyn_side_effects",
            category: "trap_order",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &["-9223372036854775808", "-1"],
            },
            src: r#"
fn side(v: int) -> int { echo(v); v }
fn emit_all() {
    let mn = -9223372036854775807 - 1;
    echo(side(mn) mod side(-1));
    echo(999);
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    [side(mn) mod side(-1)]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_order_div_zero_imm_side_effect",
            category: "trap_order",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "zero",
                check_scalar_control: false,
                expected_prefix_echoes: &["42"],
            },
            src: r#"
fn side(v: int) -> int { echo(v); v }
fn emit_all() {
    echo(side(42) mod 0);
    echo(999);
}
fn run_case() -> [int] { [side(42) mod 0] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_order_loop_prefix_before_min_neg1",
            category: "trap_order",
            min_bulk: 0,
            max_bulk: Some(0),
            expected_proved_mods: Some(0),
            kind: CaseKind::Trap {
                needle: "overflow",
                check_scalar_control: false,
                expected_prefix_echoes: &["0", "0"],
            },
            src: r#"
fn emit_all() {
    let mn = -9223372036854775807 - 1;
    let xs = [10, -10, mn, 20];
    for x in xs {
        echo(x mod -1);
    }
    echo(999);
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let xs = [10, -10, mn, 20];
    let out: [int] = [];
    for x in xs { out.push(x mod -1); }
    out
}
let OUT = run_case();
"#,
        },
    ]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_dir = args
        .windows(2)
        .find(|w| w[0] == "--out-dir")
        .map(|w| PathBuf::from(&w[1]))
        .expect("usage: wasm_rem_probe --out-dir <DIR> [--check-proofs]");
    let check_proofs = args.iter().any(|a| a == "--check-proofs");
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

    for spec in cases() {
        let (program, ir, sources) =
            Vm::compile_parts_ir(&[("<rem-probe>", spec.src)], library::std)
                .unwrap_or_else(|e| panic!("compile `{}` failed: {e:?}", spec.name));
        let bulk_in_ir = count_bulk(&ir);
        let proved_mods = count_proved_mods(&ir);
        assert!(
            bulk_in_ir >= spec.min_bulk,
            "case `{}` expected >= {} Inst::BulkEval in IR, got {}",
            spec.name,
            spec.min_bulk,
            bulk_in_ir
        );
        if let Some(max_b) = spec.max_bulk {
            assert!(
                bulk_in_ir <= max_b,
                "case `{}` expected <= {} Inst::BulkEval in IR, got {}",
                spec.name,
                max_b,
                bulk_in_ir
            );
        }
        if check_proofs
            && let Some(want_proved) = spec.expected_proved_mods
        {
            assert_eq!(
                proved_mods, want_proved,
                "case `{}` proved BinOp::Mod count mismatch: got {proved_mods}, want {want_proved}",
                spec.name
            );
        }

        let w = emit_waffle_ir(&ir, &program.strs, &Opts::default(), None, Some(&math), 0, 0)
            .unwrap_or_else(|e| panic!("emit_waffle_ir `{}` failed: {e:?}", spec.name));
        let mut check_names = vec!["run_case"];
        if program.root.functions.contains_key("emit_all") {
            check_names.push("emit_all");
        }
        if program.root.functions.contains_key("scalar_control") {
            check_names.push("scalar_control");
        }
        let skips = own_skips(&program, &w, &check_names);
        assert!(
            skips.is_empty(),
            "case `{}` unexpectedly skipped in wasmgen: {skips:?}",
            spec.name
        );
        wasmparser::validate(&w.bytes)
            .unwrap_or_else(|e| panic!("wasmparser::validate `{}` failed: {e:?}", spec.name));

        let wasm_file = format!("{}.wasm", spec.name);
        fs::write(out_dir.join(&wasm_file), &w.bytes).expect("write wasm");

        let run_case_export = program
            .root
            .functions
            .get("run_case")
            .map(|f| format!("b{}", f.body.index()))
            .expect("run_case export");
        let emit_all_export = program
            .root
            .functions
            .get("emit_all")
            .map(|f| format!("b{}", f.body.index()));
        let scalar_control_export = program
            .root
            .functions
            .get("scalar_control")
            .map(|f| format!("b{}", f.body.index()));

        let mut vm = Vm::new();
        vm.load_prebuilt(program, sources, library::std);
        let vm_res = vm.run();

        match spec.kind {
            CaseKind::Value => {
                vm_res.unwrap_or_else(|e| panic!("VM `{}` errored: {e}", spec.name));
                let out_val = vm
                    .resolve_name("OUT")
                    .unwrap_or_else(|| panic!("VM `{}` missing OUT", spec.name));
                let elems = capture_int_array(out_val);
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"category\": {},\n",
                        "      \"kind\": \"value\",\n",
                        "      \"wasm_file\": {},\n",
                        "      \"run_case_export\": {},\n",
                        "      \"emit_all_export\": {},\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"proved_mods_in_ir\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {},\n",
                        "      \"expected\": [{}]\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(spec.category),
                    json_escape(&wasm_file),
                    json_escape(&run_case_export),
                    json_escape(emit_all_export.as_deref().unwrap()),
                    bulk_in_ir,
                    proved_mods,
                    w.bodies.len(),
                    w.bytes.len(),
                    elems.join(", "),
                ));
            }
            CaseKind::Trap {
                needle,
                check_scalar_control,
                expected_prefix_echoes,
            } => {
                let err_str = vm_res
                    .expect_err(&format!("VM `{}` expected error `{needle}`", spec.name))
                    .to_string();
                let vm_matches_needle = err_str.to_lowercase().contains(needle);
                if check_proofs {
                    assert!(
                        vm_matches_needle,
                        "VM `{}` expected `{needle}`, got `{err_str}`",
                        spec.name
                    );
                }
                let sc_json = match (check_scalar_control, scalar_control_export.as_deref()) {
                    (true, Some(e)) => json_escape(e),
                    _ => "null".to_string(),
                };
                let ea_json = match emit_all_export.as_deref() {
                    Some(e) => json_escape(e),
                    None => "null".to_string(),
                };
                let prefix_json: Vec<String> = expected_prefix_echoes
                    .iter()
                    .map(|s| json_escape(s))
                    .collect();
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"category\": {},\n",
                        "      \"kind\": \"trap\",\n",
                        "      \"expected_vm_needle\": {},\n",
                        "      \"vm_error\": {},\n",
                        "      \"vm_matches_needle\": {},\n",
                        "      \"wasm_file\": {},\n",
                        "      \"run_case_export\": {},\n",
                        "      \"scalar_control_export\": {},\n",
                        "      \"emit_all_export\": {},\n",
                        "      \"expected_prefix_echoes\": [{}],\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"proved_mods_in_ir\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {}\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(spec.category),
                    json_escape(needle),
                    json_escape(err_str.lines().next().unwrap_or("")),
                    vm_matches_needle,
                    json_escape(&wasm_file),
                    json_escape(&run_case_export),
                    sc_json,
                    ea_json,
                    prefix_json.join(", "),
                    bulk_in_ir,
                    proved_mods,
                    w.bodies.len(),
                    w.bytes.len(),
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
        "EMITTED {} remainder parity cases into {}",
        case_json.len(),
        out_dir.display()
    );
}
