//! Standalone reproducible Wasm emission + matched native VM oracle probe
//! for integer shift semantics (`<<` and `>>`) in `lina-wasmgen` (#746).
//!
//! Compares native VM integer shift execution against real Node.js WebAssembly
//! execution (`wasm_shift_run.mjs`) across:
//! - Valid boundary shift counts (`0, 1, 2, 31, 32, 62, 63`), both signs of LHS
//!   (`0, +1, -1, +42, -42, i64::MAX, i64::MIN`, alternating bit patterns),
//!   both directions (`<<`, `>>`), dynamic and constant RHS, scalar and collected
//!   (`for..collect` via `BulkEval` expanded to Wasm).
//! - Untaken-branch and empty-loop controls with invalid constant/dynamic shifts
//!   (must NOT trap and must pass `wasmparser::validate`).
//! - Invalid boundary shift counts (`64, 65, 128, -1, -64, -65, 2^32, 2^32+1,
//!   i64::MAX, i64::MIN`), both signs of LHS (including `0` and `i64::MIN`),
//!   both directions (`<<`, `>>`), dynamic and constant RHS, scalar and collected.
//! - Trap-order side-effect control (valid echoes emitted before invalid shift
//!   must be observed; code after invalid shift must not run).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use lina_api as api;
use lina_compile::{Inst, Ir};
use lina_library as library;
use lina_vm::{Captured, Vm};
use lina_wasmgen::{MathNatives, Opts, wfull::emit_waffle_ir};

#[derive(Clone, Copy)]
enum CaseKind {
    /// Expected to succeed in both VM and Wasm, returning an `[int]` array matching
    /// exact bit-for-bit values/order in both `emit_all` (echo) and linear memory `TAG_ARRAY`.
    Value,
    /// Expected to fault in VM (matching needle, e.g. `"shift"`) and trap in Wasm.
    /// If `expected_prefix_echoes` is non-empty, `emit_all` must emit exactly those
    /// echoes before trapping.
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
        // 1. VALID SHIFTS: scalar & collected, both signs, both directions
        // =====================================================================
        CaseSpec {
            name: "valid_scalar_shl_matrix",
            category: "valid_scalar",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Value,
            src: r#"
fn do_shl(x: int, s: int) -> int { x << s }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mx = 9223372036854775807;
    let vals = [0, 1, -1, 42, -42, 6148914691236517205, -6148914691236517206, mx, mn];
    let cnts = [0, 1, 2, 31, 32, 62, 63];
    let out: [int] = [];
    for v in vals {
        for c in cnts {
            out.push(do_shl(v, c));
        }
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
            name: "valid_scalar_shr_matrix",
            category: "valid_scalar",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Value,
            src: r#"
fn do_shr(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mx = 9223372036854775807;
    let vals = [0, 1, -1, 42, -42, 6148914691236517205, -6148914691236517206, mx, mn];
    let cnts = [0, 1, 2, 31, 32, 62, 63];
    let out: [int] = [];
    for v in vals {
        for c in cnts {
            out.push(do_shr(v, c));
        }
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
            name: "valid_scalar_const_rhs_shifts",
            category: "valid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Value,
            src: r#"
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mx = 9223372036854775807;
    let vals = [0, 1, -1, 42, -42, mx, mn];
    let out: [int] = [];
    for x in vals {
        out.push(x << 0);
        out.push(x << 1);
        out.push(x << 31);
        out.push(x << 32);
        out.push(x << 62);
        out.push(x << 63);
        out.push(x >> 0);
        out.push(x >> 1);
        out.push(x >> 31);
        out.push(x >> 32);
        out.push(x >> 62);
        out.push(x >> 63);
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
            name: "valid_collected_all_64_counts",
            category: "valid_collected",
            min_bulk: 4,
            max_bulk: None,
            kind: CaseKind::Value,
            src: r#"
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mx = 9223372036854775807;
    let a = for i in 0..=63 collect (1 << i);
    let b = for i in 0..=63 collect (-1 << i);
    let c = for i in 0..=63 collect (mn >> i);
    let d = for i in 0..=63 collect (mx >> i);
    let out: [int] = [];
    for x in a { out.push(x); }
    for x in b { out.push(x); }
    for x in c { out.push(x); }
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
            name: "valid_collected_word_array_operands",
            category: "valid_collected",
            min_bulk: 6,
            max_bulk: None,
            kind: CaseKind::Value,
            src: r#"
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mx = 9223372036854775807;
    let xs = [0, 1, -1, 42, -42, mx, mn];
    let cnts = [0, 1, 2, 31, 32, 62, 63];
    let n = xs.len();
    let a = for x in xs collect (x << 3);
    let b = for x in xs collect (x >> 3);
    let c = for s in cnts collect (-42 << s);
    let d = for s in cnts collect (-42 >> s);
    let e = for i in 0..n collect (xs[i] << cnts[i]);
    let f = for i in 0..n collect (xs[i] >> cnts[i]);
    let out: [int] = [];
    for x in a { out.push(x); }
    for x in b { out.push(x); }
    for x in c { out.push(x); }
    for x in d { out.push(x); }
    for x in e { out.push(x); }
    for x in f { out.push(x); }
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
            name: "valid_untaken_and_empty_invalid_shifts",
            category: "valid_control",
            min_bulk: 3,
            max_bulk: None,
            kind: CaseKind::Value,
            src: r#"
fn guard_const(flag: bool, x: int) -> int {
    let a = if flag { x << 64 } else { 11 };
    let b = if flag { x << -1 } else { 22 };
    let c = if flag { x >> 64 } else { 33 };
    let d = if flag { x >> -1 } else { 44 };
    let e = if flag { 1 << 64 } else { 77 };
    a + b + c + d + e
}
fn guard_dyn(flag: bool, x: int, bad_s: int) -> int {
    if flag { (x << bad_s) + (x >> bad_s) } else { 55 }
}
fn run_case() -> [int] {
    let empty_xs: [int] = [];
    let e0 = for i in 0..0 collect (1 << 64);
    let e1 = for i in 5..2 collect (-1 >> -1);
    let e2 = for s in empty_xs collect (1 << s);
    let out = [
        guard_const(false, 7),
        guard_dyn(false, -7, 64),
        guard_dyn(false, -7, -1),
        e0.len() + e1.len() + e2.len(),
    ];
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
            name: "valid_self_shift_phi_and_nested",
            category: "valid_scalar",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Value,
            src: r#"
fn phi_shl(flag: bool, x: int) -> int {
    let s = if flag { 1 } else { 63 };
    x << s
}
fn phi_shr(flag: bool, x: int) -> int {
    let s = if flag { 1 } else { 63 };
    x >> s
}
fn run_case() -> [int] {
    let mn = -9223372036854775807 - 1;
    let mx = 9223372036854775807;
    let self_vals = [0, 1, 2, 3, 62, 63];
    let out: [int] = [];
    for x in self_vals {
        out.push(x << x);
        out.push(x >> x);
    }
    let xs = [1, -1, mx, mn];
    for x in xs {
        out.push(phi_shl(true, x));
        out.push(phi_shl(false, x));
        out.push(phi_shr(true, x));
        out.push(phi_shr(false, x));
        out.push((x << 3) >> 2);
        out.push((x >> 1) << 1);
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
        // 2. INVALID SCALAR DYNAMIC SHIFTS (<< and >>, positive & negative LHS)
        // =====================================================================
        CaseSpec {
            name: "trap_scalar_shl_64",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shl_i(x: int, s: int) -> int { x << s }
fn run_case() -> [int] { [shl_i(1, 64)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shl_65_neg_lhs",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shl_i(x: int, s: int) -> int { x << s }
fn run_case() -> [int] { [shl_i(-1, 65)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shl_neg1",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shl_i(x: int, s: int) -> int { x << s }
fn run_case() -> [int] { [shl_i(1, -1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shl_neg64_neg_lhs",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shl_i(x: int, s: int) -> int { x << s }
fn run_case() -> [int] { [shl_i(-42, -64)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shl_u32_wrap",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shl_i(x: int, s: int) -> int { x << s }
fn run_case() -> [int] { [shl_i(1, 4294967296)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shl_i64_max_zero_lhs",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shl_i(x: int, s: int) -> int { x << s }
fn run_case() -> [int] { [shl_i(0, 9223372036854775807)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shl_i64_min",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shl_i(x: int, s: int) -> int { x << s }
fn run_case() -> [int] { [shl_i(-1, -9223372036854775807 - 1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shr_64",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shr_i(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] { [shr_i(256, 64)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shr_65_neg_lhs",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shr_i(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] { [shr_i(-256, 65)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shr_neg1_neg_lhs",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shr_i(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] { [shr_i(-1, -1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shr_neg64_min_lhs",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shr_i(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] { [shr_i(-9223372036854775807 - 1, -64)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shr_u32_wrap_plus1",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shr_i(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] { [shr_i(-42, 4294967297)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shr_i64_max_zero_lhs",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shr_i(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] { [shr_i(0, 9223372036854775807)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_scalar_shr_i64_min",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn shr_i(x: int, s: int) -> int { x >> s }
fn run_case() -> [int] { [shr_i(42, -9223372036854775807 - 1)] }
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 3. INVALID SCALAR CONSTANT-RHS SHIFTS
        // =====================================================================
        CaseSpec {
            name: "trap_const_rhs_shl_64",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int { x << 64 }
fn run_case() -> [int] { [f(1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_const_rhs_shl_neg1",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int { x << -1 }
fn run_case() -> [int] { [f(-1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_const_rhs_shr_64",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int { x >> 64 }
fn run_case() -> [int] { [f(-256)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_const_rhs_shr_neg1",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int { x >> -1 }
fn run_case() -> [int] { [f(256)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_const_both_shl_64",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f() -> int { 1 << 64 }
fn run_case() -> [int] { [f()] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_const_rhs_shl_u32_wrap",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int { x << 4294967296 }
fn run_case() -> [int] { [f(1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_const_rhs_taken_branch_shl_64",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(flag: bool, x: int) -> int {
    if flag { x << 64 } else { 0 }
}
fn run_case() -> [int] { [f(true, 1)] }
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 4. INVALID COLLECTED (`for..collect` BulkEval) SHIFTS + SCALAR CONTROL
        // =====================================================================
        CaseSpec {
            name: "trap_collect_shl_64_with_scalar_control",
            category: "invalid_collected",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    for i in 62..65 collect (1 << i)
}
fn scalar_control() -> [int] {
    let out: [int] = [];
    for i in 62..65 {
        if i >= 0 { out.push(1 << i); }
    }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_collect_shl_neg1",
            category: "invalid_collected",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    for i in -1..3 collect (-1 << i)
}
fn scalar_control() -> [int] {
    let out: [int] = [];
    for i in -1..3 {
        if i <= 10 { out.push(-1 << i); }
    }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_collect_shr_64",
            category: "invalid_collected",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    for i in 62..65 collect (-256 >> i)
}
fn scalar_control() -> [int] {
    let out: [int] = [];
    for i in 62..65 {
        if i >= 0 { out.push(-256 >> i); }
    }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_collect_shr_neg1",
            category: "invalid_collected",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: true,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    for i in -1..3 collect (-256 >> i)
}
fn scalar_control() -> [int] {
    let out: [int] = [];
    for i in -1..3 {
        if i <= 10 { out.push(-256 >> i); }
    }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_collect_array_shl_u32_wrap",
            category: "invalid_collected",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let cnts = [0, 1, 4294967296];
    for s in cnts collect (7 << s)
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_collect_array_shr_i64_min",
            category: "invalid_collected",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let cnts = [0, 63, -9223372036854775807 - 1];
    for s in cnts collect (-7 >> s)
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_collect_const_rhs_shl_64",
            category: "invalid_collected_const",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let xs = [1, -1, 0];
    for x in xs collect (x << 64)
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_collect_const_rhs_shr_neg1",
            category: "invalid_collected_const",
            min_bulk: 1,
            max_bulk: None,
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn run_case() -> [int] {
    let xs = [1, -1, 0];
    for x in xs collect (x >> -1)
}
let OUT = run_case();
"#,
        },
        // =====================================================================
        // 5. TRAP-ORDER EXECUTION CONTROL (prefix echoes observed before trap)
        // =====================================================================
        CaseSpec {
            name: "trap_order_echo_before_invalid_shift",
            category: "trap_order",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &["4611686018427387904", "-9223372036854775808"],
            },
            src: r#"
fn emit_all() {
    for i in 62..66 {
        echo(1 << i);
    }
    echo(999);
}
fn run_case() -> [int] {
    let out: [int] = [];
    for i in 62..66 {
        out.push(1 << i);
    }
    out
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_self_shift_64",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn self_shl(x: int) -> int { x << x }
fn run_case() -> [int] { [self_shl(64)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_self_shift_neg1",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn self_shr(x: int) -> int { x >> x }
fn run_case() -> [int] { [self_shr(-1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_phi_shift_count_64",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(flag: bool, x: int) -> int {
    let s = if flag { 64 } else { 1 };
    x << s
}
fn run_case() -> [int] { [f(true, 1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_nested_inner_invalid_shift",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int { (x << 64) >> 1 }
fn run_case() -> [int] { [f(1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_nested_outer_invalid_shift",
            category: "invalid_scalar_const",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(x: int) -> int { (x << 2) >> 64 }
fn run_case() -> [int] { [f(1)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_order_side_effect_lhs_const_rhs_64",
            category: "trap_order",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &["123"],
            },
            src: r#"
fn side(v: int) -> int { echo(v); v }
fn emit_all() {
    echo(side(123) << 64);
    echo(999);
}
fn run_case() -> [int] { [side(123) << 64] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_order_side_effect_both_dyn_64",
            category: "trap_order",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &["7", "64"],
            },
            src: r#"
fn side(v: int) -> int { echo(v); v }
fn emit_all() {
    echo(side(7) << side(64));
    echo(999);
}
fn run_case() -> [int] { [side(7) << side(64)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_discard_let_shift_64",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(s: int) -> int {
    let _ = 1 << s;
    42
}
fn run_case() -> [int] { [f(64)] }
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_discard_stmt_shift_neg1",
            category: "invalid_scalar_dyn",
            min_bulk: 0,
            max_bulk: Some(0),
            kind: CaseKind::Trap {
                needle: "shift",
                check_scalar_control: false,
                expected_prefix_echoes: &[],
            },
            src: r#"
fn f(s: int) -> int {
    -1 >> s;
    42
}
fn run_case() -> [int] { [f(-1)] }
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
        .expect("usage: wasm_shift_probe --out-dir <DIR>");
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
            Vm::compile_parts_ir(&[("<shift-probe>", spec.src)], library::std)
                .unwrap_or_else(|e| panic!("compile `{}` failed: {e:?}", spec.name));
        let bulk_in_ir = count_bulk(&ir);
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
                assert!(
                    err_str.to_lowercase().contains(needle),
                    "VM `{}` expected `{needle}`, got `{err_str}`",
                    spec.name
                );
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
                        "      \"wasm_file\": {},\n",
                        "      \"run_case_export\": {},\n",
                        "      \"scalar_control_export\": {},\n",
                        "      \"emit_all_export\": {},\n",
                        "      \"expected_prefix_echoes\": [{}],\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {}\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(spec.category),
                    json_escape(needle),
                    json_escape(err_str.lines().next().unwrap_or("")),
                    json_escape(&wasm_file),
                    json_escape(&run_case_export),
                    sc_json,
                    ea_json,
                    prefix_json.join(", "),
                    bulk_in_ir,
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
        "EMITTED {} shift parity cases into {}",
        case_json.len(),
        out_dir.display()
    );
}
