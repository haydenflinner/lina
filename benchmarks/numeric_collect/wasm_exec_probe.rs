//! Standalone reproducible Wasm emission + matched native VM oracle probe
//! for generic `for..collect` BulkEval lowering (#735).
//!
//! Compiles each test case through `Vm::compile_parts_ir` with `library::std`,
//! executes it on the matched native VM to record exact expected values/order
//! (or exact fault message), emits Wasm via `lina_wasmgen::wfull::emit_waffle_ir`
//! (following `crates/wasmgen/tests/emit_waffle.rs` MathNatives & ABI), validates
//! with `wasmparser::validate`, and writes `.wasm` artifacts + `manifest.json`
//! for execution under local Node.js `WebAssembly` (`wasm_exec_run.mjs`).

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::path::PathBuf;

use lina_api as api;
use lina_compile::{BulkInputKind, BulkPlan, BulkStep, BulkType, Inst, Ir};
use lina_library as library;
use lina_vm::{Captured, Vm};
use lina_wasmgen::{MathNatives, Opts, wfull::emit_waffle_ir};

#[derive(Clone, Copy, Debug)]
enum ElemKind {
    Int,
    Float,
}

#[derive(Clone, Copy)]
enum CaseKind {
    Value(ElemKind),
    Trap(&'static str),
    /// Pre-existing wasmgen vs VM divergence verified against a scalar non-BulkEval control.
    PreexistingGap(&'static str),
}

struct CaseSpec {
    name: &'static str,
    kind: CaseKind,
    min_bulk: usize,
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
        CaseSpec {
            name: "squares",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 0..8 collect i * i
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "inclusive_nonzero_start",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 3,
            src: r#"
fn run_case() -> [int] {
    let a = for i in 3..=7 collect i * 2 + 1;
    let b = for i in -2..=2 collect i * i - i;
    let c = for i in 9223372036854775805..=9223372036854775806 collect i - 9223372036854775800;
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
            name: "empty_ranges",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 6,
            src: r#"
fn run_case() -> [int] {
    let empty_xs: [int] = [];
    let e0 = for i in 0..0 collect (10 ÷ i);
    let e1 = for i in 5..2 collect (10 ÷ i);
    let e2 = for i in 5..=4 collect (10 ÷ i);
    let e3 = for i in 9223372036854775807..=9223372036854775806 collect (10 ÷ 0);
    let e4 = for i in -3 collect (10 ÷ 0);
    let e5 = for x in empty_xs collect (10 ÷ x);
    let out = [101];
    for x in e0 { out.push(x); }
    for x in e1 { out.push(x); }
    for x in e2 { out.push(x); }
    for x in e3 { out.push(x); }
    for x in e4 { out.push(x); }
    for x in e5 { out.push(x); }
    out.push(e0.len() + e1.len() + e2.len() + e3.len() + e4.len() + e5.len());
    out.push(202);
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
            name: "copy_int_unaliased",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    let src = [10, 20, 30, 40];
    let cp = for x in src collect x;
    cp[1] = 999;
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
            name: "copy_float_affine",
            kind: CaseKind::Value(ElemKind::Float),
            min_bulk: 1,
            src: r#"
fn run_case() -> [float] {
    let src = [1.5, -2.25, 0.0, 4.75];
    for x in src collect x * 2.0 + 0.5
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "stencil_boundary_selection",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    let xs = [2, 5, 11, 7, 3];
    let n = xs.len();
    for i in 0..n collect {
        let prev = if i == 0 { xs[0] } else { xs[i - 1] };
        let next = if i + 1 == n { xs[n - 1] } else { xs[i + 1] };
        prev * 100 + xs[i] * 10 + next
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
            name: "float_fill",
            kind: CaseKind::Value(ElemKind::Float),
            min_bulk: 3,
            src: r#"
struct Item { tag: str }
fn run_case() -> [float] {
    let items = [Item { tag = "a" }, Item { tag = "b" }, Item { tag = "c" }];
    let z = for _ in 0..4 collect 0.0;
    let c = for _ in 0..3 collect -1.25;
    let s = for _ in items collect 2.5;
    let out: [float] = [];
    for x in z { out.push(x); }
    for x in c { out.push(x); }
    for x in s { out.push(x); }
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
            name: "trig_and_math",
            kind: CaseKind::Value(ElemKind::Float),
            min_bulk: 3,
            src: r#"
fn run_case() -> [float] {
    let a = for i in 0..5 collect (i.to_float() * 0.5).sin() + (i.to_float() * 0.5).cos();
    let b = for i in 1..=4 collect i.to_float().pow(2.0) + i.to_float().ln();
    let xs = [-4.0, 0.0, 9.0, 2.25];
    let c = for x in xs collect x.abs().sqrt().max(0.5).min(2.5);
    let out: [float] = [];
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
            name: "nested_branches",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in -3..=6 collect {
        if i < 0 {
            if i mod 2 == 0 { i * 10 } else { -i * 100 }
        } else {
            if i == 0 {
                777
            } else if i < 4 {
                i * i
            } else {
                i + 1000
            }
        }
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
            name: "two_collects_one_fn",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 2,
            src: r#"
fn run_case() -> [int] {
    let first = for i in 1..=6 collect i * 3 - 1;
    let n = first.len();
    let second = for i in 0..n collect {
        let rev = first[n - 1 - i];
        first[i] + rev * 10
    };
    let out: [int] = [];
    for x in first { out.push(x); }
    for x in second { out.push(x); }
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
            name: "count_and_helper_inline",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 1,
            src: r#"
fn clamp_i(x: int, lo: int, hi: int) -> int {
    if x < lo { lo } else if x > hi { hi } else { x }
}
fn run_case() -> [int] {
    for i in 7 collect clamp_i(i - 2, 0, 3)
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "int_minmax_abs_and_bitwise",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 3,
            src: r#"
fn run_case() -> [int] {
    let a = for i in -3..=3 collect i.abs() + i.min(1) + i.max(-1);
    let b = for i in 0..5 collect ((i & 3) | 4) + (~i & 7) + ((i << 2) >> 1);
    let c = for i in 1..=5 collect (i * 10) ÷ 3 + (i * 10) mod 3;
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
            name: "int_array_neg_and_abs",
            kind: CaseKind::Value(ElemKind::Int),
            min_bulk: 2,
            src: r#"
fn run_case() -> [int] {
    let xs = [-5, 0, 7, -42];
    let negs = for x in xs collect -x;
    let abss = for x in xs collect x.abs();
    let out: [int] = [];
    for x in negs { out.push(x); }
    for x in abss { out.push(x); }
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
            name: "float_array_neg_and_abs",
            kind: CaseKind::Value(ElemKind::Float),
            min_bulk: 2,
            src: r#"
fn run_case() -> [float] {
    let xs = [-5.5, 0.0, 7.25, -0.25];
    let negs = for x in xs collect -x;
    let abss = for x in xs collect x.abs();
    let out: [float] = [];
    for x in negs { out.push(x); }
    for x in abss { out.push(x); }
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
            name: "int_div_float_and_rounding",
            kind: CaseKind::Value(ElemKind::Float),
            min_bulk: 2,
            src: r#"
fn run_case() -> [float] {
    let a = for i in -2..=3 collect i / 2;
    let xs = [-2.7, -2.5, -0.25, 0.0, 0.25, 2.5, 2.7];
    let b = for x in xs collect x.floor() + x.ceil() * 10.0 + x.round() * 100.0;
    let out: [float] = [];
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
            name: "trig_tan_exp",
            kind: CaseKind::Value(ElemKind::Float),
            min_bulk: 1,
            src: r#"
fn run_case() -> [float] {
    for i in 0..4 collect (i.to_float() * 0.25).tan() + (i.to_float() * 0.25).exp()
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // ---- Checked small overflow & fault trap probes ----
        CaseSpec {
            name: "trap_inclusive_overflow",
            kind: CaseKind::Trap("overflow"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 5..=9223372036854775807 collect i
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_inclusive_max_self",
            kind: CaseKind::Trap("overflow"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 9223372036854775807..=9223372036854775807 collect i
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_int_add_overflow",
            kind: CaseKind::Trap("overflow"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 0..3 collect 9223372036854775807 + i
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_int_sub_overflow",
            kind: CaseKind::Trap("overflow"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 0..3 collect (-9223372036854775807 - 1) - i
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_int_mul_overflow",
            kind: CaseKind::Trap("overflow"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 1..4 collect 9223372036854775807 * i
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_int_abs_min_overflow",
            kind: CaseKind::Trap("overflow"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    let xs = [-5, -9223372036854775807 - 1, 7];
    for x in xs collect x.abs()
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_int_neg_min_overflow",
            kind: CaseKind::Trap("overflow"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    let xs = [-5, -9223372036854775807 - 1, 7];
    for x in xs collect -x
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_div_by_zero",
            kind: CaseKind::Trap("zero"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 0..3 collect 10 ÷ i
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_mod_by_zero",
            kind: CaseKind::Trap("zero"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 0..3 collect 10 mod i
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_index_oob",
            kind: CaseKind::Trap("bounds"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    let xs = [1, 2, 3];
    for i in 0..5 collect xs[i]
}
let OUT = run_case();
"#,
        },
        CaseSpec {
            name: "trap_neg_index_oob",
            kind: CaseKind::Trap("bounds"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    let xs = [1, 2, 3];
    for i in 0..3 collect xs[i - 1]
}
let OUT = run_case();
"#,
        },
        // ---- Pre-existing wasmgen gap control (NOT a BulkEval regression) ----
        // wfull.rs:2917-2930 lowers BinOp::BitShiftLeft/Right directly to Wasm I64Shl/I64ShrS
        // (mod-64 masked per WebAssembly spec) without a <0 || >=64 trap check.
        // We emit BOTH a for..collect BulkEval version and a plain scalar control to prove
        // expanded BulkEval matches scalar wasmgen identically.
        CaseSpec {
            name: "gap_shift_oob_bulk_vs_scalar",
            kind: CaseKind::PreexistingGap("shift"),
            min_bulk: 1,
            src: r#"
fn run_case() -> [int] {
    for i in 62..65 collect 1 << i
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
    ]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_dir = args
        .windows(2)
        .find(|w| w[0] == "--out-dir")
        .map(|w| PathBuf::from(&w[1]))
        .expect("usage: wasm_exec_probe --out-dir <DIR>");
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
    let mut neg_ctrl_skips = 0usize;

    for spec in cases() {
        let (program, mut ir, sources) =
            Vm::compile_parts_ir(&[("<probe>", spec.src)], library::std)
                .unwrap_or_else(|e| panic!("compile `{}` failed: {e:?}", spec.name));
        let bulk_in_ir = count_bulk(&ir);
        assert!(
            bulk_in_ir >= spec.min_bulk,
            "case `{}` expected >= {} Inst::BulkEval in IR, got {}",
            spec.name,
            spec.min_bulk,
            bulk_in_ir
        );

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

        if spec.name == "squares" {
            ir.bulk_plans[0] = BulkPlan {
                inputs: vec![BulkInputKind::Gather(BulkType::Int)],
                output: BulkType::Int,
                reuse_input: None,
                num_regs: 1,
                result_reg: 0,
                has_branch: false,
                steps: vec![BulkStep::LoadInput { dst: 0, input: 0 }],
            };
            let w_ctrl =
                emit_waffle_ir(&ir, &program.strs, &Opts::default(), None, Some(&math), 0, 0)
                    .expect("neg control emit");
            neg_ctrl_skips = w_ctrl
                .skipped
                .iter()
                .filter(|s| s.reason.contains("bulk_eval"))
                .count();
            assert!(
                neg_ctrl_skips >= 1,
                "negative control expected >=1 bulk_eval skip"
            );
            wasmparser::validate(&w_ctrl.bytes).expect("neg control valid wasm");
        }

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
            CaseKind::Value(elem_kind) => {
                vm_res.unwrap_or_else(|e| panic!("VM `{}` errored: {e}", spec.name));
                let out_val = vm
                    .resolve_name("OUT")
                    .unwrap_or_else(|| panic!("VM `{}` missing OUT", spec.name));
                let elems = capture_array(out_val, elem_kind);
                let ek = match elem_kind {
                    ElemKind::Int => "int",
                    ElemKind::Float => "float",
                };
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"kind\": \"value\",\n",
                        "      \"elem_kind\": {},\n",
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
                    json_escape(ek),
                    json_escape(&wasm_file),
                    json_escape(&run_case_export),
                    json_escape(emit_all_export.as_deref().unwrap()),
                    bulk_in_ir,
                    w.bodies.len(),
                    w.bytes.len(),
                    elems.join(", "),
                ));
            }
            CaseKind::Trap(needle) => {
                let err_str = vm_res
                    .expect_err(&format!("VM `{}` expected error `{needle}`", spec.name))
                    .to_string();
                assert!(
                    err_str.to_lowercase().contains(needle),
                    "VM `{}` expected `{needle}`, got `{err_str}`",
                    spec.name
                );
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"kind\": \"trap\",\n",
                        "      \"expected_vm_needle\": {},\n",
                        "      \"vm_error\": {},\n",
                        "      \"wasm_file\": {},\n",
                        "      \"run_case_export\": {},\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {}\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(needle),
                    json_escape(err_str.lines().next().unwrap_or("")),
                    json_escape(&wasm_file),
                    json_escape(&run_case_export),
                    bulk_in_ir,
                    w.bodies.len(),
                    w.bytes.len(),
                ));
            }
            CaseKind::PreexistingGap(needle) => {
                let err_str = vm_res
                    .expect_err(&format!("VM `{}` expected error `{needle}`", spec.name))
                    .to_string();
                assert!(
                    err_str.to_lowercase().contains(needle),
                    "VM `{}` expected `{needle}`, got `{err_str}`",
                    spec.name
                );
                case_json.push(format!(
                    concat!(
                        "    {{\n",
                        "      \"name\": {},\n",
                        "      \"kind\": \"preexisting_gap\",\n",
                        "      \"expected_vm_needle\": {},\n",
                        "      \"vm_error\": {},\n",
                        "      \"wasm_file\": {},\n",
                        "      \"run_case_export\": {},\n",
                        "      \"scalar_control_export\": {},\n",
                        "      \"bulk_eval_in_ir\": {},\n",
                        "      \"emitted_bodies\": {},\n",
                        "      \"wasm_bytes\": {}\n",
                        "    }}"
                    ),
                    json_escape(spec.name),
                    json_escape(needle),
                    json_escape(err_str.lines().next().unwrap_or("")),
                    json_escape(&wasm_file),
                    json_escape(&run_case_export),
                    json_escape(scalar_control_export.as_deref().unwrap()),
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
            "  \"neg_ctrl_bulk_eval_skips\": {},\n",
            "  \"native_names\": {{\n{}\n  }},\n",
            "  \"cases\": [\n{}\n  ]\n",
            "}}\n"
        ),
        echo_id,
        neg_ctrl_skips,
        natives_json.join(",\n"),
        case_json.join(",\n"),
    );

    fs::write(out_dir.join("manifest.json"), manifest).expect("write manifest.json");
    println!(
        "EMITTED {} cases (neg_ctrl_bulk_eval_skips={}) into {}",
        case_json.len(),
        neg_ctrl_skips,
        out_dir.display()
    );
}
