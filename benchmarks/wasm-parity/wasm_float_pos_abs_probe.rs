use std::collections::{BTreeMap, HashSet};
use std::env;
use std::fs;
use std::path::PathBuf;

use lina_api as api;
use lina_compile::{BulkFloatUnary, BulkStep, Inst, Ir, UnaryOp};
use lina_library as library;
use lina_vm::{Captured, Vm};
use lina_wasmgen::{MathNatives, Opts, wfull::emit_waffle_ir};
use wasmparser::{Operator, Parser, Payload};

#[derive(Clone, Copy, Debug)]
enum ElemKind {
    Int,
    Float,
}

struct CaseSpec {
    name: &'static str,
    category: &'static str,
    elem_kind: ElemKind,
    /// Optional helper function name whose IR + emitted Wasm body we inspect.
    inspect_fn: Option<&'static str>,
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

fn capture_array(val: Captured, elem_kind: ElemKind) -> Vec<String> {
    let Captured::Array(items) = val else {
        panic!("expected Captured::Array for OUT, got {val:?}");
    };
    items
        .into_iter()
        .map(|item| match (elem_kind, item) {
            (ElemKind::Int, Captured::Int(i)) => format!("\"{i}\""),
            (ElemKind::Float, Captured::Float(f)) => {
                let kind = if f.is_nan() {
                    "NaN"
                } else if f.is_infinite() {
                    if f.is_sign_positive() {
                        "Infinity"
                    } else {
                        "-Infinity"
                    }
                } else if f == 0.0 && f.is_sign_negative() {
                    "-0.0"
                } else {
                    "finite"
                };
                format!(
                    "{{\"repr\":{},\"kind\":{},\"bits\":\"{:016x}\"}}",
                    json_escape(&format!("{f:?}")),
                    json_escape(kind),
                    f.to_bits()
                )
            }
            other => panic!("unexpected element kind/value: {other:?}"),
        })
        .collect()
}

fn count_body_ir_ops(
    body: &lina_compile::Body,
    float_abs_id: Option<u32>,
) -> (usize, usize, usize, usize) {
    let mut unary_pos = 0usize;
    let mut unary_neg = 0usize;
    let mut call_float_abs = 0usize;
    let mut bulk_eval = 0usize;
    for (_, blk) in body.blocks.iter() {
        for &iid in &blk.stream {
            match &body.instructions[iid] {
                Inst::UnaryOp {
                    op: UnaryOp::Positive,
                    ..
                } => unary_pos += 1,
                Inst::UnaryOp {
                    op: UnaryOp::Negative,
                    ..
                } => unary_neg += 1,
                Inst::CallNative { id, .. } if Some(id.index() as u32) == float_abs_id => {
                    call_float_abs += 1
                }
                Inst::BulkEval { .. } => bulk_eval += 1,
                _ => {}
            }
        }
    }
    (unary_pos, unary_neg, call_float_abs, bulk_eval)
}

fn count_bulk_float_abs_steps(ir: &Ir) -> usize {
    ir.bulk_plans
        .iter()
        .flat_map(|p| p.steps.iter())
        .filter(|s| {
            matches!(
                s,
                BulkStep::FloatUnary {
                    op: BulkFloatUnary::Abs,
                    ..
                }
            )
        })
        .count()
}

#[derive(Default)]
struct WasmFuncInspect {
    f64_abs: usize,
    f64_neg: usize,
    interesting_ops: Vec<String>,
}

/// Parse emitted Wasm bytes with `wasmparser` and extract actual operators for
/// the given defined function indices (matching `Wasmgen::bodies[*].func`).
fn inspect_wasm_funcs(bytes: &[u8], target_funcs: &HashSet<u32>) -> BTreeMap<u32, WasmFuncInspect> {
    let mut imported_funcs = 0u32;
    let mut defined_idx = 0u32;
    let mut out = BTreeMap::new();

    for payload in Parser::new(0).parse_all(bytes) {
        match payload.expect("wasmparser parse") {
            Payload::ImportSection(reader) => {
                for imp in reader {
                    let imp = imp.expect("import");
                    if matches!(imp.ty, wasmparser::TypeRef::Func(_)) {
                        imported_funcs += 1;
                    }
                }
            }
            Payload::CodeSectionEntry(body) => {
                let fidx = imported_funcs + defined_idx;
                defined_idx += 1;
                if !target_funcs.contains(&fidx) {
                    continue;
                }
                let mut info = WasmFuncInspect::default();
                let ops = body.get_operators_reader().expect("ops reader");
                for op in ops {
                    let op = op.expect("op");
                    match op {
                        Operator::F64Abs => {
                            info.f64_abs += 1;
                            info.interesting_ops.push("f64.abs".into());
                        }
                        Operator::F64Neg => {
                            info.f64_neg += 1;
                            info.interesting_ops.push("f64.neg".into());
                        }
                        Operator::F64Const { value } => {
                            let f = f64::from_bits(value.bits());
                            info.interesting_ops
                                .push(format!("f64.const({f:?}:0x{:016x})", value.bits()));
                        }
                        Operator::Call { function_index } => {
                            info.interesting_ops.push(format!("call({function_index})"));
                        }
                        Operator::I64Eq => info.interesting_ops.push("i64.eq".into()),
                        Operator::I64LtS => info.interesting_ops.push("i64.lt_s".into()),
                        Operator::I64Sub => info.interesting_ops.push("i64.sub".into()),
                        Operator::Select => info.interesting_ops.push("select".into()),
                        _ => {}
                    }
                }
                out.insert(fidx, info);
            }
            _ => {}
        }
    }
    out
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

fn cases() -> Vec<CaseSpec> {
    vec![
        // 1. Scalar unary `+x` on negative floats and `-0.0` via helper function
        CaseSpec {
            name: "scalar_float_pos_fn_neg_and_neg_zero",
            category: "float_unary_positive",
            elem_kind: ElemKind::Float,
            inspect_fn: Some("pos_f"),
            src: r#"
fn pos_f(x: float) -> float { +x }
fn run_case() -> [float] {
    let z = 0.0;
    let nz = -z;
    [pos_f(-5.5), pos_f(nz), pos_f(0.0), pos_f(7.25), pos_f(-0.25)]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 2. Scalar non-BulkEval loop applying `+x` to negative float array & `-0.0`
        CaseSpec {
            name: "scalar_float_loop_push_pos_array",
            category: "float_unary_positive",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn run_case() -> [float] {
    let z = 0.0;
    let xs = [-5.5, -z, 0.0, 7.25, -0.25];
    let out: [float] = [];
    for x in xs {
        out.push(+x);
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
        // 3. BulkEval `for x in xs collect +x` on negative float array & `-0.0`
        CaseSpec {
            name: "bulk_float_collect_pos_array",
            category: "float_unary_positive",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn run_case() -> [float] {
    let z = 0.0;
    let xs = [-5.5, -z, 0.0, 7.25, -0.25];
    for x in xs collect +x
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 4. Both lifted and scalar unary plus preserve the sign.
        CaseSpec {
            name: "lifted_fn_pos_f_neg_float_array",
            category: "float_unary_positive",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn pos_f(x: float) -> float { +x }
fn run_case() -> [float] {
    let z = 0.0;
    let xs = [-5.5, -z, 0.0, 7.25, -0.25];
    pos_f(xs)
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 5. Runtime `-0.0` sign bit comparison: raw `nz` vs `+nz` vs `nz.abs()` vs `-nz`
        CaseSpec {
            name: "scalar_float_runtime_neg_zero_pos_vs_abs",
            category: "neg_zero",
            elem_kind: ElemKind::Float,
            inspect_fn: Some("pos_f"),
            src: r#"
fn pos_f(x: float) -> float { +x }
fn abs_f(x: float) -> float { x.abs() }
fn run_case() -> [float] {
    let z = 0.0;
    let nz = -z;
    [nz, pos_f(nz), abs_f(nz), -nz]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 6. Special float values (`-Infinity`, `+Infinity`) under `+x` vs `x.abs()`
        CaseSpec {
            name: "scalar_float_pos_vs_abs_infinity",
            category: "float_unary_positive",
            elem_kind: ElemKind::Float,
            inspect_fn: Some("pos_f"),
            src: r#"
fn pos_f(x: float) -> float { +x }
fn abs_f(x: float) -> float { x.abs() }
fn run_case() -> [float] {
    let neg_inf = -1.0 / 0.0;
    let pos_inf = 1.0 / 0.0;
    [pos_f(neg_inf), abs_f(neg_inf), pos_f(pos_inf), abs_f(pos_inf)]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 7. Scalar `x.abs()` on negative floats and `-0.0` (CallNative -> MathOp::Abs -> F64Abs)
        CaseSpec {
            name: "scalar_float_abs_fn_neg_and_neg_zero",
            category: "float_abs",
            elem_kind: ElemKind::Float,
            inspect_fn: Some("abs_f"),
            src: r#"
fn abs_f(x: float) -> float { x.abs() }
fn run_case() -> [float] {
    let z = 0.0;
    let nz = -z;
    [abs_f(-5.5), abs_f(nz), abs_f(0.0), abs_f(7.25), abs_f(-0.25)]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 8. BulkEval negative float array `for x in xs collect x.abs()`
        //    (BulkFloatUnary::Abs -> expand_bulk_eval_body emits UnaryOp::Positive -> wfull F64Abs!)
        CaseSpec {
            name: "bulk_float_array_abs_neg_and_neg_zero",
            category: "float_abs",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn run_case() -> [float] {
    let z = 0.0;
    let xs = [-5.5, -z, 0.0, 7.25, -0.25];
    for x in xs collect x.abs()
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 9. Lifted unary `abs_f(xs)` on negative float array & `-0.0`
        //    (also expands BulkFloatUnary::Abs -> UnaryOp::Positive -> wfull F64Abs!)
        CaseSpec {
            name: "lifted_fn_abs_f_neg_float_array",
            category: "float_abs",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn abs_f(x: float) -> float { x.abs() }
fn run_case() -> [float] {
    let z = 0.0;
    let xs = [-5.5, -z, 0.0, 7.25, -0.25];
    abs_f(xs)
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 10. Multi-array lifted binary `abs_sum(xs, ys)` skip control (`bulk_eval` skip)
        CaseSpec {
            name: "lifted_binary_float_abs_skip_control",
            category: "float_abs",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn abs_sum(x: float, y: float) -> float { x.abs() + y.abs() }
fn run_case() -> [float] {
    let z = 0.0;
    abs_sum([-5.5, -z], [-1.0, 2.0])
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 11. BulkEval negative float array `for x in xs collect -x` (preserves `-0.0` negation)
        CaseSpec {
            name: "bulk_float_array_neg_and_neg_zero",
            category: "float_neg",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn run_case() -> [float] {
    let z = 0.0;
    let xs = [-5.5, -z, 0.0, 7.25, -0.25];
    for x in xs collect -x
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 12. Compile-time `const` unary `+` on negative float and `-0.0` (`reduce.rs:163`)
        CaseSpec {
            name: "const_float_pos_neg_and_neg_zero",
            category: "const_reduce",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
const C_NEG = +(-5.5);
const C_NZ = +(-0.0);
const C_RAW_NZ = -0.0;
fn run_case() -> [float] {
    [C_NEG, C_NZ, C_RAW_NZ]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 13. Direction suffix (`x↑`) on negative float (`the parser` wraps in `UnaryOp::Positive`)
        CaseSpec {
            name: "direction_suffix_neg_float_up",
            category: "source_mapping",
            elem_kind: ElemKind::Float,
            inspect_fn: Some("strip_dir"),
            src: r#"
fn strip_dir(x: float) -> float {
    let q = (x * 1.0px)↑;
    q.to(1px)
}
fn run_case() -> [float] {
    let z = 0.0;
    [strip_dir(-5.5), strip_dir(-z), strip_dir(0.0), strip_dir(7.25)]
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 14. Direct unary `+xs` on `[float]` (compile-time rejection control)
        CaseSpec {
            name: "lifted_array_unary_pos_float",
            category: "source_mapping",
            elem_kind: ElemKind::Float,
            inspect_fn: None,
            src: r#"
fn run_case() -> [float] {
    let z = 0.0;
    let xs = [-5.5, -z, 0.0, 7.25];
    +xs
}
fn emit_all() {
    let xs = run_case();
    for x in xs { echo(x); }
}
let OUT = run_case();
"#,
        },
        // 15. Integer `+x` vs `x.abs()` control (scalar + BulkEval: checked_abs across VM & Wasm)
        CaseSpec {
            name: "int_pos_and_abs_scalar_and_bulk_control",
            category: "int_control",
            elem_kind: ElemKind::Int,
            inspect_fn: Some("pos_i"),
            src: r#"
fn pos_i(x: int) -> int { +x }
fn run_case() -> [int] {
    let xs = [-5, 0, 7, -42];
    let a = for x in xs collect +x;
    let b = for x in xs collect x.abs();
    let out: [int] = [pos_i(-5), pos_i(0), pos_i(7), pos_i(-42)];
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
    ]
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let out_dir = args
        .windows(2)
        .find(|w| w[0] == "--out-dir")
        .map(|w| PathBuf::from(&w[1]))
        .expect("usage: wasm_float_pos_abs_probe --out-dir <DIR>");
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
    let mut float_abs_id = None;
    for (id, e) in lib.natives() {
        let (name, ret) = match e {
            api::ApiEntry::Method(m) => {
                (format!("{}::{}", m.recv_ty, m.name), m.return_ty.as_ref())
            }
            api::ApiEntry::Function(f) => (f.name.clone(), f.return_ty.as_ref()),
            _ => continue,
        };
        let nid = id.index() as u32;
        if name == "float::abs" {
            float_abs_id = Some(nid);
        }
        if let Some(op) = lina_wasmgen::math_op(&name) {
            math.insert(nid, op);
        }
        math.declare(nid, ret);
        native_names.insert(nid, name);
    }

    let mut case_json = Vec::new();
    for spec in cases() {
        let compiled = Vm::compile_parts_ir(&[("<probe>", spec.src)], library::std);
        let (program, ir, sources) = match compiled {
            Ok(v) => v,
            Err(e) => {
                case_json.push(format!(
                    "    {{\n      \"name\": {},\n      \"category\": {},\n      \"compile_error\": {},\n      \"src\": {}\n    }}",
                    json_escape(spec.name),
                    json_escape(spec.category),
                    json_escape(&format!("{e:?}")),
                    json_escape(spec.src.trim()),
                ));
                continue;
            }
        };

        let run_case_bid = program.root.functions.get("run_case").map(|f| f.body);
        let emit_all_bid = program.root.functions.get("emit_all").map(|f| f.body);
        let inspect_bid = spec
            .inspect_fn
            .and_then(|n| program.root.functions.get(n).map(|f| f.body));

        let focus_bid = inspect_bid.or(run_case_bid).expect("focus body");
        let focus_label = spec.inspect_fn.unwrap_or("run_case");
        let (pre_upos, pre_uneg, pre_fabs, pre_bulk) =
            count_body_ir_ops(&ir.bodies[focus_bid], float_abs_id);
        let bulk_float_abs_steps = count_bulk_float_abs_steps(&ir);

        let expanded = lina_compile::expand_bulk_eval_body(&ir.bodies[focus_bid], &ir.bulk_plans);
        let expanded_body = expanded.as_ref().unwrap_or(&ir.bodies[focus_bid]);
        let (post_upos, post_uneg, post_fabs, post_bulk) =
            count_body_ir_ops(expanded_body, float_abs_id);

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

        let emitted_map: BTreeMap<usize, u32> = w.bodies.iter().map(|b| (b.body, b.func)).collect();

        let r_idx = run_case_bid.expect("run_case").index();
        let e_idx = emit_all_bid.expect("emit_all").index();
        let mut missing = Vec::new();
        for (lbl, idx) in [("run_case", r_idx), ("emit_all", e_idx)] {
            if !emitted_map.contains_key(&idx) {
                let r = w
                    .skipped
                    .iter()
                    .find(|s| s.body == idx)
                    .map(|s| s.reason.clone())
                    .unwrap_or_else(|| "not emitted".into());
                missing.push(format!("{lbl}: {r}"));
            }
        }
        let target_emitted = missing.is_empty();
        let target_skip_reason = if target_emitted {
            None
        } else {
            Some(missing.join("; "))
        };

        let mut target_funcs = HashSet::new();
        let focus_func_idx = emitted_map.get(&focus_bid.index()).copied();
        if let Some(fidx) = focus_func_idx {
            target_funcs.insert(fidx);
        }
        let inspected = inspect_wasm_funcs(&w.bytes, &target_funcs);
        let (wasm_f64_abs, wasm_f64_neg, wasm_ops) = focus_func_idx
            .and_then(|fidx| inspected.get(&fidx))
            .map(|i| (i.f64_abs, i.f64_neg, i.interesting_ops.clone()))
            .unwrap_or_default();

        let wasm_file = format!("{}.wasm", spec.name);
        fs::write(out_dir.join(&wasm_file), &w.bytes).expect("write wasm");

        let mut vm = Vm::new();
        vm.load_prebuilt(program, sources, library::std);
        vm.run()
            .unwrap_or_else(|e| panic!("VM `{}` errored: {e}", spec.name));
        let out_val = vm
            .resolve_name("OUT")
            .unwrap_or_else(|| panic!("VM `{}` missing OUT", spec.name));
        let elems = capture_array(out_val, spec.elem_kind);
        let ek_str = match spec.elem_kind {
            ElemKind::Int => "int",
            ElemKind::Float => "float",
        };

        let skips_json = all_skips
            .iter()
            .map(|s| json_escape(s))
            .collect::<Vec<_>>()
            .join(", ");
        let ops_json = wasm_ops
            .iter()
            .map(|s| json_escape(s))
            .collect::<Vec<_>>()
            .join(", ");

        case_json.push(format!(
            concat!(
                "    {{\n",
                "      \"name\": {},\n",
                "      \"category\": {},\n",
                "      \"elem_kind\": {},\n",
                "      \"src\": {},\n",
                "      \"focus_body\": {},\n",
                "      \"wasm_file\": {},\n",
                "      \"run_case_export\": {},\n",
                "      \"emit_all_export\": {},\n",
                "      \"ir_pre\": {{\"unary_positive\":{},\"unary_negative\":{},\"call_float_abs\":{},\"bulk_eval\":{},\"bulk_float_abs_steps\":{}}},\n",
                "      \"ir_post_expand\": {{\"expanded\":{},\"unary_positive\":{},\"unary_negative\":{},\"call_float_abs\":{},\"bulk_eval\":{}}},\n",
                "      \"wasm_inspect\": {{\"f64_abs\":{},\"f64_neg\":{},\"ops\":[{}]}},\n",
                "      \"wasm_bytes\": {},\n",
                "      \"wasm_valid\": {},\n",
                "      \"wasm_valid_error\": {},\n",
                "      \"target_emitted\": {},\n",
                "      \"target_skip_reason\": {},\n",
                "      \"all_skips\": [{}],\n",
                "      \"vm_expected\": [{}]\n",
                "    }}"
            ),
            json_escape(spec.name),
            json_escape(spec.category),
            json_escape(ek_str),
            json_escape(spec.src.trim()),
            json_escape(focus_label),
            json_escape(&wasm_file),
            json_escape(&format!("b{r_idx}")),
            json_escape(&format!("b{e_idx}")),
            pre_upos,
            pre_uneg,
            pre_fabs,
            pre_bulk,
            bulk_float_abs_steps,
            expanded.is_some(),
            post_upos,
            post_uneg,
            post_fabs,
            post_bulk,
            wasm_f64_abs,
            wasm_f64_neg,
            ops_json,
            w.bytes.len(),
            wasm_valid,
            valid_err
                .as_deref()
                .map(json_escape)
                .unwrap_or_else(|| "null".into()),
            target_emitted,
            target_skip_reason
                .as_deref()
                .map(json_escape)
                .unwrap_or_else(|| "null".into()),
            skips_json,
            elems.join(", "),
        ));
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
        "EMITTED {} float positive/abs/neg-zero/source-mapping cases into {}",
        case_json.len(),
        out_dir.display()
    );
}
