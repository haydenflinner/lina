//! Tests for O(1)-dispatch typed bulk execution of idiomatic lifted pure scalar
//! arithmetic on numeric arrays (`Inst::BulkEval` / `Op::BulkEval`).
//!
//! Covers:
//! - Structural IR admission (`Inst::BulkEval` emitted for unary, binary, broadcast,
//!   chained, and `lane_tree` lifted pure scalar kernels; NOT emitted for effects,
//!   `raise`, contracts, or unsupported types).
//! - VM op-count reduction (targeting the 7N unary / 15N binary / 31N lane-tree
//!   dispatch wrapper cost) and sequence-store allocation budgets (`__sequence_stores()`).
//! - Differential parity against scalar loop references across empty, singleton,
//!   compact (`Range`, `U8`..`U32`, strided `View`), widening, 2D, gather, and
//!   lazy-branch inputs.
//! - Exact runtime exception parity (overflow, div/mod by zero, invalid shift,
//!   incompatible broadcast lengths, leading gather OOB before empty, memory budget).

use compile::Inst;
use vm::Vm;

fn count_bulk_eval(src: &str) -> usize {
    let (_prog, ir, _sources) =
        Vm::compile_parts_ir(&[("<test>", src)], library::std).expect("compile failed");
    ir.bodies
        .values()
        .map(|b| {
            b.blocks
                .values()
                .flat_map(|blk| blk.stream.iter().map(|&id| &b.instructions[id]))
                .filter(|inst| matches!(inst, Inst::BulkEval { .. }))
                .count()
        })
        .sum()
}

fn run_with_ops(src: &str) -> (Vm, u64) {
    let mut vm = Vm::compile(src, |api| library::std(api)).expect("compile failed");
    vm.set_op_budget(u64::MAX);
    vm.run().expect("run failed");
    let ops = u64::MAX - vm.ops_left();
    (vm, ops)
}

#[test]
fn unary_lifted_eliminates_7n_dispatch_cost() {
    let src = "\
fn add1(x: int) -> int { x + 1 }
let xs = iota(1000)
let s0 = __sequence_stores()
let ys = add1(xs)
let stores = __sequence_stores() - s0
let total = ys.sum()
";
    assert!(
        count_bulk_eval(src) >= 1,
        "expected unary lifted add1(xs) to emit Inst::BulkEval"
    );
    let (mut vm, ops) = run_with_ops(src);
    assert_eq!(vm.resolve_name("total").unwrap().to_string(), "500500");
    assert_eq!(vm.resolve_name("stores").unwrap().to_string(), "1");
    assert!(
        ops < 200,
        "expected O(1) VM ops for unary lifted add1 at N=1000, got {ops}"
    );
}

#[test]
fn binary_lifted_and_scalar_broadcast_eliminate_15n_cost_and_wrapper_store() {
    let src = "\
fn add(x: int, y: int) -> int { x + y }
fn mask_lo(w: int, m: int) -> int { w & m }
fn shift_hi(w: int, b: int) -> int { w >> b }
let xs = iota(1000)
let ys = iota(1000)
let s0 = __sequence_stores()
let zs = add(xs, ys)
let ks = mask_lo(xs, 63)
let vs = shift_hi(xs, 6)
let stores = __sequence_stores() - s0
let zsum = zs.sum()
let ksum = ks.sum()
let vsum = vs.sum()
";
    assert!(
        count_bulk_eval(src) >= 3,
        "expected three Inst::BulkEval ops for add, mask_lo, shift_hi"
    );
    let (mut vm, ops) = run_with_ops(src);
    assert_eq!(vm.resolve_name("zsum").unwrap().to_string(), "999000");
    assert_eq!(vm.resolve_name("ksum").unwrap().to_string(), "31020");
    assert_eq!(vm.resolve_name("vsum").unwrap().to_string(), "7320");
    // Unwrapping synthetic [63] and [6] saves 2 singleton stores: 3 outputs -> 3 stores.
    assert_eq!(vm.resolve_name("stores").unwrap().to_string(), "3");
    assert!(
        ops < 250,
        "expected O(1) VM ops for binary lifted calls at N=1000, got {ops}"
    );
}

#[test]
fn float_native_methods_lower_to_bulk_eval_despite_unaudited_effect() {
    let src = "\
fn abs_diff(a: float, b: float) -> float { (a - b).abs() }
let xs = array::new_filled(1.5, 1000)
let ys = array::new_filled(4.0, 1000)
let s0 = __sequence_stores()
let ds = abs_diff(xs, ys)
let stores = __sequence_stores() - s0
let total = ds.sum()
";
    assert!(
        count_bulk_eval(src) >= 1,
        "expected abs_diff((a - b).abs()) to emit Inst::BulkEval"
    );
    let (mut vm, ops) = run_with_ops(src);
    assert_eq!(vm.resolve_name("total").unwrap().to_string(), "2500.0");
    assert_eq!(vm.resolve_name("stores").unwrap().to_string(), "1");
    assert!(
        ops < 150,
        "expected O(1) VM ops for lifted float abs_diff at N=1000, got {ops}"
    );
}

#[test]
fn lane_tree_fused_and_leading_gather_emit_single_bulk_eval() {
    let src = "\
fn times(x: float, y: float) -> float { x * y }
fn plus(x: float, y: float) -> float { x + y }
fn half(x: float) -> float { x / 2.0 }
let a = array::new_filled(2.0, 1000)
let b = array::new_filled(4.0, 1000)
let c = array::new_filled(2.0, 1000)
let b2 = [2.0]
let ids = iota(1000)
let s0 = __sequence_stores()
let out1 = half(plus(times(a, b), c))
let out2 = half(plus(times(a[ids], b2), 1.0))
let stores = __sequence_stores() - s0
let sum1 = out1.sum()
let sum2 = out2.sum()
";
    assert!(
        count_bulk_eval(src) >= 2,
        "expected fused lane_tree and gather lane_tree to emit Inst::BulkEval"
    );
    let (mut vm, ops) = run_with_ops(src);
    assert_eq!(vm.resolve_name("sum1").unwrap().to_string(), "5000.0");
    assert_eq!(vm.resolve_name("sum2").unwrap().to_string(), "2500.0");
    // out1 + out2 = 2 stores (zero intermediate stores for times/plus/gather).
    assert_eq!(vm.resolve_name("stores").unwrap().to_string(), "2");
    assert!(
        ops < 250,
        "expected O(1) VM ops for fused lane_tree at N=1000, got {ops}"
    );
}

#[test]
fn final_read_reuse_allocates_zero_stores_for_lifted_calls() {
    let src = "\
fn add1(x: int) -> int { x + 1 }
fn times(x: float, y: float) -> float { x * y }
fn plus(x: float, y: float) -> float { x + y }
fn half(x: float) -> float { x / 2.0 }

fn reuse_unary() -> (int, int) {
    let a = for i in 0..256 collect i
    let s0 = __sequence_stores()
    let b = add1(a)
    let ds = __sequence_stores() - s0
    (ds, b[255])
}

fn reuse_widen() -> (int, [int]) {
    let a = [255, 1]
    let s0 = __sequence_stores()
    let b = add1(a)
    let ds = __sequence_stores() - s0
    (ds, b)
}

fn reuse_lane_tree(b: [float], c: [float]) -> (int, float) {
    let a = for i in 1..4 collect i * 1.0
    let s0 = __sequence_stores()
    let out = half(plus(times(a, b), c))
    let ds = __sequence_stores() - s0
    (ds, out[2])
}

let (u_stores, u_last) = reuse_unary()
let (w_stores, w_vals) = reuse_widen()
let (f_stores, f_last) = reuse_lane_tree([2.0], [4.0])
";
    let (mut vm, _) = run_with_ops(src);
    assert_eq!(vm.resolve_name("u_stores").unwrap().to_string(), "0");
    assert_eq!(vm.resolve_name("u_last").unwrap().to_string(), "256");
    assert_eq!(vm.resolve_name("w_stores").unwrap().to_string(), "0");
    assert_eq!(vm.resolve_name("w_vals").unwrap().to_string(), "[256, 2]");
    assert_eq!(vm.resolve_name("f_stores").unwrap().to_string(), "0");
    assert_eq!(vm.resolve_name("f_last").unwrap().to_string(), "5.0");
}

#[test]
fn impure_raising_and_contracted_functions_fall_back_without_bulk_eval() {
    let impure = "\
let log: [int] = []
fn touch(x: int) -> int { log.push(x); x + 1 }
let out = touch([1, 2, 3])
";
    assert_eq!(
        count_bulk_eval(impure),
        0,
        "impure lifted function must fall back to scalar lowering"
    );

    let raising = "\
fn checked(x: int) -> int! { if x < 0 { raise \"neg\" } else { x + 1 } }
let out = checked([1, -2, 3])
";
    assert_eq!(
        count_bulk_eval(raising),
        0,
        "raising lifted function must fall back to scalar lowering"
    );

    let contracted = "\
fn guarded(x: int) -> int where x >= 0 { x + 1 }
let out = guarded([0, 1, 2])
";
    assert_eq!(
        count_bulk_eval(contracted),
        0,
        "contracted lifted function must fall back to scalar lowering"
    );
}

test_run!(
    bulk_lifted_numeric_parity,
    "const SCALE = 3
     const BIAS = 0.5
     fn add1(x: int) -> int { x + 1 }
     fn affine_i(x: int) -> int { let t = x * SCALE; t - 2 }
     fn neg_i(x: int) -> int { -x }
     fn pos_abs_i(x: int) -> int { +x }
     fn bit_ops(x: int) -> int { ((~x) & 255) ⊕ 170 }
     fn shift_left(x: int, k: int) -> int { x << k }
     fn shift_right(x: int, k: int) -> int { x >> k }
     fn idiv_fn(x: int, y: int) -> int { x ÷ y }
     fn mod_fn(x: int, y: int) -> int { x mod y }
     fn div_to_float(x: int, y: int) -> float { x / y }
     fn to_f(x: int) -> float { x.to_float() + BIAS }
     fn to_i(x: float) -> int { x.round().to_int() }
     fn float_methods(x: float) -> float { x.abs().sqrt().floor() + x.ceil() }
     fn clamp01(x: float) -> float { if x < 0.0 { 0.0 } else if x > 1.0 { 1.0 } else { x } }
     fn safe_inv(x: int) -> int { if x == 0 { 0 } else { 100 ÷ x } }
     fn short_and(x: int) -> int { if x != 0 && (100 ÷ x) > 10 { 1 } else { 0 } }
     fn short_or(x: int) -> int { if x == 0 || (100 ÷ x) < 10 { 1 } else { 0 } }
     fn helper_chain(x: int) -> int { add1(affine_i(x)) }
     fn min_i(x: int, y: int) -> int { x.min(y) }
     fn max_f(x: float, y: float) -> float { x.max(y) }
     fn sub_i(x: int, y: int) -> int { x - y }
     fn abs_diff(x: float, y: float) -> float { (x - y).abs() }
     let empty_i: [int] = []
     let empty_f: [float] = []
     let base = [0, 1, 2, 3, 4, 5, 6, 7]
     let strided = base.slice(1, 7, 2)",
    "add1([1, 2, 3])" => "[2, 3, 4]",
    "add1(empty_i)" => "[]",
    "add1(strided)" => "[2, 4, 6]",
    "affine_i([0, 1, 2])" => "[-2, 1, 4]",
    "neg_i([0, 3, -5])" => "[0, -3, 5]",
    "pos_abs_i([-4, 0, 7])" => "[4, 0, 7]",
    "bit_ops([0, 255, 85])" => "[85, 170, 0]",
    "shift_left([1, 2, 3], 3)" => "[8, 16, 24]",
    "shift_right([8, 16, 25], 2)" => "[2, 4, 6]",
    "idiv_fn([10, 20, 35], 3)" => "[3, 6, 11]",
    "mod_fn([10, 20, 35], 3)" => "[1, 2, 2]",
    "div_to_float([1, 3, 5], 2)" => "[0.5, 1.5, 2.5]",
    "to_f([1, 2])" => "[1.5, 2.5]",
    "to_i([1.2, 2.6, -1.7])" => "[1, 3, -2]",
    "float_methods([-4.0, 9.0])" => "[-2.0, 12.0]",
    "clamp01([-0.5, 0.25, 1.5])" => "[0.0, 0.25, 1.0]",
    "safe_inv([0, 1, 2, 0, 5])" => "[0, 100, 50, 0, 20]",
    "short_and([0, 2, 20])" => "[0, 1, 0]",
    "short_or([0, 2, 20])" => "[1, 0, 1]",
    "helper_chain([0, 1, 2])" => "[-1, 2, 5]",
    "neg_i(add1([1, 2, 3]))" => "[-2, -3, -4]",
    "min_i([5, 2, 8], [3, 6, 1])" => "[3, 2, 1]",
    "max_f([1.0, 5.0], 3.0)" => "[3.0, 5.0]",
    "sub_i(10, [1, 4, 10])" => "[9, 6, 0]",
    "sub_i([10], [1, 4, 10])" => "[9, 6, 0]",
    "sub_i(empty_i, [10])" => "[]",
    "sub_i([10], empty_i)" => "[]",
    "abs_diff([1.0, 4.0], [3.0, 1.5])" => "[2.0, 2.5]",
    "abs_diff(empty_f, [1.0])" => "[]",
    "add1([[1, 2], [3, 4]])" => "[[2, 3], [4, 5]]",
    "sub_i([[7, 8], [3, 4]], [2, 3])" => "[[5, 5], [1, 1]]",
);

#[test]
fn bulk_lifted_runtime_exceptions_match_scalar_semantics() {
    let cases = [
        (
            "fn add1(x: int) -> int { x + 1 }; let v = add1([9223372036854775807]);",
            "overflow",
        ),
        (
            "fn neg(x: int) -> int { -x }; let v = neg([-9223372036854775807 - 1]);",
            "overflow",
        ),
        (
            "fn inv(x: int) -> int { 10 ÷ x }; let v = inv([2, 0, 5]);",
            "zero",
        ),
        (
            "fn rem(x: int) -> int { 10 mod x }; let v = rem([2, 0]);",
            "zero",
        ),
        (
            "fn sh(x: int, b: int) -> int { x >> b }; let v = sh([1, 2], 64);",
            "shift",
        ),
        (
            "fn sh(x: int, b: int) -> int { x << b }; let v = sh([1, 2], -1);",
            "shift",
        ),
        (
            "fn add(x: int, y: int) -> int { x + y }; let v = add([1, 2], [1, 2, 3]);",
            "incompatible array lengths",
        ),
        (
            "fn add(x: int, y: int) -> int { x + y }; let e: [int] = []; let v = add(e, [1, 2]);",
            "incompatible array lengths",
        ),
        (
            "fn twice(x: float) -> float { x * 2.0 }\nfn add(x: float, y: float) -> float { x + y }\nlet xs = [3.0]\nlet ids = [-1]\nlet empty: [float] = []\nlet out = add(twice(xs[ids]), empty);",
            "bounds",
        ),
    ];
    for (src, needle) in cases {
        let mut vm = Vm::compile(src, |api| library::std(api)).expect("compile failed");
        let err = vm
            .run()
            .expect_err(&format!("expected runtime error `{needle}` for `{src}`"))
            .to_string();
        assert!(
            err.to_lowercase().contains(needle),
            "expected `{needle}` in error `{err}` for `{src}`"
        );
    }
}

#[test]
fn bulk_lifted_honors_memory_budget() {
    let src = "fn add1(x: int) -> int { x + 1 }; let xs = iota(1048576); let ys = add1(xs);";
    let mut vm = Vm::compile(src, |api| library::std(api)).expect("compile failed");
    vm.set_mem_budget(1 << 20);
    let err = vm.run().unwrap_err().to_string();
    assert!(
        err.contains("MB") || err.contains("memory") || err.contains("bigger than"),
        "expected memory budget failure, got: {err}"
    );
}

#[test]
fn bulk_lift_bench_example_passes_all_checks() {
    let mut vm = Vm::compile(
        include_str!("../../../../examples/bulk_lift_bench.lina"),
        |api| library::std(api),
    )
    .expect("compile failed");
    vm.run().unwrap();
    let checks = vm.run_tests();
    assert!(!checks.is_empty());
    for check in checks {
        assert!(check.passed(), "{:?}", check.error);
    }
}

#[test]
fn for_collect_range_count_array_and_list_comp_emit_bulk_eval_and_cut_ops() {
    let src = "\
let xs = iota(1000)
let s0 = __sequence_stores()
let a = for i in 0..1000 collect i * 2 + 1
let b = for i in 1..=1000 collect i
let c = for _ in 0..1000 collect 0.5
let d = for i in 1000 collect i * 3
let e = [x * 2 + 1 for x in xs]
let f = for x in xs collect x
let stores = __sequence_stores() - s0
let sa = a.sum()
let sb = b.sum()
let sc = c.sum()
let sd = d.sum()
let se = e.sum()
let sf = f.sum()
f[0] = 999
let orig0 = xs[0]
";
    assert!(
        count_bulk_eval(src) >= 6,
        "expected all 6 numeric for..collect comprehensions to emit Inst::BulkEval, got {}",
        count_bulk_eval(src)
    );
    let (mut vm, ops) = run_with_ops(src);
    assert_eq!(vm.resolve_name("sa").unwrap().to_string(), "1000000");
    assert_eq!(vm.resolve_name("sb").unwrap().to_string(), "500500");
    assert_eq!(vm.resolve_name("sc").unwrap().to_string(), "500.0");
    assert_eq!(vm.resolve_name("sd").unwrap().to_string(), "1498500");
    assert_eq!(vm.resolve_name("se").unwrap().to_string(), "1000000");
    assert_eq!(vm.resolve_name("sf").unwrap().to_string(), "499500");
    // Fresh copy invariant: mutating `f` must not mutate `xs`.
    assert_eq!(vm.resolve_name("orig0").unwrap().to_string(), "0");
    assert_eq!(vm.resolve_name("stores").unwrap().to_string(), "6");
    assert!(
        ops < 350,
        "expected O(1) VM ops for 6 N=1000 for..collect comprehensions, got {ops}"
    );
}

#[test]
fn for_collect_indexed_stencils_blur_and_gather_emit_bulk_eval_and_cut_ops() {
    let src = "\
let n = 1000
let u = for i in 0..n collect i.to_float() * 0.5
let v = for i in 0..n collect (n - i).to_float() * 0.25
let step = 0.2
let idx = for i in 0..n collect n - 1 - i
let lut = for i in 0..n collect i * 10
let s0 = __sequence_stores()
let axpy = for i in 0..u.len() collect u[i] + step * v[i]
let jumps = for i in 1..u.len() collect (u[i] - u[i - 1]).abs()
let blurred = for i in 0..u.len() collect (u[(i - 1).max(0)] + 2.0 * u[i] + u[(i + 1).min(u.len() - 1)]) / 4.0
let rev = for i in 0..n collect lut[idx[i]]
let stores = __sequence_stores() - s0
let axpy_sum = axpy.sum()
let jump_sum = jumps.sum()
let blur_sum = blurred.sum()
let rev_first = rev[0]
let rev_last = rev[n - 1]
";
    assert!(
        count_bulk_eval(src) >= 8,
        "expected indexed/stencil/gather for..collect comprehensions to emit Inst::BulkEval, got {}",
        count_bulk_eval(src)
    );
    let (mut vm, ops) = run_with_ops(src);
    let axpy_sum: f64 = vm.resolve_name("axpy_sum").unwrap().to_string().parse().unwrap();
    let jump_sum: f64 = vm.resolve_name("jump_sum").unwrap().to_string().parse().unwrap();
    let blur_sum: f64 = vm.resolve_name("blur_sum").unwrap().to_string().parse().unwrap();
    // u_sum = 0.5 * 999 * 500 = 249750; v_sum = 0.25 * 1001 * 500 = 125125; axpy = 249750 + 0.2 * 125125 = 274775.
    assert!((axpy_sum - 274775.0).abs() < 1e-6, "axpy_sum={axpy_sum}");
    assert!((jump_sum - 499.5).abs() < 1e-6, "jump_sum={jump_sum}");
    // Repeated boundary average preserves sum exactly.
    assert!((blur_sum - 249750.0).abs() < 1e-6, "blur_sum={blur_sum}");
    assert_eq!(vm.resolve_name("rev_first").unwrap().to_string(), "9990");
    assert_eq!(vm.resolve_name("rev_last").unwrap().to_string(), "0");
    assert_eq!(vm.resolve_name("stores").unwrap().to_string(), "4");
    assert!(
        ops < 400,
        "expected O(1) VM ops for N=1000 indexed stencils + gather, got {ops}"
    );
}

#[test]
fn for_collect_transcendentals_helpers_blocks_seqlen_and_coercions() {
    let src = "\
struct Item { tag: str }
fn keep_in(x: int, lo: int, hi: int) -> int { if x < lo { lo } else if x > hi { hi } else { x } }
let items = [Item { tag = \"a\" }, Item { tag = \"b\" }, Item { tag = \"c\" }]
let clamped = for x in -5..15 collect keep_in(x, 0, 10)
let trig = for i in 0..4 collect (i.to_float() * 0.5).sin() + (i.to_float() * 0.5).cos()
let pwr = for k in 0..4 collect if k == 0 { 0.0 } else { k.to_float().pow(2.0) + k.to_float().ln() }
let iabs = for i in -3..=3 collect i.abs()
let blk = for i in 0..4 { let t = i * 3; collect t + 1; }
let two_side = for i in 0..5 { if i mod 2 == 0 { collect i } else { collect -i } }
let zeros_for_items = for _a in items collect 0.0
let coerced = for _ in 0..4 collect { let v: float = 0; v }
let other_len = for i in 0..3 collect i + items.len()
";
    assert!(
        count_bulk_eval(src) >= 9,
        "expected all 9 pure numeric comprehensions to emit Inst::BulkEval, got {}",
        count_bulk_eval(src)
    );
    let (mut vm, _) = run_with_ops(src);
    assert_eq!(
        vm.resolve_name("clamped").unwrap().to_string(),
        "[0, 0, 0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 10, 10, 10, 10]"
    );
    assert_eq!(
        vm.resolve_name("iabs").unwrap().to_string(),
        "[3, 2, 1, 0, 1, 2, 3]"
    );
    assert_eq!(vm.resolve_name("blk").unwrap().to_string(), "[1, 4, 7, 10]");
    assert_eq!(
        vm.resolve_name("two_side").unwrap().to_string(),
        "[0, -1, 2, -3, 4]"
    );
    assert_eq!(
        vm.resolve_name("zeros_for_items").unwrap().to_string(),
        "[0.0, 0.0, 0.0]"
    );
    assert_eq!(
        vm.resolve_name("coerced").unwrap().to_string(),
        "[0.0, 0.0, 0.0, 0.0]"
    );
    assert_eq!(
        vm.resolve_name("other_len").unwrap().to_string(),
        "[3, 4, 5]"
    );
    let trig_s = vm.resolve_name("trig").unwrap().to_string();
    assert!(trig_s.starts_with("[1.0, "), "trig={trig_s}");
    let pwr_s = vm.resolve_name("pwr").unwrap().to_string();
    assert!(pwr_s.starts_with("[0.0, 1.0, "), "pwr={pwr_s}");
}

#[test]
fn for_collect_preserves_eval_order_empty_loops_and_extreme_bounds() {
    let src = "\
let order: [int] = []
let scale = 2
let xs = [1, 2, 3]
fn mk_start() -> int { order.push(1); 0 }
fn mk_end() -> int { order.push(2); scale = 10; xs.push(4); 4 }
let ordered = for i in mk_start()..mk_end() collect xs[i] * scale

let empty_arr: [int] = []
let e1 = for i in 0..0 collect (10 ÷ i) + empty_arr[99]
let e2 = for i in 5..2 collect (10 ÷ i) + empty_arr[99]
let e3 = for i in 5..=4 collect (10 ÷ i) + empty_arr[99]
let e4 = for i in -5 collect (10 ÷ i) + empty_arr[99]
let e5 = for x in empty_arr collect 10 ÷ x

let near_min = for i in (-9223372036854775807 - 1)..(-9223372036854775805) collect i
let near_max = for i in 9223372036854775805..9223372036854775807 collect i
let lazy_div = for i in 0..5 collect if i == 0 { 0 } else { 100 ÷ i }
let lazy_idx = for i in 0..xs.len() collect if i == 0 { xs[0] } else { xs[i - 1] }
";
    assert!(count_bulk_eval(src) >= 10);
    let (mut vm, _) = run_with_ops(src);
    assert_eq!(vm.resolve_name("order").unwrap().to_string(), "[1, 2]");
    assert_eq!(
        vm.resolve_name("ordered").unwrap().to_string(),
        "[10, 20, 30, 40]"
    );
    assert_eq!(vm.resolve_name("e1").unwrap().to_string(), "[]");
    assert_eq!(vm.resolve_name("e2").unwrap().to_string(), "[]");
    assert_eq!(vm.resolve_name("e3").unwrap().to_string(), "[]");
    assert_eq!(vm.resolve_name("e4").unwrap().to_string(), "[]");
    assert_eq!(vm.resolve_name("e5").unwrap().to_string(), "[]");
    assert_eq!(
        vm.resolve_name("near_min").unwrap().to_string(),
        "[-9223372036854775808, -9223372036854775807, -9223372036854775806]"
    );
    assert_eq!(
        vm.resolve_name("near_max").unwrap().to_string(),
        "[9223372036854775805, 9223372036854775806]"
    );
    assert_eq!(
        vm.resolve_name("lazy_div").unwrap().to_string(),
        "[0, 100, 50, 33, 25]"
    );
    assert_eq!(
        vm.resolve_name("lazy_idx").unwrap().to_string(),
        "[1, 1, 2, 3]"
    );
}

#[test]
fn for_collect_runtime_exceptions_and_memory_budget() {
    let cases = [
        (
            "let v = for i in 5..=9223372036854775807 collect i;",
            "overflow",
        ),
        (
            "let v = for i in 9223372036854775807..=9223372036854775807 collect i;",
            "overflow",
        ),
        (
            "let v = for i in 0..3 collect 9223372036854775807 + i;",
            "overflow",
        ),
        ("let v = for i in 0..3 collect 10 ÷ i;", "zero"),
        ("let v = for i in 0..3 collect 10 mod i;", "zero"),
        ("let v = for i in 62..65 collect 1 << i;", "shift"),
        (
            "let xs = [1, 2, 3]; let v = for i in 0..5 collect xs[i];",
            "bounds",
        ),
        (
            "let xs = [1, 2, 3]; let v = for i in 0..3 collect xs[i - 1];",
            "bounds",
        ),
    ];
    for (src, needle) in cases {
        assert!(
            count_bulk_eval(src) >= 1,
            "expected BulkEval for error-parity case `{src}`"
        );
        let mut vm = Vm::compile(src, |api| library::std(api)).expect("compile failed");
        let err = vm
            .run()
            .expect_err(&format!("expected runtime error `{needle}` for `{src}`"))
            .to_string();
        assert!(
            err.to_lowercase().contains(needle),
            "expected `{needle}` in error `{err}` for `{src}`"
        );
    }

    // Memory budget honored on huge range and huge count before allocating.
    for budget_src in [
        "let ys = for i in 0..1048576 collect i;",
        "let ys = for i in 0..9223372036854775807 collect i;",
        "let ys = for i in 1048576 collect i * 2;",
    ] {
        assert!(count_bulk_eval(budget_src) >= 1);
        let mut vm = Vm::compile(budget_src, |api| library::std(api)).expect("compile failed");
        vm.set_mem_budget(1 << 20);
        let err = vm.run().unwrap_err().to_string();
        assert!(
            err.contains("MB") || err.contains("memory") || err.contains("bigger than"),
            "expected memory budget failure for `{budget_src}`, got: {err}"
        );
    }
}

#[test]
fn for_collect_unsupported_shapes_fall_back_cleanly_without_bulk_eval() {
    let missed_cases = [
        // Filtered comprehension (variable output length).
        (
            "let out = for i in 0..10 if i mod 2 == 0 collect i * i;",
            "[0, 4, 16, 36, 64]",
        ),
        // Impure body with side effect.
        (
            "let log: [int] = []; let out = for i in 0..4 { log.push(i); collect i * 2 };",
            "[0, 2, 4, 6]",
        ),
        // Loop-carried mutation.
        (
            "let acc = 0; let out = for i in 1..=4 { acc += i; collect acc };",
            "[1, 3, 6, 10]",
        ),
        // Raising call in body.
        (
            "fn ok(x: int) -> int! { if x < 0 { raise \"neg\" } else { x + 1 } }\nlet out = for i in 0..3 collect ok(i)!;",
            "[1, 2, 3]",
        ),
        // Contracted helper.
        (
            "fn g(x: int) -> int where x >= 0 { x + 1 }\nlet out = for i in 0..3 collect g(i);",
            "[1, 2, 3]",
        ),
        // Early collect followed by another statement (`collect` jumps to latch).
        (
            "let out = for i in 0..3 { collect i; collect i * 10 };",
            "[0, 1, 2]",
        ),
        // Early break inside collect loop.
        (
            "let out = for i in 0..5 { if i == 3 { break }; collect i };",
            "[0, 1, 2]",
        ),
        // Destructuring pattern (enumerate).
        (
            "let xs = [10, 20, 30]; let out = for (i, x) in xs.enumerate() collect i + x;",
            "[10, 21, 32]",
        ),
        // Bool output (unsupported in BulkEval today).
        (
            "let out = for i in 0..4 collect i >= 2;",
            "[false, false, true, true]",
        ),
        // Decimal arithmetic (`dec`).
        (
            "let a: dec = 1.50; let out = for _ in 0..2 collect a + 0.25;",
            "[1.75, 1.75]",
        ),
        // Arrow index-from-end (`xs[0←]` -> `index_from_end`).
        (
            "let xs = [10, 20, 30]; let out = for _ in 0..3 collect xs[0←];",
            "[30, 30, 30]",
        ),
        // Non-ident array receiver (`rows[99][i]`): must NOT evaluate `rows[99]` on empty loop.
        (
            "let rows = [[1, 2]]; let out = for i in 0..0 collect rows[99][i];",
            "[]",
        ),
        // String iterator.
        (
            "let out = for _c in \"abc\" collect 1;",
            "[1, 1, 1]",
        ),
        // Dict iterator.
        (
            "let out = for _kv in { a: 1, b: 2 } collect 7;",
            "[7, 7]",
        ),
        // Captured/mutated local scalar (`capture_cell` inside a function).
        (
            "fn run() -> [int] { let s = 1; let bump = || { s += 1 }; bump(); for i in 0..3 collect i + s }\nlet out = run();",
            "[2, 3, 4]",
        ),
    ];

    for (src, want) in missed_cases {
        assert_eq!(
            count_bulk_eval(src),
            0,
            "unsupported for..collect shape must fall back to scalar lowering: `{src}`"
        );
        let (mut vm, _) = run_with_ops(src);
        assert_eq!(
            vm.resolve_name("out").unwrap().to_string(),
            want,
            "fallback result mismatch for `{src}`"
        );
    }

    // Sparse filtered comprehension must succeed under a tight memory budget where
    // pre-allocating `N` elements would falsely trip `TooLarge`.
    let sparse = "let out = for i in 0..200000 if i < 5 collect i;";
    assert_eq!(count_bulk_eval(sparse), 0);
    let mut vm = Vm::compile(sparse, |api| library::std(api)).expect("compile failed");
    vm.set_mem_budget(1 << 20);
    vm.run().expect("sparse filtered comprehension must honor actual allocated size");
    assert_eq!(
        vm.resolve_name("out").unwrap().to_string(),
        "[0, 1, 2, 3, 4]"
    );
}

#[test]
fn for_collect_inclusive_endpoint_overflow_and_boundary_controls() {
    // Upper-boundary inclusive ranges that do NOT overflow `end + 1`:
    let ok_src = "\
let near_max_inc = for i in 9223372036854775805..=9223372036854775806 collect i;
let empty_max_inc = for i in 9223372036854775807..=9223372036854775806 collect (10 ÷ 0);
let single_near_max = for i in 9223372036854775806..=9223372036854775806 collect i - 9223372036854775800;
";
    assert_eq!(count_bulk_eval(ok_src), 3);
    let (mut vm, _) = run_with_ops(ok_src);
    assert_eq!(
        vm.resolve_name("near_max_inc").unwrap().to_string(),
        "[9223372036854775805, 9223372036854775806]"
    );
    assert_eq!(
        vm.resolve_name("empty_max_inc").unwrap().to_string(),
        "[]"
    );
    assert_eq!(
        vm.resolve_name("single_near_max").unwrap().to_string(),
        "[6]"
    );

    // Inclusive ranges with `end == i64::MAX` must raise integer overflow immediately
    // on `end + 1` (matching scalar `For::emit`), even when combined with a tight memory
    // budget or a faulting body expression.
    for (src, budget) in [
        (
            "let v = for i in 5..=9223372036854775807 collect i;",
            Some(1 << 20),
        ),
        (
            "let v = for i in 9223372036854775807..=9223372036854775807 collect i;",
            Some(1 << 20),
        ),
        (
            "let v = for i in 9223372036854775806..=9223372036854775807 collect (10 ÷ 0);",
            None,
        ),
    ] {
        assert_eq!(count_bulk_eval(src), 1, "expected BulkEval for `{src}`");
        let mut vm = Vm::compile(src, |api| library::std(api)).expect("compile failed");
        if let Some(b) = budget {
            vm.set_mem_budget(b);
        }
        let err = vm.run().unwrap_err().to_string().to_lowercase();
        assert!(
            err.contains("overflow"),
            "expected inclusive endpoint overflow for `{src}`, got: {err}"
        );
    }
}

#[test]
fn for_collect_first_fault_precedes_allocation_budget_error() {
    // Under a 1 MB memory budget, a 1,048,576-element output array exceeds the budget
    // (8 MB > 1 MB). Scalar execution pushes elements one by one, so an arithmetic or
    // bounds fault in an early lane MUST surface instead of `TooLarge`.
    let fault_first_cases = [
        (
            "let v = for i in 0..1048576 collect (10 ÷ i);",
            "zero",
        ),
        (
            "let v = for i in 0..1048576 collect (10 ÷ (i - 5));",
            "zero",
        ),
        (
            "let v = for i in 0..1048576 collect (10 mod i);",
            "zero",
        ),
        (
            "let xs = [1, 2, 3]; let v = for i in 0..1048576 collect xs[i];",
            "bounds",
        ),
        (
            "let v = for i in 0..1048576 collect (9223372036854775807 + 1);",
            "overflow",
        ),
        (
            "let v = for i in 0..1048576 collect (1 << 64);",
            "shift",
        ),
        (
            "let v = for i in 1048576 collect (10 ÷ i);",
            "zero",
        ),
    ];
    for (src, needle) in fault_first_cases {
        assert_eq!(count_bulk_eval(src), 1, "expected BulkEval for `{src}`");
        let mut vm = Vm::compile(src, |api| library::std(api)).expect("compile failed");
        vm.set_mem_budget(1 << 20);
        let err = vm.run().unwrap_err().to_string().to_lowercase();
        assert!(
            err.contains(needle),
            "expected early lane fault `{needle}` before TooLarge for `{src}`, got: {err}"
        );
    }

    // Conversely, non-faulting huge ranges (or faults only after the budget threshold)
    // must still fail cleanly with the memory budget error in bounded time.
    for budget_src in [
        "let v = for i in 0..1048576 collect i;",
        "let v = for i in 0..1048576 collect i * 2;",
        "let v = for i in 0..1048576 collect (if i == 500000 { 10 ÷ 0 } else { i });",
    ] {
        assert_eq!(count_bulk_eval(budget_src), 1);
        let mut vm = Vm::compile(budget_src, |api| library::std(api)).expect("compile failed");
        vm.set_mem_budget(1 << 20);
        let err = vm.run().unwrap_err().to_string();
        assert!(
            err.contains("MB") || err.contains("memory") || err.contains("bigger than"),
            "expected memory budget error for `{budget_src}`, got: {err}"
        );
    }
}

#[test]
fn for_collect_loop_local_indexed_arrays_and_lens_fall_back_safely() {
    // Regression for #754: iterating non-numeric `[T]` (e.g. `[[int]]`, `[[float]]`,
    // `[[bool]]`, `[[[int]]]`) where the loop binding is indexed or queried for `.len()`
    // must NOT lift the loop-local binding as an outer `IndexedArray` or `RefLen`.
    let fallback_cases = [
        // Direct 2D int indexing (`cram-kit.lina::dense_entries` shape).
        (
            "let coords = [[1, 2], [3, 4]]; let nc = 10; let out = for rc in coords collect rc[0] * nc + rc[1];",
            "[12, 34]",
        ),
        // Desugared list comprehension form.
        (
            "let coords = [[1, 2], [3, 4]]; let out = [rc[0] * 10 + rc[1] for rc in coords];",
            "[12, 34]",
        ),
        // Direct 2D float indexing (`styles3d-kit.lina` shape).
        (
            "let pts = [[1.5, 2.5], [3.5, 4.5]]; let out = for p in pts collect p[0] + p[1];",
            "[4.0, 8.0]",
        ),
        // Direct 2D bool indexing.
        (
            "let flags = [[true, false], [false, true]]; let out = for f in flags collect if f[0] { 1 } else { 0 };",
            "[1, 0]",
        ),
        // Indirect indexing: outer LUT indexed by loop-local element.
        (
            "let lut = [100, 200, 300]; let coords = [[2, 0], [1, 2]]; let out = for rc in coords collect lut[rc[0]] + lut[rc[1]];",
            "[400, 500]",
        ),
        // Indirect indexing: loop-local row indexed by outer index table.
        (
            "let idx = [1, 0]; let coords = [[10, 20], [30, 40]]; let out = for rc in coords collect rc[idx[0]] - rc[idx[1]];",
            "[10, 10]",
        ),
        // Indirect indexing: loop-local row indexed by its own element.
        (
            "let coords = [[1, 42], [2, 7, 99]]; let out = for rc in coords collect rc[rc[0]];",
            "[42, 99]",
        ),
        // Loop-local `.len()` on 2D and 3D lists.
        (
            "let rows = [[1, 2], [3], []]; let out = for r in rows collect r.len();",
            "[2, 1, 0]",
        ),
        (
            "let rows3 = [[[1]], [[2, 3], [4]]]; let out = for r in rows3 collect r.len();",
            "[1, 2]",
        ),
        // Empty nested list (must return `[]` without touching loop-local binding).
        (
            "let empty_coords: [[int]] = []; let out = for rc in empty_coords collect rc[0] * 10 + rc[1];",
            "[]",
        ),
        (
            "let empty_coords: [[int]] = []; let out = for rc in empty_coords collect rc.len();",
            "[]",
        ),
        // Ragged nested list with length-guarded indexing.
        (
            "let ragged = [[10], [20, 30, 40], []]; let out = for r in ragged collect if r.len() > 1 { r[1] } else if r.len() == 1 { r[0] } else { -1 };",
            "[10, 30, -1]",
        ),
        // Loop-local binding used only in an untaken branch.
        (
            "let rows = [[1, 2], [3, 4]]; let out = for rc in rows collect if false { rc[0] } else { 7 };",
            "[7, 7]",
        ),
        // Aliased inner rows (shared reference in multiple slots) + post-mutation check.
        (
            "let a = [1, 2]; let rows = [a, a]; let out = for rc in rows collect rc[0] * 10 + rc[1]; a[0] = 9;",
            "[12, 12]",
        ),
        // Shadowing an outer 1D array with the same identifier name.
        (
            "let rc = [99, 99]; let rows = [[1, 2], [3, 4]]; let out = for rc in rows collect rc[0] + rc[1];",
            "[3, 7]",
        ),
        // Self-shadowing `for x in x`.
        (
            "let x = [[1, 2], [3, 4]]; let out = for x in x collect x[0] + x[1];",
            "[3, 7]",
        ),
        // Closure capturing outer `[[int]]` (immutable capture).
        (
            "fn run() -> [int] { let coords = [[1, 2], [3, 4]]; let f = || for rc in coords collect rc[0] * 10 + rc[1]; f() }\nlet out = run();",
            "[12, 34]",
        ),
        // Closure capturing mutable `[[int]]` (`capture_cells`).
        (
            "fn run() -> [int] { let coords = [[1, 2]]; let swap = || { coords = [[3, 4], [5, 6]] }; let f = || for rc in coords collect rc[0] + rc[1]; swap(); f() }\nlet out = run();",
            "[7, 11]",
        ),
        // Inner closure capturing the loop-local array binding.
        (
            "let coords = [[10, 20], [30, 40]]; let out = for rc in coords collect { let g = || rc[0] + rc[1]; g() };",
            "[30, 70]",
        ),
        // 3D nested iteration reading inner row indexing and length.
        (
            "let cube = [[[1, 2], [3]], [[4, 5, 6]]]; let out = for mat in cube collect (for row in mat collect row[0] + row.len()).sum();",
            "[7, 7]",
        ),
    ];

    for (src, want) in fallback_cases {
        assert_eq!(
            count_bulk_eval(src),
            0,
            "loop-local indexed/len comprehension must fall back safely without BulkEval: `{src}`"
        );
        let (mut vm, _) = run_with_ops(src);
        assert_eq!(
            vm.resolve_name("out").unwrap().to_string(),
            want,
            "result mismatch for `{src}`"
        );
    }
}

#[test]
fn for_collect_nested_aliased_captured_preserve_valid_bulk_eval_optimizations() {
    // Ordinary BulkEval optimizations must stay active:
    // 1. Unused loop binding on `[[int]]` (`SeqLen`) with constant fill or outer `.len()`.
    let seqlen_src = "\
let coords = [[1, 2], [3, 4], [5, 6]]
let a = for _rc in coords collect 0.0
let b = for _rc in coords collect coords.len()
let empty_coords: [[int]] = []
let c = for _rc in empty_coords collect coords.len()
";
    assert_eq!(count_bulk_eval(seqlen_src), 3);
    let (mut vm, _) = run_with_ops(seqlen_src);
    assert_eq!(vm.resolve_name("a").unwrap().to_string(), "[0.0, 0.0, 0.0]");
    assert_eq!(vm.resolve_name("b").unwrap().to_string(), "[3, 3, 3]");
    assert_eq!(vm.resolve_name("c").unwrap().to_string(), "[]");

    // 2. Nested comprehension: outer scalar iterates ragged `[[int]]`, inner loop uses
    //    `BulkEval` over the already-bound outer row `r` (indexed & direct).
    let nested_src = "\
let rows = [[1], [2, 3, 4], []]
let scale = 10
let doubled = for r in rows collect (for i in 0..r.len() collect r[i] * 2)
let shifted = for r in rows collect (for x in r collect x + scale)
let empty_rows: [[int]] = []
let empty_nested = for r in empty_rows collect (for i in 0..r.len() collect r[i] * 2)
";
    assert_eq!(
        count_bulk_eval(nested_src),
        3,
        "inner comprehensions over outer loop-bound row must retain BulkEval"
    );
    let (mut vm, _) = run_with_ops(nested_src);
    assert_eq!(
        vm.resolve_name("doubled").unwrap().to_string(),
        "[[2], [4, 6, 8], []]"
    );
    assert_eq!(
        vm.resolve_name("shifted").unwrap().to_string(),
        "[[11], [12, 13, 14], []]"
    );
    assert_eq!(vm.resolve_name("empty_nested").unwrap().to_string(), "[]");

    // 3. Aliased outer 1D arrays in BulkEval stay optimized and return fresh unaliased output.
    let aliased_src = "\
let a = [1, 2, 3]
let b = a
let out = for i in 0..a.len() collect a[i] + b[i]
out[0] = 99
let a0 = a[0]
";
    assert_eq!(count_bulk_eval(aliased_src), 1);
    let (mut vm, _) = run_with_ops(aliased_src);
    assert_eq!(vm.resolve_name("out").unwrap().to_string(), "[99, 4, 6]");
    assert_eq!(vm.resolve_name("a0").unwrap().to_string(), "1");

    // 4. Immutable closure capture of outer 1D array keeps BulkEval; mutable `capture_cell`
    //    falls back cleanly.
    let captured_ok = "\
fn run() -> [int] {
    let xs = [10, 20, 30]
    let f = || for i in 0..xs.len() collect xs[i] + 1
    xs.push(40)
    f()
}
let out = run()
";
    assert_eq!(count_bulk_eval(captured_ok), 1);
    let (mut vm, _) = run_with_ops(captured_ok);
    assert_eq!(
        vm.resolve_name("out").unwrap().to_string(),
        "[11, 21, 31, 41]"
    );

    let captured_mut = "\
fn run() -> [int] {
    let xs = [10, 20, 30]
    let rep = || { xs = [100, 200] }
    let f = || for i in 0..xs.len() collect xs[i] + 1
    rep()
    f()
}
let out = run()
";
    assert_eq!(count_bulk_eval(captured_mut), 0);
    let (mut vm, _) = run_with_ops(captured_mut);
    assert_eq!(vm.resolve_name("out").unwrap().to_string(), "[101, 201]");
}

#[test]
fn for_collect_loop_local_oob_and_error_order_controls() {
    // Out-of-bounds and operand fault order must match scalar semantics (and NEVER
    // surface the internal `bulk indexed array must be a list` error).
    let err_cases = [
        ("let rows = [[1, 2], [3]]; let out = for rc in rows collect rc[1];", "bounds"),
        ("let rows = [[1, 2]]; let out = for rc in rows collect rc[-1];", "bounds"),
        ("let rows: [[int]] = [[]]; let out = for rc in rows collect rc[0];", "bounds"),
        (
            "let rows = [[1]]; let out = for rc in rows collect (10 ÷ 0) + rc[5];",
            "zero",
        ),
        (
            "let rows = [[1]]; let out = for rc in rows collect rc[5] + (10 ÷ 0);",
            "bounds",
        ),
        (
            "let rows = [[1, 2], [3]]; let out = for r in rows collect (for i in 0..2 collect r[i]);",
            "bounds",
        ),
    ];

    for (src, needle) in err_cases {
        let mut vm = Vm::compile(src, |api| library::std(api)).expect("compile failed");
        let err = vm
            .run()
            .expect_err(&format!("expected runtime error `{needle}` for `{src}`"))
            .to_string()
            .to_lowercase();
        assert!(
            !err.contains("bulk indexed array"),
            "must never leak bulk indexed array error for `{src}`, got: {err}"
        );
        assert!(
            err.contains(needle),
            "expected `{needle}` in error `{err}` for `{src}`"
        );
    }
}

#[cfg(feature = "tensor")]
#[test]
fn for_collect_tensor_nonzero_coords_and_controls() {
    // Direct `cram-kit.lina::dense_entries` pattern with real `std::tensor::nonzero()`.
    let src = "\
let s = std::tensor::tensor([[0.0, 2.5, 0.0], [4.0, 0.0, -1.5]])!
let coords = s.nonzero()!
let flat_idx = for rc in coords collect rc[0] * 3 + rc[1]
let vals: [float] = s.reshape([6])!.select(0, for rc in coords collect rc[0] * 3 + rc[1])!.to_list()
let lens = for rc in coords collect rc.len()
let z = std::tensor::zeros([2, 3])!
let zcoords = z.nonzero()!
let empty_idx = for rc in zcoords collect rc[0] * 3 + rc[1]
";
    assert_eq!(
        count_bulk_eval(src),
        0,
        "tensor nonzero() coords loops reading loop-local `rc` must fall back cleanly"
    );
    let (mut vm, _) = run_with_ops(src);
    assert_eq!(vm.resolve_name("flat_idx").unwrap().to_string(), "[1, 3, 5]");
    assert_eq!(vm.resolve_name("vals").unwrap().to_string(), "[2.5, 4.0, -1.5]");
    assert_eq!(vm.resolve_name("lens").unwrap().to_string(), "[2, 2, 2]");
    assert_eq!(vm.resolve_name("empty_idx").unwrap().to_string(), "[]");

    // Unused binding over tensor nonzero() coords retains SeqLen BulkEval optimization.
    let unused_src = "\
let s = std::tensor::tensor([[0.0, 2.5], [4.0, 0.0]])!
let coords = s.nonzero()!
let zeros = for _rc in coords collect 0.0
";
    assert_eq!(count_bulk_eval(unused_src), 1);
    let (mut vm, _) = run_with_ops(unused_src);
    assert_eq!(vm.resolve_name("zeros").unwrap().to_string(), "[0.0, 0.0]");

    // Out-of-bounds read on tensor nonzero() coords raises IndexOutOfBounds, not bulk error.
    let oob_src = "\
let s = std::tensor::tensor([[0.0, 1.0], [0.0, 0.0]])!
let coords = s.nonzero()!
let bad = for rc in coords collect rc[2]
";
    let mut vm = Vm::compile(oob_src, |api| library::std(api)).expect("compile failed");
    let err = vm.run().unwrap_err().to_string().to_lowercase();
    assert!(!err.contains("bulk indexed array"), "unexpected bulk error: {err}");
    assert!(err.contains("bounds"), "expected bounds error, got: {err}");
}

#[test]
fn debug_compile_bypasses_bulk_eval_and_top_level_helper_preserves_frame() {
    // Original unwrapped top-level `keep_in` benchmark: ordinary `Vm::run()` stays
    // on the O(1) `BulkEval` fast path (~10 ops for N=1000, not ~6,025 scalar ops),
    // while stepping the exact same compiled VM via `debug_step_events()` redirects
    // to its cold scalar loop and observes real `keep_in` callee frames.
    let top_keep_in = "\
fn keep_in(x: int, lo: int, hi: int) -> int { if x < lo { lo } else if x > hi { hi } else { x } }
let clamped = for x in -500..500 collect keep_in(x, 0, 10)
let total = clamped.sum()
";
    assert!(
        count_bulk_eval(top_keep_in) >= 1,
        "unwrapped top-level keep_in for..collect must emit Inst::BulkEval"
    );
    let (mut top_vm, top_ops) = run_with_ops(top_keep_in);
    // 0..10 sum = 45, plus 490 elements clamped to 10 = 4900 -> 4945.
    assert_eq!(top_vm.resolve_name("total").unwrap().to_string(), "4945");
    eprintln!("unwrapped top-level keep_in (N=1000): ops={top_ops}");
    assert!(
        top_ops <= 12,
        "expected O(1) VM ops (~10) for unwrapped top-level keep_in at N=1000, got {top_ops}"
    );

    // Stepping a top-level helper-calling `for ... collect` compiled with `Vm::compile`
    // redirects into the cold scalar fallback and sees every `keep_in` callee frame.
    let top_step_src = "\
fn keep_in(x: int, lo: int, hi: int) -> int { if x < lo { lo } else if x > hi { hi } else { x } }
let clamped = for x in -1..2 collect keep_in(x, 0, 10)
";
    assert!(count_bulk_eval(top_step_src) >= 1);
    let mut step_vm = Vm::compile(top_step_src, |api| library::std(api)).expect("compile");
    let mut keep_in_calls = 0usize;
    loop {
        let (done, events) = step_vm.debug_step_events().expect("debug step");
        for e in events {
            if let vm::DebugEvent::Called {
                function_name: Some(name),
                ..
            } = e
                && name == "keep_in"
            {
                keep_in_calls += 1;
            }
        }
        if done {
            break;
        }
    }
    assert_eq!(keep_in_calls, 3, "stepping must observe all 3 keep_in frames");
    assert_eq!(
        step_vm.resolve_name("clamped").unwrap().to_string(),
        "[0, 0, 1]"
    );

    // Wrapped non-entry `keep_in` / `bump` case alongside the unwrapped top-level case.
    let fn_helper = "\
fn keep_in(x: int, lo: int, hi: int) -> int { if x < lo { lo } else if x > hi { hi } else { x } }
fn clamp_all() -> [int] { for x in -500..500 collect keep_in(x, 0, 10) }
let ys = clamp_all()
let total = ys.sum()
";
    assert!(
        count_bulk_eval(fn_helper) >= 1,
        "non-entry for..collect calling a user helper must still lower to Inst::BulkEval"
    );
    let (mut vm, ops) = run_with_ops(fn_helper);
    assert_eq!(vm.resolve_name("total").unwrap().to_string(), "4945");
    assert!(
        ops < 200,
        "expected O(1) VM ops for non-entry helper for..collect at N=1000, got {ops}"
    );

    // `Vm::compile_debug` bypasses BulkEval across lifted calls and `for ... collect`,
    // keeping loop variables and helper frames visible to `debug_step_events`.
    let dbg_src = "\
fn add1(x: int) -> int { x + 1 }
let a = for k in [5, 6] collect k + 1
let b = add1([10, 20])
";
    assert!(
        count_bulk_eval(dbg_src) >= 2,
        "normal compile must still emit BulkEval for both a and b"
    );
    let mut dbg_vm = Vm::compile_debug(dbg_src, |api| library::std(api)).expect("debug compile");
    let mut saw_k = Vec::new();
    let mut saw_add1_calls = 0usize;
    loop {
        let (done, events) = dbg_vm.debug_step_events().expect("debug step");
        for e in events {
            match e {
                vm::DebugEvent::LocalChanged {
                    base: 0,
                    name,
                    value,
                    ..
                } if name == "k" => {
                    saw_k.push(value.to_string());
                }
                vm::DebugEvent::Called {
                    function_name: Some(name),
                    ..
                } if name == "add1" => {
                    saw_add1_calls += 1;
                }
                _ => {}
            }
        }
        if done {
            break;
        }
    }
    assert_eq!(saw_k, vec!["5", "6"]);
    assert_eq!(
        saw_add1_calls, 2,
        "compile_debug must step into lifted add1 for each element"
    );
    assert_eq!(dbg_vm.resolve_name("a").unwrap().to_string(), "[6, 7]");
    assert_eq!(dbg_vm.resolve_name("b").unwrap().to_string(), "[11, 21]");
}

#[test]
fn bulk_eval_lifted_and_broadcast_helper_backtraces() {
    // Lifted unary call `inv([1, 0])` lowers to BulkEval and preserves `inv` backtrace.
    let unary_src = "\
fn inv(x: int) -> int {
    10 div x
}
let ys = inv([1, 0]);
";
    assert!(count_bulk_eval(unary_src) >= 1);
    let mut vm = Vm::compile(unary_src, |api| library::std(api)).expect("compile");
    let err = vm.run().expect_err("expected DivByZero");
    let loc = err
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("LocatedRtErr");
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    assert_eq!(loc.backtrace.len(), 2, "got {:?}", loc.backtrace);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("inv"));
    assert_eq!(loc.backtrace[0].line, 2);
    assert_eq!(loc.backtrace[1].function.as_deref(), Some("<entry>"));
    assert_eq!(loc.backtrace[1].line, 4);

    // Lifted binary broadcast `div_pair([10, 20], [2, 0])` lowers to BulkEval and preserves `div_pair`.
    let bcast_src = "\
fn div_pair(a: int, b: int) -> int {
    a div b
}
let ys = div_pair([10, 20], [2, 0]);
";
    assert!(count_bulk_eval(bcast_src) >= 1);
    let mut vm = Vm::compile(bcast_src, |api| library::std(api)).expect("compile");
    let err = vm.run().expect_err("expected DivByZero");
    let loc = err
        .downcast_ref::<vm::LocatedRtErr>()
        .expect("LocatedRtErr");
    assert!(matches!(loc.kind, vm::RtErr::DivByZero));
    assert_eq!(loc.backtrace.len(), 2, "got {:?}", loc.backtrace);
    assert_eq!(loc.backtrace[0].function.as_deref(), Some("div_pair"));
    assert_eq!(loc.backtrace[0].line, 2);
    assert_eq!(loc.backtrace[1].function.as_deref(), Some("<entry>"));
    assert_eq!(loc.backtrace[1].line, 4);

    // Exact parity on the `repro-w5-toplevel-helper-backtrace.lina` scalar vs bulk pattern.
    let scalar_repro = "\
fn inv(x: int) -> int {
    10 div x
}
let out: [int] = [];
for i in 0..4 {
    out.push(inv(i));
}
";
    let bulk_repro = "\
fn inv(x: int) -> int {
    10 div x
}
let out = for i in 0..4 collect inv(i);
";
    assert!(count_bulk_eval(bulk_repro) >= 1);
    let mut svm = Vm::compile(scalar_repro, |api| library::std(api)).expect("scalar compile");
    let serr = svm.run().expect_err("scalar DivByZero");
    let sloc = serr.downcast_ref::<vm::LocatedRtErr>().expect("LocatedRtErr");
    let sdiag = sloc.to_agent_diagnostic();

    let mut bvm = Vm::compile(bulk_repro, |api| library::std(api)).expect("bulk compile");
    let berr = bvm.run().expect_err("bulk DivByZero");
    let bloc = berr.downcast_ref::<vm::LocatedRtErr>().expect("LocatedRtErr");
    let bdiag = bloc.to_agent_diagnostic();

    assert_eq!(bdiag.code, sdiag.code);
    assert_eq!(bdiag.spec_ref, sdiag.spec_ref);
    assert_eq!(bdiag.span, sdiag.span);
    assert_eq!(bloc.backtrace[0], sloc.backtrace[0]);
    assert_eq!(bloc.backtrace[1].function, sloc.backtrace[1].function);
    assert_eq!(bloc.backtrace[1].line, 4);
    assert!(bdiag.rationale.contains("0: inv ("), "{}", bdiag.rationale);
    assert!(bdiag.rationale.contains("1: <entry> ("), "{}", bdiag.rationale);
}

#[test]
fn record_collect_projects_slots_and_keeps_filters_scalar() {
    let src = r#"
struct LogRow { t: int, tag: str, stw: float, depth: float }
let log = [LogRow { t=7,tag="a",stw=1.5,depth=4.0 }, LogRow { t=3,tag="b",stw=2.0,depth=6.0 }]
let speeds = for r in log collect r.stw
let delta = for r in log collect r.depth - r.stw
let times = for r in log collect r.t
let empty: [LogRow] = []
let none = for r in empty collect r.stw
let total = speeds.sum() + delta.sum()
let size = none.len()
let second = times[1]
"#;
    assert_eq!(count_bulk_eval(src), 4);
    let (mut vm, _) = run_with_ops(src);
    assert_eq!(vm.resolve_name("size").unwrap().to_string(), "0");
    assert_eq!(vm.resolve_name("second").unwrap().to_string(), "3");
    assert_eq!(vm.resolve_name("total").unwrap().to_string().parse::<f64>().unwrap(), 10.0);
    let filtered = r#"
struct Row { t: int, tag: str }
let log = [Row { t=3,tag="b" }]
let times = for r in log if r.tag == "b" collect r.t
let names = for r in log collect r.tag
"#;
    assert_eq!(count_bulk_eval(filtered), 0);
    run_with_ops(filtered);
}

#[test]
fn slice_colon_and_full_range_use_existing_copy_semantics() {
    let (mut vm, _) = run_with_ops(r#"
let xs = [1,2,3,4]
let ys = xs[:]
let zs = xs[..]
ys[1] = 0
zs[2] = 0
let good = xs == [1,2,3,4] && xs[:2] == [1,2] && xs[1:3] == [2,3] && xs[2:] == [3,4] && xs[3:2].len() == 0 && "aλc"[1:2] == "λ"
"#);
    assert_eq!(vm.resolve_name("good").unwrap().to_string(), "true");
}
