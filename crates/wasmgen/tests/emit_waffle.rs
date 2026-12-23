//! `emit_waffle_ir` smoke test: scalar-heavy source must emit valid wasm.

use lina::vm::Vm;
use lina_wasmgen::{Opts, wfull::emit_waffle_ir};

const SRC: &str = r#"
fn fib(n: int) -> int {
    if n < 2 { n } else { fib(n - 1) + fib(n - 2) }
}

fn sum(n: int) -> int {
    let s = 0;
    for i in 0 .. n { s += i; }
    s
}

fn wh(n: int) -> int {
    let i = 0;
    let s = 0;
    while i < n {
        i += 1;
        if i mod 2 == 0 { continue; }
        if s > 100 { break; }
        s += i;
    }
    s
}

fn sw(n: int) -> int {
    match n {
        0 => 10,
        1 => 20,
        2 => 30,
        _ => -1,
    }
}

fn fl(x: float) -> float {
    let t = 0.0;
    for i in 0 .. 5 { t += x * i.to_float(); }
    t.sqrt()
}

let r = fib(10) + sum(20) + wh(30) + sw(2) + fl(3.5).to_int();
"#;

#[test]
fn emits_valid_wasm() {
    let (_program, ir, _s) =
        Vm::compile_parts_ir(&[("<t>", SRC)], |api| lina::library::std(api)).expect("compile");
    let w = emit_waffle_ir(&ir, &_program.strs, &Opts::default(), None, None, 0, 0)
        .expect("emit_waffle_ir");
    assert!(
        !w.bodies.is_empty(),
        "expected some bodies to emit; all skipped: {:?}",
        w.skipped
    );
    wasmparser::validate(&w.bytes).expect("invalid wasm");
}

/// The skips among the bodies the test source defines: the functions in
/// `names` and the entry body. A body that calls a skipped body skips too,
/// so this also catches a prelude body the source needs. The std
/// prelude's own skips do not count (its functions share the root module,
/// so the caller names its own). Its pact dispatchers (`__min_ord`,
/// `__sorted_by`, the `__stream_*` family) test a value's primitive kind
/// with `IsInstance`, and a wasm word does not carry that kind, so those
/// bodies stay on the VM.
fn own_skips(program: &compile::Program, w: &lina_wasmgen::Wasmgen, names: &[&str]) -> Vec<String> {
    let mut own: Vec<(usize, String)> = program
        .root
        .functions
        .iter()
        .filter(|(n, _)| names.contains(&n.as_str()))
        .map(|(n, f)| (f.body.index(), n.to_string()))
        .collect();
    assert_eq!(own.len(), names.len(), "a named function is missing: {names:?}");
    own.push((program.entry.index(), "<top>".into()));
    w.skipped
        .iter()
        .filter_map(|s| {
            let (_, n) = own.iter().find(|(b, _)| *b == s.body)?;
            Some(format!("{n}: {}", s.reason))
        })
        .collect()
}

/// Heap/word-ops source: arrays, push, index, struct fields, `in`, string
/// identity, raise/unwrap — every body must emit (nothing unsupported left).
const HEAP_SRC: &str = r#"
struct Pt { x: int, y: int }

fn arr(n: int) -> int {
    let a = [10, 20, 30];
    a.push(n);
    a[1] = a[0] + n;
    a[1] + a.len()
}

fn pt(n: int) -> int {
    let p = Pt { x = n, y = n * 2 };
    p.x = p.x + 1;
    p.x + p.y
}

fn inside(n: int) -> int {
    if n in [4, 8, 15] { 1 } else { 0 }
}

fn streq(a: str, b: str) -> int {
    if a == b { 1 } else { 0 }
}

fn risky(n: int) -> int! {
    if n < 0 { raise "neg"; }
    n * 2
}

fn dbl(n: int) -> int {
    risky(n)!
}
"#;

#[test]
fn heap_ops_emit_valid_wasm() {
    let (_program, ir, _s) =
        Vm::compile_parts_ir(&[("<t>", HEAP_SRC)], |api| lina::library::std(api))
            .expect("compile");
    let w = emit_waffle_ir(&ir, &_program.strs, &Opts::default(), None, None, 0, 0)
        .expect("emit_waffle_ir");
    let mine = own_skips(&_program, &w, &["arr", "pt", "inside", "streq", "risky", "dbl"]);
    assert!(mine.is_empty(), "heap-ops bodies must all emit; skipped: {mine:?}");
    wasmparser::validate(&w.bytes).expect("invalid wasm");
}

/// Entry-frame locals: module-level lets read/written across bodies go
/// through the shared linear-memory entry region.
const ENTRY_SRC: &str = r#"
let shared = 10
let items = [1, 2, 3]

fn use_shared(x: int) -> int {
    return x + shared
}

fn bump(n: int) -> int {
    shared = shared + n
    return shared
}

fn items_sum() -> int {
    let s = 0
    for i in 0..items.len() {
        s = s + items[i]
    }
    return s
}
"#;

#[test]
fn entry_ops_emit_valid_wasm() {
    let (_program, ir, _s) =
        Vm::compile_parts_ir(&[("<t>", ENTRY_SRC)], |api| lina::library::std(api))
            .expect("compile");
    let w = emit_waffle_ir(&ir, &_program.strs, &Opts::default(), None, None, 0, 0)
        .expect("emit_waffle_ir");
    let mine = own_skips(&_program, &w, &["use_shared", "bump", "items_sum"]);
    assert!(mine.is_empty(), "entry-ops bodies must all emit; skipped: {mine:?}");
    wasmparser::validate(&w.bytes).expect("invalid wasm");
}

/// Emit `src`, run body 0 under wasmtime and return the values it handed
/// to `echo` (each top-level expression statement echoes), as f64.
#[cfg(not(target_arch = "wasm32"))]
fn run_echoes(src: &str) -> Vec<f64> {
    run_echoes_with(src, false).expect("run")
}

/// [`run_echoes`], optionally with the hosts' inline math table
/// ([`lina_wasmgen::math_op`]). A trap comes back as `Err`. Every other
/// import is a stub that returns 0, so a math native that is not inlined
/// echoes 0, not its value.
#[cfg(not(target_arch = "wasm32"))]
fn run_echoes_with(src: &str, inline_math: bool) -> Result<Vec<f64>, String> {
    let run = run_wasm(src, inline_math);
    assert!(!run.skipped.contains(&0), "{:?} {:?}", run.skipped, run.trap);
    run.trap.map_or(Ok(run.echoes), Err)
}

/// One module run under wasmtime: every echo in order, the trap if one
/// stopped the run (the echoes before it stay), and the bodies of the
/// source that did not emit. A skipped body has no code in the module, so
/// a test of the lane itself asserts that none was skipped.
#[cfg(not(target_arch = "wasm32"))]
struct WasmRun {
    echoes: Vec<f64>,
    trap: Option<String>,
    /// The bodies of the source itself that did not emit.
    skipped: Vec<usize>,
}

#[cfg(not(target_arch = "wasm32"))]
fn run_wasm(src: &str, inline_math: bool) -> WasmRun {
    use std::sync::{Arc, Mutex};
    use wasmtime::{Engine, Global, Linker, Module, Store, Val, ValType};
    let lib = Vm::new().install_library(lina::library::std);
    let echo_id = lib
        .natives()
        .find_map(|(id, e)| match e {
            api::ApiEntry::Function(f) if f.module.is_empty() && f.name == "echo" => Some(id.index() as u32),
            _ => None,
        })
        .expect("echo native");
    let mut math = lina_wasmgen::MathNatives::new();
    for (id, e) in lib.natives() {
        if let api::ApiEntry::Method(m) = e {
            if let Some(op) = lina_wasmgen::math_op(&format!("{}::{}", m.recv_ty, m.name)) {
                math.insert(id.index() as u32, op);
            }
        }
    }
    let math = inline_math.then_some(&math);
    let (program, ir, _s) = Vm::compile_parts_ir(&[("<t>", src)], lina::library::std).expect("compile");
    let w = emit_waffle_ir(&ir, &program.strs, &Opts::default(), None, math, 0, 0).expect("emit");
    // A body of the source itself (its code lies in the entry's file) that
    // did not emit. Library bodies that a program never calls may skip: the
    // emitter also skips every body that calls a skipped one, so a skipped
    // library body that the source reaches shows up here as its caller.
    let file = |b: usize| {
        program.chunks[compile::BodyId::from(b as u32)]
            .locs
            .iter()
            .find(|(_, l)| !l.span().is_synthetic())
            .map(|(_, l)| l.file_id())
    };
    let own = file(0);
    let skipped: Vec<usize> = w.skipped.iter().map(|s| s.body).filter(|&b| b == 0 || (own.is_some() && file(b) == own)).collect();
    if !skipped.is_empty() {
        let why: Vec<String> = w.skipped.iter().filter(|s| skipped.contains(&s.body)).map(|s| format!("{}: {}", s.body, s.reason)).collect();
        return WasmRun { echoes: Vec::new(), trap: Some(format!("not emitted: {why:?}")), skipped };
    }
    let engine = Engine::default();
    let module = Module::new(&engine, &w.bytes[..]).expect("wasm");
    let mut linker: Linker<()> = Linker::new(&engine);
    let mut store = Store::new(&engine, ());
    let seen: Arc<Mutex<Vec<f64>>> = Arc::new(Mutex::new(Vec::new()));
    for imp in module.imports() {
        match imp.ty() {
            wasmtime::ExternType::Func(ft) => {
                let is_echo = imp.name().starts_with(&format!("n{echo_id}_"));
                let cap = seen.clone();
                let rets: Vec<ValType> = ft.results().collect();
                linker
                    .func_new(imp.module(), imp.name(), ft, move |_c, p, r| {
                        if is_echo {
                            let v = match &p[0] {
                                Val::F64(b) => f64::from_bits(*b),
                                Val::I64(i) => f64::from_bits(*i as u64),
                                _ => f64::NAN,
                            };
                            cap.lock().unwrap().push(v);
                        }
                        for (i, out) in r.iter_mut().enumerate() {
                            *out = match rets[i] {
                                ValType::I32 => Val::I32(0),
                                ValType::I64 => Val::I64(0),
                                ValType::F64 => Val::F64(0),
                                _ => Val::I32(0),
                            };
                        }
                        Ok(())
                    })
                    .unwrap();
            }
            wasmtime::ExternType::Global(gt) => {
                let g = Global::new(&mut store, gt, Val::I32(0)).unwrap();
                linker.define(&mut store, imp.module(), imp.name(), g).unwrap();
            }
            _ => panic!("unexpected import {}", imp.name()),
        }
    }
    let inst = linker.instantiate(&mut store, &module).expect("instantiate");
    let b0 = inst.get_func(&mut store, "b0").expect("b0");
    let mut res: Vec<Val> = b0.ty(&store).results().map(|_| Val::I32(0)).collect();
    let trap = b0.call(&mut store, &[], &mut res).err().map(|e| format!("{e:?}"));
    let echoes = seen.lock().unwrap().clone();
    WasmRun { echoes, trap, skipped }
}

/// Tuples lower to arrays (`NewArray` + pushes) but `t.0` / `t.1` lower to
/// slotted `GetField`, which read the struct-instance layout: `.0` came back
/// as the array's len|cap word and `.1` as element 0 (found baking the
/// hear-the-zeros page, whose prime-power weights all read wrong). Run the
/// module under wasmtime and read the echoed values back.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_tuple_reads_its_own_fields() {
    let src = "fn pick(t: (float, float), i: int) -> float { if i == 0 { t.0 } else { t.1 } }\n\
               let p = (2.5, 7.25)\n\
               pick(p, 0)\n\
               pick(p, 1)\n\
               p.1\n";
    let got = run_echoes(src);
    // the echoes end with pick(p, 0), pick(p, 1), p.1
    assert_eq!(&got[got.len() - 3..], &[2.5, 7.25, 7.25], "{got:?}");
}

/// A `match` on an enum with payload variants lowers to `Switch`, whose
/// scrutinee is an instance pointer: the key is the adt id in its header,
/// as the VM's `Switch` reads `struct_id`. The lane once indexed the jump
/// table by the pointer itself, so every such match took the default arm
/// (found timing the sdf-kit tree walk: every distance came back 0).
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn an_enum_match_takes_its_variant_arm() {
    let src = "enum E { A { r: float }, B { x: float, y: float }, C }\n\
               enum U { P, Q }\n\
               fn f(e: E) -> float { match e { E::A { r } => r, E::B { x, y } => x + y, E::C => 7.0 } }\n\
               fn g(u: U) -> float { match u { U::P => 1.0, U::Q => 2.0 } }\n\
               fn n(i: int) -> float { match i { 0 => 10.0, 1 => 11.0, _ => 12.0 } }\n\
               f(E::A { r = 1.5 })\n\
               f(E::B { x = 1.0, y = 2.0 })\n\
               f(E::C)\n\
               g(U::Q)\n\
               n(1)\n\
               n(1048576)\n";
    let got = run_echoes(src);
    assert_eq!(&got[got.len() - 6..], &[1.5, 3.0, 7.0, 2.0, 11.0, 12.0], "{got:?}");
}

/// The switch default has no value to merge with these float arms.
/// Using the result in arithmetic forces a scalar phi before return.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn exhaustive_enum_match_keeps_a_float_phi() {
    let got = run_echoes(r#"
enum Motion { Walk { dx: float }, Jump { dy: float, g: float }, Rest }
fn height(m: Motion) -> float {
    let h = match m {
        Motion::Walk { dx } => dx * 2.0,
        Motion::Jump { dy, g } => dy + g,
        Motion::Rest => 1.0,
    }
    h + 0.5
}
height(Motion::Walk { dx = 3.0 })
height(Motion::Jump { dy = 8.0, g = 2.0 })
height(Motion::Rest)
"#);
    assert_eq!(&got[got.len() - 3..], &[6.5, 10.5, 1.5]);
}

/// The body cache keeps a body's compiled ops across compiles in one
/// process, and a hit used to skip `optimize_body`, which rewrites the IR
/// in place. wasmgen reads that IR, so the second compile of the same
/// source gave it unoptimized bodies: different, larger wasm (the SDF
/// flattener's 8,416-byte module grew to 9,757 bytes on every edit after
/// the first). `compile_parts_ir` now asks the compiler to optimize every
/// body it hands out, hit or miss, so the module does not depend on what
/// the process compiled before.
#[test]
fn a_warm_body_cache_emits_the_same_module() {
    // a source no other test compiles, so the first compile misses
    let src = r#"
fn warm_cache_probe(x: float, y: float) -> float {
    let a = (x * x + y * y).sqrt() - 0.7
    let b = (x - 0.45).abs().max(0.0)
    a.max(-b).min(1.0) + 0.0 * 3.0
}
fn warm_cache_sum(n: int) -> float {
    let t = 0.0
    for i in 0 .. n { t += warm_cache_probe(i.to_float() * 0.01, 0.5) }
    t
}
"#;
    let emit = || {
        let (program, ir, _s) =
            Vm::compile_parts_ir(&[("<warm>", src)], |api| lina::library::std(api)).expect("compile");
        emit_waffle_ir(&ir, &program.strs, &Opts::default(), None, None, 0, 0)
            .expect("emit_waffle_ir")
            .bytes
    };
    // the emit's order is not stable from one call to the next (same
    // length, items reordered), so compare each function body's size,
    // sorted: an unoptimized body is a different size
    let shape = |bytes: &[u8]| {
        let mut sizes = Vec::new();
        for payload in wasmparser::Parser::new(0).parse_all(bytes) {
            if let wasmparser::Payload::CodeSectionEntry(body) = payload.expect("parse") {
                sizes.push(body.range().len());
            }
        }
        sizes.sort_unstable();
        (bytes.len(), sizes)
    };
    let cold = shape(&emit());
    let warm = shape(&emit());
    assert_eq!(cold, warm, "the warm compile emitted different code");
}

/// `float::clamp` inlines (it was a JS import, 4.3x slower on the sdf-kit
/// tree walk) and keeps Rust `f64::clamp`'s answers: a NaN `x` stays NaN
/// and `-0.0` stays `-0.0` (`f64.min(f64.max(x, lo), hi)` would give
/// `0.0`). `min`/`max` keep Rust's NaN rule: a NaN operand gives the other
/// operand, where wasm's `f64.min`/`f64.max` give NaN.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn inline_float_math_keeps_the_vm_answers() {
    let src = "fn c(x: float, lo: float, hi: float) -> float { x.clamp(lo, hi) }\n\
               fn mn(a: float, b: float) -> float { a.min(b) }\n\
               fn mx(a: float, b: float) -> float { a.max(b) }\n\
               c(1.5, 0.0, 1.0)\n\
               c(-0.2, 0.0, 1.0)\n\
               c(0.25, 0.0, 1.0)\n\
               c(float::NAN, 0.0, 1.0)\n\
               1.0 / c(-0.0, 0.0, 1.0)\n\
               1.0 / c(0.0, -0.0, 1.0)\n\
               0.5.clamp(0.0, 1.0)\n\
               mn(1.0, float::NAN)\n\
               mn(float::NAN, 2.0)\n\
               mx(1.0, float::NAN)\n\
               mx(float::NAN, 2.0)\n\
               mn(-1.0, 3.0)\n\
               mx(-1.0, 3.0)\n\
               fn mx0(a: float) -> float { a.max(0.0) }\n\
               fn mn0(a: float) -> float { a.min(0.0) }\n\
               fn mxn0(a: float) -> float { a.max(-0.0) }\n\
               fn mnn0(a: float) -> float { a.min(-0.0) }\n\
               1.0 / mx(0.0, -0.0)\n\
               1.0 / mx(-0.0, 0.0)\n\
               1.0 / mn(0.0, -0.0)\n\
               1.0 / mn(-0.0, 0.0)\n\
               1.0 / mx0(-0.0)\n\
               mx0(float::NAN)\n\
               1.0 / mn0(-0.0)\n\
               1.0 / mnn0(0.0)\n\
               1.0 / mxn0(0.0)\n\
               1.0 / mxn0(-0.0)\n\
               mx0(-3.0)\n\
               mn0(-3.0)\n\
               mn0(float::NAN)\n\
               fn tm(q: m) -> float { q.to(1.0m) }\n\
               tm(2.5m)\n";
    let got = run_echoes_with(src, true).expect("run");
    let want = [
        1.0,
        0.0,
        0.25,
        f64::NAN,
        f64::NEG_INFINITY,
        f64::INFINITY,
        0.5,
        1.0,
        2.0,
        1.0,
        2.0,
        -1.0,
        3.0,
        // signed zeros, as `mimas run` prints them: max picks +0.0 and
        // min picks -0.0 in either order; a constant operand too
        f64::INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        0.0,
        f64::NEG_INFINITY,
        f64::NEG_INFINITY,
        f64::INFINITY,
        f64::NEG_INFINITY,
        0.0,
        -3.0,
        0.0,
        // `q.to(1.0m)` passes the unit as a second arg (it once made the
        // inline path bail, and every body that strips a unit skipped)
        2.5,
    ];
    let tail = &got[got.len() - want.len()..];
    // bit for bit (so -0.0 != 0.0), any NaN matches NaN
    let same = tail
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
    assert!(same, "got {tail:?}, want {want:?}");
}

/// `a ~/ b` on floats is the floored quotient, in compiled code as in
/// the VM. The emitter gave the bare quotient (`7.5 ~/ 2.0` was 3.75).
/// No test or page saw it: a mutation run found it, when `*` written
/// `~/` gave one answer in the VM and another in wasm
/// (dsa `tools/mutant`, `docs/devlog/mutantspike-2026-12-01.md`).
/// `half` has a constant divisor: that form had no arm at all, and the
/// emitter skipped the body.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn float_floor_division_floors_as_the_vm_does() {
    let src = "fn fd(a: float, b: float) -> float { a ~/ b }\n\
               fn half(a: float) -> float { a ~/ 2.0 }\n\
               fd(7.5, 2.0)\n\
               fd(-7.5, 2.0)\n\
               fd(7.5, -2.0)\n\
               fd(0.3, 0.1)\n\
               fd(6.0, 2.0)\n\
               fd(1.0, 0.0)\n\
               fd(0.0, 0.0)\n\
               1.0 / fd(-0.0, 2.0)\n\
               half(7.5)\n\
               half(-7.5)\n";
    let got = run_echoes_with(src, true).expect("run");
    // what `BinOp::eval_float` gives: `(a / b).floor()`
    let want = [
        (7.5f64 / 2.0).floor(),
        (-7.5f64 / 2.0).floor(),
        (7.5f64 / -2.0).floor(),
        (0.3f64 / 0.1).floor(),
        3.0,
        f64::INFINITY,
        f64::NAN,
        f64::NEG_INFINITY,
        3.0,
        -4.0,
    ];
    assert_eq!(want[..4], [3.0, -4.0, -4.0, 2.0]);
    let tail = &got[got.len() - want.len()..];
    let same = tail
        .iter()
        .zip(&want)
        .all(|(a, b)| a.to_bits() == b.to_bits() || (a.is_nan() && b.is_nan()));
    assert!(same, "got {tail:?}, want {want:?}");
}

/// A NaN bound or `lo > hi` is an error in the VM (`clamp requires
/// lo <= hi`). The inline clamp traps, also when both bounds are literals.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn inline_clamp_traps_on_bad_bounds() {
    let f = "fn c(x: float, lo: float, hi: float) -> float { x.clamp(lo, hi) }\n";
    for call in ["c(0.5, 1.0, 0.0)", "c(0.5, float::NAN, 1.0)", "c(0.5, 0.0, float::NAN)", "0.5.clamp(1.0, 0.0)"] {
        let r = run_echoes_with(&format!("{f}{call}\n"), true);
        assert!(r.is_err(), "{call} should trap, got {r:?}");
    }
    let r = run_echoes_with(&format!("{f}c(0.5, 1.0, 1.0)\n"), true).expect("lo == hi is fine");
    assert_eq!(r.last(), Some(&1.0));
}

/// `in`/`contains` compare like the VM's `Val` equality: two instances of
/// one adt with equal fields are equal, and so are two arrays with equal
/// elements, though each is its own heap object. The lane compared the
/// words, so `inp.held.contains(Key::ArrowRight)` was false for the key
/// the host built (found running `wgame_smoke`: the racer never moved).
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn in_compares_instances_and_arrays_by_value() {
    let src = "enum E { A, B, C { r: float } }\n\
               struct Pt { x: int, y: int }\n\
               fn has_e(xs: [E], e: E) -> float { if xs.contains(e) { 1.0 } else { 0.0 } }\n\
               fn has_p(xs: [Pt], p: Pt) -> float { if p in xs { 1.0 } else { 0.0 } }\n\
               fn has_a(xs: [[int]], a: [int]) -> float { if xs.contains(a) { 1.0 } else { 0.0 } }\n\
               has_e([E::A, E::B], E::B)\n\
               has_e([E::A], E::B)\n\
               has_e([E::C { r = 2.5 }], E::C { r = 2.5 })\n\
               has_e([E::C { r = 2.5 }], E::C { r = 3.5 })\n\
               has_p([Pt { x = 1, y = 2 }], Pt { x = 1, y = 2 })\n\
               has_p([Pt { x = 1, y = 2 }], Pt { x = 1, y = 3 })\n\
               has_a([[1, 2], [3]], [3])\n\
               has_a([[1, 2]], [1, 2, 3])\n";
    let got = run_echoes(src);
    assert_eq!(&got[got.len() - 8..], &[1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0], "{got:?}");
}

/// Polymorphic pact calls dispatch through O(1) linear-memory vtables + `call_indirect`
/// across multiple struct/enum implementers without closed-world `IsInstance` chains.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn pact_vtable_dispatches_polymorphic_implementers_in_wasm() {
    let src = "pact Area { fn area(self) -> float; }\n\
               struct Sq { s: float }\n\
               struct Rect { w: float, h: float }\n\
               struct Tri { b: float, h: float }\n\
               impl Area for Sq { fn area(self) -> float { self.s * self.s } }\n\
               impl Area for Rect { fn area(self) -> float { self.w * self.h } }\n\
               impl Area for Tri { fn area(self) -> float { 0.5 * self.b * self.h } }\n\
               fn measure(a: Area) -> float { a.area() }\n\
               fn total(xs: [Area]) -> float {\n\
                   let s = 0.0;\n\
                   for x in xs { s = s + x.area(); }\n\
                   s\n\
               }\n\
               measure(Sq { s = 3.0 })\n\
               measure(Rect { w = 4.0, h = 5.0 })\n\
               measure(Tri { b = 6.0, h = 2.0 })\n\
               total([Sq { s = 2.0 }, Rect { w = 3.0, h = 4.0 }, Tri { b = 4.0, h = 5.0 }])\n";
    let got = run_echoes(src);
    assert_eq!(&got[got.len() - 4..], &[9.0, 20.0, 6.0, 26.0], "{got:?}");
}

/// Typed pact effects in the wasm lane: the module is emitted from the IR
/// after `specialize_with`, so a static `with` runs its specialized clones
/// and a dynamic handler dispatches through the pact trampoline. Each echo
/// must equal what the interpreter computes for the same expression.
// r[verify lina.fx.mono]
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn typed_effects_match_the_interpreter() {
    let kit = "pact Clock { fn now(self) -> float }\n\
               struct Fixed { t: float }\n\
               impl Clock for Fixed { fn now(self) -> float { self.t } }\n\
               struct Wall { t: float }\n\
               impl Clock for Wall { fn now(self) -> float { self.t * 2.0 } }\n\
               fn stamp() -> float needs { Clock } { Clock::now() }\n\
               fn twice() -> float needs { Clock } { stamp() + stamp() }\n\
               fn via<C: Clock>(c: C) -> float { with Clock = c { twice() } }\n";
    let exprs = [
        "with Clock = (Fixed { t = 1.5 }) { twice() }",
        "with Clock = (Wall { t = 1.5 }) { twice() }",
        "via(Fixed { t = 0.25 })",
        "via(Wall { t = 0.25 })",
    ];
    let echoed = format!("{kit}{}\n", exprs.join("\n"));
    // the module holds each specialized clone as a body of its own
    let (program, ir, _s) =
        Vm::compile_parts_ir(&[("<t>", echoed.as_str())], lina::library::std).expect("compile");
    // `LINA_WITH_MONO=0` turns the pass off: no clones, the same values
    let on = std::env::var("LINA_WITH_MONO").map_or(true, |v| v != "0");
    let mono = ir.mono.clone().unwrap_or_default();
    if on {
        assert!(!mono.clones.is_empty() && mono.direct > 0, "{mono:?}");
    } else {
        assert!(mono.clones.is_empty(), "{mono:?}");
    }
    let w = emit_waffle_ir(&ir, &program.strs, &Opts::default(), None, None, 0, 0).expect("emit");
    for (_, clone) in &mono.clones {
        let index: u32 = (*clone).into();
        assert!(
            w.bodies.iter().any(|b| b.body == index as usize),
            "clone {clone:?} did not emit: {:?}",
            w.skipped
        );
    }
    let got = run_echoes(&echoed);
    let wasm = &got[got.len() - exprs.len()..];
    let bound: String = exprs
        .iter()
        .enumerate()
        .map(|(i, e)| format!("let v{i} = {e};\n"))
        .collect();
    let mut vm = Vm::compile(&format!("{kit}{bound}"), lina::library::std).expect("compile");
    vm.run().expect("run");
    let interpreted: Vec<f64> = (0..exprs.len())
        .map(|i| match vm.resolve_name(&format!("v{i}")) {
            Some(vm::Captured::Float(f)) => f,
            other => panic!("v{i}: {other:?}"),
        })
        .collect();
    assert_eq!(interpreted, vec![3.0, 6.0, 0.5, 1.0]);
    assert_eq!(wasm, interpreted.as_slice(), "{got:?}");
}

/// The shared typed-effects fixture (`jit-test/fixtures/lanes`) as a wasm
/// module under wasmtime, in both `with_mono` modes. `note` is the echo
/// native, so the echoes are what the module observed at run time: the
/// ordered handler effects, then the results and the handler state. The
/// digest and its decoded order are emitted values. Every body of the
/// fixture must emit; a skipped one would leave the run to stubs. The
/// expected stream is the interpreter's (`effects_lanes.expected`). wasm
/// has no string lane here (every string native is a stub), so rendered()
/// and the raise's message are not compared: the raise is a trap.
// r[verify lina.fx.mono]
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn the_shared_effects_fixture_runs_as_wasm() {
    const FIXTURE: &str = include_str!("../../jit-test/fixtures/lanes/effects_lanes.lina");
    const EXPECTED: &str = include_str!("../../jit-test/fixtures/lanes/effects_lanes.expected");
    // the two Log effects of `checked`, in the other order
    const SWAP: (&str, &str) = (
        "    Log::put(4.0);\n    let t = Clock::now();",
        "    let t = Clock::now();\n    Log::put(4.0);",
    );
    let line = |key: &str| EXPECTED.lines().find_map(|l| l.strip_prefix(key)).expect(key).to_string();
    let notes = |section: &str| -> Vec<f64> {
        EXPECTED
            .lines()
            .filter_map(|l| l.strip_prefix(&format!("{section} note ")))
            .map(|v| v.parse().expect("a note value"))
            .collect()
    };
    let mut ok_want = notes("ok");
    ok_want.push(line("ok result ").parse().unwrap());
    let fault_want = notes("fault");
    // the emitted digest, decoded: base-8 digits are the Log codes in order
    let digest: f64 = line("ok digest ").parse().unwrap();
    let order: Vec<f64> = line("ok order ").split(' ').map(|c| c.parse().unwrap()).collect();
    let decode = |mut d: f64| {
        let mut out = Vec::new();
        while d > 0.0 {
            out.insert(0, d % 8.0);
            d = (d / 8.0).floor();
        }
        out
    };
    assert_eq!(decode(digest), order);
    let compare = |src: &str, on: bool| -> Result<String, String> {
        let tail = "fn note(x: float) { echo(x) }\n";
        let (ok, fault) = compile::with_mono_mode(on, || {
            (run_wasm(&format!("{src}\n{tail}run_ok()\n"), false), run_wasm(&format!("{src}\n{tail}run_fault()!\n"), false))
        });
        if !ok.skipped.is_empty() || !fault.skipped.is_empty() {
            return Err(format!("not all wasm: {:?} {:?}", ok.trap, fault.trap));
        }
        if let Some(t) = ok.trap {
            return Err(format!("run_ok trapped: {t}"));
        }
        if ok.echoes != ok_want {
            return Err(format!("run_ok echoes {:?}", ok.echoes));
        }
        // the digest is the last note before the result
        if decode(ok.echoes[ok.echoes.len() - 2]) != order {
            return Err("the decoded effect order differs".into());
        }
        let Some(trap) = fault.trap else { return Err("run_fault did not stop".into()) };
        if fault.echoes != fault_want {
            return Err(format!("run_fault preserved {:?}", fault.echoes));
        }
        Ok(trap)
    };
    let diverged = FIXTURE.replace(SWAP.0, SWAP.1);
    assert_ne!(diverged, FIXTURE);
    for on in [true, false] {
        let trap = compare(FIXTURE, on).unwrap_or_else(|e| panic!("mono {on}: wasm and the interpreter disagree: {e}"));
        eprintln!("mono {on}: wasm matches; run_fault trapped: {}", trap.lines().filter(|l| l.contains("trap")).collect::<Vec<_>>().join(" / "));
        // negative control: the same lane on a fixture whose effects run in
        // another order must fail the comparison
        assert!(compare(&diverged, on).is_err(), "mono {on}: a diverged fixture passed");
    }
}
