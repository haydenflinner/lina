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

#[test]
fn for_collect_numeric_emits_valid_wasm_without_bulk_eval_skip() {
    const BULK_SRC: &str = r#"
fn squares(n: int) -> [int] {
    for i in 0..n collect i * i
}
fn inclusive(a: int, b: int) -> [int] {
    for i in a..=b collect i * 2 + 1
}
fn copy_ints(xs: [int]) -> [int] {
    for x in xs collect x + 1
}
fn stencil(xs: [int]) -> [int] {
    let n = xs.len();
    for i in 0..n collect {
        let prev = if i == 0 { xs[0] } else { xs[i - 1] };
        let next = if i + 1 == n { xs[n - 1] } else { xs[i + 1] };
        prev + xs[i] * 2 + next
    }
}
fn zeros(n: int) -> [float] {
    for _ in 0..n collect 0.0
}
fn trig(n: int) -> [float] {
    for i in 0..n collect (i.to_float() * 0.5).sin() + (i.to_float() * 0.5).cos()
}
fn neg_abs_ints(xs: [int]) -> [int] {
    let a = for x in xs collect -x;
    for x in a collect x.abs()
}
let out = squares(8).len() + inclusive(1, 5).len() + copy_ints([1, 2, 3]).len()
    + stencil([1, 2, 3, 4]).len() + zeros(4).len() + trig(4).len() + neg_abs_ints([-5, 0, 7]).len();
"#;
    let (program, ir, _s) =
        Vm::compile_parts_ir(&[("<t>", BULK_SRC)], |api| lina::library::std(api)).expect("compile");
    let bulk_count: usize = ir
        .bodies
        .iter()
        .flat_map(|(_, b)| b.instructions.iter())
        .filter(|(_, inst)| matches!(inst, compile::Inst::BulkEval { .. }))
        .count();
    assert!(
        bulk_count >= 8,
        "expected for..collect bodies to keep Inst::BulkEval in IR for VM, got {bulk_count}"
    );
    let w = emit_waffle_ir(&ir, &program.strs, &Opts::default(), None, None, 0, 0)
        .expect("emit_waffle_ir");
    let skips = own_skips(
        &program,
        &w,
        &[
            "squares",
            "inclusive",
            "copy_ints",
            "stencil",
            "zeros",
            "trig",
            "neg_abs_ints",
        ],
    );
    assert!(
        skips.is_empty(),
        "for..collect numeric bodies must not regress with bulk_eval skip: {skips:?}"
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

/// One module run under wasmtime: every scalar echo in order, every
/// string echo in order, the trap if one stopped the run (the echoes
/// before it stay), what the module's raise record holds after the run,
/// and the bodies of the source that did not emit. A skipped body has no
/// code in the module, so a test of the lane itself asserts that none was
/// skipped.
#[cfg(not(target_arch = "wasm32"))]
struct WasmRun {
    echoes: Vec<f64>,
    /// The bytes of each string the module echoed, read from its memory
    /// by `lina_wasmgen::str_at`, or why they could not be read.
    texts: Vec<Result<Vec<u8>, String>>,
    trap: Option<String>,
    raised: Raised,
    /// `__catching` after the run: 0 when every catching call returned.
    catching: i32,
    /// The bodies of the source itself that did not emit.
    skipped: Vec<usize>,
    /// What the export returned, when it returned.
    result: Option<Ret>,
}

/// An export's return value.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
enum Ret {
    Float(f64),
    /// A word, and the string at that address if it is one.
    Word(i64, Result<Vec<u8>, String>),
    Bool(bool),
}

/// The module's raise record (`__raised`, `__raised_k`) after a run.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
enum Raised {
    /// No raise wrote the record.
    Nothing,
    Int(i64),
    Float(f64),
    Bool(bool),
    Null,
    /// A string payload: its bytes, read from the module's memory.
    Str(Vec<u8>),
    /// A heap payload that is not a readable string.
    Word(u64, String),
}

/// The longest string a test reads back from a module.
#[cfg(not(target_arch = "wasm32"))]
const MAX_TEXT: u32 = 4096;

/// How a run reads its echoes. An echo that crosses as a word is a
/// scalar's bits or the address of a string: the import name gives the
/// class (`w`), not the type, and a float note can cross as a word too.
/// So the test says where its strings are: the entry's own top-level
/// statements echo last.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy, PartialEq)]
enum Words {
    /// Every echo is a scalar.
    Scalar,
    /// The last `n` echoes are strings, read from the module's memory;
    /// the ones before are scalars.
    Text(usize),
}

#[cfg(not(target_arch = "wasm32"))]
fn run_wasm(src: &str, inline_math: bool) -> WasmRun {
    run_wasm_reading(src, inline_math, Words::Scalar)
}

#[cfg(not(target_arch = "wasm32"))]
fn run_wasm_reading(src: &str, inline_math: bool, words: Words) -> WasmRun {
    run_wasm_on(src, Host { inline_math, words, typed: false })
}

/// What the wasmtime host of a test gives the module.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct Host {
    /// The inline math table (`lina_wasmgen::math_op`).
    inline_math: bool,
    words: Words,
    /// Each native's declared result class (`MathNatives::declare`
    /// of its return type), so an import's int or float result is read
    /// as one.
    typed: bool,
}

/// The imports this host runs for real: every other import is a stub
/// that returns 0.
#[cfg(not(target_arch = "wasm32"))]
fn real_import(name: &str, p: &[wasmtime::Val]) -> Option<wasmtime::Val> {
    use wasmtime::Val;
    match (name, p) {
        ("int::abs", [Val::I64(x)]) => Some(Val::I64(x.abs())),
        // a float arg crosses as f64, or as a word holding its bits
        ("float::ceil", [Val::F64(x)]) => Some(Val::F64(f64::from_bits(*x).ceil().to_bits())),
        ("float::ceil", [Val::I64(x)]) => Some(Val::F64(f64::from_bits(*x as u64).ceil().to_bits())),
        _ => None,
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn run_wasm_on(src: &str, host: Host) -> WasmRun {
    match load(src, host) {
        Ok(mut l) => call_export(&mut l, "b0", host.words),
        Err(not_emitted) => not_emitted,
    }
}

/// Echoes as the echo import saw them: the value read as a scalar, and
/// as a string if it is one.
#[cfg(not(target_arch = "wasm32"))]
type Echo = (f64, Result<Vec<u8>, String>);

/// A module of the source, instantiated once, so a test can call its
/// exports in turn on the same instance.
#[cfg(not(target_arch = "wasm32"))]
struct Loaded {
    store: wasmtime::Store<()>,
    inst: wasmtime::Instance,
    seen: std::sync::Arc<std::sync::Mutex<Vec<Echo>>>,
    /// fn name -> its export (`b{body}`)
    exports: std::collections::HashMap<String, String>,
}

/// Compile, emit and instantiate `src`. A body of the source that did not
/// emit gives back the [`WasmRun`] that says so.
#[cfg(not(target_arch = "wasm32"))]
#[allow(clippy::result_large_err)] // a test helper; the error is the run to compare
fn load(src: &str, host: Host) -> Result<Loaded, WasmRun> {
    let Host {
        inline_math, typed, ..
    } = host;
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
    let mut names: std::collections::HashMap<u32, String> = std::collections::HashMap::new();
    for (id, e) in lib.natives() {
        let (name, ret) = match e {
            api::ApiEntry::Method(m) => (format!("{}::{}", m.recv_ty, m.name), m.return_ty.as_ref()),
            api::ApiEntry::Function(f) => (f.name.clone(), f.return_ty.as_ref()),
            _ => continue,
        };
        let id = id.index() as u32;
        if inline_math && let Some(op) = lina_wasmgen::math_op(&name) {
            math.insert(id, op);
        }
        if typed {
            math.declare(id, ret);
        }
        names.insert(id, name);
    }
    let (program, ir, _s) = Vm::compile_parts_ir(&[("<t>", src)], lina::library::std).expect("compile");
    let w = emit_waffle_ir(&ir, &program.strs, &Opts::default(), None, Some(&math), 0, 0).expect("emit");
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
        return Err(WasmRun {
            echoes: Vec::new(),
            texts: Vec::new(),
            trap: Some(format!("not emitted: {why:?}")),
            raised: Raised::Nothing,
            catching: 0,
            skipped,
            result: None,
        });
    }
    let engine = Engine::default();
    let module = Module::new(&engine, &w.bytes[..]).expect("wasm");
    let mut linker: Linker<()> = Linker::new(&engine);
    let mut store = Store::new(&engine, ());
    // each echo: its value read as a scalar, and as a string if it is one
    let seen: Arc<Mutex<Vec<Echo>>> = Arc::new(Mutex::new(Vec::new()));
    for imp in module.imports() {
        match imp.ty() {
            wasmtime::ExternType::Func(ft) => {
                let is_echo = imp.name().starts_with(&format!("n{echo_id}_"));
                let cap = seen.clone();
                let rets: Vec<ValType> = ft.results().collect();
                // `n{id}_{params}_{ret}`: the native this import calls
                let native = imp.name().strip_prefix('n').and_then(|t| t.split('_').next()).and_then(|id| id.parse::<u32>().ok());
                let native = native.and_then(|id| names.get(&id).cloned()).unwrap_or_default();
                linker
                    .func_new(imp.module(), imp.name(), ft, move |mut c, p, r| {
                        if is_echo {
                            // a word echo of a string hands over its heap
                            // address: read the string there now, from the
                            // module's own memory, in case it is one
                            let echo = match &p[0] {
                                Val::F64(b) => (f64::from_bits(*b), Err("a float echo".to_string())),
                                Val::I64(w) => {
                                    let mem = c.get_export("memory").and_then(|e| e.into_memory()).expect("memory export");
                                    let text = lina_wasmgen::str_at(mem.data(&c), *w as u32, MAX_TEXT)
                                        .map(<[u8]>::to_vec)
                                        .map_err(|e| format!("{e:?}"));
                                    (f64::from_bits(*w as u64), text)
                                }
                                _ => (f64::NAN, Err("an i32 echo".to_string())),
                            };
                            cap.lock().unwrap().push(echo);
                        }
                        if let (Some(v), [out]) = (real_import(&native, p), &mut *r) {
                            // a result the module declares as a word gets
                            // the bits: an untyped float result
                            *out = match (v, &rets[0]) {
                                (Val::F64(b), ValType::I64) => Val::I64(b as i64),
                                (Val::I64(x), ValType::F64) => Val::F64(x as u64),
                                (v, _) => v,
                            };
                            return Ok(());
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
    let exports = program
        .root
        .functions
        .iter()
        .map(|(n, f)| (n.to_string(), format!("b{}", f.body.index())))
        .collect();
    Ok(Loaded {
        store,
        inst,
        seen,
        exports,
    })
}

/// Call the export `name` (a fn name or `b{body}`) with no args on the
/// loaded instance. The run reads the echoes since the last call and the
/// raise record and `__catching` after this one.
#[cfg(not(target_arch = "wasm32"))]
fn call_export(l: &mut Loaded, name: &str, words: Words) -> WasmRun {
    use wasmtime::{Store, Val};
    let export = l
        .exports
        .get(name)
        .cloned()
        .unwrap_or_else(|| name.to_string());
    let (store, inst) = (&mut l.store, l.inst);
    let f = inst
        .get_func(&mut *store, &export)
        .unwrap_or_else(|| panic!("export {export}"));
    let mut res: Vec<Val> = f.ty(&*store).results().map(|_| Val::I32(0)).collect();
    let trap = f
        .call(&mut *store, &[], &mut res)
        .err()
        .map(|e| format!("{e:?}"));
    let mut all = std::mem::take(&mut *l.seen.lock().unwrap());
    let skipped = Vec::new();
    let tail = match words {
        Words::Scalar => 0,
        Words::Text(n) => n.min(all.len()),
    };
    let texts: Vec<Result<Vec<u8>, String>> = all.split_off(all.len() - tail).into_iter().map(|(_, t)| t).collect();
    let echoes: Vec<f64> = all.into_iter().map(|(v, _)| v).collect();
    let global = |store: &mut Store<()>, name: &str| {
        inst.get_global(&mut *store, name)
            .expect(name)
            .get(&mut *store)
    };
    let (Val::I32(kind), Val::I64(bits)) = (global(store, "__raised_k"), global(store, "__raised"))
    else {
        panic!("the raise record has the wrong types")
    };
    let mem = inst
        .get_memory(&mut *store, "memory")
        .expect("memory export");
    let raised = match kind {
        lina_wasmgen::RAISED_NONE => Raised::Nothing,
        lina_wasmgen::RAISED_INT => Raised::Int(bits),
        lina_wasmgen::RAISED_FLOAT => Raised::Float(f64::from_bits(bits as u64)),
        lina_wasmgen::RAISED_BOOL => Raised::Bool(bits != 0),
        lina_wasmgen::RAISED_NULL => Raised::Null,
        lina_wasmgen::RAISED_WORD => {
            match lina_wasmgen::str_at(mem.data(&*store), bits as u32, MAX_TEXT) {
                Ok(b) => Raised::Str(b.to_vec()),
                Err(e) => Raised::Word(bits as u64, format!("{e:?}")),
            }
        }
        k => panic!("raise record class {k}"),
    };
    let Val::I32(catching) = global(store, "__catching") else {
        panic!("__catching is an i32")
    };
    let result = match (&trap, res.as_slice()) {
        (Some(_), _) | (None, []) => None,
        (None, [Val::F64(b)]) => Some(Ret::Float(f64::from_bits(*b))),
        (None, [Val::I64(w)]) => Some(Ret::Word(
            *w,
            lina_wasmgen::str_at(mem.data(&*store), *w as u32, MAX_TEXT)
                .map(<[u8]>::to_vec)
                .map_err(|e| format!("{e:?}")),
        )),
        (None, [Val::I32(b)]) => Some(Ret::Bool(*b != 0)),
        (None, other) => panic!("results {other:?}"),
    };
    WasmRun {
        echoes,
        texts,
        trap,
        raised,
        catching,
        skipped,
        result,
    }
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

/// `x.to_int()` inlines as `i64.trunc_sat_f64_s` and keeps the VM's
/// answers: it truncates toward zero, saturates out of range and gives 0
/// for NaN. Each value is formatted by the module, and the host reads the
/// string bytes from its memory. Without the inline op, the call is an
/// import that this host stubs to 0.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn float_to_int_inlines_as_the_vm_does() {
    let show = "fn show(x: float) -> str { f\"{x.to_int()}\" }\n";
    let args = ["2.9", "-2.9", "0.5", "1.0e300", "-1.0e300", "0.0 / 0.0"];
    let src = format!("{show}{}\n", args.iter().map(|a| format!("show({a})")).collect::<Vec<_>>().join("\n"));
    let bound: String = args.iter().enumerate().map(|(i, a)| format!("let v{i} = show({a});\n")).collect();
    let mut vm = Vm::compile(&format!("{show}{bound}"), lina::library::std).expect("compile");
    vm.run().expect("run");
    let interpreted: Vec<Result<Vec<u8>, String>> = (0..args.len())
        .map(|i| match vm.resolve_name(&format!("v{i}")) {
            Some(vm::Captured::Str(s)) => Ok(s.into_bytes()),
            other => panic!("v{i}: {other:?}"),
        })
        .collect();
    let want: Vec<Result<Vec<u8>, String>> =
        ["2", "-2", "0", "9223372036854775807", "-9223372036854775808", "0"].iter().map(|s| Ok(s.as_bytes().to_vec())).collect();
    assert_eq!(interpreted, want);
    let inline = run_wasm_reading(&src, true, Words::Text(args.len()));
    assert_eq!(inline.trap, None);
    assert_eq!(inline.texts, interpreted);
    // Since `float::to_int` lowers directly to `Inst::ToInt`, wasmgen emits
    // `i64.trunc_sat_f64_s` even without `MathNatives` wired in.
    let direct = run_wasm_reading(&src, false, Words::Text(args.len()));
    assert_eq!(direct.trap, None);
    assert_eq!(direct.texts, interpreted);
}

/// The shared typed-effects fixture (`jit-test/fixtures/lanes`) as a wasm
/// module under wasmtime, in both `with_mono` modes, with the hosts' inline
/// math table (`float::to_int` is `i64.trunc_sat_f64_s`).
///
/// - `note` is the echo native, so the echoes are what the module observed
///   at run time: the ordered handler effects, then the results and the
///   handler state. The digest and its decoded order are emitted values.
/// - `rendered()` is echoed as a string: the host reads its bytes from the
///   module's memory (`lina_wasmgen::str_at`). The module formats it.
/// - `run_fault()` traps on the raise. The host reads the payload's bytes
///   through the raise record (`__raised`, `__raised_k`).
///
/// Every body of the fixture must emit; a skipped one would leave the run
/// to stubs. The expected lines are the interpreter's
/// (`effects_lanes.expected`), and the test also runs the interpreter.
/// Three altered copies must fail: two effects swapped, a changed render
/// format and a changed raise message. For the last two, the wasm bytes
/// must equal the interpreter's bytes of the altered copy.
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
    // one byte of the render's format, and one byte of the raise's message
    const RENDER_ALT: (&str, &str) = (" t={clock.t.to_int()}", " t:{clock.t.to_int()}");
    const FAULT_ALT: (&str, &str) = ("raise \"late\"", "raise \"lath\"");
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
    let render_want = line("render ").into_bytes();
    let error_want = line("fault error ").into_bytes();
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
    let tail = "fn note(x: float) { echo(x) }\n";
    // the three runs of one copy: run_ok, run_fault and rendered
    let runs = |src: &str, on: bool| {
        compile::with_mono_mode(on, || {
            let run = |entry: &str, words| run_wasm_reading(&format!("{src}\n{tail}{entry}\n"), true, words);
            // the notes cross as floats; rendered()'s value is the one word
            (run("run_ok()", Words::Scalar), run("run_fault()!", Words::Scalar), run("rendered()", Words::Text(1)))
        })
    };
    // the interpreter's render and raise message of one copy
    let interpreted = |src: &str, on: bool| -> (Vec<u8>, Vec<u8>) {
        compile::with_mono_mode(on, || {
            let quiet = format!("{src}\nfn note(x: float) {{}}\n");
            let mut vm = Vm::compile(&format!("{quiet}let shown = rendered();\n"), lina::library::std).expect("compile");
            vm.run().expect("run");
            let Some(vm::Captured::Str(shown)) = vm.resolve_name("shown") else { panic!("rendered() is a str") };
            let mut vm = Vm::compile(&format!("{quiet}run_fault()!\n"), lina::library::std).expect("compile");
            let err = vm.run().expect_err("run_fault raises").to_string();
            let msg = err.split_once("raised error: ").map(|(_, m)| m.lines().next().unwrap_or("").to_string());
            (shown.into_bytes(), msg.unwrap_or_else(|| panic!("no raised error in {err}")).into_bytes())
        })
    };
    let text = |b: &[u8]| String::from_utf8_lossy(b).into_owned();
    let compare = |src: &str, on: bool| -> Result<String, String> {
        let (ok, fault, render) = runs(src, on);
        for r in [&ok, &fault, &render] {
            if !r.skipped.is_empty() {
                return Err(format!("not all wasm: {:?}", r.trap));
            }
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
        if fault.raised != Raised::Str(error_want.clone()) {
            return Err(format!("run_fault raised {:?}, not {:?}", fault.raised, text(&error_want)));
        }
        if let Some(t) = render.trap {
            return Err(format!("rendered trapped: {t}"));
        }
        if render.texts != [Ok(render_want.clone())] {
            let got: Vec<_> = render.texts.iter().map(|t| t.as_ref().map(|b| text(b))).collect();
            return Err(format!("rendered {got:?}, not {:?}", text(&render_want)));
        }
        Ok(trap)
    };
    let alter = |(from, to): (&str, &str)| {
        assert_eq!(FIXTURE.matches(from).count(), 1, "{from}");
        FIXTURE.replace(from, to)
    };
    let (swapped, render_alt, fault_alt) = (alter(SWAP), alter(RENDER_ALT), alter(FAULT_ALT));
    for on in [true, false] {
        // the interpreter of this run agrees with the expected file
        assert_eq!(interpreted(FIXTURE, on), (render_want.clone(), error_want.clone()), "mono {on}");
        let trap = compare(FIXTURE, on).unwrap_or_else(|e| panic!("mono {on}: wasm and the interpreter disagree: {e}"));
        eprintln!(
            "mono {on}: wasm matches; rendered {:?}; run_fault raised {:?} and trapped: {}",
            text(&render_want),
            text(&error_want),
            trap.lines().filter(|l| l.contains("trap")).collect::<Vec<_>>().join(" / ")
        );
        // negative controls: each altered copy fails the comparison
        let swap_err = compare(&swapped, on).expect_err("a fixture with swapped effects passed");
        let render_err = compare(&render_alt, on).expect_err("a fixture with another render format passed");
        let fault_err = compare(&fault_alt, on).expect_err("a fixture with another raise message passed");
        assert!(render_err.starts_with("rendered "), "mono {on}: {render_err}");
        assert!(fault_err.starts_with("run_fault raised "), "mono {on}: {fault_err}");
        eprintln!("mono {on}: controls fail: {swap_err} | {render_err} | {fault_err}");
        // and the altered bytes are the module's: they equal the
        // interpreter's bytes of the same altered copy
        let (render_i, _) = interpreted(&render_alt, on);
        let (_, _, render) = runs(&render_alt, on);
        assert_eq!(render.texts, [Ok(render_i)], "mono {on}: altered render");
        let (_, fault_i) = interpreted(&fault_alt, on);
        let (_, fault, _) = runs(&fault_alt, on);
        assert_eq!(fault.raised, Raised::Str(fault_i), "mono {on}: altered raise");
    }
}

/// What one entry of a raise fixture gives: its notes in order, then how
/// it ended.
#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
struct Ran {
    notes: Vec<f64>,
    end: End,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Debug, Clone, PartialEq)]
enum End {
    Value(f64),
    Text(Vec<u8>),
    /// An uncaught raise and its message.
    Raise(Vec<u8>),
    /// A fault that is not a raise (here a division by zero).
    Fault,
}

/// The interpreter's run of `entry`, with notes kept in a list.
#[cfg(not(target_arch = "wasm32"))]
fn interpreted_entry(src: &str, entry: &str, on: bool) -> Ran {
    compile::with_mono_mode(on, || {
        let full = format!("{src}\nlet notes: [float] = []\nfn note(x: float) {{ notes.push(x) }}\nlet out = {entry}\n");
        let mut vm = Vm::compile(&full, lina::library::std).expect("compile");
        let run = vm.run();
        let notes = match vm.resolve_name("notes") {
            Some(vm::Captured::Array(xs)) => xs
                .into_iter()
                .map(|x| match x {
                    vm::Captured::Float(f) => f,
                    other => panic!("a note: {other:?}"),
                })
                .collect(),
            other => panic!("notes: {other:?}"),
        };
        let end = match run {
            Err(e) => {
                let e = e.to_string();
                match e.split_once("raised error: ") {
                    Some((_, m)) => End::Raise(m.lines().next().unwrap_or("").as_bytes().to_vec()),
                    None => End::Fault,
                }
            }
            Ok(_) => match vm.resolve_name("out") {
                Some(vm::Captured::Float(f)) => End::Value(f),
                Some(vm::Captured::Str(s)) => End::Text(s.into_bytes()),
                other => panic!("{entry}: {other:?}"),
            },
        };
        Ran { notes, end }
    })
}

/// The wasm run of `entry`, read as a [`Ran`]: an `Err` names what a
/// wasm run shows that a `Ran` cannot (a trap with no record, a raise
/// left in the record after a normal end, a catcher count left over).
#[cfg(not(target_arch = "wasm32"))]
fn wasm_entry(src: &str, entry: &str, on: bool, text: bool) -> Result<Ran, String> {
    let words = if text { Words::Text(1) } else { Words::Scalar };
    let r = compile::with_mono_mode(on, || {
        run_wasm_on(&format!("{src}\nfn note(x: float) {{ echo(x) }}\n{entry}\n"), Host { inline_math: true, words, typed: false })
    });
    if !r.skipped.is_empty() {
        return Err(format!("not all wasm: {:?}", r.trap));
    }
    let mut notes = r.echoes.clone();
    let end = match (&r.trap, &r.raised) {
        (Some(_), Raised::Str(m)) => End::Raise(m.clone()),
        // the record holds the int; the interpreter's message is its digits
        (Some(_), Raised::Int(n)) => End::Raise(n.to_string().into_bytes()),
        (Some(_), Raised::Nothing) => End::Fault,
        (Some(t), other) => return Err(format!("trap {t} with record {other:?}")),
        (None, Raised::Nothing) if r.catching != 0 => return Err(format!("__catching is {}", r.catching)),
        (None, Raised::Nothing) if text => match r.texts.as_slice() {
            [Ok(b)] => End::Text(b.clone()),
            other => return Err(format!("texts {other:?}")),
        },
        (None, Raised::Nothing) => End::Value(notes.pop().ok_or("no result echo")?),
        (None, other) => return Err(format!("a normal end left the record {other:?}")),
    };
    Ok(Ran { notes, end })
}

/// A raise in `inner` passes through `mid` (`?`) to the nearest catch in
/// `outer`, in wasm as in the interpreter, in both `with_mono` modes
/// (`jit-test/fixtures/lanes/raise_through.lina`). Each entry compares the
/// notes before and after the catch, the handler's count, the result, the
/// message bytes and how the run ended:
///
/// - a caught raise, then a successful call that sees no stale raise;
/// - `run_uncaught()!`: the raise passes through `run_uncaught` and the
///   unwrap traps with the message in the raise record;
/// - a dropped raise: the run goes on, as the VM drops it;
/// - the message, caught and formatted in wasm;
/// - a division by zero after a caught raise: a trap with an empty record;
/// - a raise kept in a local and not returned: dropped with the local, so
///   the caller's catch does not fire; returned from the local or from a
///   join of two calls, it does;
/// - a division by zero after a kept raise: a trap with an empty record;
/// - a catch inside a body that passes the next raise to an outer catch;
/// - an int raise passed on by `?`: the record keeps its class;
/// - a division by zero inside a caught call: a trap, not a catch.
///
/// Six changed copies must fail against the original's interpreter run
/// and pass against their own: another message, a `mid` that swallows the
/// raise, another note in the catch, a `stash` that returns the raise it
/// kept, another note in the inner catch and another int.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_raise_passes_through_a_body_to_the_nearest_catch() {
    const SRC: &str = include_str!("../../jit-test/fixtures/lanes/raise_through.lina");
    const ENTRIES: [(&str, bool); 10] = [
        ("run_caught()", false),
        ("run_uncaught()!", false),
        ("run_dropped()", false),
        ("message()", true),
        ("run_trap()", false),
        ("run_stored()", false),
        ("run_stored_trap()", false),
        ("run_nested()", false),
        ("run_code()!", false),
        ("run_deep_trap()", false),
    ];
    let variants: [(&str, &str, &str); 6] = [
        ("message", "raise \"big\"", "raise \"bog\""),
        ("swallow", "let y = inner(x)?;", "let y = inner(x) catch |e| { 0.0 };"),
        ("catch note", "note(-1.0); -1.0", "note(-2.0); -1.0"),
        // stash returns the raise it kept: run_stored's first catch fires
        (
            "stored",
            "        return y\n    }\n    5.0",
            "        return y\n    }\n    y",
        ),
        ("nested", "note(-3.0); 10.0", "note(-3.5); 10.0"),
        ("code", "raise 7", "raise 8"),
    ];
    let expect = |src: &str, on: bool| -> Vec<Ran> { ENTRIES.iter().map(|(e, _)| interpreted_entry(src, e, on)).collect() };
    let agree = |src: &str, want: &[Ran], on: bool| -> Result<(), String> {
        for ((entry, text), want) in ENTRIES.iter().zip(want) {
            let got = wasm_entry(src, entry, on, *text).map_err(|e| format!("{entry}: {e}"))?;
            if &got != want {
                return Err(format!("{entry}: wasm {got:?}, interpreter {want:?}"));
            }
        }
        Ok(())
    };
    for on in [true, false] {
        let want = expect(SRC, on);
        assert_eq!(want, expect(SRC, !on), "the interpreter differs between modes");
        // what the interpreter does, as the fixture means it
        assert!(matches!(want[0].end, End::Value(v) if v == 2.5), "{:?}", want[0]);
        assert_eq!(want[1].end, End::Raise(b"big".to_vec()));
        assert_eq!(want[2].end, End::Value(7.0));
        assert_eq!(want[3].end, End::Text(b"big".to_vec()));
        assert_eq!(want[4].end, End::Fault);
        assert_eq!(want[5].end, End::Value(-6.5), "{:?}", want[5]);
        assert_eq!(want[6].end, End::Fault);
        assert_eq!(want[7].end, End::Value(7.0), "{:?}", want[7]);
        assert_eq!(want[8].end, End::Raise(b"7".to_vec()));
        assert_eq!(want[9].end, End::Fault);
        agree(SRC, &want, on).unwrap_or_else(|e| panic!("mono {on}: {e}"));
        // a changed copy runs its fns in turn on one VM and one instance
        // (`one_instance_runs_the_raise_entries_in_turn` checks that this
        // ends as fresh runs do)
        let names: Vec<&str> = ENTRIES
            .iter()
            .map(|(e, _)| e.split('(').next().unwrap())
            .collect();
        for (name, from, to) in variants {
            assert_eq!(SRC.matches(from).count(), 1, "{from}");
            let changed = SRC.replace(from, to);
            let (own, got) = compile::with_mono_mode(on, || {
                (vm_runs(&changed, &names), wasm_runs(&changed, &names))
            });
            let got = got.unwrap_or_else(|e| panic!("mono {on}, {name}: {e}"));
            assert_eq!(got, own, "mono {on}, {name}: wasm and the interpreter");
            let diff = names
                .iter()
                .zip(got.iter().zip(&want))
                .find(|(_, (g, w))| g != w);
            let Some((entry, (g, w))) = diff else {
                panic!("mono {on}: control {name} passes")
            };
            eprintln!("mono {on}: control {name} fails: {entry}: wasm {g:?}, original {w:?}");
        }
    }
}

/// How a call of one fn ended on a reused VM or wasm instance, and the
/// notes it made.
#[cfg(not(target_arch = "wasm32"))]
fn end_of_raised(c: &vm::Captured) -> End {
    match c {
        vm::Captured::Str(s) => End::Raise(s.clone().into_bytes()),
        vm::Captured::Int(n) => End::Raise(n.to_string().into_bytes()),
        other => panic!("a raised {other:?}"),
    }
}

/// One VM runs `src`'s fns `names` in turn (`Vm::call_fn_result`), with
/// notes kept in a list: each call's notes and how it ended.
#[cfg(not(target_arch = "wasm32"))]
fn vm_runs(src: &str, names: &[&str]) -> Vec<Ran> {
    let full = format!("{src}\nlet notes: [float] = []\nfn note(x: float) {{ notes.push(x) }}\n");
    let mut vm = Vm::compile(&full, lina::library::std).expect("compile");
    vm.run().expect("run");
    let mut seen = 0;
    let mut out = Vec::new();
    for name in names {
        let r = vm.call_fn_result(name);
        let notes: Vec<f64> = match vm.resolve_name("notes") {
            Some(vm::Captured::Array(xs)) => xs
                .into_iter()
                .map(|x| match x {
                    vm::Captured::Float(f) => f,
                    other => panic!("a note: {other:?}"),
                })
                .collect(),
            other => panic!("notes: {other:?}"),
        };
        let mine = notes[seen..].to_vec();
        seen = notes.len();
        let end = match r {
            Err(e) => match e.to_string().split_once("raised error: ") {
                Some((_, m)) => End::Raise(m.lines().next().unwrap_or("").as_bytes().to_vec()),
                None => End::Fault,
            },
            Ok(vm::Captured::Raised(c)) => end_of_raised(&c),
            Ok(vm::Captured::Float(f)) => End::Value(f),
            Ok(vm::Captured::Str(s)) => End::Text(s.into_bytes()),
            Ok(other) => panic!("{name}: {other:?}"),
        };
        out.push(Ran { notes: mine, end });
    }
    out
}

/// How a call of an export ended: a raise, a fault, or its value.
#[cfg(not(target_arch = "wasm32"))]
fn export_end(r: &WasmRun) -> Result<End, String> {
    Ok(match (&r.trap, &r.raised, &r.result) {
        (Some(_), Raised::Str(m), _) => End::Raise(m.clone()),
        (Some(_), Raised::Int(n), _) => End::Raise(n.to_string().into_bytes()),
        (Some(_), Raised::Nothing, _) => End::Fault,
        (None, Raised::Nothing, Some(Ret::Float(f))) => End::Value(*f),
        (None, Raised::Nothing, Some(Ret::Word(_, Ok(b)))) => End::Text(b.clone()),
        other => return Err(format!("{other:?}")),
    })
}

/// One wasm instance runs `src`'s fns `names` in turn, as exports.
#[cfg(not(target_arch = "wasm32"))]
fn wasm_runs(src: &str, names: &[&str]) -> Result<Vec<Ran>, String> {
    let host = Host {
        inline_math: true,
        words: Words::Scalar,
        typed: false,
    };
    let mut l = load(&format!("{src}\nfn note(x: float) {{ echo(x) }}\n"), host)
        .map_err(|r| format!("{:?}", r.trap))?;
    names
        .iter()
        .map(|name| {
            let r = call_export(&mut l, name, Words::Scalar);
            let end = export_end(&r).map_err(|e| format!("{name}: {e}"))?;
            Ok(Ran {
                notes: r.echoes,
                end,
            })
        })
        .collect()
}

/// One VM and one wasm instance each run the fixture's fns in turn, in
/// both `with_mono` modes. Each call must end as a fresh interpreter run
/// of the same fn ends, with the same notes. The sequence puts an
/// uncaught raise, a fault inside a caught call (it leaves `__catching`
/// at 1 in wasm) and a kept raise before successful calls and another
/// uncaught raise. A wasm export starts with no catcher and a clear
/// record, so the stale count does not turn the next raise into a
/// normal return. The test also sets the record and `__catching` to
/// junk before one call: that call must end clean, and the export puts
/// `__catching` back as it found it.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn one_instance_runs_the_raise_entries_in_turn() {
    const SRC: &str = include_str!("../../jit-test/fixtures/lanes/raise_through.lina");
    const SEQ: [(&str, &str); 9] = [
        ("run_uncaught", "run_uncaught()!"),
        ("run_caught", "run_caught()"),
        ("run_deep_trap", "run_deep_trap()"),
        ("run_uncaught", "run_uncaught()!"),
        ("run_stored", "run_stored()"),
        ("run_code", "run_code()!"),
        ("message", "message()"),
        ("run_nested", "run_nested()"),
        ("run_caught", "run_caught()"),
    ];
    for on in [true, false] {
        compile::with_mono_mode(on, || {
            let fresh: Vec<Ran> = SEQ
                .iter()
                .map(|(_, e)| interpreted_entry(SRC, e, on))
                .collect();
            let names: Vec<&str> = SEQ.iter().map(|(n, _)| *n).collect();
            for ((name, got), want) in names.iter().zip(vm_runs(SRC, &names)).zip(&fresh) {
                assert_eq!(&got, want, "mono {on}: the reused VM, {name}");
            }
            // wasm: one instance, each fn's export called in turn
            let host = Host {
                inline_math: true,
                words: Words::Scalar,
                typed: false,
            };
            let mut l = load(&format!("{SRC}\nfn note(x: float) {{ echo(x) }}\n"), host)
                .unwrap_or_else(|r| panic!("mono {on}: {:?}", r.trap));
            for (i, ((name, _), want)) in SEQ.iter().zip(&fresh).enumerate() {
                if i == 1 {
                    // junk from a host or an earlier trap must not leak in
                    let (store, inst) = (&mut l.store, l.inst);
                    let set = |store: &mut wasmtime::Store<()>, g: &str, v: wasmtime::Val| {
                        inst.get_global(&mut *store, g)
                            .expect(g)
                            .set(&mut *store, v)
                            .expect(g)
                    };
                    set(store, "__catching", wasmtime::Val::I32(5));
                    set(
                        store,
                        "__raised_k",
                        wasmtime::Val::I32(lina_wasmgen::RAISED_INT),
                    );
                    set(store, "__raised", wasmtime::Val::I64(99));
                }
                let prior = match l
                    .inst
                    .get_global(&mut l.store, "__catching")
                    .expect("__catching")
                    .get(&mut l.store)
                {
                    wasmtime::Val::I32(n) => n,
                    other => panic!("__catching {other:?}"),
                };
                let r = call_export(&mut l, name, Words::Scalar);
                let end = export_end(&r).unwrap_or_else(|e| panic!("mono {on}: {name}: {e}"));
                if r.trap.is_none() {
                    // the export puts back what a caller had, for a host
                    // that calls in from an import
                    assert_eq!(r.catching, prior, "mono {on}: {name}");
                }
                if *name == "run_deep_trap" {
                    // the fault came inside a caught call
                    assert_eq!(r.catching, 1, "mono {on}: {name}");
                }
                assert_eq!(
                    &Ran {
                        notes: r.echoes,
                        end
                    },
                    want,
                    "mono {on}: the reused instance, {name}"
                );
            }
        });
    }
}

/// A raise from a call whose callee the emit does not know, in wasm as
/// in the interpreter, in both `with_mono` modes
/// (`jit-test/fixtures/lanes/raise_indirect.lina`). The callee is a
/// closure read from a list, or a pact method on a type param, which is
/// pact dispatch when `with_mono` is off. Each entry compares the notes in
/// order and how the run ended:
///
/// - a kept raise, a call and a note after it, then a late catch;
/// - kept raises that nothing checks: dropped with the local;
/// - a kept value returned with no raise, then with a raise that the
///   caller catches;
/// - a returned raise that nothing catches: the unwrap traps with the
///   message in the raise record;
/// - a division by zero after a kept raise: a fault, not the raise;
/// - the float and int results of indirect calls, formatted: each call
///   reads the word its trampoline returns at the class of the call's
///   solved type (whole floats here: `__f64_str` cuts other floats at six
///   decimals, a todo row);
/// - kept raises formatted: `<raised "half">` and `<raised 9>`;
/// - str payloads that the VM's quoted render escapes (a quote, a
///   backslash, `\t \n \r \0`, control chars, C1, no-break space, soft
///   hyphen, a combining mark) or prints as they are (é, 日本, 😀), from
///   closures and from a body call (`__quote_str`);
/// - a non-ASCII payload that nothing catches.
///
/// One VM and one instance also run the fns in turn. Eight changed copies
/// must each change an entry, and wasm must agree with the interpreter on
/// each copy. Each mode and each copy reports on its own, so a failure in
/// one does not hide another.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_kept_raise_from_a_closure_or_pact_call_matches_the_vm() {
    const SRC: &str = include_str!("../../jit-test/fixtures/lanes/raise_indirect.lina");
    const ENTRIES: [(&str, bool); 9] = [
        ("late_catch()", false),
        ("dropped()", false),
        ("returned()", false),
        ("uncaught()!", false),
        ("later_trap()", false),
        ("shown()", true),
        ("shown_raise()", true),
        ("escaped()", true),
        ("uncaught_wide()!", false),
    ];
    const ESCAPED: &str = "<raised \"say \\\"hi\\\" \\\\ now\">|<raised \"tab\\there\\nnew\\rret\\0nul\">|\
<raised \"bell\\u{7}del\\u{7f}c1\\u{85}nb\\u{a0}shy\\u{ad}e\\u{301}\">|<raised \"é ü ß 日本 😀\">|\
<raised \"say \\\"hi\\\" \\\\ now\">";
    let variants: [(&str, &str, &str); 8] = [
        ("message", "raise \"half\"", "raise \"halt\""),
        ("late note", "note(-1.0); s - 1.0", "note(-1.5); s - 1.0"),
        ("checked drop", "if n > 5.0 {", "if n > 1.0 {"),
        ("pass", "    note(6.0);\n    r\n", "    note(6.0);\n    r catch |e| { 0.5 }\n"),
        ("code", "raise 9", "raise 8"),
        ("format", "n * 3", "n * 3 + 1"),
        ("divisor", "let z = [0][0];", "let z = [2][0];"),
        ("escaped payload", "raise \"say \\\"hi\\\" \\\\ now\"", "raise \"say \\\"ho\\\" \\\\ now\""),
    ];
    let names: Vec<&str> = ENTRIES.iter().map(|(e, _)| e.split('(').next().unwrap()).collect();
    let mut bad: Vec<String> = Vec::new();
    let mut check = |ok: bool, what: String| {
        if !ok {
            bad.push(what);
        }
    };
    for on in [true, false] {
        let want: Vec<Ran> = ENTRIES.iter().map(|(e, _)| interpreted_entry(SRC, e, on)).collect();
        // what the interpreter does, as the fixture means it
        let notes = |i: usize| want[i].notes.clone();
        let pins: [(usize, Vec<f64>, End); 9] = [
            (0, vec![33.0, 1.0, 41.5, 3.0, -1.0, 13.0, 2.0, -2.0, 21.0, 2.0], End::Value(2.0)),
            (1, notes(1), End::Value(6.0)),
            (2, notes(2), End::Value(-11.25)),
            (3, notes(3), End::Raise(b"big".to_vec())),
            (4, notes(4), End::Fault),
            (5, vec![42.0, 28.0, 50.0, 22.0, 10.5], End::Text(b"4.0|-1.0|0|3.0|1.0".to_vec())),
            (6, notes(6), End::Text(b"<raised \"half\">|<raised 9>".to_vec())),
            (7, vec![62.0, 63.0], End::Text(ESCAPED.as_bytes().to_vec())),
            (8, vec![9.0], End::Raise("é ü ß 日本 😀".as_bytes().to_vec())),
        ];
        for (i, n, end) in pins {
            check(want[i].notes == n && want[i].end == end, format!("mono {on}: the VM's {}: {:?}", names[i], want[i]));
        }
        for ((entry, text), w) in ENTRIES.iter().zip(&want) {
            match wasm_entry(SRC, entry, on, *text) {
                Ok(got) => check(&got == w, format!("mono {on}: {entry}: wasm {got:?}, VM {w:?}")),
                Err(e) => check(false, format!("mono {on}: {entry}: {e}")),
            }
        }
        // one VM and one instance, the fns in turn
        let (vm_seq, wasm_seq) = compile::with_mono_mode(on, || (vm_runs(SRC, &names), wasm_runs(SRC, &names)));
        check(vm_seq == want, format!("mono {on}: the reused VM: {vm_seq:?}"));
        match wasm_seq {
            Ok(w) => check(w == want, format!("mono {on}: the reused instance: {w:?}")),
            Err(e) => check(false, format!("mono {on}: the reused instance: {e}")),
        }
        for (name, from, to) in variants {
            assert_eq!(SRC.matches(from).count(), 1, "{from}");
            let changed = SRC.replace(from, to);
            let (own, got) = compile::with_mono_mode(on, || (vm_runs(&changed, &names), wasm_runs(&changed, &names)));
            let got = match got {
                Ok(g) => g,
                Err(e) => {
                    check(false, format!("mono {on}, {name}: {e}"));
                    continue;
                }
            };
            check(got == own, format!("mono {on}, {name}: wasm {got:?}, the interpreter {own:?}"));
            match names.iter().zip(got.iter().zip(&want)).find(|(_, (g, w))| g != w) {
                Some((entry, (g, w))) => {
                    eprintln!("mono {on}: control {name} fails: {entry}: wasm {g:?}, original {w:?}")
                }
                None => check(false, format!("mono {on}: control {name} passes")),
            }
        }
    }
    assert!(bad.is_empty(), "{bad:#?}");
}

/// An f-string prints a kept raise as the interpreter does, and where wasm
/// cannot keep a raise it says so. A raise from a body that raises,
/// formatted, prints `<raised "big">`. Passed to a `float!` param it is
/// refused, unless the optimizer specializes the callee so the check runs
/// in place; either way wasm gives no wrong value. A raise from a closure
/// call (here read from a list) formats as well, and the float the call
/// returns prints by the call's type. A str payload that the VM escapes
/// (`a"b`) prints with the VM's escape.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn a_kept_raise_formats_or_refuses_where_wasm_cannot_keep_it() {
    let fns = "fn inner(x: float) -> float! {\n    if x > 1.0 {\n        raise \"big\"\n    }\n    x * 2.0\n}\n\
               fn take(v: float!, n: int) -> float {\n    if n > 0 {\n        return take(v, n - 1)\n    }\n    v catch |e| { 7.0 }\n}\n";
    let host = Host {
        inline_math: true,
        words: Words::Scalar,
        typed: false,
    };
    let refused = |r: &WasmRun| {
        r.trap
            .as_deref()
            .is_some_and(|t| t.contains("not emitted") && t.contains("where wasm cannot keep it"))
    };
    for on in [true, false] {
        let show = "fn show(x: float) -> str {\n    let r = inner(x);\n    f\"{r}\"\n}\n";
        for (x, want) in [("3.0", "<raised \"big\">"), ("0.5", "1.0")] {
            let src = format!("{fns}{show}show({x})\n");
            let r = compile::with_mono_mode(on, || run_wasm_reading(&src, true, Words::Text(1)));
            assert!(r.trap.is_none() && r.skipped.is_empty(), "mono {on}: format {x}: {:?}", r.trap);
            assert_eq!(r.texts, [Ok(want.as_bytes().to_vec())], "mono {on}: format {x}");
            let vm = compile::with_mono_mode(on, || {
                let mut vm = Vm::compile(&format!("{fns}{show}let out = show({x})\n"), lina::library::std).expect("compile");
                vm.run().expect("run");
                vm.resolve_name("out")
            });
            assert_eq!(vm, Some(vm::Captured::Str(want.to_string())), "mono {on}: the VM, {x}");
        }
        // the optimizer can specialize `take` on the constant and check the
        // raise in place; then wasm must give the interpreter's 7.0
        let hand = "fn hand(x: float) -> float {\n    take(inner(x), 2)\n}\nhand(3.0)\n";
        let r = compile::with_mono_mode(on, || run_wasm_on(&format!("{fns}{hand}"), host));
        assert!(
            refused(&r) || (r.trap.is_none() && r.echoes == [7.0]),
            "mono {on}: argument: {:?} {:?}",
            r.trap,
            r.echoes
        );
        eprintln!(
            "mono {on}: argument: {}",
            if refused(&r) { "refused" } else { "checked in place, 7.0" }
        );
        // a closure read from a list: the emit does not know the callee. The
        // interpreter gives 3.0 ("1.0") and 14.0 (`<raised "big">`).
        let closure = "fn sized(f: (float) -> float!, x: float) -> float {\n    let r = f(x);\n    f\"{r}\".len().to_float()\n}\n\
                       let fs = [inner]\nsized(fs[0], 0.5)\nsized(fs[0], 3.0)\n";
        let r = compile::with_mono_mode(on, || run_wasm_on(&format!("{fns}{closure}"), host));
        assert!(r.trap.is_none(), "mono {on}: closure: {:?}", r.trap);
        assert_eq!(r.echoes[r.echoes.len() - 2..], [3.0, 14.0], "mono {on}: closure");
        assert_eq!(r.raised, Raised::Nothing, "mono {on}: closure");
        // a payload the VM quotes with an escape prints as the VM prints it
        let esc = "fn odd(x: float) -> float! {\n    if x > 1.0 {\n        raise \"a\\\"b\"\n    }\n    x\n}\n\
                   fn told(x: float) -> str {\n    let r = [odd][0](x);\n    f\"{r}\"\n}\n";
        let r = compile::with_mono_mode(on, || run_wasm_reading(&format!("{esc}told(3.0)\n"), true, Words::Text(1)));
        assert!(r.trap.is_none(), "mono {on}: escape: {:?}", r.trap);
        assert_eq!(r.texts, [Ok(b"<raised \"a\\\"b\">".to_vec())], "mono {on}: escape");
        let vm = compile::with_mono_mode(on, || {
            let mut vm = Vm::compile(&format!("{esc}let out = told(3.0)\n"), lina::library::std).expect("compile");
            vm.run().expect("run");
            vm.resolve_name("out")
        });
        assert_eq!(vm, Some(vm::Captured::Str("<raised \"a\\\"b\">".to_string())), "mono {on}: the VM, escape");
    }
}

/// A native that stays an import returns what its import returns. With
/// the declared result class (`MathNatives::declare` from the return
/// type), an f-string prints its int or float as the interpreter does,
/// zero included. This host runs `int::abs` and `float::ceil` for real.
/// Without the classes the result is a word: 0 prints as `null` and a
/// float as the digits of its bits. Both `with_mono` modes.
#[cfg(not(target_arch = "wasm32"))]
#[test]
fn an_imported_number_formats_by_its_declared_class() {
    let fns = "fn show_i(x: int) -> str { f\"{x.abs()}\" }\nfn show_f(x: float) -> str { f\"{x.ceil()}\" }\n";
    // ceil gives whole floats, which wasm prints as the VM does
    let calls = ["show_i(-3)", "show_i(0)", "show_f(2.5)", "show_f(0.0)", "show_f(-2.5)", "show_f(-0.5)"];
    let src = format!("{fns}{}\n", calls.join("\n"));
    let bound: String = calls.iter().enumerate().map(|(i, c)| format!("let v{i} = {c};\n")).collect();
    for on in [true, false] {
        compile::with_mono_mode(on, || formats_as_the_vm(fns, &calls, &src, &bound, on));
    }
}

#[cfg(not(target_arch = "wasm32"))]
fn formats_as_the_vm(fns: &str, calls: &[&str], src: &str, bound: &str, on: bool) {
    let mut vm = Vm::compile(&format!("{fns}{bound}"), lina::library::std).expect("compile");
    vm.run().expect("run");
    let interpreted: Vec<Result<Vec<u8>, String>> = (0..calls.len())
        .map(|i| match vm.resolve_name(&format!("v{i}")) {
            Some(vm::Captured::Str(s)) => Ok(s.into_bytes()),
            other => panic!("v{i}: {other:?}"),
        })
        .collect();
    let host = |typed| Host { inline_math: true, words: Words::Text(calls.len()), typed };
    let typed = run_wasm_on(src, host(true));
    assert_eq!(typed.trap, None, "mono {on}");
    assert_eq!(typed.texts, interpreted, "mono {on}");
    // the control: without classes, the formatter guesses
    let guessed = run_wasm_on(src, host(false));
    fn text(t: &[Result<Vec<u8>, String>]) -> Vec<Result<String, String>> {
        t.iter().map(|x| x.clone().map(|b| String::from_utf8_lossy(&b).into_owned())).collect()
    }
    assert_ne!(guessed.texts, interpreted, "mono {on}: {:?}", text(&guessed.texts));
    eprintln!("mono {on}: typed {:?}; guessed {:?}, trap {:?}", text(&typed.texts), text(&guessed.texts), guessed.trap);
}
