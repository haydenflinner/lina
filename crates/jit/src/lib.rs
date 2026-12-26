//! mimas-jit — Cranelift JIT tier for mimas bytecode bodies.
//!
//! The second Futamura projection on the interpreter, next to bcgen: where
//! bcgen emits *Rust source* that must be recompiled ahead-of-time, this crate
//! emits machine code in-process via Cranelift. Each chunk of a [`Program`]
//! becomes one native function at the [`BodyFn`] ABI — the same
//! `extern "C"` signature the bcgen `body_N_abi` trampolines use — so
//! `Vm::install_bc` accepts JIT bodies interchangeably:
//!
//! ```ignore
//! let (program, sources) = Vm::compile_parts(files, std_install)?;
//! let jit = lina_jit::compile(&program)?;          // native code for every chunk
//! vm.load_prebuilt(program, sources, std_install);
//! vm.install_bc(jit.bodies());
//! vm.run()
//! ```
//!
//! Semantics are single-sourced like bcgen's: per-op bookkeeping replicates
//! `run_dispatch` (pause/fuel/`ops_left` in the same order), scalar registers
//! shadow into SSA values with `ok` flags and deferred writeback flushed at
//! every observable boundary, and anything the emitter doesn't specialize runs
//! the interpreter's own `step_one` through the `vm::bc::jit` shim table — so
//! coverage is always total.

mod cache;
mod emit;
mod passtime;
pub use cache::{CacheStats, clear as cache_clear, stats as cache_stats};

#[cfg(all(feature = "async-compile", not(target_arch = "wasm32")))]
mod async_compile;
#[cfg(all(feature = "async-compile", not(target_arch = "wasm32")))]
pub use async_compile::{CompileGate, CompileThread};

use compile::Program;
use cranelift_codegen::{
    ir::{AbiParam, types},
    settings::Configurable,
};
use cranelift_jit::{JITBuilder, JITModule};
use cranelift_module::{FuncId, Linkage, Module, default_libcall_names};
use std::{
    collections::HashMap,
    sync::{Arc, LazyLock, Mutex},
};
use vm::bc::{BodyFn, BodyId, jit};

/// One compiled program: owns the JIT module (and therefore the code memory)
/// plus the install table for `Vm::install_bc`.
pub struct Jit {
    _module: JITModule,
    bodies: Vec<Option<BodyFn>>,
}

impl Jit {
    /// The `install_bc` table — one `BodyFn` per `BodyId` (`None` for
    /// generator chunks, which remain interpreted).
    pub fn bodies(&self) -> Vec<Option<BodyFn>> {
        self.bodies.clone()
    }
}

/// JIT compile failure — module/layout errors from Cranelift or a malformed
/// program. `Error` is deliberately flat; compilation is all-or-nothing so a
/// failed `compile` leaves the interpreter-only path as the fallback.
#[derive(Debug)]
pub struct Error(pub String);

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for Error {}

impl From<cranelift_module::ModuleError> for Error {
    fn from(e: cranelift_module::ModuleError) -> Self {
        Error(e.to_string())
    }
}

/// C ABI parameter type for a helper signature: everything is pointer-sized
/// except `u8`/`u32` scalars and `Ctx`. `Ctx` is *two* consecutive i64
/// params: the Rust helper takes `mc: *const Mutation, st: *const State` as
/// two pointer params, never the `Ctx` struct by value (see the
/// `vm::bc::jit` module docs for the x86_64 System V reason).
#[derive(Clone, Copy)]
pub(crate) enum Pt {
    /// pointer / `usize` / `u64` / `i64`
    P,
    I8,
    I32,
    F64,
    /// The two `Ctx` words, `mc` then `st` — two pointer params on the Rust
    /// side.
    Ctx,
}

/// Helper return type.
#[derive(Clone, Copy)]
pub(crate) enum Hr {
    Void,
    /// `u8` status.
    U8,
    /// pointer / `usize`.
    P,
    /// A full `u64` result word (pointer-independent even where `usize` is narrower).
    U64,
}

/// One row of the `vm::bc::jit` ABI contract: symbol name (as bound through
/// `JITBuilder::symbol`), the Rust fn's address, and its C-ABI signature.
pub(crate) struct Spec {
    pub name: &'static str,
    pub addr: usize,
    pub params: &'static [Pt],
    pub ret: Hr,
}

// Safe: fn items coerce to thin code pointers.
macro_rules! spec {
    ($name:literal, $f:expr, [$($p:ident),*], $r:ident) => {
        Spec {
            name: $name,
            addr: $f as *const u8 as usize,
            params: &[$(Pt::$p),*],
            ret: Hr::$r,
        }
    };
}

/// The helper table — [`H`] indexes this. Names are arbitrary (binding is by
/// address); the `mj_*` prefix keeps them recognizable in profiles. Function
/// addresses aren't const-evaluable, so this is lazily initialized.
pub(crate) static SPECS: LazyLock<Vec<Spec>> = LazyLock::new(|| {
    vec![
        spec!("mj_paused_ptr", jit::paused_ptr, [Ctx], P),
        spec!("mj_ops_left_ptr", jit::ops_left_ptr, [P], P),
        spec!("mj_ip_ptr", jit::ip_ptr, [P], P),
        spec!("mj_frame_base", jit::frame_base, [P], P),
        spec!("mj_frame_nregs", jit::frame_nregs, [P, P], P),
        spec!("mj_regs_ptr", jit::regs_ptr, [P], P),
        spec!("mj_frames_len", jit::frames_len, [P], P),
        spec!("mj_ri", jit::ri, [P, P, P], U8),
        spec!("mj_rf", jit::rf, [P, P, P], U8),
        spec!("mj_rb", jit::rb, [P, P, P], U8),
        spec!("mj_is_bool", jit::is_bool, [P, P, I8], U8),
        spec!("mj_wr_i", jit::wr_i, [P, P, P], Void),
        spec!("mj_wr_f", jit::wr_f, [P, P, F64], Void),
        spec!("mj_wr_b", jit::wr_b, [P, P, I8], Void),
        spec!("mj_wr_null", jit::wr_null, [P, P], Void),
        spec!("mj_wr_fn", jit::wr_fn, [P, P, I32], Void),
        spec!("mj_wr_v", jit::wr_v, [P, P, P], Void),
        spec!("mj_mv", jit::mv, [P, P, P], Void),
        spec!("mj_rval", jit::rval, [P, P], P),
        spec!("mj_out_next", jit::out_next, [P], Void),
        spec!("mj_out_err", jit::out_err, [P, I8], Void),
        spec!("mj_out_return", jit::out_return, [P, P], U64),
        spec!("mj_out_call", jit::out_call, [P, P, P, P, P, P], Void),
        spec!(
            "mj_out_call_direct",
            jit::out_call_direct,
            [P, P, I32, P, P, P],
            Void
        ),
        spec!("mj_step_at", jit::step_at, [P, P, P, P, Ctx, P, P], U8),
        spec!("mj_len", jit::len, [P, P, P, P], U8),
        spec!("mj_is_raised", jit::is_raised, [P, P, P], Void),
        spec!("mj_unwrap_raised", jit::unwrap_raised, [P, P, P], Void),
        spec!("mj_unwrap", jit::unwrap, [P, P, P, Ctx, P], U8),
        spec!("mj_unwrap_unit", jit::unwrap_unit, [P, P, P, Ctx, P], U8),
        spec!("mj_raise", jit::raise, [P, P, Ctx, P], Void),
        spec!("mj_bin", jit::bin, [P, P, P, I8, P, Ctx, P], U8),
        spec!("mj_unary", jit::unary, [P, P, I8, P, Ctx, P], U8),
        spec!("mj_get_index", jit::get_index, [P, P, P, P, I8, Ctx, P], U8),
        spec!("mj_set_index", jit::set_index, [P, P, P, P, Ctx, P], U8),
        spec!("mj_get_field", jit::get_field, [P, P, P, P, I8, Ctx, P], U8),
        spec!("mj_set_field", jit::set_field, [P, P, P, P, Ctx, P], U8),
        spec!("mj_push", jit::push, [P, P, P, Ctx, P], U8),
        spec!("mj_insert", jit::insert, [P, P, I32, P, Ctx, P], Void),
        spec!("mj_contains", jit::contains_op, [P, P, P, P, I8, P], U8),
        spec!("mj_is_instance", jit::is_instance, [P, P, P, I32], Void),
        spec!("mj_new_array", jit::new_array, [P, P, Ctx], Void),
        spec!("mj_new_dict", jit::new_dict, [P, P, Ctx], Void),
        spec!(
            "mj_new_instance",
            jit::new_instance,
            [P, P, I32, P, P, Ctx],
            Void
        ),
        spec!(
            "mj_new_closure",
            jit::new_closure,
            [P, P, I32, P, P, Ctx],
            Void
        ),
        spec!(
            "mj_call_native",
            jit::call_native,
            [P, P, P, I32, P, P, P, Ctx, P],
            U8
        ),
        spec!(
            "mj_call_target",
            jit::call_target,
            [P, P, P, P, P, P, P],
            U8
        ),
        spec!(
            "mj_enter",
            jit::enter,
            [P, P, P, I32, P, P, P, P, P, P, P],
            U8
        ),
        spec!("mj_pop_return", jit::pop_return, [P, P, P], U8),
        spec!("mj_bin_str", jit::bin_str, [P, P, P, P, I8], U8),
        spec!(
            "mj_load_const_str",
            jit::load_const_str,
            [P, P, I32, Ctx, P],
            Void
        ),
        spec!(
            "mj_load_const_op",
            jit::load_const_op,
            [P, P, P, Ctx, P],
            Void
        ),
        spec!("mj_flush", jit::flush, [P, P, P], Void),
        spec!("mj_call_body", jit::call_body, [P, P, P, P, P, P], U64),
        spec!("mj_call_dyn", jit::call_dyn, [P, P, P, P, P, P, P], U64),
        spec!("mj_format", jit::format, [P, P, P, Ctx, P, P], U8),
        spec!("mj_enter_region", jit::enter_region, [Ctx], Void),
        spec!("mj_exit_region", jit::exit_region, [Ctx], Void),
        spec!(
            "mj_dict_get_str",
            jit::dict_get_str,
            [P, P, P, P],
            Void
        ),
        spec!(
            "mj_dict_set_str",
            jit::dict_set_str,
            [P, P, P, P, Ctx, P],
            U8
        ),
    ]
});

/// Helper function ids — indexes [`SPECS`]. (Not every table entry is used by
/// the emitter yet — the enum mirrors SPECS so the mapping stays 1:1.)
#[derive(Clone, Copy)]
#[allow(dead_code)]
#[repr(usize)]
pub(crate) enum H {
    PausedPtr = 0,
    OpsLeftPtr,
    IpPtr,
    FrameBase,
    FrameNregs,
    RegsPtr,
    FramesLen,
    Ri,
    Rf,
    Rb,
    IsBool,
    WrI,
    WrF,
    WrB,
    WrNull,
    WrFn,
    WrV,
    Mv,
    Rval,
    OutNext,
    OutErr,
    OutReturn,
    OutCall,
    OutCallDirect,
    StepAt,
    Len,
    IsRaised,
    UnwrapRaised,
    Unwrap,
    UnwrapUnit,
    Raise,
    Bin,
    Unary,
    GetIndex,
    SetIndex,
    GetField,
    SetField,
    Push,
    Insert,
    ContainsOp,
    IsInstance,
    NewArray,
    NewDict,
    NewInstance,
    NewClosure,
    CallNative,
    CallTarget,
    Enter,
    PopReturn,
    BinStr,
    LoadConstStr,
    LoadConstOp,
    Flush,
    CallBody,
    CallDyn,
    Format,
    EnterRegion,
    ExitRegion,
    DictGetStr,
    DictSetStr,
}

impl H {
    #[allow(dead_code)]
    pub(crate) fn spec(self) -> &'static Spec {
        &SPECS[self as usize]
    }
}

/// One cranelift module setup shared by the whole-program and tier
/// compilers: native ISA at `opt_level`, helper symbols bound, the `BodyFn`
/// signature and the helper imports declared. Cranelift reads `opt_level`
/// from the ISA's flags at compile time, so distinct knob settings build
/// distinct modules — which is exactly what a per-chunk compiler does
/// anyway.
fn module_with_helpers(
    opt_level: &str,
) -> Result<(JITModule, cranelift_codegen::ir::Signature, Vec<FuncId>), Error> {
    debug_assert_eq!(
        SPECS.len(),
        H::DictSetStr as usize + 1,
        "H/SPECS order drifted"
    );
    let mut flags = cranelift_codegen::settings::builder();
    flags
        .set("opt_level", opt_level)
        .map_err(|e| Error(format!("cranelift flag: {e}")))?;
    // The verifier is a compile-time diagnostic, not a semantics-bearing
    // pass. The JIT emitter's parity suite is the correctness gate; leaving
    // cranelift's default verifier on costs a fifth to a quarter of every
    // small-body compile in the tiering lane. It can be re-enabled when
    // changing the emitter.
    let verify = std::env::var("LINA_JIT_ENABLE_VERIFIER")
        .or_else(|_| std::env::var("MIMAS_JIT_ENABLE_VERIFIER"))
        .is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "false" | "off" | "no"));
    flags
        .set("enable_verifier", if verify { "true" } else { "false" })
        .map_err(|e| Error(format!("cranelift flag: {e}")))?;
    let isa = cranelift_native::builder()
        .map_err(|e| Error(format!("native isa: {e}")))?
        .finish(cranelift_codegen::settings::Flags::new(flags))
        .map_err(|e| Error(format!("isa finish: {e}")))?;
    let mut jb = JITBuilder::with_isa(isa, default_libcall_names());
    for s in SPECS.iter() {
        jb.symbol(s.name, s.addr as *const u8);
    }
    let mut module = JITModule::new(jb);

    // The BodyFn C ABI: one param, the `BodyEnv` bundle pointer — the body
    // loads the fields it uses at entry rather than pinning ten argument
    // registers (and re-marshaling them before every nested call). The
    // result is the single tagged `BODYRET_*` word; zero selects the memory
    // fallback in `env.out`.
    let mut body_sig = module.make_signature();
    body_sig.params.push(AbiParam::new(types::I64));
    body_sig.returns.push(AbiParam::new(types::I64));

    // Helper imports — named symbols resolved through JITBuilder.
    let helper_ids: Vec<FuncId> = SPECS
        .iter()
        .map(|s| {
            let mut sig = module.make_signature();
            for p in s.params {
                match p {
                    Pt::P => sig.params.push(AbiParam::new(types::I64)),
                    // Zero-extend narrow ints at the call site. rustc marks
                    // `u8` params `zeroext` (callers widen them to 32 bits
                    // on x86_64 and Apple arm64), and the helpers `match` or
                    // `transmute` them, so garbage high bits must not reach
                    // them.
                    Pt::I8 => sig.params.push(AbiParam::new(types::I8).uext()),
                    Pt::I32 => sig.params.push(AbiParam::new(types::I32).uext()),
                    Pt::F64 => sig.params.push(AbiParam::new(types::F64)),
                    Pt::Ctx => {
                        sig.params.push(AbiParam::new(types::I64));
                        sig.params.push(AbiParam::new(types::I64));
                    }
                }
            }
            match s.ret {
                Hr::Void => {}
                Hr::U8 => sig.returns.push(AbiParam::new(types::I8)),
                Hr::P => sig.returns.push(AbiParam::new(types::I64)),
                Hr::U64 => sig.returns.push(AbiParam::new(types::I64)),
            }
            module.declare_function(s.name, Linkage::Import, &sig)
        })
        .collect::<Result<_, _>>()?;
    Ok((module, body_sig, helper_ids))
}

/// Compile every chunk of `program` to native code. The returned [`Jit`] owns
/// the code memory — keep it alive for as long as the bodies are installed.
pub fn compile(program: &Program) -> Result<Jit, Error> {
    let (mut module, body_sig, helper_ids) = module_with_helpers("speed")?;

    // Body decls — anonymous (called by FuncId/pointer, never by name).
    // Generator chunks remain interpreted so they never enter a native body.
    let nbodies = program.chunks.len();
    let body_ids: Vec<Option<FuncId>> = (0..nbodies)
        .map(|i| {
            let chunk = &program.chunks[BodyId::from(i as u32)];
            if vm::is_generator_chunk(chunk) {
                Ok(None)
            } else {
                module.declare_anonymous_function(&body_sig).map(Some)
            }
        })
        .collect::<Result<_, _>>()?;

    // every compiled body is in this module, so every `CallDirect` target may
    // use the direct-call fast path
    let direct: HashMap<u32, FuncId> = body_ids
        .iter()
        .enumerate()
        .filter_map(|(i, id)| id.map(|id| (i as u32, id)))
        .collect();

    let mut fbc = cranelift_frontend::FunctionBuilderContext::new();
    let mut ctx = module.make_context();
    // Probed layouts (`Val` tag/payload, `ThreadState`/`Frame`/`Decoder`
    // fields, `Vec` header order) — emitted code reads/writes these inline.
    let lyt = jit::layout();
    for (body, id) in body_ids.iter().enumerate() {
        let Some(own_id) = id else {
            continue;
        };
        // emit_body defines the function itself (so it can map verifier
        // errors to the offending chunk's CLIF).
        emit::emit_body(
            &mut module,
            &program.chunks,
            &program.bytes,
            body,
            &body_sig,
            &helper_ids,
            *own_id,
            &direct,
            &lyt,
            &mut fbc,
            &mut ctx,
            false,
            None,
        )?;
    }
    module.finalize_definitions()?;

    let bodies = body_ids
        .iter()
        .map(|id| {
            let Some(id) = id else {
                return None;
            };
            let p = module.get_finalized_function(*id);
            debug_assert!(!p.is_null());
            // SAFETY: the emitted function implements exactly the extern "C"
            // BodyFn signature (`body_sig` above); the module outlives it via
            // `Jit`.
            Some(unsafe { std::mem::transmute::<*const u8, BodyFn>(p) })
        })
        .collect();
    Ok(Jit {
        _module: module,
        bodies,
    })
}

/// The tier-1 compiler for [`Vm::enable_tiering`](vm::Vm::enable_tiering) —
/// one cranelift module per hot chunk, compiled synchronously at a dispatch
/// batch boundary. Implements the [`vm::tier::Compiler`] seam; a
/// pliron-backed compiler would implement the same trait.
///
/// Per-CPU specialization as it stands: `cranelift-native` detects the host
/// ISA (and its feature flags) at every module build, so compiled code is
/// always host-exact — the honest first step. [`Compiler::cpu`] reports what
/// was detected; the [`vm::tier::Knobs`] vector is where a per-model profile
/// (scheduling rules, opt level by workload) plugs in next.
pub struct Compiler {
    /// Detected host CPU features, recorded once at construction — proof
    /// the detection is plumbed, and the key a per-model profile table
    /// would look knobs up by.
    cpu: CpuProfile,
}

/// What the host CPU answers to feature detection — recorded for the tier
/// report. Detection itself is std's, independent of cranelift's own.
#[derive(Clone, Debug, Default)]
pub struct CpuProfile {
    /// `cranelift_native` triple-ish ISA name plus the feature list std
    /// detection reported, e.g. `aarch64+neon,lse,crc`.
    pub desc: String,
    pub features: Vec<String>,
}

impl CpuProfile {
    /// Detect the host once. On aarch64 the interesting knobs are `lse`
    /// (atomics), `crc`, `dotprod`; on x86 the `sse`/`avx` ladder. Whatever
    /// the host lacks simply doesn't list — the point is the plumbing, not
    /// the length of the vector.
    pub fn detect() -> Self {
        let mut features = Vec::new();
        #[cfg(target_arch = "aarch64")]
        {
            for (name, probe) in [
                ("neon", std::arch::is_aarch64_feature_detected!("neon")),
                ("lse", std::arch::is_aarch64_feature_detected!("lse")),
                ("crc", std::arch::is_aarch64_feature_detected!("crc")),
                (
                    "dotprod",
                    std::arch::is_aarch64_feature_detected!("dotprod"),
                ),
                ("fp16", std::arch::is_aarch64_feature_detected!("fp16")),
            ] {
                if probe {
                    features.push(name.to_string());
                }
            }
        }
        #[cfg(target_arch = "x86_64")]
        {
            for (name, probe) in [
                ("sse4.2", std::arch::is_x86_feature_detected!("sse4.2")),
                ("avx", std::arch::is_x86_feature_detected!("avx")),
                ("avx2", std::arch::is_x86_feature_detected!("avx2")),
                ("fma", std::arch::is_x86_feature_detected!("fma")),
                ("bmi2", std::arch::is_x86_feature_detected!("bmi2")),
            ] {
                if probe {
                    features.push(name.to_string());
                }
            }
        }
        let desc = format!("{}+{}", std::env::consts::ARCH, features.join(","));
        CpuProfile { desc, features }
    }
}

impl Compiler {
    pub fn new() -> Self {
        Compiler {
            cpu: CpuProfile::detect(),
        }
    }

    /// The detected host CPU profile — see [`CpuProfile`].
    pub fn cpu(&self) -> &CpuProfile {
        &self.cpu
    }
}

impl Default for Compiler {
    fn default() -> Self {
        Self::new()
    }
}

impl vm::tier::Compiler for Compiler {
    fn compile_chunk(
        &mut self,
        chunks: &vm::bc::IdVec<BodyId, vm::bc::Chunk>,
        bytes: &[u8],
        body: BodyId,
        installed: &[Option<BodyFn>],
        knobs: &vm::tier::Knobs,
    ) -> std::result::Result<vm::tier::Compiled, String> {
        compile_batch(chunks, bytes, &[body], installed, knobs)
            .and_then(|mut batch| {
                batch
                    .pop()
                    .ok_or_else(|| Error("empty single-body compile batch".into()))
            })
            .map_err(|e| e.to_string())
    }

    fn compile_chunks(
        &mut self,
        chunks: &vm::bc::IdVec<BodyId, vm::bc::Chunk>,
        bytes: &[u8],
        bodies: &[BodyId],
        installed: &[Option<BodyFn>],
        knobs: &vm::tier::Knobs,
    ) -> Vec<std::result::Result<vm::tier::Compiled, String>> {
        match compile_batch(chunks, bytes, bodies, installed, knobs) {
            Ok(batch) => batch.into_iter().map(Ok).collect(),
            // A batch shares one module, so a verifier/codegen failure has no
            // honest partial success to report. Every member stays interpreted
            // and is marked failed by the controller; compiling it again alone
            // would only repeat the same emitter failure.
            Err(e) => {
                let e = e.to_string();
                bodies.iter().map(|_| Err(e.clone())).collect()
            }
        }
    }
}

/// Compile one batch-boundary group into one cranelift module — see [`Compiler`].
///
/// Cross-calls inside the batch are direct module calls. Calls leaving the
/// batch reach callees through the live installed-body table carried by
/// `BodyEnv`, so a chunk compiled later is visible to every module that
/// already tiered in. `installed` remains part of the backend seam for
/// compilers that bake their own tables; this backend no longer needs it.
fn compile_batch(
    chunks: &vm::bc::IdVec<BodyId, vm::bc::Chunk>,
    bytes: &[u8],
    bodies: &[BodyId],
    installed: &[Option<BodyFn>],
    knobs: &vm::tier::Knobs,
) -> Result<Vec<vm::tier::Compiled>, Error> {
    let wanted = std::env::var("LINA_JIT_PASS_TIMING")
        .or_else(|_| std::env::var("MIMAS_JIT_PASS_TIMING"))
        .is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "false" | "off" | "no"));
    let verify = std::env::var("LINA_JIT_ENABLE_VERIFIER")
        .or_else(|_| std::env::var("MIMAS_JIT_ENABLE_VERIFIER"))
        .is_ok_and(|v| !matches!(v.as_str(), "" | "0" | "false" | "off" | "no"));
    let total0 = std::time::Instant::now();
    let mut phases = BatchPhases::default();
    let (result, passes) = if wanted {
        passtime::measure(|| {
            compile_batch_inner(chunks, bytes, bodies, installed, knobs, &mut phases)
        })
    } else {
        (
            compile_batch_inner(chunks, bytes, bodies, installed, knobs, &mut phases),
            passtime::PassTimes::default(),
        )
    };
    if wanted {
        eprintln!(
            "jit-pass-timing bodies={} opt={} verify={} total_ms={:.3} module_ms={:.3} declare_ms={:.3} emit_wall_ms={:.3} finalize_ms={:.3} {}",
            bodies
                .iter()
                .map(|b| b.index().to_string())
                .collect::<Vec<_>>()
                .join(","),
            knobs.opt_level,
            verify,
            total0.elapsed().as_secs_f64() * 1000.0,
            phases.module.as_secs_f64() * 1000.0,
            phases.declare.as_secs_f64() * 1000.0,
            phases.emit.as_secs_f64() * 1000.0,
            phases.finalize.as_secs_f64() * 1000.0,
            passes.line(),
        );
    }
    result
}

#[derive(Default)]
struct BatchPhases {
    module: std::time::Duration,
    declare: std::time::Duration,
    emit: std::time::Duration,
    finalize: std::time::Duration,
}

/// Compile one chunk list while reusing cached single-body JIT modules keyed
/// on `solve::query::CodegenKey::hex()` (`Tier::Jit`).
///
/// Each missed body with a key is compiled in its own module so no cross-batch
/// `FuncId` direct calls are baked in, making cross-compile and cross-rename
/// reuse sound. Calls leaving the body use `BodyEnv`'s live table.
pub fn compile_chunks_keyed(
    chunks: &vm::bc::IdVec<BodyId, vm::bc::Chunk>,
    bytes: &[u8],
    bodies: &[BodyId],
    keys: &[Option<String>],
    installed: &[Option<BodyFn>],
    knobs: &vm::tier::Knobs,
) -> Vec<std::result::Result<vm::tier::Compiled, String>> {
    assert_eq!(
        bodies.len(),
        keys.len(),
        "compile_chunks_keyed: bodies and keys must have equal length"
    );
    let mut out = Vec::with_capacity(bodies.len());
    for (body, key_opt) in bodies.iter().zip(keys.iter()) {
        if let Some(key) = key_opt.as_deref() {
            if let Some(hit) = cache::get(key) {
                out.push(Ok(hit));
                continue;
            }
        }
        let mut phases = BatchPhases::default();
        match compile_batch_owned(chunks, bytes, &[*body], installed, knobs, &mut phases) {
            Ok((mut batch, module)) => match batch.pop() {
                Some(compiled) => {
                    if let Some(key) = key_opt {
                        cache::put(key.clone(), &compiled, module);
                    }
                    out.push(Ok(compiled));
                }
                None => out.push(Err("empty single-body compile batch".into())),
            },
            Err(e) => out.push(Err(e.to_string())),
        }
    }
    out
}

fn compile_batch_inner(
    chunks: &vm::bc::IdVec<BodyId, vm::bc::Chunk>,
    bytes: &[u8],
    bodies: &[BodyId],
    installed: &[Option<BodyFn>],
    knobs: &vm::tier::Knobs,
    phases: &mut BatchPhases,
) -> Result<Vec<vm::tier::Compiled>, Error> {
    if bodies.is_empty() {
        return Ok(Vec::new());
    }
    compile_batch_owned(chunks, bytes, bodies, installed, knobs, phases).map(|(out, _)| out)
}

fn compile_batch_owned(
    chunks: &vm::bc::IdVec<BodyId, vm::bc::Chunk>,
    bytes: &[u8],
    bodies: &[BodyId],
    installed: &[Option<BodyFn>],
    knobs: &vm::tier::Knobs,
    phases: &mut BatchPhases,
) -> Result<(Vec<vm::tier::Compiled>, Arc<Mutex<JITModule>>), Error> {
    let _ = installed;
    if bodies.is_empty() {
        return Err(Error(
            "compile_batch_owned requires at least one body".into(),
        ));
    }
    for body in bodies {
        if vm::is_generator_chunk(&chunks[*body]) {
            return Err(Error(format!(
                "body {} is a generator and cannot be compiled",
                body.index()
            )));
        }
    }
    let phase0 = std::time::Instant::now();
    let (mut module, body_sig, helper_ids) = module_with_helpers(&knobs.opt_level)?;
    phases.module += phase0.elapsed();
    let phase0 = std::time::Instant::now();
    let func_ids: Vec<FuncId> = bodies
        .iter()
        .map(|_| module.declare_anonymous_function(&body_sig))
        .collect::<Result<_, _>>()?;

    // Every member of the batch is in this module, so static calls between
    // them keep the direct-call fast path. Calls leaving the batch use the
    // live-table indirect path emitted by `emit_call_direct`.
    let direct: HashMap<u32, FuncId> = bodies
        .iter()
        .zip(func_ids.iter())
        .map(|(body, id)| (body.index() as u32, *id))
        .collect();

    let mut fbc = cranelift_frontend::FunctionBuilderContext::new();
    let mut ctx = module.make_context();
    let lyt = jit::layout();
    let mut emitted = Vec::with_capacity(bodies.len());
    phases.declare += phase0.elapsed();
    for (body, own_id) in bodies.iter().zip(func_ids.iter()) {
        let emit0 = std::time::Instant::now();
        let shape = emit::emit_body(
            &mut module,
            chunks,
            bytes,
            body.index(),
            &body_sig,
            &helper_ids,
            *own_id,
            &direct,
            &lyt,
            &mut fbc,
            &mut ctx,
            true,
            knobs.shadow_cap,
        )?;
        // the compiled-code size, read before the next body replaces it
        let code_size = ctx
            .compiled_code()
            .map(|c| c.code_buffer().len() as usize)
            .unwrap_or(0);
        emitted.push((shape, code_size));
        phases.emit += emit0.elapsed();
    }
    let finalize0 = std::time::Instant::now();
    module.finalize_definitions()?;
    phases.finalize += finalize0.elapsed();
    // Read every body pointer before freezing the module. `JITModule` is
    // Send but not Sync: its compile-time symbol cache uses `RefCell`. After
    // `finalize_definitions` this lane never mutates or even reads through
    // the module again; the Mutex is an ownership witness that lets one Arc
    // cross the async compile boundary without pretending the unfrozen
    // compiler state was shareable. No code ever locks it.
    let ptrs: Vec<*const u8> = func_ids
        .iter()
        .map(|id| module.get_finalized_function(*id))
        .collect();
    let module = Arc::new(Mutex::new(module));

    let mut out = Vec::with_capacity(bodies.len());
    for (((body, _own_id), p), (shape, code_size)) in bodies
        .iter()
        .zip(func_ids.iter())
        .zip(ptrs.iter().copied())
        .zip(emitted.into_iter())
    {
        if p.is_null() {
            return Err(Error(format!("body {} finalized null", body.index())));
        }
        // SAFETY: the emitted function implements exactly the extern "C"
        // BodyFn signature; every keepalive clones the frozen module owner,
        // so the code memory outlives every installed copy of this pointer.
        let body_fn = unsafe { std::mem::transmute::<*const u8, BodyFn>(p) };
        let chunk = &chunks[*body];
        out.push(vm::tier::Compiled {
            body: body_fn,
            keepalive: Box::new(module.clone()),
            code_size,
            shape: vm::tier::Shape {
                chunk_ops: shape.chunk_ops,
                registers: chunk.regs,
                shadow_ints: shape.shadow_ints,
                shadow_floats: shape.shadow_floats,
                flush_sites: shape.flush_sites,
                flush_entries: shape.flush_entries,
            },
        });
    }
    Ok((out, module))
}

#[cfg(test)]
mod tests {
    use super::*;

    // r[verify capillary.codegen-key.jit]
    #[test]
    fn compile_chunks_keyed_hits_on_unchanged_codegen_key() {
        let _guard = cache::TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        cache_clear();
        let src =
            "fn item308_jit_add(a: int, b: int) -> int { a + b }\nlet r = item308_jit_add(20, 22);";
        let (program, _) = vm::Vm::compile_parts(&[("main.lina", src)], |_| {}).unwrap();
        let body_id = BodyId::from(1u32);
        let key = Some("item308_jit_key_0001".to_string());
        let knobs = vm::tier::Knobs::default();

        let first = compile_chunks_keyed(
            &program.chunks,
            &program.bytes,
            &[body_id],
            std::slice::from_ref(&key),
            &[],
            &knobs,
        );
        let c1 = first
            .into_iter()
            .next()
            .unwrap()
            .expect("first JIT compile");
        let st1 = cache_stats();
        assert_eq!(st1.entries, 1);
        assert_eq!(st1.hits, 0);
        assert_eq!(st1.misses, 1);

        let second = compile_chunks_keyed(
            &program.chunks,
            &program.bytes,
            &[body_id],
            std::slice::from_ref(&key),
            &[],
            &knobs,
        );
        let c2 = second
            .into_iter()
            .next()
            .unwrap()
            .expect("second JIT compile");
        let st2 = cache_stats();
        assert!(
            st2.hits > 0,
            "expected JIT cache hit on unchanged CodegenKey"
        );
        assert_eq!(st2.hits, 1);
        assert_eq!(st2.entries, 1);
        assert_eq!(c1.body as usize, c2.body as usize);
        assert_eq!(c1.code_size, c2.code_size);
        cache_clear();
    }

    #[test]
    fn for_collect_bulk_eval_jit_parity_and_fault_controls() {
        let run_both = |src: &str, budget: Option<usize>| -> (Result<Option<vm::Captured>, String>, Result<Option<vm::Captured>, String>, usize) {
            let (program, sources) =
                vm::Vm::compile_parts(&[("main.lina", src)], |_| {}).expect("compile");
            let bulk_plans = program.bulk_plans.len();
            let jit = compile(&program).expect("jit compile");

            let mut vm_plain = vm::Vm::new();
            vm_plain.load_prebuilt(program.clone(), sources.clone(), |_| {});
            if let Some(b) = budget {
                vm_plain.set_mem_budget(b);
            }
            let plain = vm_plain
                .run()
                .map(|_| vm_plain.resolve_name("OUT"))
                .map_err(|e| e.to_string());

            let mut vm_jit = vm::Vm::new();
            vm_jit.load_prebuilt(program, sources, |_| {});
            vm_jit.install_bc(jit.bodies());
            if let Some(b) = budget {
                vm_jit.set_mem_budget(b);
            }
            let jitted = vm_jit
                .run()
                .map(|_| vm_jit.resolve_name("OUT"))
                .map_err(|e| e.to_string());

            (plain, jitted, bulk_plans)
        };

        // Normal pure numeric `for..collect` + inclusive upper boundaries + indexed stencil + fallback.
        let ok_src = "\
fn sum(xs: [int]) -> int { let s = 0; for x in xs { s = s + x; } s }
let a = for i in 0..16 collect i * i;
let b = for i in 9223372036854775805..=9223372036854775806 collect i - 9223372036854775805;
let c = for i in 9223372036854775807..=9223372036854775806 collect 10 ÷ 0;
let base = [1, 2, 3, 4];
let d = for i in 0..4 collect if i == 0 { base[0] } else { base[i] + base[i - 1] };
let e = for x in base collect x * 3;
let f = for i in 0..8 if i mod 2 == 0 collect i;
let OUT = sum(a) + sum(b) + sum(c) + sum(d) + sum(e) + sum(f);
";
        let (plain, jitted, bulk_ops) = run_both(ok_src, None);
        assert!(bulk_ops >= 5, "expected BulkEval ops in program, got {bulk_ops}");
        assert_eq!(plain, Ok(Some(vm::Captured::Int(1299))));
        assert_eq!(plain, jitted, "JIT diverged from VM on for..collect");

        // Inclusive endpoint overflow controls (with and without tight budget).
        for src in [
            "let OUT = for i in 5..=9223372036854775807 collect i;",
            "let OUT = for i in 9223372036854775807..=9223372036854775807 collect i;",
        ] {
            let (plain, jitted, bulk_ops) = run_both(src, Some(1 << 20));
            assert_eq!(bulk_ops, 1);
            let pe = plain.as_ref().unwrap_err().to_lowercase();
            assert!(pe.contains("overflow"), "expected overflow for `{src}`, got {pe}");
            assert_eq!(plain, jitted, "JIT diverged from VM on `{src}`");
        }

        // First-fault vs allocation order controls under 1 MB budget.
        for (src, needle) in [
            ("let OUT = for i in 0..1048576 collect (10 ÷ i);", "zero"),
            ("let OUT = for i in 0..1048576 collect (10 ÷ (i - 5));", "zero"),
            (
                "let xs = [1, 2, 3]; let OUT = for i in 0..1048576 collect xs[i];",
                "bounds",
            ),
            ("let OUT = for i in 0..1048576 collect i;", "memory"),
        ] {
            let (plain, jitted, bulk_ops) = run_both(src, Some(1 << 20));
            assert_eq!(bulk_ops, 1);
            let pe = plain.as_ref().unwrap_err().to_lowercase();
            assert!(
                pe.contains(needle) || (needle == "memory" && (pe.contains("mb") || pe.contains("bigger than"))),
                "expected `{needle}` for `{src}`, got {pe}"
            );
            assert_eq!(plain, jitted, "JIT diverged from VM on `{src}`");
        }
    }
}
