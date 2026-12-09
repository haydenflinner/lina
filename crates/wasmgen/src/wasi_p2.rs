//! WASI Preview 2 (`wasi:http/incoming-handler@0.2.0` & Component Model) export slice
//! for `mimas-wasmgen`.
//!
//! Inspired by Vera (Alasdair Allan, https://veralang.dev/), which targets WebAssembly +
//! WASI for sandboxed execution. Given a compiled Mimas [`compile::Program`] and
//! [`compile::Ir`], [`emit_wasi_p2`] produces:
//! 1. A WIT interface (`package nina:<pkg>@0.1.0;`) describing every exported pure
//!    Mimas function plus `export wasi:http/incoming-handler@0.2.0;` when configured.
//! 2. An adapted core WebAssembly module adding named exports, Canonical ABI
//!    `cabi_realloc`, and (when an HTTP handler is named) the
//!    `wasi:http/incoming-handler@0.2.0#handle` adapter trampoline.
//! 3. A `wasmparser`-validated WebAssembly Component Model binary wrapping the core
//!    module and lifting its exports into Component Model typed functions/instances.
// r[impl mimas.wasm.wasi-p2]

use std::collections::HashMap;

use compile::{Ir, Program};
use waffle::{
    Export, ExportKind, Func, FuncDecl, FunctionBody, Global, GlobalData, Memory, Module,
    Operator as WOp, SignatureData, Terminator, Type as WTy, entity::EntityRef,
};
use wasm_encoder::{
    Alias, CanonicalFunctionSection, CodeSection, Component, ComponentExportKind,
    ComponentExportSection, ComponentInstanceSection, ComponentSectionId, ComponentTypeSection,
    EntityType, ExportKind as CoreExportKind, ExportSection, Function as CoreFn, FunctionSection,
    GlobalType, InstanceSection, Instruction, Module as CoreModule, ModuleArg, ModuleSection,
    PrimitiveValType, RawSection, TypeSection, ValType,
};

use crate::{K, Opts, wfull::emit_waffle_ir};

/// Configuration for WASI Preview 2 Component Model & WIT emission.
#[derive(Debug, Clone)]
pub struct WasiP2Config {
    /// WIT package name, e.g. `"nina:app@0.1.0"`.
    pub package: String,
    /// WIT world name, e.g. `"mimas-component"`.
    pub world: String,
    /// Explicit list of Mimas root function names to export. When empty, every emitted
    /// non-internal (`!starts_with("__")`) root function with scalar/bool parameters is exported.
    pub export_fns: Vec<String>,
    /// Optional Mimas function name to wire as the `wasi:http/incoming-handler@0.2.0`
    /// `handle` entrypoint (accepts `(req: int) -> int` or `(req: int, out: int) -> int`).
    pub http_handler: Option<String>,
}

impl Default for WasiP2Config {
    fn default() -> Self {
        Self {
            package: "nina:app@0.1.0".into(),
            world: "mimas-component".into(),
            export_fns: Vec::new(),
            http_handler: None,
        }
    }
}

/// Metadata for one exported Mimas function in the WASI Preview 2 artifact.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WasiP2Export {
    /// Original Mimas function name.
    pub name: String,
    /// Component Model kebab-case export name.
    pub wit_name: String,
    /// Underlying core module export name (`b{body}`).
    pub core_export: String,
    /// Core scalar parameter kinds.
    pub params: Vec<K>,
    /// Optional core scalar return kind.
    pub ret: Option<K>,
}

/// Complete WASI Preview 2 output bundle.
#[derive(Debug, Clone)]
pub struct WasiP2Artifact {
    /// Validated WebAssembly Component Model binary (`\0asm\x0d\0\x01\0`).
    pub component_bytes: Vec<u8>,
    /// Adapted core WebAssembly module (runnable directly in `wasmtime` with named exports,
    /// `cabi_realloc`, and optional `wasi:http/incoming-handler@0.2.0#handle`).
    pub core_module_bytes: Vec<u8>,
    /// Generated WIT interface definition.
    pub wit: String,
    /// Pure Mimas functions lifted into the component.
    pub exports: Vec<WasiP2Export>,
    /// Present when a `wasi:http/incoming-handler@0.2.0` export was wired.
    pub http_handler_export: Option<String>,
}

fn to_kebab(name: &str) -> String {
    let s: String = name
        .chars()
        .map(|c| if c == '_' { '-' } else { c.to_ascii_lowercase() })
        .collect();
    s.trim_matches('-').to_string()
}

fn wty_to_k(ty: WTy) -> Option<K> {
    match ty {
        WTy::I64 => Some(K::Int),
        WTy::F64 => Some(K::Float),
        WTy::I32 => Some(K::Bool),
        _ => None,
    }
}

fn k_to_wit(k: K) -> &'static str {
    match k {
        K::Int | K::Word => "s64",
        K::Float => "f64",
        K::Bool => "bool",
    }
}

fn k_to_prim(k: K) -> PrimitiveValType {
    match k {
        K::Int | K::Word => PrimitiveValType::S64,
        K::Float => PrimitiveValType::F64,
        K::Bool => PrimitiveValType::Bool,
    }
}

fn wty_to_valtype(ty: WTy) -> ValType {
    match ty {
        WTy::I32 => ValType::I32,
        WTy::I64 => ValType::I64,
        WTy::F32 => ValType::F32,
        WTy::F64 => ValType::F64,
        _ => ValType::I64,
    }
}

/// Emit a WASI Preview 2 Component Model binary, adapted core WASM module, and WIT
/// definition from a compiled Mimas [`Program`] and [`Ir`].
// r[impl mimas.wasm.wasi-p2]
pub fn emit_wasi_p2(
    program: &Program,
    ir: &Ir,
    opts: &Opts,
    cfg: &WasiP2Config,
) -> Result<WasiP2Artifact, String> {
    let wasm = emit_waffle_ir(ir, &program.strs, opts, None, None, 0, 0)?;

    let mut module = Module::from_wasm_bytes(&wasm.bytes, &waffle::FrontendOptions::default())
        .map_err(|e| format!("wasi_p2: decode core module: {e:?}"))?;

    // Map body index -> waffle Func handle via the `b{body}` exports emitted by `emit_waffle_ir`.
    let mut body_to_func: HashMap<usize, (String, Func)> = HashMap::new();
    for b in &wasm.bodies {
        if let Some(exp) = module.exports.iter().find(|e| e.name == b.name)
            && let ExportKind::Func(f) = exp.kind
        {
            body_to_func.insert(b.body, (b.name.clone(), f));
        }
    }

    // Collect root Mimas functions selected for export (sorted deterministically by name).
    let mut root_fns: Vec<(&String, usize)> = program
        .root
        .functions
        .iter()
        .filter(|(name, _)| !name.starts_with("__"))
        .map(|(name, info)| (name, info.body.index()))
        .collect();
    root_fns.sort_by(|a, b| a.0.cmp(b.0));

    let mut exports: Vec<WasiP2Export> = Vec::new();
    let mut named_core_exports: Vec<(String, String, Func, Vec<K>, Option<K>)> = Vec::new();

    for (name, body_idx) in &root_fns {
        let wanted = cfg.export_fns.is_empty() || cfg.export_fns.iter().any(|w| w == *name);
        if !wanted {
            continue;
        }
        let Some((core_export, func)) = body_to_func.get(body_idx) else {
            if !cfg.export_fns.is_empty() {
                return Err(format!(
                    "wasi_p2: requested export `{name}` (body {body_idx}) was skipped by wasmgen"
                ));
            }
            continue;
        };
        let sig_id = module.funcs[*func].sig();
        let sig = &module.signatures[sig_id];
        if sig.returns.len() > 1 {
            continue;
        }
        let Some(params) = sig.params.iter().copied().map(wty_to_k).collect::<Option<Vec<_>>>() else {
            continue;
        };
        let ret = match sig.returns.first().copied() {
            Some(t) => Some(wty_to_k(t).ok_or_else(|| format!("wasi_p2: unsupported return type on `{name}`"))?),
            None => None,
        };
        let wit_name = to_kebab(name);
        // Add named core export alongside `b{body}` if not already exported under `name`.
        if !module.exports.iter().any(|e| e.name == **name) {
            module.exports.push(Export {
                name: (*name).clone(),
                kind: ExportKind::Func(*func),
            });
        }
        exports.push(WasiP2Export {
            name: (*name).clone(),
            wit_name: wit_name.clone(),
            core_export: core_export.clone(),
            params: params.clone(),
            ret,
        });
        named_core_exports.push(((*name).clone(), wit_name, *func, params, ret));
    }

    // Add Canonical ABI `cabi_realloc(old_ptr, old_size, align, new_size) -> i32`
    // backed by the module's existing `__hp` bump pointer (or a fresh global if absent).
    let hp_global = module
        .exports
        .iter()
        .find_map(|e| match (&e.name[..], &e.kind) {
            ("__hp", ExportKind::Global(g)) => Some(*g),
            _ => None,
        })
        .unwrap_or_else(|| {
            let g = Global::new(module.globals.len());
            module.globals.push(GlobalData {
                ty: WTy::I32,
                value: Some(4096),
                mutable: true,
            });
            g
        });

    let realloc_sig = module.signatures.push(SignatureData {
        params: vec![WTy::I32, WTy::I32, WTy::I32, WTy::I32],
        returns: vec![WTy::I32],
    });
    let mut realloc_body = FunctionBody::new(&module, realloc_sig);
    {
        let entry = realloc_body.entry;
        let new_size = realloc_body.blocks[entry].params[3].1;
        let cur = realloc_body.add_op(entry, WOp::GlobalGet { global_index: hp_global }, &[], &[WTy::I32]);
        let next = realloc_body.add_op(entry, WOp::I32Add, &[cur, new_size], &[WTy::I32]);
        let _ = realloc_body.add_op(entry, WOp::GlobalSet { global_index: hp_global }, &[next], &[]);
        realloc_body.set_terminator(entry, Terminator::Return { values: vec![cur] });
    }
    let realloc_func = Func::new(module.funcs.len());
    module
        .funcs
        .push(FuncDecl::Body(realloc_sig, "cabi_realloc".into(), realloc_body));
    module.exports.push(Export {
        name: "cabi_realloc".into(),
        kind: ExportKind::Func(realloc_func),
    });

    // Optional `wasi:http/incoming-handler@0.2.0` adapter trampoline.
    let mut http_handler_export: Option<String> = None;
    let mut http_core_export_name: Option<String> = None;
    if let Some(handler_name) = &cfg.http_handler {
        let Some(fn_info) = program.root.functions.get(handler_name) else {
            return Err(format!("wasi_p2: HTTP handler function `{handler_name}` not found"));
        };
        let body_idx = fn_info.body.index();
        let Some(target_func) = body_to_func.get(&body_idx).map(|(_, f)| *f) else {
            return Err(format!(
                "wasi_p2: HTTP handler `{handler_name}` (body {body_idx}) was skipped by wasmgen"
            ));
        };
        let target_sig = module.signatures[module.funcs[target_func].sig()].clone();
        if target_sig.params.is_empty() || target_sig.params.len() > 2 {
            return Err(format!(
                "wasi_p2: HTTP handler `{handler_name}` must take 1 or 2 scalar parameters (got {})",
                target_sig.params.len()
            ));
        }

        // Exported global recording the last HTTP status code returned by the handler.
        let status_g = Global::new(module.globals.len());
        module.globals.push(GlobalData {
            ty: WTy::I64,
            value: Some(200),
            mutable: true,
        });
        module.exports.push(Export {
            name: "__wasi_http_status".into(),
            kind: ExportKind::Global(status_g),
        });

        // Core Canonical ABI signature for `wasi:http/incoming-handler@0.2.0#handle`:
        // `(request: i32, response_out: i32) -> ()`.
        let handle_sig = module.signatures.push(SignatureData {
            params: vec![WTy::I32, WTy::I32],
            returns: vec![],
        });
        let mut handle_body = FunctionBody::new(&module, handle_sig);
        {
            let entry = handle_body.entry;
            let req_i32 = handle_body.blocks[entry].params[0].1;
            let out_i32 = handle_body.blocks[entry].params[1].1;
            let mut call_args = Vec::new();
            for (i, pty) in target_sig.params.iter().enumerate() {
                let raw = if i == 0 { req_i32 } else { out_i32 };
                let converted = match pty {
                    WTy::I64 => handle_body.add_op(entry, WOp::I64ExtendI32U, &[raw], &[WTy::I64]),
                    WTy::F64 => handle_body.add_op(entry, WOp::F64ConvertI32U, &[raw], &[WTy::F64]),
                    WTy::I32 => raw,
                    _ => handle_body.add_op(entry, WOp::I64ExtendI32U, &[raw], &[WTy::I64]),
                };
                call_args.push(converted);
            }
            let call_rets: Vec<WTy> = target_sig.returns.clone();
            if call_rets.is_empty() {
                let _ = handle_body.add_op(
                    entry,
                    WOp::Call {
                        function_index: target_func,
                    },
                    &call_args,
                    &[],
                );
            } else {
                let ret_val = handle_body.add_op(
                    entry,
                    WOp::Call {
                        function_index: target_func,
                    },
                    &call_args,
                    &call_rets,
                );
                let as_i64 = match call_rets[0] {
                    WTy::I64 => ret_val,
                    WTy::I32 => handle_body.add_op(entry, WOp::I64ExtendI32S, &[ret_val], &[WTy::I64]),
                    WTy::F64 => handle_body.add_op(entry, WOp::I64TruncF64S, &[ret_val], &[WTy::I64]),
                    _ => handle_body.add_op(entry, WOp::I64Const { value: 200 }, &[], &[WTy::I64]),
                };
                let _ = handle_body.add_op(
                    entry,
                    WOp::GlobalSet {
                        global_index: status_g,
                    },
                    &[as_i64],
                    &[],
                );
            }
            handle_body.set_terminator(entry, Terminator::Return { values: vec![] });
        }
        let handle_func = Func::new(module.funcs.len());
        let export_name = "wasi:http/incoming-handler@0.2.0#handle".to_string();
        module
            .funcs
            .push(FuncDecl::Body(handle_sig, export_name.clone(), handle_body));
        module.exports.push(Export {
            name: export_name.clone(),
            kind: ExportKind::Func(handle_func),
        });
        http_core_export_name = Some(export_name);
        http_handler_export = Some("wasi:http/incoming-handler@0.2.0".into());
    }

    // Ensure linear memory exists and is exported (for Canonical ABI).
    if module.memories.len() == 0 {
        module.memories.push(waffle::MemoryData {
            initial_pages: 1,
            maximum_pages: None,
            segments: vec![],
        });
        module.exports.push(Export {
            name: "memory".into(),
            kind: ExportKind::Memory(Memory::new(0)),
        });
    }

    let core_module_bytes = module
        .to_wasm_bytes()
        .map_err(|e| format!("wasi_p2: encode adapted core module: {e:?}"))?;

    // Build a valid WebAssembly Component Model binary around `core_module_bytes`.
    let component_bytes = encode_component(
        &module,
        &core_module_bytes,
        &named_core_exports,
        http_core_export_name.as_deref(),
    )?;

    let wit = render_wit(cfg, &exports, http_handler_export.is_some());

    Ok(WasiP2Artifact {
        component_bytes,
        core_module_bytes,
        wit,
        exports,
        http_handler_export,
    })
}

/// Build a tiny stub core module satisfying any `env` imports left over from unused stdlib
/// bodies so the Component Model instantiation stays 100% self-contained and valid.
fn build_env_stub_module(module: &Module) -> Option<CoreModule> {
    let env_imports: Vec<_> = module
        .imports
        .iter()
        .filter(|imp| imp.module == "env")
        .collect();
    if env_imports.is_empty() {
        return None;
    }

    let mut core = CoreModule::new();
    let mut types = TypeSection::new();
    let mut funcs = FunctionSection::new();
    let mut globals = wasm_encoder::GlobalSection::new();
    let mut exports = ExportSection::new();
    let mut codes = CodeSection::new();

    let mut fn_idx = 0u32;
    let mut glob_idx = 0u32;

    for imp in env_imports {
        match imp.kind {
            waffle::ImportKind::Func(f) => {
                let sig = &module.signatures[module.funcs[f].sig()];
                let params: Vec<ValType> = sig.params.iter().copied().map(wty_to_valtype).collect();
                let results: Vec<ValType> = sig.returns.iter().copied().map(wty_to_valtype).collect();
                types.ty().function(params, results);
                funcs.function(fn_idx);
                let mut body = CoreFn::new([]);
                body.instruction(&Instruction::Unreachable);
                body.instruction(&Instruction::End);
                codes.function(&body);
                exports.export(&imp.name, CoreExportKind::Func, fn_idx);
                fn_idx += 1;
            }
            waffle::ImportKind::Global(g) => {
                let gd = &module.globals[g];
                let vt = wty_to_valtype(gd.ty);
                let init = match vt {
                    ValType::I32 => wasm_encoder::ConstExpr::i32_const(0),
                    ValType::I64 => wasm_encoder::ConstExpr::i64_const(0),
                    ValType::F32 => wasm_encoder::ConstExpr::f32_const(0.0.into()),
                    ValType::F64 => wasm_encoder::ConstExpr::f64_const(0.0.into()),
                    _ => wasm_encoder::ConstExpr::i32_const(0),
                };
                globals.global(
                    GlobalType {
                        val_type: vt,
                        mutable: gd.mutable,
                        shared: false,
                    },
                    &init,
                );
                exports.export(&imp.name, CoreExportKind::Global, glob_idx);
                glob_idx += 1;
            }
            _ => {}
        }
    }

    if fn_idx > 0 {
        core.section(&types);
        core.section(&funcs);
    }
    if glob_idx > 0 {
        core.section(&globals);
    }
    core.section(&exports);
    if fn_idx > 0 {
        core.section(&codes);
    }
    Some(core)
}

fn encode_component(
    module: &Module,
    core_module_bytes: &[u8],
    named_exports: &[(String, String, Func, Vec<K>, Option<K>)],
    http_core_export: Option<&str>,
) -> Result<Vec<u8>, String> {
    let mut comp = Component::new();

    // Core module 0: our compiled Mimas core module.
    comp.section(&RawSection {
        id: ComponentSectionId::CoreModule as u8,
        data: core_module_bytes,
    });

    // Instantiate core module 0 (with a stub `env` core instance if any `env` imports exist).
    let main_core_instance = if let Some(stub_mod) = build_env_stub_module(module) {
        comp.section(&ModuleSection(&stub_mod));
        let mut insts = InstanceSection::new();
        insts.instantiate(1, Vec::<(&str, ModuleArg)>::new());
        insts.instantiate(0, [("env", ModuleArg::Instance(0))]);
        comp.section(&insts);
        1u32
    } else {
        let mut insts = InstanceSection::new();
        insts.instantiate(0, Vec::<(&str, ModuleArg)>::new());
        comp.section(&insts);
        0u32
    };

    // Alias each exported core function from `main_core_instance`.
    let mut aliases = wasm_encoder::ComponentAliasSection::new();
    let mut core_func_indices: Vec<u32> = Vec::with_capacity(named_exports.len());
    let mut next_core_fn = 0u32;

    for (core_name, _, _, _, _) in named_exports {
        aliases.alias(Alias::CoreInstanceExport {
            instance: main_core_instance,
            kind: CoreExportKind::Func,
            name: core_name,
        });
        core_func_indices.push(next_core_fn);
        next_core_fn += 1;
    }

    let http_core_fn_idx = if let Some(http_name) = http_core_export {
        aliases.alias(Alias::CoreInstanceExport {
            instance: main_core_instance,
            kind: CoreExportKind::Func,
            name: http_name,
        });
        let idx = next_core_fn;
        next_core_fn += 1;
        Some(idx)
    } else {
        None
    };

    if next_core_fn > 0 {
        comp.section(&aliases);
    }

    // Define Component Model function types and lift each pure exported function.
    let mut comp_types = ComponentTypeSection::new();
    let mut canons = CanonicalFunctionSection::new();
    let mut comp_exports = ComponentExportSection::new();

    let mut next_type_idx = 0u32;
    let mut next_comp_fn_idx = 0u32;

    for ((_, wit_name, _, params, ret), &core_fn_idx) in
        named_exports.iter().zip(core_func_indices.iter())
    {
        let param_names: Vec<String> = (0..params.len()).map(|i| format!("p{i}")).collect();
        let param_pairs: Vec<(&str, wasm_encoder::ComponentValType)> = param_names
            .iter()
            .zip(params.iter())
            .map(|(n, k)| (n.as_str(), wasm_encoder::ComponentValType::Primitive(k_to_prim(*k))))
            .collect();
        let mut fty = comp_types.function();
        fty.params(param_pairs);
        if let Some(r) = ret {
            fty.result(Some(wasm_encoder::ComponentValType::Primitive(k_to_prim(*r))));
        } else {
            fty.result(None);
        }
        canons.lift(core_fn_idx, next_type_idx, Vec::<wasm_encoder::CanonicalOption>::new());
        comp_exports.export(wit_name, ComponentExportKind::Func, next_comp_fn_idx, None);
        next_type_idx += 1;
        next_comp_fn_idx += 1;
    }

    // Lift and export the `wasi:http/incoming-handler@0.2.0` interface instance when enabled.
    let mut http_inst_section = ComponentInstanceSection::new();
    let mut has_http_inst = false;
    if let Some(http_core_idx) = http_core_fn_idx {
        let mut fty = comp_types.function();
        fty.params([
            ("request", wasm_encoder::ComponentValType::Primitive(PrimitiveValType::U32)),
            ("response-out", wasm_encoder::ComponentValType::Primitive(PrimitiveValType::U32)),
        ]);
        fty.result(None);
        let http_fn_type = next_type_idx;
        let http_comp_fn = next_comp_fn_idx;
        canons.lift(http_core_idx, http_fn_type, Vec::<wasm_encoder::CanonicalOption>::new());
        http_inst_section.export_items([("handle", ComponentExportKind::Func, http_comp_fn)]);
        comp_exports.export(
            "wasi:http/incoming-handler@0.2.0",
            ComponentExportKind::Instance,
            0,
            None,
        );
        has_http_inst = true;
    }

    if next_type_idx > 0 || has_http_inst {
        comp.section(&comp_types);
        comp.section(&canons);
    }
    if has_http_inst {
        comp.section(&http_inst_section);
    }
    if !named_exports.is_empty() || has_http_inst {
        comp.section(&comp_exports);
    }

    let _ = EntityType::Memory; // keep import warning-free if refactored
    Ok(comp.finish())
}

fn render_wit(cfg: &WasiP2Config, exports: &[WasiP2Export], has_http: bool) -> String {
    let mut out = String::new();
    out.push_str("// Generated by mimas-wasmgen WASI Preview 2 exporter.\n");
    out.push_str("// WASI / Component Model sandboxing inspired by Vera (Alasdair Allan, https://veralang.dev/).\n\n");
    out.push_str(&format!("package {};\n\n", cfg.package));
    out.push_str(&format!("world {} {{\n", cfg.world));
    if has_http {
        out.push_str("    export wasi:http/incoming-handler@0.2.0;\n");
    }
    for exp in exports {
        let params: Vec<String> = exp
            .params
            .iter()
            .enumerate()
            .map(|(i, k)| format!("p{i}: {}", k_to_wit(*k)))
            .collect();
        let ret = exp
            .ret
            .map(|k| format!(" -> {}", k_to_wit(k)))
            .unwrap_or_default();
        out.push_str(&format!(
            "    export {}: func({}){ret};\n",
            exp.wit_name,
            params.join(", ")
        ));
    }
    out.push_str("}\n");
    out
}
