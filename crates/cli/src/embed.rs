//! General typed build-time computation and embedding (`LINAEAV1`).
//!
//! Runs a pure, deterministic, sealed Lina transformation `build(inputs: {str}) -> T`
//! on explicitly declared project inputs at build time, validates effects and
//! resource budgets, encodes the typed result inside the shared `LINAEAV1`
//! artifact envelope (`shared::codec`), and supports:
//!
//! - `lina embed build`   — emit a deterministic `.lna` artifact (no absolute paths)
//! - `lina embed check`   — verify freshness against code, transitive `use`s, inputs, schema, compiler, target
//! - `lina embed inspect` — inspect and integrity-check any `LINAEAV1` artifact
//! - `lina embed bundle`  — emit a standalone single-file runnable executable (`LINABDL1` footer)
//! - `lina run --embed name=artifact.lna app.lina` — inject validated typed binding at runtime

use std::{
    collections::HashSet,
    fs::{self, File},
    io::{Read, Seek, SeekFrom},
    path::{Path, PathBuf},
};

use serde_json::json;
use shared::{
    Fx, Ty,
    codec::{
        ArtifactHeader, ArtifactInput, ArtifactKind, EmbeddedValue, Reader, TypedArtifactPayload,
        Writer, decode_envelope, encode_envelope, hash_bytes_128,
    },
};
use solve::Resolutions;
use vm::{Captured, Vm};

/// Footer magic for standalone single-file executables created by `lina embed bundle`.
const BUNDLE_MAGIC: &[u8; 8] = b"LINABDL1";

/// Host natives that `std_sealed` normally permits, which build-time
/// transformations must ALSO deny so undeclared reads and env/args cannot leak.
const EXTRA_DENY_IN_BUILD: &[&str] = &[
    "std::fs::read",
    "std::crypto::sha256",
    "std::crypto::sha256_bytes",
    "std::sys::arg",
    "std::sys::args",
    "std::sys::file",
];

fn current_build_fp() -> u64 {
    env!("LINA_STDLIB_IMAGE_BUILD_FP").parse::<u64>().unwrap_or(0)
}

fn current_features_mask() -> u64 {
    env!("LINA_STDLIB_IMAGE_FEATURES_MASK")
        .parse::<u64>()
        .unwrap_or(0)
}

fn parse_named_path(spec: &str) -> Result<(String, PathBuf), String> {
    let (name, path) = spec
        .split_once('=')
        .ok_or_else(|| format!("expected NAME=PATH, got `{spec}`"))?;
    if name.is_empty()
        || !name
            .chars()
            .enumerate()
            .all(|(i, c)| c == '_' || c.is_ascii_alphabetic() || (i > 0 && c.is_ascii_digit()))
    {
        return Err(format!("invalid logical embed name `{name}`"));
    }
    if path.is_empty() {
        return Err(format!("missing path for `{name}`"));
    }
    Ok((name.to_string(), PathBuf::from(path)))
}

fn escape_lina_str(s: &str) -> String {
    let mut out = String::with_capacity(s.len() + 2);
    out.push('"');
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '\0' => out.push_str("\\0"),
            c if c.is_control() => {
                out.push_str(&format!("\\u{{{:x}}}", c as u32));
            }
            c => out.push(c),
        }
    }
    out.push('"');
    out
}

fn read_declared_inputs(
    specs: &[String],
    max_input_bytes: u64,
) -> Result<(Vec<(String, String)>, Vec<ArtifactInput>), String> {
    let mut seen = HashSet::new();
    let mut pairs = Vec::with_capacity(specs.len());
    let mut total_bytes: u64 = 0;
    for spec in specs {
        let (name, path) = parse_named_path(spec)?;
        if !seen.insert(name.clone()) {
            return Err(format!("duplicate --input name `{name}`"));
        }
        let meta = fs::metadata(&path)
            .map_err(|e| format!("failed to stat input `{name}` ({}): {e}", path.display()))?;
        let len = meta.len();
        total_bytes = total_bytes.saturating_add(len);
        if len > max_input_bytes || total_bytes > max_input_bytes {
            return Err(format!(
                "input `{name}` exceeds max_input_bytes ({max_input_bytes} bytes)"
            ));
        }
        let text = fs::read_to_string(&path)
            .map_err(|e| format!("failed to read input `{name}` ({}): {e}", path.display()))?;
        pairs.push((name, text));
    }
    pairs.sort_by(|a, b| a.0.cmp(&b.0));
    let manifest = pairs
        .iter()
        .map(|(name, text)| ArtifactInput {
            name: name.clone(),
            len: text.len() as u64,
            hash: hash_bytes_128(text.as_bytes()),
        })
        .collect();
    Ok((pairs, manifest))
}

fn relative_logical_name(root_dir: &Path, display: &str) -> String {
    let p = Path::new(display);
    if let Ok(rel) = p.strip_prefix(root_dir) {
        return rel.to_string_lossy().replace('\\', "/");
    }
    if let (Ok(cr), Ok(cp)) = (fs::canonicalize(root_dir), fs::canonicalize(p))
        && let Ok(rel) = cp.strip_prefix(&cr)
    {
        return rel.to_string_lossy().replace('\\', "/");
    }
    p.file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| display.replace('\\', "/"))
}

/// Hash the transformation source and all transitive `use` files using
/// relative logical paths so hashes are identical across clean roots.
fn load_transform_and_hash(
    transform_path: &Path,
) -> Result<(Vec<(String, String, Option<String>)>, [u64; 2]), String> {
    let src = fs::read_to_string(transform_path).map_err(|e| {
        format!(
            "failed to read transform `{}`: {e}",
            transform_path.display()
        )
    })?;
    let included = solve::file_uses::include_files(transform_path, src)
        .map_err(|e| format!("failed to resolve transform dependencies: {e}"))?;
    let root_dir = transform_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));

    let mut hashed_files: Vec<(String, u64, [u64; 2])> = Vec::with_capacity(included.len());
    let mut files = Vec::with_capacity(included.len());
    for f in included {
        let logical = relative_logical_name(root_dir, &f.display_name);
        let h = hash_bytes_128(f.source.as_bytes());
        hashed_files.push((logical.clone(), f.source.len() as u64, h));
        files.push((logical, f.source, f.region));
    }
    hashed_files.sort_by(|a, b| a.0.cmp(&b.0));
    let mut w = Writer::new();
    w.slice(&hashed_files, |w, (name, len, h)| {
        w.str(name);
        w.u64(*len);
        w.u64(h[0]);
        w.u64(h[1]);
    });
    let code_hash = hash_bytes_128(&w.into_bytes());
    Ok((files, code_hash))
}

struct ResTyNames<'a>(&'a Resolutions);

impl shared::TyNames for ResTyNames<'_> {
    fn adt(&self, id: shared::AdtId) -> Option<String> {
        self.0.adts.get(id).map(|a| a.name.clone())
    }
    fn pact(&self, id: shared::PactId) -> Option<String> {
        self.0.pact_names.get(id).cloned()
    }
    fn param(&self, id: shared::ParamId) -> Option<String> {
        shared::ThreadNames.param(id)
    }
}

fn format_fx(fx: Fx) -> String {
    let mut names = Vec::new();
    for (flag, name) in [
        (Fx::DOC, "doc"),
        (Fx::NET, "net"),
        (Fx::RNG, "rng"),
        (Fx::YIELD, "yield"),
        (Fx::IO, "io"),
        (Fx::TIME, "time"),
        (Fx::INFERENCE, "inference"),
        (Fx::UNAUDITED, "unaudited"),
    ] {
        if fx.contains(flag) {
            names.push(name);
        }
    }
    if names.is_empty() {
        "pure".into()
    } else {
        names.join(", ")
    }
}

fn schema_fingerprint_str(ty: &Ty, res: &Resolutions) -> String {
    let names = ResTyNames(res);
    let mut base = ty.display(&names);
    let mut seen = HashSet::new();
    let mut extra = Vec::new();
    fn collect_structs(ty: &Ty, res: &Resolutions, seen: &mut HashSet<shared::AdtId>, out: &mut Vec<String>) {
        match ty.ungraded() {
            Ty::Option(i) | Ty::Array(i, _) => collect_structs(i, res, seen, out),
            Ty::Dict(_, v) => collect_structs(v, res, seen, out),
            Ty::Tuple(ts) => {
                for t in ts {
                    collect_structs(t, res, seen, out);
                }
            }
            Ty::Adt(id, _) if seen.insert(*id) => {
                let adt = &res.adts[*id];
                let mut fparts = Vec::with_capacity(adt.fields.len());
                for (fname, fty) in adt.fields.iter().zip(&adt.member_tys) {
                    fparts.push(format!("{fname}: {}", fty.display(&ResTyNames(res))));
                    collect_structs(fty, res, seen, out);
                }
                out.push(format!("struct {} {{ {} }}", adt.name, fparts.join(", ")));
            }
            _ => {}
        }
    }
    collect_structs(ty, res, &mut seen, &mut extra);
    if !extra.is_empty() {
        extra.sort();
        base.push_str(" | ");
        base.push_str(&extra.join("; "));
    }
    base
}

enum EmbedSchema {
    Null,
    Bool,
    Int,
    Float,
    Str,
    Option(Box<EmbedSchema>),
    List(Box<EmbedSchema>),
    Tuple(Vec<EmbedSchema>),
    Dict(Box<EmbedSchema>),
    Struct {
        name: String,
        fields: Vec<(String, EmbedSchema)>,
    },
}

impl EmbedSchema {
    fn from_ty(ty: &Ty, res: &Resolutions, visiting: &mut HashSet<shared::AdtId>) -> Result<Self, String> {
        match ty.ungraded() {
            Ty::Null => Ok(Self::Null),
            Ty::Bool => Ok(Self::Bool),
            Ty::Int => Ok(Self::Int),
            Ty::Float => Ok(Self::Float),
            Ty::Str => Ok(Self::Str),
            Ty::Option(inner) => Ok(Self::Option(Box::new(Self::from_ty(inner, res, visiting)?))),
            Ty::Array(elem, _) => Ok(Self::List(Box::new(Self::from_ty(elem, res, visiting)?))),
            Ty::Tuple(ts) => {
                let mut out = Vec::with_capacity(ts.len());
                for t in ts {
                    out.push(Self::from_ty(t, res, visiting)?);
                }
                Ok(Self::Tuple(out))
            }
            Ty::Dict(k, v) => {
                if !matches!(k.ungraded(), Ty::Str) {
                    return Err(format!(
                        "embeddable dict keys must be `str`, found `{}`",
                        k.display(&ResTyNames(res))
                    ));
                }
                Ok(Self::Dict(Box::new(Self::from_ty(v, res, visiting)?)))
            }
            Ty::Adt(id, args) => {
                if !args.is_empty() {
                    return Err(format!(
                        "generic struct `{}` cannot be embedded yet",
                        ty.display(&ResTyNames(res))
                    ));
                }
                let adt = res
                    .adts
                    .get(*id)
                    .ok_or_else(|| format!("unknown struct id {:?}", id))?;
                if adt.dispatch_ids.len() != 1 || adt.dispatch_ids[0] != *id {
                    return Err(format!(
                        "enum `{}` cannot be embedded yet (use a struct, list, dict, tuple, or scalar)",
                        adt.name
                    ));
                }
                if !visiting.insert(*id) {
                    return Err(format!("recursive struct `{}` cannot be embedded", adt.name));
                }
                let mut fields = Vec::with_capacity(adt.fields.len());
                for (fname, fty) in adt.fields.iter().zip(&adt.member_tys) {
                    fields.push((fname.clone(), Self::from_ty(fty, res, visiting)?));
                }
                visiting.remove(id);
                Ok(Self::Struct {
                    name: adt.name.clone(),
                    fields,
                })
            }
            other => Err(format!(
                "type `{}` cannot be embedded deterministically",
                other.display(&ResTyNames(res))
            )),
        }
    }
}

fn captured_to_embedded(cap: &Captured, schema: &EmbedSchema) -> Result<EmbeddedValue, String> {
    match (cap, schema) {
        (Captured::Null, EmbedSchema::Null | EmbedSchema::Option(_)) => Ok(EmbeddedValue::Null),
        (other, EmbedSchema::Option(inner)) => captured_to_embedded(other, inner),
        (Captured::Bool(b), EmbedSchema::Bool) => Ok(EmbeddedValue::Bool(*b)),
        (Captured::Int(n), EmbedSchema::Int) => Ok(EmbeddedValue::Int(*n)),
        (Captured::Float(f), EmbedSchema::Float) => {
            if f.is_nan() {
                return Err("transform returned NaN, which cannot be embedded".into());
            }
            Ok(EmbeddedValue::Float(if *f == 0.0 { 0.0 } else { *f }))
        }
        (Captured::Str(s), EmbedSchema::Str) => Ok(EmbeddedValue::Str(s.clone())),
        (Captured::Array(items), EmbedSchema::List(elem)) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                out.push(captured_to_embedded(it, elem)?);
            }
            Ok(EmbeddedValue::List(out))
        }
        (Captured::Array(items), EmbedSchema::Tuple(ts)) => {
            if items.len() != ts.len() {
                return Err(format!("tuple length mismatch: got {} expected {}", items.len(), ts.len()));
            }
            let mut out = Vec::with_capacity(items.len());
            for (it, t) in items.iter().zip(ts) {
                out.push(captured_to_embedded(it, t)?);
            }
            Ok(EmbeddedValue::Tuple(out))
        }
        (Captured::Dict(entries), EmbedSchema::Dict(vschema)) => {
            let mut out = Vec::with_capacity(entries.len());
            for (k, v) in entries {
                out.push((
                    EmbeddedValue::Str(k.clone()),
                    captured_to_embedded(v, vschema)?,
                ));
            }
            Ok(EmbeddedValue::Dict(out))
        }
        (Captured::Instance(vals), EmbedSchema::Struct { name, fields }) => {
            if vals.len() != fields.len() {
                return Err(format!(
                    "struct `{name}` field count mismatch: got {} expected {}",
                    vals.len(),
                    fields.len()
                ));
            }
            let mut out = Vec::with_capacity(vals.len());
            for ((fname, fschema), val) in fields.iter().zip(vals) {
                out.push((fname.clone(), captured_to_embedded(val, fschema)?));
            }
            Ok(EmbeddedValue::Struct {
                name: name.clone(),
                fields: out,
            })
        }
        (Captured::Raised(inner), _) => Err(format!("transform raised: {inner:?}")),
        (Captured::Cycle, _) => Err("transform returned a cyclic value".into()),
        (other, _) => Err(format!("cannot embed runtime value `{other:?}` for declared return type")),
    }
}

fn embedded_to_lina_expr(val: &EmbeddedValue, ty_hint: Option<&str>) -> String {
    match val {
        EmbeddedValue::Null => "null".into(),
        EmbeddedValue::Bool(true) => "true".into(),
        EmbeddedValue::Bool(false) => "false".into(),
        EmbeddedValue::Int(n) => n.to_string(),
        EmbeddedValue::Float(f) => {
            let s = format!("{f}");
            if s.contains('.') || s.contains('e') || s.contains('E') {
                s
            } else {
                format!("{s}.0")
            }
        }
        EmbeddedValue::Str(s) => escape_lina_str(s),
        EmbeddedValue::List(items) => {
            let inner: Vec<String> = items.iter().map(|v| embedded_to_lina_expr(v, None)).collect();
            format!("[{}]", inner.join(", "))
        }
        EmbeddedValue::Tuple(items) => {
            let inner: Vec<String> = items.iter().map(|v| embedded_to_lina_expr(v, None)).collect();
            format!("({})", inner.join(", "))
        }
        EmbeddedValue::Dict(entries) => {
            let _ = ty_hint;
            if entries.is_empty() {
                return "{:}".into();
            }
            let parts: Vec<String> = entries
                .iter()
                .map(|(k, v)| match k {
                    EmbeddedValue::Str(ks) => {
                        format!("{}: {}", escape_lina_str(ks), embedded_to_lina_expr(v, None))
                    }
                    other => format!(
                        "{}: {}",
                        embedded_to_lina_expr(other, None),
                        embedded_to_lina_expr(v, None)
                    ),
                })
                .collect();
            format!("{{{}}}", parts.join(", "))
        }
        EmbeddedValue::Struct { name, fields } => {
            let parts: Vec<String> = fields
                .iter()
                .map(|(k, v)| format!("{k} = {}", embedded_to_lina_expr(v, None)))
                .collect();
            format!("{name} {{ {} }}", parts.join(", "))
        }
    }
}

/// Execute `transform_path`'s pure `build` function on declared inputs and
/// return deterministic `LINAEAV1` artifact bytes + decoded payload.
pub fn compute_artifact(
    transform_path: &Path,
    input_specs: &[String],
    max_ops: u64,
    max_input_bytes: u64,
    max_output_bytes: u64,
) -> Result<(Vec<u8>, ArtifactHeader, TypedArtifactPayload), String> {
    let (input_pairs, input_manifest) = read_declared_inputs(input_specs, max_input_bytes)?;
    let (mut files, code_hash) = load_transform_and_hash(transform_path)?;

    // Build deterministic invocation wrapper passing ONLY declared inputs.
    let mut dict_parts = Vec::with_capacity(input_pairs.len());
    for (name, text) in &input_pairs {
        dict_parts.push(format!(
            "{}: {}",
            escape_lina_str(name),
            escape_lina_str(text)
        ));
    }
    let dict_literal = if dict_parts.is_empty() {
        "{:}".to_string()
    } else {
        format!("{{{}}}", dict_parts.join(", "))
    };
    let call_src = format!(
        "let __embed_inputs: {{str}} = {dict_literal};\nlet __embed_out = build(__embed_inputs);\n"
    );
    files.push(("<embed_driver>".to_string(), call_src, None));

    // Use `std_sealed` and additionally deny all host read/sys/crypto natives.
    let mut vm = Vm::new();
    let mut allow = None;
    let library = vm.install_library(|api| {
        allow = Some(library::std_sealed(api));
    });
    let mut denied = allow.unwrap().denied(&library);
    for (id, entry) in library.natives() {
        let full = match entry {
            api::ApiEntry::Function(f) if f.module.is_empty() => f.name.clone(),
            api::ApiEntry::Function(f) => format!("{}::{}", f.module.join("::"), f.name),
            _ => continue,
        };
        if EXTRA_DENY_IN_BUILD.contains(&full.as_str()) && !denied.iter().any(|(d, _)| *d == id) {
            denied.push((id, full));
        }
    }
    vm.seal(denied);

    // Solve canonically (full metadata + effect graph).
    let loaded = solve::load_files_with_regions(
        files
            .iter()
            .map(|(n, t, r)| (n.as_str(), t.as_str(), r.as_deref())),
        &library,
    );
    if !loaded.errors.is_empty() {
        let msgs: Vec<String> = loaded
            .errors
            .iter()
            .map(|e| {
                let d = solve::report_to_agent_diagnostic(e);
                match &d.span {
                    Some(s) => format!("{}:{}:{}: [{}] {}", s.file, s.line, s.col, d.code, d.message),
                    None => format!("[{}] {}", d.code, d.message),
                }
            })
            .collect();
        return Err(format!("transform compile error:\n{}", msgs.join("\n")));
    }

    let resolutions = Resolutions::from(loaded.solver);
    let Some(&build_dec) = resolutions.root.items.get("build") else {
        return Err("transform must declare `pub fn build(inputs: {str}) -> T`".into());
    };
    let build_decl = &resolutions.decs[build_dec];
    let ret_ty = match &build_decl.ty {
        Ty::Fn(h) if h.parameters.len() == 1 => {
            if !matches!(&h.parameters[0].ty, Ty::Dict(k, v) if **k == Ty::Str && **v == Ty::Str) {
                return Err(format!(
                    "`build` parameter must have type `{{str}}`, found `{}`",
                    h.parameters[0].ty.display(&ResTyNames(&resolutions))
                ));
            }
            (*h.return_ty).clone()
        }
        other => {
            return Err(format!(
                "`build` must be `fn build(inputs: {{str}}) -> T`, found `{}`",
                other.display(&ResTyNames(&resolutions))
            ));
        }
    };

    // Static effect check: reject ANY non-pure effect (io, net, rng, time, doc,
    // yield, inference, unaudited) BEFORE executing a single instruction.
    let fx = resolutions
        .fn_effects
        .get(&build_dec)
        .copied()
        .unwrap_or_else(Fx::unknown);
    if !fx.is_pure() {
        return Err(format!(
            "build-time transform `build` must be pure; found forbidden effects: {}",
            format_fx(fx)
        ));
    }

    // Verify return type is concretely embeddable and snapshot its schema
    // before moving `resolutions` into IR lowering.
    let embed_schema = EmbedSchema::from_ty(&ret_ty, &resolutions, &mut HashSet::new())?;
    let schema = ret_ty.display(&ResTyNames(&resolutions));
    let schema_fp = schema_fingerprint_str(&ret_ty, &resolutions);
    let schema_hash = hash_bytes_128(schema_fp.as_bytes());

    // Lower, compile, and run inside the sealed, op-budgeted VM.
    let mut stmts: Vec<parse::Stmt> = loaded
        .shipped_asts
        .iter()
        .cloned()
        .flat_map(parse::Ast::unpack)
        .collect();
    stmts.extend(loaded.asts.into_iter().flat_map(parse::Ast::unpack));

    let intrinsics = library.intrinsics().iter().map(|(a, b)| (*a, *b)).collect();
    let mut ir = compile::Ir::new(resolutions, intrinsics);
    ir.lower(&stmts);
    let program = compile::Compiler::new().compile(&mut ir);

    vm.load_program(program);
    vm.set_sources(loaded.sources);
    vm.set_op_budget(max_ops);
    vm.run().map_err(|e| format!("transform runtime error: {e}"))?;
    let denied_calls = vm.fixture::<vm::Seal>().denied();
    let denied_calls = denied_calls.borrow();
    if !denied_calls.is_empty() {
        return Err(format!(
            "build-time transform attempted forbidden host access: {}",
            denied_calls.join(", ")
        ));
    }

    let captured = vm
        .resolve_name("__embed_out")
        .ok_or_else(|| "transform did not produce `__embed_out`".to_string())?;
    let value = captured_to_embedded(&captured, &embed_schema)?;
    let payload_struct = TypedArtifactPayload { schema, value };
    let payload_bytes = payload_struct
        .encode()
        .map_err(|e| format!("failed to encode typed payload: {e}"))?;
    if payload_bytes.len() as u64 > max_output_bytes {
        return Err(format!(
            "embedded artifact payload ({} bytes) exceeds max_output_bytes ({max_output_bytes})",
            payload_bytes.len()
        ));
    }

    let header = ArtifactHeader {
        kind: ArtifactKind::TypedValue,
        build_fingerprint: current_build_fp(),
        features_mask: current_features_mask(),
        schema_hash,
        code_hash,
        inputs: input_manifest,
    };
    let envelope = encode_envelope(&header, &payload_bytes);
    Ok((envelope, header, payload_struct))
}

/// Write bytes atomically (temp sibling + rename).
fn write_atomic(path: &Path, bytes: &[u8]) -> Result<(), String> {
    if let Some(parent) = path.parent()
        && !parent.as_os_str().is_empty()
    {
        fs::create_dir_all(parent)
            .map_err(|e| format!("failed to create directory `{}`: {e}", parent.display()))?;
    }
    let fname = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .unwrap_or_else(|| "artifact".into());
    let tmp = path.with_file_name(format!(".{fname}.tmp-{}", std::process::id()));
    fs::write(&tmp, bytes)
        .map_err(|e| format!("failed to write `{}`: {e}", tmp.display()))?;
    fs::rename(&tmp, path)
        .map_err(|e| format!("failed to rename `{}` -> `{}`: {e}", tmp.display(), path.display()))
}

pub fn cmd_build(
    transform: &Path,
    inputs: &[String],
    out: &Path,
    max_ops: u64,
    max_input_bytes: u64,
    max_output_bytes: u64,
    json: bool,
) -> i32 {
    match compute_artifact(transform, inputs, max_ops, max_input_bytes, max_output_bytes) {
        Ok((bytes, header, payload)) => {
            if let Err(e) = write_atomic(out, &bytes) {
                if json {
                    println!("{}", json!({"ok": false, "error": e}));
                } else {
                    eprintln!("error: {e}");
                }
                return 1;
            }
            if json {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "out": out.to_string_lossy(),
                        "bytes": bytes.len(),
                        "schema": payload.schema,
                        "build_fingerprint": format!("{:#x}", header.build_fingerprint),
                        "code_hash": format!("{:016x}{:016x}", header.code_hash[0], header.code_hash[1]),
                        "schema_hash": format!("{:016x}{:016x}", header.schema_hash[0], header.schema_hash[1]),
                        "inputs": header.inputs.iter().map(|i| json!({"name": i.name, "len": i.len})).collect::<Vec<_>>(),
                    })
                );
            } else {
                println!(
                    "embedded {} ({} bytes, schema `{}`)",
                    out.display(),
                    bytes.len(),
                    payload.schema
                );
            }
            0
        }
        Err(e) => {
            if json {
                println!("{}", json!({"ok": false, "error": e}));
            } else {
                eprintln!("error: {e}");
            }
            1
        }
    }
}

pub fn cmd_check(
    transform: &Path,
    inputs: &[String],
    artifact: &Path,
    max_input_bytes: u64,
    json: bool,
) -> i32 {
    let run = || -> Result<Vec<String>, String> {
        let bytes = fs::read(artifact)
            .map_err(|e| format!("failed to read artifact `{}`: {e}", artifact.display()))?;
        let (header, _payload) =
            decode_envelope(&bytes).map_err(|e| format!("corrupt artifact: {e}"))?;
        if header.kind != ArtifactKind::TypedValue {
            return Err(format!("expected typed_value artifact, got {}", header.kind.as_str()));
        }
        let mut reasons = Vec::new();
        let want_fp = current_build_fp();
        if header.build_fingerprint != want_fp {
            reasons.push(format!(
                "compiler/target fingerprint changed (artifact={:#x}, current={want_fp:#x})",
                header.build_fingerprint
            ));
        }
        let want_mask = current_features_mask();
        if header.features_mask != want_mask {
            reasons.push(format!(
                "feature mask changed (artifact={:#x}, current={want_mask:#x})",
                header.features_mask
            ));
        }
        let (_, want_code) = load_transform_and_hash(transform)?;
        if header.code_hash != want_code {
            reasons.push("transform code (or transitive `use` dependency) changed".into());
        }
        let (_, want_inputs) = read_declared_inputs(inputs, max_input_bytes)?;
        if header.inputs != want_inputs {
            reasons.push("declared input bytes or names changed".into());
        }
        Ok(reasons)
    };
    match run() {
        Ok(reasons) if reasons.is_empty() => {
            if json {
                println!("{}", json!({"ok": true, "fresh": true, "reasons": []}));
            } else {
                println!("fresh: {}", artifact.display());
            }
            0
        }
        Ok(reasons) => {
            if json {
                println!("{}", json!({"ok": false, "fresh": false, "reasons": reasons}));
            } else {
                eprintln!("stale: {}", artifact.display());
                for r in reasons {
                    eprintln!("  - {r}");
                }
            }
            1
        }
        Err(e) => {
            if json {
                println!("{}", json!({"ok": false, "error": e}));
            } else {
                eprintln!("error: {e}");
            }
            1
        }
    }
}

pub fn cmd_inspect(artifact: &Path, json: bool) -> i32 {
    let bytes = match fs::read(artifact) {
        Ok(b) => b,
        Err(e) => {
            if json {
                println!("{}", json!({"ok": false, "error": format!("{e}")}));
            } else {
                eprintln!("error: failed to read `{}`: {e}", artifact.display());
            }
            return 1;
        }
    };
    let (header, payload) = match decode_envelope(&bytes) {
        Ok(v) => v,
        Err(e) => {
            if json {
                println!("{}", json!({"ok": false, "error": format!("{e}")}));
            } else {
                eprintln!("error: invalid artifact `{}`: {e}", artifact.display());
            }
            return 1;
        }
    };
    let schema = if header.kind == ArtifactKind::TypedValue {
        TypedArtifactPayload::decode(payload)
            .ok()
            .map(|p| p.schema)
    } else {
        None
    };
    if json {
        println!(
            "{}",
            json!({
                "ok": true,
                "kind": header.kind.as_str(),
                "bytes": bytes.len(),
                "payload_bytes": payload.len(),
                "build_fingerprint": format!("{:#x}", header.build_fingerprint),
                "features_mask": format!("{:#x}", header.features_mask),
                "schema": schema,
                "schema_hash": format!("{:016x}{:016x}", header.schema_hash[0], header.schema_hash[1]),
                "code_hash": format!("{:016x}{:016x}", header.code_hash[0], header.code_hash[1]),
                "inputs": header.inputs.iter().map(|i| json!({"name": i.name, "len": i.len, "hash": format!("{:016x}{:016x}", i.hash[0], i.hash[1])})).collect::<Vec<_>>(),
            })
        );
    } else {
        println!("kind:              {}", header.kind.as_str());
        println!("bytes:             {} (payload {})", bytes.len(), payload.len());
        println!("build_fingerprint: {:#x}", header.build_fingerprint);
        println!("features_mask:     {:#x}", header.features_mask);
        if let Some(s) = schema {
            println!("schema:            {s}");
        }
        println!("schema_hash:       {:016x}{:016x}", header.schema_hash[0], header.schema_hash[1]);
        println!("code_hash:         {:016x}{:016x}", header.code_hash[0], header.code_hash[1]);
        println!("inputs:            {}", header.inputs.len());
        for i in &header.inputs {
            println!("  - {} ({} bytes, {:016x}{:016x})", i.name, i.len, i.hash[0], i.hash[1]);
        }
    }
    0
}

/// Build a typed Lina preamble binding each `--embed name=artifact.lna` to its
/// validated embedded value (zero runtime reads of original source assets).
pub fn load_runtime_embeds(specs: &[String]) -> Result<String, String> {
    let mut preamble = String::new();
    for spec in specs {
        let (name, path) = parse_named_path(spec)?;
        let bytes = fs::read(&path)
            .map_err(|e| format!("failed to read embed artifact `{name}` ({}): {e}", path.display()))?;
        preamble.push_str(&decode_runtime_embed(&name, &bytes)?);
    }
    Ok(preamble)
}

fn decode_runtime_embed(name: &str, bytes: &[u8]) -> Result<String, String> {
    let (header, payload) = decode_envelope(bytes).map_err(|e| format!("corrupt embed `{name}`: {e}"))?;
    if header.kind != ArtifactKind::TypedValue {
        return Err(format!("embed `{name}` is not a typed_value artifact"));
    }
    if header.build_fingerprint != current_build_fp() {
        return Err(format!("embed `{name}` compiler/target fingerprint mismatch"));
    }
    if header.features_mask != current_features_mask() {
        return Err(format!("embed `{name}` feature mask mismatch"));
    }
    let decoded =
        TypedArtifactPayload::decode(payload).map_err(|e| format!("corrupt embed `{name}` payload: {e}"))?;
    let expr = embedded_to_lina_expr(&decoded.value, Some(&decoded.schema));
    Ok(format!("let {name}: {} = {expr};\n", decoded.schema))
}

/// Build a single-file standalone executable bundling the current `lina`
/// runtime, the validated `LINAEAV1` artifact, and the runtime script.
/// Running it reads ZERO source CSV, transform, `.lna`, or runtime `.lina` files.
pub fn cmd_bundle(
    transform: &Path,
    inputs: &[String],
    embed_name: &str,
    runtime: &Path,
    out_exe: &Path,
    max_ops: u64,
    max_input_bytes: u64,
    max_output_bytes: u64,
    json: bool,
) -> i32 {
    let run = || -> Result<(usize, usize, String), String> {
        let (artifact_bytes, _header, payload) =
            compute_artifact(transform, inputs, max_ops, max_input_bytes, max_output_bytes)?;
        let runtime_src = fs::read_to_string(runtime)
            .map_err(|e| format!("failed to read runtime `{}`: {e}", runtime.display()))?;
        let mut bw = Writer::new();
        bw.str(embed_name);
        bw.u32(artifact_bytes.len() as u32);
        bw.raw(&artifact_bytes);
        bw.str(&runtime_src);
        let bundle_payload = bw.into_bytes();
        let bundle_hash = hash_bytes_128(&bundle_payload);

        let exe_path = std::env::current_exe()
            .map_err(|e| format!("failed to locate current lina executable: {e}"))?;
        let mut exe_bytes = fs::read(&exe_path)
            .map_err(|e| format!("failed to read current executable: {e}"))?;
        // Strip any existing bundle footer if bundling from a bundled binary.
        if let Some(pos) = find_bundle_offset(&exe_bytes) {
            exe_bytes.truncate(pos);
        }
        exe_bytes.extend_from_slice(&bundle_payload);
        exe_bytes.extend_from_slice(&(bundle_payload.len() as u64).to_le_bytes());
        exe_bytes.extend_from_slice(&bundle_hash[0].to_le_bytes());
        exe_bytes.extend_from_slice(&bundle_hash[1].to_le_bytes());
        exe_bytes.extend_from_slice(BUNDLE_MAGIC);

        write_atomic(out_exe, &exe_bytes)?;
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mut perms = fs::metadata(out_exe)
                .map_err(|e| format!("failed to stat bundle: {e}"))?
                .permissions();
            perms.set_mode(0o755);
            fs::set_permissions(out_exe, perms)
                .map_err(|e| format!("failed to chmod bundle: {e}"))?;
        }
        Ok((exe_bytes.len(), artifact_bytes.len(), payload.schema))
    };
    match run() {
        Ok((total_bytes, artifact_bytes, schema)) => {
            if json {
                println!(
                    "{}",
                    json!({
                        "ok": true,
                        "out": out_exe.to_string_lossy(),
                        "total_bytes": total_bytes,
                        "artifact_bytes": artifact_bytes,
                        "schema": schema,
                    })
                );
            } else {
                println!(
                    "bundled {} ({} bytes; embedded {} bytes, schema `{schema}`)",
                    out_exe.display(),
                    total_bytes,
                    artifact_bytes
                );
            }
            0
        }
        Err(e) => {
            if json {
                println!("{}", json!({"ok": false, "error": e}));
            } else {
                eprintln!("error: {e}");
            }
            1
        }
    }
}

fn find_bundle_offset(bytes: &[u8]) -> Option<usize> {
    const FOOTER_LEN: usize = 8 + 16 + 8; // len + hash128 + magic
    if bytes.len() < FOOTER_LEN {
        return None;
    }
    let footer = &bytes[bytes.len() - FOOTER_LEN..];
    if &footer[24..32] != BUNDLE_MAGIC {
        return None;
    }
    let payload_len = u64::from_le_bytes(footer[0..8].try_into().ok()?) as usize;
    let h0 = u64::from_le_bytes(footer[8..16].try_into().ok()?);
    let h1 = u64::from_le_bytes(footer[16..24].try_into().ok()?);
    let start = bytes.len().checked_sub(FOOTER_LEN + payload_len)?;
    let got = hash_bytes_128(&bytes[start..start + payload_len]);
    if got == [h0, h1] { Some(start) } else { None }
}

/// If the current executable has a verified `LINABDL1` footer appended,
/// return `(embed_name, artifact_bytes, runtime_source)` without touching any
/// external source file. Only reads the 32-byte footer on normal invocations.
pub fn load_self_bundle() -> Option<Result<(String, Vec<u8>, String), String>> {
    const FOOTER_LEN: usize = 8 + 16 + 8; // len + hash128 + magic
    let exe_path = std::env::current_exe().ok()?;
    let mut file = File::open(exe_path).ok()?;
    let file_len = file.metadata().ok()?.len();
    if file_len < FOOTER_LEN as u64 {
        return None;
    }
    file.seek(SeekFrom::End(-(FOOTER_LEN as i64))).ok()?;
    let mut footer = [0u8; FOOTER_LEN];
    file.read_exact(&mut footer).ok()?;
    if &footer[24..32] != BUNDLE_MAGIC {
        return None;
    }
    let payload_len = u64::from_le_bytes(footer[0..8].try_into().ok()?);
    let h0 = u64::from_le_bytes(footer[8..16].try_into().ok()?);
    let h1 = u64::from_le_bytes(footer[16..24].try_into().ok()?);
    let total_tail = payload_len.checked_add(FOOTER_LEN as u64)?;
    if total_tail > file_len {
        return Some(Err("corrupt bundle footer length".into()));
    }
    file.seek(SeekFrom::Start(file_len - total_tail)).ok()?;
    let mut payload = vec![0u8; payload_len as usize];
    if let Err(e) = file.read_exact(&mut payload) {
        return Some(Err(format!("failed to read bundle payload: {e}")));
    }
    if hash_bytes_128(&payload) != [h0, h1] {
        return Some(Err("corrupt bundle payload hash mismatch".into()));
    }
    let mut r = Reader::new(&payload);
    let name = match r.string() {
        Ok(s) => s,
        Err(e) => return Some(Err(format!("corrupt bundle name: {e}"))),
    };
    let art_len = match r.u32() {
        Ok(n) => n as usize,
        Err(e) => return Some(Err(format!("corrupt bundle artifact len: {e}"))),
    };
    let art_bytes = match r.take(art_len) {
        Ok(b) => b.to_vec(),
        Err(e) => return Some(Err(format!("corrupt bundle artifact: {e}"))),
    };
    let runtime_src = match r.string() {
        Ok(s) => s,
        Err(e) => return Some(Err(format!("corrupt bundle runtime source: {e}"))),
    };
    Some(Ok((name, art_bytes, runtime_src)))
}

pub fn decode_bundle_preamble(name: &str, art_bytes: &[u8]) -> Result<String, String> {
    decode_runtime_embed(name, art_bytes)
}
