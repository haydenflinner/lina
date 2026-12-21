// r[impl lina.std.log]
//! `std::log` — structured logging over `Severity`, `std::debug::caller_line`/`srcfile`,
//! and `Moment` timestamps.
//!
//! - Emits clean human-readable lines to `Out` by default.
//! - Emits template-preserving structured JSONL (`"kind":"log"`) when `JsonOut` is active
//!   (such as under `lina run --json`).
//! - Filters by `LINA_LOG` (`info`, `debug`, `warn,http=debug`, `off`) or per-VM
//!   `log::set_level(Severity::...)`.
//! - Pairs with the `Log` pact effect (`log.lina`) so functions declaring `needs { Log }`
//!   can be captured in tests with `with Log = MemLog::new() { ... }` or routed to the host
//!   with `with Log = (HostLog {}) { ... }`.

use std::cell::Cell;
use std::collections::HashMap;

use macros::native;
use shared::json_string as quote;
use vm::{
    Ctx, Registry, RtErr, Ty, Val, anon,
    api::Api,
    conversion::{LinaType, TypeError},
    fixtures::{JsonOut, Out},
};

/// Raw VM value whose Lina signature type is `any` (unlike `Val<'gc>`, whose
/// `lina_ty` is `None` for unchecked internal hooks).
pub(crate) struct AnyVal<'gc>(pub(crate) Val<'gc>);

impl<'gc> LinaType<'gc> for AnyVal<'gc> {
    fn lina_ty(_: &Registry) -> Option<Ty> {
        Some(Ty::Any)
    }
    fn from_value(_ctx: Ctx<'gc>, v: Val<'gc>) -> Result<Self, TypeError> {
        Ok(AnyVal(v))
    }
    fn into_value(self, _ctx: Ctx<'gc>) -> Val<'gc> {
        self.0
    }
}

use super::vocab::Severity;

/// Per-VM logging settings so tests and embedded VMs stay isolated.
pub(crate) struct LogConfig {
    /// Explicit level override from `log::set_level` (None = read `LINA_LOG` or default `Info`).
    threshold: Cell<Option<Severity>>,
    /// Default severity used by `log::emit_default` (ready for `@glyph` wiring).
    default_level: Cell<Severity>,
}

impl Default for LogConfig {
    fn default() -> Self {
        Self {
            threshold: Cell::new(None),
            default_level: Cell::new(Severity::Info),
        }
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::log");
    m.add(log);
    m.add(trace);
    m.add(debug);
    m.add(info);
    m.add(warn);
    m.add(error);
    m.add(fatal);
    m.add(fallback);
    m.add(emit_default);
    m.add(enabled);
    m.add(set_level);
    m.add(level);
    m.add(set_default_level);
    m.add(default_level);
    m.glyph("log", "🪵");
    m.glyph("trace", "👣");
    m.glyph("debug", "🐛");
    m.glyph("info", "ℹ️");
    m.glyph("warn", "⚠️");
    m.glyph("error", "🧨");
    m.glyph("fatal", "💥");
}

fn env_filter_spec() -> Option<String> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::env::var("LINA_LOG").ok()
    }
    #[cfg(target_arch = "wasm32")]
    {
        None
    }
}

/// Evaluate a `RUST_LOG`-style filter spec against `target` and `level`.
///
/// Comma-separated directives may be bare levels (`debug`, `off`) or `prefix=level`
/// (`warn,http=trace`). The longest matching target prefix wins; a bare directive sets
/// the fallback. When no directive matches, defaults to `Severity::Info`.
pub(crate) fn should_emit(spec: Option<&str>, target: &str, level: Severity) -> bool {
    let Some(raw) = spec.map(str::trim).filter(|s| !s.is_empty()) else {
        return level.rank() >= Severity::Info.rank();
    };
    let mut global: Option<Option<Severity>> = None;
    let mut best_len = 0usize;
    let mut best_level: Option<Option<Severity>> = None;

    for part in raw.split(',') {
        let entry = part.trim();
        if entry.is_empty() {
            continue;
        }
        if let Some((prefix, lvl_str)) = entry.split_once('=') {
            let prefix = prefix.trim();
            let parsed = parse_threshold(lvl_str);
            if let Some(p) = parsed
                && !prefix.is_empty()
                && target.starts_with(prefix)
                && prefix.len() >= best_len
            {
                best_len = prefix.len();
                best_level = Some(p);
            }
        } else if let Some(p) = parse_threshold(entry) {
            global = Some(p);
        }
    }

    match best_level.or(global).unwrap_or(Some(Severity::Info)) {
        Some(min) => level.rank() >= min.rank(),
        None => false,
    }
}

/// Parse a threshold token: `None` means valid `"off"`/`"none"`, `Some(sev)` means that level.
fn parse_threshold(raw: &str) -> Option<Option<Severity>> {
    let lower = raw.trim().to_ascii_lowercase();
    if lower == "off" || lower == "none" {
        return Some(None);
    }
    Severity::parse(&lower).map(Some)
}

fn infer_module_name(ctx: Ctx<'_>, skip: i64) -> String {
    let Some(source) = super::debug::caller_source_at(ctx, skip) else {
        return String::new();
    };
    for line in source.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("module ") {
            return rest.trim_end_matches(';').trim().to_owned();
        }
        break;
    }
    String::new()
}

fn is_level_enabled(ctx: Ctx<'_>, target: &str, lvl: Severity) -> bool {
    if let Some(explicit) = ctx.fixture::<LogConfig>().threshold.get() {
        return lvl.rank() >= explicit.rank();
    }
    let spec = env_filter_spec();
    should_emit(spec.as_deref(), target, lvl)
}

fn format_fields_human<'gc>(
    ctx: Ctx<'gc>,
    fields: &[(String, Val<'gc>)],
) -> Result<String, RtErr> {
    let mut parts = Vec::with_capacity(fields.len());
    for (k, v) in fields {
        let s = ctx.to_string(*v)?;
        if s.chars().any(|c| c.is_whitespace() || c == '=' || c == '"') {
            parts.push(format!("{k}={}", quote(&s)));
        } else {
            parts.push(format!("{k}={s}"));
        }
    }
    Ok(parts.join(" "))
}

fn format_fields_json<'gc>(ctx: Ctx<'gc>, fields: &[(String, Val<'gc>)]) -> String {
    let inner = fields
        .iter()
        .map(|(k, v)| format!("{}:{}", quote(k), super::json::output_value(ctx, *v)))
        .collect::<Vec<_>>()
        .join(",");
    format!("{{{inner}}}")
}

fn emit_record<'gc>(
    ctx: Ctx<'gc>,
    lvl: Severity,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
    skip: i64,
) -> Result<(), RtErr> {
    let module = infer_module_name(ctx, skip);
    if !is_level_enabled(ctx, &module, lvl) {
        return Ok(());
    }
    let ts = super::moment::now_iso_utc();
    let line_no = super::debug::caller_line_at(ctx, skip);
    let text = ctx.to_string(msg)?;
    let mut pairs: Vec<(String, Val<'gc>)> = fields
        .unwrap_or_default()
        .into_iter()
        .map(|(k, v)| (k, v.0))
        .collect();
    pairs.sort_by(|a, b| a.0.cmp(&b.0));

    let parts = super::template::output_parts(ctx, msg);
    if super::child::capture(ctx, "log", &text, msg, parts.as_ref()) {
        return Ok(());
    }

    let sink = ctx.fixture::<JsonOut>();
    if sink.0.borrow().is_none() {
        let loc = match (module.is_empty(), line_no) {
            (false, Some(n)) => format!(" [{module}:{n}]"),
            (false, None) => format!(" [{module}]"),
            (true, Some(n)) => format!(" [line {n}]"),
            (true, None) => String::new(),
        };
        let extra = if pairs.is_empty() {
            String::new()
        } else {
            format!(" {}", format_fields_human(ctx, &pairs)?)
        };
        let rendered = format!("{ts} {:<5}{loc} {text}{extra}", lvl.as_str());
        ctx.fixture::<Out>().write(&rendered);
        return Ok(());
    }

    let msg_json = match parts {
        Some((pattern, names, values)) => {
            let vals = values
                .into_iter()
                .map(|v| super::json::output_value(ctx, v))
                .collect::<Vec<_>>()
                .join(",");
            let exprs = names.iter().map(|s| quote(s)).collect::<Vec<_>>().join(",");
            format!(
                r#""template":{},"values":[{vals}],"exprs":[{exprs}]"#,
                quote(&pattern)
            )
        }
        None => format!(r#""value":{}"#, super::json::output_value(ctx, msg)),
    };
    let line_json = line_no
        .map(|n| format!(r#","line":{n}"#))
        .unwrap_or_default();
    let mod_json = if module.is_empty() {
        String::new()
    } else {
        format!(r#","module":{}"#, quote(&module))
    };
    let fields_json = if pairs.is_empty() {
        String::new()
    } else {
        format!(r#","fields":{}"#, format_fields_json(ctx, &pairs))
    };
    let record = format!(
        r#"{{"kind":"log","level":{},"ts":{}{mod_json}{line_json},{msg_json}{fields_json},"text":{}}}"#,
        quote(lvl.as_lower()),
        quote(&ts),
        quote(&text)
    );
    if let Some(write) = sink.0.borrow_mut().as_mut() {
        write(&record);
    }
    Ok(())
}

/// Emit a structured log record at `level`. Pass a `t"..."` template to preserve
/// interpolation parts under `lina run --json`.
#[native]
#[effects(io)]
fn log<'gc>(
    ctx: Ctx<'gc>,
    lvl: Severity,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    emit_record(ctx, lvl, msg, fields, 0)
}

/// Emit a `Severity::Trace` record.
#[native]
#[effects(io)]
fn trace<'gc>(
    ctx: Ctx<'gc>,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    emit_record(ctx, Severity::Trace, msg, fields, 0)
}

/// Emit a `Severity::Debug` record.
#[native]
#[effects(io)]
fn debug<'gc>(
    ctx: Ctx<'gc>,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    emit_record(ctx, Severity::Debug, msg, fields, 0)
}

/// Emit a `Severity::Info` record.
#[native]
#[effects(io)]
fn info<'gc>(
    ctx: Ctx<'gc>,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    emit_record(ctx, Severity::Info, msg, fields, 0)
}

/// Emit a `Severity::Warn` record.
#[native]
#[effects(io)]
fn warn<'gc>(
    ctx: Ctx<'gc>,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    emit_record(ctx, Severity::Warn, msg, fields, 0)
}

/// Emit a `Severity::Error` record.
#[native]
#[effects(io)]
fn error<'gc>(
    ctx: Ctx<'gc>,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    emit_record(ctx, Severity::Error, msg, fields, 0)
}

/// Emit a `Severity::Fatal` record.
#[native]
#[effects(io)]
fn fatal<'gc>(
    ctx: Ctx<'gc>,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    emit_record(ctx, Severity::Fatal, msg, fields, 0)
}

// r[impl lina.log.fallback]
/// Emit a `Severity::Warn` record capturing caller file/line, `err`, and
/// `fallback: default`, then return `default`.
#[native]
#[effects(io)]
fn fallback<'gc>(
    ctx: Ctx<'gc>,
    default: anon::T<'gc>,
    msg: Val<'gc>,
    err: AnyVal<'gc>,
) -> Result<anon::T<'gc>, RtErr> {
    let mut fields = HashMap::with_capacity(2);
    fields.insert("err".to_owned(), AnyVal(err.0));
    fields.insert("fallback".to_owned(), AnyVal(default.0));
    emit_record(ctx, Severity::Warn, msg, Some(fields), 0)?;
    Ok(default)
}

/// Emit a record using the VM's configured default level (used by the default log glyph).
#[native]
#[effects(io)]
fn emit_default<'gc>(
    ctx: Ctx<'gc>,
    msg: Val<'gc>,
    fields: Option<HashMap<String, AnyVal<'gc>>>,
) -> Result<(), RtErr> {
    let lvl = ctx.fixture::<LogConfig>().default_level.get();
    emit_record(ctx, lvl, msg, fields, 0)
}

/// Return true if records at `lvl` pass the current `LINA_LOG` or `set_level` filter.
#[native]
#[effects(io)]
fn enabled<'gc>(ctx: Ctx<'gc>, lvl: Severity) -> bool {
    let module = infer_module_name(ctx, 0);
    is_level_enabled(ctx, &module, lvl)
}

/// Override the minimum emitted severity for this VM (takes precedence over `LINA_LOG`).
#[native]
#[effects(io)]
fn set_level<'gc>(ctx: Ctx<'gc>, lvl: Severity) {
    ctx.fixture::<LogConfig>().threshold.set(Some(lvl));
}

/// Return the effective minimum emitted severity for this VM.
#[native]
#[effects(io)]
fn level<'gc>(ctx: Ctx<'gc>) -> Severity {
    if let Some(explicit) = ctx.fixture::<LogConfig>().threshold.get() {
        return explicit;
    }
    let spec = env_filter_spec();
    for cand in [
        Severity::Trace,
        Severity::Debug,
        Severity::Info,
        Severity::Warn,
        Severity::Error,
        Severity::Fatal,
    ] {
        if should_emit(spec.as_deref(), "", cand) {
            return cand;
        }
    }
    Severity::Fatal
}

/// Configure the severity emitted by `log::emit_default`.
#[native]
#[effects(io)]
fn set_default_level<'gc>(ctx: Ctx<'gc>, lvl: Severity) {
    ctx.fixture::<LogConfig>().default_level.set(lvl);
}

/// Return the severity emitted by `log::emit_default`.
#[native]
#[effects(io)]
fn default_level<'gc>(ctx: Ctx<'gc>) -> Severity {
    ctx.fixture::<LogConfig>().default_level.get()
}

#[cfg(test)]
mod tests {
    use super::{Severity, should_emit};

    #[test]
    fn default_filter_is_info() {
        assert!(!should_emit(None, "app", Severity::Debug));
        assert!(should_emit(None, "app", Severity::Info));
        assert!(should_emit(Some(""), "app", Severity::Info));
        assert!(!should_emit(Some("  "), "app", Severity::Trace));
    }

    #[test]
    fn global_and_off_directives() {
        assert!(should_emit(Some("trace"), "app", Severity::Trace));
        assert!(!should_emit(Some("warn"), "app", Severity::Info));
        assert!(should_emit(Some("warning"), "app", Severity::Warn));
        assert!(should_emit(Some("err"), "app", Severity::Error));
        assert!(!should_emit(Some("off"), "app", Severity::Fatal));
        assert!(!should_emit(Some("none"), "app", Severity::Fatal));
    }

    #[test]
    fn module_prefix_specificity_wins() {
        let spec = "warn,std::http=debug,std::http::tls=trace";
        assert!(!should_emit(Some(spec), "app::main", Severity::Info));
        assert!(should_emit(Some(spec), "app::main", Severity::Warn));
        assert!(!should_emit(Some(spec), "std::http::pool", Severity::Trace));
        assert!(should_emit(Some(spec), "std::http::pool", Severity::Debug));
        assert!(should_emit(Some(spec), "std::http::tls", Severity::Trace));
    }
}
