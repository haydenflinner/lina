//! `std::inference` — typed structured LLM / model inference under the first-class
//! `Inference` effect (`Fx::INFERENCE`), with a deterministic offline replay handler.
//!
//! Inspired by Vera (Alasdair Allan, https://veralang.dev/), where model inference is
//! a tracked algebraic effect rather than an invisible network call:
//! - Pure functions (`needs {}`) and `const` items cannot invoke `std::inference::*`.
//! - Effect signatures surface `inference` explicitly (`needs { inference }`).
//! - Tests run 100% offline and deterministically via `with inference = [...] { ... }`,
//!   `with inference = { "prompt": "reply" } { ... }`, or `std::inference::replay_*`,
//!   with zero accidental network calls.
// r[impl mimas.fx.inference]

use std::collections::{HashMap, VecDeque};

use macros::{MimasStruct, native};
use vm::{
    Ctx, RtErr, Val, anon,
    api::Api,
    fixtures::{DebugInfo, InferenceCall, InferenceHost},
};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut m = api.module("std::inference");
        m.add_adt::<InferenceResponse>();
        m.add(complete);
        m.add(complete_with);
        m.add(complete_json);
        m.add(replay_responses);
        m.add(replay_map);
        m.add(recorded_prompts);
        m.add(clear_handler);
    }
    // Scoped `with inference = <spec> { ... }` desugars to these two hooks.
    api.add(__fx_inference_push);
    api.add(__fx_inference_pop);
}

fn depth(ctx: Ctx<'_>) -> usize {
    ctx.fixture::<DebugInfo>().stack.borrow().len()
}

/// Structured response from a typed inference call (`std::inference::complete_with`).
#[derive(Debug, Clone, PartialEq, Eq, MimasStruct)]
pub struct InferenceResponse {
    pub text: String,
    pub model: String,
    pub prompt_tokens: i64,
    pub completion_tokens: i64,
    pub from_replay: bool,
}

/// Sends a prompt under the `inference` effect and returns the model's text reply.
/// Uses the active deterministic replay handler when installed (e.g. `with inference = ...`)
/// or the host's registered inference hook; fails closed offline if neither is installed.
#[native]
#[effects(inference)]
fn complete<'gc>(ctx: Ctx<'gc>, prompt: String) -> Result<String, RtErr> {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    let reply = host
        .invoke(InferenceCall {
            model: "default".into(),
            prompt,
            system: String::new(),
            schema: None,
        })
        .map_err(RtErr::InvalidArgument)?;
    Ok(reply.text)
}

/// Sends a structured inference request specifying `model`, `prompt`, and `system`
/// instructions, returning a typed [`InferenceResponse`] with token counts and replay flag.
#[native]
#[effects(inference)]
fn complete_with<'gc>(
    ctx: Ctx<'gc>,
    model: String,
    prompt: String,
    system: String,
) -> Result<InferenceResponse, RtErr> {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    let reply = host
        .invoke(InferenceCall {
            model,
            prompt,
            system,
            schema: None,
        })
        .map_err(RtErr::InvalidArgument)?;
    Ok(InferenceResponse {
        text: reply.text,
        model: reply.model,
        prompt_tokens: reply.prompt_tokens,
        completion_tokens: reply.completion_tokens,
        from_replay: reply.from_replay,
    })
}

/// Sends a schema-constrained prompt under the `inference` effect and validates that
/// the returned reply is structurally JSON (starts with `{`, `[`, `"`, number, or bool/null).
#[native]
#[effects(inference)]
fn complete_json<'gc>(
    ctx: Ctx<'gc>,
    prompt: String,
    schema: String,
) -> Result<String, RtErr> {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    let reply = host
        .invoke(InferenceCall {
            model: "default".into(),
            prompt,
            system: format!("Respond with JSON matching schema: {schema}"),
            schema: Some(schema),
        })
        .map_err(RtErr::InvalidArgument)?;
    let trimmed = reply.text.trim();
    let looks_json = trimmed.starts_with('{')
        || trimmed.starts_with('[')
        || trimmed.starts_with('"')
        || trimmed == "true"
        || trimmed == "false"
        || trimmed == "null"
        || trimmed
            .chars()
            .next()
            .is_some_and(|c| c == '-' || c.is_ascii_digit());
    if !looks_json {
        return Err(RtErr::Contract(format!(
            "std::inference::complete_json expected JSON output, got `{}`",
            reply.text
        )));
    }
    Ok(reply.text)
}

/// Installs a deterministic FIFO queue of mock replies for offline testing.
#[native]
#[effects(inference)]
fn replay_responses<'gc>(ctx: Ctx<'gc>, responses: Vec<String>) {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    host.set_replay_queue(responses.into_iter().collect());
}

/// Installs a deterministic prompt -> reply dictionary for offline testing
/// (`"*"` acts as a fallback default reply when no exact prompt matches).
#[native]
#[effects(inference)]
fn replay_map<'gc>(ctx: Ctx<'gc>, table: HashMap<String, String>) {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    host.set_replay_map(table);
}

/// Returns every prompt recorded in the active inference scope (for test assertions).
#[native]
#[effects(inference)]
fn recorded_prompts<'gc>(ctx: Ctx<'gc>) -> Vec<String> {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    host.recorded_prompts()
}

/// Clears the active replay handler and prompt transcript.
#[native]
#[effects(inference)]
fn clear_handler<'gc>(ctx: Ctx<'gc>) {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    host.clear_replay();
}

/// Internal: `with inference = <spec> { ... }` install half.
/// Accepts:
/// - `[str]`: FIFO deterministic response queue,
/// - `{str: str}`: deterministic prompt -> response dictionary (`"*"` fallback),
/// - `str`: single-item response queue,
/// - `()`: checkpoint/restore the enclosing handler state.
// r[impl mimas.fx.with] r[impl mimas.fx.inference]
#[native]
#[effects(inference)]
fn __fx_inference_push<'gc>(ctx: Ctx<'gc>, spec: anon::T<'gc>) -> Result<(), RtErr> {
    let d = depth(ctx);
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(d);
    match spec.0 {
        Val::Null => {
            host.push_with(d, VecDeque::new(), HashMap::new(), true);
        }
        Val::Str(s) => {
            let mut q = VecDeque::new();
            q.push_back(s.as_str().to_string());
            host.push_with(d, q, HashMap::new(), false);
        }
        seq if seq.is_seq() => {
            let len = seq.seq_len().unwrap_or(0);
            let mut q = VecDeque::with_capacity(len);
            for i in 0..len {
                let Some(v) = seq.seq_get(i) else { continue };
                let s = ctx.to_string(v)?;
                q.push_back(s);
            }
            host.push_with(d, q, HashMap::new(), false);
        }
        Val::Dict(dict) => {
            let mut map = HashMap::new();
            for (k, v) in dict.0.borrow().iter() {
                let ks = ctx.to_string(*k)?;
                let vs = ctx.to_string(*v)?;
                map.insert(ks, vs);
            }
            host.push_with(d, VecDeque::new(), map, false);
        }
        _ => {
            return Err(RtErr::InvalidArgument(
                "`with inference` wants a [str] queue, a {str: str} replay map, a str, or ()"
                    .into(),
            ));
        }
    }
    Ok(())
}

/// Internal: `with inference` restore half.
// r[impl mimas.fx.with] r[impl mimas.fx.inference]
#[native]
#[effects(inference)]
fn __fx_inference_pop<'gc>(ctx: Ctx<'gc>) {
    let d = depth(ctx);
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(d);
    host.pop_with();
}
