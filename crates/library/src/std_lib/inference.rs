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
// r[impl lina.fx.inference]

use std::collections::{HashMap, VecDeque};

use macros::{LinaStruct, native};
use vm::{
    Ctx, RtErr, Val, anon,
    api::Api,
    conversion::Raisable,
    fixtures::{DebugInfo, InferenceCall, InferenceHost},
};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut m = api.module("std::inference");
        m.add_adt::<InferenceResponse>();
        m.add(complete);
        m.add(complete_with);
        m.add(complete_json);
        m.add(connect_openai);
        m.add(disconnect_backend);
        m.add(has_live_backend);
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
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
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
fn complete_json<'gc>(ctx: Ctx<'gc>, prompt: String, schema: String) -> Result<String, RtErr> {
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

#[cfg(feature = "http")]
fn build_openai_url(endpoint: &str) -> Result<String, String> {
    let trimmed = endpoint.trim().trim_end_matches('/');
    if !trimmed.starts_with("http://") && !trimmed.starts_with("https://") {
        return Err(format!(
            "std::inference::connect_openai: endpoint must start with http:// or https://, got {endpoint:?}"
        ));
    }
    if trimmed.ends_with("/chat/completions") {
        Ok(trimmed.to_string())
    } else if trimmed.ends_with("/v1") {
        Ok(format!("{trimmed}/chat/completions"))
    } else {
        Ok(format!("{trimmed}/v1/chat/completions"))
    }
}

#[cfg(feature = "http")]
fn invoke_openai_http(
    url: &str,
    api_key: &str,
    default_model: &str,
    timeout_ms: u64,
    call: &InferenceCall,
) -> Result<String, String> {
    let model = if call.model.trim().is_empty() || call.model == "default" {
        default_model
    } else {
        call.model.as_str()
    };
    let mut messages = Vec::new();
    if !call.system.is_empty() {
        messages.push(serde_json::json!({"role": "system", "content": call.system}));
    }
    messages.push(serde_json::json!({"role": "user", "content": call.prompt}));
    let mut payload = serde_json::json!({
        "model": model,
        "messages": messages,
    });
    if call.schema.is_some() {
        payload["response_format"] = serde_json::json!({"type": "json_object"});
    }
    let body = serde_json::to_string(&payload)
        .map_err(|e| format!("std::inference: serialize request: {e}"))?;
    let agent: ureq::Agent = ureq::Agent::config_builder()
        .timeout_global(Some(std::time::Duration::from_millis(timeout_ms)))
        .http_status_as_error(false)
        .build()
        .into();
    let mut req = agent.post(url).header("Content-Type", "application/json");
    if !api_key.trim().is_empty() {
        req = req.header("Authorization", &format!("Bearer {}", api_key.trim()));
    }
    let mut resp = req
        .send(body.as_bytes())
        .map_err(|e| format!("std::inference: HTTP request to {url} failed: {e}"))?;
    let status = resp.status().as_u16();
    let raw = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("std::inference: read response from {url}: {e}"))?;
    if !(200..300).contains(&status) {
        let preview: String = raw.chars().take(200).collect();
        return Err(format!(
            "std::inference: endpoint {url} returned HTTP {status}: {preview}"
        ));
    }
    let parsed: serde_json::Value = serde_json::from_str(&raw)
        .map_err(|e| format!("std::inference: invalid JSON response from {url}: {e}"))?;
    parsed
        .get("choices")
        .and_then(|c| c.get(0))
        .and_then(|c| c.get("message"))
        .and_then(|m| m.get("content"))
        .and_then(|s| s.as_str())
        .map(str::to_string)
        .ok_or_else(|| {
            format!("std::inference: response from {url} missing choices[0].message.content")
        })
}

/// Connects `std::inference` to an OpenAI-compatible HTTP chat-completions endpoint
/// (local llama.cpp/Ollama/vLLM or remote API). Scoped `with inference = [...]` replay
/// handlers still take precedence inside tests.
#[native]
#[effects(inference, net)]
fn connect_openai<'gc>(
    ctx: Ctx<'gc>,
    endpoint: String,
    api_key: String,
    default_model: Option<String>,
    timeout_ms: Option<i64>,
) -> Raisable<()> {
    #[cfg(feature = "http")]
    {
        let inner = || -> Result<(), String> {
            let url = build_openai_url(&endpoint)?;
            let model = default_model
                .filter(|m| !m.trim().is_empty())
                .unwrap_or_else(|| "default".to_string());
            let timeout = timeout_ms.unwrap_or(60_000).max(100) as u64;
            let host = ctx.fixture::<InferenceHost>();
            host.reconcile(depth(ctx));
            host.set_host_hook(move |call| {
                invoke_openai_http(&url, &api_key, &model, timeout, call)
            });
            Ok(())
        };
        inner().into()
    }
    #[cfg(not(feature = "http"))]
    {
        let _ = (ctx, endpoint, api_key, default_model, timeout_ms);
        Raisable::Raised("std::inference::connect_openai requires the native `http` feature".into())
    }
}

/// Disconnects any live backend installed by [`connect_openai`] or the embedder.
#[native]
#[effects(inference)]
fn disconnect_backend<'gc>(ctx: Ctx<'gc>) {
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(depth(ctx));
    host.clear_host_hook();
}

/// Returns `true` if a live inference backend hook is currently connected.
#[native]
fn has_live_backend<'gc>(ctx: Ctx<'gc>) -> bool {
    ctx.fixture::<InferenceHost>().has_host_hook()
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
// r[impl lina.fx.with] r[impl lina.fx.inference]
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
// r[impl lina.fx.with] r[impl lina.fx.inference]
#[native]
#[effects(inference)]
fn __fx_inference_pop<'gc>(ctx: Ctx<'gc>) {
    let d = depth(ctx);
    let host = ctx.fixture::<InferenceHost>();
    host.reconcile(d);
    host.pop_with();
}

#[cfg(all(test, feature = "http"))]
mod tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn openai_url_normalization_and_live_http_round_trip() {
        assert_eq!(
            build_openai_url("http://127.0.0.1:8080").unwrap(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert_eq!(
            build_openai_url("http://127.0.0.1:8080/v1").unwrap(),
            "http://127.0.0.1:8080/v1/chat/completions"
        );
        assert!(build_openai_url("ftp://bad").is_err());

        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let srv = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 4096];
            let n = s.read(&mut buf).unwrap();
            let req = String::from_utf8_lossy(&buf[..n]);
            assert!(req.contains("POST /v1/chat/completions"));
            assert!(
                req.to_ascii_lowercase()
                    .contains("authorization: bearer sk-test"),
                "missing bearer auth header in request: {req:?}"
            );
            let body = r#"{"choices":[{"message":{"content":"hello from live model"}}]}"#;
            let resp = format!(
                "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
                body.len(),
                body
            );
            s.write_all(resp.as_bytes()).unwrap();
        });
        let url = build_openai_url(&format!("http://{addr}")).unwrap();
        let call = InferenceCall {
            model: "default".into(),
            prompt: "hi".into(),
            system: String::new(),
            schema: None,
        };
        let out = invoke_openai_http(&url, "sk-test", "local-qwen", 5000, &call).unwrap();
        srv.join().unwrap();
        assert_eq!(out, "hello from live model");
    }
}
