use macros::native;
use std::time::Duration;
use ureq::Agent;
use vm::{api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::http");
    m.add(get);
    m.add(post);
    m.add(request);
    m.add(get_text);
}

fn build_agent(timeout_ms: Option<i64>) -> Agent {
    let timeout = match timeout_ms {
        Some(ms) => Duration::from_millis(ms.max(1) as u64),
        None => Duration::from_secs(30),
    };
    Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .build()
        .into()
}

fn parse_header(line: &str) -> Result<(&str, &str), String> {
    line.split_once(':')
        .map(|(k, v)| (k.trim(), v.trim()))
        .ok_or_else(|| format!("invalid header {line:?}: expected 'Name: Value'"))
}

fn exec_request(
    method: &str,
    url: &str,
    body: Option<&str>,
    headers: Vec<&str>,
    timeout_ms: Option<i64>,
) -> Result<(i64, String), String> {
    let agent = build_agent(timeout_ms);
    let upper = method.to_ascii_uppercase();
    let mut parsed_headers = Vec::with_capacity(headers.len());
    for h in headers {
        parsed_headers.push(parse_header(h)?);
    }

    let mut resp = match upper.as_str() {
        "GET" => {
            let mut req = agent.get(url);
            for (k, v) in parsed_headers {
                req = req.header(k, v);
            }
            req.call().map_err(|e| format!("http GET {url}: {e}"))?
        }
        "HEAD" => {
            let mut req = agent.head(url);
            for (k, v) in parsed_headers {
                req = req.header(k, v);
            }
            req.call().map_err(|e| format!("http HEAD {url}: {e}"))?
        }
        "DELETE" => {
            let mut req = agent.delete(url);
            for (k, v) in parsed_headers {
                req = req.header(k, v);
            }
            req.call().map_err(|e| format!("http DELETE {url}: {e}"))?
        }
        "POST" => {
            let mut req = agent.post(url);
            for (k, v) in parsed_headers {
                req = req.header(k, v);
            }
            req.send(body.unwrap_or(""))
                .map_err(|e| format!("http POST {url}: {e}"))?
        }
        "PUT" => {
            let mut req = agent.put(url);
            for (k, v) in parsed_headers {
                req = req.header(k, v);
            }
            req.send(body.unwrap_or(""))
                .map_err(|e| format!("http PUT {url}: {e}"))?
        }
        "PATCH" => {
            let mut req = agent.patch(url);
            for (k, v) in parsed_headers {
                req = req.header(k, v);
            }
            req.send(body.unwrap_or(""))
                .map_err(|e| format!("http PATCH {url}: {e}"))?
        }
        other => return Err(format!("unsupported HTTP method {other:?}")),
    };

    let status = resp.status().as_u16() as i64;
    let text = resp
        .body_mut()
        .read_to_string()
        .map_err(|e| format!("http read body {url}: {e}"))?;
    Ok((status, text))
}

/// Performs an HTTP GET request with optional `"Name: Value"` headers and optional `timeout_ms`
/// (default 30000 ms), returning `(status, body)`.
/// Non-2xx HTTP status codes are returned directly in `status` rather than raising; transport or
/// TLS failures raise.
#[native]
#[effects(net)]
fn get<'gc>(url: &str, headers: Vec<&str>, timeout_ms: Option<i64>) -> Raisable<(i64, String)> {
    exec_request("GET", url, None, headers, timeout_ms).into()
}

/// Performs an HTTP POST request with `body`, optional `"Name: Value"` headers, and optional
/// `timeout_ms` (default 30000 ms), returning `(status, body)`.
#[native]
#[effects(net)]
fn post<'gc>(
    url: &str,
    body: &str,
    headers: Vec<&str>,
    timeout_ms: Option<i64>,
) -> Raisable<(i64, String)> {
    exec_request("POST", url, Some(body), headers, timeout_ms).into()
}

/// Performs an HTTP request with `method` (`GET`, `POST`, `PUT`, `PATCH`, `DELETE`, `HEAD`),
/// `url`, `body`, `"Name: Value"` headers, and optional `timeout_ms` (default 30000 ms),
/// returning `(status, body)`.
#[native]
#[effects(net)]
fn request<'gc>(
    method: &str,
    url: &str,
    body: &str,
    headers: Vec<&str>,
    timeout_ms: Option<i64>,
) -> Raisable<(i64, String)> {
    exec_request(method, url, Some(body), headers, timeout_ms).into()
}

/// Performs an HTTP GET request and returns the response body when status is 2xx; raises otherwise.
#[native]
#[effects(net)]
fn get_text<'gc>(url: &str, headers: Vec<&str>, timeout_ms: Option<i64>) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let (status, body) = exec_request("GET", url, None, headers, timeout_ms)?;
        if !(200..300).contains(&status) {
            let preview: String = body.chars().take(160).collect();
            return Err(format!("http GET {url} returned status {status}: {preview}"));
        }
        Ok(body)
    };
    inner().into()
}
