use macros::{LinaStruct, native};
use std::time::Duration;
use ureq::Agent;
use vm::{Ctx, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::http");
    m.add(get);
    m.add(post);
    m.add(request);
    m.add(get_text);
    m.add_adt::<HttpServer>();
    m.add(serve_dir);
    m.add(stop);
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

// ── serve_dir: a tiny blocking static file server ─────────────────────────────

/// A running [`serve_dir`] server: `port` and `url` say where it listens. Stop it with
/// [`stop`]; it also stops when the VM ends.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct HttpServer {
    pub id: i64,
    pub port: i64,
    pub url: String,
}

struct ServerEntry {
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    addr: std::net::SocketAddr,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ServerEntry {
    fn shutdown(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        // Wake the blocking accept so the loop sees the flag.
        let _ = std::net::TcpStream::connect_timeout(&self.addr, Duration::from_millis(500));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

#[derive(Default)]
struct ServerHubInner {
    next_id: i64,
    servers: std::collections::HashMap<i64, ServerEntry>,
}

impl Drop for ServerHubInner {
    fn drop(&mut self) {
        for s in self.servers.values_mut() {
            s.shutdown();
        }
    }
}

#[derive(Default)]
pub(crate) struct ServerHub(std::cell::RefCell<ServerHubInner>);

fn content_type(path: &std::path::Path) -> &'static str {
    match path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase()).as_deref() {
        Some("html" | "htm") => "text/html; charset=utf-8",
        Some("js" | "mjs") => "text/javascript; charset=utf-8",
        Some("css") => "text/css; charset=utf-8",
        Some("json" | "map") => "application/json",
        Some("wasm") => "application/wasm",
        Some("svg") => "image/svg+xml",
        Some("png") => "image/png",
        Some("jpg" | "jpeg") => "image/jpeg",
        Some("gif") => "image/gif",
        Some("webp") => "image/webp",
        Some("ico") => "image/x-icon",
        Some("woff2") => "font/woff2",
        Some("woff") => "font/woff",
        Some("ttf") => "font/ttf",
        Some("otf") => "font/otf",
        Some("txt" | "md" | "lina" | "memex" | "typ") => "text/plain; charset=utf-8",
        Some("xml") => "application/xml",
        Some("pdf") => "application/pdf",
        Some("gz") => "application/gzip",
        _ => "application/octet-stream",
    }
}

fn percent_decode(s: &str) -> String {
    let b = s.as_bytes();
    let mut out = Vec::with_capacity(b.len());
    let mut i = 0;
    while i < b.len() {
        if b[i] == b'%' && i + 2 < b.len() {
            if let (Some(h), Some(l)) = ((b[i + 1] as char).to_digit(16), (b[i + 2] as char).to_digit(16)) {
                out.push((h * 16 + l) as u8);
                i += 3;
                continue;
            }
        }
        out.push(b[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

/// Maps a request target onto a file under `root`, refusing any `..` escape. A directory maps to
/// its `index.html`.
fn resolve_target(root: &std::path::Path, target: &str) -> Option<std::path::PathBuf> {
    let path = target.split(['?', '#']).next().unwrap_or("/");
    let decoded = percent_decode(path);
    let mut out = root.to_path_buf();
    for seg in decoded.split('/') {
        match seg {
            "" | "." => {}
            ".." => return None,
            s if s.contains('\\') || s.contains('\0') => return None,
            s => out.push(s),
        }
    }
    if out.is_dir() {
        out.push("index.html");
    }
    Some(out)
}

fn serve_one(root: &std::path::Path, mut stream: std::net::TcpStream) {
    use std::io::{BufRead, BufReader, Write};
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let Ok(clone) = stream.try_clone() else { return };
    let mut reader = BufReader::new(clone);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line).unwrap_or(0) == 0 {
        return;
    }
    // Read the headers, then drain any body (a POST we answer 405): closing
    // with unread request bytes would reset the client's connection.
    let mut body_len = 0usize;
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {
                if let Some((k, v)) = line.split_once(':')
                    && k.trim().eq_ignore_ascii_case("content-length")
                {
                    body_len = v.trim().parse().unwrap_or(0);
                }
            }
            Err(_) => return,
        }
    }
    if body_len > 0 {
        use std::io::Read;
        let _ = std::io::copy(&mut reader.by_ref().take(body_len.min(16 << 20) as u64), &mut std::io::sink());
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let head = method == "HEAD";
    let (status, ctype, body): (&str, &str, Vec<u8>) = if method != "GET" && !head {
        ("405 Method Not Allowed", "text/plain; charset=utf-8", b"method not allowed\n".to_vec())
    } else {
        match resolve_target(root, target) {
            None => ("403 Forbidden", "text/plain; charset=utf-8", b"forbidden\n".to_vec()),
            Some(file) => match std::fs::read(&file) {
                Ok(bytes) => ("200 OK", content_type(&file), bytes),
                Err(_) => ("404 Not Found", "text/plain; charset=utf-8", b"not found\n".to_vec()),
            },
        }
    };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        body.len()
    );
    let _ = stream.write_all(header.as_bytes());
    if !head {
        let _ = stream.write_all(&body);
    }
    let _ = stream.flush();
}

/// Serves the files under `dir` over plain HTTP on `127.0.0.1:port` (default: a free port) and
/// returns the running [`HttpServer`] at once; requests are answered on background threads. `GET`
/// and `HEAD` only, `Connection: close`, a directory answers with its `index.html`, and a path
/// with `..` is refused. For tests and local probes, not for production. Raises if `dir` is not a
/// directory or the port is taken.
///
/// ```lina
/// use std::http;
///
/// let srv = http::serve_dir(".")!;
/// let (status, _) = http::get(f"{srv.url}/no-such-file.txt", [])!; // 404
/// http::stop(srv)!;
/// ```
#[native]
#[effects(net, io)]
fn serve_dir<'gc>(ctx: Ctx<'gc>, dir: &str, port: Option<i64>) -> Raisable<HttpServer> {
    let inner = || -> Result<HttpServer, String> {
        let root = std::fs::canonicalize(dir).map_err(|e| format!("http::serve_dir {dir:?}: {e}"))?;
        if !root.is_dir() {
            return Err(format!("http::serve_dir {dir:?}: not a directory"));
        }
        let want = u16::try_from(port.unwrap_or(0))
            .map_err(|_| format!("http::serve_dir: bad port {}", port.unwrap_or(0)))?;
        let listener = std::net::TcpListener::bind(("127.0.0.1", want))
            .map_err(|e| format!("http::serve_dir: bind 127.0.0.1:{want}: {e}"))?;
        let addr = listener.local_addr().map_err(|e| format!("http::serve_dir: {e}"))?;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = stop.clone();
        let thread = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop_bg.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = conn {
                    let root = root.clone();
                    std::thread::spawn(move || serve_one(&root, stream));
                }
            }
        });
        let hub = ctx.fixture::<ServerHub>();
        let mut h = hub.0.borrow_mut();
        h.next_id += 1;
        let id = h.next_id;
        h.servers.insert(id, ServerEntry { stop, addr, thread: Some(thread) });
        let port = i64::from(addr.port());
        Ok(HttpServer { id, port, url: format!("http://127.0.0.1:{port}") })
    };
    inner().into()
}

/// Stops a server that [`serve_dir`] started and waits for its listener to close. Stopping a
/// server twice does nothing.
#[native]
#[effects(net)]
fn stop<'gc>(ctx: Ctx<'gc>, server: HttpServer) -> Raisable<()> {
    let entry = ctx.fixture::<ServerHub>().0.borrow_mut().servers.remove(&server.id);
    if let Some(mut e) = entry {
        e.shutdown();
    }
    Raisable::Ok(())
}
