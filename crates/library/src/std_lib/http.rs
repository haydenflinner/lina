use macros::{LinaStruct, native};
use std::collections::HashMap;
use std::time::Duration;
use ureq::Agent;
use vm::conversion::ByteBuf;
use vm::{Bytes, Ctx, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::http");
    m.add(get);
    m.add(post);
    m.add(request);
    m.add(get_text);
    m.add_adt::<HttpResponse>();
    m.add(get_bytes);
    m.add(request_bytes);
    m.add_adt::<HttpServer>();
    m.add_adt::<ServedRequest>();
    m.add(serve_dir);
    m.add(served);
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
    let headers: Vec<String> = headers.into_iter().map(str::to_string).collect();
    let (status, _, bytes) =
        exec_request_bytes(method, url, body.map(str::as_bytes), &headers, timeout_ms)?;
    let text = String::from_utf8(bytes).map_err(|e| {
        format!("http read body {url}: not UTF-8 ({e}); use http::get_bytes for binary bodies")
    })?;
    Ok((status, text))
}

/// The status, the response headers (names lower-cased; a repeated header's values joined with
/// `", "`) and the raw body bytes. No body-size cap: a binary download may be large.
fn exec_request_bytes(
    method: &str,
    url: &str,
    body: Option<&[u8]>,
    headers: &[String],
    timeout_ms: Option<i64>,
) -> Result<(i64, HashMap<String, String>, Vec<u8>), String> {
    let agent = build_agent(timeout_ms);
    let upper = method.to_ascii_uppercase();
    let mut parsed_headers = Vec::with_capacity(headers.len());
    for h in headers {
        parsed_headers.push(parse_header(h)?);
    }
    macro_rules! no_body {
        ($req:expr, $name:literal) => {{
            let mut req = $req;
            for (k, v) in &parsed_headers {
                req = req.header(*k, *v);
            }
            req.call().map_err(|e| format!("http {} {url}: {e}", $name))?
        }};
    }
    macro_rules! with_body {
        ($req:expr, $name:literal) => {{
            let mut req = $req;
            for (k, v) in &parsed_headers {
                req = req.header(*k, *v);
            }
            req.send(body.unwrap_or(b""))
                .map_err(|e| format!("http {} {url}: {e}", $name))?
        }};
    }
    let mut resp = match upper.as_str() {
        "GET" => no_body!(agent.get(url), "GET"),
        "HEAD" => no_body!(agent.head(url), "HEAD"),
        "DELETE" => no_body!(agent.delete(url), "DELETE"),
        "POST" => with_body!(agent.post(url), "POST"),
        "PUT" => with_body!(agent.put(url), "PUT"),
        "PATCH" => with_body!(agent.patch(url), "PATCH"),
        other => return Err(format!("unsupported HTTP method {other:?}")),
    };

    let status = resp.status().as_u16() as i64;
    let mut out_headers: HashMap<String, String> = HashMap::new();
    for (k, v) in resp.headers() {
        let v = String::from_utf8_lossy(v.as_bytes()).into_owned();
        out_headers
            .entry(k.as_str().to_ascii_lowercase())
            .and_modify(|cur| {
                cur.push_str(", ");
                cur.push_str(&v);
            })
            .or_insert(v);
    }
    let bytes = if upper == "HEAD" {
        Vec::new()
    } else {
        resp.body_mut()
            .with_config()
            .limit(u64::MAX)
            .read_to_vec()
            .map_err(|e| format!("http read body {url}: {e}"))?
    };
    Ok((status, out_headers, bytes))
}

/// One HTTP response with its body as raw bytes, from [`get_bytes`] or [`request_bytes`].
/// `headers` maps each lower-cased header name to its value (repeats joined with `", "`).
/// `status` is any status the server sent, `206` for a satisfied `Range` request among them.
#[derive(Debug, Clone, LinaStruct)]
pub struct HttpResponse {
    pub status: i64,
    pub headers: HashMap<String, String>,
    pub body: ByteBuf,
}

fn response(r: (i64, HashMap<String, String>, Vec<u8>)) -> HttpResponse {
    HttpResponse { status: r.0, headers: r.1, body: ByteBuf(r.2) }
}

/// Performs an HTTP GET request and returns the [`HttpResponse`] with the body as raw
/// [`Bytes`](std::bytes), every byte as sent: images, archives, Parquet column chunks. Pass a
/// `"Range: bytes=start-end"` header to fetch part of an object; the server answers `206` with
/// just those bytes. `headers` (`"Name: Value"` lines) and `timeout_ms` (default 30000 ms) are
/// optional. A non-2xx status is returned, not raised; a transport failure raises.
///
/// ```lina
/// use std::http;
///
/// let srv = http::serve_dir(".")!;
/// let r = http::get_bytes(f"{srv.url}/Cargo.toml", ["Range: bytes=0-6"])!;
/// // r.status == 206, r.body.len() == 7, r.headers["content-range"] starts "bytes 0-6/"
/// http::stop(srv)!;
/// ```
#[native]
#[effects(net)]
fn get_bytes<'gc>(
    url: &str,
    headers: Option<Vec<String>>,
    timeout_ms: Option<i64>,
) -> Raisable<HttpResponse> {
    exec_request_bytes("GET", url, None, &headers.unwrap_or_default(), timeout_ms)
        .map(response)
        .into()
}

/// Performs an HTTP request with `method` (`GET`, `HEAD`, `POST`, `PUT`, `PATCH`, `DELETE`) and
/// an optional raw `body` (`null` for none), and returns the [`HttpResponse`] with the body as
/// raw bytes. `headers` and `timeout_ms` (default 30000 ms) are optional. A `HEAD` response has
/// an empty body; read its `content-length` and `accept-ranges` headers.
///
/// ```lina
/// use std::http;
///
/// let srv = http::serve_dir(".")!;
/// let head = http::request_bytes("HEAD", f"{srv.url}/Cargo.toml", null)!;
/// // head.headers["accept-ranges"] == "bytes"
/// http::stop(srv)!;
/// ```
#[native]
#[effects(net)]
fn request_bytes<'gc>(
    method: &str,
    url: &str,
    body: Option<Bytes<'gc>>,
    headers: Option<Vec<String>>,
    timeout_ms: Option<i64>,
) -> Raisable<HttpResponse> {
    exec_request_bytes(
        method,
        url,
        body.as_ref().map(|b| b.as_slice()),
        &headers.unwrap_or_default(),
        timeout_ms,
    )
    .map(response)
    .into()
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

/// One request a [`serve_dir`] server answered, from [`served`]. `range` is the byte range it
/// sent (`"bytes=0-7"`) when it answered a `Range` request with `206`, else `null`; `bytes`
/// counts the body bytes it sent (`0` for `HEAD`).
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct ServedRequest {
    pub method: String,
    pub path: String,
    pub range: Option<String>,
    pub status: i64,
    pub bytes: i64,
}

type ServedLog = std::sync::Arc<std::sync::Mutex<Vec<ServedRequest>>>;

struct ServerEntry {
    log: ServedLog,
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

fn serve_one(root: &std::path::Path, mut stream: std::net::TcpStream, log: ServedLog) {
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
    let mut range: Option<String> = None;
    loop {
        let mut line = String::new();
        match reader.read_line(&mut line) {
            Ok(0) => break,
            Ok(_) if line == "\r\n" || line == "\n" => break,
            Ok(_) => {
                if let Some((k, v)) = line.split_once(':') {
                    if k.trim().eq_ignore_ascii_case("content-length") {
                        body_len = v.trim().parse().unwrap_or(0);
                    } else if k.trim().eq_ignore_ascii_case("range") {
                        range = Some(v.trim().to_string());
                    }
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
    let plain = "text/plain; charset=utf-8";
    let path = target.split(['?', '#']).next().unwrap_or("/").to_string();
    let mut extra = String::new();
    let mut sent_range = None;
    let (status, ctype, body): (&str, &str, Vec<u8>) = if method != "GET" && !head {
        ("405 Method Not Allowed", plain, b"method not allowed\n".to_vec())
    } else {
        match resolve_target(root, target) {
            None => ("403 Forbidden", plain, b"forbidden\n".to_vec()),
            Some(file) => match std::fs::metadata(&file) {
                Ok(meta) if meta.is_file() => {
                    let total = meta.len();
                    extra.push_str("Accept-Ranges: bytes\r\n");
                    match range.as_deref().map(|r| parse_range(r, total)) {
                        Some(Some(Ok((lo, hi)))) => match read_span(&file, lo, hi - lo + 1, head) {
                            Ok(bytes) => {
                                extra.push_str(&format!("Content-Range: bytes {lo}-{hi}/{total}\r\n"));
                                sent_range = Some(format!("bytes={lo}-{hi}"));
                                ("206 Partial Content", content_type(&file), bytes)
                            }
                            Err(_) => ("404 Not Found", plain, b"not found\n".to_vec()),
                        },
                        Some(Some(Err(()))) => {
                            extra.push_str(&format!("Content-Range: bytes */{total}\r\n"));
                            ("416 Range Not Satisfiable", plain, Vec::new())
                        }
                        // no Range header, or one this server ignores (several ranges)
                        _ => match read_span(&file, 0, total, head) {
                            Ok(bytes) => ("200 OK", content_type(&file), bytes),
                            Err(_) => ("404 Not Found", plain, b"not found\n".to_vec()),
                        },
                    }
                }
                _ => ("404 Not Found", plain, b"not found\n".to_vec()),
            },
        }
    };
    // `HEAD` reads nothing: its Content-Length is the length a GET would send.
    let length = if head && status.starts_with("200") {
        resolve_target(root, target)
            .and_then(|f| std::fs::metadata(f).ok())
            .map_or(0, |m| m.len() as usize)
    } else {
        body.len()
    };
    // Log before replying, so a client that has its answer also sees the entry.
    if let Ok(mut l) = log.lock() {
        l.push(ServedRequest {
            method: method.to_string(),
            path,
            range: sent_range,
            status: status.split(' ').next().and_then(|c| c.parse().ok()).unwrap_or(0),
            bytes: if head { 0 } else { body.len() as i64 },
        });
    }
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {length}\r\n{extra}Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
    );
    let _ = stream.write_all(header.as_bytes());
    if !head {
        let _ = stream.write_all(&body);
    }
    let _ = stream.flush();
}

/// `bytes=a-b`, `bytes=a-` or `bytes=-n` against a file of `total` bytes: `None` for a header
/// this server ignores (another unit, several ranges, bad syntax), `Some(Err)` for a range that
/// starts past the end, else the inclusive span clamped to the file.
fn parse_range(h: &str, total: u64) -> Option<Result<(u64, u64), ()>> {
    let spec = h.trim().strip_prefix("bytes=")?.trim();
    if spec.contains(',') {
        return None;
    }
    let (a, b) = spec.split_once('-')?;
    let (a, b) = (a.trim(), b.trim());
    let span = if a.is_empty() {
        let n: u64 = b.parse().ok()?;
        if n == 0 || total == 0 {
            return Some(Err(()));
        }
        (total.saturating_sub(n), total - 1)
    } else {
        let lo: u64 = a.parse().ok()?;
        let hi: u64 = if b.is_empty() { u64::MAX } else { b.parse().ok()? };
        if hi < lo {
            return None;
        }
        if lo >= total {
            return Some(Err(()));
        }
        (lo, hi.min(total - 1))
    };
    Some(Ok(span))
}

/// `len` bytes of `file` from `off` (none when `head`).
fn read_span(file: &std::path::Path, off: u64, len: u64, head: bool) -> std::io::Result<Vec<u8>> {
    use std::io::{Read, Seek, SeekFrom};
    if head {
        return Ok(Vec::new());
    }
    let mut f = std::fs::File::open(file)?;
    f.seek(SeekFrom::Start(off))?;
    let mut buf = Vec::with_capacity(len as usize);
    f.take(len).read_to_end(&mut buf)?;
    Ok(buf)
}

/// Serves the files under `dir` over plain HTTP on `127.0.0.1:port` (default: a free port) and
/// returns the running [`HttpServer`] at once; requests are answered on background threads. `GET`
/// and `HEAD` only, `Connection: close`, a directory answers with its `index.html`, and a path
/// with `..` is refused. A file answers a single `Range: bytes=...` request with `206 Partial
/// Content` (an object store's byte-range reads), and every file response carries
/// `Accept-Ranges: bytes`. [`served`] lists the requests answered. For tests and local probes,
/// not for production. Raises if `dir` is not a directory or the port is taken.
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
        let log: ServedLog = Default::default();
        let log_bg = log.clone();
        let thread = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop_bg.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = conn {
                    let root = root.clone();
                    let log = log_bg.clone();
                    std::thread::spawn(move || serve_one(&root, stream, log));
                }
            }
        });
        let hub = ctx.fixture::<ServerHub>();
        let mut h = hub.0.borrow_mut();
        h.next_id += 1;
        let id = h.next_id;
        h.servers.insert(id, ServerEntry { log, stop, addr, thread: Some(thread) });
        let port = i64::from(addr.port());
        Ok(HttpServer { id, port, url: format!("http://127.0.0.1:{port}") })
    };
    inner().into()
}

/// The requests a [`serve_dir`] server has answered so far, oldest first: how a test checks that
/// a reader sent only `Range` requests and how many bytes crossed the wire. With `clear` set,
/// the log empties after this read. A stopped server has no log.
///
/// ```lina
/// use std::http;
///
/// let srv = http::serve_dir(".")!;
/// http::get_bytes(f"{srv.url}/Cargo.toml", ["Range: bytes=0-3"])!;
/// let log = http::served(srv, true);
/// // log[0].status == 206, log[0].range == "bytes=0-3", log[0].bytes == 4
/// http::stop(srv)!;
/// ```
#[native]
#[effects(net)]
fn served<'gc>(ctx: Ctx<'gc>, server: HttpServer, clear: Option<bool>) -> Vec<ServedRequest> {
    let hub = ctx.fixture::<ServerHub>();
    let h = hub.0.borrow();
    let Some(entry) = h.servers.get(&server.id) else {
        return Vec::new();
    };
    let Ok(mut log) = entry.log.lock() else {
        return Vec::new();
    };
    if clear.unwrap_or(false) {
        std::mem::take(&mut *log)
    } else {
        log.clone()
    }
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
