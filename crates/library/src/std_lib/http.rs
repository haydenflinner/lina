use macros::{LinaStruct, native};
use std::collections::HashMap;
use std::time::Duration;
use ureq::Agent;
use vm::conversion::ByteBuf;
use vm::{Bytes, Ctx, Val, api::Api, conversion::Raisable};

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
    m.add_adt::<HttpListener>();
    m.add_adt::<HttpRequest>();
    m.add(listen);
    m.add(accept);
    m.add(reply);
    m.add(stream);
    m.add(send);
    m.add(flush);
    m.add(finish);
    m.add(unlisten);
    m.glyph("listen", "👂");
    m.glyph("send", "📨");
    m.glyph("stop", "🛑");
}

/// The address to bind: `host` or loopback. `"0.0.0.0"` (or `"::"`) takes connections from the
/// LAN as well.
fn bind_host(host: &Option<String>) -> String {
    match host.as_deref().map(str::trim) {
        None | Some("") => "127.0.0.1".to_string(),
        Some(h) => h.trim_start_matches('[').trim_end_matches(']').to_string(),
    }
}

/// The URL a local client uses to reach a server bound to `host`: a wildcard bind is reached on
/// loopback, and an IPv6 literal goes in brackets.
fn local_url(host: &str, port: u16) -> String {
    match host {
        "0.0.0.0" => format!("http://127.0.0.1:{port}"),
        "::" => format!("http://[::1]:{port}"),
        h if h.contains(':') => format!("http://[{h}]:{port}"),
        h => format!("http://{h}:{port}"),
    }
}

/// `"Name: Value"` lines as checked pairs: raises on a line with no `:`, an empty name, or a
/// CR/LF in either part (that would split the response).
fn header_pairs(lines: Option<Vec<String>>, who: &str) -> Result<Vec<(String, String)>, String> {
    let mut out = Vec::new();
    for h in lines.unwrap_or_default() {
        let (k, v) = parse_header(&h)?;
        if k.is_empty() || k.contains(['\r', '\n', ' ']) || v.contains(['\r', '\n']) {
            return Err(format!("{who}: bad header {h:?}"));
        }
        out.push((k.to_string(), v.to_string()));
    }
    Ok(out)
}

fn build_agent(timeout_ms: Option<i64>) -> Agent {
    let timeout = match timeout_ms {
        Some(ms) => Duration::from_millis(ms.max(1) as u64),
        None => Duration::from_secs(30),
    };
    Agent::config_builder()
        .timeout_global(Some(timeout))
        .http_status_as_error(false)
        .allow_non_standard_methods(true)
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
    let upper = method.trim().to_ascii_uppercase();
    if upper.is_empty() {
        return Err("unsupported HTTP method \"\"".into());
    }
    let http_method = ureq::http::Method::from_bytes(upper.as_bytes())
        .map_err(|_| format!("invalid HTTP method {method:?}"))?;
    let mut parsed_headers = Vec::with_capacity(headers.len());
    for h in headers {
        parsed_headers.push(parse_header(h)?);
    }
    let mut builder = ureq::http::Request::builder().method(http_method).uri(url);
    for (k, v) in &parsed_headers {
        builder = builder.header(*k, *v);
    }
    let effective_body = match body {
        Some(b)
            if b.is_empty()
                && matches!(
                    upper.as_str(),
                    "GET" | "HEAD" | "DELETE" | "OPTIONS" | "TRACE"
                ) =>
        {
            None
        }
        other => other,
    };
    let mut resp = match effective_body {
        Some(b) => {
            let req = builder
                .body(b)
                .map_err(|e| format!("http {upper} {url}: {e}"))?;
            agent
                .run(req)
                .map_err(|e| format!("http {upper} {url}: {e}"))?
        }
        None => {
            let req = builder
                .body(())
                .map_err(|e| format!("http {upper} {url}: {e}"))?;
            agent
                .run(req)
                .map_err(|e| format!("http {upper} {url}: {e}"))?
        }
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
    HttpResponse {
        status: r.0,
        headers: r.1,
        body: ByteBuf(r.2),
    }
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

/// Performs an HTTP request with any valid RFC 9110 / WebDAV `method` (`GET`, `HEAD`,
/// `POST`, `PUT`, `PATCH`, `DELETE`, `OPTIONS`, `PROPFIND`, `REPORT`, `MKCOL`, etc.) and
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

/// Performs an HTTP request with any valid RFC 9110 / WebDAV `method` (`GET`, `POST`, `PUT`,
/// `PATCH`, `DELETE`, `HEAD`, `PROPFIND`, `REPORT`, etc.), `url`, `body`, `"Name: Value"`
/// headers, and optional `timeout_ms` (default 30000 ms), returning `(status, body)`.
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
            return Err(format!(
                "http GET {url} returned status {status}: {preview}"
            ));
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

/// The address that reaches a listener on `addr`: a wildcard bind is reached on loopback.
pub(crate) fn wake_addr(addr: std::net::SocketAddr) -> std::net::SocketAddr {
    let mut a = addr;
    if a.ip().is_unspecified() {
        a.set_ip(if a.is_ipv4() {
            std::net::Ipv4Addr::LOCALHOST.into()
        } else {
            std::net::Ipv6Addr::LOCALHOST.into()
        });
    }
    a
}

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
        let _ =
            std::net::TcpStream::connect_timeout(&wake_addr(self.addr), Duration::from_millis(500));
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
    match path
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.to_ascii_lowercase())
        .as_deref()
    {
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
            if let (Some(h), Some(l)) = (
                (b[i + 1] as char).to_digit(16),
                (b[i + 2] as char).to_digit(16),
            ) {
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
    // A clean URL, the way Cloudflare and most static hosts serve a build:
    // `/ledger` answers with `ledger.html` when there is no `ledger` file, and
    // before a `ledger/` folder (a trailing slash asks for the folder).
    if !decoded.ends_with('/') && !out.is_file() && out.extension().is_none() {
        let html = out.with_extension("html");
        if html.is_file() {
            return Some(html);
        }
    }
    if out.is_dir() {
        out.push("index.html");
    }
    Some(out)
}

fn serve_one(
    root: &std::path::Path,
    fallback: Option<&std::path::Path>,
    mut stream: std::net::TcpStream,
    log: ServedLog,
    headers: &str,
) {
    use std::io::{BufRead, BufReader, Write};
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let Ok(clone) = stream.try_clone() else {
        return;
    };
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
        let _ = std::io::copy(
            &mut reader.by_ref().take(body_len.min(16 << 20) as u64),
            &mut std::io::sink(),
        );
    }
    let mut parts = request_line.split_whitespace();
    let method = parts.next().unwrap_or("");
    let target = parts.next().unwrap_or("/");
    let head = method == "HEAD";
    let plain = "text/plain; charset=utf-8";
    let path = target.split(['?', '#']).next().unwrap_or("/").to_string();
    let mut extra = String::new();
    let mut sent_range = None;
    // An SPA's router owns every path that is not a file: those answer with the fallback.
    let chosen = resolve_target(root, target).map(|f| match fallback {
        Some(fb) if !f.is_file() => fb.to_path_buf(),
        _ => f,
    });
    let (status, ctype, body): (&str, &str, Vec<u8>) = if method != "GET" && !head {
        (
            "405 Method Not Allowed",
            plain,
            b"method not allowed\n".to_vec(),
        )
    } else {
        match chosen.clone() {
            None => ("403 Forbidden", plain, b"forbidden\n".to_vec()),
            Some(file) => match std::fs::metadata(&file) {
                Ok(meta) if meta.is_file() => {
                    let total = meta.len();
                    extra.push_str("Accept-Ranges: bytes\r\n");
                    match range.as_deref().map(|r| parse_range(r, total)) {
                        Some(Some(Ok((lo, hi)))) => match read_span(&file, lo, hi - lo + 1, head) {
                            Ok(bytes) => {
                                extra.push_str(&format!(
                                    "Content-Range: bytes {lo}-{hi}/{total}\r\n"
                                ));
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
        chosen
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
            status: status
                .split(' ')
                .next()
                .and_then(|c| c.parse().ok())
                .unwrap_or(0),
            bytes: if head { 0 } else { body.len() as i64 },
        });
    }
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {ctype}\r\nContent-Length: {length}\r\n{extra}{headers}Cache-Control: no-store\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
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
        let hi: u64 = if b.is_empty() {
            u64::MAX
        } else {
            b.parse().ok()?
        };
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
/// `Accept-Ranges: bytes`. A path with no extension and no file of its own answers with the
/// `.html` file of that name (`/ledger` serves `ledger.html`), as a static host serves a site
/// build. `headers` (`"Name: Value"` lines, optional) go on every response, such as the site's
/// `Content-Security-Policy`. `fallback` (optional) names a file under `dir`, such as
/// `"index.html"`: a `GET` or `HEAD` for a path with no file answers `200` with that file, the way
/// a single-page app's router expects. `host` (optional, default `"127.0.0.1"`) is the address to
/// bind; `"0.0.0.0"` serves the LAN too, and `url` then names loopback. [`served`] lists the
/// requests answered. For tests and local probes, not for production. Raises if `dir` is not a
/// directory, `fallback` is not a file under it, the port is taken or a header line has no `:`.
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
fn serve_dir<'gc>(
    ctx: Ctx<'gc>,
    dir: &str,
    port: Option<i64>,
    headers: Option<Vec<String>>,
    fallback: Option<String>,
    host: Option<String>,
) -> Raisable<HttpServer> {
    let inner = || -> Result<HttpServer, String> {
        let mut extra = String::new();
        for (k, v) in header_pairs(headers, "http::serve_dir")? {
            extra.push_str(&format!("{k}: {v}\r\n"));
        }
        let extra = std::sync::Arc::new(extra);
        let root =
            std::fs::canonicalize(dir).map_err(|e| format!("http::serve_dir {dir:?}: {e}"))?;
        if !root.is_dir() {
            return Err(format!("http::serve_dir {dir:?}: not a directory"));
        }
        let fallback = match fallback.as_deref() {
            None | Some("") => None,
            Some(f) => {
                let fb = resolve_target(&root, f)
                    .filter(|p| p.is_file())
                    .ok_or_else(|| {
                        format!("http::serve_dir: fallback {f:?} is not a file under {dir:?}")
                    })?;
                Some(fb)
            }
        };
        let want = u16::try_from(port.unwrap_or(0))
            .map_err(|_| format!("http::serve_dir: bad port {}", port.unwrap_or(0)))?;
        let bind = bind_host(&host);
        let listener = std::net::TcpListener::bind((bind.as_str(), want))
            .map_err(|e| format!("http::serve_dir: bind {bind}:{want}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("http::serve_dir: {e}"))?;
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
                    let extra = extra.clone();
                    let fallback = fallback.clone();
                    std::thread::spawn(move || {
                        serve_one(&root, fallback.as_deref(), stream, log, &extra)
                    });
                }
            }
        });
        let hub = ctx.fixture::<ServerHub>();
        let mut h = hub.0.borrow_mut();
        h.next_id += 1;
        let id = h.next_id;
        h.servers.insert(
            id,
            ServerEntry {
                log,
                stop,
                addr,
                thread: Some(thread),
            },
        );
        Ok(HttpServer {
            id,
            port: i64::from(addr.port()),
            url: local_url(&bind, addr.port()),
        })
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
    let entry = ctx
        .fixture::<ServerHub>()
        .0
        .borrow_mut()
        .servers
        .remove(&server.id);
    if let Some(mut e) = entry {
        e.shutdown();
    }
    Raisable::Ok(())
}

// ── listen / accept / reply: a request server a script answers itself ────────

/// A running [`listen`] server: `port` and `url` say where it listens. Stop it with
/// [`unlisten`]; it also stops when the VM ends.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct HttpListener {
    pub id: i64,
    pub port: i64,
    pub url: String,
}

/// One request that [`accept`] took off a [`listen`] server. `path` has no query; `query` is
/// the text after `?` ("" when none). `headers` are keyed by lower-case name. `body` is the
/// request body as text (invalid UTF-8 is replaced). `body_bytes` holds the exact raw request
/// body bytes as [`Bytes`](std::bytes), with no UTF-8 decoding or lossy replacement. `read_ms`
/// is how long the body took to arrive after the headers (`0` with no body): a slow uplink shows
/// here. Answer it once with [`reply`] or [`stream`].
// r[impl http.binary.request-body]
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct HttpRequest {
    pub id: i64,
    pub server: i64,
    pub method: String,
    pub path: String,
    pub query: String,
    pub headers: HashMap<String, String>,
    pub body: String,
    pub body_bytes: ByteBuf,
    pub read_ms: i64,
}

struct Incoming {
    method: String,
    target: String,
    headers: HashMap<String, String>,
    body: Vec<u8>,
    read_ms: i64,
    stream: std::net::TcpStream,
}

/// A request answered by [`stream`]: a writer thread drains `tx` onto its connection, so a slow
/// client never blocks the script.
struct StreamOut {
    tx: std::sync::mpsc::SyncSender<Vec<u8>>,
    /// How many chunks [`send`] queued; [`flush`] waits until the writer reports as many.
    queued: u64,
    progress: std::sync::Arc<WriterProgress>,
}

/// What the writer thread of one streamed reply has done, for [`flush`] to wait on.
#[derive(Default)]
struct WriterProgress {
    state: std::sync::Mutex<Written>,
    changed: std::sync::Condvar,
}

#[derive(Default, Clone, Copy)]
struct Written {
    chunks: u64,
    failed: bool,
}

/// How many chunks [`send`] queues for one streamed reply before it reports the client as too
/// slow.
const STREAM_QUEUE: usize = 256;

struct ListenerEntry {
    rx: std::sync::mpsc::Receiver<Incoming>,
    pending: HashMap<i64, (String, std::net::TcpStream)>,
    streams: HashMap<i64, StreamOut>,
    next_req: i64,
    stop: std::sync::Arc<std::sync::atomic::AtomicBool>,
    addr: std::net::SocketAddr,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ListenerEntry {
    fn shutdown(&mut self) {
        self.stop.store(true, std::sync::atomic::Ordering::SeqCst);
        let _ =
            std::net::TcpStream::connect_timeout(&wake_addr(self.addr), Duration::from_millis(500));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
        self.pending.clear();
        self.streams.clear();
    }
}

#[derive(Default)]
struct ListenerHubInner {
    next_id: i64,
    listeners: HashMap<i64, ListenerEntry>,
}

impl Drop for ListenerHubInner {
    fn drop(&mut self) {
        for l in self.listeners.values_mut() {
            l.shutdown();
        }
    }
}

#[derive(Default)]
pub(crate) struct ListenerHub(std::cell::RefCell<ListenerHubInner>);

/// Maximum incoming request body size for [`listen`] / [`accept`] (64 MiB).
const MAX_REQUEST_BODY_BYTES: usize = 64 << 20;

/// Reads one request (line, headers, a body of `Content-Length` bytes up to 64 MiB).
fn read_request(stream: std::net::TcpStream) -> Option<Incoming> {
    use std::io::{BufRead, BufReader, Read};
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let mut reader = BufReader::new(stream.try_clone().ok()?);
    let mut line = String::new();
    if reader.read_line(&mut line).ok()? == 0 {
        return None;
    }
    let mut parts = line.split_whitespace();
    let method = parts.next()?.to_string();
    let target = parts.next().unwrap_or("/").to_string();
    let mut headers = HashMap::new();
    loop {
        let mut h = String::new();
        match reader.read_line(&mut h) {
            Ok(0) => break,
            Ok(_) if h == "\r\n" || h == "\n" => break,
            Ok(_) => {
                if let Some((k, v)) = h.split_once(':') {
                    headers.insert(k.trim().to_ascii_lowercase(), v.trim().to_string());
                }
            }
            Err(_) => return None,
        }
    }
    let len: usize = headers
        .get("content-length")
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    if len > MAX_REQUEST_BODY_BYTES {
        return None;
    }
    let mut body = vec![0u8; len];
    let started = std::time::Instant::now();
    if !body.is_empty() && reader.read_exact(&mut body).is_err() {
        return None;
    }
    let read_ms = started.elapsed().as_millis() as i64;
    Some(Incoming {
        method,
        target,
        headers,
        body,
        read_ms,
        stream,
    })
}

/// Listens for HTTP requests on `host:port` and returns the [`HttpListener`] at once. `port`
/// defaults to a free port and `host` to `"127.0.0.1"`; `"0.0.0.0"` takes requests from the LAN
/// too (a phone posting to a relay on the laptop), and `url` then names loopback. Connections are
/// read on background threads; the script takes each request with [`accept`] and answers it with
/// [`reply`] (or [`stream`]), one at a time, on its own thread. This is how a Lina script offers a
/// small local API (a test harness's control port, a dev bridge). Not for production. Raises if
/// the port is taken.
///
/// ```lina
/// use std::http;
///
/// let l = http::listen()!;
/// // elsewhere: curl -d 'hi' {l.url}/echo
/// match http::accept(l, 5000) {
///     null => {},
///     r => { http::reply(r!, 200, r!.body)!; },
/// }
/// http::unlisten(l)!;
/// ```
#[native]
#[effects(net)]
fn listen<'gc>(ctx: Ctx<'gc>, port: Option<i64>, host: Option<String>) -> Raisable<HttpListener> {
    let inner = || -> Result<HttpListener, String> {
        let want = u16::try_from(port.unwrap_or(0))
            .map_err(|_| format!("http::listen: bad port {}", port.unwrap_or(0)))?;
        let bind = bind_host(&host);
        let listener = std::net::TcpListener::bind((bind.as_str(), want))
            .map_err(|e| format!("http::listen: bind {bind}:{want}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("http::listen: {e}"))?;
        let stop = std::sync::Arc::new(std::sync::atomic::AtomicBool::new(false));
        let stop_bg = stop.clone();
        let (tx, rx) = std::sync::mpsc::channel::<Incoming>();
        let thread = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop_bg.load(std::sync::atomic::Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = conn {
                    let tx = tx.clone();
                    std::thread::spawn(move || {
                        if let Some(req) = read_request(stream) {
                            let _ = tx.send(req);
                        }
                    });
                }
            }
        });
        let hub = ctx.fixture::<ListenerHub>();
        let mut h = hub.0.borrow_mut();
        h.next_id += 1;
        let id = h.next_id;
        h.listeners.insert(
            id,
            ListenerEntry {
                rx,
                pending: HashMap::new(),
                streams: HashMap::new(),
                next_req: 0,
                stop,
                addr,
                thread: Some(thread),
            },
        );
        Ok(HttpListener {
            id,
            port: i64::from(addr.port()),
            url: local_url(&bind, addr.port()),
        })
    };
    inner().into()
}

/// Waits up to `timeout_ms` (default 1000 ms) for the next request on a [`listen`] server and
/// returns it, or `null` when none came in time or the server is stopped.
#[native]
#[effects(net)]
fn accept<'gc>(
    ctx: Ctx<'gc>,
    server: HttpListener,
    timeout_ms: Option<i64>,
) -> Option<HttpRequest> {
    let hub = ctx.fixture::<ListenerHub>();
    let mut h = hub.0.borrow_mut();
    let entry = h.listeners.get_mut(&server.id)?;
    let wait = Duration::from_millis(timeout_ms.unwrap_or(1000).max(0) as u64);
    let inc = entry.rx.recv_timeout(wait).ok()?;
    entry.next_req += 1;
    let id = entry.next_req;
    let (path, query) = match inc.target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (inc.target.clone(), String::new()),
    };
    entry.pending.insert(id, (inc.method.clone(), inc.stream));
    let body = String::from_utf8_lossy(&inc.body).into_owned();
    let body_bytes = ByteBuf(inc.body);
    Some(HttpRequest {
        id,
        server: server.id,
        method: inc.method,
        path: percent_decode(&path),
        query,
        headers: inc.headers,
        body,
        body_bytes,
        read_ms: inc.read_ms,
    })
}

fn reason_phrase(status: i64) -> &'static str {
    match status {
        200 => "OK",
        201 => "Created",
        202 => "Accepted",
        204 => "No Content",
        206 => "Partial Content",
        301 => "Moved Permanently",
        302 => "Found",
        304 => "Not Modified",
        400 => "Bad Request",
        401 => "Unauthorized",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        409 => "Conflict",
        413 => "Content Too Large",
        415 => "Unsupported Media Type",
        429 => "Too Many Requests",
        500 => "Internal Server Error",
        502 => "Bad Gateway",
        503 => "Service Unavailable",
        _ => "",
    }
}

/// The status line and headers of a reply. `length` is `None` for a streamed body, which ends
/// when the connection closes. A header in `extra` replaces the default of the same name
/// (`Cache-Control: no-store`, `Content-Type`); `Content-Length`, `Connection` and
/// `Transfer-Encoding` stay this server's own.
fn reply_head(
    status: i64,
    ctype: &str,
    length: Option<usize>,
    extra: &[(String, String)],
) -> String {
    let has = |name: &str| extra.iter().any(|(k, _)| k.eq_ignore_ascii_case(name));
    let mut head = format!("HTTP/1.1 {status} {}\r\n", reason_phrase(status));
    if !has("content-type") {
        head.push_str(&format!("Content-Type: {ctype}\r\n"));
    }
    // 204 and 304 carry no body, so no length either (RFC 9110 §8.6).
    if let Some(n) = length.filter(|_| status != 204 && status != 304) {
        head.push_str(&format!("Content-Length: {n}\r\n"));
    }
    if !has("cache-control") {
        head.push_str("Cache-Control: no-store\r\n");
    }
    for (k, v) in extra {
        let own = ["content-length", "connection", "transfer-encoding"];
        if !own.iter().any(|o| k.eq_ignore_ascii_case(o)) {
            head.push_str(&format!("{k}: {v}\r\n"));
        }
    }
    head.push_str("Connection: close\r\n\r\n");
    head
}

/// The bytes of a reply body given as `str` or [`Bytes`](std::bytes).
fn body_bytes<'gc>(body: Val<'gc>, who: &str) -> Result<Vec<u8>, String> {
    if let Some(s) = body.as_str() {
        return Ok(s.as_str().as_bytes().to_vec());
    }
    if let Some(b) = body.as_bytes() {
        return Ok(b.as_slice().to_vec());
    }
    Err(format!("{who}: the body must be a str or Bytes"))
}

/// Takes the open connection of an accepted request off its server, with the request's method.
fn take_pending<'gc>(
    ctx: Ctx<'gc>,
    req: &HttpRequest,
    who: &str,
) -> Result<(String, std::net::TcpStream), String> {
    let hub = ctx.fixture::<ListenerHub>();
    let mut h = hub.0.borrow_mut();
    let entry = h
        .listeners
        .get_mut(&req.server)
        .ok_or(format!("{who}: the server is stopped"))?;
    entry
        .pending
        .remove(&req.id)
        .ok_or(format!("{who}: the request was answered already"))
}

/// Answers a request from [`accept`] with `status` and `body`, then closes the connection.
/// `body` is a `str` or [`Bytes`](std::bytes) (an image, a decoded frame). `content_type`
/// defaults to `application/json`. `headers` (`"Name: Value"` lines, optional) go on the reply,
/// such as `Access-Control-Allow-Origin: *` for a page on another origin; a `Content-Type` or
/// `Cache-Control` line there replaces the default (`Cache-Control: no-store`). A reply to a
/// `HEAD` request sends the headers and the `Content-Length` but no body; a `204` or `304` reply
/// sends no body and no `Content-Length`. Raises when the request
/// was answered already, its server is stopped, or a header line is malformed.
///
/// ```lina
/// use std::http;
///
/// let l = http::listen()!;
/// match http::accept(l, 50) {
///     null => {},
///     r => {
///         http::reply(r!, 200, "{\"ok\":true}", null, ["Access-Control-Allow-Origin: *"])!;
///     },
/// }
/// http::unlisten(l)!;
/// ```
#[native]
#[effects(net)]
fn reply<'gc>(
    ctx: Ctx<'gc>,
    req: HttpRequest,
    status: i64,
    body: Val<'gc>,
    content_type: Option<String>,
    headers: Option<Vec<String>>,
) -> Raisable<()> {
    use std::io::Write;
    let inner = || -> Result<(), String> {
        let extra = header_pairs(headers, "http::reply")?;
        let bytes = body_bytes(body, "http::reply")?;
        let (method, mut stream) = take_pending(ctx, &req, "http::reply")?;
        let ctype = content_type.unwrap_or_else(|| "application/json".into());
        let head = reply_head(status, &ctype, Some(bytes.len()), &extra);
        stream
            .write_all(head.as_bytes())
            .map_err(|e| format!("http::reply: {e}"))?;
        if method != "HEAD" && status != 204 && status != 304 {
            stream
                .write_all(&bytes)
                .map_err(|e| format!("http::reply: {e}"))?;
        }
        let _ = stream.flush();
        Ok(())
    };
    inner().into()
}

/// Starts a streamed answer to a request from [`accept`]: it sends `status` and the headers now,
/// with no `Content-Length`, and keeps the connection open for [`send`] until [`finish`]. This is
/// a Server-Sent Events feed (`content_type` `"text/event-stream"`, then `send(req, "data:
/// ...\n\n")` per event) or any body that grows over time. `content_type` defaults to
/// `text/event-stream`; `headers` work as in [`reply`]. Chunks are written on a thread of the
/// request's own, so a slow client never blocks the script. Raises when the request was answered
/// already or its server is stopped.
///
/// ```lina
/// use std::http;
///
/// let l = http::listen()!;
/// // elsewhere: curl -N {l.url}/events
/// match http::accept(l, 50) {
///     null => {},
///     r => {
///         http::stream(r!, 200)!;
///         http::send(r!, "data: {\"n\":1}\n\n");
///         http::finish(r!);
///     },
/// }
/// http::unlisten(l)!;
/// ```
#[native]
#[effects(net)]
fn stream<'gc>(
    ctx: Ctx<'gc>,
    req: HttpRequest,
    status: i64,
    content_type: Option<String>,
    headers: Option<Vec<String>>,
) -> Raisable<()> {
    use std::io::Write;
    let inner = || -> Result<(), String> {
        let extra = header_pairs(headers, "http::stream")?;
        let (_, mut conn) = take_pending(ctx, &req, "http::stream")?;
        let ctype = content_type.unwrap_or_else(|| "text/event-stream".into());
        let head = reply_head(status, &ctype, None, &extra);
        conn.write_all(head.as_bytes())
            .map_err(|e| format!("http::stream: {e}"))?;
        let _ = conn.flush();
        // A client that stops reading fails the writer after this long, which ends its thread.
        let _ = conn.set_write_timeout(Some(Duration::from_secs(10)));
        let (tx, rx) = std::sync::mpsc::sync_channel::<Vec<u8>>(STREAM_QUEUE);
        let progress = std::sync::Arc::new(WriterProgress::default());
        let report = progress.clone();
        std::thread::spawn(move || {
            for chunk in rx {
                let ok = conn.write_all(&chunk).and_then(|_| conn.flush()).is_ok();
                let mut w = report.state.lock().unwrap_or_else(|e| e.into_inner());
                if ok {
                    w.chunks += 1;
                } else {
                    w.failed = true;
                }
                report.changed.notify_all();
                if !ok {
                    break;
                }
            }
            let _ = conn.shutdown(std::net::Shutdown::Both);
        });
        let hub = ctx.fixture::<ListenerHub>();
        let mut h = hub.0.borrow_mut();
        let entry = h
            .listeners
            .get_mut(&req.server)
            .ok_or("http::stream: the server is stopped")?;
        entry.streams.insert(
            req.id,
            StreamOut {
                tx,
                queued: 0,
                progress,
            },
        );
        Ok(())
    };
    inner().into()
}

/// Queues `chunk` (`str` or [`Bytes`](std::bytes)) on a reply that [`stream`] started and
/// returns `true`. Returns `false`, and sends nothing, when the client has gone, the reply is
/// finished, or the client has fallen 256 chunks behind; the script then calls [`finish`] and
/// drops the client. Never blocks and never raises on a dead client: a broadcast loop over many
/// feeds keeps going. A chunk that is neither `str` nor `Bytes` is not sent (`false`).
#[native]
#[effects(net)]
fn send<'gc>(ctx: Ctx<'gc>, req: HttpRequest, chunk: Val<'gc>) -> bool {
    let Ok(bytes) = body_bytes(chunk, "http::send") else {
        return false;
    };
    let hub = ctx.fixture::<ListenerHub>();
    let mut h = hub.0.borrow_mut();
    let Some(entry) = h.listeners.get_mut(&req.server) else {
        return false;
    };
    let Some(out) = entry.streams.get_mut(&req.id) else {
        return false;
    };
    match out.tx.try_send(bytes) {
        Ok(()) => {
            out.queued += 1;
            true
        }
        Err(std::sync::mpsc::TrySendError::Full(_)) => false,
        Err(std::sync::mpsc::TrySendError::Disconnected(_)) => {
            entry.streams.remove(&req.id);
            false
        }
    }
}

/// Waits until the writer of a reply that [`stream`] started has written every chunk that
/// [`send`] queued. Returns `true` when it has, and `false` when the client has gone (a write
/// failed) or the reply is finished; a gone client is then dropped as [`send`] drops it. Raises
/// when the client has not taken the queued chunks within `timeout_ms`. Use it for backpressure,
/// to wait for a slow client instead of losing chunks, or to know the bytes reached the socket
/// before the next step.
///
/// ```lina
/// use std::http;
///
/// let l = http::listen()!;
/// match http::accept(l, 50) {
///     null => {},
///     r => {
///         http::stream(r!, 200)!;
///         for n in 0..3 {
///             if !(http::send(r!, f"data: {n}\n\n") && http::flush(r!, 5000)!) { break; }
///         }
///         http::finish(r!);
///     },
/// }
/// http::unlisten(l)!;
/// ```
#[native]
#[effects(net)]
fn flush<'gc>(ctx: Ctx<'gc>, req: HttpRequest, timeout_ms: i64) -> Raisable<bool> {
    let inner = || -> Result<bool, String> {
        let (queued, progress) = {
            let hub = ctx.fixture::<ListenerHub>();
            let h = hub.0.borrow();
            let Some(out) = h.listeners.get(&req.server).and_then(|e| e.streams.get(&req.id)) else {
                return Ok(false);
            };
            (out.queued, out.progress.clone())
        };
        let wait = Duration::from_millis(timeout_ms.max(0) as u64);
        let guard = progress.state.lock().unwrap_or_else(|e| e.into_inner());
        let (w, _) = progress
            .changed
            .wait_timeout_while(guard, wait, |w| !w.failed && w.chunks < queued)
            .unwrap_or_else(|e| e.into_inner());
        let w = *w;
        if w.failed {
            let hub = ctx.fixture::<ListenerHub>();
            if let Some(entry) = hub.0.borrow_mut().listeners.get_mut(&req.server) {
                entry.streams.remove(&req.id);
            }
            return Ok(false);
        }
        if w.chunks < queued {
            return Err(format!(
                "http::flush: the client took {} of {queued} chunks in {timeout_ms} ms",
                w.chunks
            ));
        }
        Ok(true)
    };
    inner().into()
}

/// Ends a reply that [`stream`] started: the chunks already queued are written and then the
/// connection closes. Finishing a reply twice, or one whose client has gone, does nothing.
#[native]
#[effects(net)]
fn finish<'gc>(ctx: Ctx<'gc>, req: HttpRequest) {
    let hub = ctx.fixture::<ListenerHub>();
    let mut h = hub.0.borrow_mut();
    if let Some(entry) = h.listeners.get_mut(&req.server) {
        entry.streams.remove(&req.id);
    }
}

/// Stops a [`listen`] server: it stops taking connections, drops every request not yet
/// answered and ends every [`stream`]ed reply. Stopping it twice does nothing.
#[native]
#[effects(net)]
fn unlisten<'gc>(ctx: Ctx<'gc>, server: HttpListener) -> Raisable<()> {
    let entry = ctx
        .fixture::<ListenerHub>()
        .0
        .borrow_mut()
        .listeners
        .remove(&server.id);
    if let Some(mut e) = entry {
        e.shutdown();
    }
    Raisable::Ok(())
}

#[cfg(test)]
mod webdav_tests {
    use super::*;
    use std::io::{Read, Write};
    use std::net::TcpListener;

    #[test]
    fn request_bytes_supports_webdav_propfind_and_report_and_rejects_bad_verb() {
        assert!(exec_request_bytes("", "http://127.0.0.1:1/", None, &[], Some(500)).is_err());
        assert!(
            exec_request_bytes("BAD VERB", "http://127.0.0.1:1/", None, &[], Some(500)).is_err()
        );

        for verb in ["PROPFIND", "REPORT"] {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind loopback");
            let addr = listener.local_addr().unwrap();
            let expected_verb = verb.to_string();
            let handle = std::thread::spawn(move || {
                let (mut stream, _) = listener.accept().expect("accept");
                let mut buf = [0u8; 4096];
                let n = stream.read(&mut buf).expect("read request");
                let raw = String::from_utf8_lossy(&buf[..n]).to_string();
                let first_line = raw.lines().next().unwrap_or("");
                assert!(
                    first_line.starts_with(&format!("{expected_verb} /cal/")),
                    "unexpected request line: {first_line:?}"
                );
                let resp = "HTTP/1.1 207 Multi-Status\r\nContent-Length: 7\r\nConnection: close\r\n\r\n<ok />\n";
                stream.write_all(resp.as_bytes()).expect("write response");
            });

            let url = format!("http://{addr}/cal/");
            let hdrs = vec![
                "Depth: 1".to_string(),
                "Content-Type: application/xml".to_string(),
            ];
            let (status, _resp_headers, body) =
                exec_request_bytes(verb, &url, Some(b"<propfind/>"), &hdrs, Some(5000))
                    .expect("webdav request succeeds");
            handle.join().expect("server thread");
            assert_eq!(status, 207);
            assert_eq!(body, b"<ok />\n");
        }
    }
}
