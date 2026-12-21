//! `std::ws` — a blocking WebSocket client (`ws://` and `wss://` over `rustls`) and
//! `ws://` server, built on `tungstenite`.
//!
//! [`listen`] and [`accept`] are the server half: a background thread takes connections and
//! runs each opening handshake, and the script takes the finished connections one at a time. An
//! accepted connection is a [`WsConn`] like a client one, so `send_text`, `recv` and `close`
//! work the same on both ends.
//!
//! A connection is a [`WsConn`] handle; the socket itself lives in a VM-scoped
//! fixture, so a script holds only the id. Every call blocks the caller until it
//! finishes or its timeout runs out. That fits a single-threaded script that
//! drives a peer one request at a time, such as a Chrome DevTools Protocol
//! session (`tools/lib/cdp.lina`).
//!
//! `recv` is safe to time out mid-message: tungstenite keeps a partly read frame
//! in its own buffer and resumes it on the next call, so a timeout never desyncs
//! the stream (unlike a raw `read_exact` dropped under a timer).

use std::cell::RefCell;
use std::collections::HashMap;
use std::io::{self, ErrorKind, Read, Write};
use std::net::{TcpStream, ToSocketAddrs};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, OnceLock, mpsc};
use std::time::{Duration, Instant};

use macros::{LinaStruct, native};
use rustls_pki_types::ServerName;
use tungstenite::protocol::WebSocketConfig;
use tungstenite::{Message, WebSocket};
use vm::{Ctx, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::ws");
    m.add_adt::<WsConn>();
    m.add(connect);
    m.add(send_text);
    m.add(send_binary);
    m.add(recv);
    m.glyph("listen", "👂");
    m.glyph("recv", "📪");
    m.add(close);
    m.add(is_open);
    m.add_adt::<WsListener>();
    m.add_adt::<WsPeer>();
    m.add(listen);
    m.add(accept);
    m.add(unlisten);
}

/// A handle to one open WebSocket connection, made by [`connect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct WsConn {
    pub id: i64,
}

/// Plain TCP or rustls-wrapped TLS stream backing one [`WsConn`].
enum WsStream {
    Plain(TcpStream),
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

impl WsStream {
    fn tcp(&self) -> &TcpStream {
        match self {
            WsStream::Plain(s) => s,
            WsStream::Tls(s) => s.get_ref(),
        }
    }
}

impl Read for WsStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            WsStream::Plain(s) => s.read(buf),
            WsStream::Tls(s) => s.read(buf),
        }
    }
}

impl Write for WsStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            WsStream::Plain(s) => s.write(buf),
            WsStream::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            WsStream::Plain(s) => s.flush(),
            WsStream::Tls(s) => s.flush(),
        }
    }
}

pub(crate) fn tls_client_config() -> Result<Arc<rustls::ClientConfig>, String> {
    static CONFIG: OnceLock<Result<Arc<rustls::ClientConfig>, String>> = OnceLock::new();
    CONFIG
        .get_or_init(|| {
            let roots =
                rustls::RootCertStore::from_iter(webpki_roots::TLS_SERVER_ROOTS.iter().cloned());
            let cfg = rustls::ClientConfig::builder_with_provider(Arc::new(
                rustls::crypto::ring::default_provider(),
            ))
            .with_safe_default_protocol_versions()
            .map_err(|e| format!("tls protocol config failed: {e}"))?
            .with_root_certificates(roots)
            .with_no_client_auth();
            Ok(Arc::new(cfg))
        })
        .clone()
}

pub(crate) fn wrap_tls(
    host: &str,
    stream: TcpStream,
) -> Result<rustls::StreamOwned<rustls::ClientConnection, TcpStream>, String> {
    let cfg = tls_client_config()?;
    let server_name = ServerName::try_from(host.to_string())
        .map_err(|_| format!("invalid TLS server name {host:?}"))?;
    let conn = rustls::ClientConnection::new(cfg, server_name)
        .map_err(|e| format!("tls client init for {host:?}: {e}"))?;
    Ok(rustls::StreamOwned::new(conn, stream))
}

#[derive(Default)]
struct WsHubInner {
    next_id: i64,
    conns: HashMap<i64, WebSocket<WsStream>>,
    listeners: HashMap<i64, ListenerEntry>,
}

impl Drop for WsHubInner {
    fn drop(&mut self) {
        for l in self.listeners.values_mut() {
            l.shutdown();
        }
    }
}

#[derive(Default)]
pub(crate) struct WsHub(RefCell<WsHubInner>);

/// `ws://host:port/path` or `wss://host:port/path` → (`host`, `port`, `use_tls`).
fn host_port(url: &str) -> Result<(String, u16, bool), String> {
    let (rest, default_port, use_tls) = if let Some(r) = url.strip_prefix("ws://") {
        (r, 80u16, false)
    } else if let Some(r) = url.strip_prefix("wss://") {
        (r, 443u16, true)
    } else {
        return Err(format!(
            "ws::connect {url:?}: the url must start with ws:// or wss://"
        ));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !h.ends_with(']') || h.starts_with('[') => {
            let port = p
                .parse::<u16>()
                .map_err(|_| format!("ws::connect {url:?}: bad port {p:?}"))?;
            (
                h.trim_start_matches('[').trim_end_matches(']').to_string(),
                port,
            )
        }
        _ => (
            authority
                .trim_start_matches('[')
                .trim_end_matches(']')
                .to_string(),
            default_port,
        ),
    };
    if host.is_empty() {
        return Err(format!("ws::connect {url:?}: no host"));
    }
    Ok((host, port, use_tls))
}

fn config() -> WebSocketConfig {
    // CDP screenshots arrive as one multi-megabyte base64 text frame.
    let mut c = WebSocketConfig::default();
    c.max_message_size = Some(512 << 20);
    c.max_frame_size = Some(512 << 20);
    c
}

/// Opens a WebSocket connection to `url` (`ws://host:port/path` or `wss://host:port/path`)
/// and returns its handle. The TCP connect, TLS handshake (for `wss://`), and WebSocket
/// opening handshake each wait at most `timeout_ms` (default `5000` ms). Raises if the peer
/// cannot be reached, fails TLS verification, or refuses the handshake.
///
/// ```lina
/// use std::ws;
///
/// let conn = ws::connect("ws://127.0.0.1:9222/devtools/page/ABC")!;
/// ws::send_text(conn, "{\"id\":1,\"method\":\"Page.enable\"}")!;
/// let reply = ws::recv(conn, 5000)!;
/// ws::close(conn)!;
/// ```
#[native]
#[effects(net)]
fn connect<'gc>(ctx: Ctx<'gc>, url: &str, timeout_ms: Option<i64>) -> Raisable<WsConn> {
    let inner = || -> Result<WsConn, String> {
        let timeout = Duration::from_millis(timeout_ms.unwrap_or(5000).max(1) as u64);
        let (host, port, use_tls) = host_port(url)?;
        let addrs = (host.as_str(), port)
            .to_socket_addrs()
            .map_err(|e| format!("ws::connect {url:?}: resolve {host}: {e}"))?;
        let mut last_err = format!("ws::connect {url:?}: {host} resolved to no address");
        let mut stream = None;
        for addr in addrs {
            match TcpStream::connect_timeout(&addr, timeout) {
                Ok(s) => {
                    stream = Some(s);
                    break;
                }
                Err(e) => last_err = format!("ws::connect {url:?}: tcp {addr}: {e}"),
            }
        }
        let stream = stream.ok_or(last_err)?;
        let _ = stream.set_nodelay(true);
        stream
            .set_read_timeout(Some(timeout))
            .and_then(|_| stream.set_write_timeout(Some(timeout)))
            .map_err(|e| format!("ws::connect {url:?}: set timeout: {e}"))?;
        let ws_stream = if use_tls {
            WsStream::Tls(Box::new(
                wrap_tls(&host, stream).map_err(|e| format!("ws::connect {url:?}: {e}"))?,
            ))
        } else {
            WsStream::Plain(stream)
        };
        let (socket, _resp) =
            tungstenite::client::client_with_config(url, ws_stream, Some(config()))
                .map_err(|e| format!("ws::connect {url:?}: handshake: {e}"))?;
        // Writes block until done; reads get a per-call deadline in `recv`.
        let _ = socket.get_ref().tcp().set_write_timeout(None);
        let hub = ctx.fixture::<WsHub>();
        let mut h = hub.0.borrow_mut();
        h.next_id += 1;
        let id = h.next_id;
        h.conns.insert(id, socket);
        Ok(WsConn { id })
    };
    inner().into()
}

fn with_conn<'gc, T>(
    ctx: Ctx<'gc>,
    conn: WsConn,
    f: impl FnOnce(&mut WebSocket<WsStream>) -> Result<T, String>,
) -> Result<T, String> {
    let hub = ctx.fixture::<WsHub>();
    let mut h = hub.0.borrow_mut();
    let socket = h
        .conns
        .get_mut(&conn.id)
        .ok_or_else(|| format!("ws: connection {} is closed or unknown", conn.id))?;
    f(socket)
}

fn send_message<'gc>(ctx: Ctx<'gc>, conn: WsConn, msg: Message) -> Result<(), String> {
    with_conn(ctx, conn, |s| {
        s.send(msg)
            .map_err(|e| format!("ws::send on connection {}: {e}", conn.id))
    })
}

/// Sends `msg` as one text message on `conn`. Raises if the connection is closed.
#[native]
#[effects(net)]
fn send_text<'gc>(ctx: Ctx<'gc>, conn: WsConn, msg: &str) -> Raisable<()> {
    send_message(ctx, conn, Message::text(msg)).into()
}

/// Sends the bytes that the base64 text `b64` encodes as one binary message on `conn`. Raises on
/// malformed base64 or a closed connection.
#[native]
#[effects(net)]
fn send_binary<'gc>(ctx: Ctx<'gc>, conn: WsConn, b64: &str) -> Raisable<()> {
    let inner = || -> Result<(), String> {
        let bytes = super::crypto::decode_base64_bytes(b64)?;
        send_message(ctx, conn, Message::binary(bytes))
    };
    inner().into()
}

/// Waits up to `timeout_ms` (default `30000` ms) for the next data message on `conn` and returns
/// it. A text message comes back as its text; a binary message comes back as base64. Returns
/// `null` when the time runs out first. Raises when the peer has closed the connection (the handle
/// is then released) or the stream fails. Ping and pong frames are answered and skipped.
#[native]
#[effects(net)]
fn recv<'gc>(ctx: Ctx<'gc>, conn: WsConn, timeout_ms: Option<i64>) -> Raisable<Option<String>> {
    let inner = || -> Result<Option<String>, String> {
        let deadline =
            Instant::now() + Duration::from_millis(timeout_ms.unwrap_or(30000).max(0) as u64);
        let hub = ctx.fixture::<WsHub>();
        let mut h = hub.0.borrow_mut();
        let socket = h
            .conns
            .get_mut(&conn.id)
            .ok_or_else(|| format!("ws: connection {} is closed or unknown", conn.id))?;
        loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if left.is_zero() {
                return Ok(None);
            }
            socket
                .get_ref()
                .tcp()
                .set_read_timeout(Some(left.max(Duration::from_millis(1))))
                .map_err(|e| format!("ws::recv: set timeout: {e}"))?;
            match socket.read() {
                Ok(Message::Text(t)) => return Ok(Some(t.as_str().to_string())),
                Ok(Message::Binary(b)) => {
                    return Ok(Some(super::crypto::encode_base64_bytes(&b)));
                }
                Ok(Message::Ping(_) | Message::Pong(_) | Message::Frame(_)) => continue,
                Ok(Message::Close(frame)) => {
                    // Flush the close reply, then release the handle.
                    let _ = socket.flush();
                    h.conns.remove(&conn.id);
                    let why = frame
                        .map(|f| format!(" ({} {})", f.code, f.reason))
                        .unwrap_or_default();
                    return Err(format!(
                        "ws::recv: connection {} closed by peer{why}",
                        conn.id
                    ));
                }
                Err(tungstenite::Error::Io(e))
                    if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) =>
                {
                    continue;
                }
                Err(e) => {
                    h.conns.remove(&conn.id);
                    return Err(format!("ws::recv on connection {}: {e}", conn.id));
                }
            }
        }
    };
    inner().into()
}

/// Closes `conn` with a normal close frame and releases its handle. Closing a connection that is
/// already closed does nothing.
#[native]
#[effects(net)]
fn close<'gc>(ctx: Ctx<'gc>, conn: WsConn) -> Raisable<()> {
    let hub = ctx.fixture::<WsHub>();
    let mut h = hub.0.borrow_mut();
    if let Some(mut socket) = h.conns.remove(&conn.id) {
        let _ = socket
            .get_ref()
            .tcp()
            .set_read_timeout(Some(Duration::from_millis(200)));
        let _ = socket.close(None);
        // Read until the peer echoes the close (or the short timeout ends it).
        for _ in 0..16 {
            if socket.read().is_err() {
                break;
            }
        }
    }
    Raisable::Ok(())
}

/// Returns `true` while `conn` is open: it was made by [`connect`], has not been closed, and the
/// peer has not closed it.
#[native]
#[effects(net)]
fn is_open<'gc>(ctx: Ctx<'gc>, conn: WsConn) -> bool {
    ctx.fixture::<WsHub>()
        .0
        .borrow()
        .conns
        .contains_key(&conn.id)
}

// ── listen / accept: the server half ─────────────────────────────────────────

/// A running [`listen`] server: `port` and `url` (`ws://host:port`) say where it listens. Stop it
/// with [`unlisten`]; it also stops when the VM ends.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct WsListener {
    pub id: i64,
    pub port: i64,
    pub url: String,
}

/// One connection that [`accept`] took off a [`listen`] server, after its opening handshake.
/// `conn` is the open connection. `path` is the request path without the query, `query` the text
/// after `?` (`""` when none) and `headers` the handshake's headers keyed by lower-case name: a
/// server checks `headers["origin"]` here and closes a connection from a page it does not trust
/// before it sends anything.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct WsPeer {
    pub conn: WsConn,
    pub path: String,
    pub query: String,
    pub headers: HashMap<String, String>,
}

struct Handshaken {
    socket: WebSocket<WsStream>,
    target: String,
    headers: HashMap<String, String>,
}

struct ListenerEntry {
    rx: mpsc::Receiver<Handshaken>,
    stop: Arc<AtomicBool>,
    addr: std::net::SocketAddr,
    thread: Option<std::thread::JoinHandle<()>>,
}

impl ListenerEntry {
    fn shutdown(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        let wake = super::http::wake_addr(self.addr);
        let _ = TcpStream::connect_timeout(&wake, Duration::from_millis(500));
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// Runs the server side of the opening handshake on `stream`, keeping the request target and
/// headers. A client that does not finish within 10 s is dropped.
fn handshake(stream: TcpStream) -> Option<Handshaken> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(10)));
    let mut target = String::new();
    let mut headers = HashMap::new();
    let callback = |req: &tungstenite::handshake::server::Request,
                    resp: tungstenite::handshake::server::Response| {
        target = req.uri().to_string();
        for (k, v) in req.headers() {
            headers.insert(
                k.as_str().to_ascii_lowercase(),
                String::from_utf8_lossy(v.as_bytes()).into_owned(),
            );
        }
        Ok(resp)
    };
    let socket =
        tungstenite::accept_hdr_with_config(WsStream::Plain(stream), callback, Some(config()))
            .ok()?;
    // Writes block until done; reads get a per-call deadline in `recv`.
    let _ = socket.get_ref().tcp().set_write_timeout(None);
    Some(Handshaken {
        socket,
        target,
        headers,
    })
}

fn ws_url(host: &str, port: u16) -> String {
    match host {
        "0.0.0.0" => format!("ws://127.0.0.1:{port}"),
        "::" => format!("ws://[::1]:{port}"),
        h if h.contains(':') => format!("ws://[{h}]:{port}"),
        h => format!("ws://{h}:{port}"),
    }
}

/// Listens for WebSocket connections on `host:port` and returns the [`WsListener`] at once.
/// `port` defaults to a free port and `host` to `"127.0.0.1"`; `"0.0.0.0"` takes connections from
/// the LAN too, and `url` then names loopback. A background thread runs each opening handshake;
/// the script takes the open connections with [`accept`]. Any request path is accepted: the
/// script reads [`WsPeer`]'s `path` and closes what it does not serve. Not for production. Raises
/// if the port is taken.
///
/// ```lina
/// use std::ws;
///
/// let l = ws::listen()!;
/// let client = ws::connect(l.url + "/feed")!;
/// match ws::accept(l, 2000) {
///     null => {},
///     p => { ws::send_text(p!.conn, "hello")!; },
/// }
/// let hello = ws::recv(client, 2000)!; // "hello"
/// ws::close(client)!;
/// ws::unlisten(l)!;
/// ```
#[native]
#[effects(net)]
fn listen<'gc>(ctx: Ctx<'gc>, port: Option<i64>, host: Option<String>) -> Raisable<WsListener> {
    let inner = || -> Result<WsListener, String> {
        let want = u16::try_from(port.unwrap_or(0))
            .map_err(|_| format!("ws::listen: bad port {}", port.unwrap_or(0)))?;
        let bind = match host.as_deref().map(str::trim) {
            None | Some("") => "127.0.0.1".to_string(),
            Some(h) => h.trim_start_matches('[').trim_end_matches(']').to_string(),
        };
        let listener = std::net::TcpListener::bind((bind.as_str(), want))
            .map_err(|e| format!("ws::listen: bind {bind}:{want}: {e}"))?;
        let addr = listener
            .local_addr()
            .map_err(|e| format!("ws::listen: {e}"))?;
        let stop = Arc::new(AtomicBool::new(false));
        let stop_bg = stop.clone();
        let (tx, rx) = mpsc::channel::<Handshaken>();
        let thread = std::thread::spawn(move || {
            for conn in listener.incoming() {
                if stop_bg.load(Ordering::SeqCst) {
                    break;
                }
                if let Ok(stream) = conn {
                    let tx = tx.clone();
                    std::thread::spawn(move || {
                        if let Some(h) = handshake(stream) {
                            let _ = tx.send(h);
                        }
                    });
                }
            }
        });
        let hub = ctx.fixture::<WsHub>();
        let mut h = hub.0.borrow_mut();
        h.next_id += 1;
        let id = h.next_id;
        h.listeners.insert(
            id,
            ListenerEntry {
                rx,
                stop,
                addr,
                thread: Some(thread),
            },
        );
        Ok(WsListener {
            id,
            port: i64::from(addr.port()),
            url: ws_url(&bind, addr.port()),
        })
    };
    inner().into()
}

/// Waits up to `timeout_ms` (default `1000` ms) for the next connection on a [`listen`] server
/// whose handshake has finished, and returns it as a [`WsPeer`]. Returns `null` when none came in
/// time or the server is stopped. Its `conn` works with [`send_text`], [`send_binary`], [`recv`]
/// and [`close`]; poll several connections with a short `recv` timeout each.
#[native]
#[effects(net)]
fn accept<'gc>(ctx: Ctx<'gc>, server: WsListener, timeout_ms: Option<i64>) -> Option<WsPeer> {
    let hub = ctx.fixture::<WsHub>();
    let mut h = hub.0.borrow_mut();
    let entry = h.listeners.get_mut(&server.id)?;
    let wait = Duration::from_millis(timeout_ms.unwrap_or(1000).max(0) as u64);
    let got = entry.rx.recv_timeout(wait).ok()?;
    h.next_id += 1;
    let id = h.next_id;
    h.conns.insert(id, got.socket);
    let (path, query) = match got.target.split_once('?') {
        Some((p, q)) => (p.to_string(), q.to_string()),
        None => (got.target, String::new()),
    };
    Some(WsPeer {
        conn: WsConn { id },
        path,
        query,
        headers: got.headers,
    })
}

/// Stops a [`listen`] server: it stops taking connections and drops the handshaken ones not yet
/// accepted. Connections already accepted stay open until closed. Stopping it twice does nothing.
#[native]
#[effects(net)]
fn unlisten<'gc>(ctx: Ctx<'gc>, server: WsListener) -> Raisable<()> {
    let entry = ctx
        .fixture::<WsHub>()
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
mod tests {
    use super::*;

    #[test]
    fn host_port_parses_ws_and_wss_with_default_and_explicit_ports() {
        assert_eq!(
            host_port("ws://example.com/feed").unwrap(),
            ("example.com".to_string(), 80, false)
        );
        assert_eq!(
            host_port("wss://example.com/feed").unwrap(),
            ("example.com".to_string(), 443, true)
        );
        assert_eq!(
            host_port("wss://[::1]:8443/chat?room=1").unwrap(),
            ("::1".to_string(), 8443, true)
        );
        assert!(host_port("https://example.com").is_err());
        assert!(host_port("wss:///no-host").is_err());
    }

    #[test]
    fn tls_client_config_initializes_with_webpki_roots() {
        let cfg = tls_client_config().expect("rustls ClientConfig builds cleanly");
        assert!(Arc::strong_count(&cfg) >= 1);
    }
}
