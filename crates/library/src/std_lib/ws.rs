//! `std::ws` — a blocking WebSocket client (plain `ws://` only), built on `tungstenite`.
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
use std::io::ErrorKind;
use std::net::{TcpStream, ToSocketAddrs};
use std::time::{Duration, Instant};

use macros::{LinaStruct, native};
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
    m.add(close);
    m.add(is_open);
}

/// A handle to one open WebSocket connection, made by [`connect`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct WsConn {
    pub id: i64,
}

#[derive(Default)]
struct WsHubInner {
    next_id: i64,
    conns: HashMap<i64, WebSocket<TcpStream>>,
}

#[derive(Default)]
pub(crate) struct WsHub(RefCell<WsHubInner>);

/// `ws://host:port/path` → (`host`, `port`). `wss://` is refused: this client has no TLS.
fn host_port(url: &str) -> Result<(String, u16), String> {
    let rest = if let Some(r) = url.strip_prefix("ws://") {
        r
    } else if url.starts_with("wss://") {
        return Err(format!("ws::connect {url:?}: wss:// is not supported (no TLS)"));
    } else {
        return Err(format!("ws::connect {url:?}: the url must start with ws://"));
    };
    let authority = rest.split(['/', '?', '#']).next().unwrap_or("");
    let (host, port) = match authority.rsplit_once(':') {
        Some((h, p)) if !h.ends_with(']') || h.starts_with('[') => {
            let port = p
                .parse::<u16>()
                .map_err(|_| format!("ws::connect {url:?}: bad port {p:?}"))?;
            (h.trim_start_matches('[').trim_end_matches(']').to_string(), port)
        }
        _ => (authority.to_string(), 80),
    };
    if host.is_empty() {
        return Err(format!("ws::connect {url:?}: no host"));
    }
    Ok((host, port))
}

fn config() -> WebSocketConfig {
    // CDP screenshots arrive as one multi-megabyte base64 text frame.
    let mut c = WebSocketConfig::default();
    c.max_message_size = Some(512 << 20);
    c.max_frame_size = Some(512 << 20);
    c
}

/// Opens a WebSocket connection to `url` (`ws://host:port/path`) and returns its handle. The TCP
/// connect and the opening handshake each wait at most `timeout_ms` (default `5000` ms). Raises
/// if the peer cannot be reached or refuses the handshake.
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
        let (host, port) = host_port(url)?;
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
        let (socket, _resp) = tungstenite::client::client_with_config(url, stream, Some(config()))
            .map_err(|e| format!("ws::connect {url:?}: handshake: {e}"))?;
        // Writes block until done; reads get a per-call deadline in `recv`.
        let _ = socket.get_ref().set_write_timeout(None);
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
    f: impl FnOnce(&mut WebSocket<TcpStream>) -> Result<T, String>,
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
        s.send(msg).map_err(|e| format!("ws::send on connection {}: {e}", conn.id))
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
        let deadline = Instant::now() + Duration::from_millis(timeout_ms.unwrap_or(30000).max(0) as u64);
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
                    let why = frame.map(|f| format!(" ({} {})", f.code, f.reason)).unwrap_or_default();
                    return Err(format!("ws::recv: connection {} closed by peer{why}", conn.id));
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
        let _ = socket.get_ref().set_read_timeout(Some(Duration::from_millis(200)));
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
    ctx.fixture::<WsHub>().0.borrow().conns.contains_key(&conn.id)
}
