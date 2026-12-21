//! `std::net` — TCP (plain and TLS), TCP listeners, UDP sockets, and local port probing.

#[cfg(not(target_arch = "wasm32"))]
use std::cell::RefCell;
#[cfg(not(target_arch = "wasm32"))]
use std::collections::HashMap;
#[cfg(not(target_arch = "wasm32"))]
use std::io::{self, ErrorKind, Read, Write};
#[cfg(not(target_arch = "wasm32"))]
use std::net::{TcpListener, TcpStream, ToSocketAddrs, UdpSocket};
#[cfg(not(target_arch = "wasm32"))]
use std::time::Duration;

use macros::{LinaStruct, native};
use vm::{
    Bytes, Ctx,
    api::Api,
    conversion::{ByteBuf, Raisable},
};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::net");
    m.add_adt::<TcpConn>();
    m.add_adt::<TcpListenerHandle>();
    m.add_adt::<UdpSocketHandle>();
    m.add_adt::<UdpDatagram>();
    m.add(free_port);
    m.add(tcp_reachable);
    m.add(tcp_connect);
    m.add(tcp_connect_tls);
    m.add(tcp_write);
    m.add(tcp_read);
    m.add(tcp_close);
    m.add(tcp_listen);
    m.add(tcp_accept);
    m.add(tcp_unlisten);
    m.add(udp_bind);
    m.add(udp_send_to);
    m.add(udp_recv_from);
    m.add(udp_close);
}

/// Handle to one open TCP (or TLS-over-TCP) stream.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct TcpConn {
    pub id: i64,
}

/// Handle to one bound TCP listener.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct TcpListenerHandle {
    pub id: i64,
    pub port: i64,
    pub addr: String,
}

/// Handle to one bound UDP socket.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct UdpSocketHandle {
    pub id: i64,
    pub port: i64,
    pub addr: String,
}

/// One UDP datagram received by [`udp_recv_from`].
#[derive(Debug, Clone, LinaStruct)]
pub struct UdpDatagram {
    pub data: ByteBuf,
    pub peer: String,
}

#[cfg(not(target_arch = "wasm32"))]
enum NetStream {
    Plain(TcpStream),
    #[cfg(feature = "http")]
    Tls(Box<rustls::StreamOwned<rustls::ClientConnection, TcpStream>>),
}

#[cfg(not(target_arch = "wasm32"))]
impl NetStream {
    fn tcp(&self) -> &TcpStream {
        match self {
            NetStream::Plain(s) => s,
            #[cfg(feature = "http")]
            NetStream::Tls(s) => s.get_ref(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Read for NetStream {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        match self {
            NetStream::Plain(s) => s.read(buf),
            #[cfg(feature = "http")]
            NetStream::Tls(s) => s.read(buf),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl Write for NetStream {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        match self {
            NetStream::Plain(s) => s.write(buf),
            #[cfg(feature = "http")]
            NetStream::Tls(s) => s.write(buf),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self {
            NetStream::Plain(s) => s.flush(),
            #[cfg(feature = "http")]
            NetStream::Tls(s) => s.flush(),
        }
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
struct NetHubInner {
    next_id: i64,
    streams: HashMap<i64, NetStream>,
    listeners: HashMap<i64, TcpListener>,
    udps: HashMap<i64, UdpSocket>,
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Default)]
pub(crate) struct NetHub(RefCell<NetHubInner>);

#[cfg(not(target_arch = "wasm32"))]
fn connect_tcp_raw(host: &str, port: i64, timeout_ms: Option<i64>) -> Result<TcpStream, String> {
    let port_u16 = u16::try_from(port)
        .ok()
        .filter(|&p| p > 0)
        .ok_or_else(|| format!("std::net: invalid port {port}"))?;
    let timeout = Duration::from_millis(timeout_ms.unwrap_or(5000).max(1) as u64);
    let addrs = (host, port_u16)
        .to_socket_addrs()
        .map_err(|e| format!("std::net: resolve {host}:{port_u16}: {e}"))?;
    let mut last_err = format!("std::net: {host}:{port_u16} resolved to no address");
    for addr in addrs {
        match TcpStream::connect_timeout(&addr, timeout) {
            Ok(s) => {
                let _ = s.set_nodelay(true);
                let _ = s.set_read_timeout(Some(timeout));
                let _ = s.set_write_timeout(Some(timeout));
                return Ok(s);
            }
            Err(e) => last_err = format!("std::net: connect {addr}: {e}"),
        }
    }
    Err(last_err)
}

/// Allocates and returns an available ephemeral TCP port on `127.0.0.1`.
#[native]
#[effects(net)]
pub(super) fn free_port() -> Raisable<i64> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<i64, String> {
            let listener =
                TcpListener::bind("127.0.0.1:0").map_err(|e| format!("bind 127.0.0.1:0: {e}"))?;
            let port = listener
                .local_addr()
                .map_err(|e| format!("local_addr: {e}"))?
                .port();
            Ok(i64::from(port))
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        Raisable::Raised("std::net::free_port is not supported on wasm32".into())
    }
}

/// Returns `true` if a TCP connection to `host:port` succeeds within `timeout_ms`
/// (default `2000` ms), `false` otherwise.
#[native]
#[effects(net)]
pub(super) fn tcp_reachable(host: &str, port: i64, timeout_ms: Option<i64>) -> bool {
    #[cfg(not(target_arch = "wasm32"))]
    {
        connect_tcp_raw(host, port, Some(timeout_ms.unwrap_or(2000))).is_ok()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (host, port, timeout_ms);
        false
    }
}

/// Opens a plain TCP connection to `host:port` with optional `timeout_ms` (default 5000 ms).
#[native]
#[effects(net)]
fn tcp_connect<'gc>(
    ctx: Ctx<'gc>,
    host: &str,
    port: i64,
    timeout_ms: Option<i64>,
) -> Raisable<TcpConn> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<TcpConn, String> {
            let stream = connect_tcp_raw(host, port, timeout_ms)?;
            let hub = ctx.fixture::<NetHub>();
            let mut h = hub.0.borrow_mut();
            h.next_id += 1;
            let id = h.next_id;
            h.streams.insert(id, NetStream::Plain(stream));
            Ok(TcpConn { id })
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, host, port, timeout_ms);
        Raisable::Raised("std::net::tcp_connect is not supported on wasm32".into())
    }
}

/// Opens a TLS-encrypted TCP connection to `host:port` using rustls and Mozilla WebPKI roots.
#[native]
#[effects(net)]
fn tcp_connect_tls<'gc>(
    ctx: Ctx<'gc>,
    host: &str,
    port: i64,
    timeout_ms: Option<i64>,
) -> Raisable<TcpConn> {
    #[cfg(all(not(target_arch = "wasm32"), feature = "http"))]
    {
        let inner = || -> Result<TcpConn, String> {
            let stream = connect_tcp_raw(host, port, timeout_ms)?;
            let mut tls = super::ws::wrap_tls(host, stream)?;
            // Complete the TLS handshake upfront so certificate errors raise on connect.
            tls.conn
                .complete_io(&mut tls.sock)
                .map_err(|e| format!("std::net::tcp_connect_tls {host}:{port}: handshake: {e}"))?;
            let hub = ctx.fixture::<NetHub>();
            let mut h = hub.0.borrow_mut();
            h.next_id += 1;
            let id = h.next_id;
            h.streams.insert(id, NetStream::Tls(Box::new(tls)));
            Ok(TcpConn { id })
        };
        inner().into()
    }
    #[cfg(not(all(not(target_arch = "wasm32"), feature = "http")))]
    {
        let _ = (ctx, host, port, timeout_ms);
        Raisable::Raised(
            "std::net::tcp_connect_tls requires native build with `http` (rustls) feature".into(),
        )
    }
}

/// Writes `data` to `conn` and returns the number of bytes written.
#[native]
#[effects(net)]
fn tcp_write<'gc>(ctx: Ctx<'gc>, conn: TcpConn, data: Bytes<'gc>) -> Raisable<i64> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<i64, String> {
            let hub = ctx.fixture::<NetHub>();
            let mut h = hub.0.borrow_mut();
            let s = h
                .streams
                .get_mut(&conn.id)
                .ok_or_else(|| format!("std::net::tcp_write: unknown/closed conn {}", conn.id))?;
            s.write_all(data.as_slice())
                .and_then(|_| s.flush())
                .map_err(|e| format!("std::net::tcp_write: {e}"))?;
            Ok(data.as_slice().len() as i64)
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, conn, data);
        Raisable::Raised("std::net::tcp_write is not supported on wasm32".into())
    }
}

/// Reads up to `max_bytes` from `conn` within `timeout_ms` (default 5000 ms). Returns empty
/// `Bytes` on EOF; raises on timeout or I/O error.
#[native]
#[effects(net)]
fn tcp_read<'gc>(
    ctx: Ctx<'gc>,
    conn: TcpConn,
    max_bytes: i64,
    timeout_ms: Option<i64>,
) -> Raisable<Bytes<'gc>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<Vec<u8>, String> {
            if max_bytes <= 0 {
                return Err(format!(
                    "std::net::tcp_read: max_bytes must be > 0, got {max_bytes}"
                ));
            }
            let cap = usize::try_from(max_bytes)
                .map_err(|_| format!("std::net::tcp_read: max_bytes {max_bytes} out of range"))?
                .min(16 * 1024 * 1024);
            let timeout = Duration::from_millis(timeout_ms.unwrap_or(5000).max(1) as u64);
            let hub = ctx.fixture::<NetHub>();
            let mut h = hub.0.borrow_mut();
            let s = h
                .streams
                .get_mut(&conn.id)
                .ok_or_else(|| format!("std::net::tcp_read: unknown/closed conn {}", conn.id))?;
            s.tcp()
                .set_read_timeout(Some(timeout))
                .map_err(|e| format!("std::net::tcp_read: timeout: {e}"))?;
            let mut buf = vec![0u8; cap];
            let n = s
                .read(&mut buf)
                .map_err(|e| format!("std::net::tcp_read: {e}"))?;
            buf.truncate(n);
            Ok(buf)
        };
        inner().map(|v| ctx.new_bytes(v)).into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, conn, max_bytes, timeout_ms);
        Raisable::Raised("std::net::tcp_read is not supported on wasm32".into())
    }
}

/// Closes `conn` and releases its handle. Closing an already-closed handle is a no-op.
#[native]
#[effects(net)]
fn tcp_close<'gc>(ctx: Ctx<'gc>, conn: TcpConn) -> Raisable<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        if let Some(stream) = ctx
            .fixture::<NetHub>()
            .0
            .borrow_mut()
            .streams
            .remove(&conn.id)
        {
            let _ = stream.tcp().shutdown(std::net::Shutdown::Both);
        }
        Raisable::Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, conn);
        Raisable::Raised("std::net::tcp_close is not supported on wasm32".into())
    }
}

/// Binds a TCP listener on `host:port` (defaults `"127.0.0.1"` and ephemeral port `0`).
#[native]
#[effects(net)]
fn tcp_listen<'gc>(
    ctx: Ctx<'gc>,
    port: Option<i64>,
    host: Option<String>,
) -> Raisable<TcpListenerHandle> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<TcpListenerHandle, String> {
            let want = u16::try_from(port.unwrap_or(0))
                .map_err(|_| format!("std::net::tcp_listen: bad port {}", port.unwrap_or(0)))?;
            let bind = match host.as_deref().map(str::trim) {
                None | Some("") => "127.0.0.1",
                Some(h) => h,
            };
            let listener = TcpListener::bind((bind, want))
                .map_err(|e| format!("std::net::tcp_listen {bind}:{want}: {e}"))?;
            let local = listener
                .local_addr()
                .map_err(|e| format!("std::net::tcp_listen: local_addr: {e}"))?;
            let hub = ctx.fixture::<NetHub>();
            let mut h = hub.0.borrow_mut();
            h.next_id += 1;
            let id = h.next_id;
            h.listeners.insert(id, listener);
            Ok(TcpListenerHandle {
                id,
                port: i64::from(local.port()),
                addr: local.to_string(),
            })
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, port, host);
        Raisable::Raised("std::net::tcp_listen is not supported on wasm32".into())
    }
}

/// Accepts one incoming TCP connection on `listener`, waiting up to `timeout_ms` (default 1000 ms).
/// Returns `null` if no connection arrived before the deadline.
#[native]
#[effects(net)]
fn tcp_accept<'gc>(
    ctx: Ctx<'gc>,
    listener: TcpListenerHandle,
    timeout_ms: Option<i64>,
) -> Raisable<Option<TcpConn>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<Option<TcpConn>, String> {
            let deadline = std::time::Instant::now()
                + Duration::from_millis(timeout_ms.unwrap_or(1000).max(0) as u64);
            let hub = ctx.fixture::<NetHub>();
            let mut h = hub.0.borrow_mut();
            let l = h.listeners.get(&listener.id).ok_or_else(|| {
                format!(
                    "std::net::tcp_accept: unknown/closed listener {}",
                    listener.id
                )
            })?;
            l.set_nonblocking(true)
                .map_err(|e| format!("std::net::tcp_accept: nonblocking: {e}"))?;
            let accepted = loop {
                match l.accept() {
                    Ok((stream, _)) => {
                        let _ = stream.set_nonblocking(false);
                        let _ = stream.set_nodelay(true);
                        break Some(stream);
                    }
                    Err(e) if e.kind() == ErrorKind::WouldBlock => {
                        if std::time::Instant::now() >= deadline {
                            break None;
                        }
                        std::thread::sleep(Duration::from_millis(2));
                    }
                    Err(e) => return Err(format!("std::net::tcp_accept: {e}")),
                }
            };
            if let Some(stream) = accepted {
                h.next_id += 1;
                let id = h.next_id;
                h.streams.insert(id, NetStream::Plain(stream));
                Ok(Some(TcpConn { id }))
            } else {
                Ok(None)
            }
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, listener, timeout_ms);
        Raisable::Raised("std::net::tcp_accept is not supported on wasm32".into())
    }
}

/// Closes a TCP listener handle.
#[native]
#[effects(net)]
fn tcp_unlisten<'gc>(ctx: Ctx<'gc>, listener: TcpListenerHandle) -> Raisable<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        ctx.fixture::<NetHub>()
            .0
            .borrow_mut()
            .listeners
            .remove(&listener.id);
        Raisable::Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, listener);
        Raisable::Raised("std::net::tcp_unlisten is not supported on wasm32".into())
    }
}

/// Binds a UDP socket on `host:port` (defaults `"127.0.0.1"` and ephemeral port `0`).
#[native]
#[effects(net)]
fn udp_bind<'gc>(
    ctx: Ctx<'gc>,
    port: Option<i64>,
    host: Option<String>,
) -> Raisable<UdpSocketHandle> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<UdpSocketHandle, String> {
            let want = u16::try_from(port.unwrap_or(0))
                .map_err(|_| format!("std::net::udp_bind: bad port {}", port.unwrap_or(0)))?;
            let bind = match host.as_deref().map(str::trim) {
                None | Some("") => "127.0.0.1",
                Some(h) => h,
            };
            let sock = UdpSocket::bind((bind, want))
                .map_err(|e| format!("std::net::udp_bind {bind}:{want}: {e}"))?;
            let local = sock
                .local_addr()
                .map_err(|e| format!("std::net::udp_bind: local_addr: {e}"))?;
            let hub = ctx.fixture::<NetHub>();
            let mut h = hub.0.borrow_mut();
            h.next_id += 1;
            let id = h.next_id;
            h.udps.insert(id, sock);
            Ok(UdpSocketHandle {
                id,
                port: i64::from(local.port()),
                addr: local.to_string(),
            })
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, port, host);
        Raisable::Raised("std::net::udp_bind is not supported on wasm32".into())
    }
}

/// Sends `data` as one UDP datagram to `host:port` and returns the bytes sent.
#[native]
#[effects(net)]
fn udp_send_to<'gc>(
    ctx: Ctx<'gc>,
    sock: UdpSocketHandle,
    host: &str,
    port: i64,
    data: Bytes<'gc>,
) -> Raisable<i64> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<i64, String> {
            let port_u16 = u16::try_from(port)
                .ok()
                .filter(|&p| p > 0)
                .ok_or_else(|| format!("std::net::udp_send_to: invalid port {port}"))?;
            let hub = ctx.fixture::<NetHub>();
            let h = hub.0.borrow();
            let s = h.udps.get(&sock.id).ok_or_else(|| {
                format!("std::net::udp_send_to: unknown/closed socket {}", sock.id)
            })?;
            let n = s
                .send_to(data.as_slice(), (host, port_u16))
                .map_err(|e| format!("std::net::udp_send_to: {e}"))?;
            Ok(n as i64)
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, sock, host, port, data);
        Raisable::Raised("std::net::udp_send_to is not supported on wasm32".into())
    }
}

/// Receives one UDP datagram up to `max_bytes` within `timeout_ms` (default 1000 ms).
/// Returns `null` on timeout.
#[native]
#[effects(net)]
fn udp_recv_from<'gc>(
    ctx: Ctx<'gc>,
    sock: UdpSocketHandle,
    max_bytes: i64,
    timeout_ms: Option<i64>,
) -> Raisable<Option<UdpDatagram>> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<Option<UdpDatagram>, String> {
            if max_bytes <= 0 {
                return Err(format!(
                    "std::net::udp_recv_from: max_bytes must be > 0, got {max_bytes}"
                ));
            }
            let cap = usize::try_from(max_bytes)
                .map_err(|_| {
                    format!("std::net::udp_recv_from: max_bytes {max_bytes} out of range")
                })?
                .min(65535);
            let timeout = Duration::from_millis(timeout_ms.unwrap_or(1000).max(1) as u64);
            let hub = ctx.fixture::<NetHub>();
            let h = hub.0.borrow();
            let s = h.udps.get(&sock.id).ok_or_else(|| {
                format!("std::net::udp_recv_from: unknown/closed socket {}", sock.id)
            })?;
            s.set_read_timeout(Some(timeout))
                .map_err(|e| format!("std::net::udp_recv_from: timeout: {e}"))?;
            let mut buf = vec![0u8; cap];
            match s.recv_from(&mut buf) {
                Ok((n, peer)) => {
                    buf.truncate(n);
                    Ok(Some(UdpDatagram {
                        data: ByteBuf(buf),
                        peer: peer.to_string(),
                    }))
                }
                Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => {
                    Ok(None)
                }
                Err(e) => Err(format!("std::net::udp_recv_from: {e}")),
            }
        };
        inner().into()
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, sock, max_bytes, timeout_ms);
        Raisable::Raised("std::net::udp_recv_from is not supported on wasm32".into())
    }
}

/// Closes a UDP socket handle.
#[native]
#[effects(net)]
fn udp_close<'gc>(ctx: Ctx<'gc>, sock: UdpSocketHandle) -> Raisable<()> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        ctx.fixture::<NetHub>().0.borrow_mut().udps.remove(&sock.id);
        Raisable::Ok(())
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (ctx, sock);
        Raisable::Raised("std::net::udp_close is not supported on wasm32".into())
    }
}

#[cfg(all(test, not(target_arch = "wasm32")))]
mod tests {
    use super::*;

    #[test]
    fn tcp_and_udp_loopback_helpers_round_trip() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = [0u8; 16];
            let n = s.read(&mut buf).unwrap();
            s.write_all(&buf[..n]).unwrap();
        });
        let mut client = connect_tcp_raw("127.0.0.1", i64::from(port), Some(2000)).unwrap();
        client.write_all(b"ping").unwrap();
        let mut reply = [0u8; 4];
        client.read_exact(&mut reply).unwrap();
        assert_eq!(&reply, b"ping");
        server.join().unwrap();

        let u1 = UdpSocket::bind("127.0.0.1:0").unwrap();
        let u2 = UdpSocket::bind("127.0.0.1:0").unwrap();
        u2.set_read_timeout(Some(Duration::from_secs(2))).unwrap();
        u1.send_to(b"hello-udp", u2.local_addr().unwrap()).unwrap();
        let mut dbuf = [0u8; 32];
        let (dn, _) = u2.recv_from(&mut dbuf).unwrap();
        assert_eq!(&dbuf[..dn], b"hello-udp");
    }
}
