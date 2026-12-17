//! `std::net` — lightweight local TCP probing and ephemeral port allocation.

use macros::native;
use vm::{api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::net");
    m.add(free_port);
    m.add(tcp_reachable);
}

/// Allocates and returns an available ephemeral TCP port on `127.0.0.1`.
#[native]
#[effects(net)]
pub(super) fn free_port() -> Raisable<i64> {
    #[cfg(not(target_arch = "wasm32"))]
    {
        let inner = || -> Result<i64, String> {
            let listener = std::net::TcpListener::bind("127.0.0.1:0")
                .map_err(|e| format!("bind 127.0.0.1:0: {e}"))?;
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
        use std::net::{TcpStream, ToSocketAddrs};
        use std::time::Duration;

        let Ok(port_u16) = u16::try_from(port) else {
            return false;
        };
        if port_u16 == 0 {
            return false;
        }
        let timeout = Duration::from_millis(timeout_ms.unwrap_or(2000).max(1) as u64);
        let Ok(addrs) = (host, port_u16).to_socket_addrs() else {
            return false;
        };
        for addr in addrs {
            if TcpStream::connect_timeout(&addr, timeout).is_ok() {
                return true;
            }
        }
        false
    }
    #[cfg(target_arch = "wasm32")]
    {
        let _ = (host, port, timeout_ms);
        false
    }
}
