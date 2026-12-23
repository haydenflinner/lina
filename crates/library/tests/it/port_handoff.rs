//! A port handoff for tests that run a Lina server against Rust clients.
//!
//! The old pattern bound port 0, read the port, dropped the listener and
//! let the script listen on that port later. Another test could take the
//! port in the gap, and the clients polled with sleeps until the script
//! listened. Here no port is ever free between bind and use:
//!
//! 1. The test binds a rendezvous listener on an OS-assigned port and keeps
//!    it bound until the exchange ends.
//! 2. The script binds its own listener on an OS-assigned port
//!    (`http::listen()`), keeps it, and names it with one GET to
//!    `{url}/port/{n}`.
//! 3. Only then do the clients connect, in the order the test gives, and
//!    send their requests. The rendezvous answers after that, so when the
//!    script's GET returns, every request is already queued on its port.
//!
//! No client polls, and nothing sleeps. A script that fails before step 2
//! leaves the helper waiting; [`Handoff::cancel`] wakes it with
//! `GET /cancel`, and the helper reports that no handoff came.

#![cfg(feature = "http")]

use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::thread;

pub struct Handoff {
    /// `http://127.0.0.1:{rendezvous port}`, for the script's GET.
    pub url: String,
    join: thread::JoinHandle<Result<Vec<Vec<u8>>, String>>,
}

/// Reads one request head (up to the blank line) from `s`.
fn read_head(s: &mut TcpStream) -> String {
    let mut head = Vec::new();
    let mut byte = [0u8; 1];
    while !head.ends_with(b"\r\n\r\n") {
        match s.read(&mut byte) {
            Ok(1) => head.push(byte[0]),
            _ => break,
        }
    }
    String::from_utf8_lossy(&head).into_owned()
}

fn answer(mut s: TcpStream, status: &str) {
    let _ = s.write_all(format!("HTTP/1.1 {status}\r\nContent-Length: 0\r\nConnection: close\r\n\r\n").as_bytes());
}

/// One step of the helper after it opens every connection (in request
/// order) to the script's port.
#[derive(Clone, Copy, Debug)]
pub enum Step {
    /// Write request `i` on its connection.
    Send(usize),
    /// Answer the script's GET, so its next line runs.
    Answer,
    /// Read connection `i` until the script closes it.
    Read(usize),
    /// Read once from connection `i` (the start of the reply) and close it.
    Hangup(usize),
    /// Read once from connection `i` and keep it open without reading more.
    Peek(usize),
    /// Wait for the script's next GET on the rendezvous and answer it, so the
    /// script knows every step before this one is done.
    Barrier,
}

/// A plan that sends request `i` only after the script closed reply
/// `i - 1`, so the script sees the requests in the given order.
pub fn serial(n: usize) -> Vec<Step> {
    let mut plan = Vec::with_capacity(2 * n + 1);
    for i in 0..n {
        plan.push(Step::Send(i));
        if i == 0 {
            plan.push(Step::Answer);
        }
        plan.push(Step::Read(i));
    }
    plan
}

/// Starts the helper. Each of `requests` gets its own connection to the
/// script's port, all sent before the script's GET returns. The result
/// holds what the script wrote back on each connection.
pub fn handoff(requests: Vec<Vec<u8>>) -> Handoff {
    let n = requests.len();
    let mut plan: Vec<Step> = (0..n).map(Step::Send).collect();
    plan.push(Step::Answer);
    plan.extend((0..n).map(Step::Read));
    handoff_plan(requests, plan)
}

/// [`handoff`] with the order forced by `plan`. With `[Send(1), Answer,
/// Read(1), Send(0), Read(0)]`, the request on the later connection is the
/// only one the script can accept first, and the earlier one arrives only
/// after the script answered the later one.
pub fn handoff_plan(requests: Vec<Vec<u8>>, plan: Vec<Step>) -> Handoff {
    let rendezvous = TcpListener::bind("127.0.0.1:0").expect("bind the rendezvous");
    let url = format!("http://127.0.0.1:{}", rendezvous.local_addr().unwrap().port());
    let join = thread::spawn(move || {
        let (mut named, _) = rendezvous.accept().map_err(|e| format!("rendezvous accept: {e}"))?;
        let head = read_head(&mut named);
        let path = head.split_whitespace().nth(1).unwrap_or("").to_string();
        let Some(port) = path.strip_prefix("/port/").and_then(|p| p.parse::<u16>().ok()) else {
            answer(named, "200 OK");
            return Err(format!("no handoff: the script never named its port (got `{path}`)"));
        };
        // the script's listener is bound, so each connect succeeds at once
        let mut conns = Vec::with_capacity(requests.len());
        for _ in &requests {
            conns.push(TcpStream::connect(("127.0.0.1", port)).map_err(|e| format!("connect {port}: {e}"))?);
        }
        let mut named = Some(named);
        let mut out = vec![Vec::new(); requests.len()];
        for step in plan {
            match step {
                Step::Send(i) => conns[i].write_all(&requests[i]).map_err(|e| format!("send {i}: {e}"))?,
                Step::Answer => answer(named.take().expect("one answer"), "200 OK"),
                Step::Read(i) => {
                    conns[i].read_to_end(&mut out[i]).map_err(|e| format!("read {i}: {e}"))?;
                }
                Step::Hangup(i) => {
                    let mut buf = [0u8; 64];
                    let n = conns[i].read(&mut buf).map_err(|e| format!("read {i}: {e}"))?;
                    out[i].extend_from_slice(&buf[..n]);
                    conns[i].shutdown(std::net::Shutdown::Both).map_err(|e| format!("hang up {i}: {e}"))?;
                }
                Step::Peek(i) => {
                    let mut buf = [0u8; 64];
                    let n = conns[i].read(&mut buf).map_err(|e| format!("peek {i}: {e}"))?;
                    out[i].extend_from_slice(&buf[..n]);
                }
                Step::Barrier => {
                    let (mut s, _) = rendezvous.accept().map_err(|e| format!("barrier accept: {e}"))?;
                    let _ = read_head(&mut s);
                    answer(s, "200 OK");
                }
            }
        }
        if let Some(named) = named {
            answer(named, "200 OK");
        }
        Ok(out)
    });
    Handoff { url, join }
}

impl Handoff {
    /// What the script wrote back on each connection, in request order.
    pub fn replies(self) -> Result<Vec<Vec<u8>>, String> {
        self.join.join().expect("the handoff helper panicked")
    }

    /// Wakes a helper whose script failed before it named its port, and
    /// returns the helper's report.
    pub fn cancel(self) -> Result<Vec<Vec<u8>>, String> {
        let mut s = TcpStream::connect(self.url.trim_start_matches("http://")).expect("reach the rendezvous");
        s.write_all(b"GET /cancel HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
        let mut sink = Vec::new();
        let _ = s.read_to_end(&mut sink);
        self.replies()
    }
}

/// Lina lines that bind `l` on an OS-assigned port of `host` (default
/// 127.0.0.1) and name it to the helper at `url`.
pub fn listen_and_name(url: &str, host: Option<&str>) -> String {
    let bind = match host {
        Some(h) => format!("http::listen(0, \"{h}\")!"),
        None => "http::listen()!".to_string(),
    };
    format!("let l = {bind};\n{}", name_port(url, "l"))
}

/// The Lina line that names the script's port `l` to the helper at `url`.
pub fn name_port(url: &str, listener: &str) -> String {
    format!("http::get_text(f\"{url}/port/{{{listener}.port}}\", [])!;")
}
