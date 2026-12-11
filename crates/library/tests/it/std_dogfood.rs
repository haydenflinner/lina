use std::io::{Read, Write};
use std::net::TcpListener;
use std::thread;

test_run!(
    regex_match_and_captures,
    r#"{
        use std::regex;
        let ok = regex::is_match("struct\\s+([A-Z]\\w*)", "struct City { pop: float }")!;
        let caps = regex::captures("struct\\s+([A-Z]\\w*)\\s*\\{([^}]*)\\}", "struct City { pop: float }")!;
        let all = regex::captures_all("([a-z_]+):\\s*([a-z]+)", "a: int, b: float")!;
        let rep = regex::replace_all("\\d+", "v1 -> v2", "N")!;
        let sp = regex::split(",\\s*", "a, b,  c")!;
        ok && caps.len() == 3 && caps[1] == "City" && all.len() == 2 && all[1][1] == "b" && rep == "vN -> vN" && sp.len() == 3
    }"# => "true"
);

test_run!(
    regex_invalid_pattern_raises,
    r#"std::regex::is_match("[unclosed", "abc") absolve |_| false"# => "false"
);

test_run!(
    crypto_sha256_hmac_hex_base64,
    r#"{
        use std::crypto;
        let h = crypto::sha256("abc");
        let mac = crypto::hmac_sha256("key", "The quick brown fox jumps over the lazy dog");
        let b64 = crypto::base64_encode("lina:secret");
        let dec = crypto::base64_decode(b64)!;
        let hx = crypto::hex_encode("hi");
        let hdec = crypto::hex_decode(hx)!;
        h == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
            && mac == "f7bc83f430538424b13298e6aa6fb143ef4d59a14946175997479dbc2d1a3cd8"
            && b64 == "bGluYTpzZWNyZXQ="
            && dec == "lina:secret"
            && hx == "6869"
            && hdec == "hi"
            && crypto::constant_time_eq(h, h)
            && !crypto::constant_time_eq(h, mac)
    }"# => "true"
);

test_run!(
    sys_args_empty_by_default,
    r#"std::sys::args().len() == 0"# => "true"
);

#[cfg(feature = "http")]
#[test]
fn http_get_and_post_roundtrip_localhost() {
    let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
    let addr = listener.local_addr().unwrap();

    let server = thread::spawn(move || {
        for _ in 0..2 {
            let (mut stream, _) = listener.accept().expect("accept");
            // Read the whole request (headers, then a Content-Length body)
            // before answering: one read() can return part of it under load,
            // and closing with unread bytes resets the client's connection.
            let mut raw = Vec::new();
            let mut buf = [0u8; 4096];
            let header_end = loop {
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break raw.len();
                }
                raw.extend_from_slice(&buf[..n]);
                if let Some(i) = raw.windows(4).position(|w| w == b"\r\n\r\n") {
                    break i + 4;
                }
            };
            let head = String::from_utf8_lossy(&raw[..header_end]).to_ascii_lowercase();
            let body_len = head
                .lines()
                .find_map(|l| l.strip_prefix("content-length:"))
                .and_then(|v| v.trim().parse::<usize>().ok())
                .unwrap_or(0);
            while raw.len() < header_end + body_len {
                let n = stream.read(&mut buf).unwrap_or(0);
                if n == 0 {
                    break;
                }
                raw.extend_from_slice(&buf[..n]);
            }
            let req = String::from_utf8_lossy(&raw);
            let resp = if req.starts_with("POST ") {
                "HTTP/1.1 201 Created\r\nContent-Length: 7\r\nConnection: close\r\n\r\ncreated"
            } else if req.to_ascii_lowercase().contains("x-lina: dogfood") {
                "HTTP/1.1 200 OK\r\nContent-Length: 8\r\nConnection: close\r\n\r\nhello-ok"
            } else {
                "HTTP/1.1 403 Forbidden\r\nContent-Length: 4\r\nConnection: close\r\n\r\nnope"
            };
            let _ = stream.write_all(resp.as_bytes());
        }
    });

    let src = format!(
        r#"{{
            use std::http;
            let (s1, b1) = http::get("http://{addr}/ping", ["X-Lina: dogfood"])!;
            let (s2, b2) = http::post("http://{addr}/items", "payload", ["Content-Type: text/plain"])!;
            s1 == 200 && b1 == "hello-ok" && s2 == 201 && b2 == "created"
        }}"#
    );
    let out = crate::test_runner::render("", &src);
    server.join().expect("server thread");
    assert_eq!(out, "true");
}
