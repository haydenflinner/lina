//! `std::ws` (WebSocket client) and `std::http::serve_dir` (static server),
//! each driven from Lina source against a real local peer.

#[cfg(feature = "http")]
mod net {
    use std::net::TcpListener;
    use std::thread;

    /// A one-connection echo server: every text frame comes back upper-cased,
    /// a binary frame comes back as is, and the server closes after `bye`.
    fn echo_server() -> (String, thread::JoinHandle<Vec<String>>) {
        let listener = TcpListener::bind("127.0.0.1:0").expect("bind localhost");
        let addr = listener.local_addr().unwrap();
        let handle = thread::spawn(move || {
            let (stream, _) = listener.accept().expect("accept");
            let mut ws = tungstenite::accept(stream).expect("handshake");
            let mut seen = Vec::new();
            loop {
                match ws.read() {
                    Ok(tungstenite::Message::Text(t)) => {
                        let t = t.as_str().to_string();
                        seen.push(t.clone());
                        if t == "bye" {
                            let _ = ws.close(None);
                            let _ = ws.flush();
                            // Drain until the client's close reply lands.
                            while ws.read().is_ok() {}
                            break;
                        }
                        ws.send(tungstenite::Message::text(t.to_uppercase())).unwrap();
                    }
                    Ok(tungstenite::Message::Binary(b)) => {
                        seen.push(format!("bin:{}", b.len()));
                        ws.send(tungstenite::Message::binary(b)).unwrap();
                    }
                    Ok(_) => {}
                    Err(_) => break,
                }
            }
            seen
        });
        (format!("ws://{addr}/echo"), handle)
    }

    // r[verify lina.std.ws]
    #[test]
    fn ws_text_and_binary_round_trip_against_a_local_socket() {
        let (url, server) = echo_server();
        let src = format!(
            r#"{{
                use std::ws;
                let c = ws::connect("{url}", 2000)!;
                ws::send_text(c, "hello lina")!;
                let a = ws::recv(c, 2000)!;
                ws::send_text(c, "{{\"id\":1,\"method\":\"Page.enable\"}}")!;
                let b = ws::recv(c, 2000)!;
                // "AAEC/w==" is the bytes 00 01 02 ff.
                ws::send_binary(c, "AAEC/w==")!;
                let bin = ws::recv(c, 2000)!;
                // Nothing is due: a short wait times out to null, and the
                // connection stays usable.
                let quiet = ws::recv(c, 50) absolve |_| "raised";
                let open_before = ws::is_open(c);
                ws::send_text(c, "bye")!;
                let closed = "";
                ws::recv(c, 2000) absolve |e| {{ closed = f"raised: {{e}}"; null }};
                let open_after = ws::is_open(c);
                ws::close(c)!;
                a == "HELLO LINA"
                    && b == "{{\"ID\":1,\"METHOD\":\"PAGE.ENABLE\"}}"
                    && bin == "AAEC/w=="
                    && quiet == null
                    && open_before
                    && closed.starts_with("raised: ws::recv: connection")
                    && !open_after
            }}"#
        );
        let out = crate::test_runner::render("", &src);
        let seen = server.join().expect("server thread");
        assert_eq!(out, "true");
        assert_eq!(
            seen,
            vec![
                "hello lina".to_string(),
                "{\"id\":1,\"method\":\"Page.enable\"}".to_string(),
                "bin:4".to_string(),
                "bye".to_string(),
            ]
        );
    }

    #[test]
    fn ws_connect_dials_wss_and_refuses_a_dead_port() {
        let dead = TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap();
        // The listener is dropped here, so the port refuses connections.
        let preamble = r#"
            use std::ws;
            use std::ws::WsConn;
            fn connect_err(url: str) -> str {
                let msg = "";
                ws::connect(url, 500) absolve |e| { msg = f"{e}"; WsConn { id: 0 } };
                msg
            }
        "#;
        let src = format!(
            r#"connect_err("wss://{dead}/").contains("tcp")
                && !connect_err("wss://{dead}/").contains("not supported")
                && connect_err("ws://{dead}/").contains("tcp")
                && connect_err("http://x/").contains("must start with ws://")"#
        );
        assert_eq!(crate::test_runner::render(preamble, &src), "true");
    }

    // r[verify lina.std.serve-dir]
    #[test]
    fn serve_dir_serves_a_file_that_get_text_reads_back() {
        let dir = std::env::temp_dir().join(format!("lina-serve-dir-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("sub")).unwrap();
        std::fs::write(dir.join("index.html"), "<h1>root</h1>").unwrap();
        std::fs::write(dir.join("sub").join("data.json"), "{\"n\": 3}").unwrap();
        let d = dir.display();
        let src = format!(
            r#"{{
                use std::http;
                let srv = http::serve_dir("{d}")!;
                let root = http::get_text(f"{{srv.url}}/", [])!;
                let json = http::get_text(f"{{srv.url}}/sub/data.json", [])!;
                let (miss, _) = http::get(f"{{srv.url}}/nope.txt", [])!;
                let (esc, _) = http::get(f"{{srv.url}}/sub/../../etc/passwd", [])!;
                let (post, _) = http::post(f"{{srv.url}}/", "x", [])!;
                http::stop(srv)!;
                http::stop(srv)!;
                let after = http::get_text(f"{{srv.url}}/", [], 500) absolve |_| "down";
                root == "<h1>root</h1>"
                    && json == "{{\"n\": 3}}"
                    && miss == 404
                    && (esc == 403 || esc == 404)
                    && post == 405
                    && srv.port > 0
                    && srv.url == f"http://127.0.0.1:{{srv.port}}"
                    && after == "down"
            }}"#
        );
        let out = crate::test_runner::render("", &src);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(out, "true");
    }

    // r[verify lina.std.serve-dir]
    #[test]
    fn serve_dir_serves_clean_urls_and_extra_headers() {
        let dir = std::env::temp_dir().join(format!("lina-serve-clean-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(dir.join("ledger.html"), "<h1>ledger</h1>").unwrap();
        std::fs::create_dir_all(dir.join("ledger")).unwrap();
        std::fs::write(dir.join("ledger").join("index.html"), "<h1>folder</h1>").unwrap();
        let d = dir.display();
        let src = format!(
            r#"{{
                use std::http;
                let srv = http::serve_dir("{d}", 0, ["Content-Security-Policy: default-src 'self'"])!;
                let clean = http::get_text(f"{{srv.url}}/ledger", [])!;
                let full = http::get_text(f"{{srv.url}}/ledger.html", [])!;
                let r = http::get_bytes(f"{{srv.url}}/ledger")!;
                let (miss, _) = http::get(f"{{srv.url}}/nope", [])!;
                let folder = http::get_text(f"{{srv.url}}/ledger/", [])!;
                let bad = http::serve_dir("{d}", 0, ["no colon"]) absolve |_| srv;
                http::stop(srv)!;
                clean == "<h1>ledger</h1>" && full == clean && miss == 404 && folder == "<h1>folder</h1>"
                    && r.headers["content-security-policy"]! == "default-src 'self'"
                    && bad.id == srv.id
            }}"#
        );
        let out = crate::test_runner::render("", &src);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(out, "true");
    }

    // r[verify lina.std.http-listen]
    #[test]
    fn listen_accept_reply_answers_a_request() {
        use std::io::{Read, Write};
        let port = std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port();
        let client = thread::spawn(move || {
            for _ in 0..100 {
                if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
                    s.write_all(b"POST /echo%20me?x=1 HTTP/1.1\r\nHost: x\r\nX-Tag: t1\r\nContent-Length: 2\r\n\r\nhi").unwrap();
                    let mut out = String::new();
                    s.read_to_string(&mut out).unwrap();
                    return out;
                }
                thread::sleep(std::time::Duration::from_millis(50));
            }
            String::new()
        });
        let src = format!(
            r#"{{
                use std::http;
                let l = http::listen({port})!;
                let idle = http::listen()!;
                let none = http::accept(idle, 1);
                http::unlisten(idle)!;
                let raised = false;
                let got = http::accept(l, 10000);
                let ok = match got {{
                    null => false,
                    r => {{
                        let q = r!;
                        http::reply(q, 200, "got " + q.body, "text/plain")!;
                        http::reply(q, 200, "again") absolve |_| {{ raised = true; }};
                        q.method == "POST" && q.path == "/echo me" && q.query == "x=1" && q.headers["x-tag"]! == "t1" && q.read_ms >= 0
                    }},
                }};
                http::unlisten(l)!;
                http::unlisten(l)!;
                ok && raised && none == null && l.port == {port} && idle.port != l.port
            }}"#
        );
        let out = crate::test_runner::render("", &src);
        let reply = client.join().unwrap();
        assert_eq!(out, "true");
        assert!(reply.starts_with("HTTP/1.1 200 OK"), "{reply}");
        assert!(reply.ends_with("got hi"), "{reply}");
    }

    /// Sends `raw` to `127.0.0.1:port` once the port takes connections and returns everything
    /// the server writes back before it closes.
    fn raw_exchange(port: u16, raw: &'static [u8]) -> thread::JoinHandle<Vec<u8>> {
        use std::io::{Read, Write};
        thread::spawn(move || {
            for _ in 0..200 {
                if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
                    s.write_all(raw).unwrap();
                    let mut out = Vec::new();
                    s.read_to_end(&mut out).unwrap();
                    return out;
                }
                thread::sleep(std::time::Duration::from_millis(25));
            }
            Vec::new()
        })
    }

    fn free_port() -> u16 {
        std::net::TcpListener::bind("127.0.0.1:0").unwrap().local_addr().unwrap().port()
    }

    // r[verify lina.std.http-listen]
    #[test]
    fn reply_sends_custom_headers_and_a_binary_body() {
        let port = free_port();
        let preflight = raw_exchange(port, b"OPTIONS /wake HTTP/1.1\r\nHost: x\r\nOrigin: https://vannevar.tech\r\n\r\n");
        let src = format!(
            r#"{{
                use std::http;
                use std::bytes;
                let l = http::listen({port}, "0.0.0.0")!;
                let q = http::accept(l, 10000)!;
                http::reply(q, 204, "", null, ["Access-Control-Allow-Origin: *", "Access-Control-Allow-Methods: GET, POST, OPTIONS"])!;
                http::unlisten(l)!;
                let m = http::listen()!;
                http::unlisten(m)!;
                q.method == "OPTIONS" && q.headers["origin"]! == "https://vannevar.tech"
                    && l.url == "http://127.0.0.1:{port}" && m.url.starts_with("http://127.0.0.1:")
            }}"#
        );
        assert_eq!(crate::test_runner::render("", &src), "true");
        let out = String::from_utf8(preflight.join().unwrap()).unwrap();
        assert!(out.starts_with("HTTP/1.1 204 No Content\r\n"), "{out}");
        assert!(out.contains("\r\nAccess-Control-Allow-Origin: *\r\n"), "{out}");
        assert!(out.contains("\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\n"), "{out}");
        assert!(!out.contains("Content-Length"), "a 204 has no length: {out}");

        let port = free_port();
        // Either request may arrive first: the script answers both the same way.
        let jpeg = raw_exchange(port, b"GET /latest.jpg HTTP/1.1\r\nHost: x\r\n\r\n");
        let head = raw_exchange(port, b"HEAD /latest.jpg HTTP/1.1\r\nHost: x\r\n\r\n");
        let src = format!(
            r#"{{
                use std::http;
                use std::bytes;
                let l = http::listen({port})!;
                let frame = bytes::from_list([255, 216, 0, 1, 2, 255, 217])!;
                let methods: [str] = [];
                let raised = 0;
                for _ in 0..2 {{
                    let q = http::accept(l, 10000)!;
                    methods.push(q.method);
                    http::reply(q, 200, frame, "image/jpeg", ["Cache-Control: max-age=5", "X-Frame-Seq: 42"])!;
                    http::reply(q, 200, "again") absolve |_| {{ raised += 1; }};
                }}
                http::unlisten(l)!;
                raised == 2 && methods.sorted() == ["GET", "HEAD"]
            }}"#
        );
        assert_eq!(crate::test_runner::render("", &src), "true");
        let out = jpeg.join().unwrap();
        let split = out.windows(4).position(|w| w == b"\r\n\r\n").expect("header end") + 4;
        let headers = String::from_utf8_lossy(&out[..split]).to_string();
        assert!(headers.contains("Content-Type: image/jpeg\r\n"), "{headers}");
        assert!(headers.contains("Content-Length: 7\r\n"), "{headers}");
        assert!(headers.contains("Cache-Control: max-age=5\r\n"), "{headers}");
        assert!(!headers.contains("no-store"), "the given Cache-Control replaces the default: {headers}");
        assert!(headers.contains("X-Frame-Seq: 42\r\n"), "{headers}");
        assert_eq!(&out[split..], &[255u8, 216, 0, 1, 2, 255, 217]);
        let out = head.join().unwrap();
        let text = String::from_utf8_lossy(&out).to_string();
        assert!(text.contains("Content-Length: 7\r\n"), "{text}");
        assert!(text.ends_with("\r\n\r\n"), "HEAD gets no body: {text:?}");
    }

    #[test]
    fn reply_refuses_a_malformed_header() {
        let port = free_port();
        let client = raw_exchange(port, b"GET / HTTP/1.1\r\nHost: x\r\n\r\n");
        let src = format!(
            r#"{{
                use std::http;
                let l = http::listen({port})!;
                let q = http::accept(l, 10000)!;
                let msg = "";
                http::reply(q, 200, "x", null, ["no colon here"]) absolve |e| {{ msg = f"{{e}}"; }};
                let split = "";
                http::reply(q, 200, "x", null, ["X-A: 1\r\nX-B: 2"]) absolve |e| {{ split = f"{{e}}"; }};
                http::reply(q, 200, "ok")!;
                http::unlisten(l)!;
                msg.contains("expected 'Name: Value'") && split.contains("bad header")
            }}"#
        );
        assert_eq!(crate::test_runner::render("", &src), "true");
        let out = String::from_utf8(client.join().unwrap()).unwrap();
        assert!(out.ends_with("\r\n\r\nok"), "{out}");
    }

    // r[verify lina.std.http-stream]
    #[test]
    fn stream_sends_server_sent_events_until_finish() {
        let port = free_port();
        let client = raw_exchange(port, b"GET /events HTTP/1.1\r\nHost: x\r\nAccept: text/event-stream\r\n\r\n");
        let src = format!(
            r#"{{
                use std::http;
                use std::bytes;
                let l = http::listen({port})!;
                let q = http::accept(l, 10000)!;
                http::stream(q, 200, null, ["X-Relay: glasses"])!;
                let a = http::send(q, ": glasses relay\n\n");
                let b = http::send(q, "data: {{\"n\":1}}\n\n");
                let c = http::send(q, bytes::from_utf8("data: 2\n\n"));
                http::finish(q);
                http::finish(q);
                let late = http::send(q, "data: late\n\n");
                let twice = false;
                http::reply(q, 200, "x") absolve |_| {{ twice = true; }};
                http::unlisten(l)!;
                a && b && c && !late && twice
            }}"#
        );
        assert_eq!(crate::test_runner::render("", &src), "true");
        let out = String::from_utf8(client.join().unwrap()).unwrap();
        assert!(out.starts_with("HTTP/1.1 200 OK\r\n"), "{out}");
        assert!(out.contains("Content-Type: text/event-stream\r\n"), "{out}");
        assert!(out.contains("X-Relay: glasses\r\n"), "{out}");
        assert!(!out.contains("Content-Length"), "{out}");
        assert!(out.ends_with("\r\n\r\n: glasses relay\n\ndata: {\"n\":1}\n\ndata: 2\n\n"), "{out}");
    }

    #[test]
    fn send_reports_a_client_that_went_away() {
        use std::io::{Read, Write};
        let port = free_port();
        // The client reads the head and hangs up at once.
        let client = thread::spawn(move || {
            for _ in 0..200 {
                if let Ok(mut s) = std::net::TcpStream::connect(("127.0.0.1", port)) {
                    s.write_all(b"GET /events HTTP/1.1\r\nHost: x\r\n\r\n").unwrap();
                    let mut buf = [0u8; 64];
                    let _ = s.read(&mut buf);
                    return;
                }
                thread::sleep(std::time::Duration::from_millis(25));
            }
        });
        let src = format!(
            r#"{{
                use std::http;
                use std::time;
                let l = http::listen({port})!;
                let q = http::accept(l, 10000)!;
                http::stream(q, 200)!;
                let pad = "data: " + "x".repeat(65536) + "\n\n";
                // The writer thread fails on the closed socket and drops its queue; send then
                // says false instead of raising.
                let gone = false;
                for _ in 0..400 {{
                    if !http::send(q, pad) {{ gone = true; break; }}
                    time::sleep_ms(5);
                }}
                http::unlisten(l)!;
                gone
            }}"#
        );
        assert_eq!(crate::test_runner::render("", &src), "true");
        client.join().unwrap();
    }

    // r[verify lina.std.serve-dir]
    #[test]
    fn serve_dir_falls_back_to_the_spa_index_and_binds_a_host() {
        let dir = std::env::temp_dir().join(format!("lina-serve-spa-{}", std::process::id()));
        std::fs::create_dir_all(dir.join("assets")).unwrap();
        std::fs::write(dir.join("index.html"), "<div id=app></div>").unwrap();
        std::fs::write(dir.join("assets").join("app.js"), "boot()").unwrap();
        let d = dir.display();
        let src = format!(
            r#"{{
                use std::http;
                let srv = http::serve_dir("{d}", 0, ["Cache-Control: no-cache"], "index.html", "0.0.0.0")!;
                let deep = http::get_text(f"{{srv.url}}/pages/welcome", [])!;
                let js = http::get_text(f"{{srv.url}}/assets/app.js", [])!;
                let head = http::request_bytes("HEAD", f"{{srv.url}}/any/route", null)!;
                let (post, _) = http::post(f"{{srv.url}}/pages/welcome", "x", [])!;
                let plain = http::serve_dir("{d}")!;
                let (miss, _) = http::get(f"{{plain.url}}/pages/welcome", [])!;
                http::stop(plain)!;
                let msg = "";
                http::serve_dir("{d}", 0, null, "nope.html") absolve |e| {{ msg = f"{{e}}"; srv }};
                http::stop(srv)!;
                deep == "<div id=app></div>" && js == "boot()" && head.status == 200
                    && head.headers["content-length"]! == "18" && post == 405 && miss == 404
                    && msg.contains("fallback") && srv.url == f"http://127.0.0.1:{{srv.port}}"
            }}"#
        );
        let out = crate::test_runner::render("", &src);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(out, "true");
    }

    // r[verify lina.std.ws-server]
    #[test]
    fn ws_listen_accept_round_trips_with_ws_connect() {
        let src = r#"{
            use std::ws;
            let l = ws::listen()!;
            let none = ws::accept(l, 1);
            let c = ws::connect(l.url + "/paperbot?v=2", 2000)!;
            let p = ws::accept(l, 2000)!;
            ws::send_text(c, "lease_request")!;
            let got = ws::recv(p.conn, 2000)!;
            ws::send_text(p.conn, "lease_grant")!;
            let back = ws::recv(c, 2000)!;
            // "AAEC/w==" is the bytes 00 01 02 ff, server to client.
            ws::send_binary(p.conn, "AAEC/w==")!;
            let bin = ws::recv(c, 2000)!;
            let quiet = ws::recv(p.conn, 20) absolve |_| "raised";
            ws::close(c)!;
            let closed = "";
            ws::recv(p.conn, 2000) absolve |e| { closed = f"{e}"; null };
            ws::unlisten(l)!;
            ws::unlisten(l)!;
            let after = ws::connect(l.url, 300) absolve |_| p.conn;
            none == null && got == "lease_request" && back == "lease_grant" && bin == "AAEC/w=="
                && quiet == null && p.path == "/paperbot" && p.query == "v=2"
                && p.headers["upgrade"]!.to_lower() == "websocket"
                && closed.contains("closed by peer") && !ws::is_open(p.conn)
                && after.id == p.conn.id && l.url == f"ws://127.0.0.1:{l.port}"
        }"#;
        assert_eq!(crate::test_runner::render("", src), "true");
    }

    #[test]
    fn ws_listen_takes_lan_binds_and_several_peers() {
        let src = r#"{
            use std::ws;
            let l = ws::listen(0, "0.0.0.0")!;
            let a = ws::connect(l.url + "/a", 2000)!;
            let b = ws::connect(l.url + "/b", 2000)!;
            let p1 = ws::accept(l, 2000)!;
            let p2 = ws::accept(l, 2000)!;
            let paths = [p1.path, p2.path].sorted();
            for p in [p1, p2] { ws::send_text(p.conn, "hi " + p.path)!; }
            let ra = ws::recv(a, 2000)!;
            let rb = ws::recv(b, 2000)!;
            ws::close(a)!; ws::close(b)!;
            ws::unlisten(l)!;
            paths == ["/a", "/b"] && ra == "hi /a" && rb == "hi /b" && l.url.starts_with("ws://127.0.0.1:")
        }"#;
        assert_eq!(crate::test_runner::render("", src), "true");
    }
}
