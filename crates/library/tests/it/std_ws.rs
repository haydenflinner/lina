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
    fn ws_connect_refuses_wss_and_a_dead_port() {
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
            r#"connect_err("wss://example.invalid/").contains("wss:// is not supported")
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
                        q.method == "POST" && q.path == "/echo me" && q.query == "x=1" && q.headers["x-tag"]! == "t1"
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
}
