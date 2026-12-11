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
}
