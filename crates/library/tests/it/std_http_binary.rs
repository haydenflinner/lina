//! Binary request-body round-trip tests for `std::http::accept` (`HttpRequest.body_bytes`).

#[cfg(feature = "http")]
mod net {
    use std::{
        io::{Read, Write},
        net::{TcpListener, TcpStream},
        thread,
        time::Duration,
    };

    fn free_port() -> u16 {
        TcpListener::bind("127.0.0.1:0")
            .unwrap()
            .local_addr()
            .unwrap()
            .port()
    }

    fn build_binary_glb_fixture() -> Vec<u8> {
        let mut json_chunk = br#"{"asset":{"version":"2.0"}}"#.to_vec();
        while json_chunk.len() % 4 != 0 {
            json_chunk.push(b' ');
        }

        // Embedded NULs plus every non-UTF-8 high byte 0x80..=0xFF (132 bytes, 4-byte aligned).
        let mut bin_chunk = vec![0x00u8, 0xFF, 0xFE, 0x00];
        bin_chunk.extend(0x80u8..=0xFFu8);
        assert_eq!(bin_chunk.len() % 4, 0);

        let total_len = (12 + 8 + json_chunk.len() + 8 + bin_chunk.len()) as u32;
        let mut glb = Vec::with_capacity(total_len as usize);
        glb.extend_from_slice(b"glTF");
        glb.extend_from_slice(&2u32.to_le_bytes());
        glb.extend_from_slice(&total_len.to_le_bytes());
        glb.extend_from_slice(&(json_chunk.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"JSON");
        glb.extend_from_slice(&json_chunk);
        glb.extend_from_slice(&(bin_chunk.len() as u32).to_le_bytes());
        glb.extend_from_slice(b"BIN\0");
        glb.extend_from_slice(&bin_chunk);
        assert_eq!(glb.len(), total_len as usize);
        glb
    }

    fn hex_lower(bytes: &[u8]) -> String {
        let mut out = String::with_capacity(bytes.len() * 2);
        for &b in bytes {
            out.push_str(&format!("{b:02x}"));
        }
        out
    }

    // r[verify http.binary.request-body]
    #[test]
    fn accept_preserves_raw_binary_glb_body_bytes() {
        let port = free_port();
        let glb = build_binary_glb_fixture();
        let expected_len = glb.len();
        let expected_hex = hex_lower(&glb);
        let req_bytes = {
            let mut raw = format!(
                "POST /v1/blender/push HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nContent-Type: model/gltf-binary\r\nContent-Length: {expected_len}\r\n\r\n"
            )
            .into_bytes();
            raw.extend_from_slice(&glb);
            raw
        };

        let client = thread::spawn(move || {
            for _ in 0..200 {
                if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
                    stream.write_all(&req_bytes).unwrap();
                    let mut out = Vec::new();
                    stream.read_to_end(&mut out).unwrap();
                    return out;
                }
                thread::sleep(Duration::from_millis(25));
            }
            Vec::new()
        });

        let src = format!(
            r#"{{
                use std::http;
                let l = http::listen({port})!;
                let q = http::accept(l, 10000)!;
                let ok = q.method == "POST"
                    && q.path == "/v1/blender/push"
                    && q.headers["content-type"]! == "model/gltf-binary"
                    && q.headers["content-length"]! == "{expected_len}"
                    && q.body_bytes.len() == {expected_len}
                    && q.body_bytes.read_u32_le(0)! == 1179937895
                    && q.body_bytes.read_u32_le(4)! == 2
                    && q.body_bytes.read_u32_le(8)! == {expected_len}
                    && q.body_bytes.to_hex() == "{expected_hex}";
                http::reply(q, 200, q.body_bytes, "model/gltf-binary")!;
                http::unlisten(l)!;
                ok
            }}"#
        );

        let out = crate::test_runner::render("", &src);
        let reply = client.join().unwrap();
        assert_eq!(out, "true");

        let split = reply
            .windows(4)
            .position(|w| w == b"\r\n\r\n")
            .expect("HTTP response header boundary")
            + 4;
        let head = String::from_utf8_lossy(&reply[..split]);
        assert!(head.starts_with("HTTP/1.1 200 OK\r\n"), "{head}");
        assert!(
            head.contains("Content-Type: model/gltf-binary\r\n"),
            "{head}"
        );
        assert!(
            head.contains(&format!("Content-Length: {expected_len}\r\n")),
            "{head}"
        );
        assert_eq!(
            &reply[split..],
            glb.as_slice(),
            "binary GLB payload must round-trip byte-for-byte with zero U+FFFD corruption"
        );
    }

    // r[verify http.binary.request-body]
    #[test]
    fn accept_keeps_text_and_empty_bodies_compatible_with_body_bytes() {
        let port = free_port();
        let client = thread::spawn(move || {
            let mut responses = Vec::new();
            let payloads: [&[u8]; 2] = [
                b"GET /empty HTTP/1.1\r\nHost: 127.0.0.1\r\n\r\n",
                b"POST /text HTTP/1.1\r\nHost: 127.0.0.1\r\nContent-Type: text/plain\r\nContent-Length: 11\r\n\r\nhello world",
            ];
            for req in payloads {
                let mut sent = false;
                for _ in 0..200 {
                    if let Ok(mut stream) = TcpStream::connect(("127.0.0.1", port)) {
                        stream.write_all(req).unwrap();
                        let mut out = Vec::new();
                        stream.read_to_end(&mut out).unwrap();
                        responses.push(String::from_utf8(out).unwrap());
                        sent = true;
                        break;
                    }
                    thread::sleep(Duration::from_millis(25));
                }
                assert!(sent, "failed to connect to local listener on port {port}");
            }
            responses
        });

        let src = format!(
            r#"{{
                use std::http;
                let l = http::listen({port})!;
                let q1 = http::accept(l, 10000)!;
                let ok1 = q1.method == "GET"
                    && q1.path == "/empty"
                    && q1.body == ""
                    && q1.body_bytes.len() == 0;
                http::reply(q1, 200, "empty-ok", "text/plain")!;
                let q2 = http::accept(l, 10000)!;
                let ok2 = q2.method == "POST"
                    && q2.path == "/text"
                    && q2.headers["content-length"]! == "11"
                    && q2.body == "hello world"
                    && q2.body_bytes.len() == 11
                    && q2.body_bytes.to_utf8()! == "hello world";
                http::reply(q2, 200, q2.body, "text/plain")!;
                http::unlisten(l)!;
                ok1 && ok2
            }}"#
        );

        let out = crate::test_runner::render("", &src);
        let responses = client.join().unwrap();
        assert_eq!(out, "true");
        assert_eq!(responses.len(), 2);
        assert!(
            responses[0].ends_with("\r\n\r\nempty-ok"),
            "{}",
            responses[0]
        );
        assert!(
            responses[1].ends_with("\r\n\r\nhello world"),
            "{}",
            responses[1]
        );
    }
}
