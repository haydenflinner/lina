//! `std::bytes` and the binary halves of `std::fs`, `std::http`, `std::process`,
//! `std::crypto` and `std::archive`, driven from Lina source. Every payload holds
//! bytes that are not UTF-8 (`00 ff d8 fe 89 50 ...`), so a text path anywhere
//! would corrupt it.

/// Bytes no UTF-8 decoder accepts as they stand: a NUL, a lone `0xFF`, a JPEG SOI, a PNG magic.
const NON_UTF8: &str = "[0x00, 0xFF, 0xD8, 0xFE, 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x80, 0xC0]";

fn tmp_dir(tag: &str) -> std::path::PathBuf {
    let dir = std::env::temp_dir().join(format!("lina-bytes-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

// r[verify lina.std.bytes]
test_run!(
    bytes_round_trips_hex_base64_list_and_utf8,
    &format!(
        r#"{{
            use std::bytes;
            let b = bytes::from_list({NON_UTF8})!;
            b.len() == 14
                && b.get(1)! == 255
                && bytes::from_hex(b.to_hex())! == b
                && bytes::from_base64(b.to_base64())! == b
                && bytes::from_list(b.to_list())! == b
                && b.to_hex() == "00ffd8fe89504e470d0a1a0a80c0"
                && (b.to_utf8() absolve |_| "refused") == "refused"
                && bytes::from_utf8("héllo").len() == 6
                && bytes::from_utf8("héllo").to_utf8()! == "héllo"
                && (bytes::from_list([256]) absolve |_| bytes::zeros(1)) == bytes::zeros(1)
                && (b.get(14) absolve |_| -1) == -1
        }}"#
    ) => "true"
);

test_run!(
    bytes_slice_concat_join_find,
    r#"{
        use std::bytes;
        let jpeg = bytes::from_list([0x00, 0xFF, 0xD8, 0x01, 0xFF, 0xD9, 0xFF, 0xD8, 0x02, 0xFF, 0xD9])!;
        let soi = bytes::from_list([0xFF, 0xD8])!;
        let eoi = bytes::from_list([0xFF, 0xD9])!;
        let first = jpeg.find(soi);
        let end = jpeg.find(eoi, first + 2);
        let second = jpeg.find(soi, end + 2);
        let frame = jpeg.slice(first, end + 2);
        first == 1 && end == 4 && second == 6
            && jpeg.find(bytes::from_list([0xAB])!) == -1
            && jpeg.find(soi, 100) == -1
            && frame.to_hex() == "ffd801ffd9"
            && jpeg.slice(-5, 2).to_hex() == "00ff"
            && jpeg.slice(9, 100).to_hex() == "ffd9"
            && jpeg.slice(5, 3).len() == 0
            && soi.concat(eoi).to_hex() == "ffd8ffd9"
            && bytes::join([soi, eoi, soi]).to_hex() == "ffd8ffd9ffd8"
            && bytes::join([]).len() == 0
            && frame.starts_with(soi) && frame.ends_with(eoi) && !frame.starts_with(eoi)
    }"# => "true"
);

test_run!(
    bytes_fixed_width_framing_helpers,
    r#"{
        use std::bytes;
        let f = bytes::join([
            bytes::u32_le(0xFFFFFFFF)!, bytes::u32_be(0x01020304)!, bytes::u16_le(0xBEEF)!,
            bytes::i64_le(-5), bytes::f64_le(748.5), bytes::u64_le(1 << 40), bytes::f32_le(0.5),
        ]);
        let patched = bytes::write_u32_le(bytes::zeros(8), 4, 120)!;
        f.len() == 38
            && f.read_u32_le(0)! == 4294967295
            && f.read_u32_be(4)! == 0x01020304
            && f.read_u32_le(4)! == 0x04030201
            && f.read_u16_le(8)! == 0xBEEF
            && f.read_u16_be(8)! == 0xEFBE
            && f.read_i64_le(10)! == -5
            && f.read_u64_le(10)! == -5
            && f.read_f64_le(18)! == 748.5
            && f.read_u64_le(26)! == 1 << 40
            && f.read_f32_le(34)! == 0.5
            && f.read_i32_le(0)! == -1
            && patched.read_u32_le(4)! == 120 && patched.read_u32_le(0)! == 0
            && (f.read_u32_le(35) absolve |_| -1) == -1
            && (f.read_u32_le(-1) absolve |_| -1) == -1
            && (bytes::u32_le(-1) absolve |_| bytes::zeros(0)).len() == 0
            && (bytes::write_u32_le(bytes::zeros(3), 0, 1) absolve |_| bytes::zeros(0)).len() == 0
            && bytes::patch(bytes::zeros(4), 1, bytes::from_list([7, 8])!)!.to_hex() == "00070800"
    }"# => "true"
);

test_run_display!(
    bytes_display_shows_length_and_a_hex_preview,
    r#"std::bytes::from_list([0, 255, 216])!"# => "<bytes 3: 00 ff d8>"
);

test_run!(
    bytes_equality_is_by_content,
    r#"std::bytes::from_utf8("ab") == std::bytes::from_list([97, 98])! && std::bytes::from_utf8("ab") != std::bytes::from_utf8("abc")"# => "true"
);

// r[verify lina.std.fs-bytes]
#[test]
fn fs_binary_read_write_range_append() {
    let dir = tmp_dir("fs");
    // A Lina string literal: `\` would start an escape, and `/` works on Windows too.
    let d = dir.display().to_string().replace('\\', "/");
    let src = format!(
        r#"{{
            use std::bytes;
            use std::fs;
            let raw = bytes::from_list({NON_UTF8})!;
            let p = "{d}/blob.bin";
            fs::write_bytes(p, raw)!;
            let back = fs::read_bytes(p)!;
            fs::append_bytes(p, bytes::from_list([0xFF])!)!;
            let text_refused = (fs::read(p) absolve |_| "refused") == "refused";
            back == raw
                && fs::size(p)! == 15
                && fs::read_range(p, 2, 3)!.to_hex() == "d8fe89"
                && fs::read_range(p, 12, 100)!.to_hex() == "80c0ff"
                && fs::read_range(p, 99, 4)!.len() == 0
                && (fs::read_range(p, -1, 4) absolve |_| bytes::zeros(1)).len() == 1
                && (fs::read_bytes("{d}/missing") absolve |_| bytes::zeros(2)).len() == 2
                && text_refused
        }}"#
    );
    let out = crate::test_runner::render("", &src);
    let disk = std::fs::read(dir.join("blob.bin")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(out, "true");
    assert_eq!(
        disk,
        [0x00, 0xFF, 0xD8, 0xFE, 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A, 0x80, 0xC0, 0xFF]
    );
}

// r[verify lina.std.crypto-blake3]
#[test]
fn blake3_bytes_file_and_group_cvs() {
    use blake3::hazmat::{ChainingValue, Mode, merge_subtrees_non_root, merge_subtrees_root};
    let dir = tmp_dir("b3");
    // 3 groups and a bit: 64 KiB groups, the last one short.
    let data: Vec<u8> = (0..200_000u32).map(|i| (i.wrapping_mul(2_654_435_761) >> 24) as u8).collect();
    std::fs::write(dir.join("data.bin"), &data).unwrap();
    let want = blake3::hash(&data).to_hex().to_string();
    let d = dir.display().to_string().replace('\\', "/");
    let src = format!(
        r#"{{
            use std::bytes;
            use std::crypto;
            use std::fs;
            let data = fs::read_bytes("{d}/data.bin")!;
            let cvs = crypto::blake3_group_cvs(data, 6)!;
            fs::write_bytes("{d}/cvs.bin", cvs)!;
            crypto::blake3_bytes(data) == "{want}"
                && crypto::blake3_file("{d}/data.bin")! == "{want}"
                && crypto::blake3_bytes(bytes::zeros(0)) == "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
                && cvs.len() == 4 * 32
                && crypto::blake3_group_cvs(bytes::zeros(0), 6)!.len() == 32
                && (crypto::blake3_group_cvs(bytes::zeros(1), 21) absolve |_| bytes::zeros(1)).len() == 1
                && crypto::sha256_bytes(bytes::from_utf8("abc")) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        }}"#
    );
    let out = crate::test_runner::render("", &src);
    let cvs = std::fs::read(dir.join("cvs.bin")).unwrap();
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(out, "true");
    // The group chaining values merge to the file's hash: the left-balanced tree over four
    // groups is ((g0 g1) (g2 g3)).
    let cv = |i: usize| -> ChainingValue { cvs[i * 32..i * 32 + 32].try_into().unwrap() };
    let left = merge_subtrees_non_root(&cv(0), &cv(1), Mode::Hash);
    let right = merge_subtrees_non_root(&cv(2), &cv(3), Mode::Hash);
    assert_eq!(merge_subtrees_root(&left, &right, Mode::Hash).to_hex().to_string(), want);
}

// r[verify lina.std.archive-bytes]
test_run!(
    gzip_and_zstd_round_trip_binary,
    &format!(
        r#"{{
            use std::archive;
            use std::bytes;
            let raw = bytes::join([bytes::from_list({NON_UTF8})!, bytes::zeros(5000)]);
            let gz = archive::gzip_compress(raw)!;
            let gz9 = archive::gzip_compress(raw, 9)!;
            let z = archive::zstd_compress(raw)!;
            let z19 = archive::zstd_compress(raw, 19)!;
            let two_members = bytes::concat(gz, archive::gzip_compress(bytes::from_utf8("tail"))!);
            archive::gzip_decompress(gz)! == raw
                && archive::gzip_decompress(gz9)! == raw
                && gz.starts_with(bytes::from_list([0x1F, 0x8B])!)
                && gz.len() < raw.len()
                && archive::zstd_decompress(z)! == raw
                && archive::zstd_decompress(z19)! == raw
                && z.read_u32_le(0)! == 0xFD2FB528
                && archive::gzip_decompress(two_members)!.len() == raw.len() + 4
                && (archive::gzip_decompress(bytes::from_list([1, 2, 3])!) absolve |_| bytes::zeros(1)).len() == 1
                && (archive::zstd_decompress(bytes::from_list([1, 2, 3])!) absolve |_| bytes::zeros(1)).len() == 1
        }}"#
    ) => "true"
);

#[test]
fn zip_entries_are_bytes() {
    let dir = tmp_dir("zip");
    let d = dir.display().to_string().replace('\\', "/");
    let src = format!(
        r#"{{
            use std::archive;
            use std::bytes;
            let raw = bytes::from_list({NON_UTF8})!;
            archive::zip_write("{d}/a.zip", {{"img.bin": raw, "note.txt": bytes::from_utf8("hi")}})!;
            archive::zip_list("{d}/a.zip")! == ["img.bin", "note.txt"]
                && archive::zip_read("{d}/a.zip", "img.bin")! == raw
                && archive::zip_read_text("{d}/a.zip", "note.txt")! == "hi"
        }}"#
    );
    let out = crate::test_runner::render("", &src);
    let _ = std::fs::remove_dir_all(&dir);
    assert_eq!(out, "true");
}

// r[verify lina.std.process-bytes]
#[cfg(unix)]
test_run!(
    process_output_bytes_round_trips_a_binary_pipe,
    &format!(
        r#"{{
            use std::bytes;
            use std::process;
            let raw = bytes::join([bytes::from_list({NON_UTF8})!, bytes::zeros(300000)]);
            let echoed = process::output_bytes("cat", [], raw)!;
            let quiet = process::output_bytes("true", [])!;
            let failed = process::output_bytes("sh", ["-c", "printf 'x\\377' >&2; exit 3"])!;
            let missing = (process::output_bytes("/no/such/program", []) absolve |_| quiet).code;
            echoed.code == 0 && echoed.signal == null && echoed.stdout == raw && echoed.stderr.len() == 0
                && quiet.code == 0 && quiet.stdout.len() == 0
                && failed.code == 3 && failed.stderr.to_hex() == "78ff"
                && missing == 0
        }}"#
    ) => "true"
);

#[cfg(unix)]
test_run!(
    spawned_child_streams_binary_stdin_and_stdout,
    &format!(
        r#"{{
            use std::bytes;
            use std::process;
            use std::process::SpawnOpts;
            let raw = bytes::from_list({NON_UTF8})!;
            let child = process::spawn("cat", [], SpawnOpts::new().stdin("pipe").stdout("bytes"))!;
            child.write_stdin_bytes(raw)!;
            // nothing more is due until the next write: a short read comes back empty
            let first = bytes::zeros(0);
            while first.len() < raw.len() {{
                first = first.concat(child.read_stdout_bytes(2000)!);
            }}
            let idle = child.read_stdout_bytes(30)!;
            child.write_stdin_bytes(raw)!;
            child.close_stdin();
            let rest = bytes::zeros(0);
            while true {{
                let chunk = child.read_stdout_bytes(2000);
                if chunk == null {{ break; }}
                rest = rest.concat(chunk!);
            }}
            let status = child.wait()!;
            first == raw && idle.len() == 0 && rest == raw && status.code == 0
        }}"#
    ) => "true"
);

#[cfg(feature = "http")]
mod net {
    // r[verify lina.std.http-bytes]
    #[test]
    fn http_range_reads_against_serve_dir() {
        let dir = super::tmp_dir("http");
        let blob: Vec<u8> = (0..=255u8).chain(0..=255u8).collect();
        std::fs::write(dir.join("blob.bin"), &blob).unwrap();
        let d = dir.display().to_string().replace('\\', "/");
        let src = format!(
            r#"{{
                use std::bytes;
                use std::http;
                let srv = http::serve_dir("{d}")!;
                let url = f"{{srv.url}}/blob.bin";
                let head = http::request_bytes("HEAD", url, null)!;
                let mid = http::get_bytes(url, ["Range: bytes=254-257"])!;
                let tail = http::get_bytes(url, ["Range: bytes=-3"], 5000)!;
                let open = http::get_bytes(url, ["Range: bytes=510-"])!;
                let past = http::get_bytes(url, ["Range: bytes=600-700"])!;
                let full = http::get_bytes(url)!;
                let missing = http::get_bytes(f"{{srv.url}}/nope.bin")!;
                let log = http::served(srv, true);
                let after_clear = http::served(srv);
                http::stop(srv)!;
                let ranged = log.filter(|q| q.status == 206);
                head.status == 200 && head.body.len() == 0
                    && head.headers["accept-ranges"] == "bytes"
                    && head.headers["content-length"] == "512"
                    && mid.status == 206 && mid.body.to_hex() == "feff0001"
                    && mid.headers["content-range"] == "bytes 254-257/512"
                    && tail.status == 206 && tail.body.to_hex() == "fdfeff"
                    && open.body.to_hex() == "feff"
                    && past.status == 416 && past.headers["content-range"] == "bytes */512"
                    && full.status == 200 && full.body.len() == 512
                    && full.body.slice(254, 258) == mid.body
                    && missing.status == 404
                    && log.len() == 7
                    && ranged.len() == 3
                    && ranged[0].range == "bytes=254-257" && ranged[0].bytes == 4
                    && ranged[1].range == "bytes=509-511"
                    && log[0].method == "HEAD" && log[0].bytes == 0
                    && after_clear.len() == 0
            }}"#
        );
        let out = crate::test_runner::render("", &src);
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(out, "true");
    }

    #[test]
    fn http_request_bytes_posts_a_binary_body() {
        use std::io::{Read, Write};
        // A one-shot server that answers with the body it received, reversed.
        let listener = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let addr = listener.local_addr().unwrap();
        let server = std::thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut buf = Vec::new();
            let mut chunk = [0u8; 4096];
            let (head_end, len) = loop {
                let n = s.read(&mut chunk).unwrap();
                buf.extend_from_slice(&chunk[..n]);
                if let Some(p) = buf.windows(4).position(|w| w == b"\r\n\r\n") {
                    let head = String::from_utf8_lossy(&buf[..p]).to_ascii_lowercase();
                    let len = head
                        .lines()
                        .find_map(|l| l.strip_prefix("content-length:"))
                        .map(|v| v.trim().parse::<usize>().unwrap())
                        .unwrap_or(0);
                    break (p + 4, len);
                }
            };
            while buf.len() < head_end + len {
                let n = s.read(&mut chunk).unwrap();
                buf.extend_from_slice(&chunk[..n]);
            }
            let mut body = buf[head_end..head_end + len].to_vec();
            body.reverse();
            let head = format!(
                "HTTP/1.1 200 OK\r\nContent-Length: {}\r\nX-Seen: {len}\r\nConnection: close\r\n\r\n",
                body.len()
            );
            s.write_all(head.as_bytes()).unwrap();
            s.write_all(&body).unwrap();
        });
        let src = format!(
            r#"{{
                use std::bytes;
                use std::http;
                let body = bytes::from_list([0x00, 0xFF, 0xD8, 0x80])!;
                let r = http::request_bytes("POST", "http://{addr}/echo", body, ["Content-Type: application/octet-stream"])!;
                r.status == 200 && r.body.to_hex() == "80d8ff00" && r.headers["x-seen"] == "4"
            }}"#
        );
        let out = crate::test_runner::render("", &src);
        server.join().unwrap();
        assert_eq!(out, "true");
    }
}
