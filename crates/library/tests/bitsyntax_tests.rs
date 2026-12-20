// r[verify lina.bitsyntax.syntax]
// r[verify lina.bitsyntax.match]
// r[verify lina.bitsyntax.slice]
// r[verify lina.iolist.bytes-tree]
// r[verify lina.iolist.string-tree]
use vm::Vm;

fn run(src: &str) {
    Vm::execute(src, library::std).unwrap_or_else(|e| panic!("unexpected vm error:\n{e:?}"));
}

#[test]
fn bit_syntax_fixed_endian_signed_utf8_and_rest_roundtrip() {
    let src = r#"
use std::bytes;

let frame = <<0x89:8, 0x0102:16-big, 0x0304:16-little, -5:8-signed, "PNG":utf8, 0xAA:8, 0xBB:8>>;
check frame.len() == 11;

let parsed = match frame {
    <<magic:8, be16:16-big, le16:16-little, s8:8-signed, "PNG":utf8, rest:bytes>> => {
        check magic == 0x89;
        check be16 == 0x0102;
        check le16 == 0x0304;
        check s8 == -5;
        check rest.len() == 2;
        check rest.view_offset() == 9;
        check rest.backing_len() == 11;
        check frame.shares_backing(rest);
        check rest.to_hex() == "aabb";
        1
    }
    _ => 0,
};
check parsed == 1;
"#;
    run(src);
}

#[test]
fn bit_syntax_dynamic_size_and_sub_byte_packing() {
    let src = r#"
use std::bytes;

let packed = <<4:4, 5:4, 0xAB:8>>;
check packed.to_hex() == "45ab";

let ok_bits = match packed {
    <<ver:4, ihl:4, tos:8>> => ver == 4 && ihl == 5 && tos == 0xAB,
    _ => false,
};
check ok_bits;

let payload = bytes::from_utf8("hello");
let dyn_frame = <<payload.len():8, payload:bytes, "OK":utf8>>;
let decoded = match dyn_frame {
    <<n:8, body:bytes-size(n), tag:utf8>> => {
        check body.shares_backing(dyn_frame);
        check body.view_offset() == 1;
        check body.view_len() == 5;
        body.to_utf8()! == "hello" && tag == "OK"
    }
    _ => false,
};
check decoded;
"#;
    run(src);
}

#[test]
fn bit_syntax_fallthrough_and_invalid_width_rejection() {
    let src = r#"
use std::bytes;

let short = bytes::from_hex("0241")!;
let picked = match short {
    <<0x01:8, _rest:bytes>> => 1,
    <<0x02:8, x:8>> => x,
    _ => -1,
};
check picked == 65;

let bad_int = bytes::bit_read_int(short, 0, 65, true, false) absolve |_| -1;
check bad_int == -1;
let bad_zero = bytes::bit_read_int(short, 0, 0, true, false) absolve |_| -1;
check bad_zero == -1;
let bad_pack = bytes::bit_pack_int_checked(1, 0, true, false) absolve |_| bytes::zeros(0);
check bad_pack.len() == 0;
let bad_float = bytes::bit_read_float(short, 0, 16, true) absolve |_| -1.0;
check bad_float == -1.0;
"#;
    run(src);
}

#[test]
fn bytes_tree_and_string_tree_flatten_parity() {
    let src = r#"
use std::bytes;
use std::BytesTree;
use std::StringTree;

let t0 = BytesTree::empty();
check t0.is_empty();
check t0.byte_size() == 0;
check t0.chunk_count() == 0;

let t1 = t0.append_str("HDR:").append_bytes(bytes::from_hex("0102")!);
let t2 = BytesTree::from_str("END");
let all = t1.append(t2).prepend_str("[");
check all.byte_size() == 10;
check all.chunk_count() == 4;
let flat = all.to_bytes();
check flat == bytes::concat(bytes::from_utf8("[HDR:"), bytes::concat(bytes::from_hex("0102")!, bytes::from_utf8("END")));
check all.flatten_to_iovecs().len() == 4;

let s = StringTree::from_str("hello")
    .append_str(" ")
    .append(StringTree::from_str("world"))
    .prepend_str("> ");
check s.byte_size() == 13;
check s.chunk_count() == 4;
check s.to_str() == "> hello world";
check s.to_bytes_tree().to_bytes() == bytes::from_utf8("> hello world");
"#;
    run(src);
}
