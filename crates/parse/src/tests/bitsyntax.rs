// r[verify lina.bitsyntax.syntax]
// r[verify lina.bitsyntax.match]
use crate::{BitSegment, BitValue, Endian, Parser, SegmentSize, SegmentType, Signedness};

fn parse_src(src: &str) -> (crate::Ast, Vec<shared::Error>) {
    Parser::new(crate::lex::Lexer::new(
        src,
        0,
        "bitsyntax_test.lina".to_string(),
    ))
    .into_ast()
}

#[test]
fn parses_bit_construct_fixed_widths_and_endianness() {
    let src = "let frame = <<0x89:8, 258:16-big, 513:16-little, \"PNG\":utf8>>;";
    let (_ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
}

#[test]
fn parses_bit_construct_sub_byte_and_dynamic_size() {
    let src = r#"
let ver = 4;
let ihl = 5;
let len = 2;
let payload = std::bytes::from_utf8("hi");
let pkt = <<ver:4, ihl:4, len:8, payload:bytes-size(len)>>;
"#;
    let (_ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
}

#[test]
fn parses_bit_match_with_dynamic_size_utf8_and_trailing_rest() {
    let src = r#"
fn decode(buf: std::bytes::Bytes) -> int {
    match buf {
        <<"HDR":utf8, ver:8, len:16-big, body:bytes-size(len), rest:bytes>> => {
            ver + body.len() + rest.len()
        }
        <<0x01:8, x:16-signed-little>> if x < 0 => -x,
        <<_:8, b:8>> => b,
        _ => 0,
    }
}
"#;
    let (_ast, errors) = parse_src(src);
    assert!(errors.is_empty(), "unexpected parse errors: {errors:?}");
}

#[test]
fn preserves_infix_bit_shift_operators() {
    let src = "let a = 1 << 4;\nlet b = a >> 2;\nlet c = b + 1;";
    let (_ast, errors) = parse_src(src);
    assert!(
        errors.is_empty(),
        "infix << and >> must stay bit-shifts: {errors:?}"
    );
}

#[test]
fn rejects_invalid_bit_widths_and_non_trailing_rest() {
    let (_ast1, errs1) = parse_src("let bad = <<1:0>>;");
    assert!(!errs1.is_empty(), "width 0 must be rejected");

    let (_ast2, errs2) = parse_src("let bad = <<1:65>>;");
    assert!(!errs2.is_empty(), "int width > 64 must be rejected");

    let (_ast3, errs3) = parse_src("let bad = <<1.5:16-float>>;");
    assert!(!errs3.is_empty(), "float width 16 must be rejected");

    let (_ast4, errs4) = parse_src(
        "fn f(b: std::bytes::Bytes) -> int { match b { <<rest:bytes, tag:8>> => tag, _ => 0 } }",
    );
    assert!(!errs4.is_empty(), "non-trailing rest must be rejected");
}

#[test]
fn validate_bit_segments_accepts_valid_and_rejects_bad_unit() {
    let ok = vec![BitSegment {
        value: BitValue::LiteralInt(42),
        seg_type: SegmentType::Int,
        endian: Endian::Little,
        signedness: Signedness::Unsigned,
        size: SegmentSize::Fixed(16),
        unit: 1,
        location: shared::Location::default(),
    }];
    assert!(crate::validate_bit_segments(&ok, false).is_empty());

    let bad_unit = vec![BitSegment {
        unit: 0,
        ..ok[0].clone()
    }];
    assert_eq!(crate::validate_bit_segments(&bad_unit, false).len(), 1);
}

// r[verify lina.int.range]
#[test]
fn parses_bit_construct_hex_with_underscores_and_rejects_malformed() {
    let ok = "let frame = <<0x89_Ab:16-big, 0x7fff_ffff_ffff_ffff:64, 0xffff_ffff_ffff_ffff:64>>;";
    let (_ast, errs) = parse_src(ok);
    assert!(errs.is_empty(), "unexpected parse errors: {errs:?}");

    let (_ast_over, errs_over) = parse_src("let bad = <<0x1_0000_0000_0000_0000:64>>;");
    assert!(
        !errs_over.is_empty(),
        "65-bit grouped hex must be rejected in bit-syntax"
    );

    let (_ast_bad, errs_bad) = parse_src("let bad = <<0x_ff:8>>;");
    assert!(
        !errs_bad.is_empty(),
        "malformed hex separator must be rejected in bit-syntax"
    );
}
