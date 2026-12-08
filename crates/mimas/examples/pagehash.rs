//! Compile a page-shaped program and print stable byte hashes. With
//! `old new` arguments, compiles base, the one-edit variant, then base again
//! in one process — the shape incremental parsing must keep byte-identical.

use mimas::{library, Vm};

fn hash(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf29ce484222325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x100000001b3);
    }
    h
}

fn compile_once(label: &str, src: &str) {
    let (program, _) = Vm::compile_parts(&[("<compile>", src)], library::std)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    println!("{label} {} {:016x}", program.bytes.len(), hash(&program.bytes));
}

fn main() {
    let mut args = std::env::args().skip(1);
    let path = args.next().expect("usage: pagehash <source> [old new]");
    let src = std::fs::read_to_string(path).expect("source reads");
    if let (Some(old), Some(new)) = (args.next(), args.next()) {
        let edited = src.replacen(&old, &new, 1);
        assert_ne!(src, edited, "edit pattern must occur");
        compile_once("base_prime", &src);
        compile_once("edit", &edited);
        compile_once("base_again", &src);
    } else {
        compile_once("prime", &src);
        compile_once("warm", &src);
    }
}
