//! Wall-clock probe for a real page-shaped program. Pass the source path;
//! with `MIMAS_COMPILE_TIMING=1` the pipeline prints phase laps for a cold
//! cache-off compile, a prime, and repeated warm compiles in one process.

use std::time::Instant;

use mimas::{library, Vm};

fn compile_once(label: &str, src: &str) {
    let start = Instant::now();
    Vm::compile(src, library::std).unwrap_or_else(|e| panic!("{label} failed to compile: {e}"));
    println!("LAP {label}: {:?}", start.elapsed());
}

fn main() {
    let path = std::env::args().nth(1).expect("usage: pagetime <source>");
    let src = std::fs::read_to_string(path).expect("source reads");
    compile::body_cache_off(|| compile_once("page_cold_cacheoff", &src));
    compile_once("page_prime", &src);
    compile_once("page_warm", &src);
    compile_once("page_warm_again", &src);
    compile_once("page_warm_third", &src);
}
