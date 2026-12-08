//! Wall-clock probe for the compile floor. `MIMAS_COMPILE_TIMING=1` makes the
//! pipeline print its phase laps between the labelled total lines; the labels
//! make clear which compile the phase block belongs to.

use std::time::Instant;

use mimas::{library, Vm};

fn compile_once(label: &str, src: &str) {
    let start = Instant::now();
    Vm::compile(src, library::std).unwrap_or_else(|e| panic!("{label} failed to compile: {e}"));
    println!("LAP {label}: {:?}", start.elapsed());
}

fn main() {
    let tiny = "let x = 1;";
    compile::body_cache_off(|| compile_once("floor_cold_cacheoff", tiny));
    compile_once("floor_prime", tiny);
    compile_once("floor_warm", tiny);
    compile_once("floor_warm_again", tiny);

    let base = "fn f(n: int) -> int { n + 1 }\nlet x = f(1);";
    let edit = "fn f(n: int) -> int { n + 2 }\nlet x = f(1);";
    compile_once("edit_prime_a", base);
    compile_once("edit_a_to_b", edit);
    compile_once("edit_b_to_a", base);
}
