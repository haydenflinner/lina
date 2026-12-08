//! Scratch profiling harness for the compile-floor decomposition — prints
//! MIMAS_COMPILE_TIMING phase laps for cold and warm compiles of a trivial
//! program, then the same with no std. Not shipped analysis, a probe.
use mimas::{library, vm::Vm};

fn main() {
    unsafe { std::env::set_var("MIMAS_COMPILE_TIMING", "1") };
    eprintln!("== cold-ish first compile, std, tiny program");
    let _ = Vm::compile("let x = 1;", library::std).unwrap();
    eprintln!("== warm second compile, same");
    let _ = Vm::compile("let x = 1;", library::std).unwrap();
    eprintln!("== warm third compile, one-method edit of a 20-type program");
    let _ = Vm::compile("let x = 2;", library::std).unwrap();
    eprintln!("== no std at all");
    let _ = Vm::compile("let x = 1;", |_| {}).unwrap();
}
