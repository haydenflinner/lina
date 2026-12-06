#[path = "../native_blackbox.rs"]
mod native_blackbox;
use native_blackbox::native_black_box as bb;

fn fib(n: i64) -> i64 {
    if n < 2 {
        n
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

fn main() {
    let target = bb(30i64);
    let repeat = bb(20i64);
    let mut result = 0;
    for _ in 0..repeat {
        result = bb(fib(target));
    }
    println!("{}", bb(result));
}
