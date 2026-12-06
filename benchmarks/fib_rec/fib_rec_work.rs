#[path = "../native_blackbox.rs"]
mod native_blackbox;
use native_blackbox::native_black_box as bb;

static mut CALLS: i64 = 0;

fn fib(n: i64) -> i64 {
    unsafe { CALLS += 1 };
    if n < 2 {
        n
    } else {
        fib(n - 1) + fib(n - 2)
    }
}

fn main() {
    let target = bb(30i64);
    let repeat = bb(20i64);
    unsafe { CALLS = bb(CALLS) };
    let mut result = 0;
    for _ in 0..repeat {
        result += fib(target);
    }
    let result = bb(result);
    let calls = bb(unsafe { CALLS });
    println!("{},{}", result, calls);
}
