//! Shared spelling of Rust's optimizer fence for benchmark programs.
//!
//! `std::hint::black_box` is the rustc-supported fence: the input is treated
//! as computed even if the result is unused, and the returned value is opaque
//! to later optimization. As its documentation warns, wrap inputs separately;
//! `black_box(5 * 10)` may still fold the multiplication before the fence.

#[inline(always)]
pub fn native_black_box<T>(value: T) -> T {
    std::hint::black_box(value)
}
