#![no_main]

libfuzzer_sys::fuzz_target!(|data: &[u8]| {
    let _ = lina::compile_source(&String::from_utf8_lossy(data));
});
