//! `std::time` — wall-clock timestamps, sleeping, and UTC ISO-8601 formatting.

use macros::native;
use vm::api::Api;

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::time");
    m.add(now_ms);
    m.add(sleep_ms);
    m.add(utc_iso);
    m.alias("sleep_ms", "sleep");
    m.glyph("sleep_ms", "💤");
    m.glyph("now_ms", "⏱️");
}

fn current_epoch_ms() -> i64 {
    #[cfg(not(target_arch = "wasm32"))]
    {
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_millis() as i64)
            .unwrap_or(0)
    }
    #[cfg(target_arch = "wasm32")]
    {
        0
    }
}

pub(crate) fn format_utc_iso_ms(total_ms: i64) -> String {
    let secs = total_ms.div_euclid(1000);
    let ms = total_ms.rem_euclid(1000);
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400);
    let hour = sod / 3600;
    let min = (sod % 3600) / 60;
    let sec = sod % 60;

    // Howard Hinnant's civil_from_days (days since 1970-01-01)
    let z = days + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    let year = if m <= 2 { y + 1 } else { y };
    format!("{year:04}-{m:02}-{d:02}T{hour:02}:{min:02}:{sec:02}.{ms:03}Z")
}

/// Returns the current Unix epoch time in milliseconds.
#[native]
#[effects(io)]
fn now_ms() -> i64 {
    current_epoch_ms()
}

/// Sleeps the current thread for `ms` milliseconds (non-positive values return immediately).
#[native]
#[effects(io)]
fn sleep_ms(ms: i64) {
    #[cfg(not(target_arch = "wasm32"))]
    if ms > 0 {
        std::thread::sleep(std::time::Duration::from_millis(ms as u64));
    }
    #[cfg(target_arch = "wasm32")]
    let _ = ms;
}

/// Returns the current UTC timestamp in ISO-8601 format (`YYYY-MM-DDTHH:MM:SS.mmmZ`).
#[native]
#[effects(io)]
fn utc_iso() -> String {
    format_utc_iso_ms(current_epoch_ms())
}

#[cfg(test)]
mod tests {
    use super::format_utc_iso_ms;

    #[test]
    fn utc_iso_formats_known_timestamps() {
        assert_eq!(format_utc_iso_ms(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(format_utc_iso_ms(951_782_400_000), "2000-02-29T00:00:00.000Z");
        assert_eq!(
            format_utc_iso_ms(1_709_251_199_987),
            "2024-02-29T23:59:59.987Z"
        );
    }
}
