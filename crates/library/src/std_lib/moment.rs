//! Instants and local clock readings share one bundled IANA database in the CLI and Wasm.
use super::vocab::{Hemisphere, Meridiem, Month, Quarter, Season, Weekday};
use jiff::{
    Span, Timestamp,
    civil::{DateTime, Weekday as JiffWeekday},
    tz::{TimeZone, TimeZoneDatabase},
};
use macros::{LinaEnum, LinaStruct, native};
use std::sync::LazyLock;
use vm::{Secs, api::Api, conversion::Raisable};

// r[impl lina.time.moment]
/// A point in time. Use Moment::parse, Moment::now or a Unix constructor.
/// Split at the second below the instant so pre-epoch arithmetic also rounds down.
#[derive(Debug, Clone, Copy, PartialEq, Eq, LinaStruct)]
pub struct Moment(i64, i64);

/// A calendar date and local clock reading without an offset or time zone.
#[derive(Debug, Clone, PartialEq, Eq, LinaStruct)]
pub struct WallTime(String);

/// How to interpret a repeated or missing local clock reading.
#[derive(Debug, Clone, Copy, LinaEnum)]
pub enum Resolve {
    Reject,
    Earlier,
    Later,
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut std = api.module("std");
    std.add_adt::<Moment>();
    std.add_adt::<WallTime>();
    std.add_adt::<Resolve>();
    api.add_assoc_of::<Moment, _, _>("now", now);
    api.add_assoc_of::<Moment, _, _>("parse", parse_moment);
    api.add_assoc_of::<Moment, _, _>("from_unix_seconds", from_unix_seconds);
    api.add_assoc_of::<Moment, _, _>("from_unix_ms", from_unix_ms);
    api.add_assoc_of::<WallTime, _, _>("parse", parse_wall);
    api.add_method_named("unix_seconds", unix_seconds);
    api.add_method_named("unix_ms", unix_ms);
    api.add_method_named("nanosecond", nanosecond);
    api.add_method_named("iso", iso);
    api.add_method_named("in_zone", in_zone);
    api.add_method_named("wall_time", wall_time);
    api.add_method_named("shift_ns", shift_ns);
    api.add_method_named("after", after);
    api.add_method_named("since", since);
    api.add_method_named("resolve", resolve);
    api.add_method_named("add_days", add_days);
    api.add_method_named("local_iso", local_iso);
    api.add_method_named("month", wall_month);
    api.add_method_named("weekday", wall_weekday);
    api.add_method_named("quarter", wall_quarter);
    api.add_method_named("meridiem", wall_meridiem);
    api.add_method_named("season", wall_season);
}

const BILLION: i128 = 1_000_000_000;

impl From<Timestamp> for Moment {
    fn from(t: Timestamp) -> Self {
        let n = t.as_nanosecond();
        Self(n.div_euclid(BILLION) as i64, n.rem_euclid(BILLION) as i64)
    }
}

impl Moment {
    fn stamp(self) -> Result<Timestamp, String> {
        if !(0..1_000_000_000).contains(&self.1) {
            return Err("Invalid nanosecond within the second".into());
        }
        Timestamp::new(self.0, self.1 as i32).map_err(|e| e.to_string())
    }
}

fn zone(name: &str) -> Result<TimeZone, String> {
    static DB: LazyLock<TimeZoneDatabase> = LazyLock::new(TimeZoneDatabase::bundled);
    DB.get(name).map_err(|e| e.to_string())
}

/// Read the host clock. For a repeatable calculation, pass a Moment to your function.
#[native]
#[effects(io)]
fn now() -> Moment {
    Timestamp::now().into()
}

/// Parse an ISO timestamp with Z or a numeric offset. Reject leap seconds
/// and any fractional digits that would silently lose precision.
#[native]
fn parse_moment(text: &str) -> Raisable<Moment> {
    static ISO: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"^([0-9]{4}|[+-][0-9]{6})-[0-9]{2}-[0-9]{2}[Tt][0-9]{2}:[0-9]{2}:[0-5][0-9](\.[0-9]{1,9})?([Zz]|[+-]([01][0-9]|2[0-3]):[0-5][0-9])$").unwrap()
    });
    if !ISO.is_match(text) {
        return Err::<Moment, _>(
            "Expected an ISO timestamp with seconds and Z or a numeric offset",
        )
        .into();
    }
    text.parse::<Timestamp>().map(Moment::from).into()
}

#[native]
fn from_unix_seconds(seconds: i64) -> Raisable<Moment> {
    Timestamp::from_second(seconds).map(Moment::from).into()
}

#[native]
fn from_unix_ms(ms: i64) -> Raisable<Moment> {
    Timestamp::from_millisecond(ms).map(Moment::from).into()
}

#[native]
fn unix_seconds(at: Moment) -> i64 {
    at.0
}

#[native]
fn unix_ms(at: Moment) -> i64 {
    at.0.saturating_mul(1000).saturating_add(at.1 / 1_000_000)
}

#[native]
fn nanosecond(at: Moment) -> i64 {
    at.1
}

#[native]
fn iso(at: Moment) -> String {
    at.stamp()
        .map(|t| t.to_string())
        .unwrap_or_else(|_| "<invalid Moment>".into())
}

/// An ISO timestamp with the offset and the IANA zone name.
#[native]
fn in_zone(at: Moment, name: &str) -> Raisable<String> {
    at.stamp()
        .and_then(|t| Ok(t.to_zoned(zone(name)?).to_string()))
        .into()
}

#[native]
fn wall_time(at: Moment, name: &str) -> Raisable<WallTime> {
    at.stamp()
        .and_then(|t| Ok(WallTime(zone(name)?.to_datetime(t).to_string())))
        .into()
}

/// Move by an exact count of nanoseconds, independent of civil clock changes.
#[native]
fn shift_ns(at: Moment, nanos: i64) -> Raisable<Moment> {
    shift(at, nanos)
}

/// Move by a time quantity, rounded to the nearest nanosecond.
#[native]
fn after(at: Moment, elapsed: Secs) -> Raisable<Moment> {
    let ticks = (elapsed.0 * 1e9).round();
    if !((i64::MIN as f64)..-(i64::MIN as f64)).contains(&ticks) {
        return Err::<Moment, _>("Duration exceeds the signed nanosecond range").into();
    }
    shift(at, ticks as i64)
}

/// Subtract before converting to seconds to keep adjacent ticks distinct.
#[native]
fn since(at: Moment, other: Moment) -> Secs {
    let seconds = i128::from(at.0) - i128::from(other.0);
    let fraction = i128::from(at.1) - i128::from(other.1);
    Secs((seconds * BILLION + fraction) as f64 / 1e9)
}

fn shift(at: Moment, nanos: i64) -> Raisable<Moment> {
    at.stamp()
        .and_then(|t| {
            Timestamp::from_nanosecond(t.as_nanosecond() + i128::from(nanos))
                .map(Moment::from)
                .map_err(|e| e.to_string())
        })
        .into()
}

fn civil(text: &str) -> Result<DateTime, String> {
    static LOCAL: LazyLock<regex::Regex> = LazyLock::new(|| {
        regex::Regex::new(r"^([0-9]{4}|[+-][0-9]{6})-[0-9]{2}-[0-9]{2}T[0-9]{2}:[0-9]{2}(:[0-5][0-9](\.[0-9]{1,9})?)?$").unwrap()
    });
    if !LOCAL.is_match(text) {
        return Err("Expected a local date and time without a time zone or offset".into());
    }
    text.parse::<DateTime>().map_err(|e| e.to_string())
}

#[native]
fn parse_wall(text: &str) -> Raisable<WallTime> {
    civil(text).map(|dt| WallTime(dt.to_string())).into()
}

#[native]
fn local_iso(wall: WallTime) -> String {
    wall.0
}

pub(crate) fn now_iso_utc() -> String {
    Timestamp::now().to_string()
}

/// Keep the local clock reading and change the calendar date.
#[native]
fn add_days(wall: WallTime, days: i64) -> Raisable<WallTime> {
    civil(&wall.0)
        .and_then(|dt| {
            Span::new()
                .try_days(days)
                .and_then(|span| dt.checked_add(span))
                .map(|d| WallTime(d.to_string()))
                .map_err(|e| e.to_string())
        })
        .into()
}

#[native]
fn resolve(wall: WallTime, name: &str, policy: Resolve) -> Raisable<Moment> {
    civil(&wall.0)
        .and_then(|dt| {
            let choices = zone(name)?.to_ambiguous_timestamp(dt);
            match policy {
                Resolve::Reject => choices.unambiguous(),
                Resolve::Earlier => choices.earlier(),
                Resolve::Later => choices.later(),
            }
            .map(Moment::from)
            .map_err(|e| e.to_string())
        })
        .into()
}

/// Calendar month component of a `WallTime` (`Month::Jan` .. `Month::Dec`).
#[native]
fn wall_month(wall: WallTime) -> Raisable<Month> {
    civil(&wall.0)
        .and_then(|dt| {
            Month::from_number(dt.month())
                .ok_or_else(|| format!("Invalid month number: {}", dt.month()))
        })
        .into()
}

/// Day-of-week component of a `WallTime` (`Weekday::Mon` .. `Weekday::Sun`).
#[native]
fn wall_weekday(wall: WallTime) -> Raisable<Weekday> {
    civil(&wall.0)
        .map(|dt| match dt.weekday() {
            JiffWeekday::Monday => Weekday::Mon,
            JiffWeekday::Tuesday => Weekday::Tue,
            JiffWeekday::Wednesday => Weekday::Wed,
            JiffWeekday::Thursday => Weekday::Thu,
            JiffWeekday::Friday => Weekday::Fri,
            JiffWeekday::Saturday => Weekday::Sat,
            JiffWeekday::Sunday => Weekday::Sun,
        })
        .into()
}

/// Calendar quarter component of a `WallTime` (`Quarter::Q1` .. `Quarter::Q4`).
#[native]
fn wall_quarter(wall: WallTime) -> Raisable<Quarter> {
    civil(&wall.0)
        .and_then(|dt| {
            Quarter::from_month(dt.month())
                .ok_or_else(|| format!("Invalid month number: {}", dt.month()))
        })
        .into()
}

/// 12-hour clock meridiem component of a `WallTime` (`Meridiem::AM` for `00..=11`, `Meridiem::PM` for `12..=23`).
#[native]
fn wall_meridiem(wall: WallTime) -> Raisable<Meridiem> {
    civil(&wall.0)
        .map(|dt| {
            if dt.hour() < 12 {
                Meridiem::AM
            } else {
                Meridiem::PM
            }
        })
        .into()
}

/// Meteorological season of a `WallTime` in the given hemisphere.
#[native]
fn wall_season(wall: WallTime, hemi: Hemisphere) -> Raisable<Season> {
    civil(&wall.0)
        .and_then(|dt| {
            Season::from_month(dt.month(), hemi)
                .ok_or_else(|| format!("Invalid month number: {}", dt.month()))
        })
        .into()
}
