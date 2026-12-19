// r[impl lina.std.vocab]
//! Core vocabulary enums shared with Rust stdlib modules (`std::moment`, `std::log`).
//!
//! Registered into `api.module("std")` alongside `Moment`, `WallTime`, and `Resolve` so
//! `WallTime` accessors and `std::log` can accept and return these types directly without
//! colliding with user types in the root namespace. The remaining vocabulary enums, the
//! `Cyclic` pact, and `.glyph()` / `Cyclic` impls live in `vocab.lina` and `vocab_impls.lina`.

use macros::LinaEnum;
use vm::api::Api;

/// Calendar month of the Gregorian year (January = 1 .. December = 12).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, LinaEnum)]
pub enum Month {
    Jan,
    Feb,
    Mar,
    Apr,
    May,
    Jun,
    Jul,
    Aug,
    Sep,
    Oct,
    Nov,
    Dec,
}

impl Month {
    /// Convert a 1-based month number (`1..=12`) into a `Month`.
    pub fn from_number(n: i8) -> Option<Self> {
        Some(match n {
            1 => Self::Jan,
            2 => Self::Feb,
            3 => Self::Mar,
            4 => Self::Apr,
            5 => Self::May,
            6 => Self::Jun,
            7 => Self::Jul,
            8 => Self::Aug,
            9 => Self::Sep,
            10 => Self::Oct,
            11 => Self::Nov,
            12 => Self::Dec,
            _ => return None,
        })
    }
}

/// Day of the week (ISO order: Monday .. Sunday).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, LinaEnum)]
pub enum Weekday {
    Mon,
    Tue,
    Wed,
    Thu,
    Fri,
    Sat,
    Sun,
}

/// Calendar quarter (`Q1` = Jan-Mar .. `Q4` = Oct-Dec).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, LinaEnum)]
pub enum Quarter {
    Q1,
    Q2,
    Q3,
    Q4,
}

impl Quarter {
    /// Quarter containing a 1-based Gregorian month (`1..=12`).
    pub fn from_month(month: i8) -> Option<Self> {
        Some(match month {
            1..=3 => Self::Q1,
            4..=6 => Self::Q2,
            7..=9 => Self::Q3,
            10..=12 => Self::Q4,
            _ => return None,
        })
    }
}

/// 12-hour clock meridiem indicator.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, LinaEnum)]
pub enum Meridiem {
    AM,
    PM,
}

/// Meteorological season of the year.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, LinaEnum)]
pub enum Season {
    Spring,
    Summer,
    Autumn,
    Winter,
}

impl Season {
    /// Meteorological season for a 1-based month (`1..=12`) and hemisphere.
    ///
    /// Northern hemisphere: Dec-Feb Winter, Mar-May Spring, Jun-Aug Summer, Sep-Nov Autumn.
    /// Southern hemisphere flips each pair.
    pub fn from_month(month: i8, hemi: Hemisphere) -> Option<Self> {
        let north = match month {
            12 | 1 | 2 => Self::Winter,
            3..=5 => Self::Spring,
            6..=8 => Self::Summer,
            9..=11 => Self::Autumn,
            _ => return None,
        };
        Some(match hemi {
            Hemisphere::North => north,
            Hemisphere::South => match north {
                Self::Winter => Self::Summer,
                Self::Spring => Self::Autumn,
                Self::Summer => Self::Winter,
                Self::Autumn => Self::Spring,
            },
        })
    }
}

/// Earth hemisphere for seasonal calendar queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, LinaEnum)]
pub enum Hemisphere {
    North,
    South,
}

/// Canonical diagnostic and log severity levels, ordered from least to most severe.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, LinaEnum)]
pub enum Severity {
    Trace,
    Debug,
    Info,
    Warn,
    Error,
    Fatal,
}

impl Severity {
    /// Canonical uppercase label used in human-readable log lines.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Trace => "TRACE",
            Self::Debug => "DEBUG",
            Self::Info => "INFO",
            Self::Warn => "WARN",
            Self::Error => "ERROR",
            Self::Fatal => "FATAL",
        }
    }

    /// Lowercase label used in structured JSONL log records.
    pub fn as_lower(self) -> &'static str {
        match self {
            Self::Trace => "trace",
            Self::Debug => "debug",
            Self::Info => "info",
            Self::Warn => "warn",
            Self::Error => "error",
            Self::Fatal => "fatal",
        }
    }

    /// Numeric severity rank (`0` = Trace .. `5` = Fatal).
    pub fn rank(self) -> u8 {
        match self {
            Self::Trace => 0,
            Self::Debug => 1,
            Self::Info => 2,
            Self::Warn => 3,
            Self::Error => 4,
            Self::Fatal => 5,
        }
    }

    /// Parse a level name (case-insensitive), accepting `warning` as `Warn` and `err` as `Error`.
    pub fn parse(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "trace" => Some(Self::Trace),
            "debug" => Some(Self::Debug),
            "info" => Some(Self::Info),
            "warn" | "warning" => Some(Self::Warn),
            "error" | "err" => Some(Self::Error),
            "fatal" | "critical" => Some(Self::Fatal),
            _ => None,
        }
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut std = api.module("std");
    std.add_adt::<Month>();
    std.add_adt::<Weekday>();
    std.add_adt::<Quarter>();
    std.add_adt::<Meridiem>();
    std.add_adt::<Season>();
    std.add_adt::<Hemisphere>();
    std.add_adt::<Severity>();
}
