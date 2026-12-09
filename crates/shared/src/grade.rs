//! Quantitative usage grades (Granule preordered interval semiring).
//!
//! Represents opt-in usage bounds `lo..hi` over `N ∪ {∞}` carried directly in
//! [`crate::Ty::Graded`] and [`crate::FnParam::grade`]. Unannotated bindings
//! remain unrestricted (`0..∞`), preserving ordinary Mimas semantics.

use std::fmt;

/// A single natural usage count or unbounded `∞`.
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub enum GradeCount {
    N(u64),
    Inf,
}

impl Ord for GradeCount {
    fn cmp(&self, other: &Self) -> std::cmp::Ordering {
        use std::cmp::Ordering;
        match (*self, *other) {
            (Self::Inf, Self::Inf) => Ordering::Equal,
            (Self::Inf, Self::N(_)) => Ordering::Greater,
            (Self::N(_), Self::Inf) => Ordering::Less,
            (Self::N(a), Self::N(b)) => a.cmp(&b),
        }
    }
}

impl PartialOrd for GradeCount {
    fn partial_cmp(&self, other: &Self) -> Option<std::cmp::Ordering> {
        Some(self.cmp(other))
    }
}

impl GradeCount {
    pub const ZERO: Self = Self::N(0);
    pub const ONE: Self = Self::N(1);

    pub fn add(self, other: Self) -> Self {
        match (self, other) {
            (Self::Inf, _) | (_, Self::Inf) => Self::Inf,
            (Self::N(a), Self::N(b)) => Self::N(a.saturating_add(b)),
        }
    }

    pub fn mul(self, other: Self) -> Self {
        match (self, other) {
            (Self::N(0), _) | (_, Self::N(0)) => Self::N(0),
            (Self::Inf, _) | (_, Self::Inf) => Self::Inf,
            (Self::N(a), Self::N(b)) => Self::N(a.saturating_mul(b)),
        }
    }

    pub fn is_zero(self) -> bool {
        matches!(self, Self::N(0))
    }

    pub fn is_inf(self) -> bool {
        matches!(self, Self::Inf)
    }

    pub fn text(self) -> String {
        match self {
            Self::Inf => "∞".into(),
            Self::N(n) => n.to_string(),
        }
    }
}

impl fmt::Display for GradeCount {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Inf => f.write_str("∞"),
            Self::N(n) => write!(f, "{n}"),
        }
    }
}

/// An interval usage grade `lo..hi` over [`GradeCount`].
///
/// Semiring operations follow Granule (`spec/chapters/18-grades.typ`):
/// - `ZERO` = `0..0` (unused / droppable only)
/// - `LINEAR` = `1..1` (used exactly once; destructive move on alias)
/// - `AFFINE` = `0..1` (used at most once; destructive move on alias)
/// - `RELEVANT` = `1..∞` (used at least once)
/// - `UNRESTRICTED` = `0..∞` (ordinary Mimas binding)
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
pub struct UsageGrade {
    pub lo: GradeCount,
    pub hi: GradeCount,
}

impl Default for UsageGrade {
    fn default() -> Self {
        Self::UNRESTRICTED
    }
}

impl UsageGrade {
    pub const ZERO: Self = Self {
        lo: GradeCount::ZERO,
        hi: GradeCount::ZERO,
    };
    pub const LINEAR: Self = Self {
        lo: GradeCount::ONE,
        hi: GradeCount::ONE,
    };
    pub const AFFINE: Self = Self {
        lo: GradeCount::ZERO,
        hi: GradeCount::ONE,
    };
    pub const RELEVANT: Self = Self {
        lo: GradeCount::ONE,
        hi: GradeCount::Inf,
    };
    pub const UNRESTRICTED: Self = Self {
        lo: GradeCount::ZERO,
        hi: GradeCount::Inf,
    };

    pub const fn exact(n: u64) -> Self {
        Self {
            lo: GradeCount::N(n),
            hi: GradeCount::N(n),
        }
    }

    pub fn interval(lo: GradeCount, hi: GradeCount) -> Option<Self> {
        if lo > hi {
            None
        } else {
            Some(Self { lo, hi })
        }
    }

    /// Parse a surface grade spec: `"0"`, `"1"`, `"2"`, `"0..1"`, `"1..1"`,
    /// `"1..∞"`, `"0..∞"`, `"1..inf"`, `"0..inf"`, `"linear"`, `"affine"`,
    /// `"relevant"`, `"unrestricted"`. Rejects malformed `lo > hi`.
    pub fn parse(text: &str) -> Option<Self> {
        let trimmed = text.trim();
        match trimmed {
            "linear" => return Some(Self::LINEAR),
            "affine" => return Some(Self::AFFINE),
            "relevant" => return Some(Self::RELEVANT),
            "unrestricted" => return Some(Self::UNRESTRICTED),
            _ => {}
        }
        let atom = |a: &str| {
            let a = a.trim();
            if a == "∞" || a == "inf" {
                Some(GradeCount::Inf)
            } else {
                a.parse::<u64>().ok().map(GradeCount::N)
            }
        };
        if let Some((lo, hi)) = trimmed.split_once("..") {
            Self::interval(atom(lo)?, atom(hi)?)
        } else {
            let n = atom(trimmed)?;
            Some(Self { lo: n, hi: n })
        }
    }

    pub fn is_unrestricted(self) -> bool {
        self == Self::UNRESTRICTED
    }

    pub fn is_restricted(self) -> bool {
        !self.is_unrestricted()
    }

    pub fn is_linear(self) -> bool {
        self == Self::LINEAR
    }

    pub fn is_affine(self) -> bool {
        self == Self::AFFINE
    }

    /// Whether aliasing or passing this binding transfers ownership destructively
    /// (`hi <= 1`, e.g., linear `1..1`, affine `0..1`, or zero `0..0`).
    pub fn is_single_use(self) -> bool {
        self.hi <= GradeCount::ONE
    }

    /// Sequential interval addition `(a..b) + (c..d) = (a+c)..(b+d)`.
    pub fn add(self, other: Self) -> Self {
        Self {
            lo: self.lo.add(other.lo),
            hi: self.hi.add(other.hi),
        }
    }

    /// Promotion / nested-box flattening multiplication `(a..b) * (c..d)`.
    pub fn mul(self, other: Self) -> Self {
        Self {
            lo: self.lo.mul(other.lo),
            hi: self.hi.mul(other.hi),
        }
    }

    /// Branch interval hull `(a..b) ⊔ (c..d) = min(a, c)..max(b, d)`.
    pub fn join(self, other: Self) -> Self {
        Self {
            lo: self.lo.min(other.lo),
            hi: self.hi.max(other.hi),
        }
    }

    /// Granule reversed containment order `self ⊑ target`:
    /// `c..d ⊑ c'..d'` iff `c' <= c` and `d <= d'`.
    /// That is, observed interval `self` fits inside declared budget `target`.
    pub fn fits_in(self, target: Self) -> bool {
        target.lo <= self.lo && self.hi <= target.hi
    }

    /// Combine field grades of an aggregate struct into the aggregate's implicit
    /// binding discipline: if any field is linear, the struct is at least linear;
    /// if any field is affine (and none linear), the struct is affine; otherwise
    /// intersect upper bounds and take max lower bound when valid.
    pub fn combine_aggregate(self, other: Self) -> Self {
        let lo = self.lo.max(other.lo);
        let hi = self.hi.min(other.hi);
        if lo <= hi {
            Self { lo, hi }
        } else {
            // Incompatible field bounds (e.g. a 0-use and 1-use field) still
            // require single-use tracking so the linear field is never dropped.
            Self::LINEAR
        }
    }

    pub fn text(self) -> String {
        if self.lo == self.hi {
            self.lo.text()
        } else {
            format!("{}..{}", self.lo.text(), self.hi.text())
        }
    }
}

impl fmt::Display for UsageGrade {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.text())
    }
}
