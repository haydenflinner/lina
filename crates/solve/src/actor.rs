// r[impl lina.actor.region-heap]
// r[impl lina.actor.reduction-budget]
//! Static validation helpers for isolated actor budgets, region heap caps,
//! and message-boundary isolation rules.

/// Default per-slice reduction quantum mirrored by the runtime.
pub const DEFAULT_REDUCTION_QUANTUM: u64 = 4_000;

/// Minimum allowed isolated region heap cap in bytes (1 KiB).
pub const MIN_ACTOR_HEAP_LIMIT_BYTES: usize = 1024;

/// Validation error returned when an actor configuration violates static limits.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ActorConfigError {
    ZeroQuantum,
    HardLimitBelowQuantum { quantum: u64, hard_limit: u64 },
    HeapLimitTooSmall { limit: usize, min: usize },
}

impl std::fmt::Display for ActorConfigError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::ZeroQuantum => f.write_str("actor reduction quantum must be at least 1"),
            Self::HardLimitBelowQuantum {
                quantum,
                hard_limit,
            } => write!(
                f,
                "actor hard reduction limit ({hard_limit}) must be >= quantum ({quantum})"
            ),
            Self::HeapLimitTooSmall { limit, min } => write!(
                f,
                "actor isolated region heap limit ({limit} bytes) must be >= {min} bytes"
            ),
        }
    }
}

impl std::error::Error for ActorConfigError {}

/// Validate a reduction slice quantum and optional lifetime hard limit.
pub fn validate_reduction_budget(
    quantum: u64,
    hard_limit: Option<u64>,
) -> Result<(), ActorConfigError> {
    if quantum == 0 {
        return Err(ActorConfigError::ZeroQuantum);
    }
    if let Some(limit) = hard_limit
        && limit < quantum
    {
        return Err(ActorConfigError::HardLimitBelowQuantum {
            quantum: quantum,
            hard_limit: limit,
        });
    }
    Ok(())
}

/// Validate that an actor's isolated region heap limit is large enough to hold
/// at least one frame header and message envelope.
pub fn validate_heap_limit(limit_bytes: usize) -> Result<(), ActorConfigError> {
    if limit_bytes < MIN_ACTOR_HEAP_LIMIT_BYTES {
        return Err(ActorConfigError::HeapLimitTooSmall {
            limit: limit_bytes,
            min: MIN_ACTOR_HEAP_LIMIT_BYTES,
        });
    }
    Ok(())
}
