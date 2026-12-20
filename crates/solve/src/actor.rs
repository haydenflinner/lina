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

// r[impl lina.actor.subject-selector]
/// Kind of arm registered on a typed `Selector<T>`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectorArmKind {
    Subject {
        subject_name: String,
        msg_type: String,
    },
    Timer {
        timer_name: String,
    },
    MonitorDown {
        monitor_name: String,
    },
    AnyDown,
}

/// Static error raised while validating `Subject<Msg>` or `Selector<T>` rules.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SelectorCheckError {
    EmptySelector,
    SubjectTypeMismatch {
        subject: String,
        expected: String,
        actual: String,
    },
    DuplicateSubjectArm {
        subject: String,
    },
}

impl std::fmt::Display for SelectorCheckError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::EmptySelector => f.write_str("selector must register at least one wait arm"),
            Self::SubjectTypeMismatch {
                subject,
                expected,
                actual,
            } => write!(
                f,
                "subject `{subject}` expects message type `{expected}`, got `{actual}`"
            ),
            Self::DuplicateSubjectArm { subject } => {
                write!(f, "selector registers subject `{subject}` more than once")
            }
        }
    }
}

impl std::error::Error for SelectorCheckError {}

/// Verify that a message sent on `subject` matches its declared payload type.
pub fn validate_subject_msg_type(
    subject: &str,
    expected: &str,
    actual: &str,
) -> Result<(), SelectorCheckError> {
    if expected != actual {
        return Err(SelectorCheckError::SubjectTypeMismatch {
            subject: subject.into(),
            expected: expected.into(),
            actual: actual.into(),
        });
    }
    Ok(())
}

/// Validate that a `Selector<T>` has at least one arm and no duplicate subject
/// registrations.
pub fn validate_selector_arms(arms: &[SelectorArmKind]) -> Result<(), SelectorCheckError> {
    if arms.is_empty() {
        return Err(SelectorCheckError::EmptySelector);
    }
    let mut seen_subjects: Vec<&str> = Vec::new();
    for arm in arms {
        if let SelectorArmKind::Subject { subject_name, .. } = arm {
            if seen_subjects.contains(&subject_name.as_str()) {
                return Err(SelectorCheckError::DuplicateSubjectArm {
                    subject: subject_name.clone(),
                });
            }
            seen_subjects.push(subject_name.as_str());
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn validates_budget_and_heap_bounds() {
        assert_eq!(
            validate_reduction_budget(0, None),
            Err(ActorConfigError::ZeroQuantum)
        );
        assert_eq!(
            validate_reduction_budget(100, Some(50)),
            Err(ActorConfigError::HardLimitBelowQuantum {
                quantum: 100,
                hard_limit: 50,
            })
        );
        assert!(validate_reduction_budget(100, Some(100)).is_ok());
        assert_eq!(
            validate_heap_limit(128),
            Err(ActorConfigError::HeapLimitTooSmall {
                limit: 128,
                min: MIN_ACTOR_HEAP_LIMIT_BYTES,
            })
        );
        assert!(validate_heap_limit(4096).is_ok());
    }

    #[test]
    fn validates_subjects_and_selectors() {
        assert!(validate_subject_msg_type("inbox", "int", "int").is_ok());
        assert!(matches!(
            validate_subject_msg_type("inbox", "int", "str"),
            Err(SelectorCheckError::SubjectTypeMismatch { .. })
        ));
        assert_eq!(
            validate_selector_arms(&[]),
            Err(SelectorCheckError::EmptySelector)
        );
        let dup = vec![
            SelectorArmKind::Subject {
                subject_name: "a".into(),
                msg_type: "int".into(),
            },
            SelectorArmKind::Subject {
                subject_name: "a".into(),
                msg_type: "int".into(),
            },
        ];
        assert_eq!(
            validate_selector_arms(&dup),
            Err(SelectorCheckError::DuplicateSubjectArm {
                subject: "a".into()
            })
        );
        let ok = vec![
            SelectorArmKind::Subject {
                subject_name: "a".into(),
                msg_type: "int".into(),
            },
            SelectorArmKind::Timer {
                timer_name: "deadline".into(),
            },
            SelectorArmKind::AnyDown,
        ];
        assert!(validate_selector_arms(&ok).is_ok());
    }
}
