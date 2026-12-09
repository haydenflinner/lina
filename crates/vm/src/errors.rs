use std::{collections::HashMap, sync::Arc};

use compile::BinOp;
use miette::{Diagnostic, NamedSource, SourceSpan};
use shared::FileId;
use thiserror::Error;

use crate::{Captured, Val};

pub use shared::{Error, Result};

pub type RtResult<T> = std::result::Result<T, RtErr>;

/// Per-file source map. Built once at vm setup; the dispatch loop looks up the active file's
/// `NamedSource` here when constructing a [`RuntimeError`].
pub type Sources = HashMap<FileId, NamedSource<Arc<str>>>;

/// One call frame captured in a runtime backtrace, innermost (fault site) first.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StackFrame {
    /// Declared function/method name if known (`<entry>` for the top-level chunk,
    /// `None` for anonymous closures).
    pub function: Option<String>,
    /// Source file name (or `"<synthetic>"` / `"<unknown>"`).
    pub file: String,
    /// 1-based line number, or 0 for synthetic/unknown locations.
    pub line: usize,
    /// 1-based column number (UTF-8 char offset), or 0 for synthetic/unknown locations.
    pub col: usize,
}

impl std::fmt::Display for StackFrame {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let name = self.function.as_deref().unwrap_or("<anonymous>");
        if self.line > 0 {
            write!(f, "{name} ({}:{}:{})", self.file, self.line, self.col)
        } else {
            write!(f, "{name} ({})", self.file)
        }
    }
}

/// Span-attached runtime diagnostic. The active bytecode chunk supplies the span at the
/// dispatch boundary; the kind carries the data needed to format the label text, and
/// `backtrace` captures the live Mimas call stack (innermost frame first).
#[derive(Error, Debug, Diagnostic)]
#[error("{kind}")]
pub struct LocatedRtErr {
    #[source_code]
    pub src: NamedSource<Arc<str>>,
    #[label("{}", self.kind.tag())]
    pub at: SourceSpan,
    pub kind: RtErr,
    /// Full call stack at the fault site, innermost (faulting) frame first.
    pub backtrace: Vec<StackFrame>,
    #[help]
    pub backtrace_text: Option<String>,
}

impl LocatedRtErr {
    /// Formats a multi-frame backtrace for miette's help section (`None` for single-frame faults).
    pub fn format_backtrace(frames: &[StackFrame]) -> Option<String> {
        if frames.len() <= 1 {
            return None;
        }
        let mut out = String::from("stack backtrace:");
        for (i, frame) in frames.iter().enumerate() {
            use std::fmt::Write;
            let _ = write!(out, "\n  {i}: {frame}");
        }
        Some(out)
    }
}

/// All possible runtime faults. Span-less by design -- `step()` doesn't have a span at the
/// throw site, only the data describing what went wrong.
#[derive(Error, Debug)]
pub enum RtErr {
    #[error("match did not match on any provided patterns")]
    MatchPanicReached,

    #[error("divided by zero")]
    DivByZero,

    #[error("took the remainder by zero")]
    ModByZero,

    #[error("shift amount out of range")]
    InvalidShift,

    #[error("index out of bounds")]
    IndexOutOfBounds,

    #[error("unwrapped a null value")]
    UnwrappedNull,

    #[error("unwrapped a raised error: {0}")]
    UnwrappedRaised(String),

    #[error("operator received incompatible operand types")]
    InvalidBinOperands {
        lhs: Captured,
        op: BinOp,
        rhs: Captured,
    },

    #[error("unary operator received an incompatible operand type")]
    InvalidUnaryOperand,

    #[error("value cannot be indexed with this key")]
    InvalidIndexTarget { set: Captured, index: Captured },

    #[error("integer arithmetic overflowed")]
    IntegerOverflow,

    #[error("value nesting is too deep to display (possible reference cycle)")]
    DisplayTooDeep,

    /// Internal: a display met values whose type implements `Show` and has
    /// not run their `show` yet. The dispatch loop runs them and replays the
    /// op; it never reaches a user (r[impl mimas.show.runtime]).
    #[error("a display needs `show` results first")]
    ShowPending,

    #[error("user-triggered panic")]
    UserPanic,

    #[error(
        "this program ran too long (its op budget ran out) -- is there a loop that never ends?"
    )]
    OutOfFuel,

    /// The heap passed the host's memory budget (`Vm::set_mem_budget`).
    #[error(
        "this program used more than {} MB of memory -- does a string, array or dict keep growing?",
        crate::mem::mib(*limit)
    )]
    OutOfMemory { limit: usize },

    /// One string or array would be bigger than the budget allows for a single value.
    #[error("this value would be bigger than {} MB, the largest one string or array may be", crate::mem::mib(*limit))]
    TooLarge { limit: usize },

    /// More calls in progress than the thread allows (`Vm::set_max_depth`). Distinct from
    /// `OutOfFuel`: deep recursion is not an endless loop.
    #[error(
        "recursion is too deep: more than {depth} calls are in progress -- does a function call itself with no base case?"
    )]
    RecursionTooDeep { depth: usize },

    #[error("called a value that isn't a function")]
    NotCallable { callee: Captured },

    #[error("this fn takes {wanted} arguments, got {got}")]
    WrongArity { wanted: usize, got: usize },

    #[error("{0}")]
    InvalidArgument(String),

    #[error("{0}")]
    Custom(String),

    /// A `[T; n]` or `where` contract the compiler couldn't prove failed at
    /// runtime. Unlike `Custom`, the message is the whole diagnostic title --
    /// authored at emit, no `panic:`/`todo:`-style prefix.
    #[error("{0}")]
    Contract(String),
}

impl RtErr {
    /// A write to a value that came from a `const`, or to a key a dict holds (a dict
    /// stores a frozen copy of a tuple or struct key, `Ctx::dict_key`).
    // r[impl mimas.const.frozen]
    pub fn const_write() -> Self {
        RtErr::Custom(
            "cannot change a constant: this value comes from a `const` or is a key a dict \
             holds, and neither can be changed, nor anything inside it. Take a copy to \
             change: `deep_clone(value)`"
                .into(),
        )
    }
}

impl RtErr {
    /// Text for the primary label, paired with the bytecode-derived anchor by the dispatch
    /// loop. Most kinds get a generic "here"; richer kinds inline operand info.
    pub(crate) fn tag(&self) -> String {
        match self {
            Self::InvalidBinOperands { lhs, op, rhs } => {
                format!("cannot apply `{op}` to `{lhs}` and `{rhs}`")
            }
            Self::InvalidIndexTarget { set, index } => {
                format!("`{set}` cannot be indexed with `{index}`")
            }
            Self::MatchPanicReached => "no arm matched this value".to_string(),
            Self::DivByZero => "the divisor is zero".to_string(),
            Self::ModByZero => "the right-hand side is zero".to_string(),
            Self::InvalidShift => "shifts take an unsigned 32 bit integer".to_string(),
            Self::IndexOutOfBounds => "this index is past the end".to_string(),
            Self::UnwrappedNull => "this unwrap found null".to_string(),
            Self::UnwrappedRaised(_) => "this unwrap found a raised error".to_string(),
            Self::InvalidUnaryOperand => "this operand does not support the operator".to_string(),
            Self::IntegerOverflow => "this arithmetic overflows a 64 bit integer".to_string(),
            Self::DisplayTooDeep => "nesting exceeds the display depth limit here".to_string(),
            Self::ShowPending => "a display waits on `show` here".to_string(),
            Self::UserPanic => "panicked here".to_string(),
            Self::OutOfFuel => "ran out of steps here".to_string(),
            Self::OutOfMemory { .. } => "memory ran out here".to_string(),
            Self::TooLarge { .. } => "this value is too big".to_string(),
            Self::RecursionTooDeep { .. } => "this call is one too many".to_string(),
            Self::NotCallable { callee } => format!("`{callee}` cannot be called"),
            Self::WrongArity { got, .. } => format!("this call passes {got}"),
            Self::InvalidArgument(_) | Self::Custom(_) => "here".to_string(),
            Self::Contract(_) => "the contract fails here".to_string(),
        }
    }
}

impl RtErr {
    pub fn invalid_bin<'gc>(lhs: Val<'gc>, op: BinOp, rhs: Val<'gc>) -> Self {
        Self::InvalidBinOperands {
            lhs: lhs.capture(),
            op,
            rhs: rhs.capture(),
        }
    }

    pub fn invalid_index<'gc>(set: Val<'gc>, index: Val<'gc>) -> Self {
        Self::InvalidIndexTarget {
            set: set.capture(),
            index: index.capture(),
        }
    }
}
