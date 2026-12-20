// r[impl lina.bitsyntax.lower]
//! Lowered descriptor structures for bit-syntax construction and matching.
//!
//! Because `parse::bitsyntax` desugars `<< ... >>` into ordinary AST calling
//! `std::bytes` runtime primitives, all existing compiler backends execute
//! bit-syntax via standard `CallNative` without adding new IR opcodes.

use parse::{BitSegment, Endian, SegmentSize, SegmentType, Signedness};
use shared::CheckedOp;

/// One lowered step inside a compiled bit-syntax plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitStep {
    pub index: usize,
    pub seg_type: SegmentType,
    pub endian: Endian,
    pub signed: bool,
    pub unit: u16,
    pub static_bits: Option<u64>,
    pub dynamic_size: bool,
    pub is_rest: bool,
    pub bounds_check: CheckedOp,
}

/// Complete lowered plan for one bit-syntax construct or match arm.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitPlan {
    pub is_match: bool,
    pub steps: Vec<BitStep>,
    pub all_byte_aligned: bool,
    pub fixed_total_bits: Option<u64>,
}

impl BitPlan {
    /// Build a lowered [`BitPlan`] from validated parse segments and optional
    /// per-segment Blood #3 proof decisions.
    pub fn from_segments(
        segments: &[BitSegment],
        is_match: bool,
        bounds_checks: &[CheckedOp],
    ) -> Self {
        let mut steps = Vec::with_capacity(segments.len());
        let mut all_byte_aligned = true;
        let mut total_bits: Option<u64> = Some(0);

        for (index, seg) in segments.iter().enumerate() {
            let static_bits = seg.static_bit_width();
            if let Some(bits) = static_bits {
                if bits % 8 != 0 {
                    all_byte_aligned = false;
                }
                total_bits = total_bits.and_then(|acc| acc.checked_add(bits));
            } else {
                if matches!(seg.seg_type, SegmentType::Int | SegmentType::Float) || seg.unit != 8 {
                    all_byte_aligned = false;
                }
                total_bits = None;
            }
            let bounds_check = bounds_checks
                .get(index)
                .copied()
                .unwrap_or(CheckedOp::Checked);
            steps.push(BitStep {
                index,
                seg_type: seg.seg_type,
                endian: seg.endian,
                signed: matches!(seg.signedness, Signedness::Signed),
                unit: seg.unit,
                static_bits,
                dynamic_size: matches!(seg.size, SegmentSize::Dynamic(_)),
                is_rest: seg.is_rest(),
                bounds_check,
            });
        }

        Self {
            is_match,
            steps,
            all_byte_aligned,
            fixed_total_bits: total_bits,
        }
    }
}

/// Static parity status for one compiler backend.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendSupport {
    /// Supported directly via desugared `CallNative` + existing IR ops.
    SupportedViaNative,
    /// Skips non-runtime items or delegates to host library bindings.
    SupportedViaRuntime,
}

/// One row of the exhaustive static backend parity table for bit-syntax,
/// zero-copy `Bytes` sub-slices, `BytesTree`, and `StringTree`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BackendParityRow {
    pub backend: &'static str,
    pub bit_syntax: BackendSupport,
    pub zero_copy_bytes: BackendSupport,
    pub bytes_tree: BackendSupport,
    pub string_tree: BackendSupport,
    pub checked_op_proved: bool,
    pub new_opcodes: usize,
}

/// Exhaustive static parity table across every backend crate in `lina`.
/// Zero new IR opcodes and zero unimplemented stubs are added anywhere.
pub const BACKEND_PARITY: &[BackendParityRow] = &[
    BackendParityRow {
        backend: "vm",
        bit_syntax: BackendSupport::SupportedViaNative,
        zero_copy_bytes: BackendSupport::SupportedViaRuntime,
        bytes_tree: BackendSupport::SupportedViaNative,
        string_tree: BackendSupport::SupportedViaNative,
        checked_op_proved: true,
        new_opcodes: 0,
    },
    BackendParityRow {
        backend: "bcgen",
        bit_syntax: BackendSupport::SupportedViaNative,
        zero_copy_bytes: BackendSupport::SupportedViaNative,
        bytes_tree: BackendSupport::SupportedViaNative,
        string_tree: BackendSupport::SupportedViaNative,
        checked_op_proved: true,
        new_opcodes: 0,
    },
    BackendParityRow {
        backend: "jit",
        bit_syntax: BackendSupport::SupportedViaNative,
        zero_copy_bytes: BackendSupport::SupportedViaNative,
        bytes_tree: BackendSupport::SupportedViaNative,
        string_tree: BackendSupport::SupportedViaNative,
        checked_op_proved: true,
        new_opcodes: 0,
    },
    BackendParityRow {
        backend: "plgen",
        bit_syntax: BackendSupport::SupportedViaNative,
        zero_copy_bytes: BackendSupport::SupportedViaNative,
        bytes_tree: BackendSupport::SupportedViaNative,
        string_tree: BackendSupport::SupportedViaNative,
        checked_op_proved: true,
        new_opcodes: 0,
    },
    BackendParityRow {
        backend: "wasmgen",
        bit_syntax: BackendSupport::SupportedViaNative,
        zero_copy_bytes: BackendSupport::SupportedViaNative,
        bytes_tree: BackendSupport::SupportedViaNative,
        string_tree: BackendSupport::SupportedViaNative,
        checked_op_proved: true,
        new_opcodes: 0,
    },
    BackendParityRow {
        backend: "cpp",
        bit_syntax: BackendSupport::SupportedViaNative,
        zero_copy_bytes: BackendSupport::SupportedViaNative,
        bytes_tree: BackendSupport::SupportedViaNative,
        string_tree: BackendSupport::SupportedViaNative,
        checked_op_proved: false,
        new_opcodes: 0,
    },
    BackendParityRow {
        backend: "rsgen",
        bit_syntax: BackendSupport::SupportedViaNative,
        zero_copy_bytes: BackendSupport::SupportedViaNative,
        bytes_tree: BackendSupport::SupportedViaNative,
        string_tree: BackendSupport::SupportedViaNative,
        checked_op_proved: false,
        new_opcodes: 0,
    },
];
