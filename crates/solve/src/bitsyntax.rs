// r[impl lina.bitsyntax.bounds]
//! Semantic validation and Blood #3 bounds proofs for bit-syntax segments.
//!
//! Pairs each bit-syntax segment read/slice with [`Octagon`] difference logic
//! so statically proven in-bounds reads discharge to [`CheckedOp::Proved`] and
//! unproved reads remain [`CheckedOp::Checked`] with exact runtime trap checks.

use crate::Octagon;
use parse::{BitSegment, SegmentSize, SegmentType};
use shared::{CheckedOp, Location, ProvedTrap, TrapKind};

/// Width range error returned when a segment violates bit-syntax bounds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitWidthError {
    pub segment_index: usize,
    pub message: String,
    pub location: Location,
}

/// Proof outcome for one bit-syntax segment's buffer bounds check.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitSegmentProof {
    pub segment_index: usize,
    pub bit_offset: Option<u64>,
    pub bit_width: Option<u64>,
    pub status: CheckedOp,
    pub reason: String,
}

/// Aggregate bounds-proof summary for a `<< ... >>` form.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitBoundsSummary {
    pub segments: Vec<BitSegmentProof>,
    pub proved_traps: Vec<ProvedTrap>,
    pub all_proved: bool,
}

/// Check static bit-width constraints on a parsed segment.
pub fn check_segment_width(idx: usize, seg: &BitSegment) -> Result<(), BitWidthError> {
    if seg.unit == 0 || seg.unit > 256 {
        return Err(BitWidthError {
            segment_index: idx,
            message: format!("invalid unit({}) (expected 1..=256)", seg.unit),
            location: seg.location,
        });
    }
    if let Some(bits) = seg.static_bit_width() {
        match seg.seg_type {
            SegmentType::Int if bits == 0 || bits > 64 => {
                return Err(BitWidthError {
                    segment_index: idx,
                    message: format!("integer segment width {bits} is outside 1..=64 bits"),
                    location: seg.location,
                });
            }
            SegmentType::Float if bits != 32 && bits != 64 => {
                return Err(BitWidthError {
                    segment_index: idx,
                    message: format!("float segment width {bits} must be 32 or 64 bits"),
                    location: seg.location,
                });
            }
            SegmentType::Bytes | SegmentType::Utf8 if bits % 8 != 0 => {
                return Err(BitWidthError {
                    segment_index: idx,
                    message: format!(
                        "{} segment width {bits} must be byte-aligned",
                        seg.seg_type.as_str()
                    ),
                    location: seg.location,
                });
            }
            _ => {}
        }
    }
    Ok(())
}

/// Discharge one segment access against an [`Octagon`] environment where
/// `buf_len_bits` tracks the known lower bound on the buffer's length in bits.
///
/// When `buf_len_bits >= bit_offset + bit_width` is proved by the octagon DBM,
/// returns [`CheckedOp::Proved`]; otherwise degrades soundly to [`CheckedOp::Checked`].
pub fn prove_segment_bounds(
    oct: &Octagon,
    buf_len_var: &str,
    bit_offset: Option<u64>,
    bit_width: Option<u64>,
    segment_index: usize,
) -> BitSegmentProof {
    let (Some(off), Some(width)) = (bit_offset, bit_width) else {
        return BitSegmentProof {
            segment_index,
            bit_offset,
            bit_width,
            status: CheckedOp::Checked,
            reason: "dynamic or rest segment requires runtime bounds check".into(),
        };
    };
    let Some(end_bits) = off.checked_add(width) else {
        return BitSegmentProof {
            segment_index,
            bit_offset,
            bit_width,
            status: CheckedOp::Checked,
            reason: "segment bit offset + width overflowed u64".into(),
        };
    };
    let Ok(end_i64) = i64::try_from(end_bits) else {
        return BitSegmentProof {
            segment_index,
            bit_offset,
            bit_width,
            status: CheckedOp::Checked,
            reason: "segment end exceeds signed 64-bit octagon domain".into(),
        };
    };
    let proved = oct
        .lookup(buf_len_var)
        .and_then(|v| oct.interval(v).0)
        .is_some_and(|lo| lo >= end_i64);
    let status = Octagon::checked(proved);
    let reason = if proved {
        format!("octagon proved {buf_len_var} >= {end_i64} bits for segment {segment_index}")
    } else {
        format!("unproved: {buf_len_var} may be < {end_i64} bits")
    };
    BitSegmentProof {
        segment_index,
        bit_offset,
        bit_width,
        status,
        reason,
    }
}

/// Prove all segments in a bit-syntax match sequence given a known lower bound
/// on the input buffer length in bytes (e.g. from a guard or caller refinement).
pub fn prove_bit_plan_bounds(
    segments: &[BitSegment],
    min_buffer_bytes: Option<u64>,
) -> BitBoundsSummary {
    let mut oct = Octagon::new();
    let buf_var = "__bits_len";
    if let Some(bytes) = min_buffer_bytes
        && let Some(bits) = bytes.checked_mul(8)
        && let Ok(bits_i64) = i64::try_from(bits)
        && let Some(v) = oct.var(buf_var)
    {
        oct.assume_ge(v, bits_i64);
        oct.close();
    }

    let mut proofs = Vec::with_capacity(segments.len());
    let mut traps = Vec::new();
    let mut cursor: Option<u64> = Some(0);
    let mut all_proved = !segments.is_empty();

    for (idx, seg) in segments.iter().enumerate() {
        let width = seg.static_bit_width();
        let proof = if matches!(seg.size, SegmentSize::Rest) && cursor.is_some() {
            BitSegmentProof {
                segment_index: idx,
                bit_offset: cursor,
                bit_width: Some(0),
                status: CheckedOp::Proved,
                reason: "trailing rest slice starts at proved cursor offset".into(),
            }
        } else {
            prove_segment_bounds(&oct, buf_var, cursor, width, idx)
        };
        if proof.status.is_proved() {
            traps.push(ProvedTrap {
                span: seg.location,
                kind: TrapKind::Bounds,
                reason: proof.reason.clone(),
            });
        } else {
            all_proved = false;
        }
        proofs.push(proof);
        cursor = match (cursor, width) {
            (Some(c), Some(w)) => c.checked_add(w),
            _ => None,
        };
    }

    BitBoundsSummary {
        segments: proofs,
        proved_traps: traps,
        all_proved,
    }
}
