// r[verify lina.bitsyntax.lower]
use crate::{BACKEND_PARITY, BitPlan};
use parse::{BitSegment, BitValue, Endian, SegmentSize, SegmentType, Signedness};
use shared::{CheckedOp, Location};

#[test]
fn bit_plan_tracks_alignment_total_bits_and_proof_flags() {
    let segs = vec![
        BitSegment {
            value: BitValue::LiteralInt(1),
            seg_type: SegmentType::Int,
            endian: Endian::Big,
            signedness: Signedness::Unsigned,
            size: SegmentSize::Fixed(8),
            unit: 1,
            location: Location::default(),
        },
        BitSegment {
            value: BitValue::LiteralInt(2),
            seg_type: SegmentType::Int,
            endian: Endian::Little,
            signedness: Signedness::Signed,
            size: SegmentSize::Fixed(16),
            unit: 1,
            location: Location::default(),
        },
    ];
    let plan = BitPlan::from_segments(&segs, true, &[CheckedOp::Proved, CheckedOp::Checked]);
    assert!(plan.is_match);
    assert!(plan.all_byte_aligned);
    assert_eq!(plan.fixed_total_bits, Some(24));
    assert_eq!(plan.steps[0].bounds_check, CheckedOp::Proved);
    assert_eq!(plan.steps[1].bounds_check, CheckedOp::Checked);
    assert!(plan.steps[1].signed);
}

#[test]
fn static_backend_parity_covers_all_backends_with_zero_new_opcodes() {
    let names: Vec<&str> = BACKEND_PARITY.iter().map(|row| row.backend).collect();
    for required in ["vm", "bcgen", "jit", "plgen", "wasmgen", "cpp", "rsgen"] {
        assert!(
            names.contains(&required),
            "missing backend parity row for {required}"
        );
    }
    for row in BACKEND_PARITY {
        assert_eq!(row.new_opcodes, 0, "{} must add zero opcodes", row.backend);
    }
}
