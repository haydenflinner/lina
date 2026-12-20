// r[verify lina.bitsyntax.bounds]
use crate::{
    Octagon,
    bitsyntax::{check_segment_width, prove_bit_plan_bounds, prove_segment_bounds},
};
use parse::{BitSegment, BitValue, Endian, SegmentSize, SegmentType, Signedness};
use shared::{CheckedOp, Location};

fn make_seg(seg_type: SegmentType, size: SegmentSize, unit: u16) -> BitSegment {
    BitSegment {
        value: BitValue::LiteralInt(0),
        seg_type,
        endian: Endian::Big,
        signedness: Signedness::Unsigned,
        size,
        unit,
        location: Location::default(),
    }
}

#[test]
fn octagon_proves_fixed_bit_segments_in_bounds() {
    let segs = vec![
        make_seg(SegmentType::Int, SegmentSize::Fixed(8), 1),
        make_seg(SegmentType::Int, SegmentSize::Fixed(16), 1),
        make_seg(SegmentType::Bytes, SegmentSize::Rest, 8),
    ];
    let summary = prove_bit_plan_bounds(&segs, Some(3));
    assert!(summary.all_proved);
    assert_eq!(summary.segments[0].status, CheckedOp::Proved);
    assert_eq!(summary.segments[1].status, CheckedOp::Proved);
    assert_eq!(summary.segments[2].status, CheckedOp::Proved);
    assert_eq!(summary.proved_traps.len(), 3);
}

#[test]
fn octagon_leaves_short_or_dynamic_segments_checked() {
    let short_segs = vec![
        make_seg(SegmentType::Int, SegmentSize::Fixed(16), 1),
        make_seg(SegmentType::Int, SegmentSize::Fixed(16), 1),
    ];
    let short_summary = prove_bit_plan_bounds(&short_segs, Some(3));
    assert!(!short_summary.all_proved);
    assert_eq!(short_summary.segments[0].status, CheckedOp::Proved);
    assert_eq!(short_summary.segments[1].status, CheckedOp::Checked);

    let mut oct = Octagon::new();
    let len = oct.var("__bits_len").unwrap();
    oct.assume_ge(len, 64);
    oct.close();
    let dyn_proof = prove_segment_bounds(&oct, "__bits_len", Some(0), None, 0);
    assert_eq!(dyn_proof.status, CheckedOp::Checked);
}

#[test]
fn check_segment_width_rejects_invalid_widths() {
    assert!(check_segment_width(0, &make_seg(SegmentType::Int, SegmentSize::Fixed(0), 1)).is_err());
    assert!(
        check_segment_width(0, &make_seg(SegmentType::Int, SegmentSize::Fixed(65), 1)).is_err()
    );
    assert!(
        check_segment_width(0, &make_seg(SegmentType::Float, SegmentSize::Fixed(16), 1)).is_err()
    );
    assert!(
        check_segment_width(0, &make_seg(SegmentType::Bytes, SegmentSize::Fixed(3), 1)).is_err()
    );
    assert!(
        check_segment_width(0, &make_seg(SegmentType::Int, SegmentSize::Fixed(16), 0)).is_err()
    );
    assert!(
        check_segment_width(0, &make_seg(SegmentType::Float, SegmentSize::Fixed(32), 1)).is_ok()
    );
    assert!(
        check_segment_width(0, &make_seg(SegmentType::Float, SegmentSize::Fixed(64), 1)).is_ok()
    );
}
