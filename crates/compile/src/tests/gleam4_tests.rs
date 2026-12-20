//! Static backend parity tests for Gleam #4 (`with <-/←`, `opaque`, pipeline `echo`, `@external`).
// r[verify lina.gleam4.with-continuation]
// r[verify lina.gleam4.opaque-types]
// r[verify lina.gleam4.pipeline-echo]
// r[verify lina.gleam4.deny-echo]
// r[verify lina.gleam4.external-targets]

use crate::gleam4::{BACKEND_PARITY, parity_complete};

#[test]
fn gleam4_backend_parity_covers_all_nine_stages_with_zero_new_opcodes() {
    assert!(parity_complete(), "all 9 backend stages must be present");
    assert_eq!(BACKEND_PARITY.len(), 9);
    for row in BACKEND_PARITY {
        assert_eq!(row.new_opcodes, 0, "stage {} must add 0 opcodes", row.stage);
        assert!(!row.with_continuation.is_empty());
        assert!(!row.opaque_types.is_empty());
        assert!(!row.pipeline_echo.is_empty());
        assert!(!row.external_targets.is_empty());
        assert!(!row.anchor.is_empty());
    }
}
