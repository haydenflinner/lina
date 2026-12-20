//! Static backend parity tests for unified checked `.zip()` and `ZipPolicy`.
// r[verify lina.zip.no-silent-truncation]
// r[verify lina.zip.policy]

use crate::{ZIP_BACKEND_PARITY, zip_parity_complete};

#[test]
fn zip_backend_parity_covers_all_nine_stages_with_zero_new_opcodes() {
    assert!(
        zip_parity_complete(),
        "ZIP_BACKEND_PARITY must cover solve, compile, vm, bcgen, jit, plgen, wasmgen, cpp, rsgen"
    );
    assert_eq!(ZIP_BACKEND_PARITY.len(), 9);
    for row in ZIP_BACKEND_PARITY {
        assert_eq!(row.new_opcodes, 0, "{} must add zero opcodes", row.stage);
        assert!(!row.list_zip.is_empty());
        assert!(!row.iter_zip.is_empty());
        assert!(!row.stream_zip.is_empty());
        assert!(!row.posts_zip.is_empty());
        assert!(!row.zip_policy.is_empty());
        assert!(!row.anchor.is_empty());
    }
}
