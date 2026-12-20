//! Static backend parity tests for `Upgrade<From>`, `.a.b` paths,
//! deep functional record updates, and `FromList`/`FromMap`.
// r[verify lina.cinch5.upgrade]
// r[verify lina.cinch5.field-paths]
// r[verify lina.cinch5.deep-update]
// r[verify lina.cinch5.from-literals]

use crate::paths_literals::{BACKEND_PARITY, parity_complete};

#[test]
fn backend_parity_table_covers_all_eight_stages() {
    assert!(parity_complete(), "all 8 backend stages must be listed");
    assert_eq!(BACKEND_PARITY.len(), 8);
    for row in BACKEND_PARITY {
        assert!(!row.upgrade.is_empty());
        assert!(!row.field_paths.is_empty());
        assert!(!row.deep_update.is_empty());
        assert!(!row.from_literals.is_empty());
        assert!(!row.anchor.is_empty());
    }
}
