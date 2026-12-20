//! Static backend parity table for unified checked `.zip()` and `ZipPolicy`.
//!
//! No new IR opcodes are introduced: `ZipPolicy` calls desugar into ordinary
//! stdlib helper calls (`__list_zip_policy`, `__list_zip_with_policy`,
//! `__pull_zip_policy`, and `Stream::zip` / `Posts::zip` overloads). The fused
//! `emit_zip_walk` IR path checks `len_a == len_b` via existing `BinOp::Identity`
//! and `Inst::Panic`.
// r[impl lina.zip.no-silent-truncation]
// r[impl lina.zip.policy]

/// Static parity row for one solver, compiler, or execution backend stage.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZipBackendParityRow {
    pub stage: &'static str,
    pub list_zip: &'static str,
    pub iter_zip: &'static str,
    pub stream_zip: &'static str,
    pub posts_zip: &'static str,
    pub zip_policy: &'static str,
    pub new_opcodes: usize,
    pub anchor: &'static str,
}

/// Exhaustive static parity table across all 9 stages in `lina`.
///
/// Note on `Series<T>`: Lina has no user-facing `Series<T>` type in stdlib
/// (`polars::prelude::Series` is an internal dataframe column representation);
/// user-facing affine sequences are `Stream<T>` and `Posts<T>`.
pub const ZIP_BACKEND_PARITY: &[ZipBackendParityRow] = &[
    ZipBackendParityRow {
        stage: "solve",
        list_zip: "octagon + structural equal-length proof",
        iter_zip: "octagon + structural equal-length proof",
        stream_zip: "affine offset check + octagon equal-length proof",
        posts_zip: "affine offset check + octagon equal-length proof",
        zip_policy: "rewrites to stdlib helpers; rejects unproved policy-free zip",
        new_opcodes: 0,
        anchor: "crates/solve/src/zip_check.rs",
    },
    ZipBackendParityRow {
        stage: "compile",
        list_zip: "1-arg fused emit_zip_walk asserts len_a == len_b",
        iter_zip: "plain Call to __pull_zip",
        stream_zip: "plain Call to Stream::zip",
        posts_zip: "plain Call to Posts::zip",
        zip_policy: "plain Call to stdlib helper",
        new_opcodes: 0,
        anchor: "crates/compile/src/ir/emit.rs",
    },
    ZipBackendParityRow {
        stage: "vm",
        list_zip: "array::zip native returns Err on length mismatch",
        iter_zip: "__pull_zip closure panics on uneven exhaustion",
        stream_zip: "Stream::zip panics with __misaligned on mismatch",
        posts_zip: "Posts::zip panics with __misaligned on mismatch",
        zip_policy: "executes stdlib match on ZipPolicy enum",
        new_opcodes: 0,
        anchor: "crates/vm/src/vm.rs",
    },
    ZipBackendParityRow {
        stage: "bcgen",
        list_zip: "emits existing Call/BinOp/Panic ops",
        iter_zip: "emits existing Call/Closure ops",
        stream_zip: "emits existing Call ops",
        posts_zip: "emits existing Call ops",
        zip_policy: "emits existing enum match ops",
        new_opcodes: 0,
        anchor: "crates/bcgen/src/lib.rs",
    },
    ZipBackendParityRow {
        stage: "jit",
        list_zip: "compiles existing Call/BinOp/Panic ops",
        iter_zip: "compiles existing Call/Closure ops",
        stream_zip: "compiles existing Call ops",
        posts_zip: "compiles existing Call ops",
        zip_policy: "compiles existing enum match ops",
        new_opcodes: 0,
        anchor: "crates/jit/src/lib.rs",
    },
    ZipBackendParityRow {
        stage: "plgen",
        list_zip: "lowers existing IR ops without new opcodes",
        iter_zip: "lowers plain __pull_zip call",
        stream_zip: "lowers plain Stream::zip call",
        posts_zip: "lowers plain Posts::zip call",
        zip_policy: "lowers ordinary enum match IR",
        new_opcodes: 0,
        anchor: "crates/plgen/src/lib.rs",
    },
    ZipBackendParityRow {
        stage: "wasmgen",
        list_zip: "lowers existing IR ops without new opcodes",
        iter_zip: "lowers plain __pull_zip call",
        stream_zip: "lowers plain Stream::zip call",
        posts_zip: "lowers plain Posts::zip call",
        zip_policy: "lowers ordinary enum match IR",
        new_opcodes: 0,
        anchor: "crates/wasmgen/src/lib.rs",
    },
    ZipBackendParityRow {
        stage: "cpp",
        list_zip: "lowers existing IR ops without new opcodes",
        iter_zip: "lowers plain __pull_zip call",
        stream_zip: "lowers plain Stream::zip call",
        posts_zip: "lowers plain Posts::zip call",
        zip_policy: "lowers ordinary enum match IR",
        new_opcodes: 0,
        anchor: "crates/cpp/src/lib.rs",
    },
    ZipBackendParityRow {
        stage: "rsgen",
        list_zip: "lowers existing Call/BinOp/Panic ops",
        iter_zip: "lowers plain __pull_zip call",
        stream_zip: "lowers plain Stream::zip call",
        posts_zip: "lowers plain Posts::zip call",
        zip_policy: "lowers ordinary enum match IR",
        new_opcodes: 0,
        anchor: "crates/rsgen/src/lib.rs",
    },
];

/// Returns true if all 9 required stages are present with zero new opcodes.
pub fn zip_parity_complete() -> bool {
    const REQUIRED: [&str; 9] = [
        "solve", "compile", "vm", "bcgen", "jit", "plgen", "wasmgen", "cpp", "rsgen",
    ];
    REQUIRED.iter().all(|stage| {
        ZIP_BACKEND_PARITY
            .iter()
            .any(|row| row.stage == *stage && row.new_opcodes == 0)
    })
}
