//! Per-function Cranelift JIT cache keyed on `solve::query::CodegenKey::hex()`
//! (`Tier::Jit`).
//!
//! Only single-body compiled modules (with no cross-batch baked `FuncId`
//! direct calls) are stored here, so reusing a cached `BodyFn` across compiles
//! or renames is sound as long as the caller supplies matching `CodegenKey`
//! digests. Calls leaving the body always go through `BodyEnv`'s live table.
//!
//! Set `LINA_JIT_CODEGEN_CACHE=0` to disable lookups and inserts.

use cranelift_jit::JITModule;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex};
use vm::bc::BodyFn;

/// Summary counters for the process-local JIT codegen cache.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct CacheStats {
    pub hits: usize,
    pub misses: usize,
    pub entries: usize,
}

struct CachedBody {
    module: Arc<Mutex<JITModule>>,
    body_addr: usize,
    code_size: usize,
    shape: vm::tier::Shape,
}

#[derive(Default)]
struct Store {
    map: HashMap<String, CachedBody>,
    hits: usize,
    misses: usize,
}

static STORE: LazyLock<Mutex<Store>> = LazyLock::new(|| Mutex::new(Store::default()));

/// Returns `false` when `LINA_JIT_CODEGEN_CACHE` disables caching.
pub fn enabled() -> bool {
    !std::env::var("LINA_JIT_CODEGEN_CACHE")
        .is_ok_and(|v| matches!(v.as_str(), "0" | "false" | "off" | "no"))
}

/// Look up a previously JIT-compiled single-body module by `CodegenKey::hex()`.
// r[impl capillary.codegen-key.jit]
pub fn get(key_hex: &str) -> Option<vm::tier::Compiled> {
    if !enabled() {
        return None;
    }
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    let Some(entry) = store.map.get(key_hex) else {
        store.misses += 1;
        return None;
    };
    let addr = entry.body_addr;
    let code_size = entry.code_size;
    let shape = entry.shape;
    let keepalive = entry.module.clone();
    store.hits += 1;
    // SAFETY: `addr` was produced from `module.get_finalized_function` for a
    // single-body chunk emitted at the `extern "C"` `BodyFn` ABI, and `keepalive`
    // retains the owning `JITModule` for at least the lifetime of the returned
    // `Compiled` handle.
    let body = unsafe { std::mem::transmute::<*const u8, BodyFn>(addr as *const u8) };
    Some(vm::tier::Compiled {
        body,
        keepalive: Box::new(keepalive),
        code_size,
        shape,
    })
}

/// Store a freshly compiled single-body module under `CodegenKey::hex()`.
pub fn put(key_hex: String, compiled: &vm::tier::Compiled, module: Arc<Mutex<JITModule>>) {
    if !enabled() {
        return;
    }
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    store.map.insert(
        key_hex,
        CachedBody {
            module,
            body_addr: compiled.body as usize,
            code_size: compiled.code_size,
            shape: compiled.shape,
        },
    );
}

/// Current cache hit/miss/entry counters.
pub fn stats() -> CacheStats {
    let store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    CacheStats {
        hits: store.hits,
        misses: store.misses,
        entries: store.map.len(),
    }
}

/// Clear all cached JIT entries and reset counters.
pub fn clear() {
    let mut store = STORE.lock().unwrap_or_else(|e| e.into_inner());
    store.map.clear();
    store.hits = 0;
    store.misses = 0;
}

#[cfg(test)]
pub(crate) static TEST_LOCK: LazyLock<Mutex<()>> = LazyLock::new(|| Mutex::new(()));

#[cfg(test)]
mod tests {
    use super::*;

    // r[verify capillary.codegen-key.jit]
    #[test]
    fn miss_and_clear_update_stats() {
        let _guard = TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        clear();
        assert!(get("deadbeef").is_none());
        let st = stats();
        assert_eq!(st.entries, 0);
        if enabled() {
            assert_eq!(st.misses, 1);
        }
        clear();
        assert_eq!(stats(), CacheStats::default());
    }
}
