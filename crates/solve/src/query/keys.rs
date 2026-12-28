//! Cache keys for code generation tiers.
//!
//! A key is `(body_hash, callee_sig_hashes, target_tier)` plus the own
//! signature and the resolved scope. Bytecode, a Cranelift object or a
//! `tsgen` chunk stored under the key is valid for any definition with the
//! same key, also after a rename. The key holds no body: code generation
//! still compiles from a fresh solve.

use super::{Fingerprint, Key, QueryDb};

/// A code generation tier.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Tier {
    /// The bytecode compiler.
    Bytecode,
    /// A Cranelift JIT object.
    Jit,
    /// A `tsgen` module chunk.
    Tsgen,
}

impl Tier {
    fn tag(self) -> &'static [u8] {
        match self {
            Tier::Bytecode => b"bytecode",
            Tier::Jit => b"jit",
            Tier::Tsgen => b"tsgen",
        }
    }
}

/// The inputs of one compiled definition.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CodegenKey {
    /// The alpha-normalized body hash.
    pub body: [u8; 32],
    /// The own signature hash, without the name.
    pub sig: [u8; 32],
    /// The signature hash of each direct callee, sorted by callee.
    pub callee_sigs: Vec<(String, [u8; 32])>,
    /// The resolved scope: library, top-level declarations, options.
    pub scope: [u8; 32],
    /// The tier the artifact is for.
    pub tier: Tier,
}

impl CodegenKey {
    /// The key as one hex digest. Callee names are left out, so a rename
    /// of a callee with the same signature keeps the key.
    pub fn hex(&self) -> String {
        let mut hash = blake3::Hasher::new();
        hash.update(b"capillary-codegen-v1\0");
        hash.update(self.tier.tag());
        hash.update(&self.body);
        hash.update(&self.sig);
        hash.update(&self.scope);
        for (_, sig) in &self.callee_sigs {
            hash.update(sig);
        }
        hash.finalize().to_hex().to_string()
    }
}

impl QueryDb {
    fn output(&self, key: &Key) -> Option<Fingerprint> {
        self.memo.get(key).map(|m| m.output)
    }

    /// The structural ID of a definition: its signature and body hashes.
    /// A rename or a local rename keeps it.
    pub fn structural_id(&self, name: &str) -> Option<String> {
        let sig = self.output(&Key::ItemSig(name.to_owned()))?;
        let body = self.output(&Key::Body(name.to_owned()))?;
        let mut hash = blake3::Hasher::new();
        hash.update(b"capillary-id-v1\0");
        hash.update(&sig);
        hash.update(&body);
        Some(hash.finalize().to_hex().to_string())
    }

    /// The code generation key of a definition the last revision checked.
    /// `None` when the definition or one of its callees is unknown.
    pub fn codegen_key(&self, name: &str, tier: Tier) -> Option<CodegenKey> {
        let body = self.output(&Key::Body(name.to_owned()))?;
        let sig = self.output(&Key::ItemSig(name.to_owned()))?;
        let scope = self.output(&Key::ResolvedScope)?;
        let mut callee_sigs = Vec::new();
        for callee in self.calls.get(name)? {
            callee_sigs.push((callee.clone(), self.output(&Key::ItemSig(callee.clone()))?));
        }
        Some(CodegenKey {
            body,
            sig,
            callee_sigs,
            scope,
            tier,
        })
    }

    /// The signature digest of any indexed definition (function, impl method,
    /// struct, enum, const, pact/trait, or type alias).
    pub fn item_sig_hex(&self, name: &str) -> Option<String> {
        let sig = self.output(&Key::ItemSig(name.to_owned()))?;
        Some(blake3::Hash::from(sig).to_hex().to_string())
    }

    /// Code generation keys for every definition checked by the last passing
    /// revision, ordered deterministically by definition name.
    pub fn codegen_keys(&self, tier: Tier) -> std::collections::BTreeMap<String, CodegenKey> {
        let mut out = std::collections::BTreeMap::new();
        for name in self.calls.keys() {
            if let Some(key) = self.codegen_key(name, tier) {
                out.insert(name.clone(), key);
            }
        }
        out
    }
}
