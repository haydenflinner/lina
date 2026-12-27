use aes_gcm::{
    Aes256Gcm, Nonce,
    aead::{Aead, KeyInit, Payload},
};
use macros::native;
use rand::Rng as _;
use sha2::{Digest, Sha256};
use vm::{Bytes, Ctx, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::crypto");
    m.add(sha256);
    m.add(hmac_sha256);
    m.add(hex_encode);
    m.add(hex_decode);
    m.add(base64_encode);
    m.add(base64_decode);
    m.add(constant_time_eq);
    m.add(sha256_bytes);
    m.add(blake3_bytes);
    m.add(blake3_file);
    m.add(blake3_group_cvs);
    m.add(random_bytes);
    m.add(pbkdf2_sha256);
    m.add(aes_gcm_encrypt);
    m.add(aes_gcm_decrypt);
    m.add(ed25519_public_key);
    m.add(ed25519_sign);
    m.add(ed25519_verify);
}

pub(crate) fn to_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        use std::fmt::Write as _;
        let _ = write!(&mut out, "{b:02x}");
    }
    out
}

pub(crate) fn decode_hex_bytes(hex: &str) -> Result<Vec<u8>, String> {
    let s = hex.trim();
    if s.len() % 2 != 0 {
        return Err(format!("hex_decode: odd length {}", s.len()));
    }
    let mut bytes = Vec::with_capacity(s.len() / 2);
    let raw = s.as_bytes();
    let val = |c: u8| -> Result<u8, String> {
        match c {
            b'0'..=b'9' => Ok(c - b'0'),
            b'a'..=b'f' => Ok(c - b'a' + 10),
            b'A'..=b'F' => Ok(c - b'A' + 10),
            _ => Err(format!("hex_decode: invalid hex byte {:?}", c as char)),
        }
    };
    for i in (0..raw.len()).step_by(2) {
        bytes.push((val(raw[i])? << 4) | val(raw[i + 1])?);
    }
    Ok(bytes)
}

pub(crate) fn sha256_bytes_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    to_hex(&digest)
}

pub(crate) fn sha256_file_hex(path: &std::path::Path) -> std::io::Result<String> {
    use std::io::Read as _;
    let mut file = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(to_hex(&hasher.finalize()))
}

/// SHA-256 digest of the UTF-8 bytes of `text`, returned as 64 lowercase hex characters.
#[native]
fn sha256<'gc>(text: &str) -> String {
    sha256_bytes_hex(text.as_bytes())
}

/// RFC 2104 HMAC-SHA-256 of `msg` keyed by `key`, returned as 64 lowercase hex characters.
#[native]
fn hmac_sha256<'gc>(key: &str, msg: &str) -> String {
    const BLOCK: usize = 64;
    let key_bytes = key.as_bytes();
    let mut k = [0u8; BLOCK];
    if key_bytes.len() > BLOCK {
        let h = Sha256::digest(key_bytes);
        k[..32].copy_from_slice(&h);
    } else {
        k[..key_bytes.len()].copy_from_slice(key_bytes);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg.as_bytes());
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    to_hex(&outer.finalize())
}

/// Encodes the UTF-8 bytes of `text` as lowercase hexadecimal.
#[native]
fn hex_encode<'gc>(text: &str) -> String {
    to_hex(text.as_bytes())
}

/// Decodes a hexadecimal string back into UTF-8 text. Raises on odd length, non-hex characters,
/// or invalid UTF-8.
#[native]
fn hex_decode<'gc>(hex: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let bytes = decode_hex_bytes(hex)?;
        String::from_utf8(bytes).map_err(|e| format!("hex_decode: invalid utf-8: {e}"))
    };
    inner().into()
}

const B64_TABLE: &[u8; 64] = b"ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";

pub(crate) fn encode_base64_bytes(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len().div_ceil(3) * 4);
    for chunk in bytes.chunks(3) {
        let b0 = chunk[0];
        let b1 = if chunk.len() > 1 { chunk[1] } else { 0 };
        let b2 = if chunk.len() > 2 { chunk[2] } else { 0 };
        let n = ((b0 as u32) << 16) | ((b1 as u32) << 8) | (b2 as u32);
        out.push(B64_TABLE[((n >> 18) & 0x3f) as usize] as char);
        out.push(B64_TABLE[((n >> 12) & 0x3f) as usize] as char);
        if chunk.len() > 1 {
            out.push(B64_TABLE[((n >> 6) & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
        if chunk.len() > 2 {
            out.push(B64_TABLE[(n & 0x3f) as usize] as char);
        } else {
            out.push('=');
        }
    }
    out
}

/// Encodes the UTF-8 bytes of `text` using standard RFC 4648 base64 with `=` padding.
#[native]
fn base64_encode<'gc>(text: &str) -> String {
    encode_base64_bytes(text.as_bytes())
}

pub(crate) fn decode_base64_bytes(b64: &str) -> Result<Vec<u8>, String> {
    let mut clean = Vec::with_capacity(b64.len());
    for &b in b64.as_bytes() {
        if !b.is_ascii_whitespace() {
            clean.push(b);
        }
    }
    if clean.len() % 4 != 0 {
        return Err(format!(
            "base64_decode: length {} not a multiple of 4",
            clean.len()
        ));
    }
    let dec = |c: u8| -> Result<u8, String> {
        match c {
            b'A'..=b'Z' => Ok(c - b'A'),
            b'a'..=b'z' => Ok(c - b'a' + 26),
            b'0'..=b'9' => Ok(c - b'0' + 52),
            b'+' => Ok(62),
            b'/' => Ok(63),
            _ => Err(format!("base64_decode: invalid char {:?}", c as char)),
        }
    };
    let mut out = Vec::with_capacity((clean.len() / 4) * 3);
    for chunk in clean.chunks(4) {
        let a = dec(chunk[0])?;
        let b = dec(chunk[1])?;
        out.push((a << 2) | (b >> 4));
        if chunk[2] != b'=' {
            let c = dec(chunk[2])?;
            out.push((b << 4) | (c >> 2));
            if chunk[3] != b'=' {
                let d = dec(chunk[3])?;
                out.push((c << 6) | d);
            }
        } else if chunk[3] != b'=' {
            return Err("base64_decode: malformed padding".into());
        }
    }
    Ok(out)
}

/// Decodes standard RFC 4648 base64 into UTF-8 text. Raises on malformed input or invalid UTF-8.
#[native]
fn base64_decode<'gc>(b64: &str) -> Raisable<String> {
    let inner = || -> Result<String, String> {
        let out = decode_base64_bytes(b64)?;
        String::from_utf8(out).map_err(|e| format!("base64_decode: invalid utf-8: {e}"))
    };
    inner().into()
}

/// Constant-time comparison of two strings (returns `false` when lengths differ).
#[native]
fn constant_time_eq<'gc>(a: &str, b: &str) -> bool {
    let ab = a.as_bytes();
    let bb = b.as_bytes();
    if ab.len() != bb.len() {
        return false;
    }
    let mut diff = 0u8;
    for i in 0..ab.len() {
        diff |= ab[i] ^ bb[i];
    }
    diff == 0
}

/// SHA-256 digest of the bytes of `data`, as 64 lowercase hex characters.
///
/// ```lina
/// use std::crypto;
/// use std::bytes;
///
/// crypto::sha256_bytes(bytes::from_utf8("abc"));
/// // "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
/// ```
#[native]
fn sha256_bytes<'gc>(data: Bytes<'gc>) -> String {
    sha256_bytes_hex(data.as_slice())
}

/// BLAKE3 hash of the bytes of `data`, as 64 lowercase hex characters.
///
/// ```lina
/// use std::crypto;
/// use std::bytes;
///
/// crypto::blake3_bytes(bytes::from_utf8(""));
/// // "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262"
/// ```
#[native]
fn blake3_bytes<'gc>(data: Bytes<'gc>) -> String {
    blake3::hash(data.as_slice()).to_hex().to_string()
}

/// BLAKE3 hash of the file at `path`, as 64 lowercase hex characters. The file streams through
/// the hasher, so a large file is never held in memory whole. Raises if it can't be read.
///
/// ```lina
/// use std::crypto;
///
/// let pin = crypto::blake3_file("Cargo.toml")!;
/// ```
#[native]
#[effects(io)]
fn blake3_file<'gc>(path: &str) -> Raisable<String> {
    let mut h = blake3::Hasher::new();
    std::fs::File::open(path)
        .and_then(|f| h.update_reader(f).map(|_| ()))
        .map(|_| h.finalize().to_hex().to_string())
        .map_err(|e| format!("crypto::blake3_file {path:?}: {e}"))
        .into()
}

/// The BLAKE3 chaining values of `data`'s groups of `2^group_log` 1 KiB chunks (`group_log` 6
/// is 64 KiB groups), 32 bytes each, end to end. These are the subtree hashes under the root, so
/// a reader holding them all can check them once against the file's BLAKE3 hash and then check
/// each group's bytes as they arrive (verified streaming). Input of one group or less gives one
/// chaining value, which no root check covers: hash such a file whole. Empty input gives the
/// empty chunk's chaining value. Raises on a `group_log` outside `0..=20`.
///
/// ```lina
/// use std::crypto;
/// use std::bytes;
///
/// let cvs = crypto::blake3_group_cvs(bytes::zeros(200000), 6)!;
/// cvs.len(); // 128: four 64 KiB groups
/// ```
#[native]
fn blake3_group_cvs<'gc>(ctx: Ctx<'gc>, data: Bytes<'gc>, group_log: i64) -> Raisable<Bytes<'gc>> {
    blake3_group_cvs_raw(data.as_slice(), group_log)
        .map(|v| ctx.new_bytes(v))
        .into()
}

pub(crate) fn blake3_group_cvs_raw(data: &[u8], group_log: i64) -> Result<Vec<u8>, String> {
    use blake3::hazmat::HasherExt as _;
    if !(0..=20).contains(&group_log) {
        return Err(format!(
            "crypto::blake3_group_cvs: group_log {group_log} is outside 0..=20"
        ));
    }
    if data.is_empty() {
        // One empty chunk, not the root. `hazmat` refuses an empty subtree and has no other
        // way to say this, so the older `guts` API stays here.
        #[allow(deprecated)]
        let cv = blake3::guts::ChunkState::new(0).finalize(false);
        return Ok(cv.as_bytes().to_vec());
    }
    let group = (blake3::CHUNK_LEN) << group_log;
    let mut out = Vec::with_capacity(data.len().div_ceil(group) * 32);
    for (i, g) in data.chunks(group).enumerate() {
        let cv = blake3::Hasher::new()
            .set_input_offset((i * group) as u64)
            .update(g)
            .finalize_non_root();
        out.extend_from_slice(&cv);
    }
    Ok(out)
}

const MAX_RANDOM_BYTES: usize = 16 * 1024 * 1024;
const MAX_PBKDF2_DK_LEN: usize = 1024 * 1024;

/// Generates `len` cryptographically secure random bytes from the host CSPRNG.
/// Raises if `len` is negative or exceeds 16 MiB.
#[native]
fn random_bytes<'gc>(ctx: Ctx<'gc>, len: i64) -> Raisable<Bytes<'gc>> {
    let inner = || -> Result<Vec<u8>, String> {
        if len < 0 {
            return Err(format!("crypto::random_bytes: negative length {len}"));
        }
        let n = usize::try_from(len)
            .map_err(|_| format!("crypto::random_bytes: length {len} out of range"))?;
        if n > MAX_RANDOM_BYTES {
            return Err(format!(
                "crypto::random_bytes: length {n} exceeds limit {MAX_RANDOM_BYTES}"
            ));
        }
        let mut out = vec![0u8; n];
        rand::rng().fill_bytes(&mut out);
        Ok(out)
    };
    inner().map(|v| ctx.new_bytes(v)).into()
}

fn hmac_sha256_raw(key: &[u8], msg: &[u8]) -> [u8; 32] {
    const BLOCK: usize = 64;
    let mut k = [0u8; BLOCK];
    if key.len() > BLOCK {
        let h = Sha256::digest(key);
        k[..32].copy_from_slice(&h);
    } else {
        k[..key.len()].copy_from_slice(key);
    }
    let mut ipad = [0x36u8; BLOCK];
    let mut opad = [0x5cu8; BLOCK];
    for i in 0..BLOCK {
        ipad[i] ^= k[i];
        opad[i] ^= k[i];
    }
    let mut inner = Sha256::new();
    inner.update(ipad);
    inner.update(msg);
    let inner_hash = inner.finalize();

    let mut outer = Sha256::new();
    outer.update(opad);
    outer.update(inner_hash);
    let digest = outer.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

pub(crate) fn pbkdf2_sha256_raw(
    password: &[u8],
    salt: &[u8],
    iterations: i64,
    dk_len: i64,
) -> Result<Vec<u8>, String> {
    if iterations < 1 {
        return Err(format!(
            "crypto::pbkdf2_sha256: iterations must be >= 1, got {iterations}"
        ));
    }
    if dk_len < 1 {
        return Err(format!(
            "crypto::pbkdf2_sha256: dk_len must be >= 1, got {dk_len}"
        ));
    }
    let iters = u32::try_from(iterations)
        .map_err(|_| format!("crypto::pbkdf2_sha256: iterations {iterations} out of range"))?;
    let out_len = usize::try_from(dk_len)
        .map_err(|_| format!("crypto::pbkdf2_sha256: dk_len {dk_len} out of range"))?;
    if out_len > MAX_PBKDF2_DK_LEN {
        return Err(format!(
            "crypto::pbkdf2_sha256: dk_len {out_len} exceeds limit {MAX_PBKDF2_DK_LEN}"
        ));
    }
    let blocks = out_len.div_ceil(32);
    let mut derived = Vec::with_capacity(blocks * 32);
    let mut salt_block = Vec::with_capacity(salt.len() + 4);
    for block_idx in 1..=(blocks as u32) {
        salt_block.clear();
        salt_block.extend_from_slice(salt);
        salt_block.extend_from_slice(&block_idx.to_be_bytes());
        let mut u = hmac_sha256_raw(password, &salt_block);
        let mut t = u;
        for _ in 1..iters {
            u = hmac_sha256_raw(password, &u);
            for i in 0..32 {
                t[i] ^= u[i];
            }
        }
        derived.extend_from_slice(&t);
    }
    derived.truncate(out_len);
    Ok(derived)
}

/// Derives `dk_len` bytes using RFC 2898 PBKDF2-HMAC-SHA256.
#[native]
fn pbkdf2_sha256<'gc>(
    ctx: Ctx<'gc>,
    password: Bytes<'gc>,
    salt: Bytes<'gc>,
    iterations: i64,
    dk_len: i64,
) -> Raisable<Bytes<'gc>> {
    pbkdf2_sha256_raw(password.as_slice(), salt.as_slice(), iterations, dk_len)
        .map(|v| ctx.new_bytes(v))
        .into()
}

pub(crate) fn aes_gcm_encrypt_raw(
    key: &[u8],
    nonce: &[u8],
    plaintext: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>, String> {
    if key.len() != 32 {
        return Err(format!(
            "crypto::aes_gcm_encrypt: key must be 32 bytes (AES-256), got {}",
            key.len()
        ));
    }
    if nonce.len() != 12 {
        return Err(format!(
            "crypto::aes_gcm_encrypt: nonce must be 12 bytes, got {}",
            nonce.len()
        ));
    }
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|_| "crypto::aes_gcm_encrypt: invalid key".to_string())?;
    let nonce = Nonce::from_slice(nonce);
    cipher
        .encrypt(
            nonce,
            Payload {
                msg: plaintext,
                aad,
            },
        )
        .map_err(|_| "crypto::aes_gcm_encrypt: encryption failed".to_string())
}

pub(crate) fn aes_gcm_decrypt_raw(
    key: &[u8],
    nonce: &[u8],
    ciphertext: &[u8],
    aad: &[u8],
) -> Result<Vec<u8>, String> {
    if key.len() != 32 {
        return Err(format!(
            "crypto::aes_gcm_decrypt: key must be 32 bytes (AES-256), got {}",
            key.len()
        ));
    }
    if nonce.len() != 12 {
        return Err(format!(
            "crypto::aes_gcm_decrypt: nonce must be 12 bytes, got {}",
            nonce.len()
        ));
    }
    if ciphertext.len() < 16 {
        return Err(format!(
            "crypto::aes_gcm_decrypt: ciphertext shorter than 16-byte auth tag ({} bytes)",
            ciphertext.len()
        ));
    }
    let cipher = Aes256Gcm::new_from_slice(key)
        .map_err(|_| "crypto::aes_gcm_decrypt: invalid key".to_string())?;
    let nonce = Nonce::from_slice(nonce);
    cipher
        .decrypt(
            nonce,
            Payload {
                msg: ciphertext,
                aad,
            },
        )
        .map_err(|_| "crypto::aes_gcm_decrypt: authentication failed".to_string())
}

/// Encrypts `plaintext` with AES-256-GCM using a 32-byte `key`, 12-byte `nonce`, and optional
/// associated data `aad`. Returns `ciphertext || 16-byte tag`.
#[native]
fn aes_gcm_encrypt<'gc>(
    ctx: Ctx<'gc>,
    key: Bytes<'gc>,
    nonce: Bytes<'gc>,
    plaintext: Bytes<'gc>,
    aad: Option<Bytes<'gc>>,
) -> Raisable<Bytes<'gc>> {
    let aad_slice = aad.as_ref().map(|b| b.as_slice()).unwrap_or(&[]);
    aes_gcm_encrypt_raw(
        key.as_slice(),
        nonce.as_slice(),
        plaintext.as_slice(),
        aad_slice,
    )
    .map(|v| ctx.new_bytes(v))
    .into()
}

/// Decrypts and authenticates `ciphertext` (`ciphertext || 16-byte tag`) with AES-256-GCM using
/// a 32-byte `key`, 12-byte `nonce`, and optional associated data `aad`. Raises on tag mismatch.
#[native]
fn aes_gcm_decrypt<'gc>(
    ctx: Ctx<'gc>,
    key: Bytes<'gc>,
    nonce: Bytes<'gc>,
    ciphertext: Bytes<'gc>,
    aad: Option<Bytes<'gc>>,
) -> Raisable<Bytes<'gc>> {
    let aad_slice = aad.as_ref().map(|b| b.as_slice()).unwrap_or(&[]);
    aes_gcm_decrypt_raw(
        key.as_slice(),
        nonce.as_slice(),
        ciphertext.as_slice(),
        aad_slice,
    )
    .map(|v| ctx.new_bytes(v))
    .into()
}

// ── RFC 8032 Ed25519 (pure Rust over GF(2^255 - 19) + SHA-512) ───────────────

mod ed25519_impl {
    use sha2::{Digest, Sha512};

    type Gf = [i64; 16];

    const GF0: Gf = [0; 16];
    const GF1: Gf = [1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0];
    const D: Gf = [
        0x78a3, 0x1359, 0x4dca, 0x75eb, 0xd8ab, 0x4141, 0x0a4d, 0x0070, 0xe898, 0x7779, 0x4079,
        0x8cc7, 0xfe73, 0x2b6f, 0x6cee, 0x5203,
    ];
    const D2: Gf = [
        0xf159, 0x26b2, 0x9b94, 0xebd6, 0xb156, 0x8283, 0x149a, 0x00e0, 0xd130, 0xeef3, 0x80f2,
        0x198e, 0xfce7, 0x56df, 0xd9dc, 0x2406,
    ];
    const BX: Gf = [
        0xd51a, 0x8f25, 0x2d60, 0xc956, 0xa7b2, 0x9525, 0xc760, 0x692c, 0xdc5c, 0xfdd6, 0xe231,
        0xc0a4, 0x53fe, 0xcd6e, 0x36d3, 0x2169,
    ];
    const BY: Gf = [
        0x6658, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
        0x6666, 0x6666, 0x6666, 0x6666, 0x6666,
    ];
    const SQRT_M1: Gf = [
        0xa0b0, 0x4a0e, 0x1b27, 0xc4ee, 0xe478, 0xad2f, 0x1806, 0x2f43, 0xd7a7, 0x3dfb, 0x0099,
        0x2b4d, 0xdf0b, 0x4fc1, 0x2480, 0x2b83,
    ];
    const L: [u8; 32] = [
        0xed, 0xd3, 0xf5, 0x5c, 0x1a, 0x63, 0x12, 0x58, 0xd6, 0x9c, 0xf7, 0xa2, 0xde, 0xf9, 0xde,
        0x14, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x00, 0x10,
    ];

    fn car25519(o: &mut Gf) {
        for i in 0..16 {
            o[i] += 1 << 16;
            let c = o[i] >> 16;
            o[(i + 1) * usize::from(i < 15)] += c - 1 + 37 * (c - 1) * i64::from(i == 15);
            o[i] -= c << 16;
        }
    }

    fn sel25519(p: &mut Gf, q: &mut Gf, b: i64) {
        let c = !(b - 1);
        for i in 0..16 {
            let t = c & (p[i] ^ q[i]);
            p[i] ^= t;
            q[i] ^= t;
        }
    }

    fn pack25519(n: &Gf) -> [u8; 32] {
        let mut t = *n;
        car25519(&mut t);
        car25519(&mut t);
        car25519(&mut t);
        let mut m = GF0;
        for _ in 0..2 {
            m[0] = t[0] - 0xffed;
            for i in 1..15 {
                m[i] = t[i] - 0xffff - ((m[i - 1] >> 16) & 1);
                m[i - 1] &= 0xffff;
            }
            m[15] = t[15] - 0x7fff - ((m[14] >> 16) & 1);
            let b = (m[15] >> 16) & 1;
            m[14] &= 0xffff;
            sel25519(&mut t, &mut m, 1 - b);
        }
        let mut out = [0u8; 32];
        for i in 0..16 {
            out[2 * i] = (t[i] & 0xff) as u8;
            out[2 * i + 1] = (t[i] >> 8) as u8;
        }
        out
    }

    fn neq25519(a: &Gf, b: &Gf) -> bool {
        let c = pack25519(a);
        let d = pack25519(b);
        let mut diff = 0u8;
        for i in 0..32 {
            diff |= c[i] ^ d[i];
        }
        diff != 0
    }

    fn par25519(a: &Gf) -> u8 {
        pack25519(a)[0] & 1
    }

    fn unpack25519(n: &[u8; 32]) -> Gf {
        let mut o = GF0;
        for i in 0..16 {
            o[i] = i64::from(n[2 * i]) + (i64::from(n[2 * i + 1]) << 8);
        }
        o[15] &= 0x7fff;
        o
    }

    fn add(a: &Gf, b: &Gf) -> Gf {
        let mut o = GF0;
        for i in 0..16 {
            o[i] = a[i] + b[i];
        }
        o
    }

    fn sub(a: &Gf, b: &Gf) -> Gf {
        let mut o = GF0;
        for i in 0..16 {
            o[i] = a[i] - b[i];
        }
        o
    }

    fn mul(a: &Gf, b: &Gf) -> Gf {
        let mut t = [0i64; 31];
        for i in 0..16 {
            for j in 0..16 {
                t[i + j] += a[i] * b[j];
            }
        }
        for i in 0..15 {
            t[i] += 38 * t[i + 16];
        }
        let mut o = GF0;
        o.copy_from_slice(&t[..16]);
        car25519(&mut o);
        car25519(&mut o);
        o
    }

    fn sq(a: &Gf) -> Gf {
        mul(a, a)
    }

    fn inv25519(i: &Gf) -> Gf {
        let mut c = *i;
        for a in (0..=253).rev() {
            c = sq(&c);
            if a != 2 && a != 4 {
                c = mul(&c, i);
            }
        }
        c
    }

    fn pow2523(i: &Gf) -> Gf {
        let mut c = *i;
        for a in (0..=250).rev() {
            c = sq(&c);
            if a != 1 {
                c = mul(&c, i);
            }
        }
        c
    }

    fn pt_add(p: &mut [Gf; 4], q: &[Gf; 4]) {
        let a = sub(&p[1], &p[0]);
        let t = sub(&q[1], &q[0]);
        let a = mul(&a, &t);
        let b = add(&p[0], &p[1]);
        let t = add(&q[0], &q[1]);
        let b = mul(&b, &t);
        let c = mul(&p[3], &q[3]);
        let c = mul(&c, &D2);
        let d = mul(&p[2], &q[2]);
        let d = add(&d, &d);
        let e = sub(&b, &a);
        let f = sub(&d, &c);
        let g = add(&d, &c);
        let h = add(&b, &a);
        p[0] = mul(&e, &f);
        p[1] = mul(&h, &g);
        p[2] = mul(&g, &f);
        p[3] = mul(&e, &h);
    }

    fn cswap(p: &mut [Gf; 4], q: &mut [Gf; 4], b: i64) {
        for i in 0..4 {
            sel25519(&mut p[i], &mut q[i], b);
        }
    }

    fn pack_point(p: &[Gf; 4]) -> [u8; 32] {
        let zi = inv25519(&p[2]);
        let tx = mul(&p[0], &zi);
        let ty = mul(&p[1], &zi);
        let mut out = pack25519(&ty);
        out[31] ^= par25519(&tx) << 7;
        out
    }

    fn scalarmult(q_in: &[Gf; 4], s: &[u8; 32]) -> [Gf; 4] {
        let mut p = [GF0, GF1, GF1, GF0];
        let mut q = *q_in;
        for i in (0..256).rev() {
            let b = i64::from((s[i >> 3] >> (i & 7)) & 1);
            cswap(&mut p, &mut q, b);
            pt_add(&mut q, &p);
            let p_copy = p;
            pt_add(&mut p, &p_copy);
            cswap(&mut p, &mut q, b);
        }
        p
    }

    fn scalarbase(s: &[u8; 32]) -> [Gf; 4] {
        let q = [BX, BY, GF1, mul(&BX, &BY)];
        scalarmult(&q, s)
    }

    fn unpackneg(p: &[u8; 32]) -> Option<[Gf; 4]> {
        let y = unpack25519(p);
        let z = GF1;
        let mut num = sq(&y);
        let mut den = mul(&num, &D);
        num = sub(&num, &z);
        den = add(&z, &den);
        let mut den2 = sq(&den);
        let mut den4 = sq(&den2);
        den4 = mul(&den4, &den2);
        den2 = mul(&den4, &den);
        den2 = mul(&den2, &num);
        let mut x = pow2523(&den2);
        x = mul(&x, &num);
        x = mul(&x, &den);
        x = mul(&x, &den);
        x = mul(&x, &den);
        let chk = mul(&sq(&x), &den);
        if neq25519(&chk, &num) {
            x = mul(&x, &SQRT_M1);
        }
        let chk = mul(&sq(&x), &den);
        if neq25519(&chk, &num) {
            return None;
        }
        if par25519(&x) == (p[31] >> 7) {
            x = sub(&GF0, &x);
        }
        let t = mul(&x, &y);
        Some([x, y, z, t])
    }

    fn mod_l(x: &mut [i64; 64]) -> [u8; 32] {
        for i in (32..64).rev() {
            let mut carry: i64 = 0;
            for j in (i - 32)..(i - 12) {
                x[j] += carry - 16 * x[i] * i64::from(L[j - (i - 32)]);
                carry = (x[j] + 128) >> 8;
                x[j] -= carry << 8;
            }
            x[i - 12] += carry;
            x[i] = 0;
        }
        let mut carry: i64 = 0;
        for j in 0..32 {
            x[j] += carry - (x[31] >> 4) * i64::from(L[j]);
            carry = x[j] >> 8;
            x[j] &= 255;
        }
        for j in 0..32 {
            x[j] -= carry * i64::from(L[j]);
        }
        let mut r = [0u8; 32];
        for i in 0..32 {
            x[i + 1] += x[i] >> 8;
            r[i] = (x[i] & 255) as u8;
        }
        r
    }

    fn reduce_64(h: &[u8; 64]) -> [u8; 32] {
        let mut x = [0i64; 64];
        for i in 0..64 {
            x[i] = i64::from(h[i]);
        }
        mod_l(&mut x)
    }

    fn sha512_parts(parts: &[&[u8]]) -> [u8; 64] {
        let mut hasher = Sha512::new();
        for p in parts {
            hasher.update(p);
        }
        let digest = hasher.finalize();
        let mut out = [0u8; 64];
        out.copy_from_slice(&digest);
        out
    }

    fn expand_seed(seed: &[u8; 32]) -> ([u8; 32], [u8; 32]) {
        let h = sha512_parts(&[seed]);
        let mut a = [0u8; 32];
        a.copy_from_slice(&h[..32]);
        a[0] &= 248;
        a[31] &= 127;
        a[31] |= 64;
        let mut prefix = [0u8; 32];
        prefix.copy_from_slice(&h[32..64]);
        (a, prefix)
    }

    pub(super) fn public_key(seed: &[u8; 32]) -> [u8; 32] {
        let (a, _) = expand_seed(seed);
        pack_point(&scalarbase(&a))
    }

    pub(super) fn sign(seed: &[u8; 32], msg: &[u8]) -> [u8; 64] {
        let (a, prefix) = expand_seed(seed);
        let pk = pack_point(&scalarbase(&a));
        let r_hash = sha512_parts(&[&prefix, msg]);
        let r = reduce_64(&r_hash);
        let r_enc = pack_point(&scalarbase(&r));
        let k_hash = sha512_parts(&[&r_enc, &pk, msg]);
        let k = reduce_64(&k_hash);

        let mut x = [0i64; 64];
        for i in 0..32 {
            x[i] = i64::from(r[i]);
        }
        for i in 0..32 {
            for j in 0..32 {
                x[i + j] += i64::from(k[i]) * i64::from(a[j]);
            }
        }
        let s = mod_l(&mut x);

        let mut sig = [0u8; 64];
        sig[..32].copy_from_slice(&r_enc);
        sig[32..64].copy_from_slice(&s);
        sig
    }

    fn scalar_less_than_l(s: &[u8; 32]) -> bool {
        for i in (0..32).rev() {
            if s[i] < L[i] {
                return true;
            }
            if s[i] > L[i] {
                return false;
            }
        }
        false
    }

    pub(super) fn verify(pk: &[u8; 32], msg: &[u8], sig: &[u8; 64]) -> bool {
        let mut r_enc = [0u8; 32];
        let mut s = [0u8; 32];
        r_enc.copy_from_slice(&sig[..32]);
        s.copy_from_slice(&sig[32..64]);
        // Reject non-canonical s >= L (RFC 8032 §5.1.7).
        if !scalar_less_than_l(&s) {
            return false;
        }
        let Some(neg_a) = unpackneg(pk) else {
            return false;
        };
        let k_hash = sha512_parts(&[&r_enc, pk, msg]);
        let k = reduce_64(&k_hash);
        let mut p = scalarmult(&neg_a, &k);
        let q = scalarbase(&s);
        pt_add(&mut p, &q);
        let check_r = pack_point(&p);
        let mut diff = 0u8;
        for i in 0..32 {
            diff |= check_r[i] ^ r_enc[i];
        }
        diff == 0
    }
}

pub(crate) fn ed25519_public_key_raw(seed: &[u8]) -> Result<[u8; 32], String> {
    let seed: &[u8; 32] = seed.try_into().map_err(|_| {
        format!(
            "crypto::ed25519_public_key: seed must be 32 bytes, got {}",
            seed.len()
        )
    })?;
    Ok(ed25519_impl::public_key(seed))
}

pub(crate) fn ed25519_sign_raw(seed: &[u8], message: &[u8]) -> Result<[u8; 64], String> {
    let seed: &[u8; 32] = seed.try_into().map_err(|_| {
        format!(
            "crypto::ed25519_sign: seed must be 32 bytes, got {}",
            seed.len()
        )
    })?;
    Ok(ed25519_impl::sign(seed, message))
}

pub(crate) fn ed25519_verify_raw(
    public_key: &[u8],
    message: &[u8],
    signature: &[u8],
) -> Result<bool, String> {
    let pk: &[u8; 32] = public_key.try_into().map_err(|_| {
        format!(
            "crypto::ed25519_verify: public_key must be 32 bytes, got {}",
            public_key.len()
        )
    })?;
    let sig: &[u8; 64] = signature.try_into().map_err(|_| {
        format!(
            "crypto::ed25519_verify: signature must be 64 bytes, got {}",
            signature.len()
        )
    })?;
    Ok(ed25519_impl::verify(pk, message, sig))
}

/// Derives the 32-byte RFC 8032 Ed25519 public key from a 32-byte secret `seed`.
#[native]
fn ed25519_public_key<'gc>(ctx: Ctx<'gc>, seed: Bytes<'gc>) -> Raisable<Bytes<'gc>> {
    ed25519_public_key_raw(seed.as_slice())
        .map(|pk| ctx.new_bytes(pk.to_vec()))
        .into()
}

/// Signs `message` with a 32-byte RFC 8032 Ed25519 secret `seed`, returning a 64-byte signature.
#[native]
fn ed25519_sign<'gc>(ctx: Ctx<'gc>, seed: Bytes<'gc>, message: Bytes<'gc>) -> Raisable<Bytes<'gc>> {
    ed25519_sign_raw(seed.as_slice(), message.as_slice())
        .map(|sig| ctx.new_bytes(sig.to_vec()))
        .into()
}

/// Verifies a 64-byte RFC 8032 Ed25519 `signature` over `message` against a 32-byte `public_key`.
/// Raises if `public_key` is not 32 bytes or `signature` is not 64 bytes.
#[native]
fn ed25519_verify<'gc>(
    public_key: Bytes<'gc>,
    message: Bytes<'gc>,
    signature: Bytes<'gc>,
) -> Raisable<bool> {
    ed25519_verify_raw(
        public_key.as_slice(),
        message.as_slice(),
        signature.as_slice(),
    )
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn pbkdf2_sha256_matches_rfc_test_vectors() {
        let dk1 = pbkdf2_sha256_raw(b"password", b"salt", 1, 32).unwrap();
        assert_eq!(
            to_hex(&dk1),
            "120fb6cffcf8b32c43e7225256c4f837a86548c92ccc35480805987cb70be17b"
        );
        let dk2 = pbkdf2_sha256_raw(b"password", b"salt", 2, 32).unwrap();
        assert_eq!(
            to_hex(&dk2),
            "ae4d0c95af6b46d32d0adff928f06dd02a303f8ef3c251dfd6e2d85a95474c43"
        );
        assert!(pbkdf2_sha256_raw(b"p", b"s", 0, 32).is_err());
        assert!(pbkdf2_sha256_raw(b"p", b"s", 1, 0).is_err());
    }

    #[test]
    fn aes_256_gcm_round_trip_and_tamper_rejection() {
        let key = [0x42u8; 32];
        let nonce = [0x24u8; 12];
        let aad = b"memex-vault-v1";
        let pt = b"secret payload bytes";
        let ct = aes_gcm_encrypt_raw(&key, &nonce, pt, aad).unwrap();
        assert_eq!(ct.len(), pt.len() + 16);
        let dec = aes_gcm_decrypt_raw(&key, &nonce, &ct, aad).unwrap();
        assert_eq!(dec, pt);

        assert!(aes_gcm_decrypt_raw(&key, &nonce, &ct, b"wrong-aad").is_err());
        let mut bad = ct.clone();
        bad[0] ^= 0x01;
        assert!(aes_gcm_decrypt_raw(&key, &nonce, &bad, aad).is_err());
        assert!(aes_gcm_encrypt_raw(&[0u8; 16], &nonce, pt, aad).is_err());
        assert!(aes_gcm_encrypt_raw(&key, &[0u8; 8], pt, aad).is_err());
    }

    #[test]
    fn ed25519_matches_rfc8032_test_vectors() {
        let seed1 =
            decode_hex_bytes("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
                .unwrap();
        let pk1 = ed25519_public_key_raw(&seed1).unwrap();
        assert_eq!(
            to_hex(&pk1),
            "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
        );
        let sig1 = ed25519_sign_raw(&seed1, b"").unwrap();
        assert_eq!(
            to_hex(&sig1),
            "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155\
             5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
        );
        assert!(ed25519_verify_raw(&pk1, b"", &sig1).unwrap());
        assert!(!ed25519_verify_raw(&pk1, b"x", &sig1).unwrap());

        let seed2 =
            decode_hex_bytes("4ccd089b28ff96da9db6c346ec114e0f5b8a319f35aba624da8cf6ed4fb8a6fb")
                .unwrap();
        let pk2 = ed25519_public_key_raw(&seed2).unwrap();
        assert_eq!(
            to_hex(&pk2),
            "3d4017c3e843895a92b70aa74d1b7ebc9c982ccf2ec4968cc0cd55f12af4660c"
        );
        let sig2 = ed25519_sign_raw(&seed2, &[0x72]).unwrap();
        assert_eq!(
            to_hex(&sig2),
            "92a009a9f0d4cab8720e820b5f642540a2b27b5416503f8fb3762223ebdb69da\
             085ac1e43e15996e458f3613d0f11d8c387b2eaeb4302aeeb00d291612bb0c00"
        );
        assert!(ed25519_verify_raw(&pk2, &[0x72], &sig2).unwrap());

        assert!(ed25519_public_key_raw(&[0u8; 16]).is_err());
        assert!(ed25519_verify_raw(&pk1, b"", &[0u8; 32]).is_err());
    }
}
