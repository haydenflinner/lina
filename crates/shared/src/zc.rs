//! Typed zero-copy storage primitives, external schemas, and safe borrowed views.
//!
//! Zero external dependencies and zero `unsafe`.
//!
//! # Architecture: Storage vs. Views vs. Formats
//!
//! 1. **Storage ([`ByteRegion`], [`BackingKind`], [`AlignedBuf`])**:
//!    Owns, borrows (`&'static [u8]`), shares (`Arc<[u8]>`), or maps read-only
//!    bytes without forcing every input into a new container format.
//! 2. **Access mode ([`AccessMode`], [`AccessStats`])**:
//!    Explicitly distinguishes direct borrowing (`Borrowed`), on-demand decoding
//!    (`Decoded`), and explicit copying/reconstruction (`Copied`).
//! 3. **External schemas ([`Schema`], [`FieldSpec`], [`FieldType`])**:
//!    Defined separately from struct declarations (no `@archive` or derives on
//!    user types). A single unchanged type can be encoded and read in multiple
//!    wire layouts chosen at the use site ([`Layout`]).
//! 4. **Public interchange layouts vs. private compiler image layouts**:
//!    - [`Layout::CapnpRel`]: unpacked Cap'n Proto-style 64-bit word-offset
//!      relative pointers (8-byte aligned, relocatable, forward-compatible
//!      `data_words` / `ptr_words` evolution).
//!    - [`Layout::ArrowCol`]: Arrow-style columnar SoA buffers (LSB-first
//!      validity bitmaps, monotonic `u64` offsets, contiguous typed arrays).
//!    - Internal compiler image layouts (e.g. `stdlib_image.rs` inside the
//!      existing `LINAEAV1` envelope) reuse the raw checked primitives
//!      ([`check_range`], [`read_u64_le`], [`check_monotonic_offsets`], etc.)
//!      without imposing a new outer container or tying public interchange
//!      formats to compiler build fingerprints.
//! 5. **External format extension point ([`FormatReader`])**:
//!    Allows external readers (Arrow IPC, FlatBuffers, Cap'n Proto, SBE, rkyv,
//!    etc.) to expose borrowed views over any [`ByteRegion`] without converting
//!    inputs into a Lina-private container.

use std::fmt;
use std::ops::Range;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::codec::hash_bytes_128;

/// Optional self-describing framing magic for standalone `.lzc` buffers and
/// shared snapshot slots. External formats and private compiler images (such
/// as `LINAEAV1`) do NOT need this envelope.
pub const ZC_MAGIC: &[u8; 8] = b"LINAZC01";
pub const ZC_FORMAT_VERSION: u8 = 1;
pub const ZC_HEADER_LEN: usize = 64;
pub const ZC_ALIGN: usize = 8;

/// Header flag: bytes `[56..64]` hold `hash_bytes_128(&buf[64..total_len])[0]`.
pub const ZC_FLAG_CHECKSUM: u8 = 1 << 0;

/// Cap'n Proto-style unpacked 64-bit relative pointer tags (low 2 bits).
pub const PTR_TAG_NULL: u64 = 0b00;
pub const PTR_TAG_STRUCT: u64 = 0b01;
pub const PTR_TAG_LIST: u64 = 0b10;
pub const PTR_TAG_RESERVED: u64 = 0b11;

/// Distinct error categories for zero-copy validation and access.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZcErrorKind {
    Truncated,
    TrailingBytes,
    BadMagic,
    UnsupportedVersion,
    BadLayout,
    BadAlignment,
    OffsetOutOfBounds,
    OffsetOverflow,
    InvalidPointerTag,
    CycleOrOverlap,
    SchemaMismatch,
    InvalidUtf8,
    InvalidBool,
    InvalidFloat,
    InvalidBitmap,
    InvalidOffsets,
    ChecksumMismatch,
    TypeMismatch,
    FieldNotFound,
    RowOutOfBounds,
    NullValue,
    NotImmutable,
    WriterLocked,
    NoFreeSlot,
    StaleSnapshot,
    Io,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ZcError {
    pub kind: ZcErrorKind,
    pub message: String,
}

impl ZcError {
    pub fn new(kind: ZcErrorKind, message: impl Into<String>) -> Self {
        Self {
            kind,
            message: message.into(),
        }
    }
}

impl fmt::Display for ZcError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "zc({:?}): {}", self.kind, self.message)
    }
}

impl std::error::Error for ZcError {}

pub type ZcResult<T> = Result<T, ZcError>;

/// Where a backing byte buffer lives.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackingKind {
    Owned,
    Static,
    Shared,
    Mapped,
}

impl BackingKind {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Owned => "owned",
            Self::Static => "static",
            Self::Shared => "shared",
            Self::Mapped => "mapped",
        }
    }
}

/// How an operation accessed underlying data.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AccessMode {
    /// Direct borrow or scalar read from backing bytes (zero payload copy, zero heap alloc).
    Borrowed,
    /// On-demand decode of a single item from backing bytes.
    Decoded,
    /// Explicit copy or full record materialization into owned storage.
    Copied,
}

impl AccessMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Borrowed => "borrowed",
            Self::Decoded => "decoded",
            Self::Copied => "copied",
        }
    }
}

/// Lightweight telemetry so tests and callers can prove zero-copy reads.
#[derive(Debug, Default)]
pub struct AccessStats {
    pub borrowed_reads: AtomicU64,
    pub decoded_reads: AtomicU64,
    pub copied_bytes: AtomicU64,
    pub validation_checks: AtomicU64,
    pub materialized_rows: AtomicU64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AccessSnapshot {
    pub borrowed_reads: u64,
    pub decoded_reads: u64,
    pub copied_bytes: u64,
    pub validation_checks: u64,
    pub materialized_rows: u64,
}

impl AccessStats {
    pub fn snapshot(&self) -> AccessSnapshot {
        AccessSnapshot {
            borrowed_reads: self.borrowed_reads.load(Ordering::Relaxed),
            decoded_reads: self.decoded_reads.load(Ordering::Relaxed),
            copied_bytes: self.copied_bytes.load(Ordering::Relaxed),
            validation_checks: self.validation_checks.load(Ordering::Relaxed),
            materialized_rows: self.materialized_rows.load(Ordering::Relaxed),
        }
    }

    pub fn delta_since(&self, before: AccessSnapshot) -> AccessSnapshot {
        let now = self.snapshot();
        AccessSnapshot {
            borrowed_reads: now.borrowed_reads.saturating_sub(before.borrowed_reads),
            decoded_reads: now.decoded_reads.saturating_sub(before.decoded_reads),
            copied_bytes: now.copied_bytes.saturating_sub(before.copied_bytes),
            validation_checks: now
                .validation_checks
                .saturating_sub(before.validation_checks),
            materialized_rows: now
                .materialized_rows
                .saturating_sub(before.materialized_rows),
        }
    }

    pub fn record_borrow(&self) {
        self.borrowed_reads.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_decode(&self) {
        self.decoded_reads.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_copy(&self, bytes: usize) {
        self.copied_bytes.fetch_add(bytes as u64, Ordering::Relaxed);
    }

    pub fn record_validation(&self) {
        self.validation_checks.fetch_add(1, Ordering::Relaxed);
    }

    pub fn record_materialize_row(&self) {
        self.materialized_rows.fetch_add(1, Ordering::Relaxed);
    }
}

/// Abstract owner of read-only backing bytes. Implementors keep the underlying
/// allocation, static section, or read-only OS mapping alive for as long as
/// any view holds `Arc<dyn ByteRegion>`.
pub trait ByteRegion: Send + Sync {
    fn as_bytes(&self) -> &[u8];
    fn kind(&self) -> BackingKind;
    /// Whether the backing bytes are guaranteed immutable while this region is
    /// alive. Validated zero-copy views refuse mutable shared regions.
    fn is_immutable(&self) -> bool {
        true
    }
}

impl ByteRegion for &'static [u8] {
    fn as_bytes(&self) -> &[u8] {
        self
    }
    fn kind(&self) -> BackingKind {
        BackingKind::Static
    }
}

impl ByteRegion for Box<[u8]> {
    fn as_bytes(&self) -> &[u8] {
        self
    }
    fn kind(&self) -> BackingKind {
        BackingKind::Owned
    }
}

impl ByteRegion for Arc<[u8]> {
    fn as_bytes(&self) -> &[u8] {
        self
    }
    fn kind(&self) -> BackingKind {
        BackingKind::Shared
    }
}

/// Safe 8-byte-aligned owned byte buffer backed by `Vec<u64>` (zero `unsafe`).
/// Guarantees `(self.as_bytes().as_ptr() as usize) % 8 == 0` on all targets.
#[derive(Debug, Clone)]
pub struct AlignedBuf {
    words: Vec<u64>,
    byte_len: usize,
}

impl AlignedBuf {
    pub fn new() -> Self {
        Self {
            words: Vec::new(),
            byte_len: 0,
        }
    }

    pub fn with_capacity(bytes: usize) -> Self {
        Self {
            words: Vec::with_capacity(bytes.div_ceil(8)),
            byte_len: 0,
        }
    }

    pub fn from_bytes(bytes: &[u8]) -> Self {
        let mut buf = Self::with_capacity(bytes.len());
        buf.extend_from_slice(bytes);
        buf
    }

    pub fn len(&self) -> usize {
        self.byte_len
    }

    pub fn is_empty(&self) -> bool {
        self.byte_len == 0
    }

    pub fn push_word(&mut self, w: u64) {
        debug_assert_eq!(self.byte_len % 8, 0, "AlignedBuf must be word-aligned");
        self.words.push(w);
        self.byte_len += 8;
    }

    pub fn reserve_words(&mut self, count: usize) -> usize {
        debug_assert_eq!(self.byte_len % 8, 0, "AlignedBuf must be word-aligned");
        let off = self.byte_len;
        self.words.resize(self.words.len() + count, 0);
        self.byte_len += count * 8;
        off
    }

    pub fn write_word_at(&mut self, byte_off: usize, word: u64) {
        debug_assert_eq!(byte_off % 8, 0);
        self.words[byte_off / 8] = word;
    }

    pub fn write_u32_at(&mut self, byte_off: usize, val: u32) {
        let wi = byte_off / 8;
        let shift = (byte_off % 8) * 8;
        let mask = !(0xffff_ffffu64 << shift);
        self.words[wi] = (self.words[wi] & mask) | ((val as u64) << shift);
    }

    pub fn write_u8_at(&mut self, byte_off: usize, val: u8) {
        let wi = byte_off / 8;
        let shift = (byte_off % 8) * 8;
        let mask = !(0xffu64 << shift);
        self.words[wi] = (self.words[wi] & mask) | ((val as u64) << shift);
    }

    pub fn align_to_8(&mut self) {
        let rem = self.byte_len % 8;
        if rem != 0 {
            self.byte_len += 8 - rem;
        }
    }

    pub fn extend_from_slice(&mut self, src: &[u8]) {
        if src.is_empty() {
            return;
        }
        let end = self.byte_len + src.len();
        let need_words = end.div_ceil(8);
        if self.words.len() < need_words {
            self.words.resize(need_words, 0);
        }
        let mut i = 0;
        // Fast word-aligned tail/bulk copy without unsafe.
        while i < src.len() {
            let pos = self.byte_len + i;
            if pos % 8 == 0 && i + 8 <= src.len() {
                let chunk: [u8; 8] = src[i..i + 8].try_into().expect("8 bytes");
                self.words[pos / 8] = u64::from_le_bytes(chunk);
                i += 8;
            } else {
                self.write_u8_at(pos, src[i]);
                i += 1;
            }
        }
        self.byte_len = end;
    }

    pub fn to_bytes_vec(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.byte_len);
        let full_words = self.byte_len / 8;
        for &w in &self.words[..full_words] {
            out.extend_from_slice(&w.to_le_bytes());
        }
        let rem = self.byte_len % 8;
        if rem != 0 {
            let tail = self.words[full_words].to_le_bytes();
            out.extend_from_slice(&tail[..rem]);
        }
        out
    }

    pub fn as_le_words(&self) -> &[u64] {
        &self.words
    }
}

impl Default for AlignedBuf {
    fn default() -> Self {
        Self::new()
    }
}

/// Safe `ByteRegion` implementation for `Vec<u8>` (zero copy).
impl ByteRegion for Vec<u8> {
    fn as_bytes(&self) -> &[u8] {
        self.as_slice()
    }
    fn kind(&self) -> BackingKind {
        BackingKind::Owned
    }
}

// --- Checked offset, range, alignment, and primitive readers (ZERO unsafe) ---

#[inline]
pub fn align_up(value: usize, align: usize) -> ZcResult<usize> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    value
        .checked_add(mask)
        .map(|v| v & !mask)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "align_up overflow"))
}

#[inline]
pub fn ensure_aligned_offset(offset: usize, align: usize, what: &str) -> ZcResult<()> {
    if offset % align != 0 {
        return Err(ZcError::new(
            ZcErrorKind::BadAlignment,
            format!("{what}: offset {offset} is not {align}-byte aligned"),
        ));
    }
    Ok(())
}

#[inline]
pub fn ensure_aligned_ptr(bytes: &[u8], align: usize, what: &str) -> ZcResult<()> {
    let addr = bytes.as_ptr() as usize;
    if addr % align != 0 {
        return Err(ZcError::new(
            ZcErrorKind::BadAlignment,
            format!("{what}: base address {addr:#x} is not {align}-byte aligned"),
        ));
    }
    Ok(())
}

#[inline]
pub fn check_range<'a>(bytes: &'a [u8], offset: usize, len: usize, what: &str) -> ZcResult<&'a [u8]> {
    let end = offset.checked_add(len).ok_or_else(|| {
        ZcError::new(
            ZcErrorKind::OffsetOverflow,
            format!("{what}: offset {offset} + len {len} overflows usize"),
        )
    })?;
    if end > bytes.len() {
        return Err(ZcError::new(
            ZcErrorKind::OffsetOutOfBounds,
            format!("{what}: range [{offset}..{end}) exceeds buffer len {}", bytes.len()),
        ));
    }
    Ok(&bytes[offset..end])
}

#[inline]
pub fn read_u8(bytes: &[u8], offset: usize, what: &str) -> ZcResult<u8> {
    Ok(check_range(bytes, offset, 1, what)?[0])
}

#[inline]
pub fn read_u16_le(bytes: &[u8], offset: usize, what: &str) -> ZcResult<u16> {
    let s = check_range(bytes, offset, 2, what)?;
    Ok(u16::from_le_bytes(s.try_into().expect("2 bytes")))
}

#[inline]
pub fn read_u32_le(bytes: &[u8], offset: usize, what: &str) -> ZcResult<u32> {
    let s = check_range(bytes, offset, 4, what)?;
    Ok(u32::from_le_bytes(s.try_into().expect("4 bytes")))
}

#[inline]
pub fn read_i32_le(bytes: &[u8], offset: usize, what: &str) -> ZcResult<i32> {
    let s = check_range(bytes, offset, 4, what)?;
    Ok(i32::from_le_bytes(s.try_into().expect("4 bytes")))
}

#[inline]
pub fn read_u64_le(bytes: &[u8], offset: usize, what: &str) -> ZcResult<u64> {
    let s = check_range(bytes, offset, 8, what)?;
    Ok(u64::from_le_bytes(s.try_into().expect("8 bytes")))
}

#[inline]
pub fn read_i64_le(bytes: &[u8], offset: usize, what: &str) -> ZcResult<i64> {
    let s = check_range(bytes, offset, 8, what)?;
    Ok(i64::from_le_bytes(s.try_into().expect("8 bytes")))
}

#[inline]
pub fn read_f64_le(bytes: &[u8], offset: usize, what: &str) -> ZcResult<f64> {
    let s = check_range(bytes, offset, 8, what)?;
    Ok(f64::from_le_bytes(s.try_into().expect("8 bytes")))
}

#[inline]
pub fn check_bitmap_trailing_zero(bitmap: &[u8], bit_count: usize, what: &str) -> ZcResult<()> {
    let need_bytes = bit_count.div_ceil(8);
    if bitmap.len() < need_bytes {
        return Err(ZcError::new(
            ZcErrorKind::Truncated,
            format!("{what}: bitmap len {} < required {need_bytes}", bitmap.len()),
        ));
    }
    let rem = bit_count % 8;
    if rem != 0 {
        let last = bitmap[need_bytes - 1];
        let used_mask = (1u8 << rem) - 1;
        if (last & !used_mask) != 0 {
            return Err(ZcError::new(
                ZcErrorKind::InvalidBitmap,
                format!("{what}: non-zero unused padding bits in bitmap tail byte {last:#x}"),
            ));
        }
    }
    for (i, &b) in bitmap[need_bytes..].iter().enumerate() {
        if b != 0 {
            return Err(ZcError::new(
                ZcErrorKind::InvalidBitmap,
                format!("{what}: non-zero padding byte at bitmap[{}] = {b:#x}", need_bytes + i),
            ));
        }
    }
    Ok(())
}

#[inline]
pub fn bitmap_get(bitmap: &[u8], index: usize) -> bool {
    let byte = bitmap[index / 8];
    ((byte >> (index % 8)) & 1) != 0
}

#[inline]
pub fn bitmap_set(bitmap: &mut [u8], index: usize, value: bool) {
    let byte = &mut bitmap[index / 8];
    let mask = 1u8 << (index % 8);
    if value {
        *byte |= mask;
    } else {
        *byte &= !mask;
    }
}

/// Validates a contiguous Arrow-style `u64[count + 1]` offset table:
/// - `offsets[0] == 0`
/// - monotonically non-decreasing
/// - `offsets[count] == data_len`
pub fn check_monotonic_offsets(
    bytes: &[u8],
    offsets_off: usize,
    count: usize,
    data_len: usize,
    what: &str,
) -> ZcResult<()> {
    ensure_aligned_offset(offsets_off, 8, what)?;
    let n = count.checked_add(1).ok_or_else(|| {
        ZcError::new(ZcErrorKind::OffsetOverflow, format!("{what}: count + 1 overflow"))
    })?;
    let total_bytes = n.checked_mul(8).ok_or_else(|| {
        ZcError::new(ZcErrorKind::OffsetOverflow, format!("{what}: offset array size overflow"))
    })?;
    let _ = check_range(bytes, offsets_off, total_bytes, what)?;
    let mut prev = read_u64_le(bytes, offsets_off, what)?;
    if prev != 0 {
        return Err(ZcError::new(
            ZcErrorKind::InvalidOffsets,
            format!("{what}: offsets[0] must be 0, got {prev}"),
        ));
    }
    for i in 1..=count {
        let cur = read_u64_le(bytes, offsets_off + i * 8, what)?;
        if cur < prev {
            return Err(ZcError::new(
                ZcErrorKind::InvalidOffsets,
                format!("{what}: offsets[{i}] ({cur}) < offsets[{}] ({prev})", i - 1),
            ));
        }
        prev = cur;
    }
    if prev != data_len as u64 {
        return Err(ZcError::new(
            ZcErrorKind::InvalidOffsets,
            format!("{what}: offsets[{count}] ({prev}) != data_len ({data_len})"),
        ));
    }
    Ok(())
}

/// Helper: check non-overlap across a list of byte ranges.
pub fn check_non_overlapping(mut ranges: Vec<(Range<usize>, &'static str)>) -> ZcResult<()> {
    ranges.sort_by_key(|(r, _)| (r.start, r.end));
    for w in ranges.windows(2) {
        let (a, an) = &w[0];
        let (b, bn) = &w[1];
        if a.end > b.start {
            return Err(ZcError::new(
                ZcErrorKind::CycleOrOverlap,
                format!("overlapping regions: {an} [{}, {}) and {bn} [{}, {})", a.start, a.end, b.start, b.end),
            ));
        }
    }
    Ok(())
}

// --- External Schema & Layout selection (zero annotations on user structs) ---

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FieldType {
    Bool = 1,
    Int = 2,
    Float = 3,
    Str = 4,
    Bytes = 5,
}

impl FieldType {
    pub fn from_tag(tag: u8) -> ZcResult<Self> {
        match tag {
            1 => Ok(Self::Bool),
            2 => Ok(Self::Int),
            3 => Ok(Self::Float),
            4 => Ok(Self::Str),
            5 => Ok(Self::Bytes),
            _ => Err(ZcError::new(
                ZcErrorKind::SchemaMismatch,
                format!("invalid FieldType tag {tag}"),
            )),
        }
    }

    pub fn from_name(s: &str) -> ZcResult<Self> {
        match s {
            "bool" | "Bool" => Ok(Self::Bool),
            "int" | "Int" | "i64" => Ok(Self::Int),
            "float" | "Float" | "f64" => Ok(Self::Float),
            "str" | "Str" | "string" | "utf8" => Ok(Self::Str),
            "bytes" | "Bytes" | "blob" => Ok(Self::Bytes),
            other => Err(ZcError::new(
                ZcErrorKind::TypeMismatch,
                format!("unknown zero-copy field type `{other}`"),
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bool => "bool",
            Self::Int => "int",
            Self::Float => "float",
            Self::Str => "str",
            Self::Bytes => "bytes",
        }
    }

    #[inline]
    pub fn is_varlen(self) -> bool {
        matches!(self, Self::Str | Self::Bytes)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FieldSpec {
    pub name: String,
    pub ty: FieldType,
    pub nullable: bool,
}

impl FieldSpec {
    pub fn new(name: impl Into<String>, ty: FieldType, nullable: bool) -> Self {
        Self {
            name: name.into(),
            ty,
            nullable,
        }
    }
}

/// External schema descriptor, decoupled from struct definitions.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schema {
    pub name: String,
    pub version: u32,
    pub fields: Vec<FieldSpec>,
}

impl Schema {
    pub fn new(name: impl Into<String>, version: u32, fields: Vec<FieldSpec>) -> ZcResult<Self> {
        let name = name.into();
        let mut seen = std::collections::HashSet::new();
        for f in &fields {
            if f.name.is_empty() {
                return Err(ZcError::new(
                    ZcErrorKind::SchemaMismatch,
                    "schema field name cannot be empty",
                ));
            }
            if !seen.insert(f.name.as_str()) {
                return Err(ZcError::new(
                    ZcErrorKind::SchemaMismatch,
                    format!("duplicate schema field `{}`", f.name),
                ));
            }
        }
        Ok(Self {
            name,
            version,
            fields,
        })
    }

    pub fn field_index(&self, name: &str) -> Option<usize> {
        self.fields.iter().position(|f| f.name == name)
    }

    /// Deterministic 128-bit structural hash (name + fields + types + nullability).
    /// `version` is checked separately to allow controlled schema evolution.
    pub fn hash(&self) -> [u64; 2] {
        let mut buf = Vec::new();
        buf.extend_from_slice(&(self.name.len() as u32).to_le_bytes());
        buf.extend_from_slice(self.name.as_bytes());
        buf.extend_from_slice(&(self.fields.len() as u32).to_le_bytes());
        for f in &self.fields {
            buf.extend_from_slice(&(f.name.len() as u32).to_le_bytes());
            buf.extend_from_slice(f.name.as_bytes());
            buf.push(f.ty as u8);
            buf.push(u8::from(f.nullable));
        }
        hash_bytes_128(&buf)
    }
}

/// Wire representation chosen separately at the use site.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum Layout {
    /// Unpacked Cap'n Proto-style 64-bit word-offset relative pointers.
    CapnpRel = 1,
    /// Arrow-style columnar SoA buffers (validity bitmap + offsets + contiguous values).
    ArrowCol = 2,
}

impl Layout {
    pub fn from_tag(tag: u8) -> ZcResult<Self> {
        match tag {
            1 => Ok(Self::CapnpRel),
            2 => Ok(Self::ArrowCol),
            other => Err(ZcError::new(
                ZcErrorKind::BadLayout,
                format!("unknown zero-copy layout tag {other}"),
            )),
        }
    }

    pub fn from_name(s: &str) -> ZcResult<Self> {
        match s {
            "capnp" | "capnp_rel" | "CapnpRel" => Ok(Self::CapnpRel),
            "arrow" | "arrow_col" | "ArrowCol" => Ok(Self::ArrowCol),
            other => Err(ZcError::new(
                ZcErrorKind::BadLayout,
                format!("unknown zero-copy layout `{other}` (expected capnp_rel or arrow_col)"),
            )),
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::CapnpRel => "capnp_rel",
            Self::ArrowCol => "arrow_col",
        }
    }
}

/// Validation policy when opening a view.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OpenOptions {
    /// Reject buffers whose base pointer address is not 8-byte aligned.
    pub require_base_align: bool,
    /// Verify the 64-bit payload integrity hash when `ZC_FLAG_CHECKSUM` is set.
    pub verify_checksum: bool,
    /// Reject non-finite IEEE-754 `NaN` floats during validation.
    pub reject_nan: bool,
    /// Allow `CapnpRel` forward/backward compatible evolution (matching field prefix).
    pub allow_schema_evolution: bool,
    /// Optional allowed schema version range `(min_inclusive, max_inclusive)`.
    pub version_range: Option<(u32, u32)>,
}

impl Default for OpenOptions {
    fn default() -> Self {
        Self {
            require_base_align: false,
            verify_checksum: true,
            reject_nan: false,
            allow_schema_evolution: false,
            version_range: None,
        }
    }
}

impl OpenOptions {
    pub fn strict() -> Self {
        Self {
            require_base_align: true,
            verify_checksum: true,
            reject_nan: true,
            allow_schema_evolution: false,
            version_range: None,
        }
    }
}

/// A single typed cell value used during encoding and explicit materialization.
#[derive(Debug, Clone, PartialEq)]
pub enum CellValue {
    Null,
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Bytes(Vec<u8>),
}

impl CellValue {
    pub fn matches_field(&self, field: &FieldSpec) -> bool {
        match self {
            Self::Null => field.nullable,
            Self::Bool(_) => field.ty == FieldType::Bool,
            Self::Int(_) => field.ty == FieldType::Int,
            Self::Float(_) => field.ty == FieldType::Float,
            Self::Str(_) => field.ty == FieldType::Str,
            Self::Bytes(_) => field.ty == FieldType::Bytes,
        }
    }
}

/// Validated framing header parsed from a `LINAZC01` buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FrameHeader {
    pub format_version: u8,
    pub layout: Layout,
    pub flags: u8,
    pub min_align: u8,
    pub schema_version: u32,
    pub schema_hash: [u64; 2],
    pub row_count: usize,
    pub root_offset: usize,
    pub total_len: usize,
    pub integrity64: u64,
}

pub fn parse_frame_header(bytes: &[u8]) -> ZcResult<FrameHeader> {
    if bytes.len() < ZC_HEADER_LEN {
        return Err(ZcError::new(
            ZcErrorKind::Truncated,
            format!("buffer len {} < header len {ZC_HEADER_LEN}", bytes.len()),
        ));
    }
    if &bytes[0..8] != ZC_MAGIC {
        return Err(ZcError::new(
            ZcErrorKind::BadMagic,
            "invalid zero-copy header magic (expected LINAZC01)",
        ));
    }
    let format_version = bytes[8];
    if format_version != ZC_FORMAT_VERSION {
        return Err(ZcError::new(
            ZcErrorKind::UnsupportedVersion,
            format!("unsupported format version {format_version} (expected {ZC_FORMAT_VERSION})"),
        ));
    }
    let layout = Layout::from_tag(bytes[9])?;
    let flags = bytes[10];
    let min_align = bytes[11];
    if min_align < ZC_ALIGN as u8 || !min_align.is_power_of_two() {
        return Err(ZcError::new(
            ZcErrorKind::BadAlignment,
            format!("invalid min_align {min_align}"),
        ));
    }
    let schema_version = read_u32_le(bytes, 12, "header.schema_version")?;
    let h0 = read_u64_le(bytes, 16, "header.schema_hash[0]")?;
    let h1 = read_u64_le(bytes, 24, "header.schema_hash[1]")?;
    let row_count_u64 = read_u64_le(bytes, 32, "header.row_count")?;
    let root_off_u64 = read_u64_le(bytes, 40, "header.root_offset")?;
    let total_len_u64 = read_u64_le(bytes, 48, "header.total_len")?;
    let integrity64 = read_u64_le(bytes, 56, "header.integrity64")?;

    let row_count = usize::try_from(row_count_u64)
        .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "row_count exceeds usize"))?;
    let root_offset = usize::try_from(root_off_u64)
        .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "root_offset exceeds usize"))?;
    let total_len = usize::try_from(total_len_u64)
        .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "total_len exceeds usize"))?;

    if total_len < bytes.len() {
        return Err(ZcError::new(
            ZcErrorKind::TrailingBytes,
            format!("trailing bytes: header total_len {total_len} < buffer len {}", bytes.len()),
        ));
    }
    if total_len > bytes.len() {
        return Err(ZcError::new(
            ZcErrorKind::Truncated,
            format!("truncated buffer: header total_len {total_len} > buffer len {}", bytes.len()),
        ));
    }
    ensure_aligned_offset(root_offset, min_align as usize, "header.root_offset")?;
    if root_offset < ZC_HEADER_LEN || root_offset > total_len {
        return Err(ZcError::new(
            ZcErrorKind::OffsetOutOfBounds,
            format!("header.root_offset {root_offset} outside [{ZC_HEADER_LEN}..={total_len}]"),
        ));
    }
    Ok(FrameHeader {
        format_version,
        layout,
        flags,
        min_align,
        schema_version,
        schema_hash: [h0, h1],
        row_count,
        root_offset,
        total_len,
        integrity64,
    })
}

fn write_frame_header(
    out: &mut [u8],
    layout: Layout,
    flags: u8,
    schema: &Schema,
    row_count: usize,
    root_offset: usize,
    include_checksum: bool,
) {
    let total_len = out.len();
    let schema_hash = schema.hash();
    let integrity64 = if include_checksum {
        hash_bytes_128(&out[ZC_HEADER_LEN..total_len])[0]
    } else {
        0
    };
    out[0..8].copy_from_slice(ZC_MAGIC);
    out[8] = ZC_FORMAT_VERSION;
    out[9] = layout as u8;
    out[10] = if include_checksum {
        flags | ZC_FLAG_CHECKSUM
    } else {
        flags & !ZC_FLAG_CHECKSUM
    };
    out[11] = ZC_ALIGN as u8;
    out[12..16].copy_from_slice(&schema.version.to_le_bytes());
    out[16..24].copy_from_slice(&schema_hash[0].to_le_bytes());
    out[24..32].copy_from_slice(&schema_hash[1].to_le_bytes());
    out[32..40].copy_from_slice(&(row_count as u64).to_le_bytes());
    out[40..48].copy_from_slice(&(root_offset as u64).to_le_bytes());
    out[48..56].copy_from_slice(&(total_len as u64).to_le_bytes());
    out[56..64].copy_from_slice(&integrity64.to_le_bytes());
}

// --- CapnpRel: unpacked Cap'n Proto-style 64-bit word-offset relative pointers ---

#[inline]
pub fn encode_struct_ptr(offset_words: i32, data_words: u16, ptr_words: u16) -> ZcResult<u64> {
    let min = -(1i32 << 29);
    let max = (1i32 << 29) - 1;
    if offset_words < min || offset_words > max {
        return Err(ZcError::new(
            ZcErrorKind::OffsetOverflow,
            format!("capnp struct pointer offset {offset_words} words out of i30 range"),
        ));
    }
    let lo = (((offset_words as u32) << 2) | (PTR_TAG_STRUCT as u32)) as u64;
    let hi = (data_words as u64) | ((ptr_words as u64) << 16);
    Ok(lo | (hi << 32))
}

#[inline]
pub fn encode_list_ptr(offset_words: i32, byte_len: u32) -> ZcResult<u64> {
    let min = -(1i32 << 29);
    let max = (1i32 << 29) - 1;
    if offset_words < min || offset_words > max {
        return Err(ZcError::new(
            ZcErrorKind::OffsetOverflow,
            format!("capnp list pointer offset {offset_words} words out of i30 range"),
        ));
    }
    let lo = (((offset_words as u32) << 2) | (PTR_TAG_LIST as u32)) as u64;
    Ok(lo | ((byte_len as u64) << 32))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RelPtr {
    Null,
    Struct {
        target: usize,
        data_words: u16,
        ptr_words: u16,
    },
    List {
        target: usize,
        byte_len: usize,
    },
}

#[inline]
pub fn decode_rel_ptr(bytes: &[u8], ptr_pos: usize, what: &str) -> ZcResult<RelPtr> {
    ensure_aligned_offset(ptr_pos, 8, what)?;
    let word = read_u64_le(bytes, ptr_pos, what)?;
    let tag = word & 0b11;
    match tag {
        PTR_TAG_NULL => {
            if word != 0 {
                return Err(ZcError::new(
                    ZcErrorKind::InvalidPointerTag,
                    format!("{what}: non-zero null pointer word {word:#x}"),
                ));
            }
            Ok(RelPtr::Null)
        }
        PTR_TAG_STRUCT | PTR_TAG_LIST => {
            let lo = (word & 0xffff_ffff) as i32;
            let offset_words = (lo >> 2) as i64;
            let base = ptr_pos.checked_add(8).ok_or_else(|| {
                ZcError::new(ZcErrorKind::OffsetOverflow, format!("{what}: ptr base overflow"))
            })?;
            let rel_bytes = offset_words.checked_mul(8).ok_or_else(|| {
                ZcError::new(ZcErrorKind::OffsetOverflow, format!("{what}: rel offset overflow"))
            })?;
            let target_i128 = (base as i128) + (rel_bytes as i128);
            if target_i128 < 0 || target_i128 > bytes.len() as i128 {
                return Err(ZcError::new(
                    ZcErrorKind::OffsetOutOfBounds,
                    format!("{what}: pointer target {target_i128} outside buffer len {}", bytes.len()),
                ));
            }
            let target = target_i128 as usize;
            ensure_aligned_offset(target, 8, what)?;
            let hi = (word >> 32) as u32;
            if tag == PTR_TAG_STRUCT {
                let data_words = (hi & 0xffff) as u16;
                let ptr_words = (hi >> 16) as u16;
                let total_bytes = ((data_words as usize) + (ptr_words as usize))
                    .checked_mul(8)
                    .ok_or_else(|| {
                        ZcError::new(ZcErrorKind::OffsetOverflow, format!("{what}: struct size overflow"))
                    })?;
                let _ = check_range(bytes, target, total_bytes, what)?;
                Ok(RelPtr::Struct {
                    target,
                    data_words,
                    ptr_words,
                })
            } else {
                let byte_len = hi as usize;
                let _ = check_range(bytes, target, byte_len, what)?;
                Ok(RelPtr::List { target, byte_len })
            }
        }
        _ => Err(ZcError::new(
            ZcErrorKind::InvalidPointerTag,
            format!("{what}: reserved pointer tag 0b11 in word {word:#x}"),
        )),
    }
}

/// Precomputed word layout of a `CapnpRel` struct derived from an external [`Schema`].
#[derive(Debug, Clone)]
struct CapnpFieldLayout {
    ty: FieldType,
    nullable: bool,
    /// For fixed fields: word index in data section. For varlen: word index in pointer section.
    slot: usize,
}

#[derive(Debug, Clone)]
struct CapnpLayout {
    null_words: usize,
    data_words: usize,
    ptr_words: usize,
    fields: Vec<CapnpFieldLayout>,
}

impl CapnpLayout {
    fn from_schema(schema: &Schema) -> Self {
        // Reserve leading null bitmap words unconditionally so appending either
        // nullable or non-nullable fields never shifts existing field slots!
        let null_words = schema.fields.len().div_ceil(64);
        let mut data_slot = null_words;
        let mut ptr_slot = 0usize;
        let mut fields = Vec::with_capacity(schema.fields.len());
        for f in &schema.fields {
            if f.ty.is_varlen() {
                fields.push(CapnpFieldLayout {
                    ty: f.ty,
                    nullable: f.nullable,
                    slot: ptr_slot,
                });
                ptr_slot += 1;
            } else {
                fields.push(CapnpFieldLayout {
                    ty: f.ty,
                    nullable: f.nullable,
                    slot: data_slot,
                });
                data_slot += 1;
            }
        }
        Self {
            null_words,
            data_words: data_slot,
            ptr_words: ptr_slot,
            fields,
        }
    }

    fn row_bytes(&self) -> usize {
        (self.data_words + self.ptr_words) * 8
    }
}

/// Precomputed byte metadata of an `ArrowCol` column inside a validated buffer.
#[derive(Debug, Clone, Copy)]
struct ArrowColMeta {
    ty: FieldType,
    nullable: bool,
    validity_off: usize,
    offsets_off: usize,
    data_off: usize,
    data_len: usize,
}

/// Encode `rows` into a validated `LINAZC01` byte buffer using the requested
/// use-site [`Layout`]. Returns an ordinary `Vec<u8>` (aligned to 8 bytes via
/// [`write_encoded_into`] for direct shared-memory single-writer use!).
pub fn encode_table(
    schema: &Schema,
    layout: Layout,
    rows: &[Vec<CellValue>],
    include_checksum: bool,
) -> ZcResult<Vec<u8>> {
    match layout {
        Layout::CapnpRel => encode_capnp_rel(schema, rows, include_checksum),
        Layout::ArrowCol => encode_arrow_col(schema, rows, include_checksum),
    }
}

/// Validate row shapes against schema before encoding.
fn check_rows(schema: &Schema, rows: &[Vec<CellValue>]) -> ZcResult<()> {
    for (r, row) in rows.iter().enumerate() {
        if row.len() != schema.fields.len() {
            return Err(ZcError::new(
                ZcErrorKind::SchemaMismatch,
                format!(
                    "row {r}: expected {} fields for schema `{}`, got {}",
                    schema.fields.len(),
                    schema.name,
                    row.len()
                ),
            ));
        }
        for (c, (val, spec)) in row.iter().zip(&schema.fields).enumerate() {
            if !val.matches_field(spec) {
                return Err(ZcError::new(
                    ZcErrorKind::TypeMismatch,
                    format!(
                        "row {r} field {c} (`{}`): value {:?} does not match {:?} (nullable={})",
                        spec.name, val, spec.ty, spec.nullable
                    ),
                ));
            }
        }
    }
    Ok(())
}

fn push_padded_8(buf: &mut Vec<u8>, bytes: &[u8]) {
    buf.extend_from_slice(bytes);
    let rem = buf.len() % 8;
    if rem != 0 {
        buf.resize(buf.len() + (8 - rem), 0);
    }
}

/// Encode `rows` using unpacked Cap'n Proto-style 64-bit word-offset relative pointers.
///
/// Layout:
/// - `[0..64]` `LINAZC01` frame header (`root_offset = 64`)
/// - `[64..72]` root list pointer -> row directory (`row_count * 8` bytes)
/// - `[72..80]` meta word: `data_words: u16 | ptr_words: u16 | num_fields: u16 | null_words: u16`
/// - `[80..]` row directory (`row_count` 64-bit relative struct pointers)
/// - row struct bodies (each `data_words * 8 + ptr_words * 8`, 8-byte aligned)
/// - varlen payloads (each padded to 8 bytes, referenced strictly forward by row ptr slots)
fn encode_capnp_rel(
    schema: &Schema,
    rows: &[Vec<CellValue>],
    include_checksum: bool,
) -> ZcResult<Vec<u8>> {
    check_rows(schema, rows)?;
    let cl = CapnpLayout::from_schema(schema);
    if cl.data_words > u16::MAX as usize
        || cl.ptr_words > u16::MAX as usize
        || schema.fields.len() > u16::MAX as usize
        || cl.null_words > u16::MAX as usize
    {
        return Err(ZcError::new(
            ZcErrorKind::OffsetOverflow,
            "capnp schema exceeds u16 word/field limits",
        ));
    }

    let root_off = ZC_HEADER_LEN;
    let dir_off = root_off + 16;
    let dir_bytes = rows
        .len()
        .checked_mul(8)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "row dir overflow"))?;
    let bodies_off = dir_off
        .checked_add(dir_bytes)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "bodies offset overflow"))?;
    let row_bytes = cl.row_bytes();
    let bodies_bytes = rows
        .len()
        .checked_mul(row_bytes)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "row bodies overflow"))?;
    let payload_off = bodies_off
        .checked_add(bodies_bytes)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "payload offset overflow"))?;

    let mut out = vec![0u8; payload_off];

    // Root pointer at offset 64 -> row directory at offset 80 (offset_words = 1).
    let root_rel = ((dir_off - (root_off + 8)) / 8) as i32;
    let root_ptr = encode_list_ptr(root_rel, dir_bytes.try_into().map_err(|_| {
        ZcError::new(ZcErrorKind::OffsetOverflow, "row directory exceeds u32 bytes")
    })?)?;
    out[root_off..root_off + 8].copy_from_slice(&root_ptr.to_le_bytes());

    // Meta word at offset 72.
    let meta_word = (cl.data_words as u64)
        | ((cl.ptr_words as u64) << 16)
        | ((schema.fields.len() as u64) << 32)
        | ((cl.null_words as u64) << 48);
    out[root_off + 8..root_off + 16].copy_from_slice(&meta_word.to_le_bytes());

    for (r, row) in rows.iter().enumerate() {
        let dir_ptr_pos = dir_off + r * 8;
        let body_pos = bodies_off + r * row_bytes;
        let rel_words = ((body_pos as i64 - (dir_ptr_pos as i64 + 8)) / 8) as i32;
        let row_ptr = encode_struct_ptr(rel_words, cl.data_words as u16, cl.ptr_words as u16)?;
        out[dir_ptr_pos..dir_ptr_pos + 8].copy_from_slice(&row_ptr.to_le_bytes());

        for (c, (val, fl)) in row.iter().zip(&cl.fields).enumerate() {
            if matches!(val, CellValue::Null) {
                if fl.nullable {
                    bitmap_set(&mut out[body_pos..body_pos + cl.null_words * 8], c, true);
                }
                continue;
            }
            match (fl.ty, val) {
                (FieldType::Bool, CellValue::Bool(b)) => {
                    let pos = body_pos + fl.slot * 8;
                    out[pos] = u8::from(*b);
                }
                (FieldType::Int, CellValue::Int(i)) => {
                    let pos = body_pos + fl.slot * 8;
                    out[pos..pos + 8].copy_from_slice(&i.to_le_bytes());
                }
                (FieldType::Float, CellValue::Float(f)) => {
                    let pos = body_pos + fl.slot * 8;
                    out[pos..pos + 8].copy_from_slice(&f.to_le_bytes());
                }
                (FieldType::Str, CellValue::Str(s)) => {
                    let ptr_pos = body_pos + (cl.data_words + fl.slot) * 8;
                    let target = out.len();
                    let rel = ((target as i64 - (ptr_pos as i64 + 8)) / 8) as i32;
                    let len_u32 = u32::try_from(s.len()).map_err(|_| {
                        ZcError::new(ZcErrorKind::OffsetOverflow, "string exceeds u32 bytes")
                    })?;
                    let ptr = encode_list_ptr(rel, len_u32)?;
                    out[ptr_pos..ptr_pos + 8].copy_from_slice(&ptr.to_le_bytes());
                    push_padded_8(&mut out, s.as_bytes());
                }
                (FieldType::Bytes, CellValue::Bytes(b)) => {
                    let ptr_pos = body_pos + (cl.data_words + fl.slot) * 8;
                    let target = out.len();
                    let rel = ((target as i64 - (ptr_pos as i64 + 8)) / 8) as i32;
                    let len_u32 = u32::try_from(b.len()).map_err(|_| {
                        ZcError::new(ZcErrorKind::OffsetOverflow, "bytes exceed u32 bytes")
                    })?;
                    let ptr = encode_list_ptr(rel, len_u32)?;
                    out[ptr_pos..ptr_pos + 8].copy_from_slice(&ptr.to_le_bytes());
                    push_padded_8(&mut out, b);
                }
                _ => unreachable!("checked by check_rows"),
            }
        }
    }

    write_frame_header(&mut out, Layout::CapnpRel, 0, schema, rows.len(), root_off, include_checksum);
    Ok(out)
}

/// Encode `rows` using Arrow-style columnar SoA buffers.
///
/// Layout:
/// - `[0..64]` `LINAZC01` frame header (`root_offset = 64`)
/// - `[64..]` column directory (`num_cols * 40` bytes, padded to 8 bytes)
/// - per-column 8-byte-aligned buffers: optional validity bitmap, optional `u64[row_count+1]`
///   monotonic offset buffer, and contiguous value/byte data buffer.
fn encode_arrow_col(
    schema: &Schema,
    rows: &[Vec<CellValue>],
    include_checksum: bool,
) -> ZcResult<Vec<u8>> {
    check_rows(schema, rows)?;
    let num_cols = schema.fields.len();
    let dir_off = ZC_HEADER_LEN;
    let dir_entry_len = 40usize;
    let dir_len = num_cols
        .checked_mul(dir_entry_len)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "arrow col dir overflow"))?;
    let mut out = vec![0u8; dir_off + dir_len];
    let row_count = rows.len();

    for (c, spec) in schema.fields.iter().enumerate() {
        let mut null_count = 0u32;
        let validity_off = if spec.nullable {
            let off = out.len();
            let vbytes = row_count.div_ceil(8);
            let padded = align_up(vbytes, 8)?;
            out.resize(off + padded, 0);
            for (r, row) in rows.iter().enumerate() {
                let is_valid = !matches!(row[c], CellValue::Null);
                if is_valid {
                    bitmap_set(&mut out[off..off + vbytes], r, true);
                } else {
                    null_count += 1;
                }
            }
            off
        } else {
            0
        };

        let (offsets_off, data_off, data_len) = match spec.ty {
            FieldType::Bool => {
                let off = out.len();
                let bbytes = row_count.div_ceil(8);
                let padded = align_up(bbytes, 8)?;
                out.resize(off + padded, 0);
                for (r, row) in rows.iter().enumerate() {
                    if let CellValue::Bool(true) = row[c] {
                        bitmap_set(&mut out[off..off + bbytes], r, true);
                    }
                }
                (0, off, bbytes)
            }
            FieldType::Int => {
                let off = out.len();
                let bytes = row_count.checked_mul(8).ok_or_else(|| {
                    ZcError::new(ZcErrorKind::OffsetOverflow, "arrow int col overflow")
                })?;
                out.resize(off + bytes, 0);
                for (r, row) in rows.iter().enumerate() {
                    if let CellValue::Int(i) = row[c] {
                        out[off + r * 8..off + r * 8 + 8].copy_from_slice(&i.to_le_bytes());
                    }
                }
                (0, off, bytes)
            }
            FieldType::Float => {
                let off = out.len();
                let bytes = row_count.checked_mul(8).ok_or_else(|| {
                    ZcError::new(ZcErrorKind::OffsetOverflow, "arrow float col overflow")
                })?;
                out.resize(off + bytes, 0);
                for (r, row) in rows.iter().enumerate() {
                    if let CellValue::Float(f) = row[c] {
                        out[off + r * 8..off + r * 8 + 8].copy_from_slice(&f.to_le_bytes());
                    }
                }
                (0, off, bytes)
            }
            FieldType::Str | FieldType::Bytes => {
                let o_off = out.len();
                let o_bytes = (row_count + 1).checked_mul(8).ok_or_else(|| {
                    ZcError::new(ZcErrorKind::OffsetOverflow, "arrow offsets overflow")
                })?;
                out.resize(o_off + o_bytes, 0);
                let d_off = out.len();
                let mut cur = 0u64;
                out[o_off..o_off + 8].copy_from_slice(&cur.to_le_bytes());
                for (r, row) in rows.iter().enumerate() {
                    match &row[c] {
                        CellValue::Str(s) => {
                            out.extend_from_slice(s.as_bytes());
                            cur += s.len() as u64;
                        }
                        CellValue::Bytes(b) => {
                            out.extend_from_slice(b);
                            cur += b.len() as u64;
                        }
                        CellValue::Null => {}
                        _ => unreachable!("checked by check_rows"),
                    }
                    let slot = o_off + (r + 1) * 8;
                    out[slot..slot + 8].copy_from_slice(&cur.to_le_bytes());
                }
                let d_len = cur as usize;
                let rem = out.len() % 8;
                if rem != 0 {
                    out.resize(out.len() + (8 - rem), 0);
                }
                (o_off, d_off, d_len)
            }
        };

        let entry_off = dir_off + c * dir_entry_len;
        out[entry_off] = spec.ty as u8;
        out[entry_off + 1] = u8::from(spec.nullable);
        out[entry_off + 2..entry_off + 4].copy_from_slice(&0u16.to_le_bytes());
        out[entry_off + 4..entry_off + 8].copy_from_slice(&null_count.to_le_bytes());
        out[entry_off + 8..entry_off + 16].copy_from_slice(&(validity_off as u64).to_le_bytes());
        out[entry_off + 16..entry_off + 24].copy_from_slice(&(offsets_off as u64).to_le_bytes());
        out[entry_off + 24..entry_off + 32].copy_from_slice(&(data_off as u64).to_le_bytes());
        out[entry_off + 32..entry_off + 40].copy_from_slice(&(data_len as u64).to_le_bytes());
    }

    write_frame_header(&mut out, Layout::ArrowCol, 0, schema, row_count, dir_off, include_checksum);
    Ok(out)
}

// --- Validated zero-copy borrowed TableView ---

#[derive(Debug, Clone)]
enum ViewLayoutMeta {
    Capnp {
        dir_off: usize,
        writer_data_words: u16,
        writer_ptr_words: u16,
        writer_fields: usize,
        writer_null_words: usize,
        reader_layout: CapnpLayout,
    },
    Arrow {
        cols: Vec<ArrowColMeta>,
    },
}

/// Validated metadata for a zero-copy view (holds NO row/payload copies).
#[derive(Debug, Clone)]
pub struct ValidatedPlan {
    header: FrameHeader,
    schema: Schema,
    meta: ViewLayoutMeta,
}

impl ValidatedPlan {
    pub fn header(&self) -> FrameHeader {
        self.header
    }

    pub fn layout(&self) -> Layout {
        self.header.layout
    }

    pub fn schema(&self) -> &Schema {
        &self.schema
    }

    pub fn row_count(&self) -> usize {
        self.header.row_count
    }

    pub fn schema_version(&self) -> u32 {
        self.header.schema_version
    }

    pub fn schema_hash(&self) -> [u64; 2] {
        self.header.schema_hash
    }
}

/// Validate a `LINAZC01` buffer against an external [`Schema`], optional
/// expected [`Layout`], and [`OpenOptions`]. Returns lightweight metadata ONLY
/// — zero payload copies and zero row reconstruction!
pub fn validate_table(
    bytes: &[u8],
    schema: &Schema,
    expected_layout: Option<Layout>,
    opts: OpenOptions,
    stats: Option<&AccessStats>,
) -> ZcResult<ValidatedPlan> {
    if let Some(s) = stats {
        s.record_validation();
    }
    if opts.require_base_align {
        ensure_aligned_ptr(bytes, ZC_ALIGN, "table base")?;
    }
    let header = parse_frame_header(bytes)?;
    if let Some(want) = expected_layout
        && header.layout != want
    {
        return Err(ZcError::new(
            ZcErrorKind::BadLayout,
            format!(
                "layout mismatch: buffer is {}, caller requested {}",
                header.layout.as_str(),
                want.as_str()
            ),
        ));
    }
    if let Some((min_v, max_v)) = opts.version_range {
        if header.schema_version < min_v || header.schema_version > max_v {
            return Err(ZcError::new(
                ZcErrorKind::UnsupportedVersion,
                format!(
                    "schema version {} outside allowed range [{min_v}..={max_v}]",
                    header.schema_version
                ),
            ));
        }
    } else if !opts.allow_schema_evolution && header.schema_version != schema.version {
        return Err(ZcError::new(
            ZcErrorKind::UnsupportedVersion,
            format!(
                "schema version mismatch: buffer v{} != expected v{}",
                header.schema_version, schema.version
            ),
        ));
    }
    if !opts.allow_schema_evolution {
        let want_hash = schema.hash();
        if header.schema_hash != want_hash {
            return Err(ZcError::new(
                ZcErrorKind::SchemaMismatch,
                format!(
                    "schema hash mismatch for `{}` (v{})",
                    schema.name, schema.version
                ),
            ));
        }
    } else if header.layout != Layout::CapnpRel {
        return Err(ZcError::new(
            ZcErrorKind::SchemaMismatch,
            "schema evolution mode is only supported for capnp_rel layout",
        ));
    }
    if opts.verify_checksum && (header.flags & ZC_FLAG_CHECKSUM) != 0 {
        let got = hash_bytes_128(&bytes[ZC_HEADER_LEN..header.total_len])[0];
        if got != header.integrity64 {
            return Err(ZcError::new(
                ZcErrorKind::ChecksumMismatch,
                format!("payload checksum mismatch: got {got:#x}, header {:#x}", header.integrity64),
            ));
        }
    }

    let meta = match header.layout {
        Layout::CapnpRel => validate_capnp_rel(bytes, &header, schema, opts)?,
        Layout::ArrowCol => validate_arrow_col(bytes, &header, schema, opts)?,
    };
    Ok(ValidatedPlan {
        header,
        schema: schema.clone(),
        meta,
    })
}

fn validate_capnp_rel(
    bytes: &[u8],
    header: &FrameHeader,
    schema: &Schema,
    opts: OpenOptions,
) -> ZcResult<ViewLayoutMeta> {
    let root_off = header.root_offset;
    let _ = check_range(bytes, root_off, 16, "capnp root")?;
    let meta_word = read_u64_le(bytes, root_off + 8, "capnp meta")?;
    let writer_data_words = (meta_word & 0xffff) as u16;
    let writer_ptr_words = ((meta_word >> 16) & 0xffff) as u16;
    let writer_fields = ((meta_word >> 32) & 0xffff) as usize;
    let writer_null_words = ((meta_word >> 48) & 0xffff) as usize;

    let reader_layout = CapnpLayout::from_schema(schema);
    if !opts.allow_schema_evolution {
        if writer_data_words as usize != reader_layout.data_words
            || writer_ptr_words as usize != reader_layout.ptr_words
            || writer_fields != schema.fields.len()
            || writer_null_words != reader_layout.null_words
        {
            return Err(ZcError::new(
                ZcErrorKind::SchemaMismatch,
                "capnp meta word does not match schema layout",
            ));
        }
    }

    let (dir_off, dir_len) = match decode_rel_ptr(bytes, root_off, "capnp root_ptr")? {
        RelPtr::List { target, byte_len } => (target, byte_len),
        other => {
            return Err(ZcError::new(
                ZcErrorKind::InvalidPointerTag,
                format!("capnp root_ptr must be a list pointer, got {other:?}"),
            ));
        }
    };
    let expected_dir_bytes = header
        .row_count
        .checked_mul(8)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "row dir len overflow"))?;
    if dir_len != expected_dir_bytes {
        return Err(ZcError::new(
            ZcErrorKind::SchemaMismatch,
            format!("capnp dir len {dir_len} != row_count*8 ({expected_dir_bytes})"),
        ));
    }
    if dir_off <= root_off {
        return Err(ZcError::new(
            ZcErrorKind::CycleOrOverlap,
            "capnp dir pointer must point forward",
        ));
    }

    let mut ranges: Vec<(Range<usize>, &'static str)> = Vec::with_capacity(header.row_count + 2);
    ranges.push((0..ZC_HEADER_LEN, "header"));
    ranges.push((root_off..root_off + 16, "capnp.root"));
    ranges.push((dir_off..dir_off + dir_len, "capnp.dir"));

    let check_fields = if opts.allow_schema_evolution {
        schema.fields.len().min(writer_fields)
    } else {
        schema.fields.len()
    };

    for r in 0..header.row_count {
        let dir_ptr_pos = dir_off + r * 8;
        let RelPtr::Struct {
            target: body_pos,
            data_words,
            ptr_words,
        } = decode_rel_ptr(bytes, dir_ptr_pos, "capnp row_ptr")?
        else {
            return Err(ZcError::new(
                ZcErrorKind::InvalidPointerTag,
                format!("row {r}: expected struct pointer"),
            ));
        };
        if body_pos < dir_off + dir_len {
            return Err(ZcError::new(
                ZcErrorKind::CycleOrOverlap,
                format!("row {r}: body points backward into header/dir"),
            ));
        }
        if data_words != writer_data_words || ptr_words != writer_ptr_words {
            return Err(ZcError::new(
                ZcErrorKind::SchemaMismatch,
                format!("row {r}: struct words ({data_words},{ptr_words}) != meta ({writer_data_words},{writer_ptr_words})"),
            ));
        }
        let body_bytes = ((data_words as usize) + (ptr_words as usize)) * 8;
        ranges.push((body_pos..body_pos + body_bytes, "capnp.row"));

        // Validate null bitmap padding bits when present.
        let null_bytes = writer_null_words * 8;
        if writer_null_words > 0 {
            if null_bytes > (data_words as usize) * 8 {
                return Err(ZcError::new(
                    ZcErrorKind::SchemaMismatch,
                    format!("row {r}: null_words exceeds data_words"),
                ));
            }
            check_bitmap_trailing_zero(
                &bytes[body_pos..body_pos + null_bytes],
                writer_fields,
                "capnp.null_bitmap",
            )?;
        }

        for c in 0..check_fields {
            let fl = &reader_layout.fields[c];
            let is_null = writer_null_words > 0
                && bitmap_get(&bytes[body_pos..body_pos + null_bytes], c);
            if is_null {
                if !fl.nullable {
                    return Err(ZcError::new(
                        ZcErrorKind::NullValue,
                        format!("row {r} col {c}: null bit set on non-nullable field"),
                    ));
                }
                continue;
            }
            match fl.ty {
                FieldType::Bool => {
                    if fl.slot >= data_words as usize {
                        continue;
                    }
                    let b = read_u8(bytes, body_pos + fl.slot * 8, "capnp.bool")?;
                    if b > 1 {
                        return Err(ZcError::new(
                            ZcErrorKind::InvalidBool,
                            format!("row {r} col {c}: invalid bool byte {b}"),
                        ));
                    }
                }
                FieldType::Int => {}
                FieldType::Float => {
                    if fl.slot >= data_words as usize {
                        continue;
                    }
                    if opts.reject_nan {
                        let f = read_f64_le(bytes, body_pos + fl.slot * 8, "capnp.float")?;
                        if f.is_nan() {
                            return Err(ZcError::new(
                                ZcErrorKind::InvalidFloat,
                                format!("row {r} col {c}: NaN float rejected"),
                            ));
                        }
                    }
                }
                FieldType::Str | FieldType::Bytes => {
                    if fl.slot >= ptr_words as usize {
                        continue;
                    }
                    let ptr_pos = body_pos + (data_words as usize + fl.slot) * 8;
                    match decode_rel_ptr(bytes, ptr_pos, "capnp.varlen_ptr")? {
                        RelPtr::Null => {
                            if !fl.nullable {
                                return Err(ZcError::new(
                                    ZcErrorKind::NullValue,
                                    format!("row {r} col {c}: null varlen pointer on non-nullable field"),
                                ));
                            }
                        }
                        RelPtr::List { target, byte_len } => {
                            if target <= ptr_pos {
                                return Err(ZcError::new(
                                    ZcErrorKind::CycleOrOverlap,
                                    format!("row {r} col {c}: varlen pointer must point forward"),
                                ));
                            }
                            if fl.ty == FieldType::Str {
                                let slice = check_range(bytes, target, byte_len, "capnp.str")?;
                                if std::str::from_utf8(slice).is_err() {
                                    return Err(ZcError::new(
                                        ZcErrorKind::InvalidUtf8,
                                        format!("row {r} col {c}: invalid UTF-8 payload"),
                                    ));
                                }
                            }
                            let padded = align_up(byte_len, 8)?;
                            if target + padded > bytes.len() {
                                return Err(ZcError::new(
                                    ZcErrorKind::Truncated,
                                    format!("row {r} col {c}: missing 8-byte alignment padding"),
                                ));
                            }
                            if padded > 0 {
                                ranges.push((target..target + padded, "capnp.varlen"));
                            }
                        }
                        RelPtr::Struct { .. } => {
                            return Err(ZcError::new(
                                ZcErrorKind::InvalidPointerTag,
                                format!("row {r} col {c}: expected list pointer for varlen field"),
                            ));
                        }
                    }
                }
            }
        }
    }

    check_non_overlapping(ranges)?;

    Ok(ViewLayoutMeta::Capnp {
        dir_off,
        writer_data_words,
        writer_ptr_words,
        writer_fields,
        writer_null_words,
        reader_layout,
    })
}

fn validate_arrow_col(
    bytes: &[u8],
    header: &FrameHeader,
    schema: &Schema,
    opts: OpenOptions,
) -> ZcResult<ViewLayoutMeta> {
    let dir_off = header.root_offset;
    let dir_entry_len = 40usize;
    let dir_len = schema
        .fields
        .len()
        .checked_mul(dir_entry_len)
        .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "arrow dir overflow"))?;
    let _ = check_range(bytes, dir_off, dir_len, "arrow col dir")?;
    let row_count = header.row_count;

    let mut ranges: Vec<(Range<usize>, &'static str)> = Vec::with_capacity(schema.fields.len() * 3 + 2);
    ranges.push((0..ZC_HEADER_LEN, "header"));
    ranges.push((dir_off..dir_off + dir_len, "arrow.dir"));

    let mut cols = Vec::with_capacity(schema.fields.len());
    for (c, spec) in schema.fields.iter().enumerate() {
        let eo = dir_off + c * dir_entry_len;
        let ty = FieldType::from_tag(read_u8(bytes, eo, "arrow.col.ty")?)?;
        let nullable = match read_u8(bytes, eo + 1, "arrow.col.nullable")? {
            0 => false,
            1 => true,
            b => {
                return Err(ZcError::new(
                    ZcErrorKind::InvalidBool,
                    format!("col {c}: invalid nullable flag {b}"),
                ));
            }
        };
        if ty != spec.ty || nullable != spec.nullable {
            return Err(ZcError::new(
                ZcErrorKind::SchemaMismatch,
                format!(
                    "col {c} (`{}`): buffer ({:?}, nullable={nullable}) != schema ({:?}, nullable={})",
                    spec.name, ty, spec.ty, spec.nullable
                ),
            ));
        }
        let null_count = read_u32_le(bytes, eo + 4, "arrow.col.null_count")?;
        let validity_off = usize::try_from(read_u64_le(bytes, eo + 8, "arrow.col.validity_off")?)
            .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "validity_off overflow"))?;
        let offsets_off = usize::try_from(read_u64_le(bytes, eo + 16, "arrow.col.offsets_off")?)
            .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "offsets_off overflow"))?;
        let data_off = usize::try_from(read_u64_le(bytes, eo + 24, "arrow.col.data_off")?)
            .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "data_off overflow"))?;
        let data_len = usize::try_from(read_u64_le(bytes, eo + 32, "arrow.col.data_len")?)
            .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "data_len overflow"))?;

        if nullable {
            ensure_aligned_offset(validity_off, 8, "arrow.validity_off")?;
            let vbytes = row_count.div_ceil(8);
            let vpadded = align_up(vbytes, 8)?;
            let vslice = check_range(bytes, validity_off, vpadded, "arrow.validity")?;
            check_bitmap_trailing_zero(vslice, row_count, "arrow.validity")?;
            let mut valid_count = 0usize;
            for r in 0..row_count {
                if bitmap_get(vslice, r) {
                    valid_count += 1;
                }
            }
            let expected_nulls = row_count - valid_count;
            if null_count as usize != expected_nulls {
                return Err(ZcError::new(
                    ZcErrorKind::InvalidBitmap,
                    format!("col {c}: null_count {null_count} != bitmap null count {expected_nulls}"),
                ));
            }
            if vpadded > 0 {
                ranges.push((validity_off..validity_off + vpadded, "arrow.validity"));
            }
        } else if validity_off != 0 || null_count != 0 {
            return Err(ZcError::new(
                ZcErrorKind::SchemaMismatch,
                format!("col {c}: non-nullable column has validity buffer or null_count"),
            ));
        }

        ensure_aligned_offset(data_off, 8, "arrow.data_off")?;
        let data_padded = align_up(data_len, 8)?;
        let data_slice = check_range(bytes, data_off, data_padded, "arrow.data")?;
        if data_padded > 0 {
            ranges.push((data_off..data_off + data_padded, "arrow.data"));
        }

        match ty {
            FieldType::Bool => {
                if offsets_off != 0 {
                    return Err(ZcError::new(ZcErrorKind::SchemaMismatch, "bool col has offsets"));
                }
                let need = row_count.div_ceil(8);
                if data_len != need {
                    return Err(ZcError::new(
                        ZcErrorKind::SchemaMismatch,
                        format!("bool col {c}: data_len {data_len} != {need}"),
                    ));
                }
                check_bitmap_trailing_zero(&data_slice[..data_len], row_count, "arrow.bool")?;
            }
            FieldType::Int => {
                if offsets_off != 0 {
                    return Err(ZcError::new(ZcErrorKind::SchemaMismatch, "int col has offsets"));
                }
                let need = row_count.checked_mul(8).ok_or_else(|| {
                    ZcError::new(ZcErrorKind::OffsetOverflow, "int col size overflow")
                })?;
                if data_len != need {
                    return Err(ZcError::new(
                        ZcErrorKind::SchemaMismatch,
                        format!("int col {c}: data_len {data_len} != {need}"),
                    ));
                }
            }
            FieldType::Float => {
                if offsets_off != 0 {
                    return Err(ZcError::new(ZcErrorKind::SchemaMismatch, "float col has offsets"));
                }
                let need = row_count.checked_mul(8).ok_or_else(|| {
                    ZcError::new(ZcErrorKind::OffsetOverflow, "float col size overflow")
                })?;
                if data_len != need {
                    return Err(ZcError::new(
                        ZcErrorKind::SchemaMismatch,
                        format!("float col {c}: data_len {data_len} != {need}"),
                    ));
                }
                if opts.reject_nan {
                    for r in 0..row_count {
                        let valid = !nullable || bitmap_get(&bytes[validity_off..], r);
                        if valid {
                            let f = read_f64_le(bytes, data_off + r * 8, "arrow.float")?;
                            if f.is_nan() {
                                return Err(ZcError::new(
                                    ZcErrorKind::InvalidFloat,
                                    format!("col {c} row {r}: NaN float rejected"),
                                ));
                            }
                        }
                    }
                }
            }
            FieldType::Str | FieldType::Bytes => {
                check_monotonic_offsets(bytes, offsets_off, row_count, data_len, "arrow.offsets")?;
                let obytes = (row_count + 1) * 8;
                ranges.push((offsets_off..offsets_off + obytes, "arrow.offsets"));
                if ty == FieldType::Str {
                    let s = std::str::from_utf8(&data_slice[..data_len]).map_err(|_| {
                        ZcError::new(
                            ZcErrorKind::InvalidUtf8,
                            format!("col {c}: invalid UTF-8 in string data buffer"),
                        )
                    })?;
                    for r in 0..=row_count {
                        let off = read_u64_le(bytes, offsets_off + r * 8, "arrow.str_off")? as usize;
                        if !s.is_char_boundary(off) {
                            return Err(ZcError::new(
                                ZcErrorKind::InvalidUtf8,
                                format!("col {c}: offset {off} splits a UTF-8 codepoint"),
                            ));
                        }
                    }
                }
            }
        }

        cols.push(ArrowColMeta {
            ty,
            nullable,
            validity_off,
            offsets_off,
            data_off,
            data_len,
        });
    }

    check_non_overlapping(ranges)?;
    Ok(ViewLayoutMeta::Arrow { cols })
}

/// Borrowed zero-copy view over a validated byte slice (`'a`).
/// Performs zero payload copies and zero row reconstruction on reads.
pub struct TableView<'a> {
    bytes: &'a [u8],
    plan: &'a ValidatedPlan,
    stats: Option<&'a AccessStats>,
}

impl<'a> TableView<'a> {
    pub fn new(bytes: &'a [u8], plan: &'a ValidatedPlan, stats: Option<&'a AccessStats>) -> Self {
        Self { bytes, plan, stats }
    }

    #[inline]
    pub fn row_count(&self) -> usize {
        self.plan.header.row_count
    }

    #[inline]
    pub fn layout(&self) -> Layout {
        self.plan.header.layout
    }

    #[inline]
    pub fn schema(&self) -> &Schema {
        &self.plan.schema
    }

    #[inline]
    pub fn raw_bytes(&self) -> &'a [u8] {
        self.bytes
    }

    fn check_row_col(&self, row: usize, col: usize) -> ZcResult<()> {
        if row >= self.plan.header.row_count {
            return Err(ZcError::new(
                ZcErrorKind::RowOutOfBounds,
                format!("row {row} >= row_count {}", self.plan.header.row_count),
            ));
        }
        if col >= self.plan.schema.fields.len() {
            return Err(ZcError::new(
                ZcErrorKind::FieldNotFound,
                format!("col {col} >= field count {}", self.plan.schema.fields.len()),
            ));
        }
        Ok(())
    }

    pub fn col_index(&self, name: &str) -> ZcResult<usize> {
        self.plan.schema.field_index(name).ok_or_else(|| {
            ZcError::new(
                ZcErrorKind::FieldNotFound,
                format!("field `{name}` not found in schema `{}`", self.plan.schema.name),
            )
        })
    }

    fn capnp_row_body(&self, row: usize, dir_off: usize) -> ZcResult<(usize, u16, u16)> {
        let dir_ptr_pos = dir_off + row * 8;
        match decode_rel_ptr(self.bytes, dir_ptr_pos, "capnp row_ptr")? {
            RelPtr::Struct {
                target,
                data_words,
                ptr_words,
            } => Ok((target, data_words, ptr_words)),
            _ => Err(ZcError::new(
                ZcErrorKind::InvalidPointerTag,
                "expected struct pointer in row directory",
            )),
        }
    }

    pub fn is_null(&self, row: usize, col: usize) -> ZcResult<bool> {
        self.check_row_col(row, col)?;
        if let Some(s) = self.stats {
            s.record_borrow();
        }
        match &self.plan.meta {
            ViewLayoutMeta::Capnp {
                dir_off,
                writer_fields,
                writer_null_words,
                reader_layout,
                ..
            } => {
                if col >= *writer_fields {
                    return Ok(true);
                }
                let (body, data_words, ptr_words) = self.capnp_row_body(row, *dir_off)?;
                let fl = &reader_layout.fields[col];
                if fl.ty.is_varlen() && fl.slot >= ptr_words as usize {
                    return Ok(true);
                }
                if !fl.ty.is_varlen() && fl.slot >= data_words as usize {
                    return Ok(true);
                }
                if *writer_null_words > 0 {
                    let nb = *writer_null_words * 8;
                    if bitmap_get(&self.bytes[body..body + nb], col) {
                        return Ok(true);
                    }
                }
                Ok(false)
            }
            ViewLayoutMeta::Arrow { cols } => {
                let cm = cols[col];
                if !cm.nullable {
                    return Ok(false);
                }
                Ok(!bitmap_get(&self.bytes[cm.validity_off..], row))
            }
        }
    }

    /// Borrowed zero-copy `bool` read (`AccessMode::Borrowed`).
    pub fn get_bool(&self, row: usize, col: usize) -> ZcResult<Option<bool>> {
        self.check_row_col(row, col)?;
        if self.plan.schema.fields[col].ty != FieldType::Bool {
            return Err(ZcError::new(ZcErrorKind::TypeMismatch, "column is not bool"));
        }
        if let Some(s) = self.stats {
            s.record_borrow();
        }
        match &self.plan.meta {
            ViewLayoutMeta::Capnp {
                dir_off,
                writer_fields,
                writer_null_words,
                reader_layout,
                ..
            } => {
                if col >= *writer_fields {
                    return Ok(None);
                }
                let (body, data_words, _) = self.capnp_row_body(row, *dir_off)?;
                let fl = &reader_layout.fields[col];
                if fl.slot >= data_words as usize {
                    return Ok(None);
                }
                if *writer_null_words > 0 && bitmap_get(&self.bytes[body..], col) {
                    return Ok(None);
                }
                Ok(Some(read_u8(self.bytes, body + fl.slot * 8, "capnp.bool")? != 0))
            }
            ViewLayoutMeta::Arrow { cols } => {
                let cm = cols[col];
                if cm.nullable && !bitmap_get(&self.bytes[cm.validity_off..], row) {
                    return Ok(None);
                }
                Ok(Some(bitmap_get(&self.bytes[cm.data_off..], row)))
            }
        }
    }

    /// Borrowed zero-copy `i64` read (`AccessMode::Borrowed`).
    pub fn get_int(&self, row: usize, col: usize) -> ZcResult<Option<i64>> {
        self.check_row_col(row, col)?;
        if self.plan.schema.fields[col].ty != FieldType::Int {
            return Err(ZcError::new(ZcErrorKind::TypeMismatch, "column is not int"));
        }
        if let Some(s) = self.stats {
            s.record_borrow();
        }
        match &self.plan.meta {
            ViewLayoutMeta::Capnp {
                dir_off,
                writer_fields,
                writer_null_words,
                reader_layout,
                ..
            } => {
                if col >= *writer_fields {
                    return Ok(None);
                }
                let (body, data_words, _) = self.capnp_row_body(row, *dir_off)?;
                let fl = &reader_layout.fields[col];
                if fl.slot >= data_words as usize {
                    return Ok(None);
                }
                if *writer_null_words > 0 && bitmap_get(&self.bytes[body..], col) {
                    return Ok(None);
                }
                Ok(Some(read_i64_le(self.bytes, body + fl.slot * 8, "capnp.int")?))
            }
            ViewLayoutMeta::Arrow { cols } => {
                let cm = cols[col];
                if cm.nullable && !bitmap_get(&self.bytes[cm.validity_off..], row) {
                    return Ok(None);
                }
                Ok(Some(read_i64_le(
                    self.bytes,
                    cm.data_off + row * 8,
                    "arrow.int",
                )?))
            }
        }
    }

    /// Borrowed zero-copy `f64` read (`AccessMode::Borrowed`).
    pub fn get_float(&self, row: usize, col: usize) -> ZcResult<Option<f64>> {
        self.check_row_col(row, col)?;
        if self.plan.schema.fields[col].ty != FieldType::Float {
            return Err(ZcError::new(ZcErrorKind::TypeMismatch, "column is not float"));
        }
        if let Some(s) = self.stats {
            s.record_borrow();
        }
        match &self.plan.meta {
            ViewLayoutMeta::Capnp {
                dir_off,
                writer_fields,
                writer_null_words,
                reader_layout,
                ..
            } => {
                if col >= *writer_fields {
                    return Ok(None);
                }
                let (body, data_words, _) = self.capnp_row_body(row, *dir_off)?;
                let fl = &reader_layout.fields[col];
                if fl.slot >= data_words as usize {
                    return Ok(None);
                }
                if *writer_null_words > 0 && bitmap_get(&self.bytes[body..], col) {
                    return Ok(None);
                }
                Ok(Some(read_f64_le(self.bytes, body + fl.slot * 8, "capnp.float")?))
            }
            ViewLayoutMeta::Arrow { cols } => {
                let cm = cols[col];
                if cm.nullable && !bitmap_get(&self.bytes[cm.validity_off..], row) {
                    return Ok(None);
                }
                Ok(Some(read_f64_le(
                    self.bytes,
                    cm.data_off + row * 8,
                    "arrow.float",
                )?))
            }
        }
    }

    /// Exact byte `(offset, len)` inside the backing buffer for a `Str` or `Bytes` cell.
    /// Allows `std::zc` to hand back a zero-copy `Bytes` subview sharing backing memory!
    pub fn get_varlen_range(&self, row: usize, col: usize) -> ZcResult<Option<(usize, usize)>> {
        self.check_row_col(row, col)?;
        if !self.plan.schema.fields[col].ty.is_varlen() {
            return Err(ZcError::new(
                ZcErrorKind::TypeMismatch,
                "column is not str or bytes",
            ));
        }
        if let Some(s) = self.stats {
            s.record_borrow();
        }
        match &self.plan.meta {
            ViewLayoutMeta::Capnp {
                dir_off,
                writer_fields,
                writer_null_words,
                reader_layout,
                ..
            } => {
                if col >= *writer_fields {
                    return Ok(None);
                }
                let (body, data_words, ptr_words) = self.capnp_row_body(row, *dir_off)?;
                let fl = &reader_layout.fields[col];
                if fl.slot >= ptr_words as usize {
                    return Ok(None);
                }
                if *writer_null_words > 0 && bitmap_get(&self.bytes[body..], col) {
                    return Ok(None);
                }
                let ptr_pos = body + (data_words as usize + fl.slot) * 8;
                match decode_rel_ptr(self.bytes, ptr_pos, "capnp.varlen")? {
                    RelPtr::Null => Ok(None),
                    RelPtr::List { target, byte_len } => Ok(Some((target, byte_len))),
                    _ => Err(ZcError::new(
                        ZcErrorKind::InvalidPointerTag,
                        "expected list pointer",
                    )),
                }
            }
            ViewLayoutMeta::Arrow { cols } => {
                let cm = cols[col];
                if cm.nullable && !bitmap_get(&self.bytes[cm.validity_off..], row) {
                    return Ok(None);
                }
                let start = read_u64_le(self.bytes, cm.offsets_off + row * 8, "arrow.off0")? as usize;
                let end = read_u64_le(self.bytes, cm.offsets_off + (row + 1) * 8, "arrow.off1")? as usize;
                Ok(Some((cm.data_off + start, end - start)))
            }
        }
    }

    /// Borrowed zero-copy `&[u8]` slice pointing directly into backing memory.
    pub fn get_bytes(&self, row: usize, col: usize) -> ZcResult<Option<&'a [u8]>> {
        let Some((off, len)) = self.get_varlen_range(row, col)? else {
            return Ok(None);
        };
        Ok(Some(check_range(self.bytes, off, len, "get_bytes")?))
    }

    /// Borrowed zero-copy `&str` slice pointing directly into backing memory.
    pub fn get_str(&self, row: usize, col: usize) -> ZcResult<Option<&'a str>> {
        if self.plan.schema.fields[col].ty != FieldType::Str {
            return Err(ZcError::new(ZcErrorKind::TypeMismatch, "column is not str"));
        }
        let Some((off, len)) = self.get_varlen_range(row, col)? else {
            return Ok(None);
        };
        let slice = check_range(self.bytes, off, len, "get_str")?;
        std::str::from_utf8(slice)
            .map(Some)
            .map_err(|_| ZcError::new(ZcErrorKind::InvalidUtf8, "invalid UTF-8"))
    }

    /// Zero-copy in-place sum over an `Int` column (ignores nulls).
    pub fn sum_int(&self, col: usize) -> ZcResult<i64> {
        let mut acc = 0i64;
        if let ViewLayoutMeta::Arrow { cols } = &self.plan.meta {
            if col >= cols.len() {
                return Err(ZcError::new(ZcErrorKind::FieldNotFound, "column out of bounds"));
            }
            let cm = cols[col];
            if cm.ty != FieldType::Int {
                return Err(ZcError::new(ZcErrorKind::TypeMismatch, "column is not int"));
            }
            for r in 0..self.plan.header.row_count {
                if !cm.nullable || bitmap_get(&self.bytes[cm.validity_off..], r) {
                    acc = acc.wrapping_add(read_i64_le(self.bytes, cm.data_off + r * 8, "arrow.int")?);
                }
            }
            if let Some(s) = self.stats {
                s.borrowed_reads.fetch_add(self.plan.header.row_count as u64, Ordering::Relaxed);
            }
            return Ok(acc);
        }
        for r in 0..self.plan.header.row_count {
            if let Some(v) = self.get_int(r, col)? {
                acc = acc.wrapping_add(v);
            }
        }
        Ok(acc)
    }

    /// Zero-copy in-place sum over a `Float` column (ignores nulls).
    pub fn sum_float(&self, col: usize) -> ZcResult<f64> {
        let mut acc = 0.0f64;
        if let ViewLayoutMeta::Arrow { cols } = &self.plan.meta {
            if col >= cols.len() {
                return Err(ZcError::new(ZcErrorKind::FieldNotFound, "column out of bounds"));
            }
            let cm = cols[col];
            if cm.ty != FieldType::Float {
                return Err(ZcError::new(ZcErrorKind::TypeMismatch, "column is not float"));
            }
            for r in 0..self.plan.header.row_count {
                if !cm.nullable || bitmap_get(&self.bytes[cm.validity_off..], r) {
                    acc += read_f64_le(self.bytes, cm.data_off + r * 8, "arrow.float")?;
                }
            }
            if let Some(s) = self.stats {
                s.borrowed_reads.fetch_add(self.plan.header.row_count as u64, Ordering::Relaxed);
            }
            return Ok(acc);
        }
        for r in 0..self.plan.header.row_count {
            if let Some(v) = self.get_float(r, col)? {
                acc += v;
            }
        }
        Ok(acc)
    }

    /// Zero-copy in-place linear scan for `target` in an `Int` column.
    pub fn find_int(&self, col: usize, target: i64) -> ZcResult<Option<usize>> {
        if let ViewLayoutMeta::Arrow { cols } = &self.plan.meta {
            if col >= cols.len() {
                return Err(ZcError::new(ZcErrorKind::FieldNotFound, "column out of bounds"));
            }
            let cm = cols[col];
            if cm.ty != FieldType::Int {
                return Err(ZcError::new(ZcErrorKind::TypeMismatch, "column is not int"));
            }
            for r in 0..self.plan.header.row_count {
                if !cm.nullable || bitmap_get(&self.bytes[cm.validity_off..], r) {
                    if read_i64_le(self.bytes, cm.data_off + r * 8, "arrow.int")? == target {
                        if let Some(s) = self.stats {
                            s.borrowed_reads.fetch_add((r + 1) as u64, Ordering::Relaxed);
                        }
                        return Ok(Some(r));
                    }
                }
            }
            if let Some(s) = self.stats {
                s.borrowed_reads.fetch_add(self.plan.header.row_count as u64, Ordering::Relaxed);
            }
            return Ok(None);
        }
        for r in 0..self.plan.header.row_count {
            if self.get_int(r, col)? == Some(target) {
                return Ok(Some(r));
            }
        }
        Ok(None)
    }

    /// Explicitly materialize one owned row (`AccessMode::Copied`).
    pub fn materialize_row(&self, row: usize) -> ZcResult<Vec<CellValue>> {
        if row >= self.plan.header.row_count {
            return Err(ZcError::new(ZcErrorKind::RowOutOfBounds, "row out of bounds"));
        }
        let mut out = Vec::with_capacity(self.plan.schema.fields.len());
        let mut copied = 0usize;
        for (c, spec) in self.plan.schema.fields.iter().enumerate() {
            let val = match spec.ty {
                FieldType::Bool => match self.get_bool(row, c)? {
                    Some(v) => CellValue::Bool(v),
                    None => CellValue::Null,
                },
                FieldType::Int => match self.get_int(row, c)? {
                    Some(v) => CellValue::Int(v),
                    None => CellValue::Null,
                },
                FieldType::Float => match self.get_float(row, c)? {
                    Some(v) => CellValue::Float(v),
                    None => CellValue::Null,
                },
                FieldType::Str => match self.get_str(row, c)? {
                    Some(v) => {
                        copied += v.len();
                        CellValue::Str(v.to_owned())
                    }
                    None => CellValue::Null,
                },
                FieldType::Bytes => match self.get_bytes(row, c)? {
                    Some(v) => {
                        copied += v.len();
                        CellValue::Bytes(v.to_vec())
                    }
                    None => CellValue::Null,
                },
            };
            out.push(val);
        }
        if let Some(s) = self.stats {
            s.record_materialize_row();
            s.record_copy(copied);
        }
        Ok(out)
    }

    /// Return Arrow column metadata when layout is `ArrowCol` (zero-copy check helper).
    pub fn arrow_column_range(&self, col: usize) -> ZcResult<(usize, usize)> {
        match &self.plan.meta {
            ViewLayoutMeta::Arrow { cols } => {
                let cm = cols.get(col).ok_or_else(|| {
                    ZcError::new(ZcErrorKind::FieldNotFound, "column out of bounds")
                })?;
                Ok((cm.data_off, cm.data_len))
            }
            ViewLayoutMeta::Capnp { .. } => Err(ZcError::new(
                ZcErrorKind::BadLayout,
                "column buffer range requires arrow_col layout",
            )),
        }
    }

    /// Unused metadata check helper for CapnpRel schema evolution tests.
    pub fn writer_field_count(&self) -> usize {
        match &self.plan.meta {
            ViewLayoutMeta::Capnp { writer_fields, .. } => *writer_fields,
            ViewLayoutMeta::Arrow { cols } => cols.len(),
        }
    }

    /// Unused metadata helper exposing CapnpRel word counts.
    pub fn capnp_word_counts(&self) -> Option<(u16, u16)> {
        match &self.plan.meta {
            ViewLayoutMeta::Capnp {
                writer_data_words,
                writer_ptr_words,
                ..
            } => Some((*writer_data_words, *writer_ptr_words)),
            ViewLayoutMeta::Arrow { .. } => None,
        }
    }
}

/// Owned handle pairing an immutable [`ByteRegion`] with its [`ValidatedPlan`].
/// Keeps the backing allocation, static slice, or read-only file map alive
/// for as long as the view exists. Zero payload bytes are copied on open.
pub struct OwnedTableView {
    region: Arc<dyn ByteRegion>,
    plan: ValidatedPlan,
    stats: AccessStats,
    /// Optional slice subrange inside `region` (e.g. a slot inside a shared store).
    offset: usize,
    len: usize,
    /// Optional drop guard (e.g. decrements a shared-memory snapshot reader pin).
    _guard: Option<Box<dyn Send + Sync>>,
}

impl OwnedTableView {
    pub fn open(
        region: Arc<dyn ByteRegion>,
        schema: &Schema,
        expected_layout: Option<Layout>,
        opts: OpenOptions,
    ) -> ZcResult<Self> {
        let len = region.as_bytes().len();
        Self::open_subrange(region, 0, len, schema, expected_layout, opts, None)
    }

    pub fn open_subrange(
        region: Arc<dyn ByteRegion>,
        offset: usize,
        len: usize,
        schema: &Schema,
        expected_layout: Option<Layout>,
        opts: OpenOptions,
        guard: Option<Box<dyn Send + Sync>>,
    ) -> ZcResult<Self> {
        if !region.is_immutable() {
            return Err(ZcError::new(
                ZcErrorKind::NotImmutable,
                "refusing to validate concurrently mutable ByteRegion; acquire an immutable snapshot first",
            ));
        }
        let stats = AccessStats::default();
        let slice = check_range(region.as_bytes(), offset, len, "OwnedTableView subrange")?;
        let plan = validate_table(slice, schema, expected_layout, opts, Some(&stats))?;
        Ok(Self {
            region,
            plan,
            stats,
            offset,
            len,
            _guard: guard,
        })
    }

    pub fn view(&self) -> TableView<'_> {
        let slice = &self.region.as_bytes()[self.offset..self.offset + self.len];
        TableView::new(slice, &self.plan, Some(&self.stats))
    }

    pub fn region(&self) -> &Arc<dyn ByteRegion> {
        &self.region
    }

    pub fn plan(&self) -> &ValidatedPlan {
        &self.plan
    }

    pub fn backing_kind(&self) -> BackingKind {
        self.region.kind()
    }

    pub fn slice_offset(&self) -> usize {
        self.offset
    }

    pub fn slice_len(&self) -> usize {
        self.len
    }

    pub fn stats(&self) -> &AccessStats {
        &self.stats
    }

    pub fn shares_backing(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.region, &other.region)
    }

    pub fn shares_region(&self, region: &Arc<dyn ByteRegion>) -> bool {
        Arc::ptr_eq(&self.region, region)
    }
}

/// Extension trait for external format readers (Arrow IPC, FlatBuffers,
/// Cap'n Proto, SBE, rkyv, etc.). Lets existing formats plug into Lina's
/// storage/view separation without converting bytes into a private container.
pub trait FormatReader: Send + Sync {
    /// Short identifier of the external format (e.g. `"arrow_ipc"`, `"flatbuffers"`, `"sbe"`).
    fn format_name(&self) -> &'static str;
    /// Access mode this reader guarantees for field/column reads.
    fn access_mode(&self) -> AccessMode;
    /// Number of logical rows/records in the underlying buffer.
    fn row_count(&self) -> usize;
    /// Borrowed zero-copy byte range inside the underlying [`ByteRegion`] when supported.
    fn borrow_field_range(&self, row: usize, col: &str) -> ZcResult<Option<(usize, usize)>>;
    /// Underlying region keeping the mapped/static/shared bytes alive.
    fn region(&self) -> &Arc<dyn ByteRegion>;
}

// --- Lightweight raw columnar index primitives (reused by stdlib_image inside LINAEAV1) ---

/// Compact 8-byte-aligned raw columnar offset table for varlen slices inside
/// an existing container (like `LINAEAV1`) with ZERO new outer header.
///
/// Format:
/// - `[0..8]` `row_count: u64`
/// - `[8..]` `offsets: u64[row_count + 1]` (monotonic, starting at 0, ending at `data_len`)
/// - `[8 + (row_count+1)*8 ..]` contiguous raw payload bytes (`data_len` bytes)
#[derive(Debug, Clone, Copy)]
pub struct RawVarlenCol {
    pub count: usize,
    pub offsets_off: usize,
    pub data_off: usize,
    pub data_len: usize,
}

impl RawVarlenCol {
    pub fn encode(items: &[&[u8]]) -> Vec<u8> {
        let count = items.len();
        let data_len: usize = items.iter().map(|b| b.len()).sum();
        let header_and_off = 8 + (count + 1) * 8;
        let mut out = Vec::with_capacity(header_and_off + data_len);
        out.extend_from_slice(&(count as u64).to_le_bytes());
        let mut cur = 0u64;
        out.extend_from_slice(&cur.to_le_bytes());
        for b in items {
            cur += b.len() as u64;
            out.extend_from_slice(&cur.to_le_bytes());
        }
        for b in items {
            out.extend_from_slice(b);
        }
        out
    }

    pub fn validate(bytes: &[u8], base_off: usize, byte_len: usize) -> ZcResult<Self> {
        let slice = check_range(bytes, base_off, byte_len, "RawVarlenCol")?;
        if slice.len() < 16 {
            return Err(ZcError::new(ZcErrorKind::Truncated, "RawVarlenCol too short"));
        }
        let count_u64 = read_u64_le(slice, 0, "RawVarlenCol.count")?;
        let count = usize::try_from(count_u64)
            .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "RawVarlenCol count overflow"))?;
        let off_bytes = count
            .checked_add(1)
            .and_then(|n| n.checked_mul(8))
            .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "RawVarlenCol offsets overflow"))?;
        let data_rel = 8usize
            .checked_add(off_bytes)
            .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "RawVarlenCol data_off overflow"))?;
        if data_rel > slice.len() {
            return Err(ZcError::new(ZcErrorKind::Truncated, "RawVarlenCol offsets truncated"));
        }
        let data_len = slice.len() - data_rel;
        check_monotonic_offsets(slice, 8, count, data_len, "RawVarlenCol.offsets")?;
        Ok(Self {
            count,
            offsets_off: base_off + 8,
            data_off: base_off + data_rel,
            data_len,
        })
    }

    #[inline]
    pub fn get<'a>(&self, bytes: &'a [u8], idx: usize) -> ZcResult<&'a [u8]> {
        if idx >= self.count {
            return Err(ZcError::new(
                ZcErrorKind::RowOutOfBounds,
                format!("RawVarlenCol index {idx} >= {}", self.count),
            ));
        }
        let s = read_u64_le(bytes, self.offsets_off + idx * 8, "RawVarlenCol.s")? as usize;
        let e = read_u64_le(bytes, self.offsets_off + (idx + 1) * 8, "RawVarlenCol.e")? as usize;
        check_range(bytes, self.data_off + s, e - s, "RawVarlenCol.slice")
    }

    #[inline]
    pub fn get_str<'a>(&self, bytes: &'a [u8], idx: usize) -> ZcResult<&'a str> {
        let s = self.get(bytes, idx)?;
        std::str::from_utf8(s)
            .map_err(|_| ZcError::new(ZcErrorKind::InvalidUtf8, "RawVarlenCol invalid UTF-8"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_schema() -> Schema {
        Schema::new(
            "Tick",
            1,
            vec![
                FieldSpec::new("seq", FieldType::Int, false),
                FieldSpec::new("price", FieldType::Float, false),
                FieldSpec::new("active", FieldType::Bool, true),
                FieldSpec::new("sym", FieldType::Str, false),
                FieldSpec::new("tag", FieldType::Bytes, true),
            ],
        )
        .unwrap()
    }

    fn sample_rows() -> Vec<Vec<CellValue>> {
        vec![
            vec![
                CellValue::Int(1),
                CellValue::Float(100.5),
                CellValue::Bool(true),
                CellValue::Str("AAPL".into()),
                CellValue::Bytes(vec![1, 2, 3]),
            ],
            vec![
                CellValue::Int(2),
                CellValue::Float(250.25),
                CellValue::Null,
                CellValue::Str("GOOG".into()),
                CellValue::Null,
            ],
            vec![
                CellValue::Int(3),
                CellValue::Float(99.25),
                CellValue::Bool(false),
                CellValue::Str("café".into()),
                CellValue::Bytes(vec![]),
            ],
        ]
    }

    #[test]
    fn roundtrip_both_layouts_zero_copy() {
        let schema = sample_schema();
        let rows = sample_rows();

        for layout in [Layout::CapnpRel, Layout::ArrowCol] {
            let buf = encode_table(&schema, layout, &rows, true).unwrap();
            let region: Arc<dyn ByteRegion> = Arc::new(buf.into_boxed_slice());
            let owned =
                OwnedTableView::open(Arc::clone(&region), &schema, Some(layout), OpenOptions::default())
                    .unwrap();
            let v = owned.view();
            assert_eq!(v.row_count(), 3);
            assert_eq!(v.layout(), layout);
            let before = owned.stats().snapshot();

            assert_eq!(v.get_int(0, 0).unwrap(), Some(1));
            assert_eq!(v.get_float(1, 1).unwrap(), Some(250.25));
            assert_eq!(v.get_bool(0, 2).unwrap(), Some(true));
            assert_eq!(v.get_bool(1, 2).unwrap(), None);
            assert_eq!(v.get_bool(2, 2).unwrap(), Some(false));
            assert_eq!(v.get_str(2, 3).unwrap(), Some("café"));
            assert_eq!(v.get_bytes(0, 4).unwrap(), Some(&[1u8, 2, 3][..]));
            assert_eq!(v.get_bytes(1, 4).unwrap(), None);
            assert_eq!(v.get_bytes(2, 4).unwrap(), Some(&[][..]));

            // Prove borrowed string points strictly inside the backing region (no copy).
            let s = v.get_str(0, 3).unwrap().unwrap();
            let base = region.as_bytes().as_ptr() as usize;
            let end = base + region.as_bytes().len();
            let s_addr = s.as_ptr() as usize;
            assert!(s_addr >= base && s_addr + s.len() <= end);

            assert_eq!(v.sum_int(0).unwrap(), 6);
            assert_eq!(v.sum_float(1).unwrap(), 450.0);
            assert_eq!(v.find_int(0, 2).unwrap(), Some(1));
            assert_eq!(v.find_int(0, 99).unwrap(), None);

            let delta = owned.stats().delta_since(before);
            assert_eq!(delta.copied_bytes, 0);
            assert_eq!(delta.materialized_rows, 0);
            assert!(delta.borrowed_reads > 0);
        }
    }

    #[test]
    fn capnp_schema_evolution_forward_and_backward() {
        let v1 = Schema::new(
            "Event",
            1,
            vec![
                FieldSpec::new("id", FieldType::Int, false),
                FieldSpec::new("name", FieldType::Str, false),
            ],
        )
        .unwrap();
        let v2 = Schema::new(
            "Event",
            2,
            vec![
                FieldSpec::new("id", FieldType::Int, false),
                FieldSpec::new("name", FieldType::Str, false),
                FieldSpec::new("score", FieldType::Float, true),
                FieldSpec::new("note", FieldType::Str, true),
            ],
        )
        .unwrap();
        let opts = OpenOptions {
            allow_schema_evolution: true,
            ..Default::default()
        };

        let buf1 = encode_table(
            &v1,
            Layout::CapnpRel,
            &[vec![CellValue::Int(7), CellValue::Str("ok".into())]],
            true,
        )
        .unwrap();
        let plan1_as_v2 = validate_table(&buf1, &v2, Some(Layout::CapnpRel), opts, None).unwrap();
        let view = TableView::new(&buf1, &plan1_as_v2, None);
        assert_eq!(view.get_int(0, 0).unwrap(), Some(7));
        assert_eq!(view.get_str(0, 1).unwrap(), Some("ok"));
        assert_eq!(view.get_float(0, 2).unwrap(), None);
        assert_eq!(view.get_str(0, 3).unwrap(), None);

        let buf2 = encode_table(
            &v2,
            Layout::CapnpRel,
            &[vec![
                CellValue::Int(8),
                CellValue::Str("hi".into()),
                CellValue::Float(9.5),
                CellValue::Str("extra".into()),
            ]],
            true,
        )
        .unwrap();
        let plan2_as_v1 = validate_table(&buf2, &v1, Some(Layout::CapnpRel), opts, None).unwrap();
        let view2 = TableView::new(&buf2, &plan2_as_v1, None);
        assert_eq!(view2.get_int(0, 0).unwrap(), Some(8));
        assert_eq!(view2.get_str(0, 1).unwrap(), Some("hi"));
    }

    #[test]
    fn rejects_malformed_inputs() {
        let schema = sample_schema();
        let rows = sample_rows();
        let valid_capnp = encode_table(&schema, Layout::CapnpRel, &rows, true).unwrap();
        let valid_arrow = encode_table(&schema, Layout::ArrowCol, &rows, true).unwrap();

        // Truncated
        assert_eq!(
            validate_table(&valid_capnp[..10], &schema, None, OpenOptions::default(), None)
                .unwrap_err()
                .kind,
            ZcErrorKind::Truncated
        );
        // Trailing bytes
        let mut trailing = valid_capnp.clone();
        trailing.push(0);
        assert_eq!(
            validate_table(&trailing, &schema, None, OpenOptions::default(), None)
                .unwrap_err()
                .kind,
            ZcErrorKind::TrailingBytes
        );
        // Bad magic
        let mut bad_magic = valid_capnp.clone();
        bad_magic[0] ^= 0xff;
        assert_eq!(
            validate_table(&bad_magic, &schema, None, OpenOptions::default(), None)
                .unwrap_err()
                .kind,
            ZcErrorKind::BadMagic
        );
        // Bad format version
        let mut bad_ver = valid_capnp.clone();
        bad_ver[8] = 99;
        assert_eq!(
            validate_table(&bad_ver, &schema, None, OpenOptions::default(), None)
                .unwrap_err()
                .kind,
            ZcErrorKind::UnsupportedVersion
        );
        // Layout mismatch
        assert_eq!(
            validate_table(
                &valid_capnp,
                &schema,
                Some(Layout::ArrowCol),
                OpenOptions::default(),
                None
            )
            .unwrap_err()
            .kind,
            ZcErrorKind::BadLayout
        );
        // Schema version mismatch
        let mut v2 = schema.clone();
        v2.version = 2;
        assert_eq!(
            validate_table(&valid_capnp, &v2, None, OpenOptions::default(), None)
                .unwrap_err()
                .kind,
            ZcErrorKind::UnsupportedVersion
        );
        // Checksum mismatch
        let mut flipped = valid_arrow.clone();
        let last = flipped.len() - 1;
        flipped[last] ^= 1;
        assert_eq!(
            validate_table(&flipped, &schema, None, OpenOptions::default(), None)
                .unwrap_err()
                .kind,
            ZcErrorKind::ChecksumMismatch
        );
        // Strict base alignment rejection
        let mut padded = vec![0u8; valid_capnp.len() + 1];
        padded[1..].copy_from_slice(&valid_capnp);
        let unaligned = &padded[1..];
        if (unaligned.as_ptr() as usize) % 8 != 0 {
            assert_eq!(
                validate_table(unaligned, &schema, None, OpenOptions::strict(), None)
                    .unwrap_err()
                    .kind,
                ZcErrorKind::BadAlignment
            );
        }
        // Invalid bool byte in CapnpRel (with checksum disabled)
        let mut bad_bool = encode_table(&schema, Layout::CapnpRel, &rows, false).unwrap();
        let dir_ptr = read_u64_le(&bad_bool, 80, "test").unwrap();
        let rel = ((dir_ptr as i32) >> 2) as isize;
        let body = (88isize + rel * 8) as usize;
        // null_words=1, seq=1, price=2, active=3
        bad_bool[body + 3 * 8] = 2;
        assert_eq!(
            validate_table(&bad_bool, &schema, None, OpenOptions::default(), None)
                .unwrap_err()
                .kind,
            ZcErrorKind::InvalidBool
        );
        // Mutable ByteRegion refused
        struct MutRegion(Vec<u8>);
        impl ByteRegion for MutRegion {
            fn as_bytes(&self) -> &[u8] {
                &self.0
            }
            fn kind(&self) -> BackingKind {
                BackingKind::Mapped
            }
            fn is_immutable(&self) -> bool {
                false
            }
        }
        let r: Arc<dyn ByteRegion> = Arc::new(MutRegion(valid_capnp));
        assert_eq!(
            OwnedTableView::open(r, &schema, None, OpenOptions::default())
                .err()
                .unwrap()
                .kind,
            ZcErrorKind::NotImmutable
        );
    }

    #[test]
    fn raw_varlen_col_roundtrip_and_bounds() {
        let items: Vec<&[u8]> = vec![b"alpha", b"", b"gamma\x00delta"];
        let encoded = RawVarlenCol::encode(&items);
        let col = RawVarlenCol::validate(&encoded, 0, encoded.len()).unwrap();
        assert_eq!(col.count, 3);
        assert_eq!(col.get_str(&encoded, 0).unwrap(), "alpha");
        assert_eq!(col.get(&encoded, 1).unwrap(), b"");
        assert_eq!(col.get(&encoded, 2).unwrap(), b"gamma\x00delta");
        assert!(col.get(&encoded, 3).is_err());

        let mut bad = encoded.clone();
        bad[16..24].copy_from_slice(&999u64.to_le_bytes());
        assert_eq!(
            RawVarlenCol::validate(&bad, 0, bad.len()).unwrap_err().kind,
            ZcErrorKind::InvalidOffsets
        );
    }
}
