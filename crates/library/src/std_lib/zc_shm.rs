//! Safe read-only OS file mapping and two-process single-writer shared
//! snapshot storage (`std::zc` backing layer).
//!
//! # Concurrency & Safety Model
//!
//! - **Read-only file map ([`MappedFile`])**: maps an existing file with
//!   `PROT_READ` (`MAP_PRIVATE` by default for immutable snapshots, or
//!   `MAP_SHARED` when explicitly requested for an immutable generation file).
//!   The mapping stays alive inside `Arc<dyn ByteRegion>` for as long as any
//!   borrowed view or `Bytes` subview references it, and unmaps cleanly on `Drop`.
//! - **Two-process shared snapshot store ([`SharedWriter`], [`SharedReader`])**:
//!   Splits metadata and payload into two OS files so the hardware MMU enforces
//!   immutability on reader payloads:
//!   - `writer.lock`: exclusive non-blocking `flock(LOCK_EX | LOCK_NB)` enforces
//!     strictly one writer process at a time.
//!   - `meta.shm`: 4 KiB `MAP_SHARED` control page with 64-byte-aligned atomic
//!     slot headers (`gen`, `state`, `readers`, `len`, `checksum`).
//!   - `data.bin`: payload arena (`slot_count * slot_capacity` bytes), mapped
//!     `PROT_READ | PROT_WRITE, MAP_SHARED` by the single writer (direct
//!     zero-copy writes) and **`PROT_READ, MAP_SHARED`** by readers (hardware
//!     forbids writes!).
//!   - Readers **never** validate or read a slot in `Writing` state. They pin
//!     `readers` on a `Published` slot and re-verify `state == Published &&
//!     gen == g1` before validating/borrowing, preventing any concurrent
//!     modification while the snapshot handle is alive. On `Drop`, the reader
//!     decrements `readers`, enabling safe slot retirement and reuse.
//!
//! **Known limitation**: if a reader process terminates abruptly via `SIGKILL`
//! while holding a snapshot, its `readers` pin remains elevated until an
//! out-of-band PID-liveness reaper resets it.

use std::fs::{File, OpenOptions};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use shared::codec::hash_bytes_128;
use shared::zc::{
    BackingKind, ByteRegion, Layout, OpenOptions as ZcOpenOptions, OwnedTableView, Schema,
    ZcError, ZcErrorKind, ZcResult,
};

pub const SHM_MAGIC: &[u8; 8] = b"LINAZCS1";
pub const SHM_VERSION: u64 = 1;
pub const SHM_HEADER_LEN: usize = 64;
pub const SHM_SLOT_HEADER_LEN: usize = 64;
pub const SHM_MIN_META_LEN: usize = 4096;

pub const SLOT_FREE: u64 = 0;
pub const SLOT_WRITING: u64 = 1;
pub const SLOT_PUBLISHED: u64 = 2;
pub const SLOT_RETIRED: u64 = 3;

pub const NO_ACTIVE_SLOT: u64 = u64::MAX;

#[cfg(unix)]
mod imp {
    use super::*;
    use std::os::unix::fs::MetadataExt;
    use std::os::unix::io::AsRawFd;
    use std::ptr::NonNull;

    /// Raw read-only or read-write POSIX `mmap` owner that unmaps on `Drop`.
    pub struct RawMmap {
        ptr: NonNull<u8>,
        len: usize,
        writable: bool,
    }

    // SAFETY: The mapped region is backed by OS virtual memory valid for the
    // lifetime of `RawMmap`; read-only access is `Sync`, and writable access is
    // guarded by exclusive ownership / atomic slot state machine.
    unsafe impl Send for RawMmap {}
    unsafe impl Sync for RawMmap {}

    impl RawMmap {
        pub fn map_file(file: &File, len: usize, writable: bool, shared: bool) -> ZcResult<Self> {
            if len == 0 {
                return Err(ZcError::new(
                    ZcErrorKind::Truncated,
                    "cannot mmap an empty (0-byte) file",
                ));
            }
            let prot = if writable {
                libc::PROT_READ | libc::PROT_WRITE
            } else {
                libc::PROT_READ
            };
            let flags = if shared {
                libc::MAP_SHARED
            } else {
                libc::MAP_PRIVATE
            };
            // SAFETY: `file` is a valid open descriptor of at least `len` bytes;
            // `len > 0` checked above; return value checked against `MAP_FAILED`.
            let raw = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    prot,
                    flags,
                    file.as_raw_fd(),
                    0,
                )
            };
            if raw == libc::MAP_FAILED {
                return Err(ZcError::new(
                    ZcErrorKind::Io,
                    format!("mmap failed: {}", std::io::Error::last_os_error()),
                ));
            }
            let ptr = NonNull::new(raw as *mut u8).ok_or_else(|| {
                ZcError::new(ZcErrorKind::Io, "mmap returned null pointer")
            })?;
            Ok(Self { ptr, len, writable })
        }

        #[inline]
        pub fn as_slice(&self) -> &[u8] {
            // SAFETY: `self.ptr` is valid for `self.len` bytes until `Drop`.
            unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
        }

        #[inline]
        pub fn as_mut_slice(&mut self) -> ZcResult<&mut [u8]> {
            if !self.writable {
                return Err(ZcError::new(
                    ZcErrorKind::NotImmutable,
                    "mapping is read-only",
                ));
            }
            // SAFETY: `self.ptr` is valid for `self.len` bytes and mapped PROT_READ|PROT_WRITE.
            Ok(unsafe { std::slice::from_raw_parts_mut(self.ptr.as_ptr(), self.len) })
        }

        /// Interpret an aligned 8-byte offset in `meta.shm` as an `&AtomicU64`.
        ///
        /// # Safety invariant
        /// Offset must be 8-byte aligned and `offset + 8 <= self.len`.
        pub fn atomic_u64_at(&self, offset: usize) -> ZcResult<&AtomicU64> {
            if offset % 8 != 0 || offset.checked_add(8).is_none_or(|e| e > self.len) {
                return Err(ZcError::new(
                    ZcErrorKind::BadAlignment,
                    format!("atomic offset {offset} out of bounds or misaligned"),
                ));
            }
            // SAFETY: `offset` is 8-byte aligned, `mmap` is page-aligned (>= 4096),
            // so `self.ptr + offset` is 8-byte aligned and valid for the lifetime of `&self`.
            Ok(unsafe { &*(self.ptr.as_ptr().add(offset) as *const AtomicU64) })
        }

        /// Write directly into a disjoint writable slot slice `[offset..offset+bytes.len()]`.
        /// Only called by the single writer while the slot state is `SLOT_WRITING`.
        pub fn write_slot_bytes(&self, offset: usize, bytes: &[u8]) -> ZcResult<()> {
            if !self.writable {
                return Err(ZcError::new(
                    ZcErrorKind::NotImmutable,
                    "cannot write to read-only mapping",
                ));
            }
            let end = offset.checked_add(bytes.len()).ok_or_else(|| {
                ZcError::new(ZcErrorKind::OffsetOverflow, "slot write overflow")
            })?;
            if end > self.len {
                return Err(ZcError::new(
                    ZcErrorKind::OffsetOutOfBounds,
                    format!("slot write [{offset}..{end}) exceeds arena len {}", self.len),
                ));
            }
            // SAFETY: caller holds exclusive writer lock AND slot is in `SLOT_WRITING`,
            // so no reader observes this byte range during copy.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.ptr.as_ptr().add(offset), bytes.len());
            }
            Ok(())
        }
    }

    impl Drop for RawMmap {
        fn drop(&mut self) {
            // SAFETY: `self.ptr` and `self.len` were returned by a successful `mmap`.
            unsafe {
                libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.len);
            }
        }
    }

    /// Read-only memory-mapped file region.
    pub struct MappedFile {
        map: Option<RawMmap>,
        immutable: bool,
    }

    impl MappedFile {
        /// Open and map `path` read-only.
        ///
        /// When `private` is `true`, uses `MAP_PRIVATE` (copy-on-write snapshot
        /// isolation against external writers). When `false`, uses `MAP_SHARED`
        /// (intended for immutable sealed generation files).
        pub fn open_readonly(path: &Path, private: bool) -> ZcResult<Self> {
            let file = File::open(path)
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("open {path:?}: {e}")))?;
            let meta = file
                .metadata()
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("stat {path:?}: {e}")))?;
            if !meta.is_file() {
                return Err(ZcError::new(
                    ZcErrorKind::Io,
                    format!("{path:?} is not a regular file"),
                ));
            }
            let len = usize::try_from(meta.len())
                .map_err(|_| ZcError::new(ZcErrorKind::OffsetOverflow, "file size exceeds usize"))?;
            if len == 0 {
                return Ok(Self {
                    map: None,
                    immutable: true,
                });
            }
            let map = RawMmap::map_file(&file, len, false, !private)?;
            Ok(Self {
                map: Some(map),
                immutable: private || (meta.mode() & 0o222 == 0),
            })
        }
    }

    impl ByteRegion for MappedFile {
        fn as_bytes(&self) -> &[u8] {
            self.map.as_ref().map_or(&[], RawMmap::as_slice)
        }

        fn kind(&self) -> BackingKind {
            BackingKind::Mapped
        }

        fn is_immutable(&self) -> bool {
            self.immutable
        }
    }

    /// Read-only `PROT_READ | MAP_SHARED` payload arena wrapper.
    /// Reported immutable ONLY when accessed through a pinned `SharedReader`
    /// snapshot guard (`open_subrange` with an active `SlotGuard`).
    struct ArenaPayloadRegion {
        map: RawMmap,
    }

    impl ByteRegion for ArenaPayloadRegion {
        fn as_bytes(&self) -> &[u8] {
            self.map.as_slice()
        }

        fn kind(&self) -> BackingKind {
            BackingKind::Mapped
        }

        fn is_immutable(&self) -> bool {
            true
        }
    }

    fn slot_meta_off(slot: usize) -> usize {
        SHM_HEADER_LEN + slot * SHM_SLOT_HEADER_LEN
    }

    // Slot header field byte offsets (all 8-byte aligned within 64-byte slot header):
    const SLOT_OFF_GEN: usize = 0;
    const SLOT_OFF_STATE: usize = 8;
    const SLOT_OFF_READERS: usize = 16;
    const SLOT_OFF_LEN: usize = 24;
    const SLOT_OFF_CHECKSUM: usize = 32;

    // Global header field byte offsets (inside first 64 bytes of meta.shm):
    const HDR_OFF_VERSION: usize = 8;
    const HDR_OFF_SLOT_COUNT: usize = 16;
    const HDR_OFF_SLOT_CAP: usize = 24;
    const HDR_OFF_ACTIVE_SLOT: usize = 32;
    const HDR_OFF_NEXT_GEN: usize = 40;

    fn try_flock_exclusive(file: &File) -> ZcResult<()> {
        // SAFETY: `file` is a valid open descriptor.
        let rc = unsafe { libc::flock(file.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) };
        if rc != 0 {
            let err = std::io::Error::last_os_error();
            return Err(ZcError::new(
                ZcErrorKind::WriterLocked,
                format!("shared store writer lock already held: {err}"),
            ));
        }
        Ok(())
    }

    /// Single-writer direct shared-storage handle.
    /// Holds an exclusive OS `flock` on `writer.lock` until dropped.
    pub struct SharedWriter {
        _lock: File,
        meta: RawMmap,
        data: RawMmap,
        slot_count: usize,
        slot_capacity: usize,
    }

    impl SharedWriter {
        /// Create or open a shared snapshot store at `dir`.
        /// Fails immediately with [`ZcErrorKind::WriterLocked`] if another
        /// writer holds the lock.
        pub fn create_or_open(dir: &Path, slot_count: usize, slot_capacity: usize) -> ZcResult<Self> {
            if slot_count < 2 {
                return Err(ZcError::new(
                    ZcErrorKind::SchemaMismatch,
                    "shared store requires at least 2 slots for safe publication/retirement",
                ));
            }
            if slot_capacity < 64 || slot_capacity % 8 != 0 {
                return Err(ZcError::new(
                    ZcErrorKind::BadAlignment,
                    "slot_capacity must be >= 64 and 8-byte aligned",
                ));
            }
            let meta_need = SHM_HEADER_LEN + slot_count * SHM_SLOT_HEADER_LEN;
            let meta_len = meta_need.max(SHM_MIN_META_LEN);
            let data_len = slot_count
                .checked_mul(slot_capacity)
                .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "data arena overflow"))?;

            std::fs::create_dir_all(dir)
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("mkdir {dir:?}: {e}")))?;

            let lock = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(dir.join("writer.lock"))
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("open writer.lock: {e}")))?;
            try_flock_exclusive(&lock)?;

            let meta_path = dir.join("meta.shm");
            let existed = meta_path.exists();
            let meta_file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(&meta_path)
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("open meta.shm: {e}")))?;
            let meta_cur_len = meta_file
                .metadata()
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("stat meta.shm: {e}")))?
                .len() as usize;
            let init_fresh = !existed || meta_cur_len == 0;
            if init_fresh {
                meta_file
                    .set_len(meta_len as u64)
                    .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("set_len meta.shm: {e}")))?;
            } else if meta_cur_len < meta_len {
                return Err(ZcError::new(
                    ZcErrorKind::Truncated,
                    format!("existing meta.shm len {meta_cur_len} < required {meta_len}"),
                ));
            }

            let data_file = OpenOptions::new()
                .create(true)
                .read(true)
                .write(true)
                .truncate(false)
                .open(dir.join("data.bin"))
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("open data.bin: {e}")))?;
            let data_cur_len = data_file
                .metadata()
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("stat data.bin: {e}")))?
                .len() as usize;
            if init_fresh || data_cur_len == 0 {
                data_file
                    .set_len(data_len as u64)
                    .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("set_len data.bin: {e}")))?;
            } else if data_cur_len < data_len {
                return Err(ZcError::new(
                    ZcErrorKind::Truncated,
                    format!("existing data.bin len {data_cur_len} < required {data_len}"),
                ));
            }

            let mut meta = RawMmap::map_file(&meta_file, meta_len, true, true)?;
            let data = RawMmap::map_file(&data_file, data_len, true, true)?;

            if init_fresh {
                let m = meta.as_mut_slice()?;
                m.fill(0);
                m[0..8].copy_from_slice(SHM_MAGIC);
                m[HDR_OFF_VERSION..HDR_OFF_VERSION + 8].copy_from_slice(&SHM_VERSION.to_le_bytes());
                m[HDR_OFF_SLOT_COUNT..HDR_OFF_SLOT_COUNT + 8]
                    .copy_from_slice(&(slot_count as u64).to_le_bytes());
                m[HDR_OFF_SLOT_CAP..HDR_OFF_SLOT_CAP + 8]
                    .copy_from_slice(&(slot_capacity as u64).to_le_bytes());
                m[HDR_OFF_ACTIVE_SLOT..HDR_OFF_ACTIVE_SLOT + 8]
                    .copy_from_slice(&NO_ACTIVE_SLOT.to_le_bytes());
                m[HDR_OFF_NEXT_GEN..HDR_OFF_NEXT_GEN + 8].copy_from_slice(&1u64.to_le_bytes());
                std::sync::atomic::fence(Ordering::Release);
            } else {
                let m = meta.as_slice();
                if &m[0..8] != SHM_MAGIC {
                    return Err(ZcError::new(ZcErrorKind::BadMagic, "bad meta.shm magic"));
                }
                let ver = meta.atomic_u64_at(HDR_OFF_VERSION)?.load(Ordering::Acquire);
                if ver != SHM_VERSION {
                    return Err(ZcError::new(
                        ZcErrorKind::UnsupportedVersion,
                        format!("unsupported meta.shm version {ver}"),
                    ));
                }
            }

            Ok(Self {
                _lock: lock,
                meta,
                data,
                slot_count,
                slot_capacity,
            })
        }

        pub fn slot_count(&self) -> usize {
            self.slot_count
        }

        pub fn slot_capacity(&self) -> usize {
            self.slot_capacity
        }

        pub fn active_generation(&self) -> ZcResult<Option<u64>> {
            let active = self.meta.atomic_u64_at(HDR_OFF_ACTIVE_SLOT)?.load(Ordering::Acquire);
            if active == NO_ACTIVE_SLOT || active as usize >= self.slot_count {
                return Ok(None);
            }
            let base = slot_meta_off(active as usize);
            Ok(Some(self.meta.atomic_u64_at(base + SLOT_OFF_GEN)?.load(Ordering::Acquire)))
        }

        pub fn slot_state(&self, slot: usize) -> ZcResult<(u64, u64, u64)> {
            if slot >= self.slot_count {
                return Err(ZcError::new(ZcErrorKind::RowOutOfBounds, "slot out of bounds"));
            }
            let base = slot_meta_off(slot);
            let generation = self.meta.atomic_u64_at(base + SLOT_OFF_GEN)?.load(Ordering::Acquire);
            let state = self.meta.atomic_u64_at(base + SLOT_OFF_STATE)?.load(Ordering::Acquire);
            let readers = self.meta.atomic_u64_at(base + SLOT_OFF_READERS)?.load(Ordering::Acquire);
            Ok((generation, state, readers))
        }

        /// Publish a `LINAZC01` payload directly into a free or unpinned retired slot.
        ///
        /// Returns `(slot_index, published_generation)`.
        /// If every non-active slot is currently pinned by an active reader snapshot,
        /// fails cleanly with [`ZcErrorKind::NoFreeSlot`] instead of overwriting live bytes.
        pub fn publish(&mut self, payload: &[u8]) -> ZcResult<(usize, u64)> {
            if payload.len() > self.slot_capacity {
                return Err(ZcError::new(
                    ZcErrorKind::OffsetOutOfBounds,
                    format!("payload len {} > slot_capacity {}", payload.len(), self.slot_capacity),
                ));
            }
            let active = self.meta.atomic_u64_at(HDR_OFF_ACTIVE_SLOT)?.load(Ordering::Acquire);
            let mut chosen = None;
            for s in 0..self.slot_count {
                if s as u64 == active {
                    continue;
                }
                let base = slot_meta_off(s);
                let state_atom = self.meta.atomic_u64_at(base + SLOT_OFF_STATE)?;
                let readers_atom = self.meta.atomic_u64_at(base + SLOT_OFF_READERS)?;
                let st = state_atom.load(Ordering::Acquire);
                if st == SLOT_FREE {
                    if state_atom
                        .compare_exchange(SLOT_FREE, SLOT_WRITING, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        chosen = Some(s);
                        break;
                    }
                } else if st == SLOT_RETIRED && readers_atom.load(Ordering::Acquire) == 0 {
                    if state_atom
                        .compare_exchange(SLOT_RETIRED, SLOT_WRITING, Ordering::AcqRel, Ordering::Acquire)
                        .is_ok()
                    {
                        // Dekker re-check: if a reader bumped `readers` right before
                        // seeing `state != SLOT_PUBLISHED`, back off cleanly.
                        if readers_atom.load(Ordering::Acquire) == 0 {
                            chosen = Some(s);
                            break;
                        } else {
                            state_atom.store(SLOT_RETIRED, Ordering::Release);
                        }
                    }
                }
            }
            let Some(slot) = chosen else {
                return Err(ZcError::new(
                    ZcErrorKind::NoFreeSlot,
                    "all shared store slots are pinned by active reader snapshots",
                ));
            };

            // Direct zero-copy write into shared memory arena slot.
            let data_off = slot * self.slot_capacity;
            self.data.write_slot_bytes(data_off, payload)?;

            let checksum = hash_bytes_128(payload)[0];
            let next_gen = self.meta.atomic_u64_at(HDR_OFF_NEXT_GEN)?.fetch_add(1, Ordering::AcqRel);
            let base = slot_meta_off(slot);
            self.meta.atomic_u64_at(base + SLOT_OFF_LEN)?.store(payload.len() as u64, Ordering::Release);
            self.meta.atomic_u64_at(base + SLOT_OFF_CHECKSUM)?.store(checksum, Ordering::Release);
            self.meta.atomic_u64_at(base + SLOT_OFF_GEN)?.store(next_gen, Ordering::Release);

            // Publish: payload and metadata are complete before state becomes Published.
            std::sync::atomic::fence(Ordering::Release);
            self.meta.atomic_u64_at(base + SLOT_OFF_STATE)?.store(SLOT_PUBLISHED, Ordering::Release);
            self.meta.atomic_u64_at(HDR_OFF_ACTIVE_SLOT)?.store(slot as u64, Ordering::Release);

            // Retire previous active slot (cannot be reused until its `readers` drops to 0).
            if active != NO_ACTIVE_SLOT && (active as usize) < self.slot_count && active as usize != slot {
                let prev_base = slot_meta_off(active as usize);
                self.meta
                    .atomic_u64_at(prev_base + SLOT_OFF_STATE)?
                    .store(SLOT_RETIRED, Ordering::Release);
            }

            Ok((slot, next_gen))
        }
    }

    /// Read-only consumer of a shared snapshot store.
    /// Maps `data.bin` with `PROT_READ | MAP_SHARED` so the OS MMU forbids payload writes.
    pub struct SharedReader {
        meta: Arc<RawMmap>,
        data: Arc<dyn ByteRegion>,
        slot_count: usize,
        slot_capacity: usize,
    }

    /// Drop guard that decrements the pinned slot's reader epoch count.
    struct SlotGuard {
        meta: Arc<RawMmap>,
        slot: usize,
    }

    impl Drop for SlotGuard {
        fn drop(&mut self) {
            let base = slot_meta_off(self.slot);
            if let Ok(atom) = self.meta.atomic_u64_at(base + SLOT_OFF_READERS) {
                atom.fetch_sub(1, Ordering::Release);
            }
        }
    }

    /// Keeps a `PROT_READ | MAP_SHARED` payload arena AND its `SlotGuard`
    /// pin alive together. Any `OwnedTableView` OR borrowed `Bytes` subview
    /// derived from this snapshot shares this `Arc`, so the writer cannot
    /// retire/overwrite the slot until the last view AND last subview drop!
    struct PinnedSlotRegion {
        data: Arc<dyn ByteRegion>,
        _guard: SlotGuard,
    }

    impl ByteRegion for PinnedSlotRegion {
        fn as_bytes(&self) -> &[u8] {
            self.data.as_bytes()
        }

        fn kind(&self) -> BackingKind {
            BackingKind::Mapped
        }

        fn is_immutable(&self) -> bool {
            true
        }
    }

    impl SharedReader {
        pub fn open(dir: &Path) -> ZcResult<Self> {
            let meta_file = OpenOptions::new()
                .read(true)
                .write(true) // atomic reader-pin increment ONLY (meta.shm holds no payload!)
                .open(dir.join("meta.shm"))
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("open meta.shm: {e}")))?;
            let meta_len = meta_file
                .metadata()
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("stat meta.shm: {e}")))?
                .len() as usize;
            if meta_len < SHM_MIN_META_LEN {
                return Err(ZcError::new(ZcErrorKind::Truncated, "meta.shm truncated"));
            }
            let meta = RawMmap::map_file(&meta_file, meta_len, true, true)?;
            if &meta.as_slice()[0..8] != SHM_MAGIC {
                return Err(ZcError::new(ZcErrorKind::BadMagic, "bad meta.shm magic"));
            }
            let ver = meta.atomic_u64_at(HDR_OFF_VERSION)?.load(Ordering::Acquire);
            if ver != SHM_VERSION {
                return Err(ZcError::new(
                    ZcErrorKind::UnsupportedVersion,
                    format!("unsupported meta.shm version {ver}"),
                ));
            }
            let slot_count = meta.atomic_u64_at(HDR_OFF_SLOT_COUNT)?.load(Ordering::Acquire) as usize;
            let slot_capacity = meta.atomic_u64_at(HDR_OFF_SLOT_CAP)?.load(Ordering::Acquire) as usize;
            let need_meta = SHM_HEADER_LEN + slot_count * SHM_SLOT_HEADER_LEN;
            if slot_count < 2 || slot_capacity < 64 || need_meta > meta_len {
                return Err(ZcError::new(ZcErrorKind::SchemaMismatch, "corrupt meta.shm geometry"));
            }

            let data_file = File::open(dir.join("data.bin"))
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("open data.bin: {e}")))?;
            let data_len = data_file
                .metadata()
                .map_err(|e| ZcError::new(ZcErrorKind::Io, format!("stat data.bin: {e}")))?
                .len() as usize;
            let need_data = slot_count
                .checked_mul(slot_capacity)
                .ok_or_else(|| ZcError::new(ZcErrorKind::OffsetOverflow, "data arena overflow"))?;
            if data_len < need_data {
                return Err(ZcError::new(ZcErrorKind::Truncated, "data.bin truncated"));
            }
            // Hardware read-only payload mapping!
            let data_map = RawMmap::map_file(&data_file, need_data, false, true)?;
            Ok(Self {
                meta: Arc::new(meta),
                data: Arc::new(ArenaPayloadRegion { map: data_map }),
                slot_count,
                slot_capacity,
            })
        }

        pub fn slot_count(&self) -> usize {
            self.slot_count
        }

        pub fn slot_capacity(&self) -> usize {
            self.slot_capacity
        }

        /// Acquire an immutable, pinned, validated snapshot of the latest published generation.
        ///
        /// Never reads or validates a slot in `Writing` state. The returned
        /// `(generation, slot, OwnedTableView)` keeps the reader pin alive until
        /// the `OwnedTableView` is dropped — so the writer cannot recycle or
        /// overwrite this slot while any view or borrowed slice exists.
        pub fn acquire_snapshot(
            &self,
            schema: &Schema,
            expected_layout: Option<Layout>,
            opts: ZcOpenOptions,
        ) -> ZcResult<(u64, usize, OwnedTableView)> {
            for _attempt in 0..64 {
                let s = self.meta.atomic_u64_at(HDR_OFF_ACTIVE_SLOT)?.load(Ordering::Acquire);
                if s == NO_ACTIVE_SLOT || s as usize >= self.slot_count {
                    return Err(ZcError::new(
                        ZcErrorKind::StaleSnapshot,
                        "no published snapshot available yet",
                    ));
                }
                let slot = s as usize;
                let base = slot_meta_off(slot);
                let state_atom = self.meta.atomic_u64_at(base + SLOT_OFF_STATE)?;
                let gen_atom = self.meta.atomic_u64_at(base + SLOT_OFF_GEN)?;
                let readers_atom = self.meta.atomic_u64_at(base + SLOT_OFF_READERS)?;

                let st1 = state_atom.load(Ordering::Acquire);
                if st1 != SLOT_PUBLISHED {
                    continue;
                }
                let g1 = gen_atom.load(Ordering::Acquire);
                // Pin BEFORE reading payload or re-checking state.
                readers_atom.fetch_add(1, Ordering::AcqRel);
                let st2 = state_atom.load(Ordering::Acquire);
                let g2 = gen_atom.load(Ordering::Acquire);
                if st2 != SLOT_PUBLISHED || g2 != g1 {
                    readers_atom.fetch_sub(1, Ordering::Release);
                    continue;
                }
                // Guaranteed immutable for as long as `guard` lives!
                let guard = SlotGuard {
                    meta: Arc::clone(&self.meta),
                    slot,
                };
                let len = self.meta.atomic_u64_at(base + SLOT_OFF_LEN)?.load(Ordering::Acquire) as usize;
                let want_cs = self.meta.atomic_u64_at(base + SLOT_OFF_CHECKSUM)?.load(Ordering::Acquire);
                if len > self.slot_capacity {
                    return Err(ZcError::new(
                        ZcErrorKind::OffsetOutOfBounds,
                        "published slot length exceeds slot_capacity",
                    ));
                }
                let off = slot * self.slot_capacity;
                let slice = &self.data.as_bytes()[off..off + len];
                if opts.verify_checksum {
                    let got_cs = hash_bytes_128(slice)[0];
                    if got_cs != want_cs {
                        return Err(ZcError::new(
                            ZcErrorKind::ChecksumMismatch,
                            format!("snapshot slot {slot} gen {g1} checksum mismatch"),
                        ));
                    }
                }
                // Pin BOTH the view and any derived `Bytes` subviews to this slot!
                let pinned: Arc<dyn ByteRegion> = Arc::new(PinnedSlotRegion {
                    data: Arc::clone(&self.data),
                    _guard: guard,
                });
                let view = OwnedTableView::open_subrange(
                    pinned,
                    off,
                    len,
                    schema,
                    expected_layout,
                    opts,
                    None,
                )?;
                return Ok((g1, slot, view));
            }
            Err(ZcError::new(
                ZcErrorKind::StaleSnapshot,
                "could not stabilize a published snapshot after 64 retries",
            ))
        }

        /// Expose backing region pointer equality check helper for zero-copy tests.
        pub fn data_region_addr(&self) -> usize {
            self.data.as_bytes().as_ptr() as usize
        }
    }
}

#[cfg(not(unix))]
mod imp {
    use super::*;

    pub struct MappedFile;
    impl MappedFile {
        pub fn open_readonly(_path: &Path, _private: bool) -> ZcResult<Self> {
            Err(ZcError::new(
                ZcErrorKind::Io,
                "mmap is only supported on Unix targets",
            ))
        }
    }
    impl ByteRegion for MappedFile {
        fn as_bytes(&self) -> &[u8] {
            &[]
        }
        fn kind(&self) -> BackingKind {
            BackingKind::Mapped
        }
    }

    pub struct SharedWriter;
    impl SharedWriter {
        pub fn create_or_open(_dir: &Path, _slot_count: usize, _slot_capacity: usize) -> ZcResult<Self> {
            Err(ZcError::new(
                ZcErrorKind::Io,
                "shared snapshot store is only supported on Unix targets",
            ))
        }
        pub fn slot_count(&self) -> usize {
            0
        }
        pub fn slot_capacity(&self) -> usize {
            0
        }
        pub fn active_generation(&self) -> ZcResult<Option<u64>> {
            Ok(None)
        }
        pub fn slot_state(&self, _slot: usize) -> ZcResult<(u64, u64, u64)> {
            Err(ZcError::new(ZcErrorKind::Io, "unsupported"))
        }
        pub fn publish(&mut self, _payload: &[u8]) -> ZcResult<(usize, u64)> {
            Err(ZcError::new(ZcErrorKind::Io, "unsupported"))
        }
    }

    pub struct SharedReader;
    impl SharedReader {
        pub fn open(_dir: &Path) -> ZcResult<Self> {
            Err(ZcError::new(
                ZcErrorKind::Io,
                "shared snapshot store is only supported on Unix targets",
            ))
        }
        pub fn slot_count(&self) -> usize {
            0
        }
        pub fn slot_capacity(&self) -> usize {
            0
        }
        pub fn acquire_snapshot(
            &self,
            _schema: &Schema,
            _expected_layout: Option<Layout>,
            _opts: ZcOpenOptions,
        ) -> ZcResult<(u64, usize, OwnedTableView)> {
            Err(ZcError::new(ZcErrorKind::Io, "unsupported"))
        }
        pub fn data_region_addr(&self) -> usize {
            0
        }
    }
}

pub use imp::{MappedFile, SharedReader, SharedWriter};
