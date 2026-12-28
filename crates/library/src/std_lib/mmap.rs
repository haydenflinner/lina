//! `std::fs::Mmap`: zero-copy read-only memory-mapped file handle with safe
//! 0-byte handling, SIMD byte/substring search (`memchr`/`memmem`), and bounded
//! slice extraction.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::fs::File;

use macros::{LinaStruct, native};
use memchr::{memchr, memmem, memrchr};
use vm::{Bytes, Ctx, Str, api::Api, conversion::Raisable};

const MAX_SLICE_BYTES: usize = 64 << 20;

/// Read-only memory-mapped file handle (`std::fs::Mmap`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaStruct)]
pub struct Mmap {
    pub id: i64,
}

enum Mapping {
    Empty,
    Mapped(memmap2::Mmap),
}

impl Mapping {
    #[inline]
    fn as_slice(&self) -> &[u8] {
        match self {
            Self::Empty => &[],
            Self::Mapped(m) => m.as_ref(),
        }
    }
}

#[derive(Default)]
struct MmapTable {
    next_id: Cell<i64>,
    maps: RefCell<HashMap<i64, Mapping>>,
}

impl MmapTable {
    fn insert(&self, mapping: Mapping) -> Mmap {
        let id = self.next_id.get() + 1;
        self.next_id.set(id);
        self.maps.borrow_mut().insert(id, mapping);
        Mmap { id }
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    {
        let mut fs_mod = api.module("std::fs");
        fs_mod.add_adt::<Mmap>();
    }
    api.add_assoc_of::<Mmap, _, _>("open", mmap_open);
    api.add_method_named("len", mmap_len);
    api.add_method_named("is_empty", mmap_is_empty);
    api.add_method_named("byte_at", mmap_byte_at);
    api.add_method_named("find_byte", mmap_find_byte);
    api.add_method_named("rfind_byte", mmap_rfind_byte);
    api.add_method_named("find_bytes", mmap_find_bytes);
    api.add_method_named("rfind_bytes", mmap_rfind_bytes);
    api.add_method_named("find_str", mmap_find_str);
    api.add_method_named("rfind_str", mmap_rfind_str);
    api.add_method_named("slice_bytes", mmap_slice_bytes);
    api.add_method_named("slice_utf8_lossy", mmap_slice_utf8_lossy);
    api.add_method_named("close", mmap_close);
}

#[native]
#[effects(io)]
fn mmap_open<'gc>(ctx: Ctx<'gc>, path: &str) -> Raisable<Mmap> {
    let res = (|| -> Result<Mmap, String> {
        let file = File::open(path).map_err(|e| format!("Mmap::open {path:?}: {e}"))?;
        let meta = file
            .metadata()
            .map_err(|e| format!("Mmap::open {path:?} metadata: {e}"))?;
        if meta.len() == 0 {
            return Ok(ctx.fixture::<MmapTable>().insert(Mapping::Empty));
        }
        // SAFETY: Read-only OS file mapping; slice lifetime is tied to the `Mapping`
        // stored in the VM fixture and never exposed outside guarded native calls.
        let map = unsafe { memmap2::Mmap::map(&file) }
            .map_err(|e| format!("Mmap::open {path:?} map: {e}"))?;
        Ok(ctx.fixture::<MmapTable>().insert(Mapping::Mapped(map)))
    })();
    res.into()
}

#[native]
#[effects()]
fn mmap_len<'gc>(ctx: Ctx<'gc>, handle: Mmap) -> i64 {
    ctx.fixture::<MmapTable>()
        .maps
        .borrow()
        .get(&handle.id)
        .map_or(0, |m| m.as_slice().len() as i64)
}

#[native]
#[effects()]
fn mmap_is_empty<'gc>(ctx: Ctx<'gc>, handle: Mmap) -> bool {
    ctx.fixture::<MmapTable>()
        .maps
        .borrow()
        .get(&handle.id)
        .is_none_or(|m| m.as_slice().is_empty())
}

#[native]
#[effects()]
fn mmap_byte_at<'gc>(ctx: Ctx<'gc>, handle: Mmap, index: i64) -> Option<i64> {
    if index < 0 {
        return None;
    }
    let idx = index as usize;
    ctx.fixture::<MmapTable>()
        .maps
        .borrow()
        .get(&handle.id)
        .and_then(|m| m.as_slice().get(idx).map(|&b| i64::from(b)))
}

#[native]
#[effects()]
fn mmap_find_byte<'gc>(ctx: Ctx<'gc>, handle: Mmap, byte: i64, start: i64) -> Option<i64> {
    let needle = u8::try_from(byte).ok()?;
    let maps = ctx.fixture::<MmapTable>().maps.borrow();
    let slice = maps.get(&handle.id)?.as_slice();
    let from = start.max(0) as usize;
    if from >= slice.len() {
        return None;
    }
    memchr(needle, &slice[from..]).map(|off| (from + off) as i64)
}

#[native]
#[effects()]
fn mmap_rfind_byte<'gc>(ctx: Ctx<'gc>, handle: Mmap, byte: i64, end_exclusive: i64) -> Option<i64> {
    let needle = u8::try_from(byte).ok()?;
    if end_exclusive <= 0 {
        return None;
    }
    let maps = ctx.fixture::<MmapTable>().maps.borrow();
    let slice = maps.get(&handle.id)?.as_slice();
    let end = (end_exclusive as usize).min(slice.len());
    memrchr(needle, &slice[..end]).map(|pos| pos as i64)
}

#[native]
#[effects()]
fn mmap_find_bytes<'gc>(
    ctx: Ctx<'gc>,
    handle: Mmap,
    needle: Bytes<'gc>,
    start: i64,
) -> Option<i64> {
    let maps = ctx.fixture::<MmapTable>().maps.borrow();
    let slice = maps.get(&handle.id)?.as_slice();
    let from = start.max(0) as usize;
    if from > slice.len() {
        return None;
    }
    let pat = needle.as_slice();
    if pat.is_empty() {
        return Some(from as i64);
    }
    memmem::find(&slice[from..], pat).map(|off| (from + off) as i64)
}

#[native]
#[effects()]
fn mmap_rfind_bytes<'gc>(
    ctx: Ctx<'gc>,
    handle: Mmap,
    needle: Bytes<'gc>,
    end_exclusive: i64,
) -> Option<i64> {
    if end_exclusive < 0 {
        return None;
    }
    let maps = ctx.fixture::<MmapTable>().maps.borrow();
    let slice = maps.get(&handle.id)?.as_slice();
    let end = (end_exclusive as usize).min(slice.len());
    let pat = needle.as_slice();
    if pat.is_empty() {
        return Some(end as i64);
    }
    memmem::rfind(&slice[..end], pat).map(|pos| pos as i64)
}

#[native]
#[effects()]
fn mmap_find_str<'gc>(ctx: Ctx<'gc>, handle: Mmap, needle: Str<'gc>, start: i64) -> Option<i64> {
    let maps = ctx.fixture::<MmapTable>().maps.borrow();
    let slice = maps.get(&handle.id)?.as_slice();
    let from = start.max(0) as usize;
    if from > slice.len() {
        return None;
    }
    let pat = needle.as_str().as_bytes();
    if pat.is_empty() {
        return Some(from as i64);
    }
    memmem::find(&slice[from..], pat).map(|off| (from + off) as i64)
}

#[native]
#[effects()]
fn mmap_rfind_str<'gc>(
    ctx: Ctx<'gc>,
    handle: Mmap,
    needle: Str<'gc>,
    end_exclusive: i64,
) -> Option<i64> {
    if end_exclusive < 0 {
        return None;
    }
    let maps = ctx.fixture::<MmapTable>().maps.borrow();
    let slice = maps.get(&handle.id)?.as_slice();
    let end = (end_exclusive as usize).min(slice.len());
    let pat = needle.as_str().as_bytes();
    if pat.is_empty() {
        return Some(end as i64);
    }
    memmem::rfind(&slice[..end], pat).map(|pos| pos as i64)
}

#[native]
#[effects()]
fn mmap_slice_bytes<'gc>(
    ctx: Ctx<'gc>,
    handle: Mmap,
    start: i64,
    len: i64,
) -> Raisable<Bytes<'gc>> {
    let res = (|| -> Result<Bytes<'gc>, String> {
        if start < 0 || len < 0 {
            return Err(format!(
                "Mmap::slice_bytes: start ({start}) and len ({len}) must be non-negative"
            ));
        }
        let req_len = len as usize;
        if req_len > MAX_SLICE_BYTES {
            return Err(format!(
                "Mmap::slice_bytes: requested length {req_len} exceeds cap {MAX_SLICE_BYTES}"
            ));
        }
        let maps = ctx.fixture::<MmapTable>().maps.borrow();
        let slice = maps
            .get(&handle.id)
            .ok_or_else(|| "Mmap::slice_bytes: mapping is closed".to_string())?
            .as_slice();
        let lo = (start as usize).min(slice.len());
        let hi = lo.saturating_add(req_len).min(slice.len());
        Ok(ctx.new_bytes(slice[lo..hi].to_vec()))
    })();
    res.into()
}

#[native]
#[effects()]
fn mmap_slice_utf8_lossy<'gc>(
    ctx: Ctx<'gc>,
    handle: Mmap,
    start: i64,
    len: i64,
) -> Raisable<String> {
    let res = (|| -> Result<String, String> {
        if start < 0 || len < 0 {
            return Err(format!(
                "Mmap::slice_utf8_lossy: start ({start}) and len ({len}) must be non-negative"
            ));
        }
        let req_len = len as usize;
        if req_len > MAX_SLICE_BYTES {
            return Err(format!(
                "Mmap::slice_utf8_lossy: requested length {req_len} exceeds cap {MAX_SLICE_BYTES}"
            ));
        }
        let maps = ctx.fixture::<MmapTable>().maps.borrow();
        let slice = maps
            .get(&handle.id)
            .ok_or_else(|| "Mmap::slice_utf8_lossy: mapping is closed".to_string())?
            .as_slice();
        let lo = (start as usize).min(slice.len());
        let hi = lo.saturating_add(req_len).min(slice.len());
        Ok(String::from_utf8_lossy(&slice[lo..hi]).into_owned())
    })();
    res.into()
}

#[native]
#[effects()]
fn mmap_close<'gc>(ctx: Ctx<'gc>, handle: Mmap) {
    ctx.fixture::<MmapTable>().maps.borrow_mut().remove(&handle.id);
}
