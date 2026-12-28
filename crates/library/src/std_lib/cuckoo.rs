//! `std::cuckoo`: compact O(1) Cuckoo filter with 4-slot 8/16-bit non-zero
//! fingerprint buckets, partial-key XOR hashing, and atomic transactional kick
//! rollback on `Full` (zero lost victims, zero false negatives).

use std::cell::{Cell, RefCell};
use std::collections::HashMap;

use macros::{LinaEnum, native};
use vm::{Bytes, Ctx, Str, api::Api, conversion::Raisable};

const SLOTS_PER_BUCKET: usize = 4;
const MAX_KICKS_CAP: usize = 512;

/// Outcome of `CuckooFilter::insert` / `insert_bytes` / `insert_hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaEnum)]
pub enum InsertOutcome {
    Inserted,
    Full,
}

/// Outcome of `CuckooFilter::insert_unique` / `insert_unique_hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaEnum)]
pub enum UniqueInsertOutcome {
    Inserted,
    AlreadyPresent,
    Full,
}

/// Outcome of `CuckooFilter::delete` / `delete_bytes` / `delete_hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaEnum)]
pub enum DeleteOutcome {
    Removed,
    Absent,
}

/// Outcome of `CuckooFilter::insert_overwrite` / `insert_overwrite_hash`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, LinaEnum)]
pub enum OverwriteOutcome {
    Inserted,
    EvictedOne,
}

enum Slab {
    Bits8(Box<[u32]>),
    Bits16(Box<[u64]>),
}

impl Slab {
    fn new(fp_bits: u8, num_buckets: usize) -> Self {
        match fp_bits {
            8 => Self::Bits8(vec![0u32; num_buckets].into_boxed_slice()),
            _ => Self::Bits16(vec![0u64; num_buckets].into_boxed_slice()),
        }
    }

    #[inline]
    fn get_slot(&self, bucket: usize, slot: usize) -> u16 {
        match self {
            Self::Bits8(b) => ((b[bucket] >> (slot * 8)) & 0xff) as u16,
            Self::Bits16(b) => ((b[bucket] >> (slot * 16)) & 0xffff) as u16,
        }
    }

    #[inline]
    fn set_slot(&mut self, bucket: usize, slot: usize, fp: u16) {
        match self {
            Self::Bits8(b) => {
                let shift = slot * 8;
                let mask = !(0xffu32 << shift);
                b[bucket] = (b[bucket] & mask) | (((fp as u32) & 0xff) << shift);
            }
            Self::Bits16(b) => {
                let shift = slot * 16;
                let mask = !(0xffffu64 << shift);
                b[bucket] = (b[bucket] & mask) | (((fp as u64) & 0xffff) << shift);
            }
        }
    }

    #[inline]
    fn insert_into_empty(&mut self, bucket: usize, fp: u16) -> bool {
        for slot in 0..SLOTS_PER_BUCKET {
            if self.get_slot(bucket, slot) == 0 {
                self.set_slot(bucket, slot, fp);
                return true;
            }
        }
        false
    }

    #[inline]
    fn contains_in_bucket(&self, bucket: usize, fp: u16) -> bool {
        for slot in 0..SLOTS_PER_BUCKET {
            if self.get_slot(bucket, slot) == fp {
                return true;
            }
        }
        false
    }

    #[inline]
    fn remove_one_in_bucket(&mut self, bucket: usize, fp: u16) -> bool {
        for slot in 0..SLOTS_PER_BUCKET {
            if self.get_slot(bucket, slot) == fp {
                self.set_slot(bucket, slot, 0);
                return true;
            }
        }
        false
    }

    fn clear(&mut self) {
        match self {
            Self::Bits8(b) => b.fill(0),
            Self::Bits16(b) => b.fill(0),
        }
    }

    fn memory_bytes(&self) -> usize {
        match self {
            Self::Bits8(b) => b.len() * std::mem::size_of::<u32>(),
            Self::Bits16(b) => b.len() * std::mem::size_of::<u64>(),
        }
    }
}

struct CuckooInner {
    fp_bits: u8,
    max_kicks: usize,
    num_buckets: usize,
    bucket_mask: usize,
    count: usize,
    rng_state: u64,
    slab: Slab,
}

#[inline]
fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9e3779b97f4a7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d049bb133111eb);
    x ^ (x >> 31)
}

#[inline]
fn hash_bytes_u64(bytes: &[u8]) -> u64 {
    let mut h1: u64 = 0xcbf29ce484222325 ^ (bytes.len() as u64).wrapping_mul(0x9e3779b97f4a7c15);
    let mut chunks = bytes.chunks_exact(8);
    for chunk in &mut chunks {
        let w = u64::from_le_bytes(chunk.try_into().expect("8-byte chunk"));
        h1 ^= mix64(w);
        h1 = h1.rotate_left(27).wrapping_mul(0x9e3779b97f4a7c15);
    }
    let rem = chunks.remainder();
    if !rem.is_empty() {
        let mut tail = [0u8; 8];
        tail[..rem.len()].copy_from_slice(rem);
        let w = u64::from_le_bytes(tail);
        h1 ^= mix64(w ^ ((rem.len() as u64) << 56));
    }
    mix64(h1 ^ (bytes.len() as u64))
}

impl CuckooInner {
    fn new(min_items: i64, fp_bits: i64, max_kicks: i64, seed: i64) -> Result<Self, String> {
        if min_items <= 0 {
            return Err(format!(
                "std::cuckoo::with_capacity: min_items must be > 0, got {min_items}"
            ));
        }
        if fp_bits != 8 && fp_bits != 16 {
            return Err(format!(
                "std::cuckoo::with_capacity: fp_bits must be 8 or 16, got {fp_bits}"
            ));
        }
        if !(1..=MAX_KICKS_CAP as i64).contains(&max_kicks) {
            return Err(format!(
                "std::cuckoo::with_capacity: max_kicks must be in 1..={MAX_KICKS_CAP}, got {max_kicks}"
            ));
        }
        // Target 95% max occupancy across 4-slot buckets, rounded to next power of 2 (min 2).
        let raw_buckets = ((min_items as f64) / (SLOTS_PER_BUCKET as f64 * 0.95)).ceil() as usize;
        let num_buckets = raw_buckets
            .max(2)
            .checked_next_power_of_two()
            .ok_or_else(|| format!("std::cuckoo::with_capacity: capacity {min_items} overflows"))?;
        let slab = Slab::new(fp_bits as u8, num_buckets);
        let rng_state = if seed == 0 {
            0x517cc1b727220a95u64
        } else {
            seed as u64
        };
        Ok(Self {
            fp_bits: fp_bits as u8,
            max_kicks: max_kicks as usize,
            num_buckets,
            bucket_mask: num_buckets - 1,
            count: 0,
            rng_state,
            slab,
        })
    }

    #[inline]
    fn next_rng(&mut self) -> u64 {
        self.rng_state = self.rng_state.wrapping_add(0x9e3779b97f4a7c15);
        mix64(self.rng_state)
    }

    #[inline]
    fn fp_and_buckets(&self, hash64: u64) -> (u16, usize, usize) {
        let max_fp: u64 = (1u64 << self.fp_bits) - 1;
        let fp = (((hash64 >> 32) % max_fp) + 1) as u16;
        let i1 = (hash64 as usize) & self.bucket_mask;
        let i2 = self.alt_bucket(i1, fp);
        (fp, i1, i2)
    }

    #[inline]
    fn alt_bucket(&self, bucket: usize, fp: u16) -> usize {
        // Odd offset guarantees `b2 != b1` for every fingerprint on any
        // power-of-two table (`num_buckets >= 2`) while staying self-inverse.
        (bucket ^ ((mix64(fp as u64) as usize) | 1)) & self.bucket_mask
    }

    #[inline]
    fn contains_hash(&self, hash64: u64) -> bool {
        let (fp, i1, i2) = self.fp_and_buckets(hash64);
        self.slab.contains_in_bucket(i1, fp) || self.slab.contains_in_bucket(i2, fp)
    }

    #[inline]
    fn insert_hash(&mut self, hash64: u64) -> InsertOutcome {
        let (fp, i1, i2) = self.fp_and_buckets(hash64);
        if self.slab.insert_into_empty(i1, fp) || self.slab.insert_into_empty(i2, fp) {
            self.count += 1;
            return InsertOutcome::Inserted;
        }
        let saved_rng = self.rng_state;
        let mut cur_bucket = if (self.next_rng() & 1) == 0 { i1 } else { i2 };
        let mut cur_fp = fp;
        let mut undo = [(0usize, 0u8, 0u16); MAX_KICKS_CAP];

        for k in 0..self.max_kicks {
            let slot = (self.next_rng() & 3) as usize;
            let evicted = self.slab.get_slot(cur_bucket, slot);
            undo[k] = (cur_bucket, slot as u8, evicted);
            self.slab.set_slot(cur_bucket, slot, cur_fp);
            cur_fp = evicted;
            cur_bucket = self.alt_bucket(cur_bucket, cur_fp);
            if self.slab.insert_into_empty(cur_bucket, cur_fp) {
                self.count += 1;
                return InsertOutcome::Inserted;
            }
        }

        // Exact LIFO transactional rollback via stack undo log: zero lost victims,
        // zero false negatives, zero heap allocation.
        for k in (0..self.max_kicks).rev() {
            let (bucket, slot, prev_fp) = undo[k];
            self.slab.set_slot(bucket, slot as usize, prev_fp);
        }
        self.rng_state = saved_rng;
        InsertOutcome::Full
    }

    #[inline]
    fn insert_unique_hash(&mut self, hash64: u64) -> UniqueInsertOutcome {
        if self.contains_hash(hash64) {
            return UniqueInsertOutcome::AlreadyPresent;
        }
        match self.insert_hash(hash64) {
            InsertOutcome::Inserted => UniqueInsertOutcome::Inserted,
            InsertOutcome::Full => UniqueInsertOutcome::Full,
        }
    }

    #[inline]
    fn insert_overwrite_hash(&mut self, hash64: u64) -> OverwriteOutcome {
        let (fp, i1, i2) = self.fp_and_buckets(hash64);
        if self.slab.insert_into_empty(i1, fp) || self.slab.insert_into_empty(i2, fp) {
            self.count += 1;
            return OverwriteOutcome::Inserted;
        }
        let mut cur_bucket = if (self.next_rng() & 1) == 0 { i1 } else { i2 };
        let mut cur_fp = fp;
        for _ in 0..self.max_kicks {
            let slot = (self.next_rng() & 3) as usize;
            let evicted = self.slab.get_slot(cur_bucket, slot);
            self.slab.set_slot(cur_bucket, slot, cur_fp);
            cur_fp = evicted;
            cur_bucket = self.alt_bucket(cur_bucket, cur_fp);
            if self.slab.insert_into_empty(cur_bucket, cur_fp) {
                self.count += 1;
                return OverwriteOutcome::Inserted;
            }
        }
        OverwriteOutcome::EvictedOne
    }

    #[inline]
    fn delete_hash(&mut self, hash64: u64) -> DeleteOutcome {
        let (fp, i1, i2) = self.fp_and_buckets(hash64);
        if self.slab.remove_one_in_bucket(i1, fp) || self.slab.remove_one_in_bucket(i2, fp) {
            self.count = self.count.saturating_sub(1);
            DeleteOutcome::Removed
        } else {
            DeleteOutcome::Absent
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.slab.clear();
        self.count = 0;
    }

    #[inline]
    fn capacity(&self) -> usize {
        self.num_buckets * SLOTS_PER_BUCKET
    }
}

#[derive(Default)]
struct CuckooTable {
    next_id: Cell<i64>,
    filters: RefCell<HashMap<i64, CuckooInner>>,
}

impl CuckooTable {
    fn insert(&self, inner: CuckooInner) -> i64 {
        let id = self.next_id.get() + 1;
        self.next_id.set(id);
        self.filters.borrow_mut().insert(id, inner);
        id
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::__cuckoo");
    m.add_adt::<InsertOutcome>();
    m.add_adt::<UniqueInsertOutcome>();
    m.add_adt::<DeleteOutcome>();
    m.add_adt::<OverwriteOutcome>();
    m.add(hash_str);
    m.add(hash_bytes);
    m.add(cuckoo_new);
    m.add(cuckoo_insert_str);
    m.add(cuckoo_insert_bytes);
    m.add(cuckoo_insert_hash);
    m.add(cuckoo_insert_unique_str);
    m.add(cuckoo_insert_unique_hash);
    m.add(cuckoo_insert_overwrite_str);
    m.add(cuckoo_insert_overwrite_hash);
    m.add(cuckoo_contains_str);
    m.add(cuckoo_contains_bytes);
    m.add(cuckoo_contains_hash);
    m.add(cuckoo_delete_str);
    m.add(cuckoo_delete_bytes);
    m.add(cuckoo_delete_hash);
    m.add(cuckoo_clear);
    m.add(cuckoo_len);
    m.add(cuckoo_capacity);
    m.add(cuckoo_bucket_count);
    m.add(cuckoo_memory_bytes);
    m.add(cuckoo_load_factor);
    m.add(cuckoo_drop);
}

#[native]
#[effects()]
fn hash_str<'gc>(item: Str<'gc>) -> i64 {
    hash_bytes_u64(item.as_str().as_bytes()) as i64
}

#[native]
#[effects()]
fn hash_bytes<'gc>(item: Bytes<'gc>) -> i64 {
    hash_bytes_u64(item.as_slice()) as i64
}

#[native]
#[effects()]
fn cuckoo_new<'gc>(
    ctx: Ctx<'gc>,
    min_items: i64,
    fp_bits: i64,
    max_kicks: i64,
    seed: i64,
) -> Raisable<i64> {
    CuckooInner::new(min_items, fp_bits, max_kicks, seed)
        .map(|inner| ctx.fixture::<CuckooTable>().insert(inner))
        .into()
}

#[native]
#[effects()]
fn cuckoo_insert_str<'gc>(ctx: Ctx<'gc>, id: i64, item: Str<'gc>) -> InsertOutcome {
    let h = hash_bytes_u64(item.as_str().as_bytes());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(InsertOutcome::Full, |f| f.insert_hash(h))
}

#[native]
#[effects()]
fn cuckoo_insert_bytes<'gc>(ctx: Ctx<'gc>, id: i64, item: Bytes<'gc>) -> InsertOutcome {
    let h = hash_bytes_u64(item.as_slice());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(InsertOutcome::Full, |f| f.insert_hash(h))
}

#[native]
#[effects()]
fn cuckoo_insert_hash<'gc>(ctx: Ctx<'gc>, id: i64, hash64: i64) -> InsertOutcome {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(InsertOutcome::Full, |f| f.insert_hash(hash64 as u64))
}

#[native]
#[effects()]
fn cuckoo_insert_unique_str<'gc>(ctx: Ctx<'gc>, id: i64, item: Str<'gc>) -> UniqueInsertOutcome {
    let h = hash_bytes_u64(item.as_str().as_bytes());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(UniqueInsertOutcome::Full, |f| f.insert_unique_hash(h))
}

#[native]
#[effects()]
fn cuckoo_insert_unique_hash<'gc>(ctx: Ctx<'gc>, id: i64, hash64: i64) -> UniqueInsertOutcome {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(UniqueInsertOutcome::Full, |f| {
            f.insert_unique_hash(hash64 as u64)
        })
}

#[native]
#[effects()]
fn cuckoo_insert_overwrite_str<'gc>(ctx: Ctx<'gc>, id: i64, item: Str<'gc>) -> OverwriteOutcome {
    let h = hash_bytes_u64(item.as_str().as_bytes());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(OverwriteOutcome::EvictedOne, |f| {
            f.insert_overwrite_hash(h)
        })
}

#[native]
#[effects()]
fn cuckoo_insert_overwrite_hash<'gc>(ctx: Ctx<'gc>, id: i64, hash64: i64) -> OverwriteOutcome {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(OverwriteOutcome::EvictedOne, |f| {
            f.insert_overwrite_hash(hash64 as u64)
        })
}

#[native]
#[effects()]
fn cuckoo_contains_str<'gc>(ctx: Ctx<'gc>, id: i64, item: Str<'gc>) -> bool {
    let h = hash_bytes_u64(item.as_str().as_bytes());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .is_some_and(|f| f.contains_hash(h))
}

#[native]
#[effects()]
fn cuckoo_contains_bytes<'gc>(ctx: Ctx<'gc>, id: i64, item: Bytes<'gc>) -> bool {
    let h = hash_bytes_u64(item.as_slice());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .is_some_and(|f| f.contains_hash(h))
}

#[native]
#[effects()]
fn cuckoo_contains_hash<'gc>(ctx: Ctx<'gc>, id: i64, hash64: i64) -> bool {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .is_some_and(|f| f.contains_hash(hash64 as u64))
}

#[native]
#[effects()]
fn cuckoo_delete_str<'gc>(ctx: Ctx<'gc>, id: i64, item: Str<'gc>) -> DeleteOutcome {
    let h = hash_bytes_u64(item.as_str().as_bytes());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(DeleteOutcome::Absent, |f| f.delete_hash(h))
}

#[native]
#[effects()]
fn cuckoo_delete_bytes<'gc>(ctx: Ctx<'gc>, id: i64, item: Bytes<'gc>) -> DeleteOutcome {
    let h = hash_bytes_u64(item.as_slice());
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(DeleteOutcome::Absent, |f| f.delete_hash(h))
}

#[native]
#[effects()]
fn cuckoo_delete_hash<'gc>(ctx: Ctx<'gc>, id: i64, hash64: i64) -> DeleteOutcome {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow_mut()
        .get_mut(&id)
        .map_or(DeleteOutcome::Absent, |f| f.delete_hash(hash64 as u64))
}

#[native]
#[effects()]
fn cuckoo_clear<'gc>(ctx: Ctx<'gc>, id: i64) {
    if let Some(f) = ctx.fixture::<CuckooTable>().filters.borrow_mut().get_mut(&id) {
        f.clear();
    }
}

#[native]
#[effects()]
fn cuckoo_len<'gc>(ctx: Ctx<'gc>, id: i64) -> i64 {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .map_or(0, |f| f.count as i64)
}

#[native]
#[effects()]
fn cuckoo_capacity<'gc>(ctx: Ctx<'gc>, id: i64) -> i64 {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .map_or(0, |f| f.capacity() as i64)
}

#[native]
#[effects()]
fn cuckoo_bucket_count<'gc>(ctx: Ctx<'gc>, id: i64) -> i64 {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .map_or(0, |f| f.num_buckets as i64)
}

#[native]
#[effects()]
fn cuckoo_memory_bytes<'gc>(ctx: Ctx<'gc>, id: i64) -> i64 {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .map_or(0, |f| f.slab.memory_bytes() as i64)
}

#[native]
#[effects()]
fn cuckoo_load_factor<'gc>(ctx: Ctx<'gc>, id: i64) -> f64 {
    ctx.fixture::<CuckooTable>()
        .filters
        .borrow()
        .get(&id)
        .map_or(0.0, |f| (f.count as f64) / (f.capacity() as f64))
}

#[native]
#[effects()]
fn cuckoo_drop<'gc>(ctx: Ctx<'gc>, id: i64) {
    ctx.fixture::<CuckooTable>().filters.borrow_mut().remove(&id);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn snapshot_slab(slab: &Slab) -> Vec<u64> {
        match slab {
            Slab::Bits8(b) => b.iter().map(|&w| w as u64).collect(),
            Slab::Bits16(b) => b.to_vec(),
        }
    }

    #[test]
    fn alt_bucket_never_self_aliases_and_is_involution() {
        for &min_items in &[4i64, 16, 64, 512, 4096] {
            let f = CuckooInner::new(min_items, 16, 500, 1).expect("filter");
            for fp in 1u16..=u16::MAX {
                for b1 in [0usize, 1, f.num_buckets - 1] {
                    let b2 = f.alt_bucket(b1, fp);
                    assert_ne!(
                        b1, b2,
                        "self-alias for num_buckets={} b1={} fp={}",
                        f.num_buckets, b1, fp
                    );
                    assert_eq!(
                        f.alt_bucket(b2, fp),
                        b1,
                        "involution broken for num_buckets={} b1={} fp={}",
                        f.num_buckets,
                        b1,
                        fp
                    );
                }
            }
        }
    }

    #[test]
    fn atomic_500_kick_rollback_leaves_zero_lost_keys() {
        for &fp_bits in &[8i64, 16i64] {
            let mut f = CuckooInner::new(64, fp_bits, 500, 7).expect("filter");
            let mut inserted = Vec::new();
            let mut saw_full = false;
            for i in 0u64..400 {
                let h = mix64(i.wrapping_mul(0x9e3779b97f4a7c15) ^ (fp_bits as u64));
                let before_slab = snapshot_slab(&f.slab);
                let before_count = f.count;
                match f.insert_hash(h) {
                    InsertOutcome::Inserted => {
                        inserted.push(h);
                        assert_eq!(f.count, before_count + 1);
                    }
                    InsertOutcome::Full => {
                        saw_full = true;
                        assert_eq!(f.count, before_count, "count mutated on Full");
                        assert_eq!(
                            snapshot_slab(&f.slab),
                            before_slab,
                            "slab mutated after Full rollback (fp_bits={fp_bits})"
                        );
                        for &k in &inserted {
                            assert!(
                                f.contains_hash(k),
                                "lost previously inserted key after Full rollback (fp_bits={fp_bits})"
                            );
                        }
                        break;
                    }
                }
            }
            assert!(saw_full, "expected table to hit Full (fp_bits={fp_bits})");
            assert!(!inserted.is_empty());
        }
    }

    #[test]
    fn delete_removes_single_multiset_copy() {
        let mut f = CuckooInner::new(64, 16, 500, 42).expect("filter");
        let h = hash_bytes_u64(b"duplicate-key");
        assert_eq!(f.insert_hash(h), InsertOutcome::Inserted);
        assert_eq!(f.insert_hash(h), InsertOutcome::Inserted);
        assert_eq!(f.count, 2);
        assert_eq!(f.delete_hash(h), DeleteOutcome::Removed);
        assert_eq!(f.count, 1);
        assert!(f.contains_hash(h));
        assert_eq!(f.delete_hash(h), DeleteOutcome::Removed);
        assert_eq!(f.count, 0);
        assert!(!f.contains_hash(h));
        assert_eq!(f.delete_hash(h), DeleteOutcome::Absent);
    }
}
