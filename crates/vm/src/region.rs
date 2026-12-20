//! Unboxed inline value structs ([`InlineStruct`]) and scoped bump-allocated
//! region arenas ([`RegionStack`], [`RegionRef`]).
//!
//! Together these eliminate `Gc<RefLock<InstanceData>>` heap boxes on hot paths:
//! - `value struct` types with up to 4 scalar fields (`int`, `float`, `bool`,
//!   `dec`, `null`) pack directly into [`InlineStruct`] inside `Val` with zero
//!   GC allocation, zero `RefLock` overhead, and copy-by-value semantics.
//! - Lexical `region r { ... }` blocks bump-allocate instances into `RegionStack`
//!   outside `gc-arena` and reclaim the entire region frame in O(1) on exit
//!   without tracing GC pressure.

use gc_arena::Collect;

use crate::val::{Fields, Val};

/// Maximum number of scalar fields stored inline inside [`InlineStruct`].
pub const INLINE_VALUE_FIELDS: usize = 4;

const TAG_NULL: u8 = 0;
const TAG_BOOL: u8 = 1;
const TAG_INT: u8 = 2;
const TAG_FLOAT: u8 = 3;
const TAG_DEC: u8 = 4;

/// Unboxed inline scalar-aggregate struct stored directly inside `Val`.
///
/// Layout (40 bytes, zero GC pointers, `Copy`):
/// - `meta`: bits `0..32` = `struct_id: u32`, bits `32..36` = `len: u8`,
///   bits `36..52` = four 4-bit scalar field tags.
/// - `fields`: raw 64-bit scalar payload per slot.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub struct InlineStruct {
    meta: u64,
    fields: [u64; INLINE_VALUE_FIELDS],
}

// SAFETY: `InlineStruct` holds only raw scalar bits and never contains GC handles.
unsafe impl<'gc> Collect<'gc> for InlineStruct {
    const NEEDS_TRACE: bool = false;
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, _cc: &mut T) {}
}

impl InlineStruct {
    #[inline]
    fn encode_scalar<'gc>(v: Val<'gc>) -> Option<(u8, u64)> {
        match v {
            Val::Null => Some((TAG_NULL, 0)),
            Val::Bool(b) => Some((TAG_BOOL, b as u64)),
            Val::Int(i) => Some((TAG_INT, i as u64)),
            Val::Float(f) => Some((TAG_FLOAT, f.to_bits())),
            Val::Dec(d) => Some((TAG_DEC, d.to_bits() as u64)),
            _ => None,
        }
    }

    #[inline]
    fn decode_scalar<'gc>(tag: u8, bits: u64) -> Val<'gc> {
        match tag {
            TAG_NULL => Val::Null,
            TAG_BOOL => Val::Bool(bits != 0),
            TAG_INT => Val::Int(bits as i64),
            TAG_FLOAT => Val::Float(f64::from_bits(bits)),
            TAG_DEC => Val::Dec(shared::dec::Dec::from_bits(bits as i64)),
            _ => Val::Null,
        }
    }

    /// Try to construct an inline unboxed struct from `fields`. Returns `None`
    /// if `fields.len() > INLINE_VALUE_FIELDS` or any field is non-scalar.
    #[inline]
    pub fn try_new<'gc>(struct_id: u32, vals: &[Val<'gc>]) -> Option<Self> {
        if vals.len() > INLINE_VALUE_FIELDS {
            return None;
        }
        let mut meta = (struct_id as u64) | ((vals.len() as u64) << 32);
        let mut fields = [0u64; INLINE_VALUE_FIELDS];
        for (i, &v) in vals.iter().enumerate() {
            let (tag, bits) = Self::encode_scalar(v)?;
            meta |= (tag as u64) << (36 + i * 4);
            fields[i] = bits;
        }
        Some(Self { meta, fields })
    }

    #[inline]
    pub fn struct_id(self) -> u32 {
        self.meta as u32
    }

    #[inline]
    pub fn raw_parts(self) -> (u64, [u64; INLINE_VALUE_FIELDS]) {
        (self.meta, self.fields)
    }

    #[inline]
    pub fn len(self) -> usize {
        ((self.meta >> 32) & 0xF) as usize
    }

    #[inline]
    pub fn is_empty(self) -> bool {
        self.len() == 0
    }

    #[inline]
    fn field_tag(self, slot: usize) -> u8 {
        ((self.meta >> (36 + slot * 4)) & 0xF) as u8
    }

    #[inline]
    pub fn get_field<'gc>(self, slot: usize) -> Val<'gc> {
        debug_assert!(slot < self.len());
        Self::decode_scalar(self.field_tag(slot), self.fields[slot])
    }

    /// Update one scalar field in place (value semantics on the copy).
    /// Returns `false` if `slot` is out of bounds or `val` is non-scalar.
    #[inline]
    pub fn try_set_field<'gc>(&mut self, slot: usize, val: Val<'gc>) -> bool {
        if slot >= self.len() {
            return false;
        }
        let Some((tag, bits)) = Self::encode_scalar(val) else {
            return false;
        };
        let shift = 36 + slot * 4;
        self.meta = (self.meta & !(0xFu64 << shift)) | ((tag as u64) << shift);
        self.fields[slot] = bits;
        true
    }

    pub fn to_vals<'gc>(self) -> Vec<Val<'gc>> {
        (0..self.len()).map(|i| self.get_field(i)).collect()
    }

    pub fn eq_values(self, other: Self) -> bool {
        if self.struct_id() != other.struct_id() || self.len() != other.len() {
            return false;
        }
        for i in 0..self.len() {
            let a: Val<'static> = self.get_field(i);
            let b: Val<'static> = other.get_field(i);
            if a != b {
                return false;
            }
        }
        true
    }
}

/// Compact 8-byte handle pointing to an entry inside the VM's [`RegionStack`].
///
/// The `generation` guards against use-after-exit bugs at runtime even in the
/// presence of unchecked host/FFI calls (static region escape analysis in
/// `mimas-solve` rejects escapes at compile time).
#[derive(Copy, Clone, Debug, PartialEq, Eq, Hash)]
pub struct RegionRef {
    pub generation: u32,
    pub slot: u32,
}

// SAFETY: `RegionRef` is two `u32` indices; the backing `RegionStack` traces live slots.
unsafe impl<'gc> Collect<'gc> for RegionRef {
    const NEEDS_TRACE: bool = false;
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, _cc: &mut T) {}
}

#[derive(Clone, Debug)]
pub struct RegionEntry<'gc> {
    pub generation: u32,
    pub struct_id: u32,
    pub fields: Fields<'gc>,
}

unsafe impl<'gc> Collect<'gc> for RegionEntry<'gc> {
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        cc.trace(&self.fields);
    }
}

/// Bump-allocated lexical region arena stack owned by `State`.
///
/// Entering a `region r { ... }` pushes the current `slots.len()` mark; exiting
/// truncates `slots` back to that mark in O(1) while retaining allocated buffer
/// capacity across loop iterations.
#[derive(Debug)]
pub struct RegionStack<'gc> {
    slots: Vec<RegionEntry<'gc>>,
    /// Each active region frame records `(base_slot_len, frame_generation)`.
    frames: Vec<(usize, u32)>,
    next_gen: u32,
    pub total_allocs: u64,
    pub total_resets: u64,
}

impl<'gc> Default for RegionStack<'gc> {
    fn default() -> Self {
        Self {
            slots: Vec::new(),
            frames: Vec::new(),
            next_gen: 1,
            total_allocs: 0,
            total_resets: 0,
        }
    }
}

unsafe impl<'gc> Collect<'gc> for RegionStack<'gc> {
    fn trace<T: gc_arena::collect::Trace<'gc>>(&self, cc: &mut T) {
        if !self.slots.is_empty() {
            cc.trace(&self.slots);
        }
    }
}

impl<'gc> RegionStack<'gc> {
    #[inline]
    pub fn is_active(&self) -> bool {
        !self.frames.is_empty()
    }

    #[inline]
    pub fn depth(&self) -> usize {
        self.frames.len()
    }

    #[inline]
    pub fn live_slots(&self) -> usize {
        self.slots.len()
    }

    #[inline]
    pub fn enter(&mut self) {
        let generation = self.next_gen;
        self.next_gen = self.next_gen.wrapping_add(1).max(1);
        self.frames.push((self.slots.len(), generation));
    }

    #[inline]
    pub fn exit(&mut self) {
        if let Some((mark, _)) = self.frames.pop() {
            self.slots.truncate(mark);
            self.total_resets = self.total_resets.wrapping_add(1);
        }
    }

    #[inline]
    pub fn alloc(&mut self, struct_id: u32, fields: Fields<'gc>) -> RegionRef {
        let generation = self.frames.last().map(|&(_, g)| g).unwrap_or(0);
        let slot = self.slots.len() as u32;
        self.slots.push(RegionEntry {
            generation,
            struct_id,
            fields,
        });
        self.total_allocs = self.total_allocs.wrapping_add(1);
        RegionRef { generation, slot }
    }

    #[inline]
    pub fn get(&self, r: RegionRef) -> Option<&RegionEntry<'gc>> {
        let entry = self.slots.get(r.slot as usize)?;
        (entry.generation == r.generation).then_some(entry)
    }

    #[inline]
    pub fn get_mut(&mut self, r: RegionRef) -> Option<&mut RegionEntry<'gc>> {
        let entry = self.slots.get_mut(r.slot as usize)?;
        (entry.generation == r.generation).then_some(entry)
    }

    pub fn clear(&mut self) {
        self.slots.clear();
        self.frames.clear();
    }
}
