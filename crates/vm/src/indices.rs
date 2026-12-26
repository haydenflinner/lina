//! Index vectors keep numeric lanes out of Val during gather and scatter.
use crate::{ArrayStore as Store, Ctx, RtErr, RtResult, Val};

impl<'gc> Ctx<'gc> {
    // r[impl lina.array.reflected]
    // A width hint may reserve more space. It never truncates a value.
    pub fn column(self, xs: Val<'gc>, bits: i64) -> Val<'gc> {
        let (Val::IntArray(a) | Val::FloatArray(a)) = xs else { return xs };
        let s = a.0.borrow();
        match &*s {
            Store::Floats(v) if bits <= 32 && v.iter().all(|&x| (x as f32 as f64).to_bits() == x.to_bits()) =>
                Val::FloatArray(self.new_store(Store::F32(v.iter().map(|&x| x as f32).collect()))),
            Store::Ints(v) if bits <= 32 && v.iter().all(|&x| i32::try_from(x).is_ok()) =>
                Val::IntArray(self.new_store(Store::I32(v.iter().map(|&x| x as i32).collect()))),
            Store::U8(_) | Store::U16(_) | Store::U32(_) if bits > xs.column_bits() => {
                let values = (0..s.len()).map(|i| s.integer(i).unwrap());
                let dest = match bits {
                    ..=16 => Store::U16(values.map(|x| x as u16).collect()),
                    ..=32 => Store::U32(values.map(|x| x as u32).collect()),
                    _ => {
                        self.charge(s.len()*8);
                        Store::Ints(values.collect())
                    }
                };
                Val::IntArray(self.new_store(dest))
            }
            _ => xs,
        }
    }

    pub fn index_range(self, n: usize) -> Val<'gc> {
        Val::IntArray(self.new_store(Store::Range(n)))
    }

    // r[impl lina.array.view]
    pub fn strided(self, xs: Val<'gc>, start: usize, end: usize, step: usize) -> Val<'gc> {
        let len = xs.seq_len().unwrap();
        let end = end.min(len);
        if start >= end {
            return self.new_seq();
        }
        let count = (end - start).div_ceil(step);
        if let Val::IntArray(a) | Val::FloatArray(a) = xs
            && let Ok(mut s) = a.0.try_borrow_mut(&self)
            && !matches!(*s, Store::Vals(_))
        {
            let (base, off, stride) = match &*s {
                Store::View(b, o, d, _) => (*b, *o, *d),
                _ => {
                    let base = self.new_store(std::mem::replace(&mut *s, Store::Empty));
                    *s = Store::View(base, 0, 1, len);
                    (base, 0, 1)
                }
            };
            let d = if count == 1 { 1 } else { stride * step };
            let view = self.new_store(Store::View(base, off + start * stride, d, count));
            return if matches!(xs, Val::FloatArray(_)) {
                Val::FloatArray(view)
            } else {
                Val::IntArray(view)
            };
        }
        self.array_val(
            (start..end)
                .step_by(step)
                .map(|i| xs.seq_get(i).unwrap())
                .collect(),
        )
    }
}

impl Val<'_> {
    pub fn column_bits(self) -> i64 {
        let (Self::IntArray(a) | Self::FloatArray(a)) = self else { return 0 };
        match &*a.0.borrow() {
            Store::Bits(..) => 1,
            Store::U8(_) => 8,
            Store::U16(_) => 16,
            Store::I32(_) | Store::U32(_) | Store::F32(_) => 32,
            Store::Ints(_) | Store::Floats(_) => 64,
            _ => 0,
        }
    }
}

impl<'gc> Store<'gc> {
    #[inline]
    pub(crate) fn detach(&mut self, ctx: Ctx<'gc>) {
        if matches!(self, Self::I32(_) | Self::F32(_) | Self::Range(_) | Self::View(..)) {
            self.detach_slow(ctx);
        }
    }

    #[cold]
    #[inline(never)]
    fn detach_slow(&mut self, ctx: Ctx<'gc>) {
        let copy = ctx.array_val(self.to_vals());
        let (Val::IntArray(a) | Val::FloatArray(a)) = copy else {
            unreachable!()
        };
        *self = std::mem::replace(&mut *a.0.borrow_mut(&ctx), Self::Empty);
    }
    pub fn integers(v: Vec<i64>) -> Self {
        let max = v
            .iter()
            .copied()
            .map(|i| i as u64)
            .max()
            .unwrap_or(u64::MAX);
        match max {
            0..=255 => Self::U8(v.into_iter().map(|x| x as u8).collect()),
            256..=65535 => Self::U16(v.into_iter().map(|x| x as u16).collect()),
            65536..=4294967295 => Self::U32(v.into_iter().map(|x| x as u32).collect()),
            _ => Self::Ints(v),
        }
    }

    #[inline]
    pub fn integer(&self, i: usize) -> Option<i64> {
        match self {
            Self::Range(n) if i < *n => Some(i as i64),
            Self::View(b, o, d, n) if i < *n => b.0.borrow().integer(o + i * d),
            Self::Ints(v) => v.get(i).copied(),
            Self::U8(v) => v.get(i).copied().map(i64::from),
            Self::U16(v) => v.get(i).copied().map(i64::from),
            Self::I32(v) => v.get(i).copied().map(i64::from),
            Self::U32(v) => v.get(i).copied().map(i64::from),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn real(&self, i: usize) -> Option<f64> {
        match self {
            Self::F32(v) => v.get(i).copied().map(f64::from),
            Self::Floats(v) => v.get(i).copied(),
            Self::View(b, o, d, n) if i < *n => b.0.borrow().real(o + i * d),
            _ => None,
        }
    }

    #[inline]
    pub(crate) fn push_int(&mut self, x: i64) {
        match self {
            Self::U8(v) if u8::try_from(x).is_ok() => v.push(x as u8),
            Self::U16(v) if u16::try_from(x).is_ok() => v.push(x as u16),
            Self::U32(v) if u32::try_from(x).is_ok() => v.push(x as u32),
            _ => {
                // Include the new value when selecting the next width. Each
                // buffer changes width at most three times as it grows.
                let mut v = Vec::with_capacity(self.len() + 1);
                v.extend((0..self.len()).map(|i| self.integer(i).unwrap()));
                v.push(x);
                *self = Self::integers(v);
            }
        }
    }

    pub fn widen(&mut self) {
        if matches!(self, Self::U8(_) | Self::U16(_) | Self::U32(_)) {
            *self = Self::Ints((0..self.len()).map(|i| self.integer(i).unwrap()).collect());
        }
    }

    #[inline]
    pub(crate) fn write_int(&mut self, i: usize, x: i64) {
        match self {
            Self::U8(v) if u8::try_from(x).is_ok() => v[i] = x as u8,
            Self::U16(v) if u16::try_from(x).is_ok() => v[i] = x as u16,
            Self::U32(v) if u32::try_from(x).is_ok() => v[i] = x as u32,
            _ => {
                self.widen();
                let Self::Ints(v) = self else { unreachable!() };
                v[i] = x;
            }
        }
    }
}

pub(crate) fn mismatch() -> RtErr {
    RtErr::Custom("index and value lengths differ".into())
}

// Visit rows in source order. Bits stores zero-fill unused high bits.
fn visit_mask(words: &[u64], mut visit: impl FnMut(usize)) {
    for (chunk, &bits) in words.iter().enumerate() {
        let mut word = bits;
        while word != 0 {
            visit(chunk * 64 + word.trailing_zeros() as usize);
            word &= word - 1;
        }
    }
}

fn positions<'gc>(idx: Val<'gc>, len: usize) -> RtResult<Vec<usize>> {
    let n = idx.seq_len().ok_or_else(mismatch)?;
    let mut out = Vec::with_capacity(n);
    if let Val::IntArray(a) | Val::FloatArray(a) = idx {
        let s = a.0.borrow();
        if let Store::Bits(words, count) = &*s {
            if *count != len {
                return Err(mismatch());
            }
            visit_mask(words, |i| out.push(i));
            return Ok(out);
        }
        if s.integer(0).is_some() {
            for i in 0..n {
                let p =
                    usize::try_from(s.integer(i).unwrap()).map_err(|_| RtErr::IndexOutOfBounds)?;
                if p >= len {
                    return Err(RtErr::IndexOutOfBounds);
                }
                out.push(p);
            }
            return Ok(out);
        }
    }
    for i in 0..n {
        match idx.seq_get(i) {
            Some(Val::Bool(b)) if n == len => {
                if b {
                    out.push(i);
                }
            }
            Some(Val::Bool(_)) => return Err(mismatch()),
            Some(Val::Int(p)) if p >= 0 && p < len as i64 => out.push(p as usize),
            _ => return Err(RtErr::IndexOutOfBounds),
        }
    }
    Ok(out)
}

fn gather_slice<T: Copy, I: Copy + TryInto<usize>>(xs: &[T], ids: &[I]) -> RtResult<Vec<T>> {
    let mut result = Vec::with_capacity(ids.len());
    for &idx in ids {
        let i = idx.try_into().map_err(|_| RtErr::IndexOutOfBounds)?;
        result.push(*xs.get(i).ok_or(RtErr::IndexOutOfBounds)?);
    }
    Ok(result)
}

// r[impl lina.array.indices]
pub fn gather<'gc>(ctx: Ctx<'gc>, xs: Val<'gc>, idx: Val<'gc>) -> RtResult<Val<'gc>> {
    let n = xs.seq_len().ok_or_else(mismatch)?;
    if let (Val::IntArray(a) | Val::FloatArray(a), Val::IntArray(b) | Val::FloatArray(b)) =
        (xs, idx)
    {
        let (s, k) = (a.0.borrow(), b.0.borrow());
        // A parent vector often indexes itself. Hoist both store checks
        // above this loop so the hot path is a single checked load.
        macro_rules! gather_from {
            ($ids:expr) => {
                match &*s {
                    Store::Ints(xs) => {
                        return Ok(Val::IntArray(ctx.new_int_array(gather_slice(xs, $ids)?)))
                    }
                    Store::Floats(xs) => {
                        return Ok(Val::FloatArray(
                            ctx.new_float_array(gather_slice(xs, $ids)?),
                        ))
                    }
                    Store::U8(xs) => {
                        return Ok(Val::IntArray(
                            ctx.new_store(Store::U8(gather_slice(xs, $ids)?)),
                        ))
                    }
                    Store::U16(xs) => {
                        return Ok(Val::IntArray(
                            ctx.new_store(Store::U16(gather_slice(xs, $ids)?)),
                        ))
                    }
                    Store::U32(xs) => {
                        return Ok(Val::IntArray(
                            ctx.new_store(Store::U32(gather_slice(xs, $ids)?)),
                        ))
                    }
                    _ => {}
                }
            };
        }
        ctx.check_alloc_n(k.len(), 8)?;
        // r[impl lina.array.mask]
        // Gather packed masks straight into the result, without reserving
        // a usize per input row. Keep the same widening as positions().
        if let Store::Bits(words, count) = &*k {
            if *count != n {
                return Err(mismatch());
            }
            let capacity = || words.iter().map(|w| w.count_ones() as usize).sum();
            if s.integer(0).is_some() {
                let mut out = Vec::with_capacity(capacity());
                visit_mask(words, |i| out.push(s.integer(i).unwrap()));
                return Ok(Val::IntArray(ctx.new_int_array(out)));
            }
            if s.real(0).is_some() {
                let mut out = Vec::with_capacity(capacity());
                visit_mask(words, |i| out.push(s.real(i).unwrap()));
                return Ok(Val::FloatArray(ctx.new_float_array(out)));
            }
        }
        match &*k {
            Store::Ints(ids) => gather_from!(ids),
            Store::U8(ids) => gather_from!(ids),
            Store::U16(ids) => gather_from!(ids),
            Store::U32(ids) => gather_from!(ids),
            _ => {}
        }
        if k.integer(0).is_some() {
            let indices = (0..k.len()).map(|i| {
                let p = k.integer(i).unwrap();
                if p < 0 || p >= n as i64 {
                    Err(RtErr::IndexOutOfBounds)
                } else {
                    Ok(p as usize)
                }
            });
            if let Store::Floats(v) = &*s {
                return Ok(Val::FloatArray(ctx.new_float_array(
                    indices.map(|i| Ok(v[i?])).collect::<RtResult<_>>()?,
                )));
            }
            if s.integer(0).is_some() {
                return Ok(Val::IntArray(
                    ctx.new_int_array(
                        indices
                            .map(|i| Ok(s.integer(i?).unwrap()))
                            .collect::<RtResult<_>>()?,
                    ),
                ));
            }
        }
    }
    let pos = positions(idx, n)?;
    if let Val::IntArray(a) | Val::FloatArray(a) = xs {
        let s = a.0.borrow();
        if s.integer(0).is_some() {
            return Ok(Val::IntArray(ctx.new_int_array(
                pos.iter().map(|&i| s.integer(i).unwrap()).collect(),
            )));
        }
        if s.real(0).is_some() {
            return Ok(Val::FloatArray(ctx.new_float_array(
                pos.iter().map(|&i| s.real(i).unwrap()).collect(),
            )));
        }
    }
    Ok(ctx.array_val(pos.into_iter().map(|p| xs.seq_get(p).unwrap()).collect()))
}

// A pair of 64-bit lanes fits a 128-bit register. A fixed block size
// lets LLVM vectorize both native and SIMD-enabled WASM builds. Handle
// an incomplete final block without reading beyond the buffer.
#[inline]
fn add_lanes<T: Copy, const WIDTH: usize>(out: &mut [T], input: &[T], add: impl Fn(T, T) -> T) {
    let (dst, remainder) = out.as_chunks_mut::<WIDTH>();
    let (src, tail) = input.as_chunks::<WIDTH>();
    for (block, values) in dst.iter_mut().zip(src) {
        for lane in 0..WIDTH {
            block[lane] = add(block[lane], values[lane]);
        }
    }
    for (v, &x) in remainder.iter_mut().zip(tail) {
        *v = add(*v, x);
    }
}

// r[impl lina.array.scatter]
pub fn scatter<'gc>(
    ctx: Ctx<'gc>,
    xs: Val<'gc>,
    idx: Val<'gc>,
    rhs: Val<'gc>,
    add: bool,
) -> RtResult<()> {
    let len = xs.seq_len().ok_or_else(mismatch)?;
    // A full range cannot repeat an index. Update the destination
    // in place without allocating an auxiliary position vector.
    if let (
        Val::IntArray(k),
        Val::IntArray(a) | Val::FloatArray(a),
        Val::IntArray(b) | Val::FloatArray(b),
    ) = (idx, xs, rhs)
        && matches!(*k.0.borrow(), Store::Range(n) if n == len)
        && rhs.seq_len() == Some(len)
        && !gc_arena::Gc::ptr_eq(a.0, b.0)
        && !gc_arena::Gc::ptr_eq(a.0, k.0)
    {
        let src = b.0.borrow();
        let mut dst = a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
        dst.detach(ctx);
        match (&mut *dst, &*src) {
            (Store::Floats(v), Store::Floats(w)) => {
                if add {
                    add_lanes::<_, 2>(v, w, |x, y| x + y);
                } else {
                    v.copy_from_slice(w);
                }
                return Ok(());
            }
            (Store::Ints(v), Store::Ints(w)) => {
                if add {
                    add_lanes::<_, 2>(v, w, i64::wrapping_add);
                } else {
                    v.copy_from_slice(w);
                }
                return Ok(());
            }
            _ => {}
        }
    }
    let pos = positions(idx, len)?;
    if rhs.seq_len() != Some(pos.len()) {
        return Err(mismatch());
    }
    if pos.is_empty() {
        return Ok(());
    }
    if let (Val::IntArray(a) | Val::FloatArray(a), Val::IntArray(b) | Val::FloatArray(b)) =
        (xs, rhs)
    {
        if gc_arena::Gc::ptr_eq(a.0, b.0) {
            let copy = match &*b.0.borrow() {
                Store::Ints(v) => Val::IntArray(ctx.new_int_array(v.clone())),
                Store::Floats(v) => Val::FloatArray(ctx.new_float_array(v.clone())),
                other => ctx.array_val(other.to_vals()),
            };
            return scatter(ctx, xs, idx, copy, add);
        }
        let src = b.0.borrow();
        let mut dst = a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
        dst.detach(ctx);
        if src.integer(0).is_some() && dst.integer(0).is_some() {
            for (i, p) in pos.into_iter().enumerate() {
                let x = src.integer(i).unwrap();
                let result = if add {
                    dst.integer(p).unwrap().wrapping_add(x)
                } else {
                    x
                };
                dst.write_int(p, result);
            }
            return Ok(());
        }
        if let (Store::Floats(v), Store::Floats(w)) = (&mut *dst, &*src) {
            for (p, &x) in pos.into_iter().zip(w) {
                if add {
                    v[p] += x;
                } else {
                    v[p] = x;
                }
            }
            return Ok(());
        }
    }
    let vals: Vec<_> = (0..pos.len()).map(|i| rhs.seq_get(i).unwrap()).collect();
    for (p, x) in pos.into_iter().zip(vals) {
        let v = if add {
            match (xs.seq_get(p), x) {
                (Some(Val::Int(a)), Val::Int(b)) => Val::Int(a.wrapping_add(b)),
                (Some(Val::Float(a)), Val::Float(b)) => Val::Float(a + b),
                _ => return Err(RtErr::Custom("scatter-add needs numeric lists".into())),
            }
        } else {
            x
        };
        crate::set_index(ctx, xs, Val::Int(p as i64), v)?;
    }
    Ok(())
}
