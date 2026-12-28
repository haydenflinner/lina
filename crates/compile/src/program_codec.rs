//! Compact binary codec (`LINAPRG1`) for precompiled runtime [`Program`]s.
//!
//! Used by `lina build --bin` (`lina-rt`) and `lina build --eject-rust` so standalone
//! executables load precompiled bytecode in ~1 ms without linking `lina-parse`,
//! `lina-solve`, or `lina-compile` codegen into the final binary.

use std::collections::{HashMap, HashSet};
use std::rc::Rc;

use api::NativeId;
use shared::{
    Id, IdVec, StrInterner,
    codec::{Reader, Writer},
};

use crate::{
    BinOp, BodyId, Chunk, Module, PACT_PRIM_COUNT, PactTarget, PactVtable, Program, Reg, UnaryOp,
};

const MAGIC: &[u8; 8] = b"LINAPRG1";

fn encode_bin_op(op: BinOp) -> u8 {
    match op {
        BinOp::Add => 0,
        BinOp::Sub => 1,
        BinOp::Mult => 2,
        BinOp::Div => 3,
        BinOp::IDiv => 4,
        BinOp::Mod => 5,
        BinOp::Identity => 6,
        BinOp::NotEqual => 7,
        BinOp::LessThan => 8,
        BinOp::LessEqual => 9,
        BinOp::GreaterThan => 10,
        BinOp::GreaterEqual => 11,
        BinOp::And => 12,
        BinOp::Or => 13,
        BinOp::Xor => 14,
        BinOp::BitAnd => 15,
        BinOp::BitOr => 16,
        BinOp::BitXor => 17,
        BinOp::BitShiftLeft => 18,
        BinOp::BitShiftRight => 19,
        BinOp::Coalesce => 20,
        BinOp::Nand => 21,
        BinOp::Nor => 22,
    }
}

fn decode_bin_op(b: u8) -> Result<BinOp, String> {
    Ok(match b {
        0 => BinOp::Add,
        1 => BinOp::Sub,
        2 => BinOp::Mult,
        3 => BinOp::Div,
        4 => BinOp::IDiv,
        5 => BinOp::Mod,
        6 => BinOp::Identity,
        7 => BinOp::NotEqual,
        8 => BinOp::LessThan,
        9 => BinOp::LessEqual,
        10 => BinOp::GreaterThan,
        11 => BinOp::GreaterEqual,
        12 => BinOp::And,
        13 => BinOp::Or,
        14 => BinOp::Xor,
        15 => BinOp::BitAnd,
        16 => BinOp::BitOr,
        17 => BinOp::BitXor,
        18 => BinOp::BitShiftLeft,
        19 => BinOp::BitShiftRight,
        20 => BinOp::Coalesce,
        21 => BinOp::Nand,
        22 => BinOp::Nor,
        other => return Err(format!("invalid BinOp tag {other}")),
    })
}

fn encode_unary_op(op: UnaryOp) -> u8 {
    match op {
        UnaryOp::Not => 0,
        UnaryOp::BitwiseNot => 1,
        UnaryOp::Positive => 2,
        UnaryOp::Negative => 3,
        UnaryOp::FloatAbs => 4,
    }
}

fn decode_unary_op(b: u8) -> Result<UnaryOp, String> {
    Ok(match b {
        0 => UnaryOp::Not,
        1 => UnaryOp::BitwiseNot,
        2 => UnaryOp::Positive,
        3 => UnaryOp::Negative,
        4 => UnaryOp::FloatAbs,
        other => return Err(format!("invalid UnaryOp tag {other}")),
    })
}

fn write_opt_target(w: &mut Writer, t: Option<PactTarget>) {
    match t {
        None => w.u8(0),
        Some(PactTarget::Body(id)) => {
            w.u8(1);
            w.u32(id.index() as u32);
        }
        Some(PactTarget::Native(id)) => {
            w.u8(2);
            w.u32(id.index() as u32);
        }
        Some(PactTarget::BinOp(op)) => {
            w.u8(3);
            w.u8(encode_bin_op(op));
        }
        Some(PactTarget::UnaryOp(op)) => {
            w.u8(4);
            w.u8(encode_unary_op(op));
        }
    }
}

fn read_opt_target(r: &mut Reader<'_>) -> Result<Option<PactTarget>, String> {
    let tag = r.u8().map_err(|e| e.to_string())?;
    Ok(match tag {
        0 => None,
        1 => Some(PactTarget::Body(BodyId::from(
            r.u32().map_err(|e| e.to_string())?,
        ))),
        2 => Some(PactTarget::Native(NativeId::new(
            r.u32().map_err(|e| e.to_string())?,
        ))),
        3 => Some(PactTarget::BinOp(decode_bin_op(
            r.u8().map_err(|e| e.to_string())?,
        )?)),
        4 => Some(PactTarget::UnaryOp(decode_unary_op(
            r.u8().map_err(|e| e.to_string())?,
        )?)),
        other => return Err(format!("invalid PactTarget tag {other}")),
    })
}

impl Program {
    /// Encode all runtime-required bytecode and metadata into a compact binary payload.
    pub fn encode_runtime(&self) -> Vec<u8> {
        let mut w = Writer::new();
        w.raw(MAGIC);
        w.u32(self.entry.index() as u32);

        // Bytecode bytes
        w.u32(self.bytes.len() as u32);
        w.raw(&self.bytes);

        // Interned strings
        w.u32(self.strs.len() as u32);
        for i in 0..self.strs.len() {
            w.str(self.strs.id_at(i).unwrap_or(""));
        }

        // Chunks
        w.u32(self.chunks.len() as u32);
        for (_, ch) in self.chunks.iter() {
            w.u64(ch.offset as u64);
            w.u32(u32::from(ch.args));
            w.u32(u32::from(ch.regs));
            w.u32(ch.params.len() as u32);
            for &p in &ch.params {
                w.u32(u32::from(p));
            }
            w.u32(ch.captures.len() as u32);
            for &c in &ch.captures {
                w.u32(u32::from(c));
            }
            let mut proved: Vec<u32> = ch.proved_ops.iter().copied().collect();
            proved.sort_unstable();
            w.u32(proved.len() as u32);
            for off in proved {
                w.u32(off);
            }
        }

        // Struct names
        w.u32(self.struct_names.len() as u32);
        for (_, s) in self.struct_names.iter() {
            w.str(s);
        }

        // Field names
        w.u32(self.field_names.len() as u32);
        for (_, fs) in self.field_names.iter() {
            w.u32(fs.len() as u32);
            for f in fs {
                w.str(f);
            }
        }

        // Variant ordinals
        w.u32(self.variant_ordinals.len() as u32);
        for (_, ord) in self.variant_ordinals.iter() {
            match ord {
                Some(v) => {
                    w.u8(1);
                    w.u32(*v);
                }
                None => w.u8(0),
            }
        }

        // Show bodies
        w.u32(self.show_bodies.len() as u32);
        for (_, sb) in self.show_bodies.iter() {
            match sb {
                Some(id) => {
                    w.u8(1);
                    w.u32(id.index() as u32);
                }
                None => w.u8(0),
            }
        }

        // value_adts & unboxed_adts
        w.u32(self.value_adts.len() as u32);
        for (_, &v) in self.value_adts.iter() {
            w.bool(v);
        }
        w.u32(self.unboxed_adts.len() as u32);
        for (_, &v) in self.unboxed_adts.iter() {
            w.bool(v);
        }

        // Methods
        w.u32(self.methods.len() as u32);
        for (_, m) in self.methods.iter() {
            let mut entries: Vec<(&String, &BodyId)> = m.iter().collect();
            entries.sort_by(|a, b| a.0.cmp(b.0));
            w.u32(entries.len() as u32);
            for (name, id) in entries {
                w.str(name);
                w.u32(id.index() as u32);
            }
        }

        // Pact vtables
        w.u32(self.pact_vtables.len() as u32);
        for vt in &self.pact_vtables {
            w.u32(vt.adts.len() as u32);
            for &t in &vt.adts {
                write_opt_target(&mut w, t);
            }
            for &t in &vt.prims {
                write_opt_target(&mut w, t);
            }
        }

        w.into_bytes()
    }

    /// Decode a runtime [`Program`] previously produced by [`Self::encode_runtime`].
    pub fn decode_runtime(data: &[u8]) -> Result<Self, String> {
        let mut r = Reader::new(data);
        let magic = r.take(8).map_err(|e| e.to_string())?;
        if magic != MAGIC {
            return Err("invalid LINAPRG1 magic".into());
        }
        let entry = BodyId::from(r.u32().map_err(|e| e.to_string())?);

        let bytes_len = r.u32().map_err(|e| e.to_string())? as usize;
        let bytes = r.take(bytes_len).map_err(|e| e.to_string())?.to_vec();

        let strs_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut strs = StrInterner::new();
        for _ in 0..strs_len {
            let s = r.string().map_err(|e| e.to_string())?;
            strs.intern(&s);
        }

        let chunks_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut chunks = IdVec::new();
        let mut signatures = IdVec::new();
        for _ in 0..chunks_len {
            let offset = r.u64().map_err(|e| e.to_string())? as usize;
            let args = r.u32().map_err(|e| e.to_string())? as u16;
            let regs = r.u32().map_err(|e| e.to_string())? as u16;
            let params_len = r.u32().map_err(|e| e.to_string())? as usize;
            let mut params = Vec::with_capacity(params_len);
            for _ in 0..params_len {
                params.push(Reg::from(r.u32().map_err(|e| e.to_string())?));
            }
            let caps_len = r.u32().map_err(|e| e.to_string())? as usize;
            let mut captures = Vec::with_capacity(caps_len);
            for _ in 0..caps_len {
                captures.push(Reg::from(r.u32().map_err(|e| e.to_string())?));
            }
            let proved_len = r.u32().map_err(|e| e.to_string())? as usize;
            let mut proved_ops = HashSet::with_capacity(proved_len);
            for _ in 0..proved_len {
                proved_ops.insert(r.u32().map_err(|e| e.to_string())?);
            }
            chunks.push(Chunk {
                offset,
                args,
                regs,
                params,
                captures,
                locals: HashMap::new(),
                scoped: HashMap::new(),
                shadows: HashMap::new(),
                cells: Vec::new(),
                locs: Vec::new(),
                kinds: Vec::new(),
                proved_ops,
                step_fallbacks: Vec::new(),
            });
            signatures.push(None);
        }

        let s_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut struct_names = IdVec::new();
        let mut field_dims = IdVec::new();
        let mut field_shapes = IdVec::new();
        let mut field_tys = IdVec::new();
        for _ in 0..s_len {
            struct_names.push(r.string().map_err(|e| e.to_string())?);
            field_dims.push(Vec::new());
            field_shapes.push(Vec::new());
            field_tys.push(Vec::new());
        }

        let fn_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut field_names = IdVec::new();
        for _ in 0..fn_len {
            let k = r.u32().map_err(|e| e.to_string())? as usize;
            let mut fs = Vec::with_capacity(k);
            for _ in 0..k {
                fs.push(r.string().map_err(|e| e.to_string())?);
            }
            field_names.push(fs);
        }

        let vo_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut variant_ordinals = IdVec::new();
        for _ in 0..vo_len {
            let tag = r.u8().map_err(|e| e.to_string())?;
            variant_ordinals.push(if tag != 0 {
                Some(r.u32().map_err(|e| e.to_string())?)
            } else {
                None
            });
        }

        let sb_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut show_bodies = IdVec::new();
        for _ in 0..sb_len {
            let tag = r.u8().map_err(|e| e.to_string())?;
            show_bodies.push(if tag != 0 {
                Some(BodyId::from(r.u32().map_err(|e| e.to_string())?))
            } else {
                None
            });
        }

        let va_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut value_adts = IdVec::new();
        for _ in 0..va_len {
            value_adts.push(r.bool().map_err(|e| e.to_string())?);
        }

        let ua_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut unboxed_adts = IdVec::new();
        for _ in 0..ua_len {
            unboxed_adts.push(r.bool().map_err(|e| e.to_string())?);
        }

        let m_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut methods = IdVec::new();
        for _ in 0..m_len {
            let k = r.u32().map_err(|e| e.to_string())? as usize;
            let mut map = HashMap::with_capacity(k);
            for _ in 0..k {
                let name = r.string().map_err(|e| e.to_string())?;
                let id = BodyId::from(r.u32().map_err(|e| e.to_string())?);
                map.insert(name, id);
            }
            methods.push(map);
        }

        let vt_len = r.u32().map_err(|e| e.to_string())? as usize;
        let mut pact_vtables = Vec::with_capacity(vt_len);
        for _ in 0..vt_len {
            let adts_len = r.u32().map_err(|e| e.to_string())? as usize;
            let mut adts = Vec::with_capacity(adts_len);
            for _ in 0..adts_len {
                adts.push(read_opt_target(&mut r)?);
            }
            let mut prims = [None; PACT_PRIM_COUNT];
            for slot in &mut prims {
                *slot = read_opt_target(&mut r)?;
            }
            pact_vtables.push(PactVtable { adts, prims });
        }

        Ok(Program {
            entry,
            chunks,
            signatures,
            strs,
            bytes,
            root: Module::default(),
            struct_names,
            methods,
            field_names,
            variant_ordinals,
            field_dims,
            print_dims: HashMap::new(),
            echo_units: HashMap::new(),
            print_shapes: HashMap::new(),
            hole_shapes: Vec::new(),
            field_shapes,
            shown_units: HashMap::new(),
            show_bodies,
            field_tys,
            value_adts,
            unboxed_adts,
            tests: Vec::new(),
            units: Rc::new(shared::units::CustomUnits::default()),
            pact_vtables,
            bulk_plans: Vec::new(),
            proved_traps: Vec::new(),
            machines: Vec::new(),
            refines: Vec::new(),
        })
    }
}
