//! Typed program IR reflection (`lina.ir.v1`) with stable symbol and native identities.
//!
//! Exposes the lowered SSA IR alongside resolved function/method symbols, native
//! names, local variable names, source locations, inferred effects, and octagon
//! `CheckedOp::Proved` annotations without requiring subprocess probing or parsing
//! human-oriented text dumps. Opaque indirect calls (`Inst::Call`) and unmapped
//! bodies stay explicitly unattributed (`symbol: None`).

use std::collections::{BTreeMap, HashMap};
use std::fmt::Write;

use shared::{CheckedOp, Fx, Location};
use solve::components::{AdtId, DecId};
use solve::ResolvedDeclKind;

use crate::{
    AccessKind, BodyId, Constant, FormatPart, Inst, Ir, OperandKind, UnaryOp,
};

pub const IR_REFLECTION_SCHEMA: &str = "lina.ir.v1";

#[derive(Debug, Clone)]
pub struct IrReflection {
    pub schema: &'static str,
    pub entry_body: usize,
    pub std_body_end: Option<usize>,
    pub tests: Vec<String>,
    pub natives: Vec<ReflectedNative>,
    pub adts: Vec<ReflectedAdt>,
    pub bodies: Vec<ReflectedBody>,
}

#[derive(Debug, Clone)]
pub struct ReflectedNative {
    pub id: usize,
    pub dec_id: usize,
    pub name: String,
    pub owner: Option<String>,
    pub symbol: String,
    pub signature: String,
    pub takes_self: bool,
}

#[derive(Debug, Clone)]
pub struct ReflectedAdt {
    pub id: usize,
    pub name: String,
    pub fields: Vec<String>,
    pub is_value: bool,
}

#[derive(Debug, Clone)]
pub struct ReflectedLocal {
    pub id: usize,
    pub dec_id: Option<usize>,
    pub name: Option<String>,
    pub ty: Option<String>,
}

#[derive(Debug, Clone)]
pub struct ReflectedLoc {
    pub file: Option<String>,
    pub start: usize,
    pub end: usize,
    pub line: Option<usize>,
}

#[derive(Debug, Clone)]
pub struct ReflectedBody {
    pub id: usize,
    pub dec_id: Option<usize>,
    pub name: Option<String>,
    pub owner: Option<String>,
    pub symbol: Option<String>,
    pub is_entry: bool,
    pub is_std: bool,
    pub is_test: bool,
    pub is_closure: bool,
    pub closure_node: Option<u64>,
    pub file: Option<String>,
    pub line: Option<usize>,
    pub signature: Option<String>,
    pub effects: Option<Vec<&'static str>>,
    pub params: Vec<usize>,
    pub captures: Vec<usize>,
    pub locals: Vec<ReflectedLocal>,
    pub blocks: Vec<ReflectedBlock>,
}

#[derive(Debug, Clone)]
pub struct ReflectedBlock {
    pub id: usize,
    pub insts: Vec<ReflectedInst>,
}

#[derive(Debug, Clone)]
pub struct ReflectedInst {
    pub id: usize,
    pub op: &'static str,
    pub proved: bool,
    pub kind: Option<String>,
    pub loc: Option<ReflectedLoc>,
    pub operands: ReflectedOperands,
}

#[derive(Debug, Clone)]
pub enum ReflectedOperands {
    Constant {
        const_kind: &'static str,
        value: ReflectedConstant,
    },
    GetLocal {
        local: usize,
    },
    SetLocal {
        local: usize,
        value: usize,
    },
    GetEntry {
        local: usize,
    },
    SetEntry {
        local: usize,
        value: usize,
    },
    BinOp {
        bin_op: String,
        left: usize,
        right: usize,
        operand_kind: String,
    },
    UnaryOp {
        unary_op: String,
        right: usize,
    },
    Jump {
        target: usize,
    },
    JumpIfFalse {
        condition: usize,
        target: usize,
    },
    Switch {
        scrut: usize,
        base: u32,
        table: Vec<(u32, usize)>,
        default: usize,
    },
    Phi {
        branches: Vec<(usize, usize)>,
    },
    ForNext {
        idx: usize,
        bound: usize,
        target: usize,
    },
    Empty,
    SetIndex {
        set: usize,
        index: usize,
        value: usize,
    },
    GetIndex {
        set: usize,
        index: usize,
        access: &'static str,
    },
    GetField {
        src: usize,
        slot: u32,
        access: &'static str,
    },
    SetField {
        receiver: usize,
        slot: u32,
        value: usize,
    },
    Push {
        array: usize,
        value: usize,
    },
    Insert {
        dict: usize,
        key: String,
        value: usize,
    },
    UnaryInst {
        src: usize,
    },
    In {
        lhs: usize,
        rhs: usize,
        positive: bool,
    },
    Format {
        parts: Vec<ReflectedFormatPart>,
    },
    RefBody {
        target_body: usize,
        target_symbol: Option<String>,
    },
    MakeClosure {
        target_body: usize,
        target_symbol: Option<String>,
        captures: Vec<usize>,
    },
    Call {
        callee: usize,
        args: Vec<usize>,
    },
    CallDirect {
        target_body: usize,
        target_symbol: Option<String>,
        args: Vec<usize>,
    },
    CallNative {
        native_id: usize,
        native_name: Option<String>,
        native_symbol: Option<String>,
        native_takes_self: Option<bool>,
        args: Vec<usize>,
    },
    CallPact {
        table: u32,
        method: Option<String>,
        pacts: Vec<String>,
        recv: usize,
        args: Vec<usize>,
    },
    BulkEval {
        plan: u32,
        args: Vec<usize>,
    },
    NewInstance {
        adt_id: usize,
        adt_name: Option<String>,
        fields: Vec<usize>,
    },
    IsInstance {
        src: usize,
        adt_id: usize,
        adt_name: Option<String>,
    },
    TraceEdge {
        callee_body: usize,
        callee_symbol: Option<String>,
    },
    Shadow {
        local: usize,
        value: usize,
    },
}

#[derive(Debug, Clone)]
pub enum ReflectedConstant {
    Bool(bool),
    Int(i64),
    Float(f64),
    Str(String),
    Array(Vec<ReflectedConstant>),
    Null,
    Dec(i64),
}

#[derive(Debug, Clone)]
pub enum ReflectedFormatPart {
    Literal(String),
    Value(usize),
}

fn access_name(kind: AccessKind) -> &'static str {
    match kind {
        AccessKind::Direct => "direct",
        AccessKind::Option => "option",
        AccessKind::Entry => "entry",
        AccessKind::Mask => "mask",
        AccessKind::OptionalMask => "optional_mask",
    }
}

fn unary_name(op: UnaryOp) -> String {
    op.to_string()
}

fn operand_kind_name(kind: OperandKind) -> &'static str {
    match kind {
        OperandKind::Bool => "Bool",
        OperandKind::Int => "Int",
        OperandKind::Float => "Float",
        OperandKind::Str => "Str",
        OperandKind::Generic => "Generic",
    }
}

pub(crate) fn fx_names(fx: Fx) -> Vec<&'static str> {
    let all = [
        (Fx::DOC, "doc"),
        (Fx::INFERENCE, "inference"),
        (Fx::IO, "io"),
        (Fx::NET, "net"),
        (Fx::RNG, "rng"),
        (Fx::TIME, "time"),
        (Fx::UNAUDITED, "unaudited"),
        (Fx::YIELD, "yield"),
    ];
    all.into_iter()
        .filter(|(bit, _)| fx.contains(*bit))
        .map(|(_, name)| name)
        .collect()
}

fn line_of(text: &str, byte_offset: usize) -> usize {
    let end = byte_offset.min(text.len());
    text.as_bytes()[..end]
        .iter()
        .filter(|&&b| b == b'\n')
        .count()
        + 1
}

fn reflect_loc(ir: &Ir, loc: Location) -> Option<ReflectedLoc> {
    if loc.is_synthetic() || loc.span().is_synthetic() {
        return None;
    }
    let src = ir.resolutions.sources.get(&loc.file_id());
    let file = src.map(|s| s.name().to_string());
    let line = src.map(|s| line_of(s.inner(), loc.span().start()));
    Some(ReflectedLoc {
        file,
        start: loc.span().start(),
        end: loc.span().end(),
        line,
    })
}

fn qualified_symbol(ir: &Ir, module: AdtId, owner: Option<AdtId>, name: &str) -> String {
    let mut parts: Vec<&str> = Vec::new();
    if let Some(mpath) = ir.resolutions.module_paths.get(&module) {
        for seg in mpath {
            if !seg.is_empty() {
                parts.push(seg.as_str());
            }
        }
    }
    if let Some(owner_id) = owner
        && let Some(owner_adt) = ir.resolutions.adts.get(owner_id)
        && !owner_adt.name.is_empty()
    {
        parts.push(owner_adt.name.as_str());
    }
    parts.push(name);
    parts.join("::")
}

fn reflect_constant(ir: &Ir, c: &Constant) -> (&'static str, ReflectedConstant) {
    match c {
        Constant::Bool(b) => ("bool", ReflectedConstant::Bool(*b)),
        Constant::Int(n) => ("int", ReflectedConstant::Int(*n)),
        Constant::Float(f) => ("float", ReflectedConstant::Float(*f)),
        Constant::Str(sid) => ("str", ReflectedConstant::Str(ir.str(*sid).to_string())),
        Constant::Array(items) => (
            "array",
            ReflectedConstant::Array(items.iter().map(|i| reflect_constant(ir, i).1).collect()),
        ),
        Constant::Null => ("null", ReflectedConstant::Null),
        Constant::Dec(bits) => ("dec", ReflectedConstant::Dec(*bits)),
    }
}

impl Ir {
    /// Reflect the lowered SSA IR into structured records with stable symbol and
    /// native identities, source locations, inferred effects, and proved-check flags.
    pub fn reflect(&self) -> IrReflection {
        // Deterministic reverse map: BodyId -> DecId.
        let mut body_to_dec: BTreeMap<usize, DecId> = BTreeMap::new();
        for (&dec_id, &body_id) in &self.item_bodies {
            body_to_dec.entry(body_id.index()).or_insert(dec_id);
        }

        // Collect all declared natives deterministically by NativeId.
        let mut native_map: BTreeMap<usize, ReflectedNative> = BTreeMap::new();
        for (dec_id, decl) in self.resolutions.decs.iter() {
            if let ResolvedDeclKind::Item {
                native: Some(nid),
                takes_self,
                ..
            } = &decl.kind
            {
                let owner = decl
                    .owner
                    .and_then(|aid| self.resolutions.adts.get(aid))
                    .map(|a| a.name.clone());
                let symbol = qualified_symbol(self, decl.module, decl.owner, &decl.name);
                native_map.entry(nid.index()).or_insert(ReflectedNative {
                    id: nid.index(),
                    dec_id: dec_id.index(),
                    name: decl.name.clone(),
                    owner,
                    symbol,
                    signature: decl.ty.to_string(),
                    takes_self: *takes_self,
                });
            }
        }

        // Precompute body symbols for direct-call / closure annotations.
        let mut body_symbols: HashMap<usize, String> = HashMap::new();
        for (&body_idx, &dec_id) in &body_to_dec {
            if let Some(decl) = self.resolutions.decs.get(dec_id) {
                body_symbols.insert(
                    body_idx,
                    qualified_symbol(self, decl.module, decl.owner, &decl.name),
                );
            }
        }

        let adts: Vec<ReflectedAdt> = self
            .resolutions
            .adts
            .iter()
            .map(|(aid, adt)| ReflectedAdt {
                id: aid.index(),
                name: adt.name.clone(),
                fields: adt.fields.clone(),
                is_value: adt.is_value,
            })
            .collect();

        let mut bodies: Vec<ReflectedBody> = Vec::with_capacity(self.bodies.len());
        for (body_id, body) in self.bodies.iter() {
            let bidx = body_id.index();
            let is_entry = body_id == BodyId::ZERO;
            let is_std = self
                .std_body_end
                .is_some_and(|end| !is_entry && bidx < end);
            let is_test = self.test_bodies.contains(&body_id);
            let closure_node = self.closure_bodies.get(&body_id).map(|n| n.index());
            let is_closure = closure_node.is_some();

            let dec_id = body_to_dec.get(&bidx).copied();
            let decl = dec_id.and_then(|d| self.resolutions.decs.get(d));
            let name = decl.map(|d| d.name.clone());
            let owner = decl
                .and_then(|d| d.owner)
                .and_then(|aid| self.resolutions.adts.get(aid))
                .map(|a| a.name.clone());
            let symbol = body_symbols.get(&bidx).cloned();
            let loc = decl.and_then(|d| reflect_loc(self, d.location));
            let file = loc.as_ref().and_then(|l| l.file.clone());
            let line = loc.as_ref().and_then(|l| l.line);
            let signature = decl.map(|d| d.ty.to_string());
            let effects = dec_id
                .and_then(|d| self.resolutions.fn_effects.get(&d).copied())
                .map(fx_names);

            let locals: Vec<ReflectedLocal> = body
                .locals
                .iter()
                .map(|(local, &ldec)| {
                    if ldec == DecId::DANGLING {
                        ReflectedLocal {
                            id: local.index(),
                            dec_id: None,
                            name: body.artifacts.get(&local).cloned(),
                            ty: None,
                        }
                    } else if let Some(d) = self.resolutions.decs.get(ldec) {
                        ReflectedLocal {
                            id: local.index(),
                            dec_id: Some(ldec.index()),
                            name: Some(d.name.clone()),
                            ty: Some(d.ty.to_string()),
                        }
                    } else {
                        ReflectedLocal {
                            id: local.index(),
                            dec_id: Some(ldec.index()),
                            name: body.artifacts.get(&local).cloned(),
                            ty: None,
                        }
                    }
                })
                .collect();

            let mut blocks: Vec<ReflectedBlock> = Vec::with_capacity(body.blocks.len());
            for (block_id, block) in body.blocks.iter() {
                let mut insts: Vec<ReflectedInst> = Vec::with_capacity(block.stream.len());
                for &iid in &block.stream {
                    let inst = &body.instructions[iid];
                    let proved = body.checked_op(iid) == CheckedOp::Proved;
                    let kind = body
                        .kinds
                        .get(&iid)
                        .map(|k| operand_kind_name(*k).to_string());
                    let iloc = body
                        .locs
                        .get(iid)
                        .and_then(|&l| reflect_loc(self, l));
                    let (op, operands) = reflect_inst(self, inst, &native_map, &body_symbols);
                    insts.push(ReflectedInst {
                        id: iid.index(),
                        op,
                        proved,
                        kind,
                        loc: iloc,
                        operands,
                    });
                }
                blocks.push(ReflectedBlock {
                    id: block_id.index(),
                    insts,
                });
            }

            bodies.push(ReflectedBody {
                id: bidx,
                dec_id: dec_id.map(|d| d.index()),
                name,
                owner,
                symbol,
                is_entry,
                is_std,
                is_test,
                is_closure,
                closure_node,
                file,
                line,
                signature,
                effects,
                params: body.params.iter().map(|l| l.index()).collect(),
                captures: body.captures.iter().map(|l| l.index()).collect(),
                locals,
                blocks,
            });
        }

        IrReflection {
            schema: IR_REFLECTION_SCHEMA,
            entry_body: BodyId::ZERO.index(),
            std_body_end: self.std_body_end,
            tests: self.tests.clone(),
            natives: native_map.into_values().collect(),
            adts,
            bodies,
        }
    }

    /// Serialize the typed IR reflection (`lina.ir.v1`) as deterministic JSON.
    pub fn to_json(&self) -> String {
        self.reflect().to_json()
    }
}

fn reflect_inst(
    ir: &Ir,
    inst: &Inst,
    natives: &BTreeMap<usize, ReflectedNative>,
    body_symbols: &HashMap<usize, String>,
) -> (&'static str, ReflectedOperands) {
    match inst {
        Inst::Constant(c) => {
            let (const_kind, value) = reflect_constant(ir, c);
            ("const", ReflectedOperands::Constant { const_kind, value })
        }
        Inst::GetLocal(l) => ("get", ReflectedOperands::GetLocal { local: l.index() }),
        Inst::SetLocal(l, v) => (
            "set",
            ReflectedOperands::SetLocal {
                local: l.index(),
                value: v.index(),
            },
        ),
        Inst::GetEntry(l) => ("get_entry", ReflectedOperands::GetEntry { local: l.index() }),
        Inst::SetEntry(l, v) => (
            "set_entry",
            ReflectedOperands::SetEntry {
                local: l.index(),
                value: v.index(),
            },
        ),
        Inst::BinOp {
            left,
            op,
            right,
            kind,
        } => (
            "bin",
            ReflectedOperands::BinOp {
                bin_op: op.to_string(),
                left: left.index(),
                right: right.index(),
                operand_kind: operand_kind_name(*kind).to_string(),
            },
        ),
        Inst::UnaryOp { op, right } => (
            "unary",
            ReflectedOperands::UnaryOp {
                unary_op: unary_name(*op),
                right: right.index(),
            },
        ),
        Inst::Jump { target } => (
            "jump",
            ReflectedOperands::Jump {
                target: target.index(),
            },
        ),
        Inst::JumpIfFalse { condition, target } => (
            "jump_if_false",
            ReflectedOperands::JumpIfFalse {
                condition: condition.index(),
                target: target.index(),
            },
        ),
        Inst::Switch {
            scrut,
            base,
            table,
            default,
        } => (
            "switch",
            ReflectedOperands::Switch {
                scrut: scrut.index(),
                base: *base,
                table: table
                    .iter()
                    .enumerate()
                    .map(|(i, b)| (*base + i as u32, b.index()))
                    .collect(),
                default: default.index(),
            },
        ),
        Inst::Phi(branches) => (
            "phi",
            ReflectedOperands::Phi {
                branches: branches
                    .iter()
                    .map(|(b, v)| (b.index(), v.index()))
                    .collect(),
            },
        ),
        Inst::ForNext { idx, bound, target } => (
            "for_next",
            ReflectedOperands::ForNext {
                idx: idx.index(),
                bound: bound.index(),
                target: target.index(),
            },
        ),
        Inst::NewArray => ("new_array", ReflectedOperands::Empty),
        Inst::NewDict => ("new_dict", ReflectedOperands::Empty),
        Inst::SetIndex { set, index, value } => (
            "set_index",
            ReflectedOperands::SetIndex {
                set: set.index(),
                index: index.index(),
                value: value.index(),
            },
        ),
        Inst::GetIndex { set, index, kind } => (
            "get_index",
            ReflectedOperands::GetIndex {
                set: set.index(),
                index: index.index(),
                access: access_name(*kind),
            },
        ),
        Inst::GetField { src, slot, kind } => (
            "get_field",
            ReflectedOperands::GetField {
                src: src.index(),
                slot: *slot,
                access: access_name(*kind),
            },
        ),
        Inst::SetField {
            receiver,
            slot,
            value,
        } => (
            "set_field",
            ReflectedOperands::SetField {
                receiver: receiver.index(),
                slot: *slot,
                value: value.index(),
            },
        ),
        Inst::Push { array, value } => (
            "push",
            ReflectedOperands::Push {
                array: array.index(),
                value: value.index(),
            },
        ),
        Inst::Insert { dict, key, value } => (
            "insert",
            ReflectedOperands::Insert {
                dict: dict.index(),
                key: ir.str(*key).to_string(),
                value: value.index(),
            },
        ),
        Inst::Len(v) => ("len", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::ToFloat(v) => ("to_float", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::ToInt(v) => ("to_int", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::Sqrt(v) => ("sqrt", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::Unwrap(v) => ("unwrap", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::UnwrapUnit(v) => (
            "unwrap_unit",
            ReflectedOperands::UnaryInst { src: v.index() },
        ),
        Inst::Return(v) => ("return", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::Raise(v) => ("raise", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::IsRaised(v) => ("is_raised", ReflectedOperands::UnaryInst { src: v.index() }),
        Inst::UnwrapRaised(v) => (
            "unwrap_raised",
            ReflectedOperands::UnaryInst { src: v.index() },
        ),
        Inst::In(lhs, rhs, positive) => (
            "in",
            ReflectedOperands::In {
                lhs: lhs.index(),
                rhs: rhs.index(),
                positive: *positive,
            },
        ),
        Inst::Format(parts) => (
            "format",
            ReflectedOperands::Format {
                parts: parts
                    .iter()
                    .map(|p| match *p {
                        FormatPart::Literal(sid) => {
                            ReflectedFormatPart::Literal(ir.str(sid).to_string())
                        }
                        FormatPart::Value(v) => ReflectedFormatPart::Value(v.index()),
                    })
                    .collect(),
            },
        ),
        Inst::RefBody(b) => (
            "ref_body",
            ReflectedOperands::RefBody {
                target_body: b.index(),
                target_symbol: body_symbols.get(&b.index()).cloned(),
            },
        ),
        Inst::MakeClosure { body, captures } => (
            "make_closure",
            ReflectedOperands::MakeClosure {
                target_body: body.index(),
                target_symbol: body_symbols.get(&body.index()).cloned(),
                captures: captures.iter().map(|c| c.index()).collect(),
            },
        ),
        Inst::Call { callee, args } => (
            "call",
            ReflectedOperands::Call {
                callee: callee.index(),
                args: args.iter().map(|a| a.index()).collect(),
            },
        ),
        Inst::CallDirect { body, args } => (
            "call_direct",
            ReflectedOperands::CallDirect {
                target_body: body.index(),
                target_symbol: body_symbols.get(&body.index()).cloned(),
                args: args.iter().map(|a| a.index()).collect(),
            },
        ),
        Inst::CallNative { id, args } => {
            let meta = natives.get(&id.index());
            (
                "call_native",
                ReflectedOperands::CallNative {
                    native_id: id.index(),
                    native_name: meta.map(|m| m.name.clone()),
                    native_symbol: meta.map(|m| m.symbol.clone()),
                    native_takes_self: meta.map(|m| m.takes_self),
                    args: args.iter().map(|a| a.index()).collect(),
                },
            )
        }
        Inst::CallPact { table, recv, args } => {
            let slot = ir.pact_slots.get(*table as usize);
            let method = slot.map(|(_, m)| m.clone());
            let pacts = slot
                .map(|(pids, _)| {
                    pids.iter()
                        .filter_map(|pid| ir.resolutions.pact_names.get(*pid).cloned())
                        .collect()
                })
                .unwrap_or_default();
            (
                "call_pact",
                ReflectedOperands::CallPact {
                    table: *table,
                    method,
                    pacts,
                    recv: recv.index(),
                    args: args.iter().map(|a| a.index()).collect(),
                },
            )
        }
        Inst::BulkEval { plan, args } => (
            "bulk_eval",
            ReflectedOperands::BulkEval {
                plan: *plan,
                args: args.iter().map(|a| a.index()).collect(),
            },
        ),
        Inst::NewInstance { adt, fields } => (
            "make_instance",
            ReflectedOperands::NewInstance {
                adt_id: adt.index(),
                adt_name: ir.resolutions.adts.get(*adt).map(|a| a.name.clone()),
                fields: fields.iter().map(|f| f.index()).collect(),
            },
        ),
        Inst::IsInstance { src, adt } => (
            "is_instance",
            ReflectedOperands::IsInstance {
                src: src.index(),
                adt_id: adt.index(),
                adt_name: ir.resolutions.adts.get(*adt).map(|a| a.name.clone()),
            },
        ),
        Inst::TraceEdge { callee } => (
            "trace_edge",
            ReflectedOperands::TraceEdge {
                callee_body: callee.index(),
                callee_symbol: body_symbols.get(&callee.index()).cloned(),
            },
        ),
        Inst::Shadow { local, value } => (
            "shadow",
            ReflectedOperands::Shadow {
                local: local.index(),
                value: value.index(),
            },
        ),
        Inst::EnterRegion => ("enter_region", ReflectedOperands::Empty),
        Inst::ExitRegion => ("exit_region", ReflectedOperands::Empty),
        Inst::Panic => ("panic", ReflectedOperands::Empty),
    }
}

// ---- zero-dependency RFC 8259 JSON emitter --------------------------------

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out.push('"');
}

fn push_opt_str(out: &mut String, s: Option<&str>) {
    match s {
        Some(v) => push_json_str(out, v),
        None => out.push_str("null"),
    }
}

fn push_opt_usize(out: &mut String, n: Option<usize>) {
    match n {
        Some(v) => {
            let _ = write!(out, "{v}");
        }
        None => out.push_str("null"),
    }
}

fn push_usize_slice(out: &mut String, xs: &[usize]) {
    out.push('[');
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(out, "{x}");
    }
    out.push(']');
}

fn push_str_slice(out: &mut String, xs: &[String]) {
    out.push('[');
    for (i, x) in xs.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        push_json_str(out, x);
    }
    out.push(']');
}

fn push_constant(out: &mut String, c: &ReflectedConstant) {
    match c {
        ReflectedConstant::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
        ReflectedConstant::Int(n) | ReflectedConstant::Dec(n) => {
            let _ = write!(out, "{n}");
        }
        ReflectedConstant::Float(f) => {
            if f.is_finite() {
                let _ = write!(out, "{f}");
            } else {
                out.push_str("null");
            }
        }
        ReflectedConstant::Str(s) => push_json_str(out, s),
        ReflectedConstant::Array(items) => {
            out.push('[');
            for (i, item) in items.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                push_constant(out, item);
            }
            out.push(']');
        }
        ReflectedConstant::Null => out.push_str("null"),
    }
}

impl IrReflection {
    pub fn to_json(&self) -> String {
        let mut out = String::with_capacity(4096);
        out.push_str("{\"schema\":");
        push_json_str(&mut out, self.schema);
        let _ = write!(out, ",\"entry_body\":{},\"std_body_end\":", self.entry_body);
        push_opt_usize(&mut out, self.std_body_end);
        out.push_str(",\"tests\":");
        push_str_slice(&mut out, &self.tests);

        out.push_str(",\"natives\":[");
        for (i, n) in self.natives.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(
                out,
                "{{\"id\":{},\"dec_id\":{},\"name\":",
                n.id, n.dec_id
            );
            push_json_str(&mut out, &n.name);
            out.push_str(",\"owner\":");
            push_opt_str(&mut out, n.owner.as_deref());
            out.push_str(",\"symbol\":");
            push_json_str(&mut out, &n.symbol);
            out.push_str(",\"signature\":");
            push_json_str(&mut out, &n.signature);
            let _ = write!(out, ",\"takes_self\":{}}}", n.takes_self);
        }
        out.push(']');

        out.push_str(",\"adts\":[");
        for (i, a) in self.adts.iter().enumerate() {
            if i > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"id\":{},\"name\":", a.id);
            push_json_str(&mut out, &a.name);
            out.push_str(",\"fields\":");
            push_str_slice(&mut out, &a.fields);
            let _ = write!(out, ",\"is_value\":{}}}", a.is_value);
        }
        out.push(']');

        out.push_str(",\"bodies\":[");
        for (bi, b) in self.bodies.iter().enumerate() {
            if bi > 0 {
                out.push(',');
            }
            let _ = write!(out, "{{\"id\":{},\"dec_id\":", b.id);
            push_opt_usize(&mut out, b.dec_id);
            out.push_str(",\"name\":");
            push_opt_str(&mut out, b.name.as_deref());
            out.push_str(",\"owner\":");
            push_opt_str(&mut out, b.owner.as_deref());
            out.push_str(",\"symbol\":");
            push_opt_str(&mut out, b.symbol.as_deref());
            let _ = write!(
                out,
                ",\"is_entry\":{},\"is_std\":{},\"is_test\":{},\"is_closure\":{},\"closure_node\":",
                b.is_entry, b.is_std, b.is_test, b.is_closure
            );
            match b.closure_node {
                Some(n) => {
                    let _ = write!(out, "{n}");
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"file\":");
            push_opt_str(&mut out, b.file.as_deref());
            out.push_str(",\"line\":");
            push_opt_usize(&mut out, b.line);
            out.push_str(",\"signature\":");
            push_opt_str(&mut out, b.signature.as_deref());
            out.push_str(",\"effects\":");
            match &b.effects {
                Some(fx) => {
                    out.push('[');
                    for (fi, name) in fx.iter().enumerate() {
                        if fi > 0 {
                            out.push(',');
                        }
                        push_json_str(&mut out, name);
                    }
                    out.push(']');
                }
                None => out.push_str("null"),
            }
            out.push_str(",\"params\":");
            push_usize_slice(&mut out, &b.params);
            out.push_str(",\"captures\":");
            push_usize_slice(&mut out, &b.captures);
            out.push_str(",\"locals\":[");
            for (li, l) in b.locals.iter().enumerate() {
                if li > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{{\"id\":{},\"dec_id\":", l.id);
                push_opt_usize(&mut out, l.dec_id);
                out.push_str(",\"name\":");
                push_opt_str(&mut out, l.name.as_deref());
                out.push_str(",\"ty\":");
                push_opt_str(&mut out, l.ty.as_deref());
                out.push('}');
            }
            out.push_str("],\"blocks\":[");
            for (ki, blk) in b.blocks.iter().enumerate() {
                if ki > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{{\"id\":{},\"insts\":[", blk.id);
                for (ii, inst) in blk.insts.iter().enumerate() {
                    if ii > 0 {
                        out.push(',');
                    }
                    let _ = write!(out, "{{\"id\":{},\"op\":", inst.id);
                    push_json_str(&mut out, inst.op);
                    let _ = write!(out, ",\"proved\":{},\"kind\":", inst.proved);
                    push_opt_str(&mut out, inst.kind.as_deref());
                    out.push_str(",\"loc\":");
                    match &inst.loc {
                        Some(l) => {
                            out.push_str("{\"file\":");
                            push_opt_str(&mut out, l.file.as_deref());
                            let _ = write!(
                                out,
                                ",\"start\":{},\"end\":{},\"line\":",
                                l.start, l.end
                            );
                            push_opt_usize(&mut out, l.line);
                            out.push('}');
                        }
                        None => out.push_str("null"),
                    }
                    push_operands(&mut out, &inst.operands);
                    out.push('}');
                }
                out.push_str("]}");
            }
            out.push_str("]}");
        }
        out.push_str("]}");
        out
    }
}

fn push_operands(out: &mut String, ops: &ReflectedOperands) {
    match ops {
        ReflectedOperands::Constant { const_kind, value } => {
            out.push_str(",\"const_kind\":");
            push_json_str(out, const_kind);
            out.push_str(",\"value\":");
            push_constant(out, value);
        }
        ReflectedOperands::GetLocal { local } | ReflectedOperands::GetEntry { local } => {
            let _ = write!(out, ",\"local\":{local}");
        }
        ReflectedOperands::SetLocal { local, value }
        | ReflectedOperands::SetEntry { local, value }
        | ReflectedOperands::Shadow { local, value } => {
            let _ = write!(out, ",\"local\":{local},\"value\":{value}");
        }
        ReflectedOperands::BinOp {
            bin_op,
            left,
            right,
            operand_kind,
        } => {
            out.push_str(",\"bin_op\":");
            push_json_str(out, bin_op);
            let _ = write!(out, ",\"left\":{left},\"right\":{right},\"operand_kind\":");
            push_json_str(out, operand_kind);
        }
        ReflectedOperands::UnaryOp { unary_op, right } => {
            out.push_str(",\"unary_op\":");
            push_json_str(out, unary_op);
            let _ = write!(out, ",\"right\":{right}");
        }
        ReflectedOperands::Jump { target } => {
            let _ = write!(out, ",\"target\":{target}");
        }
        ReflectedOperands::JumpIfFalse { condition, target } => {
            let _ = write!(out, ",\"condition\":{condition},\"target\":{target}");
        }
        ReflectedOperands::Switch {
            scrut,
            base,
            table,
            default,
        } => {
            let _ = write!(out, ",\"scrut\":{scrut},\"base\":{base},\"table\":[");
            for (i, (tag, blk)) in table.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "[{tag},{blk}]");
            }
            let _ = write!(out, "],\"default\":{default}");
        }
        ReflectedOperands::Phi { branches } => {
            out.push_str(",\"branches\":[");
            for (i, (blk, val)) in branches.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                let _ = write!(out, "[{blk},{val}]");
            }
            out.push(']');
        }
        ReflectedOperands::ForNext { idx, bound, target } => {
            let _ = write!(out, ",\"idx\":{idx},\"bound\":{bound},\"target\":{target}");
        }
        ReflectedOperands::Empty => {}
        ReflectedOperands::SetIndex { set, index, value } => {
            let _ = write!(out, ",\"set\":{set},\"index\":{index},\"value\":{value}");
        }
        ReflectedOperands::GetIndex { set, index, access } => {
            let _ = write!(out, ",\"set\":{set},\"index\":{index},\"access\":");
            push_json_str(out, access);
        }
        ReflectedOperands::GetField { src, slot, access } => {
            let _ = write!(out, ",\"src\":{src},\"slot\":{slot},\"access\":");
            push_json_str(out, access);
        }
        ReflectedOperands::SetField {
            receiver,
            slot,
            value,
        } => {
            let _ = write!(
                out,
                ",\"receiver\":{receiver},\"slot\":{slot},\"value\":{value}"
            );
        }
        ReflectedOperands::Push { array, value } => {
            let _ = write!(out, ",\"array\":{array},\"value\":{value}");
        }
        ReflectedOperands::Insert { dict, key, value } => {
            let _ = write!(out, ",\"dict\":{dict},\"key\":");
            push_json_str(out, key);
            let _ = write!(out, ",\"value\":{value}");
        }
        ReflectedOperands::UnaryInst { src } => {
            let _ = write!(out, ",\"src\":{src}");
        }
        ReflectedOperands::In { lhs, rhs, positive } => {
            let _ = write!(out, ",\"lhs\":{lhs},\"rhs\":{rhs},\"positive\":{positive}");
        }
        ReflectedOperands::Format { parts } => {
            out.push_str(",\"parts\":[");
            for (i, part) in parts.iter().enumerate() {
                if i > 0 {
                    out.push(',');
                }
                match part {
                    ReflectedFormatPart::Literal(s) => {
                        out.push_str("{\"lit\":");
                        push_json_str(out, s);
                        out.push('}');
                    }
                    ReflectedFormatPart::Value(v) => {
                        let _ = write!(out, "{{\"val\":{v}}}");
                    }
                }
            }
            out.push(']');
        }
        ReflectedOperands::RefBody {
            target_body,
            target_symbol,
        } => {
            let _ = write!(out, ",\"target_body\":{target_body},\"target_symbol\":");
            push_opt_str(out, target_symbol.as_deref());
        }
        ReflectedOperands::MakeClosure {
            target_body,
            target_symbol,
            captures,
        } => {
            let _ = write!(out, ",\"target_body\":{target_body},\"target_symbol\":");
            push_opt_str(out, target_symbol.as_deref());
            out.push_str(",\"captures\":");
            push_usize_slice(out, captures);
        }
        ReflectedOperands::Call { callee, args } => {
            let _ = write!(out, ",\"callee\":{callee},\"args\":");
            push_usize_slice(out, args);
        }
        ReflectedOperands::CallDirect {
            target_body,
            target_symbol,
            args,
        } => {
            let _ = write!(out, ",\"target_body\":{target_body},\"target_symbol\":");
            push_opt_str(out, target_symbol.as_deref());
            out.push_str(",\"args\":");
            push_usize_slice(out, args);
        }
        ReflectedOperands::CallNative {
            native_id,
            native_name,
            native_symbol,
            native_takes_self,
            args,
        } => {
            let _ = write!(out, ",\"native_id\":{native_id},\"native_name\":");
            push_opt_str(out, native_name.as_deref());
            out.push_str(",\"native_symbol\":");
            push_opt_str(out, native_symbol.as_deref());
            out.push_str(",\"native_takes_self\":");
            match native_takes_self {
                Some(v) => out.push_str(if *v { "true" } else { "false" }),
                None => out.push_str("null"),
            }
            out.push_str(",\"args\":");
            push_usize_slice(out, args);
        }
        ReflectedOperands::CallPact {
            table,
            method,
            pacts,
            recv,
            args,
        } => {
            let _ = write!(out, ",\"table\":{table},\"method\":");
            push_opt_str(out, method.as_deref());
            out.push_str(",\"pacts\":");
            push_str_slice(out, pacts);
            let _ = write!(out, ",\"recv\":{recv},\"args\":");
            push_usize_slice(out, args);
        }
        ReflectedOperands::BulkEval { plan, args } => {
            let _ = write!(out, ",\"plan\":{plan},\"args\":");
            push_usize_slice(out, args);
        }
        ReflectedOperands::NewInstance {
            adt_id,
            adt_name,
            fields,
        } => {
            let _ = write!(out, ",\"adt_id\":{adt_id},\"adt_name\":");
            push_opt_str(out, adt_name.as_deref());
            out.push_str(",\"fields\":");
            push_usize_slice(out, fields);
        }
        ReflectedOperands::IsInstance {
            src,
            adt_id,
            adt_name,
        } => {
            let _ = write!(out, ",\"src\":{src},\"adt_id\":{adt_id},\"adt_name\":");
            push_opt_str(out, adt_name.as_deref());
        }
        ReflectedOperands::TraceEdge {
            callee_body,
            callee_symbol,
        } => {
            let _ = write!(out, ",\"callee_body\":{callee_body},\"callee_symbol\":");
            push_opt_str(out, callee_symbol.as_deref());
        }
    }
}
