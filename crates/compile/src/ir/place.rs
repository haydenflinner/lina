use crate::OperandKind;
use crate::ir::{BinOp, Constant, InstId, Ir, Local, Lower};
use parse::{Access, AccessKind, Expr, ExprKind};
use solve::components::AdtId;

pub(crate) trait Place {
    fn place(&self, ir: &mut Ir) -> Option<PlaceTarget>;
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum PlaceTarget {
    Variable(Local),
    /// A top-level `let` slot: an entry-body local, reachable from any body.
    Entry(Local),
    Index {
        array: InstId,
        index: InstId,
    },
    Field {
        receiver: InstId,
        slot: u32,
    },
    /// A common field on a union. Each member layout owns its own slot.
    UnionField {
        receiver: InstId,
        accesses: Vec<(AdtId, u32)>,
    },
}

impl PlaceTarget {
    pub(crate) fn load(self, ir: &mut Ir) -> InstId {
        match self {
            PlaceTarget::Variable(variable) => ir.current().get_local(variable),
            PlaceTarget::Entry(variable) => ir.current().get_entry(variable),
            PlaceTarget::Index { array, index } => {
                ir.current().get_index(array, index, AccessKind::Direct)
            }
            PlaceTarget::Field { receiver, slot } => {
                ir.current().get_field(receiver, slot, AccessKind::Direct)
            }
            PlaceTarget::UnionField { receiver, accesses } => {
                union_field_load(ir, receiver, &accesses)
            }
        }
    }

    pub(crate) fn store(self, ir: &mut Ir, value: InstId) -> InstId {
        match self {
            PlaceTarget::Variable(variable) => ir.current().set_local(variable, value),
            PlaceTarget::Entry(variable) => ir.current().set_entry(variable, value),
            PlaceTarget::Index { array, index } => ir.current().set_index(array, index, value),
            PlaceTarget::Field { receiver, slot } => ir.current().set_field(receiver, slot, value),
            PlaceTarget::UnionField { receiver, accesses } => {
                union_field_store(ir, receiver, &accesses, value)
            }
        }
    }
}

fn union_field_cases(
    ir: &mut Ir,
    accesses: &[(AdtId, u32)],
    receiver: InstId,
    mut on_match: impl FnMut(&mut crate::ir::BlockWriter<'_>, u32),
) {
    let merge = ir.push_block("union_field_place_merge");
    let fallthrough = ir.push_block("union_field_place_fallback");
    let cases: Vec<_> = accesses
        .iter()
        .enumerate()
        .map(|(i, _)| ir.push_block(&format!("union_field_place_{i}")))
        .collect();
    ir.current()
        .jump(*cases.first().expect("a union has a member"));
    for (i, ((layout, slot), block)) in accesses.iter().zip(&cases).enumerate() {
        let next = cases.get(i + 1).copied().unwrap_or(fallthrough);
        ir.in_block(*block, |b| {
            let tag = b.is_instance(receiver, *layout);
            b.jump_if_false(tag, next);
            on_match(b, *slot);
            b.jump(merge);
        });
    }
    ir.target(fallthrough);
    ir.current().panic();
    ir.target(merge);
}

fn union_field_load(ir: &mut Ir, receiver: InstId, accesses: &[(AdtId, u32)]) -> InstId {
    // The branch helper above is statement-shaped. A load needs phi inputs, so
    // spell the same dispatch with the values carried out.
    let merge = ir.push_block("union_field_load_merge");
    let fallthrough = ir.push_block("union_field_load_fallback");
    let cases: Vec<_> = accesses
        .iter()
        .enumerate()
        .map(|(i, _)| ir.push_block(&format!("union_field_load_{i}")))
        .collect();
    ir.current()
        .jump(*cases.first().expect("a union has a member"));
    let mut branches = Vec::new();
    for (i, ((layout, slot), block)) in accesses.iter().zip(&cases).enumerate() {
        let next = cases.get(i + 1).copied().unwrap_or(fallthrough);
        ir.in_block(*block, |b| {
            let tag = b.is_instance(receiver, *layout);
            b.jump_if_false(tag, next);
            let value = b.get_field(receiver, *slot, AccessKind::Direct);
            let end = b.id();
            b.jump(merge);
            branches.push((end, value));
        });
    }
    ir.target(fallthrough);
    ir.current().panic();
    ir.target(merge);
    ir.current().phi(branches)
}

fn union_field_store(
    ir: &mut Ir,
    receiver: InstId,
    accesses: &[(AdtId, u32)],
    value: InstId,
) -> InstId {
    union_field_cases(ir, accesses, receiver, |b, slot| {
        b.set_field(receiver, slot, value);
    });
    value
}

impl Place for Access {
    fn place(&self, ir: &mut Ir) -> Option<PlaceTarget> {
        match self {
            Access::Identity { right: _ } => {
                unreachable!("Access::Identity is never produced by the parser")
            }
            Access::Dot {
                left,
                right,
                kind: _,
            } => {
                let recv = left.id();
                let receiver = left.lower(ir)?;
                let slot = match right.kind() {
                    ExprKind::Literal(parse::Literal::Int(i)) => u32::try_from(*i).unwrap(),
                    ExprKind::Ident(ident) => {
                        u32::try_from(ir.field_index(recv, &ident.lexeme)).unwrap()
                    }
                    _ => unreachable!(),
                };

                Some(PlaceTarget::Field { receiver, slot })
            }
            Access::DoubleColon { left: _, right: _ } => {
                unreachable!(
                    "module-qualified Access::DoubleColon is not an assignable place; rejected by solver"
                )
            }
            Access::Square { left, key, kind: _ } => {
                let array = left.lower(ir)?;
                let index = key.lower(ir)?;

                Some(PlaceTarget::Index { array, index })
            }
        }
    }
}

impl Place for Expr {
    fn place(&self, ir: &mut Ir) -> Option<PlaceTarget> {
        // idents resolve off the enclosing Expr's NodeId -- Ident itself has no id
        if let ExprKind::Ident(_) = self.kind() {
            let dec = ir.node_dec(self.id());
            let local = ir.local_for(dec);
            if ir.body_for_dec(dec) != ir.current_body {
                return Some(PlaceTarget::Entry(local));
            }
            // a local in a capture cell is the cell's one slot
            // r[impl lina.closure.capture-ref]
            if ir.is_cell(dec) {
                let receiver = ir.current().get_local(local);
                return Some(PlaceTarget::Field { receiver, slot: 0 });
            }
            return Some(PlaceTarget::Variable(local));
        }
        // `xs[0↑] = v`: the index counts from the far edge
        // (r[impl lina.index.arrow])
        if let ExprKind::Access(Access::Square { left, key, .. }) = self.kind()
            && ir.resolutions.index_from_end.contains(&self.id())
        {
            let array = left.lower(ir)?;
            let index = key.lower(ir)?;
            let len = ir.current().len(array);
            let one = ir.current().constant(Constant::Int(1));
            let last = ir.current().bin(BinOp::Sub, len, one, OperandKind::Int);
            let index = ir.current().bin(BinOp::Sub, last, index, OperandKind::Int);
            return Some(PlaceTarget::Index { array, index });
        }
        if let ExprKind::Access(Access::Dot { left, right, .. }) = self.kind() {
            let recv = left.id();
            let receiver = left.lower(ir)?;
            if let Some(accesses) = ir.resolutions.union_field_accesses.get(&self.id()).cloned() {
                return Some(PlaceTarget::UnionField { receiver, accesses });
            }
            let slot = match right.kind() {
                ExprKind::Literal(parse::Literal::Int(i)) => u32::try_from(*i).unwrap(),
                ExprKind::Ident(ident) => {
                    u32::try_from(ir.field_index(recv, &ident.lexeme)).unwrap()
                }
                _ => unreachable!(),
            };
            return Some(PlaceTarget::Field { receiver, slot });
        }
        self.kind().place(ir)
    }
}

impl Place for ExprKind {
    fn place(&self, ir: &mut Ir) -> Option<PlaceTarget> {
        match self {
            ExprKind::Access(access) => access.place(ir),
            ExprKind::Ident(_) => unreachable!("idents are handled in `Place for Expr`"),
            _ => unreachable!("attempted to emit non-place expression as place"),
        }
    }
}
