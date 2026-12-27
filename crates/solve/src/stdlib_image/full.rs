//! Additional solved facts carried by the full standard library.
use super::*;
use crate::{
    frames::{FrameCol, FrameSchema},
    solver::{FreshElem, GuardedCall, IterGuard},
    unions::IsNarrow,
};
use parse::{Access, AccessKind, Argument, Call, Expr, ExprKind, Ident, Literal, Propagate};
use shared::Located;
use std::rc::Rc;

// Shipped rewrites currently contain method calls with propagated receivers
// and array arguments. Reject new forms instead of losing their semantics.
const MAX_DEPTH: usize = 64;

fn write_ident(w: &mut Writer, ident: &Ident, max: &mut u64) {
    track_max_node(max, ident.id);
    w_node(w, ident.id);
    w.location(ident.location);
    w.str(&ident.lexeme);
}

fn read_ident(r: &mut Reader<'_>) -> CodecResult<Ident> {
    Ok(Ident {
        id: r_node(r)?,
        location: r.location()?,
        lexeme: r.string()?,
    })
}

fn write_expr(w: &mut Writer, expr: &Expr, max: &mut u64, depth: usize) -> Result<(), String> {
    if depth >= MAX_DEPTH {
        return Err("stdlib rewrite nesting limit exceeded".into());
    }
    track_max_node(max, expr.id());
    w_node(w, expr.id());
    w.location(expr.location());
    match expr.kind() {
        ExprKind::Ident(id) => {
            w.u8(0);
            write_ident(w, id, max);
        }
        ExprKind::Literal(Literal::Array(items)) => {
            w.u8(1);
            w.u32(items.len() as u32);
            for item in items {
                write_expr(w, item, max, depth + 1)?;
            }
        }
        ExprKind::Literal(lit) => {
            w.u8(2);
            w_parse_lit(w, lit)?;
        }
        ExprKind::Access(Access::Dot {
            left,
            right,
            kind: AccessKind::Direct,
        }) => {
            w.u8(3);
            write_expr(w, left, max, depth + 1)?;
            write_expr(w, right, max, depth + 1)?;
        }
        ExprKind::Call(call) => {
            w.u8(4);
            write_expr(w, &call.left, max, depth + 1)?;
            w.u32(call.arguments.len() as u32);
            for arg in &call.arguments {
                w.opt(&arg.name, |w, id| write_ident(w, id, max));
                write_expr(w, &arg.value, max, depth + 1)?;
            }
        }
        ExprKind::Propagate(p) => {
            w.u8(5);
            write_expr(w, &p.expr, max, depth + 1)?;
        }
        _ => {
            return Err(format!(
                "unsupported stdlib rewrite at {:?}",
                expr.location()
            ));
        }
    }
    Ok(())
}

fn read_expr(r: &mut Reader<'_>, depth: usize) -> CodecResult<Expr> {
    if depth >= MAX_DEPTH {
        return Err(CodecError("stdlib rewrite nesting limit exceeded".into()));
    }
    let id = r_node(r)?;
    let at = r.location()?;
    let kind = match r.u8()? {
        0 => ExprKind::Ident(read_ident(r)?),
        1 => ExprKind::Literal(Literal::Array(r.vec(|r| read_expr(r, depth + 1))?)),
        2 => ExprKind::Literal(r_parse_lit(r)?),
        3 => ExprKind::Access(Access::Dot {
            left: read_expr(r, depth + 1)?,
            right: read_expr(r, depth + 1)?,
            kind: AccessKind::Direct,
        }),
        4 => ExprKind::Call(Call {
            left: read_expr(r, depth + 1)?,
            arguments: r.vec(|r| {
                Ok(Argument {
                    name: r.opt(read_ident)?,
                    value: read_expr(r, depth + 1)?,
                })
            })?,
        }),
        5 => ExprKind::Propagate(Propagate {
            expr: read_expr(r, depth + 1)?,
        }),
        tag => return Err(CodecError(format!("invalid stdlib rewrite tag {tag}"))),
    };
    Ok(Expr::with_id(kind, id, at))
}

fn write_schema(w: &mut Writer, schema: &Rc<FrameSchema>) {
    w.bool(schema.closed);
    w_fxindexmap(
        w,
        &schema.cols,
        |w, name| w.str(name),
        |w, col| {
            w.opt(&col.ty, |w, ty| w.ty(ty));
            w.opt(&col.dim, |w, &dim| w.dim(dim));
        },
    );
}

fn read_schema(r: &mut Reader<'_>) -> CodecResult<Rc<FrameSchema>> {
    Ok(Rc::new(FrameSchema {
        closed: r.bool()?,
        cols: r_fxindexmap(
            r,
            |r| r.string(),
            |r| {
                Ok(FrameCol {
                    ty: r.opt(|r| r.ty())?,
                    dim: r.opt(|r| r.dim())?,
                })
            },
        )?,
    }))
}

pub(super) fn write(w: &mut Writer, s: &Solver, max: &mut u64) -> Result<(), String> {
    w.u32(s.rewrites.len() as u32);
    for (&node, expr) in &s.rewrites {
        track_max_node(max, node);
        w_node(w, node);
        write_expr(w, expr, max, 0)?;
    }
    let mut node_key = |w: &mut Writer, &n: &NodeId| {
        track_max_node(max, n);
        w_node(w, n);
    };
    w_fxhashmap(w, &s.frame_schemas, &mut node_key, write_schema);
    w_fxhashmap(w, &s.frame_decs, |w, &d| w_dec(w, d), write_schema);
    w_fxhashmap(w, &s.is_narrows, node_key, |w, narrow| {
        w_dec(w, narrow.dec);
        w.ty(&narrow.positive);
        w.ty(&narrow.negative);
    });
    w_fxhashmap(
        w,
        &s.ephemeral_elems,
        |w, &d| w_dec(w, d),
        |w, elem| {
            let (tag, name) = match elem {
                FreshElem::Iterated(name) => (0, name),
                FreshElem::DictPair(name) => (1, name),
            };
            w.u8(tag);
            w.str(name);
        },
    );
    w.slice(&s.guarded_calls, |w, call| {
        w.location(call.at);
        w.opt(&call.callee, |w, &d| w_dec(w, d));
        w.slice(&call.arg_roots, |w, root| {
            w.opt(root, |w, (dec, path)| {
                w_dec(w, *dec);
                w.slice(path, w_guard_seg);
            })
        });
        w.slice(&call.guards, |w, guard| {
            w_dec(w, guard.dec);
            w.slice(&guard.path, w_guard_seg);
            w.bool(guard.inplace);
            w.location(guard.iterated_at);
            w.str(&guard.name);
        });
    });
    Ok(())
}

pub(super) fn read(r: &mut Reader<'_>, s: &mut Solver) -> CodecResult<()> {
    s.rewrites = r_fxindexmap(r, r_node, |r| read_expr(r, 0))?;
    s.frame_schemas = r_fxhashmap(r, r_node, read_schema)?;
    s.frame_decs = r_fxhashmap(r, r_dec, read_schema)?;
    s.is_narrows = r_fxhashmap(r, r_node, |r| {
        Ok(IsNarrow {
            dec: r_dec(r)?,
            positive: r.ty()?,
            negative: r.ty()?,
        })
    })?;
    s.ephemeral_elems = r_fxhashmap(r, r_dec, |r| match r.u8()? {
        0 => Ok(FreshElem::Iterated(r.string()?)),
        1 => Ok(FreshElem::DictPair(r.string()?)),
        tag => Err(CodecError(format!("invalid fresh element tag {tag}"))),
    })?;
    s.guarded_calls = r.vec(|r| {
        Ok(GuardedCall {
            at: r.location()?,
            callee: r.opt(r_dec)?,
            arg_roots: r.vec(|r| r.opt(|r| Ok((r_dec(r)?, r.vec(r_guard_seg)?))))?,
            guards: r.vec(|r| {
                Ok(IterGuard {
                    dec: r_dec(r)?,
                    path: r.vec(r_guard_seg)?,
                    inplace: r.bool()?,
                    iterated_at: r.location()?,
                    name: r.string()?,
                })
            })?,
        })
    })?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use shared::{Location, Span, Ty, units::Dim};

    #[test]
    fn full_tables_round_trip_with_nested_ids_and_optional_fields() {
        let mut s = Solver::new();
        let at = Location::new(3, Span::new(7, 12));
        let n = NodeId::from_raw(11);
        let d = DecId::from(4u32);
        let name = Ident {
            lexeme: "items".into(),
            location: at,
            id: NodeId::from_raw(99),
        };
        let receiver = Expr::with_id(ExprKind::Ident(name.clone()), n, at);
        let call = Call {
            left: receiver,
            arguments: vec![Argument {
                name: Some(name),
                value: Expr::with_id(ExprKind::Literal(Literal::Int(3)), NodeId::from_raw(25), at),
            }],
        };
        s.rewrites
            .insert(n, Expr::with_id(ExprKind::Call(call), n, at));
        let mut cols = FxIndexMap::default();
        cols.insert(
            "known".into(),
            FrameCol {
                ty: Some(Ty::Float),
                dim: Some(Dim::axis(0)),
            },
        );
        cols.insert(
            "opaque".into(),
            FrameCol {
                ty: None,
                dim: None,
            },
        );
        let frame = Rc::new(FrameSchema {
            cols,
            closed: false,
        });
        s.frame_schemas.insert(n, frame.clone());
        s.frame_decs.insert(d, frame);
        s.is_narrows.insert(
            n,
            IsNarrow {
                dec: d,
                positive: Ty::Int,
                negative: Ty::Null,
            },
        );
        s.ephemeral_elems
            .insert(d, FreshElem::DictPair("map".into()));
        s.ephemeral_elems
            .insert(DecId::from(5u32), FreshElem::Iterated("values".into()));
        let path = vec![GuardSeg::Field("items".into()), GuardSeg::Index];
        s.guarded_calls.push(GuardedCall {
            at,
            callee: Some(d),
            arg_roots: vec![None, Some((d, path.clone()))],
            guards: vec![IterGuard {
                dec: d,
                path: path.clone(),
                inplace: true,
                iterated_at: at,
                name: "rows".into(),
            }],
        });
        let mut writer = Writer::new();
        let mut max = 0;
        write(&mut writer, &s, &mut max).unwrap();
        assert_eq!(max, 99);
        let bytes = writer.into_bytes();
        let mut r = Reader::new(&bytes);
        let mut out = Solver::new();
        read(&mut r, &mut out).unwrap();
        assert_eq!(r.remaining(), 0);
        assert_eq!(format!("{:?}", out.rewrites), format!("{:?}", s.rewrites));
        for schema in [&out.frame_schemas[&n], &out.frame_decs[&d]] {
            assert!(!schema.closed);
            assert_eq!(schema.cols.keys().collect::<Vec<_>>(), ["known", "opaque"]);
            assert_eq!(schema.cols["known"].ty, Some(Ty::Float));
            assert_eq!(schema.cols["known"].dim, Some(Dim::axis(0)));
            assert!(schema.cols["opaque"].ty.is_none());
        }
        let narrow = &out.is_narrows[&n];
        assert_eq!(
            (narrow.dec, &narrow.positive, &narrow.negative),
            (d, &Ty::Int, &Ty::Null)
        );
        assert!(matches!(&out.ephemeral_elems[&d], FreshElem::DictPair(s) if s == "map"));
        assert!(
            matches!(&out.ephemeral_elems[&DecId::from(5u32)], FreshElem::Iterated(s) if s == "values")
        );
        let guarded = &out.guarded_calls[0];
        assert_eq!(guarded.at, at);
        assert_eq!(guarded.callee, Some(d));
        assert_eq!(guarded.arg_roots, [None, Some((d, path.clone()))]);
        assert!(guarded.guards[0].inplace);
        assert_eq!(guarded.guards[0].path, path);
        assert_eq!(guarded.guards[0].name, "rows");
        assert_eq!(guarded.guards[0].iterated_at, at);
        for end in [0, bytes.len() / 2, bytes.len() - 1] {
            assert!(read(&mut Reader::new(&bytes[..end]), &mut out).is_err());
        }
    }

    #[test]
    fn rejects_unknown_and_excessively_nested_rewrites() {
        let mut w = Writer::new();
        w_node(&mut w, NodeId::from_raw(2));
        w.location(Location::default());
        w.u8(255);
        let bytes = w.into_bytes();
        assert!(read_expr(&mut Reader::new(&bytes), 0).is_err());
        assert!(read_expr(&mut Reader::new(&bytes), MAX_DEPTH).is_err());
    }
}
