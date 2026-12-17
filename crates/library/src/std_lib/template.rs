//! `Template` & `Hole` — PEP 750-style cleavable interpolated templates (`t"..."`).
//!
//! `t"unknown flag {tok} (valid: {specs})"` keeps its static string chunks
//! (`strings`, length `holes.len() + 1`) and live unformatted values (`holes`)
//! separate until a consumer renders or transforms them:
//! - `t.strings` / `t.strings()` — static text chunks
//! - `t.holes` / `t.holes()` — `[Hole]` where each `Hole` has `.expr: str`, `.value: any`, `.render() -> str`
//! - `t.exprs()` — source expression strings inside each `{...}`
//! - `t.values()` — live values inside each `{...}`
//! - `t.render()` — lazily formats `t` identically to `f"..."`
//! - `t.join_with(|h| ...)` — custom rendering/escaping per hole (in `template.mim`)
//! - `t1 + t2`, `t + str`, `str + t` — preserves the `strings.len() == holes.len() + 1` invariant.

use std::any::TypeId;

use api::{ApiAdtKind, ApiVariantFields, Registry};
use macros::native;
use shared::{Len, Ty};
use vm::{
    BinOp, Ctx, Fields, Instance, RtErr, RtResult, Val,
    adt::{ApiAdtDescriptor, ApiVariantShape, InstanceOf, LinaAdt},
    anon,
    api::Api,
    conversion::{LinaType, TypeError},
};

/// One interpolation hole `{expr}` inside a `Template`: the source expression
/// text and the live, unformatted Mimas value.
pub struct HoleTy;

impl LinaAdt for HoleTy {
    fn descriptor(_reg: &Registry) -> ApiAdtDescriptor {
        ApiAdtDescriptor {
            name: "Hole",
            module: &[],
            kind: ApiAdtKind::Struct,
            doc: "One interpolated hole inside a `Template`: `.expr` holds the source expression text, `.value` holds the live value, and `.render()` formats it lazily.",
            variants: vec![ApiVariantShape {
                name: "Hole".into(),
                doc: "",
                fields: ApiVariantFields::Named(vec![
                    ("expr".into(), Ty::Str, None),
                    ("value".into(), Ty::Any, None),
                ]),
            }],
        }
    }
}

impl<'gc> LinaType<'gc> for HoleTy {
    fn lina_ty(reg: &Registry) -> Option<Ty> {
        Some(Ty::adt(reg.get::<HoleTy>()?.adt_id))
    }
    fn from_value(_ctx: Ctx<'gc>, v: Val<'gc>) -> Result<Self, TypeError> {
        match v {
            Val::Instance(_) => Ok(HoleTy),
            other => Err(TypeError {
                expected: "Hole".into(),
                got: format!("{other:?}"),
            }),
        }
    }
    fn into_value(self, _ctx: Ctx<'gc>) -> Val<'gc> {
        unreachable!("HoleTy is a marker -- InstanceOf carries the Hole instance")
    }
}

/// Cleavable interpolated template (`t"..."`) holding interleaved static text
/// chunks (`strings`, always `holes.len() + 1`) and live values (`holes`).
/// r[impl lina.str.template]
pub struct TemplateTy;

impl LinaAdt for TemplateTy {
    fn descriptor(reg: &Registry) -> ApiAdtDescriptor {
        let hole_ty = reg
            .get::<HoleTy>()
            .map(|b| Ty::adt(b.adt_id))
            .unwrap_or(Ty::Any);
        ApiAdtDescriptor {
            name: "Template",
            module: &[],
            kind: ApiAdtKind::Struct,
            doc: "A cleavable interpolated template (`t\"...\"`) holding interleaved static `.strings` and live `.holes` without premature stringification.",
            variants: vec![ApiVariantShape {
                name: "Template".into(),
                doc: "",
                fields: ApiVariantFields::Named(vec![
                    ("strings".into(), Ty::Array(Box::new(Ty::Str), Len::Unknown), None),
                    ("holes".into(), Ty::Array(Box::new(hole_ty), Len::Unknown), None),
                ]),
            }],
        }
    }
}

impl<'gc> LinaType<'gc> for TemplateTy {
    fn lina_ty(reg: &Registry) -> Option<Ty> {
        Some(Ty::adt(reg.get::<TemplateTy>()?.adt_id))
    }
    fn from_value(_ctx: Ctx<'gc>, v: Val<'gc>) -> Result<Self, TypeError> {
        match v {
            Val::Instance(_) => Ok(TemplateTy),
            other => Err(TypeError {
                expected: "Template".into(),
                got: format!("{other:?}"),
            }),
        }
    }
    fn into_value(self, _ctx: Ctx<'gc>) -> Val<'gc> {
        unreachable!("TemplateTy is a marker -- InstanceOf carries the Template instance")
    }
}

fn hole_struct_id<'gc>(ctx: Ctx<'gc>) -> RtResult<u32> {
    ctx.binding(TypeId::of::<HoleTy>())
        .map(|b| u32::from(b.adt_id))
        .ok_or_else(|| RtErr::Custom("Hole isn't registered -- install library::std first".into()))
}

fn template_struct_id<'gc>(ctx: Ctx<'gc>) -> RtResult<u32> {
    ctx.binding(TypeId::of::<TemplateTy>())
        .map(|b| u32::from(b.adt_id))
        .ok_or_else(|| {
            RtErr::Custom("Template isn't registered -- install library::std first".into())
        })
}

fn make_hole<'gc>(ctx: Ctx<'gc>, expr: &str, value: Val<'gc>) -> RtResult<Instance<'gc>> {
    let sid = hole_struct_id(ctx)?;
    let expr_val = Val::Str(ctx.intern(expr));
    Ok(ctx.new_instance(sid, Fields::new(vec![expr_val, value])))
}

fn make_template<'gc>(
    ctx: Ctx<'gc>,
    strings: Vec<Val<'gc>>,
    holes: Vec<Val<'gc>>,
) -> RtResult<Instance<'gc>> {
    let sid = template_struct_id(ctx)?;
    let s_arr = Val::Array(ctx.new_array(strings));
    let h_arr = Val::Array(ctx.new_array(holes));
    Ok(ctx.new_instance(sid, Fields::new(vec![s_arr, h_arr])))
}

fn unpack_template<'gc>(inst: Instance<'gc>) -> RtResult<(Vec<Val<'gc>>, Vec<Val<'gc>>)> {
    let borrowed = inst.0.borrow();
    let mut it = borrowed.fields.iter();
    let (Some(Val::Array(s_arr)), Some(Val::Array(h_arr))) = (it.next(), it.next()) else {
        return Err(RtErr::Custom("malformed Template instance".into()));
    };
    let strings = s_arr.0.borrow().iter().copied().collect();
    let holes = h_arr.0.borrow().iter().copied().collect();
    Ok((strings, holes))
}

fn unpack_hole<'gc>(inst: Instance<'gc>) -> RtResult<(String, Val<'gc>)> {
    let borrowed = inst.0.borrow();
    let mut it = borrowed.fields.iter();
    let (Some(Val::Str(expr)), Some(&val)) = (it.next(), it.next()) else {
        return Err(RtErr::Custom("malformed Hole instance".into()));
    };
    Ok((expr.as_str().to_string(), val))
}

pub(crate) fn output_parts<'gc>(ctx: Ctx<'gc>, v: Val<'gc>) -> Option<(String, Vec<String>, Vec<Val<'gc>>)> {
    let Val::Instance(inst) = v else { return None };
    if inst.0.borrow().struct_id != template_struct_id(ctx).ok()? {
        return None;
    }
    let (strings, holes) = unpack_template(inst).ok()?;
    let mut pattern = String::new();
    let mut names = Vec::new();
    let mut values = Vec::new();
    for (i, chunk) in strings.iter().enumerate() {
        let Val::Str(s) = chunk else { return None };
        pattern.push_str(&s.as_str().replace('{', "{{").replace('}', "}}"));
        if let Some(Val::Instance(h)) = holes.get(i) {
            let (name, value) = unpack_hole(*h).ok()?;
            pattern.push('{');
            pattern.push_str(&name);
            pattern.push('}');
            names.push(name);
            values.push(value);
        }
    }
    Some((pattern, names, values))
}

pub(crate) mod tpl {
    use super::*;

    /// `Template::of(head)` — constructs a plain `Template` with one static chunk and zero holes.
    #[native]
    pub fn of<'gc>(ctx: Ctx<'gc>, head: &str) -> RtResult<InstanceOf<'gc, TemplateTy>> {
        let s0 = Val::Str(ctx.intern(head));
        Ok(InstanceOf::new(make_template(ctx, vec![s0], vec![])?))
    }

    /// `t.hole(expr, value, after)` — returns a new `Template` with one appended hole and trailing static chunk.
    #[native]
    pub fn hole<'gc>(
        ctx: Ctx<'gc>,
        t: InstanceOf<'gc, TemplateTy>,
        expr: &str,
        value: anon::T<'gc>,
        after: &str,
    ) -> RtResult<InstanceOf<'gc, TemplateTy>> {
        let (mut strings, mut holes) = unpack_template(t.0)?;
        let h = make_hole(ctx, expr, value.0)?;
        holes.push(Val::Instance(h));
        strings.push(Val::Str(ctx.intern(after)));
        Ok(InstanceOf::new(make_template(ctx, strings, holes)?))
    }

    /// `t.render()` — lazily formats `t` into a `str` by interleaving static chunks and rendered values.
    #[native]
    pub fn render<'gc>(ctx: Ctx<'gc>, t: InstanceOf<'gc, TemplateTy>) -> RtResult<String> {
        let (strings, holes) = unpack_template(t.0)?;
        let mut out = String::new();
        for (i, s) in strings.iter().enumerate() {
            if let Val::Str(st) = s {
                out.push_str(st.as_str());
            }
            if let Some(Val::Instance(h)) = holes.get(i) {
                let (_, val) = unpack_hole(*h)?;
                ctx.render_text_into(&mut out, val)?;
            }
        }
        Ok(out)
    }

    /// `t.strings()` — returns the static text chunks (`len == t.len() + 1`).
    #[native]
    pub fn strings<'gc>(t: InstanceOf<'gc, TemplateTy>) -> RtResult<Vec<String>> {
        let (strings, _) = unpack_template(t.0)?;
        Ok(strings
            .into_iter()
            .map(|v| match v {
                Val::Str(s) => s.as_str().to_string(),
                _ => String::new(),
            })
            .collect())
    }

    /// `t.holes()` — returns all `[Hole]` entries in source order.
    #[native]
    pub fn holes<'gc>(t: InstanceOf<'gc, TemplateTy>) -> RtResult<Vec<InstanceOf<'gc, HoleTy>>> {
        let (_, holes) = unpack_template(t.0)?;
        let mut out = Vec::with_capacity(holes.len());
        for v in holes {
            let Val::Instance(inst) = v else {
                return Err(RtErr::Custom("malformed Hole in Template".into()));
            };
            out.push(InstanceOf::new(inst));
        }
        Ok(out)
    }

    /// `t.exprs()` — returns the source expression strings of each `{...}` hole.
    #[native]
    pub fn exprs<'gc>(t: InstanceOf<'gc, TemplateTy>) -> RtResult<Vec<String>> {
        let (_, holes) = unpack_template(t.0)?;
        let mut out = Vec::with_capacity(holes.len());
        for v in holes {
            let Val::Instance(inst) = v else {
                return Err(RtErr::Custom("malformed Hole in Template".into()));
            };
            let (expr, _) = unpack_hole(inst)?;
            out.push(expr);
        }
        Ok(out)
    }

    /// `t.values()` — returns the live, unformatted values of each `{...}` hole.
    #[native]
    pub fn values<'gc>(t: InstanceOf<'gc, TemplateTy>) -> RtResult<Vec<Val<'gc>>> {
        let (_, holes) = unpack_template(t.0)?;
        let mut out = Vec::with_capacity(holes.len());
        for v in holes {
            let Val::Instance(inst) = v else {
                return Err(RtErr::Custom("malformed Hole in Template".into()));
            };
            let (_, val) = unpack_hole(inst)?;
            out.push(val);
        }
        Ok(out)
    }

    /// `t.len()` — number of interpolation holes in this template.
    #[native]
    pub fn len<'gc>(t: InstanceOf<'gc, TemplateTy>) -> RtResult<i64> {
        let (_, holes) = unpack_template(t.0)?;
        Ok(holes.len() as i64)
    }

    /// `t.is_plain()` — `true` when the template has zero dynamic holes.
    #[native]
    pub fn is_plain<'gc>(t: InstanceOf<'gc, TemplateTy>) -> RtResult<bool> {
        let (_, holes) = unpack_template(t.0)?;
        Ok(holes.is_empty())
    }

    /// `h.render()` — lazily formats this hole's live value into a `str`.
    #[native]
    pub fn hole_render<'gc>(ctx: Ctx<'gc>, h: InstanceOf<'gc, HoleTy>) -> RtResult<String> {
        let (_, val) = unpack_hole(h.0)?;
        let mut out = String::new();
        ctx.render_text_into(&mut out, val)?;
        Ok(out)
    }

    /// `Template + Template`, `Template + str`, `str + Template` — merges adjacent
    /// static chunks so `strings.len() == holes.len() + 1` always holds.
    pub fn bin<'gc>(ctx: Ctx<'gc>, a: Val<'gc>, b: Val<'gc>, op: BinOp) -> RtResult<Val<'gc>> {
        if op != BinOp::Add {
            return Err(RtErr::invalid_bin(a, op, b));
        }
        let sid = template_struct_id(ctx)?;
        let is_tpl = |v: Val<'gc>| match v {
            Val::Instance(i) if i.0.borrow().struct_id == sid => Some(i),
            _ => None,
        };
        match (is_tpl(a), is_tpl(b)) {
            (Some(ia), Some(ib)) => {
                let (mut sa, mut ha) = unpack_template(ia)?;
                let (sb, hb) = unpack_template(ib)?;
                if let (Some(Val::Str(last_a)), Some(Val::Str(first_b))) = (sa.last(), sb.first()) {
                    let merged = format!("{}{}", last_a.as_str(), first_b.as_str());
                    *sa.last_mut().unwrap() = Val::Str(ctx.intern(&merged));
                    sa.extend(sb.into_iter().skip(1));
                } else {
                    sa.extend(sb);
                }
                ha.extend(hb);
                Ok(Val::Instance(make_template(ctx, sa, ha)?))
            }
            (Some(ia), None) => {
                let Val::Str(rhs) = b else {
                    return Err(RtErr::invalid_bin(a, op, b));
                };
                let (mut sa, ha) = unpack_template(ia)?;
                if let Some(Val::Str(last_a)) = sa.last() {
                    let merged = format!("{}{}", last_a.as_str(), rhs.as_str());
                    *sa.last_mut().unwrap() = Val::Str(ctx.intern(&merged));
                } else {
                    sa.push(Val::Str(rhs));
                }
                Ok(Val::Instance(make_template(ctx, sa, ha)?))
            }
            (None, Some(ib)) => {
                let Val::Str(lhs) = a else {
                    return Err(RtErr::invalid_bin(a, op, b));
                };
                let (mut sb, hb) = unpack_template(ib)?;
                if let Some(Val::Str(first_b)) = sb.first() {
                    let merged = format!("{}{}", lhs.as_str(), first_b.as_str());
                    sb[0] = Val::Str(ctx.intern(&merged));
                } else {
                    sb.insert(0, Val::Str(lhs));
                }
                Ok(Val::Instance(make_template(ctx, sb, hb)?))
            }
            (None, None) => Err(RtErr::invalid_bin(a, op, b)),
        }
    }
}

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add_adt::<HoleTy>();
    api.add_method_named("render", tpl::hole_render);

    api.add_adt::<TemplateTy>();
    api.add_assoc_of::<TemplateTy, _, _>("of", tpl::of);
    api.add_method_named("hole", tpl::hole);
    api.add_method_named("render", tpl::render);
    api.add_method_named("strings", tpl::strings);
    api.add_method_named("holes", tpl::holes);
    api.add_method_named("exprs", tpl::exprs);
    api.add_method_named("values", tpl::values);
    api.add_method_named("len", tpl::len);
    api.add_method_named("is_plain", tpl::is_plain);
    api.add_bin_op::<TemplateTy, _>(tpl::bin);
}
