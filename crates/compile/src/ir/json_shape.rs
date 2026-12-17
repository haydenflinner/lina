//! The shape descriptor a `json::decode` call carries: its expected type, written in the small
//! grammar `library/src/std_lib/json.rs` parses (`Shape`). Struct and enum types become
//! numbered defs so a recursive type stays finite.
// r[impl lina.std.json]

use solve::{
    Resolutions,
    components::{AdtId, Ty},
};

/// The descriptor for `ty`, e.g. `@0;S7(s,i,?@0)` for `struct Node { name: str, n: int,
/// next: Node? }`.
pub(crate) fn shape_of(res: &Resolutions, ty: &Ty) -> String {
    describe(res, ty, None)
}

pub(super) fn describe(res: &Resolutions, ty: &Ty, layouts: Option<&mut Vec<AdtId>>) -> String {
    let mut w = Writer {
        res,
        defs: Vec::new(),
        keys: Vec::new(),
        layouts,
    };
    let top = w.ty(ty, 0);
    let mut out = top;
    for d in &w.defs {
        out.push(';');
        out.push_str(d);
    }
    out
}

struct Writer<'r, 'a> {
    layouts: Option<&'a mut Vec<AdtId>>,
    res: &'r Resolutions,
    /// Finished def texts, by def index.
    defs: Vec<String>,
    /// The instantiation each def stands for (`Debug` text of the adt and its args).
    keys: Vec<String>,
}

impl Writer<'_, '_> {
    fn ty(&mut self, ty: &Ty, depth: usize) -> String {
        if depth > 64 {
            return "a".into();
        }
        match ty {
            Ty::Unit | Ty::Null => "n".into(),
            Ty::Bool => "b".into(),
            Ty::Int => "i".into(),
            Ty::Float => "f".into(),
            Ty::Str => "s".into(),
            Ty::Option(inner) => format!("?{}", self.ty(inner, depth + 1)),
            Ty::Array(inner, _) => format!("[{}", self.ty(inner, depth + 1)),
            Ty::Dict(k, v) => format!("{{{}{}", self.ty(k, depth + 1), self.ty(v, depth + 1)),
            Ty::Tuple(items) => {
                let parts: Vec<String> = items.iter().map(|t| self.ty(t, depth + 1)).collect();
                format!("({})", parts.join(","))
            }
            Ty::Graded(inner, _) => self.ty(inner, depth),
            Ty::Adt(aid, args) | Ty::Identity(aid, args) => self.adt(*aid, args, depth),
            _ => "a".into(),
        }
    }

    /// `std::parse::Value`, the dynamic JSON tree: decoded whole rather than as an enum of
    /// `{"Object": …}` payloads. Known by its name and its six variants.
    fn is_parse_value(&self, aid: AdtId) -> bool {
        let adt = &self.res.adts[aid];
        if adt.name != "Value" || adt.dispatch_ids.len() != 6 {
            return false;
        }
        let mut names: Vec<&str> = adt
            .dispatch_ids
            .iter()
            .map(|l| {
                let n = self.res.adts[*l].name.as_str();
                n.rsplit("::").next().unwrap_or(n)
            })
            .collect();
        names.sort_unstable();
        names == ["Array", "Bool", "Null", "Number", "Object", "String"]
    }

    fn adt(&mut self, aid: AdtId, args: &[Ty], depth: usize) -> String {
        if self.is_parse_value(aid) {
            return "v".into();
        }
        let key = format!("{aid:?}{args:?}");
        if let Some(i) = self.keys.iter().position(|k| *k == key) {
            return format!("@{i}");
        }
        let index = self.defs.len();
        self.keys.push(key);
        self.defs.push(String::new());
        let adt = &self.res.adts[aid];
        let subst: Vec<(shared::ParamId, Ty)> = adt
            .type_params
            .iter()
            .copied()
            .zip(args.iter().cloned())
            .collect();
        let is_enum = adt.dispatch_ids.first() != Some(&aid);
        let def = if is_enum {
            let layouts = adt.dispatch_ids.clone();
            let mut parts = Vec::new();
            for l in layouts {
                let members = self.members(l, &subst, depth);
                parts.push(format!("{}({members})", l.index()));
            }
            format!("E({})", parts.join(","))
        } else {
            let members = self.members(aid, &subst, depth);
            format!("S{}({members})", aid.index())
        };
        self.defs[index] = def;
        format!("@{index}")
    }

    fn members(&mut self, aid: AdtId, subst: &[(shared::ParamId, Ty)], depth: usize) -> String {
        if let Some(layouts) = &mut self.layouts {
            layouts.push(aid);
        }
        let tys = self.res.adts[aid].member_tys.clone();
        let parts: Vec<String> = tys
            .iter()
            .map(|t| self.ty(&substitute(t, subst), depth + 1))
            .collect();
        parts.join(",")
    }
}

/// `ty` with each declared param of the adt replaced by the call site's argument.
fn substitute(ty: &Ty, subst: &[(shared::ParamId, Ty)]) -> Ty {
    match ty {
        Ty::Param(p) => subst
            .iter()
            .find(|(q, _)| q == p)
            .map_or_else(|| ty.clone(), |(_, t)| t.clone()),
        Ty::Option(i) => Ty::Option(Box::new(substitute(i, subst))),
        Ty::Array(i, l) => Ty::Array(Box::new(substitute(i, subst)), l.clone()),
        Ty::Dict(k, v) => Ty::Dict(
            Box::new(substitute(k, subst)),
            Box::new(substitute(v, subst)),
        ),
        Ty::Tuple(items) => Ty::Tuple(items.iter().map(|t| substitute(t, subst)).collect()),
        Ty::Adt(a, args) => Ty::Adt(*a, args.iter().map(|t| substitute(t, subst)).collect()),
        Ty::Identity(a, args) => {
            Ty::Identity(*a, args.iter().map(|t| substitute(t, subst)).collect())
        }
        t => t.clone(),
    }
}
