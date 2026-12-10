//! `E::parse(s) -> E?` and `e.name() -> str` for an enum whose variants carry no data.
//!
//! Values reach a page as text (data cards, JSON, CLI flags), so pages kept string
//! pseudo-enums (`kind == "path"`), where a typo compiles. Both methods are derived: the
//! solver rewrites the call into a `match` over the variants, so nothing new runs at run
//! time. A variant's text is its name as written (`Red`), or, under
//! `#[ts(string_union, style)]`, its name in that case style, the same text tsgen ejects.
//! An enum that defines its own `parse` or `name` keeps it.
// r[impl lina.enum.text]

use crate::{FxHashMap, components::*, solver::Solver};
use parse::{
    Access, Expr, ExprKind, Ident, Literal, Match, MatchCase,
    components::{Pat, PatKind},
};
use shared::{Located, Location};

/// How `#[ts(string_union, …)]` spells a variant's text.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum CaseStyle {
    Pascal,
    Camel,
    Snake,
    Dash,
    AllCaps,
}

impl CaseStyle {
    fn parse(s: &str) -> Option<Self> {
        match s {
            "pascal_case" | "PascalCase" | "pascal" => Some(Self::Pascal),
            "camel_case" | "camelCase" | "camel" => Some(Self::Camel),
            "snake_case" | "snake" => Some(Self::Snake),
            "dash_case" | "dash-case" | "kebab_case" | "kebab-case" | "dash" | "kebab" => Some(Self::Dash),
            "all_caps" | "ALL_CAPS" | "screaming_snake" => Some(Self::AllCaps),
            _ => None,
        }
    }

    /// The style an enum's attributes name: `#[ts(string_union)]` alone is snake case.
    pub(crate) fn of(attrs: &[parse::Attribute]) -> Option<Self> {
        attrs.iter().find_map(|a| {
            (a.name.lexeme == "ts" && a.args.first().map(String::as_str) == Some("string_union"))
                .then(|| a.args.get(1).and_then(|s| Self::parse(s)).unwrap_or(Self::Snake))
        })
    }

    /// `variant` (PascalCase) in this style. Matches tsgen's `names::format_variant`.
    pub(crate) fn format(self, variant: &str) -> String {
        let words = split_words(variant);
        let cap = |w: &String| {
            let mut c = w.chars();
            c.next().map(|f| f.to_ascii_uppercase().to_string() + &c.as_str().to_ascii_lowercase()).unwrap_or_default()
        };
        match self {
            Self::Pascal => words.iter().map(cap).collect(),
            Self::Camel => words.iter().enumerate().map(|(i, w)| if i == 0 { w.to_ascii_lowercase() } else { cap(w) }).collect(),
            Self::Snake => words.iter().map(|w| w.to_ascii_lowercase()).collect::<Vec<_>>().join("_"),
            Self::Dash => words.iter().map(|w| w.to_ascii_lowercase()).collect::<Vec<_>>().join("-"),
            Self::AllCaps => words.iter().map(|w| w.to_ascii_uppercase()).collect::<Vec<_>>().join("_"),
        }
    }
}

fn split_words(s: &str) -> Vec<String> {
    let mut words = Vec::new();
    let mut cur = String::new();
    let chars: Vec<char> = s.chars().collect();
    for (i, &c) in chars.iter().enumerate() {
        if c == '_' || c == '-' {
            if !cur.is_empty() {
                words.push(std::mem::take(&mut cur));
            }
            continue;
        }
        let prev_lower = i > 0 && chars[i - 1].is_ascii_lowercase();
        let next_lower = chars.get(i + 1).is_some_and(|n| n.is_ascii_lowercase());
        if c.is_ascii_uppercase() && !cur.is_empty() && (prev_lower || next_lower) {
            words.push(std::mem::take(&mut cur));
        }
        cur.push(c);
    }
    if !cur.is_empty() {
        words.push(cur);
    }
    words
}

pub(crate) type EnumStyles = FxHashMap<AdtId, CaseStyle>;

impl Solver {
    /// Each variant of a data-free enum with its text, in declaration order.
    pub(crate) fn unit_enum_texts(&self, aid: AdtId) -> Option<Vec<(String, String)>> {
        let aid = self.enum_parent(aid).unwrap_or(aid);
        let adt = &self.adts[aid];
        if !adt.flags.contains(AdtFlags::IS_ENUM) || adt.variants.is_empty() || !adt.variants.values().all(|v| v.is_empty()) {
            return None;
        }
        let style = self.enum_styles.get(&aid).copied();
        Some(adt.variants.keys().map(|v| (v.clone(), style.map_or_else(|| v.clone(), |s| s.format(v)))).collect())
    }

    /// `E::parse(s)` as `match s { "red" => E::Red, …, _ => null }`. `head` is the `E`
    /// the caller wrote, so each arm names the variant through the same path.
    pub(crate) fn derive_enum_parse(&self, aid: AdtId, head: &Expr, arg: &Expr, at: Location) -> Option<Expr> {
        if self.adts[aid].impls.contains_key("parse") {
            return None;
        }
        let texts = self.unit_enum_texts(aid)?;
        let mut cases: Vec<MatchCase> = texts
            .into_iter()
            .map(|(variant, text)| {
                let body = variant_path(head, &variant, at);
                MatchCase::new(Pat::new(PatKind::Literal(Literal::String(text)), at), None, body)
            })
            .collect();
        cases.push(MatchCase::new(
            Pat::new(PatKind::Ident(Ident::new("_", at)), at),
            None,
            Expr::new(ExprKind::Literal(Literal::Null), at),
        ));
        Some(Expr::new(Match::new(arg.clone(), cases, false).into(), at))
    }

    /// `e.name()` as `match e { E::Red => "red", … }`, when the enum's own name
    /// resolves to it here.
    pub(crate) fn derive_enum_name(&mut self, aid: AdtId, recv: &Expr, at: Location) -> Option<Expr> {
        let aid = self.enum_parent(aid).unwrap_or(aid);
        if self.adts[aid].impls.contains_key("name") {
            return None;
        }
        let texts = self.unit_enum_texts(aid)?;
        let name = self.adts[aid].name.clone();
        let mut head = Expr::new(ExprKind::Ident(Ident::new(name.clone(), at)), at);
        let resolves = |s: &mut Self, head: &Expr| {
            matches!(s.resolve_path_head(head), Ok(Ty::Adt(a, _) | Ty::Identity(a, _)) if a == aid)
        };
        if !resolves(self, &head) {
            // an enum of a module (`use "kit" as k;` on a page, or `module k;`
            // in a file): name it through its module, `k::Kind`
            // (r[impl lina.use.page.as])
            let module = self.decs.iter().find_map(|(_, d)| match d.kind {
                DecKind::Adt(a) if a == aid => Some(d.module),
                _ => None,
            })?;
            let module_name = self.adts.get(module).map(|m| m.name.clone())?;
            let module_name = module_name
                .strip_prefix("<module:")
                .and_then(|n| n.strip_suffix('>'))
                .map_or(module_name.clone(), str::to_string);
            let left = Expr::new(ExprKind::Ident(Ident::new(module_name, at)), at);
            head = Expr::new(Access::DoubleColon { left, right: Ident::new(name, at) }.into(), at);
            if !resolves(self, &head) {
                return None;
            }
        }
        let cases = texts
            .into_iter()
            .map(|(variant, text)| {
                let pat = Pat::new(PatKind::Variant(Box::new(variant_path(&head, &variant, at))), at);
                MatchCase::new(pat, None, Expr::new(ExprKind::Literal(Literal::String(text)), at))
            })
            .collect();
        Some(Expr::new(Match::new(recv.clone(), cases, false).into(), at))
    }
}

fn variant_path(head: &Expr, variant: &str, at: Location) -> Expr {
    Expr::new(
        Access::DoubleColon { left: Expr::new(head.kind().clone(), head.location()), right: Ident::new(variant, at) }.into(),
        at,
    )
}
