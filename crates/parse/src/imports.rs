//! Import policy shared by files and page stores.
use crate::{HostImports, ItemKind, StmtKind, Use, inspect_module};
use shared::Located;

mod slice;
pub use slice::{blank, foreign_law_lines, slice, waiting};

/// A quoted dependency in the source. Named and namespace imports belong
/// to tsgen. Only a default binding selects a Lina module namespace.
pub struct Request {
    pub name: String,
    pub alias: Option<String>,
    pub embed: bool,
    pub granting: Option<String>,
    pub span: shared::Span,
}

pub fn requests(src: &str) -> Vec<Request> {
    if !src.contains("use") && !src.contains("embed") {
        return vec![];
    }
    let (ast, _) = inspect_module("<imports>", src);
    let mut out = Vec::new();
    for stmt in ast.own_stmts() {
        let StmtKind::Item(item) = stmt.kind() else {
            continue;
        };
        let ItemKind::Use(Use::Host(host)) = item.kind() else {
            continue;
        };
        let alias = match &host.imports {
            None => None,
            Some(HostImports::Default(alias)) => Some(alias.lexeme.clone()),
            Some(_) => continue,
        };
        let name = host.name.trim();
        if name.is_empty() {
            continue;
        }
        out.push(Request {
            name: name.to_owned(),
            alias,
            embed: host.embed,
            granting: host.grants.as_ref().map(|gs| {
                gs.iter()
                    .map(|g| g.lexeme.as_str())
                    .collect::<Vec<_>>()
                    .join(", ")
            }),
            span: item.location().span,
        });
    }
    out
}

/// A page name searches the store, an explicit file searches its parent,
/// and only an unsuffixed bare name can fall through to a host module.
pub struct ImportTarget<'a> {
    pub stem: &'a str,
    pub files: Vec<String>,
    pub page: bool,
    pub local: bool,
    pub named: bool,
}

impl<'a> ImportTarget<'a> {
    pub fn new(spec: &'a str) -> Self {
        let named = spec.starts_with("page:");
        let page = named || spec.ends_with(".memex");
        let stem = page_stem(spec);
        let path = spec.starts_with("./") || spec.starts_with("../") || spec.starts_with('/');
        let local = !named && (path || page || spec.ends_with(".lina"));
        let files = if page {
            vec![format!("{stem}.memex")]
        } else if spec.ends_with(".lina") {
            vec![format!("{stem}.lina")]
        } else {
            vec![format!("{stem}.lina"), format!("{stem}.memex")]
        };
        Self {
            stem,
            files,
            page,
            local,
            named,
        }
    }
}

pub fn page_mark(name: &str) -> String {
    format!("//# page: {}\n", page_stem(name))
}

/// Mask imported checks without moving the byte spans of declarations.
/// The parser also emits test items for assertions inside functions.
/// Those have no independent statement to cut.
pub fn module_source(src: &str) -> String {
    if !src.contains("check") {
        return src.to_owned();
    }
    let (ast, _) = inspect_module("module", src);
    let mut bytes = src.as_bytes().to_vec();
    for stmt in ast.own_stmts() {
        if let StmtKind::Item(item) = stmt.kind()
            && let ItemKind::Tests(tests) = item.kind()
            && tests.top_check
        {
            let span = item.location().span;
            let Some(slice) = bytes.get_mut(span.start..span.end) else {
                continue;
            };
            for b in slice {
                if !matches!(*b, b'\n' | b'\r') {
                    *b = b' ';
                }
            }
        }
    }
    String::from_utf8(bytes).expect("whole parser spans are UTF-8")
}

/// Hosts supply a canonical file or page identity. An alias changes the
/// namespace emitted, but cannot turn a back edge into a new dependency.
pub struct ImportWalk<K> {
    active: Vec<K>,
    seen: std::collections::HashSet<(K, Option<String>)>,
}

impl<K: Clone + Eq + std::hash::Hash> ImportWalk<K> {
    pub fn new() -> Self {
        Self {
            active: vec![],
            seen: Default::default(),
        }
    }

    pub fn enter(&mut self, key: K, alias: Option<&str>) -> Result<bool, Vec<K>> {
        if let Some(i) = self.active.iter().position(|p| *p == key) {
            let mut cycle = self.active[i..].to_vec();
            cycle.push(key);
            return Err(cycle);
        }
        if !self.seen.insert((key.clone(), alias.map(str::to_owned))) {
            return Ok(false);
        }
        self.active.push(key);
        Ok(true)
    }

    pub fn leave(&mut self) {
        self.active.pop().expect("unbalanced import walk");
    }

    pub fn count(&self) -> usize {
        self.seen.len()
    }
}

pub fn page_stem(name: &str) -> &str {
    let path = name
        .strip_prefix("page:")
        .unwrap_or(name)
        .trim_start_matches("./");
    path.strip_suffix(".memex")
        .or_else(|| path.strip_suffix(".lina"))
        .unwrap_or(path)
}

/// The fetch queue and the splice must request the same child. Resolve
/// relative names in the importing page's directory in the page store.
pub fn child_name(parent: &str, spec: &str) -> String {
    if !spec.starts_with("./") && !spec.starts_with("../") {
        return spec.to_owned();
    }
    let mut parts: Vec<_> = page_stem(parent).split('/').collect();
    parts.pop();
    for part in spec.split('/') {
        match part {
            "." | "" => {}
            ".." if parts.last().is_some_and(|p| *p != "..") => {
                parts.pop();
            }
            _ => parts.push(part),
        }
    }
    format!("./{}", parts.join("/"))
}
