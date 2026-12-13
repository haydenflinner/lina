// #![warn(missing_docs)]
#![warn(clippy::dbg_macro)]
#![warn(clippy::print_stdout)]
#![warn(clippy::map_unwrap_or)]
#![warn(clippy::similar_names)]
#![warn(clippy::todo)]
#![warn(clippy::unimplemented)]
#![warn(clippy::undocumented_unsafe_blocks)]
// temporary
#![allow(clippy::result_large_err)]

pub mod lex {
    mod lexer;
    mod tok;
    pub use lexer::*;
    pub use tok::*;
}

pub mod components {
    mod annotation;
    mod binding;
    mod macros;
    mod pat;
    mod poison;
    mod type_param;
    pub use annotation::*;
    pub use binding::*;
    pub use pat::*;
    pub use poison::*;
    pub use type_param::*;
}

pub mod expr {
    #[allow(clippy::module_inception)]
    mod expr;
    pub use expr::*;
    mod expr_kinds {
        mod absolve;
        mod access;
        mod atom;
        mod block;
        mod r#break;
        mod call;
        mod closure;
        mod coalescence;
        mod collect;
        mod r#continue;
        mod propagate;
        mod equality;
        mod evaluation;
        mod r#for;
        mod fstring;
        mod grouping;
        mod ident;
        mod r#if;
        mod r#in;
        mod is;
        mod literal;
        mod logical;
        mod r#loop;
        mod r#match;
        mod raise;
        mod range;
        mod r#return;
        mod unary;
        mod unwrap;
        mod r#while;
        pub use absolve::*;
        pub use access::*;
        pub use atom::*;
        pub use block::*;
        pub use r#break::*;
        pub use call::*;
        pub use closure::*;
        pub use coalescence::*;
        pub use collect::*;
        pub use r#continue::*;
        pub use propagate::*;
        pub use equality::*;
        pub use evaluation::*;
        pub use r#for::*;
        pub use fstring::*;
        pub use grouping::*;
        pub use ident::*;
        pub use r#if::*;
        pub use r#in::*;
        pub use is::*;
        pub use literal::*;
        pub use logical::*;
        pub use r#loop::*;
        pub use r#match::*;
        pub use raise::*;
        pub use range::*;
        pub use r#return::*;
        pub use unary::*;
        pub use unwrap::*;
        pub use r#while::*;
    }
    pub use expr_kinds::*;
}

pub mod stmt {
    #[allow(clippy::module_inception)]
    mod stmt;
    pub use stmt::*;
    mod stmt_kinds {
        mod assignment;
        mod r#let;
        mod module;
        mod needs;
        mod unit;
        pub use assignment::*;
        pub use r#let::*;
        pub use module::*;
        pub use needs::*;
        pub use unit::*;
    }
    pub use stmt_kinds::*;
}

pub mod item {
    #[allow(clippy::module_inception)]
    mod item;
    pub use item::*;
    mod item_kinds {
        mod r#const;
        mod r#enum;
        mod function;
        mod r#impl;
        mod pact;
        mod r#struct;
        mod tests;
        mod type_alias;
        mod r#use;
        pub use r#const::*;
        pub use r#enum::*;
        pub use function::*;
        pub use r#impl::*;
        pub use pact::*;
        pub use r#struct::*;
        pub use tests::*;
        pub use type_alias::*;
        pub use r#use::*;
    }
    pub use item_kinds::*;
}

mod ast;
pub mod errors;
mod laws;
pub use laws::{LAW_FILE_BASE, LawExpansion, expand_laws, law_sources};
mod parser;
pub mod visit;
pub use ast::*;
pub use expr::*;
pub use item::*;
pub use parser::*;
pub use stmt::*;
pub use visit::*;

#[cfg(test)]
mod tests {
    #[macro_use]
    mod utils;

    mod autogen_tok_tests;
    mod parse_atoms;
    mod docs_for;
    mod lex_tokens;
    mod node_at;
    mod parse_exprs;
    mod parse_poison;
    mod parse_stmts;
    mod parse_unions;
    mod parse_validity;
    mod zset_notation;
    mod query_papercuts;
}

/// Mask imported checks without moving the byte spans of declarations.
/// The parser also emits test items for assertions inside functions.
/// Those have no independent statement to cut.
pub fn module_source(src: &str) -> String {
    use shared::Located;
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
            let Some(slice) = bytes.get_mut(span.start..span.end) else { continue };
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
        Self { active: vec![], seen: Default::default() }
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
    let path = name.strip_prefix("page:").unwrap_or(name).trim_start_matches("./");
    path.strip_suffix(".memex").or_else(|| path.strip_suffix(".lina")).unwrap_or(path)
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
            ".." if parts.last().is_some_and(|p| *p != "..") => { parts.pop(); }
            _ => parts.push(part),
        }
    }
    format!("./{}", parts.join("/"))
}
