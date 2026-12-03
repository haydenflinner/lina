//! Rewrite `E::V { f = x }` to `E::V(x)` in Mimas sources: the variant call
//! of `mimas.enum.positional`, for a variant declared with exactly one
//! field. Usage: `posvariant [--dry] [--structs] [--shorthand] FILE...`.
//!
//! Two passes over every file named. The first collects each enum's
//! variants and each struct's fields. The second rewrites each literal
//! of a one-field variant (`E::V`, a plain enum name, not a module path)
//! whose one written field is the declared field. `--structs` also
//! rewrites a one-field struct literal, `P { x = 3 }` to `P(3)`, which
//! `mimas.struct.positional` already reads. A field shorthand, `E::V { x }`,
//! is already short and stays unless `--shorthand` asks for `E::V(x)`.
//!
//! A literal is left alone when its braces hold anything but the field:
//! a comment, a `..base`, a second field. An enum name that two files
//! declare with different variants is skipped unless the file declares
//! it itself. `.lit` pages are rewritten inside their ```` ```mimas ````
//! blocks only, each block parsed alone. A file or block that does not
//! parse is reported and left alone, and each rewrite must parse again
//! to the same number of statements.
use parse::lex::Lexer;
use parse::{Access, Expr, ExprKind, FieldKey, Item, ItemKind, Literal, Parser, Visitor, walk_stmts};
use parse::item::Member;
use shared::Located;
use std::collections::HashMap;

/// The declared fields of one variant or struct, by name.
type Fields = Vec<String>;

/// Declarations one source makes: `E::V` and `S` to their fields.
#[derive(Default)]
struct Decls {
    variants: HashMap<String, Fields>,
    structs: HashMap<String, Fields>,
}

impl Visitor for Decls {
    fn item(&mut self, item: &Item) {
        let key = |k: &FieldKey| match k {
            FieldKey::Ident(i) => i.lexeme.clone(),
            FieldKey::Int(n) => n.to_string(),
        };
        match item.kind() {
            ItemKind::Enum(e) => {
                for (name, member) in &e.members {
                    if let Member::Struct(fields) = member {
                        let fields = fields.iter().map(|f| key(&f.name)).collect();
                        self.variants.insert(format!("{}::{}", e.head.lexeme, name.lexeme), fields);
                    }
                }
            }
            ItemKind::Struct(s) => {
                let fields = s.fields.iter().map(|f| key(&f.name)).collect();
                self.structs.insert(s.name.lexeme.clone(), fields);
            }
            _ => {}
        }
    }
}

/// One rewrite: replace `src[from..to]` (from the end of the name to the
/// closing brace) with `(value)`.
struct Edit {
    from: usize,
    to: usize,
    text: String,
    kind: &'static str,
}

struct Literals<'s> {
    src: &'s str,
    /// the one-field variants and structs this source may rewrite
    variants: &'s HashMap<String, Fields>,
    structs: Option<&'s HashMap<String, Fields>>,
    shorthand: bool,
    edits: Vec<Edit>,
}

/// `s` with every whitespace character dropped.
fn squeeze(s: &str) -> String {
    s.chars().filter(|c| !c.is_whitespace()).collect()
}

impl Visitor for Literals<'_> {
    fn expr(&mut self, e: &Expr) {
        let ExprKind::Literal(Literal::Struct(s)) = e.kind() else {
            return;
        };
        if s.base.is_some() || s.fields.len() != 1 {
            return;
        }
        // the name: `E::V` with a plain enum name, or a bare struct name
        let (name, kind) = match s.name.kind() {
            ExprKind::Access(Access::DoubleColon { left, right }) => {
                let ExprKind::Ident(enm) = left.kind() else { return };
                (format!("{}::{}", enm.lexeme, right.lexeme), "variant")
            }
            ExprKind::Ident(i) if self.structs.is_some() => (i.lexeme.clone(), "struct"),
            _ => return,
        };
        let declared = match kind {
            "variant" => self.variants.get(&name),
            _ => self.structs.and_then(|m| m.get(&name)),
        };
        let Some(declared) = declared else { return };
        let (key, value) = &s.fields[0];
        let FieldKey::Ident(key) = key else { return };
        if declared.len() != 1 || declared[0] != key.lexeme {
            return;
        }
        let ne = s.name.location().span().end();
        let (ks, ke) = (key.location.span().start(), key.location.span().end());
        let (vs, ve) = (value.location().span().start(), value.location().span().end());
        let le = e.location().span().end();
        let src = self.src;
        // the braces hold the field and nothing else: `{`, the key, `=` or
        // `:` (or nothing, for the shorthand), the value, an optional `,`, `}`
        let Some(open) = src.get(ne..ks) else { return };
        let Some(close) = src.get(ve..le) else { return };
        let shorthand = vs == ks;
        if shorthand && !self.shorthand {
            return;
        }
        let sep = if shorthand { Some("") } else { src.get(ke..vs) };
        let Some(sep) = sep else { return };
        if squeeze(open) != "{"
            || !(squeeze(close) == "}" || squeeze(close) == ",}")
            || !(shorthand || squeeze(sep) == "=" || squeeze(sep) == ":")
            || open.contains("//")
            || close.contains("//")
            || sep.contains("//")
        {
            return;
        }
        let Some(text) = src.get(vs..ve) else { return };
        self.edits.push(Edit { from: ne, to: le, text: format!("({text})"), kind });
    }
}

/// The ```` ```mimas ```` blocks of a `.lit` page, as byte ranges of their code.
fn lit_blocks(src: &str) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut at = 0;
    let mut open: Option<usize> = None;
    for line in src.split_inclusive('\n') {
        let t = line.trim();
        match open {
            None if t == "```mimas" => open = Some(at + line.len()),
            Some(start) if t.starts_with("```") => {
                out.push((start, at));
                open = None;
            }
            _ => {}
        }
        at += line.len();
    }
    out
}

/// The code regions of a file: the whole of a `.mimas`/`.mim`, the
/// mimas blocks of a `.lit`.
fn regions(path: &str, src: &str) -> Vec<(usize, usize)> {
    if path.ends_with(".lit") { lit_blocks(src) } else { vec![(0, src.len())] }
}

fn parse_ok(code: &str, path: &str) -> Option<parse::Ast> {
    let (ast, diags) = Parser::new(Lexer::new(code, 0, path.to_string())).into_ast();
    diags.is_empty().then_some(ast)
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let dry = args.iter().any(|a| a == "--dry");
    let structs = args.iter().any(|a| a == "--structs");
    let shorthand = args.iter().any(|a| a == "--shorthand");
    let paths: Vec<&String> = args.iter().filter(|a| !a.starts_with("--")).collect();

    // pass 1: every declaration, per file, and corpus-wide where one name
    // means one thing
    let mut sources: Vec<(String, String)> = vec![];
    let mut own: Vec<Decls> = vec![];
    let mut seen_variants: HashMap<String, Option<Fields>> = HashMap::new();
    let mut seen_structs: HashMap<String, Option<Fields>> = HashMap::new();
    for path in &paths {
        let src = std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{path}: {e}"));
        let mut decls = Decls::default();
        for (s, e) in regions(path, &src) {
            if let Some(ast) = parse_ok(&src[s..e], path) {
                walk_stmts(ast.stmts(), &mut decls);
            }
        }
        for (k, v) in &decls.variants {
            let slot = seen_variants.entry(k.clone()).or_insert_with(|| Some(v.clone()));
            if slot.as_ref() != Some(v) {
                *slot = None;
            }
        }
        for (k, v) in &decls.structs {
            let slot = seen_structs.entry(k.clone()).or_insert_with(|| Some(v.clone()));
            if slot.as_ref() != Some(v) {
                *slot = None;
            }
        }
        sources.push((path.to_string(), src));
        own.push(decls);
    }

    // pass 2: rewrite
    let mut total: HashMap<&'static str, usize> = HashMap::new();
    for ((path, src), decls) in sources.iter().zip(&own) {
        // a file's own declarations win; otherwise a corpus-wide one that
        // no other file contradicts
        let mut variants: HashMap<String, Fields> = seen_variants
            .iter()
            .filter_map(|(k, v)| v.clone().map(|v| (k.clone(), v)))
            .collect();
        variants.extend(decls.variants.clone());
        let mut structs_map: HashMap<String, Fields> = seen_structs
            .iter()
            .filter_map(|(k, v)| v.clone().map(|v| (k.clone(), v)))
            .collect();
        structs_map.extend(decls.structs.clone());
        let mut out = src.clone();
        let mut count: HashMap<&'static str, usize> = HashMap::new();
        // regions back to front, so earlier offsets hold
        for (s, e) in regions(path, src).into_iter().rev() {
            let code = &src[s..e];
            let Some(ast) = parse_ok(code, path) else {
                eprintln!("{path}: skipped a region at byte {s}: it does not parse");
                continue;
            };
            let mut lits = Literals {
                src: code,
                variants: &variants,
                structs: structs.then_some(&structs_map),
                shorthand,
                edits: vec![],
            };
            walk_stmts(ast.stmts(), &mut lits);
            if lits.edits.is_empty() {
                continue;
            }
            // nested literals: keep the outermost edit only, so offsets
            // never overlap (a rerun takes the inner ones)
            lits.edits.sort_by_key(|ed| ed.from);
            let mut kept: Vec<Edit> = vec![];
            for ed in lits.edits {
                if kept.last().is_some_and(|k| ed.from < k.to) {
                    continue;
                }
                kept.push(ed);
            }
            let mut new_code = code.to_string();
            for ed in kept.iter().rev() {
                new_code.replace_range(ed.from..ed.to, &ed.text);
            }
            // the rewrite must still parse to the same number of statements
            let Some(again) = parse_ok(&new_code, path) else {
                eprintln!("{path}: a rewrite at byte {s} broke the parse; region left alone");
                continue;
            };
            if again.stmts().len() != ast.stmts().len() {
                eprintln!("{path}: a rewrite at byte {s} changed the statement count; left alone");
                continue;
            }
            for ed in &kept {
                *count.entry(ed.kind).or_default() += 1;
            }
            out.replace_range(s..e, &new_code);
        }
        if count.is_empty() {
            continue;
        }
        let mut kinds: Vec<_> = count.iter().collect();
        kinds.sort();
        println!(
            "{path}: {}",
            kinds.iter().map(|(k, n)| format!("{n} {k}")).collect::<Vec<_>>().join(", ")
        );
        for (k, n) in count {
            *total.entry(k).or_default() += n;
        }
        if !dry {
            std::fs::write(path, out).unwrap();
        }
    }
    let mut kinds: Vec<_> = total.iter().collect();
    kinds.sort();
    eprintln!(
        "{} literal(s) rewritten{}",
        kinds.iter().map(|(k, n)| format!("{n} {k}")).collect::<Vec<_>>().join(", "),
        if dry { " (dry run)" } else { "" }
    );
}
