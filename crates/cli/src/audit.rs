//! `lina audit --trust`: reports direct and transitive trust escape hatches
//! (`JsAny`, `unsafe`, `@external`/FFI) across the call graph.
// r[impl lina.blood3.audit-trust]

use parse::{
    Ast, Expr, ExprKind, Function, Item, ItemKind, Parser, StmtKind, components::Annotation,
    lex::Lexer,
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet, VecDeque},
    path::PathBuf,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustFinding {
    pub file: String,
    pub name: String,
    pub line: usize,
    pub direct: Vec<String>,
    pub transitive: Vec<String>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustSummary {
    pub scanned_files: usize,
    pub scanned_fns: usize,
    pub direct_escape_fns: usize,
    pub transitive_escape_fns: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TrustReport {
    pub ok: bool,
    pub trust_clean: bool,
    pub functions: Vec<TrustFinding>,
    pub summary: TrustSummary,
}

impl TrustReport {
    pub fn to_json(&self) -> Value {
        let functions: Vec<Value> = self
            .functions
            .iter()
            .map(|f| {
                json!({
                    "file": f.file,
                    "name": f.name,
                    "line": f.line,
                    "direct": f.direct,
                    "transitive": f.transitive,
                })
            })
            .collect();
        json!({
            "ok": self.ok,
            "trust_clean": self.trust_clean,
            "functions": functions,
            "summary": {
                "scanned_files": self.summary.scanned_files,
                "scanned_fns": self.summary.scanned_fns,
                "direct_escape_fns": self.summary.direct_escape_fns,
                "transitive_escape_fns": self.summary.transitive_escape_fns,
            },
        })
    }
}

#[derive(Default)]
struct FnMeta {
    file: String,
    line: usize,
    direct: BTreeSet<String>,
    callees: BTreeSet<String>,
}

pub fn run(trust: bool, pages: bool, paths: &[PathBuf], json_out: bool) -> i32 {
    if !trust {
        let msg = "pass --trust to report transitive JsAny, unsafe, and @external/FFI hatches";
        if json_out {
            println!("{}", json!({ "ok": false, "error": msg }));
        } else {
            eprintln!("error: {msg}");
        }
        return 2;
    }
    let targets = if paths.is_empty() {
        vec![PathBuf::from(".")]
    } else {
        paths.to_vec()
    };
    let files = match crate::meta::sources(&targets, pages) {
        Ok(f) => f,
        Err(e) => {
            if json_out {
                println!("{}", json!({ "ok": false, "error": e }));
            } else {
                eprintln!("error: {e}");
            }
            return 2;
        }
    };
    let mut loaded: Vec<(String, String)> = Vec::new();
    for path in &files {
        let text = match std::fs::read_to_string(path) {
            Ok(t) => t,
            Err(e) => {
                let msg = format!("{}: {e}", path.display());
                if json_out {
                    println!("{}", json!({ "ok": false, "error": msg }));
                } else {
                    eprintln!("error: {msg}");
                }
                return 2;
            }
        };
        let source = if path.extension().and_then(|e| e.to_str()) == Some("memex") {
            extract_lina_fences(&text)
        } else {
            text
        };
        loaded.push((path.display().to_string(), source));
    }

    let report = audit_sources(&loaded);
    if json_out {
        println!(
            "{}",
            serde_json::to_string_pretty(&report.to_json()).unwrap_or_else(|_| "{}".into())
        );
    } else {
        print_text_report(&report);
    }
    0
}

fn extract_lina_fences(memex: &str) -> String {
    let mut out = String::new();
    let mut in_fence = false;
    for line in memex.lines() {
        let trimmed = line.trim();
        if !in_fence {
            if trimmed == "```lina" {
                in_fence = true;
            }
            out.push('\n');
        } else if trimmed == "```" {
            in_fence = false;
            out.push('\n');
        } else {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

/// Analyze `(file_name, source)` pairs and compute transitive escape-hatch sets.
/// Pure and deterministic so tests can exercise it directly.
pub fn audit_sources(sources: &[(String, String)]) -> TrustReport {
    let mut fns: BTreeMap<String, FnMeta> = BTreeMap::new();
    let mut callers_of: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for (file, src) in sources {
        let lines = line_starts(src);
        let (ast, _) = Parser::new(Lexer::new(src, 0, file.clone())).into_ast();
        collect_ast(file, &lines, &ast, &mut fns);
    }

    for (caller, meta) in &fns {
        for callee in &meta.callees {
            callers_of
                .entry(callee.clone())
                .or_default()
                .insert(caller.clone());
        }
    }

    // Transitive closure via worklist from every function with direct hatches.
    let mut transitive: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut queue: VecDeque<String> = VecDeque::new();
    for (name, meta) in &fns {
        if !meta.direct.is_empty() {
            transitive.insert(name.clone(), meta.direct.clone());
            queue.push_back(name.clone());
        } else {
            transitive.insert(name.clone(), BTreeSet::new());
        }
    }
    while let Some(callee) = queue.pop_front() {
        let hatches = transitive.get(&callee).cloned().unwrap_or_default();
        if hatches.is_empty() {
            continue;
        }
        if let Some(callers) = callers_of.get(&callee) {
            for caller in callers {
                let entry = transitive.entry(caller.clone()).or_default();
                let before = entry.len();
                for h in &hatches {
                    entry.insert(h.clone());
                }
                if entry.len() > before {
                    queue.push_back(caller.clone());
                }
            }
        }
    }

    let mut functions = Vec::new();
    let mut direct_escape_fns = 0usize;
    let mut transitive_escape_fns = 0usize;
    for (name, meta) in &fns {
        let tr = transitive.get(name).cloned().unwrap_or_default();
        if !meta.direct.is_empty() {
            direct_escape_fns += 1;
        }
        if !tr.is_empty() {
            transitive_escape_fns += 1;
            functions.push(TrustFinding {
                file: meta.file.clone(),
                name: name.clone(),
                line: meta.line,
                direct: meta.direct.iter().cloned().collect(),
                transitive: tr.into_iter().collect(),
            });
        }
    }

    TrustReport {
        ok: true,
        trust_clean: transitive_escape_fns == 0,
        functions,
        summary: TrustSummary {
            scanned_files: sources.len(),
            scanned_fns: fns.len(),
            direct_escape_fns,
            transitive_escape_fns,
        },
    }
}

fn line_starts(src: &str) -> Vec<usize> {
    let mut starts = vec![0];
    for (i, b) in src.bytes().enumerate() {
        if b == b'\n' {
            starts.push(i + 1);
        }
    }
    starts
}

fn line_of(starts: &[usize], byte_off: usize) -> usize {
    match starts.binary_search(&byte_off) {
        Ok(i) => i + 1,
        Err(i) => i.max(1),
    }
}

fn collect_ast(file: &str, starts: &[usize], ast: &Ast, out: &mut BTreeMap<String, FnMeta>) {
    for stmt in ast.own_stmts() {
        if let StmtKind::Item(item) = stmt.kind() {
            collect_item(file, starts, item, None, out);
        }
    }
}

fn collect_item(
    file: &str,
    starts: &[usize],
    item: &Item,
    owner: Option<&str>,
    out: &mut BTreeMap<String, FnMeta>,
) {
    match item.kind() {
        ItemKind::Function(f) => {
            let full_name = match owner {
                Some(ty) => format!("{ty}::{}", f.name.lexeme),
                None => f.name.lexeme.clone(),
            };
            let mut meta = FnMeta {
                file: file.to_string(),
                line: line_of(starts, f.name.location.span.start),
                direct: BTreeSet::new(),
                callees: BTreeSet::new(),
            };
            for attr in item.attrs() {
                match attr.name.lexeme.as_str() {
                    "external" | "extern" | "ffi" => {
                        meta.direct.insert("@external".into());
                    }
                    "unsafe" => {
                        meta.direct.insert("unsafe".into());
                    }
                    _ => {}
                }
            }
            scan_fn(f, &mut meta);
            out.insert(full_name, meta);
        }
        ItemKind::Impl(imp) => {
            for member in &imp.items {
                collect_item(file, starts, member, Some(&imp.target.lexeme), out);
            }
        }
        _ => {}
    }
}

fn scan_fn(f: &Function, meta: &mut FnMeta) {
    for p in &f.parameters {
        if let Some(ann) = &p.annotation {
            scan_annotation(ann, meta);
        }
    }
    if let Some(ret) = &f.return_type {
        scan_annotation(ret, meta);
    }
    scan_expr(&f.body, meta);
}

fn scan_annotation(ann: &Annotation, meta: &mut FnMeta) {
    match ann {
        Annotation::Ty(id) if id.lexeme == "JsAny" => {
            meta.direct.insert("JsAny".into());
        }
        Annotation::Path(ids) if ids.iter().any(|i| i.lexeme == "JsAny") => {
            meta.direct.insert("JsAny".into());
        }
        Annotation::Option(t) | Annotation::Result(t) | Annotation::Inout(_, t) => {
            scan_annotation(t, meta);
        }
        Annotation::Array(t, _) | Annotation::Dictionary(t) | Annotation::Graded(t, _, _) => {
            scan_annotation(t, meta);
        }
        Annotation::Map(k, v, _) => {
            scan_annotation(k, meta);
            scan_annotation(v, meta);
        }
        Annotation::Tuple(ts) | Annotation::Union(ts) => {
            for t in ts {
                scan_annotation(t, meta);
            }
        }
        Annotation::Difference(l, r) => {
            scan_annotation(l, meta);
            scan_annotation(r, meta);
        }
        Annotation::Applied(_, args) => {
            for a in args {
                scan_annotation(a, meta);
            }
        }
        Annotation::Function(params, ret) => {
            for p in params {
                scan_annotation(p, meta);
            }
            scan_annotation(ret, meta);
        }
        _ => {}
    }
}

fn scan_expr(expr: &Expr, meta: &mut FnMeta) {
    match expr.kind() {
        ExprKind::Ident(id) => match id.lexeme.as_str() {
            "JsAny" => {
                meta.direct.insert("JsAny".into());
            }
            "unsafe" | "unsafe_eval" => {
                meta.direct.insert("unsafe".into());
            }
            _ => {}
        },
        ExprKind::Call(c) => {
            if let Some(id) = c.left.as_ident() {
                if id.lexeme == "unsafe_eval" {
                    meta.direct.insert("unsafe".into());
                } else {
                    meta.callees.insert(id.lexeme.clone());
                }
            } else if let ExprKind::Access(parse::Access::DoubleColon { left, right }) =
                c.left.kind()
            {
                let lhs = left.as_ident().map(|i| i.lexeme.as_str()).unwrap_or("");
                if matches!(lhs, "ffi" | "extern" | "unsafe") {
                    meta.direct.insert("@external".into());
                } else if !lhs.is_empty() {
                    meta.callees.insert(format!("{lhs}::{}", right.lexeme));
                }
            }
            scan_expr(&c.left, meta);
            for arg in &c.arguments {
                scan_expr(&arg.value, meta);
            }
        }
        ExprKind::Block(b) => {
            for s in &b.body {
                match s.kind() {
                    StmtKind::Expr(e) => scan_expr(e, meta),
                    StmtKind::Let(l) => {
                        if let Some(ann) = &l.annotation {
                            scan_annotation(ann, meta);
                        }
                        scan_expr(&l.right, meta);
                        if let Some(el) = &l.else_branch {
                            scan_expr(el, meta);
                        }
                    }
                    StmtKind::Assignment(a) => {
                        scan_expr(&a.left, meta);
                        scan_expr(&a.right, meta);
                    }
                    _ => {}
                }
            }
            if let Some(tail) = &b.yielded_expr {
                scan_expr(tail, meta);
            }
        }
        ExprKind::If(i) => {
            scan_expr(&i.condition, meta);
            scan_expr(&i.main_body, meta);
            if let Some(el) = &i.else_expr {
                scan_expr(el, meta);
            }
        }
        ExprKind::For(fo) => {
            scan_expr(&fo.iterator, meta);
            scan_expr(&fo.body, meta);
        }
        ExprKind::While(w) => {
            scan_expr(&w.header, meta);
            scan_expr(&w.body, meta);
        }
        ExprKind::Loop(l) => scan_expr(&l.body, meta),
        ExprKind::Match(m) => {
            scan_expr(&m.identity, meta);
            for case in &m.cases {
                if let Some(g) = case.guard() {
                    scan_expr(g, meta);
                }
                scan_expr(case.body(), meta);
            }
        }
        ExprKind::Grouping(g) => scan_expr(&g.inner, meta),
        ExprKind::Unary(u) => scan_expr(&u.right, meta),
        ExprKind::Evaluation(e) => {
            scan_expr(&e.left, meta);
            scan_expr(&e.right, meta);
        }
        ExprKind::Equality(e) => {
            scan_expr(&e.left, meta);
            scan_expr(&e.right, meta);
        }
        ExprKind::Logical(l) => {
            scan_expr(&l.left, meta);
            scan_expr(&l.right, meta);
        }
        ExprKind::Return(r) => {
            if let Some(v) = &r.value {
                scan_expr(v, meta);
            }
        }
        ExprKind::Raise(r) => scan_expr(&r.value, meta),
        ExprKind::Unwrap(u) => scan_expr(&u.expr, meta),
        ExprKind::Closure(cl) => scan_expr(&cl.body, meta),
        ExprKind::Access(parse::Access::Dot { left, .. }) => scan_expr(left, meta),
        ExprKind::Access(parse::Access::Square { left, key, .. }) => {
            scan_expr(left, meta);
            scan_expr(key, meta);
        }
        _ => {}
    }
}

fn print_text_report(report: &TrustReport) {
    if report.trust_clean {
        println!(
            "Trust audit clean ({} file(s), {} fn(s) scanned, 0 escape hatches).",
            report.summary.scanned_files, report.summary.scanned_fns
        );
        return;
    }
    println!(
        "Trust audit: {} direct, {} transitive escape-hatch fn(s) across {} file(s) ({} fn(s) scanned):",
        report.summary.direct_escape_fns,
        report.summary.transitive_escape_fns,
        report.summary.scanned_files,
        report.summary.scanned_fns,
    );
    for f in &report.functions {
        let direct = if f.direct.is_empty() {
            "-".to_string()
        } else {
            f.direct.join(", ")
        };
        println!(
            "  {}:{}  {}  direct=[{}]  transitive=[{}]",
            f.file,
            f.line,
            f.name,
            direct,
            f.transitive.join(", ")
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // r[verify lina.blood3.audit-trust]
    #[test]
    fn clean_program_reports_zero_escape_hatches() {
        let report = audit_sources(&[(
            "clean.lina".into(),
            "fn add(a: int, b: int) -> int { a + b }\nfn main() -> int { add(1, 2) }\n".into(),
        )]);
        assert!(report.ok);
        assert!(report.trust_clean);
        assert_eq!(report.summary.direct_escape_fns, 0);
        assert_eq!(report.summary.transitive_escape_fns, 0);
        assert!(report.functions.is_empty());
    }

    // r[verify lina.blood3.audit-trust]
    #[test]
    fn detects_direct_and_transitive_hatches_with_cycles() {
        let src = "\
fn host_ffi(x: int) -> int @external { x }
fn uses_js(v: JsAny) -> int { 0 }
fn mid(x: int) -> int { host_ffi(x) }
fn cyc_a(x: int) -> int { cyc_b(x) }
fn cyc_b(x: int) -> int { if x > 0 { cyc_a(x - 1) } else { mid(x) } }
fn pure_leaf(x: int) -> int { x + 1 }
";
        let report = audit_sources(&[("trust.lina".into(), src.into())]);
        assert!(!report.trust_clean);
        assert_eq!(report.summary.direct_escape_fns, 2);
        let find = |n: &str| report.functions.iter().find(|f| f.name == n);
        assert_eq!(find("host_ffi").unwrap().direct, vec!["@external"]);
        assert_eq!(find("uses_js").unwrap().direct, vec!["JsAny"]);
        assert_eq!(find("mid").unwrap().transitive, vec!["@external"]);
        assert_eq!(find("cyc_a").unwrap().transitive, vec!["@external"]);
        assert_eq!(find("cyc_b").unwrap().transitive, vec!["@external"]);
        assert!(find("pure_leaf").is_none());

        let json_text = serde_json::to_string(&report.to_json()).unwrap();
        assert!(json_text.contains("\"@external\""));
        assert!(json_text.contains("\"JsAny\""));
    }
}
