//! Static check of the `vm::bc::jit` helper ABI.
//!
//! `new_closure` took `ctx: Ctx` by value as its 6th argument. The JIT
//! passes `Pt::Ctx` as two flat i64 words: on x86_64 System V the first
//! word goes in `r9` and the second on the stack. The C ABI puts a 16-byte
//! struct wholly on the stack when only one register is left, so the helper
//! read the `State` pointer as its `Mutation` and crashed (SIGSEGV in
//! `parity::basic_parity` on Linux). AAPCS64 has 8 argument registers, so
//! macOS arm64 did not show the bug. `new_instance`, `bin`, `get_index` and
//! `get_field` had the same flaw.
//!
//! The rule now: every helper param is one C word (a pointer, a
//! pointer-sized int, `u8`, `u32` or `f64`), and `Ctx` crosses as two
//! pointer params, `mc` then `st`. These tests read `bc.rs`, the `lina-jit`
//! `SPECS` table and the `lina-plgen` `SPECS` table as text. They check the
//! rule and the table rows on every host, not only on the ABI where a drift
//! crashes.

use std::collections::HashMap;

const BC: &str = include_str!("../../../vm/src/bc.rs");
const JIT_LIB: &str = include_str!("../../../jit/src/lib.rs");
const PLGEN_LIB: &str = include_str!("../../../plgen/src/lib.rs");

/// Param types and return type (empty for none) of one helper.
type Sig = (Vec<String>, String);

/// One `SPECS` row: helper name, `Pt` names, `Hr` name.
type Row = (String, Vec<String>, String);

/// One C argument word.
#[derive(Clone, Copy, PartialEq, Debug)]
enum W {
    /// A pointer or a pointer-sized int.
    Word,
    U8,
    U32,
    F64,
}

/// The source without full-line `//` comments (doc comments included).
fn code(src: &str) -> String {
    src.lines()
        .filter(|l| !l.trim_start().starts_with("//"))
        .collect::<Vec<_>>()
        .join("\n")
}

/// The text of `pub mod NAME {` up to the next top-level `pub mod`.
fn module_text<'a>(src: &'a str, name: &str) -> &'a str {
    let head = format!("\npub mod {name} {{");
    let start = src
        .find(&head)
        .unwrap_or_else(|| panic!("bc.rs has no `pub mod {name}`"))
        + head.len();
    let rest = &src[start..];
    match rest.find("\npub mod ") {
        Some(end) => &rest[..end],
        None => rest,
    }
}

/// Byte index of the `)` or `]` that closes the bracket at `open`.
fn matching(s: &str, open: usize) -> usize {
    let mut depth = 0i32;
    for (i, c) in s[open..].char_indices() {
        match c {
            '(' | '[' => depth += 1,
            ')' | ']' => {
                depth -= 1;
                if depth == 0 {
                    return open + i;
                }
            }
            _ => {}
        }
    }
    panic!("unbalanced bracket at byte {open}");
}

/// Split `s` at the commas outside `<>`, `()` and `[]`.
fn split_top(s: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut depth = 0i32;
    let mut prev = ' ';
    for c in s.chars() {
        match c {
            '<' | '(' | '[' => depth += 1,
            '>' if prev != '-' => depth -= 1,
            ')' | ']' => depth -= 1,
            _ => {}
        }
        if c == ',' && depth == 0 {
            out.push(cur.trim().to_string());
            cur.clear();
        } else {
            cur.push(c);
        }
        prev = c;
    }
    if !cur.trim().is_empty() {
        out.push(cur.trim().to_string());
    }
    out
}

/// The C word a Rust param type crosses as, or `None` when it is not one
/// word (a by-value struct such as `Ctx`).
fn word(ty: &str) -> Option<W> {
    let ty = ty.split_whitespace().collect::<Vec<_>>().join(" ");
    match ty.as_str() {
        "u8" => Some(W::U8),
        "u32" => Some(W::U32),
        "f64" => Some(W::F64),
        "usize" | "u64" | "i64" => Some(W::Word),
        t if t.starts_with("*const ") || t.starts_with("*mut ") => Some(W::Word),
        _ => None,
    }
}

/// `name: type` params to their types.
fn param_types(list: &str) -> Vec<String> {
    split_top(list)
        .iter()
        .map(|p| {
            p.split_once(':')
                .unwrap_or_else(|| panic!("param `{p}` is not `name: type`"))
                .1
                .trim()
                .to_string()
        })
        .collect()
}

/// Every `extern "C" fn` in `text`, by name.
fn extern_fns(text: &str) -> HashMap<String, Sig> {
    const KEY: &str = "extern \"C\" fn ";
    let mut out = HashMap::new();
    let mut i = 0;
    while let Some(j) = text[i..].find(KEY) {
        let r = i + j + KEY.len();
        let n = r + text[r..]
            .find(|c: char| !(c.is_alphanumeric() || c == '_' || c == '$'))
            .expect("fn name ends");
        let name = &text[r..n];
        let o = n + text[n..].find('(').expect("param list");
        let c = matching(text, o);
        i = c;
        if name.starts_with('$') {
            // the `nat!` macro's template; its rows are read separately
            continue;
        }
        let params = param_types(&text[o + 1..c]);
        let after = &text[c + 1..];
        let end = after
            .find(|ch: char| ch == '{' || ch == ';')
            .expect("fn body or `;`");
        let ret = after[..end].trim();
        let ret = ret.strip_prefix("->").map(str::trim).unwrap_or("");
        out.insert(name.to_string(), (params, ret.to_string()));
    }
    out
}

/// The `vm::bc::nat` exports: the hand-written `extern "C" fn`s plus the
/// `mj_x = x(params) -> ret;` rows of the `nat!` macro.
fn nat_fns(nat: &str) -> HashMap<String, Sig> {
    let mut out = extern_fns(nat);
    for line in nat.lines() {
        let t = line.trim();
        let Some((name, rest)) = t.split_once(" = ") else {
            continue;
        };
        if !name.starts_with("mj_") || !rest.contains('(') {
            continue;
        }
        let o = t.find('(').expect("param list");
        let c = matching(t, o);
        let params = param_types(&t[o + 1..c]);
        let ret = t[c + 1..].trim().trim_end_matches(';').trim();
        let ret = ret.strip_prefix("->").map(str::trim).unwrap_or("");
        out.insert(name.to_string(), (params, ret.to_string()));
    }
    out
}

/// A `[P, P, Ctx]` or `&[Pt::P, Ctx]` list to its `Pt` names.
fn pt_list(s: &str) -> Vec<String> {
    s.trim()
        .trim_start_matches('&')
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|x| x.trim().trim_start_matches("Pt::").to_string())
        .filter(|x| !x.is_empty())
        .collect()
}

/// `lina-jit`'s `SPECS` rows, keyed by the `jit::` fn each row binds.
fn jit_rows(src: &str) -> Vec<Row> {
    let start = src
        .find("pub(crate) static SPECS")
        .expect("lina-jit has SPECS");
    let s = &src[start..];
    let s = &s[..s.find("\n});").expect("end of SPECS")];
    let mut out = Vec::new();
    let mut i = 0;
    while let Some(j) = s[i..].find("spec!(") {
        let o = i + j + "spec!".len();
        let c = matching(s, o);
        let parts = split_top(&s[o + 1..c]);
        let f = parts[1]
            .split_once("jit::")
            .expect("row binds `jit::name`")
            .1
            .to_string();
        out.push((f, pt_list(&parts[2]), parts[3].clone()));
        i = c;
    }
    out
}

/// `lina-plgen`'s `SPECS` rows, keyed by the `mj_*` export each row calls.
fn plgen_rows(src: &str) -> Vec<Row> {
    let start = src.find("static SPECS").expect("lina-plgen has SPECS");
    let s = &src[start..];
    let s = &s[s.find("= &[").expect("SPECS slice") + 3..];
    let c = matching(s, 0);
    let mut out = Vec::new();
    for ent in split_top(&s[1..c]) {
        let Some(inner) = ent.strip_prefix('(').and_then(|e| e.strip_suffix(')')) else {
            continue;
        };
        let parts = split_top(inner);
        out.push((
            parts[1].trim_matches('"').to_string(),
            pt_list(&parts[2]),
            parts[3].trim_start_matches("Hr::").to_string(),
        ));
    }
    out
}

fn pt_words(pt: &str) -> Vec<W> {
    match pt {
        "P" => vec![W::Word],
        "I8" => vec![W::U8],
        "I32" => vec![W::U32],
        "F64" => vec![W::F64],
        "Ctx" => vec![W::Word, W::Word],
        other => panic!("unknown Pt `{other}`"),
    }
}

fn ret_ok(hr: &str, ret: &str) -> bool {
    match hr {
        "Void" => ret.is_empty(),
        "U8" => ret == "u8",
        "U64" => ret == "u64",
        "P" => word(ret) == Some(W::Word),
        other => panic!("unknown Hr `{other}`"),
    }
}

/// Rows whose word list or return does not match the Rust helper.
fn mismatches(label: &str, rows: &[Row], sigs: &HashMap<String, Sig>) -> Vec<String> {
    let mut bad = Vec::new();
    for (name, pts, hr) in rows {
        let Some((params, ret)) = sigs.get(name) else {
            bad.push(format!("{label}: no helper `{name}`"));
            continue;
        };
        let rust: Vec<Option<W>> = params.iter().map(|p| word(p)).collect();
        let want: Vec<W> = pts.iter().flat_map(|p| pt_words(p)).collect();
        // A `P` word may feed a `u32` param: the callee reads the low half.
        let fits = rust.len() == want.len()
            && want
                .iter()
                .zip(&rust)
                .all(|(w, r)| Some(*w) == *r || (*w == W::Word && *r == Some(W::U32)));
        if !fits || !ret_ok(hr, ret) {
            bad.push(format!(
                "{label}: `{name}` row is {pts:?} -> {hr}, the Rust helper is {params:?} -> `{ret}`"
            ));
        }
    }
    bad
}

/// No helper takes a by-value struct. A `Ctx` by value at the 6th integer
/// slot crashes on x86_64 Linux and runs on macOS arm64.
#[test]
fn jit_abi_no_by_value_ctx() {
    let bc = code(BC);
    let jit = extern_fns(module_text(&bc, "jit"));
    let nat = nat_fns(module_text(&bc, "nat"));
    // guard against a parse that finds nothing and passes
    assert!(
        jit.contains_key("new_closure"),
        "parsed {} jit helpers",
        jit.len()
    );
    assert!(
        nat.contains_key("mj_new_closure"),
        "parsed {} nat exports",
        nat.len()
    );
    let mut bad = Vec::new();
    for (label, sigs) in [("jit", &jit), ("nat", &nat)] {
        for (name, (params, ret)) in sigs {
            let ret = std::iter::once(ret).filter(|r| !r.is_empty());
            for ty in params.iter().chain(ret) {
                if word(ty).is_none() {
                    bad.push(format!("{label}::{name}: `{ty}` is not one C word"));
                }
            }
        }
    }
    bad.sort();
    assert!(
        bad.is_empty(),
        "pass `Ctx` as `mc: *const Mutation, st: *const State` and rebuild it with \
         `Ctx::from_parts` (see the `vm::bc::jit` module docs):\n{}",
        bad.join("\n")
    );
}

/// Every `SPECS` row in `lina-jit` and `lina-plgen` matches the Rust helper
/// it calls, word for word.
#[test]
fn jit_specs_match_helper_signatures() {
    let bc = code(BC);
    let jit = extern_fns(module_text(&bc, "jit"));
    let nat = nat_fns(module_text(&bc, "nat"));
    let jit_rows = jit_rows(&code(JIT_LIB));
    let plgen_rows = plgen_rows(&code(PLGEN_LIB));
    assert!(
        jit_rows.iter().any(|r| r.0 == "new_closure"),
        "parsed {} lina-jit rows",
        jit_rows.len()
    );
    assert!(
        plgen_rows.iter().any(|r| r.0 == "mj_new_closure"),
        "parsed {} lina-plgen rows",
        plgen_rows.len()
    );
    let mut bad = mismatches("lina-jit", &jit_rows, &jit);
    bad.extend(mismatches("lina-plgen", &plgen_rows, &nat));
    assert!(bad.is_empty(), "{}", bad.join("\n"));
}
