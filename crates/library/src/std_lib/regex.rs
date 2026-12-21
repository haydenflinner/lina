use std::cell::RefCell;
use std::collections::HashMap;

use macros::{LinaStruct, native};
use regex::Regex as RustRegex;
use vm::{api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    let mut m = api.module("std::regex");
    m.add(is_match);
    m.add(find);
    m.add(find_all);
    m.add(captures);
    m.add(captures_all);
    m.add(replace_all);
    m.add(split);
    m.add_adt::<Regex>();
    m.add(new);
    drop(m);

    // `re"…"` lowers to `__lit_re("…")`: the checker has already parsed a literal
    // pattern (`lina.str.re`), so building the value cannot fail.
    api.add(__lit_re);
    api.add_method_named("is_match", re_is_match);
    api.add_method_named("find", re_find);
    api.add_method_named("find_all", re_find_all);
    api.add_method_named("captures", re_captures);
    api.add_method_named("captures_all", re_captures_all);
    api.add_method_named("replace", re_replace);
    api.add_method_named("replace_all", re_replace_all);
    api.add_method_named("split", re_split);
    api.add_method_named("source", re_source);
}

/// The compiled form of `pattern`, from the per-thread cache. The free functions
/// (`regex::is_match(pattern, text)` and the rest) and the `Regex` methods share it, so a
/// pattern compiles once per thread however often a loop calls it. A clone shares the
/// compiled program. A bad pattern is not cached: each call raises again.
fn compile(pattern: &str) -> Result<RustRegex, String> {
    CACHE.with(|c| {
        if let Some(hit) = c.borrow().get(pattern) {
            return Ok(hit.clone());
        }
        let compiled =
            RustRegex::new(pattern).map_err(|e| format!("invalid regex {pattern:?}: {e}"))?;
        let mut c = c.borrow_mut();
        if c.len() > CACHE_CAP {
            c.clear();
        }
        c.insert(pattern.to_string(), compiled.clone());
        Ok(compiled)
    })
}

/// A compiled regular expression: what `re"^v(\d+)$"` and `regex::new(s)` build.
///
/// A literal pattern is parsed when the program is checked, so a typo is a compile error and
/// none of the methods can fail. Build one from a runtime string with `regex::new(s)`, which
/// raises on a bad pattern. The value holds the pattern text, so it prints, compares and
/// snapshots like any struct; the compiled automaton lives in a per-thread cache.
// r[impl lina.str.re]
#[derive(Debug, Clone, LinaStruct)]
pub struct Regex {
    pub pattern: String,
}

/// Patterns kept compiled per thread. Past this count the cache starts again empty.
const CACHE_CAP: usize = 512;

thread_local! {
    static CACHE: RefCell<HashMap<String, RustRegex>> = RefCell::new(HashMap::new());
}

/// Run `f` on the compiled form of `re`. A `Regex` built by hand with a bad pattern (the only
/// way to reach one) matches nothing.
fn with_re<R>(re: &Regex, none: R, f: impl FnOnce(&RustRegex) -> R) -> R {
    match compile(&re.pattern) {
        Ok(r) => f(&r),
        Err(_) => none,
    }
}

/// The Rust-syntax pattern a `re"…"` body stands for. A body in the JavaScript form
/// `/pattern/flags` (what the TypeScript lifter writes, and what tsgen emits as a `RegExp`) maps
/// its `i`, `m` and `s` flags onto inline `(?ims)` groups; `g`, `u`, `y`, `d` and `v` change
/// nothing here, because the methods choose first-match or every-match by name.
pub fn re_body_pattern(body: &str) -> String {
    if let Some(rest) = body.strip_prefix('/')
        && let Some(slash) = rest.rfind('/')
    {
        let flags = &rest[slash + 1..];
        if flags.chars().all(|c| "gimsuydv".contains(c)) {
            let inline: String = flags.chars().filter(|c| "ims".contains(*c)).collect();
            let pat = &rest[..slash];
            return if inline.is_empty() {
                pat.to_string()
            } else {
                format!("(?{inline}){pat}")
            };
        }
    }
    body.to_string()
}

/// Builds the `Regex` a `re"…"` literal names. The checker parsed the pattern already.
#[native]
fn __lit_re(body: &str) -> Regex {
    Regex { pattern: re_body_pattern(body) }
}

/// Compiles `pattern` at run time. Raises when `pattern` is not a valid regular expression;
/// prefer the `re"…"` literal, which the checker validates, for a fixed pattern.
#[native]
fn new(pattern: &str) -> Raisable<Regex> {
    compile(pattern).map(|_| Regex { pattern: pattern.to_string() }).into()
}

/// Whether the pattern matches anywhere in `text`.
#[native]
fn re_is_match(re: Regex, text: &str) -> bool {
    with_re(&re, false, |r| r.is_match(text))
}

/// The first match in `text`, or `null` when nothing matches.
#[native]
fn re_find(re: Regex, text: &str) -> Option<String> {
    with_re(&re, None, |r| r.find(text).map(|m| m.as_str().to_string()))
}

/// Every non-overlapping match in `text`.
#[native]
fn re_find_all(re: Regex, text: &str) -> Vec<String> {
    with_re(&re, Vec::new(), |r| r.find_iter(text).map(|m| m.as_str().to_string()).collect())
}

fn groups(caps: &regex::Captures) -> Vec<String> {
    (0..caps.len())
        .map(|i| caps.get(i).map(|m| m.as_str().to_string()).unwrap_or_default())
        .collect()
}

/// The groups of the first match, `[full, g1, g2, …]`, or `[]` when nothing matches. An
/// optional group that took no part reads as `""` (the shape `regex::captures` returns).
#[native]
fn re_captures(re: Regex, text: &str) -> Vec<String> {
    with_re(&re, Vec::new(), |r| r.captures(text).map(|c| groups(&c)).unwrap_or_default())
}

/// The groups of every non-overlapping match, `[[full, g1, …], …]`.
#[native]
fn re_captures_all(re: Regex, text: &str) -> Vec<Vec<String>> {
    with_re(&re, Vec::new(), |r| r.captures_iter(text).map(|c| groups(&c)).collect())
}

/// `text` with the first match replaced by `rep` (`$1` and `$name` name groups).
#[native]
fn re_replace(re: Regex, text: &str, rep: &str) -> String {
    with_re(&re, text.to_string(), |r| r.replace(text, rep).into_owned())
}

/// `text` with every non-overlapping match replaced by `rep` (`$1` and `$name` name groups).
#[native]
fn re_replace_all(re: Regex, text: &str, rep: &str) -> String {
    with_re(&re, text.to_string(), |r| r.replace_all(text, rep).into_owned())
}

/// `text` split on every match.
#[native]
fn re_split(re: Regex, text: &str) -> Vec<String> {
    with_re(&re, vec![text.to_string()], |r| r.split(text).map(str::to_string).collect())
}

/// The pattern text, in Rust regex syntax.
#[native]
fn re_source(re: Regex) -> String {
    re.pattern
}

/// Returns `true` if `pattern` matches anywhere in `text`. Raises if `pattern` is not a valid
/// regular expression.
#[native]
fn is_match<'gc>(pattern: &str, text: &str) -> Raisable<bool> {
    compile(pattern).map(|re| re.is_match(text)).into()
}

/// Returns the first substring of `text` matched by `pattern`, or `""` when nothing matches.
#[native]
fn find<'gc>(pattern: &str, text: &str) -> Raisable<String> {
    compile(pattern)
        .map(|re| re.find(text).map(|m| m.as_str().to_string()).unwrap_or_default())
        .into()
}

/// Returns every non-overlapping substring of `text` matched by `pattern`.
#[native]
fn find_all<'gc>(pattern: &str, text: &str) -> Raisable<Vec<String>> {
    compile(pattern)
        .map(|re| re.find_iter(text).map(|m| m.as_str().to_string()).collect())
        .into()
}

/// Returns the capture groups of the first match (`[full, g1, g2, ...]`), or `[]` if nothing
/// matches. Unmatched optional groups appear as `""`.
#[native]
fn captures<'gc>(pattern: &str, text: &str) -> Raisable<Vec<String>> {
    compile(pattern)
        .map(|re| match re.captures(text) {
            Some(caps) => (0..caps.len())
                .map(|i| caps.get(i).map(|m| m.as_str().to_string()).unwrap_or_default())
                .collect(),
            None => Vec::new(),
        })
        .into()
}

/// Returns capture groups for every non-overlapping match in `text` (`[[full, g1, ...], ...]`).
#[native]
fn captures_all<'gc>(pattern: &str, text: &str) -> Raisable<Vec<Vec<String>>> {
    compile(pattern)
        .map(|re| {
            re.captures_iter(text)
                .map(|caps| {
                    (0..caps.len())
                        .map(|i| caps.get(i).map(|m| m.as_str().to_string()).unwrap_or_default())
                        .collect()
                })
                .collect()
        })
        .into()
}

/// Replaces every non-overlapping match of `pattern` in `text` with `replacement` (supporting `$1`,
/// `$name`, etc.).
#[native]
fn replace_all<'gc>(pattern: &str, text: &str, replacement: &str) -> Raisable<String> {
    compile(pattern)
        .map(|re| re.replace_all(text, replacement).into_owned())
        .into()
}

/// Splits `text` on every match of `pattern`.
#[native]
fn split<'gc>(pattern: &str, text: &str) -> Raisable<Vec<String>> {
    compile(pattern)
        .map(|re| re.split(text).map(|s| s.to_string()).collect())
        .into()
}

/// The checker runs this on every `re"…"` literal: a pattern that does not parse is a compile
/// error at the literal, so the methods above never meet one.
// r[impl lina.str.re]
fn valid_re_literal(args: &[shared::Literal]) -> Result<(), vm::api::LitFault> {
    match args.first() {
        Some(shared::Literal::Str(body)) => RustRegex::new(&re_body_pattern(body))
            .map(|_| ())
            .map_err(|e| vm::api::LitFault::from(format!("invalid regex: {e}")).arg(0)),
        _ => Ok(()),
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::__lit_re"),
        validate: valid_re_literal,
    }
}

/// `regex::new("…")` with a literal pattern: the same check, so a valid literal narrows the
/// call's `Regex!` to `Regex`.
fn valid_pattern(args: &[shared::Literal]) -> Result<(), vm::api::LitFault> {
    match args.first() {
        Some(shared::Literal::Str(p)) => RustRegex::new(p)
            .map(|_| ())
            .map_err(|e| vm::api::LitFault::from(format!("invalid regex: {e}")).arg(0)),
        _ => Ok(()),
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::new"),
        validate: valid_pattern,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cached(pattern: &str) -> bool {
        CACHE.with(|c| c.borrow().contains_key(pattern))
    }

    // A free-function pattern compiles once: the second call reads the cache.
    #[test]
    fn free_function_patterns_compile_once() {
        let pat = r"(?i)\bfree-fn-cache-probe-(\d+)\b";
        assert!(!cached(pat));
        let first = compile(pat).expect("valid pattern");
        assert!(cached(pat));
        let again = compile(pat).expect("cached pattern");
        assert_eq!(first.as_str(), again.as_str());
        assert!(again.is_match("a FREE-FN-CACHE-PROBE-7 here"));
    }

    // A bad pattern raises every time and never enters the cache.
    #[test]
    fn bad_patterns_raise_and_stay_out_of_the_cache() {
        let pat = "free-fn-bad-(";
        assert!(compile(pat).is_err());
        assert!(!cached(pat));
        assert!(compile(pat).is_err());
    }
}
