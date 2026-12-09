use macros::native;
use regex::Regex;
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
}

fn compile(pattern: &str) -> Result<Regex, String> {
    Regex::new(pattern).map_err(|e| format!("invalid regex {pattern:?}: {e}"))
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
