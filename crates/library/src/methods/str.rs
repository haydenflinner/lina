use heck::{ToLowerCamelCase, ToSnakeCase};
use macros::native;
use vm::{Ctx, RtErr, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    // r[impl lina.slice]
    api.add_method_named("slice", str_slice);
    api.add_method_named("slice_from", str_slice_from);
    api.add_method_named("reversed", str_reversed);
    let nid = api.add_method(len);
    api.mark_intrinsic(nid, api::Intrinsic::Len);
    let nid = api.add_method(contains);
    api.mark_intrinsic(nid, api::Intrinsic::In);
    api.add_method(starts_with);
    api.add_method(pad_start);
    api.add_method(pad_end);
    api.add_method(ends_with);
    api.add_method(strip_prefix);
    api.add_method(strip_suffix);
    api.add_method(trim_end_matches);
    api.add_method(index_of);
    api.add_method(split_once);
    api.add_method(rsplit_once);
    api.add_method(to_upper);
    api.add_method(to_lower);
    api.add_method(trim);
    api.add_method(to_snake);
    api.add_method(to_camel);
    api.add_method(split);
    api.add_glyph_method(shared::Ty::Str, "trim", "🧹");
    api.add_glyph_method(shared::Ty::Str, "split", "✂️");
    api.add_glyph_method(shared::Ty::Str, "to_snake", "🐍");
    api.add_glyph_method(shared::Ty::Str, "to_camel", "🐪");
    api.add_glyph_method(shared::Ty::Str, "reversed", "🔄");
    api.add_method(chars);
    api.add_method(find);
    api.add_method(find_all);
    // r[impl lina.str.re-find] the regex names; `find`/`find_all` stay as
    // forwards until the corpus moves (a list's `find` takes a predicate)
    api.add_method_named("re_find", find);
    api.add_method_named("re_find_all", find_all);
    api.add_method_named("to_float", str_to_float);
    api.add_method(bytes);
    api.add_assoc(shared::Ty::Str, from_bytes);
    api.add_method(lines);
    api.add_method(split_nul);
    api.add_method(grep);
    api.add_method(sed);
    api.add_method(sed_first);
    api.add_method(capitalize);
    api.add_method(to_int);
    api.add_method(ord);
    api.add_method(is_empty);
    api.add_method(replace);
    api.add_method(repeat);
}

#[native]
#[effects()]
/// Returns the number of characters. This counts Unicode characters, not bytes: `"héllo".len()` is
/// `5`.
///
/// ```lina
/// let n = "hello".len(); // 5
/// ```
fn len(s: &str) -> usize {
    s.chars().count()
}

#[native]
#[effects()]
/// Returns whether `needle` appears anywhere in the string. This is the same check as the
/// [`in` operator](../reference/collections/in-expressions.md).
///
/// ```lina
/// let a = "hello".contains("ell"); // true
/// let b = "ell" in "hello";        // true
/// ```
fn contains(s: &str, needle: &str) -> bool {
    s.contains(needle)
}

/// `ch` repeated to fill `width - len(s)` characters (`ch` empty counts as a space).
fn padding(s: &str, width: i64, ch: &str) -> String {
    let have = s.chars().count() as i64;
    if width <= have {
        return String::new();
    }
    let unit: Vec<char> = if ch.is_empty() { vec![' '] } else { ch.chars().collect() };
    (0..(width - have) as usize).map(|i| unit[i % unit.len()]).collect()
}

#[native]
/// Returns the string padded on the left with `ch` until it is `width` characters long. A
/// string already that long comes back unchanged.
///
/// ```lina
/// let a = "5".pad_start(3, "0");  // "005"
/// let b = "abc".pad_start(2, "0"); // "abc"
/// ```
// r[impl lina.str.pad]
fn pad_start(s: &str, width: i64, ch: &str) -> String {
    format!("{}{s}", padding(s, width, ch))
}

#[native]
/// Returns the string padded on the right with `ch` until it is `width` characters long.
///
/// ```lina
/// let a = "ab".pad_end(4, ".");  // "ab.."
/// ```
// r[impl lina.str.pad]
fn pad_end(s: &str, width: i64, ch: &str) -> String {
    format!("{s}{}", padding(s, width, ch))
}

#[native]
#[effects()]
/// Returns whether the string begins with `prefix`.
///
/// ```lina
/// let a = "mimas".starts_with("mi"); // true
/// ```
fn starts_with(s: &str, prefix: &str) -> bool {
    s.starts_with(prefix)
}

#[native]
#[effects()]
/// Returns whether the string ends with `suffix`.
///
/// ```lina
/// let a = "readme.md".ends_with(".md"); // true
/// ```
fn ends_with(s: &str, suffix: &str) -> bool {
    s.ends_with(suffix)
}

#[native]
#[effects()]
/// Returns the string with every letter in uppercase. This follows Unicode's rules, which can turn
/// one character into several.
///
/// ```lina
/// let a = "Hello".to_upper();  // "HELLO"
/// let b = "straße".to_upper(); // "STRASSE"
/// ```
fn to_upper(s: &str) -> String {
    s.to_uppercase()
}

#[native]
#[effects()]
/// Returns the string with every letter in lowercase, following Unicode's rules.
///
/// ```lina
/// let a = "Hello".to_lower(); // "hello"
/// ```
fn to_lower(s: &str) -> String {
    s.to_lowercase()
}

#[native]
#[effects()]
/// Returns the string without the whitespace at its start and end. Whitespace inside the string
/// stays.
///
/// ```lina
/// let a = "  two words \n".trim(); // "two words"
/// ```
fn trim(s: &str) -> String {
    s.trim().to_string()
}

#[native]
#[effects()]
/// Returns the string in snake case: lowercase words joined by underscores. Spaces, punctuation,
/// and changes from lowercase to uppercase all mark where one word ends and the next begins.
///
/// ```lina
/// let a = "PlayerHealth".to_snake(); // "player_health"
/// let b = "max hp".to_snake();       // "max_hp"
/// let c = "HTTPServer".to_snake();   // "http_server"
/// ```
fn to_snake(s: &str) -> String {
    s.to_snake_case()
}

#[native]
#[effects()]
/// Returns the string in lower camel case (`"player_health".to_camel() == "playerHealth"`).
fn to_camel(s: &str) -> String {
    s.to_lower_camel_case()
}

#[native]
#[effects()]
/// Returns the pieces of the string between each occurrence of `separator`. Two separators in a
/// row leave an empty string between them. An empty separator splits into the characters, the
/// same list `chars()` gives — no empty piece at either end.
///
/// ```lina
/// let a = "a,b,c".split(",");     // ["a", "b", "c"]
/// let b = "a,,b".split(",");      // ["a", "", "b"]
/// let c = "no commas".split(","); // ["no commas"]
/// let d = "abc".split("");        // ["a", "b", "c"]
/// ```
fn split(s: &str, delim: &str) -> Vec<String> {
    if delim.is_empty() {
        return chars_of(s);
    }
    s.split(&delim).map(|v| v.to_string()).collect()
}

fn chars_of(s: &str) -> Vec<String> {
    s.chars().map(|c| c.to_string()).collect()
}

#[native]
#[effects()]
/// Returns the string's characters, each as a one-character string, in order — what a `for`
/// loop over a string wants. Characters are Unicode characters, not bytes, like `len()`.
///
/// ```lina
/// let a = "hey".chars();    // ["h", "e", "y"]
/// let b = "café".chars();   // ["c", "a", "f", "é"]
/// let n = "banana".chars().filter(|c| c == "a").len(); // 3
/// ```
fn chars(s: &str) -> Vec<String> {
    chars_of(s)
}

#[native]
#[effects()]
/// Returns the string's lines, without their line endings. A line can end in `\n` or `\r\n`, and
/// a line ending at the very end of the string doesn't add an empty line.
///
/// ```lina
/// let a = "one\ntwo\r\nthree\n".lines(); // ["one", "two", "three"]
/// ```
fn lines(s: &str) -> Vec<String> {
    s.lines().map(From::from).collect()
}

// r[impl lina.std.records]
/// Split text from find -print0 or git ls-files -z. Keep empty records
/// between delimiters, with no extra record after the final NUL.
#[native]
#[effects()]
fn split_nul(s: &str) -> Vec<String> {
    nul_records(s)
}

fn nul_records(s: &str) -> Vec<String> {
    s.split_terminator('\0').map(String::from).collect()
}

#[test]
fn nul_delimiters_preserve_empty_records_and_newlines() {
    assert!(nul_records("").is_empty());
    assert_eq!(nul_records("\0"), [""]);
    assert_eq!(nul_records("a\nb\0\0c\0"), ["a\nb", "", "c"]);
    assert_eq!(nul_records("α\0β"), ["α", "β"]);
}

// An invalid pattern is an expected failure (raise with the regex error);
// no match is an honest absence (null). So `[str]?!`: unwrap to `T?`.
#[native]
#[effects()]
/// Searches the string for the first match of the regular expression `pattern`. Returns the whole
/// match followed by the text of each capture group, or `null` if nothing matched or `pattern`
/// isn't a valid regular expression.
///
/// A capture group that didn't take part in the match is left out of the array, which moves the
/// groups after it down a position.
///
/// The pattern syntax is that of the Rust [`regex`](https://docs.rs/regex/latest/regex/#syntax)
/// crate. Inside a mimas string, each backslash in the pattern is written twice (`"\\d+"` matches
/// a run of digits).
///
/// ```lina
/// let date = "2024-06-01".find("(\\d+)-(\\d+)-(\\d+)");
/// // date is ["2024-06-01", "2024", "06", "01"]
/// let none = "abc".find("\\d"); // null
/// ```
fn find(s: &str, pattern: &str) -> Raisable<Option<Vec<String>>> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(re.captures(s).map(|caps| {
            caps.iter()
                .flatten()
                .map(|m| m.as_str().to_string())
                .collect()
        })),
    }
}

#[native]
#[effects()]
/// Returns every match of the regular expression `pattern`, each in the form [`find`](#find)
/// returns. Matches don't overlap. The array is empty when nothing matched, and the result is
/// `null` only when `pattern` isn't a valid regular expression.
///
/// ```lina
/// let pairs = "x=1, y=22".find_all("(\\w)=(\\d+)");
/// // pairs is [["x=1", "x", "1"], ["y=22", "y", "22"]]
/// ```
fn find_all(s: &str, pattern: &str) -> Raisable<Option<Vec<Vec<String>>>> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(Some(
            re.captures_iter(s)
                .map(|caps| {
                    caps.iter()
                        .flatten()
                        .map(|m| m.as_str().to_string())
                        .collect::<Vec<String>>()
                })
                .collect(),
        )),
    }
}

/// Literal validator shared by the regex methods: a literal pattern is checked at solve
/// time -- one that compiles proves the raise branch unreachable (`T?!` narrows to `T?`),
/// and one that doesn't is a compile error instead of a raised value.
pub(crate) fn valid_regex(args: &[shared::Literal]) -> Result<(), vm::api::LitFault> {
    match args.first() {
        Some(shared::Literal::Str(p)) => regex::Regex::new(p)
            .map(|_| ())
            .map_err(|e| vm::api::LitFault::from(e.to_string()).arg(0)),
        _ => Ok(()),
    }
}

#[native]
#[effects()]
/// Returns the lines of the string that match the regular expression `pattern`.
///
/// ```lina
/// let hits = "ok 1\nFAIL 2\nok 3\nFAIL 4".grep("^FAIL");
/// // hits is ["FAIL 2", "FAIL 4"]
/// ```
fn grep(s: &str, pattern: &str) -> Raisable<Vec<String>> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(
            s.lines()
                .filter(|line| re.is_match(line))
                .map(str::to_string)
                .collect(),
        ),
    }
}

#[native]
#[effects()]
/// Replaces every match of the regular expression `pattern` with `replacement`.
/// Capture groups can be referenced in `replacement` as `$1`, `$2`, `${name}` (use `$$` for a
/// literal `$`).
///
/// ```lina
/// let s = "a=1 b=2".sed("(\\w+)=(\\d+)", "$2:$1"); // "1:a 2:b"
/// ```
fn sed(s: &str, pattern: &str, replacement: &str) -> Raisable<String> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(re.replace_all(s, replacement).into_owned()),
    }
}

#[native]
#[effects()]
/// Replaces the first match of the regular expression `pattern` with `replacement`.
/// Capture groups can be referenced in `replacement` as `$1`, `$2`, `${name}` (use `$$` for a
/// literal `$`).
///
/// ```lina
/// let s = "foo foo".sed_first("foo", "bar"); // "bar foo"
/// ```
fn sed_first(s: &str, pattern: &str, replacement: &str) -> Raisable<String> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(re.replace(s, replacement).into_owned()),
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::grep"),
        validate: valid_regex,
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::sed"),
        validate: valid_regex,
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::sed_first"),
        validate: valid_regex,
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::find"),
        validate: valid_regex,
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::find_all"),
        validate: valid_regex,
    }
}

#[native]
#[effects()]
/// Returns the string with its first character in uppercase. The rest of the string is
/// unchanged.
///
/// ```lina
/// let a = "élan".capitalize();  // "Élan"
/// let b = "hELLO".capitalize(); // "HELLO"
/// ```
fn capitalize(s: &str) -> String {
    s.chars()
        .next()
        .map(|c| c.to_uppercase().collect::<String>() + &s[c.len_utf8()..])
        .unwrap_or_default()
}

#[native]
#[effects()]
/// Parses the string as a base-10 `int`, or returns `null` if it isn't one. Whitespace at either
/// end is ignored, and a leading `+` or `-` is allowed.
///
/// ```lina
/// let a = " -12 ".to_int(); // -12
/// let b = "12px".to_int();  // null
/// let c = "4.2".to_int();   // null
/// ```
fn to_int(s: &str) -> Option<i64> {
    s.trim().parse::<i64>().ok()
}

#[native]
#[effects()]
/// Returns the Unicode code point of the first character, or `null` if the string is empty.
///
/// ```lina
/// let a = "A".ord(); // 65
/// let b = "".ord();  // null
/// ```
fn ord(s: &str) -> Option<i64> {
    s.chars().next().map(|c| c as i64)
}

#[native]
#[effects()]
/// Returns whether the string has no characters. A string of spaces isn't empty.
///
/// ```lina
/// let a = "".is_empty();  // true
/// let b = " ".is_empty(); // false
/// ```
fn is_empty(s: &str) -> bool {
    s.is_empty()
}

#[native]
#[effects()]
/// Returns the string with every occurrence of `needle` replaced by `replacement`.
///
/// ```lina
/// let a = "a-b-c".replace("-", "+"); // "a+b+c"
/// ```
fn replace(s: &str, needle: &str, new: &str) -> String {
    s.replace(needle, new)
}

#[native]
#[effects()]
/// Returns the string repeated `count` times. A `count` of `0` gives an empty string.
///
/// A negative `count` is a runtime error.
///
/// ```lina
/// let a = "ab".repeat(3);   // "ababab"
/// let line = "-".repeat(20);
/// ```
fn repeat<'gc>(ctx: Ctx<'gc>, s: &str, count: i64) -> Result<String, RtErr> {
    let count = usize::try_from(count)
        .map_err(|_| RtErr::InvalidArgument("repeat count cannot be negative".into()))?;
    // before allocating: a size from a script integer must fit one value's share of the budget
    ctx.check_alloc_n(s.len(), count)?;
    Ok(s.repeat(count))
}

#[native]
#[effects()]
/// The characters from position `a` up to, not including, `b`. `s[a..b]`
/// is this, with bounds clamped as for a list.
///
/// ```lina
/// let word = "lina script"[0..4]; // "lina"
/// ```
fn str_slice(s: &str, a: i64, b: i64) -> String {
    let n = s.chars().count() as i64;
    let (a, b) = (a.clamp(0, n), b.clamp(0, n));
    if a >= b { String::new() } else { s.chars().skip(a as usize).take((b - a) as usize).collect() }
}

#[native]
#[effects()]
/// The characters from position `a` to the end. `s[a..]` is this.
fn str_slice_from(s: &str, a: i64) -> String {
    let n = s.chars().count() as i64;
    s.chars().skip(a.clamp(0, n) as usize).collect()
}

#[native]
#[effects()]
/// A copy of the text, last character first.
///
/// ```lina
/// let s = "abc".reversed(); // "cba"
/// ```
// r[impl lina.list.reversed]
fn str_reversed(s: &str) -> String {
    s.chars().rev().collect()
}

#[native]
#[effects()]
/// The number this text writes, or `null` when it isn't one.
///
/// ```lina
/// let a = " 2.5 ".to_float(); // 2.5
/// let b = "two".to_float();   // null
/// ```
// r[impl lina.str.parse-option]
fn str_to_float(s: &str) -> Option<f64> {
    s.trim().parse::<f64>().ok()
}

#[native]
#[effects()]
/// The text's UTF-8 bytes, each `0` to `255`.
///
/// ```lina
/// let b = "hé".bytes(); // [104, 195, 169]
/// ```
// r[impl lina.str.bytes]
fn bytes(s: &str) -> Vec<i64> {
    s.bytes().map(i64::from).collect()
}

#[native]
#[effects()]
/// The text these UTF-8 bytes spell, or `null` when they are not UTF-8 or
/// a value is not a byte. `str::from_bytes(s.bytes())` is `s`.
// r[impl lina.str.bytes]
fn from_bytes(bytes: Vec<i64>) -> Option<String> {
    let raw: Option<Vec<u8>> = bytes.iter().map(|&b| u8::try_from(b).ok()).collect();
    String::from_utf8(raw?).ok()
}

#[native]
#[effects()]
/// Returns `s` with leading `prefix` removed, or `null` when `s` does not
/// start with `prefix`.
///
/// ```lina
/// let title = "## hero".strip_prefix("## "); // "hero"
/// let miss = "hero".strip_prefix("## ");     // null
/// ```
fn strip_prefix(s: &str, prefix: &str) -> Option<String> {
    s.strip_prefix(prefix).map(str::to_string)
}

#[native]
#[effects()]
/// Returns `s` with trailing `suffix` removed, or `null` when `s` does not
/// end with `suffix`.
///
/// ```lina
/// let stem = "page.lit".strip_suffix(".lit"); // "page"
/// ```
fn strip_suffix(s: &str, suffix: &str) -> Option<String> {
    s.strip_suffix(suffix).map(str::to_string)
}

// r[impl lina.str.trim-end-matches]
#[native]
#[effects()]
/// Returns `s` with every trailing copy of `pat` removed. `strip_suffix` removes one copy
/// and gives `null` when there is none; this removes all of them and gives `s` unchanged
/// when there is none. An empty `pat` removes nothing.
///
/// ```lina
/// let a = "a.txt.txt".trim_end_matches(".txt"); // "a"
/// let b = "1.500".trim_end_matches("0");        // "1.5"
/// ```
fn trim_end_matches(s: &str, pat: &str) -> String {
    if pat.is_empty() {
        return s.to_string();
    }
    s.trim_end_matches(pat).to_string()
}

// r[impl lina.str.index-of]
#[native]
#[effects()]
/// Returns the character position of the first `needle` in `s`, or `null` when `needle`
/// does not appear. The position counts characters, the same as `s[i]` and `s.slice`.
///
/// ```lina
/// let a = "hello".index_of("ll"); // 2
/// let b = "héllo".index_of("l");  // 2
/// let c = "hello".index_of("z");  // null
/// ```
fn index_of(s: &str, needle: &str) -> Option<i64> {
    let at = s.find(needle)?;
    Some(s[..at].chars().count() as i64)
}

#[native]
#[effects()]
/// Splits `s` at the first occurrence of `delim`, returning `(before, after)`,
/// or `null` when `delim` does not appear.
///
/// ```lina
/// let pair = "key: a:b".split_once(": "); // ("key", "a:b")
/// ```
fn split_once(s: &str, delim: &str) -> Option<(String, String)> {
    s.split_once(delim)
        .map(|(a, b)| (a.to_string(), b.to_string()))
}

#[native]
#[effects()]
/// Splits `s` at the last occurrence of `delim`, returning `(before, after)`,
/// or `null` when `delim` does not appear.
///
/// ```lina
/// let pair = "a::b::c".rsplit_once("::"); // ("a::b", "c")
/// ```
fn rsplit_once(s: &str, delim: &str) -> Option<(String, String)> {
    s.rsplit_once(delim)
        .map(|(a, b)| (a.to_string(), b.to_string()))
}
