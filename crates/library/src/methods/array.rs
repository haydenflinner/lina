use api::Intrinsic;
use macros::native;
use shared::Ty;
use vm::{Array, Ctx, RtErr, Str, Val, anon, api::Api, conversion::Raisable};

pub(crate) fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add_assoc(Ty::array(Ty::Anon(0)), new);
    api.add_assoc(Ty::array(Ty::Anon(0)), new_filled);
    let id = api.add_method(len);
    api.mark_intrinsic(id, Intrinsic::Len);
    let id = api.add_method(contains);
    api.mark_intrinsic(id, Intrinsic::In);
    let id = api.add_method(push);
    api.mark_intrinsic(id, Intrinsic::Push);
    api.add_method(pop);
    api.add_method(remove);
    api.add_method(insert);
    api.add_method(get);
    api.add_method(shuffle);
    // `xs + x`/`xs - x`/`xs + ys`/`xs - ys` — the Z-set surface of `+`/`-`
    // on sequences. `add`/`sub` take an element (append / drop-first);
    // `union`/`minus` take a same-element list (concat / drop-each) and
    // are what `xs + ys`/`xs - ys` dispatch to when `add`/`sub` don't fit.
    api.add_method(add);
    api.add_method(union);
    api.add_method(sub);
    api.add_method(minus);
    api.add_method(extend);
    api.add_method(enumerate);
    api.add_method(flatten);
    api.add_method(choose);
    api.add_method(join);
    api.add_method(grep);
    api.add_method(sed);
    api.add_method(sed_first);
    api.add_method(is_empty);
    api.add_method_named("max", max_int);
    api.add_method_named("min", min_int);
    api.add_method_named("max", max_float);
    api.add_method_named("min", min_float);
    api.add_method_named("sum", sum_int);
    api.add_method_named("sum", sum_float);
    // the reductions behind `∑ ∏ ⨅ ⨆`: `product`, and meet/join -- `inf` is
    // all-of for bools and min for numbers, `sup` any-of and max
    // `a ⋅ b` on two lists: the dot product (r[impl lina.glyph.dot.list])
    api.add_method_named("dot", dot_int);
    api.add_method_named("dot", dot_float);
    api.add_method_named("product", product_int);
    api.add_method_named("product", product_float);
    api.add_method_named("inf", inf_bool);
    api.add_method_named("inf", inf_int);
    api.add_method_named("inf", inf_float);
    api.add_method_named("sup", sup_bool);
    api.add_method_named("sup", sup_int);
    api.add_method_named("sup", sup_float);
    // on a list of lists each reduction eats the innermost axis -- one answer per
    // row -- so `⨆⨅ (b[LINES] == p)` meets each line, then joins the lines
    api.add_method_named("sum", sum_int_rows);
    api.add_method_named("sum", sum_float_rows);
    api.add_method_named("product", product_int_rows);
    api.add_method_named("product", product_float_rows);
    api.add_method_named("inf", inf_bool_rows);
    api.add_method_named("inf", inf_int_rows);
    api.add_method_named("inf", inf_float_rows);
    api.add_method_named("sup", sup_bool_rows);
    api.add_method_named("sup", sup_int_rows);
    api.add_method_named("sup", sup_float_rows);
    api.add_method_named("argsort", argsort_int);
    api.add_method_named("argsort", argsort_float);
    super::array_num::install(api);
    api.add_method(reorder);
    api.add(__scatter_add);
    api.add(__list_where);
    api.add_method(replicate);
    api.add_method_named("integrate", prefix_int);
    api.add_method_named("sum_before", exclusive_int);
    // r[impl lina.slice]
    api.add_method(slice);
    api.add_method(slice_from);
    api.add(__list_slice);
    api.add(__index_range);
    api.add(__compact_column);
    api.add(__column_bits);
    api.add(__sequence_stores);
    // r[impl lina.sorted]
    api.add_method_named("sorted", sorted_int);
    api.add_method(reversed);
    api.add_method(shuffled);
    api.add_method(reverse);
    api.add_method_named("sorted", sorted_float);
    api.add_method_named("sorted", sorted_str);
    api.add_method(zip);
    // higher-order: signatures only -- each lowers to a generated loop that calls the
    // closure itself (a `#[native]` can't call back into the VM). see emit_intrinsic.
    let id = api.add_method(map);
    api.mark_intrinsic(id, Intrinsic::Map);
    let id = api.add_method(each);
    api.mark_intrinsic(id, Intrinsic::Map);
    let id = api.add_method(filter);
    api.mark_intrinsic(id, Intrinsic::Filter);
    let id = api.add_method_named("where", array_where);
    api.mark_intrinsic(id, Intrinsic::Filter);
    let id = api.add_method_named("collapse", fold);
    api.mark_intrinsic(id, Intrinsic::Fold);
    let id = api.add_method(find);
    api.mark_intrinsic(id, Intrinsic::Find);
    let id = api.add_method(any);
    api.mark_intrinsic(id, Intrinsic::Any);
    let id = api.add_method(all);
    api.mark_intrinsic(id, Intrinsic::All);
    let id = api.add_method(flat_map);
    api.mark_intrinsic(id, Intrinsic::FlatMap);
    let id = api.add_method(mapi);
    api.mark_intrinsic(id, Intrinsic::MapI);
    let id = api.add_method(foldi);
    api.mark_intrinsic(id, Intrinsic::FoldI);

    // Locked Wave 1 `@alias` / `@glyph` wiring for `[T]`.
    let arr_ty = Ty::array(Ty::Anon(0));
    api.add_alias_method(arr_ty.clone(), "collapse", "fold");
    api.add_alias_method(arr_ty.clone(), "collapse", "reduce");
    api.add_glyph_method(arr_ty.clone(), "collapse", "🗜️");
    api.add_alias_method(arr_ty.clone(), "push", "append");
    api.add_alias_method(arr_ty.clone(), "table", "outer");
    api.add_glyph_method(arr_ty.clone(), "table", "▦");
    api.add_glyph_method(arr_ty.clone(), "running", "🏃‍➡️");
    api.add_glyph_method(arr_ty.clone(), "running_back", "🏃");
    api.add_glyph_method(arr_ty.clone(), "zip", "🤐");
    api.add_glyph_method(arr_ty.clone(), "windows", "🪟");
    api.add_glyph_method(arr_ty.clone(), "choose", "🎲");
    api.add_glyph_method(arr_ty.clone(), "filter", "🔎");
    api.add_glyph_method(arr_ty.clone(), "shuffle", "🔀");
    api.add_glyph_method(arr_ty.clone(), "reverse", "🔄");
    api.add_glyph_method(arr_ty.clone(), "enumerate", "🔢");
    api.add_glyph_method(arr_ty, "join", "🧵");
}

#[native]
#[effects()]
/// Creates an empty array. This is the same as writing `[]`, and like `[]` it needs a type
/// annotation if nothing else tells the compiler what it will hold.
///
/// ```lina
/// let xs: [int] = array::new();
/// xs.push(1); // xs is now [1]
/// ```
fn new<'gc>() -> Vec<anon::T<'gc>> {
    Vec::new()
}

#[native]
#[effects()]
/// Creates an array of `len` elements, each a copy of `value`. The copies are deep, so filling
/// with an array gives each slot its own array.
///
/// ```lina
/// let grid = array::new_filled([0, 0], 2);
/// grid[0].push(1);
/// // grid is [[0, 0, 1], [0, 0]]
/// ```
fn new_filled<'gc>(ctx: Ctx<'gc>, val: anon::T<'gc>, len: i64) -> Result<Vec<anon::T<'gc>>, RtErr> {
    let len = len.max(0) as usize;
    ctx.check_alloc_n(len, std::mem::size_of::<Val>())?;
    Ok((0..len)
        .map(|_| anon::Anon(ctx.deep_clone(val.0)))
        .collect())
}

#[native]
#[effects()]
/// Returns the number of elements.
///
/// ```lina
/// let n = [3, 1, 2].len(); // 3
/// ```
fn len(_arr: &[Val<'gc>]) -> usize {
    unreachable!("intrinsics cannot be reached")
}

#[native]
#[effects()]
/// Returns whether any element equals `value`. This is the same check as the
/// [`in` operator](../reference/collections/in-expressions.md).
///
/// ```lina
/// let xs = [1, 2, 3];
/// let a = xs.contains(2); // true
/// let b = 2 in xs;        // true
/// ```
fn contains(_arr: &[anon::T<'gc>], _val: anon::T<'gc>) -> bool {
    unreachable!("intrinsics cannot be reached")
}

#[native]
#[effects()]
/// Appends `value` to the end of the array.
///
/// ```lina
/// let xs = [1, 2];
/// xs.push(3); // xs is now [1, 2, 3]
/// ```
fn push(_arr: &mut Vec<anon::T<'gc>>, _val: anon::T<'gc>) {
    unreachable!("intrinsics cannot be reached")
}

#[native]
#[effects()]
/// Removes the last element and returns it, or returns `null` if the array is empty.
///
/// ```lina
/// let xs = [1, 2];
/// let last = xs.pop(); // 2, and xs is now [1]
/// ```
fn pop(arr: &mut Vec<anon::T<'gc>>) -> Option<anon::T<'gc>> {
    arr.pop()
}

#[native]
#[effects(rng)]
/// Puts the elements in a random order.
///
/// ```lina
/// let deck = [1, 2, 3, 4];
/// deck.shuffle();
/// ```
fn shuffle<'gc>(ctx: Ctx<'gc>, arr: &mut Vec<anon::T<'gc>>) -> Result<(), RtErr> {
    // Fisher-Yates on the Vm's stream — the same draws `mrt::shuffle`
    // makes, so a seeded run shuffles identically either way
    for i in (1..arr.len()).rev() {
        let j = (super::rng::unit(ctx, "array.shuffle")? * (i as f64 + 1.0)) as usize;
        arr.swap(i, j.min(i));
    }
    Ok(())
}

#[native]
#[effects()]
/// `xs + x` — one more `x`, as a new array (`xs.push` is the in-place
/// form). This is the Z-set's +1 weight spelled arithmetically; `xs +
/// ys` below is the union.
///
/// ```lina
/// let xs = [1, 2] + 3; // [1, 2, 3]
/// ```
fn add<'gc>(
    ctx: Ctx<'gc>,
    arr: &[anon::T<'gc>],
    val: anon::T<'gc>,
) -> Result<Vec<anon::T<'gc>>, RtErr> {
    ctx.check_alloc_n(arr.len() + 1, std::mem::size_of::<Val>())?;
    ctx.charge(std::mem::size_of::<Val>());
    let mut out = arr.to_vec();
    out.push(val);
    Ok(out)
}

// `other` stays as the gc handle like `extend` — `xs + xs` would
// double-borrow otherwise, and unioning a list with itself just doubles it.
#[native]
#[effects()]
/// `xs + ys` — the union: every `y` after every `x`, one new array.
///
/// ```lina
/// let xs = [1, 2] + [3, 4]; // [1, 2, 3, 4]
/// ```
fn union<'gc>(
    ctx: Ctx<'gc>,
    arr: &[anon::T<'gc>],
    other: Array<'gc>,
) -> Result<Vec<anon::T<'gc>>, RtErr> {
    let mut out = arr.to_vec();
    let more: Vec<anon::T<'gc>> = match other.0.try_borrow() {
        Ok(v) => v.iter().map(|x| anon::Anon(*x)).collect(),
        Err(_) => out.clone(),
    };
    ctx.check_alloc_n(
        out.len().saturating_add(more.len()),
        std::mem::size_of::<Val>(),
    )?;
    ctx.charge(more.len() * std::mem::size_of::<Val>());
    out.extend(more);
    Ok(out)
}

#[native]
#[effects()]
/// `xs - x` — the Z-set's -1: drops the first element `== x` (a quiet
/// no-op when `x` isn't there; `{int}` Z-sets can go negative, arrays
/// can't). `xs - ys` below removes each `y` in turn.
///
/// ```lina
/// let xs = [1, 2, 1] - 1; // [2, 1]
/// ```
fn sub<'gc>(_ctx: Ctx<'gc>, arr: &[anon::T<'gc>], val: anon::T<'gc>) -> Vec<anon::T<'gc>> {
    let mut out = arr.to_vec();
    if let Some(i) = out.iter().position(|v| v.0 == val.0) {
        out.remove(i);
    }
    out
}

#[native]
#[effects()]
/// `xs - ys` — drops the first `==` match of each `y`, in order.
/// `xs - xs` empties.
///
/// ```lina
/// let xs = [1, 2, 3] - [3, 9]; // [1, 2]
/// ```
fn minus<'gc>(_ctx: Ctx<'gc>, arr: &[anon::T<'gc>], other: Array<'gc>) -> Vec<anon::T<'gc>> {
    let mut out = arr.to_vec();
    match other.0.try_borrow() {
        Ok(v) => {
            for d in v.iter() {
                if let Some(i) = out.iter().position(|x| x.0 == *d) {
                    out.remove(i);
                }
            }
        }
        // `xs - xs`: every element is a match — the list empties.
        Err(_) => out.clear(),
    }
    out
}

// `other` stays as the gc handle because we already hold a borrow on `arr`. if `other`
// also went through auto-borrow we'd hold two borrows on the same RefLock if the user
// happens to call `arr.extend(arr)`
#[native]
#[effects()]
/// Appends every element of `other`, in order. `other` is unchanged.
///
/// ```lina
/// let xs = [1, 2];
/// xs.extend([3, 4]); // xs is now [1, 2, 3, 4]
/// ```
fn extend<'gc>(ctx: Ctx<'gc>, arr: &mut Vec<Val<'gc>>, other: Array<'gc>) -> Result<(), RtErr> {
    let copy: Vec<Val<'gc>> = match other.0.try_borrow() {
        Ok(v) => v.iter().copied().collect(),
        Err(_) => {
            // presumably the user has tried to extend this array with itself, which is kind of
            // nuts, but technically legal as far as mimas is concerned.
            arr.clone()
        }
    };
    ctx.check_alloc_n(
        arr.len().saturating_add(copy.len()),
        std::mem::size_of::<Val>(),
    )?;
    ctx.charge(copy.len() * std::mem::size_of::<Val>());
    arr.extend(copy);
    Ok(())
}

#[native]
#[effects()]
/// Returns a new array pairing each element with its index.
///
/// ```lina
/// for (i, name) in ["ant", "bee"].enumerate() {
///     print(f"{i}: {name}"); // 0: ant, then 1: bee
/// }
/// ```
fn enumerate(arr: &[anon::T<'gc>]) -> Vec<(usize, anon::T<'gc>)> {
    arr.iter().enumerate().map(|(i, v)| (i, *v)).collect()
}

// todo, should be "flat" or "flattened"
#[native]
#[effects()]
/// Returns a new array with the elements of each inner array, in order. Only one level is
/// removed: a `[[[int]]]` flattens to a `[[int]]`.
///
/// ```lina
/// let xs = [[1, 2], [], [3]].flatten(); // [1, 2, 3]
/// ```
fn flatten(arr: Vec<Vec<anon::T<'gc>>>) -> Vec<anon::T<'gc>> {
    arr.into_iter().flatten().collect()
}

#[native]
#[effects(rng)]
/// Returns a random element, or `null` if the array is empty.
///
/// ```lina
/// let loot = ["sword", "shield", "potion"];
/// let drop = loot.choose() ?? "nothing";
/// ```
fn choose<'gc>(ctx: Ctx<'gc>, arr: &[Val<'gc>]) -> Result<Option<anon::T<'gc>>, RtErr> {
    if arr.is_empty() {
        return Ok(None);
    }
    let i = (super::rng::unit(ctx, "array.choose")? * arr.len() as f64) as usize;
    Ok(Some(anon::Anon(arr[i.min(arr.len() - 1)])))
}

#[native]
#[effects()]
/// Returns the strings joined together with `separator` between each one. Only `[str]` has
/// `join`, so convert other arrays first:
///
/// ```lina
/// let a = ["a", "b", "c"].join(", "); // "a, b, c"
/// let b = (for n in [1, 2, 3] collect n.to_str()).join("-"); // "1-2-3"
/// ```
fn join<'gc>(ctx: Ctx<'gc>, arr: Vec<Str<'gc>>, sep: Str<'gc>) -> Str<'gc> {
    if arr.is_empty() {
        return ctx.intern("");
    }
    if arr.len() == 1 {
        return arr[0];
    }
    let sep_s = sep.as_str();
    let total = arr.iter().map(|s| s.as_str().len()).sum::<usize>()
        + sep_s.len() * (arr.len() - 1);
    let mut out = String::with_capacity(total);
    for (i, s) in arr.iter().enumerate() {
        if i > 0 {
            out.push_str(sep_s);
        }
        out.push_str(s.as_str());
    }
    ctx.intern(&out)
}

#[native]
#[effects()]
/// Keeps every string in the list that matches the regular expression `pattern`.
///
/// ```lina
/// let hits = ["ok 1", "FAIL 2", "FAIL 3"].grep("^FAIL");
/// // hits is ["FAIL 2", "FAIL 3"]
/// ```
fn grep(arr: &[&str], pattern: &str) -> Raisable<Vec<String>> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(
            arr.iter()
                .filter(|s| re.is_match(s))
                .map(|s| (*s).to_string())
                .collect(),
        ),
    }
}

#[native]
#[effects()]
/// Replaces every match of regular expression `pattern` in each string with `replacement`
/// (supports `$1`, `$2`, `${name}` capture groups).
///
/// ```lina
/// let xs = ["a=1", "b=2"].sed("(\\w+)=(\\d+)", "$2:$1");
/// // xs is ["1:a", "2:b"]
/// ```
fn sed(arr: &[&str], pattern: &str, replacement: &str) -> Raisable<Vec<String>> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(
            arr.iter()
                .map(|s| re.replace_all(s, replacement).into_owned())
                .collect(),
        ),
    }
}

#[native]
#[effects()]
/// Replaces the first match of regular expression `pattern` in each string with `replacement`
/// (supports `$1`, `$2`, `${name}` capture groups).
///
/// ```lina
/// let xs = ["aa", "aba"].sed_first("a", "x");
/// // xs is ["xa", "xba"]
/// ```
fn sed_first(arr: &[&str], pattern: &str, replacement: &str) -> Raisable<Vec<String>> {
    match regex::Regex::new(pattern) {
        Err(e) => Raisable::Raised(e.to_string()),
        Ok(re) => Raisable::Ok(
            arr.iter()
                .map(|s| re.replace(s, replacement).into_owned())
                .collect(),
        ),
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::grep"),
        validate: super::str::valid_regex,
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::sed"),
        validate: super::str::valid_regex,
    }
}

vm::inventory::submit! {
    vm::api::NativeValidator {
        path: concat!(module_path!(), "::sed_first"),
        validate: super::str::valid_regex,
    }
}

#[native]
#[effects()]
/// Returns whether the array has no elements.
///
/// ```lina
/// let xs: [int] = [];
/// let empty = xs.is_empty(); // true
/// ```
fn is_empty(arr: &[Val<'gc>]) -> bool {
    arr.is_empty()
}

#[native]
#[effects()]
/// Returns the maximum value present in the array.
///
/// ```lina
/// let a: [int] = [0, 1, 2];
/// let int_max = a.max(); // 2
///
/// let b: [float] = [0.0, 1.0, 2.0];
/// let float_max = b.max(); // 2.0
/// ```
fn max_int(arr: &[i64]) -> Option<i64> {
    arr.iter().max().copied()
}

#[native]
#[effects()]
/// Returns the minimum value present in the array.
///
/// ```lina
/// let a: [int] = [0, 1, 2];
/// let int_min = a.min(); // 0
///
/// let b: [float] = [0.0, 1.0, 2.0];
/// let float_min = b.min(); // 0.0
/// ```
fn min_int(arr: &[i64]) -> Option<i64> {
    arr.iter().min().copied()
}

#[native]
#[effects()]
/// Returns the maximum value present in the array.
///
/// ```lina
/// let a: [int] = [0, 1, 2];
/// let int_max = a.max(); // 2
///
/// let b: [float] = [0.0, 1.0, 2.0];
/// let float_max = b.max(); // 2.0
/// ```
fn max_float(arr: &[f64]) -> Option<f64> {
    arr.iter().copied().max_by(f64::total_cmp)
}

#[native]
#[effects()]
/// Returns the minimum value present in the array.
///
/// ```lina
/// let a: [int] = [0, 1, 2];
/// let int_min = a.min(); // 0
///
/// let b: [float] = [0.0, 1.0, 2.0];
/// let float_min = b.min(); // 0.0
/// ```
fn min_float(arr: &[f64]) -> Option<f64> {
    arr.iter().copied().min_by(f64::total_cmp)
}

#[native]
#[effects()]
/// Returns the sum of all values in the array.
///
/// ```lina
/// let a: [int] = [0, 1, 2];
/// let int_sum = a.sum(); // 3
///
/// let b: [float] = [0.0, 1.0, 2.0];
/// let float_sum = b.sum(); // 3.0
/// ```
fn sum_int(arr: &[i64]) -> Result<i64, RtErr> {
    arr.iter()
        .try_fold(0i64, |acc, &x| acc.checked_add(x))
        .ok_or(RtErr::IntegerOverflow)
}

#[native]
#[effects()]
/// Returns the sum of all values in the array.
///
/// ```lina
/// let a: [int] = [0, 1, 2];
/// let int_sum = a.sum(); // 3
///
/// let b: [float] = [0.0, 1.0, 2.0];
/// let float_sum = b.sum(); // 3.0
/// ```
fn sum_float(arr: &[f64]) -> f64 {
    crate::fsum(arr.iter().copied())
}


// the indices that would sort `keys` ascending. dispatched on the receiver (int/float key array),
// so each arm is its own typed overload; always returns `[int]` positions.
#[native]
#[effects()]
/// Compares all elements in the array and returns a new array with the indicies sorted. For
/// example, if the maximum value in this array is at index 3, the first element of the returned
/// array will be `3`.
///
/// ```lina
/// let a = [5, 0, 2, 4];
/// let a_sorted = [0, 3, 2, 1];
///
/// let b = [5.0, 0.0, 2.0, 4.0];
/// let b_sorted = [0, 3, 2, 1];
/// ```
fn argsort_int(keys: &[i64]) -> Vec<i64> {
    let mut idx: Vec<i64> = (0..keys.len() as i64).collect();
    idx.sort_by_key(|&i| keys[i as usize]);
    idx
}

#[native]
#[effects()]
/// Compares all elements in the array and returns a new array with the indicies sorted. For
/// example, if the maximum value in this array is at index 3, the first element of the returned
/// array will be `3`.
///
/// ```lina
/// let a = [5, 0, 2, 4];
/// let a_sorted = [0, 3, 2, 1];
///
/// let b = [5.0, 0.0, 2.0, 4.0];
/// let b_sorted = [0, 3, 2, 1];
/// ```
fn argsort_float(keys: &[f64]) -> Vec<i64> {
    let mut idx: Vec<i64> = (0..keys.len() as i64).collect();
    idx.sort_by(|&a, &b| keys[a as usize].total_cmp(&keys[b as usize]));
    idx
}

/// `xs.map(f)` -> `[U]` -- `f: (T) -> U` applied element-wise.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn map<'gc>(
    _arr: &[anon::T<'gc>],
    _f: anon::Fn1<'gc, anon::T<'gc>, anon::U<'gc>>,
) -> Vec<anon::U<'gc>> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.each(f)` -> `[U]` -- terse pipeline alias of `map`; applies `f: (T) -> U` to each item.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn each<'gc>(
    _arr: &[anon::T<'gc>],
    _f: anon::Fn1<'gc, anon::T<'gc>, anon::U<'gc>>,
) -> Vec<anon::U<'gc>> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.filter(f)` -> `[T]` -- keeps the elements `f` returns `true` for.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn filter<'gc>(_arr: &[anon::T<'gc>], _f: anon::Fn1<'gc, anon::T<'gc>, bool>) -> Vec<anon::T<'gc>> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.where(p)` -> `[T]` -- terse pipeline alias of `filter`; keeps elements `p` returns `true` for.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn array_where<'gc>(
    _arr: &[anon::T<'gc>],
    _f: anon::Fn1<'gc, anon::T<'gc>, bool>,
) -> Vec<anon::T<'gc>> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.fold(init, f)` -> `U` -- `f: (U, T) -> U` threads an accumulator left to right.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn fold<'gc>(
    _arr: &[anon::T<'gc>],
    _init: anon::U<'gc>,
    _f: anon::Fn2<'gc, anon::U<'gc>, anon::T<'gc>, anon::U<'gc>>,
) -> anon::U<'gc> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.find(f)` -> `T?` -- the first element `f` returns `true` for, else `null`.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn find<'gc>(
    _arr: &[anon::T<'gc>],
    _f: anon::Fn1<'gc, anon::T<'gc>, bool>,
) -> Option<anon::T<'gc>> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.any(f)` -> `bool` -- whether `f` returns `true` for any element.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn any<'gc>(_arr: &[anon::T<'gc>], _f: anon::Fn1<'gc, anon::T<'gc>, bool>) -> bool {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.all(f)` -> `bool` -- whether `f` returns `true` for every element.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn all<'gc>(_arr: &[anon::T<'gc>], _f: anon::Fn1<'gc, anon::T<'gc>, bool>) -> bool {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.flat_map(f)` -> `[U]` -- `f: (T) -> [U]`, each element of each result appended in order.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn flat_map<'gc>(
    _arr: &[anon::T<'gc>],
    _f: anon::Fn1<'gc, anon::T<'gc>, Vec<anon::U<'gc>>>,
) -> Vec<anon::U<'gc>> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.mapi(f)` -> `[U]` -- `f: (int, T) -> U` gets each element's index.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn mapi<'gc>(
    _arr: &[anon::T<'gc>],
    _f: anon::Fn2<'gc, i64, anon::T<'gc>, anon::U<'gc>>,
) -> Vec<anon::U<'gc>> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.foldi(init, f)` -> `U` -- `f: (int, U, T) -> U` threads an accumulator with the index.
#[native]
// a generated loop: it only calls `f`, whose effects are charged where
// `f` is written
#[effects()]
fn foldi<'gc>(
    _arr: &[anon::T<'gc>],
    _init: anon::U<'gc>,
    _f: anon::Fn3<'gc, i64, anon::U<'gc>, anon::T<'gc>, anon::U<'gc>>,
) -> anon::U<'gc> {
    unreachable!("intrinsics cannot be reached")
}

/// `xs.zip(ys)` -> `[(T, U)]` -- index-paired elements; requires equal lengths (proved statically
/// or checked at runtime). Use `ZipPolicy::Truncate` or `ZipPolicy::Pad(a, b)` for mismatched
/// inputs.
// r[impl lina.zip.no-silent-truncation]
#[native]
#[effects()]
fn zip<'gc>(
    a: &[anon::T<'gc>],
    b: &[anon::U<'gc>],
) -> Result<Vec<(anon::T<'gc>, anon::U<'gc>)>, RtErr> {
    if a.len() != b.len() {
        return Err(RtErr::Custom(format!(
            "zip: lists have {} and {} elements; prove equal length or pass \
             ZipPolicy::Strict / ZipPolicy::Truncate / ZipPolicy::Pad(a, b)",
            a.len(),
            b.len()
        )));
    }
    Ok(a.iter().copied().zip(b.iter().copied()).collect())
}

#[native]
#[effects()]
/// Replaces the array's contents with the elements at `indices`, in that order. The indices don't
/// have to cover every element once: the array ends up as long as `indices`, and an index can
/// repeat.
///
/// An index that is negative or past the end is a runtime error, and the array is left unchanged.
///
/// ```lina
/// let xs = ["a", "b", "c"];
/// xs.reorder([2, 0, 1]); // xs is now ["c", "a", "b"]
/// xs.reorder([0, 0]);    // xs is now ["c", "c"]
/// ```
fn reorder<'gc>(ctx: Ctx<'gc>, arr: anon::SeqOf<'gc, 0>, perm: Vec<i64>) -> Result<(), RtErr> {
    let out = vm::gather(ctx, arr.0, Val::IntArray(ctx.new_int_array(perm)))?;
    if let (Val::IntArray(a) | Val::FloatArray(a), Val::IntArray(b) | Val::FloatArray(b)) = (arr.0,out) {
        let mut dst = a.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?;
        if !matches!(*dst, vm::ArrayStore::Vals(_)) {
            std::mem::swap(&mut *dst,&mut *b.0.borrow_mut(&ctx));
            return Ok(());
        }
    }
    let dest = arr.0.as_untyped_array(ctx).unwrap();
    dest.0.try_borrow_mut(&ctx).map_err(|_| RtErr::const_write())?.0 =
        (0..out.seq_len().unwrap()).map(|i| out.seq_get(i).unwrap()).collect();
    Ok(())
}

vm::inventory::submit! {
    vm::api::NativeMutates { path: concat!(module_path!(), "::reorder"), index: 0 }
}

#[native]
fn __scatter_add<'gc>(ctx: Ctx<'gc>, xs: anon::SeqOf<'gc,0>, idx: anon::SeqOf<'gc,1>, rhs: anon::SeqOf<'gc,0>) -> Result<(),RtErr> {
    vm::scatter(ctx,xs.0,idx.0,rhs.0,true)
}

vm::inventory::submit! {
    vm::api::NativeMutates { path: concat!(module_path!(), "::__scatter_add"), index: 0 }
}

// r[impl lina.array.mask]
#[native]
#[effects()]
fn __list_where(mask: Vec<bool>) -> Vec<i64> {
    mask.into_iter().enumerate().filter_map(|(i,b)| b.then_some(i as i64)).collect()
}

#[native]
#[effects()]
fn replicate<'gc>(ctx: Ctx<'gc>, xs: anon::SeqOf<'gc,0>, counts: Vec<i64>) -> Result<anon::SeqOf<'gc,0>,RtErr> {
    if xs.0.seq_len() != Some(counts.len()) { return Err(RtErr::Custom("one count per element".into())); }
    let mut idx = Vec::new();
    for (i,c) in counts.into_iter().enumerate() {
        let n = usize::try_from(c).map_err(|_| RtErr::Custom("negative or oversized count".into()))?;
        ctx.charge(n.saturating_mul(8));
        idx.try_reserve(n).map_err(|_| RtErr::Custom("replication too large".into()))?;
        idx.extend(std::iter::repeat_n(i as i64,n));
    }
    vm::gather(ctx,xs.0,Val::IntArray(ctx.new_int_array(idx))).map(anon::SeqOf)
}

// r[impl lina.array.prefix]
#[native]
#[effects()]
fn prefix_int(xs: Vec<i64>) -> Vec<i64> {
    xs.into_iter().scan(0i64, |s,x| { *s = s.wrapping_add(x); Some(*s) }).collect()
}

#[native]
#[effects()]
fn exclusive_int(xs: Vec<i64>) -> Vec<i64> {
    std::iter::once(0).chain(xs.into_iter().scan(0i64, |s,x| { *s = s.wrapping_add(x); Some(*s) })).collect()
}

/// `n` clamped into `0..=len`, as Python clamps a slice's bounds.
fn clamp_index(n: i64, len: usize) -> usize {
    n.clamp(0, len as i64) as usize
}

#[native]
#[effects()]
/// The elements from position `a` up to, not including, `b`. `xs[a..b]`
/// is this. Bounds past either end are clamped, so `[1, 2, 3].slice(1, 99)`
/// is `[2, 3]`, and a slice that runs backward is empty.
///
/// ```lina
/// let xs = [10, 20, 30, 40];
/// let mid = xs[1..3]; // [20, 30]
/// ```
fn slice<'gc>(ctx: Ctx<'gc>, arr: anon::SeqOf<'gc,0>, a: i64, b: i64) -> anon::SeqOf<'gc,0> {
    let n = arr.0.seq_len().unwrap();
    anon::SeqOf(ctx.strided(arr.0,clamp_index(a,n),clamp_index(b,n),1))
}

#[native]
fn __list_slice<'gc>(ctx: Ctx<'gc>, arr: anon::SeqOf<'gc,0>, a: i64, b: i64, step:i64) -> Result<anon::SeqOf<'gc,0>,RtErr> {
    let n = arr.0.seq_len().unwrap();
    let step = usize::try_from(step).ok().filter(|s| *s > 0).ok_or_else(||RtErr::Custom("expected a positive stride".into()))?;
    Ok(anon::SeqOf(ctx.strided(arr.0,clamp_index(a,n),clamp_index(b,n),step)))
}

#[native]
fn __compact_column<'gc>(ctx: Ctx<'gc>, xs: anon::SeqOf<'gc,0>, bits: i64) -> anon::SeqOf<'gc,0> {
    anon::SeqOf(ctx.column(xs.0, bits))
}

#[native]
fn __sequence_stores<'gc>(ctx: Ctx<'gc>) -> i64 { ctx.sequence_stores() as i64 }

#[native]
fn __column_bits<'gc>(xs: anon::SeqOf<'gc,0>) -> i64 {
    xs.0.column_bits()
}

#[native]
fn __index_range<'gc>(ctx: Ctx<'gc>, n:i64) -> Result<anon::SeqOf<'gc,0>,RtErr> {
    let n = usize::try_from(n.max(0)).map_err(|_| RtErr::IndexOutOfBounds)?;
    ctx.check_alloc_n(n,8)?;
    Ok(anon::SeqOf(ctx.index_range(n)))
}

#[native]
#[effects()]
/// The elements from position `a` to the end. `xs[a..]` is this.
///
/// ```lina
/// let rest = [10, 20, 30][1..]; // [20, 30]
/// ```
fn slice_from<'gc>(ctx: Ctx<'gc>, arr: anon::SeqOf<'gc,0>, a: i64) -> anon::SeqOf<'gc,0> {
    let n = arr.0.seq_len().unwrap();
    anon::SeqOf(ctx.strided(arr.0,clamp_index(a,n),n,1))
}

#[native]
#[effects()]
/// A copy of the list, last item first. The list itself is unchanged.
///
/// ```lina
/// let xs = [1, 2, 3].reversed(); // [3, 2, 1]
/// ```
// r[impl lina.list.reversed]
fn reversed(arr: Vec<anon::T<'gc>>) -> Vec<anon::T<'gc>> {
    let mut out = arr;
    out.reverse();
    out
}

#[native]
#[effects()]
/// Reverses the list in place, last item first.
///
/// ```lina
/// let xs = [1, 2, 3];
/// xs.reverse(); // xs is now [3, 2, 1]
/// ```
// r[impl lina.list.reversed]
fn reverse(arr: &mut Vec<anon::T<'gc>>) {
    arr.reverse();
}

#[native]
#[effects()]
/// A sorted copy of the list, smallest first. The list itself is unchanged.
///
/// ```lina
/// let xs = [3, 1, 2].sorted(); // [1, 2, 3]
/// ```
fn sorted_int(mut arr: Vec<i64>) -> Vec<i64> {
    arr.sort();
    arr
}

#[native]
#[effects()]
/// A sorted copy of the list, smallest first, `NaN` last.
fn sorted_float(mut arr: Vec<f64>) -> Vec<f64> {
    arr.sort_by(|a, b| a.total_cmp(b));
    arr
}

#[native]
#[effects()]
/// A sorted copy of the list, in dictionary order.
fn sorted_str<'gc>(mut arr: Vec<Str<'gc>>) -> Vec<Str<'gc>> {
    arr.sort_by(|a, b| a.as_str().cmp(b.as_str()));
    arr
}

#[native]
#[effects()]
/// The product of every value in the array (`∏ xs`); `1` for an empty one.
fn product_int(arr: &[i64]) -> Result<i64, RtErr> {
    arr.iter()
        .try_fold(1i64, |acc, &x| acc.checked_mul(x))
        .ok_or_else(|| RtErr::Custom("integer product overflowed".into()))
}

#[native]
#[effects()]
/// The dot product of two lists of one length, `a ⋅ b`: the sum of the
/// products of matching items. Lists of different lengths are an error.
///
/// ```lina
/// let d = [1.0, 2.0] ⋅ [3.0, 4.0]; // 11.0
/// ```
fn dot_float(arr: &[f64], other: Vec<f64>) -> Result<f64, RtErr> {
    if arr.len() != other.len() {
        return Err(RtErr::Custom(format!(
            "`⋅` needs two lists of one length, found {} and {}",
            arr.len(),
            other.len()
        )));
    }
    Ok(crate::fsum(arr.iter().zip(&other).map(|(a, b)| a * b)))
}

#[native]
#[effects()]
/// The dot product of two int lists of one length, `a ⋅ b`.
fn dot_int(arr: &[i64], other: Vec<i64>) -> Result<i64, RtErr> {
    if arr.len() != other.len() {
        return Err(RtErr::Custom(format!(
            "`⋅` needs two lists of one length, found {} and {}",
            arr.len(),
            other.len()
        )));
    }
    arr.iter()
        .zip(&other)
        .try_fold(0i64, |acc, (a, b)| acc.checked_add(a.checked_mul(*b)?))
        .ok_or_else(|| RtErr::Custom("integer dot product overflowed".into()))
}

#[native]
#[effects()]
/// The product of every value in the array (`∏ xs`); `1.0` for an empty one.
fn product_float(arr: &[f64]) -> f64 {
    arr.iter().product()
}

#[native]
#[effects()]
/// `⨅ xs` on bools -- the meet: every value is `true` (`true` for an empty list).
fn inf_bool(arr: &[bool]) -> bool {
    arr.iter().all(|&b| b)
}

#[native]
#[effects()]
/// `⨅ xs` on ints -- the meet: the minimum, `null` for an empty list.
fn inf_int(arr: &[i64]) -> Option<i64> {
    arr.iter().min().copied()
}

#[native]
#[effects()]
/// `⨅ xs` on floats -- the meet: the minimum, `null` for an empty list.
fn inf_float(arr: &[f64]) -> Option<f64> {
    arr.iter().copied().reduce(f64::min)
}

#[native]
#[effects()]
/// `⨆ xs` on bools -- the join: some value is `true` (`false` for an empty list).
fn sup_bool(arr: &[bool]) -> bool {
    arr.iter().any(|&b| b)
}

#[native]
#[effects()]
/// `⨆ xs` on ints -- the join: the maximum, `null` for an empty list.
fn sup_int(arr: &[i64]) -> Option<i64> {
    arr.iter().max().copied()
}

#[native]
#[effects()]
/// `⨆ xs` on floats -- the join: the maximum, `null` for an empty list.
fn sup_float(arr: &[f64]) -> Option<f64> {
    arr.iter().copied().reduce(f64::max)
}

#[native]
#[effects()]
/// `∑ xss` on a list of lists -- each row's sum.
fn sum_int_rows(arr: Vec<Vec<i64>>) -> Result<Vec<i64>, RtErr> {
    arr.iter()
        .map(|r| {
            r.iter()
                .try_fold(0i64, |acc, &x| acc.checked_add(x))
                .ok_or(RtErr::IntegerOverflow)
        })
        .collect()
}

#[native]
#[effects()]
/// `∑ xss` on a list of float lists -- each row's sum.
fn sum_float_rows(arr: Vec<Vec<f64>>) -> Vec<f64> {
    arr.iter().map(|r| r.iter().sum()).collect()
}

#[native]
#[effects()]
/// `∏ xss` on a list of lists -- each row's product.
fn product_int_rows(arr: Vec<Vec<i64>>) -> Result<Vec<i64>, RtErr> {
    arr.iter()
        .map(|r| {
            r.iter()
                .try_fold(1i64, |acc, &x| acc.checked_mul(x))
                .ok_or_else(|| RtErr::Custom("integer product overflowed".into()))
        })
        .collect()
}

#[native]
#[effects()]
/// `∏ xss` on a list of float lists -- each row's product.
fn product_float_rows(arr: Vec<Vec<f64>>) -> Vec<f64> {
    arr.iter().map(|r| r.iter().product()).collect()
}

#[native]
#[effects()]
/// `⨅ xss` on bool rows -- each row's meet (all).
fn inf_bool_rows(arr: Vec<Vec<bool>>) -> Vec<bool> {
    arr.iter().map(|r| r.iter().all(|&b| b)).collect()
}

#[native]
#[effects()]
/// `⨅ xss` on int rows -- each row's minimum (`null` for an empty row).
fn inf_int_rows(arr: Vec<Vec<i64>>) -> Vec<Option<i64>> {
    arr.iter().map(|r| r.iter().min().copied()).collect()
}

#[native]
#[effects()]
/// `⨅ xss` on float rows -- each row's minimum (`null` for an empty row).
fn inf_float_rows(arr: Vec<Vec<f64>>) -> Vec<Option<f64>> {
    arr.iter().map(|r| r.iter().copied().reduce(f64::min)).collect()
}

#[native]
#[effects()]
/// `⨆ xss` on bool rows -- each row's join (any).
fn sup_bool_rows(arr: Vec<Vec<bool>>) -> Vec<bool> {
    arr.iter().map(|r| r.iter().any(|&b| b)).collect()
}

#[native]
#[effects()]
/// `⨆ xss` on int rows -- each row's maximum (`null` for an empty row).
fn sup_int_rows(arr: Vec<Vec<i64>>) -> Vec<Option<i64>> {
    arr.iter().map(|r| r.iter().max().copied()).collect()
}

#[native]
#[effects()]
/// `⨆ xss` on float rows -- each row's maximum (`null` for an empty row).
fn sup_float_rows(arr: Vec<Vec<f64>>) -> Vec<Option<f64>> {
    arr.iter().map(|r| r.iter().copied().reduce(f64::max)).collect()
}

/// Removes one slot and shifts the following elements left.
// r[impl lina.place.list-remove]
#[native]
#[effects()]
fn remove<'gc>(ctx: Ctx<'gc>, arr: anon::SeqOf<'gc, 0>, index: i64) -> Result<anon::T<'gc>, RtErr> {
    let index = usize::try_from(index).map_err(|_| RtErr::IndexOutOfBounds)?;
    arr.0.seq_remove(ctx, index).map(anon::Anon)
}

// `SeqOf` carries a shared handle, so the Rust signature cannot express
// receiver mutation with `&mut`. Keep the solver's iteration guard explicit.
vm::inventory::submit! {
    vm::api::NativeMutates { path: concat!(module_path!(), "::remove"), index: 0 }
}

/// Inserts `value` before slot `index` — `xs.insert(xs.len(), v)` is
/// `xs.push(v)` — shifting the following elements right.
// r[impl lina.place.list-insert]
#[native]
#[effects()]
fn insert<'gc>(
    ctx: Ctx<'gc>,
    arr: anon::SeqOf<'gc, 0>,
    index: i64,
    value: anon::T<'gc>,
) -> Result<(), RtErr> {
    let index = usize::try_from(index).map_err(|_| RtErr::IndexOutOfBounds)?;
    arr.0.seq_insert(ctx, index, value.0)
}

vm::inventory::submit! {
    vm::api::NativeMutates { path: concat!(module_path!(), "::insert"), index: 0 }
}

// r[impl lina.list.get]
#[native]
#[effects()]
fn get<'gc>(arr: anon::SeqOf<'gc, 0>, index: i64) -> Option<anon::T<'gc>> {
    usize::try_from(index).ok().and_then(|i| arr.0.seq_get(i)).map(anon::Anon)
}

#[native]
#[effects(rng)]
/// A copy of the list in a random order. The list itself is unchanged
/// (`shuffle` mixes it in place).
// r[impl lina.list.shuffled]
fn shuffled<'gc>(ctx: Ctx<'gc>, arr: Vec<anon::T<'gc>>) -> Result<Vec<anon::T<'gc>>, RtErr> {
    let mut out = arr;
    for i in (1..out.len()).rev() {
        let j = (super::rng::unit(ctx, "array.shuffled")? * (i as f64 + 1.0)) as usize;
        out.swap(i, j.min(i));
    }
    Ok(out)
}
