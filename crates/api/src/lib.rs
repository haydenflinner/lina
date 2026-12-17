mod library;
mod records;
mod registry;

pub use library::*;
pub use records::*;
pub use registry::*;

shared::id!(pub NativeId);

#[derive(Debug, Copy, Clone, PartialEq)]
pub enum Intrinsic {
    Len,
    In,
    Push,
    ToFloat,
    Sqrt,
    File,
    /// `Path::here()` — canonical directory of the executing source file,
    /// falling back at runtime to `Path::cwd()` when evaluated interactively
    /// or from an in-memory source with no backing file.
    Here,
    /// `json::decode(raw)` -- the compiler appends the call site's expected type as a shape
    /// descriptor (`std_lib/json.rs`), so the native can build that struct, enum or list.
    JsonDecode,
    /// CLI natives take a compiler-built descriptor after their public arguments.
    CliParse(usize),
    CliArgs,
    CliDescribe,
    /// Also used by generated system adapters to encode their return value.
    JsonEncode,
    /// `xs.map(f)` -- lowers to a generated loop that calls `f` per element and
    /// collects the results. The `#[native]` body is unreachable; the signature
    /// (`[T] -> ((T) -> U) -> [U]`) is what the checker checks calls against.
    Map,
    /// `xs.filter(f)` -- like [`Intrinsic::Map`], but pushes the element only when
    /// `f(elem)` returns `true`. Signature: `[T] -> ((T) -> bool) -> [T]`.
    Filter,
    /// `xs.fold(init, f)` -- threads an accumulator through `f(acc, elem)` per
    /// element. Signature: `[T] -> (U, (U, T) -> U) -> U`.
    Fold,
    /// `xs.find(f)` -- first element where `f(elem)` returns `true`, else `null`.
    /// Signature: `[T] -> ((T) -> bool) -> T?`.
    Find,
    /// `xs.any(f)` -- `true` as soon as one `f(elem)` returns `true`. Signature:
    /// `[T] -> ((T) -> bool) -> bool`.
    Any,
    /// `xs.all(f)` -- `false` as soon as one `f(elem)` returns `false`. Signature:
    /// `[T] -> ((T) -> bool) -> bool`.
    All,
    /// `xs.flat_map(f)` -- like [`Intrinsic::Map`], but `f` returns `[U]` and each
    /// element of it lands in `out`. Signature: `[T] -> ((T) -> [U]) -> [U]`.
    FlatMap,
    /// `xs.mapi(f)` -- like [`Intrinsic::Map`], but `f` also gets the index.
    /// Signature: `[T] -> ((int, T) -> U) -> [U]`.
    MapI,
    /// `xs.foldi(init, f)` -- like [`Intrinsic::Fold`], but `f` also gets the
    /// index. Signature: `[T] -> (U, (int, U, T) -> U) -> U`.
    FoldI,
    /// `under(iso, f, x)` / `under(iso, f)` — apply `iso`'s forward transform to `x`,
    /// run `f` on the result, then map back through `iso`'s inverse/update (Uiua's
    /// `⍜`). The `#[native]` body is unreachable; the lowering emits the field loads
    /// and closure calls itself (a native can't re-enter the VM), and synthesizes a
    /// closure for the curried two-arg form.
    Under,
    /// `at(i)` — the index lens: an `Iso` whose `do` splits out `src[i]` (with `src`
    /// as context) and whose `undo` returns a copy of the source with `i` replaced.
    /// Lowers to synthesized closures wrapped in an `Iso` instance; the `#[native]`
    /// body is unreachable.
    At,
    /// `sim::seeds(n, prop)` — property-check helper: calls `prop(i)` for each
    /// `i` in `0..n` and returns `true` when every call does. The first `false`
    /// raises `"sim seed i failed"` so a `check` line reports the failing
    /// seed. Lowers to a generated loop; the `#[native]` body is unreachable
    /// because a native can't call back into the VM.
    SimSeeds,
}
