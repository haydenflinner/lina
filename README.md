<div align="center">

<img src="book/src/brand/icon-color.svg" alt="Lina" width="140" />

# Lina

**A flexible, statically typed scripting language for Rust and Vannevar Memex.**

[![built with Rust](https://img.shields.io/badge/built_with-Rust-dea584?style=flat-square&logo=rust&logoColor=white)](https://www.rust-lang.org)
[![license](https://img.shields.io/badge/license-MIT_OR_Apache--2.0-8E9BFF?style=flat-square)](#license)
[![tests](https://img.shields.io/badge/tests-1%2C900%2B_passing-5BD6B0?style=flat-square)](https://github.com/haydenflinner/lina)

[**Vannevar Memex**](https://vannevar.tech) ·
[Tour](book/src/introduction/tour.md) ·
[Benchmarks](book/src/introduction/benchmarks.md) ·
[Reference](book/src/reference.md)

</div>

---

Lina is a statically typed scripting language. You embed it in a Rust program, and Vannevar Memex runs it in its pages. Lina keeps much of Rust's syntax and feel. It changes the rest to suit a scripting layer: you iterate fast, compiles are quick, and the runtime stays flexible. You keep the type safety that catches mistakes before the script runs.

Graydon Hoare's [Vectorized Interpreters: MRT for PL](https://venge.net/graydon/talks/VectorizedInterpretersTalk-2023-05-12.pdf) (Spring 2023) helped shape Lina and Memex. One instruction can select a whole column. Run `LINA_LAZY_STD=0 lina run examples/leaf_links.lina` to [try it](examples/leaf_links.lina). [Count links in a tree](book/src/introduction/vector-dispatch.md) to see which operations still dispatch once per row.

```rust
enum Shape {
    Circle(float),
    Rect(float, float),
}

fn area(shape: Shape) -> float {
    match shape {                          // exhaustive: a missing variant fails to compile
        Shape::Circle(r) => r * r * std::math::PI,
        Shape::Rect(w, h) => w * h,
    }
}

let shapes = [Shape::Circle(1.0), Shape::Rect(2.0, 3.0)];
let total = 0.0;
for s in shapes { total += area(s); }
print(f"area of {shapes.len()} shapes: {total}");
```

## What you get

| | |
| --- | --- |
| Flexible | Inference writes your types, and compiles stay fast. Error messages point toward the fix. Lina has garbage collection, so there is no borrow checker and there are no lifetimes. |
| Typed | Static types with inference, user-defined types, exhaustive [pattern matching](book/src/reference/control-flow/match.md), and `T?` options, so an unexpected `null` cannot reach you. |
| Extendable | The `#[lina]` macro shares Rust types and functions with scripts. The checker types them like any other Lina code. |
| Robust | Lina treats every panic as a bug. It has over 1,900 tests, and [cargo mutants](https://mutants.rs) tests the tests. [miette](https://github.com/zkat/miette) renders the diagnostics. |

The [tour](book/src/introduction/tour.md) covers the whole language in one quick pass.

## Quick start

At the command line, `lina` works like cargo, with `check`, `build` and `run`:

```sh
cargo install --path crates/cli

lina check my_script.lina   # parse + type-check
lina run my_script.lina     # execute
lina run my_project        # runs the project's main.lina
lina my_project            # running with no subcommand defaults to `run`
```

In a Rust project, add the `lina` crate. Two lines compile and run a script:

```rust
const SOURCE: &str = include_str!("my_script.lina");

let mut vm = lina::compile_source(SOURCE).unwrap();
let _ = vm.run();
```

One attribute shares a Rust type with your scripts:

```rust
#[lina]
struct User(String);

#[lina]
impl User {
    fn greet(self) { println!("Hello, {}!", self.0); }
}
```

```lina
let user = User("lina");
user.greet(); // -> Hello, lina!
```

The embedding guide is [Extension with Rust](book/src/extension-with-rust.md).

## Performance

Lina compiles `.lina` source to bytecode for a register-based VM. The heap uses [gc-arena](https://github.com/kyren/gc-arena), which keeps it lifetime-safe. In most tests Lina is faster than the other pure Rust languages, and it comes close to Luau, a mature C++ runtime. The [benchmarks](book/src/introduction/benchmarks.md) page gives the method and the numbers.

The compiler is fast too. The whole pipeline (parse, type-check, lower, emit bytecode) runs at about 500,000 lines per second. For a script, you will not notice a compile step.

## Language features

Each row names the source that implements it. Paths are under `crates/`. [`docs/features.md`](docs/features.md) has a longer log of additions, newest first.

### Syntax and semantics

| Feature | What it does |
| --- | --- |
| Units of measure | Quantity literals such as `25kW`, `0.14usd/kWh` and `90deg`, with dimensional analysis at compile time. Unit names work as types: `fn cost(e: kWh) -> usd`, `Interval<kW>`. `pct`, `bp`, `prob` and `logit` are dimensionless scales that state intent. (`shared/src/units.rs`, `solve/src/dims.rs`) |
| Axes and directions | In `50.0px↑`, `x↓` and `5usd@in`, a direction after the value sets a sign convention on its axis. Types can carry one too: `px↕`, `wpx↑`, `usd@flow`. `axis flow (out, in);` declares an axis. `+ - < ==` need matching axes, and `* /` xor them. (`shared/src/units.rs` `AXIS0`, `solve/src/dims.rs`) |
| `±` intervals | `x ± d` and `x ± d%` desugar to `Interval::within` and `Interval::pm`. (`parse/src/parser.rs`, `library/src/std_lib/interval.rs`) |
| `%` and `mod` | Spacing tells them apart. A glued `50%` is a postfix percent (`0.5`). A spaced `a % b` is modulo, the same as `a mod b`, and `x %= 2` means `x = x % 2`. Use `int / int` for a float. The compiler rejects `index / index`. Use `a ÷ b` for the quotient and `quot_rem(a, b)` for the pair `(quotient, remainder)`. |
| Pipelines | A method chain (`x.f(a)`) is the one way to write a pipeline. Lina has no `\|>` operator. |
| `xor` and names | xor is `⊕`, `⊻` or `xor`. `^` and `-` can be part of a name, so `x^2` and `foo-bar` are single identifiers. (`parse/src/lex/lexer.rs`) |
| Math spellings | `≠ ≤ ≥ ¬ ∧ ∨ ∈ ∉`, the prefix reductions `∑ ∏ ⨅ ⨆`, and `a ⋅ b`. A list against a scalar is a mask, and `xs[idxs]` gathers. (`parse/src/parser.rs` `unary`, `library/src/methods/array.rs`) |
| `table {}` and `query {}` | Literal dataframes, and PRQL-style query blocks with `$expr` splices. The checker tracks the type of each column. (`parse/src/parser.rs`, `solve/src/traits/query.rs`, `solve/src/frames.rs`) |
| `use` | `use "page-name";` is an include that the host resolves (`Use::Host`). `name@<64-hex>` pins one version, and `name@latest` follows the newest. `granting {…}` limits the effects of the include. (`parse/src/item/item_kinds/use.rs`) |
| `name_(…)` patterns | `FIELD_(X, Y)` binds `FIELD_X` and `FIELD_Y` in every pattern position. (`parse/src/parser.rs`) |
| `const` patterns | `const` takes irrefutable patterns: `const (A, B) = (1, 2)`. (`parse/src/item/item_kinds/const.rs`) |
| Generics | `fn map<T, U>(…)`, `struct Pair<A, B>`, and generic enums and impls. (`shared/src/ty.rs` `Ty::Param`) |
| `expr?` | Works on a `T?` and on a `T!`. It gives the value, or it returns early from the function with the `null` or the raised error. (`parse/src/expr/expr_kinds/propagate.rs`) |
| Tests | `@test`, `tests` and `check` items are part of the syntax. (`parse/src/item/item_kinds/tests.rs`) |
| Globals | A top-level `let` is a global. Any `fn` can read and write it through the entry frame (`LoadEntry`, `StoreEntry`). |
| Docstrings | The lexer keeps a `"""…"""` string in statement position for tools. (`parse/src/lex/lexer.rs`) |
| Macros | Write `macro twice($e:expr) { $e * 2 }`, then call `twice!(21)`. Patterns follow `macro_rules!`, with `$( … ),*` repeats. The parser expands macros before the type check, and template locals are hygienic. (`parse/src/parser/macros.rs`) |
| Invertible functions | `iso`, `lens`, `un`, `under` and `at`. `un` and `under` work as in Uiua. Codegen lowers `under` and `at`. (`library/src/std_lib/iso.rs`, `api/src/lib.rs` `Intrinsic`) |

### Host integration and embedding

| Feature | What it does |
| --- | --- |
| Native metadata | `#[native]` and `#[lina]` submit `NativeMeta` through `inventory`: the doc, `param_names` and `param_dims` on `ApiFunction` and `ApiMethod`. (`api/src/records.rs`, `macros/src/lib.rs`) |
| Units at the boundary | The `#[lina_dim("s")]` field attribute and the `Px`, `Secs` and `Hz` wrapper types put dimensions on native signatures. (`macros/src/derive.rs`, `vm/src/units.rs`) |
| Cooperative frames | A native can pause the VM with `yield_frame`. The host steps the VM with `Vm::debug_step` and limits its work with `set_op_budget`. (`vm/src/vm.rs`) |
| Snapshots | `Vm::snapshot` and `Vm::restore` copy the whole paused heap to host memory. (`vm/src/snapshot.rs`) |
| Hot reload | `Vm::rebind` carries a snapshot into an edited program and matches state by name. (`vm/src/rebind.rs`) |
| Host calls into scripts | `call_fn` and `call_method_on_first_instance[_inspect]` call script functions and methods from the host. (`vm/src/vm.rs`) |
| Inspection | `Inspect` gives the host views of values. `Inspect::Table` flattens a DataFrame. (`vm/src/val.rs`) |
| Output | `print` and `warn` go through the `Out`, `Prints` and `DebugInfo` fixtures to host sinks, not to stdout. (`library/src/prelude.rs`, `vm/src/fixtures.rs`) |
| Test runner | `Vm::run_tests` runs the `@test` and `check` items for the host. (`vm/src/vm.rs`) |
| Editor maps | `Resolutions::node_dims` and `want_dims` tell an editor the computed and the expected dimension of each expression. (`solve/src/resolutions.rs`) |
| Data values | `DataFrame` and `PlExpr` are first-class `Val`s behind the `dataframe` feature. (`vm/`, `library/src/std_lib/dataframe.rs`) |

### Library and checks

| Feature | What it does |
| --- | --- |
| Content-addressed code | The `hash` crate hashes code in the style of Unison: scoped alpha-renamed hashing, SCC groups, a loader that links by hash, and `use "…"` edges across pages. (`hash/`) |
| Standard library | Modules include `std::polars` (dataframes), `std::darkly`, `std::debug`, `std::tensor`, `std::ecs`, `std::http`, `std::sqlite`, `std::json`, `std::regex`, `std::fs` and `std::process`, plus intervals, invertible functions, and parquet and xlsx I/O. (`library/src/std_lib/`) Parts of the library are written in Lina. (`library/src/*.lina`) |
| Dependencies | `polars` comes from a git fork (`haydenflinner/polars`, rev `d4c600d`). The `dataframe`, `darkly`, `xlsx`, `parquet`, `tensor`, `http`, `sqlite` and `archive` features are on by default. (`library/Cargo.toml`) |
| Compile-time literals | The checker validates literal arguments. `5kg.to("parsecs")` and a bad regex in `str.find` fail the check. (`solve/src/errors.rs` `BadLiteralArg`) |
| RNG | One seeded `Rng` stream feeds every random native. (`library/src/methods/rng.rs`) |
| Diagnostics | A dimension error names the unit you wrote: `2px + 5ft` reports `length (ft)`, not `length (m)`. (`shared/src/units.rs` `describe_unit`) |

## Examples

The runnable projects are in [`examples/`](examples):

- [`extension`](examples/extension) shares Rust structs, enums, methods and fallible functions with a script through `#[lina]`.
- [`game-loop`](examples/game-loop) drives a script from a host game loop. It uses fixtures and `FreezeCell` to give Lina a safe `&mut` to host state.
- [`bevy`](examples/bevy) is a breakout game on the `bevy` feature. It runs `.lina` scripts as hot-reloaded Bevy assets, with typed access to reflected components, resources and messages. Run it with `cargo run --manifest-path examples/bevy/Cargo.toml`. The [Bevy guide](book/src/extension/bevy.md) has the details.

## Editor support

The `lina-lsp` language server gives any LSP editor diagnostics, hover, go to definition, references, rename, outlines and inlay hints. For now it knows only the standard library. It does not yet work for scripts that use types or functions from a Rust host. The [language server](book/src/introduction/lsp.md) page covers setup and limits.

[`tools/vscode`](tools/vscode) holds a VS Code extension. It gives `.lina` files syntax highlighting, snippets and language configuration, and it starts the language server when `lina-lsp` is installed. Build it with `vsce package` and install the `.vsix`. Its TextMate grammar comes from [`tools/highlighter`](tools/highlighter), which is written in Lina. The same grammar colors the docs.

## How it's built

One pipeline turns source into a running program. Each stage is a crate in [`crates/`](crates):

```
.lina -> parse -> solve (type check) -> compile (lower + bytecode) -> vm (register VM)
```

- `shared` holds the types that all stages use.
- `api` and `macros` implement the `#[lina]` embedding surface.
- `library` is the standard library, and `cli` builds the `lina` binary.
- `lina` is the crate that Rust hosts depend on.
- `lsp` is the language server, and `bevy` is the Bevy plugin.
- `hash` gives each item a content address.
- `jit` is a Cranelift JIT tier for the bytecode. `bcgen` specializes the interpreter for each bytecode body.
- `wasmgen` emits wasm for the chunks it supports. `plgen` emits pliron LLVM-dialect IR, and `natrt` and `plwasm` are its native and wasm runtimes.
- `rsgen` emits a Rust crate with no dependencies from the protocol subset of Lina.
- `cpp` parses a subset of C++ with tree-sitter and emits Lina source.

## Status

Lina is early in development. It compiles, type-checks and runs end to end, but nothing is stable yet. Expect sharp edges and expect things to move. You are welcome to [contribute](./CONTRIBUTING.md).

## Name and origin

Lina is named for [Caroline Lucretia "Lina" Herschel](https://en.wikipedia.org/wiki/Caroline_Herschel) (1750-1848). She was an astronomer and the sister of William Herschel, who discovered Saturn's moon Mimas.

Lina started as a fork of [Mimas](https://github.com/imlazyeye/mimas) ([mim.as](https://mim.as)) by Gabe Weiner. Mimas gave Lina its Rust-shaped core, its type checker and its VM. Lina is now a separate language, developed at [haydenflinner/lina](https://github.com/haydenflinner/lina). It still takes upstream fixes when they apply.

## License

Dual licensed under your choice of [MIT](LICENSE-MIT) or [Apache 2.0](LICENSE-APACHE).

Lina builds on [gc-arena](https://github.com/kyren/gc-arena), [miette](https://github.com/zkat/miette) and [chompy](https://github.com/imlazyeye/chompy). The `gc-arena` singleton and freeze patterns are adapted from [fabricator](https://github.com/kyren/fabricator).
