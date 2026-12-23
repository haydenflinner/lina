<div align="center">

<img src="book/src/brand/icon-color.svg" alt="Lina" width="140" />

# Lina

**A statically typed scripting language with Rust-like syntax.**

[Tour](book/src/introduction/tour.md) ·
[Reference](book/src/reference.md) ·
[Specification](spec/README.md) ·
[Embedding](book/src/extension-with-rust.md) ·
[Vannevar Memex](https://vannevar.tech)

</div>

---

Lina is a scripting language. It has Rust-like syntax, type inference and a garbage collector. The type checker runs before the program, so a type error stops a script before its first line runs. You run Lina from the `lina` command, you embed it in a Rust program, or you write it in the pages of [Vannevar Memex](https://vannevar.tech).

Graydon Hoare's [Vectorized Interpreters: MRT for PL](https://venge.net/graydon/talks/VectorizedInterpretersTalk-2023-05-12.pdf) (Spring 2023) helped shape Lina and Memex. One instruction can select a whole column. Run `lina run examples/leaf_links.lina` to [try it](examples/leaf_links.lina). [Count links in a tree](book/src/introduction/vector-dispatch.md) to see which operations still dispatch once per row.

## A first program

Save this as `shapes.lina`:

```lina
enum Shape {
    Circle(float),
    Rect(float, float),
}

fn area(shape: Shape) -> float {
    match shape {
        Shape::Circle(r) => r * r * std::math::PI,
        Shape::Rect(w, h) => w * h,
    }
}

let shapes = [Shape::Circle(1.0), Shape::Rect(2.0, 3.0)];
let total = 0.0;
for s in shapes {
    total += area(s);
}
print(f"area of {shapes.len()} shapes: {total}");

check area(Shape::Rect(2.0, 3.0)) == 6.0
check area(Shape::Circle(1.0)) ≈ std::math::PI
```

Run it:

```sh
lina run shapes.lina
```

```text
area of 2 shapes: 9.141592653589793
```

A `match` must cover every variant. A `check` line is a test: `lina run` runs the checks after the program, names each one that fails and exits with a nonzero status.

## Install the toolchain

Build the `lina` command from this repository. It needs Rust 1.95 or later:

```sh
cargo install --path crates/cli
```

The default build includes the dataframe, tensor, HTTP, SQLite, xlsx, parquet and archive modules of the standard library. The dataframe module uses a fork of [polars](https://github.com/haydenflinner/polars) that Cargo gets from git. For the interpreter and the core library alone, add `--no-default-features`.

| Command | What it does |
| --- | --- |
| `lina check FILE` | Parse and type-check. It runs nothing. |
| `lina run FILE` | Run a script, or a folder that holds a `main.lina`. Then run its checks. |
| `lina run FILE -- ARGS` | Pass arguments to the script. |
| `lina -e 'print(2 + 3)'` | Run one line of source. |
| `lina run -` | Run the source on standard input. |
| `lina test FILE` | Run a script and its checks. `--mutate` puts one small bug at a time in the script and reports the bugs that no check finds. |
| `lina fmt FILE` | Rewrite a file in the standard format. |
| `lina repl` | Start an interactive session. |

Every command takes `--json`. `lina check --json` gives the diagnostics as data. `lina run --json` gives one JSON line for each `print`, each check and the final result.

## The language in four steps

Each block here is a complete program. `lina run tools/readme_check.lina` runs each one and its checks.

**Types come from inference, and the checker holds you to them.** A binding keeps its type. `/` always gives a `float`, and `÷` divides whole numbers.

```lina
let count = 7;
let half = count / 2;
let whole = count ÷ 2;

fn mean(xs: [float]) -> float {
    xs.sum() / xs.len()
}

check half == 3.5
check whole == 3
check mean([1.0, 2.0, 6.0]) == 3.0
check [1, 2, 3, 4].filter(|n| n mod 2 == 0).map(|n| n * n) == [4, 16]
```

**A missing value and a failure are types.** `T?` can be `null`, and `??` gives a default. A function that returns `T!` can `raise`. At the call, `!` stops the program on a failure, `?` passes the failure to the caller, and `catch` handles it.

```lina
fn parse_port(text: str) -> int! {
    let n = text.to_int() ?? raise f"`{text}` is not a number";
    if n < 1 || n > 65535 {
        raise f"{n} is not a port";
    }
    n
}

let port = parse_port("8080")!;
let fallback = parse_port("eighty") catch 80;
let maybe: int? = null;

check port == 8080
check fallback == 80
check (parse_port("70000") catch |_err| -1) == -1
check (maybe ?? 0) == 0
```

**Numbers can carry units.** The checker does the dimensional analysis. A sum of a length and a time does not compile.

```lina
fn cost(energy: kWh, price: usd/kWh) -> usd {
    energy * price
}

let bill = cost(25kW * 2h, 0.14usd/kWh);

check bill ≈ 7usd
```

**Structs, methods and closures work as in Rust, without lifetimes.** A struct value is shared, not copied, when you assign it.

```lina
struct Account {
    owner: str,
    balance: int,
}

impl Account {
    fn deposit(self, amount: int) {
        self.balance += amount;
    }
}

let account = Account { owner = "Ada", balance = 10 };
account.deposit(5);
let same = account;
same.deposit(1);
let richest = [account, Account { owner = "Lin", balance = 3 }].max_by(|a| a.balance)!;

check account.balance == 16
check richest.owner == "Ada"
```

The [tour](book/src/introduction/tour.md) covers the language in one pass. The [reference](book/src/reference.md) has a page for each part.

## Embed Lina in a Rust program

Add the `lina` crate to a Rust program as a path or a git dependency. The `#[lina]` attribute shares a Rust function, type, method or constant with scripts. The checker types each one like other Lina code, so a script that calls your API with a wrong type does not compile. `#[lina(game)]` puts an item in the module `game`.

These lines are from [`examples/extension`](examples/extension/src/main.rs). The last two calls compile a script and run it. `tools/readme_check.lina` compares this block and the next one with the files of the example. It does not build the example.

<!-- excerpt: examples/extension/src/main.rs -->
```rust
use lina::{lina, vm::conversion::Raisable};

#[lina]
fn greet(name: String) -> String {
    format!("hello, {name}!")
}

#[lina]
struct Player {
    name: String,
    health: i64,
}

#[lina]
impl Player {
    fn damage(&mut self, amount: i64) {
        self.health -= amount;
    }
}

#[lina(game)]
const MAX_HEALTH: i64 = 100;

fn main() {
    let mut vm = lina::compile_source(include_str!("../scripts/extension.lina")).unwrap();
    vm.run().unwrap();
}
```

The script uses the Rust items like its own:

<!-- excerpt: examples/extension/scripts/extension.lina -->
```lina
let player = Player { name = "Ferris", health = game::MAX_HEALTH };
print(greet(player.name));
print(player.health);

player.damage(30);
print(player.health);
```

[Extension with Rust](book/src/extension-with-rust.md) is the embedding guide. [`examples/`](examples) holds three Cargo projects:

- [`extension`](examples/extension) shares Rust structs, enums, methods and fallible functions with a script.
- [`game-loop`](examples/game-loop) drives a script from a host loop and gives it safe access to host state.
- [`bevy`](examples/bevy) is a breakout game that runs `.lina` scripts as hot-reloaded Bevy assets. See the [Bevy guide](book/src/extension/bevy.md).

The Rust API is not stable. It can change between revisions.

## What ships and what is experimental

The `lina` command is the supported way to run Lina. It contains these crates and no other code generator:

| Part | Crates | State |
| --- | --- | --- |
| Parser and formatter | `parse` | Ships in `lina`. |
| Type checker, units and effects | `solve` | Ships in `lina`. |
| Bytecode compiler and register VM | `compile`, `vm` | Ships in `lina`. Every program runs here. |
| Standard library | `library` | Ships in `lina`. The data and network modules are Cargo features, on by default. |
| Checks, `@test` and mutation testing | `vm`, `cli` | Ships in `lina`. |
| Content hashes of functions | `hash` | Ships in `lina` (`lina hash`, `lina link`). |
| C++ to Lina transpiler | `cpp` | Ships in `lina` (`lina cpp`). It reads a subset of C++, and it exits with status 1 when a file has a construct outside that subset. |

These crates are in the repository but not in the `lina` command. A host or a test links them. Treat each as experimental:

| Part | Crate | State |
| --- | --- | --- |
| Cranelift JIT tier | `jit` | Compiles bytecode bodies to native code. An operation it does not specialize runs in the interpreter. |
| Interpreter specializer | `bcgen` | Emits one specialized body for each bytecode body, with the same fallback. |
| WebAssembly emitter | `wasmgen` | Emits wasm for the bodies it supports and skips the rest. |
| pliron backend | `plgen`, `natrt`, `plwasm` | Emits pliron LLVM-dialect IR, with a native and a wasm runtime. |
| Rust emitter | `rsgen` | Emits a Rust crate from the protocol subset of Lina. |
| Language server | `lsp` | Diagnostics, hover, definitions, rename and outlines for scripts that use only the standard library. See [its page](book/src/introduction/lsp.md). |
| Bevy plugin | `bevy` | Outside the default workspace build. |

The TypeScript backend is not here. It is `tsgen` in the Vannevar Memex repository.

One program gives the same result on every backend only where a test shows it. Work to show that for typed effects is not merged in this revision. So far one fixture of raises through closures and pact calls gives the same output on the VM, the JIT, `bcgen`, wasm and TypeScript. These parts are open: the JIT and `bcgen` hand a pact call to the interpreter, wasm does not carry a struct or a list in a raise, wasm prints a fractional float differently, and TypeScript in a browser is not yet tested for `absolve` and `!`.

## The specification

[`spec/language.memex`](spec/language.memex) holds the rules of the language. Each rule has a permanent ID such as `lina.int.checked`. The code that implements a rule has a `// r[impl ID]` comment and its test has a `// r[verify ID]` comment. [`spec/README.md`](spec/README.md) explains the format.

Two tools check the rules, and both need only the `lina` command:

```sh
lina run spec/check.lina              # rules, links and r[...] comments agree
lina run spec/check.lina -- rule lina.int.checked
lina run spec/conformance/run.lina    # programs that an implementation must run the same way
```

A [conformance file](spec/conformance) states a rule as `check` lines, and adds a control: a program that an implementation without the rule would accept. The control must fail. The suite is a start: it covers numbers, strings, bindings, checks and `catch`.

## Editor support

[`tools/vscode`](tools/vscode) holds a VS Code extension with syntax highlighting, snippets and language configuration. It starts the language server with the command `lina-lsp`. [`tools/highlighter`](tools/highlighter) holds the TextMate grammar, [`lina.tmLanguage.json`](tools/highlighter/lina.tmLanguage.json), and the highlighter for the book, which is written in Lina.

## How it's built

One pipeline turns source into a running program. Each stage is a crate in [`crates/`](crates):

1. `parse` reads `.lina` source.
2. `solve` checks the types, the units and the effects.
3. `compile` lowers the program and emits bytecode.
4. `vm` runs the bytecode on a register VM. The heap is a [gc-arena](https://github.com/kyren/gc-arena) collector.

- `shared` holds the types that all stages use.
- `api` and `macros` implement the `#[lina]` embedding surface.
- `library` is the standard library, and `cli` builds the `lina` command.
- `lina` is the crate that Rust hosts depend on.

[`docs/features.md`](docs/features.md) logs the additions to the language, newest first. The [benchmarks](book/src/introduction/benchmarks.md) page gives the method and the numbers for speed.

## Status

Lina is early in development. The language and the Rust API change without notice, and no part is stable. [CONTRIBUTING.md](CONTRIBUTING.md) says how to send a change.

## Name and origin

Lina is named for [Caroline Lucretia "Lina" Herschel](https://en.wikipedia.org/wiki/Caroline_Herschel) (1750-1848), an astronomer. Her brother William Herschel discovered Saturn's moon Mimas.

Lina is a fork of [Mimas](https://github.com/imlazyeye/mimas) by Gabe Weiner. The Rust-shaped core, the type checker and the VM come from Mimas. Lina is developed apart from it at [haydenflinner/lina](https://github.com/haydenflinner/lina). Some error messages and crate docs still say `mimas`.

## License

You can use Lina under the [MIT license](LICENSE-MIT) or the [Apache License 2.0](LICENSE-APACHE). The license files carry the copyright of Gabe Weiner, the author of Mimas.

Lina builds on [gc-arena](https://github.com/kyren/gc-arena) for the heap, [miette](https://github.com/zkat/miette) for diagnostics and [chompy](https://github.com/imlazyeye/chompy) for parser utilities. The singleton and freeze patterns in `crates/vm` are adapted from [fabricator](https://github.com/kyren/fabricator).
