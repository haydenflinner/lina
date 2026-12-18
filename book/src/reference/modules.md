# Modules

A module is a named collection of items -- functions, constants, types -- that you can share across files. Modules are how a Lina project grows past a single script: they group related code and draw the [privacy](./privacy.md) boundary that `pub` controls.

## Declaring a module

A file becomes a module with a `module` declaration at the top. Name it explicitly, or use `@` to take the file's own name (so `colors.lina` becomes the `colors` module).

```lina
module colors;
// equivalently, in colors.lina:
module @;

const INTERNAL = 0; // private to this module
pub const RED = "#ff0000";
pub fn mix(a: str, b: str) -> str { /* ... */ }
```

Modules can nest by qualifying the path with `::`:

```lina
module graphics::colors;
```

```admonish note title="Module files don't run"
A file that declares a module is a *library*, not a *script* -- it can't have top-level expressions to execute. That keeps "code that runs" and "code that's organized for reuse" separate. See [Scripts](./scripts.md).
```

## Using a module

Bring a module into scope with `use`. By default this makes the module available under its name, and you reach its public items with `::` -- the same accessor structs use.

```lina
use colors;

let r = colors::RED;
let m = colors::mix(colors::RED, "#00ff00");

let i = colors::INTERNAL; // error: `INTERNAL` is private to its module
```

You can also pull items *directly* into the current file. Import one item, several at once with braces, or everything with `*`:

```lina
use colors::RED;          // just `RED`
use colors::{ RED, mix }; // several names
use colors::*;            // every public item

let r = RED;
let m = mix(RED, "#00ff00");
```

## Including a file next to a script

A script run with `lina run FILE` (or `lina check FILE`) can include another file that sits next to it. The quoted name is a path relative to the including file, without the `.lina` extension:

```lina
use "lib/json";        // reads lib/json.lina: its items join this file
use "lib/cli" as cli;  // reads lib/cli.lina as `module cli;`

let opts = cli::parse(["--verbose"]);
```

- A bare `use "…";` is a flat include: the file's items join yours, the same way a page includes a kit.
- `use "…" as name;` loads the file as a module named `name`. You reach its items as `name::item`, and items without `pub` stay [private](./privacy.md) to it.
- Each file loads once, however many files include it.
- An include cycle is an error that names every file on it.
- `use "./x";` (with an explicit `./` or `../`) must name a file. Any other name that matches no file is left to the host, so a page's `use "img";` keeps working.

On a page, `use "kit";` is still the flat include from the page store. The `as name` form works only in the command-line runner for now.
