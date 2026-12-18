# Getting started

Lina can be used directly at the CLI or from within your rust project.

## CLI Utility

To use Lina independently you can install its CLI utility.

```sh
cargo install --path crates/cli
```

Mirroring cargo, you can use a `check`, `build`, and `run` command.

```admonish note
Lina doesn't "build" to any compiled files, it just runs off of scripts. The build command mostly exists for internal use to invoke the compiler!
```

```sh
lina check my_script.lina # runs a script through the parsers/type checker
lina check my_project    # you can also check a directory recursively for all .lina files

lina run my_script.lina   # executes a script
lina run my_project      # searches for the `main.lina` file and executes it

lina my_script.lina       # you can also drop the "run" and just type "lina"
```

## Rust Projects

To embed into your Rust project, add `lina` as a dependency to your Cargo.toml.

```toml
[dependencies]
lina = { git = "https://github.com/haydenflinner/lina" }
```

Compiling and execution is simple. A full guide can be found [here](../extension-with-rust.md)!

```rs
const SOURCE: &str = include_str!("my_script.lina");

let mut vm = lina::compile_source(SOURCE).unwrap();
let _ = vm.run();
```