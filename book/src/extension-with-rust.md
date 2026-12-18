# Extension with Rust

Lina is designed to live inside a Rust program, and the boundary between the two is meant to be easy to cross: Rust can provide its types, functions, and systems, Lina takes it from there. This chapter covers that boundary -- how to expose your Rust code to Lina, what happens to values as they cross, and how to handle the things that can go wrong.

The short version is that a single attribute is usually all it takes:

```rust
// rust
#[lina]
fn roll(sides: i64) -> i64 {
    /* ... */
}
```

```lina
// Lina
print(roll(20));
```

Nothing about this is dynamic: the signature you write in Rust becomes the signature the Lina compiler enforces at every call site, so a script that misuses your API fails to compile rather than failing at runtime.

```admonish warning title="The language server doesn't see your API yet"
The [language server](./introduction/lsp.md) only knows the standard library, so in your editor, scripts that use anything you register from Rust will show errors that aren't real. The compiler inside your host still checks them correctly.
```

| Page | Covers |
| :-- | :-- |
| [Basics](./extension/basics.md) | The `lina` macro: functions, constants, types, and modules |
| [Working With Types](./extension/working-with-types.md) | How Rust types map to Lina types, and what each costs |
| [Runtime Errors](./extension/runtime-errors.md) | The ways a native function can fail, recoverably or not |
| [Fixtures & Context](./extension/fixtures-and-context.md) | How to communicate data from the host into the native functions you provide |
| [Freeze](./extension/freeze.md) | Taking Fixtures a step further and enabling mutable access to the host.
| [Advanced Usage](./extension/advanced-usage.md) | Registering by hand for the cases the macro can't infer |
