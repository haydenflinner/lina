# Results & Error Handling

mimas has two tiers of failure: an unrecoverable **panic** that tears down the VM, and a recoverable **result** that a caller can inspect and handle.

## Panicking

The blunt instrument is `panic`. It immediately halts the VM with a message -- use it for "this should never happen" situations.

```lina
panic("unreachable state");
```

`todo` is `panic`'s cousin for unfinished code; it halts the same way and even lets you omit the message.

```lina
fn not_done_yet() -> int {
    todo("implement me")
}
```

Since both diverge, they have the [never type](./special-types.md) and slot into any expression -- handy as a placeholder branch.

## Results

For failure a caller can actually deal with, a function returns a **result**, written by suffixing its return type with `!`. Inside such a function, `raise` produces an error.

```lina
fn parse_port(text: str) -> int! { // the `!` lets this function `raise`
    let n = text.to_int();
    if n == null {
        raise "port must be a number";
    }
    n!
}
```

A few rules govern results:

- `raise` is only legal inside a function whose return type is a result (`T!`). The value you raise must be a `str` -- the only error type in `0.1.0`.
- A function returning `T!` can hand back a bare `T`; it's automatically wrapped as the success case. (That's why `n!` above -- an `int` -- is a valid `int!` return.)
- `raise` itself has the [never type](./special-types.md), so it composes inside `if` and `match` arms without disturbing their result type.

```admonish todo title="`str` errors today, typed errors later"
In `0.1.0`, the error carried by a result is always a `str`. The plan is to move to an `Error` [pact](./pacts.md) you can implement for your own types, so failures can carry structured data. For now, a descriptive message is the tool.
```

## Handling a result

A result has to be dealt with before you can use the value inside it. There are two ways.

### Unwrap with `!`

The postfix `!` -- the same operator that unwraps an [option](./options.md#unwrapping) -- pulls the success value out of a result. If the result turned out to be a raised error, that becomes a runtime error and execution stops.

```lina
let port: int = parse_port("8080")!; // 8080 -- or a hard stop if it had raised
```

```admonish warning title="`!` does not propagate -- it unwraps or dies"
Coming from Rust, the `!` here is *not* the `?` operator. It doesn't bubble an error up to your caller; it asserts success and faults the VM if it's wrong. To pass the failure up, use `?`. To handle it and keep running, use `absolve`.
```

### Pass it up with `?`

Inside a function that itself returns a result, the postfix `?` unwraps a success and returns any error to the caller unchanged. It is the same operator that passes a `null` up out of an [option](./options.md) function.

```lina
fn sum_ports(a: str, b: str) -> int! {
    parse_port(a)? + parse_port(b)?  // the first error returns at once
}

sum_ports("80", "x") absolve |err| { print(err); -1 } // prints "port must be a number"
```

`?` is legal only where the enclosing function returns `T!`, so an error can never leak into code that does not expect one.

### Recover with `absolve`

`absolve` consumes a result and guarantees a plain value. You give it a closure that receives the error string; if the result raised, your closure runs and its value is used instead.

```lina
let port: int = parse_port(input) absolve |err| {
    print(f"bad config: {err}");
    8080 // fall back to a default
};
```

The closure's return type must match the result's inner type -- `absolve` on an `int!` has to produce an `int` -- so the overall expression is a guaranteed, non-failing value.

## When failure is data: `process::output`

Some calls fail in a way you want to read, not catch. `process::run` raises when a program exits non-zero. `process::output` does not: it returns an `Output { code, stdout, stderr }` and raises only when the program cannot start.

```lina
use std::process;

let out = process::output("git", ["status", "--porcelain"])!; // `!`: git must exist
if out.code != 0 {
    print(f"git failed ({out.code}): {out.stderr}");
}
```

`code` is `-1` when a signal stopped the program. Invalid UTF-8 in either stream is replaced, never raised.

## Regex literals: no result to handle

`Regex::new(text)` returns a result, because the pattern arrives at run time. A pattern you write in the source does not need one: `re"…"` checks the pattern when the file compiles, so a bad pattern is a compile error and every method is infallible.

```lina
let ver = re"^v(\d+)\.(\d+)$";
ver.is_match("v1.2");          // true
ver.captures("v12.3");         // ["v12.3", "12", "3"] -- [] when there is no match
re"\d+".find("ab");            // null
re"\s*,\s*".split("a , b,c"); // ["a", "b", "c"]
```

Use `re"…"` whenever the pattern is fixed; keep `Regex::new(…)` with `!` or `absolve` for patterns built at run time.
