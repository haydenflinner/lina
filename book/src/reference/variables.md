# Variables

Names are letters, digits and `_` in any script — and the arrow, shape,
miscellaneous-symbol, dingbat and emoji blocks too, so `let 🌙 = 1` and
`opp Sky { ☀, ☾ }` are legal. The operator symbols (`±`, `⊕`, `⊻`) are
not name characters.

Plain enum variants and an opp's ends may carry a one-character glyph —
`enum Suit { Spades "♠", Hearts "♥" }`, `opp Sky { Sun "☀", Moon "☾" }` —
read back by `x.glyph()`; the built-in opps ship with theirs, and `bool`
reads ✗ and ✓. & Constants

Local variables are introduced with `let`. A `let` binding can be reassigned.

```lina
let a: int = 0;
let b = 1;  // type inferred as int

a = 10;     // reassignment is fine
```

```admonish tip title="Inference does the heavy lifting"
Type inference in mimas is strong. The only places you *must* write a type are function signatures and type declarations (`struct`, `enum`, `pact`). Everywhere else the compiler works it out from the value.

We still annotate freely throughout this book -- `let a: int = 0` -- purely to make each example's types obvious. You won't need most of them in real code.
```

## Reassignment

A `let` binding is reassignable, but its **type is fixed** at declaration. Assigning a value of a different type is an error -- use shadowing (below) if you genuinely want a new type.

```lina
let count = 0;
count = 5;        // valid
count += 1;       // valid, count is now 6
count = "six";    // compile error: expected int, found str
```

## Shadowing

A new `let` may reuse a name already in scope. The new binding *shadows* the old one and can even change the type. This is a fresh variable, not a mutation of the original.

```lina
let a: int = 0;
let a: str = "hello!"; // valid -- `a` is now a str
```

## Let else

`let`/`else` binds a [pattern](./control-flow/match.md) and runs an `else` block when the value doesn't match. The `else` has to diverge -- `return`, `break`, `panic`, and so on -- so execution only continues past it when the binding succeeded.

```lina
let Shape::Circle(r) = shape else {
    return;
};
// `r` is in scope from here on
```

It accepts any pattern `match` does, including the `?` null-bind for [options](./options.md):

```lina
let port? = lookup_port() else {
    panic("no port configured");
};
```

## Unused bindings

Prefixing a name with `_` marks it as intentionally unused.

```lina
let _scratch = compute();
```

```admonish note title="No warnings yet"
`0.1.0` only reports errors, not warnings, so the `_` prefix is a no-op for now -- it documents intent for when unused-variable warnings land.
```

## Constants

Constants are declared with `const` and cannot be reassigned.

```lina
const FOO: int = 0;
FOO = 1; // compile error: constants cannot be mutated after declaration
```

A constant's value must be computable at **compile time**. Literals, operators, and references to other constants are all fair game; anything that requires running code at runtime -- like a function call -- is not.

```lina
const BAR = 0;
const FIZZ = BAR + 1;          // valid -- built from another const
const GREETING = "hello";      // valid -- a literal

const NOPE = some_call();      // compile error: constants must be known at compile time
```

### A constant is read-only, all the way down

A constant cannot be changed, and neither can anything inside it. That holds for the constant's name and for every value you get from it: a field, an element, a field of an element, a name you bind it to, a function you pass it to.

```lina
struct Lattice { rows: int, cols: int, origin: Point }
const WELL = Lattice { rows = 20, cols = 10, origin = Point { x = 0, y = 0 } };

WELL.rows = 5;          // compile error
let w = WELL;
w.rows = 5;             // error: cannot change a constant
let o = WELL.origin;
o.x = 1;                // error: this is inside a constant
```

In many languages a constant only protects its name, and the values inside it can still change. Here it does not stop at the name.

To get a value you can change, copy it:

```lina
let mine = deep_clone(WELL);
mine.rows = 5;          // changes `mine`
WELL.rows               // still 20
```

Because nothing can change it, a constant is **one value**. It is built once, when the program starts, and every use reads that one value. A table of a thousand rows costs the same to read as a number: `MENU[i]`, `for b in MENU`, `f(WELL)` and `WELL.area()` build nothing.

The left side takes the same irrefutable patterns `let` does -- idents and tuples of them, nested as deep as you like -- so one `const` can declare a whole group:

```lina
const (WIDTH, HEIGHT) = (960.0, 720.0);
const ((MIN, MAX), STEP) = ((0.0, 1.0), 0.01);
// WIDTH, HEIGHT, MIN, MAX, STEP are each their own constant
```

Each bound name is a real constant with the matching element of the value, so the count and shape of the pattern must match the right side exactly.

When the names share a prefix, `name_(..)` spells the same destructure once -- `FIELD_(X, Y)` is sugar for `(FIELD_X, FIELD_Y)`, and nested prefixes compose (`A_(X, B_(Y))` binds `A_X` and `A_B_Y`):

```lina
const FIELD_(X, Y, W, H) = (40.0, 40.0, 960.0, 720.0);
// FIELD_X = 40.0, FIELD_Y = 40.0, FIELD_W = 960.0, FIELD_H = 720.0
```

The sugar works in every pattern position -- `let FIELD_(X, Y) = t`, `for P_(a, b) in pairs`, `match` arms, and `if let`/`while let` conditions. The trailing `_` is what marks it: a plain `Name(..)` still reads as a tuple-variant pattern. In expression position it's a parse error -- `f_(x)` is a call on a `_`-tailed name, which is never what you meant.

```admonish todo
Our constant folding could likely handle evaluating whether a function is fully knowable at compile time, but that will come after `0.1.0`.
```
