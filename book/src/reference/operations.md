# Operators

mimas's operators will look familiar coming from Rust or C-family languages. This page is the full list.

## Arithmetic

| Name | Symbol | Types | Behavior |
| :--- | :---: | :--- | :--- |
| Add | `+` | `int`, `float`, `str` | Adds two numbers, or concatenates two `str`s. |
| Subtract | `-` | `int`, `float` | Subtracts. |
| Multiply | `*` | `int`, `float` | Multiplies. |
| Divide | `/` | `int`, `float` | Divides. **Always yields a `float`.** |
| Truncating divide | `~/` | `int`, `float` | Divides and truncates toward zero, keeping the operand type. |
| Modulo | `%` | `int`, `float` | Remainder after division (sign follows the left operand). |

```lina
let a = 7 / 2;   // 3.5  (float)
let b = 7 ~/ 2;  // 3    (int)
let c = 7 % 2;   // 1
let d = "ab" + "cd"; // "abcd"
```

```admonish warning title="int + float promotes; / always floats"
Mixing an `int` and a `float` promotes the result to `float`. And `/` produces a `float` even between two `int`s -- use `~/` for integer division. Integer arithmetic is checked, so overflow is a runtime error, never a silent wrap.
```

## Comparison

Comparisons produce a `bool`. Ordering (`<`, `<=`, `>`, `>=`) is defined for numbers and for `str`. Strings are ordered by their UTF-8 bytes (relying on ordinary Rust string ordering comparisons).

| Name | Symbol | Types |
| :--- | :---: | :--- |
| Equal | `==` | any matching pair |
| Not equal | `!=` | any matching pair |
| Less / less-or-equal | `<` `<=` | `int`, `float`, `str` |
| Greater / greater-or-equal | `>` `>=` | `int`, `float`, `str` |

```lina
print(2 < 3);            // true
print("hi" == "hi");     // true
print("apple" < "pear"); // true
print("Zoo" < "apple");  // true -- uppercase sorts first
print("a" < 1);          // compile error: these types cannot be compared
```

## Logical

| Name | Symbol | Behavior |
| :--- | :---: | :--- |
| And | `&&` | `true` if both operands are true. Short-circuits. |
| Or | `\|\|` | `true` if either operand is true. Short-circuits. |
| Not | `!` (prefix) | Negates a `bool`. |

```lina
let ok = is_ready() && !is_locked();
```

## Bitwise

Bitwise operators work on `int`.

| Name | Symbol | Behavior |
| :--- | :---: | :--- |
| And | `&` | Set each bit where both bits are set. |
| Or | `\|` | Set each bit where either bit is set. |
| Xor | `⊕` (or `xor`) | Set each bit where the bits differ. |
| Shift left | `<<` | Shift bits left. |
| Shift right | `>>` | Shift bits right. |

```lina
print(6 & 3);  // 2
print(6 | 1);  // 7
print(6 ⊕ 3);  // 5
print(1 << 4); // 16
```

## Null coalescing

The `??` operator supplies a fallback when its left operand is `null`. It is short-circuiting -- the right side is only evaluated when needed -- and it belongs to the [option](./options.md) family of operators.

```lina
let name: str? = null;
let shown = name ?? "anonymous"; // -> "anonymous"
```

## Assignment

Every arithmetic, bitwise, and coalescing operator has a compound-assignment form that updates a binding in place.

```lina
a += 1;
a -= 1;
a *= 2;
a /= 2;
a %= 3;
a ~/= 2;
a &= 1;
a |= 1;
a ⊕= 1;
a ??= fallback; // assign only if `a` is currently null
```
## Chaining

Pipelines are method chains — `x.f(a)` reads left to right and may wrap one step per line:

```lina
let result = samples
    .arrange(["rider", "clock"], [false, false])!
    .select_names(["rider", "laptime"])!;
```

(There was a `|>` infix that fed a value into a free call's first argument; it's
removed — the method chain is the one spelling.)

## Math spellings

Every comparison and logic operator has its glyph, lexed to the same token as the keyboard form: `≠ ≤ ≥ ¬ ∧ ∨`, and `∈`/`∉` for `in`/`!in`.

```lina
if 1 ≤ x ∧ ¬ done { … }
if c ∈ ln { … }
```

### Reductions

The big operators reduce a list, in front of it: `∑ xs` is `xs.sum()`, `∏ xs` is `xs.product()`, and `⨅ xs` / `⨆ xs` are the meet and join -- all/min and any/max -- `xs.inf()` / `xs.sup()`. They bind like a unary minus, so `∑ xs.map(f)` reduces the mapped list, `⨆⨅ m` nests, and `(⨅ xs)!` is how to unwrap a numeric meet (a bare `⨅ xs!` unwraps `xs` first). On a list of lists each reduction eats the innermost axis, one answer per row: `⨅ [[true, false], [true, true]]` is `[false, true]`. On a tensor, `∑→ m` sums each row to one number and `∑↓ m` each column (`.sum_dim(1)` / `.sum_dim(0)`).

### Contraction

`a ⋅ b` is `a.dot(b)`: the dot product of two vectors, matmul of anything higher -- APL's `+.×`, one glyph.
