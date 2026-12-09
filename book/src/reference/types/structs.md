# Structs

A struct is a named product type -- it bundles several fields, each with its own type, under one name.

```lina
struct Player {
    name: str,
    score: int,
}

let p = Player {
    name = "ada",
    score = 0,
};
```

Construction uses `=` for each field (not `:`, which is reserved for type annotations). Read a field back with dot access:

```lina
print(p.name);  // "ada"
print(p.score); // 0
```

## Methods and associated items

`impl` blocks attach behavior to a struct. A type can have any number of `impl` blocks, as long as the struct is in scope.

An `impl` can define **associated constants**, **associated functions**, and **methods**. A function becomes a method when its first parameter is `self`; `Self` refers to the struct being implemented.

```lina
struct Player {
    name: str,
    score: int,
}

impl Player {
    const MAX_SCORE = 100;

    // associated function -- no `self`
    fn new(name: str) -> Self {
        Self { name = name, score = 0 }
    }

    // method -- takes `self`
    fn is_winner(self) -> bool {
        self.score >= Self::MAX_SCORE
    }
}

let p = Player::new("ada");   // call an associated function with `::`
print(p.is_winner());         // call a method with `.`
```

Calling a method with dot syntax is sugar that passes the receiver in as `self`. These two lines are equivalent:

```lina
let won = p.is_winner();
let won = Player::is_winner(p);
```

## `Struct::default()`

Every struct comes with a built-in `default` associated function -- no `impl` needed. It fills each field with that type's zero value: numbers `0`, strings `""`, `false`, empty lists and dicts, `null` options, and structs are defaulted recursively.

```lina
struct Player {
    name: str,
    score: int,
    badges: [str],
}

let p = Player::default();
print(p);  // Player { "", 0, [] }
```

Works for tuple structs and field-free structs too. Declaring your own `default` in an `impl` block shadows the built-in one. Enums have no `default` -- there's no variant to pick -- and a field whose type can't be defaulted (like a bare generic parameter `T`) is a compile error at the call site.

## Reaching items through a value

mimas has one deliberate split from Rust: dot access can *also* reach an associated item through a value, not just through the type name. This matters for [pacts](../pacts.md), where you have a value but not its concrete type name.


```lina
let p = Player::new("ada");
print(p.MAX_SCORE);      // 100 -- the associated const, reached through the value
print(Player::MAX_SCORE); // the same const, through the type
```

## Tuple structs

A struct can use positional fields instead of named ones, making it a **tuple struct**. Read its fields by index, like a [tuple](../collections/tuples.md).

```lina
struct Vec2(float, float)

let v = Vec2(1.0, 2.0);
let x = v.0; // 1.0
let y = v.1; // 2.0
```

A tuple struct's bare name doubles as a **constructor value**: a function `(fields...) -> Struct` you can pass around -- while the name still works as a type in annotations.

```lina
struct Wrap(int)

let make = Wrap;       // `make` is a function value, (int) -> Wrap
let w: Wrap = make(7); // `Wrap` is still usable as a type
print(w.0);            // 7
```

A field-free struct is written with empty braces or a bare `struct Name;` -- useful as a marker type or a home for associated items and pact impls.

```lina
struct Marker;
```

## Struct update

A struct literal may end with `..base`, an expression of the same struct
type; the listed fields are as given and every other field is read from
`base`, which is evaluated once:

```lina
struct P { x: int, y: int, z: int }
let p = P { x = 1, y = 2, z = 3 };
let q = P { y = 20, ..p }; // P { x = 1, y = 20, z = 3 }
```

A base of another type is a compile error, and an enum variant literal
cannot take a base, since the base might be a different variant.
