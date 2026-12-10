# Notable Exclusions

Anything not described in this reference can be assumed not to exist in mimas -- the language is intentionally small. This page calls out a few absences that programmers coming from other languages are most likely to reach for, and why they're left out.

## Pointers & references

There are no pointers or references. They're a sharp tool that invites whole categories of instability, and guarding against that safely would demand a lifetime system as involved as Rust's. Like Python, mimas's answer is not to have them. If part of your project genuinely needs that level of control, that's a sign it belongs on the Rust side. ([Memory](./memory.md) covers the managed model that replaces them.)

## Union types

Arbitrary unions (`A | B`) undercut type inference and blur the line between static and dynamic typing in ways that get unpleasant fast. Where you'd reach for a union to write code generic over several types, mimas points you at a [pact](./pacts.md) instead. The only built-in "this or that" types are [options](./options.md) and [results](./error-handling.md), which are deliberate, well-behaved special cases.

## The rest of generics

mimas does have type parameters -- `fn id<T>(x: T) -> T`, `struct Pair<A, B>`, `enum Opt<T>` -- and [pact](./pacts.md) bounds on them (`fn f<T: Draw + Vary>(x: T)`). What it leaves out is Rust's heavier end: associated types, blanket impls, and the coherence machinery they drag in. Dispatch through a bound happens at run time, not by monomorphization, which is what keeps the checker small enough to stay embeddable.

## A borrow checker

There is no borrow checker -- garbage collection removes the need for one. Trading manual memory rigor for a managed runtime is exactly what buys mimas its forgiving, script-like feel.

## A `let` / `mut` split

There's no `mut`. Without a borrow checker there's little to gain from distinguishing mutable and immutable bindings, so the model is as simple as it gets: `let` is reassignable, `const` is not, and that's all. See [Variables & Constants](./variables.md).

## Nested and capturing `fn`s

A `fn` declaration cannot nest and cannot capture. A `fn` is context-free: it sees only its parameters and top-level items. That makes it the portable unit in a system where code is replayed, serialized and shared between pages. A capture is a hidden dependency that never appears in a signature. Use a [closure](./functions.md#closures) when you need one: closures are first-class and do capture.

A `fn` name *is* a value, though. `let g = sub;` binds a non-capturing function value, and `xs.map(twice)` passes one, so a dispatch table of named handlers needs no wrapper closures. The wider merge (nested `fn`, capturing `fn`) was considered and rejected rather than deferred: a named closure is just a `let` closure already.

## Present, though often assumed missing

These exist. Programmers new to Lina often write around them:

- **Function values**: `let g = sub; g(5, 2)` and `xs.map(twice)`.
- **Tuple fields**: `t.0`, `t.1`, and `let (a, b) = t` destructures. Tuples also compare in order, so `pairs.sorted()` sorts by the first field, then the second.
- **Struct update**: `P { x: 5, ..p }` copies `p` with `x` replaced.
- **`?` on results**: see [Results](./error-handling.md#pass-it-up-with-).
