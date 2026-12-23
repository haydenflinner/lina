// The Lina language specification as one book.
//
//   typst compile --root spec spec/main.typ lina-spec.pdf
#import "theme.typ": *

#show: spec-doc

= The Lina language

Lina has Rust-like syntax, a garbage collector and a type checker that runs
before execution. This book holds the rules of the language. Each rule has a
permanent ID. The code that implements a rule has a `// r[impl ID]` comment
and its test has a `// r[verify ID]` comment. `README.md` in this folder
shows how to check both.

A rule can name a rule of the host that runs Lina. This book marks such an
ID with #super[host]. Most rules refine `model.language`: the host's
statement that a program has one language with one meaning.

#outline(depth: 2)

#include "language.memex"
