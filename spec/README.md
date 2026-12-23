# The Lina language specification

[`language.memex`](language.memex) holds the rules of the Lina language. This repository is the one source of these rules. A host that runs Lina, such as Vannevar Memex, keeps a copy and records which revision the copy comes from.

## A rule

A rule is one `#r(...)` call in Typst markup. Its body uses the words MUST, SHOULD and MAY.

<!-- excerpt: spec/language.memex -->
```typst
#r("lina.int.checked", title: "Integer arithmetic is checked", level: "must", refines: "model.language", depends: "lina.int.range")[
  An integer operation whose result does not fit in 64 bits MUST be a runtime error
  (`integer arithmetic overflowed`). It MUST NOT wrap.
]
```

- The first argument is the ID. An ID is permanent. Do not rename a rule and do not use an old ID for a new rule.
- `level` is `must`, `should` or `may`.
- `refines`, `depends`, `parts` and `see` name other rules. Each name must be a rule in this file or a line of [`host-rules.txt`](host-rules.txt).
- When you change what a rule means, write a revision on the ID: `lina.int.checked+2`. A rule with no `+N` is at revision 1.

The code that implements a rule has a comment `// r[impl lina.int.checked]`. A test of the rule has `// r[verify lina.int.checked]`. Write one such comment on a line. After a rule gets a revision, a comment for it must name the new revision, so each claim is read again against the new text.

## Check the rules

Each tool needs only the `lina` command. Run it from the root of the repository.

```sh
lina run spec/check.lina                          # check, then print the coverage
lina run spec/check.lina -- rule lina.int.checked # one rule and its comments
lina run spec/check.lina -- uncovered             # the rules with no test comment
lina run spec/check.lina -- --json                # the report as one JSON object
```

`check.lina` fails on a repeated ID, on a rule body with no closing line, on a link or a comment that names no rule, and on a comment with an old revision. It reads the `.rs` and `.lina` files under `crates` and `spec`.

## Conformance programs

[`conformance/`](conformance) holds programs that an implementation of Lina must run with the same result. A file `NAME.test.lina` states rules as `check` lines under `// r[verify ID]` comments. It includes controls: source text that an implementation without the rule would accept, and that must fail to compile or to run.

```sh
lina run spec/conformance/run.lina
lina run spec/conformance/numbers.test.lina   # one file alone
```

The runner gives each file a child VM with no access to the host. It also changes one expected value in a copy of each file and runs the copy. If the copy passes, the runner reports an error, because a file whose checks cannot fail proves nothing.

The suite covers 25 of the rules: numbers, strings, bindings, constants, `check` lines and `catch`. A new file needs no registration. Give it a name that ends in `.test.lina`, and take the helpers from [`conformance/kit.lina`](conformance/kit.lina).

## Add or change a rule

1. Edit `language.memex`. A new rule gets a new ID. A change of meaning gets a `+N` revision.
2. Put `// r[impl ID]` at the code and `// r[verify ID]` at the test. A conformance file is the best home for the test, because it needs no Rust.
3. Run `spec/check.lina` and `spec/conformance/run.lina`.
4. If the implementation and the rule disagree and you cannot fix either now, write a `#drift[...]` note below the rule and a check that shows what the implementation does. `conformance/errors.test.lina` does this for `absolve`.

## Rules of the host

Most rules refine `model.language`, which is a rule of the Memex specification: a program has one language with one meaning. Some crates here also carry comments for Memex rules. [`host-rules.txt`](host-rules.txt) lists each such ID, and `check.lina` accepts those IDs and no other outside ID. The `#term[...]` calls in the rules name entries of the Memex glossary. This repository has no glossary yet, so the theme here prints the term as plain text.

## Build the book

[`main.typ`](main.typ) puts the rules in one PDF with [Typst](https://typst.app). [`theme.typ`](theme.typ) defines `#r` and the other calls.

```sh
typst compile --root spec spec/main.typ lina-spec.pdf
```

## Use the rules in a host

`language.memex` starts with `#import "theme.typ": *`. A host puts its own `theme.typ` next to its copy, so the rules take the look and the link targets of the host's specification. A host must not edit its copy. It records the revision of this repository and the git blob ID of each file it copied, and its build fails when the copy and the record disagree. To change a rule, change it here, then copy again.

Memex does this with `tools/memex spec lina sync`. The copy is `spec/lina/` in the Memex repository and the record is `spec/lina/SOURCE.lock`.
