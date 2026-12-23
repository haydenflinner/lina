// The plain theme of the Lina language specification.
//
// `language.memex` imports `theme.typ` by name. This file lets the rules
// compile with stock Typst and no host. A host that includes the rules in
// its own book puts its own `theme.typ` next to its copy of
// `language.memex`, with the same names: `r`, `req`, `refr`, `refs`,
// `term`, `dfn`, `note`, `example`, `drift` and `resolved`.

#let as-array(x) = if x == none { () } else if type(x) == array { x } else { (x,) }

// A rule of this book has a label with its ID. An ID with no label is a
// rule of the host, for example `model.language`.
#let known(id) = query(label(id)).len() > 0

// A reference to a rule: a link in this book, or the ID with a `host` mark.
#let refr(id, title: false) = context {
  if known(id) { link(label(id), raw(id)) } else { raw(id) + super[host] }
}

#let refs(ids) = as-array(ids).map(i => refr(i)).join([, ])

#let rel-row(name, ids) = if ids.len() > 0 {
  text(size: 0.85em, fill: luma(90))[#name #refs(ids)]
  linebreak()
}

// A requirement. `id` is permanent. `level` is "must", "should" or "may".
// `refines`, `parts`, `depends` and `see` name other rules.
#let r(
  id,
  title: none,
  level: none,
  tier: none,
  status: none,
  refines: (),
  parts: (),
  depends: (),
  see: (),
  since: none,
  until: none,
  body,
) = [#block(
  width: 100%,
  breakable: true,
  inset: (left: 9pt, y: 5pt),
  stroke: (left: 1.5pt + luma(150)),
  {
    strong(raw(id))
    if level != none { [ · #smallcaps(level)] }
    if status != none { [ · #status] }
    if title != none { [ · #emph(title)] }
    parbreak()
    body
    parbreak()
    rel-row("refines", as-array(refines))
    rel-row("part of", as-array(parts))
    rel-row("depends on", as-array(depends))
    rel-row("see also", as-array(see))
  },
)#label(id)]

#let req = r

#let dfn(body) = text(style: "italic", weight: 600, body)

// A glossary term. The host's theme links it to the host's glossary.
#let term(id, ..shown) = if shown.pos().len() > 0 { shown.pos().first() } else { id }

#let callout(name, body) = block(
  width: 100%,
  inset: 8pt,
  stroke: 0.5pt + luma(150),
)[#strong(name + ".") #body]

#let note(body) = callout("Note", body)
#let example(body) = callout("Example", body)
#let drift(body) = callout("Docs and code disagree", body)
#let resolved(body) = callout("Resolved", body)

#let spec-doc(doc) = {
  set page(paper: "a4", margin: 2.2cm, numbering: "1")
  set text(size: 10pt)
  set heading(numbering: "1.1")
  show raw.where(block: false): set text(size: 0.95em)
  doc
}
