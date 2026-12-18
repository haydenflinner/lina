// Audit against counterexamples.org glossary categories.
// Each test asserts the *sound* outcome; a failure marks a real hole.

// ---- 2. Covariant containers ---------------------------------------------------
// `[int]` must NOT be accepted where `[int?]` is expected: the alias shares the
// same mutable Vec, so a null written through the `[int?]` view lands in an
// `[int]` cell.
// NB: xs.push(null) on an [int?] is itself rejected — use index assignment as
// the write instead.
// fixed 2026-11-30: `T <= T?` is value injection and Inject-mode only now;
// exact positions (container args, fn params) match nominally
test_fail!(
    covariant_array_write_null,
    "let xs: [int] = [1, 2];
     fn poison(arr: [int?]) { arr[0] = null; }
     poison(xs);"
);
test_fail!(
    covariant_array_alias_only,
    "let xs: [int] = [1, 2];
     fn take(arr: [int?]) { }
     take(xs);"
);

// ---- 3. Incomplete variance: function parameters --------------------------------
// `(int) -> int` must NOT be accepted where `(int?) -> int` is expected — the
// stored function will be *called with* null.
test_fail!(
    contravariant_fn_param,
    "fn need_int(x: int) -> int { x }
     let f: (int?) -> int = need_int;
     let bad = f(null);"
);

// same shape through Result (`T` fulfills `T!` is also stripped inside args)
test_fail!(
    contravariant_fn_param_result,
    "fn need_int(x: int) -> int { x }
     let f: (int!) -> int = need_int;
     let bad = f(1);"
);

// ---- existential extraction ------------------------------------------------------
// a `Named`-typed value (some implementer) must NOT flow into a concrete `Foo`
// slot — concrete-to-existential coercion is strictly one-way (Inject-only).
test_fail!(
    pact_extracts_concrete,
    "pact Named { fn name(self) -> str; }
     struct Foo { x: int }
     struct Bar { y: str }
     impl Named for Foo { fn name(self) -> str { \"f\" } }
     impl Named for Bar { fn name(self) -> str { \"b\" } }
     let n: Named = Bar { y = \"hi\" };
     let f: Foo = n;
     let z = f.x;"
);

// ---- scope escape ----------------------------------------------------------------
// `x.id()` on a bound returns the implementer's Self — outside the pact it must
// widen back to the bound, not leak as a concrete struct.
test_fail!(
    skolem_escapes_through_bound_call,
    "pact Ident { fn id(self) -> Self; }
     struct Wrap { v: int }
     impl Ident for Wrap { fn id(self) -> Wrap { self } }
     fn leak(x: Ident) -> Wrap { x.id() }"
);

// ---- covariant pact container ----------------------------------------------------
// `[Foo]` must NOT alias as `[Named]`: writing a `Bar` through the `[Named]` view
// would corrupt the `[Foo]` array.
test_fail!(
    covariant_pact_array,
    "pact Named { fn name(self) -> str; }
     struct Foo { x: int }
     struct Bar { y: str }
     impl Named for Foo { fn name(self) -> str { \"f\" } }
     impl Named for Bar { fn name(self) -> str { \"b\" } }
     let xs: [Foo] = [Foo { x = 1 }];
     fn poison(arr: [Named]) { arr[0] = Bar { y = \"hi\" }; }
     poison(xs);"
);

// ---- primitive existential extraction --------------------------------------------
test_fail!(
    pact_extracts_primitive,
    "pact Tag { fn tag(self) -> str; }
     impl Tag for int { fn tag(self) -> str { \"i\" } }
     impl Tag for bool { fn tag(self) -> str { \"b\" } }
     let t: Tag = true;
     let n: int = t;"
);

// ---- 1. Polymorphic references ----------------------------------------------------
// value bindings are monomorphic, so both of these must fail. If the second one
// compiles, generalization + mutation combine into a polymorphic reference.
test_fail!(
    mono_let_no_generalize,
    "let id = |x| x;
     let a = id(1);
     let b = id(\"s\");"
);
test_fail!(
    polymorphic_reference,
    "let r = [];
     r.push(1);
     r.push(\"s\");"
);

// ---- 28. Under false pretenses / equality ------------------------------------------
// T? and T are different runtime layouts; a `T?` must not be usable as `T`.
test_fail!(
    option_into_plain,
    "let a: int? = null;
     let b: int = a;"
);
// cross-type equality must be rejected, not silently false
test_fail!(equality_across_types, "let bad = 1 == \"s\";");

// ---- 21. Recursive types / occurs ---------------------------------------------------
test_fail!(
    occurs_self_containing_array,
    "let r = [];
     r.push(r);"
);

// ---- covariant containers, take 2: dict + generic adt -------------------------------
// fixed 2026-11-30 with the array cases above: the dict-value and generic-adt
// argument checks recurse under `Exact`, where `T <= T?` no longer fires
test_fail!(
    covariant_dict,
    "let d: {int} = { x : 1 };
     fn poison(m: {int?}) { m[\"k\"] = null; }
     poison(d);"
);
test_fail!(
    covariant_generic_field,
    "struct Box<T> { v: T }
     let b: Box<int> = Box { v = 1 };
     fn poke(x: Box<int?>) { x.v = null; }
     poke(b);"
);

// ---- polymorphic references, take 2 -------------------------------------------------
// `let f = |x| x` used at both int and str — if the binding's vids get
// freshened per use and a captured mutable cell's vid is freshened too, `f`
// returns two differently-typed views of the SAME array.
test_fail!(
    polymorphic_reference_via_capture,
    "let cell = [];
     let f = || cell;
     let a: [int] = f();
     let b: [str] = f();
     a.push(1);
     b.push(\"x\");"
);

// same probe without annotations — does the second push see the first's binding?
test_fail!(
    polymorphic_reference_via_capture_infer,
    "let cell = [];
     let f = |x| cell.push(x);
     f(1);
     f(\"s\");"
);

// ---- impl-scoped bounds (no Haskell DatatypeContexts contamination) -----------------
// `impl Pair<T: Weigh>` must NOT mutate `Pair`'s global `ParamId`: constructing `Pair<str>`
// and calling unbounded inherent methods stay valid, while calling `total()` on `Pair<str>`
// or calling `w()` inside an unbounded `impl Pair` are rejected.
test_ty!(
    impl_bound_does_not_contaminate_struct,
    "pact Weigh { fn w(self) -> int; }
     impl Weigh for int { fn w(self) -> int { self } }
     struct Pair<T> { a: T, b: T }
     impl Pair<T: Weigh> { fn total(self) -> int { self.a.w() + self.b.w() } }
     impl Pair { fn first(self) -> T { self.a } }
     let s = Pair { a = \"hi\", b = \"bye\" };
     let n = Pair { a = 2, b = 3 }.total();",
    "s.first()" => crate::components::Ty::Str,
);

test_fail!(
    impl_bound_enforced_at_method_call,
    "pact Weigh { fn w(self) -> int; }
     impl Weigh for int { fn w(self) -> int { self } }
     struct Pair<T> { a: T, b: T }
     impl Pair<T: Weigh> { fn total(self) -> int { self.a.w() + self.b.w() } }
     let s = Pair { a = \"hi\", b = \"bye\" };
     let bad = s.total();"
);

test_fail!(
    impl_bound_does_not_leak_to_unbounded_impl,
    "pact Weigh { fn w(self) -> int; }
     struct Pair<T> { a: T, b: T }
     impl Pair<T: Weigh> { fn total(self) -> int { self.a.w() + self.b.w() } }
     impl Pair { fn bad(self) -> int { self.a.w() } }"
);

// ---- non-mutating overload probes ---------------------------------------------------
// Failed candidate overloads in `op_dispatch_at` must not leak partial substitutions
// into later candidates.
test_ty!(
    op_dispatch_failed_probe_rolls_back,
    "pact Scale<Rhs> { fn mul(self, rhs: Rhs) -> int; }
     struct Meter { n: int }
     struct Wrap<T> { a: T, b: int }
     impl Scale<Wrap<float>> for Meter { fn mul(self, rhs: Wrap<float>) -> int { self.n } }
     impl Scale<Wrap<str>> for Meter { fn mul(self, rhs: Wrap<str>) -> int { self.n + rhs.b } }
     let m = Meter { n = 3 };
     let w = Wrap { a = \"ok\", b = 4 };",
    "m * w" => crate::components::Ty::Int,
);

// ---- unresolved Vid / rigid Param bound discharge -----------------------------------
// An unconstrained type variable cannot discharge a pact bound.
test_fail!(
    unresolved_vid_cannot_discharge_bound,
    "pact Show2 { fn show2(self) -> str; }
     fn count_shown<T: Show2>(xs: [T]) -> int { 0 }
     let n = count_shown([]);"
);

// A concrete associated type (`int`) must not silently match an arbitrary rigid `Param(U)`.
test_fail!(
    rigid_param_assoc_pin_not_silently_satisfied,
    "pact Iter2 { type Item; fn next2(self) -> Self::Item; }
     struct Ints { n: int }
     impl Iter2 for Ints { type Item = int; fn next2(self) -> int { self.n } }
     fn take<U, I: Iter2<Item = U>>(it: I) -> U { it.next2() }
     fn bad<U>(x: Ints) -> U { take(x) }"
);

// ---- empty match on uninhabited Void / Never ----------------------------------------
test_ty!(
    empty_match_on_void_types_as_never,
    "enum Void {}
     fn absurd<T>(v: Void) -> T { match v {} }
     fn use_absurd(v: Void) -> int { absurd(v) }",
    "0" => crate::components::Ty::Int,
);

test_ty!(
    empty_match_on_never_scrutinee_is_exhaustive,
    "fn from_never<T>() -> T { match (loop {}) {} }
     fn use_never() -> str { from_never() }",
    "\"ok\"" => crate::components::Ty::Str,
);

// ---- a pact call on a concrete receiver -------------------------------------------
// `Pact::m(w, …)` on `w: W` answers `W` for each `Self` in the result, so
// `w = Game::tick(w, dt)` keeps `w: W`.
// r[verify lina.pact.member-self]
test_ty!(
    pact_call_self_is_the_receiver_type,
    "pact Game { fn tick(self, dt: float) -> Self; fn spawn(self) -> Self?; fn pair(self) -> (Self, int); }
     struct W { n: int }
     impl Game for W {
         fn tick(self, dt: float) -> W { W { n = self.n + 1 } }
         fn spawn(self) -> W? { null }
         fn pair(self) -> (W, int) { (self, self.n) }
     }
     let w = W { n = 0 };",
    "Game::tick(w, 0.1).n" => crate::components::Ty::Int,
    "{ let v = W { n = 1 }; v = Game::tick(v, 0.1); v.n }" => crate::components::Ty::Int,
    "(Game::spawn(w) ?? w).n" => crate::components::Ty::Int,
    "Game::pair(w).0.n" => crate::components::Ty::Int,
);
// a pact-typed receiver is some implementer: `Self` stays the pact
// r[verify lina.pact.member-self]
test_fail!(
    pact_call_self_on_a_pact_value_stays_the_pact,
    "pact Ident { fn id(self) -> Self; }
     struct Wrap { v: int }
     impl Ident for Wrap { fn id(self) -> Wrap { self } }
     fn leak(x: Ident) -> Wrap { Ident::id(x) }"
);
