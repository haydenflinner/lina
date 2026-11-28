// pact (mimas's trait analogue) execution coverage; lives in the vm crate so `cargo miri test`
// exercises the pact codegen plus the unsafe decode/register paths. the #[ignore]d cases at the
// bottom are known-broken shapes that encode the correct expected result -- drop the ignore once
// the lowering is fixed and they become regression guards.

use vm::Captured::*;

test_vm!(
    pact_method_dispatch,
    "pact Greet { fn name(self) -> str; }
     struct Dog { tag: str }
     impl Greet for Dog { fn name(self) -> str { self.tag } }
     let d = Dog { tag = \"rex\" };",
    "d.name()" => str!("rex")
);

test_vm!(
    pact_assoc_const,
    "pact Named { const KIND: str; }
     struct Dog { tag: str }
     impl Named for Dog { const KIND: str = \"canine\"; }",
    "Dog::KIND" => str!("canine")
);

test_vm!(
    pact_int_method_in_arithmetic,
    "pact Score { fn score(self) -> int; }
     struct P { v: int }
     impl Score for P { fn score(self) -> int { self.v * 2 } }
     let p = P { v = 5 };",
    "p.score() + 1" => Int(11)
);

test_vm!(
    pact_dispatch_by_type,
    "pact Greet { fn g(self) -> str; }
     struct A; struct B;
     impl Greet for A { fn g(self) -> str { \"a\" } }
     impl Greet for B { fn g(self) -> str { \"b\" } }
     let a = A; let b = B;",
    "a.g()" => str!("a"),
    "b.g()" => str!("b")
);

test_vm!(
    pact_multiple_required_methods,
    "pact PT { fn one(self) -> int; fn two(self) -> int; }
     struct S { a: int }
     impl PT for S { fn one(self) -> int { self.a } fn two(self) -> int { self.a + 1 } }
     let s = S { a = 10 };",
    "s.one() + s.two()" => Int(21)
);

test_vm!(
    pact_method_calls_self_method,
    "pact PT { fn base(self) -> int; fn doubled(self) -> int; }
     struct S { a: int }
     impl PT for S { fn base(self) -> int { self.a } fn doubled(self) -> int { self.base() * 2 } }
     let s = S { a = 7 };",
    "s.doubled()" => Int(14)
);

test_vm!(
    pact_default_method_overridden,
    "pact D { fn val(self) -> int { 0 } }
     struct S { a: int }
     impl D for S { fn val(self) -> int { self.a } }
     let s = S { a = 9 };",
    "s.val()" => Int(9)
);

test_vm!(
    pact_enum_impl,
    "pact Tag { fn tag(self) -> str; }
     enum E { X, Y }
     impl Tag for E { fn tag(self) -> str { match self { E::X => \"x\", E::Y => \"y\" } } }
     let e = E::Y;",
    "e.tag()" => str!("y")
);

test_vm!(
    pact_inherited_default_method,
    "pact Greet { fn name(self) -> str; fn hello(self) -> str { \"hi\" } }
     struct Dog { tag: str }
     impl Greet for Dog { fn name(self) -> str { self.tag } }
     let d = Dog { tag = \"rex\" };",
    "d.hello()" => str!("hi")
);

// pact-typed parameter: single implementor, so dispatch takes the monomorphic fast path.
test_vm!(
    pact_typed_parameter,
    "pact Greet { fn name(self) -> str; }
     struct Dog { tag: str }
     impl Greet for Dog { fn name(self) -> str { self.tag } }
     fn announce(g: Greet) -> str { g.name() }",
    "announce(Dog { tag = \"rex\" })" => str!("rex")
);

// the argument is an *empty* struct literal: scalarizing its zero-field
// `NewInstance` must not panic in codegen. `outer` puts the call in a
// non-entry body, where `scalar_replace` runs — `go(Fade { })` at the top
// level never reached it
test_vm!(
    pact_typed_parameter_empty_struct_arg,
    "pact Anim { fn k(self) -> float }
     struct Fade { }
     impl Anim for Fade { fn k(self) -> float { 0.5 } }
     fn go(a: Anim) -> float { a.k() }
     fn outer() -> float { go(Fade { }) }",
    "go(Fade { })" => Float(0.5),
    "outer()" => Float(0.5)
);

// struct field bound by multiple pacts (`A + B`): only S satisfies both, so monomorphic.
test_vm!(
    pact_multi_bound_field,
    "pact A { fn a(self) -> int; } pact B { fn b(self) -> int; }
     struct S { x: int }
     impl A for S { fn a(self) -> int { self.x } }
     impl B for S { fn b(self) -> int { self.x } }
     struct W { item: A + B }
     let w = W { item = S { x = 1 } };",
    "w.item.a()" => Int(1)
);

test_vm!(
    pact_typed_dispatch_chain,
    "pact Greet { fn g(self) -> str; }
     struct A; struct B;
     impl Greet for A { fn g(self) -> str { \"a\" } }
     impl Greet for B { fn g(self) -> str { \"b\" } }
     fn call(x: Greet) -> str { x.g() }",
    "call(A)" => str!("a"),
    "call(B)" => str!("b")
);

test_vm!(
    pact_typed_dispatch_enum,
    "pact Tag { fn t(self) -> int; }
     enum E { X, Y }
     struct S;
     impl Tag for E { fn t(self) -> int { match self { E::X => 1, E::Y => 2 } } }
     impl Tag for S { fn t(self) -> int { 0 } }
     fn tag(x: Tag) -> int { x.t() }",
    "tag(E::Y)" => Int(2),
    "tag(E::X)" => Int(1),
    "tag(S)" => Int(0)
);

// one shared default chunk, two different receivers
test_vm!(
    pact_default_shared_across_impls,
    "pact Greet { fn name(self) -> str; fn hello(self) -> str { \"hi\" } }
     struct Dog { tag: str }
     struct Cat { tag: str }
     impl Greet for Dog { fn name(self) -> str { self.tag } }
     impl Greet for Cat { fn name(self) -> str { self.tag } }
     let d = Dog { tag = \"rex\" };
     let c = Cat { tag = \"tom\" };",
    "d.hello() + c.hello()" => str!("hihi")
);

test_vm!(
    pact_default_overridden,
    "pact Greet { fn name(self) -> str; fn hello(self) -> str { \"hi\" } }
     struct Dog { tag: str }
     impl Greet for Dog {
         fn name(self) -> str { self.tag }
         fn hello(self) -> str { \"woof\" }
     }
     let d = Dog { tag = \"rex\" };",
    "d.hello()" => str!("woof")
);

test_vm!(
    pact_default_with_params,
    "pact Greet { fn name(self) -> str; fn repeat(self, n: int) -> int { n * 2 } }
     struct Dog { tag: str }
     impl Greet for Dog { fn name(self) -> str { self.tag } }
     let d = Dog { tag = \"rex\" };",
    "d.repeat(21)" => Int(42)
);

// end-to-end version of `pact_array_literal_widens_to_shared_pact`: a mixed-type array really
// does dispatch per element at runtime, not just type-check.
test_vm!(
    pact_array_dispatches_per_element,
    "pact Draw { fn draw(self) -> str; }
     struct Square { s: int }
     struct Circle { r: int }
     impl Draw for Square { fn draw(self) -> str { \"sq\" } }
     impl Draw for Circle { fn draw(self) -> str { \"ci\" } }
     fn render_all(items: [Draw]) -> str {
         let out = \"\";
         for item in items { out += item.draw(); }
         out
     }",
    "render_all([Square { s = 1 }, Circle { r = 2 }])" => str!("sqci")
);

// regression check for #10
test_vm!(
    pact_assoc_fn_via_value,
    "pact Maker { fn make(n: int) -> int; }
    struct A;
    impl Maker for A { fn make(n: int) -> int { n + 1 } }
    fn run(m: Maker) -> int { m.make(10) }
    let a = A;",
    "a.make(1)" => Int(2),
    "run(a)" => Int(11),
);

test_vm!(
    pact_self_param_concrete_call,
    "pact Plus {
         fn plus(self, other: Self) -> Self;
     }

     struct V { x: int }

     impl Plus for V {
         fn plus(self, other: V) -> V {
             V { x = self.x + other.x }
         }
     }",
    "V { x = 1 }.plus(V { x = 2 }).x" => Int(3)
);

test_vm!(
    pact_default_passes_self_as_self,
    "pact Plus {
         fn plus(self, other: Self) -> Self;
         fn value(self) -> int;

         fn double(self) -> Self {
             self.plus(self)
         }
     }

     struct V { x: int }
     struct W { y: int }

     impl Plus for V {
         fn plus(self, other: V) -> V {
             V { x = self.x + other.x }
         }

         fn value(self) -> int {
             self.x
         }
     }

     impl Plus for W {
         fn plus(self, other: W) -> W {
             W { y = self.y + other.y }
         }

         fn value(self) -> int {
             self.y
         }
     }

     fn dbl(p: Plus) -> int {
         p.double().value()
     }",
    "V { x = 3 }.double().x" => Int(6),
    "dbl(V { x = 3 })" => Int(6),
    "dbl(W { y = 4 })" => Int(8)
);

// -- bounded type params --------------------------------------------------------
// r[verify mimas.generic.bound]
// `<T: Pact>` dispatches at runtime over the pact's implementers, like a pact-typed
// parameter does -- so one generic body serves every implementer.

test_vm!(
    bounded_param_dispatches_by_type,
    "pact Greet { fn g(self) -> str; }
     struct A; struct B;
     impl Greet for A { fn g(self) -> str { \"a\" } }
     impl Greet for B { fn g(self) -> str { \"b\" } }
     fn greet<T: Greet>(x: T) -> str { x.g() }",
    "greet(A) + greet(B)" => str!("ab")
);

test_vm!(
    bounded_param_self_return_chains,
    "pact Step { fn step(self) -> Self; }
     struct N { v: int }
     impl Step for N { fn step(self) -> N { N { v = self.v + 1 } } }
     fn twice<T: Step>(x: T) -> T { x.step().step() }",
    "twice(N { v = 1 }).v" => Int(3)
);

test_vm!(
    bounded_adt_param_method_on_field,
    "pact Show { fn show(self) -> str; }
     struct Dot { x: int }
     impl Show for Dot { fn show(self) -> str { f\"dot {self.x}\" } }
     struct Box<T: Show> { v: T }
     impl Box { fn label(self) -> str { self.v.show() } }",
    "Box { v = Dot { x = 7 } }.label()" => str!("dot 7")
);

test_vm!(
    nested_generic_closes_with_double_caret,
    "struct Box<T> { v: T }
     fn wrap<T>(x: T) -> Box<Box<T>> { Box { v = Box { v = x } } }",
    "wrap(5).v.v" => Int(5)
);

test_vm!(
    struct_pattern_rest,
    "struct P { x: int, y: int, z: int }
     fn first(p: P) -> int { match p { P { x, .. } => x } }",
    "first(P { x = 1, y = 2, z = 3 })" => Int(1)
);

// a number on the left of `*` through an impl with its own type parameter
// r[verify mimas.impl.generic]
test_vm!(
    impl_own_param_on_the_left,
    "pact Scale<R> { type Out; fn mul(self, o: R) -> Out; }
     struct Box<T> { v: T }
     impl<T> Scale<Box<T>> for int { type Out = T; fn mul(self, b: Box<T>) -> T { b.v } }",
    "3 * Box { v = 5 }" => Int(5),
);
