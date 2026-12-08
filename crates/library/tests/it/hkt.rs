//! Higher-kinded types (`F<_>`), higher-kinded pacts (`pact Functor<_>`),
//! fixed-point data (`struct Fix<F<_>>`), and recursion schemes (`cata`, `ana`, `hylo`).

const HKT_PREAMBLE: &str = r#"
pact Functor<_> {
    fn fmap<A, B>(self: Self<A>, f: (A) -> B) -> Self<B>;
}

struct Fix<F<_>> {
    unfix: F<Fix<F>>,
}

fn cata<F<_>: Functor, R>(alg: (F<R>) -> R, tree: Fix<F>) -> R {
    alg(tree.unfix.fmap(|child| cata(alg, child)))
}

fn ana<F<_>: Functor, S>(coalg: (S) -> F<S>, seed: S) -> Fix<F> {
    Fix { unfix = coalg(seed).fmap(|s| ana(coalg, s)) }
}

fn hylo<F<_>: Functor, S, R>(alg: (F<R>) -> R, coalg: (S) -> F<S>, seed: S) -> R {
    alg(coalg(seed).fmap(|s| hylo(alg, coalg, s)))
}

struct Box<T> { val: T }

impl Functor for Box {
    fn fmap<A, B>(self: Box<A>, f: (A) -> B) -> Box<B> {
        Box { val = f(self.val) }
    }
}

fn lift_inc<F<_>: Functor>(fa: F<int>) -> F<int> {
    fa.fmap(|x| x + 1)
}

enum ExprF<R> {
    Lit(int),
    Add(R, R),
    Mul(R, R),
    Neg(R),
}

impl Functor for ExprF {
    fn fmap<A, B>(self: ExprF<A>, f: (A) -> B) -> ExprF<B> {
        match self {
            ExprF::Lit(n) => ExprF::Lit(n),
            ExprF::Add(a, b) => ExprF::Add(f(a), f(b)),
            ExprF::Mul(a, b) => ExprF::Mul(f(a), f(b)),
            ExprF::Neg(a) => ExprF::Neg(f(a)),
        }
    }
}

fn lit(n: int) -> Fix<ExprF> { Fix { unfix = ExprF::Lit(n) } }
fn add(a: Fix<ExprF>, b: Fix<ExprF>) -> Fix<ExprF> { Fix { unfix = ExprF::Add(a, b) } }
fn mul(a: Fix<ExprF>, b: Fix<ExprF>) -> Fix<ExprF> { Fix { unfix = ExprF::Mul(a, b) } }
fn neg(a: Fix<ExprF>) -> Fix<ExprF> { Fix { unfix = ExprF::Neg(a) } }

enum NatF<R> {
    Zero,
    Succ(R),
}

impl Functor for NatF {
    fn fmap<A, B>(self: NatF<A>, f: (A) -> B) -> NatF<B> {
        match self {
            NatF::Zero => NatF::Zero,
            NatF::Succ(x) => NatF::Succ(f(x)),
        }
    }
}

enum BiSplitF<R> {
    Empty,
    Leaf(int),
    Node(int, R, R),
}

impl Functor for BiSplitF {
    fn fmap<A, B>(self: BiSplitF<A>, f: (A) -> B) -> BiSplitF<B> {
        match self {
            BiSplitF::Empty => BiSplitF::Empty,
            BiSplitF::Leaf(x) => BiSplitF::Leaf(x),
            BiSplitF::Node(p, l, r) => BiSplitF::Node(p, f(l), f(r)),
        }
    }
}

fn qsort(xs: [int]) -> [int] {
    hylo(
        |node: BiSplitF<[int]>| match node {
            BiSplitF::Empty => [],
            BiSplitF::Leaf(x) => [x],
            BiSplitF::Node(p, l, r) => {
                let out: [int] = [];
                out.extend(l);
                out.push(p);
                out.extend(r);
                out
            }
        },
        |arr: [int]| {
            if arr.len() == 0 {
                BiSplitF::Empty
            } else if arr.len() == 1 {
                BiSplitF::Leaf(arr[0])
            } else {
                let p = arr[0];
                let rest = arr.slice(1, arr.len());
                BiSplitF::Node(p, rest.filter(|x| x <= p), rest.filter(|x| x > p))
            }
        },
        xs,
    )
}
"#;

test_run!(
    hkt_functor_and_lift,
    HKT_PREAMBLE,
    "Box { val = 41 }.fmap(|x| x + 1).val" => "42",
    "lift_inc(Box { val = 9 }).val" => "10",
    "match lift_inc(ExprF::Lit(5)) { ExprF::Lit(n) => n, _ => 0 }" => "5",
    "match lift_inc(ExprF::Add(2, 3)) { ExprF::Add(a, b) => a + b, _ => 0 }" => "7",
);

test_run!(
    hkt_cata_expr_eval_and_pretty,
    HKT_PREAMBLE,
    "{ let e = add(mul(lit(3), lit(4)), neg(lit(2)));
     cata(|x: ExprF<int>| match x {
         ExprF::Lit(n) => n,
         ExprF::Add(a, b) => a + b,
         ExprF::Mul(a, b) => a * b,
         ExprF::Neg(a) => -a,
     }, e) }" => "10",
    "{ let e = add(mul(lit(3), lit(4)), neg(lit(2)));
     cata(|x: ExprF<str>| match x {
         ExprF::Lit(n) => f\"{n}\",
         ExprF::Add(a, b) => f\"({a} + {b})\",
         ExprF::Mul(a, b) => f\"({a} * {b})\",
         ExprF::Neg(a) => f\"(-{a})\",
     }, e) }" => "\"((3 * 4) + (-2))\"",
);

test_run!(
    hkt_ana_and_cata_roundtrip,
    HKT_PREAMBLE,
    "{ let five: Fix<NatF> = ana(|n: int| if n <= 0 { NatF::Zero } else { NatF::Succ(n - 1) }, 5);
     cata(|step: NatF<int>| match step { NatF::Zero => 0, NatF::Succ(k) => k + 1 }, five) }" => "5",
);

test_run!(
    hkt_hylo_deforested_quicksort,
    HKT_PREAMBLE,
    "qsort([5, 1, 9, 2, 8, 3, 7, 4, 6])" => "[1, 2, 3, 4, 5, 6, 7, 8, 9]",
    "qsort([])" => "[]",
    "qsort([42])" => "[42]",
    "qsort([3, 3, 1, 2, 1])" => "[1, 1, 2, 3, 3]",
);

test_fail!(
    hkt_rejects_kind_and_bound_errors,
    // int has kind *, not * -> *
    &format!("{HKT_PREAMBLE}\nlet bad: Fix<int> = Fix {{ unfix = 0 }};"),
    // NotFunctor does not implement Functor
    &format!("{HKT_PREAMBLE}\nstruct NotFunctor<T> {{ x: T }}\nlet bad = lift_inc(NotFunctor {{ x = 1 }});"),
    // Wrong fmap return type in impl Functor
    &format!("{HKT_PREAMBLE}\nstruct Bad<T> {{ x: T }}\nimpl Functor for Bad {{ fn fmap<A, B>(self: Bad<A>, f: (A) -> B) -> Bad<A> {{ self }} }}"),
    // Applying a kind-* param as a type constructor
    "fn bad<T>(x: T<int>) -> int { 0 }",
    // Wrong arity on F<_>
    "fn bad<F<_>>(x: F<int, str>) -> int { 0 }",
);
