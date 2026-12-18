//! `any` names the type of a value whose shape is known only at run time.

// every type fulfills `any`, and `==`, `!=` and `x?` probe it at run time.
// r[verify lina.type.any]
test_run!(
    any_holds_values_of_any_type,
    "let xs: [any] = []
     xs.push(1)
     xs.push(\"two\")
     xs.push([3])
     let k: any = 2
     let gap: any = null
     fn shown(v: any) -> int { if let n? = v { 1 } else { 0 } }",
    "xs.len()" => "3",
    "xs[1] == \"two\" && xs[2] == [3]" => "true",
    "[3] == xs[2] && [4] != xs[2]" => "true",
    "k == 2 && k != 3" => "true",
    "shown(k) + shown(gap)" => "1",
);

// `any` fulfills only `any`: reading a value back at a type needs a probe.
// r[verify lina.type.any]
test_fail!(
    any_does_not_fulfill_a_concrete_type,
    "let k: any = 2
     let n: int = k",
);
