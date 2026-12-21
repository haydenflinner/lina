use crate::components::Ty::*;

test_ty!(
    result_annotation,
    "let a: int! = 0;",
    "a" => result!(Int),
);

test_ty!(
    auto_wrap_ok,
    "fn foo() -> int! { 0 }",
    "foo()" => result!(Int),
);

test_ty!(
    raise_produces_never_in_fn,
    "fn foo() -> int! { raise \"bad\" }",
    "foo()" => result!(Int),
);

test_ty!(
    unwrap_result,
    "fn foo() -> int! { 0 }",
    "foo()!" => Int,
);

test_ty!(
    absolve_returns_inner,
    "fn foo() -> int! { 0 }",
    "foo() absolve |_| 0" => Int,
);

test_ty!(
    result_of_array,
    "let a: [int]! = [0];",
    "a" => result!(array!(Int)),
);

test_ty!(
    option_of_result,
    "let a: int!? = null;",
    "a" => option!(result!(Int)),
);

test_fail!(
    raise_outside_result_fn,
    "fn bad() -> int { raise \"no\" }",
    "fn f() { raise \"x\" }",
);

test_fail!(raise_outside_function, "raise \"no\";");

// `raise` takes any value — the payload stays a `Val` until a cold boundary
// (`!` fault, `absolve` handler) stringifies it.
test_ty!(
    raise_any_value,
    "fn bad() -> int! { raise 0 }
     fn worse() -> int! { raise [1, 2] }
     fn worst() -> int! { raise {code : 7} }",
    "bad()" => result!(Int),
    "worse()" => result!(Int),
    "worst()" => result!(Int),
);

test_fail!(
    absolve_on_int,
    "let x = 5 absolve |_| 0;",
    "let x = \"a\" absolve |_| 0;",
);

test_fail!(
    absolve_on_option,
    "let a: int? = 0;
     let x = a absolve |_| 0;"
);

test_fail!(
    absolve_handler_type_mismatch,
    "fn foo() -> int! { 0 }
     let x = foo() absolve |_| \"oops\";"
);

// InvalidUnwrap: `!` on a non-result/non-option value
test_fail!(
    unwrap_non_result,
    "let a = \"x\"; let b = a!;",
    "let a = [0]; let b = a!;",
);

// r[verify lina.error.catch]
test_ty!(
    catch_bare_fallback,
    "fn parse_port(s: str) -> int! { 80 }
     let p = parse_port(\"80\") catch 8080;",
    "p" => Int,
);

// r[verify lina.error.catch]
test_ty!(
    catch_with_binding_and_early_return,
    "fn start(ok: bool) -> int! { if ok { 0 } else { raise \"enoent\" } }
     fn run(ok: bool) -> int {
         let code = start(ok) catch |why| {
             return 127;
         };
         code
     }",
    "run(true)" => Int,
);

// r[verify lina.error.try]
test_ty!(
    try_catch_scopes_propagate_in_plain_fn,
    "fn step(n: int) -> int! { if n < 0 { raise \"neg\" } else { n + 1 } }
     fn compute(n: int) -> int {
         try {
             let a = step(n)?;
             step(a)?
         } catch |e| 0
     }",
    "compute(1)" => Int,
);

// r[verify lina.error.try]
test_ty!(
    try_catch_at_top_level_and_result_tail,
    "fn risky() -> int! { 7 }
     let a = try { risky()? } catch 0;
     let b = try { risky() } catch |e| 0;",
    "a" => Int,
    "b" => Int,
);

// r[verify lina.error.null-else]
test_ty!(
    let_else_with_nullable_alongside_catch,
    "fn maybe() -> int? { 1 }
     fn fallible() -> int! { 2 }
     fn both() -> int {
         let x? = maybe() else { return 0 };
         let y = fallible() catch 0;
         x + y
     }",
    "both()" => Int,
);

// r[verify lina.log.any-dict]
test_ty!(
    heterogeneous_any_dict_shorthand,
    "fn take(fields: {any}?) -> int { 0 }
     let path = \"/etc/foo\";
     let e = 42;
     let d: {any} = { path, e };
     let n = take({ path, e });",
    "n" => Int,
);

test_fail!(
    catch_on_non_result,
    "let x = 5 catch 0;",
    "let x = \"a\" catch 0;",
);

test_fail!(
    catch_handler_type_mismatch,
    "fn foo() -> int! { 0 }
     let x = foo() catch \"oops\";"
);
