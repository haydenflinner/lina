//! End-to-end tests for unified `.zip()` without silent truncation across lists,
//! iterators, `Stream<T>`, and `Posts<T>`.
// r[verify lina.zip.no-silent-truncation]
// r[verify lina.zip.equal-length-proof]
// r[verify lina.zip.policy]
// r[verify lina.zip.diagnostic]

test_run!(
    zip_policy_on_lists,
    "let a = [1, 2, 3];
     let b = [10, 20];
     let eq = [4, 5];",
    "b.zip(eq, ZipPolicy::Strict)" => "[[10, 4], [20, 5]]",
    "a.zip(b, ZipPolicy::Truncate)" => "[[1, 10], [2, 20]]",
    "a.zip(b, ZipPolicy::Pad(0, -1))" => "[[1, 10], [2, 20], [3, -1]]",
    "a.zip(b, |x, y| x + y, ZipPolicy::Pad(0, 0))" => "[11, 22, 3]",
    "a.zip(b, |x, y| x * y, ZipPolicy::Truncate)" => "[10, 40]",
);

test_run!(
    zip_policy_on_iterators,
    "let a = [1, 2, 3];
     let b = [10, 20];",
    "a.iter().zip(b.iter(), ZipPolicy::Truncate).to_list()" => "[[1, 10], [2, 20]]",
    "a.iter().zip(b.iter(), ZipPolicy::Pad(0, -1)).to_list()" => "[[1, 10], [2, 20], [3, -1]]",
    "a.iter().zip(a.iter()).to_list().len()" => "3",
);

test_run!(
    zip_policy_on_streams_and_posts,
    "let s1 = stream([1, 2, 3]);
     let s2 = stream([10, 20]);
     let p1 = posts([0, 1, 3]);
     let p2 = posts([5, 6]);",
    "s1.zip(s2, ZipPolicy::Truncate)" => "[[1, 10], [2, 20]]",
    "s1.zip(s2, ZipPolicy::Pad(0, -1)).len()" => "3",
    "p1.zip(s2, ZipPolicy::Truncate).len()" => "2",
    "p1.zip(p2, ZipPolicy::Truncate).len()" => "2",
);

#[test]
fn unproved_policy_free_zip_reports_actionable_diagnostic() {
    let err = match vm::Vm::compile(
        "fn pair(a: [int], b: [int]) -> [(int, int)] { a.zip(b) }",
        library::std,
    ) {
        Ok(_) => panic!("expected unproved policy-free zip to be rejected"),
        Err(e) => format!("{e:?}"),
    };
    assert!(
        err.contains("cannot prove equal lengths"),
        "missing main diagnostic: {err}"
    );
    assert!(
        err.contains("ZipPolicy::Strict") && err.contains("ZipPolicy::Truncate"),
        "missing ZipPolicy guidance: {err}"
    );
}

#[test]
fn strict_zip_policy_panics_on_mismatch() {
    let err = match crate::test_runner::try_execute(
        "let _ = [1, 2, 3].zip([10, 20], ZipPolicy::Strict);",
    ) {
        Ok(_) => panic!("expected ZipPolicy::Strict to panic on length mismatch"),
        Err(e) => format!("{e}"),
    };
    assert!(err.contains("ZipPolicy::Strict"), "{err}");
}
