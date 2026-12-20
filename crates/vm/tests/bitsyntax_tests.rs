// r[verify lina.bitsyntax.slice]
use vm::{Ctx, Vm, api::Api, conversion::BytesTy, native};

#[native]
fn verify_zero_copy_views<'gc>(ctx: Ctx<'gc>) -> bool {
    let root = ctx.new_bytes(b"0123456789".as_slice());
    let mid = root.view(ctx, 2, 8);
    let inner = mid.view(ctx, 1, 4);
    let empty = inner.view(ctx, 2, 2);

    assert_eq!(root.offset(), 0);
    assert_eq!(root.len(), 10);
    assert!(!root.is_empty());
    assert_eq!(root.backing_len(), 10);

    assert_eq!(mid.offset(), 2);
    assert_eq!(mid.len(), 6);
    assert_eq!(mid.as_slice(), b"234567");
    assert_eq!(mid.backing_len(), 10);
    assert!(root.shares_backing(mid));

    assert_eq!(inner.offset(), 3);
    assert_eq!(inner.len(), 3);
    assert_eq!(inner.as_slice(), b"345");
    assert_eq!(inner.backing_len(), 10);
    assert!(root.shares_backing(inner));
    assert!(mid.shares_backing(inner));

    assert_eq!(empty.offset(), 5);
    assert_eq!(empty.len(), 0);
    assert!(empty.is_empty());
    assert!(root.shares_backing(empty));

    let other = ctx.new_bytes(b"345".as_slice());
    assert!(!inner.shares_backing(other));
    true
}

fn install<'gc>(api: &mut Api<'_, 'gc>) {
    api.add_adt::<BytesTy>();
    api.add(verify_zero_copy_views);
}

#[test]
fn bytes_sub_slices_are_zero_copy_views() {
    Vm::execute("verify_zero_copy_views();", install)
        .expect("zero-copy Bytes view assertions should pass");
}
