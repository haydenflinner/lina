use std::time::Instant;

use solve::{Prepared, stdlib_image};

#[test]
fn stdlib_image_encodes_and_decodes_and_matches_canonical() {
    let mut vm = vm::Vm::new();
    let lib = vm.install_library(|api| {
        library::std(api);
    });

    let t_prep = Instant::now();
    let canonical = Prepared::new(&lib).expect("canonical Prepared::new must succeed");
    let prep_ms = t_prep.elapsed().as_secs_f64() * 1000.0;

    let build_fp = 0x1234_5678_9abc_def0;
    let feat_mask = [
        (cfg!(feature = "dataframe"), stdlib_image::FEAT_DATAFRAME),
        (cfg!(feature = "darkly"), stdlib_image::FEAT_DARKLY),
        (cfg!(feature = "xlsx"), stdlib_image::FEAT_XLSX),
        (cfg!(feature = "parquet"), stdlib_image::FEAT_PARQUET),
        (cfg!(feature = "tensor"), stdlib_image::FEAT_TENSOR),
        (cfg!(feature = "http"), stdlib_image::FEAT_HTTP),
        (cfg!(feature = "sqlite"), stdlib_image::FEAT_SQLITE),
        (cfg!(feature = "archive"), stdlib_image::FEAT_ARCHIVE),
    ].into_iter().filter(|(enabled, _)| *enabled).fold(0, |mask, (_, bit)| mask | bit);
    let t_enc = Instant::now();
    let bytes = stdlib_image::encode_prepared(&canonical, build_fp, feat_mask)
        .unwrap_or_else(|e| panic!("encode_prepared failed: {e}"));
    let enc_ms = t_enc.elapsed().as_secs_f64() * 1000.0;

    let shipped: Vec<(String, String)> =
        std::iter::once((solve::BUILTIN_NAME, solve::BUILTIN_SRC))
            .chain(lib.sources().iter().copied())
            .map(|(n, t)| (n.to_string(), t.to_string()))
            .collect();

    let t_dec = Instant::now();
    let restored = stdlib_image::decode_prepared(&bytes, &lib, shipped, build_fp, feat_mask)
        .unwrap_or_else(|e| panic!("decode_prepared failed: {e}"));
    let dec_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

    eprintln!(
        "STDLIB_IMAGE size={} bytes | canonical Prepared::new={prep_ms:.3}ms | encode={enc_ms:.3}ms | decode={dec_ms:.3}ms",
        bytes.len()
    );
    assert!(restored.is_from_image());
    assert_eq!(restored.fingerprint(), canonical.fingerprint());

    // Zero-copy base_decs parity: verify lazy backing is active and every single
    // ResolvedDecl decoded on demand matches canonical Prepared::new exactly.
    let canon_res = solve::Resolutions::from(canonical.solve([("<p>", "print(1)")]).solver);
    let img_res = solve::Resolutions::from(restored.solve([("<p>", "print(1)")]).solver);
    assert!(
        img_res.decs.is_zero_copy_backed(),
        "stdlib image Resolutions.decs must be backed by zero-copy ZcBaseDecs"
    );
    let pre_stats = img_res.decs.base_stats().expect("base_stats present");
    assert_eq!(
        pre_stats.decoded_reads, 0,
        "no base_decs entry should be decoded before access"
    );
    assert_eq!(
        canon_res.decs.len(),
        img_res.decs.len(),
        "decs length mismatch between canonical and zero-copy image"
    );
    for (id, cd) in canon_res.decs.iter() {
        let rd = &img_res.decs[id];
        assert_eq!(cd.name, rd.name, "dec name mismatch at {id:?}");
        assert_eq!(cd.vis, rd.vis, "dec vis mismatch at {id:?}");
        assert_eq!(cd.location, rd.location, "dec location mismatch at {id:?}");
        assert_eq!(cd.module, rd.module, "dec module mismatch at {id:?}");
        assert_eq!(cd.owner, rd.owner, "dec owner mismatch at {id:?}");
        assert_eq!(cd.implements, rd.implements, "dec implements mismatch at {id:?}");
    }
    let post_stats = img_res.decs.base_stats().expect("base_stats present");
    assert!(post_stats.decoded_reads > 0, "on-demand reads should decode entries lazily");
    assert!(post_stats.borrowed_reads >= post_stats.decoded_reads);

    // Negative validation checks: every mismatch must fail cleanly (never panic).
    let shipped_bad: Vec<(String, String)> =
        std::iter::once((solve::BUILTIN_NAME, solve::BUILTIN_SRC))
            .chain(lib.sources().iter().copied())
            .map(|(n, t)| (n.to_string(), t.to_string()))
            .collect();
    assert!(stdlib_image::decode_prepared(b"CORRUPT", &lib, shipped_bad.clone(), build_fp, feat_mask).is_err());
    assert!(stdlib_image::decode_prepared(&bytes[..bytes.len() - 1], &lib, shipped_bad.clone(), build_fp, feat_mask).is_err());
    assert!(stdlib_image::decode_prepared(&bytes, &lib, shipped_bad.clone(), build_fp ^ 1, feat_mask).is_err());
    assert!(stdlib_image::decode_prepared(&bytes, &lib, shipped_bad.clone(), build_fp, feat_mask ^ 1).is_err());
    let (mut header, payload) = shared::codec::decode_envelope(&bytes).unwrap();
    header.code_hash[1] = 0;
    let old_layout = shared::codec::encode_envelope(&header, payload);
    assert!(stdlib_image::decode_prepared(&old_layout, &lib, shipped_bad.clone(), build_fp, feat_mask).is_err());
    let mut tampered_shipped = shipped_bad;
    tampered_shipped[0].1.push(' ');
    assert!(stdlib_image::decode_prepared(&bytes, &lib, tampered_shipped, build_fp, feat_mask).is_err());

    // Solve parity: print(1), arith, std::dsu, and type error
    for (label, src) in [
        ("print1", r#"print(1)"#),
        ("arith", r#"fn f(x: int) -> int { x * 2 + 1 } let y = f(20); print(y);"#),
        (
            "std_dsu",
            r#"
            use std::dsu;
            let s = dsu::new(4)!;
            let _ = dsu::union(s, 0, 2)!;
            let r = dsu::rollback_new(4)!;
            let cp = dsu::checkpoint(r);
            let _ = dsu::rollback_union(r, 1, 3)!;
            dsu::rollback(r, cp)!;
            print(dsu::count(s) + dsu::rollback_count(r));
            "#,
        ),
        ("type_err", r#"let x: int = "oops";"#),
    ] {
        let c = canonical.solve([("<test>", src)]);
        let r = restored.solve([("<test>", src)]);
        assert_eq!(c.errors.len(), r.errors.len(), "error count mismatch for {label}");
        assert_eq!(c.warnings.len(), r.warnings.len(), "warning count mismatch for {label}");
        for (ce, re) in c.errors.iter().zip(&r.errors) {
            assert_eq!(format!("{ce}"), format!("{re}"), "error text mismatch for {label}");
        }
    }

    // Mutations across invocations: shadowing, user structs, and custom units
    // must never leak from one solve into the next solve on the shared image.
    let s1 = restored.solve([("<t1>", "unit widget; struct Item { n: int } fn len(x: int) -> int { x + 1 } print(len(41));")]);
    assert!(s1.errors.is_empty(), "shadow/unit solve failed: {:?}", s1.errors);
    let s2 = restored.solve([("<t2>", r#"print("hello".len());"#)]);
    assert!(s2.errors.is_empty(), "subsequent solve leaked mutation from t1: {:?}", s2.errors);
    let s3 = restored.solve([("<t3>", r#"let x: int = 1 widget;"#)]);
    assert!(!s3.errors.is_empty(), "custom unit `widget` leaked across invocations!");

    // Dynamic host parity: adding a host native changes library fingerprint, so
    // image verification must reject cleanly instead of misdispatching.
    #[vm::native]
    fn host_dyn_add(a: i64, b: i64) -> i64 {
        a + b + 100
    }
    let mut host_vm = vm::Vm::new();
    let host_lib = host_vm.install_library(|api| {
        library::std(api);
        api.add(host_dyn_add);
    });
    let host_shipped: Vec<(String, String)> =
        std::iter::once((solve::BUILTIN_NAME, solve::BUILTIN_SRC))
            .chain(host_lib.sources().iter().copied())
            .map(|(n, t)| (n.to_string(), t.to_string()))
            .collect();
    assert!(
        stdlib_image::decode_prepared(&bytes, &host_lib, host_shipped, build_fp, feat_mask).is_err(),
        "dynamic host library must reject stdlib-only image cleanly"
    );
    // And canonical compile/execute still works seamlessly for dynamic hosts.
    let mut host_run_vm = vm::Vm::compile("print(host_dyn_add(1, 2));", |api| {
        library::std(api);
        api.add(host_dyn_add);
    })
    .expect("dynamic host compile must succeed");
    let captured = std::rc::Rc::new(std::cell::RefCell::new(Vec::<String>::new()));
    let cap = captured.clone();
    host_run_vm.fixture::<vm::fixtures::Out>().set(move |line| cap.borrow_mut().push(line.to_string()));
    host_run_vm.run().expect("dynamic host run must succeed");
    assert_eq!(captured.borrow().as_slice(), &["103"]);

    // Callable-only install preserves native validators (compile-time literal checks).
    let mut co_vm = vm::Vm::new();
    let co_lib = co_vm.install_library_callable_only(|api| {
        library::std(api);
    });
    assert!(co_lib.is_callable_only());
    assert!(
        !co_lib.callable_validators().is_empty(),
        "callable-only install must retain literal validators"
    );
    let co_shipped: Vec<(String, String)> =
        std::iter::once((solve::BUILTIN_NAME, solve::BUILTIN_SRC))
            .chain(co_lib.sources().iter().copied())
            .map(|(n, t)| (n.to_string(), t.to_string()))
            .collect();
    let co_prep = stdlib_image::decode_prepared(&bytes, &co_lib, co_shipped, build_fp, feat_mask)
        .expect("callable-only library must accept matching image");
    let bad_re = co_prep.solve([("<re>", r#"let _ = std::regex::new("[unclosed");"#)]);
    assert!(
        !bad_re.errors.is_empty(),
        "callable-only image must reject invalid literal regex via retained validator"
    );
}
