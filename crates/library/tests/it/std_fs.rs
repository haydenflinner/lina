test_run!(
    fs_read_missing_is_raised,
    r#"std::fs::read("/no/such/file/here") absolve |_| "fallback""# => r#""fallback""#
);

test_run!(
    fs_read_existing_unwraps_ok,
    r#""[package]" in std::fs::read("Cargo.toml")!"# => "true"
);

test_run!(
    fs_list_dir_missing_is_raised,
    r#"std::fs::list_dir("/no/such/dir/anywhere") absolve |_| ["fallback"]"#
        => r#"["fallback"]"#
);

// Listed paths join with `/` on every platform, so a caller that splits on
// `/` works on Windows too.
test_run!(
    fs_list_dir_and_walk_join_with_slash,
    r#"std::fs::list_dir("src/std_lib")!.contains("src/std_lib/fs.rs") && std::fs::list_dir("src/std_lib/")!.contains("src/std_lib/fs.rs") && std::fs::walk("src/std_lib")!.contains("src/std_lib/fs.rs") && std::fs::walk("src/std_lib")![0] == "src/std_lib""#
        => "true"
);

// A canonical path splits on `/` on every platform (no `\\?\` form on Windows).
test_run!(
    fs_realpath_uses_slashes,
    r#"std::fs::realpath("src/std_lib")!.ends_with("/src/std_lib") && !std::fs::realpath("src")!.contains("\\")"#
        => "true"
);

// A temp dir splits on `/` on every platform too.
test_run!(
    fs_mkdtemp_uses_slashes,
    r#"{ let d = std::fs::mkdtemp("slash-")!; let ok = !d.contains("\\") && d.contains("/slash-"); std::fs::remove_dir(d)!; ok }"#
        => "true"
);

test_run!(
    fs_write_missing_dir_is_raised,
    // `fs::write` answers `()!` (L8), so the handler answers `()` too
    r#"{ let raised = [false]; std::fs::write("/no/such/dir/file.txt", "x") absolve |_| { raised[0] = true; }; raised[0] }"# => "true"
);

test_fail!(
    fs_read_handler_type_must_match_inner,
    r#"let TEST_VALUE = std::fs::read("Cargo.toml") absolve |_| 0;"#
);

test_run!(
    fs_sha256_known_vector,
    r#"std::fs::sha256("abc")"#
        => r#""ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad""#
);

test_run!(
    fs_exists_and_kind_checks,
    r#"std::fs::exists("Cargo.toml") && std::fs::is_file("Cargo.toml") && !std::fs::is_dir("Cargo.toml") && std::fs::is_dir("src") && !std::fs::exists("/no/such/path/xyz")"#
        => "true"
);

test_run!(
    fs_sha256_manifest_order_independent,
    r#"{ let a = std::fs::sha256_manifest(["b", "a"], ["Cargo.toml", "Cargo.toml"])!; let b = std::fs::sha256_manifest(["a", "b"], ["Cargo.toml", "Cargo.toml"])!; a == b && a.len() == 64 }"#
        => "true"
);

test_run!(
    sys_env_missing_is_null,
    r#"std::sys::env("MIMAS_DEFINITELY_UNSET_VAR_XYZ") == null"# => "true"
);
